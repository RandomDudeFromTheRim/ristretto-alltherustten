//! VM-owned reference tables, indexed by constant pool index within each caller class/version.

use dashmap::DashMap;
use portable_atomic::{AtomicU64, Ordering as PortableOrdering};
use ristretto_classfile::{ClassFile, Constant};
use ristretto_classloader::Class;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// A table retains its class (and optional redefined class file), preventing pointer reuse and
/// distinguishing defining loaders as well as redefined constant-pool versions.
#[derive(Debug)]
pub(crate) struct ClassReferences<T> {
    class: Arc<Class>,
    _class_file: Option<Arc<ClassFile<'static>>>,
    invalidated: AtomicBool,
    /// Optional sparse map from CP index -> index in `entries` (`u16::MAX` = absent).
    /// Empty when `entries` is dense (indexed directly by CP index) or empty.
    slot_index: Box<[u16]>,
    entries: Box<[T]>,
}

impl<T> ClassReferences<T> {
    pub(crate) fn class(&self) -> &Arc<Class> {
        &self.class
    }

    pub(crate) fn entries(&self) -> &[T] {
        &self.entries
    }

    #[inline]
    pub(crate) fn get(&self, index: u16) -> Option<&T> {
        if self.slot_index.is_empty() {
            self.entries.get(usize::from(index))
        } else {
            let slot = *self.slot_index.get(usize::from(index))?;
            if slot == u16::MAX {
                None
            } else {
                self.entries.get(usize::from(slot))
            }
        }
    }

    #[inline]
    pub(crate) fn is_invalidated(&self) -> bool {
        self.invalidated.load(Ordering::Acquire)
    }

    pub(crate) fn invalidate(&self) {
        self.invalidated.store(true, Ordering::Release);
    }

    pub(crate) fn estimated_bytes(&self, extra_per_entry: &impl Fn(&T) -> usize) -> usize {
        let mut total = size_of::<Self>()
            + self.slot_index.len() * size_of::<u16>()
            + self.entries.len() * size_of::<T>();
        for entry in &self.entries {
            total += extra_per_entry(entry);
        }
        total
    }
}

/// The map is consulted once per frame; hits use the frame's indexed table directly.
#[derive(Debug)]
pub(crate) struct ReferenceCache<T> {
    classes: DashMap<(usize, usize), Arc<ClassReferences<T>>>,
    /// Secondary index keyed by `class_ptr` containing only tables whose declaring class is
    /// unloadable, enabling O(unloadable) Young GC root tracing and O(1) per-class Full GC tracing.
    unloadable: DashMap<usize, Vec<(usize, Arc<ClassReferences<T>>)>>,
    /// Optional constant-pool tag filter; when set, only matching CP indices allocate slots in
    /// `ClassReferences::entries`, indexed via a compact `u16` lookup table.
    filter: Option<fn(&Constant<'_>) -> bool>,
    epoch: AtomicU64,
}

impl<T: Default> ReferenceCache<T> {
    pub(crate) fn new() -> Self {
        Self {
            classes: DashMap::new(),
            unloadable: DashMap::new(),
            filter: None,
            epoch: AtomicU64::new(0),
        }
    }

    pub(crate) fn with_filter(filter: fn(&Constant<'_>) -> bool) -> Self {
        Self {
            classes: DashMap::new(),
            unloadable: DashMap::new(),
            filter: Some(filter),
            epoch: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(PortableOrdering::Acquire)
    }

    pub(crate) fn for_class(&self, class: &Arc<Class>) -> Arc<ClassReferences<T>> {
        if class.redefinition_version() == 0 {
            self.for_class_file(class, None)
        } else {
            let class_file = class.current_class_file();
            self.for_class_file(class, Some(&class_file))
        }
    }

    pub(crate) fn for_class_file(
        &self,
        class: &Arc<Class>,
        class_file: Option<&Arc<ClassFile<'static>>>,
    ) -> Arc<ClassReferences<T>> {
        let class_ptr = Arc::as_ptr(class) as usize;
        let (cf_ptr, constant_pool) = match class_file {
            Some(cf) => (Arc::as_ptr(cf) as usize, &cf.constant_pool),
            None => (
                std::ptr::from_ref(class.class_file()) as usize,
                class.constant_pool(),
            ),
        };
        let cp_len = constant_pool.len();
        let identity = (class_ptr, cf_ptr);
        if let Some(entries) = self.classes.get(&identity) {
            return entries.clone();
        }
        let table = self
            .classes
            .entry(identity)
            .or_insert_with(|| {
                let (slot_index, entries) = if let Some(filter) = self.filter {
                    let mut slots = vec![u16::MAX; cp_len + 1];
                    let mut count = 0usize;
                    for raw_idx in 1..=cp_len {
                        let Ok(cp_idx) = u16::try_from(raw_idx) else {
                            break;
                        };
                        if let Some(constant) = constant_pool.get(cp_idx)
                            && filter(constant)
                            && let Ok(slot) = u16::try_from(count)
                            && slot != u16::MAX
                        {
                            slots[raw_idx] = slot;
                            count += 1;
                        }
                    }
                    if count == 0 {
                        (Box::from([]), Box::from([]))
                    } else {
                        let entries: Box<[T]> =
                            std::iter::repeat_with(T::default).take(count).collect();
                        (slots.into_boxed_slice(), entries)
                    }
                } else {
                    // CP indices start at one; the length includes wide constant placeholders.
                    let entries: Box<[T]> = std::iter::repeat_with(T::default)
                        .take(cp_len + 1)
                        .collect();
                    (Box::from([]), entries)
                };
                Arc::new(ClassReferences {
                    class: class.clone(),
                    _class_file: class_file.cloned(),
                    invalidated: AtomicBool::new(false),
                    slot_index,
                    entries,
                })
            })
            .clone();
        if class.is_unloadable() {
            let mut list = self.unloadable.entry(class_ptr).or_default();
            if !list.iter().any(|(existing_cf, _)| *existing_cf == cf_ptr) {
                list.push((cf_ptr, table.clone()));
            }
        }
        table
    }

    /// Returns `(table_count, slot_count, estimated_heap_bytes)` for memory diagnostics.
    pub(crate) fn memory_stats(&self, extra_per_entry: impl Fn(&T) -> usize) -> (usize, usize, usize) {
        let mut tables = 0usize;
        let mut slots = 0usize;
        let mut bytes = 0usize;
        for entry in &self.classes {
            tables += 1;
            let table = entry.value();
            slots += table.entries.len();
            bytes += table.estimated_bytes(&extra_per_entry);
        }
        (tables, slots, bytes)
    }

    /// Invalidate all existing tables and remove them so subsequent lookups re-resolve cleanly.
    pub(crate) fn clear(&self) {
        self.epoch.fetch_add(1, PortableOrdering::AcqRel);
        for entry in &self.classes {
            entry.value().invalidate();
        }
        self.classes.clear();
        self.unloadable.clear();
    }

    /// Visits every cached table whose caller class satisfies `filter`.
    #[allow(dead_code)]
    pub(crate) fn for_each_table(&self, mut f: impl FnMut(usize, &ClassReferences<T>)) {
        for entry in &self.classes {
            f(entry.key().0, entry.value());
        }
    }

    /// Visits only cached tables owned by unloadable classes (O(unloadable) Young GC fast path).
    pub(crate) fn for_each_unloadable_table(&self, mut f: impl FnMut(usize, &ClassReferences<T>)) {
        if self.unloadable.is_empty() {
            return;
        }
        for entry in &self.unloadable {
            let class_ptr = *entry.key();
            for (_, table) in entry.value() {
                f(class_ptr, table);
            }
        }
    }

    /// Visits cached tables owned by a specific unloadable `class_ptr` in O(1) (Full GC fast path).
    pub(crate) fn for_each_unloadable_for_class(
        &self,
        class_ptr: usize,
        mut f: impl FnMut(&ClassReferences<T>),
    ) {
        if let Some(entry) = self.unloadable.get(&class_ptr) {
            for (_, table) in entry.value() {
                f(table);
            }
        }
    }

    /// Retains tables for which `keep(class_ptr, table)` returns `true`, invalidating and
    /// removing all others (used during post-sweep class unloading).
    pub(crate) fn retain_with_invalidation(
        &self,
        mut keep: impl FnMut(usize, &ClassReferences<T>) -> bool,
    ) {
        let mut removed_unloadable: Vec<(usize, usize)> = Vec::new();
        self.classes.retain(|&(class_ptr, cf_ptr), table| {
            if keep(class_ptr, table) {
                true
            } else {
                table.invalidate();
                if table.class.is_unloadable() {
                    removed_unloadable.push((class_ptr, cf_ptr));
                }
                false
            }
        });
        for (class_ptr, cf_ptr) in removed_unloadable {
            let remove_key = if let Some(mut list) = self.unloadable.get_mut(&class_ptr) {
                list.retain(|(existing_cf, _)| *existing_cf != cf_ptr);
                list.is_empty()
            } else {
                false
            };
            if remove_key {
                self.unloadable.remove(&class_ptr);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.classes.len()
    }
}
