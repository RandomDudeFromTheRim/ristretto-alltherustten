//! Zero-refcount borrowed flat-heap object views for synchronous intrinsic fast paths.

use super::array_ops::{
    raw_compare_exchange_bytes, raw_read_primitive_bytes_ordered, raw_write_primitive_bytes_ordered,
};
use super::{
    GcObject, flat_arraycopy_prim_raw, flat_arraycopy_ref_raw, flat_header_class_ref,
    flat_read_field_ordered, flat_write_field_ordered, flat_write_ref_elem_ordered,
    primitive_array_element_size,
};
use crate::Error::{FieldNotFound, InvalidValueType};
use crate::{FlatFieldKind, JavaReferenceField, RawFieldValue, Result, Value};
use portable_atomic::{AtomicI8, AtomicI16, AtomicI32, AtomicI64, AtomicU16};
use ristretto_gc::{
    FlatObjectKind, GarbageCollector, HEADER_SIZE, HeapRef, ObjectHeader, ObjectId,
    TYPE_ID_DOUBLE_ARRAY,
};
use std::fmt::{self, Debug};
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, Ordering};

/// Non-owning, `Copy` view of a live flat Immix object or array already rooted by an active caller
/// frame (`FastShadowFrame`, interpreter `OperandStack`, or owning `GcObject`).
///
/// Avoids `Arc<GarbageCollector>` reference-count updates and `GlobalRoots` registration/removal
/// across synchronous intrinsic calls while tying validity to the caller's borrow lifetime `'a`.
#[derive(Clone, Copy)]
pub struct BorrowedObject<'a> {
    header: *mut ObjectHeader,
    collector: &'a Arc<GarbageCollector>,
}

impl Debug for BorrowedObject<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BorrowedObject({:#x})", self.header.addr())
    }
}

impl<'a> BorrowedObject<'a> {
    /// Borrows a live [`GcObject`] without cloning its `Arc<GarbageCollector>` or root slot.
    #[inline]
    #[must_use]
    pub fn from_gc_object(obj: &'a GcObject) -> Self {
        Self {
            header: obj.header,
            collector: &obj.collector,
        }
    }

    /// Creates a borrowed view from a live, caller-rooted flat `ObjectHeader` pointer.
    ///
    /// # Safety
    /// `header` must be non-null and remain rooted in `collector` for the entire lifetime `'a`.
    #[inline]
    #[must_use]
    pub unsafe fn from_live_header(
        collector: &'a Arc<GarbageCollector>,
        header: *mut ObjectHeader,
    ) -> Self {
        debug_assert!(!header.is_null());
        Self { header, collector }
    }

    /// Creates an optional borrowed view from a live, caller-rooted [`HeapRef`].
    ///
    /// # Safety
    /// If `href` is non-null, its header must remain rooted in `collector` for lifetime `'a`.
    #[inline]
    #[must_use]
    pub unsafe fn from_heap_ref(
        collector: &'a Arc<GarbageCollector>,
        href: HeapRef,
    ) -> Option<Self> {
        if href.is_null() {
            None
        } else {
            // SAFETY: caller upholds non-null liveness for `'a`.
            Some(unsafe { Self::from_live_header(collector, href.0) })
        }
    }

    /// Returns the raw `ObjectHeader` pointer.
    #[inline]
    #[must_use]
    pub const fn header_ptr(self) -> *mut ObjectHeader {
        self.header
    }

    /// Pointer equality check against another borrowed object.
    #[inline]
    #[must_use]
    pub fn ptr_eq(self, other: Self) -> bool {
        self.header == other.header
    }

    /// Flat Immix `type_id` stored in the object header.
    #[inline]
    #[must_use]
    pub fn type_id(self) -> u32 {
        // SAFETY: `self.header` is live for `'a`.
        unsafe { (&*self.header).type_id }
    }

    /// Array length stored in `ObjectHeader::aux`.
    #[inline]
    #[must_use]
    pub fn array_length(self) -> usize {
        // SAFETY: `self.header` is live for `'a`.
        unsafe { (&*self.header).aux as usize }
    }

    /// Returns or lazily initializes the stable 48-bit [`ObjectId`] in `ObjectHeader::mark_word`.
    #[inline]
    #[must_use]
    pub fn identity(self) -> ObjectId {
        // SAFETY: `self.header` is live for `'a`.
        unsafe { self.collector.flat_object_identity(self.header) }
    }

    /// Returns `true` if this flat heap object is a reference array.
    #[inline]
    #[must_use]
    pub fn is_reference_array(self) -> bool {
        let tid = self.type_id();
        tid > TYPE_ID_DOUBLE_ARRAY
            && self
                .collector
                .types()
                .get(tid)
                .is_some_and(|desc| desc.kind == FlatObjectKind::ReferenceArray)
    }

    /// Returns `true` if this object is an instance of `[Ljava/lang/Object;`.
    #[inline]
    #[must_use]
    pub fn is_object_array_class(self) -> bool {
        let tid = self.type_id();
        if tid <= TYPE_ID_DOUBLE_ARRAY {
            return false;
        }
        // SAFETY: `self.header` is live for `'a`.
        unsafe { flat_header_class_ref(self.collector, self.header) }
            .is_some_and(|class| class.name() == "[Ljava/lang/Object;")
    }

    /// Lock-free lookup of this object's permanently-rooted `java.lang.Class` mirror as a
    /// [`BorrowedReturn`] (zero `GlobalRoots` churn). Returns `None` for primitive arrays or
    /// unmaterialized mirrors.
    #[inline]
    #[must_use]
    pub fn cached_class_mirror_return(self) -> Option<BorrowedReturn> {
        let tid = self.type_id();
        if tid <= TYPE_ID_DOUBLE_ARRAY {
            return None;
        }
        // SAFETY: `self.header` is live for `'a`.
        let class = unsafe { flat_header_class_ref(self.collector, self.header) }?;
        let mirror_hdr = class.cached_object_header();
        (!mirror_hdr.is_null()).then_some(BorrowedReturn::PinnedHeader(mirror_hdr))
    }

    /// Copies `length` elements from `self[src_pos..]` into `dst[dst_pos..]` using raw atomic
    /// flat-heap array copy helpers (matching primitive types or verified reference arrays).
    ///
    /// # Errors
    /// Returns an error if bounds are invalid or array kinds do not match.
    #[inline]
    pub fn arraycopy_to(
        self,
        src_pos: usize,
        dst: Self,
        dst_pos: usize,
        length: usize,
    ) -> Result<()> {
        let src_type = self.type_id();
        let dst_type = dst.type_id();
        let src_len = self.array_length();
        let dst_len = dst.array_length();
        if src_pos.checked_add(length).is_none_or(|e| e > src_len) {
            return Err(InvalidValueType(
                "source array index out of bounds".to_owned(),
            ));
        }
        if dst_pos.checked_add(length).is_none_or(|e| e > dst_len) {
            return Err(InvalidValueType(
                "destination array index out of bounds".to_owned(),
            ));
        }

        if let Some(elem_size) = primitive_array_element_size(src_type) {
            if src_type != dst_type {
                return Err(InvalidValueType(
                    "Array types must match for arraycopy".to_owned(),
                ));
            }
            // SAFETY: bounds and matching primitive element sizes verified above; both headers
            // remain rooted for `'a`.
            unsafe {
                flat_arraycopy_prim_raw(
                    self.header,
                    src_pos,
                    dst.header,
                    dst_pos,
                    length,
                    elem_size,
                );
            }
            return Ok(());
        }

        if !(self.is_reference_array() && dst.is_reference_array()) {
            return Err(InvalidValueType(
                "source and destination must be arrays".to_owned(),
            ));
        }
        // SAFETY: bounds and reference-array kinds verified above; both headers stay rooted for `'a`.
        unsafe {
            flat_arraycopy_ref_raw(
                dst.collector,
                self.header,
                src_pos,
                dst.header,
                dst_pos,
                length,
            );
        }
        Ok(())
    }

    /// Borrows the runtime [`crate::Class`] of this object or reference array with zero refcount
    /// updates. Returns `None` for primitive arrays (`type_id <= TYPE_ID_DOUBLE_ARRAY`).
    #[inline]
    #[must_use]
    pub fn class_ref(self) -> Option<&'a crate::Class> {
        if self.type_id() <= TYPE_ID_DOUBLE_ARRAY {
            return None;
        }
        // SAFETY: `self.header` is live and rooted for `'a`.
        unsafe { flat_header_class_ref(self.collector, self.header) }
    }

    /// Synchronously reads a `long` (`i64`) instance field by name from this flat heap object
    /// using Acquire/volatile ordering. Returns `None` if the object is an array, the field does
    /// not exist, or it is not a `long`.
    #[inline]
    #[must_use]
    pub fn read_i64_field(self, field_name: &str) -> Option<i64> {
        let class = self.class_ref()?;
        let slot = class.field_offset(field_name).ok()?;
        let (byte_offset, kind) = class.field_byte_offset(slot).ok()?;
        if kind != FlatFieldKind::Long {
            return None;
        }
        // SAFETY: `self.header` is live, rooted, and an instance of `class`.
        match unsafe {
            super::flat_read_field_raw(
                self.collector,
                self.header,
                byte_offset,
                kind,
                true,
                false,
            )
        } {
            RawFieldValue::Long(v) => Some(v),
            _ => None,
        }
    }

    /// Attempts a fast synchronous shallow clone directly inside the current thread's TLAB.
    ///
    /// Returns `None` when the object exceeds `MAX_IMMIX_OBJECT_SIZE`, requires `IS_REFERENCE_BIT`,
    /// or the TLAB needs refilling/GC recovery (callers fall back to async cloning).
    #[inline]
    #[must_use]
    pub fn try_clone_fast(self) -> Option<GcObject> {
        // SAFETY: `self.header` is live and rooted by caller's frame for `'a`.
        let (dst, slot) = unsafe {
            self.collector
                .try_alloc_flat_clone_fast_rooted(HeapRef(self.header))?
        };
        Some(GcObject::from_owned_root(self.collector, dst, slot))
    }

    /// Zero-root fast synchronous shallow clone returning a raw header inside [`BorrowedReturn`].
    #[inline]
    #[must_use]
    pub fn try_clone_fast_raw(self) -> Option<BorrowedReturn> {
        // SAFETY: `self.header` is live and rooted by caller's frame for `'a`, and the returned
        // `PinnedHeader` is immediately consumed by Fast-JIT or rooted by `into_opt_value` before
        // any safepoint.
        let dst = unsafe {
            self.collector
                .try_alloc_flat_clone_fast_unrooted(HeapRef(self.header))?
        };
        Some(BorrowedReturn::PinnedHeader(dst))
    }

    /// Returns the total payload byte length if this object is a flat primitive array.
    #[inline]
    #[must_use]
    pub fn primitive_array_byte_len(self) -> Option<usize> {
        let elem_size = primitive_array_element_size(self.type_id())?;
        Some(self.array_length().saturating_mul(elem_size))
    }

    /// Zero-root ordered primitive byte read on a flat primitive array.
    ///
    /// # Errors
    /// Returns an error if `start` is outside the primitive array byte bounds.
    #[inline]
    pub fn read_primitive_bytes_ordered<const N: usize>(
        self,
        start: usize,
        ordering: Ordering,
        atomic_unaligned: bool,
    ) -> Result<Option<[u8; N]>> {
        // SAFETY: `self.header` is live and rooted by caller for `'a`.
        unsafe { raw_read_primitive_bytes_ordered(self.header, start, ordering, atomic_unaligned) }
    }

    /// Zero-root ordered primitive byte write on a flat primitive array.
    ///
    /// # Errors
    /// Returns an error if `[start, start + N)` exceeds the primitive array byte bounds.
    #[inline]
    pub fn write_primitive_bytes_ordered<const N: usize>(
        self,
        start: usize,
        bytes: [u8; N],
        ordering: Ordering,
        atomic_unaligned: bool,
    ) -> Result<Option<()>> {
        // SAFETY: `self.header` is live and rooted by caller for `'a`.
        unsafe {
            raw_write_primitive_bytes_ordered(self.header, start, bytes, ordering, atomic_unaligned)
        }
    }

    /// Zero-root atomic byte CAS on a flat primitive array.
    ///
    /// # Errors
    /// Returns an error if `start` is outside the primitive array byte bounds.
    #[inline]
    pub fn compare_exchange_bytes<const N: usize>(
        self,
        start: usize,
        expected: [u8; N],
        replacement: [u8; N],
    ) -> Result<Option<[u8; N]>> {
        // SAFETY: `self.header` is live and rooted by caller for `'a`.
        unsafe { raw_compare_exchange_bytes(self.header, start, expected, replacement) }
    }

    /// Zero-root ordered read of a reference array element.
    ///
    /// Returns `None` if `index` is out of bounds.
    #[inline]
    #[must_use]
    pub fn read_ref_array_ordered_raw(self, index: usize, ordering: Ordering) -> Option<BorrowedReturn> {
        if index >= self.array_length() {
            return None;
        }
        let ref_ord = if matches!(ordering, Ordering::SeqCst) {
            Ordering::SeqCst
        } else {
            Ordering::Acquire
        };
        let base = ObjectHeader::payload_ptr(self.header);
        // SAFETY: `index < self.array_length()` inside live rooted reference array.
        let raw = unsafe { (&*base.cast::<AtomicPtr<ObjectHeader>>().add(index)).load(ref_ord) };
        if raw.is_null() {
            if self.collector.has_foreign_slots() {
                let byte_offset = HEADER_SIZE + index * size_of::<HeapRef>();
                if let Some(any) = self.collector.get_foreign_slot(self.header, byte_offset)
                    && let Some(obj) = any.downcast_ref::<GcObject>()
                {
                    return Some(BorrowedReturn::Object(obj.clone()));
                }
            }
            Some(BorrowedReturn::Null)
        } else {
            Some(BorrowedReturn::PinnedHeader(raw))
        }
    }

    /// Zero-root ordered write of a reference array element.
    ///
    /// Returns `Ok(false)` when foreign slots are active and callers should fall back to the
    /// owning write path.
    ///
    /// # Errors
    /// Returns an error if `index` is out of bounds.
    #[inline]
    pub fn write_ref_array_ordered_raw(
        self,
        index: usize,
        value: Option<Self>,
        ordering: Ordering,
    ) -> Result<bool> {
        let len = self.array_length();
        if index >= len {
            return Err(InvalidValueType(format!(
                "Array index {index} out of bounds for length {len}"
            )));
        }
        if self.collector.has_foreign_slots() {
            return Ok(false);
        }
        let href = value.map_or(HeapRef::NULL, |v| HeapRef(v.header));
        // SAFETY: `index < len`, `self.header` and `value` are live and rooted for `'a`.
        unsafe {
            flat_write_ref_elem_ordered(self.collector, self.header, index, href, ordering);
        }
        Ok(true)
    }

    /// Zero-root ordered read of an instance field slot, returning [`BorrowedReturn`] directly
    /// with zero `GlobalRoots` churn.
    ///
    /// # Errors
    /// Returns an error if this object is not a class instance or `slot` is out of range.
    #[inline]
    pub fn read_slot_ordered_raw(self, slot: usize, ordering: Ordering) -> Result<BorrowedReturn> {
        let Some(class) = self.class_ref() else {
            return Err(InvalidValueType("Expected class instance".to_owned()));
        };
        let layout = class.instance_layout()?;
        let byte_offset = *layout.slot_offsets.get(slot).ok_or_else(|| FieldNotFound {
            class_name: class.name().to_owned(),
            field_name: slot.to_string(),
        })?;
        let kind = *layout.slot_kinds.get(slot).ok_or_else(|| FieldNotFound {
            class_name: class.name().to_owned(),
            field_name: slot.to_string(),
        })?;
        let volatile = layout.fields.get(slot).is_some_and(|f| {
            f.access_flags()
                .contains(ristretto_classfile::FieldAccessFlags::VOLATILE)
        });
        let is_referent =
            layout.reference_kind.is_some() && layout.referent_byte_offset == Some(byte_offset);
        let ord = if volatile { Ordering::SeqCst } else { ordering };
        // SAFETY: `self.header` is live and rooted for `'a` with validated field at `byte_offset`.
        let raw = unsafe {
            flat_read_field_ordered(
                self.collector,
                self.header,
                byte_offset,
                kind,
                ord,
                is_referent,
            )
        };
        Ok(match raw {
            RawFieldValue::Int(v) => BorrowedReturn::Int(v),
            RawFieldValue::Long(v) => BorrowedReturn::Long(v),
            RawFieldValue::Float(v) => BorrowedReturn::Float(v),
            RawFieldValue::Double(v) => BorrowedReturn::Double(v),
            RawFieldValue::Object(href) if href.is_null() => BorrowedReturn::Null,
            RawFieldValue::Object(href) => BorrowedReturn::PinnedHeader(href.0),
        })
    }

    /// Zero-root ordered write of an instance field slot from a [`BorrowedValue`], preserving
    /// Unsafe bit-reinterpretation between `int`/`float` and `long`/`double` plus SATB + card
    /// write barriers.
    ///
    /// # Errors
    /// Returns an error if `slot` is out of range or `value` is incompatible with the field kind.
    #[inline]
    #[expect(
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "Unsafe float/int and double/long bit reinterpretation preserves exact IEEE-754 bits"
    )]
    pub fn write_slot_ordered_raw(
        self,
        slot: usize,
        value: BorrowedValue<'_>,
        ordering: Ordering,
    ) -> Result<()> {
        let Some(class) = self.class_ref() else {
            return Err(InvalidValueType("Expected class instance".to_owned()));
        };
        let layout = class.instance_layout()?;
        let byte_offset = *layout.slot_offsets.get(slot).ok_or_else(|| FieldNotFound {
            class_name: class.name().to_owned(),
            field_name: slot.to_string(),
        })?;
        let kind = *layout.slot_kinds.get(slot).ok_or_else(|| FieldNotFound {
            class_name: class.name().to_owned(),
            field_name: slot.to_string(),
        })?;
        let volatile = layout.fields.get(slot).is_some_and(|f| {
            f.access_flags()
                .contains(ristretto_classfile::FieldAccessFlags::VOLATILE)
        });
        let is_referent =
            layout.reference_kind.is_some() && layout.referent_byte_offset == Some(byte_offset);
        let raw = match (kind, value) {
            (
                FlatFieldKind::Boolean
                | FlatFieldKind::Byte
                | FlatFieldKind::Char
                | FlatFieldKind::Short
                | FlatFieldKind::Int,
                BorrowedValue::Int(v),
            ) => RawFieldValue::Int(v),
            (FlatFieldKind::Int, BorrowedValue::Float(v)) => {
                RawFieldValue::Int(v.to_bits() as i32)
            }
            (FlatFieldKind::Float, BorrowedValue::Float(v)) => RawFieldValue::Float(v),
            (FlatFieldKind::Float, BorrowedValue::Int(v)) => {
                RawFieldValue::Float(f32::from_bits(v as u32))
            }
            (FlatFieldKind::Long, BorrowedValue::Long(v)) => RawFieldValue::Long(v),
            (FlatFieldKind::Long, BorrowedValue::Double(v)) => {
                RawFieldValue::Long(v.to_bits() as i64)
            }
            (FlatFieldKind::Double, BorrowedValue::Double(v)) => RawFieldValue::Double(v),
            (FlatFieldKind::Double, BorrowedValue::Long(v)) => {
                RawFieldValue::Double(f64::from_bits(v as u64))
            }
            (FlatFieldKind::Reference, BorrowedValue::Object(obj)) => {
                RawFieldValue::Object(obj.map_or(HeapRef::NULL, |o| HeapRef(o.header)))
            }
            _ => {
                return Err(InvalidValueType(format!(
                    "Incompatible Unsafe write value for slot {slot} ({kind:?})"
                )));
            }
        };
        let ord = if volatile { Ordering::SeqCst } else { ordering };
        // SAFETY: `self.header` and any reference inside `raw` are live and rooted for `'a`.
        unsafe {
            flat_write_field_ordered(
                self.collector,
                self.header,
                byte_offset,
                kind,
                raw,
                ord,
                is_referent,
            )
        }
    }

    /// Zero-root hardware atomic CAS on an `int`/subword instance field slot.
    ///
    /// # Errors
    /// Returns an error if `slot` is out of range or not an integer/float field.
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "subword atomic CAS narrowing"
    )]
    pub fn compare_exchange_int_slot(
        self,
        slot: usize,
        expected: i32,
        new: i32,
        mask: i32,
    ) -> Result<i32> {
        let Some(class) = self.class_ref() else {
            return Err(InvalidValueType("Expected class instance".to_owned()));
        };
        let (byte_offset, kind) = class.field_byte_offset(slot)?;
        // SAFETY: `byte_offset` is naturally aligned inside live rooted `self.header`.
        let ptr = unsafe { self.header.cast::<u8>().add(byte_offset as usize) };
        match kind {
            FlatFieldKind::Int | FlatFieldKind::Float => {
                // SAFETY: 4-byte aligned.
                let atom = unsafe { &*ptr.cast::<AtomicI32>() };
                let mut cur = atom.load(Ordering::Acquire);
                loop {
                    if (cur & mask) != (expected & mask) {
                        return Ok(cur);
                    }
                    let next = (cur & !mask) | (new & mask);
                    match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::Acquire)
                    {
                        Ok(old) => return Ok(old),
                        Err(obs) => cur = obs,
                    }
                }
            }
            FlatFieldKind::Short => {
                // SAFETY: 2-byte aligned.
                let atom = unsafe { &*ptr.cast::<AtomicI16>() };
                let exp16 = (expected & mask) as i16;
                let new16 = (new & mask) as i16;
                match atom.compare_exchange(exp16, new16, Ordering::SeqCst, Ordering::Acquire) {
                    Ok(old) | Err(old) => Ok(i32::from(old)),
                }
            }
            FlatFieldKind::Char => {
                // SAFETY: 2-byte aligned.
                let atom = unsafe { &*ptr.cast::<AtomicU16>() };
                let exp16 = (expected & mask) as u16;
                let new16 = (new & mask) as u16;
                match atom.compare_exchange(exp16, new16, Ordering::SeqCst, Ordering::Acquire) {
                    Ok(old) | Err(old) => Ok(i32::from(old)),
                }
            }
            FlatFieldKind::Byte | FlatFieldKind::Boolean => {
                // SAFETY: 1-byte aligned.
                let atom = unsafe { &*ptr.cast::<AtomicI8>() };
                let exp8 = if kind == FlatFieldKind::Boolean {
                    i8::from((expected & mask) != 0)
                } else {
                    (expected & mask) as i8
                };
                let new8 = if kind == FlatFieldKind::Boolean {
                    i8::from((new & mask) != 0)
                } else {
                    (new & mask) as i8
                };
                match atom.compare_exchange(exp8, new8, Ordering::SeqCst, Ordering::Acquire) {
                    Ok(old) | Err(old) => Ok(i32::from(old)),
                }
            }
            _ => Err(InvalidValueType(format!(
                "Invalid integer atomic field kind {kind:?} at slot {slot}"
            ))),
        }
    }

    /// Zero-root hardware atomic CAS on a `long`/`double` instance field slot.
    ///
    /// # Errors
    /// Returns an error if `slot` is out of range or not a 64-bit numeric field.
    #[inline]
    pub fn compare_exchange_long_slot(self, slot: usize, expected: i64, new: i64) -> Result<i64> {
        let Some(class) = self.class_ref() else {
            return Err(InvalidValueType("Expected class instance".to_owned()));
        };
        let (byte_offset, kind) = class.field_byte_offset(slot)?;
        if !matches!(kind, FlatFieldKind::Long | FlatFieldKind::Double) {
            return Err(InvalidValueType(format!(
                "Expected long/double field at slot {slot}, found {kind:?}"
            )));
        }
        // SAFETY: 8-byte aligned inside live rooted `self.header`.
        let atom = unsafe {
            &*self
                .header
                .cast::<u8>()
                .add(byte_offset as usize)
                .cast::<AtomicI64>()
        };
        match atom.compare_exchange(expected, new, Ordering::SeqCst, Ordering::Acquire) {
            Ok(old) | Err(old) => Ok(old),
        }
    }

    /// Zero-root hardware atomic CAS on a reference instance field slot with SATB + card barrier.
    ///
    /// # Errors
    /// Returns an error if `slot` is out of range or not a reference field.
    #[inline]
    pub fn compare_exchange_ref_slot_raw(
        self,
        slot: usize,
        expected: Option<Self>,
        replacement: Option<Self>,
    ) -> Result<(BorrowedReturn, bool)> {
        let Some(class) = self.class_ref() else {
            return Err(InvalidValueType("Expected class instance".to_owned()));
        };
        let (byte_offset, kind) = class.field_byte_offset(slot)?;
        if kind != FlatFieldKind::Reference {
            return Err(InvalidValueType(format!(
                "Expected reference field at slot {slot}"
            )));
        }
        let expected_ptr = expected.map_or(std::ptr::null_mut(), |o| o.header);
        let new_ptr = replacement.map_or(std::ptr::null_mut(), |o| o.header);
        // SAFETY: pointer-aligned inside live rooted `self.header`.
        let atom = unsafe {
            &*self
                .header
                .cast::<u8>()
                .add(byte_offset as usize)
                .cast::<AtomicPtr<ObjectHeader>>()
        };
        match atom.compare_exchange(expected_ptr, new_ptr, Ordering::SeqCst, Ordering::Acquire) {
            Ok(old_ptr) => {
                if !old_ptr.is_null() || !new_ptr.is_null() {
                    let slot_addr = (self.header as usize).saturating_add(byte_offset as usize);
                    self.collector.write_barrier_ref(
                        HeapRef(self.header),
                        slot_addr,
                        HeapRef(old_ptr),
                    );
                }
                let witness = if old_ptr.is_null() {
                    BorrowedReturn::Null
                } else {
                    BorrowedReturn::PinnedHeader(old_ptr)
                };
                Ok((witness, true))
            }
            Err(actual_ptr) => {
                let witness = if actual_ptr.is_null() {
                    BorrowedReturn::Null
                } else {
                    BorrowedReturn::PinnedHeader(actual_ptr)
                };
                Ok((witness, false))
            }
        }
    }

    /// Zero-root hardware atomic CAS on a reference array element with SATB + card barrier.
    ///
    /// # Errors
    /// Returns an error if `index` is out of bounds.
    #[inline]
    pub fn compare_exchange_ref_array_raw(
        self,
        index: usize,
        expected: Option<Self>,
        replacement: Option<Self>,
    ) -> Result<(BorrowedReturn, bool)> {
        let len = self.array_length();
        if index >= len {
            return Err(InvalidValueType(format!(
                "Invalid reference array index {index}"
            )));
        }
        let expected_ptr = expected.map_or(std::ptr::null_mut(), |o| o.header);
        let new_ptr = replacement.map_or(std::ptr::null_mut(), |o| o.header);
        // SAFETY: `index < len` inside live rooted reference array.
        let slot = unsafe {
            &*ObjectHeader::payload_ptr(self.header)
                .cast::<AtomicPtr<ObjectHeader>>()
                .add(index)
        };
        match slot.compare_exchange(expected_ptr, new_ptr, Ordering::SeqCst, Ordering::Acquire) {
            Ok(old_ptr) => {
                if !old_ptr.is_null() || !new_ptr.is_null() {
                    let slot_addr = (self.header as usize)
                        .saturating_add(HEADER_SIZE + index * size_of::<HeapRef>());
                    self.collector.write_barrier_ref(
                        HeapRef(self.header),
                        slot_addr,
                        HeapRef(old_ptr),
                    );
                }
                let witness = if old_ptr.is_null() {
                    BorrowedReturn::Null
                } else {
                    BorrowedReturn::PinnedHeader(old_ptr)
                };
                Ok((witness, true))
            }
            Err(actual_ptr) => {
                let witness = if actual_ptr.is_null() {
                    BorrowedReturn::Null
                } else {
                    BorrowedReturn::PinnedHeader(actual_ptr)
                };
                Ok((witness, false))
            }
        }
    }

    /// Zero-root `java.lang.ref.Reference.get0()` preserving concurrent-GC referent resurrection.
    ///
    /// # Errors
    /// Returns an error if this object has no `Reference.referent` field.
    #[inline]
    pub fn read_referent_raw(self) -> Result<BorrowedReturn> {
        let Some(class) = self.class_ref() else {
            return Err(InvalidValueType("Expected Reference instance".to_owned()));
        };
        let slot = class.java_reference_field_slot(JavaReferenceField::Referent)?;
        let (byte_offset, _) = class.field_byte_offset(slot)?;
        // SAFETY: `byte_offset` is `Reference.referent` inside live rooted `self.header`.
        let ptr = unsafe {
            self.collector
                .read_referent_barrier(self.header, byte_offset as usize)
        };
        if ptr.is_null() {
            Ok(BorrowedReturn::Null)
        } else {
            Ok(BorrowedReturn::PinnedHeader(ptr))
        }
    }

    /// Zero-root `java.lang.ref.Reference.refersTo0(target)` without resurrecting the referent.
    ///
    /// # Errors
    /// Returns an error if this object has no `Reference.referent` field.
    #[inline]
    pub fn referent_refers_to_raw(self, target: Option<Self>) -> Result<bool> {
        let Some(class) = self.class_ref() else {
            return Err(InvalidValueType("Expected Reference instance".to_owned()));
        };
        let slot = class.java_reference_field_slot(JavaReferenceField::Referent)?;
        let (byte_offset, _) = class.field_byte_offset(slot)?;
        let candidate = target.map_or(std::ptr::null_mut(), |o| o.header);
        // SAFETY: `byte_offset` is `Reference.referent` inside live rooted `self.header`.
        Ok(unsafe {
            self.collector
                .refers_to_barrier(self.header, byte_offset as usize, candidate)
        })
    }

    /// Promotes this borrowed reference into an owning rooted [`GcObject`].
    #[inline]
    #[must_use]
    pub fn to_rooted(self) -> GcObject {
        GcObject::from_live_header_rooted(self.collector, self.header)
    }
}

/// Borrowed JVM argument cell passed to fast synchronous intrinsics with zero allocation or
/// global-root churn.
#[derive(Clone, Copy, Debug)]
pub enum BorrowedValue<'a> {
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    Object(Option<BorrowedObject<'a>>),
}

impl<'a> BorrowedValue<'a> {
    /// Borrows an owning [`Value`] without cloning `GcObject`.
    #[inline]
    #[must_use]
    pub fn from_value(value: &'a Value) -> Self {
        match value {
            Value::Int(v) => Self::Int(*v),
            Value::Long(v) => Self::Long(*v),
            Value::Float(v) => Self::Float(*v),
            Value::Double(v) => Self::Double(*v),
            Value::Object(obj) => Self::Object(obj.as_ref().map(BorrowedObject::from_gc_object)),
            Value::Unused => Self::Int(0),
        }
    }

    /// Extracts an `int` argument if this cell holds `Int`.
    #[inline]
    #[must_use]
    pub const fn as_int(self) -> Option<i32> {
        match self {
            Self::Int(v) => Some(v),
            _ => None,
        }
    }

    /// Extracts a `long` argument if this cell holds `Long`.
    #[inline]
    #[must_use]
    pub const fn as_long(self) -> Option<i64> {
        match self {
            Self::Long(v) => Some(v),
            _ => None,
        }
    }

    /// Extracts a `float` argument if this cell holds `Float`.
    #[inline]
    #[must_use]
    pub const fn as_float(self) -> Option<f32> {
        match self {
            Self::Float(v) => Some(v),
            _ => None,
        }
    }

    /// Extracts a `double` argument if this cell holds `Double`.
    #[inline]
    #[must_use]
    pub const fn as_double(self) -> Option<f64> {
        match self {
            Self::Double(v) => Some(v),
            _ => None,
        }
    }

    /// Extracts an optional borrowed object reference if this cell holds `Object`.
    #[inline]
    #[must_use]
    pub const fn as_object(self) -> Option<Option<BorrowedObject<'a>>> {
        match self {
            Self::Object(obj) => Some(obj),
            _ => None,
        }
    }
}

/// Permanently VM-rooted [`GcObject`] wrapper (e.g., cached primitive-array `java.lang.Class`
/// mirrors) that can be returned as a zero-overhead [`BorrowedReturn`] without re-rooting.
#[derive(Debug)]
pub struct PinnedGcObject(GcObject);

impl PinnedGcObject {
    /// Wraps a rooted [`GcObject`] destined to stay pinned in a VM-lifetime slot (e.g. `OnceLock`).
    #[inline]
    #[must_use]
    pub const fn new(object: GcObject) -> Self {
        Self(object)
    }

    /// Returns a zero-refcount [`BorrowedReturn`] pointing to this pinned object's header.
    #[inline]
    #[must_use]
    pub fn as_borrowed_return(&self) -> BorrowedReturn {
        BorrowedReturn::PinnedHeader(self.0.header)
    }

    /// Returns a rooted clone for callers requiring an owning [`GcObject`].
    #[inline]
    #[must_use]
    pub fn to_gc_object(&self) -> GcObject {
        self.0.clone()
    }
}

/// Return payload of a fast borrowed-reference synchronous intrinsic.
#[derive(Debug)]
pub enum BorrowedReturn {
    Void,
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    Null,
    /// Freshly allocated or owning rooted [`GcObject`].
    Object(GcObject),
    /// Header pointer kept permanently rooted by a `Class` or `VM` structure (e.g., `Class` mirror).
    PinnedHeader(*mut ObjectHeader),
}

impl BorrowedReturn {
    /// Encodes this return payload directly into the 64-bit Fast-JIT ABI return word.
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_sign_loss,
        reason = "JVM fast ABI carries signed int/long bits as raw u64 register values"
    )]
    pub fn into_raw_bits(self) -> u64 {
        match self {
            Self::Void | Self::Null => 0,
            Self::Int(v) => i64::from(v) as u64,
            Self::Long(v) => v as u64,
            Self::Float(v) => u64::from(v.to_bits()),
            Self::Double(v) => v.to_bits(),
            Self::Object(obj) => obj.header_ptr() as usize as u64,
            Self::PinnedHeader(hdr) => hdr as usize as u64,
        }
    }

    /// Converts this return payload into an owning `Option<Value>` for interpreter dispatch.
    #[inline]
    #[must_use]
    pub fn into_opt_value(self, gc: &Arc<GarbageCollector>) -> Option<Value> {
        match self {
            Self::Void => None,
            Self::Int(v) => Some(Value::Int(v)),
            Self::Long(v) => Some(Value::Long(v)),
            Self::Float(v) => Some(Value::Float(v)),
            Self::Double(v) => Some(Value::Double(v)),
            Self::Null => Some(Value::Object(None)),
            Self::Object(obj) => Some(Value::Object(Some(obj))),
            Self::PinnedHeader(hdr) => Some(Value::Object(Some(
                GcObject::from_live_header_rooted(gc, hdr),
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Class;
    use ristretto_classfile::{BaseType, ClassFile, ConstantPool};
    use ristretto_gc::TYPE_ID_INT_ARRAY;

    fn make_class(name: &str) -> Result<Arc<Class>> {
        let mut constant_pool = ConstantPool::default();
        let this_class = constant_pool.add_class(name)?;
        let class_file = ClassFile {
            constant_pool,
            this_class,
            ..Default::default()
        };
        Class::from(None, class_file)
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "single comprehensive test exercises every BorrowedObject/Value/Return variant"
    )]
    fn borrowed_object_value_and_return_roundtrips() -> Result<()> {
        let gc = GarbageCollector::new();

        // Primitive arrays + arraycopy success & error paths.
        let src_int = GcObject::try_from_primitive_slice(&gc, TYPE_ID_INT_ARRAY, &[10i32, 20, 30])?;
        let dst_int = GcObject::try_new_primitive_array(&gc, &BaseType::Int, 3)?;
        let long_arr = GcObject::try_new_primitive_array(&gc, &BaseType::Long, 3)?;

        let b_src = BorrowedObject::from_gc_object(&src_int);
        let b_dst = BorrowedObject::from_gc_object(&dst_int);
        let b_long = BorrowedObject::from_gc_object(&long_arr);

        assert!(format!("{b_src:?}").starts_with("BorrowedObject("));
        assert_eq!(b_src.header_ptr(), src_int.header_ptr());
        assert!(b_src.ptr_eq(b_src));
        assert!(!b_src.ptr_eq(b_dst));
        assert_eq!(b_src.type_id(), TYPE_ID_INT_ARRAY);
        assert_eq!(b_src.array_length(), 3);
        let id = b_src.identity();
        assert_eq!(b_src.identity(), id);
        assert!(!b_src.is_reference_array());
        assert!(!b_src.is_object_array_class());
        assert!(b_src.cached_class_mirror_return().is_none());

        // from_heap_ref null & non-null + to_rooted.
        // SAFETY: `src_int` remains rooted for the entire test.
        unsafe {
            assert!(BorrowedObject::from_heap_ref(&gc, HeapRef::NULL).is_none());
            let from_href =
                BorrowedObject::from_heap_ref(&gc, src_int.heap_ref()).expect("non-null heap ref");
            assert!(from_href.ptr_eq(b_src));
            let rooted = from_href.to_rooted();
            assert_eq!(rooted.header_ptr(), src_int.header_ptr());
        }

        // arraycopy_to primitive success & errors (src OOB, dst OOB, mismatched primitive type).
        b_src.arraycopy_to(0, b_dst, 0, 3)?;
        assert_eq!(
            &*dst_int.as_prim_slice::<i32>(TYPE_ID_INT_ARRAY, "int[]")?,
            &[10, 20, 30]
        );
        assert!(b_src.arraycopy_to(2, b_dst, 0, 2).is_err());
        assert!(b_src.arraycopy_to(0, b_dst, 2, 2).is_err());
        assert!(b_src.arraycopy_to(0, b_long, 0, 2).is_err());

        // Reference arrays & plain instance.
        let obj_class = make_class("java/lang/Object")?;
        let obj_arr_class = make_class("[Ljava/lang/Object;")?;
        let str_arr_class = make_class("[Ljava/lang/String;")?;
        let inst = GcObject::try_new_instance(&gc, &obj_class)?;
        let ref_src = GcObject::try_new_reference_array(&gc, &obj_arr_class, 2)?;
        let ref_dst = GcObject::try_new_reference_array(&gc, &obj_arr_class, 2)?;
        let str_arr = GcObject::try_new_reference_array(&gc, &str_arr_class, 2)?;

        let b_inst = BorrowedObject::from_gc_object(&inst);
        let b_ref_src = BorrowedObject::from_gc_object(&ref_src);
        let b_ref_dst = BorrowedObject::from_gc_object(&ref_dst);
        let b_str_arr = BorrowedObject::from_gc_object(&str_arr);

        assert!(!b_inst.is_reference_array());
        assert!(!b_inst.is_object_array_class());
        assert!(b_ref_src.is_reference_array());
        assert!(b_ref_src.is_object_array_class());
        assert!(b_str_arr.is_reference_array());
        assert!(!b_str_arr.is_object_array_class());
        assert!(b_inst.cached_class_mirror_return().is_none());

        // Reference arraycopy success & non-array error.
        b_ref_src.arraycopy_to(0, b_ref_dst, 0, 2)?;
        assert!(b_inst.arraycopy_to(0, b_ref_dst, 0, 0).is_err());

        // BorrowedValue conversions & accessors.
        let v_int = Value::Int(7);
        let v_long = Value::Long(9);
        let v_float = Value::Float(1.5);
        let v_double = Value::Double(2.5);
        let v_obj = Value::Object(Some(inst.clone()));
        let v_null = Value::Object(None);
        let v_unused = Value::Unused;

        let bi = BorrowedValue::from_value(&v_int);
        let bl = BorrowedValue::from_value(&v_long);
        let bf = BorrowedValue::from_value(&v_float);
        let bd = BorrowedValue::from_value(&v_double);
        let bo = BorrowedValue::from_value(&v_obj);
        let bn = BorrowedValue::from_value(&v_null);
        let bu = BorrowedValue::from_value(&v_unused);

        assert_eq!(bi.as_int(), Some(7));
        assert_eq!(bi.as_long(), None);
        assert_eq!(bl.as_long(), Some(9));
        assert_eq!(bl.as_float(), None);
        assert_eq!(bf.as_float(), Some(1.5));
        assert_eq!(bf.as_double(), None);
        assert_eq!(bd.as_double(), Some(2.5));
        assert_eq!(bd.as_int(), None);
        assert!(bo.as_object().flatten().is_some_and(|o| o.ptr_eq(b_inst)));
        assert!(bo.as_int().is_none());
        assert!(matches!(bn.as_object(), Some(None)));
        assert!(bi.as_object().is_none());
        assert_eq!(bu.as_int(), Some(0));

        // PinnedGcObject + BorrowedReturn conversions.
        let pinned = PinnedGcObject::new(inst.clone());
        assert_eq!(pinned.to_gc_object().header_ptr(), inst.header_ptr());
        let pinned_ret = pinned.as_borrowed_return();
        assert_eq!(
            pinned_ret.into_raw_bits(),
            inst.header_ptr() as usize as u64
        );

        assert_eq!(BorrowedReturn::Void.into_raw_bits(), 0);
        assert_eq!(BorrowedReturn::Null.into_raw_bits(), 0);
        assert_eq!(BorrowedReturn::Int(-1).into_raw_bits(), u64::MAX);
        assert_eq!(BorrowedReturn::Long(42).into_raw_bits(), 42);
        assert_eq!(
            BorrowedReturn::Float(1.5).into_raw_bits(),
            u64::from(1.5f32.to_bits())
        );
        assert_eq!(
            BorrowedReturn::Double(2.5).into_raw_bits(),
            2.5f64.to_bits()
        );
        assert_eq!(
            BorrowedReturn::Object(inst.clone()).into_raw_bits(),
            inst.header_ptr() as usize as u64
        );

        assert!(BorrowedReturn::Void.into_opt_value(&gc).is_none());
        assert_eq!(
            BorrowedReturn::Int(5).into_opt_value(&gc),
            Some(Value::Int(5))
        );
        assert_eq!(
            BorrowedReturn::Long(6).into_opt_value(&gc),
            Some(Value::Long(6))
        );
        assert_eq!(
            BorrowedReturn::Float(1.25).into_opt_value(&gc),
            Some(Value::Float(1.25))
        );
        assert_eq!(
            BorrowedReturn::Double(2.25).into_opt_value(&gc),
            Some(Value::Double(2.25))
        );
        assert_eq!(
            BorrowedReturn::Null.into_opt_value(&gc),
            Some(Value::Object(None))
        );
        assert!(matches!(
            BorrowedReturn::Object(inst.clone()).into_opt_value(&gc),
            Some(Value::Object(Some(_)))
        ));
        assert!(matches!(
            pinned.as_borrowed_return().into_opt_value(&gc),
            Some(Value::Object(Some(_)))
        ));

        Ok(())
    }
}
