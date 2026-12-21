use super::exceptions::record_error;
use super::{
    arc_owner_from_ptr, ctx_and_vm, decode_field_bits, encode_opt_value, flat_kind_to_fast,
    guard_ffi, run_async_gc_safe_coop,
};
use crate::Error::InternalError;
use crate::JavaError::{ClassCastException, NullPointerException};
use crate::instruction::{
    is_instance_of, resolve_reference_constant_in_class_file, resolve_symbolic_class,
    store_reference_array,
};
use ristretto_classfile::{ClassAccessFlags, ClassFile, FieldType};
use ristretto_classloader::gc_object::{flat_header_class_ref, primitive_array_class_name};
use ristretto_classloader::{Class, FlatReference, GcObject, Value};
use ristretto_gc::{GarbageCollector, HeapRef, ObjectHeader, TYPE_ID_DOUBLE_ARRAY};
use ristretto_jit::fast::{
    AastoreIc, FastIcTable, FastJitContext, FieldIc, LdcIc, StaticIc, TypeCheckIc,
};
use ristretto_types::try_is_assignable_from_sync;
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn pre_root_field_value_if_ref(
    gc: &Arc<GarbageCollector>,
    caller_cf: &ClassFile<'_>,
    cp_idx: i32,
    val_bits: i64,
) -> Option<GcObject> {
    let idx = u16::try_from(cp_idx).ok()?;
    let (_, nat_idx) = caller_cf.constant_pool.try_get_field_ref(idx).ok()?;
    let (_, desc_idx) = caller_cf
        .constant_pool
        .try_get_name_and_type(*nat_idx)
        .ok()?;
    let desc = caller_cf.constant_pool.try_get_utf8(*desc_idx).ok()?;
    if matches!(desc.as_bytes().first(), Some(b'L' | b'[')) {
        GcObject::from_heap_ref_rooted(gc, HeapRef(val_bits as usize as *mut ObjectHeader))
    } else {
        None
    }
}

pub(super) extern "C" fn jit_fast_getfield_slow(
    ctx: *mut FastJitContext,
    bci: i32,
    class_ptr: *const u8,
    cp_idx: i32,
    obj: i64,
    ic_ptr: *const FieldIc,
    ic_table_ptr: *const FastIcTable,
) -> i64 {
    guard_ffi(
        ctx,
        "jit_fast_getfield_slow",
        std::panic::AssertUnwindSafe(|| {
            // SAFETY: JIT passes the live `FastJitContext` pinned on the stack of `execute_fast`.
            let (jit_ctx, vm_ctx) = unsafe { ctx_and_vm(ctx) };
            // SAFETY: `class_ptr` is an `Arc<CompiledClassOwner>` pointer retained by the compiled function's IC table.
            let owner = unsafe { arc_owner_from_ptr(class_ptr) };
            let caller_class = owner.class.clone();
            let caller_cf = owner.class_file.clone();
            // SAFETY: `ic_ptr` points to a pinned `FieldIc` owned by the compiled function's IC table.
            let ic = unsafe { &*ic_ptr };
            // SAFETY: `ic_table_ptr` points to the compiled function's pinned `FastIcTable`.
            let ic_table = unsafe { &*ic_table_ptr };
            let thread = vm_ctx.thread.clone();
            let gc = vm_ctx.gc.clone();
            let obj_rooted =
                GcObject::from_heap_ref_rooted(&gc, HeapRef(obj as usize as *mut ObjectHeader));

            let Some(res) = run_async_gc_safe_coop(
                jit_ctx,
                vm_ctx,
                async move {
                    let cp_index = u16::try_from(cp_idx)?;
                    let vm = thread.vm()?;
                    let field_refs = vm
                        .field_ref_cache()
                        .for_class_file(&caller_class, Some(&caller_cf));
                    let Some(entry) = field_refs.get(cp_index) else {
                        return Err(
                            ristretto_classfile::Error::InvalidConstantPoolIndex(cp_index).into(),
                        );
                    };
                    let resolved = crate::field_ref_cache::resolve_field_reference_in_class_file(
                        &thread,
                        &caller_class,
                        &caller_cf,
                        entry,
                        cp_index,
                    )
                    .await?;
                    resolved.check_kind(false)?;
                    let Some(owner) = obj_rooted else {
                        return Err(NullPointerException(None).into());
                    };
                    let guard = owner.as_reference()?;
                    let FlatReference::Object(view) = &guard else {
                        return Err(InternalError("getfield: expected object".to_owned()));
                    };
                    let val = resolved.get(view)?;
                    Ok::<_, crate::Error>((resolved, val))
                },
                |(_, val)| Some(val),
            ) else {
                return 0;
            };

            let (resolved, val) = match res {
                Ok(pair) => pair,
                Err(err) => {
                    record_error(jit_ctx, vm_ctx, bci, err);
                    return 0;
                }
            };

            if ic.state.load(Ordering::Acquire) == FieldIc::UNRESOLVED
                && let Some((byte_offset, kind, is_volatile, is_referent)) =
                    resolved.raw_instance_layout()
            {
                if !resolved.has_protected_receiver() && !is_referent {
                    ic_table.retain_owner(resolved.declaring_class.clone());
                    ic.byte_offset.store(byte_offset, Ordering::Relaxed);
                    ic.field_kind
                        .store(flat_kind_to_fast(kind) as u32, Ordering::Relaxed);
                    let st = if is_volatile {
                        FieldIc::READY_VOLATILE
                    } else {
                        FieldIc::READY
                    };
                    ic.state.store(st, Ordering::Release);
                } else {
                    ic.state.store(FieldIc::ALWAYS_SLOW, Ordering::Release);
                }
            }

            encode_opt_value(Some(val), Some(resolved.field_type())) as i64
        }),
    )
}

pub(super) extern "C" fn jit_fast_putfield_slow(
    ctx: *mut FastJitContext,
    bci: i32,
    class_ptr: *const u8,
    cp_idx: i32,
    obj: i64,
    val_bits: i64,
    ic_ptr: *const FieldIc,
    ic_table_ptr: *const FastIcTable,
) {
    guard_ffi(
        ctx,
        "jit_fast_putfield_slow",
        std::panic::AssertUnwindSafe(|| {
            // SAFETY: JIT passes the live `FastJitContext` pinned on the stack of `execute_fast`.
            let (jit_ctx, vm_ctx) = unsafe { ctx_and_vm(ctx) };
            // SAFETY: `class_ptr` is an `Arc<CompiledClassOwner>` pointer retained by the compiled function's IC table.
            let owner = unsafe { arc_owner_from_ptr(class_ptr) };
            let caller_class = owner.class.clone();
            let caller_cf = owner.class_file.clone();
            // SAFETY: `ic_ptr` points to a pinned `FieldIc` owned by the compiled function's IC table.
            let ic = unsafe { &*ic_ptr };
            // SAFETY: `ic_table_ptr` points to the compiled function's pinned `FastIcTable`.
            let ic_table = unsafe { &*ic_table_ptr };
            let thread = vm_ctx.thread.clone();
            let gc = vm_ctx.gc.clone();
            let method_hint = if (bci & (1 << 30)) != 0 {
                Some("<init>")
            } else if (bci & (1 << 29)) != 0 {
                Some("<clinit>")
            } else {
                Some("")
            };
            let obj_rooted =
                GcObject::from_heap_ref_rooted(&gc, HeapRef(obj as usize as *mut ObjectHeader));
            let val_rooted = pre_root_field_value_if_ref(&gc, &caller_cf, cp_idx, val_bits);

            let Some(res) = run_async_gc_safe_coop(
                jit_ctx,
                vm_ctx,
                async move {
                    let cp_index = u16::try_from(cp_idx)?;
                    let vm = thread.vm()?;
                    let field_refs = vm
                        .field_ref_cache()
                        .for_class_file(&caller_class, Some(&caller_cf));
                    let Some(entry) = field_refs.get(cp_index) else {
                        return Err(
                            ristretto_classfile::Error::InvalidConstantPoolIndex(cp_index).into(),
                        );
                    };
                    let resolved = crate::field_ref_cache::resolve_field_reference_in_class_file(
                        &thread,
                        &caller_class,
                        &caller_cf,
                        entry,
                        cp_index,
                    )
                    .await?;
                    resolved.check_kind(false)?;
                    resolved.check_write_from(&caller_class, method_hint)?;
                    let Some(owner) = obj_rooted else {
                        return Err(NullPointerException(None).into());
                    };
                    let value = match resolved.field_type() {
                        FieldType::Object(_) | FieldType::Array(_) => Value::Object(val_rooted),
                        ft @ FieldType::Base(_) => decode_field_bits(&gc, ft, val_bits),
                    };
                    let mut guard = owner.as_reference_mut()?;
                    resolved.put(&mut guard, value)?;
                    Ok::<_, crate::Error>(resolved)
                },
                |_| None,
            ) else {
                return;
            };

            let resolved = match res {
                Ok(r) => r,
                Err(err) => {
                    record_error(jit_ctx, vm_ctx, bci, err);
                    return;
                }
            };

            if ic.state.load(Ordering::Acquire) == FieldIc::UNRESOLVED
                && let Some((byte_offset, kind, is_volatile, is_referent)) =
                    resolved.raw_instance_layout()
            {
                if !resolved.has_protected_receiver() && !is_referent {
                    ic_table.retain_owner(resolved.declaring_class.clone());
                    ic.byte_offset.store(byte_offset, Ordering::Relaxed);
                    ic.field_kind
                        .store(flat_kind_to_fast(kind) as u32, Ordering::Relaxed);
                    let st = if is_volatile {
                        FieldIc::READY_VOLATILE
                    } else {
                        FieldIc::READY
                    };
                    ic.state.store(st, Ordering::Release);
                } else {
                    ic.state.store(FieldIc::ALWAYS_SLOW, Ordering::Release);
                }
            }
        }),
    );
}

pub(super) extern "C" fn jit_fast_getstatic_slow(
    ctx: *mut FastJitContext,
    bci: i32,
    class_ptr: *const u8,
    cp_idx: i32,
    ic_ptr: *const StaticIc,
    ic_table_ptr: *const FastIcTable,
) -> i64 {
    guard_ffi(
        ctx,
        "jit_fast_getstatic_slow",
        std::panic::AssertUnwindSafe(|| {
            // SAFETY: JIT passes the live `FastJitContext` pinned on the stack of `execute_fast`.
            let (jit_ctx, vm_ctx) = unsafe { ctx_and_vm(ctx) };
            // SAFETY: `class_ptr` is an `Arc<CompiledClassOwner>` pointer retained by the compiled function's IC table.
            let owner = unsafe { arc_owner_from_ptr(class_ptr) };
            let caller_class = owner.class.clone();
            let caller_cf = owner.class_file.clone();
            // SAFETY: `ic_ptr` points to a pinned `StaticIc` owned by the compiled function's IC table.
            let ic = unsafe { &*ic_ptr };
            // SAFETY: `ic_table_ptr` points to the compiled function's pinned `FastIcTable`.
            let ic_table = unsafe { &*ic_table_ptr };
            let thread = vm_ctx.thread.clone();

            let Some(res) = run_async_gc_safe_coop(
                jit_ctx,
                vm_ctx,
                async move {
                    let cp_index = u16::try_from(cp_idx)?;
                    let vm = thread.vm()?;
                    let field_refs = vm
                        .field_ref_cache()
                        .for_class_file(&caller_class, Some(&caller_cf));
                    let Some(entry) = field_refs.get(cp_index) else {
                        return Err(
                            ristretto_classfile::Error::InvalidConstantPoolIndex(cp_index).into(),
                        );
                    };
                    let resolved = crate::field_ref_cache::resolve_field_reference_in_class_file(
                        &thread,
                        &caller_class,
                        &caller_cf,
                        entry,
                        cp_index,
                    )
                    .await?;
                    resolved.check_kind(true)?;
                    if !resolved.declaring_class.is_initialized()? {
                        thread.initialize_class(&resolved.declaring_class).await?;
                    }
                    let val = resolved.get_static()?;
                    Ok::<_, crate::Error>((resolved, val))
                },
                |(_, val)| Some(val),
            ) else {
                return 0;
            };

            let (resolved, val) = match res {
                Ok(pair) => pair,
                Err(err) => {
                    record_error(jit_ctx, vm_ctx, bci, err);
                    return 0;
                }
            };

            if ic.state.load(Ordering::Acquire) == StaticIc::UNRESOLVED
                && matches!(resolved.declaring_class.is_initialized(), Ok(true))
                && let Some(storage) = resolved.static_storage_arc()
            {
                let cell_ptr = storage.raw_cell_ptr() as usize;
                ic_table.retain_owner(storage);
                ic_table.retain_owner(resolved.declaring_class.clone());
                ic.volatile
                    .store(u32::from(resolved.is_volatile()), Ordering::Relaxed);
                ic.cell_ptr.store(cell_ptr, Ordering::Relaxed);
                ic.state.store(StaticIc::READY, Ordering::Release);
            }

            encode_opt_value(Some(val), Some(resolved.field_type())) as i64
        }),
    )
}

pub(super) extern "C" fn jit_fast_putstatic_slow(
    ctx: *mut FastJitContext,
    bci: i32,
    class_ptr: *const u8,
    cp_idx: i32,
    val_bits: i64,
    ic_ptr: *const StaticIc,
    ic_table_ptr: *const FastIcTable,
) {
    guard_ffi(
        ctx,
        "jit_fast_putstatic_slow",
        std::panic::AssertUnwindSafe(|| {
            // SAFETY: JIT passes the live `FastJitContext` pinned on the stack of `execute_fast`.
            let (jit_ctx, vm_ctx) = unsafe { ctx_and_vm(ctx) };
            // SAFETY: `class_ptr` is an `Arc<CompiledClassOwner>` pointer retained by the compiled function's IC table.
            let owner = unsafe { arc_owner_from_ptr(class_ptr) };
            let caller_class = owner.class.clone();
            let caller_cf = owner.class_file.clone();
            // SAFETY: `ic_ptr` points to a pinned `StaticIc` owned by the compiled function's IC table.
            let ic = unsafe { &*ic_ptr };
            // SAFETY: `ic_table_ptr` points to the compiled function's pinned `FastIcTable`.
            let ic_table = unsafe { &*ic_table_ptr };
            let thread = vm_ctx.thread.clone();
            let gc = vm_ctx.gc.clone();
            let method_hint = if (bci & (1 << 30)) != 0 {
                Some("<init>")
            } else if (bci & (1 << 29)) != 0 {
                Some("<clinit>")
            } else {
                Some("")
            };

            let val_rooted = pre_root_field_value_if_ref(&gc, &caller_cf, cp_idx, val_bits);

            let Some(res) = run_async_gc_safe_coop(
                jit_ctx,
                vm_ctx,
                async move {
                    let cp_index = u16::try_from(cp_idx)?;
                    let vm = thread.vm()?;
                    let field_refs = vm
                        .field_ref_cache()
                        .for_class_file(&caller_class, Some(&caller_cf));
                    let Some(entry) = field_refs.get(cp_index) else {
                        return Err(
                            ristretto_classfile::Error::InvalidConstantPoolIndex(cp_index).into(),
                        );
                    };
                    let resolved = crate::field_ref_cache::resolve_field_reference_in_class_file(
                        &thread,
                        &caller_class,
                        &caller_cf,
                        entry,
                        cp_index,
                    )
                    .await?;
                    resolved.check_kind(true)?;
                    resolved.check_write_from(&caller_class, method_hint)?;
                    if !resolved.declaring_class.is_initialized()? {
                        thread.initialize_class(&resolved.declaring_class).await?;
                    }
                    let value = match resolved.field_type() {
                        FieldType::Object(_) | FieldType::Array(_) => Value::Object(val_rooted),
                        ft @ FieldType::Base(_) => decode_field_bits(&gc, ft, val_bits),
                    };
                    resolved.put_static(value)?;
                    Ok::<_, crate::Error>(resolved)
                },
                |_| None,
            ) else {
                return;
            };

            let resolved = match res {
                Ok(r) => r,
                Err(err) => {
                    record_error(jit_ctx, vm_ctx, bci, err);
                    return;
                }
            };

            if ic.state.load(Ordering::Acquire) == StaticIc::UNRESOLVED
                && matches!(resolved.declaring_class.is_initialized(), Ok(true))
                && let Some(storage) = resolved.static_storage_arc()
            {
                let cell_ptr = storage.raw_cell_ptr() as usize;
                ic_table.retain_owner(storage);
                ic_table.retain_owner(resolved.declaring_class.clone());
                ic.volatile
                    .store(u32::from(resolved.is_volatile()), Ordering::Relaxed);
                ic.cell_ptr.store(cell_ptr, Ordering::Relaxed);
                ic.state.store(StaticIc::READY, Ordering::Release);
            }
        }),
    );
}

pub(super) extern "C" fn jit_fast_aastore_slow(
    ctx: *mut FastJitContext,
    bci: i32,
    arr: i64,
    index: i32,
    val: i64,
    ic_ptr: *const AastoreIc,
) {
    guard_ffi(
        ctx,
        "jit_fast_aastore_slow",
        std::panic::AssertUnwindSafe(|| {
            // SAFETY: JIT passes the live `FastJitContext` pinned on the stack of `execute_fast`.
            let (jit_ctx, vm_ctx) = unsafe { ctx_and_vm(ctx) };
            let gc = vm_ctx.gc.clone();
            let arr_ptr = arr as usize as *mut ObjectHeader;
            let val_ptr = val as usize as *mut ObjectHeader;
            let Some(arr_obj) = GcObject::from_heap_ref_rooted(&gc, HeapRef(arr_ptr)) else {
                record_error(jit_ctx, vm_ctx, bci, NullPointerException(None).into());
                return;
            };
            let arr_tid = arr_obj.type_id();
            let val_obj = GcObject::from_heap_ref_rooted(&gc, HeapRef(val_ptr));
            let val_tid = val_obj.as_ref().map_or(0, GcObject::type_id);
            let thread = vm_ctx.thread.clone();
            let Some(res) = run_async_gc_safe_coop(
                jit_ctx,
                vm_ctx,
                async move { store_reference_array(&thread, &arr_obj, index, val_obj).await },
                |()| None,
            ) else {
                return;
            };
            match res {
                Ok(()) => {
                    if val_tid != 0 && !ic_ptr.is_null() {
                        // SAFETY: `ic_ptr` points to a pinned `AastoreIc` in the caller's `FastIcTable`.
                        unsafe {
                            (*ic_ptr).record_valid_pair(arr_tid, val_tid);
                        }
                    }
                }
                Err(err) => {
                    record_error(jit_ctx, vm_ctx, bci, err);
                }
            }
        }),
    );
}

/// Attempts a zero-async, zero-rooting subtype check against a resolved [`TypeCheckIc`] target.
///
/// # Safety
/// `header` must be a non-null live flat `ObjectHeader` rooted by the caller's `FastShadowFrame`,
/// and `ic.target_class_ptr` (when non-zero) must point to a `Class` retained in `FastIcTable::owners`.
#[inline]
unsafe fn try_type_check_ic_sync(
    gc: &GarbageCollector,
    ic: &TypeCheckIc,
    header: *mut ObjectHeader,
    obj_tid: u32,
) -> Option<bool> {
    let target_ptr = ic.target_class_ptr.load(Ordering::Acquire);
    if target_ptr == 0 {
        return None;
    }
    // SAFETY: `target_class_ptr` is published only after retaining `Arc<Class>` in `ic_table.owners`.
    let target = unsafe { &*(target_ptr as *const Class) };
    if obj_tid <= TYPE_ID_DOUBLE_ARRAY {
        let prim_name = primitive_array_class_name(obj_tid)?;
        let tname = target.name();
        return Some(
            tname == prim_name
                || matches!(
                    tname,
                    "java/lang/Object" | "java/lang/Cloneable" | "java/io/Serializable"
                ),
        );
    }
    // SAFETY: `header` is live and rooted by caller's `FastShadowFrame`.
    let obj_class = unsafe { flat_header_class_ref(gc, header) }?;
    try_is_assignable_from_sync(target, obj_class)
}

pub(super) extern "C" fn jit_fast_checkcast_slow(
    ctx: *mut FastJitContext,
    bci: i32,
    class_ptr: *const u8,
    cp_idx: i32,
    obj: i64,
    ic_ptr: *const TypeCheckIc,
    ic_table_ptr: *const FastIcTable,
) {
    let header = obj as usize as *mut ObjectHeader;
    if header.is_null() {
        return;
    }
    let profile_start = crate::perf_profile::is_enabled().then(std::time::Instant::now);
    // SAFETY: JIT passes the live `FastJitContext` pinned on the stack of `execute_fast`,
    // `ic_ptr` is a pinned `TypeCheckIc` in `FastIcTable`, and `header` is rooted.
    let (_, vm_ctx) = unsafe { ctx_and_vm(ctx) };
    let ic = unsafe { &*ic_ptr };
    let obj_tid = unsafe { (&*header).type_id };

    // Lock-free, zero-`catch_unwind`, zero-async fast path when `TypeCheckIc` is already resolved.
    if unsafe { try_type_check_ic_sync(vm_ctx.gc, ic, header, obj_tid) } == Some(true) {
        if obj_tid != 0 && obj_tid != ic.target_type_id.load(Ordering::Relaxed) {
            ic.record_positive_tid(obj_tid);
        }
        if let Some(started) = profile_start {
            let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            crate::perf_profile::record_ffi_helper("jit_fast_checkcast_slow", ns);
        }
        return;
    }

    guard_ffi(
        ctx,
        "jit_fast_checkcast_slow",
        std::panic::AssertUnwindSafe(|| {
            // SAFETY: JIT passes the live `FastJitContext` pinned on the stack of `execute_fast`.
            let (jit_ctx, vm_ctx) = unsafe { ctx_and_vm(ctx) };
            // SAFETY: `ic_ptr` points to a pinned `TypeCheckIc` owned by the compiled function's IC table.
            let ic = unsafe { &*ic_ptr };

            let gc = vm_ctx.gc.clone();
            let Some(obj_rooted) = GcObject::from_heap_ref_rooted(&gc, HeapRef(header)) else {
                return;
            };
            // SAFETY: `class_ptr` is an `Arc<CompiledClassOwner>` pointer retained by the compiled function's IC table.
            let owner = unsafe { arc_owner_from_ptr(class_ptr) };
            let caller_class = owner.class.clone();
            let caller_cf = owner.class_file.clone();
            // SAFETY: `ic_table_ptr` points to the compiled function's pinned `FastIcTable`.
            let ic_table = unsafe { &*ic_table_ptr };
            let obj_for_coop = obj_rooted.clone();
            let thread = vm_ctx.thread.clone();
            let caller_class_for_async = caller_class.clone();
            let Some(res) = run_async_gc_safe_coop(
                jit_ctx,
                vm_ctx,
                async move {
                    let cp_index = u16::try_from(cp_idx)?;
                    let class_name = caller_cf.constant_pool.try_get_class(cp_index)?;
                    let target =
                        resolve_symbolic_class(&thread, &caller_class_for_async, class_name)
                            .await?;
                    let ok = is_instance_of(&thread, &obj_rooted, &target).await?;
                    if !ok {
                        let source_class_name = obj_rooted.class_name()?.replace('/', ".");
                        let target_class_name = class_name.to_rust_string().replace('/', ".");
                        return Err(ClassCastException {
                            source_class_name,
                            target_class_name,
                        }
                        .into());
                    }
                    Ok::<_, crate::Error>(target)
                },
                move |_| Some(Value::Object(Some(obj_for_coop))),
            ) else {
                return;
            };
            match res {
                Ok(target) => {
                    populate_type_check_ic(ic, ic_table, &caller_class, &target, &gc);
                    if obj_tid != 0 && obj_tid != ic.target_type_id.load(Ordering::Relaxed) {
                        ic.record_positive_tid(obj_tid);
                    }
                }
                Err(err) => {
                    record_error(jit_ctx, vm_ctx, bci, err);
                }
            }
        }),
    );
}

pub(super) extern "C" fn jit_fast_instanceof_slow(
    ctx: *mut FastJitContext,
    bci: i32,
    class_ptr: *const u8,
    cp_idx: i32,
    obj: i64,
    ic_ptr: *const TypeCheckIc,
    ic_table_ptr: *const FastIcTable,
) -> i32 {
    let header = obj as usize as *mut ObjectHeader;
    if header.is_null() {
        return 0;
    }
    let profile_start = crate::perf_profile::is_enabled().then(std::time::Instant::now);
    // SAFETY: JIT passes the live `FastJitContext` pinned on the stack of `execute_fast`,
    // `ic_ptr` is a pinned `TypeCheckIc` in `FastIcTable`, and `header` is rooted.
    let (_, vm_ctx) = unsafe { ctx_and_vm(ctx) };
    let ic = unsafe { &*ic_ptr };
    let obj_tid = unsafe { (&*header).type_id };

    // Lock-free, zero-`catch_unwind`, zero-async fast paths when `TypeCheckIc` is already resolved:
    // 1. Check negative `type_id` cache (~5 ns).
    // 2. Run synchronous hierarchy check against `target_class_ptr` and populate `pos_tids`/`neg_tids`.
    if ic.state.load(Ordering::Acquire) != TypeCheckIc::UNRESOLVED {
        if ic.has_negative_tid(obj_tid) {
            if let Some(started) = profile_start {
                let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                crate::perf_profile::record_ffi_helper("jit_fast_instanceof_slow", ns);
            }
            return 0;
        }
        if let Some(ok) = unsafe { try_type_check_ic_sync(vm_ctx.gc, ic, header, obj_tid) } {
            let res = if ok {
                if obj_tid != 0 && obj_tid != ic.target_type_id.load(Ordering::Relaxed) {
                    ic.record_positive_tid(obj_tid);
                }
                1
            } else {
                ic.record_negative_tid(obj_tid);
                0
            };
            if let Some(started) = profile_start {
                let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                crate::perf_profile::record_ffi_helper("jit_fast_instanceof_slow", ns);
            }
            return res;
        }
    }

    guard_ffi(
        ctx,
        "jit_fast_instanceof_slow",
        std::panic::AssertUnwindSafe(|| {
            // SAFETY: JIT passes the live `FastJitContext` pinned on the stack of `execute_fast`.
            let (jit_ctx, vm_ctx) = unsafe { ctx_and_vm(ctx) };
            // SAFETY: `ic_ptr` points to a pinned `TypeCheckIc` owned by the compiled function's IC table.
            let ic = unsafe { &*ic_ptr };

            let gc = vm_ctx.gc.clone();
            let Some(obj_rooted) = GcObject::from_heap_ref_rooted(&gc, HeapRef(header)) else {
                return 0;
            };
            // SAFETY: `class_ptr` is an `Arc<CompiledClassOwner>` pointer retained by the compiled function's IC table.
            let owner = unsafe { arc_owner_from_ptr(class_ptr) };
            let caller_class = owner.class.clone();
            let caller_cf = owner.class_file.clone();
            // SAFETY: `ic_table_ptr` points to the compiled function's pinned `FastIcTable`.
            let ic_table = unsafe { &*ic_table_ptr };
            let thread = vm_ctx.thread.clone();
            let caller_class_for_async = caller_class.clone();
            let Some(res) = run_async_gc_safe_coop(
                jit_ctx,
                vm_ctx,
                async move {
                    let cp_index = u16::try_from(cp_idx)?;
                    let class_name = caller_cf.constant_pool.try_get_class(cp_index)?;
                    let target =
                        resolve_symbolic_class(&thread, &caller_class_for_async, class_name)
                            .await?;
                    let ok = is_instance_of(&thread, &obj_rooted, &target).await?;
                    Ok::<_, crate::Error>((target, ok))
                },
                |(_, ok)| Some(Value::Int(i32::from(ok))),
            ) else {
                return 0;
            };
            match res {
                Ok((target, ok)) => {
                    populate_type_check_ic(ic, ic_table, &caller_class, &target, &gc);
                    if ok {
                        if obj_tid != 0 && obj_tid != ic.target_type_id.load(Ordering::Relaxed) {
                            ic.record_positive_tid(obj_tid);
                        }
                    } else {
                        ic.record_negative_tid(obj_tid);
                    }
                    i32::from(ok)
                }
                Err(err) => {
                    record_error(jit_ctx, vm_ctx, bci, err);
                    0
                }
            }
        }),
    )
}

fn populate_type_check_ic(
    ic: &TypeCheckIc,
    ic_table: &FastIcTable,
    caller_class: &Arc<Class>,
    target: &Arc<Class>,
    gc: &GarbageCollector,
) {
    if ic.state.load(Ordering::Acquire) != TypeCheckIc::UNRESOLVED {
        return;
    }
    let can_retain_target = caller_class.is_unloadable() || !target.is_unloadable();
    if can_retain_target && ic.target_class_ptr.load(Ordering::Acquire) == 0 {
        ic_table.retain_owner(target.clone());
        ic.target_class_ptr
            .store(Arc::as_ptr(target) as usize, Ordering::Release);
    }
    if target.name() == "java/lang/Object" {
        ic.state.store(TypeCheckIc::ANY_OBJECT, Ordering::Release);
    } else if target.is_array()
        && matches!(
            target.name(),
            "[Z" | "[B" | "[C" | "[S" | "[I" | "[J" | "[F" | "[D"
        )
    {
        if let Ok(tid) = target.gc_type_id(gc) {
            ic.target_type_id.store(tid, Ordering::Relaxed);
            ic.state
                .store(TypeCheckIc::EXACT_IFF_PRIM_ARRAY, Ordering::Release);
        }
    } else if !target.is_interface()
        && !target
            .class_file()
            .access_flags
            .contains(ClassAccessFlags::ABSTRACT)
        && let Ok(tid) = target.gc_type_id(gc)
    {
        if can_retain_target {
            ic_table.retain_owner(target.clone());
        }
        ic.target_type_id.store(tid, Ordering::Relaxed);
        let state = if !target.is_array()
            && target
                .class_file()
                .access_flags
                .contains(ClassAccessFlags::FINAL)
        {
            TypeCheckIc::EXACT_IFF_FINAL
        } else {
            TypeCheckIc::EXACT_MATCH_ONLY
        };
        ic.state.store(state, Ordering::Release);
    } else {
        // Interface or abstract class: cache verified positive concrete `type_id`s in `pos_tids`.
        ic.state
            .store(TypeCheckIc::SUBTYPE_CACHE, Ordering::Release);
    }
}

pub(super) extern "C" fn jit_fast_ldc_slow(
    ctx: *mut FastJitContext,
    bci: i32,
    class_ptr: *const u8,
    cp_idx: i32,
    ic_ptr: *const LdcIc,
    ic_table_ptr: *const FastIcTable,
) -> i64 {
    guard_ffi(
        ctx,
        "jit_fast_ldc_slow",
        std::panic::AssertUnwindSafe(|| {
            // SAFETY: JIT passes the live `FastJitContext` pinned on the stack of `execute_fast`.
            let (jit_ctx, vm_ctx) = unsafe { ctx_and_vm(ctx) };
            // SAFETY: `class_ptr` is an `Arc<CompiledClassOwner>` pointer retained by the compiled function's IC table.
            let owner = unsafe { arc_owner_from_ptr(class_ptr) };
            let caller_class = owner.class.clone();
            let caller_cf = owner.class_file.clone();
            let thread = vm_ctx.thread.clone();
            let Some(res) = run_async_gc_safe_coop(
                jit_ctx,
                vm_ctx,
                async move {
                    let cp_index = u16::try_from(cp_idx)?;
                    resolve_reference_constant_in_class_file(
                        &thread,
                        &caller_class,
                        &caller_cf,
                        cp_index,
                    )
                    .await
                },
                Some,
            ) else {
                return 0;
            };
            match res {
                Ok(Value::Object(Some(obj))) => {
                    let addr = obj.header_ptr() as usize as u64;
                    if addr != 0 && !ic_ptr.is_null() && !ic_table_ptr.is_null() {
                        // SAFETY: `ic_ptr` and `ic_table_ptr` point to the caller's pinned `FastIcTable`.
                        let (ic, ic_table) = unsafe { (&*ic_ptr, &*ic_table_ptr) };
                        if ic.value.load(Ordering::Acquire) == 0 {
                            ic_table.retain_owner(Arc::new(obj));
                            ic.value.store(addr, Ordering::Release);
                        }
                    }
                    addr as i64
                }
                Ok(_) => 0,
                Err(err) => {
                    record_error(jit_ctx, vm_ctx, bci, err);
                    0
                }
            }
        }),
    )
}
