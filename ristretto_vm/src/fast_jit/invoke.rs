use super::exceptions::record_error;
use super::{
    arc_method_from_ptr, arc_owner_from_ptr, ctx_and_vm, decode_field_bits, encode_opt_value,
    field_type_to_fast_kind, guard_ffi, refresh_vector_type_ids, run_async_gc_safe_coop_then,
    with_fast_jit_stack,
};
use crate::Error::InternalError;
use crate::boot_profile::InvokeSlowReason;
use crate::instruction::method_resolver::resolve_method_ref_for_class_file;
use crate::instruction::{select_interface_target_for_thread, select_virtual_target_for_thread};
use crate::intrinsic_methods::IntrinsicMethod;
use crate::method_ref_cache::InvokeKind;
use ristretto_classfile::{BaseType, ClassAccessFlags, FieldType, JavaStr, MethodAccessFlags};
use ristretto_classloader::gc_object::{
    flat_header_class_ref, flat_heap_ref_class_name, primitive_array_class_name,
};
use ristretto_classloader::{Class, GcObject, Method, Value};
use ristretto_gc::{HeapRef, ObjectHeader, TYPE_ID_DOUBLE_ARRAY};
use ristretto_jit::fast::{
    CallIc, CallIcTarget, FAST_INVOKE_INTERFACE, FAST_INVOKE_SPECIAL, FAST_INVOKE_STATIC,
    FAST_INVOKE_VIRTUAL, FastFunction, FastIcTable, FastJitContext, MhSiteFastEntry,
    VarHandleFastEntry, header_bits,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Minimum fast-site hits before lazily compiling a native `MethodHandle.invokeExact` MhPlan
/// trampoline. Most plans are executed only a handful of times; compiling all of them increased
/// startup time. The environment overrides exist for A/B tuning.
fn mh_native_min_hits() -> u32 {
    static MIN_HITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MIN_HITS.get_or_init(|| {
        std::env::var("RISTRETTO_MH_NATIVE_MIN_HITS")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(64)
    })
}

fn mh_native_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| std::env::var_os("RISTRETTO_DISABLE_MH_NATIVE").is_some())
}

#[expect(
    clippy::too_many_lines,
    reason = "unified invoke slow path resolving static/special/virtual/interface targets and populating CallIc"
)]
pub(super) extern "C" fn jit_fast_invoke_slow(
    ctx: *mut FastJitContext,
    bci: i32,
    class_ptr: *const u8,
    kind_code: i32,
    cp_idx: i32,
    ic_ptr: *const CallIc,
    ic_table_ptr: *const FastIcTable,
    args_ptr: *const u64,
    nargs: i32,
) -> i64 {
    guard_ffi(
        ctx,
        "jit_fast_invoke_slow",
        std::panic::AssertUnwindSafe(|| {
            let _boot_scope =
                crate::boot_profile::enter(crate::boot_profile::BootBucket::InvokeSlow);
            // SAFETY: JIT passes the live `FastJitContext` pinned on the stack of `execute_fast`.
            let (jit_ctx, vm_ctx) = unsafe { ctx_and_vm(ctx) };
            // SAFETY: when non-null, `ic_ptr` points to a pinned `CallIc` owned by `ic_table`
            // (null is passed by compact cold-bytecode slow calls that skip `CallIc` allocation).
            let ic_opt = (!ic_ptr.is_null()).then(|| unsafe { &*ic_ptr });
            // SAFETY: `ic_table_ptr` points to the compiled function's pinned `FastIcTable`.
            let ic_table = unsafe { &*ic_table_ptr };
            let raw_args_slice = if nargs > 0 {
                // SAFETY: `nargs > 0` and JIT passes a valid stack buffer of `nargs` initialized `u64` words.
                unsafe { std::slice::from_raw_parts(args_ptr, nargs as usize) }
            } else {
                &[]
            };

            // Fast lock-free synchronous dispatch for `MEGAMORPHIC`, `VARHANDLE_FAST` /
            // `VARHANDLE_CHECKED`, and `MH_SITE_FAST` sites using a single `CallIc::state` load
            // (zero `RwLock` and zero `HashMap` lookup on VarHandle/MethodHandle hot paths).
            if let Some(ic) = ic_opt
                && let Some(&raw_recv) = raw_args_slice.first()
                && raw_recv != 0
            {
                match ic.state.load(Ordering::Acquire) {
                    CallIc::MEGAMORPHIC => {
                        // SAFETY: receiver is non-null and rooted by the caller's ShadowFrame.
                        let recv_tid =
                            unsafe { (*(raw_recv as usize as *const ObjectHeader)).type_id };
                        if recv_tid != 0
                            && let Some(fn_ptr) =
                                ic_table.lookup_megamorphic(ic_ptr as usize, recv_tid)
                        {
                            if crate::perf_profile::is_enabled() {
                                crate::perf_profile::record_invoke_mega_hit();
                            }
                            let ret = with_fast_jit_stack(|| {
                                // SAFETY: `fn_ptr` is retained in `ic_table.owners` for the caller's
                                // lifetime, `jit_ctx` is live, and the caller's ShadowFrame roots args.
                                unsafe {
                                    FastFunction::call_raw_addr(fn_ptr, jit_ctx, raw_args_slice)
                                }
                            });
                            return ret as i64;
                        }
                    }
                    CallIc::VARHANDLE_FAST | CallIc::VARHANDLE_CHECKED => {
                        let vh_addr = ic.mega_ptr.load(Ordering::Acquire);
                        if vh_addr != 0 {
                            // SAFETY: `vh_addr` points to a pinned `Arc<VarHandleFastEntry>` in `ic_table.owners`.
                            let vh = unsafe { &*(vh_addr as *const VarHandleFastEntry) };
                            // SAFETY: receiver is non-null and rooted by the caller's ShadowFrame.
                            let recv_tid =
                                unsafe { (*(raw_recv as usize as *const ObjectHeader)).type_id };
                            if recv_tid == vh.recv_tid {
                                let exact_ok = if vh.allow_exact() {
                                    true
                                } else {
                                    // SAFETY: `vh.exact_byte_offset` is the verified byte offset of `VarHandle.exact`.
                                    let is_exact = unsafe {
                                        *((raw_recv as usize as *const u8)
                                            .add(vh.exact_byte_offset as usize))
                                    };
                                    is_exact == 0
                                };
                                let acc_fn_ptr = vh.accessor_fn_ptr.load(Ordering::Acquire);
                                if exact_ok && acc_fn_ptr != 0 {
                                    if crate::perf_profile::is_enabled() {
                                        crate::perf_profile::record_invoke_mega_hit();
                                    }
                                    let ret = with_fast_jit_stack(|| {
                                        // SAFETY: `acc_fn_ptr` is retained in `ic_table.owners`,
                                        // `jit_ctx` is live, and caller's ShadowFrame roots args.
                                        unsafe {
                                            FastFunction::call_raw_addr(
                                                acc_fn_ptr,
                                                jit_ctx,
                                                raw_args_slice,
                                            )
                                        }
                                    });
                                    if jit_ctx.pending_exception != 0 {
                                        return 0;
                                    }
                                    if vh.discard_return() {
                                        return 0;
                                    }
                                    if vh.ret_check_class_ptr != 0 && ret != 0 {
                                        let ret_hdr = ret as usize as *mut ObjectHeader;
                                        // SAFETY: returned object is live on attached mutator thread.
                                        let ret_tid = unsafe { (*ret_hdr).type_id };
                                        // SAFETY: `ret_check_class_ptr` is retained in `ic_table.owners`.
                                        let target =
                                            unsafe { &*(vh.ret_check_class_ptr as *const Class) };
                                        let ok = if ret_tid <= TYPE_ID_DOUBLE_ARRAY {
                                            primitive_array_class_name(ret_tid).is_some_and(|p| {
                                                target.name() == p
                                                    || matches!(
                                                        target.name(),
                                                        "java/lang/Object"
                                                            | "java/lang/Cloneable"
                                                            | "java/io/Serializable"
                                                    )
                                            })
                                        } else {
                                            // SAFETY: `ret_hdr` is a live flat object in `vm_ctx.gc`.
                                            unsafe { flat_header_class_ref(vm_ctx.gc, ret_hdr) }
                                                .and_then(|c| {
                                                    ristretto_types::try_is_assignable_from_sync(
                                                        target, c,
                                                    )
                                                })
                                                .unwrap_or(false)
                                        };
                                        if !ok {
                                            // SAFETY: `ret_hdr` is live in `vm_ctx.gc`.
                                            let src_name = unsafe {
                                                flat_heap_ref_class_name(
                                                    vm_ctx.gc,
                                                    HeapRef(ret_hdr),
                                                )
                                            }
                                            .unwrap_or_else(|_| "java/lang/Object".to_owned())
                                            .replace('/', ".");
                                            record_error(
                                                jit_ctx,
                                                vm_ctx,
                                                bci,
                                                crate::JavaError::ClassCastException {
                                                    source_class_name: src_name,
                                                    target_class_name: target
                                                        .name()
                                                        .replace('/', "."),
                                                }
                                                .into(),
                                            );
                                            return 0;
                                        }
                                    }
                                    return ret as i64;
                                }
                            }
                        }
                    }
                    CallIc::MH_SITE_FAST => {
                        let site_addr = ic.mega_ptr.load(Ordering::Acquire);
                        if site_addr != 0
                            && let Some(compiler) = vm_ctx.vm.compiler()
                        {
                            // SAFETY: `site_addr` points to a pinned `Arc<MhSiteFastEntry>` in `ic_table.owners`.
                            let site = unsafe { &*(site_addr as *const MhSiteFastEntry) };
                            let recv_hdr = raw_recv as usize as *mut ObjectHeader;
                            // Fast inline read of already-assigned 48-bit `ObjectId` from `mark_word`.
                            // SAFETY: `recv_hdr` is non-null and rooted by the caller's ShadowFrame.
                            let mw = unsafe { (*recv_hdr).mark_word.load(Ordering::Relaxed) };
                            let mh_id = if (mw & header_bits::HASH_BIT) != 0 {
                                mw >> header_bits::ID_HASH_SHIFT
                            } else {
                                // SAFETY: `recv_hdr` is live and rooted.
                                unsafe { vm_ctx.gc.flat_object_identity(recv_hdr) }
                                    .to_i64()
                                    .cast_unsigned()
                            };
                            if let Some(cached) = compiler.lookup_mh_plan(mh_id)
                                && (!site.is_exact || cached.mh_type_id == site.site_mt_id)
                                && let Some(plan) = cached.plan.as_ref()
                                && raw_args_slice.len() == plan.param_count() + 1
                            {
                                if crate::perf_profile::is_enabled() {
                                    crate::perf_profile::record_invoke_mega_hit();
                                }
                                let native_slot = cached.native_trampoline.as_ref();
                                let mut native_opt = native_slot
                                    .get()
                                    .and_then(|entry| entry.clone());
                                if native_slot.get().is_none() {
                                    let hits = cached
                                        .native_hits
                                        .fetch_add(1, Ordering::Relaxed)
                                        .saturating_add(1);
                                    if hits >= mh_native_min_hits() {
                                        let compiled = if mh_native_disabled() {
                                            None
                                        } else {
                                            let compiled = compiler.compile_mh_plan_trampoline(
                                                vm_ctx.thread.as_ref(),
                                                cached.arg_kinds.to_vec(),
                                                cached.return_kind,
                                                Arc::clone(plan),
                                            );
                                            if crate::perf_profile::is_enabled() {
                                                crate::perf_profile::record_mh_plan_event(
                                                    if compiled.is_some() {
                                                        "mh_native_compile_ok"
                                                    } else {
                                                        "mh_native_compile_fail"
                                                    },
                                                );
                                            }
                                            compiled
                                        };
                                        let _ = native_slot.set(compiled);
                                        native_opt = native_slot
                                            .get()
                                            .and_then(|entry| entry.clone());
                                    }
                                }
                                if let Some(native) = native_opt.as_ref() {
                                    if crate::perf_profile::is_enabled() {
                                        crate::perf_profile::record_mh_plan_event(
                                            "mh_site_native_exec",
                                        );
                                    }
                                    let ret = with_fast_jit_stack(|| {
                                        // SAFETY: `native` is retained by the cached plan for this
                                        // call; the caller's ShadowFrame roots every argument and the
                                        // native trampoline has no MethodHandle receiver parameter.
                                        unsafe {
                                            FastFunction::call_raw_addr(
                                                native.entry_point_addr(),
                                                jit_ctx,
                                                &raw_args_slice[1..],
                                            )
                                        }
                                    });
                                    if jit_ctx.pending_exception != 0 {
                                        return 0;
                                    }
                                    return ret as i64;
                                }
                                if crate::perf_profile::is_enabled() {
                                    crate::perf_profile::record_mh_plan_event(
                                        "mh_site_rust_exec",
                                    );
                                }
                                return super::mh_plan::execute_mh_plan(
                                    jit_ctx,
                                    vm_ctx,
                                    &plan,
                                    &raw_args_slice[1..],
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }

            // SAFETY: `class_ptr` is an `Arc<CompiledClassOwner>` pointer retained by the compiled function's IC table.
            let owner = unsafe { arc_owner_from_ptr(class_ptr) };
            let caller_class = owner.class.clone();
            let caller_cf = owner.class_file.clone();
            let invoke_profile_start =
                crate::perf_profile::is_enabled().then(std::time::Instant::now);
            let invoke_caller_name = invoke_profile_start.map(|_| caller_class.name().to_owned());
            // Capture the call-site invalidation epoch BEFORE resolving the target so a
            // concurrent class redefinition (`FastIcTable::reset_calls`) prevents publishing a
            // stale pre-redefinition `fn_ptr` or `SLOW_ONLY` state afterwards.
            let call_epoch = ic_table.call_epoch();
            let raw_args = raw_args_slice.to_vec();
            let invoke_kind = match kind_code as u32 {
                FAST_INVOKE_STATIC => InvokeKind::Static,
                FAST_INVOKE_SPECIAL => InvokeKind::Special,
                FAST_INVOKE_VIRTUAL => InvokeKind::Virtual,
                FAST_INVOKE_INTERFACE => InvokeKind::Interface,
                _ => {
                    record_error(
                        jit_ctx,
                        vm_ctx,
                        bci,
                        InternalError(format!("invalid fast invoke kind {kind_code}")),
                    );
                    return 0;
                }
            };

            if crate::boot_profile::enabled() {
                crate::boot_profile::record_invoke_slow_reason(InvokeSlowReason::SlowEntry);
                let ic_state = ic_opt.map_or(u32::MAX, |ic| ic.state.load(Ordering::Relaxed));
                let state_reason = match ic_state {
                    u32::MAX => InvokeSlowReason::NoIcSlot,
                    CallIc::UNRESOLVED => InvokeSlowReason::IcStateUnresolved,
                    CallIc::POLYMORPHIC_FAST => InvokeSlowReason::IcStatePolymorphicMiss,
                    CallIc::MEGAMORPHIC => InvokeSlowReason::IcStateMegamorphicMiss,
                    CallIc::MH_SITE_FAST => InvokeSlowReason::IcStateMhSiteMiss,
                    CallIc::VARHANDLE_FAST | CallIc::VARHANDLE_CHECKED => {
                        InvokeSlowReason::IcStateVarHandleMiss
                    }
                    _ => InvokeSlowReason::IcStateOther,
                };
                crate::boot_profile::record_invoke_slow_reason(state_reason);
                if matches!(invoke_kind, InvokeKind::Interface) {
                    crate::boot_profile::record_invoke_slow_reason(
                        InvokeSlowReason::KindInterface,
                    );
                } else if matches!(invoke_kind, InvokeKind::Virtual) {
                    crate::boot_profile::record_invoke_slow_reason(InvokeSlowReason::KindVirtual);
                }
            }

            // Identify the active root compiled method (and current logical method if inside an
            // inlined frame) from `FastShadowFrame` so Tier-2 profiling accumulates exact receiver
            // `type_id`s per `(method_ptr, bci)` and can promote hot callers with populated PICs.
            let (root_caller_class_ptr, root_caller_method_ptr, site_method_ptr) =
                if !jit_ctx.shadow_frame_top.is_null()
                    && jit_ctx.shadow_frame_top != vm_ctx.entry_shadow_frame_top
                {
                    // SAFETY: `shadow_frame_top` points to the live top `FastShadowFrame`.
                    let sf = unsafe {
                        &*jit_ctx
                            .shadow_frame_top
                            .cast::<ristretto_jit::fast::FastShadowFrame>()
                    };
                    let site_m = if sf.inline_frame_id != 0
                        && let Some(entry) = ic_table
                            .inline_frames
                            .get((sf.inline_frame_id - 1) as usize)
                    {
                        entry.method_ptr
                    } else {
                        sf.method_ptr
                    };
                    (sf.class_ptr, sf.method_ptr, site_m)
                } else {
                    (0usize, 0usize, 0usize)
                };

            let thread = vm_ctx.thread.clone();
            let vm = vm_ctx.vm.clone();
            let gc = vm_ctx.gc.clone();
            let has_recv = invoke_kind != InvokeKind::Static;
            // Synchronously parse the symbolic method descriptor and root every reference
            // argument (including receiver) BEFORE entering the async future so cooperative
            // `wasm32` suspension never leaves raw `ObjectHeader` pointers unrooted across `.await`.
            let pre_rooted: Option<(Vec<Value>, Vec<FieldType>, Option<FieldType>, u32)> = u16::try_from(cp_idx)
                .ok()
                .and_then(|cp_index| {
                    caller_cf
                        .constant_pool
                        .try_get_method_ref(cp_index)
                        .or_else(|_| {
                            caller_cf
                                .constant_pool
                                .try_get_interface_method_ref(cp_index)
                        })
                        .ok()
                })
                .and_then(|(_, nat_idx)| {
                    caller_cf.constant_pool.try_get_name_and_type(*nat_idx).ok()
                })
                .and_then(|(_, desc_idx)| caller_cf.constant_pool.try_get_utf8(*desc_idx).ok())
                .and_then(|desc| FieldType::parse_method_descriptor(desc).ok())
                .map(|(param_types, ret_type)| {
                    let mut parameters = Vec::with_capacity(raw_args.len());
                    let mut arg_iter = raw_args.iter().copied();
                    let recv_tid = if has_recv {
                        let raw_recv = arg_iter.next().unwrap_or(0);
                        let recv_ptr = raw_recv as usize as *mut ObjectHeader;
                        let tid = if recv_ptr.is_null() {
                            0
                        } else {
                            // SAFETY: receiver is live and rooted by caller's ShadowFrame.
                            unsafe { (*recv_ptr).type_id }
                        };
                        parameters.push(Value::Object(GcObject::from_heap_ref_rooted(
                            &gc,
                            HeapRef(recv_ptr),
                        )));
                        tid
                    } else {
                        0
                    };
                    for (ft, raw) in param_types.iter().zip(arg_iter) {
                        parameters.push(decode_field_bits(&gc, ft, raw as i64));
                    }
                    (parameters, param_types, ret_type, recv_tid)
                });
            let raw_args_for_async = raw_args.clone();
            let thread_fin = thread.clone();

            let caller_final_non_finalizable = vm.compiler().is_some_and(|c| {
                c.can_elide_object_init(&vm, &caller_class, root_caller_method_ptr, 0)
            });
            let Some(resolved_res) = run_async_gc_safe_coop_then(
                jit_ctx,
                vm_ctx,
                async move {
                    let boot_resolve =
                        crate::boot_profile::enter(crate::boot_profile::BootBucket::InvokeResolve);
                    let cp_index = u16::try_from(cp_idx)?;
                    let resolved = resolve_method_ref_for_class_file(
                        &thread,
                        &caller_class,
                        Some(&caller_cf),
                        cp_index,
                        invoke_kind,
                    )
                    .await?;
                    let (parameters, param_types_for_mh, ret_type, recv_tid) = if let Some((p, pt, rt, rtid)) = pre_rooted {
                        (p, pt, rt, rtid)
                    } else {
                        let desc = JavaStr::cow_from_str(resolved.method_descriptor());
                        let (param_types, ret_type) = FieldType::parse_method_descriptor(&desc)?;
                        let mut parameters = Vec::with_capacity(raw_args_for_async.len());
                        let mut arg_iter = raw_args_for_async.iter().copied();
                        let recv_tid = if has_recv {
                            let raw_recv = arg_iter.next().unwrap_or(0);
                            let recv_ptr = raw_recv as usize as *mut ObjectHeader;
                            let tid = if recv_ptr.is_null() {
                                0
                            } else {
                                // SAFETY: fallback only reached when CP lookup failed synchronously.
                                unsafe { (*recv_ptr).type_id }
                            };
                            parameters.push(Value::Object(GcObject::from_heap_ref_rooted(
                                &gc,
                                HeapRef(recv_ptr),
                            )));
                            tid
                        } else {
                            0
                        };
                        for (ft, raw) in param_types.iter().zip(arg_iter) {
                            parameters.push(decode_field_bits(&gc, ft, raw as i64));
                        }
                        (parameters, param_types, ret_type, recv_tid)
                    };
                    if crate::boot_profile::enabled()
                        && resolved.is_polymorphic
                        && resolved.declaring_class.name() == "java/lang/invoke/MethodHandle"
                        && matches!(resolved.method.name(), "invokeExact" | "invokeBasic")
                    {
                        crate::boot_profile::record_invoke_slow_reason(
                            InvokeSlowReason::MhInvokeExactOrBasic,
                        );
                        if let Some(Value::Object(Some(obj))) = parameters.first()
                            && obj.object_class().is_ok_and(|class| {
                                class.name() == "java/lang/invoke/BoundMethodHandle$Species_LLL"
                            })
                        {
                            crate::boot_profile::record_invoke_slow_reason(
                                InvokeSlowReason::MhSpeciesLll,
                            );
                        }
                    }

                    let (target_class, target_method, intrinsic) = match invoke_kind {
                        InvokeKind::Static => {
                            if !resolved.declaring_class.is_initialized()? {
                                thread.initialize_class(&resolved.declaring_class).await?;
                            }
                            (
                                resolved.declaring_class.clone(),
                                resolved.method.clone(),
                                resolved.intrinsic,
                            )
                        }
                        InvokeKind::Special => {
                            let Some(recv) = parameters.first() else {
                                return Err(InternalError(
                                    "missing invokespecial receiver".to_owned(),
                                ));
                            };
                            crate::instruction::receiver_class(recv)?;
                            let (target, intr) =
                                resolved.select_special(&caller_class, vm.method_registry())?;
                            (target.declaring_class, target.method, intr)
                        }
                        InvokeKind::Virtual => {
                            let Some(recv) = parameters.first() else {
                                return Err(InternalError(
                                    "missing invokevirtual receiver".to_owned(),
                                ));
                            };
                            let (target, intr) =
                                select_virtual_target_for_thread(&thread, &resolved, recv).await?;
                            (target.declaring_class, target.method, intr)
                        }
                        InvokeKind::Interface => {
                            let Some(recv) = parameters.first() else {
                                return Err(InternalError(
                                    "missing invokeinterface receiver".to_owned(),
                                ));
                            };
                            let (target, intr) =
                                select_interface_target_for_thread(&thread, &resolved, recv)
                                    .await?;
                            (target.declaring_class, target.method, intr)
                        }
                    };

                    if intrinsic.is_none() && !target_method.is_native() {
                        thread.verify_class_if_needed(&vm, &target_class).await?;
                    }

                    if invoke_kind == InvokeKind::Special
                        && target_class.name() == "java/lang/Object"
                        && target_method.name() == "<init>"
                        && caller_final_non_finalizable
                    {
                        return Ok::<_, crate::Error>(InvokeSlowOutcome::NoopInit);
                    }

                    let recv_unloadable = has_recv
                        && parameters
                            .first()
                            .and_then(|v| match v {
                                Value::Object(Some(obj)) => obj.object_class().ok(),
                                _ => None,
                            })
                            .is_some_and(|c| c.is_unloadable());
                    let virtual_with_tid =
                        matches!(invoke_kind, InvokeKind::Virtual | InvokeKind::Interface)
                            && recv_tid != 0;
                    let allow_unguarded_cache = caller_class.is_unloadable()
                        || (!target_class.is_unloadable() && !recv_unloadable);

                    let static_devirt = invoke_kind == InvokeKind::Virtual
                        && (resolved
                            .declaring_class
                            .class_file()
                            .access_flags
                            .contains(ClassAccessFlags::FINAL)
                            || resolved
                                .method
                                .access_flags()
                                .contains(MethodAccessFlags::FINAL)
                            || resolved.method.is_private())
                        && Arc::ptr_eq(&target_class, &resolved.declaring_class)
                        && Arc::ptr_eq(&target_method, &resolved.method);
                    let ic_already_multi = ic_opt.is_some_and(|ic| {
                        matches!(
                            ic.state.load(Ordering::Relaxed),
                            CallIc::POLYMORPHIC_FAST | CallIc::MEGAMORPHIC
                        )
                    });
                    let cha_devirt = !static_devirt
                        && !ic_already_multi
                        && root_caller_method_ptr != 0
                        && matches!(invoke_kind, InvokeKind::Virtual | InvokeKind::Interface)
                        && vm.compiler().is_some_and(|c| {
                            let rm = ristretto_classloader::ResolvedMethod {
                                declaring_class: resolved.declaring_class.clone(),
                                method: resolved.method.clone(),
                            };
                            let unique = if invoke_kind == InvokeKind::Virtual {
                                c.cha_single_virtual_target(
                                    &resolved.referenced_class,
                                    &rm,
                                    root_caller_method_ptr,
                                    0,
                                )
                            } else {
                                c.cha_single_interface_target(
                                    &resolved.referenced_class,
                                    &rm,
                                    root_caller_method_ptr,
                                    0,
                                )
                            };
                            unique.is_some_and(|u| {
                                Arc::ptr_eq(&u.declaring_class, &target_class)
                                    && Arc::ptr_eq(&u.method, &target_method)
                            })
                        });
                    let devirtualizable = allow_unguarded_cache && (static_devirt || cha_devirt);
                    let cache_target_in_ic = allow_unguarded_cache || virtual_with_tid;
                    let ic_is_guarded_miss = ic_opt.is_some_and(CallIc::is_guarded_miss);

                    if recv_tid != 0
                        && (!devirtualizable || ic_is_guarded_miss)
                        && site_method_ptr != 0
                        && matches!(invoke_kind, InvokeKind::Virtual | InvokeKind::Interface)
                        && let Some(c) = vm.compiler()
                    {
                        c.record_call_receiver(
                            site_method_ptr,
                            u32::try_from(bci).unwrap_or(0),
                            recv_tid,
                        );
                    }

                    let sync_intrinsic_eligible = !vm.is_debug_active()
                        && !thread.has_mounted_continuation()
                        && !resolved.is_polymorphic
                        && !resolved.has_call_site_type();
                    if sync_intrinsic_eligible
                        && let Some(
                            intr @ (IntrinsicMethod::Sync(_)
                            | IntrinsicMethod::SyncFast { .. }
                            | IntrinsicMethod::AsyncFast { .. }),
                        ) = intrinsic
                        && let Some(c) = vm.compiler()
                        && let Some(callee_fn) =
                            c.compile_sync_intrinsic(&thread, &target_class, &target_method, intr)
                    {
                        return Ok::<_, crate::Error>(InvokeSlowOutcome::FastDirect {
                            callee_fn,
                            target_class,
                            target_method,
                            parameters,
                            recv_tid,
                            cache_in_ic: cache_target_in_ic,
                            devirtualizable,
                        });
                    }

                    let direct_jit_eligible = !vm.is_debug_active()
                        && !thread.has_mounted_continuation()
                        && intrinsic.is_none()
                        && !resolved.is_polymorphic
                        && resolved.call_site_type.is_none()
                        && !target_method.is_native();

                    // Reuse an already-compiled fast callee immediately without re-entering the
                    // interpreter, while letting cold callees warm up under `compile_fast`'s tiered
                    // invocation threshold instead of eagerly compiling the entire transitive JDK.
                    if direct_jit_eligible && let Some(c) = vm.compiler() {
                        if let Some(callee_fn) = c.lookup_fast_compiled(&target_method) {
                            if target_class.name().starts_with("jdk/incubator/vector/")
                                || target_class.name() == "jdk/internal/vm/vector/VectorSupport"
                            {
                                refresh_vector_type_ids(&vm, &gc).await;
                            }
                            return Ok::<_, crate::Error>(InvokeSlowOutcome::FastDirect {
                                callee_fn,
                                target_class,
                                target_method,
                                parameters,
                                recv_tid,
                                cache_in_ic: cache_target_in_ic,
                                devirtualizable,
                            });
                        }
                        crate::boot_profile::record_invoke_slow_reason(
                            InvokeSlowReason::ColdUncompiledTarget,
                        );
                        if crate::boot_profile::enabled() {
                            let permanently_ineligible =
                                c.is_fast_rejected(&target_class, &target_method);
                            #[cfg(all(
                                not(target_family = "wasm"),
                                target_endian = "little",
                                target_pointer_width = "64",
                                not(any(
                                    target_arch = "mips",
                                    target_arch = "mips64",
                                    target_os = "dragonfly",
                                    target_os = "solaris"
                                ))
                            ))]
                            let async_pending = c.is_tier1_async_in_flight(&target_method);
                            #[cfg(not(all(
                                not(target_family = "wasm"),
                                target_endian = "little",
                                target_pointer_width = "64",
                                not(any(
                                    target_arch = "mips",
                                    target_arch = "mips64",
                                    target_os = "dragonfly",
                                    target_os = "solaris"
                                ))
                            )))]
                            let async_pending = false;
                            crate::boot_profile::record_cold_uncompiled_target(
                                Arc::as_ptr(&target_method) as usize,
                                permanently_ineligible,
                                async_pending,
                                || format!("{}.{}", target_class.name(), target_method.name()),
                            );
                        }
                    }

                    // Execute via normal VM dispatch (tiered compilation/interpreter, intrinsics,
                    // native, `@CallerSensitive`, etc.). `FastStackSyncGuard` (acquired by
                    // `run_async_gc_safe`) has already mirrored the full active Fast-JIT / inlined
                    // frame chain onto `thread.stack`.
                    drop(boot_resolve);
                    let call_site_type = resolved.call_site_type_value();
                    let result = {
                        let _boot_dispatch = crate::boot_profile::enter(
                            crate::boot_profile::BootBucket::InvokeDispatch,
                        );
                        thread
                            .execute_from_fast_jit(
                            &target_class,
                            &target_method,
                            &parameters,
                            call_site_type.as_ref(),
                        )
                            .await?
                    };
                    if target_class.name().starts_with("jdk/incubator/vector/")
                        || target_class.name() == "jdk/internal/vm/vector/VectorSupport"
                    {
                        refresh_vector_type_ids(&vm, &gc).await;
                    }
                    let promoted_callee = if direct_jit_eligible && cache_target_in_ic {
                        vm.compiler()
                            .and_then(|c| c.lookup_fast_compiled(&target_method))
                    } else {
                        None
                    };
                    let promoted_varhandle = if resolved.is_polymorphic
                        && resolved.declaring_class.name() == "java/lang/invoke/VarHandle"
                        && !vm.is_debug_active()
                        && !thread.has_mounted_continuation()
                        && recv_tid != 0
                        && let Some(recv) = parameters.first()
                    {
                        try_resolve_varhandle_fast_entry(
                            &vm,
                            &thread,
                            &caller_class,
                            recv,
                            recv_tid,
                            resolved.method.name(),
                            resolved.method_descriptor(),
                        )
                        .await
                    } else {
                        None
                    };
                    let promoted_mh_site = if resolved.is_polymorphic
                        && resolved.declaring_class.name() == "java/lang/invoke/MethodHandle"
                        && matches!(resolved.method.name(), "invokeExact" | "invokeBasic")
                        && !vm.is_debug_active()
                        && !thread.has_mounted_continuation()
                        && let Some(compiler) = vm.compiler()
                        && let Some(mh_val @ Value::Object(Some(mh_gc))) = parameters.first()
                    {
                        let is_exact = resolved.method.name() == "invokeExact";
                        let site_mt_id = if is_exact {
                            call_site_type.as_ref().and_then(|v| match v {
                                Value::Object(Some(mt_gc)) => {
                                    Some(mt_gc.identity().to_i64().cast_unsigned())
                                }
                                _ => None,
                            })
                        } else {
                            Some(0u64)
                        };
                        if let Some(site_mt_id) = site_mt_id {
                            let mh_id = mh_gc.identity().to_i64().cast_unsigned();
                            let mh_plan_missing = compiler.lookup_mh_plan(mh_id).is_none();
                            let mh_seen_ready =
                                mh_plan_missing && compiler.mark_mh_seen(mh_id);
                            if crate::perf_profile::is_enabled() && mh_plan_missing {
                                crate::perf_profile::record_mh_plan_event(if mh_seen_ready {
                                    "mh_plan_threshold_reached"
                                } else {
                                    "mh_plan_below_threshold"
                                });
                            }
                            if mh_seen_ready {
                                let plan_build_started = crate::perf_profile::is_enabled()
                                    .then(std::time::Instant::now);
                                let mh_type_id = mh_val
                                    .as_object_ref()
                                    .ok()
                                    .and_then(|o| o.value("type").ok())
                                    .and_then(|v| match v {
                                        Value::Object(Some(mt_gc)) => {
                                            Some(mt_gc.identity().to_i64().cast_unsigned())
                                        }
                                        _ => None,
                                    })
                                    .unwrap_or(0);
                                let plan = if mh_type_id != 0 {
                                    super::mh_plan::try_build_mh_plan(
                                        &vm,
                                        &thread,
                                        &gc,
                                        mh_val,
                                        &param_types_for_mh,
                                        ret_type.as_ref(),
                                        false,
                                        true,
                                    )
                                    .await
                                    .ok()
                                    .flatten()
                                } else {
                                    None
                                };
                                if let Some(started) = plan_build_started {
                                    let ns = u64::try_from(started.elapsed().as_nanos())
                                        .unwrap_or(u64::MAX);
                                    crate::perf_profile::record_mh_plan_build_ns(ns);
                                }
                                let arg_kinds = param_types_for_mh
                                    .iter()
                                    .map(field_type_to_fast_kind)
                                    .collect::<Vec<_>>()
                                    .into_boxed_slice();
                                let return_kind = ret_type.as_ref().map_or(
                                    ristretto_jit::fast::FastValueKind::Void,
                                    field_type_to_fast_kind,
                                );
                                compiler.insert_mh_plan(
                                    mh_id,
                                    crate::jit::CachedMhPlan {
                                        mh_type_id,
                                        plan,
                                        native_trampoline: Arc::new(std::sync::OnceLock::new()),
                                        native_hits: Arc::new(std::sync::atomic::AtomicU32::new(0)),
                                        arg_kinds,
                                        return_kind,
                                    },
                                );
                            }
                            Some((is_exact, site_mt_id))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let permanently_slow = !direct_jit_eligible
                        || vm
                            .compiler()
                            .is_none_or(|c| c.is_fast_rejected(&target_class, &target_method));
                    let profile_target = crate::perf_profile::is_enabled()
                        .then(|| format!("{}.{}", target_class.name(), target_method.name()));
                    Ok(InvokeSlowOutcome::Executed {
                        result,
                        ret_type,
                        promoted_callee,
                        promoted_varhandle,
                        promoted_mh_site,
                        profile_target,
                        recv_tid,
                        devirtualizable,
                        mark_slow_only: cache_target_in_ic
                            && matches!(invoke_kind, InvokeKind::Static | InvokeKind::Special)
                            && permanently_slow,
                    })
                },
                move |outcome| async move {
                    match outcome {
                        InvokeSlowOutcome::NoopInit => Ok(None),
                        InvokeSlowOutcome::Executed { result, .. } => Ok(result),
                        InvokeSlowOutcome::FastDirect {
                            target_class,
                            target_method,
                            parameters,
                            ..
                        } => {
                            thread_fin
                                .execute_from_fast_jit(
                                    &target_class,
                                    &target_method,
                                    &parameters,
                                    None,
                                )
                                .await
                        }
                    }
                },
            ) else {
                return 0;
            };

            if let Some(started) = invoke_profile_start {
                let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                crate::perf_profile::record_invoke_async_miss(
                    || {
                        let caller = invoke_caller_name.as_deref().unwrap_or("?");
                        match &resolved_res {
                            Ok(InvokeSlowOutcome::FastDirect {
                                target_class,
                                target_method,
                                cache_in_ic,
                                ..
                            }) => format!(
                                "{caller}@{bci} -> {}.{} [FastDirect cache={cache_in_ic}]",
                                target_class.name(),
                                target_method.name()
                            ),
                            Ok(InvokeSlowOutcome::Executed {
                                promoted_callee,
                                promoted_varhandle,
                                profile_target,
                                mark_slow_only,
                                ..
                            }) => {
                                let tgt = profile_target.as_deref().unwrap_or("?");
                                format!(
                                    "{caller}@{bci} -> {tgt} [Executed promoted={} vh={} slow_only={mark_slow_only}]",
                                    promoted_callee.is_some(),
                                    promoted_varhandle.is_some()
                                )
                            }
                            Ok(InvokeSlowOutcome::NoopInit) => format!("{caller}@{bci} [NoopInit]"),
                            Err(_) => format!("{caller}@{bci} [Err]"),
                        }
                    },
                    ns,
                );
            }

            match resolved_res {
                Ok(InvokeSlowOutcome::NoopInit) => {
                    if let Some(ic) = ic_opt {
                        let _ = ic_table.try_populate_call(ic, call_epoch, CallIcTarget::NoopInit);
                    }
                    0
                }
                Ok(InvokeSlowOutcome::FastDirect {
                    callee_fn,
                    recv_tid,
                    cache_in_ic,
                    devirtualizable,
                    ..
                }) => {
                    // Populate CallIc atomically under its epoch-checked writer lock so concurrent
                    // resolvers never publish torn `(pic_type_ids[i], pic_fn_ptrs[i])` pairs and a
                    // concurrent class redefinition (`FastIcTable::reset_calls`) never gets
                    // overwritten with a stale target.
                    if cache_in_ic && let Some(ic) = ic_opt {
                        let ic_target =
                            if matches!(invoke_kind, InvokeKind::Static | InvokeKind::Special)
                                || devirtualizable
                            {
                                Some(CallIcTarget::DirectFast {
                                    fn_ptr: callee_fn.entry_point_addr(),
                                    owner: callee_fn.clone(),
                                })
                            } else if recv_tid != 0 {
                                Some(CallIcTarget::PolymorphicFast {
                                    expected_type_id: recv_tid,
                                    fn_ptr: callee_fn.entry_point_addr(),
                                    owner: callee_fn.clone(),
                                })
                            } else {
                                None
                            };
                        if let Some(target) = ic_target {
                            let fn_ptr = callee_fn.entry_point_addr();
                            let populated = ic_table.try_populate_call(ic, call_epoch, target);
                            if populated
                                && root_caller_method_ptr != 0
                                && let Some(compiler) = vm_ctx.vm.compiler()
                            {
                                compiler.record_call_target_caller(fn_ptr, root_caller_method_ptr);
                            }
                            if (!devirtualizable || ic.is_guarded_miss())
                                && recv_tid != 0
                                && matches!(
                                    invoke_kind,
                                    InvokeKind::Virtual | InvokeKind::Interface
                                )
                            {
                                notify_call_ic_population(
                                    vm_ctx.vm,
                                    ic_table,
                                    ic,
                                    populated,
                                    root_caller_class_ptr,
                                    root_caller_method_ptr,
                                );
                            }
                        }
                        if recv_tid != 0
                            && !devirtualizable
                            && matches!(invoke_kind, InvokeKind::Virtual | InvokeKind::Interface)
                            && ic.state.load(Ordering::Acquire) == CallIc::MEGAMORPHIC
                        {
                            let fn_ptr = callee_fn.entry_point_addr();
                            let inserted = ic_table.insert_megamorphic(
                                call_epoch,
                                ic,
                                recv_tid,
                                fn_ptr,
                                callee_fn.clone(),
                            );
                            if inserted
                                && root_caller_method_ptr != 0
                                && let Some(compiler) = vm_ctx.vm.compiler()
                            {
                                compiler.record_call_target_caller(fn_ptr, root_caller_method_ptr);
                            }
                            notify_call_ic_population(
                                vm_ctx.vm,
                                ic_table,
                                ic,
                                false,
                                root_caller_class_ptr,
                                root_caller_method_ptr,
                            );
                        }
                    }
                    // Immediately invoke the compiled callee directly on this thread!
                    let ret = with_fast_jit_stack(|| {
                        // SAFETY: `jit_ctx` is live and synced in, and caller's ShadowFrame roots args.
                        unsafe { callee_fn.call_raw(jit_ctx, &raw_args) }
                    });
                    ret as i64
                }
                Ok(InvokeSlowOutcome::Executed {
                    result,
                    ret_type,
                    promoted_callee,
                    promoted_varhandle,
                    promoted_mh_site,
                    profile_target: _,
                    recv_tid,
                    devirtualizable,
                    mark_slow_only,
                }) => {
                    if let Some((is_exact, site_mt_id)) = promoted_mh_site
                        && let Some(ic) = ic_opt
                    {
                        let _ = ic_table.publish_mh_site(call_epoch, ic, is_exact, site_mt_id);
                    }
                    if let Some((vh_entry, vh_fn, vh_ret_cls)) = promoted_varhandle
                        && let Some(ic) = ic_opt
                    {
                        let vh_addr = vh_entry.accessor_fn_ptr.load(Ordering::Relaxed);
                        let inserted = ic_table.publish_varhandle(
                            call_epoch,
                            ic,
                            vh_entry,
                            vh_fn,
                            vh_ret_cls.map(|c| c as Arc<dyn std::any::Any + Send + Sync>),
                        );
                        if inserted
                            && root_caller_method_ptr != 0
                            && let Some(compiler) = vm_ctx.vm.compiler()
                        {
                            compiler.record_call_target_caller(vh_addr, root_caller_method_ptr);
                        }
                    }
                    if let Some(ic) = ic_opt {
                        if let Some(callee_fn) = promoted_callee {
                            let fn_ptr = callee_fn.entry_point_addr();
                            let ic_target =
                                if matches!(invoke_kind, InvokeKind::Static | InvokeKind::Special)
                                    || devirtualizable
                                {
                                    Some(CallIcTarget::DirectFast {
                                        fn_ptr,
                                        owner: callee_fn.clone(),
                                    })
                                } else if recv_tid != 0 {
                                    Some(CallIcTarget::PolymorphicFast {
                                        expected_type_id: recv_tid,
                                        fn_ptr,
                                        owner: callee_fn.clone(),
                                    })
                                } else {
                                    None
                                };
                            if let Some(target) = ic_target {
                                let populated = ic_table.try_populate_call(ic, call_epoch, target);
                                if populated
                                    && root_caller_method_ptr != 0
                                    && let Some(compiler) = vm_ctx.vm.compiler()
                                {
                                    compiler
                                        .record_call_target_caller(fn_ptr, root_caller_method_ptr);
                                }
                                if (!devirtualizable || ic.is_guarded_miss())
                                    && recv_tid != 0
                                    && matches!(
                                        invoke_kind,
                                        InvokeKind::Virtual | InvokeKind::Interface
                                    )
                                {
                                    notify_call_ic_population(
                                        vm_ctx.vm,
                                        ic_table,
                                        ic,
                                        populated,
                                        root_caller_class_ptr,
                                        root_caller_method_ptr,
                                    );
                                }
                            }
                            if recv_tid != 0
                                && !devirtualizable
                                && matches!(
                                    invoke_kind,
                                    InvokeKind::Virtual | InvokeKind::Interface
                                )
                                && ic.state.load(Ordering::Acquire) == CallIc::MEGAMORPHIC
                            {
                                let inserted = ic_table.insert_megamorphic(
                                    call_epoch, ic, recv_tid, fn_ptr, callee_fn,
                                );
                                if inserted
                                    && root_caller_method_ptr != 0
                                    && let Some(compiler) = vm_ctx.vm.compiler()
                                {
                                    compiler
                                        .record_call_target_caller(fn_ptr, root_caller_method_ptr);
                                }
                                notify_call_ic_population(
                                    vm_ctx.vm,
                                    ic_table,
                                    ic,
                                    false,
                                    root_caller_class_ptr,
                                    root_caller_method_ptr,
                                );
                            }
                        } else if mark_slow_only {
                            let _ =
                                ic_table.try_populate_call(ic, call_epoch, CallIcTarget::SlowOnly);
                        }
                    }
                    encode_opt_value(result, ret_type.as_ref()) as i64
                }
                Err(err) => {
                    record_error(jit_ctx, vm_ctx, bci, err);
                    0
                }
            }
        }),
    )
}

#[inline]
fn notify_call_ic_population(
    vm: &crate::VM,
    ic_table: &FastIcTable,
    ic: &CallIc,
    populated: bool,
    root_caller_class_ptr: usize,
    root_caller_method_ptr: usize,
) {
    if root_caller_class_ptr == 0 || root_caller_method_ptr == 0 {
        return;
    }
    let Some(compiler) = vm.compiler() else {
        return;
    };
    let state = ic.state.load(Ordering::Acquire);
    if !populated && state != CallIc::MEGAMORPHIC {
        return;
    }
    // SAFETY: `root_caller_class_ptr` and `root_caller_method_ptr` live in the active
    // `FastShadowFrame` and are retained by `ic_table.owners`.
    let root_owner = unsafe { arc_owner_from_ptr(root_caller_class_ptr as *const u8) };
    // SAFETY: retained by `ic_table.owners`.
    let root_method = unsafe { arc_method_from_ptr(root_caller_method_ptr) };
    if state == CallIc::MEGAMORPHIC {
        if !cfg!(target_family = "wasm") || !crate::jit::is_jdk_class_name(root_owner.class.name())
        {
            compiler.register_reopt_candidate(&root_owner.class, &root_method);
        }
        return;
    }
    if populated {
        if compiler.compiled_tier(&root_method).is_some_and(|t| t >= 2) {
            // Register this Tier-2 function on the reopt watchlist when a speculatively guarded
            // inline misses; `pic_miss_reopt_ready` itself is only set by compiled `miss_block`
            // code once runtime guard misses cross `GUARDED_MISS_REOPT_THRESHOLD`.
            if ic.is_guarded_miss()
                && (!cfg!(target_family = "wasm")
                    || !crate::jit::is_jdk_class_name(root_owner.class.name()))
            {
                compiler.register_reopt_candidate(&root_owner.class, &root_method);
            }
        } else if !cfg!(target_family = "wasm")
            || (!crate::jit::is_jdk_class_name(root_owner.class.name())
                && root_method.name() != "<init>"
                && (root_method.code().len() <= 640
                    || ristretto_jit::fast::FastCompiler::has_loop(root_method.definition())))
        {
            if cfg!(target_family = "wasm") && vm.configuration().batch_compilation() {
                // On single-threaded `wasm32`, defer Tier-1 -> Tier-2 promotion until the function
                // crosses `FastIcTable::T1_PROMOTE_THRESHOLD` invocations (or is sampled at a
                // safepoint), preventing cold 1-shot methods from burning synchronous T2 compiles.
                compiler.register_reopt_candidate(&root_owner.class, &root_method);
            } else if !vm.configuration().batch_compilation()
                || ristretto_jit::fast::FastCompiler::has_loop(root_method.definition())
                || ic_table.bump_t1_ic_hits() >= 6
            {
                compiler.maybe_enqueue_tier2_from_ic(vm, &root_owner.class, &root_method);
            }
        }
    }
}

enum InvokeSlowOutcome {
    NoopInit,
    FastDirect {
        callee_fn: Arc<FastFunction>,
        target_class: Arc<Class>,
        target_method: Arc<Method>,
        parameters: Vec<Value>,
        recv_tid: u32,
        cache_in_ic: bool,
        devirtualizable: bool,
    },
    Executed {
        result: Option<Value>,
        ret_type: Option<FieldType>,
        promoted_callee: Option<Arc<FastFunction>>,
        promoted_varhandle: Option<(VarHandleFastEntry, Arc<FastFunction>, Option<Arc<Class>>)>,
        promoted_mh_site: Option<(bool, u64)>,
        profile_target: Option<String>,
        recv_tid: u32,
        devirtualizable: bool,
        mark_slow_only: bool,
    },
}

fn varhandle_mode_ordinal(method_name: &str) -> Option<usize> {
    match method_name {
        "get" => Some(0),
        "set" => Some(1),
        "getVolatile" => Some(2),
        "setVolatile" => Some(3),
        "getAcquire" => Some(4),
        "setRelease" => Some(5),
        "getOpaque" => Some(6),
        "setOpaque" => Some(7),
        "compareAndSet" => Some(8),
        "compareAndExchange" => Some(9),
        "compareAndExchangeAcquire" => Some(10),
        "compareAndExchangeRelease" => Some(11),
        "weakCompareAndSetPlain" => Some(12),
        "weakCompareAndSet" => Some(13),
        "weakCompareAndSetAcquire" => Some(14),
        "weakCompareAndSetRelease" => Some(15),
        "getAndSet" => Some(16),
        "getAndSetAcquire" => Some(17),
        "getAndSetRelease" => Some(18),
        "getAndAdd" => Some(19),
        "getAndAddAcquire" => Some(20),
        "getAndAddRelease" => Some(21),
        "getAndBitwiseOr" => Some(22),
        "getAndBitwiseOrRelease" => Some(23),
        "getAndBitwiseOrAcquire" => Some(24),
        "getAndBitwiseAnd" => Some(25),
        "getAndBitwiseAndRelease" => Some(26),
        "getAndBitwiseAndAcquire" => Some(27),
        "getAndBitwiseXor" => Some(28),
        "getAndBitwiseXorRelease" => Some(29),
        "getAndBitwiseXorAcquire" => Some(30),
        _ => None,
    }
}

fn same_varhandle_fast_erasure(acc_ft: &FieldType, site_ft: &FieldType) -> bool {
    match (acc_ft, site_ft) {
        (FieldType::Base(a), FieldType::Base(b)) => a == b,
        (
            FieldType::Object(_) | FieldType::Array(_),
            FieldType::Object(_) | FieldType::Array(_),
        ) => true,
        _ => false,
    }
}

async fn try_resolve_varhandle_fast_entry(
    vm: &Arc<crate::VM>,
    thread: &Arc<crate::Thread>,
    caller_class: &Arc<Class>,
    recv: &Value,
    recv_tid: u32,
    method_name: &str,
    site_descriptor: &str,
) -> Option<(VarHandleFastEntry, Arc<FastFunction>, Option<Arc<Class>>)> {
    let mode_ordinal = varhandle_mode_ordinal(method_name)?;
    let compiler = vm.compiler()?;

    let (vh_class, vform, exact_byte_offset, is_exact, fixed_type_by_class) = {
        let vh_ref = recv.as_object_ref().ok()?;
        let vh_class = vh_ref.class().clone();
        let cname = vh_class.name();
        // Only direct built-in JDK VarHandle subclasses (never Lazy/Indirect/MemorySegment).
        if !cname.starts_with("java/lang/invoke/VarHandle")
            || cname.contains("MemorySegment")
            || vh_class.is_unloadable()
        {
            return None;
        }
        // Preserve JDK's reference-array `ArrayStoreException` check order on `VarHandleReferences$Array.set`.
        if mode_ordinal == 1 && cname == "java/lang/invoke/VarHandleReferences$Array" {
            return None;
        }
        let is_exact = vh_ref.value("exact").ok()?.as_bool().ok()?;
        let fixed_type_by_class = cname.starts_with("java/lang/invoke/VarHandleByteArrayAs");
        if is_exact && !fixed_type_by_class {
            return None;
        }
        let vform = vh_ref.value("vform").ok()?;
        if vform.is_null() {
            return None;
        }
        // Locate `VarHandle.exact` byte offset in `vh_class`'s flat layout.
        let (decl_cls, exact_field) = vh_class.resolve_field("exact", None).ok().flatten()?;
        let slot = decl_cls.field_storage_slot(&exact_field).ok()?;
        let (exact_byte_offset, _) = decl_cls.field_byte_offset(slot).ok()?;
        (vh_class, vform, exact_byte_offset, is_exact, fixed_type_by_class)
    };

    let member = thread
        .try_invoke(
            "java/lang/invoke/VarForm",
            "getMemberName(I)Ljava/lang/invoke/MemberName;",
            &[vform, Value::Int(i32::try_from(mode_ordinal).ok()?)],
        )
        .await
        .ok()?;
    if member.is_null() {
        return None;
    }

    let (clazz_val, acc_name, acc_type_val) = {
        let m = member.as_object_ref().ok()?;
        let clazz = m.value("clazz").ok()?;
        let name = m.value("name").ok()?.as_string().ok()?;
        let mtype = m.value("type").ok()?;
        if clazz.is_null() || mtype.is_null() {
            return None;
        }
        (clazz, name, mtype)
    };

    let acc_desc = {
        let cached = acc_type_val
            .as_object_ref()
            .ok()?
            .value("methodDescriptor")
            .ok()
            .filter(|v| !v.is_null())
            .and_then(|v| v.as_string().ok());
        if let Some(d) = cached {
            d
        } else {
            thread
                .try_invoke(
                    "java/lang/invoke/MethodType",
                    "toMethodDescriptorString()Ljava/lang/String;",
                    std::slice::from_ref(&acc_type_val),
                )
                .await
                .ok()?
                .as_string()
                .ok()?
        }
    };

    let acc_class =
        ristretto_intrinsics::java::lang::class::get_class_no_init(&**thread, &clazz_val)
            .await
            .ok()?;
    if acc_class.is_unloadable() {
        return None;
    }
    let acc_method = acc_class.method(&acc_name, &acc_desc)?;
    if !acc_method.is_static() || acc_method.is_native() {
        return None;
    }

    let acc_desc_j = JavaStr::cow_from_str(&acc_desc);
    let (acc_params, acc_ret) = FieldType::parse_method_descriptor(&acc_desc_j).ok()?;
    let site_desc_j = JavaStr::cow_from_str(site_descriptor);
    let (site_params, site_ret) = FieldType::parse_method_descriptor(&site_desc_j).ok()?;

    if acc_params.len() != site_params.len() + 1 {
        return None;
    }
    for (acc_ft, site_ft) in acc_params.iter().skip(1).zip(site_params.iter()) {
        if !same_varhandle_fast_erasure(acc_ft, site_ft) {
            return None;
        }
    }

    let vh_cname = vh_class.name();
    let is_byte_array_view =
        fixed_type_by_class && vh_cname.ends_with("$ArrayHandle");
    let exact_descriptor_match = if is_byte_array_view {
        // `VarHandleByteArrayAs*$ArrayHandle` erases the leading `byte[]` coordinate to `Object`
        // in its `VarForm` static accessor, while its true `accessModeType` requires `byte[]`.
        site_params
            .first()
            .is_some_and(|ft| matches!(ft, FieldType::Array(inner) if **inner == FieldType::Base(BaseType::Byte)))
            && acc_params
                .iter()
                .skip(2)
                .zip(site_params.iter().skip(1))
                .all(|(acc_ft, site_ft)| acc_ft == site_ft)
            && acc_ret == site_ret
    } else {
        acc_params
            .iter()
            .skip(1)
            .zip(site_params.iter())
            .all(|(acc_ft, site_ft)| acc_ft == site_ft)
            && acc_ret == site_ret
    };
    let allow_exact = fixed_type_by_class && exact_descriptor_match;
    if is_exact && !allow_exact {
        return None;
    }

    let (discard_return, ret_check_class) = match (&site_ret, &acc_ret) {
        (None, _) => (true, None),
        (Some(s), Some(a)) if s == a => (false, None),
        (Some(FieldType::Object(name)), Some(FieldType::Object(_) | FieldType::Array(_)))
            if name == "java/lang/Object" =>
        {
            (false, None)
        }
        (
            Some(site_ft @ (FieldType::Object(_) | FieldType::Array(_))),
            Some(FieldType::Object(_) | FieldType::Array(_)),
        ) => {
            let target_name = match site_ft {
                FieldType::Object(n) => n.clone(),
                FieldType::Array(_) => JavaStr::cow_from_str(&site_ft.descriptor()).into_owned(),
                FieldType::Base(_) => return None,
            };
            let target_cls =
                crate::instruction::resolve_symbolic_class(thread, caller_class, &target_name)
                    .await
                    .ok()?;
            if !caller_class.is_unloadable() && target_cls.is_unloadable() {
                return None;
            }
            (false, Some(target_cls))
        }
        _ => return None,
    };

    let _ = vh_class;
    let callee_fn = if let Some(existing) = compiler.lookup_fast_compiled(&acc_method) {
        existing
    } else {
        compiler
            .compile_fast_eager(vm, thread, &acc_class, &acc_method)
            .await?
    };

    let ret_check_class_ptr = ret_check_class
        .as_ref()
        .map_or(0usize, |c| Arc::as_ptr(c) as usize);
    let mut vh_flags = 0u32;
    if allow_exact {
        vh_flags |= VarHandleFastEntry::FLAG_ALLOW_EXACT;
    }
    if discard_return {
        vh_flags |= VarHandleFastEntry::FLAG_DISCARD_RETURN;
    }
    let entry = VarHandleFastEntry {
        recv_tid,
        exact_byte_offset,
        flags: vh_flags,
        _pad: 0,
        accessor_fn_ptr: AtomicUsize::new(callee_fn.entry_point_addr()),
        ret_check_class_ptr,
    };
    Some((entry, callee_fn, ret_check_class))
}
