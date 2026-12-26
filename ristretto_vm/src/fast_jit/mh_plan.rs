//! Synchronous compiled execution plans for frozen `ConstantCallSite` `MethodHandle` DAGs.
//!
//! Java 21 features such as `record` (`ObjectMethods.bootstrap` for `hashCode`, `equals`,
//! `toString`), string concatenation (`StringConcatFactory.makeConcatWithConstants`), and
//! `MethodHandles` combinators (`insertArguments`, `filterArguments`, `foldArguments`,
//! `guardWithTest`) return a frozen `ConstantCallSite` whose target is a tree of immutable
//! `BoundMethodHandle`, `DirectMethodHandle`, and `CountingWrapper` nodes.
//!
//! Without this module, every `invokedynamic` call to such a site marks `IndyIc::SLOW_ONLY`,
//! crosses `jit_fast_invokedynamic_slow` (`run_async_gc_safe_coop_then` + `FastStackSyncGuard`),
//! and walks `LambdaForm.names[]` through the async Rust `LambdaForm` interpreter (~40-50 us per
//! `LambdaForm` layer, >1,000 us per 4-field record `hashCode()`).
//!
//! At link time (inside `jit_fast_invokedynamic_slow`), [`try_compile_mh_plan_fast`] statically
//! specializes a frozen `ConstantCallSite`'s `MethodHandle` DAG into a flat sequence of
//! synchronous [`MhOp`] instructions whose leaf callees are pre-compiled [`FastFunction`]s and
//! whose leaf field reads use pre-resolved flat heap layouts. The resulting [`MhPlan`] is wrapped
//! in a standard `compile_sync_intrinsic_trampoline` [`FastFunction`] and installed in
//! `IndyIc::DIRECT_STATIC_FAST`, executing on the attached Fast-JIT mutator thread with zero
//! async transitions and zero `LambdaForm` reflection.
//!
//! Any unsupported `MethodHandle` shape, uninitialized target class, unloadable class mismatch,
//! or non-final polymorphic virtual target cleanly returns `Ok(None)` and falls back to the
//! existing `invoke_method_handle_for_indy` path with identical semantics.

use super::exceptions::record_error;
use super::indy::{is_holder_class, resolve_member_descriptor};
use super::{field_type_to_fast_kind, with_fast_jit_stack};
use crate::JavaError::{ClassCastException, NullPointerException};
use crate::{Thread, VM, flat_fast};
use ristretto_classfile::{
    BaseType, ClassAccessFlags, FieldAccessFlags, FieldType, MethodAccessFlags, ReferenceKind,
};
use ristretto_classloader::gc_object::{
    flat_read_field_raw, flat_write_field_raw, primitive_array_class_name,
};
use ristretto_classloader::{
    Class, FlatFieldKind, GcObject, RawFieldValue, StaticFieldStorage, Value,
};
use ristretto_gc::{GarbageCollector, HeapRef, ObjectHeader, TYPE_ID_DOUBLE_ARRAY};
use ristretto_intrinsics::java::lang::invoke::methodhandlenatives::MemberNameFlags;
use ristretto_jit::fast::{
    FastFieldKind, FastFunction, FastJitContext, FastMhOp, FastMhPlanSpec, FastMhReturnNarrow,
    FastShadowFrame, FastValueKind,
};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

/// Maximum number of virtual registers in a compiled [`MhPlan`].
const MAX_PLAN_REGS: usize = 128;
/// Maximum number of [`MhOp`] instructions in a compiled [`MhPlan`].
const MAX_PLAN_OPS: usize = 384;
/// Maximum recursion depth when inlining nested `BoundMethodHandle` / `LambdaForm` layers.
const MAX_INLINE_DEPTH: usize = 48;

/// Optional integer return narrowing matching the `invokedynamic` call-site return descriptor.
#[derive(Clone, Copy, Debug)]
enum ReturnNarrow {
    None,
    Boolean,
    Byte,
    Char,
    Short,
}

impl ReturnNarrow {
    fn from_return_type(ret_type: Option<&FieldType>) -> Self {
        match ret_type {
            Some(FieldType::Base(BaseType::Boolean)) => Self::Boolean,
            Some(FieldType::Base(BaseType::Byte)) => Self::Byte,
            Some(FieldType::Base(BaseType::Char)) => Self::Char,
            Some(FieldType::Base(BaseType::Short)) => Self::Short,
            _ => Self::None,
        }
    }

    #[inline]
    fn apply(self, bits: u64) -> i64 {
        match self {
            Self::None => bits as i64,
            Self::Boolean => i64::from((bits as i32) & 1),
            Self::Byte => i64::from((bits as i32) as i8),
            Self::Char => i64::from((bits as i32) as u16),
            Self::Short => i64::from((bits as i32) as i16),
        }
    }
}

/// Single synchronous operation inside a compiled [`MhPlan`].
#[derive(Debug)]
enum MhOp {
    /// Load a compile-time constant (primitive bit pattern or retained object header pointer).
    ConstBits { dst: u8, bits: u64 },
    /// Copy a register (and propagate its GC root if `dst_is_object` is set).
    Copy {
        dst: u8,
        src: u8,
        dst_is_object: bool,
    },
    /// Throw `NullPointerException` if `regs[obj_reg] == 0`.
    CheckNull { obj_reg: u8 },
    /// Evaluate `target_class.isInstance(regs[obj_reg])` as `0` or `1`.
    InstanceOf {
        dst: u8,
        obj_reg: u8,
        target_class: Arc<Class>,
        exact_type_id: Option<u32>,
        is_final_non_array: bool,
    },
    /// Verify `regs[obj_reg]` is `null` or an instance of `target_class`, throwing
    /// `ClassCastException` otherwise (matches `Class.cast(Object)`).
    CheckCast {
        obj_reg: u8,
        target_class: Arc<Class>,
        exact_type_id: Option<u32>,
        is_final_non_array: bool,
    },
    /// Read a flat instance field with null and receiver-type verification.
    GetInstanceField {
        dst: u8,
        dst_is_object: bool,
        obj_reg: u8,
        declaring_class: Arc<Class>,
        expected_type_id: Option<u32>,
        byte_offset: u32,
        kind: FlatFieldKind,
        is_volatile: bool,
        is_referent: bool,
    },
    /// Write a flat instance field with null, receiver-type, and optional reference value-type checks.
    PutInstanceField {
        obj_reg: u8,
        val_reg: u8,
        declaring_class: Arc<Class>,
        expected_type_id: Option<u32>,
        val_check_class: Option<Arc<Class>>,
        byte_offset: u32,
        kind: FlatFieldKind,
        is_volatile: bool,
        is_referent: bool,
    },
    /// Allocate a flat zeroed instance synchronously in the TLAB and invoke its compiled `<init>`.
    AllocAndInit {
        dst: u8,
        type_id: u32,
        alloc_size: u32,
        init_fn: Arc<FastFunction>,
        args: Box<[u8]>,
    },
    /// Read an already-initialized static field.
    GetStaticField {
        dst: u8,
        dst_is_object: bool,
        storage: Arc<StaticFieldStorage>,
        kind: FlatFieldKind,
        is_volatile: bool,
    },
    /// Write an already-initialized static field (with optional reference value-type check).
    PutStaticField {
        val_reg: u8,
        storage: Arc<StaticFieldStorage>,
        val_check_class: Option<Arc<Class>>,
        kind: FlatFieldKind,
        is_volatile: bool,
    },
    /// Invoke a pre-compiled `FastFunction` synchronously on the active `FastJitContext`.
    CallFast {
        dst: Option<u8>,
        dst_is_object: bool,
        callee: Arc<FastFunction>,
        args: Box<[u8]>,
        receiver_null_check: bool,
    },
    /// Inline `ObjectMethods.hashCombiner(II)I` (`31 * a + b`).
    HashCombine { dst: u8, a: u8, b: u8 },
    /// Inline `ObjectMethods.eq` for `int`/`byte`/`short`/`char`/`boolean` (`(a as i32) == (b as i32)`).
    EqI32 { dst: u8, a: u8, b: u8 },
    /// Inline `ObjectMethods.eq` for `long` or `Object` reference identity (`a == b`).
    EqI64 { dst: u8, a: u8, b: u8 },
    /// Inline `Boolean.hashCode(Z)I` (`(src & 1) != 0 ? 1231 : 1237`).
    BoolHashCode { dst: u8, src: u8 },
    /// Inline `Long.hashCode(J)I` (`(int)(src ^ (src >>> 32))`).
    LongHashCode { dst: u8, src: u8 },
    /// Branch to `target_pc` if `(regs[cond_reg] as i32) == 0`.
    BranchIfZero { cond_reg: u8, target_pc: u16 },
    /// Unconditional jump to `target_pc`.
    Jump { target_pc: u16 },
}

/// Immutable compiled execution plan for a frozen `ConstantCallSite` `MethodHandle` DAG.
#[derive(Debug)]
pub(crate) struct MhPlan {
    param_count: usize,
    num_regs: usize,
    has_calls_or_allocs: bool,
    ops: Box<[MhOp]>,
    result_reg: Option<u8>,
    ret_narrow: ReturnNarrow,
    /// Strong GC roots for constant objects embedded as raw pointers in [`MhOp::ConstBits`].
    _retained_objects: Box<[GcObject]>,
    /// Retained class owners referenced by field/type checks inside [`MhOp`].
    _retained_classes: Box<[Arc<Class>]>,
}

impl MhPlan {
    /// Returns the number of runtime call arguments expected by this compiled plan.
    #[inline]
    #[must_use]
    pub(crate) fn param_count(&self) -> usize {
        self.param_count
    }

    /// Attempts to lower this [`MhPlan`] into a [`FastMhPlanSpec`] for direct native Cranelift
    /// compilation (zero FFI, zero Rust interpreter loop).
    ///
    /// Returns `None` if any operation requires the Rust interpreter fallback (e.g. non-final
    /// `InstanceOf`/`CheckCast`, `PutInstanceField`, `PutStaticField`, `AllocAndInit`, referent
    /// field reads, or an unverified `GetInstanceField` occurring after a side-effecting call).
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub(crate) fn to_native_spec(
        &self,
        arg_kinds: &[FastValueKind],
        return_kind: FastValueKind,
        type_id_offset: u32,
        fallback_desc_ptr: usize,
    ) -> Option<FastMhPlanSpec> {
        if self.num_regs > MAX_PLAN_REGS || arg_kinds.len() != self.param_count {
            return None;
        }
        let ops_len = self.ops.len();
        let mut branch_targets = vec![false; ops_len + 1];
        for op in &self.ops {
            match *op {
                MhOp::BranchIfZero { target_pc, .. } | MhOp::Jump { target_pc } => {
                    let t = usize::from(target_pc);
                    if t > ops_len {
                        return None;
                    }
                    branch_targets[t] = true;
                }
                _ => {}
            }
        }

        // Registers proven non-null with exact `type_id` in the unconditional entry prefix,
        // and along the current straight-line path since the last merge point.
        let mut prefix_proven_tid: ahash::AHashMap<u8, u32> = ahash::AHashMap::default();
        let mut local_proven_tid: ahash::AHashMap<u8, u32> = ahash::AHashMap::default();
        let mut in_unconditional_prefix = true;
        let mut seen_side_effect = false;
        let mut native_ops = Vec::with_capacity(ops_len);

        for (pc, op) in self.ops.iter().enumerate() {
            if branch_targets[pc] {
                in_unconditional_prefix = false;
                local_proven_tid.clone_from(&prefix_proven_tid);
            }
            let written_dst: Option<u8> = match op {
                MhOp::ConstBits { dst, bits } => {
                    native_ops.push(FastMhOp::ConstBits {
                        dst: *dst,
                        bits: *bits,
                    });
                    Some(*dst)
                }
                MhOp::Copy {
                    dst,
                    src,
                    dst_is_object,
                } => {
                    native_ops.push(FastMhOp::Copy {
                        dst: *dst,
                        src: *src,
                        dst_is_object: *dst_is_object,
                    });
                    Some(*dst)
                }
                MhOp::CheckNull { obj_reg } => {
                    native_ops.push(FastMhOp::CheckNull {
                        obj_reg: *obj_reg,
                        can_fallback: !seen_side_effect,
                    });
                    None
                }
                MhOp::InstanceOf {
                    dst,
                    obj_reg,
                    exact_type_id,
                    is_final_non_array,
                    ..
                } => {
                    let tid = (*exact_type_id)?;
                    if !*is_final_non_array {
                        return None;
                    }
                    native_ops.push(FastMhOp::InstanceOfFinal {
                        dst: *dst,
                        obj_reg: *obj_reg,
                        exact_type_id: tid,
                    });
                    Some(*dst)
                }
                MhOp::CheckCast {
                    obj_reg,
                    exact_type_id,
                    is_final_non_array,
                    ..
                } => {
                    let tid = (*exact_type_id)?;
                    if !*is_final_non_array || seen_side_effect {
                        return None;
                    }
                    native_ops.push(FastMhOp::CheckCastFinal {
                        obj_reg: *obj_reg,
                        exact_type_id: tid,
                    });
                    None
                }
                MhOp::GetInstanceField {
                    dst,
                    dst_is_object,
                    obj_reg,
                    expected_type_id,
                    byte_offset,
                    kind,
                    is_volatile,
                    is_referent,
                    ..
                } => {
                    if *is_referent {
                        return None;
                    }
                    let tid = (*expected_type_id)?;
                    let already_proven = local_proven_tid.get(obj_reg) == Some(&tid);
                    if !already_proven && seen_side_effect {
                        return None;
                    }
                    native_ops.push(FastMhOp::GetInstanceField {
                        dst: *dst,
                        dst_is_object: *dst_is_object,
                        obj_reg: *obj_reg,
                        expected_type_id: tid,
                        byte_offset: *byte_offset,
                        kind: flat_to_fast_field_kind(*kind),
                        is_volatile: *is_volatile,
                        skip_null_and_type_check: already_proven,
                    });
                    if !already_proven {
                        local_proven_tid.insert(*obj_reg, tid);
                        if in_unconditional_prefix {
                            prefix_proven_tid.insert(*obj_reg, tid);
                        }
                    }
                    Some(*dst)
                }
                MhOp::GetStaticField {
                    dst,
                    dst_is_object,
                    storage,
                    kind,
                    is_volatile,
                } => {
                    native_ops.push(FastMhOp::GetStaticField {
                        dst: *dst,
                        dst_is_object: *dst_is_object,
                        cell_ptr: storage.raw_cell_ptr() as usize,
                        kind: flat_to_fast_field_kind(*kind),
                        is_volatile: *is_volatile,
                    });
                    Some(*dst)
                }
                MhOp::HashCombine { dst, a, b } => {
                    native_ops.push(FastMhOp::HashCombine {
                        dst: *dst,
                        a: *a,
                        b: *b,
                    });
                    Some(*dst)
                }
                MhOp::EqI32 { dst, a, b } => {
                    native_ops.push(FastMhOp::EqI32 {
                        dst: *dst,
                        a: *a,
                        b: *b,
                    });
                    Some(*dst)
                }
                MhOp::EqI64 { dst, a, b } => {
                    native_ops.push(FastMhOp::EqI64 {
                        dst: *dst,
                        a: *a,
                        b: *b,
                    });
                    Some(*dst)
                }
                MhOp::BoolHashCode { dst, src } => {
                    native_ops.push(FastMhOp::BoolHashCode {
                        dst: *dst,
                        src: *src,
                    });
                    Some(*dst)
                }
                MhOp::LongHashCode { dst, src } => {
                    native_ops.push(FastMhOp::LongHashCode {
                        dst: *dst,
                        src: *src,
                    });
                    Some(*dst)
                }
                MhOp::CallFast {
                    dst,
                    dst_is_object,
                    callee,
                    args,
                    receiver_null_check,
                } => {
                    let fn_ptr = callee.entry_point_addr();
                    if fn_ptr == 0 {
                        return None;
                    }
                    native_ops.push(FastMhOp::CallFast {
                        dst: *dst,
                        dst_is_object: *dst_is_object,
                        fn_ptr,
                        args: args.clone(),
                        receiver_null_check: *receiver_null_check,
                        can_fallback_npe: !seen_side_effect,
                    });
                    seen_side_effect = true;
                    *dst
                }
                MhOp::BranchIfZero {
                    cond_reg,
                    target_pc,
                } => {
                    in_unconditional_prefix = false;
                    native_ops.push(FastMhOp::BranchIfZero {
                        cond_reg: *cond_reg,
                        target_pc: *target_pc,
                    });
                    None
                }
                MhOp::Jump { target_pc } => {
                    in_unconditional_prefix = false;
                    native_ops.push(FastMhOp::Jump {
                        target_pc: *target_pc,
                    });
                    None
                }
                MhOp::PutInstanceField { .. }
                | MhOp::PutStaticField { .. }
                | MhOp::AllocAndInit { .. } => return None,
            };
            if let Some(d) = written_dst {
                local_proven_tid.remove(&d);
                prefix_proven_tid.remove(&d);
            }
        }

        let ret_narrow = match self.ret_narrow {
            ReturnNarrow::None => FastMhReturnNarrow::None,
            ReturnNarrow::Boolean => FastMhReturnNarrow::Boolean,
            ReturnNarrow::Byte => FastMhReturnNarrow::Byte,
            ReturnNarrow::Char => FastMhReturnNarrow::Char,
            ReturnNarrow::Short => FastMhReturnNarrow::Short,
        };

        Some(FastMhPlanSpec {
            num_regs: self.num_regs,
            arg_kinds: arg_kinds.to_vec(),
            return_kind,
            ops: native_ops,
            result_reg: self.result_reg,
            ret_narrow,
            type_id_offset,
            fallback_desc_ptr,
        })
    }
}

#[cfg(not(target_family = "wasm"))]
#[inline]
fn flat_to_fast_field_kind(kind: FlatFieldKind) -> FastFieldKind {
    match kind {
        FlatFieldKind::Boolean => FastFieldKind::Boolean,
        FlatFieldKind::Byte => FastFieldKind::Byte,
        FlatFieldKind::Char => FastFieldKind::Char,
        FlatFieldKind::Short => FastFieldKind::Short,
        FlatFieldKind::Int => FastFieldKind::Int,
        FlatFieldKind::Long => FastFieldKind::Long,
        FlatFieldKind::Float => FastFieldKind::Float,
        FlatFieldKind::Double => FastFieldKind::Double,
        FlatFieldKind::Reference => FastFieldKind::Reference,
    }
}

/// Executes a compiled [`MhPlan`] synchronously on the attached Fast-JIT mutator thread.
///
/// # Safety invariants
/// - `jit_ctx` is live and synced in from the calling Fast-JIT frame.
/// - All reference parameters in `raw_args` are rooted by the caller's `FastShadowFrame`.
/// - Constant object pointers in [`MhOp::ConstBits`] are kept alive by `plan._retained_objects`,
///   which is retained in the trampoline's `FastIcTable` for the lifetime of the `FastFunction`.
/// - Every runtime-produced non-null object register is rooted in the stack-local `roots` array
///   for the duration of this call so any GC triggered inside a nested [`MhOp::CallFast`] traces
///   all live intermediate values.
#[expect(
    clippy::too_many_lines,
    reason = "tight synchronous VM dispatch loop for compiled MethodHandle plans"
)]
pub(super) fn execute_mh_plan(
    jit_ctx: &mut FastJitContext,
    vm_ctx: &mut super::FastVmContext<'_>,
    plan: &MhPlan,
    raw_args: &[u64],
) -> i64 {
    let mut small_regs = [0u64; 16];
    let mut big_regs: Vec<u64>;
    let regs: &mut [u64] = if plan.num_regs <= small_regs.len() {
        &mut small_regs[..plan.num_regs]
    } else {
        big_regs = vec![0u64; plan.num_regs];
        &mut big_regs
    };
    let needs_roots = plan.has_calls_or_allocs;
    let mut small_roots: [Option<GcObject>; 16] = [const { None }; 16];
    let mut big_roots: Vec<Option<GcObject>>;
    let roots: &mut [Option<GcObject>] = if !needs_roots {
        &mut []
    } else if plan.num_regs <= small_roots.len() {
        &mut small_roots[..plan.num_regs]
    } else {
        big_roots = vec![None; plan.num_regs];
        &mut big_roots
    };

    if let Some(dst_slice) = regs.get_mut(..plan.param_count)
        && let Some(src_slice) = raw_args.get(..plan.param_count)
    {
        dst_slice.copy_from_slice(src_slice);
    }

    let mut call_buf = [0u64; 12];
    let mut heap_call_buf: Vec<u64> = Vec::new();
    let ops = &plan.ops;
    let mut pc = 0usize;

    while let Some(op) = ops.get(pc) {
        pc += 1;
        match op {
            MhOp::ConstBits { dst, bits } => {
                let idx = usize::from(*dst);
                if let Some(slot) = regs.get_mut(idx) {
                    *slot = *bits;
                }
                if needs_roots && let Some(root) = roots.get_mut(idx) {
                    *root = None;
                }
            }
            MhOp::Copy {
                dst,
                src,
                dst_is_object,
            } => {
                let src_idx = usize::from(*src);
                let dst_idx = usize::from(*dst);
                let val = regs.get(src_idx).copied().unwrap_or(0);
                if let Some(slot) = regs.get_mut(dst_idx) {
                    *slot = val;
                }
                if needs_roots && *dst_is_object {
                    let cloned = roots.get(src_idx).and_then(Clone::clone);
                    if let Some(root) = roots.get_mut(dst_idx) {
                        *root = cloned;
                    }
                }
            }
            MhOp::CheckNull { obj_reg } => {
                if regs.get(usize::from(*obj_reg)).copied().unwrap_or(0) == 0 {
                    return record_plan_error(jit_ctx, vm_ctx, NullPointerException(None).into());
                }
            }
            MhOp::InstanceOf {
                dst,
                obj_reg,
                target_class,
                exact_type_id,
                is_final_non_array,
            } => {
                let obj_bits = regs.get(usize::from(*obj_reg)).copied().unwrap_or(0);
                let matches = if obj_bits == 0 {
                    false
                } else {
                    let href = HeapRef(obj_bits as usize as *mut ObjectHeader);
                    let tid = flat_fast::header_type_id(href);
                    if *exact_type_id == Some(tid) {
                        true
                    } else if *is_final_non_array {
                        false
                    } else {
                        is_heap_ref_instance_of_sync(vm_ctx.gc, href, tid, target_class)
                    }
                };
                if let Some(slot) = regs.get_mut(usize::from(*dst)) {
                    *slot = u64::from(matches);
                }
            }
            MhOp::CheckCast {
                obj_reg,
                target_class,
                exact_type_id,
                is_final_non_array,
            } => {
                let obj_bits = regs.get(usize::from(*obj_reg)).copied().unwrap_or(0);
                if obj_bits != 0 {
                    let href = HeapRef(obj_bits as usize as *mut ObjectHeader);
                    let tid = flat_fast::header_type_id(href);
                    let ok = if *exact_type_id == Some(tid) {
                        true
                    } else if *is_final_non_array {
                        false
                    } else {
                        is_heap_ref_instance_of_sync(vm_ctx.gc, href, tid, target_class)
                    };
                    if !ok {
                        return record_plan_error(
                            jit_ctx,
                            vm_ctx,
                            ClassCastException {
                                source_class_name: flat_fast::header_class_ref(vm_ctx.gc, href)
                                    .map_or_else(|| "Object".to_owned(), |c| c.name().to_owned()),
                                target_class_name: target_class.name().to_owned(),
                            }
                            .into(),
                        );
                    }
                }
            }
            MhOp::GetInstanceField {
                dst,
                dst_is_object,
                obj_reg,
                declaring_class,
                expected_type_id,
                byte_offset,
                kind,
                is_volatile,
                is_referent,
            } => {
                let obj_bits = regs.get(usize::from(*obj_reg)).copied().unwrap_or(0);
                if obj_bits == 0 {
                    return record_plan_error(jit_ctx, vm_ctx, NullPointerException(None).into());
                }
                let ptr = obj_bits as usize as *mut ObjectHeader;
                let href = HeapRef(ptr);
                let tid = flat_fast::header_type_id(href);
                if *expected_type_id != Some(tid) {
                    let ok = flat_fast::header_class_ref(vm_ctx.gc, href)
                        .is_some_and(|obj_cls| is_subclass_of_sync(obj_cls, declaring_class));
                    if !ok {
                        return record_plan_error(
                            jit_ctx,
                            vm_ctx,
                            ClassCastException {
                                source_class_name: flat_fast::header_class_ref(vm_ctx.gc, href)
                                    .map_or_else(|| "Object".to_owned(), |c| c.name().to_owned()),
                                target_class_name: declaring_class.name().to_owned(),
                            }
                            .into(),
                        );
                    }
                }
                // SAFETY: `ptr` is non-null, rooted (via caller frame, retained constants, or
                // `roots`), and verified above to be an instance of `declaring_class`.
                let raw = unsafe {
                    flat_read_field_raw(
                        vm_ctx.gc,
                        ptr,
                        *byte_offset,
                        *kind,
                        *is_volatile,
                        *is_referent,
                    )
                };
                let bits = raw_field_to_u64(raw);
                let dst_idx = usize::from(*dst);
                if let Some(slot) = regs.get_mut(dst_idx) {
                    *slot = bits;
                }
                if needs_roots && *dst_is_object && let Some(root) = roots.get_mut(dst_idx) {
                    *root = if bits == 0 {
                        None
                    } else {
                        GcObject::from_heap_ref_rooted(
                            vm_ctx.gc,
                            HeapRef(bits as usize as *mut ObjectHeader),
                        )
                    };
                }
            }
            MhOp::PutInstanceField {
                obj_reg,
                val_reg,
                declaring_class,
                expected_type_id,
                val_check_class,
                byte_offset,
                kind,
                is_volatile,
                is_referent,
            } => {
                let obj_bits = regs.get(usize::from(*obj_reg)).copied().unwrap_or(0);
                if obj_bits == 0 {
                    return record_plan_error(jit_ctx, vm_ctx, NullPointerException(None).into());
                }
                let ptr = obj_bits as usize as *mut ObjectHeader;
                let href = HeapRef(ptr);
                let tid = flat_fast::header_type_id(href);
                if *expected_type_id != Some(tid) {
                    let ok = flat_fast::header_class_ref(vm_ctx.gc, href)
                        .is_some_and(|obj_cls| is_subclass_of_sync(obj_cls, declaring_class));
                    if !ok {
                        return record_plan_error(
                            jit_ctx,
                            vm_ctx,
                            ClassCastException {
                                source_class_name: flat_fast::header_class_ref(vm_ctx.gc, href)
                                    .map_or_else(|| "Object".to_owned(), |c| c.name().to_owned()),
                                target_class_name: declaring_class.name().to_owned(),
                            }
                            .into(),
                        );
                    }
                }
                let val_bits = regs.get(usize::from(*val_reg)).copied().unwrap_or(0);
                if let Some(target_cls) = val_check_class
                    && val_bits != 0
                {
                    let vhref = HeapRef(val_bits as usize as *mut ObjectHeader);
                    let vtid = flat_fast::header_type_id(vhref);
                    let ok = is_heap_ref_instance_of_sync(vm_ctx.gc, vhref, vtid, target_cls);
                    if !ok {
                        return record_plan_error(
                            jit_ctx,
                            vm_ctx,
                            ClassCastException {
                                source_class_name: flat_fast::header_class_ref(vm_ctx.gc, vhref)
                                    .map_or_else(|| "Object".to_owned(), |c| c.name().to_owned()),
                                target_class_name: target_cls.name().to_owned(),
                            }
                            .into(),
                        );
                    }
                }
                let raw_val = u64_to_raw_field(*kind, val_bits);
                // SAFETY: `ptr` is non-null, rooted, and verified to be an instance of `declaring_class`.
                if let Err(err) = unsafe {
                    flat_write_field_raw(
                        vm_ctx.gc,
                        ptr,
                        *byte_offset,
                        *kind,
                        raw_val,
                        *is_volatile,
                        *is_referent,
                    )
                } {
                    return record_plan_error(jit_ctx, vm_ctx, err.into());
                }
            }
            MhOp::AllocAndInit {
                dst,
                type_id,
                alloc_size,
                init_fn,
                args,
            } => {
                let href = match vm_ctx.gc_ctx.jit_alloc_flat_slow(
                    jit_ctx.tlab_cursor,
                    jit_ctx.tlab_span_start,
                    jit_ctx.local_alloc_objects,
                    jit_ctx.shadow_frame_top.cast(),
                    *alloc_size as usize,
                    *type_id,
                    0,
                    0,
                ) {
                    Ok((href, cur, lim, mw)) => {
                        jit_ctx.tlab_cursor = cur;
                        jit_ctx.tlab_limit = lim;
                        jit_ctx.tlab_span_start = cur;
                        jit_ctx.alloc_mark_word = mw;
                        jit_ctx.local_alloc_objects = 0;
                        href
                    }
                    Err(err) => {
                        return record_plan_error(jit_ctx, vm_ctx, err.into());
                    }
                };
                let new_bits = href.0 as usize as u64;
                let dst_idx = usize::from(*dst);
                if let Some(slot) = regs.get_mut(dst_idx) {
                    *slot = new_bits;
                }
                if let Some(root) = roots.get_mut(dst_idx) {
                    *root = GcObject::from_heap_ref_rooted(vm_ctx.gc, href);
                }
                let total = args.len() + 1;
                let call_args: &[u64] = if total <= call_buf.len() {
                    call_buf[0] = new_bits;
                    for (i, &r) in args.iter().enumerate() {
                        if let Some(slot) = call_buf.get_mut(i + 1) {
                            *slot = regs.get(usize::from(r)).copied().unwrap_or(0);
                        }
                    }
                    call_buf.get(..total).unwrap_or(&[])
                } else {
                    heap_call_buf.clear();
                    heap_call_buf.push(new_bits);
                    for &r in args {
                        heap_call_buf.push(regs.get(usize::from(r)).copied().unwrap_or(0));
                    }
                    &heap_call_buf
                };
                let _ = with_fast_jit_stack(|| {
                    // SAFETY: `jit_ctx` is live, `new_bits` is rooted in `roots[dst]`, and args are rooted.
                    unsafe { init_fn.call_raw(jit_ctx, call_args) }
                });
                if jit_ctx.pending_exception != 0 {
                    return 0;
                }
            }
            MhOp::GetStaticField {
                dst,
                dst_is_object,
                storage,
                kind,
                is_volatile,
            } => {
                let bits = storage.load_raw(*is_volatile);
                let encoded = match kind {
                    FlatFieldKind::Boolean
                    | FlatFieldKind::Byte
                    | FlatFieldKind::Char
                    | FlatFieldKind::Short
                    | FlatFieldKind::Int => i64::from(bits as i32) as u64,
                    FlatFieldKind::Float => u64::from(bits as u32),
                    FlatFieldKind::Long | FlatFieldKind::Double | FlatFieldKind::Reference => bits,
                };
                let dst_idx = usize::from(*dst);
                if let Some(slot) = regs.get_mut(dst_idx) {
                    *slot = encoded;
                }
                if needs_roots && *dst_is_object && let Some(root) = roots.get_mut(dst_idx) {
                    *root = if encoded == 0 {
                        None
                    } else {
                        GcObject::from_heap_ref_rooted(
                            vm_ctx.gc,
                            HeapRef(encoded as usize as *mut ObjectHeader),
                        )
                    };
                }
            }
            MhOp::PutStaticField {
                val_reg,
                storage,
                val_check_class,
                kind,
                is_volatile,
            } => {
                let val_bits = regs.get(usize::from(*val_reg)).copied().unwrap_or(0);
                if let Some(target_cls) = val_check_class
                    && val_bits != 0
                {
                    let vhref = HeapRef(val_bits as usize as *mut ObjectHeader);
                    let vtid = flat_fast::header_type_id(vhref);
                    let ok = is_heap_ref_instance_of_sync(vm_ctx.gc, vhref, vtid, target_cls);
                    if !ok {
                        return record_plan_error(
                            jit_ctx,
                            vm_ctx,
                            ClassCastException {
                                source_class_name: flat_fast::header_class_ref(vm_ctx.gc, vhref)
                                    .map_or_else(|| "Object".to_owned(), |c| c.name().to_owned()),
                                target_class_name: target_cls.name().to_owned(),
                            }
                            .into(),
                        );
                    }
                }
                match kind {
                    FlatFieldKind::Boolean => {
                        storage.store_primitive_raw(
                            u64::from((val_bits as i32) & 1 != 0),
                            *is_volatile,
                        );
                    }
                    FlatFieldKind::Byte => {
                        storage.store_primitive_raw(
                            i64::from((val_bits as i32) as i8) as u64,
                            *is_volatile,
                        );
                    }
                    FlatFieldKind::Char => {
                        storage.store_primitive_raw(
                            u64::from((val_bits as i32) as u16),
                            *is_volatile,
                        );
                    }
                    FlatFieldKind::Short => {
                        storage.store_primitive_raw(
                            i64::from((val_bits as i32) as i16) as u64,
                            *is_volatile,
                        );
                    }
                    FlatFieldKind::Int => {
                        storage.store_primitive_raw(i64::from(val_bits as i32) as u64, *is_volatile);
                    }
                    FlatFieldKind::Float => {
                        storage.store_primitive_raw(u64::from(val_bits as u32), *is_volatile);
                    }
                    FlatFieldKind::Long | FlatFieldKind::Double => {
                        storage.store_primitive_raw(val_bits, *is_volatile);
                    }
                    FlatFieldKind::Reference => {
                        let new_val = if val_bits == 0 {
                            Value::Object(None)
                        } else {
                            Value::Object(GcObject::from_heap_ref_rooted(
                                vm_ctx.gc,
                                HeapRef(val_bits as usize as *mut ObjectHeader),
                            ))
                        };
                        let mut guard = storage
                            .write()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        *guard = new_val;
                    }
                }
            }
            MhOp::CallFast {
                dst,
                dst_is_object,
                callee,
                args,
                receiver_null_check,
            } => {
                if *receiver_null_check
                    && args
                        .first()
                        .and_then(|&r| regs.get(usize::from(r)).copied())
                        .unwrap_or(0)
                        == 0
                {
                    return record_plan_error(jit_ctx, vm_ctx, NullPointerException(None).into());
                }
                let call_args: &[u64] = if args.len() <= call_buf.len() {
                    for (i, &r) in args.iter().enumerate() {
                        if let Some(slot) = call_buf.get_mut(i) {
                            *slot = regs.get(usize::from(r)).copied().unwrap_or(0);
                        }
                    }
                    call_buf.get(..args.len()).unwrap_or(&[])
                } else {
                    heap_call_buf.clear();
                    for &r in args {
                        heap_call_buf.push(regs.get(usize::from(r)).copied().unwrap_or(0));
                    }
                    &heap_call_buf
                };

                let ret = with_fast_jit_stack(|| {
                    // SAFETY: `jit_ctx` is live and synced in, all reference arguments are rooted
                    // by the caller's `FastShadowFrame`, `plan._retained_objects`, or `roots`.
                    unsafe { callee.call_raw(jit_ctx, call_args) }
                });
                if jit_ctx.pending_exception != 0 {
                    return 0;
                }
                if let Some(dst_reg) = *dst {
                    let dst_idx = usize::from(dst_reg);
                    if let Some(slot) = regs.get_mut(dst_idx) {
                        *slot = ret;
                    }
                    if needs_roots && *dst_is_object && let Some(root) = roots.get_mut(dst_idx) {
                        *root = if ret == 0 {
                            None
                        } else {
                            GcObject::from_heap_ref_rooted(
                                vm_ctx.gc,
                                HeapRef(ret as usize as *mut ObjectHeader),
                            )
                        };
                    }
                }
            }
            MhOp::HashCombine { dst, a, b } => {
                let va = regs.get(usize::from(*a)).copied().unwrap_or(0) as i32;
                let vb = regs.get(usize::from(*b)).copied().unwrap_or(0) as i32;
                let combined = va.wrapping_mul(31).wrapping_add(vb);
                if let Some(slot) = regs.get_mut(usize::from(*dst)) {
                    *slot = i64::from(combined) as u64;
                }
            }
            MhOp::EqI32 { dst, a, b } => {
                let va = regs.get(usize::from(*a)).copied().unwrap_or(0) as i32;
                let vb = regs.get(usize::from(*b)).copied().unwrap_or(0) as i32;
                if let Some(slot) = regs.get_mut(usize::from(*dst)) {
                    *slot = u64::from(va == vb);
                }
            }
            MhOp::EqI64 { dst, a, b } => {
                let va = regs.get(usize::from(*a)).copied().unwrap_or(0);
                let vb = regs.get(usize::from(*b)).copied().unwrap_or(0);
                if let Some(slot) = regs.get_mut(usize::from(*dst)) {
                    *slot = u64::from(va == vb);
                }
            }
            MhOp::BoolHashCode { dst, src } => {
                let v = regs.get(usize::from(*src)).copied().unwrap_or(0);
                if let Some(slot) = regs.get_mut(usize::from(*dst)) {
                    *slot = if (v & 1) != 0 { 1231 } else { 1237 };
                }
            }
            MhOp::LongHashCode { dst, src } => {
                let v = regs.get(usize::from(*src)).copied().unwrap_or(0);
                let h = (v ^ (v >> 32)) as i32;
                if let Some(slot) = regs.get_mut(usize::from(*dst)) {
                    *slot = i64::from(h) as u64;
                }
            }
            MhOp::BranchIfZero {
                cond_reg,
                target_pc,
            } => {
                let cond = regs.get(usize::from(*cond_reg)).copied().unwrap_or(0) as i32;
                if cond == 0 {
                    pc = usize::from(*target_pc);
                }
            }
            MhOp::Jump { target_pc } => {
                pc = usize::from(*target_pc);
            }
        }
    }

    plan.result_reg
        .and_then(|r| regs.get(usize::from(r)).copied())
        .map_or(0, |bits| plan.ret_narrow.apply(bits))
}

#[cold]
fn record_plan_error(
    jit_ctx: &mut FastJitContext,
    vm_ctx: &mut super::FastVmContext<'_>,
    err: crate::Error,
) -> i64 {
    let bci = if jit_ctx.shadow_frame_top.is_null() {
        0
    } else {
        // SAFETY: `shadow_frame_top` points to the caller's live `FastShadowFrame`.
        unsafe { (*jit_ctx.shadow_frame_top.cast::<FastShadowFrame>()).current_bci as i32 }
    };
    record_error(jit_ctx, vm_ctx, bci, err);
    0
}

#[inline]
fn raw_field_to_u64(raw: RawFieldValue) -> u64 {
    match raw {
        RawFieldValue::Int(v) => i64::from(v) as u64,
        RawFieldValue::Long(v) => v as u64,
        RawFieldValue::Float(v) => u64::from(v.to_bits()),
        RawFieldValue::Double(v) => v.to_bits(),
        RawFieldValue::Object(href) => href.0 as usize as u64,
    }
}

#[inline]
fn u64_to_raw_field(kind: FlatFieldKind, bits: u64) -> RawFieldValue {
    match kind {
        FlatFieldKind::Boolean
        | FlatFieldKind::Byte
        | FlatFieldKind::Char
        | FlatFieldKind::Short
        | FlatFieldKind::Int => RawFieldValue::Int(bits as i32),
        FlatFieldKind::Long => RawFieldValue::Long(bits as i64),
        FlatFieldKind::Float => RawFieldValue::Float(f32::from_bits(bits as u32)),
        FlatFieldKind::Double => RawFieldValue::Double(f64::from_bits(bits)),
        FlatFieldKind::Reference => {
            RawFieldValue::Object(HeapRef(bits as usize as *mut ObjectHeader))
        }
    }
}

fn is_subclass_of_sync(obj_cls: &Class, target: &Arc<Class>) -> bool {
    if std::ptr::eq(obj_cls, target.as_ref()) {
        return true;
    }
    let mut current = obj_cls.parent().ok().flatten();
    while let Some(cls) = current {
        if Arc::ptr_eq(&cls, target) {
            return true;
        }
        current = cls.parent().ok().flatten();
    }
    false
}

fn is_heap_ref_instance_of_sync(
    gc: &Arc<GarbageCollector>,
    href: HeapRef,
    tid: u32,
    target: &Arc<Class>,
) -> bool {
    if target.name() == "java/lang/Object" {
        return true;
    }
    if tid <= TYPE_ID_DOUBLE_ARRAY {
        return primitive_array_class_name(tid).is_some_and(|p| {
            target.name() == p
                || matches!(
                    target.name(),
                    "java/lang/Object" | "java/lang/Cloneable" | "java/io/Serializable"
                )
        });
    }
    flat_fast::header_class_ref(gc, href).is_some_and(|obj_cls| {
        if target.is_array() || obj_cls.is_array() {
            ristretto_types::try_is_assignable_from_sync(target, obj_cls).unwrap_or(false)
        } else {
            is_instance_of_sync(obj_cls, target)
        }
    })
}

fn is_instance_of_sync(obj_cls: &Class, target: &Arc<Class>) -> bool {
    if std::ptr::eq(obj_cls, target.as_ref()) || target.name() == "java/lang/Object" {
        return true;
    }
    if target.is_interface() {
        return implements_interface_sync(obj_cls, target);
    }
    is_subclass_of_sync(obj_cls, target)
}

fn implements_interface_sync(cls: &Class, target_iface: &Arc<Class>) -> bool {
    if let Ok(ifaces) = cls.interfaces() {
        for iface in ifaces {
            if Arc::ptr_eq(&iface, target_iface) || implements_interface_sync(&iface, target_iface)
            {
                return true;
            }
        }
    }
    if let Ok(Some(parent)) = cls.parent() {
        return implements_interface_sync(&parent, target_iface);
    }
    false
}

/// Compile-time value tracked during `LambdaForm` DAG lowering.
#[derive(Clone)]
enum PlanVal {
    /// Runtime register holding a value of the given [`FastValueKind`].
    Reg { reg: u8, kind: FastValueKind },
    /// Compile-time constant Java [`Value`] (may be a `MethodHandle`, `Class`, `String`,
    /// boxed primitive wrapper, or unboxed primitive).
    Const(Value),
    /// Conditional `MethodHandle` produced by `MethodHandleImpl.selectAlternative`.
    ConditionalMh {
        cond_reg: u8,
        true_mh: Value,
        false_mh: Value,
    },
    /// Void / unused value.
    Void,
}

struct PlanBuilder<'a> {
    vm: &'a Arc<VM>,
    thread: &'a Arc<Thread>,
    gc: &'a Arc<GarbageCollector>,
    caller_unloadable: bool,
    allow_unloadable_classes: bool,
    next_reg: usize,
    ops: Vec<MhOp>,
    retained_objects: Vec<GcObject>,
    retained_classes: Vec<Arc<Class>>,
}

impl<'a> PlanBuilder<'a> {
    fn new(
        vm: &'a Arc<VM>,
        thread: &'a Arc<Thread>,
        gc: &'a Arc<GarbageCollector>,
        caller_unloadable: bool,
        allow_unloadable_classes: bool,
        param_count: usize,
    ) -> Self {
        Self {
            vm,
            thread,
            gc,
            caller_unloadable,
            allow_unloadable_classes,
            next_reg: param_count,
            ops: Vec::new(),
            retained_objects: Vec::new(),
            retained_classes: Vec::new(),
        }
    }

    fn alloc_reg(&mut self) -> Option<u8> {
        if self.next_reg >= MAX_PLAN_REGS {
            return None;
        }
        let reg = u8::try_from(self.next_reg).ok()?;
        self.next_reg += 1;
        Some(reg)
    }

    fn push_op(&mut self, op: MhOp) -> Option<usize> {
        if self.ops.len() >= MAX_PLAN_OPS {
            return None;
        }
        let idx = self.ops.len();
        self.ops.push(op);
        Some(idx)
    }

    fn retain_class(&mut self, class: &Arc<Class>) -> bool {
        if !self.caller_unloadable && !self.allow_unloadable_classes && class.is_unloadable() {
            return false;
        }
        if !self.retained_classes.iter().any(|c| Arc::ptr_eq(c, class)) {
            self.retained_classes.push(class.clone());
        }
        true
    }

    fn materialize_val(&mut self, val: &PlanVal, expected_kind: FastValueKind) -> Option<u8> {
        match val {
            PlanVal::Reg { reg, kind } => {
                if *kind == expected_kind {
                    Some(*reg)
                } else {
                    None
                }
            }
            PlanVal::Const(java_val) => {
                let bits = self.encode_const_bits(java_val, expected_kind)?;
                let dst = self.alloc_reg()?;
                self.push_op(MhOp::ConstBits { dst, bits })?;
                Some(dst)
            }
            PlanVal::ConditionalMh { .. } | PlanVal::Void => None,
        }
    }

    fn encode_const_bits(&mut self, value: &Value, expected_kind: FastValueKind) -> Option<u64> {
        match expected_kind {
            FastValueKind::Int => match value {
                Value::Int(v) => Some(i64::from(*v) as u64),
                Value::Object(Some(_)) => unbox_int_wrapper(value).map(|v| i64::from(v) as u64),
                _ => None,
            },
            FastValueKind::Long => match value {
                Value::Long(v) => Some(*v as u64),
                Value::Object(Some(_)) => unbox_long_wrapper(value).map(|v| v as u64),
                _ => None,
            },
            FastValueKind::Float => match value {
                Value::Float(v) => Some(u64::from(v.to_bits())),
                Value::Object(Some(_)) => unbox_float_wrapper(value).map(|v| u64::from(v.to_bits())),
                _ => None,
            },
            FastValueKind::Double => match value {
                Value::Double(v) => Some(v.to_bits()),
                Value::Object(Some(_)) => unbox_double_wrapper(value).map(f64::to_bits),
                _ => None,
            },
            FastValueKind::Object => match value {
                Value::Object(None) => Some(0),
                Value::Object(Some(obj)) => {
                    let obj_class = obj.object_class().ok()?;
                    if !self.caller_unloadable && obj_class.is_unloadable() {
                        return None;
                    }
                    let bits = obj.header_ptr() as usize as u64;
                    self.retained_objects.push(obj.clone());
                    Some(bits)
                }
                _ => None,
            },
            FastValueKind::Void => None,
        }
    }

    fn lower_method_handle<'b>(
        &'b mut self,
        mh: &'b Value,
        args: &'b [PlanVal],
        depth: usize,
        in_conditional: bool,
    ) -> Pin<Box<dyn Future<Output = crate::Result<Option<PlanVal>>> + Send + 'b>> {
        Box::pin(async move {
            if depth > MAX_INLINE_DEPTH {
                return Ok(None);
            }
            let (mh_class, member_opt, form_opt, target_opt) = {
                let Ok(obj) = mh.as_object_ref() else {
                    return Ok(None);
                };
                let cls = obj.class().name().to_owned();
                let member = obj.value("member").ok().filter(|v| !v.is_null());
                let form = obj.value("form").ok().filter(|v| !v.is_null());
                let target = if cls == "java/lang/invoke/MethodHandleImpl$CountingWrapper" {
                    obj.value("target").ok().filter(|v| !v.is_null())
                } else {
                    None
                };
                (cls, member, form, target)
            };

            // CountingWrapper has a `private final MethodHandle target` and only maintains a
            // HotSpot inlining counter; its functional behavior is identical to `target`.
            if let Some(target) = target_opt {
                return self
                    .lower_method_handle(&target, args, depth + 1, in_conditional)
                    .await;
            }

            // DirectMethodHandle$Constructor: allocate flat zeroed instance + call compiled `<init>`.
            if mh_class == "java/lang/invoke/DirectMethodHandle$Constructor" {
                return self.lower_dmh_constructor(mh, args).await;
            }

            // DirectMethodHandle leaves: compile directly to GetInstanceField / PutInstanceField /
            // GetStaticField / InstanceOf / CallFast without walking DMH's `internalMemberName`.
            if matches!(
                mh_class.as_str(),
                "java/lang/invoke/DirectMethodHandle"
                    | "java/lang/invoke/DirectMethodHandle$Special"
                    | "java/lang/invoke/DirectMethodHandle$EnsureInitialized"
                    | "java/lang/invoke/DirectMethodHandle$Accessor"
                    | "java/lang/invoke/DirectMethodHandle$StaticAccessor"
            ) && let Some(member) = member_opt
            {
                return self
                    .lower_member_name(&member, args, depth, in_conditional)
                    .await;
            }

            // BoundMethodHandle / SimpleMethodHandle: walk `form.names[]` with constant folding.
            if (mh_class == "java/lang/invoke/BoundMethodHandle"
                || mh_class.starts_with("java/lang/invoke/BoundMethodHandle$")
                || mh_class == "java/lang/invoke/SimpleMethodHandle")
                && let Some(form) = form_opt
            {
                return self
                    .lower_lambda_form(mh, &form, args, depth + 1, in_conditional)
                    .await;
            }

            Ok(None)
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles all DirectMethodHandle MemberName kinds (field, static, virtual, special, Class.isInstance)"
    )]
    async fn lower_member_name(
        &mut self,
        member: &Value,
        args: &[PlanVal],
        depth: usize,
        in_conditional: bool,
    ) -> crate::Result<Option<PlanVal>> {
        let (clazz_val, member_type_val, member_name, member_desc_val, flags) = {
            let Ok(m) = member.as_object_ref() else {
                return Ok(None);
            };
            let Ok(clazz) = m.value("clazz") else {
                return Ok(None);
            };
            if clazz.is_null() {
                return Ok(None);
            }
            let member_type = m.value("type").ok();
            let Ok(name) = m.value("name").and_then(|v| v.as_string()) else {
                return Ok(None);
            };
            let member_desc = m.value("descriptor").ok();
            let Ok(flags) = m.value("flags").and_then(|v| v.as_i32()) else {
                return Ok(None);
            };
            (clazz, member_type, name, member_desc, flags)
        };

        let ref_kind_bits = (flags
            & (MemberNameFlags::REFERENCE_KIND_MASK.bits()
                << MemberNameFlags::REFERENCE_KIND_SHIFT.bits()))
            >> MemberNameFlags::REFERENCE_KIND_SHIFT.bits();
        let Ok(ref_kind_u8) = u8::try_from(ref_kind_bits) else {
            return Ok(None);
        };
        let Ok(ref_kind) = ReferenceKind::try_from(ref_kind_u8) else {
            return Ok(None);
        };

        let Ok(target_class) =
            ristretto_intrinsics::java::lang::class::get_class_no_init(&**self.thread, &clazz_val)
                .await
        else {
            return Ok(None);
        };
        let target_class_name = target_class.name().to_owned();

        // 1. Instance field read (e.g. `BoundMethodHandle$Species_*.arg*` or record component getter).
        if ref_kind == ReferenceKind::GetField {
            if args.len() != 1 {
                return Ok(None);
            }
            // Constant-fold `BoundMethodHandle` bound argument fields (`argL*`, `argI*`, ...).
            if let Some(PlanVal::Const(recv_val)) = args.first()
                && target_class_name.starts_with("java/lang/invoke/BoundMethodHandle")
                && let Ok(recv_obj) = recv_val.as_object_ref()
                && let Ok(field_val) = recv_obj.value(&member_name)
            {
                return Ok(Some(PlanVal::Const(field_val)));
            }

            if is_holder_class(&target_class_name) {
                return Ok(None);
            }
            let Some((declaring_class, field)) = target_class.resolve_field(&member_name, None)?
            else {
                return Ok(None);
            };
            if field.access_flags().contains(FieldAccessFlags::STATIC) {
                return Ok(None);
            }
            if !self.retain_class(&declaring_class) {
                return Ok(None);
            }
            let slot = declaring_class.field_storage_slot(&field)?;
            let layout = declaring_class.instance_layout()?;
            let (byte_offset, kind) = declaring_class.field_byte_offset(slot)?;
            let is_volatile = field.access_flags().contains(FieldAccessFlags::VOLATILE);
            let is_referent = layout.referent_byte_offset == Some(byte_offset);
            let expected_type_id = declaring_class.registered_type_id(self.gc);
            let Some(obj_arg) = args.first() else {
                return Ok(None);
            };
            let Some(obj_reg) = self.materialize_val(obj_arg, FastValueKind::Object) else {
                return Ok(None);
            };
            let dst_kind = flat_field_to_fast_value_kind(kind);
            let dst_is_object = dst_kind == FastValueKind::Object;
            let Some(dst) = self.alloc_reg() else {
                return Ok(None);
            };
            if self
                .push_op(MhOp::GetInstanceField {
                    dst,
                    dst_is_object,
                    obj_reg,
                    declaring_class,
                    expected_type_id,
                    byte_offset,
                    kind,
                    is_volatile,
                    is_referent,
                })
                .is_none()
            {
                return Ok(None);
            }
            return Ok(Some(PlanVal::Reg {
                reg: dst,
                kind: dst_kind,
            }));
        }

        // 1b. Instance field write (used by JDK 21 `MethodHandle*FieldAccessorImpl.set`).
        if ref_kind == ReferenceKind::PutField {
            if args.len() != 2 || is_holder_class(&target_class_name) {
                return Ok(None);
            }
            let Some((declaring_class, field)) = target_class.resolve_field(&member_name, None)?
            else {
                return Ok(None);
            };
            if field.access_flags().contains(FieldAccessFlags::STATIC) {
                return Ok(None);
            }
            if !self.retain_class(&declaring_class) {
                return Ok(None);
            }
            let slot = declaring_class.field_storage_slot(&field)?;
            let layout = declaring_class.instance_layout()?;
            let (byte_offset, kind) = declaring_class.field_byte_offset(slot)?;
            let is_volatile = field.access_flags().contains(FieldAccessFlags::VOLATILE);
            let is_referent = layout.referent_byte_offset == Some(byte_offset);
            let expected_type_id = declaring_class.registered_type_id(self.gc);
            let val_check_class = match field.field_type() {
                FieldType::Object(cls_name) if cls_name != "java/lang/Object" => {
                    let Ok(vc) = crate::instruction::resolve_symbolic_class(
                        self.thread,
                        &declaring_class,
                        cls_name,
                    )
                    .await
                    else {
                        return Ok(None);
                    };
                    if !self.retain_class(&vc) {
                        return Ok(None);
                    }
                    Some(vc)
                }
                ft @ FieldType::Array(_) => {
                    let desc_str = ft.descriptor();
                    let arr_name = ristretto_classfile::JavaStr::cow_from_str(&desc_str);
                    let Ok(vc) = crate::instruction::resolve_symbolic_class(
                        self.thread,
                        &declaring_class,
                        &arr_name,
                    )
                    .await
                    else {
                        return Ok(None);
                    };
                    if !self.retain_class(&vc) {
                        return Ok(None);
                    }
                    Some(vc)
                }
                _ => None,
            };
            let (Some(obj_arg), Some(val_arg)) = (args.first(), args.get(1)) else {
                return Ok(None);
            };
            let Some(obj_reg) = self.materialize_val(obj_arg, FastValueKind::Object) else {
                return Ok(None);
            };
            let val_kind = flat_field_to_fast_value_kind(kind);
            let Some(val_reg) = self.materialize_val(val_arg, val_kind) else {
                return Ok(None);
            };
            if self
                .push_op(MhOp::PutInstanceField {
                    obj_reg,
                    val_reg,
                    declaring_class,
                    expected_type_id,
                    val_check_class,
                    byte_offset,
                    kind,
                    is_volatile,
                    is_referent,
                })
                .is_none()
            {
                return Ok(None);
            }
            return Ok(Some(PlanVal::Void));
        }

        // 2. Static field read (only when declaring class is already initialized).
        if ref_kind == ReferenceKind::GetStatic {
            if !args.is_empty() || is_holder_class(&target_class_name) {
                return Ok(None);
            }
            let Some((declaring_class, field)) = target_class.resolve_field(&member_name, None)?
            else {
                return Ok(None);
            };
            if !field.access_flags().contains(FieldAccessFlags::STATIC)
                || !declaring_class.is_initialized()?
                || !self.retain_class(&declaring_class)
            {
                return Ok(None);
            }
            let slot = declaring_class.field_storage_slot(&field)?;
            let storage = declaring_class.static_storage(slot)?;
            let kind = FlatFieldKind::from_field_type(field.field_type());
            let is_volatile = field.access_flags().contains(FieldAccessFlags::VOLATILE);
            let dst_kind = flat_field_to_fast_value_kind(kind);
            let dst_is_object = dst_kind == FastValueKind::Object;
            let Some(dst) = self.alloc_reg() else {
                return Ok(None);
            };
            if self
                .push_op(MhOp::GetStaticField {
                    dst,
                    dst_is_object,
                    storage,
                    kind,
                    is_volatile,
                })
                .is_none()
            {
                return Ok(None);
            }
            return Ok(Some(PlanVal::Reg {
                reg: dst,
                kind: dst_kind,
            }));
        }

        // 2b. Static field write (only when declaring class is already initialized).
        if ref_kind == ReferenceKind::PutStatic {
            if args.len() != 1 || is_holder_class(&target_class_name) {
                return Ok(None);
            }
            let Some((declaring_class, field)) = target_class.resolve_field(&member_name, None)?
            else {
                return Ok(None);
            };
            if !field.access_flags().contains(FieldAccessFlags::STATIC)
                || !declaring_class.is_initialized()?
                || !self.retain_class(&declaring_class)
            {
                return Ok(None);
            }
            let slot = declaring_class.field_storage_slot(&field)?;
            let storage = declaring_class.static_storage(slot)?;
            let kind = FlatFieldKind::from_field_type(field.field_type());
            let is_volatile = field.access_flags().contains(FieldAccessFlags::VOLATILE);
            let val_check_class = match field.field_type() {
                FieldType::Object(cls_name) if cls_name != "java/lang/Object" => {
                    let Ok(vc) = crate::instruction::resolve_symbolic_class(
                        self.thread,
                        &declaring_class,
                        cls_name,
                    )
                    .await
                    else {
                        return Ok(None);
                    };
                    if !self.retain_class(&vc) {
                        return Ok(None);
                    }
                    Some(vc)
                }
                ft @ FieldType::Array(_) => {
                    let desc_str = ft.descriptor();
                    let arr_name = ristretto_classfile::JavaStr::cow_from_str(&desc_str);
                    let Ok(vc) = crate::instruction::resolve_symbolic_class(
                        self.thread,
                        &declaring_class,
                        &arr_name,
                    )
                    .await
                    else {
                        return Ok(None);
                    };
                    if !self.retain_class(&vc) {
                        return Ok(None);
                    }
                    Some(vc)
                }
                _ => None,
            };
            let Some(val_arg) = args.first() else {
                return Ok(None);
            };
            let val_kind = flat_field_to_fast_value_kind(kind);
            let Some(val_reg) = self.materialize_val(val_arg, val_kind) else {
                return Ok(None);
            };
            if self
                .push_op(MhOp::PutStaticField {
                    val_reg,
                    storage,
                    val_check_class,
                    kind,
                    is_volatile,
                })
                .is_none()
            {
                return Ok(None);
            }
            return Ok(Some(PlanVal::Void));
        }

        // 3. MethodHandle internal helpers encountered inside LambdaForms.
        if target_class_name == "java/lang/invoke/MethodHandle" && member_name == "invokeBasic" {
            let Some(first) = args.first() else {
                return Ok(None);
            };
            let rest = args.get(1..).unwrap_or(&[]);
            return match first {
                PlanVal::Const(target_mh) => {
                    self.lower_method_handle(target_mh, rest, depth, in_conditional)
                        .await
                }
                PlanVal::ConditionalMh {
                    cond_reg,
                    true_mh,
                    false_mh,
                } => {
                    self.lower_conditional_invoke(*cond_reg, true_mh, false_mh, rest, depth)
                        .await
                }
                _ => Ok(None),
            };
        }

        if target_class_name == "java/lang/invoke/MethodHandleImpl"
            && member_name == "selectAlternative"
            && args.len() == 3
            && let (
                Some(cond_val),
                Some(PlanVal::Const(true_mh)),
                Some(PlanVal::Const(false_mh)),
            ) = (args.first(), args.get(1), args.get(2))
        {
            let Some(cond_reg) = self.materialize_val(cond_val, FastValueKind::Int) else {
                return Ok(None);
            };
            return Ok(Some(PlanVal::ConditionalMh {
                cond_reg,
                true_mh: true_mh.clone(),
                false_mh: false_mh.clone(),
            }));
        }

        if target_class_name == "java/lang/invoke/MethodHandleImpl"
            && member_name == "profileBoolean"
            && args.len() == 2
        {
            return Ok(args.first().cloned());
        }

        if target_class_name == "java/lang/invoke/MethodHandleImpl$CountingWrapper"
            && member_name == "maybeStopCounting"
        {
            return Ok(Some(PlanVal::Void));
        }

        if target_class_name == "java/lang/invoke/LambdaForm" {
            if member_name.starts_with("identity_") {
                return Ok(args.first().cloned());
            }
            if member_name.starts_with("zero_") {
                let zero = match member_name.as_str() {
                    "zero_I" => Value::Int(0),
                    "zero_J" => Value::Long(0),
                    "zero_F" => Value::Float(0.0),
                    "zero_D" => Value::Double(0.0),
                    "zero_L" => Value::Object(None),
                    _ => return Ok(None),
                };
                return Ok(Some(PlanVal::Const(zero)));
            }
        }

        if target_class_name == "java/lang/invoke/DirectMethodHandle"
            && matches!(member_name.as_str(), "checkBase" | "nullCheck")
        {
            let Some(obj_val) = args.first() else {
                return Ok(None);
            };
            let Some(obj_reg) = self.materialize_val(obj_val, FastValueKind::Object) else {
                return Ok(None);
            };
            if self.push_op(MhOp::CheckNull { obj_reg }).is_none() {
                return Ok(None);
            }
            return Ok(Some(PlanVal::Reg {
                reg: obj_reg,
                kind: FastValueKind::Object,
            }));
        }

        // 4. `Class.isInstance(Object)Z` and `Class.cast(Object)Object` with a compile-time
        //    constant `Class` receiver (used by `ObjectMethods.equals` for Java 21 records).
        if target_class_name == "java/lang/Class"
            && matches!(member_name.as_str(), "isInstance" | "cast")
            && args.len() == 2
            && let (Some(PlanVal::Const(class_mirror)), Some(obj_arg)) =
                (args.first(), args.get(1))
        {
            let Ok(check_class) = ristretto_intrinsics::java::lang::class::get_class_no_init(
                &**self.thread,
                class_mirror,
            )
            .await
            else {
                return Ok(None);
            };
            if check_class.is_primitive() {
                return Ok(None);
            }
            if !self.retain_class(&check_class) {
                return Ok(None);
            }
            let Some(obj_reg) = self.materialize_val(obj_arg, FastValueKind::Object) else {
                return Ok(None);
            };
            let exact_type_id = check_class.registered_type_id(self.gc);
            let is_final_non_array = check_class
                .class_file()
                .access_flags
                .contains(ClassAccessFlags::FINAL)
                && !check_class.is_interface()
                && !check_class.is_array();
            if member_name == "cast" {
                if self
                    .push_op(MhOp::CheckCast {
                        obj_reg,
                        target_class: check_class,
                        exact_type_id,
                        is_final_non_array,
                    })
                    .is_none()
                {
                    return Ok(None);
                }
                return Ok(Some(PlanVal::Reg {
                    reg: obj_reg,
                    kind: FastValueKind::Object,
                }));
            }
            let Some(dst) = self.alloc_reg() else {
                return Ok(None);
            };
            if self
                .push_op(MhOp::InstanceOf {
                    dst,
                    obj_reg,
                    target_class: check_class,
                    exact_type_id,
                    is_final_non_array,
                })
                .is_none()
            {
                return Ok(None);
            }
            return Ok(Some(PlanVal::Reg {
                reg: dst,
                kind: FastValueKind::Int,
            }));
        }

        // 4b. Inline pure JDK primitive helpers used by Java 21 `record` (`ObjectMethods.bootstrap`)
        //     directly into `MhOp`s so primitive-field record `hashCode()` / `equals()` become
        //     zero-call, zero-shadow-frame native Cranelift leaf functions.
        if ref_kind == ReferenceKind::InvokeStatic {
            if target_class_name == "java/lang/runtime/ObjectMethods" {
                if member_name == "hashCombiner" && args.len() == 2 {
                    let (Some(a), Some(b)) = (
                        self.materialize_val(&args[0], FastValueKind::Int),
                        self.materialize_val(&args[1], FastValueKind::Int),
                    ) else {
                        return Ok(None);
                    };
                    let Some(dst) = self.alloc_reg() else {
                        return Ok(None);
                    };
                    if self.push_op(MhOp::HashCombine { dst, a, b }).is_none() {
                        return Ok(None);
                    }
                    return Ok(Some(PlanVal::Reg {
                        reg: dst,
                        kind: FastValueKind::Int,
                    }));
                }
                if member_name == "eq" && args.len() == 2 {
                    let Some(member_descriptor) =
                        resolve_member_descriptor(self.thread, member_type_val.clone(), member_desc_val.clone()).await
                    else {
                        return Ok(None);
                    };
                    match member_descriptor.as_str() {
                        "(II)Z" | "(BB)Z" | "(SS)Z" | "(CC)Z" | "(ZZ)Z" => {
                            let (Some(a), Some(b)) = (
                                self.materialize_val(&args[0], FastValueKind::Int),
                                self.materialize_val(&args[1], FastValueKind::Int),
                            ) else {
                                return Ok(None);
                            };
                            let Some(dst) = self.alloc_reg() else {
                                return Ok(None);
                            };
                            if self.push_op(MhOp::EqI32 { dst, a, b }).is_none() {
                                return Ok(None);
                            }
                            return Ok(Some(PlanVal::Reg {
                                reg: dst,
                                kind: FastValueKind::Int,
                            }));
                        }
                        "(JJ)Z" => {
                            let (Some(a), Some(b)) = (
                                self.materialize_val(&args[0], FastValueKind::Long),
                                self.materialize_val(&args[1], FastValueKind::Long),
                            ) else {
                                return Ok(None);
                            };
                            let Some(dst) = self.alloc_reg() else {
                                return Ok(None);
                            };
                            if self.push_op(MhOp::EqI64 { dst, a, b }).is_none() {
                                return Ok(None);
                            }
                            return Ok(Some(PlanVal::Reg {
                                reg: dst,
                                kind: FastValueKind::Int,
                            }));
                        }
                        "(Ljava/lang/Object;Ljava/lang/Object;)Z" => {
                            let (Some(a), Some(b)) = (
                                self.materialize_val(&args[0], FastValueKind::Object),
                                self.materialize_val(&args[1], FastValueKind::Object),
                            ) else {
                                return Ok(None);
                            };
                            let Some(dst) = self.alloc_reg() else {
                                return Ok(None);
                            };
                            if self.push_op(MhOp::EqI64 { dst, a, b }).is_none() {
                                return Ok(None);
                            }
                            return Ok(Some(PlanVal::Reg {
                                reg: dst,
                                kind: FastValueKind::Int,
                            }));
                        }
                        _ => {}
                    }
                }
            }
            if member_name == "hashCode" && args.len() == 1 {
                match target_class_name.as_str() {
                    "java/lang/Integer"
                    | "java/lang/Byte"
                    | "java/lang/Short"
                    | "java/lang/Character" => {
                        let Some(src) = self.materialize_val(&args[0], FastValueKind::Int) else {
                            return Ok(None);
                        };
                        return Ok(Some(PlanVal::Reg {
                            reg: src,
                            kind: FastValueKind::Int,
                        }));
                    }
                    "java/lang/Boolean" => {
                        let Some(src) = self.materialize_val(&args[0], FastValueKind::Int) else {
                            return Ok(None);
                        };
                        let Some(dst) = self.alloc_reg() else {
                            return Ok(None);
                        };
                        if self.push_op(MhOp::BoolHashCode { dst, src }).is_none() {
                            return Ok(None);
                        }
                        return Ok(Some(PlanVal::Reg {
                            reg: dst,
                            kind: FastValueKind::Int,
                        }));
                    }
                    "java/lang/Long" => {
                        let Some(src) = self.materialize_val(&args[0], FastValueKind::Long) else {
                            return Ok(None);
                        };
                        let Some(dst) = self.alloc_reg() else {
                            return Ok(None);
                        };
                        if self.push_op(MhOp::LongHashCode { dst, src }).is_none() {
                            return Ok(None);
                        }
                        return Ok(Some(PlanVal::Reg {
                            reg: dst,
                            kind: FastValueKind::Int,
                        }));
                    }
                    _ => {}
                }
            }
        }

        // 5. Regular InvokeStatic / InvokeSpecial / final or ConstObj-bound InvokeVirtual / InvokeInterface leaf call.
        if !matches!(
            ref_kind,
            ReferenceKind::InvokeStatic
                | ReferenceKind::InvokeSpecial
                | ReferenceKind::InvokeVirtual
                | ReferenceKind::InvokeInterface
        ) || is_holder_class(&target_class_name)
        {
            return Ok(None);
        }

        let Some(member_descriptor) =
            resolve_member_descriptor(self.thread, member_type_val, member_desc_val).await
        else {
            return Ok(None);
        };

        let (resolved, receiver_null_check) = match ref_kind {
            ReferenceKind::InvokeStatic => {
                let Ok(resolved) = target_class.resolve_method(&member_name, &member_descriptor)
                else {
                    return Ok(None);
                };
                if !resolved.method.is_static() {
                    return Ok(None);
                }
                if !resolved.declaring_class.is_initialized()? {
                    if in_conditional {
                        return Ok(None);
                    }
                    // Never trigger `<clinit>` before earlier ops that could throw; only compile
                    // when the target class is already initialized.
                    return Ok(None);
                }
                (resolved, false)
            }
            ReferenceKind::InvokeSpecial
            | ReferenceKind::InvokeVirtual
            | ReferenceKind::InvokeInterface => {
                if member_name == "<init>" {
                    return Ok(None);
                }
                let Ok(resolved) = target_class.resolve_method(&member_name, &member_descriptor)
                else {
                    return Ok(None);
                };
                if resolved.method.is_static() {
                    return Ok(None);
                }
                if matches!(
                    ref_kind,
                    ReferenceKind::InvokeVirtual | ReferenceKind::InvokeInterface
                ) {
                    // If the receiver is a bound constant object (`MethodHandle.bindTo`, bound
                    // lambdas, event-bus listeners), its exact runtime class is immutable, so we
                    // can devirtualize `InvokeVirtual` AND `InvokeInterface` directly with zero
                    // CHA assumptions and zero runtime dispatch cost.
                    if let Some(PlanVal::Const(recv_val)) = args.first()
                        && !recv_val.is_null()
                        && let Ok(recv_obj) = recv_val.as_object_ref()
                    {
                        let recv_class = recv_obj.class().clone();
                        let Ok(selected) = recv_class.select_concrete_method(&resolved) else {
                            return Ok(None);
                        };
                        if selected.method.is_static()
                            || selected.method.is_abstract()
                            || (ref_kind == ReferenceKind::InvokeInterface
                                && !selected.method.is_public())
                        {
                            return Ok(None);
                        }
                        (selected, false)
                    } else if ref_kind == ReferenceKind::InvokeVirtual {
                        let class_final = target_class
                            .class_file()
                            .access_flags
                            .contains(ClassAccessFlags::FINAL);
                        let method_final = resolved
                            .method
                            .access_flags()
                            .contains(MethodAccessFlags::FINAL);
                        if !(class_final || method_final || resolved.method.is_private()) {
                            return Ok(None);
                        }
                        (resolved, true)
                    } else {
                        return Ok(None);
                    }
                } else {
                    (resolved, true)
                }
            }
            _ => return Ok(None),
        };

        if !self.retain_class(&resolved.declaring_class) {
            return Ok(None);
        }

        let Some(compiler) = self.vm.compiler() else {
            return Ok(None);
        };
        let callee = if let Some(intrinsic) = self.vm.method_registry().method(
            resolved.declaring_class.name(),
            resolved.method.name(),
            resolved.method.descriptor(),
        ) {
            compiler.compile_sync_intrinsic(
                self.thread,
                &resolved.declaring_class,
                &resolved.method,
                *intrinsic,
            )
        } else {
            compiler
                .compile_fast_eager(
                    self.vm,
                    self.thread,
                    &resolved.declaring_class,
                    &resolved.method,
                )
                .await
        };
        let Some(callee) = callee else {
            return Ok(None);
        };

        if callee.arg_kinds().len() != args.len() {
            return Ok(None);
        }
        let mut arg_regs = Vec::with_capacity(args.len());
        for (&expected_kind, arg_val) in callee.arg_kinds().iter().zip(args.iter()) {
            let Some(reg) = self.materialize_val(arg_val, expected_kind) else {
                return Ok(None);
            };
            arg_regs.push(reg);
        }

        let ret_kind = callee.return_kind();
        let (dst, dst_is_object) = if ret_kind == FastValueKind::Void {
            (None, false)
        } else {
            let Some(r) = self.alloc_reg() else {
                return Ok(None);
            };
            (Some(r), ret_kind == FastValueKind::Object)
        };

        if self
            .push_op(MhOp::CallFast {
                dst,
                dst_is_object,
                callee,
                args: arg_regs.into_boxed_slice(),
                receiver_null_check,
            })
            .is_none()
        {
            return Ok(None);
        }

        Ok(Some(dst.map_or(PlanVal::Void, |reg| PlanVal::Reg {
            reg,
            kind: ret_kind,
        })))
    }

    async fn lower_conditional_invoke(
        &mut self,
        cond_reg: u8,
        true_mh: &Value,
        false_mh: &Value,
        args: &[PlanVal],
        depth: usize,
    ) -> crate::Result<Option<PlanVal>> {
        let Some(branch_idx) = self.push_op(MhOp::BranchIfZero {
            cond_reg,
            target_pc: 0,
        }) else {
            return Ok(None);
        };

        let Some(true_res) = self
            .lower_method_handle(true_mh, args, depth, true)
            .await?
        else {
            return Ok(None);
        };

        let merge_kind = method_handle_return_kind(true_mh).or_else(|| match &true_res {
            PlanVal::Reg { kind, .. } => Some(*kind),
            PlanVal::Const(v) => infer_const_kind(v).ok(),
            PlanVal::Void => Some(FastValueKind::Void),
            PlanVal::ConditionalMh { .. } => None,
        });
        let Some(merge_kind) = merge_kind else {
            return Ok(None);
        };
        let dst_reg = if merge_kind == FastValueKind::Void {
            None
        } else {
            let Some(r) = self.alloc_reg() else {
                return Ok(None);
            };
            let Some(src) = self.materialize_val(&true_res, merge_kind) else {
                return Ok(None);
            };
            if self
                .push_op(MhOp::Copy {
                    dst: r,
                    src,
                    dst_is_object: merge_kind == FastValueKind::Object,
                })
                .is_none()
            {
                return Ok(None);
            }
            Some((r, merge_kind))
        };

        let Some(jump_idx) = self.push_op(MhOp::Jump { target_pc: 0 }) else {
            return Ok(None);
        };

        let Ok(false_pc) = u16::try_from(self.ops.len()) else {
            return Ok(None);
        };
        if let Some(MhOp::BranchIfZero { target_pc, .. }) = self.ops.get_mut(branch_idx) {
            *target_pc = false_pc;
        }

        let Some(false_res) = self
            .lower_method_handle(false_mh, args, depth, true)
            .await?
        else {
            return Ok(None);
        };
        match (dst_reg, &false_res) {
            (Some((r, kind)), _) => {
                let Some(src) = self.materialize_val(&false_res, kind) else {
                    return Ok(None);
                };
                if self
                    .push_op(MhOp::Copy {
                        dst: r,
                        src,
                        dst_is_object: kind == FastValueKind::Object,
                    })
                    .is_none()
                {
                    return Ok(None);
                }
            }
            (None, PlanVal::Void) => {}
            (None, _) => return Ok(None),
        }

        let Ok(merge_pc) = u16::try_from(self.ops.len()) else {
            return Ok(None);
        };
        if let Some(MhOp::Jump { target_pc }) = self.ops.get_mut(jump_idx) {
            *target_pc = merge_pc;
        }

        Ok(Some(dst_reg.map_or(PlanVal::Void, |(reg, kind)| {
            PlanVal::Reg { reg, kind }
        })))
    }

    async fn lower_lambda_form(
        &mut self,
        mh: &Value,
        form: &Value,
        args: &[PlanVal],
        depth: usize,
        in_conditional: bool,
    ) -> crate::Result<Option<PlanVal>> {
        let (arity, result_index, names) = {
            let Ok(form_ref) = form.as_object_ref() else {
                return Ok(None);
            };
            let Ok(arity) = form_ref
                .value("arity")
                .and_then(|v| v.as_i32())
                .and_then(|v| usize::try_from(v).map_err(Into::into))
            else {
                return Ok(None);
            };
            let Ok(result_index) = form_ref.value("result").and_then(|v| v.as_i32()) else {
                return Ok(None);
            };
            let Ok(names_val) = form_ref.value("names") else {
                return Ok(None);
            };
            let Some(names) = object_array_elements(&names_val) else {
                return Ok(None);
            };
            (arity, result_index, names)
        };

        if arity != args.len() + 1 {
            return Ok(None);
        }

        let mut values: Vec<PlanVal> = Vec::with_capacity(names.len());
        values.push(PlanVal::Const(mh.clone()));
        values.extend(args.iter().cloned());

        for name in names.iter().skip(arity) {
            if name.is_null() {
                values.push(PlanVal::Const(Value::Object(None)));
                continue;
            }
            let (raw_name_args, intrinsic_name, member, name_type) = {
                let Ok(name_ref) = name.as_object_ref() else {
                    return Ok(None);
                };
                let Ok(args_arr) = name_ref.value("arguments") else {
                    return Ok(None);
                };
                let Some(raw_args) = object_array_elements(&args_arr) else {
                    return Ok(None);
                };
                let Ok(function) = name_ref.value("function") else {
                    return Ok(None);
                };
                let Ok(fn_ref) = function.as_object_ref() else {
                    return Ok(None);
                };
                let intrinsic_name = fn_ref
                    .value("intrinsicName")
                    .ok()
                    .filter(|v| !v.is_null())
                    .and_then(|v| {
                        v.as_object_ref()
                            .ok()
                            .and_then(|o| o.value("name").ok())
                            .and_then(|n| n.as_string().ok())
                    });
                let Ok(member) = fn_ref.value("member") else {
                    return Ok(None);
                };
                let name_type = name_ref.value("type").ok();
                (raw_args, intrinsic_name, member, name_type)
            };

            let mut resolved_args = Vec::with_capacity(raw_name_args.len());
            for raw_arg in &raw_name_args {
                if !raw_arg.is_null()
                    && raw_arg
                        .as_object_ref()
                        .is_ok_and(|o| o.class().name() == "java/lang/invoke/LambdaForm$Name")
                {
                    let Ok(idx) = raw_arg
                        .as_object_ref()
                        .and_then(|o| o.value("index"))
                        .and_then(|v| v.as_i32())
                        .and_then(|v| usize::try_from(v).map_err(Into::into))
                    else {
                        return Ok(None);
                    };
                    let Some(val) = values.get(idx).cloned() else {
                        return Ok(None);
                    };
                    resolved_args.push(val);
                } else {
                    resolved_args.push(PlanVal::Const(raw_arg.clone()));
                }
            }

            let step_val = if let Some(intr) = intrinsic_name.as_deref()
                && intr != "NONE"
            {
                match intr {
                    "IDENTITY" => resolved_args.first().cloned().unwrap_or(PlanVal::Void),
                    "ZERO" => {
                        let Some(zero) = name_type.as_ref().and_then(zero_for_basic_type) else {
                            return Ok(None);
                        };
                        PlanVal::Const(zero)
                    }
                    _ => return Ok(None),
                }
            } else if !member.is_null() {
                // Bail out if `Name.type` expects boxing a primitive result to `Object`.
                let expected_object = name_type.as_ref().is_some_and(basic_type_is_object);
                let Some(val) = self
                    .lower_member_name(&member, &resolved_args, depth, in_conditional)
                    .await?
                else {
                    return Ok(None);
                };
                if expected_object && matches!(val, PlanVal::Reg { kind, .. } if kind != FastValueKind::Object)
                {
                    return Ok(None);
                }
                if expected_object
                    && matches!(
                        val,
                        PlanVal::Const(
                            Value::Int(_) | Value::Long(_) | Value::Float(_) | Value::Double(_)
                        )
                    )
                {
                    return Ok(None);
                }
                val
            } else {
                return Ok(None);
            };

            values.push(step_val);
        }

        if result_index < 0 {
            return Ok(Some(PlanVal::Void));
        }
        let Ok(res_idx) = usize::try_from(result_index) else {
            return Ok(None);
        };
        Ok(values.get(res_idx).cloned())
    }
    async fn lower_dmh_constructor(
        &mut self,
        mh: &Value,
        args: &[PlanVal],
    ) -> crate::Result<Option<PlanVal>> {
        let (init_member, instance_class_val) = {
            let Ok(obj) = mh.as_object_ref() else {
                return Ok(None);
            };
            let Ok(init_m) = obj.value("initMethod") else {
                return Ok(None);
            };
            let Ok(inst_c) = obj.value("instanceClass") else {
                return Ok(None);
            };
            if init_m.is_null() || inst_c.is_null() {
                return Ok(None);
            }
            (init_m, inst_c)
        };
        let Ok(target_class) = ristretto_intrinsics::java::lang::class::get_class_no_init(
            &**self.thread,
            &instance_class_val,
        )
        .await
        else {
            return Ok(None);
        };
        if target_class.is_interface()
            || target_class
                .class_file()
                .access_flags
                .contains(ClassAccessFlags::ABSTRACT)
            || target_class.is_array()
            || target_class.is_primitive()
            || !target_class.is_initialized()?
            || !self.retain_class(&target_class)
        {
            return Ok(None);
        }
        // Skip classes with custom finalizers so finalizer registration stays on the VM path.
        if !target_class
            .resolve_method("finalize", "()V")
            .ok()
            .is_some_and(|r| r.declaring_class.name() == "java/lang/Object")
        {
            return Ok(None);
        }
        let layout = target_class.instance_layout()?;
        let alloc_size = layout.instance_size;
        if layout.reference_kind.is_some()
            || (alloc_size as usize) > ristretto_gc::arena::MAX_IMMIX_OBJECT_SIZE
        {
            return Ok(None);
        }
        let type_id = target_class.gc_type_id(self.gc)?;
        let (member_type_val, member_desc_val) = {
            let Ok(m) = init_member.as_object_ref() else {
                return Ok(None);
            };
            (m.value("type").ok(), m.value("descriptor").ok())
        };
        let Some(member_descriptor) =
            resolve_member_descriptor(self.thread, member_type_val, member_desc_val).await
        else {
            return Ok(None);
        };
        let Ok(resolved) = target_class.resolve_method("<init>", &member_descriptor) else {
            return Ok(None);
        };
        if resolved.method.is_static() || !Arc::ptr_eq(&resolved.declaring_class, &target_class) {
            return Ok(None);
        }
        let Some(compiler) = self.vm.compiler() else {
            return Ok(None);
        };
        let Some(init_fn) = compiler
            .compile_fast_eager(self.vm, self.thread, &target_class, &resolved.method)
            .await
        else {
            return Ok(None);
        };
        if init_fn.arg_kinds().len() != args.len() + 1 {
            return Ok(None);
        }
        let mut arg_regs = Vec::with_capacity(args.len());
        for (&expected_kind, arg_val) in init_fn.arg_kinds().iter().skip(1).zip(args.iter()) {
            let Some(reg) = self.materialize_val(arg_val, expected_kind) else {
                return Ok(None);
            };
            arg_regs.push(reg);
        }
        let Some(dst) = self.alloc_reg() else {
            return Ok(None);
        };
        if self
            .push_op(MhOp::AllocAndInit {
                dst,
                type_id,
                alloc_size,
                init_fn,
                args: arg_regs.into_boxed_slice(),
            })
            .is_none()
        {
            return Ok(None);
        }
        Ok(Some(PlanVal::Reg {
            reg: dst,
            kind: FastValueKind::Object,
        }))
    }
}

/// Attempts to build a synchronous [`MhPlan`] directly (without compiling a Cranelift trampoline),
/// suitable for cached `MethodHandle.{invokeExact, invokeBasic}` dispatch in `jit_fast_invoke_slow`.
pub(super) async fn try_build_mh_plan(
    vm: &Arc<VM>,
    thread: &Arc<Thread>,
    gc: &Arc<GarbageCollector>,
    target_mh: &Value,
    param_types: &[FieldType],
    ret_type: Option<&FieldType>,
    caller_unloadable: bool,
    allow_unloadable_classes: bool,
) -> crate::Result<Option<Arc<MhPlan>>> {
    let profile_class = crate::perf_profile::is_enabled().then(|| {
        target_mh
            .as_object_ref()
            .ok()
            .map(|object| object.class().name().to_string())
            .unwrap_or_else(|| "unknown".to_owned())
    });
    if param_types.len() > MAX_PLAN_REGS {
        if let Some(class) = profile_class.as_deref() {
            crate::perf_profile::record_mh_plan_event(&format!("mh_plan_reject:max_params:{class}"));
        }
        return Ok(None);
    }
    let mut initial_args = Vec::with_capacity(param_types.len());
    for (i, ft) in param_types.iter().enumerate() {
        let Ok(reg) = u8::try_from(i) else {
            return Ok(None);
        };
        let kind = field_type_to_fast_kind(ft);
        initial_args.push(PlanVal::Reg { reg, kind });
    }
    let return_kind = ret_type.map_or(FastValueKind::Void, field_type_to_fast_kind);

    let mut builder = PlanBuilder::new(
        vm,
        thread,
        gc,
        caller_unloadable,
        allow_unloadable_classes,
        param_types.len(),
    );
    let Some(result_val) = builder
        .lower_method_handle(target_mh, &initial_args, 0, false)
        .await?
    else {
        if let Some(class) = profile_class.as_deref() {
            crate::perf_profile::record_mh_plan_event(&format!(
                "mh_plan_reject:unsupported_handle:{class}"
            ));
        }
        return Ok(None);
    };

    let result_reg = if return_kind == FastValueKind::Void {
        None
    } else {
        let Some(reg) = builder.materialize_val(&result_val, return_kind) else {
            if let Some(class) = profile_class.as_deref() {
                crate::perf_profile::record_mh_plan_event(&format!(
                    "mh_plan_reject:result_materialize:{class}"
                ));
            }
            return Ok(None);
        };
        Some(reg)
    };

    let has_calls_or_allocs = builder
        .ops
        .iter()
        .any(|op| matches!(op, MhOp::CallFast { .. } | MhOp::AllocAndInit { .. }));
    if let Some(class) = profile_class.as_deref() {
        crate::perf_profile::record_mh_plan_event(&format!("mh_plan_build_ok:{class}"));
    }
    Ok(Some(Arc::new(MhPlan {
        param_count: param_types.len(),
        num_regs: builder.next_reg,
        has_calls_or_allocs,
        ops: builder.ops.into_boxed_slice(),
        result_reg,
        ret_narrow: ReturnNarrow::from_return_type(ret_type),
        _retained_objects: builder.retained_objects.into_boxed_slice(),
        _retained_classes: builder.retained_classes.into_boxed_slice(),
})))
}

/// Compiles a native trampoline for an already-built [`MhPlan`]. The same helper is used by the
/// `invokedynamic` cache and by cached `MethodHandle.invokeExact` call sites so both enforce the
/// same argument/return ABI checks. Returns `None` if Cranelift compilation or ABI validation fails,
/// leaving the caller free to use the interpreter executor fallback.
pub(super) fn compile_mh_plan_for_types(
    vm: &Arc<VM>,
    thread: &Arc<Thread>,
    plan: &Arc<MhPlan>,
    param_types: &[FieldType],
    ret_type: Option<&FieldType>,
) -> Option<Arc<FastFunction>> {
    let compiler = vm.compiler()?;
    let arg_kinds = param_types.iter().map(field_type_to_fast_kind).collect();
    let return_kind = ret_type.map_or(FastValueKind::Void, field_type_to_fast_kind);
    let trampoline = compiler.compile_mh_plan_trampoline(
        thread,
        arg_kinds,
        return_kind,
        Arc::clone(plan),
    )?;
    if trampoline.arg_kinds().len() != param_types.len()
        || trampoline.return_kind() != return_kind
    {
        return None;
    }
    Some(trampoline)
}

/// Attempts to compile a frozen `ConstantCallSite`'s `MethodHandle` DAG into a synchronous
/// [`FastFunction`] trampoline suitable for `IndyIc::DIRECT_STATIC_FAST`.
///
/// Returns `Ok(None)` if the `MethodHandle` uses any feature outside the verified fast subset
/// (e.g. uninitialized classes, polymorphic virtual targets, unloadable targets, boxing, or
/// excessive DAG size).
pub(super) async fn try_compile_mh_plan_fast(
    vm: &Arc<VM>,
    thread: &Arc<Thread>,
    gc: &Arc<GarbageCollector>,
    target_mh: &Value,
    param_types: &[FieldType],
    ret_type: Option<&FieldType>,
    caller_unloadable: bool,
) -> crate::Result<Option<Arc<FastFunction>>> {
    if param_types.len() > MAX_PLAN_REGS {
        return Ok(None);
    }
    let mut initial_args = Vec::with_capacity(param_types.len());
    for (i, ft) in param_types.iter().enumerate() {
        let Ok(reg) = u8::try_from(i) else {
            return Ok(None);
        };
        let kind = field_type_to_fast_kind(ft);
        initial_args.push(PlanVal::Reg { reg, kind });
    }
    let return_kind = ret_type.map_or(FastValueKind::Void, field_type_to_fast_kind);

    let mut builder = PlanBuilder::new(
        vm,
        thread,
        gc,
        caller_unloadable,
        caller_unloadable,
        param_types.len(),
    );
    let Some(result_val) = builder
        .lower_method_handle(target_mh, &initial_args, 0, false)
        .await?
    else {
        return Ok(None);
    };

    let result_reg = if return_kind == FastValueKind::Void {
        None
    } else {
        let Some(reg) = builder.materialize_val(&result_val, return_kind) else {
            return Ok(None);
        };
        Some(reg)
    };

    let has_calls_or_allocs = builder
        .ops
        .iter()
        .any(|op| matches!(op, MhOp::CallFast { .. } | MhOp::AllocAndInit { .. }));
    let plan = Arc::new(MhPlan {
        param_count: param_types.len(),
        num_regs: builder.next_reg,
        has_calls_or_allocs,
        ops: builder.ops.into_boxed_slice(),
        result_reg,
        ret_narrow: ReturnNarrow::from_return_type(ret_type),
        _retained_objects: builder.retained_objects.into_boxed_slice(),
        _retained_classes: builder.retained_classes.into_boxed_slice(),
    });

    let Some(trampoline) = compile_mh_plan_for_types(vm, thread, &plan, param_types, ret_type) else {
        return Ok(None);
    };
    Ok(Some(trampoline))
}

fn object_array_elements(value: &Value) -> Option<Vec<Value>> {
    let guard = value.as_reference().ok()?;
    let (_, elems) = guard.as_class_vec_ref().ok()?;
    Some(elems)
}

fn flat_field_to_fast_value_kind(kind: FlatFieldKind) -> FastValueKind {
    match kind {
        FlatFieldKind::Boolean
        | FlatFieldKind::Byte
        | FlatFieldKind::Char
        | FlatFieldKind::Short
        | FlatFieldKind::Int => FastValueKind::Int,
        FlatFieldKind::Long => FastValueKind::Long,
        FlatFieldKind::Float => FastValueKind::Float,
        FlatFieldKind::Double => FastValueKind::Double,
        FlatFieldKind::Reference => FastValueKind::Object,
    }
}

fn method_handle_return_kind(mh: &Value) -> Option<FastValueKind> {
    let mh_obj = mh.as_object_ref().ok()?;
    let mt = mh_obj.value("type").ok()?;
    let rtype = mt.as_object_ref().ok()?.value("rtype").ok()?;
    let rtype_obj = rtype.as_object_ref().ok()?;
    let name = rtype_obj.value("name").ok()?.as_string().ok()?;
    Some(match name.as_str() {
        "void" => FastValueKind::Void,
        "boolean" | "byte" | "char" | "short" | "int" => FastValueKind::Int,
        "long" => FastValueKind::Long,
        "float" => FastValueKind::Float,
        "double" => FastValueKind::Double,
        _ => FastValueKind::Object,
    })
}

fn infer_const_kind(value: &Value) -> crate::Result<FastValueKind> {
    Ok(match value {
        Value::Int(_) => FastValueKind::Int,
        Value::Long(_) => FastValueKind::Long,
        Value::Float(_) => FastValueKind::Float,
        Value::Double(_) => FastValueKind::Double,
        Value::Object(_) | Value::Unused => FastValueKind::Object,
    })
}

fn basic_type_ordinal(type_val: &Value) -> Option<i32> {
    if let Ok(v) = type_val.as_i32() {
        return Some(v);
    }
    let obj = type_val.as_object_ref().ok()?;
    if obj.class().name() == "java/lang/invoke/LambdaForm$BasicType" {
        obj.value("ordinal").and_then(|v| v.as_i32()).ok()
    } else {
        None
    }
}

fn basic_type_is_object(type_val: &Value) -> bool {
    basic_type_ordinal(type_val) == Some(0)
}

fn zero_for_basic_type(type_val: &Value) -> Option<Value> {
    match basic_type_ordinal(type_val)? {
        0 => Some(Value::Object(None)),
        1 => Some(Value::Int(0)),
        2 => Some(Value::Long(0)),
        3 => Some(Value::Float(0.0)),
        4 => Some(Value::Double(0.0)),
        _ => None,
    }
}

fn unbox_int_wrapper(value: &Value) -> Option<i32> {
    let obj = value.as_object_ref().ok()?;
    match obj.class().name() {
        "java/lang/Integer"
        | "java/lang/Boolean"
        | "java/lang/Byte"
        | "java/lang/Short"
        | "java/lang/Character" => obj.value("value").and_then(|v| v.as_i32()).ok(),
        _ => None,
    }
}

fn unbox_long_wrapper(value: &Value) -> Option<i64> {
    let obj = value.as_object_ref().ok()?;
    if obj.class().name() == "java/lang/Long" {
        obj.value("value").and_then(|v| v.as_i64()).ok()
    } else {
        None
    }
}

fn unbox_float_wrapper(value: &Value) -> Option<f32> {
    let obj = value.as_object_ref().ok()?;
    if obj.class().name() == "java/lang/Float" {
        obj.value("value").and_then(|v| v.as_f32()).ok()
    } else {
        None
    }
}

fn unbox_double_wrapper(value: &Value) -> Option<f64> {
    let obj = value.as_object_ref().ok()?;
    if obj.class().name() == "java/lang/Double" {
        obj.value("value").and_then(|v| v.as_f64()).ok()
    } else {
        None
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::JavaObject;
    use ristretto_classfile::JavaStr;
    use ristretto_classloader::Reference;
    use ristretto_types::Thread as _;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mh_plan_compiles_bound_and_guarded_method_handles() -> crate::Result<()> {
        let (vm, thread) = crate::test::thread().await?;
        let gc = vm.garbage_collector();

        let lookup = thread
            .try_invoke(
                "java/lang/invoke/MethodHandles",
                "publicLookup()Ljava/lang/invoke/MethodHandles$Lookup;",
                &[] as &[Value],
            )
            .await?;
        let int_cls = thread.class("int").await?.to_object(&thread).await?;
        let bool_cls = thread.class("boolean").await?.to_object(&thread).await?;
        let obj_cls = thread
            .class("java/lang/Object")
            .await?
            .to_object(&thread)
            .await?;
        let str_cls = thread
            .class("java/lang/String")
            .await?
            .to_object(&thread)
            .await?;

        // 1. BoundMethodHandle via `MethodHandles.insertArguments(Math.addExact(int, int), 0, 100)`.
        let math_cls = thread
            .class("java/lang/Math")
            .await?
            .to_object(&thread)
            .await?;
        let ii_to_i = thread
            .try_invoke(
                "java/lang/invoke/MethodType",
                "methodType(Ljava/lang/Class;Ljava/lang/Class;[Ljava/lang/Class;)Ljava/lang/invoke/MethodType;",
                &[
                    int_cls.clone(),
                    int_cls.clone(),
                    Value::new_object(
                        gc,
                        Reference::try_from((
                            thread.class("[Ljava/lang/Class;").await?,
                            vec![int_cls.clone()],
                        ))?,
                    ),
                ],
            )
            .await?;
        let add_name = "addExact".to_object(&thread).await?;
        let add_mh = thread
            .try_invoke(
                "java/lang/invoke/MethodHandles$Lookup",
                "findStatic(Ljava/lang/Class;Ljava/lang/String;Ljava/lang/invoke/MethodType;)Ljava/lang/invoke/MethodHandle;",
                &[lookup.clone(), math_cls, add_name, ii_to_i],
            )
            .await?;
        let bound_100 = 100i32.to_object(&thread).await?;
        let bound_args = Value::new_object(
            gc,
            Reference::try_from((
                thread.class("[Ljava/lang/Object;").await?,
                vec![bound_100],
            ))?,
        );
        let bound_mh = thread
            .try_invoke(
                "java/lang/invoke/MethodHandles",
                "insertArguments(Ljava/lang/invoke/MethodHandle;I[Ljava/lang/Object;)Ljava/lang/invoke/MethodHandle;",
                &[add_mh, Value::Int(0), bound_args],
            )
            .await?;

        let int_ft = FieldType::Base(BaseType::Int);
        let compiled_bound = try_compile_mh_plan_fast(
            &vm,
            &thread,
            gc,
            &bound_mh,
            std::slice::from_ref(&int_ft),
            Some(&int_ft),
            false,
        )
        .await?;
        assert!(
            compiled_bound.is_some(),
            "insertArguments BoundMethodHandle should compile to an MhPlan FastFunction"
        );

        // 2. Guarded MethodHandle (`Class.isInstance` + `guardWithTest` + `CountingWrapper` +
        //    `profileBoolean` + `selectAlternative`), matching Java 21 `record.equals()`.
        let class_cls = thread
            .class("java/lang/Class")
            .await?
            .to_object(&thread)
            .await?;
        let obj_to_bool = thread
            .try_invoke(
                "java/lang/invoke/MethodType",
                "methodType(Ljava/lang/Class;Ljava/lang/Class;)Ljava/lang/invoke/MethodType;",
                &[bool_cls.clone(), obj_cls.clone()],
            )
            .await?;
        let is_inst_name = "isInstance".to_object(&thread).await?;
        let is_inst_mh = thread
            .try_invoke(
                "java/lang/invoke/MethodHandles$Lookup",
                "findVirtual(Ljava/lang/Class;Ljava/lang/String;Ljava/lang/invoke/MethodType;)Ljava/lang/invoke/MethodHandle;",
                &[lookup, class_cls, is_inst_name, obj_to_bool],
            )
            .await?;
        let is_str_mh = thread
            .try_invoke(
                "java/lang/invoke/MethodHandle",
                "bindTo(Ljava/lang/Object;)Ljava/lang/invoke/MethodHandle;",
                &[is_inst_mh, str_cls],
            )
            .await?;
        let const_true = thread
            .try_invoke(
                "java/lang/invoke/MethodHandles",
                "constant(Ljava/lang/Class;Ljava/lang/Object;)Ljava/lang/invoke/MethodHandle;",
                &[bool_cls.clone(), true.to_object(&thread).await?],
            )
            .await?;
        let const_false = thread
            .try_invoke(
                "java/lang/invoke/MethodHandles",
                "constant(Ljava/lang/Class;Ljava/lang/Object;)Ljava/lang/invoke/MethodHandle;",
                &[bool_cls, false.to_object(&thread).await?],
            )
            .await?;
        let drop_types = Value::new_object(
            gc,
            Reference::try_from((thread.class("[Ljava/lang/Class;").await?, vec![obj_cls]))?,
        );
        let true_branch = thread
            .try_invoke(
                "java/lang/invoke/MethodHandles",
                "dropArguments(Ljava/lang/invoke/MethodHandle;I[Ljava/lang/Class;)Ljava/lang/invoke/MethodHandle;",
                &[const_true, Value::Int(0), drop_types.clone()],
            )
            .await?;
        let false_branch = thread
            .try_invoke(
                "java/lang/invoke/MethodHandles",
                "dropArguments(Ljava/lang/invoke/MethodHandle;I[Ljava/lang/Class;)Ljava/lang/invoke/MethodHandle;",
                &[const_false, Value::Int(0), drop_types],
            )
            .await?;
        let guarded_mh = thread
            .try_invoke(
                "java/lang/invoke/MethodHandles",
                "guardWithTest(Ljava/lang/invoke/MethodHandle;Ljava/lang/invoke/MethodHandle;Ljava/lang/invoke/MethodHandle;)Ljava/lang/invoke/MethodHandle;",
                &[is_str_mh, true_branch, false_branch],
            )
            .await?;

        let obj_ft = FieldType::Object(JavaStr::cow_from_str("java/lang/Object").into_owned());
        let bool_ft = FieldType::Base(BaseType::Boolean);
        let compiled_guarded = try_compile_mh_plan_fast(
            &vm,
            &thread,
            gc,
            &guarded_mh,
            std::slice::from_ref(&obj_ft),
            Some(&bool_ft),
            false,
        )
        .await?;
        assert!(
            compiled_guarded.is_some(),
            "guardWithTest MethodHandle with Class.isInstance should compile to an MhPlan FastFunction"
        );
        Ok(())
    }
}
