//! Lightweight opt-in wall-clock accounting for the launcher's boot window.
//!
//! Enabled by `RISTRETTO_BOOT_PROFILE_FILE` plus a marker path reported by the
//! harness.  Synchronous scopes attribute their elapsed time to the innermost
//! active bucket; the enclosing bucket resumes when the inner scope exits.
//! Metrics that already exist elsewhere (class pipeline, GC, compile count) are
//! snapshotted into the same report.  All counters are inert unless enabled.

use crate::VM;
use dashmap::DashMap;
use ristretto_types::VM as _;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Synchronous execution scopes that can be attributed without crossing an await.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum BootBucket {
    JitCompile = 0,
    Interpreter = 1,
    JitExecution = 2,
    InvokeSlow = 3,
    InvokeResolve = 4,
    InvokeDispatch = 5,
    ExecPrelude = 6,
    AsyncInterpreter = 7,
    InterpreterSafepoint = 8,
    InterpreterDispatch = 9,
    ProcessValues = 10,
    DispatchMethod = 11,
    DispatchLookup = 12,
    DispatchVerify = 13,
    DispatchCompileCheck = 14,
    DispatchFrameAlloc = 15,
    DispatchParamInit = 16,
    DispatchMonitor = 17,
    DispatchIntrinsic = 18,
    DispatchNative = 19,
    InterpResumeBatch = 20,
    InterpDispatchActive = 21,
    InterpDispatchStack = 22,
    InterpIntrinsic = 23,
    TopRuntimeBuild = 24,
    TopCliConfig = 25,
    TopVmNew = 26,
    TopPostVm = 27,
    TopMainInvocation = 28,
    VmBootstrapLoader = 29,
    VmClassLoaderSetup = 30,
    VmModuleSystemSetup = 31,
    VmAllocationSetup = 32,
    VmInitPrimordial = 33,
    VmInitSystemClasses = 34,
    VmInitPhase1 = 35,
    VmInitPhase2 = 36,
    VmInitPhase3AndModules = 37,
    VmInitTail = 38,
    TopWaitNonDaemon = 39,
}

const BUCKETS: usize = 40;
const NAMES: [&str; BUCKETS] = [
    "jit_compile",
    "interpreter",
    "jit_execution",
    "invoke_slow",
    "invoke_resolve",
    "invoke_dispatch",
    "exec_prelude",
    "async_interpreter",
    "interp_safepoint",
    "interp_dispatch",
    "process_values",
    "dispatch_method",
    "dispatch_lookup",
    "dispatch_verify",
    "dispatch_compile_check",
    "dispatch_frame_alloc",
    "dispatch_param_init",
    "dispatch_monitor",
    "dispatch_intrinsic",
    "dispatch_native",
    "interp_resume_batch",
    "interp_dispatch_active",
    "interp_dispatch_stack",
    "interp_intrinsic",
    "top_runtime_build",
    "top_cli_config",
    "top_vm_new",
    "top_post_vm",
    "top_main_invocation",
    "vm_bootstrap_loader",
    "vm_class_loader_setup",
    "vm_module_system_setup",
    "vm_allocation_setup",
    "vm_init_primordial",
    "vm_init_system_classes",
    "vm_init_phase1",
    "vm_init_phase2",
    "vm_init_phase3_and_modules",
    "vm_init_tail",
    "top_wait_non_daemon",
];

/// Sampled inclusive timers for the inner async-interpreter dispatch paths. They do not alter the
/// exclusive scope stack; raw sampled time is multiplied by `SAMPLE_EVERY` in the snapshot.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum SampledBucket {
    InterpResumeBatch = 0,
    InterpDispatchActive = 1,
    InterpDispatchStack = 2,
}

/// Original boundary kind passed to `Frame::resume_batch`.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum ResumeBoundaryKind {
    Complete = 0,
    ReturnFrame = 1,
    Async = 2,
    Yield = 3,
    Fault = 4,
}

const RESUME_BOUNDARY_KINDS: usize = 5;
const RESUME_BOUNDARY_NAMES: [&str; RESUME_BOUNDARY_KINDS] = [
    "complete",
    "return_frame",
    "async",
    "yield",
    "fault",
];
static RESUME_BOUNDARY_COUNTS: [AtomicU64; RESUME_BOUNDARY_KINDS] =
    [const { AtomicU64::new(0) }; RESUME_BOUNDARY_KINDS];
static RESUME_BOUNDARY_MAIN: [AtomicU64; RESUME_BOUNDARY_KINDS] =
    [const { AtomicU64::new(0) }; RESUME_BOUNDARY_KINDS];
static ASYNC_OPCODE_COUNTS: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
static ASYNC_OPCODE_MAIN: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];

/// Diagnostic outcome of a Register-VM invoke site while boot profiling is enabled.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum RegInvokeOutcome {
    IcHit = 0,
    MissingMethodRef = 1,
    Polymorphic = 2,
    RecvNullNoIc = 3,
    NoReceiverClass = 4,
    StaticNotInitialized = 5,
    SpecialNotSelected = 6,
    DispatchMiss = 7,
    IntrinsicSlowNotFast = 8,
    CalleePolicyExit = 9,
    CalleeUnlowerable = 10,
    ParamCountMismatch = 11,
    SyncRegFrameEntered = 12,
    SyncIntrinsicFastHit = 13,
    SyncIntrinsicFastMiss = 14,
    ColdCallBoundary = 15,
    SyncDispatchResolved = 16,
    SyncFastFunctionCall = 17,
}

const REG_INVOKE_OUTCOMES: usize = 18;
const REG_INVOKE_OUTCOME_NAMES: [&str; REG_INVOKE_OUTCOMES] = [
    "ic_hit",
    "missing_method_ref",
    "polymorphic",
    "recv_null_no_ic",
    "no_receiver_class",
    "static_not_initialized",
    "special_not_selected",
    "dispatch_miss",
    "intrinsic_slow_not_fast",
    "callee_policy_exit",
    "callee_unlowerable",
    "param_count_mismatch",
    "sync_reg_frame_entered",
    "sync_intrinsic_fast_hit",
    "sync_intrinsic_fast_miss",
    "cold_call_boundary",
    "sync_dispatch_resolved",
    "sync_fast_function_call",
];
static REG_INVOKE_OUTCOME_COUNTS: [AtomicU64; REG_INVOKE_OUTCOMES] =
    [const { AtomicU64::new(0) }; REG_INVOKE_OUTCOMES];

/// Why the Register-VM left its synchronous batch at the cold-call boundary.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum ColdCallBoundaryKind {
    CompiledFast = 0,
    UncompiledEligible = 1,
    Rejected = 2,
    IntrinsicSlow = 3,
    Native = 4,
    Synchronized = 5,
    Abstract = 6,
    NoCompiler = 7,
}

const COLD_CALL_BOUNDARY_KINDS: usize = 8;
const COLD_CALL_BOUNDARY_NAMES: [&str; COLD_CALL_BOUNDARY_KINDS] = [
    "compiled_fast_function",
    "uncompiled_eligible",
    "permanently_rejected",
    "intrinsic_slow_not_fast",
    "native",
    "synchronized",
    "abstract",
    "no_compiler",
];
static COLD_CALL_BOUNDARY_COUNTS: [AtomicU64; COLD_CALL_BOUNDARY_KINDS] =
    [const { AtomicU64::new(0) }; COLD_CALL_BOUNDARY_KINDS];

/// Counts one Register-VM invoke outcome. No-op unless boot profiling is enabled.
#[inline]
pub fn record_reg_invoke_outcome(outcome: RegInvokeOutcome) {
    if enabled() {
        REG_INVOKE_OUTCOME_COUNTS[outcome as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// Counts why one Register-VM invoke reached the cold `BatchExit::Complete(Call)` boundary.
#[inline]
pub fn record_cold_call_boundary(kind: ColdCallBoundaryKind) {
    if enabled() {
        COLD_CALL_BOUNDARY_COUNTS[kind as usize].fetch_add(1, Ordering::Relaxed);
    }
}

const SAMPLED_BUCKETS: usize = 3;
const SAMPLE_EVERY: u64 = 16;
const SAMPLED_NAMES: [&str; SAMPLED_BUCKETS] = [
    "interp_resume_batch",
    "interp_dispatch_active",
    "interp_dispatch_stack",
];

/// Non-exclusive tallies describing why `jit_fast_invoke_slow` was entered and which path it
/// resolved. Only updated when the opt-in boot profile is enabled.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum InvokeSlowReason {
    SlowEntry = 0,
    NoIcSlot = 1,
    IcStateUnresolved = 2,
    IcStatePolymorphicMiss = 3,
    IcStateMegamorphicMiss = 4,
    IcStateMhSiteMiss = 5,
    IcStateVarHandleMiss = 6,
    IcStateOther = 7,
    KindInterface = 8,
    KindVirtual = 9,
    MhInvokeExactOrBasic = 10,
    MhSpeciesLll = 11,
    ColdUncompiledTarget = 12,
    InvokeDynamicSlow = 13,
}

const INVOKE_REASONS: usize = 14;
const INVOKE_REASON_NAMES: [&str; INVOKE_REASONS] = [
    "slow_entries",
    "no_ic_slot",
    "ic_state_unresolved",
    "ic_state_polymorphic_miss",
    "ic_state_megamorphic_miss",
    "ic_state_mh_site_miss",
    "ic_state_varhandle_miss",
    "ic_state_other",
    "kind_invokeinterface",
    "kind_invokevirtual",
    "mh_invoke_exact_or_basic",
    "mh_species_lll",
    "cold_uncompiled_target",
    "invokedynamic_slow_entries",
];

static ENABLED: OnceLock<bool> = OnceLock::new();
static START: OnceLock<Instant> = OnceLock::new();
static ALL_NS: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static MAIN_NS: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
/// Bucket+1 currently active on the launcher thread, plus its scope-entry timestamp relative to
/// `START`. Snapshots run on a helper thread and use these to include the open scope's elapsed
/// time, which is otherwise committed only when the scope is dropped.
static MAIN_ACTIVE_BUCKET: AtomicU64 = AtomicU64::new(0);
static MAIN_ACTIVE_SINCE_NS: AtomicU64 = AtomicU64::new(0);
static ENTERS: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static NATIVE_NS: AtomicU64 = AtomicU64::new(0);
static NATIVE_MAIN_NS: AtomicU64 = AtomicU64::new(0);
static NATIVE_CALLS: AtomicU64 = AtomicU64::new(0);
static INVOKE_REASON_COUNTS: [AtomicU64; INVOKE_REASONS] = [const { AtomicU64::new(0) }; INVOKE_REASONS];
static SAMPLE_TICKS: [AtomicU64; SAMPLED_BUCKETS] =
    [const { AtomicU64::new(0) }; SAMPLED_BUCKETS];
static SAMPLED_NS: [AtomicU64; SAMPLED_BUCKETS] =
    [const { AtomicU64::new(0) }; SAMPLED_BUCKETS];
static SAMPLED_MAIN_NS: [AtomicU64; SAMPLED_BUCKETS] =
    [const { AtomicU64::new(0) }; SAMPLED_BUCKETS];
static SAMPLED_COUNT: [AtomicU64; SAMPLED_BUCKETS] =
    [const { AtomicU64::new(0) }; SAMPLED_BUCKETS];
const COLD_TARGET_CLASSES: usize = 3;
const COLD_TARGET_CLASS_NAMES: [&str; COLD_TARGET_CLASSES] = [
    "permanently_ineligible_or_rejected",
    "async_compile_in_flight",
    "eligible_not_yet_in_flight",
];
static COLD_TARGET_CLASS_COUNTS: [AtomicU64; COLD_TARGET_CLASSES] =
    [const { AtomicU64::new(0) }; COLD_TARGET_CLASSES];

struct ColdTargetEntry {
    name: String,
    calls: [u64; COLD_TARGET_CLASSES],
}

static COLD_TARGETS: OnceLock<Mutex<HashMap<usize, ColdTargetEntry>>> = OnceLock::new();
static PARK_STACKS: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();

struct HotNameEntry {
    name: String,
    calls: AtomicU64,
    main_calls: AtomicU64,
    time_ns: AtomicU64,
    main_time_ns: AtomicU64,
}

const INTRINSIC_GROUP_DISPATCH: u8 = 0;
const INTRINSIC_GROUP_INTERP: u8 = 1;
static INTRINSIC_NAMES: OnceLock<DashMap<(u8, usize), HotNameEntry>> = OnceLock::new();

#[derive(Debug)]
struct ThreadState {
    current: Option<usize>,
    current_tag: Option<(u8, usize)>,
    since: Instant,
    is_main: bool,
    sampled: Option<usize>,
    sampled_since: Instant,
    sampled_pause_depth: u32,
}

thread_local! {
    static THREAD: RefCell<ThreadState> = RefCell::new(ThreadState {
        current: None,
        current_tag: None,
        since: Instant::now(),
        is_main: false,
        sampled: None,
        sampled_since: Instant::now(),
        sampled_pause_depth: 0,
    });
}

/// Returns whether boot accounting was enabled for this process.
#[must_use]
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| {
        std::env::var_os("RISTRETTO_BOOT_PROFILE_FILE")
            .is_some_and(|value| !value.is_empty())
    })
}

/// Starts the accounting clock on the launcher's main thread.
pub fn start_window() {
    if !enabled() {
        return;
    }
    let now = Instant::now();
    START.get_or_init(|| now);
    ristretto_intrinsics::mh_profile::mark_main_thread();
    THREAD.with(|state| {
        let mut state = state.borrow_mut();
        state.is_main = true;
        state.current = None;
        state.current_tag = None;
        state.since = now;
        state.sampled = None;
        state.sampled_since = now;
        state.sampled_pause_depth = 0;
    });
}

/// Elapsed wall time since [`start_window`] was called, or zero when disabled.
#[must_use]
pub fn elapsed_ns() -> u64 {
    START
        .get()
        .map_or(0, |start| u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX))
}

/// Records one non-exclusive slow-invoke entry reason. No-op unless boot profiling is enabled.
#[inline]
pub fn record_invoke_slow_reason(reason: InvokeSlowReason) {
    if enabled() {
        INVOKE_REASON_COUNTS[reason as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// Counts one boundary kind entering `resume_batch` (all threads and main).
#[inline]
pub fn record_resume_boundary(kind: ResumeBoundaryKind) {
    if enabled() {
        RESUME_BOUNDARY_COUNTS[kind as usize].fetch_add(1, Ordering::Relaxed);
        if THREAD.with(|cell| cell.borrow().is_main) {
            RESUME_BOUNDARY_MAIN[kind as usize].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Counts one `BatchExit::Async(Instruction)` boundary by JVM opcode byte.
#[inline]
pub fn record_async_boundary_opcode(opcode: u8) {
    if enabled() {
        ASYNC_OPCODE_COUNTS[usize::from(opcode)].fetch_add(1, Ordering::Relaxed);
        if THREAD.with(|cell| cell.borrow().is_main) {
            ASYNC_OPCODE_MAIN[usize::from(opcode)].fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn opcode_name(opcode: u8) -> &'static str {
    match opcode {
        0 => "nop",
        18 => "ldc",
        19 => "ldc_w",
        20 => "ldc2_w",
        83 => "aastore",
        178 => "getstatic",
        179 => "putstatic",
        180 => "getfield",
        181 => "putfield",
        182 => "invokevirtual",
        183 => "invokespecial",
        184 => "invokestatic",
        185 => "invokeinterface",
        186 => "invokedynamic",
        187 => "new",
        188 => "newarray",
        189 => "anewarray",
        191 => "athrow",
        192 => "checkcast",
        193 => "instanceof",
        194 => "monitorenter",
        195 => "monitorexit",
        197 => "multianewarray",
        _ => "other",
    }
}

fn add_time(bucket: usize, elapsed_ns: u64, is_main: bool) {
    ALL_NS[bucket].fetch_add(elapsed_ns, Ordering::Relaxed);
    if is_main {
        MAIN_NS[bucket].fetch_add(elapsed_ns, Ordering::Relaxed);
    }
}

fn add_sampled_time(bucket: usize, elapsed_ns: u64, is_main: bool) {
    SAMPLED_NS[bucket].fetch_add(elapsed_ns, Ordering::Relaxed);
    if is_main {
        SAMPLED_MAIN_NS[bucket].fetch_add(elapsed_ns, Ordering::Relaxed);
    }
}

/// RAII token for an exclusive synchronous execution scope.
#[derive(Debug)]
pub struct BootScope {
    previous: Option<usize>,
    previous_tag: Option<(u8, usize)>,
}

impl Drop for BootScope {
    fn drop(&mut self) {
        THREAD.with(|cell| {
            let mut state = cell.borrow_mut();
            let now = Instant::now();
            let elapsed = u64::try_from(now.saturating_duration_since(state.since).as_nanos())
                .unwrap_or(u64::MAX);
            if let Some(current) = state.current {
                add_time(current, elapsed, state.is_main);
            }
            if let Some((group, method_key)) = state.current_tag {
                record_intrinsic_time((group, method_key), elapsed, state.is_main);
            }
            state.current = self.previous;
            state.current_tag = self.previous_tag;
            state.since = now;
            publish_main_active(&state, now);
            if state.sampled.is_some() && state.sampled_pause_depth > 0 {
                state.sampled_pause_depth -= 1;
                if state.sampled_pause_depth == 0 {
                    state.sampled_since = now;
                }
            }
        });
    }
}

#[inline]
fn publish_main_active(state: &ThreadState, now: Instant) {
    if !state.is_main {
        return;
    }
    if let Some(current) = state.current {
        let since_ns = START.get().map_or(0, |start| {
            u64::try_from(now.saturating_duration_since(*start).as_nanos()).unwrap_or(u64::MAX)
        });
        MAIN_ACTIVE_SINCE_NS.store(since_ns, Ordering::Release);
        MAIN_ACTIVE_BUCKET.store(current as u64 + 1, Ordering::Release);
    } else {
        MAIN_ACTIVE_BUCKET.store(0, Ordering::Release);
    }
}

/// Enters an exclusive synchronous scope, returning `None` when profiling is disabled.
#[inline]
#[must_use]
pub fn enter(bucket: BootBucket) -> Option<BootScope> {
    enter_tagged(bucket, None)
}

/// Enters the `dispatch_intrinsic` scope with per-method exclusive-time attribution.
#[inline]
#[must_use]
pub fn enter_dispatch_intrinsic(method_key: usize) -> Option<BootScope> {
    enter_tagged(
        BootBucket::DispatchIntrinsic,
        Some((INTRINSIC_GROUP_DISPATCH, method_key)),
    )
}

/// Enters the `interp_intrinsic` scope with per-method exclusive-time attribution.
#[inline]
#[must_use]
pub fn enter_interp_intrinsic(method_key: usize) -> Option<BootScope> {
    enter_tagged(
        BootBucket::InterpIntrinsic,
        Some((INTRINSIC_GROUP_INTERP, method_key)),
    )
}

fn enter_tagged(bucket: BootBucket, timed_intrinsic: Option<(u8, usize)>) -> Option<BootScope> {
    if !enabled() {
        return None;
    }
    let index = bucket as usize;
    ENTERS[index].fetch_add(1, Ordering::Relaxed);
    THREAD.with(|cell| {
        let mut state = cell.borrow_mut();
        let now = Instant::now();
        if let Some(current) = state.current {
            let elapsed = u64::try_from(now.saturating_duration_since(state.since).as_nanos())
                .unwrap_or(u64::MAX);
            add_time(current, elapsed, state.is_main);
            if let Some((group, method_key)) = state.current_tag {
                record_intrinsic_time((group, method_key), elapsed, state.is_main);
            }
        }
        let previous = state.current;
        let previous_tag = state.current_tag;
        state.current = Some(index);
        state.current_tag = timed_intrinsic;
        state.since = now;
        publish_main_active(&state, now);
        if let Some(sampled) = state.sampled {
            if state.sampled_pause_depth == 0 {
                let elapsed = u64::try_from(
                    now.saturating_duration_since(state.sampled_since).as_nanos(),
                )
                .unwrap_or(u64::MAX);
                add_sampled_time(sampled, elapsed, state.is_main);
            }
            state.sampled_pause_depth = state.sampled_pause_depth.saturating_add(1);
        }
        Some(BootScope {
            previous,
            previous_tag,
        })
    })
}

/// Returns the innermost active synchronous boot-profile bucket on this thread.
///
/// Async dispatch instrumentation only enters its thread-local scopes when the existing
/// `invoke_dispatch` scope is active; this keeps the additional scopes confined to the
/// current-thread `block_on` path that established the outer scope.
#[inline]
#[must_use]
pub fn current_bucket() -> Option<usize> {
    if !enabled() {
        return None;
    }
    THREAD.with(|cell| cell.borrow().current)
}

/// Whether the current OS thread is the launcher's main thread for boot profiling.
#[inline]
#[must_use]
pub fn is_main_thread() -> bool {
    THREAD.with(|cell| cell.borrow().is_main)
}

/// Records a main-thread Java stack observed at an `Unsafe.park` intrinsic entry.
pub fn record_park_stack(stack: String) {
    if !enabled() {
        return;
    }
    let stacks = PARK_STACKS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = stacks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *map.entry(stack).or_insert(0) += 1;
}

/// RAII timer for a sampled (1-in-16) exclusive child of the async interpreter dispatch scopes.
/// Nested normal boot scopes pause the sampled timer just as they pause exclusive parent scopes.
#[derive(Debug)]
pub struct SampledScope {
    bucket: usize,
}

impl Drop for SampledScope {
    fn drop(&mut self) {
        THREAD.with(|cell| {
            let mut state = cell.borrow_mut();
            if state.sampled == Some(self.bucket) {
                if state.sampled_pause_depth == 0 {
                    let elapsed = u64::try_from(
                        Instant::now()
                            .saturating_duration_since(state.sampled_since)
                            .as_nanos(),
                    )
                    .unwrap_or(u64::MAX);
                    add_sampled_time(self.bucket, elapsed, state.is_main);
                }
                state.sampled = None;
                state.sampled_pause_depth = 0;
            }
        });
    }
}

/// Starts one of the sampled async-interpreter dispatch timers, or returns `None` for the other
/// 15 of every 16 occurrences. The sampled timer uses its own state and does not alter the normal
/// exclusive scope accounting.
#[inline]
#[must_use]
pub fn sample_scope(bucket: SampledBucket) -> Option<SampledScope> {
    if !enabled() {
        return None;
    }
    let index = bucket as usize;
    let tick = SAMPLE_TICKS[index].fetch_add(1, Ordering::Relaxed);
    if tick % SAMPLE_EVERY != 0 {
        return None;
    }
    let mut started = false;
    THREAD.with(|cell| {
        let mut state = cell.borrow_mut();
        if state.sampled.is_none() {
            let now = Instant::now();
            state.sampled = Some(index);
            state.sampled_since = now;
            state.sampled_pause_depth = 0;
            started = true;
        }
    });
    if !started {
        return None;
    }
    SAMPLED_COUNT[index].fetch_add(1, Ordering::Relaxed);
    Some(SampledScope { bucket: index })
}

/// Records a `cold_uncompiled_target` slow entry with its classification at entry time and a
/// lazily materialized `Class.method` label for the top-10 table.
pub fn record_cold_uncompiled_target(
    method_key: usize,
    permanently_ineligible: bool,
    async_pending: bool,
    name: impl FnOnce() -> String,
) {
    if !enabled() {
        return;
    }
    let class = if permanently_ineligible {
        0
    } else if async_pending {
        1
    } else {
        2
    };
    COLD_TARGET_CLASS_COUNTS[class].fetch_add(1, Ordering::Relaxed);
    let targets = COLD_TARGETS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = targets
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = map.get_mut(&method_key) {
        entry.calls[class] = entry.calls[class].saturating_add(1);
    } else {
        let mut calls = [0u64; COLD_TARGET_CLASSES];
        calls[class] = 1;
        map.insert(
            method_key,
            ColdTargetEntry {
                name: name(),
                calls,
            },
        );
    }
}

/// Counts one intrinsic path by group and method pointer; materializes the name once per method.
pub fn record_dispatch_intrinsic(method_key: usize, name: impl FnOnce() -> String) {
    record_intrinsic_hit(INTRINSIC_GROUP_DISPATCH, method_key, name);
}

/// Counts one intrinsic path inside an `interp_dispatch` child scope.
pub fn record_interp_intrinsic(method_key: usize, name: impl FnOnce() -> String) {
    record_intrinsic_hit(INTRINSIC_GROUP_INTERP, method_key, name);
}

fn record_intrinsic_hit(group: u8, method_key: usize, name: impl FnOnce() -> String) {
    if !enabled() {
        return;
    }
    let names = INTRINSIC_NAMES.get_or_init(DashMap::new);
    let entry = names
        .entry((group, method_key))
        .or_insert_with(|| HotNameEntry {
            name: name(),
            calls: AtomicU64::new(0),
            main_calls: AtomicU64::new(0),
            time_ns: AtomicU64::new(0),
            main_time_ns: AtomicU64::new(0),
        });
    entry.calls.fetch_add(1, Ordering::Relaxed);
    if THREAD.with(|cell| cell.borrow().is_main) {
        entry.main_calls.fetch_add(1, Ordering::Relaxed);
    }
}

fn record_intrinsic_time((group, method_key): (u8, usize), elapsed_ns: u64, is_main: bool) {
    if !enabled() {
        return;
    }
    if let Some(names) = INTRINSIC_NAMES.get()
        && let Some(entry) = names.get(&(group, method_key))
    {
        entry.time_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        if is_main {
            entry.main_time_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        }
    }
}

/// Starts an inclusive timer that may span an `.await`.
#[inline]
#[must_use]
pub fn timer() -> Option<Instant> {
    enabled().then(Instant::now)
}

/// Records an inclusive native/JNI wall duration measured between [`timer`] and now.
pub fn record_native_elapsed(start: Option<Instant>) {
    let Some(start) = start else {
        return;
    };
    let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    NATIVE_NS.fetch_add(elapsed, Ordering::Relaxed);
    NATIVE_CALLS.fetch_add(1, Ordering::Relaxed);
    THREAD.with(|cell| {
        if cell.borrow().is_main {
            NATIVE_MAIN_NS.fetch_add(elapsed, Ordering::Relaxed);
        }
    });
}

/// Writes a one-shot snapshot when the harness creates its Boot-to-Done marker.
pub fn write_snapshot(vm: &VM, path: &Path) -> std::io::Result<()> {
    if !enabled() {
        return Ok(());
    }
    let window_ns = elapsed_ns();
    let (active_main_bucket, active_main_since_ns) = loop {
        let bucket = MAIN_ACTIVE_BUCKET.load(Ordering::Acquire);
        let since_ns = MAIN_ACTIVE_SINCE_NS.load(Ordering::Acquire);
        if bucket == MAIN_ACTIVE_BUCKET.load(Ordering::Acquire) {
            break (bucket, since_ns);
        }
    };
    let active_main_pending_ns = if active_main_bucket != 0 {
        window_ns.saturating_sub(active_main_since_ns)
    } else {
        0
    };
    let mut out = String::new();
    let _ = writeln!(out, "=== RISTRETTO BOOT PROFILE ===");
    let _ = writeln!(out, "wall_window_to_marker_ms={:.3}", window_ns as f64 / 1.0e6);
    let _ = writeln!(out, "--- exclusive synchronous scopes (innermost wins) ---");
    let mut all_total = 0u64;
    let mut main_total = 0u64;
    for bucket in 0..BUCKETS {
        let pending = if active_main_bucket == bucket as u64 + 1 {
            active_main_pending_ns
        } else {
            0
        };
        let all = ALL_NS[bucket].load(Ordering::Relaxed).saturating_add(pending);
        let main = MAIN_NS[bucket].load(Ordering::Relaxed).saturating_add(pending);
        all_total = all_total.saturating_add(all);
        main_total = main_total.saturating_add(main);
        let _ = writeln!(
            out,
            "  {:<16} all_threads_ms={:9.3} main_thread_ms={:9.3} enters={}",
            NAMES[bucket],
            all as f64 / 1.0e6,
            main as f64 / 1.0e6,
            ENTERS[bucket].load(Ordering::Relaxed)
        );
    }
    let _ = writeln!(
        out,
        "  {:<16} all_threads_ms={:9.3} main_thread_ms={:9.3}",
        "scope_total",
        all_total as f64 / 1.0e6,
        main_total as f64 / 1.0e6
    );
    let _ = writeln!(
        out,
        "  main_active_pending_at_snapshot_ms={:.3} bucket={}",
        active_main_pending_ns as f64 / 1.0e6,
        if active_main_bucket == 0 {
            "none".to_owned()
        } else {
            NAMES
                .get((active_main_bucket - 1) as usize)
                .copied()
                .unwrap_or("?")
                .to_owned()
        }
    );
    let _ = writeln!(
        out,
        "  {:<16} main_thread_ms={:9.3}",
        "main_unscoped",
        window_ns.saturating_sub(main_total) as f64 / 1.0e6
    );
    let _ = writeln!(out, "--- inclusive native/JNI calls (may overlap above scopes) ---");
    let _ = writeln!(
        out,
        "  calls={} all_threads_ms={:.3} main_thread_ms={:.3}",
        NATIVE_CALLS.load(Ordering::Relaxed),
        NATIVE_NS.load(Ordering::Relaxed) as f64 / 1.0e6,
        NATIVE_MAIN_NS.load(Ordering::Relaxed) as f64 / 1.0e6
    );
    let _ = writeln!(
        out,
        "--- jit_fast_invoke_slow entry reasons (cumulative all-thread counts, non-exclusive) ---"
    );
    for (name, count) in INVOKE_REASON_NAMES
        .iter()
        .zip(INVOKE_REASON_COUNTS.iter())
    {
        let _ = writeln!(
            out,
            "  {name:<32} {}",
            count.load(Ordering::Relaxed)
        );
    }
    let _ = writeln!(out, "--- resume_batch boundary kinds (all-thread / main-thread counts) ---");
    for (name, all) in RESUME_BOUNDARY_NAMES
        .iter()
        .zip(RESUME_BOUNDARY_COUNTS.iter())
    {
        let _ = writeln!(
            out,
            "  {name:<20} all={} main={}",
            all.load(Ordering::Relaxed),
            RESUME_BOUNDARY_MAIN[RESUME_BOUNDARY_NAMES
                .iter()
                .position(|candidate| candidate == name)
                .unwrap_or(0)]
            .load(Ordering::Relaxed)
        );
    }
    let mut opcode_rows: Vec<(u64, u64, u8)> = (0..256)
        .filter_map(|opcode| {
            let all = ASYNC_OPCODE_COUNTS[opcode].load(Ordering::Relaxed);
            let main = ASYNC_OPCODE_MAIN[opcode].load(Ordering::Relaxed);
            (all != 0).then_some((main, all, u8::try_from(opcode).ok()?))
        })
        .collect();
    opcode_rows.sort_unstable_by(|left, right| {
        right
            .0
            .cmp(&left.0)
            .then_with(|| right.1.cmp(&left.1))
            .then_with(|| left.2.cmp(&right.2))
    });
    let _ = writeln!(out, "--- BatchExit::Async opcode histogram (main / all counts) ---");
    for (main, all, opcode) in opcode_rows {
        let _ = writeln!(
            out,
            "  {:<20} main={:<10} all={}",
            opcode_name(opcode),
            main,
            all
        );
    }
    let _ = writeln!(out, "--- Register-VM invoke outcomes (boot profile only) ---");
    for (name, count) in REG_INVOKE_OUTCOME_NAMES
        .iter()
        .zip(REG_INVOKE_OUTCOME_COUNTS.iter())
    {
        let _ = writeln!(out, "  {name:<32} {}", count.load(Ordering::Relaxed));
    }
    let _ = writeln!(out, "--- Register-VM cold call boundary targets ---");
    for (name, count) in COLD_CALL_BOUNDARY_NAMES
        .iter()
        .zip(COLD_CALL_BOUNDARY_COUNTS.iter())
    {
        let _ = writeln!(out, "  {name:<32} {}", count.load(Ordering::Relaxed));
    }
    let _ = writeln!(
        out,
        "--- cold_uncompiled_target classes (counted at entry; async_pending wins after rejected is false) ---"
    );
    for (name, count) in COLD_TARGET_CLASS_NAMES
        .iter()
        .zip(COLD_TARGET_CLASS_COUNTS.iter())
    {
        let _ = writeln!(out, "  {name:<34} {}", count.load(Ordering::Relaxed));
    }
    if let Some(targets) = COLD_TARGETS.get() {
        let map = targets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut rows: Vec<(u64, &str, [u64; COLD_TARGET_CLASSES])> = map
            .values()
            .map(|entry| {
                (
                    entry.calls.iter().sum::<u64>(),
                    entry.name.as_str(),
                    entry.calls,
                )
            })
            .collect();
        rows.sort_unstable_by(|left, right| right.0.cmp(&left.0).then_with(|| left.1.cmp(right.1)));
        let _ = writeln!(
            out,
            "--- top 10 cold/uncompiled target methods (distinct methods={}) ---",
            rows.len()
        );
    for (calls, name, classes) in rows.into_iter().take(10) {
            let _ = writeln!(
                out,
                "  {calls:<10} [ineligible={} pending={} eligible={}] {name}",
                classes[0], classes[1], classes[2]
            );
        }
    }
    if let Some(stacks) = PARK_STACKS.get() {
        let map = stacks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut rows: Vec<(u64, &str)> = map
            .iter()
            .map(|(stack, count)| (*count, stack.as_str()))
            .collect();
        rows.sort_unstable_by(|left, right| right.0.cmp(&left.0).then_with(|| left.1.cmp(right.1)));
        let _ = writeln!(out, "--- main-thread Unsafe.park Java stack signatures (calls={}) ---", rows.iter().map(|r| r.0).sum::<u64>());
        for (count, stack) in rows.into_iter().take(15) {
            let _ = writeln!(out, "  {count:<6} {stack}");
        }
    }
    if let Some(names) = INTRINSIC_NAMES.get() {
        for (group, label) in [
            (INTRINSIC_GROUP_DISPATCH, "dispatch_intrinsic"),
            (INTRINSIC_GROUP_INTERP, "interp_intrinsic"),
        ] {
            let mut rows: Vec<(u64, u64, String)> = names
                .iter()
                .filter(|entry| entry.key().0 == group)
                .map(|entry| {
                    let entry = entry.value();
                    (
                        entry.main_time_ns.load(Ordering::Relaxed),
                        entry.main_calls.load(Ordering::Relaxed),
                        entry.name.clone(),
                    )
                })
                .collect();
            if rows.is_empty() {
                continue;
            }
            rows.sort_unstable_by(|left, right| {
                right.0.cmp(&left.0).then_with(|| left.2.cmp(&right.2))
            });
            let _ = writeln!(
                out,
                "--- top 15 {label} methods by exclusive main-thread time (distinct={}) ---",
                rows.len()
            );
            for (time_ns, calls, name) in rows.iter().take(15) {
                let _ = writeln!(
                    out,
                    "  {:10.3} ms  {:>10} calls  {name}",
                    *time_ns as f64 / 1.0e6,
                    calls
                );
            }
            rows.sort_unstable_by(|left, right| {
                right.1.cmp(&left.1).then_with(|| left.2.cmp(&right.2))
            });
            let _ = writeln!(out, "--- top 15 {label} methods by main-thread call count ---");
            for (time_ns, calls, name) in rows.iter().take(15) {
                let _ = writeln!(
                    out,
                    "  {:>10} calls  {:10.3} ms  {name}",
                    calls,
                    *time_ns as f64 / 1.0e6
                );
            }
        }
    }
    let metrics = vm.metrics();
    let _ = writeln!(
        out,
        "--- existing incremental VM counters at the marker (cumulative, may overlap) ---"
    );
    let _ = writeln!(
        out,
        "  class_load_ms={} class_verify_ms={} class_init_ms={} loaded_classes={} initialized_classes={}",
        metrics.class_load_time_ms(),
        metrics.class_verify_time_ms(),
        metrics.class_init_time_ms(),
        metrics.total_loaded_classes.load(Ordering::Relaxed),
        metrics.initialized_classes.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "  jit_compile_ms={} compiles={} bailouts={} compiled_code_bytes={}",
        metrics.total_compile_time_ms(),
        metrics.total_compiles.load(Ordering::Relaxed),
        metrics.total_bailouts.load(Ordering::Relaxed),
        metrics.compiled_code_bytes.load(Ordering::Relaxed)
    );
    if let Ok(stats) = vm.garbage_collector().statistics() {
        let (arena_snap, old_gen_bytes, handle_index_len, global_roots_len) =
            vm.garbage_collector().memory_snapshot();
        let _ = writeln!(
            out,
            "  gc_total_ms={:.3} gc_concurrent_ms={:.3} gc_pause_ms={:.3} gc_young={} gc_full={} gc_old={} gc_steps={} allocated_bytes={} live_bytes={}",
            stats.total_collection_time.as_secs_f64() * 1000.0,
            stats.concurrent_time_us as f64 / 1000.0,
            stats.total_pause_time_us as f64 / 1000.0,
            stats.young_collections,
            stats.full_collections,
            stats.old_collections,
            stats.collection_steps,
            stats.total_allocated_bytes,
            stats.bytes_live
        );
        let reg_vm_mb = vm.reg_vm_cache().estimated_heap_bytes() as f64 / (1024.0 * 1024.0);
        let (
            jit_ic_mb,
            ret_ic_mb,
            jit_code_mb,
            ret_code_mb,
            ret_cnt,
            deopt_mb,
            call_loc_mb,
            mega_mb,
            owners_cnt,
            live_cnt,
        ) = vm
            .compiler()
            .map_or((0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0, 0), |c| {
                let (li, ri, lc, rc, rn, db, clb, mb, oc, livec) = c.memory_summary();
                let to_mb = |b: usize| b as f64 / (1024.0 * 1024.0);
                (
                    to_mb(li),
                    to_mb(ri),
                    to_mb(lc),
                    to_mb(rc),
                    rn,
                    to_mb(db),
                    to_mb(clb),
                    to_mb(mb),
                    oc,
                    livec,
                )
            });
        let _ = writeln!(
            out,
            "  gc_mem: slab_all={} ({:.1}MB) slab_active={} ({:.1}MB) slab_free={} ({:.1}MB) committed_blocks={} ext_los_count={} ext_los_mb={:.1} old_gen_mb={:.1} handle_index={} global_roots={} reg_vm_entries={} reg_vm_mb={:.1} jit_live={} jit_ic_mb={:.1} ret_ic_mb={:.1} jit_code_mb={:.1} ret_code_mb={:.1} retired={} deopt_mb={:.1} call_loc_mb={:.1} mega_mb={:.1} owners={}",
            arena_snap.slab_all_blocks,
            (arena_snap.slab_all_blocks * arena_snap.block_size) as f64 / (1024.0 * 1024.0),
            arena_snap.slab_active_blocks,
            (arena_snap.slab_active_blocks * arena_snap.block_size) as f64 / (1024.0 * 1024.0),
            arena_snap.slab_free_blocks,
            (arena_snap.slab_free_blocks * arena_snap.block_size) as f64 / (1024.0 * 1024.0),
            arena_snap.committed_blocks,
            arena_snap.external_los_count,
            arena_snap.external_los_bytes as f64 / (1024.0 * 1024.0),
            old_gen_bytes as f64 / (1024.0 * 1024.0),
            handle_index_len,
            global_roots_len,
            vm.reg_vm_cache().len(),
            reg_vm_mb,
            live_cnt,
            jit_ic_mb,
            ret_ic_mb,
            jit_code_mb,
            ret_code_mb,
            ret_cnt,
            deopt_mb,
            call_loc_mb,
            mega_mb,
            owners_cnt
        );
        let (_, _, rc_bytes) = vm.resolved_constants.memory_stats(|slot| {
            if slot.get().is_some() {
                size_of::<
                    Result<
                        ristretto_classloader::ClassHeapValue,
                        ristretto_classloader::ClassHeapValue,
                    >,
                >()
            } else {
                0
            }
        });
        let (_, _, mr_bytes) = vm
            .method_ref_cache()
            .memory_stats(crate::method_ref_cache::MethodRefEntry::estimated_extra_bytes);
        let (_, _, fr_bytes) = vm.field_ref_cache().memory_stats(|slot| {
            if slot.get().is_some() {
                size_of::<crate::field_ref_cache::ResolvedFieldRef>()
            } else {
                0
            }
        });
        let (_, _, ar_bytes) = vm
            .alloc_ref_cache()
            .memory_stats(crate::flat_fast::AllocRefEntry::estimated_extra_bytes);
        let (nat_cnt, nat_live, nat_quar) = ristretto_types::VM::native_memory(vm).memory_stats();
        let (mut cf_cp, mut cf_instr, mut cf_attr, mut cf_meta, mut cf_tables, mut cf_fast, mut cf_cnt) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        if let Some(reg) = vm.cached_class_registry() {
            for cls in reg.all_mirrors() {
                cf_cnt += 1;
                let (cp, ins, attr, meta, tab, fast) = cls.estimated_deep_heap_bytes();
                cf_cp += cp;
                cf_instr += ins;
                cf_attr += attr;
                cf_meta += meta;
                cf_tables += tab;
                cf_fast += fast;
            }
        }
        let to_mb = |b: usize| b as f64 / (1024.0 * 1024.0);
        let _ = writeln!(
            out,
            "  vm_mem: ref_caches={:.1}MB (rc={:.1} mr={:.1} fr={:.1} ar={:.1}) classes={} class_heap={:.1}MB (cp={:.1} instr={:.1} attr={:.1} meta={:.1} tables={:.1} fast_code={:.1}) native_mem={:.1}MB (cnt={} quar={:.1}MB) string_pool={} call_sites={}",
            to_mb(rc_bytes + mr_bytes + fr_bytes + ar_bytes),
            to_mb(rc_bytes),
            to_mb(mr_bytes),
            to_mb(fr_bytes),
            to_mb(ar_bytes),
            cf_cnt,
            to_mb(cf_cp + cf_instr + cf_attr + cf_meta + cf_tables + cf_fast),
            to_mb(cf_cp),
            to_mb(cf_instr),
            to_mb(cf_attr),
            to_mb(cf_meta),
            to_mb(cf_tables),
            to_mb(cf_fast),
            to_mb(nat_live),
            nat_cnt,
            to_mb(nat_quar),
            vm.string_pool_len(),
            vm.call_site_cache_len(),
        );
    }
    ristretto_intrinsics::mh_profile::write_report(&mut out);
    std::fs::write(path, out)
}
