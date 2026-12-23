//! Opt-in exclusive phase accounting for MethodHandle lambda-form interpretation.
//!
//! Enabled by the same `RISTRETTO_BOOT_PROFILE_FILE` gate as the VM's boot profile. Only the
//! launcher main thread is measured. This module intentionally has no dependency on the VM.

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Exclusive phases inside the MethodHandle intrinsic/helper call tree.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Phase {
    InvokeHandlePrologue = 0,
    TargetDecode = 1,
    HolderDispatch = 2,
    TargetGetClass = 3,
    TargetFieldOps = 4,
    TargetDescriptor = 5,
    TargetLookup = 6,
    TargetExecute = 7,
    TargetSpecial = 8,
    HolderSetup = 9,
    HolderLambdaForm = 10,
    HolderFallback = 11,
    LambdaHeader = 12,
    LambdaNameLoop = 13,
    LambdaResult = 14,
    NameDecode = 15,
    NameResolveArgs = 16,
    NameInvoke = 17,
    NameBox = 18,
    TargetTotal = 19,
}

const PHASES: usize = 20;
const NAMES: [&str; PHASES] = [
    "invoke_handle.prologue",
    "target.decode",
    "target.holder_dispatch",
    "target.get_class",
    "target.field_ops",
    "target.descriptor",
    "target.lookup",
    "target.execute",
    "target.special",
    "holder.setup",
    "holder.lambda_form",
    "holder.fallback",
    "lambda.header",
    "lambda.name_loop",
    "lambda.result",
    "name.decode",
    "name.resolve_args",
    "name.invoke",
    "name.box",
    "target.total",
];

static ENABLED: OnceLock<bool> = OnceLock::new();
static NANOS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static CALLS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub const COUNT_INVOKE_EXACT_ENTRY: usize = 0;
pub const COUNT_INVOKE_HANDLE_ENTRY: usize = 1;
pub const COUNT_LAMBDA_FORM_ENTRY: usize = 2;
pub const COUNT_NAME_ENTRY: usize = 3;
const COUNT_NAMES: [&str; 4] = [
    "MethodHandle.invokeExact entries",
    "invoke_handle entries (invokeExact+invokeBasic)",
    "interpret_lambda_form entries",
    "interpret_name entries",
];

thread_local! {
    static IS_MAIN: Cell<bool> = const { Cell::new(false) };
    static STATE: RefCell<PhaseState> = RefCell::new(PhaseState {
        current: None,
        since: Instant::now(),
        main_seen: false,
    });
}

struct PhaseState {
    current: Option<usize>,
    since: Instant,
    main_seen: bool,
}

fn enabled() -> bool {
    *ENABLED.get_or_init(|| {
        std::env::var_os("RISTRETTO_BOOT_PROFILE_FILE").is_some_and(|value| !value.is_empty())
    })
}

fn is_main() -> bool {
    IS_MAIN.with(Cell::get)
}

/// Marks the launcher thread whose calls this profile records.
pub fn mark_main_thread() {
    IS_MAIN.with(|value| value.set(true));
}

/// Increments one non-timed entry counter (only on the main thread).
#[inline]
pub fn count_entry(counter: usize) {
    if enabled() && is_main() && counter < COUNTS.len() {
        COUNTS[counter].fetch_add(1, Ordering::Relaxed);
    }
}

/// Enters one exclusive MethodHandle phase, returning `None` when profiling is disabled.
#[inline]
#[must_use]
pub fn enter(phase: Phase) -> Option<PhaseScope> {
    if !enabled() || !is_main() {
        return None;
    }
    let previous = STATE.with(|cell| {
        let mut state = cell.borrow_mut();
        let now = Instant::now();
        let previous = state.current;
        if let Some(current) = state.current {
            add(current, now.saturating_duration_since(state.since));
        }
        state.current = Some(phase as usize);
        state.since = now;
        CALLS[phase as usize].fetch_add(1, Ordering::Relaxed);
        previous
    });
    Some(PhaseScope { previous })
}

fn add(phase: usize, elapsed: std::time::Duration) {
    NANOS[phase].fetch_add(
        u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
}

/// Restores the previous phase and records the just-finished exclusive slice.
#[derive(Debug)]
pub struct PhaseScope {
    previous: Option<usize>,
}

impl Drop for PhaseScope {
    fn drop(&mut self) {
        STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            let now = Instant::now();
            if let Some(current) = state.current {
                add(current, now.saturating_duration_since(state.since));
            }
            state.current = self.previous;
            state.since = now;
        });
    }
}

/// Appends the exclusive MethodHandle phase table to a boot profile snapshot.
pub fn write_report(out: &mut String) {
    if !enabled() {
        return;
    }
    use std::fmt::Write as _;
    let _ = writeln!(out, "--- MethodHandle invokeExact exclusive Rust phase attribution (main thread) ---");
    for (index, name) in NAMES.iter().enumerate() {
        let ns = NANOS[index].load(Ordering::Relaxed);
        let calls = CALLS[index].load(Ordering::Relaxed);
        if calls != 0 {
            let _ = writeln!(
                out,
                "  {name:<26} calls={calls:<10} ms={:.3}  avg_us={:.3}",
                ns as f64 / 1.0e6,
                if calls == 0 { 0.0 } else { ns as f64 / calls as f64 / 1.0e3 }
            );
        }
    }
    for (index, name) in COUNT_NAMES.iter().enumerate() {
        let _ = writeln!(
            out,
            "  {name:<45} {}",
            COUNTS[index].load(Ordering::Relaxed)
        );
    }
}
