//! Lightweight opt-in wall-clock accounting for the launcher's boot window.
//!
//! Enabled by `RISTRETTO_BOOT_PROFILE_FILE` plus a marker path reported by the
//! harness.  Synchronous scopes attribute their elapsed time to the innermost
//! active bucket; the enclosing bucket resumes when the inner scope exits.
//! Metrics that already exist elsewhere (class pipeline, GC, compile count) are
//! snapshotted into the same report.  All counters are inert unless enabled.

use crate::VM;
use ristretto_types::VM as _;
use std::cell::RefCell;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::OnceLock;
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
}

const BUCKETS: usize = 6;
const NAMES: [&str; BUCKETS] = [
    "jit_compile",
    "interpreter",
    "jit_execution",
    "invoke_slow",
    "invoke_resolve",
    "invoke_dispatch",
];

static ENABLED: OnceLock<bool> = OnceLock::new();
static START: OnceLock<Instant> = OnceLock::new();
static ALL_NS: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static MAIN_NS: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static ENTERS: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static NATIVE_NS: AtomicU64 = AtomicU64::new(0);
static NATIVE_MAIN_NS: AtomicU64 = AtomicU64::new(0);
static NATIVE_CALLS: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
struct ThreadState {
    current: Option<usize>,
    since: Instant,
    is_main: bool,
}

thread_local! {
    static THREAD: RefCell<ThreadState> = RefCell::new(ThreadState {
        current: None,
        since: Instant::now(),
        is_main: false,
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
    THREAD.with(|state| {
        let mut state = state.borrow_mut();
        state.is_main = true;
        state.current = None;
        state.since = now;
    });
}

/// Elapsed wall time since [`start_window`] was called, or zero when disabled.
#[must_use]
pub fn elapsed_ns() -> u64 {
    START
        .get()
        .map_or(0, |start| u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX))
}

fn add_time(bucket: usize, elapsed_ns: u64, is_main: bool) {
    ALL_NS[bucket].fetch_add(elapsed_ns, Ordering::Relaxed);
    if is_main {
        MAIN_NS[bucket].fetch_add(elapsed_ns, Ordering::Relaxed);
    }
}

/// RAII token for an exclusive synchronous execution scope.
#[derive(Debug)]
pub struct BootScope {
    previous: Option<usize>,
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
            state.current = self.previous;
            state.since = now;
        });
    }
}

/// Enters an exclusive synchronous scope, returning `None` when profiling is disabled.
#[inline]
#[must_use]
pub fn enter(bucket: BootBucket) -> Option<BootScope> {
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
        }
        let previous = state.current;
        state.current = Some(index);
        state.since = now;
        Some(BootScope { previous })
    })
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
    let mut out = String::new();
    let _ = writeln!(out, "=== RISTRETTO BOOT PROFILE ===");
    let _ = writeln!(out, "wall_window_to_marker_ms={:.3}", window_ns as f64 / 1.0e6);
    let _ = writeln!(out, "--- exclusive synchronous scopes (innermost wins) ---");
    let mut all_total = 0u64;
    let mut main_total = 0u64;
    for bucket in 0..BUCKETS {
        let all = ALL_NS[bucket].load(Ordering::Relaxed);
        let main = MAIN_NS[bucket].load(Ordering::Relaxed);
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
    }
    std::fs::write(path, out)
}
