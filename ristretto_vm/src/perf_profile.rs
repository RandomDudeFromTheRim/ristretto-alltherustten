//! Zero-overhead opt-in systemic runtime profiler.
//!
//! Activated only when `RISTRETTO_PERF_PROFILE_FILE` is set in the environment. When unset,
//! every probe executes a single relaxed `OnceLock` check and performs no allocations or locks.

use dashmap::DashMap;
use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

static ENABLED: OnceLock<bool> = OnceLock::new();
static FFI_STATS: OnceLock<DashMap<&'static str, (AtomicU64, AtomicU64)>> = OnceLock::new();
static ASYNC_EXITS_COUNT: AtomicU64 = AtomicU64::new(0);
static ASYNC_EXITS_NS: AtomicU64 = AtomicU64::new(0);
static INVOKE_MEGA_FAST_HITS: AtomicU64 = AtomicU64::new(0);
static INVOKE_ASYNC_MISSES: AtomicU64 = AtomicU64::new(0);
static DEOPT_TOTAL: AtomicU64 = AtomicU64::new(0);
static DEOPT_BANNED_TOTAL: AtomicU64 = AtomicU64::new(0);
static CAN_COMPILE_REJECTS: AtomicU64 = AtomicU64::new(0);
static HOT_SITES: OnceLock<DashMap<String, (AtomicU64, AtomicU64)>> = OnceLock::new();
static SAMPLE_FRAMES: OnceLock<DashMap<String, AtomicU64>> = OnceLock::new();
static SAMPLE_TOTAL: AtomicU64 = AtomicU64::new(0);
static SYNC_INTRINSIC_COUNTER: AtomicU64 = AtomicU64::new(0);
static SYNC_INTRINSIC_SAMPLES: OnceLock<DashMap<String, AtomicU64>> = OnceLock::new();
static MH_PLAN_EVENTS: OnceLock<DashMap<String, AtomicU64>> = OnceLock::new();
static MH_PLAN_BUILD_CALLS: AtomicU64 = AtomicU64::new(0);
static MH_PLAN_BUILD_NS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn is_enabled() -> bool {
    *ENABLED.get_or_init(|| {
        std::env::var_os("RISTRETTO_PERF_PROFILE_FILE").is_some_and(|v| !v.is_empty())
    })
}

#[inline]
pub(crate) fn record_ffi_helper(name: &'static str, elapsed_ns: u64) {
    let map = FFI_STATS.get_or_init(DashMap::new);
    if let Some(entry) = map.get(name) {
        entry.0.fetch_add(1, Ordering::Relaxed);
        entry.1.fetch_add(elapsed_ns, Ordering::Relaxed);
    } else {
        let entry = map
            .entry(name)
            .or_insert_with(|| (AtomicU64::new(0), AtomicU64::new(0)));
        entry.0.fetch_add(1, Ordering::Relaxed);
        entry.1.fetch_add(elapsed_ns, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn record_async_exit(elapsed_ns: u64) {
    ASYNC_EXITS_COUNT.fetch_add(1, Ordering::Relaxed);
    ASYNC_EXITS_NS.fetch_add(elapsed_ns, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_invoke_mega_hit() {
    INVOKE_MEGA_FAST_HITS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_invoke_async_miss(site: impl FnOnce() -> String, elapsed_ns: u64) {
    INVOKE_ASYNC_MISSES.fetch_add(1, Ordering::Relaxed);
    // Sample every 64th call or any call >= 50us to keep profiling overhead negligible
    let n = INVOKE_ASYNC_MISSES.load(Ordering::Relaxed);
    if elapsed_ns >= 50_000 || n.is_multiple_of(64) {
        record_hot_site(&site(), elapsed_ns);
    }
}

pub(crate) fn record_hot_site(key: &str, elapsed_ns: u64) {
    let map = HOT_SITES.get_or_init(DashMap::new);
    if let Some(entry) = map.get(key) {
        entry.0.fetch_add(1, Ordering::Relaxed);
        entry.1.fetch_add(elapsed_ns, Ordering::Relaxed);
    } else if map.len() < 16_384 {
        let entry = map
            .entry(key.to_owned())
            .or_insert_with(|| (AtomicU64::new(0), AtomicU64::new(0)));
        entry.0.fetch_add(1, Ordering::Relaxed);
        entry.1.fetch_add(elapsed_ns, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn record_deopt(banned: bool) {
    DEOPT_TOTAL.fetch_add(1, Ordering::Relaxed);
    if banned {
        DEOPT_BANNED_TOTAL.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn record_can_compile_reject() {
    CAN_COMPILE_REJECTS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_sync_intrinsic_sample(name: &str) {
    let n = SYNC_INTRINSIC_COUNTER.fetch_add(1, Ordering::Relaxed);
    if !n.is_multiple_of(256) {
        return;
    }
    let map = SYNC_INTRINSIC_SAMPLES.get_or_init(DashMap::new);
    if let Some(entry) = map.get(name) {
        entry.fetch_add(1, Ordering::Relaxed);
    } else if map.len() < 4096 {
        map.entry(name.to_owned())
            .or_insert_with(|| AtomicU64::new(0))
            .fetch_add(1, Ordering::Relaxed);
    }
}

/// Records a MethodHandle-plan cache outcome when the opt-in profiler is enabled.
/// Example keys: `mh_plan_build_ok:<handle-class>`, `mh_plan_reject:unsupported:<handle-class>`,
/// `mh_native_compile_ok`, `mh_native_compile_fail`, `mh_site_native_exec`, `mh_site_rust_exec`.
pub(crate) fn record_mh_plan_event(event: &str) {
    if !is_enabled() {
        return;
    }
    let map = MH_PLAN_EVENTS.get_or_init(DashMap::new);
    if let Some(entry) = map.get(event) {
        entry.fetch_add(1, Ordering::Relaxed);
    } else if map.len() < 4096 {
        map.entry(event.to_owned())
            .or_insert_with(|| AtomicU64::new(0))
            .fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn record_mh_plan_build_ns(elapsed_ns: u64) {
    MH_PLAN_BUILD_CALLS.fetch_add(1, Ordering::Relaxed);
    MH_PLAN_BUILD_NS.fetch_add(elapsed_ns, Ordering::Relaxed);
}

pub(crate) fn record_thread_sample(frame_key: &str) {
    SAMPLE_TOTAL.fetch_add(1, Ordering::Relaxed);
    let map = SAMPLE_FRAMES.get_or_init(DashMap::new);
    if let Some(entry) = map.get(frame_key) {
        entry.fetch_add(1, Ordering::Relaxed);
    } else if map.len() < 16_384 {
        map.entry(frame_key.to_owned())
            .or_insert_with(|| AtomicU64::new(0))
            .fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn format_counters_report() -> String {
    let mut out = String::new();
    let async_count = ASYNC_EXITS_COUNT.load(Ordering::Relaxed);
    let async_ms = ASYNC_EXITS_NS.load(Ordering::Relaxed) / 1_000_000;
    let async_avg_us = if async_count > 0 {
        (ASYNC_EXITS_NS.load(Ordering::Relaxed) / async_count) / 1_000
    } else {
        0
    };
    let _ = writeln!(
        out,
        "--- JIT Slow Paths & Runtime Exits ---\nrun_async_gc_safe: calls={async_count} total_ms={async_ms} avg_us={async_avg_us}"
    );
    let _ = writeln!(
        out,
        "invoke_mega_fast_hits={} invoke_async_misses={} deopts={} deopt_banned={} can_compile_rejects={}",
        INVOKE_MEGA_FAST_HITS.load(Ordering::Relaxed),
        INVOKE_ASYNC_MISSES.load(Ordering::Relaxed),
        DEOPT_TOTAL.load(Ordering::Relaxed),
        DEOPT_BANNED_TOTAL.load(Ordering::Relaxed),
        CAN_COMPILE_REJECTS.load(Ordering::Relaxed),
    );

    if let Some(map) = MH_PLAN_EVENTS.get() {
        let mut rows: Vec<(String, u64)> = map
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().load(Ordering::Relaxed)))
            .collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let _ = writeln!(out, "\n--- MethodHandle Plan Cache Events ---");
        for (event, count) in rows.into_iter().take(30) {
            let _ = writeln!(out, "  {count:<10} {event}");
        }
        let build_calls = MH_PLAN_BUILD_CALLS.load(Ordering::Relaxed);
        let build_ms = MH_PLAN_BUILD_NS.load(Ordering::Relaxed) / 1_000_000;
        let build_avg_us = if build_calls > 0 {
            (MH_PLAN_BUILD_NS.load(Ordering::Relaxed) / build_calls) / 1_000
        } else {
            0
        };
        let _ = writeln!(
            out,
            "  mh_plan_build_attempts={build_calls} mh_plan_build_total_ms={build_ms} mh_plan_build_avg_us={build_avg_us}"
        );
    }

    if let Some(map) = FFI_STATS.get() {
        let mut rows: Vec<(&'static str, u64, u64)> = map
            .iter()
            .map(|e| {
                (
                    *e.key(),
                    e.value().0.load(Ordering::Relaxed),
                    e.value().1.load(Ordering::Relaxed),
                )
            })
            .collect();
        rows.sort_by(|a, b| b.2.cmp(&a.2));
        let _ = writeln!(out, "\n--- guard_ffi Helpers (sorted by total_ms) ---");
        for (name, count, ns) in rows {
            let ms = ns / 1_000_000;
            let avg_us = if count > 0 { (ns / count) / 1_000 } else { 0 };
            let _ = writeln!(out, "  {name:<32} calls={count:<10} total_ms={ms:<8} avg_us={avg_us}");
        }
    }

    if let Some(map) = HOT_SITES.get() {
        let mut rows: Vec<(String, u64, u64)> = map
            .iter()
            .map(|e| {
                (
                    e.key().clone(),
                    e.value().0.load(Ordering::Relaxed),
                    e.value().1.load(Ordering::Relaxed),
                )
            })
            .collect();
        rows.sort_by(|a, b| b.2.cmp(&a.2));
        let _ = writeln!(out, "\n--- Top 20 Hot Async Invoke Sites by total_ms ---");
        for (site, count, ns) in rows.iter().take(20) {
            let ms = ns / 1_000_000;
            let _ = writeln!(out, "  samples={count:<8} total_ms={ms:<8} {site}");
        }
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        let _ = writeln!(out, "\n--- Top 20 Hot Async Invoke Sites by sample count ---");
        for (site, count, ns) in rows.iter().take(20) {
            let ms = ns / 1_000_000;
            let _ = writeln!(out, "  samples={count:<8} total_ms={ms:<8} {site}");
        }
    }

    if let Some(map) = SYNC_INTRINSIC_SAMPLES.get() {
        let mut rows: Vec<(String, u64)> = map
            .iter()
            .map(|e| (e.key().clone(), e.value().load(Ordering::Relaxed)))
            .collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        let _ = writeln!(
            out,
            "\n--- Top 15 Sync Intrinsics (1/256 sampled, est_calls = samples * 256) ---"
        );
        for (name, count) in rows.into_iter().take(15) {
            let _ = writeln!(
                out,
                "  samples={count:<8} est_calls={:<11} {name}",
                count * 256
            );
        }
    }

    let total_samples = SAMPLE_TOTAL.load(Ordering::Relaxed);
    if total_samples > 0
        && let Some(map) = SAMPLE_FRAMES.get()
    {
        let mut rows: Vec<(String, u64)> = map
            .iter()
            .map(|e| (e.key().clone(), e.value().load(Ordering::Relaxed)))
            .collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        let _ = writeln!(
            out,
            "\n--- Top 30 Active Thread Stack Samples (total={total_samples}) ---"
        );
        for (frame, count) in rows.into_iter().take(30) {
            let pct = (count * 1000) / total_samples.max(1);
            let _ = writeln!(
                out,
                "  {:>2}.{}% ({count:<6}) {frame}",
                pct / 10,
                pct % 10
            );
        }
    }
    out
}
