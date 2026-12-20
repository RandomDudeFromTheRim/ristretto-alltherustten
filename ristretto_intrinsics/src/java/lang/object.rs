use crate::java::lang::thread::{ThreadState, clear_thread_interrupted_flag, set_thread_status};
use ristretto_classfile::VersionSpecification::{Any, GreaterThan, LessThanOrEqual};
use ristretto_classfile::{JAVA_11, JAVA_17};
use ristretto_classloader::{BorrowedReturn, BorrowedValue, Class, FlatReference, GcObject, Value};
use ristretto_gc::TYPE_ID_DOUBLE_ARRAY;
use ristretto_macros::intrinsic_method;
use ristretto_types::Assignable;
use ristretto_types::Error::InternalError;
use ristretto_types::JavaError::{
    CloneNotSupportedException, IllegalArgumentException, InterruptedException,
};
use ristretto_types::JavaObject;
use ristretto_types::Thread;
use ristretto_types::VM;
use ristretto_types::{Parameters, Result};
use std::sync::Arc;
use std::time::Duration;

/// Register finalizable instances when Object's constructor successfully completes.
/// A subclass constructor may subsequently fail; that does not undo finalizability.
#[intrinsic_method("java/lang/Object.<init>()V", Any)]
pub async fn init<T: Thread + 'static>(
    thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let value = parameters.pop()?;
    register_finalizer(&thread, &value).await?;
    Ok(None)
}

async fn register_finalizer<T: Thread + 'static>(thread: &Arc<T>, value: &Value) -> Result<()> {
    if !thread.vm()?.finalization_enabled() {
        return Ok(());
    }
    let class = value.as_object_ref()?.class().clone();
    if let Ok(method) = class.resolve_method("finalize", "()V")
        && method.declaring_class.name() != "java/lang/Object"
    {
        thread
            .invoke(
                "java/lang/ref/Finalizer",
                "register(Ljava/lang/Object;)V",
                std::slice::from_ref(value),
            )
            .await?;
    }
    Ok(())
}

/// Helper to get a stable identifier for an object to use as a monitor key.
#[must_use]
pub fn get_monitor_id(reference: &GcObject) -> Option<i64> {
    let id = reference.as_handle_i64();
    (id != 0).then_some(id)
}

/// Checks synchronously whether non-array `class` implements `java/lang/Cloneable`.
/// Returns `None` if any class in the hierarchy has not finished linking.
fn implements_cloneable_sync(class: &Class) -> Option<bool> {
    fn checked_parent(cls: &Class) -> Option<Option<Arc<Class>>> {
        let parent = cls.parent().ok()?;
        if parent.is_none() && cls.class_file().super_class != 0 {
            return None;
        }
        Some(parent)
    }
    fn iface_is_cloneable(cls: &Class) -> Option<bool> {
        let ifaces = cls.interfaces().ok()?;
        if ifaces.len() < cls.class_file().interfaces.len() {
            return None;
        }
        for iface in ifaces {
            if iface.name() == "java/lang/Cloneable" || iface_is_cloneable(&iface)? {
                return Some(true);
            }
        }
        Some(false)
    }
    if iface_is_cloneable(class)? {
        return Some(true);
    }
    let mut cursor = checked_parent(class)?;
    while let Some(parent) = cursor {
        if iface_is_cloneable(&parent)? {
            return Some(true);
        }
        cursor = checked_parent(&parent)?;
    }
    Some(false)
}

/// Returns `Some(true)` if `class` or any non-`Object` superclass declares `finalize()V`.
/// Returns `None` if any superclass has not finished linking.
fn has_custom_finalizer_sync(class: &Class) -> Option<bool> {
    if class.name() == "java/lang/Object" {
        return Some(false);
    }
    if class.method("finalize", "()V").is_some() {
        return Some(true);
    }
    let mut cursor = class.parent().ok()?;
    if cursor.is_none() && class.class_file().super_class != 0 {
        return None;
    }
    while let Some(parent) = cursor {
        if parent.name() == "java/lang/Object" {
            return Some(false);
        }
        if parent.method("finalize", "()V").is_some() {
            return Some(true);
        }
        let next = parent.parent().ok()?;
        if next.is_none() && parent.class_file().super_class != 0 {
            return None;
        }
        cursor = next;
    }
    Some(false)
}

/// Zero-async fast path for `java/lang/Object.clone()`.
///
/// Handles all arrays (always `Cloneable`, never finalizable) and non-finalizable `Cloneable`
/// objects directly in the current thread's TLAB; falls back to async `clone` on TLAB miss,
/// large objects (>16 KiB), `Reference` subclasses, or finalizable objects.
pub fn clone_fast<T: Thread + 'static>(
    thread: &Arc<T>,
    args: &[BorrowedValue<'_>],
) -> Result<Option<BorrowedReturn>> {
    let [BorrowedValue::Object(Some(object))] = args else {
        return Ok(None);
    };
    let tid = object.type_id();
    let is_array = tid <= TYPE_ID_DOUBLE_ARRAY || object.is_reference_array();
    if !is_array {
        let Some(obj_class) = object.class_ref() else {
            return Ok(None);
        };
        let Some(is_cloneable) = implements_cloneable_sync(obj_class) else {
            return Ok(None);
        };
        if !is_cloneable {
            return Err(CloneNotSupportedException(
                [
                    "class ",
                    obj_class.name(),
                    " does not implement Cloneable",
                ]
                .concat(),
            )
            .into());
        }
        if thread.vm()?.finalization_enabled()
            && has_custom_finalizer_sync(obj_class).unwrap_or(true)
        {
            // Finalizable instance: use async fallback to register with `java.lang.ref.Finalizer`.
            return Ok(None);
        }
    }
    Ok(object.try_clone_fast().map(BorrowedReturn::Object))
}

/// Intrinsic methods for `java/lang/Object.clone()`.
///
/// # References
///
/// - [java.lang.Object.clone()](https://docs.oracle.com/en/java/javase/25/docs/api/java.base/java/lang/Object.html#clone())
#[intrinsic_method(
    "java/lang/Object.clone()Ljava/lang/Object;",
    Any,
    fast_sync = clone_fast
)]
pub async fn clone<T: Thread + 'static>(
    thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let Some(reference) = parameters.pop_reference()? else {
        return Err(InternalError(
            "clone() called on non-reference value".to_string(),
        ));
    };

    let object_class = match reference.as_reference()? {
        FlatReference::Object(object) => Some(object.class().clone()),
        _ => None,
    };
    if let Some(object_class) = &object_class {
        let cloneable_class = thread.class("java.lang.Cloneable").await?;
        if !cloneable_class
            .is_assignable_from(&thread, object_class)
            .await?
        {
            return Err(CloneNotSupportedException(
                [
                    "class ",
                    object_class.name(),
                    " does not implement Cloneable",
                ]
                .concat(),
            )
            .into());
        }
    }
    let cloned = reference.try_clone_async().await?;
    let value = Value::Object(Some(cloned));
    if object_class.is_some() {
        register_finalizer(&thread, &value).await?;
    }
    Ok(Some(value))
}

/// Zero-refcount fast path for `java/lang/Object.getClass()` when the receiver's
/// `java.lang.Class` mirror has already been materialized.
///
/// # Errors
/// Returns an error if the VM cannot be accessed.
pub fn get_class_fast<T: Thread + 'static>(
    thread: &Arc<T>,
    args: &[BorrowedValue<'_>],
) -> Result<Option<BorrowedReturn>> {
    let [BorrowedValue::Object(Some(object))] = args else {
        return Ok(None);
    };
    let tid = object.type_id();
    if tid <= TYPE_ID_DOUBLE_ARRAY {
        Ok(thread.vm()?.cached_primitive_array_mirror_return(tid))
    } else {
        Ok(object.cached_class_mirror_return())
    }
}

#[intrinsic_method(
    "java/lang/Object.getClass()Ljava/lang/Class;",
    Any,
    fast_sync = get_class_fast
)]
pub async fn get_class<T: Thread + 'static>(
    thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let Some(object) = parameters.pop_reference()? else {
        return Err(InternalError("no object reference defined".to_string()));
    };
    let tid = object.type_id();
    let object = Value::Object(Some(object));
    let class = ristretto_types::method_resolution::receiver_class(&*thread, &object).await?;
    let class = class.to_object(&thread).await?;
    if tid <= TYPE_ID_DOUBLE_ARRAY
        && let Value::Object(Some(mirror)) = &class
    {
        thread.vm()?.cache_primitive_array_mirror(tid, mirror);
    }
    Ok(Some(class))
}

/// Mixes a sequential 64-bit `ObjectId` into a well-distributed non-negative 31-bit
/// Java identity hash code using the SplitMix64 avalanche finalizer.
///
/// Raw `ObjectId`s are allocated sequentially (`1, 2, 3, ...`), which causes severe hash
/// collisions in `HashMap`s / `Reference2ObjectMap`s keyed by identity-hashed objects or
/// enums (e.g. Minecraft's `StateDefinition` property maps). Mixing spreads sequential IDs
/// uniformly across all 31 bits while remaining deterministic and stable for the object's
/// lifetime.
#[inline]
#[expect(clippy::cast_possible_truncation)]
pub(crate) fn mix_identity_hash(id: u64) -> i32 {
    let mut h = id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    let hash = ((h ^ (h >> 32)) as u32) & 0x7fff_ffff;
    zerocopy::transmute!(hash)
}

/// Zero-refcount fast path for `java/lang/Object.hashCode()I`.
///
/// # Errors
/// Never returns an error; delegates malformed argument lists to `hash_code`.
pub fn hash_code_fast<T: Thread + 'static>(
    _thread: &Arc<T>,
    args: &[BorrowedValue<'_>],
) -> Result<Option<BorrowedReturn>> {
    let [BorrowedValue::Object(Some(reference))] = args else {
        return Ok(None);
    };
    let id = u64::from_ne_bytes(reference.identity().to_i64().to_ne_bytes());
    Ok(Some(BorrowedReturn::Int(mix_identity_hash(id))))
}

#[intrinsic_method("java/lang/Object.hashCode()I", Any, fast_sync = hash_code_fast)]
pub fn hash_code<T: Thread + 'static>(
    _thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let Some(reference) = parameters.pop_reference()? else {
        return Err(InternalError("no object reference defined".to_string()));
    };
    let id = u64::from_ne_bytes(reference.identity().to_i64().to_ne_bytes());
    Ok(Some(Value::Int(mix_identity_hash(id))))
}

#[intrinsic_method("java/lang/Object.notify()V", Any)]
pub fn notify<T: Thread + 'static>(
    thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let Some(reference) = parameters.pop_reference()? else {
        return Err(InternalError(
            "notify() called on null reference".to_string(),
        ));
    };

    if let Some(id) = get_monitor_id(&reference) {
        let vm = thread.vm()?;
        let monitor = vm.monitor_registry().monitor(id);
        monitor.notify(thread.logical_thread_id())?;
    }

    Ok(None)
}

#[intrinsic_method("java/lang/Object.notifyAll()V", Any)]
pub fn notify_all<T: Thread + 'static>(
    thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let Some(reference) = parameters.pop_reference()? else {
        return Err(InternalError(
            "notifyAll() called on null reference".to_string(),
        ));
    };

    if let Some(id) = get_monitor_id(&reference) {
        let vm = thread.vm()?;
        let monitor = vm.monitor_registry().monitor(id);
        monitor.notify_all(thread.logical_thread_id())?;
    }

    Ok(None)
}

#[intrinsic_method("java/lang/Object.registerNatives()V", LessThanOrEqual(JAVA_11))]
pub fn register_natives<T: Thread + 'static>(
    _thread: Arc<T>,
    _parameters: Parameters,
) -> Result<Option<Value>> {
    Ok(None)
}

#[intrinsic_method("java/lang/Object.wait(J)V", LessThanOrEqual(JAVA_17))]
pub async fn wait<T: Thread + 'static>(
    thread: Arc<T>,
    parameters: Parameters,
) -> Result<Option<Value>> {
    wait_0(thread, parameters).await
}

struct WaitGuard<'a> {
    carrier: Value,
    metrics: &'a ristretto_types::ThreadMetrics,
    track_time: bool,
    started_at: Option<std::time::Instant>,
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        let _ = set_thread_status(&self.carrier, ThreadState::RUNNABLE);
        self.metrics.clear_waiting_monitor();
        let elapsed_ns = self.started_at.map_or(0, |s| {
            u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
        });
        self.metrics.record_waited(elapsed_ns, self.track_time);
    }
}

#[intrinsic_method("java/lang/Object.wait0(J)V", GreaterThan(JAVA_17))]
pub async fn wait_0<T: Thread + 'static>(
    thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let millis = parameters.pop_long()?;
    let object = parameters.pop_reference()?;
    let Some(reference) = object else {
        return Err(InternalError("wait() called on null reference".to_string()));
    };

    if millis < 0 {
        return Err(IllegalArgumentException("timeout value is negative".to_string()).into());
    }

    // Use standard monitor wait / notify for all objects including Thread objects. Thread
    // termination calls notifyAll() on the Thread object's monitor, so Thread.join() works
    // correctly via the monitor mechanism.
    let vm = thread.vm()?;
    let monitor_id = { get_monitor_id(&reference) };
    if let Some(id) = monitor_id {
        let monitor = vm.monitor_registry().monitor(id);
        let track_time = vm
            .metrics()
            .thread_contention_monitoring_enabled
            .load(std::sync::atomic::Ordering::Relaxed);
        drop(vm);
        // On JDK 25+ (JEP 491), an unpinned virtual thread unmounts instead of pinning the carrier.
        let _ = thread.try_unmount_for_wait(monitor.clone(), millis).await?;
        let thread_clone = thread.clone();
        let is_interrupted =
            move || thread_clone.is_interrupted(false) || thread_clone.has_pending_stop();

        let logical_id = thread.logical_thread_id();
        let carrier_object = thread.carrier_object().await;
        let current_object = thread.java_object().await;
        thread.metrics().set_waiting_monitor(
            id,
            Value::Object(Some(reference.rooted_clone())),
            false,
        );
        let state = if millis == 0 {
            ThreadState::WAITING
        } else {
            ThreadState::TIMED_WAITING
        };
        let _ = set_thread_status(&carrier_object, state);
        let wait_guard = WaitGuard {
            carrier: carrier_object,
            metrics: thread.metrics(),
            track_time,
            started_at: if track_time {
                ristretto_types::metrics::monotonic_now()
            } else {
                None
            },
        };
        #[cfg(not(target_family = "wasm"))]
        let exit_state = thread
            .vm()
            .ok()
            .and_then(|vm| ristretto_types::VmExitState::for_vm(&*vm).ok());
        #[cfg(not(target_family = "wasm"))]
        let thread_id = thread.id();
        let wait_future = async {
            if millis == 0 {
                monitor.wait_interruptibly(logical_id, is_interrupted).await
            } else {
                let duration = Duration::from_millis(u64::try_from(millis)?);
                monitor
                    .wait_timeout_interruptibly(logical_id, duration, is_interrupted)
                    .await
            }
        };
        #[cfg(not(target_family = "wasm"))]
        let interrupted = if let Some(exit_state) = exit_state {
            tokio::select! {
                biased;
                () = exit_state.notified_shutdown_for(thread_id) => {
                    return Err(ristretto_types::Error::Exit(exit_state.exit_code().unwrap_or(0)));
                }
                result = wait_future => result?,
            }
        } else {
            wait_future.await?
        };
        #[cfg(target_family = "wasm")]
        let interrupted = wait_future.await?;
        drop(wait_guard);

        thread.poll_thread_control().await?;

        if interrupted {
            // Clear the interrupt flag (consumed by InterruptedException)
            thread.is_interrupted(true);
            clear_thread_interrupted_flag(&current_object);
            return Err(InterruptedException("Thread interrupted while waiting".into()).into());
        }
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ristretto_classloader::{Object, Reference};

    #[tokio::test]
    async fn test_notify_all() -> Result<()> {
        let (_vm, thread) = crate::test::thread().await?;
        let object_class = thread.class("java/lang/Object").await?;
        let object = Object::new(object_class)?;
        let object_value =
            Value::new_object(thread.vm()?.garbage_collector(), Reference::Object(object));

        // Acquire monitor
        if let Value::Object(Some(reference)) = &object_value {
            let monitor_id = get_monitor_id(reference).expect("monitor id");
            let vm = thread.vm()?;
            let monitor = vm.monitor_registry().monitor(monitor_id);
            monitor.acquire(thread.id()).await?;
        }

        let parameters = Parameters::new(vec![object_value]);
        let result = notify_all(thread, parameters)?;
        assert_eq!(result, None);
        Ok(())
    }

    // TODO: Add test for clone of Value::Object
    #[tokio::test]
    async fn test_clone() -> Result<()> {
        let (_vm, thread) = crate::test::thread().await?;
        // Create a proper object for cloning test
        let object_class = thread.class("java/lang/Object").await?;
        let object = Object::new(object_class)?;
        let object_value =
            Value::new_object(thread.vm()?.garbage_collector(), Reference::Object(object));
        let parameters = Parameters::new(vec![object_value]);

        // This should fail because Object doesn't implement Cloneable
        let result = clone(thread, parameters).await;
        assert!(result.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_clone_class_throws_clone_not_supported() -> Result<()> {
        let (_vm, thread) = crate::test::thread().await?;
        let string_class = thread.class("java/lang/String").await?;
        let class_object = string_class.to_object(&thread).await?;
        let parameters = Parameters::new(vec![class_object]);
        let result = clone(thread, parameters).await;
        assert!(matches!(
            result,
            Err(ristretto_types::Error::JavaError(
                CloneNotSupportedException(_)
            ))
        ));
        Ok(())
    }

    #[tokio::test]
    async fn test_register_natives() -> Result<()> {
        let (_vm, thread) = crate::test::java11_thread().await?;
        let result = register_natives(thread, Parameters::default())?;
        assert_eq!(result, None);
        Ok(())
    }

    #[test]
    fn test_mix_identity_hash_avalanche_and_stability() {
        use std::collections::HashSet;

        // Stability & non-negativity
        for id in 1u64..=1024 {
            let h1 = mix_identity_hash(id);
            let h2 = mix_identity_hash(id);
            assert_eq!(h1, h2);
            assert!(h1 >= 0);
        }

        // Simulate StateDefinition-style XOR-sum over 4 sequential properties x 3 sequential enum
        // values x 16 ints (1,296 combinations). Raw sequential IDs collapse to ~105 buckets;
        // mixed IDs must spread across >1,250 distinct hashes.
        let props: [i32; 5] = [100, 101, 102, 103, 104].map(mix_identity_hash);
        let sides: [i32; 3] = [200, 201, 202].map(mix_identity_hash);
        let mut distinct = HashSet::with_capacity(1296);
        for &n in &sides {
            for &e in &sides {
                for &s in &sides {
                    for &w in &sides {
                        for p in 0..16i32 {
                            let h = (props[0] ^ n)
                                .wrapping_add(props[1] ^ e)
                                .wrapping_add(props[2] ^ s)
                                .wrapping_add(props[3] ^ w)
                                .wrapping_add(props[4] ^ p);
                            distinct.insert(h);
                        }
                    }
                }
            }
        }
        assert!(
            distinct.len() > 1250,
            "expected >1250 distinct hashes, got {}",
            distinct.len()
        );
    }
}
