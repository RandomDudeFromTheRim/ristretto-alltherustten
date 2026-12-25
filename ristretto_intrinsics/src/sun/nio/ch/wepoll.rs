use portable_atomic::AtomicI64;
use ristretto_classfile::JAVA_17;
use ristretto_classfile::VersionSpecification::GreaterThanOrEqual;
use ristretto_classloader::Value;
use ristretto_macros::intrinsic_method;
use ristretto_types::Error::InternalError;
use ristretto_types::{JavaError, Parameters, Result, Thread, VM};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use windows_sys::Win32::Networking::WinSock::{
    FD_SET, FIONREAD, SO_ACCEPTCONN, SOCKADDR_STORAGE, SOCKET, SOCKET_ERROR, SOL_SOCKET, TIMEVAL,
    WSAGetLastError, getpeername, getsockopt, ioctlsocket, select,
};

const EVENT_SIZE: i32 = 16;
const EVENTS_OFFSET: i32 = 0;
const DATA_OFFSET: i32 = 8;
const CTL_ADD: i32 = 1;
const CTL_MOD: i32 = 2;
const CTL_DEL: i32 = 3;
const EPOLL_IN: i32 = 1;
const EPOLL_PRI: i32 = 2;
const EPOLL_OUT: i32 = 4;
const EPOLL_ERR: i32 = 8;
const EPOLL_ONESHOT: i32 = i32::MIN;
const POLL_RETRY_DELAY: Duration = Duration::from_millis(1);

struct PollSocket {
    descriptor: i64,
    events: i32,
    raw_socket: SOCKET,
    is_unix: bool,
    is_listener: bool,
}

#[derive(Debug, Default)]
struct Poller {
    registrations: HashMap<i64, i32>,
    wakeup_descriptor: Option<i64>,
    notified: bool,
}

#[derive(Debug, Default)]
struct Pollers {
    next: AtomicI64,
    pollers: Mutex<HashMap<i64, Poller>>,
}

impl Pollers {
    fn take_notification(&self, handle: i64) -> std::io::Result<Option<i64>> {
        let mut pollers = self
            .pollers
            .lock()
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        let poller = pollers.get_mut(&handle);
        Ok(poller.and_then(|poller| {
            if poller.notified {
                poller.notified = false;
                poller.wakeup_descriptor
            } else {
                None
            }
        }))
    }
}

fn pollers<V: VM + ?Sized>(vm: &V) -> Result<Arc<Pollers>> {
    vm.resource_manager().get_or_init(|| Pollers {
        next: AtomicI64::new(1),
        pollers: Mutex::new(HashMap::new()),
    })
}

/// Wakes only the selector(s) whose registered wakeup-pipe source became readable.
///
/// `IOUtil.write1` is called with the pipe's sink descriptor; the selector registers the source
/// end as its first descriptor. The two descriptor numbers are not adjacent in general, so we
/// identify the destination by probing each registered wakeup source. A selector whose pipe has
/// no data must not consume a phantom notification and return zero ready keys before its timeout.
#[expect(unsafe_code)]
pub(super) async fn notify<V: VM + ?Sized>(vm: &V, written_descriptor: i64) -> Result<()> {
    if written_descriptor < 0 {
        return Ok(());
    }
    let pollers = pollers(vm)?;
    let candidates: Vec<(i64, i64)> = pollers
        .pollers
        .lock()
        .map_err(|error| InternalError(error.to_string()))?
        .iter()
        .filter_map(|(&handle, poller)| {
            poller.wakeup_descriptor.map(|descriptor| (handle, descriptor))
        })
        .collect();
    let mut readable_handles = Vec::new();
    for (handle, descriptor) in candidates {
        let Ok(fd) = i32::try_from(descriptor) else {
            continue;
        };
        let Some(socket) = vm.socket_handles().get(&fd).await else {
            continue;
        };
        let raw_socket = usize::try_from(socket.socket_type.raw_socket()).unwrap_or(usize::MAX);
        let mut available = 0u32;
        // SAFETY: `socket` guard stays alive across `ioctlsocket` so `raw_socket` cannot be
        // closed or reused concurrently, and `available` is a valid stack output.
        let result = unsafe { ioctlsocket(raw_socket, FIONREAD, &raw mut available) };
        drop(socket);
        if result != SOCKET_ERROR && available != 0 {
            readable_handles.push((handle, descriptor));
        }
    }
    let mut pollers = pollers
        .pollers
        .lock()
        .map_err(|error| InternalError(error.to_string()))?;
    for (handle, descriptor) in readable_handles {
        if let Some(poller) = pollers.get_mut(&handle)
            && poller.wakeup_descriptor == Some(descriptor)
        {
            poller.notified = true;
        }
    }
    Ok(())
}

#[expect(unsafe_code)]
fn socket_is_listener(socket: SOCKET) -> std::io::Result<bool> {
    let mut value = 0i32;
    let mut length = i32::try_from(size_of::<i32>()).unwrap_or(i32::MAX);
    // SAFETY: `value` and `length` are valid stack-allocated outputs whose size matches
    // `size_of::<i32>()` for querying `SO_ACCEPTCONN`.
    let result = unsafe {
        getsockopt(
            socket,
            SOL_SOCKET,
            SO_ACCEPTCONN,
            std::ptr::from_mut(&mut value).cast(),
            &raw mut length,
        )
    };
    if result == SOCKET_ERROR {
        // SAFETY: `WSAGetLastError` reads the calling thread's last Winsock error code.
        let error = unsafe { WSAGetLastError() };
        return Err(std::io::Error::from_raw_os_error(error));
    }
    Ok(value != 0)
}

/// Winsock signals a refused nonblocking connect and incoming out-of-band data in the same set.
/// Inspect the peer without consuming `SO_ERROR`, which `finishConnect` needs to report the failure.
#[expect(unsafe_code)]
fn exceptional_events(socket: &PollSocket) -> i32 {
    let mut peer = SOCKADDR_STORAGE::default();
    let mut length = i32::try_from(size_of::<SOCKADDR_STORAGE>()).unwrap_or(i32::MAX);
    // SAFETY: the socket is passed to Winsock with a writable, correctly sized address buffer.
    let result = unsafe {
        getpeername(
            socket.raw_socket,
            std::ptr::from_mut(&mut peer).cast(),
            &raw mut length,
        )
    };
    if result == SOCKET_ERROR {
        EPOLL_ERR
    } else {
        socket.events & EPOLL_PRI
    }
}

const BLOCKING_SELECT_SLICE: Duration = Duration::from_millis(50);

#[inline]
fn fd_set_contains(set: &FD_SET, socket: SOCKET) -> bool {
    let count = usize::try_from(set.fd_count)
        .unwrap_or(0)
        .min(set.fd_array.len());
    set.fd_array[..count].contains(&socket)
}

#[expect(unsafe_code)]
#[expect(clippy::too_many_lines)]
fn poll_sockets(
    pollers: &Pollers,
    poller_handle: i64,
    sockets: &[PollSocket],
    timeout: i32,
) -> std::io::Result<Vec<(i64, i32)>> {
    let deadline = (timeout >= 0).then(|| {
        Instant::now()
            .checked_add(Duration::from_millis(timeout.cast_unsigned().into()))
            .unwrap_or_else(Instant::now)
    });
    let all_inet_single_select = !sockets.is_empty()
        && sockets.len() <= FD_SET::default().fd_array.len()
        && sockets.iter().all(|s| !s.is_unix);

    loop {
        if let Some(descriptor) = pollers.take_notification(poller_handle)? {
            return Ok(vec![(descriptor, EPOLL_IN)]);
        }

        if all_inet_single_select {
            let mut read_set = FD_SET::default();
            let mut write_set = FD_SET::default();
            let mut except_set = FD_SET::default();
            for socket in sockets {
                if socket.events & EPOLL_IN != 0 {
                    let idx = usize::try_from(read_set.fd_count).unwrap_or(usize::MAX);
                    if let Some(slot) = read_set.fd_array.get_mut(idx) {
                        *slot = socket.raw_socket;
                        read_set.fd_count += 1;
                    }
                }
                if socket.events & EPOLL_OUT != 0 {
                    let idx = usize::try_from(write_set.fd_count).unwrap_or(usize::MAX);
                    if let Some(slot) = write_set.fd_array.get_mut(idx) {
                        *slot = socket.raw_socket;
                        write_set.fd_count += 1;
                    }
                }
                if socket.events & (EPOLL_PRI | EPOLL_OUT) != 0 {
                    let idx = usize::try_from(except_set.fd_count).unwrap_or(usize::MAX);
                    if let Some(slot) = except_set.fd_array.get_mut(idx) {
                        *slot = socket.raw_socket;
                        except_set.fd_count += 1;
                    }
                }
            }
            if read_set.fd_count != 0 || write_set.fd_count != 0 || except_set.fd_count != 0 {
                let slice = if timeout == 0 {
                    Duration::ZERO
                } else {
                    deadline.map_or(BLOCKING_SELECT_SLICE, |d| {
                        d.saturating_duration_since(Instant::now())
                            .min(BLOCKING_SELECT_SLICE)
                    })
                };
                let timeout_value = TIMEVAL {
                    tv_sec: i32::try_from(slice.as_secs()).unwrap_or(i32::MAX),
                    tv_usec: i32::try_from(slice.subsec_micros()).unwrap_or(0),
                };
                let read_ptr = if read_set.fd_count != 0 {
                    std::ptr::from_mut(&mut read_set)
                } else {
                    std::ptr::null_mut()
                };
                let write_ptr = if write_set.fd_count != 0 {
                    std::ptr::from_mut(&mut write_set)
                } else {
                    std::ptr::null_mut()
                };
                let except_ptr = if except_set.fd_count != 0 {
                    std::ptr::from_mut(&mut except_set)
                } else {
                    std::ptr::null_mut()
                };
                // SAFETY: all sockets belong to the INET provider, `fd_count` is bounded by
                // `fd_array.len()`, and `timeout_value` is a valid `TIMEVAL`.
                let result = unsafe {
                    select(
                        0,
                        read_ptr,
                        write_ptr,
                        except_ptr,
                        std::ptr::from_ref(&timeout_value),
                    )
                };
                if result == SOCKET_ERROR {
                    // SAFETY: `WSAGetLastError` reads the calling thread's last Winsock error code.
                    let error = unsafe { WSAGetLastError() };
                    return Err(std::io::Error::from_raw_os_error(error));
                }
                if result > 0 {
                    let mut ready = Vec::new();
                    for socket in sockets {
                        let mut returned = 0;
                        if socket.events & EPOLL_IN != 0
                            && fd_set_contains(&read_set, socket.raw_socket)
                        {
                            returned |= EPOLL_IN;
                        }
                        if socket.events & EPOLL_OUT != 0
                            && fd_set_contains(&write_set, socket.raw_socket)
                        {
                            returned |= EPOLL_OUT;
                        }
                        if socket.events & (EPOLL_PRI | EPOLL_OUT) != 0
                            && fd_set_contains(&except_set, socket.raw_socket)
                        {
                            returned |= exceptional_events(socket);
                        }
                        if returned != 0 {
                            ready.push((socket.descriptor, returned));
                        }
                    }
                    if !ready.is_empty() {
                        return Ok(ready);
                    }
                }
                if timeout == 0 || deadline.is_some_and(|d| Instant::now() >= d) {
                    return Ok(Vec::new());
                }
                continue;
            }
        }

        let mut ready = Vec::new();
        for socket in sockets {
            if socket.is_unix && !socket.is_listener {
                let mut returned = 0;
                if socket.events & EPOLL_IN != 0 {
                    let mut available = 0u32;
                    // SAFETY: `available` is a valid stack-allocated `u32` output for `FIONREAD`.
                    let result =
                        unsafe { ioctlsocket(socket.raw_socket, FIONREAD, &raw mut available) };
                    if result == SOCKET_ERROR {
                        // SAFETY: `WSAGetLastError` reads the calling thread's last Winsock error code.
                        let error = unsafe { WSAGetLastError() };
                        return Err(std::io::Error::from_raw_os_error(error));
                    }
                    if available != 0 {
                        returned |= EPOLL_IN;
                    }
                }
                if socket.events & EPOLL_OUT != 0 {
                    returned |= EPOLL_OUT;
                }
                if returned != 0 {
                    ready.push((socket.descriptor, returned));
                }
                // Microsoft's AF_UNIX provider can block indefinitely in
                // select even with a zero timeout on connected sockets. Retry
                // the non-blocking byte-count probe until the poll deadline.
                continue;
            }

            let new_fd_set = || {
                let mut descriptors = FD_SET {
                    fd_count: 1,
                    ..FD_SET::default()
                };
                if let Some(descriptor) = descriptors.fd_array.first_mut() {
                    *descriptor = socket.raw_socket;
                }
                descriptors
            };
            let mut read_set = new_fd_set();
            let mut write_set = new_fd_set();
            let mut except_set = new_fd_set();
            let read_ptr = if socket.events & EPOLL_IN != 0 {
                std::ptr::from_mut(&mut read_set)
            } else {
                std::ptr::null_mut()
            };
            let write_ptr = if socket.events & EPOLL_OUT != 0 {
                std::ptr::from_mut(&mut write_set)
            } else {
                std::ptr::null_mut()
            };
            // The Microsoft AF_UNIX provider does not support exceptional
            // conditions. Passing only supported descriptor sets also keeps
            // each select call within a single service provider.
            let except_ptr = if !socket.is_unix && socket.events & (EPOLL_PRI | EPOLL_OUT) != 0 {
                std::ptr::from_mut(&mut except_set)
            } else {
                std::ptr::null_mut()
            };
            let timeout_value = TIMEVAL::default();
            // WinSock select requires sockets in one call to use the same
            // service provider. Polling one socket at a time supports both the
            // INET and AF_UNIX providers and preserves level-triggered
            // readiness when data arrived before the wait began.
            // SAFETY: `read_ptr`, `write_ptr`, and `except_ptr` are either null or point to
            // initialized `FD_SET` values on the stack, and `timeout_value` is a valid `TIMEVAL`.
            let result = unsafe {
                select(
                    0,
                    read_ptr,
                    write_ptr,
                    except_ptr,
                    std::ptr::from_ref(&timeout_value),
                )
            };
            if result == SOCKET_ERROR {
                // SAFETY: `WSAGetLastError` reads the calling thread's last Winsock error code.
                let error = unsafe { WSAGetLastError() };
                return Err(std::io::Error::from_raw_os_error(error));
            }
            let mut returned = 0;
            if !read_ptr.is_null() && read_set.fd_count != 0 {
                returned |= EPOLL_IN;
            }
            if !write_ptr.is_null() && write_set.fd_count != 0 {
                returned |= EPOLL_OUT;
            }
            if !except_ptr.is_null() && except_set.fd_count != 0 {
                returned |= exceptional_events(socket);
            }
            if returned != 0 {
                ready.push((socket.descriptor, returned));
            }
        }

        if !ready.is_empty() {
            return Ok(ready);
        }
        if timeout == 0 || deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Ok(Vec::new());
        }
        let delay = deadline.map_or(POLL_RETRY_DELAY, |deadline| {
            deadline
                .saturating_duration_since(Instant::now())
                .min(POLL_RETRY_DELAY)
        });
        if delay.is_zero() {
            return Ok(Vec::new());
        }
        std::thread::sleep(delay);
    }
}

#[intrinsic_method("sun/nio/ch/WEPoll.close(J)V", GreaterThanOrEqual(JAVA_17))]
pub fn close<T: Thread + 'static>(
    thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let handle = parameters.pop_long()?;
    let vm = thread.vm()?;
    pollers(&*vm)?
        .pollers
        .lock()
        .map_err(|error| InternalError(error.to_string()))?
        .remove(&handle);
    Ok(None)
}

#[intrinsic_method("sun/nio/ch/WEPoll.create()J", GreaterThanOrEqual(JAVA_17))]
pub fn create<T: Thread + 'static>(
    thread: Arc<T>,
    _parameters: Parameters,
) -> Result<Option<Value>> {
    let vm = thread.vm()?;
    let pollers = pollers(&*vm)?;
    let handle = pollers.next.fetch_add(1, Ordering::Relaxed);
    pollers
        .pollers
        .lock()
        .map_err(|error| InternalError(error.to_string()))?
        .insert(handle, Poller::default());
    Ok(Some(Value::Long(handle)))
}

#[intrinsic_method("sun/nio/ch/WEPoll.ctl(JIJI)I", GreaterThanOrEqual(JAVA_17))]
pub fn ctl<T: Thread + 'static>(
    thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let events = parameters.pop_int()?;
    let socket = parameters.pop_long()?;
    let opcode = parameters.pop_int()?;
    let handle = parameters.pop_long()?;
    let vm = thread.vm()?;
    let pollers = pollers(&*vm)?;
    let mut pollers = pollers
        .pollers
        .lock()
        .map_err(|error| InternalError(error.to_string()))?;
    let Some(poller) = pollers.get_mut(&handle) else {
        return Ok(Some(Value::Int(6)));
    };
    if opcode == CTL_ADD && poller.registrations.is_empty() && poller.wakeup_descriptor.is_none() {
        poller.wakeup_descriptor = Some(socket);
    }
    let registrations = &mut poller.registrations;
    let error = match opcode {
        CTL_ADD if registrations.contains_key(&socket) => 17,
        CTL_MOD if !registrations.contains_key(&socket) => 2,
        CTL_ADD | CTL_MOD => {
            registrations.insert(socket, events);
            0
        }
        CTL_DEL if registrations.remove(&socket).is_none() => 2,
        CTL_DEL => 0,
        _ => 22,
    };
    Ok(Some(Value::Int(error)))
}

#[intrinsic_method("sun/nio/ch/WEPoll.dataOffset()I", GreaterThanOrEqual(JAVA_17))]
pub fn data_offset<T: Thread + 'static>(
    _thread: Arc<T>,
    _parameters: Parameters,
) -> Result<Option<Value>> {
    Ok(Some(Value::Int(DATA_OFFSET)))
}

#[intrinsic_method("sun/nio/ch/WEPoll.eventSize()I", GreaterThanOrEqual(JAVA_17))]
pub fn event_size<T: Thread + 'static>(
    _thread: Arc<T>,
    _parameters: Parameters,
) -> Result<Option<Value>> {
    Ok(Some(Value::Int(EVENT_SIZE)))
}

#[intrinsic_method("sun/nio/ch/WEPoll.eventsOffset()I", GreaterThanOrEqual(JAVA_17))]
pub fn events_offset<T: Thread + 'static>(
    _thread: Arc<T>,
    _parameters: Parameters,
) -> Result<Option<Value>> {
    Ok(Some(Value::Int(EVENTS_OFFSET)))
}

#[intrinsic_method("sun/nio/ch/WEPoll.wait(JJII)I", GreaterThanOrEqual(JAVA_17))]
pub async fn wait<T: Thread + 'static>(
    thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let timeout = parameters.pop_int()?;
    let maximum = usize::try_from(parameters.pop_int()?)
        .map_err(|_| InternalError("negative WEPoll event count".to_string()))?;
    let address = parameters.pop_long()?;
    let poller_handle = parameters.pop_long()?;
    let vm = thread.vm()?;
    let pollers = pollers(&*vm)?;
    let registered = pollers
        .pollers
        .lock()
        .map_err(|error| InternalError(error.to_string()))?
        .get(&poller_handle)
        .map(|poller| poller.registrations.clone())
        .ok_or_else(|| JavaError::IoException("invalid WEPoll handle".to_string()))?;
    let mut sockets = Vec::new();
    for (&socket, &events) in &registered {
        if events == 0 {
            continue;
        }
        let key = i32::try_from(socket)
            .map_err(|_| InternalError("socket descriptor is outside i32 range".to_string()))?;
        let handle = vm
            .socket_handles()
            .get(&key)
            .await
            .ok_or_else(|| InternalError(format!("socket not found for fd {key}")))?;
        sockets.push(PollSocket {
            descriptor: socket,
            events,
            raw_socket: usize::try_from(handle.socket_type.raw_socket()).unwrap_or(usize::MAX),
            is_unix: handle.is_unix,
            is_listener: handle.is_unix
                && socket_is_listener(
                    usize::try_from(handle.socket_type.raw_socket()).unwrap_or(usize::MAX),
                )
                .map_err(|error| {
                    JavaError::IoException(format!("WEPoll socket query failed: {error}"))
                })?,
        });
    }
    let pollers_for_wait = pollers.clone();
    let polled = tokio::task::spawn_blocking(move || {
        poll_sockets(&pollers_for_wait, poller_handle, &sockets, timeout)
    })
    .await
    .map_err(|error| InternalError(format!("WEPoll wait task failed: {error}")))?
    .map_err(|error| JavaError::IoException(format!("WEPoll wait failed: {error}")))?;
    let mut ready = Vec::new();
    for (socket, returned) in polled {
        if ready.len() < maximum {
            ready.push((socket, returned));
            let events = registered.get(&socket).copied().unwrap_or_default();
            if events & EPOLL_ONESHOT != 0
                && let Some(registrations) = pollers
                    .pollers
                    .lock()
                    .map_err(|error| InternalError(error.to_string()))?
                    .get_mut(&poller_handle)
            {
                registrations.registrations.insert(socket, 0);
            }
        }
    }
    for (index, (socket, events)) in ready.iter().enumerate() {
        let base = address
            .checked_add(i64::try_from(index).unwrap_or(i64::MAX) * i64::from(EVENT_SIZE))
            .ok_or_else(|| InternalError("WEPoll result address overflow".to_string()))?;
        let mut bytes = [0u8; EVENT_SIZE as usize];
        bytes[0..4].copy_from_slice(&events.to_ne_bytes());
        bytes[8..16].copy_from_slice(&socket.to_ne_bytes());
        if !vm.native_memory().try_write_bytes(base, &bytes) {
            return Err(InternalError("invalid WEPoll result address".to_string()));
        }
    }
    Ok(Some(Value::Int(i32::try_from(ready.len())?)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ristretto_types::handles::{SocketHandle, SocketType};

    #[tokio::test]
    async fn targeted_wakeup_does_not_notify_an_idle_selector() -> Result<()> {
        let (vm, _thread) = crate::test::thread().await?;
        let listener_a = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let address_a = listener_a.local_addr()?;
        let connect_a = tokio::spawn(tokio::net::TcpStream::connect(address_a));
        let (source_a, _) = listener_a.accept().await?;
        let mut sink_a = connect_a.await.map_err(std::io::Error::other)??;
        let listener_b = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let address_b = listener_b.local_addr()?;
        let connect_b = tokio::spawn(tokio::net::TcpStream::connect(address_b));
        let (source_b, _) = listener_b.accept().await?;
        let _sink_b = connect_b.await.map_err(std::io::Error::other)??;
        let source_fd_a = 8_101;
        let source_fd_b = 8_103;
        vm.socket_handles()
            .insert(
                source_fd_a,
                SocketHandle::new(SocketType::TcpStream(Arc::new(source_a))),
            )
            .await?;
        vm.socket_handles()
            .insert(
                source_fd_b,
                SocketHandle::new(SocketType::TcpStream(Arc::new(source_b))),
            )
            .await?;
        let vm_pollers = pollers(vm.as_ref())?;
        {
            let mut registered = vm_pollers
                .pollers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            registered.insert(
                101,
                Poller {
                    registrations: HashMap::from([(i64::from(source_fd_a), EPOLL_IN)]),
                    wakeup_descriptor: Some(i64::from(source_fd_a)),
                    notified: false,
                },
            );
            registered.insert(
                102,
                Poller {
                    registrations: HashMap::from([(i64::from(source_fd_b), EPOLL_IN)]),
                    wakeup_descriptor: Some(i64::from(source_fd_b)),
                    notified: false,
                },
            );
        }
        // This is the wakeup write for selector A's sink end. Selector B's pipe is idle and must
        // not receive the global notification that the old notify_all implementation broadcast.
        tokio::io::AsyncWriteExt::write_all(&mut sink_a, &[1]).await?;
        notify(vm.as_ref(), i64::from(8_102)).await?;
        assert_eq!(
            vm_pollers.take_notification(101)?,
            Some(i64::from(source_fd_a))
        );
        assert_eq!(vm_pollers.take_notification(102)?, None);
        Ok(())
    }
}
