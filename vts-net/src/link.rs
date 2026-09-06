//! [`PhoneLink`] - the desktop side of the phone tracking link.
//!
//! It owns a TCP listener bound to `0.0.0.0:<port>` (so both a loopback `adb reverse` / `iproxy`
//! tunnel and a direct Wi-Fi connection land on the same socket), accepts one companion app at a
//! time, and decodes its `Frame` messages into a single-slot mailbox. Reading is
//! [`PhoneLink::try_recv`], which returns the newest frame and clears the slot - the exact
//! "latest sample wins, never block the render loop" shape `vts_tracking::FaceTracker` uses.

use std::io::BufReader;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use crate::protocol::{self, Frame, Message, Platform, PROTOCOL_VERSION};

/// The connected companion app, for the desktop UI.
#[derive(Clone, Debug)]
pub struct PeerInfo {
    pub addr: SocketAddr,
    pub device: String,
    pub platform: Platform,
    pub app_version: String,
}

/// A snapshot of the link state for the UI.
#[derive(Clone, Debug)]
pub struct PhoneStatus {
    pub listening_on: SocketAddr,
    /// `None` until a companion app has completed its `Hello`.
    pub peer: Option<PeerInfo>,
    /// Smoothed frames-per-second from the phone.
    pub frame_hz: f32,
    /// Time since the last `Frame`, or `None` if none has arrived from the current peer.
    pub since_last_frame: Option<Duration>,
}

#[derive(Default)]
struct StatusInner {
    peer: Option<PeerInfo>,
    last_frame_at: Option<Instant>,
    frame_hz: f32,
}

struct Shared {
    latest: Mutex<Option<Frame>>,
    status: Mutex<StatusInner>,
    /// A write handle to the current connection, for [`PhoneLink::send`]. `TcpStream` splits
    /// cleanly into independent read/write views via `try_clone`, so the accept thread can be
    /// blocked in `read` while the UI thread writes here.
    outgoing: Mutex<Option<TcpStream>>,
}

pub struct PhoneLink {
    listening_on: SocketAddr,
    shared: Arc<Shared>,
    stop: Arc<AtomicBool>,
    accept_handle: Option<JoinHandle<()>>,
}

impl PhoneLink {
    /// Binds the listener and starts accepting. Fails only if the port can't be bound (already in
    /// use, or privileged) - everything after that is reported through [`PhoneLink::status`].
    pub fn start(port: u16) -> Result<Self> {
        let listener = TcpListener::bind(("0.0.0.0", port))
            .with_context(|| format!("binding the phone tracking listener on 0.0.0.0:{port}"))?;
        let listening_on = listener.local_addr().context("reading the listener's local address")?;
        // Non-blocking accept + a short poll so `Drop` can stop the thread promptly without having
        // to poke the socket to wake a blocking `accept()`.
        listener.set_nonblocking(true).context("setting the listener non-blocking")?;

        let shared = Arc::new(Shared {
            latest: Mutex::new(None),
            status: Mutex::new(StatusInner::default()),
            outgoing: Mutex::new(None),
        });
        let stop = Arc::new(AtomicBool::new(false));

        let accept_handle = {
            let shared = shared.clone();
            let stop = stop.clone();
            std::thread::Builder::new()
                .name("vts-phone-link-accept".into())
                .spawn(move || accept_loop(listener, shared, stop))
                .context("spawning the phone link accept thread")?
        };

        log::info!("phone tracking link listening on {listening_on}");
        Ok(Self { listening_on, shared, stop, accept_handle: Some(accept_handle) })
    }

    /// The newest frame from the phone, or `None` if nothing new has arrived since the last call.
    pub fn try_recv(&self) -> Option<Frame> {
        self.shared.latest.lock().ok().and_then(|mut slot| slot.take())
    }

    pub fn status(&self) -> PhoneStatus {
        let status = self.shared.status.lock().unwrap();
        PhoneStatus {
            listening_on: self.listening_on,
            peer: status.peer.clone(),
            frame_hz: status.frame_hz,
            since_last_frame: status.last_frame_at.map(|t| t.elapsed()),
        }
    }

    pub fn listening_on(&self) -> SocketAddr {
        self.listening_on
    }

    /// Sends a `Status` / `Config` message back to the connected phone. Errors if no phone is
    /// connected or the write fails.
    pub fn send(&self, message: &Message) -> Result<()> {
        let mut guard = self.shared.outgoing.lock().unwrap();
        let stream = guard.as_mut().context("no phone connected")?;
        protocol::write_message(stream, message).context("writing to the phone")?;
        Ok(())
    }
}

impl Drop for PhoneLink {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Kick the current connection so its handler thread's blocking read returns now.
        if let Some(stream) = self.shared.outgoing.lock().unwrap().as_ref() {
            let _ = stream.shutdown(Shutdown::Both);
        }
        if let Some(handle) = self.accept_handle.take() {
            let _ = handle.join();
        }
    }
}

fn accept_loop(listener: TcpListener, shared: Arc<Shared>, stop: Arc<AtomicBool>) {
    // The handler for the currently-active connection. Accepting a new one shuts this down first
    // ("last connection wins" - handy when a phone drops off Wi-Fi and reconnects without a clean
    // Bye).
    let mut current: Option<ConnHandle> = None;

    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, addr)) => {
                if let Some(previous) = current.take() {
                    previous.shutdown_and_join();
                }
                if let Err(e) = stream.set_nonblocking(false) {
                    log::warn!("phone link: could not set the accepted stream blocking: {e}");
                    continue;
                }
                let _ = stream.set_nodelay(true); // tracking frames are latency-sensitive and small
                log::info!("phone link: connection from {addr}");
                current = Some(ConnHandle::spawn(stream, addr, shared.clone()));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => {
                log::error!("phone link: accept failed: {e}");
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }

    if let Some(previous) = current.take() {
        previous.shutdown_and_join();
    }
}

/// Handle to one connection's reader thread.
struct ConnHandle {
    /// A clone of the socket, kept only so the accept loop (or `Drop`) can force the reader's
    /// blocking `read` to return by shutting the socket down.
    stream: TcpStream,
    handle: Option<JoinHandle<()>>,
}

impl ConnHandle {
    fn spawn(stream: TcpStream, addr: SocketAddr, shared: Arc<Shared>) -> Self {
        let reader_stream = stream.try_clone().expect("cloning an accepted TcpStream");
        *shared.outgoing.lock().unwrap() = stream.try_clone().ok();

        let handle = std::thread::Builder::new()
            .name("vts-phone-link-conn".into())
            .spawn(move || {
                handle_connection(reader_stream, addr, &shared);
                // Clear the shared peer/outgoing state, but only if a newer connection hasn't
                // already replaced it.
                if let Ok(mut out) = shared.outgoing.lock()
                    && out.as_ref().and_then(|s| s.peer_addr().ok()) == Some(addr)
                {
                    *out = None;
                }
                let mut status = shared.status.lock().unwrap();
                if status.peer.as_ref().map(|p| p.addr) == Some(addr) {
                    *status = StatusInner::default();
                }
            })
            .expect("spawning a phone link connection thread");

        Self { stream, handle: Some(handle) }
    }

    fn shutdown_and_join(mut self) {
        let _ = self.stream.shutdown(Shutdown::Both);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn handle_connection(stream: TcpStream, addr: SocketAddr, shared: &Arc<Shared>) {
    let mut reader = BufReader::new(stream);
    loop {
        let envelope = match protocol::read_message(&mut reader) {
            Ok(envelope) => envelope,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                log::info!("phone link: {addr} disconnected");
                return;
            }
            Err(e) => {
                log::warn!("phone link: {addr} read error, dropping connection: {e}");
                return;
            }
        };

        if envelope.v != PROTOCOL_VERSION {
            log::warn!(
                "phone link: {addr} speaks protocol v{}, we speak v{PROTOCOL_VERSION} - trying to \
                 continue, but fields may not line up",
                envelope.v
            );
        }

        match envelope.message {
            Message::Hello(hello) => {
                log::info!(
                    "phone link: {addr} is \"{}\" ({:?}, app {})",
                    hello.device, hello.platform, hello.app_version
                );
                shared.status.lock().unwrap().peer = Some(PeerInfo {
                    addr,
                    device: hello.device,
                    platform: hello.platform,
                    app_version: hello.app_version,
                });
            }
            Message::Frame(frame) => {
                {
                    let mut status = shared.status.lock().unwrap();
                    let now = Instant::now();
                    if let Some(previous) = status.last_frame_at {
                        let dt = now.duration_since(previous).as_secs_f32().max(1e-4);
                        let instant_hz = 1.0 / dt;
                        status.frame_hz = if status.frame_hz == 0.0 {
                            instant_hz
                        } else {
                            status.frame_hz * 0.9 + instant_hz * 0.1
                        };
                    }
                    status.last_frame_at = Some(now);
                }
                *shared.latest.lock().unwrap() = Some(frame);
            }
            Message::Bye => {
                log::info!("phone link: {addr} said goodbye");
                return;
            }
            // Status / Config are desktop -> phone; a phone shouldn't send them, but if it does
            // they're harmless to ignore.
            Message::Status(_) | Message::Config(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{FaceData, Frame, Hello};
    use std::collections::HashMap;
    use std::io::Write;

    /// Bind on port 0 so the OS picks a free port and tests can run in parallel.
    fn start_link() -> PhoneLink {
        PhoneLink::start(0).expect("start link on an ephemeral port")
    }

    fn wait_until<T>(mut f: impl FnMut() -> Option<T>) -> T {
        for _ in 0..200 {
            if let Some(v) = f() {
                return v;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("condition never became true within 2s");
    }

    #[test]
    fn delivers_the_newest_frame_and_records_the_peer() {
        let link = start_link();
        let mut client = TcpStream::connect(link.listening_on()).unwrap();

        protocol::write_message(
            &mut client,
            &Message::Hello(Hello {
                device: "Unit Test Phone".into(),
                platform: Platform::Other,
                app_version: "test".into(),
                signals: vec![],
                rate_hz: 0.0,
            }),
        )
        .unwrap();

        let peer = wait_until(|| link.status().peer);
        assert_eq!(peer.device, "Unit Test Phone");

        for t in 0..5u64 {
            let mut blendshapes = HashMap::new();
            blendshapes.insert("jawOpen".to_string(), t as f32 / 10.0);
            protocol::write_message(
                &mut client,
                &Message::Frame(Frame {
                    t,
                    face: Some(FaceData { blendshapes, head: [0.0, 0.0, 0.0, 1.0] }),
                    pose: None,
                }),
            )
            .unwrap();
        }
        client.flush().unwrap();

        // Latest wins: whatever we read is the highest `t` we sent, and the slot then clears.
        let frame = wait_until(|| link.try_recv().filter(|f| f.t == 4));
        assert!(frame.face.is_some());
        assert!(link.try_recv().is_none());
    }

    #[test]
    fn a_new_connection_replaces_the_old_one() {
        let link = start_link();

        let mut first = TcpStream::connect(link.listening_on()).unwrap();
        protocol::write_message(
            &mut first,
            &Message::Hello(Hello {
                device: "First".into(),
                platform: Platform::Other,
                app_version: "test".into(),
                signals: vec![],
                rate_hz: 0.0,
            }),
        )
        .unwrap();
        wait_until(|| link.status().peer.filter(|p| p.device == "First"));

        let mut second = TcpStream::connect(link.listening_on()).unwrap();
        protocol::write_message(
            &mut second,
            &Message::Hello(Hello {
                device: "Second".into(),
                platform: Platform::Other,
                app_version: "test".into(),
                signals: vec![],
                rate_hz: 0.0,
            }),
        )
        .unwrap();
        wait_until(|| link.status().peer.filter(|p| p.device == "Second"));

        // The first socket should now be shut down from our side.
        let mut scratch = [0u8; 1];
        use std::io::Read;
        first.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        assert_eq!(first.read(&mut scratch).unwrap(), 0, "first connection should be closed");
    }

    #[test]
    fn send_without_a_peer_is_an_error() {
        let link = start_link();
        assert!(link.send(&Message::Config(Default::default())).is_err());
    }
}
