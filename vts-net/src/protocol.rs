//! Wire protocol for the phone tracking link. The authoritative spec (with the coordinate-space
//! conventions the companion apps must follow) lives at `docs/phone-protocol.md` in the repo root;
//! this module is the Rust implementation of it.
//!
//! Framing: every message on the wire is `[u32 LE payload_len][CBOR payload]`, where `payload` is
//! a CBOR map carrying at least `v` (the protocol version) and `type` (the message kind). This
//! matches the length-prefix framing the Python tracking sidecars already use, and CBOR keeps the
//! encode/decode cheap on a phone while staying self-describing enough to debug.

use std::collections::HashMap;
use std::io::{self, Read, Write};

use serde::{Deserialize, Serialize};

/// Bumped on any breaking change to the message shapes below. The `Hello` handshake carries the
/// sender's version so a mismatch is reported cleanly rather than left to surface as a confusing
/// deserialization failure mid-stream.
pub const PROTOCOL_VERSION: u32 = 1;

/// Hard cap on a single framed payload. A real tracking frame is a few KB; this only exists so a
/// desynced or hostile stream can't make us allocate an arbitrary buffer.
pub const MAX_FRAME_LEN: usize = 1 << 20; // 1 MiB

/// Default TCP port the desktop listens on and the companion apps dial - also the port used for
/// the `adb reverse` (Android/USB) and `iproxy` (iOS/USB) tunnels.
pub const DEFAULT_PORT: u16 = 21500;

/// The mDNS/DNS-SD service type the desktop advertises and the phones browse for on Wi-Fi.
pub const MDNS_SERVICE_TYPE: &str = "_vtstrack._tcp.local.";

/// A framed message plus the protocol version it declared. `v` rides on the outside of every
/// message rather than inside each variant so the reader can check it before trusting the body.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Envelope {
    pub v: u32,
    #[serde(flatten)]
    pub message: Message,
}

/// Every message that can cross the link, in either direction. `type` is the CBOR discriminant.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Message {
    /// phone -> desktop, once, first thing after connecting.
    Hello(Hello),
    /// phone -> desktop, one per tracked frame.
    Frame(Frame),
    /// phone -> desktop, on a clean disconnect.
    Bye,
    /// desktop -> phone, occasional; lets the phone show what it's driving.
    Status(Status),
    /// desktop -> phone, occasional; asks the phone to throttle or to stop sending a signal.
    Config(Config),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hello {
    /// Human-readable device name for the desktop UI, e.g. "Don's Pixel 7".
    pub device: String,
    pub platform: Platform,
    /// Companion-app version string, for troubleshooting and future compat shims.
    pub app_version: String,
    /// Which signals this phone intends to send. Advisory - the desktop still handles a `Frame`
    /// that carries more or fewer than advertised.
    #[serde(default)]
    pub signals: Vec<Signal>,
    /// The phone's intended send rate in Hz. 0 = unspecified.
    #[serde(default)]
    pub rate_hz: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    Android,
    Ios,
    /// Anything else - a desktop test sender, a third-party app via an adapter, etc.
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Signal {
    Face,
    Pose,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Frame {
    /// Milliseconds on the phone's own monotonic clock. There is no cross-device clock sync, so
    /// this is only meaningful as a delta (ordering, jitter), never as an absolute time.
    pub t: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face: Option<FaceData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose: Option<PoseData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceData {
    /// ARKit-style blendshape scores by name - the same 52 names MediaPipe's Face Landmarker
    /// emits, so the desktop's existing `blendshapes_to_expression_weights` consumes them as-is.
    pub blendshapes: HashMap<String, f32>,
    /// Head orientation as a unit quaternion `[x, y, z, w]`. Identity means facing the camera
    /// head-on. The companion apps apply front-camera mirroring before sending, so this already
    /// matches the desktop webcam path's "behave like a mirror" convention
    /// (`vts_tracking::mirror_horizontal`).
    pub head: [f32; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseData {
    /// MediaPipe Pose Landmarker's 33 world-space landmarks (metres, hip-centred) - the exact
    /// frame `vts_tracking::PoseTrackingSample::landmarks` expects, so `to_avatar_pose()` is
    /// reused unchanged.
    pub landmarks: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Status {
    /// Name of the avatar the desktop is currently driving with this phone's data.
    pub driving: String,
    pub fps: f32,
    pub latency_ms: f32,
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Config {
    /// Signals the desktop actually wants right now. Empty = "send what you like".
    #[serde(default)]
    pub want_signals: Vec<Signal>,
    /// Requested upper bound on send rate in Hz. 0 = no limit requested.
    #[serde(default)]
    pub max_rate_hz: f32,
}

/// Serializes `message` into a length-prefixed CBOR frame and writes it to `w`.
pub fn write_message<W: Write>(w: &mut W, message: &Message) -> io::Result<()> {
    let envelope = Envelope { v: PROTOCOL_VERSION, message: message.clone() };
    let mut payload = Vec::with_capacity(256);
    ciborium::into_writer(&envelope, &mut payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if payload.len() > MAX_FRAME_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("outgoing message is {} bytes, over the {MAX_FRAME_LEN}-byte cap", payload.len()),
        ));
    }
    w.write_all(&(payload.len() as u32).to_le_bytes())?;
    w.write_all(&payload)
}

/// Reads one length-prefixed CBOR frame from `r`. Returns `UnexpectedEof` cleanly when the peer
/// closes between frames, so callers can treat that as a normal disconnect.
pub fn read_message<R: Read>(r: &mut R) -> io::Result<Envelope> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("incoming frame claims {len} bytes, over the {MAX_FRAME_LEN}-byte cap"),
        ));
    }
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload)?;
    ciborium::from_reader(&payload[..])
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(message: Message) -> Envelope {
        let mut buf = Vec::new();
        write_message(&mut buf, &message).unwrap();
        // The 4-byte length prefix must match the rest of the buffer.
        let len = u32::from_le_bytes(buf[..4].try_into().unwrap()) as usize;
        assert_eq!(len, buf.len() - 4, "length prefix disagrees with payload size");
        read_message(&mut &buf[..]).unwrap()
    }

    #[test]
    fn hello_roundtrips() {
        let env = roundtrip(Message::Hello(Hello {
            device: "Test Phone".into(),
            platform: Platform::Android,
            app_version: "0.1.0".into(),
            signals: vec![Signal::Face, Signal::Pose],
            rate_hz: 60.0,
        }));
        assert_eq!(env.v, PROTOCOL_VERSION);
        match env.message {
            Message::Hello(h) => {
                assert_eq!(h.device, "Test Phone");
                assert_eq!(h.platform, Platform::Android);
                assert_eq!(h.signals, vec![Signal::Face, Signal::Pose]);
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn frame_with_face_and_pose_roundtrips() {
        let mut blendshapes = HashMap::new();
        blendshapes.insert("jawOpen".to_string(), 0.42);
        blendshapes.insert("eyeBlinkLeft".to_string(), 1.0);
        let env = roundtrip(Message::Frame(Frame {
            t: 123_456,
            face: Some(FaceData { blendshapes, head: [0.11, -0.22, 0.33, 0.9] }),
            pose: Some(PoseData { landmarks: vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]] }),
        }));
        match env.message {
            Message::Frame(f) => {
                assert_eq!(f.t, 123_456);
                let face = f.face.expect("face present");
                assert!((face.blendshapes["jawOpen"] - 0.42).abs() < 1e-6);
                assert_eq!(face.head, [0.11, -0.22, 0.33, 0.9], "f32s roundtrip exactly through CBOR");
                assert_eq!(f.pose.expect("pose present").landmarks.len(), 2);
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn frame_without_optional_signals_roundtrips() {
        let env = roundtrip(Message::Frame(Frame { t: 1, face: None, pose: None }));
        match env.message {
            Message::Frame(f) => {
                assert!(f.face.is_none());
                assert!(f.pose.is_none());
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn bye_roundtrips() {
        assert!(matches!(roundtrip(Message::Bye).message, Message::Bye));
    }

    #[test]
    fn oversize_length_prefix_is_rejected_without_allocating() {
        let mut framed = (MAX_FRAME_LEN as u32 + 1).to_le_bytes().to_vec();
        framed.extend_from_slice(b"not really this long");
        let err = read_message(&mut &framed[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn peer_closing_between_frames_reads_as_eof() {
        let empty: &[u8] = &[];
        let err = read_message(&mut &empty[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn truncated_payload_is_an_error_not_a_hang() {
        let mut buf = Vec::new();
        write_message(&mut buf, &Message::Bye).unwrap();
        buf.pop(); // lose the last payload byte
        let err = read_message(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }
}
