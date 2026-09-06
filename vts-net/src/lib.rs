//! The phone-tracking link: a small TCP + CBOR protocol that lets an Android or iOS companion app
//! stream on-device face/body tracking to the desktop app in place of the webcam + MediaPipe
//! sidecars.
//!
//! - [`protocol`] - the wire format (framing, message types). Spec: `docs/phone-protocol.md`.
//! - [`PhoneLink`] - the desktop-side listener; exposes the newest [`protocol::Frame`]
//!   non-blockingly, the same "latest sample wins" shape as `vts_tracking::FaceTracker`.
//! - [`adb`] - helpers for the Android/USB transport (`adb reverse` tunnel + device listing).

pub mod adb;
mod link;
mod net;
pub mod protocol;

pub use link::{PeerInfo, PhoneLink, PhoneStatus};
pub use net::local_ipv4_addresses;
pub use protocol::{
    Config, FaceData, Frame, Hello, Message, Platform, PoseData, Signal, Status, DEFAULT_PORT,
    MDNS_SERVICE_TYPE, PROTOCOL_VERSION,
};
