//! Desktop-side counterpart to `mock_phone`: starts a [`vts_net::PhoneLink`] and prints the
//! connection status and a summary of each frame it receives. Handy for bringing up a companion
//! app (or the mock) without the full desktop app in the loop.
//!
//! Usage:  cargo run -p vts-net --example print_link [PORT]

use std::time::Duration;

use vts_net::{PhoneLink, DEFAULT_PORT};

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let port = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(DEFAULT_PORT);

    let link = PhoneLink::start(port).expect("failed to bind the phone link");
    println!("listening on {}; run: cargo run -p vts-net --example mock_phone", link.listening_on());

    let mut last_peer_logged = None;
    loop {
        let status = link.status();
        if status.peer.as_ref().map(|p| p.addr) != last_peer_logged {
            match &status.peer {
                Some(p) => println!("connected: {} ({:?}, {}) from {}", p.device, p.platform, p.app_version, p.addr),
                None => println!("no phone connected"),
            }
            last_peer_logged = status.peer.as_ref().map(|p| p.addr);
        }

        if let Some(frame) = link.try_recv() {
            let face = frame.face.as_ref().map(|f| {
                let top = f
                    .blendshapes
                    .iter()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(k, v)| format!("{k}={v:.2}"))
                    .unwrap_or_default();
                format!("head=[{:.2},{:.2},{:.2},{:.2}] top-shape {top}", f.head[0], f.head[1], f.head[2], f.head[3])
            });
            println!(
                "frame t={} hz={:.0} {} {}",
                frame.t,
                status.frame_hz,
                face.unwrap_or_else(|| "(no face)".into()),
                frame.pose.map(|p| format!("pose({} lm)", p.landmarks.len())).unwrap_or_default(),
            );
        }

        std::thread::sleep(Duration::from_millis(100));
    }
}
