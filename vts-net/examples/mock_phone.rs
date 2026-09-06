//! A stand-in for the real Android/iOS companion apps: connects to the desktop's phone tracking
//! listener and streams synthetic tracking frames, so the whole desktop side can be built and
//! demoed with no phone and no mobile build.
//!
//! Usage:
//!   cargo run -p vts-net --example mock_phone [ADDR] [--pose]
//!
//! ADDR defaults to 127.0.0.1:21500 (the same address a phone reaches over `adb reverse` /
//! `iproxy`). Pass `--pose` to also send fake body-pose landmarks. The sender retries until the
//! desktop is up, and reconnects if it goes away.

use std::collections::HashMap;
use std::net::TcpStream;
use std::thread;
use std::time::{Duration, Instant};

use glam::{EulerRot, Quat};
use vts_net::protocol::{self, FaceData, Frame, Hello, Message, PoseData};
use vts_net::{Platform, Signal};

const SEND_HZ: f32 = 60.0;

fn main() {
    let mut args = std::env::args().skip(1);
    let mut addr = "127.0.0.1:21500".to_string();
    let mut send_pose = false;
    for arg in args.by_ref() {
        match arg.as_str() {
            "--pose" => send_pose = true,
            "-h" | "--help" => {
                eprintln!("usage: mock_phone [ADDR] [--pose]");
                return;
            }
            other => addr = other.to_string(),
        }
    }

    println!("mock_phone -> {addr} (pose: {send_pose}); Ctrl-C to stop");
    loop {
        match TcpStream::connect(&addr) {
            Ok(stream) => {
                if let Err(e) = run_session(stream, send_pose) {
                    println!("session ended: {e}");
                }
            }
            Err(e) => {
                println!("can't reach {addr} ({e}); retrying in 1s");
            }
        }
        thread::sleep(Duration::from_secs(1));
    }
}

fn run_session(mut stream: TcpStream, send_pose: bool) -> std::io::Result<()> {
    stream.set_nodelay(true).ok();

    let mut signals = vec![Signal::Face];
    if send_pose {
        signals.push(Signal::Pose);
    }
    protocol::write_message(
        &mut stream,
        &Message::Hello(Hello {
            device: "Mock Phone".into(),
            platform: Platform::Other,
            app_version: env!("CARGO_PKG_VERSION").into(),
            signals,
            rate_hz: SEND_HZ,
        }),
    )?;

    // Print any Status the desktop sends back, on a second handle so the send loop stays on time.
    let status_stream = stream.try_clone()?;
    thread::spawn(move || {
        let mut reader = std::io::BufReader::new(status_stream);
        while let Ok(env) = protocol::read_message(&mut reader) {
            if let Message::Status(s) = env.message {
                println!(
                    "desktop: driving \"{}\" @ {:.0} fps, {:.0}ms latency {}",
                    s.driving, s.fps, s.latency_ms, s.note
                );
            }
        }
    });

    let start = Instant::now();
    let period = Duration::from_secs_f32(1.0 / SEND_HZ);
    let mut next = Instant::now();
    loop {
        let t = start.elapsed().as_secs_f32();

        // A slow look-around: yaw sweeps +/-35 deg, pitch nods +/-18 deg, a little roll.
        let head = Quat::from_euler(
            EulerRot::YXZ,
            (t * 0.6).sin() * 35f32.to_radians(),
            (t * 0.9).sin() * 18f32.to_radians(),
            (t * 0.4).sin() * 8f32.to_radians(),
        );

        let mut blendshapes = HashMap::new();
        // Mouth opens and closes; eyes blink in a periodic snap.
        blendshapes.insert("jawOpen".to_string(), ((t * 2.0).sin() * 0.5 + 0.5).powi(2));
        let blink = if (t % 3.0) < 0.12 { 1.0 } else { 0.0 };
        blendshapes.insert("eyeBlinkLeft".to_string(), blink);
        blendshapes.insert("eyeBlinkRight".to_string(), blink);
        blendshapes.insert("mouthSmileLeft".to_string(), (t * 0.5).cos() * 0.3 + 0.3);
        blendshapes.insert("mouthSmileRight".to_string(), (t * 0.5).cos() * 0.3 + 0.3);

        let pose = send_pose.then(|| PoseData { landmarks: fake_pose_landmarks(t) });

        let frame = Frame {
            t: start.elapsed().as_millis() as u64,
            face: Some(FaceData {
                blendshapes,
                head: [head.x, head.y, head.z, head.w],
            }),
            pose,
        };
        protocol::write_message(&mut stream, &Message::Frame(frame))?;

        next += period;
        let now = Instant::now();
        if next > now {
            thread::sleep(next - now);
        } else {
            next = now; // fell behind, don't spiral
        }
    }
}

/// A crude 33-point MediaPipe-style skeleton (metres, hip-centred) with the arms waving, just so
/// the desktop's pose path has something plausible to chew on.
fn fake_pose_landmarks(t: f32) -> Vec<[f32; 3]> {
    let mut lm = vec![[0.0f32; 3]; 33];
    let wave = (t * 1.5).sin() * 0.3;
    lm[11] = [-0.18, 0.0, 0.0]; // left shoulder
    lm[12] = [0.18, 0.0, 0.0]; // right shoulder
    lm[13] = [-0.38, -0.15 + wave, 0.0]; // left elbow
    lm[14] = [0.38, -0.15 - wave, 0.0]; // right elbow
    lm[15] = [-0.55, -0.30 + wave * 1.5, 0.0]; // left wrist
    lm[16] = [0.55, -0.30 - wave * 1.5, 0.0]; // right wrist
    lm[23] = [-0.12, -0.55, 0.0]; // left hip
    lm[24] = [0.12, -0.55, 0.0]; // right hip
    lm
}
