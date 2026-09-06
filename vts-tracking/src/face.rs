//! Drives `mediapipe_worker/face_tracker.py` as a subprocess and exposes its output the same
//! way `CaptureHandle` exposes camera frames: a non-blocking `try_recv()` returning only the
//! newest sample.
//!
//! MediaPipe has no prebuilt native library and building it from source via Bazel takes hours,
//! so this runs Google's official prebuilt Python wheel out-of-process instead of linking it in
//! via FFI - see `scripts/setup_mediapipe.sh`.

use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::CameraFrame;

const VENV_PYTHON: &str = ".venv-mediapipe/bin/python3";
const WORKER_SCRIPT: &str = "vts-tracking/mediapipe_worker/face_tracker.py";
const MODEL_PATH: &str = "models/face_landmarker.task";
const SETUP_HINT: &str = "run `scripts/setup_mediapipe.sh` once to set it up";

/// One tracked-face sample: ARKit-style blendshape scores by name, plus the head's 4x4
/// row-major transformation matrix in MediaPipe's face coordinate space (`None` if the model
/// didn't report one for this frame, which shouldn't normally happen when a face was found).
#[derive(Clone, Debug, Default)]
pub struct FaceTrackingSample {
    pub blendshapes: HashMap<String, f32>,
    pub head_matrix: Option<[[f32; 4]; 4]>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WorkerLine {
    Ready {
        #[allow(dead_code)]
        ready: bool,
    },
    Result {
        ok: bool,
        #[serde(default)]
        blendshapes: HashMap<String, f32>,
        #[serde(default)]
        head_matrix: Option<[[f32; 4]; 4]>,
    },
    Error {
        error: String,
    },
}

/// Owns the face-tracking subprocess and its frame-writer/result-reader threads. Dropping it
/// closes stdin and waits for the child to exit.
pub struct FaceTracker {
    child: Child,
    stdin: Option<Arc<Mutex<ChildStdin>>>,
    latest: Arc<Mutex<Option<FaceTrackingSample>>>,
    stop: Arc<AtomicBool>,
    reader_handle: Option<JoinHandle<()>>,
}

impl FaceTracker {
    /// Resolves the venv/model paths relative to `workspace_root` (pass the cargo workspace
    /// root - `CARGO_MANIFEST_DIR/..` from the binary crate works well) and spawns the worker.
    pub fn start(workspace_root: impl AsRef<Path>) -> Result<Self> {
        let root = workspace_root.as_ref();
        let python = root.join(VENV_PYTHON);
        let script = root.join(WORKER_SCRIPT);
        let model = root.join(MODEL_PATH);

        if !python.exists() {
            return Err(anyhow!(
                "face tracking venv not found at {} - {SETUP_HINT}",
                python.display()
            ));
        }
        if !model.exists() {
            return Err(anyhow!(
                "face tracking model not found at {} - {SETUP_HINT}",
                model.display()
            ));
        }

        let mut child = Command::new(&python)
            .arg(&script)
            .arg("--model")
            .arg(&model)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("spawning face tracker worker via {}", python.display()))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("face tracker worker: failed to open stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("face tracker worker: failed to open stdout"))?;

        // Block briefly for the {"ready": true} handshake so callers don't start streaming
        // frames into a still-loading model (its stdin pipe has no buffering guarantee).
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .context("face tracker worker: reading ready handshake")?;
        match serde_json::from_str::<WorkerLine>(line.trim()) {
            Ok(WorkerLine::Ready { .. }) => {}
            Ok(WorkerLine::Error { error }) => {
                return Err(anyhow!("face tracker worker failed to start: {error}"))
            }
            _ => return Err(anyhow!("face tracker worker: unexpected first line: {line:?}")),
        }

        let latest = Arc::new(Mutex::new(None));
        let latest_writer = latest.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_reader = stop.clone();
        let reader_handle = std::thread::Builder::new()
            .name("vts-face-tracker-reader".into())
            .spawn(move || reader_loop(reader, latest_writer, stop_reader))?;

        Ok(Self {
            child,
            stdin: Some(Arc::new(Mutex::new(stdin))),
            latest,
            stop,
            reader_handle: Some(reader_handle),
        })
    }

    /// Sends the latest camera frame to the worker for processing. Non-blocking: if the
    /// worker's stdin pipe is momentarily full (it's still processing a previous frame), this
    /// frame is silently dropped rather than backing up - tracking only ever needs the newest
    /// frame, same as `CaptureHandle`.
    pub fn submit_frame(&self, frame: &CameraFrame) {
        let Some(stdin) = &self.stdin else { return };
        let Ok(mut stdin) = stdin.try_lock() else {
            // A previous submit_frame call is still writing (shouldn't normally happen since
            // the caller drives this from a single UI-thread tick, but stay safe).
            return;
        };
        // Mirror before tracking: turning your head to your own right should turn the avatar's
        // head the way your mirror reflection would, not the way a photo of you would look.
        let mut mirrored = frame.rgba.clone();
        crate::mirror_horizontal(frame.width, frame.height, &mut mirrored);
        let header = [
            (frame.width as u32).to_le_bytes(),
            (frame.height as u32).to_le_bytes(),
        ]
        .concat();
        if stdin.write_all(&header).is_err() || stdin.write_all(&mirrored).is_err() {
            log::warn!("face tracker worker: failed to write frame, it may have exited");
        }
    }

    /// Returns the newest tracking result available without blocking, or `None` if nothing new
    /// has arrived since the last call.
    pub fn try_recv(&self) -> Option<FaceTrackingSample> {
        self.latest.lock().ok().and_then(|mut slot| slot.take())
    }
}

fn reader_loop(
    mut reader: BufReader<std::process::ChildStdout>,
    latest: Arc<Mutex<Option<FaceTrackingSample>>>,
    stop: Arc<AtomicBool>,
) {
    let mut line = String::new();
    while !stop.load(Ordering::SeqCst) {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break, // EOF: worker exited
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<WorkerLine>(trimmed) {
                    Ok(WorkerLine::Result { ok, blendshapes, head_matrix }) => {
                        let sample = if ok {
                            FaceTrackingSample { blendshapes, head_matrix }
                        } else {
                            FaceTrackingSample::default()
                        };
                        // Overwrites whatever's there: only the newest result matters, mirroring
                        // CaptureHandle's "latest wins" semantics.
                        if let Ok(mut slot) = latest.lock() {
                            *slot = Some(sample);
                        }
                    }
                    Ok(WorkerLine::Error { error }) => {
                        log::error!("face tracker worker reported a fatal error: {error}");
                        break;
                    }
                    Ok(WorkerLine::Ready { .. }) => {}
                    Err(e) => log::warn!("face tracker worker: unparsable line ({e}): {trimmed}"),
                }
            }
            Err(e) => {
                log::error!("face tracker worker: read error: {e}");
                break;
            }
        }
    }
}

impl Drop for FaceTracker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Dropping stdin closes the pipe, which makes the worker's read loop hit EOF and exit
        // cleanly; give it a moment before escalating to a hard kill.
        self.stdin = None;
        for _ in 0..20 {
            if let Ok(Some(_)) = self.child.try_wait() {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(handle) = self.reader_handle.take() {
            let _ = handle.join();
        }
    }
}

/// Best-effort discovery of the cargo workspace root from within a binary crate, so
/// `FaceTracker::start` can find `.venv-mediapipe/`, the worker script, and the model without
/// the caller having to know the layout. Walks up from `CARGO_MANIFEST_DIR` (or the current
/// directory in a non-cargo build) looking for the workspace `Cargo.toml`.
pub fn find_workspace_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is only meaningful as the *compile-time* env!() macro (this crate's own
    // directory at build time) - it is not reliably set in the running process's environment, so
    // don't look it up via std::env::var here.
    let start = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut dir = start.as_path();
    loop {
        let candidate = dir.join("Cargo.toml");
        if candidate.exists() {
            if let Ok(contents) = std::fs::read_to_string(&candidate) {
                if contents.contains("[workspace]") {
                    return dir.to_path_buf();
                }
            }
        }
        match dir.parent() {
            Some(parent) => dir = parent,
            None => return start,
        }
    }
}
