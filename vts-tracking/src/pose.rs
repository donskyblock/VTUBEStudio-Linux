//! Drives `mediapipe_worker/pose_tracker.py` as a subprocess, mirroring `face.rs` exactly (same
//! stdin-frame/stdout-JSON protocol, same "latest sample wins" non-blocking API) but for
//! MediaPipe's Pose Landmarker instead of Face Landmarker.
//!
//! This is deliberately a *rough* single-camera body-pose estimate, not real motion capture: a
//! single 2D webcam has no reliable depth, arm rotation around its own long axis is invisible to
//! it, and the mapping below (`to_avatar_pose`) converts MediaPipe's world-landmark positions
//! into bone rotations via `Quat::from_rotation_arc` between a fixed canonical T-pose direction
//! and the observed limb direction - mixing MediaPipe's world-landmark coordinate frame with the
//! avatar's local bone space with no axis calibration between them, exactly like
//! `main.rs::head_matrix_to_rotation`'s documented caveat for face tracking. Expect it to move in
//! roughly the right way when you move your arms, not to be anatomically precise. Only upper-body
//! bones are attempted (shoulders down to wrists, plus a rough chest lean) - legs/feet are out of
//! frame for typical desk webcam use and aren't estimated at all.

use anyhow::{anyhow, Context, Result};
use glam::{Quat, Vec3};
use serde::Deserialize;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::CameraFrame;
use vts_vrm::{AvatarPose, HumanoidBone};

const VENV_PYTHON: &str = ".venv-mediapipe/bin/python3";
const WORKER_SCRIPT: &str = "vts-tracking/mediapipe_worker/pose_tracker.py";
const MODEL_PATH: &str = "models/pose_landmarker_lite.task";
const SETUP_HINT: &str = "run `scripts/setup_mediapipe.sh` once to set it up";

/// Default per-landmark temporal smoothing alpha for the pose estimate. MediaPipe's raw output
/// jitters by a few millimetres at rest and several centimetres when the subject shifts weight;
/// an EMA at ~0.45 knocks most of that out while still tracking a deliberate step within a
/// couple of frames. Exposed as a slider in the UI (`set_smoothing`).
const SMOOTHING_ALPHA: f32 = 0.45;

// MediaPipe Pose Landmarker's 33-point index layout (subject-relative left/right, same
// convention VRM's humanoid bone names use).
const LEFT_SHOULDER: usize = 11;
const RIGHT_SHOULDER: usize = 12;
const LEFT_ELBOW: usize = 13;
const RIGHT_ELBOW: usize = 14;
const LEFT_WRIST: usize = 15;
const RIGHT_WRIST: usize = 16;
const LEFT_HIP: usize = 23;
const RIGHT_HIP: usize = 24;

/// One tracked-pose sample: all 33 world-space landmarks (meters, hip-centered), or `None` if no
/// person was detected in this frame.
#[derive(Clone, Debug, Default)]
pub struct PoseTrackingSample {
    pub landmarks: Option<Vec<[f32; 3]>>,
}

/// Per-axis temporal low-pass filter over the 33 landmark positions. MediaPipe's pose estimate
/// jitters from frame to frame (sub-centimetre at rest, several centimetres when the subject
/// shifts weight or the lighting changes); an exponential moving average knocks that out without
/// introducing the lag that a uniform window would, and without needing to know the frame rate.
///
/// Each landmark is filtered independently, so a hand that suddenly appears (e.g. the subject
/// waves) recovers along its own axis rather than dragging the whole skeleton with it.
#[derive(Clone, Debug)]
struct LandmarkSmoother {
    /// EMA alpha: new = alpha * observed + (1 - alpha) * prev. 0 = frozen, 1 = raw.
    alpha: f32,
    prev: Vec<[f32; 3]>,
    /// True once we've seen a first frame, so the first output is the raw observation rather than
    /// a zero vector (which would briefly fling every bone to a weird rotation).
    initialized: bool,
}

impl LandmarkSmoother {
    fn new(alpha: f32) -> Self {
        Self { alpha: alpha.clamp(0.0, 1.0), prev: Vec::new(), initialized: false }
    }

    /// Pass the raw observed landmarks through; returns the smoothed set.
    fn alpha(&self) -> f32 {
        self.alpha
    }

    fn update_all(&mut self, observed: &[[f32; 3]]) -> Vec<[f32; 3]> {
        if !self.initialized || observed.len() != self.prev.len() {
            // First frame, or a landmark-count change (rare - model update): reset rather than
            // index-mismatch, and seed with the raw observation.
            self.prev = observed.to_vec();
            self.initialized = true;
            return observed.to_vec();
        }
        let a = self.alpha;
        let mut out = Vec::with_capacity(observed.len());
        for (o, p) in observed.iter().zip(self.prev.iter_mut()) {
            let v = [
                a * o[0] + (1.0 - a) * p[0],
                a * o[1] + (1.0 - a) * p[1],
                a * o[2] + (1.0 - a) * p[2],
            ];
            *p = v;
            out.push(v);
        }
        out
    }
}

impl PoseTrackingSample {
    /// Converts the raw landmarks into a rough upper-body `AvatarPose` - see this module's doc
    /// comment for exactly how approximate this is. Returns an empty pose if no person was
    /// detected.
    pub fn to_avatar_pose(&self) -> AvatarPose {
        let mut pose = AvatarPose::default();
        let Some(lm) = &self.landmarks else { return pose };
        if lm.len() < 33 {
            return pose;
        }
        let p = |i: usize| Vec3::from_array(lm[i]);

        let left_shoulder = p(LEFT_SHOULDER);
        let right_shoulder = p(RIGHT_SHOULDER);
        let left_hip = p(LEFT_HIP);
        let right_hip = p(RIGHT_HIP);

        // Canonical bind-pose limb directions for a T-posed avatar: arms straight out to the
        // sides along the body's local +/-X. These are compared against observed world-space
        // limb directions with no coordinate-frame alignment between the two spaces - a
        // deliberate simplification, see module doc comment.
        const LEFT_ARM_BIND_DIR: Vec3 = Vec3::new(-1.0, 0.0, 0.0);
        const RIGHT_ARM_BIND_DIR: Vec3 = Vec3::new(1.0, 0.0, 0.0);

        if let Some(rot) = limb_rotation(left_shoulder, p(LEFT_ELBOW), LEFT_ARM_BIND_DIR) {
            pose.bones.insert(HumanoidBone::LeftUpperArm, rot);
        }
        if let Some(rot) = limb_rotation(right_shoulder, p(RIGHT_ELBOW), RIGHT_ARM_BIND_DIR) {
            pose.bones.insert(HumanoidBone::RightUpperArm, rot);
        }
        if let Some(rot) = limb_rotation(p(LEFT_ELBOW), p(LEFT_WRIST), LEFT_ARM_BIND_DIR) {
            pose.bones.insert(HumanoidBone::LeftLowerArm, rot);
        }
        if let Some(rot) = limb_rotation(p(RIGHT_ELBOW), p(RIGHT_WRIST), RIGHT_ARM_BIND_DIR) {
            pose.bones.insert(HumanoidBone::RightLowerArm, rot);
        }

        // Rough torso lean: rotation between "straight up" and the observed hip-center ->
        // shoulder-center direction.
        let hip_center = (left_hip + right_hip) * 0.5;
        let shoulder_center = (left_shoulder + right_shoulder) * 0.5;
        let spine_dir = shoulder_center - hip_center;
        if spine_dir.length_squared() > 1e-6 {
            let rot = Quat::from_rotation_arc(Vec3::Y, spine_dir.normalize());
            pose.bones.insert(HumanoidBone::Chest, rot);
        }

        pose
    }
}

fn limb_rotation(from: Vec3, to: Vec3, bind_dir: Vec3) -> Option<Quat> {
    let observed = to - from;
    if observed.length_squared() < 1e-6 {
        return None;
    }
    Some(Quat::from_rotation_arc(bind_dir, observed.normalize()))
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
        landmarks: Option<Vec<[f32; 3]>>,
    },
    Error {
        error: String,
    },
}

/// Owns the pose-tracking subprocess and its frame-writer/result-reader threads. Dropping it
/// closes stdin and waits for the child to exit. API mirrors `FaceTracker` exactly.
pub struct PoseTracker {
    child: Child,
    stdin: Option<Arc<Mutex<ChildStdin>>>,
    latest: Arc<Mutex<Option<PoseTrackingSample>>>,
    stop: Arc<AtomicBool>,
    reader_handle: Option<JoinHandle<()>>,
    /// Per-landmark temporal smoother applied in the reader thread before the sample is exposed.
    smoother: Arc<Mutex<LandmarkSmoother>>,
}

impl PoseTracker {
    pub fn start(workspace_root: impl AsRef<Path>) -> Result<Self> {
        let root = workspace_root.as_ref();
        let python = root.join(VENV_PYTHON);
        let script = root.join(WORKER_SCRIPT);
        let model = root.join(MODEL_PATH);

        if !python.exists() {
            return Err(anyhow!("pose tracking venv not found at {} - {SETUP_HINT}", python.display()));
        }
        if !model.exists() {
            return Err(anyhow!("pose tracking model not found at {} - {SETUP_HINT}", model.display()));
        }

        let mut child = Command::new(&python)
            .arg(&script)
            .arg("--model")
            .arg(&model)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("spawning pose tracker worker via {}", python.display()))?;

        let stdin = child.stdin.take().ok_or_else(|| anyhow!("pose tracker worker: failed to open stdin"))?;
        let stdout = child.stdout.take().ok_or_else(|| anyhow!("pose tracker worker: failed to open stdout"))?;

        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader.read_line(&mut line).context("pose tracker worker: reading ready handshake")?;
        match serde_json::from_str::<WorkerLine>(line.trim()) {
            Ok(WorkerLine::Ready { .. }) => {}
            Ok(WorkerLine::Error { error }) => return Err(anyhow!("pose tracker worker failed to start: {error}")),
            _ => return Err(anyhow!("pose tracker worker: unexpected first line: {line:?}")),
        }

        let latest = Arc::new(Mutex::new(None));
        let latest_writer = latest.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_reader = stop.clone();
        let smoother = Arc::new(Mutex::new(LandmarkSmoother::new(SMOOTHING_ALPHA)));
        let smoother_writer = smoother.clone();
        let reader_handle = std::thread::Builder::new()
            .name("vts-pose-tracker-reader".into())
            .spawn(move || reader_loop(reader, latest_writer, smoother_writer, stop_reader))?;

        Ok(Self {
            child,
            stdin: Some(Arc::new(Mutex::new(stdin))),
            latest,
            stop,
            reader_handle: Some(reader_handle),
            smoother,
        })
    }

    /// Adjust the pose-landmark temporal smoothing. 0 = raw (jittery), 1 = frozen. Default is
    /// [`SMOOTHING_ALPHA`]; the UI slider calls this when the user drags it.
    pub fn set_smoothing(&self, alpha: f32) {
        if let Ok(mut s) = self.smoother.lock() {
            *s = LandmarkSmoother::new(alpha);
        }
    }

    /// Read the current smoothing alpha for the UI slider.
    pub fn pose_smoothing(&self) -> f32 {
        self.smoother.lock().map(|s| s.alpha()).unwrap_or(SMOOTHING_ALPHA)
    }

    pub fn submit_frame(&self, frame: &CameraFrame) {
        let Some(stdin) = &self.stdin else { return };
        let Ok(mut stdin) = stdin.try_lock() else { return };
        // Mirrored for the same reason as the face tracker (see its submit_frame): raising your
        // real right hand should raise the avatar's screen-right arm, matching a mirror, not a
        // photo of you.
        let mut mirrored = frame.rgba.clone();
        crate::mirror_horizontal(frame.width, frame.height, &mut mirrored);
        let header = [(frame.width as u32).to_le_bytes(), (frame.height as u32).to_le_bytes()].concat();
        if stdin.write_all(&header).is_err() || stdin.write_all(&mirrored).is_err() {
            log::warn!("pose tracker worker: failed to write frame, it may have exited");
        }
    }

    pub fn try_recv(&self) -> Option<PoseTrackingSample> {
        self.latest.lock().ok().and_then(|mut slot| slot.take())
    }
}

fn reader_loop(
    mut reader: BufReader<std::process::ChildStdout>,
    latest: Arc<Mutex<Option<PoseTrackingSample>>>,
    smoother: Arc<Mutex<LandmarkSmoother>>,
    stop: Arc<AtomicBool>,
) {
    let mut line = String::new();
    while !stop.load(Ordering::SeqCst) {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<WorkerLine>(trimmed) {
                    Ok(WorkerLine::Result { ok, landmarks }) => {
                        let sample = if ok {
                            let smoothed = match landmarks {
                                Some(lm) => {
                                    let mut s = smoother.lock().unwrap();
                                    Some(s.update_all(&lm))
                                }
                                None => None,
                            };
                            PoseTrackingSample { landmarks: smoothed }
                        } else {
                            PoseTrackingSample::default()
                        };
                        if let Ok(mut slot) = latest.lock() {
                            *slot = Some(sample);
                        }
                    }
                    Ok(WorkerLine::Error { error }) => {
                        log::error!("pose tracker worker reported a fatal error: {error}");
                        break;
                    }
                    Ok(WorkerLine::Ready { .. }) => {}
                    Err(e) => log::warn!("pose tracker worker: unparsable line ({e}): {trimmed}"),
                }
            }
            Err(e) => {
                log::error!("pose tracker worker: read error: {e}");
                break;
            }
        }
    }
}

impl Drop for PoseTracker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_landmarks_yields_an_empty_pose() {
        let sample = PoseTrackingSample::default();
        assert!(sample.to_avatar_pose().bones.is_empty());
    }

    #[test]
    fn arm_straight_out_along_bind_direction_yields_no_rotation() {
        let mut landmarks = vec![[0.0f32; 3]; 33];
        landmarks[LEFT_SHOULDER] = [0.2, 1.4, 0.0];
        landmarks[LEFT_ELBOW] = [-0.2, 1.4, 0.0]; // -X from the shoulder, matching LEFT_ARM_BIND_DIR
        landmarks[RIGHT_SHOULDER] = [-0.2, 1.4, 0.0];
        landmarks[RIGHT_ELBOW] = [-0.2, 1.4, 0.0]; // degenerate, should be skipped
        landmarks[LEFT_HIP] = [0.1, 0.9, 0.0];
        landmarks[RIGHT_HIP] = [-0.1, 0.9, 0.0];
        let sample = PoseTrackingSample { landmarks: Some(landmarks) };
        let pose = sample.to_avatar_pose();

        let left_upper_arm = pose.bones.get(&HumanoidBone::LeftUpperArm).expect("should estimate a rotation");
        // Quat and its negation represent the same rotation (double cover) - compare via
        // angle_between rather than abs_diff_eq on raw components.
        assert!(left_upper_arm.angle_between(Quat::IDENTITY) < 1e-3);
        assert!(!pose.bones.contains_key(&HumanoidBone::RightUpperArm), "degenerate direction must be skipped");
    }

    #[test]
    fn arm_raised_produces_a_nonzero_rotation() {
        let mut landmarks = vec![[0.0f32; 3]; 33];
        landmarks[LEFT_SHOULDER] = [0.2, 1.4, 0.0];
        landmarks[LEFT_ELBOW] = [0.2, 1.9, 0.0]; // straight up, not out to the side
        landmarks[RIGHT_SHOULDER] = [-0.2, 1.4, 0.0];
        landmarks[RIGHT_ELBOW] = [-0.6, 1.4, 0.0];
        landmarks[LEFT_HIP] = [0.1, 0.9, 0.0];
        landmarks[RIGHT_HIP] = [-0.1, 0.9, 0.0];
        let sample = PoseTrackingSample { landmarks: Some(landmarks) };
        let pose = sample.to_avatar_pose();

        let rot = pose.bones.get(&HumanoidBone::LeftUpperArm).unwrap();
        assert!(rot.angle_between(Quat::IDENTITY) > 1.0, "raising the arm should rotate it well away from bind pose");
    }

    #[test]
    fn smoother_outputs_raw_on_first_frame_then_converges() {
        let mut s = LandmarkSmoother::new(0.5);
        let first = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let out = s.update_all(&first);
        // First frame is raw (no history to blend against).
        assert_eq!(out, first);
        // Second frame blends half toward the new observation.
        let second = [[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]];
        let out = s.update_all(&second);
        // alpha=0.5: 0.5*new + 0.5*old
        assert!((out[0][0] - 3.0).abs() < 1e-3);
        assert!((out[0][1] - 4.0).abs() < 1e-3);
    }

    #[test]
    fn higher_alpha_tracks_closer_to_raw() {
        let mut s02 = LandmarkSmoother::new(0.2);
        let mut s9 = LandmarkSmoother::new(0.9);
        let observed = [[10.0, 10.0, 10.0], [0.0, 0.0, 0.0]];
        // Seed both with the same first frame.
        s02.update_all(&observed);
        s9.update_all(&observed);
        // Now feed a big jump.
        let jump = [[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]];
        let out02 = s02.update_all(&jump);
        let out9 = s9.update_all(&jump);
        // High-alpha should be much closer to the jump value (0) than low-alpha.
        assert!(out02[0][0] - out9[0][0] > 5.0, "high-alpha should track closer to raw jump");
    }

    #[test]
    fn reset_on_different_landmark_count() {
        let mut s = LandmarkSmoother::new(0.5);
        let n33 = vec![[1.0, 1.0, 1.0]; 33];
        let n34 = vec![[1.0, 1.0, 1.0]; 34];
        s.update_all(&n33);
        let out = s.update_all(&n34);
        // After count change, first output is raw (no blending against stale length).
        assert_eq!(out.len(), 34);
        assert_eq!(out[0], [1.0, 1.0, 1.0]);
    }
}
