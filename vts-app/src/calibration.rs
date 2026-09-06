//! Source-agnostic head-rotation correction. Every tracking source (webcam MediaPipe, Android
//! MediaPipe, iOS ARKit) hands us a raw head `Quat` in camera space; this turns it into the
//! rotation that actually drives the Head bone, applying:
//!
//! - per-axis enable / invert / gain (sensitivity),
//! - a "recenter" offset captured on demand,
//! - a per-frame slerp for smoothing.
//!
//! [`TrackingCalibration::default`] is tuned for the MediaPipe webcam path, which needs yaw and
//! roll mirrored (see the history in `main.rs::mediapipe_head_quat` - the raw matrix decomposition
//! comes out mirrored left/right, and pitch needs no flip). [`TrackingCalibration::for_phone`] is
//! the no-inversion variant, since the companion apps mirror the camera on-device before sending.

use glam::{EulerRot, Quat};
use serde::{Deserialize, Serialize};

/// Per-axis correction for one of yaw / pitch / roll.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AxisCal {
    pub enabled: bool,
    pub invert: bool,
    /// Sensitivity multiplier on the axis angle. 1.0 = 1:1 with the real head.
    pub gain: f32,
}

impl Default for AxisCal {
    fn default() -> Self {
        Self::new(false)
    }
}

impl AxisCal {
    const fn new(invert: bool) -> Self {
        Self { enabled: true, invert, gain: 1.0 }
    }

    fn apply(self, angle: f32) -> f32 {
        if !self.enabled {
            return 0.0;
        }
        let angle = if self.invert { -angle } else { angle };
        angle * self.gain
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackingCalibration {
    pub yaw: AxisCal,
    pub pitch: AxisCal,
    pub roll: AxisCal,
    /// 0.0 = follow the raw signal instantly; approaching 1.0 = heavily damped. Applied as a
    /// per-frame slerp toward the target, so it's mildly frame-rate dependent - fine for the
    /// app's steady ~60 fps loop.
    pub smoothing: f32,

    /// Set by the UI "Recenter" button; consumed on the next [`Self::apply_head`], which snapshots
    /// the current corrected rotation as the new neutral. Runtime-only, not persisted.
    #[serde(skip)]
    pub recenter_requested: bool,
    #[serde(skip)]
    neutral: Quat,
    #[serde(skip)]
    prev: Quat,
}

impl Default for TrackingCalibration {
    fn default() -> Self {
        Self {
            yaw: AxisCal::new(true),
            pitch: AxisCal::new(false),
            roll: AxisCal::new(true),
            smoothing: 0.35,
            recenter_requested: false,
            neutral: Quat::IDENTITY,
            prev: Quat::IDENTITY,
        }
    }
}

impl TrackingCalibration {
    /// Defaults for the phone source: no axis inversion (the companion apps already mirror), same
    /// smoothing.
    pub fn for_phone() -> Self {
        Self {
            yaw: AxisCal::new(false),
            pitch: AxisCal::new(false),
            roll: AxisCal::new(false),
            ..Self::default()
        }
    }

    /// Raw camera-space head rotation -> the calibrated camera-space rotation to drive the Head
    /// bone with (the caller still converts this to the bone's local frame). Also returns the
    /// corrected yaw/pitch/roll in **degrees** for a live UI readout.
    pub fn apply_head(&mut self, raw: Quat) -> (Quat, [f32; 3]) {
        let (yaw, pitch, roll) = raw.normalize().to_euler(EulerRot::YXZ);
        let yaw = self.yaw.apply(yaw);
        let pitch = self.pitch.apply(pitch);
        let roll = self.roll.apply(roll);
        let corrected = Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll);

        if std::mem::take(&mut self.recenter_requested) {
            self.neutral = corrected;
        }
        let target = (self.neutral.inverse() * corrected).normalize();

        let t = 1.0 - self.smoothing.clamp(0.0, 0.98);
        let smoothed = self.prev.slerp(target, t).normalize();
        self.prev = smoothed;

        let degrees = [yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees()];
        (smoothed, degrees)
    }

    /// Forget the smoothing history and any recenter offset - call when switching tracking source
    /// so the next frame snaps instead of slerping across from a stale pose.
    pub fn reset_runtime(&mut self) {
        self.neutral = Quat::IDENTITY;
        self.prev = Quat::IDENTITY;
    }
}

/// VTube-Studio-style secondary body motion, applied on top of whatever else is posing the
/// avatar. `head_follow` makes the torso lean into the tracked head rotation (VTS's
/// `ParamBodyAngle`); `idle_motion` is the always-on breathing + sway that keeps the avatar from
/// looking frozen when nothing is tracked. Both are 0..1 and default to a gentle amount.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BodyDynamics {
    pub head_follow: f32,
    pub idle_motion: f32,
}

impl Default for BodyDynamics {
    fn default() -> Self {
        Self { head_follow: 0.35, idle_motion: 0.4 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_smoothing() -> TrackingCalibration {
        TrackingCalibration { smoothing: 0.0, ..TrackingCalibration::default() }
    }

    #[test]
    fn webcam_defaults_mirror_yaw_and_roll_but_not_pitch() {
        let mut cal = no_smoothing();
        let (yaw_out, _) = cal.apply_head(Quat::from_rotation_y(0.5));
        assert!(yaw_out.abs_diff_eq(Quat::from_rotation_y(-0.5), 1e-4), "yaw should mirror");

        let mut cal = no_smoothing();
        let (pitch_out, _) = cal.apply_head(Quat::from_rotation_x(0.4));
        assert!(pitch_out.abs_diff_eq(Quat::from_rotation_x(0.4), 1e-4), "pitch should pass through");

        let mut cal = no_smoothing();
        let (roll_out, _) = cal.apply_head(Quat::from_rotation_z(0.3));
        assert!(roll_out.abs_diff_eq(Quat::from_rotation_z(-0.3), 1e-4), "roll should mirror");
    }

    #[test]
    fn phone_defaults_pass_every_axis_through() {
        let mut cal = TrackingCalibration { smoothing: 0.0, ..TrackingCalibration::for_phone() };
        let raw = Quat::from_euler(EulerRot::YXZ, 0.3, -0.2, 0.1);
        let (out, _) = cal.apply_head(raw);
        assert!(out.abs_diff_eq(raw, 1e-4));
    }

    #[test]
    fn disabling_an_axis_zeroes_it() {
        let mut cal = no_smoothing();
        cal.pitch.enabled = false;
        let (out, _) = cal.apply_head(Quat::from_euler(EulerRot::YXZ, 0.0, 0.5, 0.0));
        assert!(out.abs_diff_eq(Quat::IDENTITY, 1e-4));
    }

    #[test]
    fn gain_scales_the_angle() {
        let mut cal = no_smoothing();
        cal.yaw.invert = false;
        cal.yaw.gain = 2.0;
        let (out, degrees) = cal.apply_head(Quat::from_rotation_y(0.2));
        assert!(out.abs_diff_eq(Quat::from_rotation_y(0.4), 1e-4));
        assert!((degrees[0] - 0.4f32.to_degrees()).abs() < 0.1);
    }

    #[test]
    fn recenter_makes_the_current_pose_neutral() {
        let mut cal = no_smoothing();
        let held = Quat::from_rotation_y(0.3);
        cal.recenter_requested = true;
        let (out, _) = cal.apply_head(held);
        assert!(out.abs_diff_eq(Quat::IDENTITY, 1e-4), "held pose becomes identity right after recenter");
        // A further turn in the same direction now reads as the *delta* from the neutral.
        let (out2, _) = cal.apply_head(Quat::from_rotation_y(0.4));
        // raw yaw 0.4 -> mirrored -0.4; neutral corrected was -0.3; delta ~ -0.1
        let (expected_yaw, _, _) = out2.to_euler(EulerRot::YXZ);
        assert!((expected_yaw - (-0.1)).abs() < 1e-3);
    }

    #[test]
    fn smoothing_eases_toward_the_target_across_frames() {
        let mut cal = TrackingCalibration { smoothing: 0.8, ..TrackingCalibration::for_phone() };
        let target = Quat::from_rotation_y(1.0);
        let (first, _) = cal.apply_head(target);
        let first_angle = first.to_euler(EulerRot::YXZ).0;
        assert!(first_angle > 0.0 && first_angle < 0.5, "one step covers only part of the way");
        let mut last = first_angle;
        for _ in 0..60 {
            last = cal.apply_head(target).0.to_euler(EulerRot::YXZ).0;
        }
        assert!((last - 1.0).abs() < 1e-2, "converges to the target after enough frames");
    }
}
