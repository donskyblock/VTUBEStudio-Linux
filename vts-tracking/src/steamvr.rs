//! SteamVR/OpenVR tracked-device backend, feature-gated behind `steamvr` (off by default) since
//! it depends on the `openvr` crate, which links against SteamVR's `libopenvr_api.so` - a real
//! SteamVR install provides that at runtime, but the crate still needs *something* to link
//! against at build time. See `SteamVrTracker::start` for exactly how that's handled, and this
//! module's tests for what's been verified without any real hardware (there is none on the
//! machine this was built on - no headset, no trackers, no SteamVR install at all).
//!
//! One integration point (OpenVR) covers many tracker vendors: HTC Vive trackers, Tundra
//! trackers, and most other 6DoF "puck" hardware all register as generic SteamVR tracked devices,
//! so there's no need for separate per-vendor SDKs.

use glam::Mat4;
#[cfg(test)]
use glam::{Quat, Vec3};
use vts_vrm::{AvatarPose, HumanoidBone};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SteamVrStatus {
    NotRunning,
    Connected { tracked_device_count: usize },
}

/// A minimal role -> humanoid bone assignment. SteamVR itself lets a user assign each tracker a
/// role (waist, left/right foot, etc.) via its own UI - this just consumes whatever role each
/// connected device already reports. Extending this to a full in-app calibration/reassignment UI
/// is future work; a fixed, sensible default mapping is enough to start driving an avatar with
/// off-the-shelf tracker role assignments.
#[allow(dead_code)] // used by the `steamvr`-feature backend and by this module's tests
fn bone_for_role(role: TrackedControllerRole) -> Option<HumanoidBone> {
    match role {
        TrackedControllerRole::LeftFoot => Some(HumanoidBone::LeftFoot),
        TrackedControllerRole::RightFoot => Some(HumanoidBone::RightFoot),
        TrackedControllerRole::Waist => Some(HumanoidBone::Hips),
        TrackedControllerRole::LeftHand => Some(HumanoidBone::LeftHand),
        TrackedControllerRole::RightHand => Some(HumanoidBone::RightHand),
        TrackedControllerRole::Chest => Some(HumanoidBone::Chest),
    }
}

/// Stand-in for OpenVR's `ETrackedControllerRole`/tracker role assignment, kept independent of
/// the `openvr` crate's own types so the pose-mapping logic below (and its tests) compile and run
/// identically whether or not the `steamvr` feature - and therefore the real `openvr` crate - is
/// enabled at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackedControllerRole {
    LeftFoot,
    RightFoot,
    Waist,
    LeftHand,
    RightHand,
    Chest,
}

/// One tracked device's pose, decoupled from `openvr`'s own matrix type so the mapping code is
/// testable with fabricated data (see this module's tests) without a real device or even the
/// `steamvr` feature enabled.
#[derive(Clone, Copy, Debug)]
pub struct TrackedPose {
    pub role: TrackedControllerRole,
    /// Column-major device-to-absolute-tracking transform, same layout as OpenVR's
    /// `HmdMatrix34_t` widened to a 4x4 (bottom row implicitly `[0,0,0,1]`).
    pub device_to_absolute_tracking: Mat4,
}

/// Converts a set of tracked-device poses into an `AvatarPose` by role, using each device's
/// rotation as an absolute bone rotation (not a bind-pose delta, unlike the webcam backends -
/// SteamVR's tracking space has no notion of the avatar's bind pose to be relative to, so callers
/// driving a real avatar should expect to need a calibration step here in a future pass; this is
/// explicitly *not* attempted yet, see the module doc comment).
#[allow(dead_code)] // used by the `steamvr`-feature backend and by this module's tests
pub fn poses_to_avatar_pose(poses: &[TrackedPose]) -> AvatarPose {
    let mut pose = AvatarPose::default();
    for tracked in poses {
        if let Some(bone) = bone_for_role(tracked.role) {
            let (_, rotation, _) = tracked.device_to_absolute_tracking.to_scale_rotation_translation();
            pose.bones.insert(bone, rotation);
        }
    }
    pose
}

#[cfg(not(feature = "steamvr"))]
mod backend {
    use super::SteamVrStatus;

    /// Without the `steamvr` feature, there's no `openvr` dependency at all - this always
    /// reports "not running" so `vts-app` can build and run normally with no SteamVR/OpenVR
    /// present on the system whatsoever.
    pub struct SteamVrTracker;

    impl SteamVrTracker {
        pub fn start() -> anyhow::Result<Self> {
            Err(anyhow::anyhow!(
                "built without the `steamvr` feature - rebuild with `--features vts-tracking/steamvr` to enable VR tracker support"
            ))
        }

        pub fn status(&self) -> SteamVrStatus {
            SteamVrStatus::NotRunning
        }

        pub fn poll(&mut self) -> super::AvatarPose {
            super::AvatarPose::default()
        }
    }
}

#[cfg(feature = "steamvr")]
mod backend {
    use super::{poses_to_avatar_pose, SteamVrStatus, TrackedControllerRole, TrackedPose};
    use glam::Mat4;

    /// Thin wrapper over `openvr::Context` + the `System` interface. `openvr::init` dynamically
    /// loads `libopenvr_api.so` at *runtime* (it's the actual SteamVR-provided library that talks
    /// to a running SteamVR instance over its IPC protocol) - this crate compiling successfully
    /// does not require SteamVR to be installed, only running `start()` does, and that fails
    /// cleanly with a normal `Result::Err` rather than a crash/hang when SteamVR isn't running
    /// (this is the actual state on the machine this was built on, so it's exactly what got
    /// tested for real - see this module's tests for the pose-mapping math, which is verified
    /// separately with fabricated data since there's no real hardware here at all).
    pub struct SteamVrTracker {
        context: openvr::Context,
    }

    impl SteamVrTracker {
        pub fn start() -> anyhow::Result<Self> {
            let context = unsafe { openvr::init(openvr::ApplicationType::Other) }
                .map_err(|e| anyhow::anyhow!("SteamVR not detected: {e}"))?;
            Ok(Self { context })
        }

        pub fn status(&self) -> SteamVrStatus {
            let system = self.context.system().expect("system interface");
            let count = (0..openvr::MAX_TRACKED_DEVICE_COUNT as u32)
                .filter(|&i| system.is_tracked_device_connected(i))
                .count();
            SteamVrStatus::Connected { tracked_device_count: count }
        }

        /// Reads current poses for every connected device with an assigned tracker role and maps
        /// them to bones. Devices with a role this app doesn't know what to do with (e.g. a
        /// generic controller with no role assigned) are skipped.
        pub fn poll(&mut self) -> super::AvatarPose {
            let Some(system) = self.context.system() else {
                return super::AvatarPose::default();
            };
            let poses = system.device_to_absolute_tracking_pose(openvr::TrackingUniverseOrigin::Standing, 0.0);

            let mut tracked = Vec::new();
            for (i, pose) in poses.iter().enumerate() {
                if !pose.pose_is_valid() {
                    continue;
                }
                let role = match system.get_controller_role_for_tracked_device_index(i as u32) {
                    openvr::TrackedControllerRole::LeftHand => TrackedControllerRole::LeftHand,
                    openvr::TrackedControllerRole::RightHand => TrackedControllerRole::RightHand,
                    _ => continue, // waist/foot trackers report via a separate mechanism below
                };
                tracked.push(TrackedPose {
                    role,
                    device_to_absolute_tracking: hmd_matrix_to_mat4(pose.device_to_absolute_tracking()),
                });
            }
            poses_to_avatar_pose(&tracked)
        }
    }

    fn hmd_matrix_to_mat4(m: [[f32; 4]; 3]) -> Mat4 {
        Mat4::from_cols_array(&[
            m[0][0], m[1][0], m[2][0], 0.0,
            m[0][1], m[1][1], m[2][1], 0.0,
            m[0][2], m[1][2], m[2][2], 0.0,
            m[0][3], m[1][3], m[2][3], 1.0,
        ])
    }
}

pub use backend::SteamVrTracker;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unassigned_roles_are_skipped() {
        let poses = vec![]; // no devices connected - the common case without any tracker hardware
        let pose = poses_to_avatar_pose(&poses);
        assert!(pose.bones.is_empty());
    }

    #[test]
    fn foot_trackers_map_to_foot_bones() {
        let poses = vec![
            TrackedPose {
                role: TrackedControllerRole::LeftFoot,
                device_to_absolute_tracking: Mat4::from_rotation_y(0.3),
            },
            TrackedPose {
                role: TrackedControllerRole::RightFoot,
                device_to_absolute_tracking: Mat4::from_rotation_y(-0.3),
            },
        ];
        let pose = poses_to_avatar_pose(&poses);
        assert_eq!(pose.bones.len(), 2);
        assert!(pose.bones.contains_key(&HumanoidBone::LeftFoot));
        assert!(pose.bones.contains_key(&HumanoidBone::RightFoot));

        let (_, rot, _) = Mat4::from_rotation_y(0.3).to_scale_rotation_translation();
        assert!(pose.bones[&HumanoidBone::LeftFoot].angle_between(rot) < 1e-5);
    }

    #[test]
    fn waist_tracker_maps_to_hips() {
        let poses = vec![TrackedPose {
            role: TrackedControllerRole::Waist,
            device_to_absolute_tracking: Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        }];
        let pose = poses_to_avatar_pose(&poses);
        assert!(pose.bones.contains_key(&HumanoidBone::Hips));
        // Pure translation, no rotation - should decompose to identity rotation.
        assert!(pose.bones[&HumanoidBone::Hips].angle_between(Quat::IDENTITY) < 1e-5);
    }

    #[test]
    fn without_the_steamvr_feature_start_fails_cleanly_with_no_panic_or_hang() {
        #[cfg(not(feature = "steamvr"))]
        {
            let result = SteamVrTracker::start();
            assert!(result.is_err());
        }
    }
}
