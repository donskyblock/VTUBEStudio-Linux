//! Turns tracking data into avatar motion, once per frame.

use std::collections::HashMap;

use glam::{Mat4, Quat};
use vts_render::Scene3dRenderer;

use crate::calibration::BodyDynamics;
use crate::library::{capture_thumbnail, load_thumbnail_texture, DEFAULT_AVATAR_PATH};
use crate::state::{AppState, AvatarAction, BackgroundMode, TrackingSource, VCAM_HEIGHT, VCAM_WIDTH};
use crate::theme;

/// Uploads `rgba` into `slot`, creating the texture the first time.
fn upload(
    ctx: &egui::Context,
    slot: &mut Option<egui::TextureHandle>,
    name: &str,
    width: usize,
    height: usize,
    rgba: &[u8],
) {
    let image = vts_render::rgba_to_color_image(width, height, rgba, ctx.input(|i| i.max_texture_side));
    match slot {
        Some(handle) => handle.set(image, egui::TextureOptions::LINEAR),
        None => *slot = Some(ctx.load_texture(name, image, egui::TextureOptions::LINEAR)),
    }
}

/// Pulls the newest frame from everything that produces them (video background, webcam, trackers,
/// phone) and refreshes the textures the UI draws.
pub fn pull_inputs(state: &mut AppState, ctx: &egui::Context) {
    // The procedural backdrop only changes when its style does.
    if state.background_mode == BackgroundMode::Backdrop
        && state.backdrop_cache_key != Some(state.backdrop_style)
    {
        let (w, h) = (VCAM_WIDTH as usize, VCAM_HEIGHT as usize);
        let rgba = vts_render::render_backdrop(state.backdrop_style, w, h);
        upload(ctx, &mut state.backdrop_texture, "backdrop", w, h, &rgba);
        state.backdrop_cache_key = Some(state.backdrop_style);
        state.last_background_frame = Some((w, h, rgba));
    }

    if let Some(player) = &state.background
        && let Some(frame) = player.try_recv()
    {
        upload(ctx, &mut state.background_texture, "background", frame.width, frame.height, &frame.rgba);
        state.last_background_frame = Some((frame.width, frame.height, frame.rgba));
    }

    if let Some(capture) = &state.capture
        && let Some(frame) = capture.try_recv()
    {
        // One capture feeds both the preview and the trackers; the device is never opened twice.
        if let Some(tracker) = &state.face_tracker {
            tracker.submit_frame(&frame);
        }
        if let Some(tracker) = &state.pose_tracker {
            tracker.submit_frame(&frame);
        }
        if state.show_camera_preview {
            upload(ctx, &mut state.camera_texture, "camera", frame.width, frame.height, &frame.rgba);
        }
    }

    if let Some(sample) = state.face_tracker.as_ref().and_then(|t| t.try_recv()) {
        state.last_face_sample = Some(sample);
    }
    if let Some(sample) = state.pose_tracker.as_ref().and_then(|t| t.try_recv()) {
        state.last_pose_sample = Some(sample);
    }
    if let Some(frame) = state.phone_link.as_ref().and_then(|l| l.try_recv()) {
        state.last_phone_frame = Some(frame);
    }
    // A phone that hung up leaves its last frame behind; don't freeze the avatar in it.
    if state.phone_link.as_ref().is_some_and(|l| l.status().peer.is_none()) {
        state.last_phone_frame = None;
    }

    for path in std::iter::once(DEFAULT_AVATAR_PATH.into()).chain(state.avatar_library.clone()) {
        state
            .avatar_thumbnails
            .entry(path)
            .or_insert_with_key(|path| load_thumbnail_texture(ctx, path));
    }
}

/// Resolves this frame's tracking into a pose and expression weights and hands them to the scene.
/// `elapsed` is seconds since the app started, for the idle motion.
pub fn drive_avatar(state: &mut AppState, scene: &mut Scene3dRenderer, elapsed: f32) {
    // Whichever source is selected ends up in one common shape: a raw camera-space head rotation,
    // ARKit-style blendshape scores, and MediaPipe 33-point body landmarks - each optional.
    let mut raw_head: Option<Quat> = None;
    let mut blendshapes: Option<HashMap<String, f32>> = None;
    let mut pose_landmarks: Option<Vec<[f32; 3]>> = None;
    match state.tracking_source {
        TrackingSource::Webcam => {
            if (state.face_tracker.is_some() || state.demo.tracking)
                && let Some(sample) = &state.last_face_sample
            {
                raw_head = sample.head_matrix.map(mediapipe_head_quat);
                if !sample.blendshapes.is_empty() {
                    blendshapes = Some(sample.blendshapes.clone());
                }
            }
            if state.pose_tracker.is_some()
                && let Some(sample) = &state.last_pose_sample
            {
                pose_landmarks = sample.landmarks.clone();
            }
        }
        TrackingSource::Phone => {
            if let Some(frame) = &state.last_phone_frame {
                if let Some(face) = &frame.face {
                    raw_head = Some(Quat::from_array(face.head).normalize());
                    if !face.blendshapes.is_empty() {
                        blendshapes = Some(face.blendshapes.clone());
                    }
                }
                if let Some(body) = &frame.pose {
                    pose_landmarks = Some(body.landmarks.clone());
                }
            }
        }
    }

    // Idle preset first (fills in every bone with no live tracking data), then rough body pose
    // (see vts_tracking::pose for how approximate that is), then the tracked head on top. Each
    // stage only overwrites the bones it has data for, so face-only tracking leaves the arms at
    // the idle preset rather than snapping to the raw T-pose.
    let mut pose = match scene.skeleton() {
        Some(skeleton) => {
            let presets = vts_vrm::presets::ALL;
            presets.get(state.pose_preset).unwrap_or(&presets[0]).1(skeleton)
        }
        None => vts_vrm::AvatarPose::default(),
    };
    let body_tracked = pose_landmarks.is_some();
    if let Some(landmarks) = pose_landmarks {
        let estimated =
            vts_tracking::PoseTrackingSample { landmarks: Some(landmarks) }.to_avatar_pose();
        // Skip a frame where no person was detected (empty estimate) rather than blanking the
        // idle preset's arms.
        if !estimated.bones.is_empty() {
            pose = estimated;
        }
    }

    state.last_head_angles = None;
    let head_world = raw_head.map(|raw| {
        let (rotation, degrees) = state.calibration.apply_head(raw);
        state.last_head_angles = Some(degrees);
        rotation
    });
    apply_body_dynamics(
        &mut pose,
        head_world,
        &state.body_dynamics,
        body_tracked,
        scene.skeleton(),
        scene.facing_fix_rotation(),
        elapsed,
    );

    let mut weights = HashMap::new();
    if let Some(shapes) = &blendshapes {
        blendshapes_to_expression_weights(
            shapes,
            &mut weights,
            &mut pose,
            scene.skeleton(),
            scene.facing_fix_rotation(),
        );
        // A model with separate eyelids winks with those. Adding the combined blink on top would
        // shut both eyes on every wink and overshoot on every blink.
        if scene.has_expression("blinkLeft") && scene.has_expression("blinkRight") {
            weights.remove("blink");
        }
    }
    state.signals = blendshapes;
    scene.set_expression_weights(weights);
    scene.set_pose(pose);
    scene.set_framing(state.framing);
    state.view_span = scene.view_span();
}

/// Carries out what the UI asked for but couldn't do itself, because it needs the renderer.
pub fn apply_pending(state: &mut AppState, scene: &mut Scene3dRenderer, ctx: &egui::Context) {
    match state.pending_avatar_action.take() {
        Some(AvatarAction::LoadFile(path)) => {
            let loaded = vts_vrm::load(&path).and_then(|model| {
                scene.load_model(&model)?;
                Ok(model.name)
            });
            match loaded {
                Ok(name) => {
                    state.avatar_name = name;
                    state.avatar_status = format!("loaded {}", path.display());
                    // The scene now holds this model, so it can have its picture taken.
                    capture_thumbnail(scene, &path);
                    state.avatar_thumbnails.remove(&path);
                    state.avatar_path = Some(path);
                }
                Err(e) => {
                    state.avatar_status = format!("failed to load {}: {e:#}", path.display());
                    log::error!("avatar load failed: {e:#}");
                    state.toast(theme::Level::Err, "Couldn't load that model. Is it a VRM or glTF file?");
                }
            }
        }
        Some(AvatarAction::ResetPlaceholder) => {
            let model = vts_vrm::placeholder();
            state.avatar_name = model.name.clone();
            state.avatar_status = "placeholder".to_string();
            state.avatar_path = None;
            if let Err(e) = scene.load_model(&model) {
                log::error!("failed to load placeholder avatar: {e:#}");
            }
        }
        None => {}
    }

    if let Some(path) = state.pending_image_backdrop.take() {
        match vts_media::load_image_backdrop(&path) {
            Ok(frame) => {
                upload(ctx, &mut state.image_backdrop_texture, "image-backdrop", frame.width, frame.height, &frame.rgba);
                state.image_backdrop_path = Some(path);
                state.last_background_frame = Some((frame.width, frame.height, frame.rgba));
            }
            Err(e) => {
                log::error!("failed to open image backdrop {path:?}: {e:#}");
                state.toast(theme::Level::Err, "Couldn't open that image.");
            }
        }
    }

    if let Some(path) = state.pending_background_video.take() {
        match vts_media::BackgroundPlayer::new(&path) {
            Ok(player) => {
                state.background = Some(player);
                state.background_path = Some(path);
            }
            Err(e) => {
                log::error!("failed to open background video {path:?}: {e:#}");
                state.toast(theme::Level::Err, "Couldn't open that video.");
            }
        }
    }
}

/// The finished 1280x720 picture for the virtual camera: background, then avatar, no UI.
pub fn compose_output(state: &AppState, avatar: &vts_render::RenderedAvatar) -> Vec<u8> {
    use vts_vcam::compositor::{composite_frame, RgbaImage};
    let (out_w, out_h) = (VCAM_WIDTH as usize, VCAM_HEIGHT as usize);
    let avatar = RgbaImage { width: avatar.width, height: avatar.height, rgba: &avatar.rgba };
    match &state.last_background_frame {
        Some((width, height, rgba)) => {
            composite_frame(&RgbaImage { width: *width, height: *height, rgba }, &avatar, out_w, out_h)
        }
        None => {
            let black = [0u8, 0, 0, 255];
            composite_frame(&RgbaImage { width: 1, height: 1, rgba: &black }, &avatar, out_w, out_h)
        }
    }
}

/// Maps MediaPipe's 52 ARKit-style face blendshapes to VRM expression weights (mouth shapes,
/// blink) and eye-bone rotation deltas (gaze), both fed straight into whichever the loaded model
/// actually defines - `Scene3dRenderer`/`Skeleton` already ignore expression names and bones a
/// model doesn't have, so sending a name/bone the model lacks is simply a no-op, not an error.
///
/// This is a rough approximation, same spirit as the existing webcam-body-pose caveat elsewhere
/// in this codebase: MediaPipe's 52 blendshapes don't map 1:1 onto VRM's 5 standard mouth shapes,
/// so each output here is a reasonable stand-in (e.g. `aa` from `jawOpen` alone) rather than a
/// precise viseme reconstruction. `oh` is skipped entirely - it overlaps heavily with `ou` and
/// `aa` and didn't add a clearly distinguishable shape worth the extra guesswork.
///
/// Horizontal eye-gaze direction (`lookLeft`/`lookRight` and the corresponding eye-bone yaw) has
/// the same unverified-handedness caveat as head yaw did before the frame-mirroring fix: it's
/// built from the standard anatomical pairing (looking right = the right eye looks "out", the
/// left eye looks "in", per ARKit's own naming), which should already agree with the
/// mirror-consistent convention `mirror_horizontal` established for head/body rotation, but
/// hasn't been visually confirmed against a real face looking to one side on cue.
fn blendshapes_to_expression_weights(
    blendshapes: &HashMap<String, f32>,
    expression_weights: &mut HashMap<String, f32>,
    pose: &mut vts_vrm::AvatarPose,
    skeleton: Option<&vts_vrm::Skeleton>,
    outer_fix: Quat,
) {
    let b = |name: &str| blendshapes.get(name).copied().unwrap_or(0.0);

    // Blink: the combined preset and the separate left/right ones. Models without separate
    // eyelids only have the first; `drive_avatar` drops it for models that have both.
    let blink_left = b("eyeBlinkLeft");
    let blink_right = b("eyeBlinkRight");
    expression_weights.insert("blinkLeft".to_string(), blink_left);
    expression_weights.insert("blinkRight".to_string(), blink_right);
    expression_weights.insert("blink".to_string(), blink_left.max(blink_right));

    // Mouth shapes: an approximate viseme-ish mapping, not an exhaustive one - see doc comment.
    expression_weights.insert("aa".to_string(), b("jawOpen"));
    expression_weights.insert("ou".to_string(), b("mouthFunnel").max(b("mouthPucker")));
    expression_weights.insert("ih".to_string(), b("mouthStretchLeft").max(b("mouthStretchRight")));
    expression_weights.insert("ee".to_string(), b("mouthSmileLeft").max(b("mouthSmileRight")));

    // Eye gaze: both an expression-based look preset (for models without eye bones) and a small
    // eye-bone rotation (for models with them) - see doc comment on the horizontal caveat.
    let look_up = (b("eyeLookUpLeft") + b("eyeLookUpRight")) * 0.5;
    let look_down = (b("eyeLookDownLeft") + b("eyeLookDownRight")) * 0.5;
    let look_left = (b("eyeLookOutLeft") + b("eyeLookInRight")) * 0.5;
    let look_right = (b("eyeLookOutRight") + b("eyeLookInLeft")) * 0.5;
    expression_weights.insert("lookUp".to_string(), look_up);
    expression_weights.insert("lookDown".to_string(), look_down);
    expression_weights.insert("lookLeft".to_string(), look_left);
    expression_weights.insert("lookRight".to_string(), look_right);

    const MAX_EYE_ANGLE: f32 = 0.4;
    let eye_yaw = (look_right - look_left) * MAX_EYE_ANGLE;
    let eye_pitch = (look_up - look_down) * MAX_EYE_ANGLE;
    let eye_rotation = Quat::from_euler(glam::EulerRot::YXZ, eye_yaw, eye_pitch, 0.0);
    // Same world-space-delta-to-local-frame conversion as the head rotation, and for the same
    // reason (see Skeleton::world_delta_to_local's doc comment) - this is the "iris position
    // tracking is broken" bug on any model whose eye bones' parent chain (or facing_fix) isn't
    // bind-identity.
    let (left_local, right_local) = match skeleton {
        Some(skeleton) => (
            skeleton.world_delta_to_local(vts_vrm::HumanoidBone::LeftEye, eye_rotation, outer_fix),
            skeleton.world_delta_to_local(vts_vrm::HumanoidBone::RightEye, eye_rotation, outer_fix),
        ),
        None => (eye_rotation, eye_rotation),
    };
    pose.bones.insert(vts_vrm::HumanoidBone::LeftEye, left_local);
    pose.bones.insert(vts_vrm::HumanoidBone::RightEye, right_local);
}

/// Decomposes MediaPipe's row-major head transformation matrix into a plain camera-space
/// rotation. **No axis correction here** - the raw MediaPipe decomposition comes out mirrored
/// left/right (turning your head one way turned the avatar's the other, confirmed by live user
/// feedback even after mirroring the camera *image*; pitch, by contrast, is already correct). That
/// correction now lives in [`calibration::TrackingCalibration`] so every tracking source - webcam,
/// Android, iOS - goes through the same per-axis enable / invert / gain / smoothing path instead
/// of each carrying its own hardcoded sign flips. `TrackingCalibration::default()` carries the
/// yaw+roll mirror this source needs.
fn mediapipe_head_quat(row_major: [[f32; 4]; 4]) -> Quat {
    let mut cols = [0.0f32; 16];
    for row in 0..4 {
        for col in 0..4 {
            cols[col * 4 + row] = row_major[row][col];
        }
    }
    let (_scale, rotation, _translation) = Mat4::from_cols_array(&cols).to_scale_rotation_translation();
    rotation
}

/// Scale a rotation toward identity: `s = 1` returns `q`, `s = 0` returns identity, in between is
/// a slerp. Used to hand each torso bone a fraction of the head rotation.
fn scale_rotation(q: glam::Quat, s: f32) -> glam::Quat {
    if s <= 0.0 {
        glam::Quat::IDENTITY
    } else if s >= 1.0 {
        q
    } else {
        glam::Quat::IDENTITY.slerp(q, s)
    }
}

/// VTube-Studio-style secondary motion. Composes onto whatever is already in `pose` for each bone
/// (idle preset, body tracker) rather than replacing it.
///
/// - **Head-follow**: a fraction of the tracked head rotation is pushed down the neck/chest/spine
///   so the whole upper body turns into the motion, and the same fraction is taken back off the
///   head bone so the head still ends up where it's tracked. Only runs when a head is tracked.
/// - **Idle motion**: a slow breathing pitch on the chest plus a gentle side-to-side sway, always
///   on (toned down when a body tracker is already driving the torso).
///
/// `head_world` is a camera-space rotation; each bone's share is converted to its local frame via
/// the same `world_delta_to_local` path the head bone uses.
#[allow(clippy::too_many_arguments)]
fn apply_body_dynamics(
    pose: &mut vts_vrm::AvatarPose,
    head_world: Option<glam::Quat>,
    dynamics: &BodyDynamics,
    body_tracked: bool,
    skeleton: Option<&vts_vrm::Skeleton>,
    facing_fix: glam::Quat,
    t: f32,
) {
    use glam::Quat;
    use vts_vrm::HumanoidBone as B;

    let mut add = |bone: B, world_delta: Quat| {
        if world_delta.abs_diff_eq(Quat::IDENTITY, 1e-5) {
            return;
        }
        let local = match skeleton {
            Some(sk) => sk.world_delta_to_local(bone, world_delta, facing_fix),
            None => world_delta,
        };
        pose.bones
            .entry(bone)
            .and_modify(|q| *q = (local * *q).normalize())
            .or_insert(local);
    };

    if let Some(head) = head_world {
        let follow = dynamics.head_follow.clamp(0.0, 0.9);
        add(B::Head, scale_rotation(head, 1.0 - follow));
        add(B::Neck, scale_rotation(head, follow * 0.30));
        add(B::Chest, scale_rotation(head, follow * 0.40));
        add(B::Spine, scale_rotation(head, follow * 0.30));
    }

    let idle = dynamics.idle_motion.clamp(0.0, 1.0) * if body_tracked { 0.25 } else { 1.0 };
    if idle > 1e-4 {
        let breath = (t * std::f32::consts::TAU * 0.22).sin() * 0.030 * idle;
        let sway_z = (t * 0.63).sin() * 0.022 * idle;
        let sway_y = (t * 0.41 + 1.3).sin() * 0.016 * idle;
        add(B::Chest, Quat::from_rotation_x(breath));
        add(B::Spine, Quat::from_rotation_z(sway_z) * Quat::from_rotation_y(sway_y));
        add(B::Hips, Quat::from_rotation_y(-sway_y * 0.5));

        // Arms: a slow, organic sway so they don't look pinned to the hips. The lower arms hang
        // in bind-pose angle and follow the upper arms as descendants; only the shoulders sway.
        // Left/right are slightly out of phase, which reads as a relaxed standing weight-shift
        // rather than the symmetric flail a single sine would produce.
        let arm_phase = (t * std::f32::consts::TAU * 0.37 + 0.9).sin();
        let left_sway = arm_phase * 0.040 * idle;
        let right_sway = (-arm_phase) * 0.040 * idle;
        add(B::LeftUpperArm, Quat::from_rotation_z(left_sway));
        add(B::RightUpperArm, Quat::from_rotation_z(right_sway));

        // Head bob: a tiny vertical nod synced with breathing so the whole upper body reads as
        // one living thing rather than a rigid camera mount. Only applied when a head is actually
        // tracked, so the untracked "nothing happens" invariant stays intact for tests and fallback.
        if head_world.is_some() {
            let bob = (t * std::f32::consts::TAU * 0.22).sin() * 0.008 * idle;
            add(B::Head, Quat::from_rotation_x(bob));
        }

        // Ears: a very subtle high-frequency wiggle on each side so they don't look stuck to the
        // head. Different phases left/right keep it from reading as noise; the amplitude is kept
        // low enough that it only registers subconsciously as "this thing is alive".
        let ear_phase = t * std::f32::consts::TAU * 0.87;
        let ear_pitch_l = ear_phase.sin() * 0.012 * idle;
        let ear_pitch_r = (-ear_phase).sin() * 0.012 * idle;
        add(B::LeftEar, Quat::from_rotation_x(ear_pitch_l));
        add(B::RightEar, Quat::from_rotation_x(ear_pitch_r));
    }
}

#[cfg(test)]
mod head_rotation_tests {
    use super::mediapipe_head_quat;
    use glam::{Mat4, Quat};

    fn row_major(rotation: Quat) -> [[f32; 4]; 4] {
        let cols = Mat4::from_quat(rotation).to_cols_array_2d();
        std::array::from_fn(|row| std::array::from_fn(|col| cols[col][row]))
    }

    // `mediapipe_head_quat` is now a plain matrix->quat decomposition with no axis correction
    // (that moved to `calibration::TrackingCalibration`, tested there). So a rotation round-trips
    // through `row_major` -> `mediapipe_head_quat` unchanged on every axis.

    #[test]
    fn yaw_round_trips_unchanged() {
        let yaw = Quat::from_rotation_y(0.6);
        assert!(mediapipe_head_quat(row_major(yaw)).abs_diff_eq(yaw, 1e-5));
    }

    #[test]
    fn pitch_round_trips_unchanged() {
        let pitch = Quat::from_rotation_x(0.4);
        assert!(mediapipe_head_quat(row_major(pitch)).abs_diff_eq(pitch, 1e-5));
    }

    #[test]
    fn roll_round_trips_unchanged() {
        let roll = Quat::from_rotation_z(0.3);
        assert!(mediapipe_head_quat(row_major(roll)).abs_diff_eq(roll, 1e-5));
    }
}

#[cfg(test)]
mod body_dynamics_tests {
    use super::{apply_body_dynamics, scale_rotation, BodyDynamics};
    use glam::Quat;
    use vts_vrm::{AvatarPose, HumanoidBone as B};

    #[test]
    fn scale_rotation_endpoints_and_midpoint() {
        let q = Quat::from_rotation_y(1.0);
        assert!(scale_rotation(q, 0.0).abs_diff_eq(Quat::IDENTITY, 1e-6));
        assert!(scale_rotation(q, 1.0).abs_diff_eq(q, 1e-6));
        let half = scale_rotation(q, 0.5).to_euler(glam::EulerRot::YXZ).0;
        assert!((half - 0.5).abs() < 1e-3);
    }

    #[test]
    fn head_follow_leans_the_torso_and_eases_the_head() {
        let mut pose = AvatarPose::default();
        let dynamics = BodyDynamics { head_follow: 0.4, idle_motion: 0.0 };
        // No skeleton: bone shares land as raw world deltas, which is all this test needs.
        apply_body_dynamics(&mut pose, Some(Quat::from_rotation_y(1.0)), &dynamics, false, None, Quat::IDENTITY, 0.0);

        for bone in [B::Head, B::Neck, B::Chest, B::Spine] {
            assert!(pose.bones.contains_key(&bone), "{bone:?} should be posed");
        }
        // The head bone keeps the majority (1 - head_follow); the torso bones share the rest.
        let head_yaw = pose.bones[&B::Head].to_euler(glam::EulerRot::YXZ).0;
        assert!((head_yaw - 0.6).abs() < 1e-2, "head keeps 60%, got {head_yaw}");
        let torso_total: f32 = [B::Neck, B::Chest, B::Spine]
            .iter()
            .map(|b| pose.bones[b].to_euler(glam::EulerRot::YXZ).0)
            .sum();
        assert!((torso_total - 0.4).abs() < 2e-2, "torso shares 40%, got {torso_total}");
    }

    #[test]
    fn idle_motion_moves_the_torso_with_nothing_tracked() {
        let mut pose = AvatarPose::default();
        let dynamics = BodyDynamics { head_follow: 0.0, idle_motion: 1.0 };
        // t chosen so none of the sines are at a zero crossing.
        apply_body_dynamics(&mut pose, None, &dynamics, false, None, Quat::IDENTITY, 1.0);
        assert!(pose.bones.contains_key(&B::Chest));
        assert!(pose.bones.contains_key(&B::Spine));
        assert!(!pose.bones.contains_key(&B::Head), "no head tracked, head bone untouched");
    }

    #[test]
    fn everything_off_is_a_no_op() {
        let mut pose = AvatarPose::default();
        let dynamics = BodyDynamics { head_follow: 0.0, idle_motion: 0.0 };
        apply_body_dynamics(&mut pose, Some(Quat::from_rotation_y(1.0)), &dynamics, false, None, Quat::IDENTITY, 5.0);
        // head_follow 0 still routes the full head rotation to the Head bone (1 - 0).
        assert_eq!(pose.bones.len(), 1);
        assert!(pose.bones.contains_key(&B::Head));
    }
}
