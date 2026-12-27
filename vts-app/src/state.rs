//! Everything the UI shows and changes, plus the actions behind its buttons.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::time::Instant;

use vts_render::{BackdropStyle, Framing};

use crate::calibration::{BodyDynamics, TrackingCalibration};
use crate::config::{self, AppConfig, ThemeChoice};
use crate::library::{scan_avatar_library, AVATAR_LIBRARY_DIR};
use crate::theme;

/// Size of the picture sent to the virtual camera. The on-screen stage has the same shape, so what
/// you see is what OBS gets.
pub const VCAM_WIDTH: u32 = 1280;
pub const VCAM_HEIGHT: u32 = 720;

#[derive(Clone, Copy, PartialEq)]
pub enum BackgroundMode {
    File,
    Image,
    Backdrop,
}

/// Where the avatar's tracking data comes from. Only one is active at a time; the merge in
/// `drive::drive_avatar` reads whichever is selected and feeds it through the same
/// pose/expression pipeline.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TrackingSource {
    /// The local webcam + the MediaPipe sidecars (`vts_tracking::FaceTracker` / `PoseTracker`).
    Webcam,
    /// An Android/iOS companion app over `vts_net::PhoneLink` (USB via `adb reverse` / `iproxy`,
    /// or Wi-Fi).
    Phone,
}

/// The panels in the left rail.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum UiTab {
    Avatar,
    Scene,
    Tracking,
    Output,
    Status,
}

pub enum AvatarAction {
    LoadFile(PathBuf),
    ResetPlaceholder,
}

pub struct AppState {
    pub devices: Vec<vts_tracking::Device>,
    pub selected_device: usize,
    pub capture: Option<vts_tracking::CaptureHandle>,
    pub camera_texture: Option<egui::TextureHandle>,
    pub camera_status: String,

    pub face_tracker: Option<vts_tracking::FaceTracker>,
    pub face_tracker_status: String,
    pub last_face_sample: Option<vts_tracking::FaceTrackingSample>,

    pub body_tracking_enabled: bool,
    pub pose_tracker: Option<vts_tracking::PoseTracker>,
    pub pose_tracker_status: String,
    pub last_pose_sample: Option<vts_tracking::PoseTrackingSample>,

    pub tracking_source: TrackingSource,
    /// The phone-tracking listener (`vts_net`), when the Phone source is running. `None` = not
    /// listening.
    pub phone_link: Option<vts_net::PhoneLink>,
    /// Auto-manages the `adb reverse` tunnel for a USB-tethered Android phone while it's `Some`.
    pub adb_bridge: Option<vts_net::adb::AdbBridge>,
    pub phone_status: String,
    /// Newest frame from the phone, refreshed each `redraw` from `phone_link.try_recv()`.
    pub last_phone_frame: Option<vts_net::Frame>,

    /// Per-axis + smoothing correction applied to the head rotation from whichever source is
    /// active, before it drives the Head bone. See `calibration::TrackingCalibration`.
    pub calibration: TrackingCalibration,
    /// Corrected head yaw/pitch/roll in degrees from the last frame, for the UI readout.
    pub last_head_angles: Option<[f32; 3]>,
    /// Secondary body motion (torso-follows-head + idle breathing/sway). Independent of tracking
    /// source; persisted.
    pub body_dynamics: BodyDynamics,
    /// App start, for the idle-motion phase.
    pub started_at: Instant,

    pub background_mode: BackgroundMode,
    pub background: Option<vts_media::BackgroundPlayer>,
    pub background_texture: Option<egui::TextureHandle>,
    pub background_path: Option<PathBuf>,
    pub image_backdrop_texture: Option<egui::TextureHandle>,
    pub image_backdrop_path: Option<PathBuf>,
    pub pending_image_backdrop: Option<PathBuf>,
    /// Raw RGBA of whatever `background_mode` currently shows, kept alongside (not instead of)
    /// the egui texture versions above - the virtual camera compositor needs actual pixels, egui
    /// textures aren't readable back out. Cleared whenever the mode switch teardown (below) drops
    /// the mode-specific state it came from.
    pub last_background_frame: Option<(usize, usize, Vec<u8>)>,
    pub backdrop_style: BackdropStyle,
    pub backdrop_texture: Option<egui::TextureHandle>,
    pub backdrop_cache_key: Option<BackdropStyle>,

    pub avatar_texture_id: Option<egui::TextureId>,
    pub avatar_name: String,
    pub avatar_status: String,
    pub pending_avatar_action: Option<AvatarAction>,
    /// Every model currently in `AVATAR_LIBRARY_DIR`, for the picker dropdown - rescanned after
    /// every import so a newly-added model shows up immediately.
    pub avatar_library: Vec<PathBuf>,

    pub vcam_device_path: String,
    pub vcam: Option<vts_vcam::VirtualCameraWriter>,
    pub vcam_status: String,
    /// Index into `vts_vrm::presets::ALL` for the idle base pose - whatever a live tracking
    /// source doesn't drive this frame falls back to this preset (see its construction in
    /// `redraw`). Defaults to "Relaxed" (index 0) rather than the model's raw T-pose bind.
    pub pose_preset: usize,
    /// Path of the currently-loaded avatar (an avatar-library entry, or the bundled default), so
    /// it can be restored on the next run. `None` for the procedural placeholder.
    pub avatar_path: Option<PathBuf>,

    /// Which panel is showing, and whether the panel column is open at all.
    pub ui_tab: UiTab,
    pub panel_open: bool,
    /// Where the camera is now, and where it is easing to (see [`AppState::ease_framing`]).
    pub framing: Framing,
    pub framing_target: Framing,
    /// Model heights visible at zoom 1.0, from the renderer; used to pan at pointer speed.
    pub view_span: f32,
    /// Size of the on-screen stage in physical pixels, and the size the avatar renders at. The
    /// second follows once the first settles, so a sliding panel doesn't rebuild the render
    /// target every frame.
    pub stage_px: [u32; 2],
    pub render_px: [u32; 2],
    /// This frame's blendshapes from whichever source is active, for the live readouts.
    pub signals: Option<HashMap<String, f32>>,
    pub show_camera_preview: bool,
    pub toasts: Vec<Toast>,
    /// Avatar waiting for the user to confirm its deletion.
    pub confirm_delete: Option<PathBuf>,
    /// Recent frame rates, for the graph on the Status panel.
    pub fps_history: VecDeque<f32>,
    pub demo: Demo,
    pub theme: ThemeChoice,
    /// Last theme handed to `theme::apply`, so it's only re-applied on an actual change.
    pub applied_theme: Option<ThemeChoice>,
    /// TCP port for the phone tracking listener.
    pub phone_port: u16,
    /// Debounced settings writer + the last snapshot written, for change detection.
    pub persister: vts_config::Persister,
    pub last_persisted: AppConfig,
    /// Window size to request when the window is first created (from the saved config); consumed
    /// in `resumed`.
    pub pending_window_size: Option<[f32; 2]>,
    /// Avatar to load at startup (saved config, if the file still exists); consumed in `resumed`.
    pub startup_avatar_path: Option<PathBuf>,
    /// Deferred background restores (same pattern as `pending_image_backdrop`).
    pub pending_background_video: Option<PathBuf>,

    /// User-saved scene presets (background + idle pose) and the name buffer for saving a new one.
    pub scene_presets: Vec<config::ScenePreset>,
    pub new_preset_name: String,

    /// Cached avatar preview textures, keyed by model path. `None` = no thumbnail on disk yet
    /// (show a letter tile); re-checked when an entry is removed (e.g. after a fresh capture).
    pub avatar_thumbnails: HashMap<PathBuf, Option<egui::TextureHandle>>,

    pub fps: f32,
    pub last_redraw: Option<Instant>,
}

/// Lets the capture tool (`--features capture`) show the running state on a machine with no webcam
/// or v4l2loopback device. Always off in the app itself.
#[derive(Clone, Copy, Default)]
pub struct Demo {
    pub tracking: bool,
    pub live: bool,
}

/// A short message that appears over the stage and fades out.
pub struct Toast {
    pub text: String,
    pub level: theme::Level,
    /// egui time it was first drawn at.
    pub shown_at: Option<f64>,
}

/// Tracking, as one word for the UI.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TrackingState {
    Off,
    /// Running, but no face (or no phone) yet.
    Searching,
    Live,
}

impl Default for AppState {
    fn default() -> Self {
        let devices = vts_tracking::list_devices().unwrap_or_default();
        // Created here (once, at startup) rather than lazily on first import, so the directory
        // exists (and is scannable/browsable by the user) from the very first run even before
        // they've imported anything.
        if let Err(e) = std::fs::create_dir_all(AVATAR_LIBRARY_DIR) {
            log::warn!("could not create {AVATAR_LIBRARY_DIR}: {e:#}");
        }
        let avatar_library = scan_avatar_library();

        let config_path = vts_config::default_path();
        let config: AppConfig = vts_config::load(&config_path);
        let persister = vts_config::Persister::new(config_path);

        // Restore the tracking source. `VTS_TRACKING=phone` forces the Phone source regardless of
        // the saved config (handy for headless testing with the `mock_phone` example).
        let env_forces_phone = std::env::var("VTS_TRACKING").as_deref() == Ok("phone");
        let want_phone = env_forces_phone || config.tracking_source == config::SourceChoice::Phone;
        let phone_port = config.phone_port;
        let (tracking_source, phone_link, adb_bridge, phone_status) = if want_phone {
            match vts_net::PhoneLink::start(phone_port) {
                Ok(link) => (
                    TrackingSource::Phone,
                    Some(link),
                    Some(vts_net::adb::AdbBridge::start(phone_port)),
                    format!("listening on port {phone_port}"),
                ),
                Err(e) => {
                    log::error!("wanted the Phone source but the listener failed to start: {e:#}");
                    (TrackingSource::Phone, None, None, format!("failed to start: {e:#}"))
                }
            }
        } else {
            (TrackingSource::Webcam, None, None, "stopped".to_string())
        };

        let backdrop_style = config.background.backdrop.into();
        let background_mode = config.background.mode.into();
        // Ask `resumed` / `redraw` to reload the saved media only if the files still exist.
        let startup_avatar_path = config.avatar_path.clone().filter(|p| p.exists());
        let pending_image_backdrop = config
            .background
            .image_path
            .clone()
            .filter(|p| p.exists() && background_mode == BackgroundMode::Image);
        let pending_background_video = config
            .background
            .video_path
            .clone()
            .filter(|p| p.exists() && background_mode == BackgroundMode::File);
        let pending_window_size = match config.window_size {
            [w, h] if w >= 320.0 && h >= 240.0 => Some([w, h]),
            _ => None,
        };
        let scene_presets = config.scene_presets.clone();

        Self {
            devices,
            selected_device: 0,
            capture: None,
            camera_texture: None,
            camera_status: "stopped".to_string(),
            face_tracker: None,
            face_tracker_status: "stopped".to_string(),
            last_face_sample: None,
            body_tracking_enabled: config.body_tracking,
            pose_tracker: None,
            pose_tracker_status: "stopped".to_string(),
            last_pose_sample: None,
            tracking_source,
            phone_link,
            adb_bridge,
            phone_status,
            last_phone_frame: None,
            calibration: match tracking_source {
                TrackingSource::Phone => config.calibration_phone.clone(),
                TrackingSource::Webcam => config.calibration_webcam.clone(),
            },
            last_head_angles: None,
            body_dynamics: config.body_dynamics,
            started_at: Instant::now(),
            background_mode,
            background: None,
            background_texture: None,
            background_path: None,
            image_backdrop_texture: None,
            image_backdrop_path: None,
            pending_image_backdrop,
            last_background_frame: None,
            backdrop_style,
            backdrop_texture: None,
            backdrop_cache_key: None,
            avatar_texture_id: None,
            avatar_name: "No avatar".to_string(),
            avatar_status: "loading avatar...".to_string(),
            pending_avatar_action: None,
            avatar_library,
            vcam_device_path: config.vcam_device.clone(),
            vcam: None,
            vcam_status: "stopped".to_string(),
            pose_preset: config.pose_preset.min(vts_vrm::presets::ALL.len().saturating_sub(1)),
            avatar_path: None,
            ui_tab: UiTab::Avatar,
            panel_open: true,
            framing: config.framing.into(),
            framing_target: config.framing.into(),
            view_span: 1.3,
            stage_px: [VCAM_WIDTH, VCAM_HEIGHT],
            render_px: [VCAM_WIDTH, VCAM_HEIGHT],
            signals: None,
            show_camera_preview: false,
            toasts: Vec::new(),
            confirm_delete: None,
            fps_history: VecDeque::new(),
            demo: Demo::default(),
            theme: config.theme,
            applied_theme: None,
            phone_port,
            // Seed the "last written" snapshot from what we just loaded so the first frame doesn't
            // immediately rewrite an identical file.
            last_persisted: config,
            persister,
            pending_window_size,
            startup_avatar_path,
            pending_background_video,
            scene_presets,
            new_preset_name: String::new(),
            avatar_thumbnails: HashMap::new(),
            fps: 0.0,
            last_redraw: None,
        }
    }
}

impl AppState {
    /// Snapshot the persist-worthy settings into an [`AppConfig`]. Compared against
    /// `last_persisted` each frame to decide whether to schedule a save.
    pub fn to_config(&self, window_size: [f32; 2]) -> AppConfig {
        // Keep whichever source's calibration isn't live from the last saved copy, and take the
        // active one from the live struct.
        let mut calibration_webcam = self.last_persisted.calibration_webcam.clone();
        let mut calibration_phone = self.last_persisted.calibration_phone.clone();
        match self.tracking_source {
            TrackingSource::Webcam => calibration_webcam = self.calibration.clone(),
            TrackingSource::Phone => calibration_phone = self.calibration.clone(),
        }
        AppConfig {
            theme: self.theme,
            window_size,
            avatar_path: self.avatar_path.clone(),
            pose_preset: self.pose_preset,
            tracking_source: self.tracking_source.into(),
            body_tracking: self.body_tracking_enabled,
            phone_port: self.phone_port,
            calibration_webcam,
            calibration_phone,
            body_dynamics: self.body_dynamics,
            background: self.current_background_config(),
            vcam_device: self.vcam_device_path.clone(),
            scene_presets: self.scene_presets.clone(),
            framing: self.framing_target.into(),
        }
    }

    pub fn current_background_config(&self) -> config::BackgroundConfig {
        config::BackgroundConfig {
            mode: self.background_mode.into(),
            backdrop: self.backdrop_style.into(),
            video_path: self.background_path.clone(),
            image_path: self.image_backdrop_path.clone(),
        }
    }

    pub fn toast(&mut self, level: theme::Level, text: impl Into<String>) {
        let text = text.into();
        self.toasts.retain(|t| t.text != text);
        self.toasts.push(Toast { text, level, shown_at: None });
        if self.toasts.len() > 3 {
            self.toasts.remove(0);
        }
    }

    pub fn is_live(&self) -> bool {
        self.vcam.is_some() || self.demo.live
    }

    /// Whether the selected source has been started.
    pub fn tracking_running(&self) -> bool {
        self.demo.tracking
            || match self.tracking_source {
                TrackingSource::Webcam => self.capture.is_some(),
                TrackingSource::Phone => self.phone_link.is_some(),
            }
    }

    pub fn tracking_state(&self) -> TrackingState {
        if !self.tracking_running() {
            TrackingState::Off
        } else if self.signals.is_some() {
            TrackingState::Live
        } else {
            TrackingState::Searching
        }
    }

    pub fn toggle_tracking(&mut self) {
        match (self.tracking_source, self.tracking_running()) {
            (TrackingSource::Webcam, false) => self.start_webcam(),
            (TrackingSource::Webcam, true) => self.stop_webcam(),
            (TrackingSource::Phone, false) => self.start_phone(),
            (TrackingSource::Phone, true) => self.stop_phone(),
        }
    }

    pub fn refresh_devices(&mut self) {
        self.devices = vts_tracking::list_devices().unwrap_or_default();
        self.selected_device = self.selected_device.min(self.devices.len().saturating_sub(1));
    }

    pub fn start_webcam(&mut self) {
        if self.devices.is_empty() {
            self.refresh_devices();
        }
        let Some(device) = self.devices.get(self.selected_device) else {
            self.toast(theme::Level::Err, "No camera found. Plug one in and try again.");
            return;
        };
        match vts_tracking::CaptureHandle::start(device.index.clone()) {
            Ok(handle) => {
                self.capture = Some(handle);
                self.camera_status = "running".to_string();
            }
            Err(e) => {
                // Don't start the trackers: with no frames they would only sit there.
                self.camera_status = format!("failed to start: {e:#}");
                log::error!("failed to start capture: {e:#}");
                self.toast(theme::Level::Err, "Couldn't open the camera. Is another app using it?");
                return;
            }
        }
        let root = vts_tracking::find_workspace_root();
        match vts_tracking::FaceTracker::start(&root) {
            Ok(tracker) => {
                self.face_tracker = Some(tracker);
                self.face_tracker_status = "running".to_string();
            }
            Err(e) => {
                // Not fatal: raw camera preview still works without real tracking, e.g. before
                // `scripts/setup_mediapipe.sh` has run.
                self.face_tracker_status = format!("unavailable: {e:#}");
                log::warn!("failed to start face tracker: {e:#}");
                self.toast(
                    theme::Level::Warn,
                    "Face tracking isn't set up. Run scripts/setup_mediapipe.sh once.",
                );
            }
        }
        if self.body_tracking_enabled {
            self.start_body_tracker();
        }
    }

    fn start_body_tracker(&mut self) {
        match vts_tracking::PoseTracker::start(vts_tracking::find_workspace_root()) {
            Ok(tracker) => {
                self.pose_tracker = Some(tracker);
                self.pose_tracker_status = "running".to_string();
            }
            Err(e) => {
                self.pose_tracker_status = format!("unavailable: {e:#}");
                log::warn!("failed to start pose tracker: {e:#}");
            }
        }
    }

    /// Turns body tracking on or off, right away if the webcam is already running.
    pub fn set_body_tracking(&mut self, on: bool) {
        self.body_tracking_enabled = on;
        if !on {
            self.pose_tracker = None;
            self.pose_tracker_status = "stopped".to_string();
            self.last_pose_sample = None;
        } else if self.capture.is_some() {
            self.start_body_tracker();
        }
    }

    pub fn stop_webcam(&mut self) {
        self.capture = None;
        self.camera_texture = None;
        self.camera_status = "stopped".to_string();
        self.face_tracker = None;
        self.face_tracker_status = "stopped".to_string();
        self.last_face_sample = None;
        self.pose_tracker = None;
        self.pose_tracker_status = "stopped".to_string();
        self.last_pose_sample = None;
    }

    pub fn start_phone(&mut self) {
        match vts_net::PhoneLink::start(self.phone_port) {
            Ok(link) => {
                self.phone_status = format!("listening on port {}", link.listening_on().port());
                self.phone_link = Some(link);
            }
            Err(e) => {
                self.phone_status = format!("failed to start: {e:#}");
                log::error!("phone link start failed: {e:#}");
                self.toast(
                    theme::Level::Err,
                    format!("Couldn't listen on port {}. Try another one.", self.phone_port),
                );
            }
        }
    }

    pub fn stop_phone(&mut self) {
        self.phone_link = None;
        self.adb_bridge = None;
        self.last_phone_frame = None;
        self.phone_status = "stopped".to_string();
    }

    pub fn toggle_live(&mut self) {
        if self.vcam.take().is_some() {
            self.vcam_status = "stopped".to_string();
            return;
        }
        match vts_vcam::VirtualCameraWriter::open(&self.vcam_device_path, VCAM_WIDTH, VCAM_HEIGHT) {
            Ok(writer) => {
                self.vcam = Some(writer);
                self.vcam_status = "running".to_string();
                self.toast(
                    theme::Level::Ok,
                    format!("Live. Pick {} as your camera in OBS or Discord.", self.vcam_device_path),
                );
            }
            Err(e) => {
                self.vcam_status = format!("failed to start: {e:#}");
                log::error!("failed to start virtual camera: {e:#}");
                self.ui_tab = UiTab::Output;
                self.panel_open = true;
                self.toast(
                    theme::Level::Err,
                    format!("Couldn't open {}. The Output panel has the one-time setup.", self.vcam_device_path),
                );
            }
        }
    }

    pub fn frame_to(&mut self, framing: Framing) {
        self.framing_target = framing;
    }

    /// Moves the camera part of the way to its target; call once per frame.
    pub fn ease_framing(&mut self, dt: f32) {
        let k = 1.0 - (-dt * 11.0).exp();
        let (now, to) = (&mut self.framing, self.framing_target);
        now.zoom += (to.zoom - now.zoom) * k;
        now.x += (to.x - now.x) * k;
        now.y += (to.y - now.y) * k;
    }

    /// Decides the avatar's render size for this frame. See [`AppState::stage_px`].
    pub fn settle_render_size(&mut self, previous_stage: [u32; 2]) {
        self.render_px = if self.is_live() {
            [VCAM_WIDTH, VCAM_HEIGHT]
        } else if previous_stage == self.stage_px {
            self.stage_px
        } else {
            self.render_px
        };
    }
}

/// Handle a tracking-source switch: keep each source's calibration separate (stash the outgoing
/// one, load the incoming one), snap the smoothing history, and drop stale samples so a switch
/// back doesn't briefly show a frozen old frame.
pub fn switch_tracking_source(state: &mut AppState, previous: TrackingSource) {
    match previous {
        TrackingSource::Webcam => state.last_persisted.calibration_webcam = state.calibration.clone(),
        TrackingSource::Phone => state.last_persisted.calibration_phone = state.calibration.clone(),
    }
    state.calibration = match state.tracking_source {
        TrackingSource::Webcam => state.last_persisted.calibration_webcam.clone(),
        TrackingSource::Phone => state.last_persisted.calibration_phone.clone(),
    };
    state.calibration.reset_runtime();
    state.last_phone_frame = None;
    state.last_face_sample = None;
    state.last_head_angles = None;
}

/// Tear down the state belonging to the background mode we're leaving - notably, dropping the
/// `BackgroundPlayer` so its decode thread stops instead of running unseen.
pub fn leave_background_mode(state: &mut AppState, previous: BackgroundMode) {
    state.last_background_frame = None;
    match previous {
        BackgroundMode::File => {
            state.background = None;
            state.background_texture = None;
            state.background_path = None;
        }
        BackgroundMode::Image => {
            state.image_backdrop_texture = None;
            state.image_backdrop_path = None;
        }
        BackgroundMode::Backdrop => {
            // Force the next frame to regenerate the procedural backdrop even if style + canvas
            // size are unchanged (otherwise `last_background_frame`, cleared above, stays empty).
            state.backdrop_cache_key = None;
        }
    }
}

/// Apply a saved scene preset: background mode + backdrop style + (deferred) media reload + idle
/// pose, going through the same teardown path a manual switch uses.
pub fn apply_scene_preset(state: &mut AppState, preset: &config::ScenePreset) {
    let previous_mode = state.background_mode;
    let new_mode: BackgroundMode = preset.background.mode.into();
    if new_mode != previous_mode {
        leave_background_mode(state, previous_mode);
    }
    state.background_mode = new_mode;
    state.backdrop_style = preset.background.backdrop.into();
    state.backdrop_cache_key = None;
    state.pose_preset = preset.pose_preset.min(vts_vrm::presets::ALL.len().saturating_sub(1));
    match new_mode {
        BackgroundMode::Backdrop => {}
        BackgroundMode::File => {
            state.pending_background_video =
                preset.background.video_path.clone().filter(|p| p.exists());
        }
        BackgroundMode::Image => {
            state.pending_image_backdrop =
                preset.background.image_path.clone().filter(|p| p.exists());
        }
    }
}
