use anyhow::Result;
use egui_ash_renderer::allocator::DefaultAllocator;
use egui_ash_renderer::{Options, RenderMode, Renderer};
use glam::{Mat4, Quat};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use vts_render::ash::vk;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

use vts_render::{BackdropStyle, Scene3dRenderer, VulkanBase, GRADIENT_PRESETS, SOLID_PRESETS};

mod calibration;
mod config;
mod theme;
use calibration::{AxisCal, BodyDynamics, TrackingCalibration};
use config::{AppConfig, ThemeChoice};

const CLEAR_COLOR: [f32; 4] = [0.05, 0.05, 0.08, 1.0];
const TARGET_FRAME_TIME: Duration = Duration::from_nanos(1_000_000_000 / 60);
/// Path the app checks at startup for a user-supplied default avatar (see
/// project_asset_sourcing_limits memory: a real bundled sample VRM can't be safely
/// auto-downloaded, so this is a documented drop-in convention instead).
const DEFAULT_AVATAR_PATH: &str = "assets/default_avatar.vrm";

/// Where imported avatar models are kept, so they can be picked from a list on later runs instead
/// of re-opening the file picker and re-navigating to wherever the original file lives. Created on
/// startup if missing (see `App::new`). Files here are user-imported copies, independent of
/// whatever they were originally named/located at - safe to import a model from a path that later
/// moves or gets deleted, and safe for the user to just delete a file from this folder to remove
/// it from the picker.
const AVATAR_LIBRARY_DIR: &str = "models/avatars";

/// Where per-model preview PNGs are cached (a hidden subdirectory of the library so it doesn't
/// show up as an importable file). Regenerated automatically whenever a model is loaded and has no
/// thumbnail yet - see `capture_thumbnail`.
const THUMBNAIL_DIR: &str = "models/avatars/.thumbnails";
const THUMBNAIL_SIZE: u32 = 256;

/// PNG path for a given model file: `<library>/.thumbnails/<stem>.png`.
fn thumbnail_path_for(model: &std::path::Path) -> PathBuf {
    let stem = model.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    std::path::Path::new(THUMBNAIL_DIR).join(format!("{stem}.png"))
}

/// Renders the currently-loaded avatar to a small PNG (once per model). Called right after
/// `load_model` in the avatar-load path, so the scene already holds the model we want a picture
/// of; the next frame's normal render restores the full-size target.
fn capture_thumbnail(scene: &mut Scene3dRenderer, model_path: &std::path::Path) {
    let out = thumbnail_path_for(model_path);
    if out.exists() {
        return;
    }
    let shot = match scene.render_with_readback(THUMBNAIL_SIZE, THUMBNAIL_SIZE) {
        Ok(shot) => shot,
        Err(e) => {
            log::warn!("thumbnail render failed for {}: {e:#}", model_path.display());
            return;
        }
    };
    if let Err(e) = std::fs::create_dir_all(THUMBNAIL_DIR) {
        log::warn!("couldn't create {THUMBNAIL_DIR}: {e}");
        return;
    }
    match image::RgbaImage::from_raw(shot.width as u32, shot.height as u32, shot.rgba) {
        Some(img) => {
            if let Err(e) = img.save(&out) {
                log::warn!("couldn't write thumbnail {}: {e}", out.display());
            }
        }
        None => log::warn!("thumbnail buffer size mismatch for {}", model_path.display()),
    }
}

/// Loads a model's cached thumbnail PNG as an egui texture, or `None` if it hasn't been generated
/// yet (or failed to decode).
fn load_thumbnail_texture(
    ctx: &egui::Context,
    model_path: &std::path::Path,
) -> Option<egui::TextureHandle> {
    let png = thumbnail_path_for(model_path);
    let bytes = std::fs::read(&png).ok()?;
    let rgba = image::load_from_memory(&bytes).ok()?.to_rgba8();
    let (w, h) = rgba.dimensions();
    let color = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
    Some(ctx.load_texture(format!("thumb:{}", png.display()), color, egui::TextureOptions::LINEAR))
}

/// Lists every VRM/glTF file currently in `AVATAR_LIBRARY_DIR`, sorted by filename.
fn scan_avatar_library() -> Vec<PathBuf> {
    scan_avatar_library_in(std::path::Path::new(AVATAR_LIBRARY_DIR))
}

/// Core of `scan_avatar_library`, parameterized on the directory so it's testable against a
/// scratch directory. Missing directory (shouldn't happen for the real one after `App::new`
/// creates it, but a user could delete it later) is just an empty list, not an error - nothing to
/// pick yet is a normal state, not a failure.
fn scan_avatar_library_in(dir: &std::path::Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("vrm") || ext.eq_ignore_ascii_case("glb") || ext.eq_ignore_ascii_case("gltf"))
        })
        .collect();
    files.sort();
    files
}

/// Copies `source` into `AVATAR_LIBRARY_DIR` and returns the copy's path. Thin wrapper around
/// `import_into_dir` (parameterized on the destination dir so it's testable against a scratch
/// directory instead of the real one).
fn import_into_avatar_library(source: &std::path::Path) -> std::io::Result<PathBuf> {
    import_into_dir(source, std::path::Path::new(AVATAR_LIBRARY_DIR))
}

/// Copies `source` into `library_dir` and returns the copy's path, so the library only ever grows
/// by explicit user action (picking a new file), never by silently re-copying one already
/// imported. If `source` is already inside `library_dir` (the user re-picked an already-imported
/// file, or is re-importing from a previous session's copy), it's reused as-is - no self-copy.
/// A same-named-but-different file already in the library gets a numeric suffix rather than
/// silently overwriting whatever's already there under that name.
fn import_into_dir(source: &std::path::Path, library_dir: &std::path::Path) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(library_dir)?;
    if source.canonicalize().ok().as_deref().and_then(std::path::Path::parent) == library_dir.canonicalize().ok().as_deref()
    {
        return Ok(source.to_path_buf());
    }

    let file_name = source.file_name().unwrap_or_else(|| std::ffi::OsStr::new("model.vrm"));
    let mut dest = library_dir.join(file_name);
    if dest.exists() && std::fs::read(&dest).ok() != std::fs::read(source).ok() {
        let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        let ext = source.extension().and_then(|s| s.to_str()).unwrap_or("vrm");
        let mut n = 1;
        loop {
            let candidate = library_dir.join(format!("{stem} ({n}).{ext}"));
            if !candidate.exists() {
                dest = candidate;
                break;
            }
            n += 1;
        }
    }
    if dest != source {
        std::fs::copy(source, &dest)?;
    }
    Ok(dest)
}

/// Fixed output size for the virtual camera, independent of the app window's own size (which the
/// user resizes freely) - avoids re-rendering the avatar a second time at a different resolution
/// just for this, since `vts_vcam::compositor` resizes both layers into this size regardless of
/// what they were natively rendered/decoded at.
const VCAM_WIDTH: u32 = 1280;
const VCAM_HEIGHT: u32 = 720;

#[derive(Clone, Copy, PartialEq)]
enum BackgroundMode {
    File,
    Image,
    Backdrop,
}

/// Where the avatar's tracking data comes from. Only one is active at a time; the merge in
/// `redraw` reads whichever is selected and feeds it through the same pose/expression pipeline.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TrackingSource {
    /// The local webcam + the MediaPipe sidecars (`vts_tracking::FaceTracker` / `PoseTracker`).
    Webcam,
    /// An Android/iOS companion app over `vts_net::PhoneLink` (USB via `adb reverse` / `iproxy`,
    /// or Wi-Fi).
    Phone,
}

impl TrackingSource {
    fn label(self) -> &'static str {
        match self {
            TrackingSource::Webcam => "Webcam",
            TrackingSource::Phone => "Phone",
        }
    }
}

struct GraphicsState {
    window: Window,
    vulkan: VulkanBase,
    scene: Scene3dRenderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    renderer: Renderer<DefaultAllocator>,

    // The avatar render target is sampled directly by egui-ash-renderer as a "user texture" -
    // no per-frame CPU readback/reupload (see Scene3dRenderer::render doc comment for why that
    // mattered: it alone cost ~32ms/frame). This descriptor set/layout/pool are ours; the
    // renderer only holds the resulting TextureId.
    avatar_descriptor_set_layout: vk::DescriptorSetLayout,
    avatar_descriptor_pool: vk::DescriptorPool,
    avatar_descriptor_set: vk::DescriptorSet,
    avatar_texture_id: Option<egui::TextureId>,
    avatar_seen_generation: u64,
}

impl Drop for GraphicsState {
    fn drop(&mut self) {
        let device = self.vulkan.device();
        unsafe {
            device.device_wait_idle().ok();
            device.destroy_descriptor_pool(self.avatar_descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.avatar_descriptor_set_layout, None);
        }
    }
}

struct AppState {
    devices: Vec<vts_tracking::Device>,
    selected_device: usize,
    capture: Option<vts_tracking::CaptureHandle>,
    camera_texture: Option<egui::TextureHandle>,
    camera_status: String,

    face_tracker: Option<vts_tracking::FaceTracker>,
    face_tracker_status: String,
    last_face_sample: Option<vts_tracking::FaceTrackingSample>,

    body_tracking_enabled: bool,
    pose_tracker: Option<vts_tracking::PoseTracker>,
    pose_tracker_status: String,
    last_pose_sample: Option<vts_tracking::PoseTrackingSample>,

    tracking_source: TrackingSource,
    /// The phone-tracking listener (`vts_net`), when the Phone source is running. `None` = not
    /// listening.
    phone_link: Option<vts_net::PhoneLink>,
    /// Auto-manages the `adb reverse` tunnel for a USB-tethered Android phone while it's `Some`.
    adb_bridge: Option<vts_net::adb::AdbBridge>,
    phone_status: String,
    /// Newest frame from the phone, refreshed each `redraw` from `phone_link.try_recv()`.
    last_phone_frame: Option<vts_net::Frame>,

    /// Per-axis + smoothing correction applied to the head rotation from whichever source is
    /// active, before it drives the Head bone. See `calibration::TrackingCalibration`.
    calibration: TrackingCalibration,
    /// Corrected head yaw/pitch/roll in degrees from the last frame, for the UI readout.
    last_head_angles: Option<[f32; 3]>,
    /// Secondary body motion (torso-follows-head + idle breathing/sway). Independent of tracking
    /// source; persisted.
    body_dynamics: BodyDynamics,
    /// App start, for the idle-motion phase.
    started_at: Instant,

    background_mode: BackgroundMode,
    background: Option<vts_media::BackgroundPlayer>,
    background_texture: Option<egui::TextureHandle>,
    background_path: Option<PathBuf>,
    image_backdrop_texture: Option<egui::TextureHandle>,
    image_backdrop_path: Option<PathBuf>,
    pending_image_backdrop: Option<PathBuf>,
    /// Raw RGBA of whatever `background_mode` currently shows, kept alongside (not instead of)
    /// the egui texture versions above - the virtual camera compositor needs actual pixels, egui
    /// textures aren't readable back out. Cleared whenever the mode switch teardown (below) drops
    /// the mode-specific state it came from.
    last_background_frame: Option<(usize, usize, Vec<u8>)>,
    backdrop_style: BackdropStyle,
    backdrop_texture: Option<egui::TextureHandle>,
    backdrop_cache_key: Option<(BackdropStyle, usize, usize)>,

    avatar_texture_id: Option<egui::TextureId>,
    avatar_display_size: egui::Vec2,
    avatar_name: String,
    avatar_status: String,
    pending_avatar_action: Option<AvatarAction>,
    /// Every model currently in `AVATAR_LIBRARY_DIR`, for the picker dropdown - rescanned after
    /// every import so a newly-added model shows up immediately.
    avatar_library: Vec<PathBuf>,

    vcam_enabled: bool,
    vcam_device_path: String,
    vcam: Option<vts_vcam::VirtualCameraWriter>,
    vcam_status: String,
    /// Index into `vts_vrm::presets::ALL` for the idle base pose - whatever a live tracking
    /// source doesn't drive this frame falls back to this preset (see its construction in
    /// `redraw`). Defaults to "Relaxed" (index 0) rather than the model's raw T-pose bind.
    pose_preset: usize,
    /// Path of the currently-loaded avatar (an avatar-library entry, or the bundled default), so
    /// it can be restored on the next run. `None` for the procedural placeholder.
    avatar_path: Option<PathBuf>,

    /// Which side-panel tab is showing.
    ui_tab: UiTab,
    theme: ThemeChoice,
    /// Last theme handed to `theme::apply`, so it's only re-applied on an actual change.
    applied_theme: Option<ThemeChoice>,
    /// TCP port for the phone tracking listener.
    phone_port: u16,
    /// Debounced settings writer + the last snapshot written, for change detection.
    persister: vts_config::Persister,
    last_persisted: AppConfig,
    /// Window size to request when the window is first created (from the saved config); consumed
    /// in `resumed`.
    pending_window_size: Option<[f32; 2]>,
    /// Avatar to load at startup (saved config, if the file still exists); consumed in `resumed`.
    startup_avatar_path: Option<PathBuf>,
    /// Deferred background restores (same pattern as `pending_image_backdrop`).
    pending_background_video: Option<PathBuf>,

    /// User-saved scene presets (background + idle pose) and the name buffer for saving a new one.
    scene_presets: Vec<config::ScenePreset>,
    new_preset_name: String,

    /// Cached avatar preview textures, keyed by model path. `None` = no thumbnail on disk yet
    /// (show a letter tile); re-checked when an entry is removed (e.g. after a fresh capture).
    avatar_thumbnails: HashMap<PathBuf, Option<egui::TextureHandle>>,

    fps: f32,
    last_redraw: Option<Instant>,
}

/// The side panel's tabs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UiTab {
    Scene,
    Tracking,
    Output,
    Diagnostics,
}

impl UiTab {
    const ALL: [UiTab; 4] = [UiTab::Scene, UiTab::Tracking, UiTab::Output, UiTab::Diagnostics];
    fn label(self) -> &'static str {
        match self {
            UiTab::Scene => "Scene",
            UiTab::Tracking => "Tracking",
            UiTab::Output => "Output",
            UiTab::Diagnostics => "Diagnostics",
        }
    }
}

enum AvatarAction {
    LoadFile(PathBuf),
    ResetPlaceholder,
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
            avatar_display_size: egui::Vec2::ZERO,
            avatar_name: "(none)".to_string(),
            avatar_status: "loading avatar...".to_string(),
            pending_avatar_action: None,
            avatar_library,
            vcam_enabled: false,
            vcam_device_path: config.vcam_device.clone(),
            vcam: None,
            vcam_status: "stopped".to_string(),
            pose_preset: config.pose_preset.min(vts_vrm::presets::ALL.len().saturating_sub(1)),
            avatar_path: None,
            ui_tab: UiTab::Scene,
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
    fn to_config(&self, window_size: [f32; 2]) -> AppConfig {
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
        }
    }

    fn current_background_config(&self) -> config::BackgroundConfig {
        config::BackgroundConfig {
            mode: self.background_mode.into(),
            backdrop: self.backdrop_style.into(),
            video_path: self.background_path.clone(),
            image_path: self.image_backdrop_path.clone(),
        }
    }
}

struct App {
    gfx: Option<GraphicsState>,
    state: AppState,
    last_frame: Instant,
    /// Set if graphics init failed in `resumed`, or if the GPU stops working mid-session (see
    /// `render_stall`); the loop then exits and `main` prints this and returns a non-zero status
    /// instead of the process panicking or spinning forever.
    fatal_error: Option<anyhow::Error>,
    /// `about_to_wait` calls `event_loop.exit()` when this is set. `redraw` has no `event_loop`.
    should_quit: bool,
    /// Consecutive frames where the GPU work (offscreen render or swapchain present) failed
    /// outright. A brief blip is tolerated; a sustained stall (usually `VK_ERROR_DEVICE_LOST`
    /// from a driver reset/hang) is unrecoverable without rebuilding every Vulkan object, so past
    /// a threshold the app bails with a clear message rather than logging the same error 60x/s.
    render_stall: u32,
}

/// After this many back-to-back failed frames (~1 s at the 60 fps target) the app gives up and
/// exits. A device that's been unresponsive for a full second isn't recovering on its own without
/// rebuilding every Vulkan object (a possible future improvement); today, restart the app.
const RENDER_STALL_LIMIT: u32 = 60;

impl App {
    fn new() -> Self {
        Self {
            gfx: None,
            state: AppState::default(),
            last_frame: Instant::now(),
            fatal_error: None,
            should_quit: false,
            render_stall: 0,
        }
    }

    fn redraw(&mut self) {
        if self.should_quit {
            return;
        }
        let Some(gfx) = self.gfx.as_mut() else {
            return;
        };
        let now = Instant::now();
        if let Some(last) = self.state.last_redraw {
            let dt = now.duration_since(last).as_secs_f32().max(1e-6);
            let instant_fps = 1.0 / dt;
            self.state.fps = if self.state.fps == 0.0 {
                instant_fps
            } else {
                self.state.fps * 0.9 + instant_fps * 0.1
            };
        }
        self.state.last_redraw = Some(now);

        // Regenerate the procedural backdrop only when its style or the canvas size changed -
        // no need to redo this every frame like the (genuinely time-varying) video/camera feeds.
        let canvas_size = gfx.window.inner_size();
        let cache_key = (self.state.backdrop_style, canvas_size.width as usize, canvas_size.height as usize);
        if self.state.backdrop_cache_key != Some(cache_key) && canvas_size.width > 0 && canvas_size.height > 0 {
            let rgba = vts_render::render_backdrop(
                self.state.backdrop_style,
                canvas_size.width as usize,
                canvas_size.height as usize,
            );
            let image = vts_render::rgba_to_color_image(canvas_size.width as usize, canvas_size.height as usize, &rgba, gfx.egui_ctx.input(|i| i.max_texture_side));
            match &mut self.state.backdrop_texture {
                Some(handle) => handle.set(image, egui::TextureOptions::LINEAR),
                None => {
                    self.state.backdrop_texture =
                        Some(gfx.egui_ctx.load_texture("backdrop", image, egui::TextureOptions::LINEAR))
                }
            }
            self.state.backdrop_cache_key = Some(cache_key);
            if self.state.background_mode == BackgroundMode::Backdrop {
                self.state.last_background_frame =
                    Some((canvas_size.width as usize, canvas_size.height as usize, rgba));
            }
        }

        // The avatar's offscreen render target is sampled directly on the GPU (see
        // Scene3dRenderer::render's doc comment) - full window resolution is fine since there's
        // no CPU readback/reupload cost tied to it anymore *unless the virtual camera is on*, in
        // which case `render_with_readback` folds that readback into this same GPU submission
        // (see its doc comment - calling `render()` then `read_pixels()` separately, like this
        // used to, cost a second full command-buffer-submit-and-wait every frame and was capping
        // the whole app around 8fps whenever the camera was enabled).
        // Cleared to `false` by any GPU failure this frame; drives `render_stall` at the end.
        let mut gpu_ok = true;
        let loud = self.render_stall < 3; // stop the per-frame error spam once a stall sets in

        let want_readback = self.state.vcam.is_some();
        let render_result = if want_readback {
            gfx.scene.render_with_readback(canvas_size.width, canvas_size.height).map(Some)
        } else {
            gfx.scene.render(canvas_size.width, canvas_size.height).map(|()| None)
        };
        match render_result {
            Ok(avatar_readback) => {
                if let Some(view) = gfx.scene.color_view() {
                    let needs_registration = gfx.avatar_texture_id.is_none();
                    let needs_update = needs_registration || gfx.avatar_seen_generation != gfx.scene.generation();
                    if needs_update {
                        let image_info = [vk::DescriptorImageInfo {
                            sampler: gfx.scene.sampler(),
                            image_view: view,
                            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        }];
                        let write = vk::WriteDescriptorSet::default()
                            .dst_set(gfx.avatar_descriptor_set)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&image_info);
                        unsafe { gfx.vulkan.device().update_descriptor_sets(&[write], &[]) };
                        gfx.avatar_seen_generation = gfx.scene.generation();
                    }
                    if needs_registration {
                        gfx.avatar_texture_id = Some(gfx.renderer.add_user_texture(gfx.avatar_descriptor_set));
                    }
                    self.state.avatar_texture_id = gfx.avatar_texture_id;
                    self.state.avatar_display_size =
                        egui::vec2(canvas_size.width as f32, canvas_size.height as f32);
                }

                if let Some(avatar) = avatar_readback {
                    let background = self.state.last_background_frame.as_ref().map(|(w, h, rgba)| {
                        vts_vcam::compositor::RgbaImage { width: *w, height: *h, rgba }
                    });
                    let avatar_img = vts_vcam::compositor::RgbaImage {
                        width: avatar.width,
                        height: avatar.height,
                        rgba: &avatar.rgba,
                    };
                    let black = vec![0u8; VCAM_WIDTH as usize * VCAM_HEIGHT as usize * 4];
                    let fallback_bg =
                        vts_vcam::compositor::RgbaImage { width: VCAM_WIDTH as usize, height: VCAM_HEIGHT as usize, rgba: &black };
                    let frame = vts_vcam::compositor::composite_frame(
                        background.as_ref().unwrap_or(&fallback_bg),
                        &avatar_img,
                        VCAM_WIDTH as usize,
                        VCAM_HEIGHT as usize,
                    );
                    if let Some(writer) = &mut self.state.vcam
                        && let Err(e) = writer.write_frame(&frame)
                    {
                        self.state.vcam_status = format!("write failed: {e:#}");
                        log::error!("virtual camera write failed: {e:#}");
                    }
                }
            }
            Err(e) => {
                gpu_ok = false;
                if loud {
                    log::error!("avatar render failed: {e:#}");
                }
            }
        }

        // Pull the latest decoded frames (if any) and push them into egui's texture manager.
        if let Some(player) = &self.state.background
            && let Some(frame) = player.try_recv() {
                let image = vts_render::rgba_to_color_image(frame.width, frame.height, &frame.rgba, gfx.egui_ctx.input(|i| i.max_texture_side));
                match &mut self.state.background_texture {
                    Some(handle) => handle.set(image, egui::TextureOptions::LINEAR),
                    None => {
                        self.state.background_texture = Some(gfx.egui_ctx.load_texture(
                            "background",
                            image,
                            egui::TextureOptions::LINEAR,
                        ))
                    }
                }
                self.state.last_background_frame = Some((frame.width, frame.height, frame.rgba));
            }
        if let Some(capture) = &self.state.capture
            && let Some(frame) = capture.try_recv() {
                // Feed the same frame already captured for the preview into the face/pose
                // trackers - don't open the camera device a second time for tracking.
                if let Some(tracker) = &self.state.face_tracker {
                    tracker.submit_frame(&frame);
                }
                if let Some(tracker) = &self.state.pose_tracker {
                    tracker.submit_frame(&frame);
                }
                let image = vts_render::rgba_to_color_image(frame.width, frame.height, &frame.rgba, gfx.egui_ctx.input(|i| i.max_texture_side));
                match &mut self.state.camera_texture {
                    Some(handle) => handle.set(image, egui::TextureOptions::LINEAR),
                    None => {
                        self.state.camera_texture = Some(gfx.egui_ctx.load_texture(
                            "camera-preview",
                            image,
                            egui::TextureOptions::LINEAR,
                        ))
                    }
                }
            }

        if let Some(tracker) = &self.state.face_tracker
            && let Some(sample) = tracker.try_recv() {
                self.state.last_face_sample = Some(sample);
            }
        if let Some(tracker) = &self.state.pose_tracker
            && let Some(sample) = tracker.try_recv() {
                self.state.last_pose_sample = Some(sample);
            }
        if let Some(link) = &self.state.phone_link
            && let Some(frame) = link.try_recv() {
                self.state.last_phone_frame = Some(frame);
            }

        // Resolve this frame's tracking inputs from whichever source is selected, into a common
        // shape: a raw camera-space head rotation, ARKit-style blendshape scores, and MediaPipe
        // 33-point body landmarks - each optional. Everything downstream is source-agnostic.
        let mut raw_head: Option<Quat> = None;
        let mut blendshapes: Option<HashMap<String, f32>> = None;
        let mut pose_landmarks: Option<Vec<[f32; 3]>> = None;
        match self.state.tracking_source {
            TrackingSource::Webcam => {
                if self.state.face_tracker.is_some()
                    && let Some(sample) = &self.state.last_face_sample {
                        raw_head = sample.head_matrix.map(mediapipe_head_quat);
                        if !sample.blendshapes.is_empty() {
                            blendshapes = Some(sample.blendshapes.clone());
                        }
                    }
                if self.state.pose_tracker.is_some()
                    && let Some(sample) = &self.state.last_pose_sample {
                        pose_landmarks = sample.landmarks.clone();
                    }
            }
            TrackingSource::Phone => {
                if let Some(frame) = &self.state.last_phone_frame {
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

        // Idle preset first (fills in every bone with no live tracking data - see its doc
        // comment in vts_vrm::presets), then rough body pose (arms/chest - see vts_tracking::pose's
        // doc comment for how approximate this is), then the tracked head rotation on top. Each
        // stage only overwrites the specific bones it actually has data for (HashMap::insert), so
        // e.g. face-only tracking still leaves the arms at the idle preset rather than snapping to
        // the raw bind-pose T-pose.
        let mut pose = match gfx.scene.skeleton() {
            Some(skeleton) => vts_vrm::presets::ALL
                .get(self.state.pose_preset)
                .unwrap_or(&vts_vrm::presets::ALL[0])
                .1(skeleton),
            None => vts_vrm::AvatarPose::default(),
        };
        let pose_had_landmarks = pose_landmarks.is_some();
        if let Some(landmarks) = pose_landmarks {
            let estimated =
                vts_tracking::PoseTrackingSample { landmarks: Some(landmarks) }.to_avatar_pose();
            // Skip a frame where no person was detected (empty estimate) rather than blanking the
            // idle preset's arms.
            if !estimated.bones.is_empty() {
                pose = estimated;
            }
        }

        let head_world = raw_head.map(|raw| {
            let (rotation, degrees) = self.state.calibration.apply_head(raw);
            self.state.last_head_angles = Some(degrees);
            rotation
        });
        if raw_head.is_none() {
            self.state.last_head_angles = None;
        }

        // Head bone + VTube-Studio-style secondary motion: the neck/chest/spine lean into the
        // tracked head rotation, and a subtle always-on breathing/sway keeps the avatar alive
        // even with nothing tracked. `head_world` is camera-space; `apply_body_dynamics` converts
        // each bone's share to its local frame (same `world_delta_to_local` path the head uses).
        let elapsed = self.state.started_at.elapsed().as_secs_f32();
        apply_body_dynamics(
            &mut pose,
            head_world,
            &self.state.body_dynamics,
            pose_had_landmarks,
            gfx.scene.skeleton(),
            gfx.scene.facing_fix_rotation(),
            elapsed,
        );

        let mut expression_weights = HashMap::new();
        if let Some(shapes) = &blendshapes {
            blendshapes_to_expression_weights(
                shapes,
                &mut expression_weights,
                &mut pose,
                gfx.scene.skeleton(),
                gfx.scene.facing_fix_rotation(),
            );
        }
        gfx.scene.set_expression_weights(expression_weights);
        gfx.scene.set_pose(pose);

        if self.state.applied_theme != Some(self.state.theme) {
            theme::apply(&gfx.egui_ctx, self.state.theme);
            self.state.applied_theme = Some(self.state.theme);
        }

        // Fill the avatar-thumbnail texture cache for any library entry we haven't tried yet
        // (build_ui can't load textures - no egui context there).
        for path in self.state.avatar_library.clone() {
            self.state
                .avatar_thumbnails
                .entry(path.clone())
                .or_insert_with(|| load_thumbnail_texture(&gfx.egui_ctx, &path));
        }

        let raw_input = gfx.egui_state.take_egui_input(&gfx.window);
        let state = &mut self.state;
        let mut full_output = gfx.egui_ctx.run_ui(raw_input, |ui| build_ui(ui, state));

        if let Some(action) = state.pending_avatar_action.take() {
            match action {
                AvatarAction::LoadFile(path) => match vts_vrm::load(&path) {
                    Ok(model) => {
                        state.avatar_name = model.name.clone();
                        state.avatar_status = format!("loaded {}", path.display());
                        state.avatar_path = Some(path.clone());
                        if let Err(e) = gfx.scene.load_model(&model) {
                            state.avatar_status = format!("failed to upload {}: {e:#}", path.display());
                            log::error!("avatar upload failed: {e:#}");
                        } else {
                            // The scene now holds this model - grab a preview before the next
                            // frame renders it back at full size.
                            capture_thumbnail(&mut gfx.scene, &path);
                            state.avatar_thumbnails.remove(&path);
                        }
                    }
                    Err(e) => {
                        state.avatar_status = format!("failed to load {}: {e:#}", path.display());
                        log::error!("VRM load failed: {e:#}");
                    }
                },
                AvatarAction::ResetPlaceholder => {
                    let model = vts_vrm::placeholder();
                    state.avatar_name = model.name.clone();
                    state.avatar_status = "placeholder".to_string();
                    state.avatar_path = None;
                    if let Err(e) = gfx.scene.load_model(&model) {
                        log::error!("failed to load placeholder avatar: {e:#}");
                    }
                }
            }
        }

        if let Some(path) = state.pending_image_backdrop.take() {
            match vts_media::load_image_backdrop(&path) {
                Ok(frame) => {
                    let image = vts_render::rgba_to_color_image(frame.width, frame.height, &frame.rgba, gfx.egui_ctx.input(|i| i.max_texture_side));
                    state.image_backdrop_texture =
                        Some(gfx.egui_ctx.load_texture("image-backdrop", image, egui::TextureOptions::LINEAR));
                    state.image_backdrop_path = Some(path);
                    state.last_background_frame = Some((frame.width, frame.height, frame.rgba));
                }
                Err(e) => log::error!("failed to open image backdrop {path:?}: {e:#}"),
            }
        }

        if let Some(path) = state.pending_background_video.take() {
            match vts_media::BackgroundPlayer::new(&path) {
                Ok(player) => {
                    state.background = Some(player);
                    state.background_path = Some(path);
                }
                Err(e) => log::error!("failed to reopen background video {path:?}: {e:#}"),
            }
        }

        // Snapshot the persist-worthy settings and schedule a debounced save if anything moved.
        {
            let logical = gfx.window.inner_size().to_logical::<f32>(gfx.window.scale_factor());
            let snapshot = self.state.to_config([logical.width, logical.height]);
            if snapshot != self.state.last_persisted {
                self.state.persister.note_change();
                self.state.last_persisted = snapshot.clone();
            }
            self.state.persister.tick(&snapshot);
        }

        gfx.egui_state
            .handle_platform_output(&gfx.window, full_output.platform_output);
        let pixels_per_point = full_output.pixels_per_point;
        let primitives = gfx
            .egui_ctx
            .tessellate(full_output.shapes, pixels_per_point);

        // egui's texture deltas MUST be applied (or explicitly cleared) every frame regardless of
        // whether we actually get a swapchain image below - epaint panics on drop otherwise. The
        // upload itself doesn't touch the swapchain, so it's safe to do unconditionally.
        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                if let Err(e) =
                    gfx.renderer
                        .set_texture(gfx.vulkan.queue(), gfx.vulkan.command_pool(), *id, delta)
                {
                    gpu_ok = false;
                    if loud {
                        log::error!("egui set_texture failed: {e:#}");
                    }
                }
            }
        }

        let mut need_recreate = false;
        match gfx.vulkan.begin_frame(CLEAR_COLOR) {
            Ok(Some(frame)) => {
                if let Err(e) = gfx.renderer.cmd_draw(
                    frame.command_buffer,
                    frame.extent,
                    pixels_per_point,
                    &primitives,
                ) {
                    gpu_ok = false;
                    if loud {
                        log::error!("egui cmd_draw failed: {e:#}");
                    }
                }

                match gfx.vulkan.end_frame(frame) {
                    Ok(true) => need_recreate = true,
                    Ok(false) => {}
                    Err(e) => {
                        gpu_ok = false;
                        if loud {
                            log::error!("end_frame failed: {e:#}");
                        }
                    }
                }
            }
            Ok(None) => need_recreate = true,
            Err(e) => {
                gpu_ok = false;
                if loud {
                    log::error!("begin_frame failed: {e:#}");
                }
            }
        }

        for id in &full_output.textures_delta.free {
            if let Err(e) = gfx.renderer.free_texture(*id) {
                log::error!("egui free_texture failed: {e:#}");
            }
        }
        // Every entry above has now been handed to the renderer; epaint asserts on drop that
        // nothing was left unhandled, so mark the delta as fully consumed.
        full_output.textures_delta.clear();

        if need_recreate {
            if let Err(e) = gfx.vulkan.recreate_swapchain(&gfx.window) {
                gpu_ok = false;
                if loud {
                    log::error!("failed to recreate swapchain: {e:#}");
                }
            } else if let Err(e) = gfx
                .renderer
                .set_render_mode(RenderMode::RenderPass(gfx.vulkan.render_pass()))
            {
                gpu_ok = false;
                if loud {
                    log::error!("failed to rebuild egui pipeline after resize: {e:#}");
                }
            }
        }

        // Ride out a brief GPU blip, but a sustained failure (a lost device from a driver
        // reset/hang, most often) can't be recovered without rebuilding every Vulkan object -
        // bail with a clear message instead of looping forever at the log's expense.
        if gpu_ok {
            self.render_stall = 0;
        } else {
            self.render_stall += 1;
            if self.render_stall == RENDER_STALL_LIMIT {
                let hint = "The GPU stopped responding (Vulkan device lost). This is almost always \
                    a driver reset or hang, not the app - check `journalctl -k` / `dmesg` for GPU \
                    errors, and update your graphics driver. Restart the app to try again.";
                log::error!("{hint}");
                self.fatal_error = Some(anyhow::anyhow!(hint));
                self.should_quit = true;
            }
        }
    }
}

/// Extracts a rotation from MediaPipe's row-major head transformation matrix for use as the
/// avatar's whole-body orientation (see `Scene3dRenderer::set_head_rotation`).
///
/// This is a direct decomposition with no axis remapping applied. MediaPipe's face-transform
/// space and our avatar's Y-up right-handed render space aren't guaranteed to agree on handedness
/// or which way "up"/"left" point, so the avatar's rotation direction relative to real head
/// movement hasn't been visually calibrated against a live human moving their head on cue (this
/// was verified end-to-end for data flow - real, continuously-varying matrices from a real
/// webcam - but not for "turning your head right turns the avatar exactly the way you'd expect,
/// not mirrored/inverted"). Flip signs on the relevant axes below if a visual check shows it's
/// backwards or on the wrong axis.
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

    // Blink: send both the combined preset and the separate left/right ones - whichever the
    // loaded model actually defines picks up a nonzero weight, the other is simply never looked
    // up (see `Skeleton`/`Scene3dRenderer`'s "skip gracefully" pattern used throughout).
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

/// Handle a tracking-source switch: keep each source's calibration separate (stash the outgoing
/// one, load the incoming one), snap the smoothing history, and drop stale samples so a switch
/// back doesn't briefly show a frozen old frame.
fn switch_tracking_source(state: &mut AppState, previous: TrackingSource) {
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

/// Shared head-calibration controls (both tracking sources go through the same
/// `TrackingCalibration`). Collapsed by default - it's a tuning panel, not something you touch
/// every session.
fn calibration_ui(ui: &mut egui::Ui, state: &mut AppState) {
    egui::CollapsingHeader::new("Head calibration").default_open(false).show(ui, |ui| {
        ui.horizontal(|ui| {
            if ui.button("Recenter").on_hover_text("Make your current head pose the neutral one").clicked() {
                state.calibration.recenter_requested = true;
            }
            if ui.button("Reset").clicked() {
                state.calibration = match state.tracking_source {
                    TrackingSource::Phone => TrackingCalibration::for_phone(),
                    TrackingSource::Webcam => TrackingCalibration::default(),
                };
            }
        });
        ui.add(egui::Slider::new(&mut state.calibration.smoothing, 0.0..=0.95).text("smoothing"));
        axis_row(ui, "Yaw (turn L/R)", &mut state.calibration.yaw);
        axis_row(ui, "Pitch (nod)", &mut state.calibration.pitch);
        axis_row(ui, "Roll (tilt)", &mut state.calibration.roll);
        match state.last_head_angles {
            Some([yaw, pitch, roll]) => {
                ui.label(format!("live:  yaw {yaw:+.0}\u{b0}   pitch {pitch:+.0}\u{b0}   roll {roll:+.0}\u{b0}"));
            }
            None => {
                ui.label("live:  (no head tracking this frame)");
            }
        }
    });
}

/// Controls for the always-on secondary body motion (torso-follows-head + idle breathing/sway),
/// the closest analogue to VTube Studio's auto body-angle + breath params. Works with any
/// tracking source and even with none.
fn body_dynamics_ui(ui: &mut egui::Ui, state: &mut AppState) {
    egui::CollapsingHeader::new("Body motion").default_open(false).show(ui, |ui| {
        ui.add(
            egui::Slider::new(&mut state.body_dynamics.head_follow, 0.0..=0.9)
                .text("torso follows head"),
        )
        .on_hover_text("How much the neck/chest/spine lean into the direction your head turns.");
        ui.add(
            egui::Slider::new(&mut state.body_dynamics.idle_motion, 0.0..=1.0).text("idle breathing / sway"),
        )
        .on_hover_text("Subtle always-on motion so the avatar isn't perfectly still.");
        if ui.button("Reset").clicked() {
            state.body_dynamics = BodyDynamics::default();
        }
    });
}

fn axis_row(ui: &mut egui::Ui, label: &str, axis: &mut AxisCal) {
    ui.horizontal(|ui| {
        ui.checkbox(&mut axis.enabled, label);
        ui.checkbox(&mut axis.invert, "invert");
        ui.add(egui::Slider::new(&mut axis.gain, 0.0..=3.0).text("gain"));
    });
}

/// The Phone tracking source: start/stop the `vts_net` listener, manage the Android USB tunnel,
/// and show connection + live-signal status.
fn phone_tracking_ui(ui: &mut egui::Ui, state: &mut AppState) {
    ui.label(
        "Stream tracking from an Android/iOS companion app. USB: turn on the ADB tunnel below and \
         point the phone app at 127.0.0.1. Wi-Fi: point it at this machine's IP.",
    );

    let running = state.phone_link.is_some();
    ui.horizontal(|ui| {
        if !running {
            if ui.button("Start listening").clicked() {
                match vts_net::PhoneLink::start(state.phone_port) {
                    Ok(link) => {
                        state.phone_status = format!("listening on port {}", link.listening_on().port());
                        state.phone_link = Some(link);
                    }
                    Err(e) => {
                        state.phone_status = format!("failed to start: {e:#}");
                        log::error!("phone link start failed: {e:#}");
                    }
                }
            }
            ui.add(egui::DragValue::new(&mut state.phone_port).range(1024..=65535).prefix("port "));
        } else if ui.button("Stop").clicked() {
            state.phone_link = None;
            state.adb_bridge = None;
            state.last_phone_frame = None;
            state.phone_status = "stopped".to_string();
        }
        ui.label(&state.phone_status);
    });

    if !running {
        return;
    }

    let mut adb_on = state.adb_bridge.is_some();
    if ui
        .checkbox(&mut adb_on, "ADB reverse tunnel (Android over USB)")
        .changed()
    {
        state.adb_bridge = adb_on.then(|| vts_net::adb::AdbBridge::start(state.phone_port));
    }
    if let Some(bridge) = &state.adb_bridge {
        let s = bridge.status();
        if !s.adb_present {
            ui.colored_label(
                egui::Color32::LIGHT_RED,
                "adb not found - install Android platform-tools and reconnect",
            );
        } else {
            let tunnel = s
                .tunnel_serial
                .as_deref()
                .map(|serial| format!(", tunnel \u{2192} {serial}"))
                .unwrap_or_default();
            ui.label(format!("adb: {} device(s){tunnel}", s.devices.len()));
            if let Some(err) = &s.last_error {
                ui.colored_label(egui::Color32::LIGHT_RED, err);
            }
        }
    }

    if let Some(link) = &state.phone_link {
        let st = link.status();
        match &st.peer {
            Some(peer) => {
                ui.label(format!(
                    "connected: {} ({:?}), app {}",
                    peer.device, peer.platform, peer.app_version
                ));
                ui.label(format!("{:.0} frames/s from phone", st.frame_hz));
            }
            None => {
                ui.label("waiting for a phone to connect\u{2026}");
                let ips = vts_net::local_ipv4_addresses();
                if ips.is_empty() {
                    ui.label(egui::RichText::new("Wi-Fi: no LAN address found").weak());
                } else {
                    ui.label(egui::RichText::new("Wi-Fi: point the phone app at").weak());
                    for ip in ips.iter().take(3) {
                        let target = format!("{ip}:{}", state.phone_port);
                        ui.horizontal(|ui| {
                            ui.monospace(&target);
                            if ui.small_button("copy").clicked() {
                                ui.ctx().copy_text(target);
                            }
                        });
                    }
                }
            }
        }
    }

    if let Some(face) = state.last_phone_frame.as_ref().and_then(|f| f.face.as_ref())
        && !face.blendshapes.is_empty()
    {
        let mut shown: Vec<_> = face.blendshapes.iter().collect();
        shown.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
        ui.label("Top blendshapes:");
        egui::Grid::new("phone_blendshape_grid").num_columns(2).show(ui, |ui| {
            for (name, score) in shown.iter().take(8) {
                ui.label(*name);
                ui.add(egui::ProgressBar::new(**score).desired_width(120.0));
                ui.end_row();
            }
        });
    }
}

/// Tear down the state belonging to the background mode we're leaving - notably, dropping the
/// `BackgroundPlayer` so its decode thread stops instead of running unseen.
fn leave_background_mode(state: &mut AppState, previous: BackgroundMode) {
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
fn apply_scene_preset(state: &mut AppState, preset: &config::ScenePreset) {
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

/// True if two paths point at the same file, tolerating one being relative and one absolute.
fn same_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

fn scene_presets_ui(ui: &mut egui::Ui, state: &mut AppState) {
    ui.heading("Scene presets");
    let mut to_apply = None;
    let mut to_delete = None;
    if state.scene_presets.is_empty() {
        ui.label(egui::RichText::new("none saved yet").weak());
    } else {
        egui::Grid::new("scene_preset_grid").num_columns(2).spacing([6.0, 4.0]).show(ui, |ui| {
            for (i, preset) in state.scene_presets.iter().enumerate() {
                if ui.button(&preset.name).clicked() {
                    to_apply = Some(i);
                }
                if ui.small_button("\u{00d7}").on_hover_text("Delete preset").clicked() {
                    to_delete = Some(i);
                }
                ui.end_row();
            }
        });
    }
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.new_preset_name)
                .hint_text("preset name")
                .desired_width(150.0),
        );
        let name = state.new_preset_name.trim().to_string();
        if ui.add_enabled(!name.is_empty(), egui::Button::new("Save current")).clicked() {
            let preset = config::ScenePreset {
                name: name.clone(),
                background: state.current_background_config(),
                pose_preset: state.pose_preset,
            };
            match state.scene_presets.iter_mut().find(|p| p.name == name) {
                Some(existing) => *existing = preset,
                None => state.scene_presets.push(preset),
            }
            state.new_preset_name.clear();
        }
    });

    if let Some(i) = to_delete
        && i < state.scene_presets.len()
    {
        state.scene_presets.remove(i);
    }
    if let Some(preset) = to_apply.and_then(|i| state.scene_presets.get(i).cloned()) {
        apply_scene_preset(state, &preset);
    }
}

fn avatar_ui(ui: &mut egui::Ui, state: &mut AppState) {
    ui.label(format!("Current: {}", state.avatar_name));
    ui.label(egui::RichText::new(&state.avatar_status).weak());
    ui.horizontal(|ui| {
        if ui.button("Import\u{2026}").clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("VRM / glTF", &["vrm", "glb", "gltf"])
                .pick_file()
        {
            match import_into_avatar_library(&path) {
                Ok(imported) => {
                    state.avatar_library = scan_avatar_library();
                    state.pending_avatar_action = Some(AvatarAction::LoadFile(imported));
                }
                Err(e) => {
                    state.avatar_status = format!("import failed: {e:#}");
                    log::error!("avatar import failed: {e:#}");
                }
            }
        }
        if ui.button("Placeholder").clicked() {
            state.pending_avatar_action = Some(AvatarAction::ResetPlaceholder);
        }
    });

    if state.avatar_library.is_empty() {
        ui.label(
            egui::RichText::new(format!("no models imported yet ({AVATAR_LIBRARY_DIR}/)")).weak(),
        );
        return;
    }

    let current = state.avatar_path.clone();
    let mut to_load = None;
    let mut to_delete = None;
    for path in state.avatar_library.clone() {
        let name =
            path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let is_current = current.as_deref().is_some_and(|c| same_file(c, &path));
        let thumb = state.avatar_thumbnails.get(&path).and_then(|t| t.as_ref());

        ui.horizontal(|ui| {
            let tile = egui::vec2(38.0, 38.0);
            match thumb {
                Some(tex) => {
                    ui.add(egui::Image::new(tex).fit_to_exact_size(tile));
                }
                None => {
                    let (rect, _) = ui.allocate_exact_size(tile, egui::Sense::hover());
                    let letter = name.chars().next().unwrap_or('?').to_ascii_uppercase();
                    let bg = egui::Color32::from_rgb(
                        60 + (letter as u8).wrapping_mul(7) % 120,
                        55 + (letter as u8).wrapping_mul(13) % 120,
                        70 + (letter as u8).wrapping_mul(19) % 120,
                    );
                    ui.painter().rect_filled(rect, 4.0, bg);
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        letter,
                        egui::FontId::proportional(20.0),
                        egui::Color32::WHITE,
                    );
                }
            }
            if ui.selectable_label(is_current, &name).clicked() {
                to_load = Some(path.clone());
            }
            if ui.small_button("\u{00d7}").on_hover_text("Delete this file").clicked() {
                to_delete = Some(path.clone());
            }
        });
    }

    if let Some(path) = to_load {
        state.pending_avatar_action = Some(AvatarAction::LoadFile(path));
    }
    if let Some(path) = to_delete {
        let _ = std::fs::remove_file(thumbnail_path_for(&path));
        match std::fs::remove_file(&path) {
            Ok(()) => {
                state.avatar_thumbnails.remove(&path);
                state.avatar_library = scan_avatar_library();
            }
            Err(e) => state.avatar_status = format!("couldn't delete {}: {e}", path.display()),
        }
    }
}

fn build_ui(ui: &mut egui::Ui, state: &mut AppState) {
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show(ui, |ui| {
            let rect = ui.max_rect();
            let background_texture = match state.background_mode {
                BackgroundMode::File => state.background_texture.as_ref(),
                BackgroundMode::Image => state.image_backdrop_texture.as_ref(),
                BackgroundMode::Backdrop => state.backdrop_texture.as_ref(),
            };
            if let Some(texture) = background_texture {
                let image = egui::Image::new(texture).fit_to_exact_size(rect.size());
                ui.put(rect, image);
            } else {
                ui.painter().rect_filled(
                    rect,
                    0.0,
                    egui::Color32::from_rgb(20, 20, 26),
                );
                ui.put(
                    rect,
                    egui::Label::new(
                        egui::RichText::new("No background loaded - pick one in the Scene tab")
                            .color(egui::Color32::LIGHT_GRAY),
                    ),
                );
            }

            // The avatar (VRM or procedural placeholder) is rendered offscreen with a
            // transparent background, so putting it on top here composites it straight over
            // whichever background layer was just drawn.
            if let Some(id) = state.avatar_texture_id {
                let sized = egui::load::SizedTexture::new(id, state.avatar_display_size);
                let image = egui::Image::from_texture(sized).fit_to_exact_size(rect.size());
                ui.put(rect, image);
            }
        });

    egui::Window::new("VTube Studio")
        .default_width(345.0)
        .default_pos([16.0, 16.0])
        .show(ui, |ui| {
        ui.horizontal(|ui| {
            theme_toggle(ui, state);
            ui.separator();
            ui.label(egui::RichText::new(format!("{:.0} fps", state.fps)).weak());
        });
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            for tab in UiTab::ALL {
                ui.selectable_value(&mut state.ui_tab, tab, tab.label());
            }
        });
        ui.separator();
        egui::ScrollArea::vertical()
            .auto_shrink([false, true])
            .max_height(660.0)
            .show(ui, |ui| {
        match state.ui_tab {
        UiTab::Scene => {
        ui.heading("Background");
        let previous_mode = state.background_mode;
        ui.horizontal(|ui| {
            ui.selectable_value(&mut state.background_mode, BackgroundMode::Backdrop, "Backdrop");
            ui.selectable_value(&mut state.background_mode, BackgroundMode::File, "Video/GIF file");
            ui.selectable_value(&mut state.background_mode, BackgroundMode::Image, "Image");
        });
        if state.background_mode != previous_mode {
            leave_background_mode(state, previous_mode);
        }

        match state.background_mode {
            BackgroundMode::File => {
                if ui.button("Choose Background...").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("video/gif", &["mp4", "mov", "webm", "mkv", "gif", "avi"])
                        .pick_file()
                    {
                        match vts_media::BackgroundPlayer::new(&path) {
                            Ok(player) => {
                                state.background = Some(player);
                                state.background_path = Some(path);
                            }
                            Err(e) => log::error!("failed to open background {path:?}: {e:#}"),
                        }
                    }
                if let Some(path) = &state.background_path {
                    ui.label(format!("Playing: {}", path.display()));
                }
            }
            BackgroundMode::Image => {
                // Decoding happens in `redraw`, which has the egui context needed to upload a
                // texture - `build_ui` doesn't, so this just records the pick (same deferred
                // pattern as `pending_avatar_action` below).
                if ui.button("Choose Image...").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("image", &["png", "jpg", "jpeg", "bmp", "webp", "tiff", "tga"])
                        .pick_file()
                {
                    state.pending_image_backdrop = Some(path);
                }
                if let Some(path) = &state.image_backdrop_path {
                    ui.label(format!("Showing: {}", path.display()));
                }
            }
            BackgroundMode::Backdrop => {
                ui.label("Solid colors:");
                ui.horizontal_wrapped(|ui| {
                    for (name, color) in SOLID_PRESETS {
                        let c32 = egui::Color32::from_rgb(color[0], color[1], color[2]);
                        if ui
                            .add(egui::Button::new(*name).fill(c32))
                            .clicked()
                        {
                            state.backdrop_style = BackdropStyle::Solid(*color);
                        }
                    }
                });
                ui.label("Gradients:");
                ui.horizontal_wrapped(|ui| {
                    for (name, from, to, angle) in GRADIENT_PRESETS {
                        let mid = [
                            ((from[0] as u16 + to[0] as u16) / 2) as u8,
                            ((from[1] as u16 + to[1] as u16) / 2) as u8,
                            ((from[2] as u16 + to[2] as u16) / 2) as u8,
                        ];
                        let c32 = egui::Color32::from_rgb(mid[0], mid[1], mid[2]);
                        if ui
                            .add(egui::Button::new(*name).fill(c32))
                            .clicked()
                        {
                            state.backdrop_style = BackdropStyle::Gradient {
                                from: *from,
                                to: *to,
                                angle_deg: *angle,
                            };
                        }
                    }
                });
            }
        }

        ui.separator();
        scene_presets_ui(ui, state);

        ui.separator();
        ui.heading("Avatar");
        avatar_ui(ui, state);

        ui.label("Idle pose (fills in whatever isn't currently tracked):");
        ui.horizontal_wrapped(|ui| {
            for (i, (label, _)) in vts_vrm::presets::ALL.iter().enumerate() {
                ui.selectable_value(&mut state.pose_preset, i, *label);
            }
        });

        }
        UiTab::Tracking => {
        let previous_source = state.tracking_source;
        ui.horizontal(|ui| {
            ui.label("Source:");
            ui.selectable_value(&mut state.tracking_source, TrackingSource::Webcam, TrackingSource::Webcam.label());
            ui.selectable_value(&mut state.tracking_source, TrackingSource::Phone, TrackingSource::Phone.label());
        });
        if state.tracking_source != previous_source {
            switch_tracking_source(state, previous_source);
        }
        calibration_ui(ui, state);
        body_dynamics_ui(ui, state);
        ui.separator();

        if state.tracking_source == TrackingSource::Phone {
            phone_tracking_ui(ui, state);
        } else if state.devices.is_empty() {
            ui.label("No cameras found.");
        } else {
            egui::ComboBox::from_label("Camera")
                .selected_text(
                    state
                        .devices
                        .get(state.selected_device)
                        .map(|d| d.name.clone())
                        .unwrap_or_default(),
                )
                .show_ui(ui, |ui| {
                    for (i, device) in state.devices.iter().enumerate() {
                        ui.selectable_value(&mut state.selected_device, i, &device.name);
                    }
                });

            let running = state.capture.is_some();
            ui.checkbox(&mut state.body_tracking_enabled, "Also track body (rough, single webcam)")
                .on_hover_text(
                    "Approximate arm/chest posing from the same camera - no depth sensing, so \
                     treat it as roughly-right, not precise. Takes effect next time you press Start.",
                );
            if running {
                ui.add_enabled(false, egui::Label::new(
                    "(to change this, Stop tracking first)",
                ));
            }

            ui.horizontal(|ui| {
                if !running {
                    if ui.button("Start").clicked()
                        && let Some(device) = state.devices.get(state.selected_device) {
                            match vts_tracking::CaptureHandle::start(device.index.clone()) {
                                Ok(handle) => {
                                    state.capture = Some(handle);
                                    state.camera_status = "running".to_string();
                                }
                                Err(e) => {
                                    state.camera_status = format!("failed to start: {e:#}");
                                    log::error!("failed to start capture: {e:#}");
                                }
                            }
                            let root = vts_tracking::find_workspace_root();
                            match vts_tracking::FaceTracker::start(&root) {
                                Ok(tracker) => {
                                    state.face_tracker = Some(tracker);
                                    state.face_tracker_status = "running".to_string();
                                }
                                Err(e) => {
                                    // Not fatal: raw camera preview still works without real
                                    // tracking, e.g. before `scripts/setup_mediapipe.sh` has run.
                                    state.face_tracker_status = format!("unavailable: {e:#}");
                                    log::warn!("failed to start face tracker: {e:#}");
                                }
                            }
                            if state.body_tracking_enabled {
                                match vts_tracking::PoseTracker::start(&root) {
                                    Ok(tracker) => {
                                        state.pose_tracker = Some(tracker);
                                        state.pose_tracker_status = "running".to_string();
                                    }
                                    Err(e) => {
                                        state.pose_tracker_status = format!("unavailable: {e:#}");
                                        log::warn!("failed to start pose tracker: {e:#}");
                                    }
                                }
                            }
                        }
                } else if ui.button("Stop").clicked() {
                    state.capture = None;
                    state.camera_status = "stopped".to_string();
                    state.face_tracker = None;
                    state.face_tracker_status = "stopped".to_string();
                    state.last_face_sample = None;
                    state.pose_tracker = None;
                    state.pose_tracker_status = "stopped".to_string();
                    state.last_pose_sample = None;
                }
                ui.label(&state.camera_status);
            });

            if let Some(texture) = &state.camera_texture {
                let image = egui::Image::new(texture).fit_to_exact_size(egui::vec2(240.0, 180.0));
                ui.add(image);
            }

            ui.separator();
            ui.label(format!("Face tracker: {}", state.face_tracker_status));
            match &state.last_face_sample {
                Some(sample) if !sample.blendshapes.is_empty() => {
                    let mut shown: Vec<_> = sample.blendshapes.iter().collect();
                    shown.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
                    ui.label("Top blendshapes:");
                    egui::Grid::new("blendshape_grid").num_columns(2).show(ui, |ui| {
                        for (name, score) in shown.iter().take(8) {
                            ui.label(*name);
                            ui.add(egui::ProgressBar::new(**score).desired_width(120.0));
                            ui.end_row();
                        }
                    });
                }
                Some(_) => {
                    ui.label("No face detected in the current frame.");
                }
                None => {}
            }

            if state.body_tracking_enabled || state.pose_tracker.is_some() {
                ui.separator();
                ui.label(format!("Body pose tracker (rough): {}", state.pose_tracker_status));
                if let Some(tracker) = &state.pose_tracker {
                    // Pose-landmark EMA smoothing: lower = raw but jittery, higher = smooth but slightly
                    // laggy. Defaults to ~0.45 which removes most frame-to-frame noise while still
                    // catching a deliberate step in ~1-2 frames.
                    let mut s = tracker.pose_smoothing();
                    ui.add(egui::Slider::new(&mut s, 0.0..=0.9).text("landmark smoothing"));
                    tracker.set_smoothing(s);
                }
                match &state.last_pose_sample {
                    Some(sample) if sample.landmarks.is_some() => {
                        let estimated = sample.to_avatar_pose();
                        ui.label(format!("Bones with a live estimate: {}", estimated.bones.len()));
                        for bone in [
                            vts_vrm::HumanoidBone::LeftUpperArm,
                            vts_vrm::HumanoidBone::LeftLowerArm,
                            vts_vrm::HumanoidBone::RightUpperArm,
                            vts_vrm::HumanoidBone::RightLowerArm,
                            vts_vrm::HumanoidBone::Chest,
                        ] {
                            if let Some(rot) = estimated.bones.get(&bone) {
                                let (_, angle) = rot.to_axis_angle();
                                ui.label(format!("  {bone:?}: {:.0} deg from bind pose", angle.to_degrees()));
                            }
                        }
                    }
                    Some(_) => {
                        ui.label("No person detected in the current frame.");
                    }
                    None => {}
                }
            }
        }

        }
        UiTab::Output => {
        ui.heading("Virtual Camera");
        ui.label(
            "Composites the background + avatar (no debug UI) and writes it to a v4l2loopback \
             device. Needs a one-time setup step - see scripts/setup_v4l2loopback.sh.",
        );
        let vcam_running = state.vcam.is_some();
        ui.add_enabled(!vcam_running, egui::TextEdit::singleline(&mut state.vcam_device_path));
        ui.horizontal(|ui| {
            if !vcam_running {
                if ui.button("Start").clicked() {
                    match vts_vcam::VirtualCameraWriter::open(
                        &state.vcam_device_path,
                        VCAM_WIDTH,
                        VCAM_HEIGHT,
                    ) {
                        Ok(writer) => {
                            state.vcam = Some(writer);
                            state.vcam_enabled = true;
                            state.vcam_status = "running".to_string();
                        }
                        Err(e) => {
                            state.vcam_status = format!("failed to start: {e:#}");
                            log::error!("failed to start virtual camera: {e:#}");
                        }
                    }
                }
            } else if ui.button("Stop").clicked() {
                state.vcam = None;
                state.vcam_enabled = false;
                state.vcam_status = "stopped".to_string();
            }
            ui.label(&state.vcam_status);
        });
        }
        UiTab::Diagnostics => diagnostics_ui(ui, state),
        }
        });
    });
}

fn theme_toggle(ui: &mut egui::Ui, state: &mut AppState) {
    egui::ComboBox::from_id_salt("theme_choice")
        .selected_text(match state.theme {
            ThemeChoice::System => "\u{1f5a5} System",
            ThemeChoice::Dark => "\u{1f319} Dark",
            ThemeChoice::Light => "\u{2600} Light",
        })
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut state.theme, ThemeChoice::System, "\u{1f5a5} System");
            ui.selectable_value(&mut state.theme, ThemeChoice::Dark, "\u{1f319} Dark");
            ui.selectable_value(&mut state.theme, ThemeChoice::Light, "\u{2600} Light");
        });
}

/// A status pill coloured by whether a subsystem is running / off / errored.
fn status_pill(ui: &mut egui::Ui, running: bool, status: &str) {
    let lower = status.to_ascii_lowercase();
    let level = if running {
        theme::Level::Ok
    } else if ["fail", "unavailable", "error", "denied", "busy"].iter().any(|k| lower.contains(k)) {
        theme::Level::Err
    } else if lower.is_empty() || lower == "stopped" {
        theme::Level::Idle
    } else {
        theme::Level::Warn
    };
    theme::pill(ui, status, level);
}

fn diagnostics_ui(ui: &mut egui::Ui, state: &mut AppState) {
    ui.heading("Diagnostics");
    let ms = if state.fps > 0.0 { 1000.0 / state.fps } else { 0.0 };
    ui.label(format!("Render: {:.0} fps  ({ms:.1} ms/frame)", state.fps));
    ui.add_space(6.0);

    egui::Grid::new("diag_status_grid").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
        for (label, running, status) in [
            ("Camera", state.capture.is_some(), state.camera_status.as_str()),
            ("Face tracker", state.face_tracker.is_some(), state.face_tracker_status.as_str()),
            ("Body tracker", state.pose_tracker.is_some(), state.pose_tracker_status.as_str()),
            ("Phone link", state.phone_link.is_some(), state.phone_status.as_str()),
            ("Virtual camera", state.vcam.is_some(), state.vcam_status.as_str()),
        ] {
            ui.label(label);
            status_pill(ui, running, status);
            ui.end_row();
        }
    });

    if let Some([yaw, pitch, roll]) = state.last_head_angles {
        ui.add_space(4.0);
        ui.label(format!("Head: yaw {yaw:+.0}\u{b0}  pitch {pitch:+.0}\u{b0}  roll {roll:+.0}\u{b0}"));
    }

    ui.add_space(6.0);
    ui.separator();
    ui.label(egui::RichText::new(format!("Phone protocol v{}", vts_net::PROTOCOL_VERSION)).weak());
    ui.label(egui::RichText::new(format!("Settings: {}", state.persister.path().display())).weak());
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        if let Err(e) = self.try_resume(event_loop) {
            log::error!("startup failed: {e:#}");
            self.fatal_error = Some(e);
            event_loop.exit();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, window_id: WindowId, event: WindowEvent) {
        self.window_event_impl(event_loop, window_id, event);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.about_to_wait_impl(event_loop);
    }

    fn exiting(&mut self, event_loop: &ActiveEventLoop) {
        self.exiting_impl(event_loop);
    }
}

impl App {
    /// The fallible half of `resumed` - everything here can fail, and a failure surfaces as a
    /// clear message + non-zero exit rather than a panic (see `App::fatal_error`).
    fn try_resume(&mut self, event_loop: &ActiveEventLoop) -> anyhow::Result<()> {
        use anyhow::Context as _;

        let [win_w, win_h] = self.state.pending_window_size.take().unwrap_or([1280.0, 800.0]);
        let window_attributes = Window::default_attributes()
            .with_title("VTube Studio (Linux)")
            .with_inner_size(winit::dpi::LogicalSize::new(win_w, win_h));
        let window = event_loop
            .create_window(window_attributes)
            .context("creating the application window")?;

        let vulkan = VulkanBase::new(&window)
            .context("initializing Vulkan (need a Vulkan-capable GPU + driver and a graphical session)")?;

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        let renderer = Renderer::with_default_allocator(
            vulkan.instance(),
            vulkan.physical_device(),
            vulkan.device().clone(),
            RenderMode::RenderPass(vulkan.render_pass()),
            Options {
                in_flight_frames: 2,
                srgb_framebuffer: false,
                ..Default::default()
            },
        )
        .context("creating the egui Vulkan renderer")?;

        let mut scene = Scene3dRenderer::new(
            vulkan.instance(),
            vulkan.physical_device(),
            vulkan.device(),
            vulkan.queue(),
            vulkan.queue_family_index(),
        )
        .context("initializing the 3D avatar renderer")?;

        // Prefer the avatar from the last session (if its file still exists), then the bundled
        // default, then the procedural placeholder.
        let startup_avatar = self
            .state
            .startup_avatar_path
            .take()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_AVATAR_PATH));
        match vts_vrm::load(&startup_avatar) {
            Ok(model) => {
                self.state.avatar_name = model.name.clone();
                self.state.avatar_status = format!("loaded {}", startup_avatar.display());
                if let Err(e) = scene.load_model(&model) {
                    log::error!("failed to upload startup avatar: {e:#}");
                    self.state.avatar_status = format!("failed to upload avatar: {e:#}");
                } else {
                    capture_thumbnail(&mut scene, &startup_avatar);
                }
                self.state.avatar_path = Some(startup_avatar);
            }
            Err(e) => {
                log::info!("no avatar at {} ({e:#}), using placeholder", startup_avatar.display());
                let model = vts_vrm::placeholder();
                self.state.avatar_name = model.name.clone();
                self.state.avatar_status = "placeholder (drop a .vrm at assets/default_avatar.vrm to change the default)".to_string();
                self.state.avatar_path = None;
                if let Err(e) = scene.load_model(&model) {
                    log::error!("failed to upload placeholder avatar: {e:#}");
                }
            }
        }

        theme::apply(&egui_ctx, self.state.theme);
        self.state.applied_theme = Some(self.state.theme);

        // Matches egui-ash-renderer's own (private) texture descriptor set layout exactly: one
        // combined-image-sampler binding, fragment stage. Vulkan pipeline-layout compatibility
        // only requires identically-defined layouts, not the same handle, so a separately
        // created layout with the same shape is fine to hand to `add_user_texture`.
        let avatar_descriptor_set_layout = unsafe {
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            vulkan
                .device()
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .context("creating the avatar descriptor set layout")?
        };
        let avatar_descriptor_pool = unsafe {
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 1,
            }];
            vulkan
                .device()
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default().pool_sizes(&sizes).max_sets(1),
                    None,
                )
                .context("creating the avatar descriptor pool")?
        };
        let avatar_descriptor_set = unsafe {
            let layouts = [avatar_descriptor_set_layout];
            vulkan
                .device()
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(avatar_descriptor_pool)
                        .set_layouts(&layouts),
                )
                .context("allocating the avatar descriptor set")?[0]
        };

        self.gfx = Some(GraphicsState {
            window,
            vulkan,
            scene,
            egui_ctx,
            egui_state,
            renderer,
            avatar_descriptor_set_layout,
            avatar_descriptor_pool,
            avatar_descriptor_set,
            avatar_texture_id: None,
            avatar_seen_generation: 0,
        });
        Ok(())
    }

    fn window_event_impl(&mut self, event_loop: &ActiveEventLoop, window_id: WindowId, event: WindowEvent) {
        let Some(gfx) = self.gfx.as_mut() else {
            return;
        };
        if window_id != gfx.window.id() {
            return;
        }

        // Deliberately NOT calling window.request_redraw() here on response.repaint: the app
        // already redraws continuously at a paced ~60Hz via about_to_wait (see TARGET_FRAME_TIME),
        // which picks up any input-driven UI change on the next tick anyway. Calling
        // request_redraw() unconditionally on every repaint-worthy event bypassed that pacing
        // entirely and, on this dev machine's X11 session, fed back into >1000fps (each redraw's
        // own presentation apparently triggers more "needs repaint" events) until swapchain
        // resource limits kicked in - so keep this path passive.
        let response = gfx.egui_state.on_window_event(&gfx.window, &event);
        if response.consumed {
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    if let Err(e) = gfx.vulkan.recreate_swapchain(&gfx.window) {
                        log::error!("failed to recreate swapchain on resize: {e:#}");
                    } else if let Err(e) = gfx
                        .renderer
                        .set_render_mode(RenderMode::RenderPass(gfx.vulkan.render_pass()))
                    {
                        log::error!("failed to rebuild egui pipeline after resize: {e:#}");
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.redraw();
                if self.should_quit {
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait_impl(&mut self, event_loop: &ActiveEventLoop) {
        if self.should_quit {
            event_loop.exit();
            return;
        }
        let Some(gfx) = &self.gfx else {
            return;
        };

        let now = Instant::now();
        let elapsed = now.duration_since(self.last_frame);
        if elapsed >= TARGET_FRAME_TIME {
            self.last_frame = now;
            gfx.window.request_redraw();
            event_loop.set_control_flow(ControlFlow::WaitUntil(now + TARGET_FRAME_TIME));
        } else {
            event_loop.set_control_flow(ControlFlow::WaitUntil(self.last_frame + TARGET_FRAME_TIME));
        }
    }

    fn exiting_impl(&mut self, _event_loop: &ActiveEventLoop) {
        // Write any pending settings now rather than waiting out the debounce we'll never reach.
        let window_size = self.gfx.as_ref().map(|gfx| {
            let logical = gfx.window.inner_size().to_logical::<f32>(gfx.window.scale_factor());
            [logical.width, logical.height]
        });
        let snapshot = self.state.to_config(window_size.unwrap_or(self.state.last_persisted.window_size));
        self.state.persister.flush(&snapshot);
    }
}

fn main() -> Result<()> {
    use anyhow::Context as _;
    env_logger::init();

    let event_loop = EventLoop::new()
        .context("creating the winit event loop (is a display / graphical session available?)")?;
    event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now()));

    let mut app = App::new();
    event_loop.run_app(&mut app)?;

    if let Some(err) = app.fatal_error {
        eprintln!("\nVTube Studio could not start:\n  {err:#}\n");
        eprintln!(
            "This usually means no Vulkan-capable GPU/driver is available, or the app is running \
             outside a graphical session. Try `vulkaninfo` to check your Vulkan setup."
        );
        std::process::exit(1);
    }

    Ok(())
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
mod thumbnail_tests {
    use super::{thumbnail_path_for, THUMBNAIL_DIR};
    use std::path::Path;

    #[test]
    fn thumbnail_path_is_a_sibling_png_in_the_hidden_dir() {
        let p = thumbnail_path_for(Path::new("models/avatars/My Model.vrm"));
        assert_eq!(p, Path::new(THUMBNAIL_DIR).join("My Model.png"));
    }

    #[test]
    fn odd_paths_still_produce_something() {
        assert_eq!(
            thumbnail_path_for(Path::new("/tmp/x.glb")),
            Path::new(THUMBNAIL_DIR).join("x.png")
        );
        assert_eq!(
            thumbnail_path_for(Path::new("noext")),
            Path::new(THUMBNAIL_DIR).join("noext.png")
        );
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

#[cfg(test)]
mod avatar_library_tests {
    use super::import_into_dir;
    use std::path::PathBuf;

    /// A fresh scratch directory per test (never the real `AVATAR_LIBRARY_DIR`), removed on drop
    /// so repeated/parallel test runs don't interfere with each other or leave files behind.
    struct ScratchDir(PathBuf);
    impl ScratchDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("vts_avatar_library_test_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            Self(dir)
        }
    }
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn import_copies_a_new_file_into_the_library() {
        let scratch = ScratchDir::new("copy");
        let src_dir = std::env::temp_dir().join(format!("vts_avatar_library_src_copy_{}", std::process::id()));
        std::fs::create_dir_all(&src_dir).unwrap();
        let source = src_dir.join("model.vrm");
        std::fs::write(&source, b"fake vrm bytes").unwrap();

        let dest = import_into_dir(&source, &scratch.0).unwrap();
        assert_eq!(dest, scratch.0.join("model.vrm"));
        assert_eq!(std::fs::read(&dest).unwrap(), b"fake vrm bytes");

        let _ = std::fs::remove_dir_all(&src_dir);
    }

    #[test]
    fn reimporting_a_file_already_in_the_library_does_not_copy_it_again() {
        let scratch = ScratchDir::new("reuse");
        std::fs::create_dir_all(&scratch.0).unwrap();
        let already_there = scratch.0.join("model.vrm");
        std::fs::write(&already_there, b"fake vrm bytes").unwrap();

        let dest = import_into_dir(&already_there, &scratch.0).unwrap();
        assert_eq!(dest, already_there);
    }

    #[test]
    fn a_different_file_with_the_same_name_gets_a_numbered_suffix_not_overwritten() {
        let scratch = ScratchDir::new("collision");
        std::fs::create_dir_all(&scratch.0).unwrap();
        std::fs::write(scratch.0.join("model.vrm"), b"original bytes").unwrap();

        let src_dir = std::env::temp_dir().join(format!("vts_avatar_library_src_collision_{}", std::process::id()));
        std::fs::create_dir_all(&src_dir).unwrap();
        let source = src_dir.join("model.vrm");
        std::fs::write(&source, b"different bytes").unwrap();

        let dest = import_into_dir(&source, &scratch.0).unwrap();
        assert_eq!(dest, scratch.0.join("model (1).vrm"));
        assert_eq!(std::fs::read(scratch.0.join("model.vrm")).unwrap(), b"original bytes");
        assert_eq!(std::fs::read(&dest).unwrap(), b"different bytes");

        let _ = std::fs::remove_dir_all(&src_dir);
    }

    #[test]
    fn scan_finds_only_model_files_and_ignores_everything_else() {
        let scratch = ScratchDir::new("scan");
        std::fs::create_dir_all(&scratch.0).unwrap();
        std::fs::write(scratch.0.join("a.vrm"), b"x").unwrap();
        std::fs::write(scratch.0.join("b.glb"), b"x").unwrap();
        std::fs::write(scratch.0.join("readme.txt"), b"not a model").unwrap();

        let found: Vec<_> = super::scan_avatar_library_in(&scratch.0)
            .iter()
            .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .collect();
        assert_eq!(found, vec!["a.vrm".to_string(), "b.glb".to_string()]);
    }
}
