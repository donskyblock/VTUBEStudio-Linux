use anyhow::Result;
use egui_ash_renderer::allocator::DefaultAllocator;
use egui_ash_renderer::{Options, RenderMode, Renderer};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use vts_render::ash::vk;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

use vts_render::{BackdropStyle, Scene3dRenderer, VulkanBase, GRADIENT_PRESETS, SOLID_PRESETS};

const CLEAR_COLOR: [f32; 4] = [0.05, 0.05, 0.08, 1.0];
const TARGET_FRAME_TIME: Duration = Duration::from_nanos(1_000_000_000 / 60);
/// Path the app checks at startup for a user-supplied default avatar (see
/// project_asset_sourcing_limits memory: a real bundled sample VRM can't be safely
/// auto-downloaded, so this is a documented drop-in convention instead).
const DEFAULT_AVATAR_PATH: &str = "assets/default_avatar.vrm";

#[derive(Clone, Copy, PartialEq)]
enum BackgroundMode {
    File,
    Backdrop,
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

    background_mode: BackgroundMode,
    background: Option<vts_media::BackgroundPlayer>,
    background_texture: Option<egui::TextureHandle>,
    background_path: Option<PathBuf>,
    backdrop_style: BackdropStyle,
    backdrop_texture: Option<egui::TextureHandle>,
    backdrop_cache_key: Option<(BackdropStyle, usize, usize)>,

    avatar_texture_id: Option<egui::TextureId>,
    avatar_display_size: egui::Vec2,
    avatar_name: String,
    avatar_status: String,
    pending_avatar_action: Option<AvatarAction>,

    fps: f32,
    last_redraw: Option<Instant>,
}

enum AvatarAction {
    LoadFile(PathBuf),
    ResetPlaceholder,
}

impl Default for AppState {
    fn default() -> Self {
        let devices = vts_tracking::list_devices().unwrap_or_default();
        Self {
            devices,
            selected_device: 0,
            capture: None,
            camera_texture: None,
            camera_status: "stopped".to_string(),
            background_mode: BackgroundMode::Backdrop,
            background: None,
            background_texture: None,
            background_path: None,
            backdrop_style: BackdropStyle::Solid(SOLID_PRESETS[2].1),
            backdrop_texture: None,
            backdrop_cache_key: None,
            avatar_texture_id: None,
            avatar_display_size: egui::Vec2::ZERO,
            avatar_name: "(none)".to_string(),
            avatar_status: "loading default avatar...".to_string(),
            pending_avatar_action: None,
            fps: 0.0,
            last_redraw: None,
        }
    }
}

struct App {
    gfx: Option<GraphicsState>,
    state: AppState,
    last_frame: Instant,
}

impl App {
    fn new() -> Self {
        Self {
            gfx: None,
            state: AppState::default(),
            last_frame: Instant::now(),
        }
    }

    fn redraw(&mut self) {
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
            let image = vts_render::rgba_to_color_image(canvas_size.width as usize, canvas_size.height as usize, &rgba);
            match &mut self.state.backdrop_texture {
                Some(handle) => handle.set(image, egui::TextureOptions::LINEAR),
                None => {
                    self.state.backdrop_texture =
                        Some(gfx.egui_ctx.load_texture("backdrop", image, egui::TextureOptions::LINEAR))
                }
            }
            self.state.backdrop_cache_key = Some(cache_key);
        }

        // The avatar's offscreen render target is sampled directly on the GPU (see
        // Scene3dRenderer::render's doc comment) - full window resolution is fine since there's
        // no CPU readback/reupload cost tied to it anymore.
        match gfx.scene.render(canvas_size.width, canvas_size.height) {
            Ok(()) => {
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
            }
            Err(e) => log::error!("avatar render failed: {e:#}"),
        }

        // Pull the latest decoded frames (if any) and push them into egui's texture manager.
        if let Some(player) = &self.state.background
            && let Some(frame) = player.try_recv() {
                let image = vts_render::rgba_to_color_image(frame.width, frame.height, &frame.rgba);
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
            }
        if let Some(capture) = &self.state.capture
            && let Some(frame) = capture.try_recv() {
                let image = vts_render::rgba_to_color_image(frame.width, frame.height, &frame.rgba);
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

        let raw_input = gfx.egui_state.take_egui_input(&gfx.window);
        let state = &mut self.state;
        let mut full_output = gfx.egui_ctx.run_ui(raw_input, |ui| build_ui(ui, state));

        if let Some(action) = state.pending_avatar_action.take() {
            match action {
                AvatarAction::LoadFile(path) => match vts_vrm::load(&path) {
                    Ok(model) => {
                        state.avatar_name = model.name.clone();
                        state.avatar_status = format!("loaded {}", path.display());
                        if let Err(e) = gfx.scene.load_model(&model) {
                            state.avatar_status = format!("failed to upload {}: {e:#}", path.display());
                            log::error!("avatar upload failed: {e:#}");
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
                    if let Err(e) = gfx.scene.load_model(&model) {
                        log::error!("failed to load placeholder avatar: {e:#}");
                    }
                }
            }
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
                    log::error!("egui set_texture failed: {e:#}");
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
                    log::error!("egui cmd_draw failed: {e:#}");
                }

                match gfx.vulkan.end_frame(frame) {
                    Ok(true) => need_recreate = true,
                    Ok(false) => {}
                    Err(e) => log::error!("end_frame failed: {e:#}"),
                }
            }
            Ok(None) => need_recreate = true,
            Err(e) => log::error!("begin_frame failed: {e:#}"),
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
                log::error!("failed to recreate swapchain: {e:#}");
            } else if let Err(e) = gfx
                .renderer
                .set_render_mode(RenderMode::RenderPass(gfx.vulkan.render_pass()))
            {
                log::error!("failed to rebuild egui pipeline after resize: {e:#}");
            }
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
                        egui::RichText::new("No background loaded - use Controls > Choose Background...")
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

    egui::Window::new("Controls").show(ui, |ui| {
        ui.label(format!("{:.0} fps", state.fps));
        ui.separator();

        ui.heading("Background");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut state.background_mode, BackgroundMode::Backdrop, "Backdrop");
            ui.selectable_value(&mut state.background_mode, BackgroundMode::File, "Video/GIF file");
        });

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
        ui.heading("Avatar");
        ui.label(format!("Loaded: {}", state.avatar_name));
        ui.label(&state.avatar_status);
        ui.horizontal(|ui| {
            if ui.button("Load VRM Model...").clicked()
                && let Some(path) = rfd::FileDialog::new().add_filter("VRM", &["vrm", "glb", "gltf"]).pick_file()
            {
                state.pending_avatar_action = Some(AvatarAction::LoadFile(path));
            }
            if ui.button("Reset to Placeholder").clicked() {
                state.pending_avatar_action = Some(AvatarAction::ResetPlaceholder);
            }
        });

        ui.separator();
        ui.heading("Face Tracking (webcam)");

        if state.devices.is_empty() {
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

            ui.horizontal(|ui| {
                let running = state.capture.is_some();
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
                        }
                } else if ui.button("Stop").clicked() {
                    state.capture = None;
                    state.camera_status = "stopped".to_string();
                }
                ui.label(&state.camera_status);
            });

            if let Some(texture) = &state.camera_texture {
                let image = egui::Image::new(texture).fit_to_exact_size(egui::vec2(240.0, 180.0));
                ui.add(image);
            }
        }
    });
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }

        let window_attributes = Window::default_attributes()
            .with_title("VTube Studio Alternative (dev skeleton)")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 800.0));
        let window = event_loop
            .create_window(window_attributes)
            .expect("failed to create window");

        let vulkan = VulkanBase::new(&window).expect("failed to initialize Vulkan");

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
        .expect("failed to create egui Vulkan renderer");

        let mut scene = Scene3dRenderer::new(
            vulkan.instance(),
            vulkan.physical_device(),
            vulkan.device(),
            vulkan.queue(),
            vulkan.queue_family_index(),
        )
        .expect("failed to initialize 3D avatar renderer");

        match vts_vrm::load(DEFAULT_AVATAR_PATH) {
            Ok(model) => {
                self.state.avatar_name = model.name.clone();
                self.state.avatar_status = format!("loaded {DEFAULT_AVATAR_PATH}");
                if let Err(e) = scene.load_model(&model) {
                    log::error!("failed to upload default avatar: {e:#}");
                    self.state.avatar_status = format!("failed to upload default avatar: {e:#}");
                }
            }
            Err(e) => {
                log::info!(
                    "no default avatar at {DEFAULT_AVATAR_PATH} ({e:#}), using placeholder"
                );
                let model = vts_vrm::placeholder();
                self.state.avatar_name = model.name.clone();
                self.state.avatar_status = "placeholder (drop a .vrm at assets/default_avatar.vrm to change the default)".to_string();
                if let Err(e) = scene.load_model(&model) {
                    log::error!("failed to upload placeholder avatar: {e:#}");
                }
            }
        }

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
                .expect("failed to create avatar descriptor set layout")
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
                .expect("failed to create avatar descriptor pool")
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
                .expect("failed to allocate avatar descriptor set")[0]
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
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, window_id: WindowId, event: WindowEvent) {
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
            WindowEvent::RedrawRequested => self.redraw(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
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
}

fn main() -> Result<()> {
    env_logger::init();

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now()));

    let mut app = App::new();
    event_loop.run_app(&mut app)?;

    Ok(())
}
