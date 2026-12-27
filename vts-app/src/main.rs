use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::Result;
use egui_ash_renderer::allocator::DefaultAllocator;
use egui_ash_renderer::{Options, RenderMode, Renderer};
use vts_render::ash::vk;
use vts_render::{Scene3dRenderer, VulkanBase};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

mod calibration;
#[cfg(feature = "capture")]
mod capture;
mod config;
mod drive;
mod library;
mod state;
mod theme;
mod ui;

use library::{capture_thumbnail, DEFAULT_AVATAR_PATH};
use state::AppState;

const CLEAR_COLOR: [f32; 4] = [0.07, 0.05, 0.11, 1.0];
const TARGET_FRAME_TIME: Duration = Duration::from_nanos(1_000_000_000 / 60);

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

impl GraphicsState {
    /// Points egui's "user texture" at the avatar's current render target, which is recreated
    /// whenever its size changes.
    fn register_avatar_texture(&mut self) {
        let Some(view) = self.scene.color_view() else {
            return;
        };
        if self.avatar_texture_id.is_none() || self.avatar_seen_generation != self.scene.generation() {
            let image_info = [vk::DescriptorImageInfo {
                sampler: self.scene.sampler(),
                image_view: view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(self.avatar_descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&image_info);
            unsafe { self.vulkan.device().update_descriptor_sets(&[write], &[]) };
            self.avatar_seen_generation = self.scene.generation();
        }
        if self.avatar_texture_id.is_none() {
            self.avatar_texture_id = Some(self.renderer.add_user_texture(self.avatar_descriptor_set));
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
        let mut dt = 1.0 / 60.0;
        if let Some(last) = self.state.last_redraw {
            dt = now.duration_since(last).as_secs_f32().max(1e-6);
            let instant_fps = 1.0 / dt;
            self.state.fps = if self.state.fps == 0.0 {
                instant_fps
            } else {
                self.state.fps * 0.9 + instant_fps * 0.1
            };
            self.state.fps_history.push_back(self.state.fps);
            if self.state.fps_history.len() > 240 {
                self.state.fps_history.pop_front();
            }
        }
        self.state.last_redraw = Some(now);

        // Cleared to `false` by any GPU failure this frame; drives `render_stall` at the end.
        let mut gpu_ok = true;
        let loud = self.render_stall < 3; // stop the per-frame error spam once a stall sets in

        let state = &mut self.state;
        drive::pull_inputs(state, &gfx.egui_ctx);
        state.ease_framing(dt.min(0.1));
        let elapsed = state.started_at.elapsed().as_secs_f32();
        drive::drive_avatar(state, &mut gfx.scene, elapsed);

        // The avatar's offscreen render target is sampled directly on the GPU, so its size costs
        // no CPU copy - unless the virtual camera is on. Then `render_with_readback` folds the
        // copy into the same GPU submission (a separate `read_pixels` would cost a second full
        // submit-and-wait per frame, which used to cap the whole app around 8fps).
        let [width, height] = state.render_px;
        let render_result = if state.vcam.is_some() {
            gfx.scene.render_with_readback(width, height).map(Some)
        } else {
            gfx.scene.render(width, height).map(|()| None)
        };
        match render_result {
            Ok(readback) => {
                gfx.register_avatar_texture();
                self.state.avatar_texture_id = gfx.avatar_texture_id;
                if let Some(avatar) = readback {
                    let frame = drive::compose_output(&self.state, &avatar);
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

        if self.state.applied_theme != Some(self.state.theme) {
            theme::apply(&gfx.egui_ctx, self.state.theme);
            self.state.applied_theme = Some(self.state.theme);
        }

        let raw_input = gfx.egui_state.take_egui_input(&gfx.window);
        let state = &mut self.state;
        let previous_stage = state.stage_px;
        let mut full_output = gfx.egui_ctx.run_ui(raw_input, |ui| ui::build(ui, state));
        state.settle_render_size(previous_stage);
        drive::apply_pending(state, &mut gfx.scene, &gfx.egui_ctx);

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

        let [win_w, win_h] = self.state.pending_window_size.take().unwrap_or([1440.0, 860.0]);
        let window_attributes = Window::default_attributes()
            .with_title("VTube Studio (Linux)")
            .with_inner_size(winit::dpi::LogicalSize::new(win_w, win_h))
            .with_min_inner_size(winit::dpi::LogicalSize::new(980.0, 600.0));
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

        theme::install_fonts(&egui_ctx);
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

    #[cfg(feature = "capture")]
    if std::env::args().nth(1).as_deref() == Some("--capture") {
        return capture::run();
    }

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
