//! `vts-app --capture <script.json> <out-dir>`, behind the `capture` feature: runs the real UI and
//! renderer offscreen, one scripted frame at a time, and writes a PNG per frame. No window, webcam
//! or v4l2loopback device needed, and the same script always gives the same pictures.
//!
//! The script is `{"size": [w, h], "scale": 1.5, "fps": 60, "theme": "dark", "mode": "ui",
//! "frames": [...]}`. Sizes are in points. `mode` is `ui` for the whole window or `avatar` for just
//! the avatar on transparency. Each frame is an object whose fields stick until changed: `pointer`
//! `[x, y]`, `down`, `tab`, `panel`, `tracking`, `live`, `head` `[yaw, pitch, roll]` in degrees,
//! `shapes` `{name: 0-1}`, `framing` `[zoom, x, y]`, `backdrop` (preset name), `pose`. `scroll`,
//! `key`, `text` and `save` (default true) apply to that frame only.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context as _, Result};
use egui_ash_renderer::{Options, RenderMode, Renderer};
use glam::{EulerRot, Mat4, Quat};
use serde_json::Value;
use vts_render::ash::{self, vk};
use vts_render::{BackdropStyle, Framing, Scene3dRenderer, GRADIENT_PRESETS, SOLID_PRESETS};

use crate::config::ThemeChoice;
use crate::state::{AppState, UiTab};
use crate::{drive, library, theme, ui};

const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

pub fn run() -> Result<()> {
    let mut args = std::env::args().skip(2);
    let usage = "usage: vts-app --capture <script.json> <out-dir>";
    let script = args.next().context(usage)?;
    let out = PathBuf::from(args.next().context(usage)?);
    std::fs::create_dir_all(&out)?;
    let script: Value = serde_json::from_slice(&std::fs::read(&script)?).context("reading the script")?;
    Capture::new(&script)?.play(&script, &out)
}

fn floats<const N: usize>(v: &Value) -> Option<[f32; N]> {
    let v: Vec<f32> = v.as_array()?.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect();
    v.try_into().ok()
}

struct Capture {
    _entry: ash::Entry,
    _instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    image: vk::Image,
    pixels: *const u8,
    buffer: vk::Buffer,
    extent: vk::Extent2D,
    avatar_set: vk::DescriptorSet,
    scene: Scene3dRenderer,
    renderer: Renderer<egui_ash_renderer::allocator::DefaultAllocator>,
    ctx: egui::Context,
    state: AppState,
    scale: f32,
}

impl Capture {
    fn new(script: &Value) -> Result<Self> {
        let scale = script["scale"].as_f64().unwrap_or(1.0) as f32;
        let [w, h] = floats::<2>(&script["size"]).unwrap_or([1440.0, 860.0]);
        let extent = vk::Extent2D { width: (w * scale).round() as u32, height: (h * scale).round() as u32 };

        // Lives until the process exits, so nothing here is torn down by hand.
        let entry = unsafe { ash::Entry::load()? };
        let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let instance = unsafe {
            entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app_info), None)?
        };
        let (physical, family) = unsafe { instance.enumerate_physical_devices()? }
            .into_iter()
            .find_map(|pd| {
                let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
                let i = families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))?;
                Some((pd, i as u32))
            })
            .context("no Vulkan device with a graphics queue")?;
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
        let device = unsafe {
            instance.create_device(physical, &vk::DeviceCreateInfo::default().queue_create_infos(&queues), None)?
        };
        let queue = unsafe { device.get_device_queue(family, 0) };
        let pool = unsafe {
            let flags = vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER;
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(flags),
                None,
            )?
        };
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0]
        };

        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let find = |bits: u32, want: vk::MemoryPropertyFlags| {
            (0..memory.memory_type_count)
                .find(|&i| {
                    bits & (1 << i) != 0 && memory.memory_types[i as usize].property_flags.contains(want)
                })
                .ok_or_else(|| anyhow!("no suitable memory type"))
        };
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(FORMAT)
                    .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC),
                None,
            )?
        };
        let bytes = extent.width as u64 * extent.height as u64 * 4;
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::TRANSFER_DST),
                None,
            )?
        };
        let pixels = unsafe {
            let need = device.get_image_memory_requirements(image);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(need.size)
                .memory_type_index(find(need.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?);
            device.bind_image_memory(image, device.allocate_memory(&info, None)?, 0)?;
            let need = device.get_buffer_memory_requirements(buffer);
            let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let cached = host | vk::MemoryPropertyFlags::HOST_CACHED;
            let kind = find(need.memory_type_bits, cached).or_else(|_| find(need.memory_type_bits, host))?;
            let info = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(kind);
            let mem = device.allocate_memory(&info, None)?;
            device.bind_buffer_memory(buffer, mem, 0)?;
            device.map_memory(mem, 0, bytes, vk::MemoryMapFlags::empty())? as *const u8
        };
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(FORMAT)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        level_count: 1,
                        layer_count: 1,
                        ..Default::default()
                    }),
                None,
            )?
        };
        let render_pass = unsafe {
            let attachments = [vk::AttachmentDescription::default()
                .format(FORMAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
            let color = [vk::AttachmentReference::default().layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
            let subpasses = [vk::SubpassDescription::default().color_attachments(&color)];
            let dependencies = [vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses)
                    .dependencies(&dependencies),
                None,
            )?
        };
        let framebuffer = unsafe {
            device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&[view])
                    .width(extent.width)
                    .height(extent.height)
                    .layers(1),
                None,
            )?
        };
        // Same shape as the layout egui-ash-renderer uses for its own textures; see main.rs.
        let avatar_set = unsafe {
            let kind = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(kind)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let layouts = [device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?];
            let sizes = [vk::DescriptorPoolSize { ty: kind, descriptor_count: 1 }];
            let pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().pool_sizes(&sizes).max_sets(1),
                None,
            )?;
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts),
            )?[0]
        };

        let renderer = Renderer::with_default_allocator(
            &instance,
            physical,
            device.clone(),
            RenderMode::RenderPass(render_pass),
            Options { in_flight_frames: 1, srgb_framebuffer: false, ..Default::default() },
        )?;
        let mut scene = Scene3dRenderer::new(&instance, physical, &device, queue, family)?;
        let mut state = AppState { fps: 60.0, ..Default::default() };
        // Stand-ins, so pictures never show the machine they were made on.
        state.devices.truncate(1);
        if let Some(device) = state.devices.first_mut() {
            device.name = "HD Webcam".into();
        }
        state.fps_history = (0..240).map(|i| 60.0 + (i as f32 * 0.7).sin() * 0.8).collect();
        let path = PathBuf::from(library::DEFAULT_AVATAR_PATH);
        match vts_vrm::load(&path) {
            Ok(model) => {
                state.avatar_name = model.name.clone();
                state.avatar_status = format!("loaded {}", path.display());
                scene.load_model(&model)?;
                library::capture_thumbnail(&mut scene, &path);
                state.avatar_path = Some(path);
            }
            Err(e) => {
                log::warn!("no default avatar ({e:#}), using the placeholder");
                scene.load_model(&vts_vrm::placeholder())?;
            }
        }
        state.theme = match script["theme"].as_str() {
            Some("light") => ThemeChoice::Light,
            _ => ThemeChoice::Dark,
        };
        let ctx = egui::Context::default();
        theme::install_fonts(&ctx);
        theme::apply(&ctx, state.theme);
        Ok(Self {
            _entry: entry,
            _instance: instance,
            device,
            queue,
            pool,
            cmd,
            render_pass,
            framebuffer,
            image,
            pixels,
            buffer,
            extent,
            avatar_set,
            scene,
            renderer,
            ctx,
            state,
            scale,
        })
    }

    fn play(mut self, script: &Value, out: &Path) -> Result<()> {
        let fps = script["fps"].as_f64().unwrap_or(60.0);
        let avatar_only = script["mode"].as_str() == Some("avatar");
        let frames = script["frames"].as_array().context("the script has no frames")?;
        // PNG encoding is the slow part, so it runs on every core.
        std::thread::scope(|scope| -> Result<()> {
            let (send, receive) = std::sync::mpsc::sync_channel::<(PathBuf, u32, u32, Vec<u8>)>(16);
            let receive = std::sync::Arc::new(std::sync::Mutex::new(receive));
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8) {
                let receive = receive.clone();
                scope.spawn(move || {
                    loop {
                        let job = receive.lock().unwrap().recv();
                        let Ok((path, w, h, rgba)) = job else { break };
                        if let Err(e) = write_png(&path, w, h, &rgba) {
                            log::error!("couldn't write {}: {e:#}", path.display());
                        }
                    }
                });
            }
            for (i, frame) in frames.iter().enumerate() {
                let time = i as f64 / fps;
                let raw = self.read_frame(frame, time, 1.0 / fps as f32)?;
                self.state.ease_framing(1.0 / fps as f32);
                if self.state.applied_theme != Some(self.state.theme) {
                    theme::apply(&self.ctx, self.state.theme);
                    self.state.applied_theme = Some(self.state.theme);
                }
                drive::pull_inputs(&mut self.state, &self.ctx);
                drive::drive_avatar(&mut self.state, &mut self.scene, time as f32 + 2.0);
                let path = out.join(format!("{i:05}.png"));
                let save = frame["save"].as_bool().unwrap_or(true);
                if avatar_only {
                    let mut shot = self.scene.render_with_readback(self.extent.width, self.extent.height)?;
                    // Antialiased edges come out blended with transparent black; undo that, so the
                    // picture sits cleanly on any background.
                    for px in shot.rgba.chunks_exact_mut(4) {
                        if let a @ 1..=254 = px[3] as u32 {
                            px[..3].iter_mut().for_each(|c| *c = (*c as u32 * 255 / a).min(255) as u8);
                        }
                    }
                    if save {
                        send.send((path, shot.width as u32, shot.height as u32, shot.rgba))?;
                    }
                } else {
                    let rgba = self.draw_ui(raw)?;
                    if save {
                        send.send((path, self.extent.width, self.extent.height, rgba))?;
                    }
                }
            }
            drop(send);
            Ok(())
        })?;
        unsafe { self.device.device_wait_idle()? };
        // The renderers would otherwise outlive the device they were made from.
        std::process::exit(0);
    }

    fn read_frame(&mut self, frame: &Value, time: f64, dt: f32) -> Result<egui::RawInput> {
        let state = &mut self.state;
        let mut events = Vec::new();
        let modifiers = egui::Modifiers::NONE;
        let pointer_id = egui::Id::new("capture-pointer");
        let mut pointer: egui::Pos2 = self.ctx.data(|d| d.get_temp(pointer_id)).unwrap_or(egui::pos2(-50.0, -50.0));
        if let Some([x, y]) = floats(&frame["pointer"]) {
            pointer = egui::pos2(x, y);
            self.ctx.data_mut(|d| d.insert_temp(pointer_id, pointer));
            events.push(egui::Event::PointerMoved(pointer));
        }
        if let Some(pressed) = frame["down"].as_bool() {
            let button = egui::PointerButton::Primary;
            events.push(egui::Event::PointerButton { pos: pointer, button, pressed, modifiers });
        }
        if let Some(y) = frame["scroll"].as_f64() {
            events.push(egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, y as f32),
                phase: egui::TouchPhase::Move,
                modifiers,
            });
        }
        if let Some(text) = frame["text"].as_str() {
            events.push(egui::Event::Text(text.to_owned()));
        }
        if let Some(key) = frame["key"].as_str().and_then(egui::Key::from_name) {
            for pressed in [true, false] {
                events.push(egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers });
            }
        }
        if let Some(tab) = frame["tab"].as_str() {
            state.ui_tab = match tab {
                "avatar" => UiTab::Avatar,
                "scene" => UiTab::Scene,
                "tracking" => UiTab::Tracking,
                "output" => UiTab::Output,
                "status" => UiTab::Status,
                other => return Err(anyhow!("no tab called {other}")),
            };
        }
        if let Some(open) = frame["panel"].as_bool() {
            state.panel_open = open;
        }
        if let Some(on) = frame["live"].as_bool() {
            state.demo.live = on;
        }
        if let Some(on) = frame["tracking"].as_bool() {
            state.demo.tracking = on;
            state.last_face_sample = on.then(Default::default);
        }
        if let Some(name) = frame["backdrop"].as_str() {
            let solid = SOLID_PRESETS.iter().find(|p| p.0 == name).map(|p| BackdropStyle::Solid(p.1));
            let gradient = GRADIENT_PRESETS
                .iter()
                .find(|p| p.0 == name)
                .map(|p| BackdropStyle::Gradient { from: p.1, to: p.2, angle_deg: p.3 });
            state.backdrop_style = solid.or(gradient).ok_or_else(|| anyhow!("no backdrop called {name}"))?;
        }
        if let Some(pose) = frame["pose"].as_u64() {
            state.pose_preset = pose as usize;
        }
        if let Some([zoom, x, y]) = floats(&frame["framing"]) {
            state.framing_target = Framing { zoom, x, y };
            state.framing = state.framing_target;
        }
        if let Some(sample) = &mut state.last_face_sample {
            if let Some([yaw, pitch, roll]) = floats(&frame["head"]).map(|a: [f32; 3]| a.map(f32::to_radians)) {
                // The webcam source mirrors yaw and roll, so feed it what a camera would see.
                let raw = Mat4::from_quat(Quat::from_euler(EulerRot::YXZ, -yaw, pitch, -roll));
                sample.head_matrix = Some(raw.transpose().to_cols_array_2d());
            }
            if let Some(shapes) = frame["shapes"].as_object() {
                sample.blendshapes =
                    shapes.iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap_or(0.0) as f32)).collect();
            }
        }
        let size = egui::vec2(self.extent.width as f32, self.extent.height as f32) / self.scale;
        let mut raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            max_texture_side: Some(8192),
            time: Some(time),
            predicted_dt: dt,
            events,
            ..Default::default()
        };
        raw.viewports.entry(egui::ViewportId::ROOT).or_default().native_pixels_per_point = Some(self.scale);
        Ok(raw)
    }

    fn draw_ui(&mut self, raw: egui::RawInput) -> Result<Vec<u8>> {
        let state = &mut self.state;
        let [width, height] = state.render_px;
        let before = self.scene.generation();
        self.scene.render(width, height)?;
        if state.avatar_texture_id.is_none() || self.scene.generation() != before {
            let info = [vk::DescriptorImageInfo {
                sampler: self.scene.sampler(),
                image_view: self.scene.color_view().context("no avatar image")?,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(self.avatar_set)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&info);
            unsafe { self.device.update_descriptor_sets(&[write], &[]) };
        }
        if state.avatar_texture_id.is_none() {
            state.avatar_texture_id = Some(self.renderer.add_user_texture(self.avatar_set));
        }

        let stage = state.stage_px;
        let mut output = self.ctx.run_ui(raw, |ui| ui::build(ui, state));
        // Always render at the size it's shown, even while "live": nothing is being sent.
        if stage == state.stage_px {
            state.render_px = stage;
        }
        drive::apply_pending(state, &mut self.scene, &self.ctx);
        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                self.renderer.set_texture(self.queue, self.pool, *id, delta)?;
            }
        }
        let primitives = self.ctx.tessellate(output.shapes, output.pixels_per_point);

        let (device, cmd) = (&self.device, self.cmd);
        unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let clear = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
            let begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.render_pass)
                .framebuffer(self.framebuffer)
                .render_area(self.extent.into())
                .clear_values(&clear);
            device.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
        }
        self.renderer.cmd_draw(cmd, self.extent, output.pixels_per_point, &primitives)?;
        unsafe {
            device.cmd_end_render_pass(cmd);
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    layer_count: 1,
                    ..Default::default()
                })
                .image_extent(vk::Extent3D { width: self.extent.width, height: self.extent.height, depth: 1 });
            let layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            device.cmd_copy_image_to_buffer(cmd, self.image, layout, self.buffer, &[region]);
            device.end_command_buffer(cmd)?;
            device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null())?;
            device.queue_wait_idle(self.queue)?;
        }
        for id in &output.textures_delta.free {
            self.renderer.free_texture(*id)?;
        }
        output.textures_delta.clear();
        let len = self.extent.width as usize * self.extent.height as usize * 4;
        // Safe: the buffer is mapped for the life of the process and the GPU is idle.
        Ok(unsafe { std::slice::from_raw_parts(self.pixels, len) }.to_vec())
    }
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::ImageEncoder as _;
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    PngEncoder::new_with_quality(file, CompressionType::Fast, FilterType::Sub).write_image(
        rgba,
        width,
        height,
        image::ExtendedColorType::Rgba8,
    )?;
    Ok(())
}
