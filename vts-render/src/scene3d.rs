//! Offscreen 3D avatar renderer: a small forward pass (perspective camera, vertex-shader
//! skinning, one textured mesh per primitive) rendered to a CPU-readable RGBA buffer each frame
//! so `vts-app` can composite it into the egui scene exactly like the background/camera
//! textures. Synchronous (submit + wait) by design - the avatar mesh is small, and this keeps
//! the code simple; revisit if profiling ever shows it's the bottleneck.

use anyhow::{anyhow, Result};
use ash::vk;
use glam::{Mat4, Vec3};
use std::time::Instant;

const VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scene3d.vert.spv"));
const FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scene3d.frag.spv"));
const COLOR_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    size: vk::DeviceSize,
}

struct Image {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

struct GpuTexture {
    image: Image,
    sampler: vk::Sampler,
}

struct GpuPrimitive {
    vertex_buffer: Buffer,
    index_buffer: Buffer,
    index_count: u32,
    joint_buffer: Buffer,
    ubo_buffer: Buffer,
    descriptor_set: vk::DescriptorSet,
    node_transform: Mat4,
}

struct GpuModel {
    textures: Vec<GpuTexture>,
    primitives: Vec<GpuPrimitive>,
    descriptor_pool: vk::DescriptorPool,
    center: Vec3,
    height: f32,
    facing_fix: Mat4,
    name: String,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SceneUbo {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
}

pub struct RenderedAvatar {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

pub struct Scene3dRenderer {
    device: ash::Device,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,

    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,

    extent: vk::Extent2D,
    color_image: Option<Image>,
    depth_image: Option<Image>,
    framebuffer: vk::Framebuffer,
    readback: Option<Buffer>,
    /// The sampler used both for the live GPU-resident "sample the color target directly" path
    /// (`color_view`/`sampler`) and, incidentally, for `read_pixels`'s debug CPU copy.
    sampler: vk::Sampler,
    /// Bumped every time `resize` actually recreates the color image/view, so callers that
    /// register `color_view()` as a raw egui user-texture (see vts-app) know when they need to
    /// re-register rather than sampling a stale/destroyed image view.
    generation: u64,

    model: Option<GpuModel>,
    start_time: Instant,
}

impl Scene3dRenderer {
    pub fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        queue: vk::Queue,
        queue_family_index: u32,
    ) -> Result<Self> {
        let device = device.clone();
        let instance = instance.clone();

        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(queue_family_index),
                None,
            )?
        };
        let command_buffer = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        let fence = unsafe {
            device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )?
        };

        let render_pass = create_render_pass(&device)?;
        let descriptor_set_layout = create_descriptor_set_layout(&device)?;
        let pipeline_layout = unsafe {
            let layouts = [descriptor_set_layout];
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                None,
            )?
        };
        let pipeline = create_pipeline(&device, render_pass, pipeline_layout)?;
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(1.0),
                None,
            )?
        };

        Ok(Self {
            device,
            instance,
            physical_device,
            queue,
            command_pool,
            command_buffer,
            fence,
            render_pass,
            descriptor_set_layout,
            pipeline_layout,
            pipeline,
            extent: vk::Extent2D { width: 0, height: 0 },
            color_image: None,
            depth_image: None,
            framebuffer: vk::Framebuffer::null(),
            readback: None,
            sampler,
            generation: 0,
            model: None,
            start_time: Instant::now(),
        })
    }

    pub fn model_name(&self) -> Option<&str> {
        self.model.as_ref().map(|m| m.name.as_str())
    }

    /// The color render target's current image view, valid for direct GPU sampling (its layout
    /// after `render()` is `SHADER_READ_ONLY_OPTIMAL`) - `None` before the first `render()` call.
    pub fn color_view(&self) -> Option<vk::ImageView> {
        self.color_image.as_ref().map(|i| i.view)
    }

    pub fn sampler(&self) -> vk::Sampler {
        self.sampler
    }

    /// Bumps whenever the color image/view is recreated (canvas resize) - compare against a
    /// cached value to know when a previously-registered user-texture descriptor set needs
    /// rebuilding to point at the new view.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn mem_properties(&self) -> vk::PhysicalDeviceMemoryProperties {
        unsafe { self.instance.get_physical_device_memory_properties(self.physical_device) }
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        if self.extent.width == width && self.extent.height == height {
            return Ok(());
        }
        unsafe { self.device.device_wait_idle().ok() };
        self.destroy_targets();

        let mem_props = self.mem_properties();
        let color_image = create_image(
            &self.device,
            &mem_props,
            width,
            height,
            COLOR_FORMAT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let depth_image = create_image(
            &self.device,
            &mem_props,
            width,
            height,
            DEPTH_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
        )?;

        let attachments = [color_image.view, depth_image.view];
        let framebuffer = unsafe {
            self.device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(self.render_pass)
                    .attachments(&attachments)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )?
        };

        // Prefer HOST_CACHED for the readback buffer: on discrete GPUs the plain
        // HOST_VISIBLE|HOST_COHERENT type is often uncached write-combined BAR memory, which is
        // fine for CPU->GPU uploads but disastrously slow for the CPU reads we do here (measured
        // ~8fps instead of 60 on an RTX 5060 before this fix). Fall back if no such type exists.
        let buffer_size = (width as vk::DeviceSize) * (height as vk::DeviceSize) * 4;
        let cached_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let readback = match create_buffer(&self.device, &mem_props, buffer_size, vk::BufferUsageFlags::TRANSFER_DST, cached_flags) {
            Ok(b) => {
                log::info!("scene3d: readback buffer using HOST_CACHED memory");
                b
            }
            Err(_) => {
                log::info!("scene3d: HOST_CACHED memory unavailable, falling back to HOST_COHERENT only");
                create_buffer(
                    &self.device,
                    &mem_props,
                    buffer_size,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )?
            }
        };

        self.color_image = Some(color_image);
        self.depth_image = Some(depth_image);
        self.framebuffer = framebuffer;
        self.readback = Some(readback);
        self.extent = vk::Extent2D { width, height };
        self.generation += 1;
        Ok(())
    }

    fn destroy_targets(&mut self) {
        unsafe {
            if self.framebuffer != vk::Framebuffer::null() {
                self.device.destroy_framebuffer(self.framebuffer, None);
                self.framebuffer = vk::Framebuffer::null();
            }
            if let Some(img) = self.color_image.take() {
                destroy_image(&self.device, img);
            }
            if let Some(img) = self.depth_image.take() {
                destroy_image(&self.device, img);
            }
            if let Some(buf) = self.readback.take() {
                destroy_buffer(&self.device, buf);
            }
        }
    }

    /// Replaces the currently loaded avatar (VRM file or placeholder) with a new one, uploading
    /// all GPU resources it needs. Waits for any in-flight render of the previous model first.
    pub fn load_model(&mut self, model: &vts_vrm::LoadedModel) -> Result<()> {
        unsafe { self.device.device_wait_idle().ok() };
        if let Some(old) = self.model.take() {
            self.destroy_model(old);
        }

        let mem_props = self.mem_properties();

        let mut textures = Vec::with_capacity(model.textures.len());
        for tex in &model.textures {
            textures.push(self.upload_texture(&mem_props, tex)?);
        }

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: model.primitives.len() as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: model.primitives.len() as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: model.primitives.len() as u32,
            },
        ];
        let descriptor_pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&pool_sizes)
                    .max_sets(model.primitives.len().max(1) as u32),
                None,
            )?
        };

        let mut primitives = Vec::with_capacity(model.primitives.len());
        for prim in &model.primitives {
            primitives.push(self.upload_primitive(&mem_props, prim, descriptor_pool, &textures)?);
        }

        self.model = Some(GpuModel {
            textures,
            primitives,
            descriptor_pool,
            center: model.center(),
            height: model.height(),
            facing_fix: model.facing_fix,
            name: model.name.clone(),
        });
        Ok(())
    }

    fn upload_texture(
        &self,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        tex: &vts_vrm::TextureImage,
    ) -> Result<GpuTexture> {
        let device = &self.device;
        let size = (tex.rgba.len()) as vk::DeviceSize;
        let staging = create_buffer(
            device,
            mem_props,
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe {
            std::ptr::copy_nonoverlapping(tex.rgba.as_ptr(), staging.mapped, tex.rgba.len());
        }

        let image = create_image(
            device,
            mem_props,
            tex.width,
            tex.height,
            COLOR_FORMAT,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;

        self.one_shot(|device, cmd| {
            transition_image(
                device,
                cmd,
                image.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: tex.width,
                    height: tex.height,
                    depth: 1,
                });
            unsafe {
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            transition_image(
                device,
                cmd,
                image.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
            );
        })?;

        unsafe { destroy_buffer(device, staging) };

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(1.0),
                None,
            )?
        };

        Ok(GpuTexture { image, sampler })
    }

    fn upload_primitive(
        &self,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        prim: &vts_vrm::Primitive,
        descriptor_pool: vk::DescriptorPool,
        textures: &[GpuTexture],
    ) -> Result<GpuPrimitive> {
        let device = &self.device;

        let vertex_bytes = bytemuck::cast_slice(&prim.vertices);
        let mut vertex_buffer = create_buffer(
            device,
            mem_props,
            vertex_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe { std::ptr::copy_nonoverlapping(vertex_bytes.as_ptr(), vertex_buffer.mapped, vertex_bytes.len()) };

        let index_bytes = bytemuck::cast_slice(&prim.indices);
        let index_buffer = create_buffer(
            device,
            mem_props,
            index_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::INDEX_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe { std::ptr::copy_nonoverlapping(index_bytes.as_ptr(), index_buffer.mapped, index_bytes.len()) };

        let joint_count = prim.joint_count.max(1);
        let identity_joints: Vec<[[f32; 4]; 4]> = vec![Mat4::IDENTITY.to_cols_array_2d(); joint_count];
        let joint_bytes = bytemuck::cast_slice(&identity_joints);
        let joint_buffer = create_buffer(
            device,
            mem_props,
            joint_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe { std::ptr::copy_nonoverlapping(joint_bytes.as_ptr(), joint_buffer.mapped, joint_bytes.len()) };

        let ubo_buffer = create_buffer(
            device,
            mem_props,
            std::mem::size_of::<SceneUbo>() as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        let layouts = [self.descriptor_set_layout];
        let descriptor_set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&layouts),
            )?[0]
        };

        let buffer_info_ubo = [vk::DescriptorBufferInfo {
            buffer: ubo_buffer.buffer,
            offset: 0,
            range: std::mem::size_of::<SceneUbo>() as vk::DeviceSize,
        }];
        let buffer_info_joints = [vk::DescriptorBufferInfo {
            buffer: joint_buffer.buffer,
            offset: 0,
            range: vk::WHOLE_SIZE,
        }];
        let texture = &textures[prim.texture_index];
        let image_info = [vk::DescriptorImageInfo {
            sampler: texture.sampler,
            image_view: texture.image.view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&buffer_info_ubo),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buffer_info_joints),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&image_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        vertex_buffer.size = vertex_bytes.len() as vk::DeviceSize;

        Ok(GpuPrimitive {
            vertex_buffer,
            index_buffer,
            index_count: prim.indices.len() as u32,
            joint_buffer,
            ubo_buffer,
            descriptor_set,
            node_transform: prim.node_transform,
        })
    }

    fn one_shot(&self, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        let device = &self.device;
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        unsafe {
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        f(device, cmd);
        unsafe {
            device.end_command_buffer(cmd)?;
            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            device.queue_submit(self.queue, &[submit], vk::Fence::null())?;
            device.queue_wait_idle(self.queue)?;
            device.free_command_buffers(self.command_pool, &cmds);
        }
        Ok(())
    }

    fn destroy_model(&mut self, model: GpuModel) {
        unsafe {
            for prim in model.primitives {
                destroy_buffer(&self.device, prim.vertex_buffer);
                destroy_buffer(&self.device, prim.index_buffer);
                destroy_buffer(&self.device, prim.joint_buffer);
                destroy_buffer(&self.device, prim.ubo_buffer);
            }
            for tex in model.textures {
                self.device.destroy_sampler(tex.sampler, None);
                destroy_image(&self.device, tex.image);
            }
            self.device.destroy_descriptor_pool(model.descriptor_pool, None);
        }
    }

    /// Renders the current model (or nothing, if none loaded) at `width`x`height`. Leaves the
    /// color target in `SHADER_READ_ONLY_OPTIMAL`, ready for the caller to sample directly on
    /// the GPU via `color_view()`/`sampler()` - no CPU round-trip. (An earlier version of this
    /// read every frame back to the CPU and re-uploaded it through egui's texture manager; that
    /// alone cost ~32ms/frame here, capping the whole app around 28fps. Sampling the render
    /// target directly avoids both the readback and the re-upload.)
    pub fn render(&mut self, width: u32, height: u32) -> Result<()> {
        let width = width.max(1);
        let height = height.max(1);
        self.resize(width, height)?;

        unsafe {
            self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
            self.device.reset_fences(&[self.fence])?;
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())?;
            self.device
                .begin_command_buffer(self.command_buffer, &vk::CommandBufferBeginInfo::default())?;
        }

        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 0.0] },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
            },
        ];
        unsafe {
            self.device.cmd_begin_render_pass(
                self.command_buffer,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.render_pass)
                    .framebuffer(self.framebuffer)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: self.extent })
                    .clear_values(&clear_values),
                vk::SubpassContents::INLINE,
            );
        }

        if let Some(model) = &self.model {
            let elapsed = self.start_time.elapsed().as_secs_f32();
            let spin = elapsed * 0.35;
            let center = model.center;
            let avatar_rotation = Mat4::from_translation(center)
                * Mat4::from_rotation_y(spin)
                * Mat4::from_translation(-center)
                * model.facing_fix;

            let distance = model.height * 1.35 + 0.35;
            let eye = Vec3::new(0.0, center.y, distance);
            let view = Mat4::look_at_rh(eye, Vec3::new(0.0, center.y, 0.0), Vec3::Y);
            let aspect = width as f32 / height as f32;
            let proj = Mat4::perspective_rh(45f32.to_radians(), aspect, 0.05, distance * 6.0 + 5.0);
            // Vulkan's clip-space Y is flipped relative to what glam's RH perspective assumes.
            let clip_fix = Mat4::from_cols_array(&[
                1.0, 0.0, 0.0, 0.0,
                0.0, -1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ]);
            let view_proj = clip_fix * proj * view;

            unsafe {
                self.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipeline,
                );
                let viewport = vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: width as f32,
                    height: height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                self.device.cmd_set_viewport(self.command_buffer, 0, &[viewport]);
                self.device.cmd_set_scissor(
                    self.command_buffer,
                    0,
                    &[vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: self.extent }],
                );
            }

            for prim in &model.primitives {
                let model_matrix = avatar_rotation * prim.node_transform;
                let ubo = SceneUbo {
                    view_proj: view_proj.to_cols_array_2d(),
                    model: model_matrix.to_cols_array_2d(),
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        &ubo as *const SceneUbo as *const u8,
                        prim.ubo_buffer.mapped,
                        std::mem::size_of::<SceneUbo>(),
                    );

                    self.device.cmd_bind_vertex_buffers(
                        self.command_buffer,
                        0,
                        &[prim.vertex_buffer.buffer],
                        &[0],
                    );
                    self.device.cmd_bind_index_buffer(
                        self.command_buffer,
                        prim.index_buffer.buffer,
                        0,
                        vk::IndexType::UINT32,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        self.command_buffer,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        0,
                        &[prim.descriptor_set],
                        &[],
                    );
                    self.device
                        .cmd_draw_indexed(self.command_buffer, prim.index_count, 1, 0, 0, 0);
                }
            }
        }

        unsafe {
            self.device.cmd_end_render_pass(self.command_buffer);
            self.device.end_command_buffer(self.command_buffer)?;
            let cmds = [self.command_buffer];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            self.device.queue_submit(self.queue, &[submit], self.fence)?;
            // Waiting here (rather than pipelining across frames) is what makes it safe for the
            // caller to sample color_view() immediately afterward from a different command
            // buffer/submission with no additional barrier: the write is fully complete and
            // visible before this call returns.
            self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
        }

        Ok(())
    }

    /// Debug/offline helper (used by the `scene3d_check` example, not the live app): reads the
    /// most recently rendered frame back to the CPU as straight RGBA. Does its own extra
    /// layout-transition round trip, so it's noticeably more expensive than `render()` alone -
    /// see that method's doc comment for why the live path avoids this entirely.
    pub fn read_pixels(&mut self) -> Result<RenderedAvatar> {
        let width = self.extent.width;
        let height = self.extent.height;
        let color_image = self
            .color_image
            .as_ref()
            .ok_or_else(|| anyhow!("render() must be called before read_pixels()"))?
            .image;

        self.one_shot(|device, cmd| {
            transition_image(
                device,
                cmd,
                color_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::SHADER_READ,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width, height, depth: 1 });
            unsafe {
                device.cmd_copy_image_to_buffer(
                    cmd,
                    color_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.readback.as_ref().unwrap().buffer,
                    &[region],
                );
            }
            transition_image(
                device,
                cmd,
                color_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
            );
        })?;

        let byte_len = (width as usize) * (height as usize) * 4;
        let mut rgba = vec![0u8; byte_len];
        unsafe {
            std::ptr::copy_nonoverlapping(self.readback.as_ref().unwrap().mapped, rgba.as_mut_ptr(), byte_len);
        }

        Ok(RenderedAvatar { width: width as usize, height: height as usize, rgba })
    }
}

impl Drop for Scene3dRenderer {
    fn drop(&mut self) {
        unsafe { self.device.device_wait_idle().ok() };
        if let Some(model) = self.model.take() {
            self.destroy_model(model);
        }
        self.destroy_targets();
        unsafe {
            self.device.destroy_sampler(self.sampler, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_render_pass(self.render_pass, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.command_pool, None);
        }
    }
}

fn create_render_pass(device: &ash::Device) -> Result<vk::RenderPass> {
    let color = vk::AttachmentDescription::default()
        .format(COLOR_FORMAT)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        // The live path (vts-app) samples this image directly with no CPU round-trip at all -
        // see Scene3dRenderer::color_view. `read_pixels` (used only by the headless example/
        // debug tool) does its own extra transition to TRANSFER_SRC_OPTIMAL and back.
        .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let depth = vk::AttachmentDescription::default()
        .format(DEPTH_FORMAT)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::DONT_CARE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

    let color_ref = vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    let depth_ref = vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let color_refs = [color_ref];
    let subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_refs)
        .depth_stencil_attachment(&depth_ref);

    let dependencies = [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::TOP_OF_PIPE)
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .dst_access_mask(vk::AccessFlags::SHADER_READ),
    ];

    let attachments = [color, depth];
    let subpasses = [subpass];
    Ok(unsafe {
        device.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpasses)
                .dependencies(&dependencies),
            None,
        )?
    })
}

fn create_descriptor_set_layout(device: &ash::Device) -> Result<vk::DescriptorSetLayout> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    Ok(unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )?
    })
}

fn create_shader_module(device: &ash::Device, spv: &[u8]) -> Result<vk::ShaderModule> {
    let words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?
    })
}

fn create_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    layout: vk::PipelineLayout,
) -> Result<vk::Pipeline> {
    let vert_module = create_shader_module(device, VERT_SPV)?;
    let frag_module = create_shader_module(device, FRAG_SPV)?;
    let entry = c"main";

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_module)
            .name(entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_module)
            .name(entry),
    ];

    let binding = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: std::mem::size_of::<vts_vrm::Vertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attrs = [
        vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
        vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 12 },
        vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 24 },
        vk::VertexInputAttributeDescription { location: 3, binding: 0, format: vk::Format::R32G32B32A32_UINT, offset: 32 },
        vk::VertexInputAttributeDescription { location: 4, binding: 0, format: vk::Format::R32G32B32A32_SFLOAT, offset: 48 },
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding)
        .vertex_attribute_descriptions(&attrs);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);

    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);

    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);

    let color_blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false)];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(&color_blend_attachment);

    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);

    let pipeline = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[create_info], None)
            .map_err(|(_, e)| anyhow!(e))?[0]
    };

    unsafe {
        device.destroy_shader_module(vert_module, None);
        device.destroy_shader_module(frag_module, None);
    }

    Ok(pipeline)
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Result<u32> {
    for i in 0..mem_props.memory_type_count {
        if type_bits & (1 << i) != 0
            && mem_props.memory_types[i as usize].property_flags.contains(flags)
        {
            return Ok(i);
        }
    }
    Err(anyhow!("no suitable Vulkan memory type found"))
}

fn create_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    mem_flags: vk::MemoryPropertyFlags,
) -> Result<Buffer> {
    let size = size.max(4);
    let buffer = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?
    };
    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let memory_type = find_memory_type(mem_props, requirements.memory_type_bits, mem_flags)?;
    let memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type),
            None,
        )?
    };
    unsafe { device.bind_buffer_memory(buffer, memory, 0)? };

    let mapped = if mem_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
        unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8 }
    } else {
        std::ptr::null_mut()
    };

    Ok(Buffer { buffer, memory, mapped, size: requirements.size })
}

unsafe fn destroy_buffer(device: &ash::Device, buffer: Buffer) {
    unsafe {
        if !buffer.mapped.is_null() {
            device.unmap_memory(buffer.memory);
        }
        device.destroy_buffer(buffer.buffer, None);
        device.free_memory(buffer.memory, None);
    }
}

fn create_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<Image> {
    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width, height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )?
    };
    let requirements = unsafe { device.get_image_memory_requirements(image) };
    let memory_type = find_memory_type(
        mem_props,
        requirements.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type),
            None,
        )?
    };
    unsafe { device.bind_image_memory(image, memory, 0)? };

    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )?
    };

    Ok(Image { image, memory, view })
}

unsafe fn destroy_image(device: &ash::Device, image: Image) {
    unsafe {
        device.destroy_image_view(image.view, None);
        device.destroy_image(image.image, None);
        device.free_memory(image.memory, None);
    }
}

#[allow(clippy::too_many_arguments)]
fn transition_image(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}
