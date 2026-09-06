//! Measures the real per-frame cost of the virtual-camera readback path, to confirm the fix for
//! the "why is it running at 8fps" report: the old code called `render()` then a *separate*
//! `read_pixels()` every frame (a second full command-buffer-submit-and-wait), which is exactly
//! the same cost profile `render()`'s own doc comment already flagged as capping the app at
//! 28fps in an earlier, different regression. `render_with_readback` folds both into one
//! submission. This times both paths back to back on real hardware.
use ash::vk;
use std::time::Instant;
use vts_render::Scene3dRenderer;

fn main() -> anyhow::Result<()> {
    env_logger::init();
    let entry = unsafe { ash::Entry::load()? };
    let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app_info), None)? };
    let physical_devices = unsafe { instance.enumerate_physical_devices()? };
    let (physical_device, queue_family_index) = physical_devices
        .iter()
        .find_map(|&pd| {
            let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS)).map(|i| (pd, i as u32))
        })
        .expect("no graphics-capable Vulkan device found");
    let queue_priorities = [1.0f32];
    let queue_infos = [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family_index).queue_priorities(&queue_priorities)];
    let device = unsafe { instance.create_device(physical_device, &vk::DeviceCreateInfo::default().queue_create_infos(&queue_infos), None)? };
    let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

    let mut scene = Scene3dRenderer::new(&instance, physical_device, &device, queue, queue_family_index)?;
    let model = vts_vrm::load("assets/default_avatar.vrm")?;
    scene.load_model(&model)?;

    const W: u32 = 1280;
    const H: u32 = 720;
    const N: u32 = 120;

    // Warm up (first call pays one-time resize/allocation cost).
    scene.render(W, H)?;

    let start = Instant::now();
    for _ in 0..N {
        scene.render(W, H)?;
    }
    let plain = start.elapsed();
    println!(
        "render() only:              {:>7.2} ms/frame  ({:.1} fps)",
        plain.as_secs_f64() * 1000.0 / N as f64,
        N as f64 / plain.as_secs_f64()
    );

    let start = Instant::now();
    for _ in 0..N {
        let _ = scene.render_with_readback(W, H)?;
    }
    let combined = start.elapsed();
    println!(
        "render_with_readback():     {:>7.2} ms/frame  ({:.1} fps)",
        combined.as_secs_f64() * 1000.0 / N as f64,
        N as f64 / combined.as_secs_f64()
    );

    let start = Instant::now();
    for _ in 0..N {
        scene.render(W, H)?;
        let _ = scene.read_pixels()?;
    }
    let old_way = start.elapsed();
    println!(
        "render() + read_pixels():   {:>7.2} ms/frame  ({:.1} fps)  <- old (buggy) vcam path",
        old_way.as_secs_f64() * 1000.0 / N as f64,
        N as f64 / old_way.as_secs_f64()
    );

    Ok(())
}
