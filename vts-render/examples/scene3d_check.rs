//! Headless check for the offscreen 3D avatar renderer: no window/surface at all, just an
//! instance + device, so it can run without touching any display. Renders a few frames (to let
//! the idle spin animation move) and dumps the last one to a PNG for visual inspection.

use ash::vk;
use std::path::PathBuf;
use vts_render::Scene3dRenderer;

fn main() -> anyhow::Result<()> {
    env_logger::init();

    let entry = unsafe { ash::Entry::load()? };
    let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = unsafe { entry.create_instance(&instance_info, None)? };

    let physical_devices = unsafe { instance.enumerate_physical_devices()? };
    let (physical_device, queue_family_index) = physical_devices
        .iter()
        .find_map(|&pd| {
            let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .map(|i| (pd, i as u32))
        })
        .expect("no graphics-capable Vulkan device found");

    let queue_priorities = [1.0f32];
    let queue_info = vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family_index)
        .queue_priorities(&queue_priorities);
    let queue_infos = [queue_info];
    let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_infos);
    let device = unsafe { instance.create_device(physical_device, &device_info, None)? };
    let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

    let mut scene = Scene3dRenderer::new(&instance, physical_device, &device, queue, queue_family_index)?;

    let path = std::env::args().nth(1);
    let model = match path {
        Some(p) => vts_vrm::load(&p)?,
        None => vts_vrm::placeholder(),
    };
    println!("loaded model: {} ({} primitives)", model.name, model.primitives.len());
    scene.load_model(&model)?;

    let mut last = None;
    for i in 0..5 {
        scene.render(800, 1000)?;
        let frame = scene.read_pixels()?;
        println!("frame {i}: {}x{}", frame.width, frame.height);
        last = Some(frame);
    }

    let frame = last.unwrap();
    let out_path = PathBuf::from(std::env::var("SCENE3D_OUT").unwrap_or_else(|_| "/tmp/scene3d_check.png".to_string()));
    image::RgbaImage::from_raw(frame.width as u32, frame.height as u32, frame.rgba)
        .expect("frame buffer size mismatch")
        .save(&out_path)?;
    println!("wrote {}", out_path.display());

    unsafe {
        drop(scene);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
    Ok(())
}
