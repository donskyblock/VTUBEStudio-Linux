//! Visual check for the idle/preset poses in vts_vrm::presets: renders the default avatar in
//! each preset and saves a PNG per preset for manual inspection (arms should visibly swing to
//! the correct side/direction, not mirror backwards or into the torso).
use ash::vk;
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

    const W: u32 = 600;
    const H: u32 = 800;
    for (name, make) in vts_vrm::presets::ALL {
        scene.set_pose(make(&model.skeleton));
        scene.render(W, H)?;
        let pixels = scene.read_pixels()?;
        let path = format!("/tmp/idle_pose_{}.png", name.to_lowercase().replace(' ', "_"));
        image::RgbaImage::from_raw(W, H, pixels.rgba.clone()).unwrap().save(&path)?;
        println!("saved {path}");
    }

    unsafe {
        drop(scene);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
    Ok(())
}
