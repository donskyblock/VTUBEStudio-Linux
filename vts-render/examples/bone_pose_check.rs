//! Headless verification that head-bone posing is real per-bone skinning, not whole-model
//! rotation: renders the default avatar in bind pose and again with a large head-yaw pose delta,
//! then diffs the two images. A working bone rig should show large differences concentrated in
//! the head region and near-zero differences in the body/legs region.
use ash::vk;
use glam::Quat;
use std::collections::HashMap;
use vts_render::Scene3dRenderer;
use vts_vrm::{AvatarPose, HumanoidBone};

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
    println!("loaded {} ({} bones mapped)", model.name, model.skeleton.humanoid_bones.len());
    scene.load_model(&model)?;

    const W: u32 = 600;
    const H: u32 = 800;

    scene.set_pose(AvatarPose::default());
    scene.render(W, H)?;
    let bind = scene.read_pixels()?;

    let mut bones = HashMap::new();
    bones.insert(HumanoidBone::Head, Quat::from_rotation_y(0.9));
    scene.set_pose(AvatarPose { bones });
    scene.render(W, H)?;
    let turned = scene.read_pixels()?;

    image::RgbaImage::from_raw(W, H, bind.rgba.clone()).unwrap().save("/tmp/bone_check_bind.png")?;
    image::RgbaImage::from_raw(W, H, turned.rgba.clone()).unwrap().save("/tmp/bone_check_turned.png")?;

    // Row-band difference: sum of abs pixel diff per horizontal band, top to bottom.
    let bands = 10;
    let band_h = H as usize / bands;
    for b in 0..bands {
        let mut diff: u64 = 0;
        for y in (b * band_h)..((b + 1) * band_h) {
            for x in 0..W as usize {
                let i = (y * W as usize + x) * 4;
                for c in 0..4 {
                    diff += (bind.rgba[i + c] as i64 - turned.rgba[i + c] as i64).unsigned_abs();
                }
            }
        }
        println!("band {b} (y {}..{}): total abs diff = {diff}", b * band_h, (b + 1) * band_h);
    }

    unsafe {
        drop(scene);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
    Ok(())
}
