//! Headless verification that expression (morph target) blending is real and spatially isolated:
//! renders the default avatar with no expression, with `blink` at full weight, and with `aa`
//! (mouth open) at full weight, then diffs each against the neutral render. A working
//! implementation should show blink's difference concentrated higher up the head (eyes) than aa's
//! (mouth), and both differences should be near-zero outside the head entirely - same technique
//! as `bone_pose_check.rs`, at finer band resolution so eyes vs. mouth can be told apart.
use ash::vk;
use std::collections::HashMap;
use vts_render::Scene3dRenderer;

fn band_diffs(a: &vts_render::RenderedAvatar, b: &vts_render::RenderedAvatar, bands: usize) -> Vec<u64> {
    let (w, h) = (a.width, a.height);
    let band_h = h / bands;
    (0..bands)
        .map(|band| {
            let mut diff: u64 = 0;
            for y in (band * band_h)..((band + 1) * band_h) {
                for x in 0..w {
                    let i = (y * w + x) * 4;
                    for c in 0..4 {
                        diff += (a.rgba[i + c] as i64 - b.rgba[i + c] as i64).unsigned_abs();
                    }
                }
            }
            diff
        })
        .collect()
}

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
    println!("loaded {} ({} expressions available)", model.name, model.expressions.len());
    assert!(model.expressions.contains_key("blink"), "test model should define blink");
    assert!(model.expressions.contains_key("aa"), "test model should define aa (mouth open)");
    scene.load_model(&model)?;

    const W: u32 = 600;
    const H: u32 = 800;
    const BANDS: usize = 40;

    scene.set_expression_weights(HashMap::new());
    scene.render(W, H)?;
    let neutral = scene.read_pixels()?;

    scene.set_expression_weights(HashMap::from([("blink".to_string(), 1.0)]));
    scene.render(W, H)?;
    let blinking = scene.read_pixels()?;

    scene.set_expression_weights(HashMap::from([("aa".to_string(), 1.0)]));
    scene.render(W, H)?;
    let mouth_open = scene.read_pixels()?;

    let band_h = H as usize / BANDS;
    let blink_bands = band_diffs(&neutral, &blinking, BANDS);
    let mouth_bands = band_diffs(&neutral, &mouth_open, BANDS);

    let blink_total: u64 = blink_bands.iter().sum();
    let mouth_total: u64 = mouth_bands.iter().sum();
    assert!(blink_total > 0, "blink at full weight produced no pixel difference at all");
    assert!(mouth_total > 0, "aa at full weight produced no pixel difference at all");

    let peak_band = |bands: &[u64]| bands.iter().enumerate().max_by_key(|&(_, &d)| d).map(|(i, _)| i).unwrap();
    let blink_peak = peak_band(&blink_bands);
    let mouth_peak = peak_band(&mouth_bands);

    for b in 0..BANDS {
        println!(
            "band {b:2} (y {:4}..{:4}): blink diff = {:8}   aa diff = {:8}",
            b * band_h,
            (b + 1) * band_h,
            blink_bands[b],
            mouth_bands[b]
        );
    }
    println!("blink peaks at band {blink_peak}, aa peaks at band {mouth_peak}");
    assert!(
        blink_peak < mouth_peak,
        "expected blink's peak difference higher up the head (lower band index) than aa's mouth-open peak"
    );

    // Whole-body isolation, same bar as bone_pose_check: everything comfortably below both
    // features' peak bands should show ~zero difference, confirming expressions don't perturb the
    // rest of the mesh. The +3-band margin avoids clipping into the mouth's own peak band itself.
    let safe_body_start = blink_peak.max(mouth_peak) + 3;
    let body_bands = safe_body_start..BANDS;
    let blink_body: u64 = body_bands.clone().map(|b| blink_bands[b]).sum();
    let mouth_body: u64 = body_bands.map(|b| mouth_bands[b]).sum();
    println!("body-region (bands 8..{BANDS}) diff: blink = {blink_body}, aa = {mouth_body}");
    assert_eq!(blink_body, 0, "blink should not touch anything outside the head");
    assert_eq!(mouth_body, 0, "aa should not touch anything outside the head");

    println!("OK: expression blending is real, spatially isolated to the head, and blink/aa affect distinguishable regions");

    unsafe {
        drop(scene);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
    Ok(())
}
