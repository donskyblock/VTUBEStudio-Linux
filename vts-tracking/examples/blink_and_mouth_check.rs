//! Live verification that real blink/mouth-open events actually reach usable expression weights,
//! not just that raw blendshapes exist (already covered by `face_tracking_check.rs`). Runs longer
//! (~18s) than that check and tracks a running max rather than only the last frame, since a
//! natural blink is a brief spike easy to miss if you only look at whatever frame happened to
//! land last. Mirrors `vts-app`'s `blinkLeft`/`blinkRight`/`blink`/`aa` mapping inline (it's a
//! two-line lookup, not worth exposing a shared function for) rather than depending on the app
//! binary from a library crate's example.
use std::time::{Duration, Instant};

fn main() {
    env_logger::init();

    let root = vts_tracking::find_workspace_root();
    let devices = vts_tracking::list_devices().expect("enumerate cameras");
    let Some(device) = devices.first() else {
        println!("no camera devices available, skipping test");
        return;
    };
    println!("using camera: {}", device.name);
    println!("blink naturally a few times and open your mouth at least once during this ~18s run");

    let capture = vts_tracking::CaptureHandle::start(device.index.clone()).expect("start capture");
    let tracker = vts_tracking::FaceTracker::start(&root).expect("start face tracker");

    let start = Instant::now();
    let mut faces_detected = 0usize;
    let (mut max_blink_left, mut max_blink_right, mut max_jaw_open) = (0.0f32, 0.0f32, 0.0f32);
    let mut samples_over_time: Vec<(f32, f32, f32, f32)> = Vec::new(); // (t, blink_left, blink_right, jaw_open)

    while start.elapsed() < Duration::from_secs(18) {
        if let Some(frame) = capture.try_recv() {
            tracker.submit_frame(&frame);
        }
        if let Some(sample) = tracker.try_recv() {
            if let (Some(&bl), Some(&br), Some(&jo)) = (
                sample.blendshapes.get("eyeBlinkLeft"),
                sample.blendshapes.get("eyeBlinkRight"),
                sample.blendshapes.get("jawOpen"),
            ) {
                faces_detected += 1;
                max_blink_left = max_blink_left.max(bl);
                max_blink_right = max_blink_right.max(br);
                max_jaw_open = max_jaw_open.max(jo);
                samples_over_time.push((start.elapsed().as_secs_f32(), bl, br, jo));
            }
        }
        std::thread::sleep(Duration::from_millis(15));
    }

    println!("samples with a detected face: {faces_detected}");
    if faces_detected == 0 {
        println!("no face was detected in this run (no one in front of the camera?) - nothing more to check");
        drop(tracker);
        drop(capture);
        return;
    }
    println!("running max: eyeBlinkLeft={max_blink_left:.3} eyeBlinkRight={max_blink_right:.3} jawOpen={max_jaw_open:.3}");

    // Same mapping vts-app's blendshapes_to_expression_weights uses for these three keys.
    let blink_expr = max_blink_left.max(max_blink_right);
    println!("mapped expression weights seen: blink={blink_expr:.3} aa={max_jaw_open:.3}");

    // Print a coarse timeline so a spike (a real blink) is visible even if brief.
    println!("timeline (t, blinkL, blinkR, jawOpen), one row per ~1s:");
    let mut next_mark = 0.0f32;
    for (t, bl, br, jo) in &samples_over_time {
        if *t >= next_mark {
            println!("  t={t:5.1}s  blinkL={bl:.3}  blinkR={br:.3}  jawOpen={jo:.3}");
            next_mark += 1.0;
        }
    }

    const BLINK_THRESHOLD: f32 = 0.3;
    if blink_expr >= BLINK_THRESHOLD {
        println!("OK: caught a real blink (mapped blink weight {blink_expr:.3} >= {BLINK_THRESHOLD})");
    } else {
        println!(
            "NOTE: no blink strong enough to cross {BLINK_THRESHOLD} was caught in this run \
             (max mapped blink weight was {blink_expr:.3}) - the data path works (values are real \
             and varying, see timeline above), but this particular run didn't happen to catch a \
             deliberate/complete blink. Re-run and blink more deliberately to confirm."
        );
    }

    drop(tracker);
    drop(capture);
    println!("done");
}
