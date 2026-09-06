use std::time::{Duration, Instant};

fn main() {
    env_logger::init();

    let root = vts_tracking::find_workspace_root();
    println!("workspace root resolved to: {}", root.display());

    let devices = vts_tracking::list_devices().expect("enumerate cameras");
    let Some(device) = devices.first() else {
        println!("no camera devices available, skipping test");
        return;
    };
    println!("using camera: {}", device.name);

    let capture = vts_tracking::CaptureHandle::start(device.index.clone()).expect("start capture");
    let tracker = vts_tracking::PoseTracker::start(&root).expect("start pose tracker");

    let start = Instant::now();
    let mut frames_submitted = 0usize;
    let mut samples_seen = 0usize;
    let mut people_detected = 0usize;
    let mut last_sample: Option<vts_tracking::PoseTrackingSample> = None;
    let mut bone_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();

    while start.elapsed() < Duration::from_secs(8) {
        if let Some(frame) = capture.try_recv() {
            tracker.submit_frame(&frame);
            frames_submitted += 1;
        }
        if let Some(sample) = tracker.try_recv() {
            samples_seen += 1;
            if sample.landmarks.is_some() {
                people_detected += 1;
                let pose = sample.to_avatar_pose();
                for bone in pose.bones.keys() {
                    *bone_counts.entry(format!("{bone:?}")).or_insert(0) += 1;
                }
                last_sample = Some(sample);
            }
        }
        std::thread::sleep(Duration::from_millis(15));
    }

    println!("frames submitted: {frames_submitted}");
    println!("tracking samples received: {samples_seen}");
    println!("samples with a detected person: {people_detected}");
    println!("bone estimates produced across the run: {bone_counts:?}");

    if let Some(sample) = last_sample {
        let pose = sample.to_avatar_pose();
        println!("last frame's estimated bone rotations:");
        for (bone, rot) in &pose.bones {
            let (axis, angle) = rot.to_axis_angle();
            println!("  {bone:?}: angle={:.1} deg, axis={axis:?}", angle.to_degrees());
        }
    } else {
        println!("no person was detected in this run (no one in front of the camera?)");
    }

    assert!(frames_submitted > 0, "expected to submit at least one camera frame");
    assert!(samples_seen > 0, "expected at least one tracking sample back from the worker");

    drop(tracker);
    drop(capture);
    println!("pose tracker stopped cleanly");
}
