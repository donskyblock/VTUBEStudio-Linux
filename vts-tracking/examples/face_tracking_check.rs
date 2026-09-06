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
    let tracker = vts_tracking::FaceTracker::start(&root).expect("start face tracker");

    let start = Instant::now();
    let mut frames_submitted = 0usize;
    let mut samples_seen = 0usize;
    let mut faces_detected = 0usize;
    let mut last_sample: Option<vts_tracking::FaceTrackingSample> = None;

    while start.elapsed() < Duration::from_secs(8) {
        if let Some(frame) = capture.try_recv() {
            tracker.submit_frame(&frame);
            frames_submitted += 1;
        }
        if let Some(sample) = tracker.try_recv() {
            samples_seen += 1;
            if !sample.blendshapes.is_empty() {
                faces_detected += 1;
                last_sample = Some(sample);
            }
        }
        std::thread::sleep(Duration::from_millis(15));
    }

    println!("frames submitted: {frames_submitted}");
    println!("tracking samples received: {samples_seen}");
    println!("samples with a detected face: {faces_detected}");

    if let Some(sample) = last_sample {
        let mut top: Vec<_> = sample.blendshapes.iter().collect();
        top.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
        println!("top blendshapes from the last detected face:");
        for (name, score) in top.iter().take(8) {
            println!("  {name}: {score:.3}");
        }
        println!("head matrix: {:#?}", sample.head_matrix);
    } else {
        println!("no face was detected in this run (no one in front of the camera?)");
    }

    assert!(frames_submitted > 0, "expected to submit at least one camera frame");
    assert!(samples_seen > 0, "expected at least one tracking sample back from the worker");

    drop(tracker);
    drop(capture);
    println!("face tracker stopped cleanly");
}
