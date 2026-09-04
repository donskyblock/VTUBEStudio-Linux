use std::time::{Duration, Instant};

fn main() {
    env_logger::init();

    let devices = vts_tracking::list_devices().expect("enumerate cameras");
    println!("found {} camera device(s):", devices.len());
    for d in &devices {
        println!("  - {:?}: {}", d.index, d.name);
    }
    let Some(device) = devices.first() else {
        println!("no camera devices available, skipping capture test");
        return;
    };

    for round in 1..=2 {
        println!("round {round}: starting capture on {}", device.name);
        let capture =
            vts_tracking::CaptureHandle::start(device.index.clone()).expect("start capture");

        let start = Instant::now();
        let mut frame_count = 0usize;
        let mut last_dims = (0usize, 0usize);
        while start.elapsed() < Duration::from_secs(3) {
            if let Some(frame) = capture.try_recv() {
                frame_count += 1;
                last_dims = (frame.width, frame.height);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        println!("  received {frame_count} frames, last size {last_dims:?}");
        assert!(frame_count > 0, "expected at least one camera frame");
        drop(capture);
        println!("  stopped cleanly");
    }
    println!("start/stop/restart cycle succeeded without device-busy errors");
}
