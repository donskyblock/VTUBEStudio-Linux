use std::time::Instant;

fn main() {
    env_logger::init();
    let path = std::env::args().nth(1).expect("usage: decode_check <file>");
    let player = vts_media::BackgroundPlayer::new(&path).expect("open background");

    let start = Instant::now();
    let mut frame_count = 0usize;
    let mut last_dims = (0usize, 0usize);
    while start.elapsed().as_secs_f64() < 4.0 {
        if let Some(frame) = player.try_recv() {
            frame_count += 1;
            last_dims = (frame.width, frame.height);
            assert_eq!(frame.rgba.len(), frame.width * frame.height * 4);
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    println!("decoded {frame_count} frames in ~4s, last size {last_dims:?}");
    assert!(frame_count > 0, "expected at least one decoded frame");
}
