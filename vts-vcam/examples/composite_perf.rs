use std::time::Instant;
use vts_vcam::compositor::{composite_frame, RgbaImage};
fn main() {
    let bg = vec![50u8; 1280*720*4];
    let avatar = vec![100u8; 1280*720*4];
    let bg_img = RgbaImage { width: 1280, height: 720, rgba: &bg };
    let avatar_img = RgbaImage { width: 1280, height: 720, rgba: &avatar };
    let n = 60;
    let start = Instant::now();
    for _ in 0..n {
        let _ = composite_frame(&bg_img, &avatar_img, 1280, 720);
    }
    let elapsed = start.elapsed();
    println!("composite_frame(): {:.2} ms/frame ({:.1} fps) over {n} frames", elapsed.as_secs_f64()*1000.0/n as f64, n as f64/elapsed.as_secs_f64());
}
