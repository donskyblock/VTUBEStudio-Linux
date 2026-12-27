//! CPU-side compositing for the virtual camera output: resize the background layer and the
//! avatar's (transparent-background) render to a common output size, then alpha-blend the avatar
//! over the background. Deliberately simple (nearest-neighbor resize, straight-alpha "over"
//! blend) - this feeds a webcam-replacement stream, not a mastering pipeline, and staying on the
//! CPU avoids adding a whole new GPU render pass just for this one opt-in feature.

/// One RGBA8 image buffer with its dimensions, borrowed - the caller (`vts-app`) already has
/// these bytes in hand each frame (the background from whichever source is active, the avatar
/// from `Scene3dRenderer::read_pixels`), this just avoids re-stating width/height/rgba as three
/// separate parameters everywhere.
pub struct RgbaImage<'a> {
    pub width: usize,
    pub height: usize,
    pub rgba: &'a [u8],
}

/// Nearest-neighbor resize to `dst_w`x`dst_h`. Returns a zeroed (transparent black) buffer if
/// `src` is degenerate (zero width/height) rather than panicking - callers may call this before
/// any background/avatar frame has actually arrived yet.
pub fn resize_nearest(src: &RgbaImage, dst_w: usize, dst_h: usize) -> Vec<u8> {
    resize_region(src, (0, 0, src.width, src.height), dst_w, dst_h)
}

/// The largest centred region of a `src_w`x`src_h` image with the shape of `dst_w`x`dst_h`, as
/// `(x, y, width, height)`: "cover" fitting, so an image is cropped rather than squashed.
pub fn cover_region(src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> (usize, usize, usize, usize) {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return (0, 0, src_w, src_h);
    }
    let (w, h) = if src_w * dst_h > src_h * dst_w {
        ((src_h * dst_w / dst_h).max(1), src_h)
    } else {
        (src_w, (src_w * dst_h / dst_w).max(1))
    };
    ((src_w - w) / 2, (src_h - h) / 2, w, h)
}

fn resize_region(
    src: &RgbaImage,
    (rx, ry, rw, rh): (usize, usize, usize, usize),
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * 4];
    if src.width == 0 || src.height == 0 || dst_w == 0 || dst_h == 0 {
        return out;
    }
    for y in 0..dst_h {
        let sy = ry + (y * rh) / dst_h;
        for x in 0..dst_w {
            let sx = rx + (x * rw) / dst_w;
            let si = (sy * src.width + sx) * 4;
            let di = (y * dst_w + x) * 4;
            out[di..di + 4].copy_from_slice(&src.rgba[si..si + 4]);
        }
    }
    out
}

/// Alpha-composites `fg` (straight, un-premultiplied alpha) over `bg` (treated as fully opaque -
/// every background source in this app always fills every pixel) using the standard "over"
/// operator, in place into `bg`. Both buffers must already be `width`x`height`x4 bytes.
pub fn composite_over(bg: &mut [u8], fg: &[u8], width: usize, height: usize) {
    debug_assert_eq!(bg.len(), width * height * 4);
    debug_assert_eq!(fg.len(), width * height * 4);
    for (bg_px, fg_px) in bg.chunks_exact_mut(4).zip(fg.chunks_exact(4)) {
        let a = fg_px[3] as f32 / 255.0;
        if a <= 0.0 {
            continue;
        }
        for c in 0..3 {
            bg_px[c] = (fg_px[c] as f32 * a + bg_px[c] as f32 * (1.0 - a)).round() as u8;
        }
        bg_px[3] = 255; // output is always opaque - it's a camera feed, not a PNG.
    }
}

/// Resizes both layers to `out_w`x`out_h` and composites the avatar over the background (cropped
/// to fit, never stretched; the avatar is already rendered at the output's shape),
/// returning one opaque RGBA8 buffer ready to hand to `VirtualCameraWriter::write_frame`.
pub fn composite_frame(background: &RgbaImage, avatar: &RgbaImage, out_w: usize, out_h: usize) -> Vec<u8> {
    let region = cover_region(background.width, background.height, out_w, out_h);
    let mut out = resize_region(background, region, out_w, out_h);
    let avatar_resized = resize_nearest(avatar, out_w, out_h);
    composite_over(&mut out, &avatar_resized, out_w, out_h);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cover_region_crops_the_long_side_and_stays_centred() {
        assert_eq!(cover_region(1600, 900, 1280, 720), (0, 0, 1600, 900));
        assert_eq!(cover_region(1000, 1000, 1280, 720), (0, 219, 1000, 562));
        assert_eq!(cover_region(2000, 500, 1280, 720), (556, 0, 888, 500));
        assert_eq!(cover_region(0, 10, 1280, 720), (0, 0, 0, 10));
    }

    #[test]
    fn a_tall_background_is_cropped_not_squashed() {
        // Red, green, blue rows; a 1x1 output must come from the middle one.
        let src = [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255];
        let bg = RgbaImage { width: 1, height: 3, rgba: &src };
        let clear = [0u8; 4];
        let avatar = RgbaImage { width: 1, height: 1, rgba: &clear };
        assert_eq!(composite_frame(&bg, &avatar, 1, 1), vec![0, 255, 0, 255]);
    }

    #[test]
    fn resize_nearest_upsamples_a_single_pixel_to_fill_the_target() {
        let src = [10, 20, 30, 255];
        let img = RgbaImage { width: 1, height: 1, rgba: &src };
        let out = resize_nearest(&img, 2, 2);
        for px in out.chunks_exact(4) {
            assert_eq!(px, &[10, 20, 30, 255]);
        }
    }

    #[test]
    fn resize_nearest_handles_degenerate_source_without_panicking() {
        let img = RgbaImage { width: 0, height: 0, rgba: &[] };
        let out = resize_nearest(&img, 4, 4);
        assert_eq!(out.len(), 4 * 4 * 4);
        assert!(out.iter().all(|&b| b == 0));
    }

    #[test]
    fn composite_over_is_a_no_op_for_fully_transparent_foreground() {
        let mut bg = vec![100, 150, 200, 255];
        let fg = [0, 0, 0, 0];
        composite_over(&mut bg, &fg, 1, 1);
        assert_eq!(bg, vec![100, 150, 200, 255]);
    }

    #[test]
    fn composite_over_fully_replaces_for_opaque_foreground() {
        let mut bg = vec![100, 150, 200, 255];
        let fg = [10, 20, 30, 255];
        composite_over(&mut bg, &fg, 1, 1);
        assert_eq!(bg, vec![10, 20, 30, 255]);
    }

    #[test]
    fn composite_over_blends_partial_alpha() {
        let mut bg = vec![0, 0, 0, 255];
        let fg = [200, 200, 200, 128]; // ~50% alpha
        composite_over(&mut bg, &fg, 1, 1);
        // 200 * (128/255) + 0 * (1 - 128/255) ~= 100
        assert!((bg[0] as i32 - 100).abs() <= 2);
        assert_eq!(bg[3], 255);
    }

    #[test]
    fn composite_frame_end_to_end_at_a_different_output_size() {
        let bg_px = [50, 50, 50, 255];
        let background = RgbaImage { width: 1, height: 1, rgba: &bg_px };
        let fg_px = [200, 0, 0, 255];
        let avatar = RgbaImage { width: 1, height: 1, rgba: &fg_px };
        let out = composite_frame(&background, &avatar, 4, 3);
        assert_eq!(out.len(), 4 * 3 * 4);
        for px in out.chunks_exact(4) {
            assert_eq!(px, &[200, 0, 0, 255]);
        }
    }
}
