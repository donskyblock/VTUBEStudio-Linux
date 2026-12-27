mod backdrop;
mod base;
mod scene3d;

pub use backdrop::{render_backdrop, BackdropStyle, GRADIENT_PRESETS, SOLID_PRESETS};
pub use base::{FrameContext, VulkanBase};
pub use scene3d::{Framing, RenderedAvatar, Scene3dRenderer};

pub use ash;
pub use egui;

/// Converts a raw RGBA8 buffer into an `egui::ColorImage` so callers (background player, camera
/// preview, image backdrop) can hand frames straight to `egui::Context::load_texture` /
/// `TextureHandle::set` without vts-app needing to know the pixel layout details.
///
/// Downscales first (nearest-neighbor - this is a one-off safety net, not something that runs
/// every frame for oversized sources) if either side exceeds `max_texture_side` (pass
/// `ctx.input(|i| i.max_texture_side)` - typically 2048 unless the backend integration reports a
/// larger real GPU limit). Without this, a user picking a large image (a real report: a 4000x2000
/// photo as a backdrop) hit an `assert!` deep inside egui's `Context::load_texture` - and because
/// that panic unwound through the Vulkan/egui-ash-renderer FFI boundary, it took down the whole
/// process with a segfault instead of a clean error message.
pub fn rgba_to_color_image(width: usize, height: usize, rgba: &[u8], max_texture_side: usize) -> egui::ColorImage {
    debug_assert_eq!(rgba.len(), width * height * 4);
    if width <= max_texture_side && height <= max_texture_side {
        return egui::ColorImage::from_rgba_unmultiplied([width, height], rgba);
    }

    let scale = (max_texture_side as f32 / width.max(height) as f32).min(1.0);
    let new_width = ((width as f32 * scale) as usize).max(1);
    let new_height = ((height as f32 * scale) as usize).max(1);
    let mut resized = vec![0u8; new_width * new_height * 4];
    for y in 0..new_height {
        let src_y = (y * height / new_height).min(height - 1);
        for x in 0..new_width {
            let src_x = (x * width / new_width).min(width - 1);
            let src_i = (src_y * width + src_x) * 4;
            let dst_i = (y * new_width + x) * 4;
            resized[dst_i..dst_i + 4].copy_from_slice(&rgba[src_i..src_i + 4]);
        }
    }
    egui::ColorImage::from_rgba_unmultiplied([new_width, new_height], &resized)
}

#[cfg(test)]
mod rgba_to_color_image_tests {
    use super::rgba_to_color_image;

    #[test]
    fn passes_through_unchanged_when_within_the_limit() {
        let rgba = vec![1, 2, 3, 4, 5, 6, 7, 8]; // 2x1
        let image = rgba_to_color_image(2, 1, &rgba, 2048);
        assert_eq!(image.size, [2, 1]);
    }

    /// Regression test for the real crash this fixes: egui panics (and, unwinding through the
    /// Vulkan FFI boundary, segfaults) if a texture exceeds `max_texture_side` - a 4000x2000 image
    /// backdrop did exactly this against the default 2048 limit.
    #[test]
    fn downscales_to_fit_when_a_side_exceeds_the_limit() {
        let rgba = vec![0u8; 4000 * 2000 * 4];
        let image = rgba_to_color_image(4000, 2000, &rgba, 2048);
        assert!(image.size[0] <= 2048 && image.size[1] <= 2048, "{:?}", image.size);
        // Aspect ratio (2:1) should be preserved.
        assert_eq!(image.size[0], image.size[1] * 2);
    }

    #[test]
    fn downscales_a_tall_image_by_its_taller_side() {
        let rgba = vec![0u8; 100 * 5000 * 4];
        let image = rgba_to_color_image(100, 5000, &rgba, 2048);
        assert_eq!(image.size[1], 2048);
        assert!(image.size[0] >= 1 && image.size[0] <= 100);
    }
}
