mod backdrop;
mod base;
mod scene3d;

pub use backdrop::{render_backdrop, BackdropStyle, GRADIENT_PRESETS, SOLID_PRESETS};
pub use base::{FrameContext, VulkanBase};
pub use scene3d::{RenderedAvatar, Scene3dRenderer};

pub use ash;
pub use egui;

/// Converts a raw RGBA8 buffer into an `egui::ColorImage` so callers (background player,
/// camera preview) can hand frames straight to `egui::Context::load_texture` / `TextureHandle::set`
/// without vts-app needing to know the pixel layout details.
pub fn rgba_to_color_image(width: usize, height: usize, rgba: &[u8]) -> egui::ColorImage {
    debug_assert_eq!(rgba.len(), width * height * 4);
    egui::ColorImage::from_rgba_unmultiplied([width, height], rgba)
}
