//! Procedurally generated solid-color and gradient backdrops. Deliberately no network/image
//! fetching here - generated locally so there's no licensing or availability concern.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BackdropStyle {
    Solid([u8; 3]),
    Gradient { from: [u8; 3], to: [u8; 3], angle_deg: f32 },
}

pub const SOLID_PRESETS: &[(&str, [u8; 3])] = &[
    ("Studio Green", [0, 177, 64]),
    ("Studio Blue", [0, 71, 187]),
    ("Charcoal", [30, 30, 34]),
    ("Off White", [235, 235, 230]),
    ("Warm Gray", [120, 112, 105]),
    ("Magenta", [200, 30, 140]),
    ("Deep Purple", [55, 20, 90]),
    ("Sunset Orange", [230, 110, 40]),
];

pub const GRADIENT_PRESETS: &[(&str, [u8; 3], [u8; 3], f32)] = &[
    ("Dusk", [40, 20, 80], [230, 100, 90], 90.0),
    ("Ocean", [0, 60, 100], [0, 190, 180], 90.0),
    ("Midnight", [10, 10, 30], [50, 20, 90], 45.0),
    ("Peach", [255, 200, 150], [255, 120, 140], 90.0),
];

/// Renders a backdrop style into a tightly packed RGBA8 buffer at the given resolution.
pub fn render_backdrop(style: BackdropStyle, width: usize, height: usize) -> Vec<u8> {
    let mut rgba = vec![0u8; width * height * 4];
    match style {
        BackdropStyle::Solid(color) => {
            for px in rgba.chunks_exact_mut(4) {
                px[0] = color[0];
                px[1] = color[1];
                px[2] = color[2];
                px[3] = 255;
            }
        }
        BackdropStyle::Gradient { from, to, angle_deg } => {
            let angle = angle_deg.to_radians();
            let (dir_x, dir_y) = (angle.cos(), angle.sin());
            // Project every pixel onto the gradient direction and normalize to [0, 1] across
            // the canvas's actual extent along that direction.
            let w = width.max(1) as f32;
            let h = height.max(1) as f32;
            let corners = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)];
            let projections: Vec<f32> = corners.iter().map(|&(x, y)| x * dir_x + y * dir_y).collect();
            let min_p = projections.iter().cloned().fold(f32::INFINITY, f32::min);
            let max_p = projections.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let span = (max_p - min_p).max(1e-6);

            for y in 0..height {
                for x in 0..width {
                    let p = x as f32 * dir_x + y as f32 * dir_y;
                    let t = ((p - min_p) / span).clamp(0.0, 1.0);
                    let idx = (y * width + x) * 4;
                    rgba[idx] = lerp_u8(from[0], to[0], t);
                    rgba[idx + 1] = lerp_u8(from[1], to[1], t);
                    rgba[idx + 2] = lerp_u8(from[2], to[2], t);
                    rgba[idx + 3] = 255;
                }
            }
        }
    }
    rgba
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t).round().clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_fills_every_pixel_with_the_exact_color_and_opaque_alpha() {
        let rgba = render_backdrop(BackdropStyle::Solid([10, 20, 30]), 4, 3);
        assert_eq!(rgba.len(), 4 * 3 * 4);
        for px in rgba.chunks_exact(4) {
            assert_eq!(px, [10, 20, 30, 255]);
        }
    }

    #[test]
    fn gradient_endpoints_approach_from_and_to_colors() {
        // Pixel x samples continuous position x (not x/(width-1)), so the last column never
        // reaches exactly t=1.0 - assert it gets close, not exact.
        let from = [0u8, 0, 0];
        let to = [255u8, 200, 100];
        let rgba = render_backdrop(
            BackdropStyle::Gradient { from, to, angle_deg: 0.0 },
            100,
            10,
        );
        let top_left = &rgba[0..4];
        let top_right = &rgba[(99 * 4)..(99 * 4 + 4)];
        assert_eq!(top_left, [from[0], from[1], from[2], 255]);
        for (channel, (&got, &target)) in top_right.iter().zip([to[0], to[1], to[2], 255].iter()).enumerate() {
            assert!(
                got.abs_diff(target) <= 5,
                "channel {channel}: got {got}, expected close to {target}"
            );
        }
    }

    #[test]
    fn every_preset_renders_without_panicking_at_a_realistic_window_size() {
        for &(_, color) in SOLID_PRESETS {
            render_backdrop(BackdropStyle::Solid(color), 1280, 800);
        }
        for &(_, from, to, angle_deg) in GRADIENT_PRESETS {
            render_backdrop(BackdropStyle::Gradient { from, to, angle_deg }, 1280, 800);
        }
    }

    #[test]
    fn degenerate_sizes_do_not_panic() {
        render_backdrop(BackdropStyle::Solid([1, 2, 3]), 0, 0);
        render_backdrop(BackdropStyle::Gradient { from: [0, 0, 0], to: [1, 1, 1], angle_deg: 37.0 }, 1, 1);
    }
}
