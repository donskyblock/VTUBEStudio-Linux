//! On-disk settings: what carries over between runs. `vts_config` handles the file (TOML,
//! `~/.config/vts-studio/config.toml`, atomic + debounced writes); this module defines the shape
//! and converts to/from live `AppState`.
//!
//! The app never holds an `AppConfig` as its source of truth - `AppState` is. Each frame the app
//! builds a fresh `AppConfig` from the current state, compares it to the last one written, and
//! asks the `Persister` to save if it changed. So there is exactly one direction of "apply"
//! (config -> state, once at startup) and one of "snapshot" (state -> config, every frame).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use vts_render::{BackdropStyle, Framing};

use crate::calibration::{BodyDynamics, TrackingCalibration};
use crate::state::{BackgroundMode, TrackingSource};

/// Everything persisted between runs. `#[serde(default)]` throughout so a config written by an
/// older build (missing fields) still loads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub theme: ThemeChoice,
    /// Last window inner size in logical pixels. `[0.0, 0.0]` = never saved, use the built-in
    /// default.
    pub window_size: [f32; 2],

    /// Path to the last-loaded avatar (an entry in the avatar library, usually). Re-loaded on
    /// startup if it still exists.
    pub avatar_path: Option<PathBuf>,
    /// Index into `vts_vrm::presets::ALL`.
    pub pose_preset: usize,

    pub tracking_source: SourceChoice,
    pub body_tracking: bool,
    pub phone_port: u16,
    pub calibration_webcam: TrackingCalibration,
    pub calibration_phone: TrackingCalibration,
    pub body_dynamics: BodyDynamics,

    pub background: BackgroundConfig,

    pub vcam_device: String,

    /// User-saved scene presets (background + idle pose), shown in the Scene tab.
    pub scene_presets: Vec<ScenePreset>,

    /// Where the camera frames the avatar.
    pub framing: FramingConfig,
}

/// Serializable mirror of `vts_render::Framing`, for the same reason as [`BackdropStyleConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FramingConfig {
    pub zoom: f32,
    pub x: f32,
    pub y: f32,
}

impl Default for FramingConfig {
    fn default() -> Self {
        crate::ui::FRAMINGS[crate::ui::DEFAULT_FRAMING].1.into()
    }
}

impl From<Framing> for FramingConfig {
    fn from(f: Framing) -> Self {
        Self { zoom: f.zoom, x: f.x, y: f.y }
    }
}

impl From<FramingConfig> for Framing {
    /// A hand-edited file can hold anything; keep the avatar findable.
    fn from(f: FramingConfig) -> Self {
        let ok = |v: f32, lo, hi, fallback| if v.is_finite() { v.clamp(lo, hi) } else { fallback };
        Self { zoom: ok(f.zoom, 0.5, 8.0, 1.0), x: ok(f.x, -1.0, 1.0, 0.0), y: ok(f.y, -1.0, 1.0, 0.0) }
    }
}

/// A named bundle of scene settings the user can save and re-apply from the Scene tab.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScenePreset {
    pub name: String,
    pub background: BackgroundConfig,
    pub pose_preset: usize,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            theme: ThemeChoice::default(),
            window_size: [0.0, 0.0],
            avatar_path: None,
            pose_preset: 0,
            tracking_source: SourceChoice::Webcam,
            body_tracking: false,
            phone_port: vts_net::DEFAULT_PORT,
            calibration_webcam: TrackingCalibration::default(),
            calibration_phone: TrackingCalibration::for_phone(),
            body_dynamics: BodyDynamics::default(),
            background: BackgroundConfig::default(),
            vcam_device: "/dev/video42".to_string(),
            scene_presets: Vec::new(),
            framing: FramingConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeChoice {
    /// Follow the OS light/dark preference.
    System,
    #[default]
    Dark,
    Light,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceChoice {
    #[default]
    Webcam,
    Phone,
}

impl From<TrackingSource> for SourceChoice {
    fn from(s: TrackingSource) -> Self {
        match s {
            TrackingSource::Webcam => SourceChoice::Webcam,
            TrackingSource::Phone => SourceChoice::Phone,
        }
    }
}

impl From<SourceChoice> for TrackingSource {
    fn from(s: SourceChoice) -> Self {
        match s {
            SourceChoice::Webcam => TrackingSource::Webcam,
            SourceChoice::Phone => TrackingSource::Phone,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BackgroundConfig {
    pub mode: BackgroundModeChoice,
    pub backdrop: BackdropStyleConfig,
    pub video_path: Option<PathBuf>,
    pub image_path: Option<PathBuf>,
}

impl Default for BackgroundConfig {
    fn default() -> Self {
        Self {
            mode: BackgroundModeChoice::Backdrop,
            // Matches the app's built-in default (SOLID_PRESETS[2], "Charcoal").
            // "Midnight" from vts_render::GRADIENT_PRESETS.
            backdrop: BackdropStyleConfig::Gradient { from: [10, 10, 30], to: [50, 20, 90], angle_deg: 45.0 },
            video_path: None,
            image_path: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackgroundModeChoice {
    #[default]
    Backdrop,
    Video,
    Image,
}

impl From<BackgroundMode> for BackgroundModeChoice {
    fn from(m: BackgroundMode) -> Self {
        match m {
            BackgroundMode::Backdrop => BackgroundModeChoice::Backdrop,
            BackgroundMode::File => BackgroundModeChoice::Video,
            BackgroundMode::Image => BackgroundModeChoice::Image,
        }
    }
}

impl From<BackgroundModeChoice> for BackgroundMode {
    fn from(m: BackgroundModeChoice) -> Self {
        match m {
            BackgroundModeChoice::Backdrop => BackgroundMode::Backdrop,
            BackgroundModeChoice::Video => BackgroundMode::File,
            BackgroundModeChoice::Image => BackgroundMode::Image,
        }
    }
}

/// Serializable mirror of `vts_render::BackdropStyle` (that enum lives in the render crate and
/// isn't `serde` - keeping the mirror here avoids pulling `serde` into `vts-render` for one type).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BackdropStyleConfig {
    Solid { rgb: [u8; 3] },
    Gradient { from: [u8; 3], to: [u8; 3], angle_deg: f32 },
}

impl From<BackdropStyle> for BackdropStyleConfig {
    fn from(s: BackdropStyle) -> Self {
        match s {
            BackdropStyle::Solid(rgb) => BackdropStyleConfig::Solid { rgb },
            BackdropStyle::Gradient { from, to, angle_deg } => {
                BackdropStyleConfig::Gradient { from, to, angle_deg }
            }
        }
    }
}

impl From<BackdropStyleConfig> for BackdropStyle {
    fn from(s: BackdropStyleConfig) -> Self {
        match s {
            BackdropStyleConfig::Solid { rgb } => BackdropStyle::Solid(rgb),
            BackdropStyleConfig::Gradient { from, to, angle_deg } => {
                BackdropStyle::Gradient { from, to, angle_deg }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_round_trips_through_toml() {
        let cfg = AppConfig::default();
        let text = toml::to_string_pretty(&cfg).unwrap();
        let back: AppConfig = toml::from_str(&text).unwrap();
        assert_eq!(cfg, back);
    }

    #[test]
    fn phone_calibration_default_is_the_no_mirror_variant() {
        let cfg = AppConfig::default();
        assert!(!cfg.calibration_phone.yaw.invert);
        assert!(cfg.calibration_webcam.yaw.invert);
    }

    #[test]
    fn a_config_missing_newer_sections_still_loads() {
        // Only the very first fields present, as an old build might have written.
        let text = "theme = \"light\"\npose_preset = 2\n";
        let cfg: AppConfig = toml::from_str(text).unwrap();
        assert_eq!(cfg.theme, ThemeChoice::Light);
        assert_eq!(cfg.pose_preset, 2);
        assert_eq!(cfg.phone_port, vts_net::DEFAULT_PORT);
        assert_eq!(cfg.vcam_device, "/dev/video42");
    }

    #[test]
    fn scene_presets_round_trip_through_toml() {
        let mut cfg = AppConfig::default();
        cfg.scene_presets.push(ScenePreset {
            name: "Green screen".into(),
            background: BackgroundConfig {
                mode: BackgroundModeChoice::Backdrop,
                backdrop: BackdropStyleConfig::Solid { rgb: [0, 177, 64] },
                video_path: None,
                image_path: None,
            },
            pose_preset: 1,
        });
        let text = toml::to_string_pretty(&cfg).unwrap();
        let back: AppConfig = toml::from_str(&text).unwrap();
        assert_eq!(cfg, back);
        assert_eq!(back.scene_presets[0].name, "Green screen");
    }

    #[test]
    fn a_broken_framing_is_pulled_back_into_view() {
        let f: Framing = FramingConfig { zoom: f32::NAN, x: 40.0, y: -9.0 }.into();
        assert_eq!(f, Framing { zoom: 1.0, x: 1.0, y: -1.0 });
    }

    #[test]
    fn backdrop_style_mirror_is_lossless() {
        for style in [
            BackdropStyle::Solid([1, 2, 3]),
            BackdropStyle::Gradient { from: [0, 0, 0], to: [255, 255, 255], angle_deg: 45.0 },
        ] {
            let round: BackdropStyle = BackdropStyleConfig::from(style).into();
            assert_eq!(style, round);
        }
    }
}
