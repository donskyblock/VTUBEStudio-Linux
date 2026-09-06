//! App-wide egui styling: a light and dark palette that share the same accent, spacing, and
//! corner radius, plus a `pill` helper for compact status badges.
//!
//! [`apply`] is called once at startup and again whenever the user changes the theme choice - not
//! every frame. `ctx.set_theme(System)` makes egui follow the OS preference on its own after that,
//! and the accent/spacing tweaks are written into *both* base styles so they hold whichever way it
//! resolves.

use egui::{Color32, Context, CornerRadius, Margin, Stroke, ThemePreference};

use crate::config::ThemeChoice;

/// A calm blue that reads acceptably on both light and dark backgrounds.
const ACCENT: Color32 = Color32::from_rgb(0x53, 0x9d, 0xf5);

pub fn apply(ctx: &Context, choice: ThemeChoice) {
    ctx.set_theme(match choice {
        ThemeChoice::System => ThemePreference::System,
        ThemeChoice::Dark => ThemePreference::Dark,
        ThemeChoice::Light => ThemePreference::Light,
    });

    ctx.all_styles_mut(|style| {
        let v = &mut style.visuals;
        v.selection.bg_fill = ACCENT.gamma_multiply(0.35);
        v.selection.stroke = Stroke::new(1.0, ACCENT);
        v.hyperlink_color = ACCENT;
        v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT.gamma_multiply(0.6));
        v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);

        let radius = CornerRadius::same(5);
        for w in [
            &mut v.widgets.noninteractive,
            &mut v.widgets.inactive,
            &mut v.widgets.hovered,
            &mut v.widgets.active,
            &mut v.widgets.open,
        ] {
            w.corner_radius = radius;
        }
        v.window_corner_radius = CornerRadius::same(9);

        style.spacing.item_spacing = egui::vec2(8.0, 7.0);
        style.spacing.button_padding = egui::vec2(9.0, 4.0);
        style.spacing.slider_width = 150.0;
    });
}

/// Severity of a status pill.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// Running / healthy.
    Ok,
    /// Degraded or waiting on the user.
    Warn,
    /// Failed.
    Err,
    /// Off / not started - deliberately low-contrast.
    Idle,
}

impl Level {
    fn colors(self) -> (Color32, Color32) {
        match self {
            Level::Ok => (Color32::from_rgb(28, 82, 44), Color32::from_rgb(150, 240, 175)),
            Level::Warn => (Color32::from_rgb(102, 78, 20), Color32::from_rgb(255, 221, 138)),
            Level::Err => (Color32::from_rgb(110, 36, 34), Color32::from_rgb(255, 172, 162)),
            Level::Idle => (Color32::from_gray(64), Color32::from_gray(190)),
        }
    }
}

/// A small rounded badge, e.g. `pill(ui, "running", Level::Ok)`. Lays out inline - wrap in
/// `ui.horizontal` to put a label beside it.
pub fn pill(ui: &mut egui::Ui, text: impl Into<String>, level: Level) {
    let (bg, fg) = level.colors();
    egui::Frame::new()
        .fill(bg)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text.into()).color(fg).size(12.0));
        });
}
