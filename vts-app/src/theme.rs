//! Colours, fonts and base egui style. Everything the UI paints takes its colours from the
//! [`Palette`] for the current mode, so light and dark stay the same design.

use std::sync::Arc;

use egui::{
    Color32, Context, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, FontTweak, Margin,
    Stroke, TextStyle, ThemePreference, Visuals,
};

use crate::config::ThemeChoice;

pub struct Palette {
    pub bg: Color32,
    pub rail: Color32,
    pub panel: Color32,
    pub card: Color32,
    /// Controls sitting on a card: tracks, fields, secondary buttons.
    pub well: Color32,
    pub well_hover: Color32,
    pub line: Color32,
    pub text: Color32,
    pub muted: Color32,
    /// The two ends of the accent gradient.
    pub pink: Color32,
    pub violet: Color32,
    /// The accent as an icon or outline on a card, where it needs contrast.
    pub accent_ink: Color32,
    /// Something is running right now.
    pub teal: Color32,
    pub amber: Color32,
    pub red: Color32,
    /// Text and icons on the accent gradient.
    pub on_accent: Color32,
    /// Strength of the ambient glow, 0-255.
    pub glow: u8,
}

const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

static DARK: Palette = Palette {
    bg: rgb(0x120d1d),
    rail: rgb(0x171126),
    panel: rgb(0x1a142b),
    card: rgb(0x231b39),
    well: rgb(0x30264d),
    well_hover: rgb(0x3c3060),
    line: rgb(0x352a54),
    text: rgb(0xf5f1fc),
    muted: rgb(0xb0a4cc),
    pink: rgb(0xff5c8a),
    violet: rgb(0x9a6bff),
    accent_ink: rgb(0xa983ff),
    teal: rgb(0x46e0cf),
    amber: rgb(0xffc46b),
    red: rgb(0xff7a7a),
    on_accent: rgb(0x1a0b1f),
    glow: 95,
};

static LIGHT: Palette = Palette {
    bg: rgb(0xece6f6),
    rail: rgb(0xf5f1fb),
    panel: rgb(0xf5f1fb),
    card: rgb(0xffffff),
    well: rgb(0xebe5f6),
    well_hover: rgb(0xdfd6f0),
    line: rgb(0xddd3ee),
    text: rgb(0x241a3a),
    muted: rgb(0x655a80),
    pink: rgb(0xff6f98),
    violet: rgb(0xa583ff),
    accent_ink: rgb(0x6d3fd6),
    teal: rgb(0x0b8577),
    amber: rgb(0x8f5a00),
    red: rgb(0xc62f45),
    on_accent: rgb(0x1a0b1f),
    glow: 110,
};

pub fn palette(dark: bool) -> &'static Palette {
    if dark { &DARK } else { &LIGHT }
}

pub fn pal(ui: &egui::Ui) -> &'static Palette {
    palette(ui.visuals().dark_mode)
}

fn named(name: &str) -> FontFamily {
    FontFamily::Name(name.into())
}

/// Wide display face, for titles.
pub fn display(size: f32) -> FontId {
    FontId::new(size, named("display"))
}

pub fn bold(size: f32) -> FontId {
    FontId::new(size, named("bold"))
}

pub fn body(size: f32) -> FontId {
    FontId::proportional(size)
}

pub fn mono(size: f32) -> FontId {
    FontId::monospace(size)
}

/// Phosphor icons. The embedded font only holds the glyphs listed here.
#[allow(dead_code)]
pub mod icon {
    pub const MASK: &str = "\u{e9f4}";
    pub const IMAGE: &str = "\u{e2cc}";
    pub const FACE_SCAN: &str = "\u{ebb4}";
    pub const CROSSHAIR: &str = "\u{e1d6}";
    pub const BROADCAST: &str = "\u{e0f2}";
    pub const WEBCAM: &str = "\u{e9b2}";
    pub const PULSE: &str = "\u{e000}";
    pub const SUN: &str = "\u{e472}";
    pub const MOON: &str = "\u{e330}";
    pub const DESKTOP: &str = "\u{e560}";
    pub const SIDEBAR: &str = "\u{ec24}";
    pub const EYE_OFF: &str = "\u{e224}";
    pub const EYE: &str = "\u{e220}";
    pub const STOP: &str = "\u{e46c}";
    pub const TRASH: &str = "\u{e4a6}";
    pub const PLUS: &str = "\u{e3d4}";
    pub const CHECK: &str = "\u{e182}";
    pub const COPY: &str = "\u{e1ca}";
    pub const PHONE: &str = "\u{e1e0}";
    pub const WARNING: &str = "\u{e4e0}";
    pub const CARET: &str = "\u{e136}";
    pub const POSE: &str = "\u{ecfe}";
    pub const SLIDERS: &str = "\u{e434}";
    pub const RESET: &str = "\u{e038}";
    pub const FILM: &str = "\u{e792}";
    pub const PALETTE: &str = "\u{e6c8}";
    pub const SAVE: &str = "\u{e248}";
    pub const CUBE: &str = "\u{e1da}";
    pub const INFO: &str = "\u{e2ce}";
    pub const WIND: &str = "\u{e5d2}";
}

pub fn install_fonts(ctx: &Context) {
    let mut fonts = FontDefinitions::default();
    let mut add = |name: &str, data: &'static [u8], tweak: FontTweak| {
        fonts.font_data.insert(name.to_owned(), Arc::new(FontData::from_static(data).tweak(tweak)));
    };
    let figtree = include_bytes!("../assets/fonts/Figtree.ttf");
    let weight = |wght: f32| FontTweak {
        coords: egui::epaint::text::VariationCoords::new([(b"wght", wght)]),
        ..Default::default()
    };
    add("figtree", figtree, weight(500.0));
    add("figtree-bold", figtree, weight(700.0));
    add("unbounded", include_bytes!("../assets/fonts/Unbounded-SemiBold.ttf"), FontTweak::default());
    add("jetbrains", include_bytes!("../assets/fonts/JetBrainsMono-Medium.ttf"), FontTweak::default());
    add("phosphor", include_bytes!("../assets/fonts/Phosphor-Bold.subset.ttf"), FontTweak::default());

    // egui's own fonts stay on the end as fallbacks for anything ours don't cover.
    let fallback = fonts.families[&FontFamily::Proportional].clone();
    let mono_fallback = fonts.families[&FontFamily::Monospace].clone();
    let chain = |first: &str, rest: &[String]| {
        let mut v = vec![first.to_owned(), "phosphor".to_owned()];
        v.extend_from_slice(rest);
        v
    };
    fonts.families.insert(FontFamily::Proportional, chain("figtree", &fallback));
    fonts.families.insert(named("bold"), chain("figtree-bold", &fallback));
    fonts.families.insert(named("display"), chain("unbounded", &fallback));
    fonts.families.insert(FontFamily::Monospace, chain("jetbrains", &mono_fallback));
    ctx.set_fonts(fonts);
}

/// Called at startup and whenever the theme choice changes, not every frame. Both the light and
/// the dark style are written, so "System" can switch between them on its own.
pub fn apply(ctx: &Context, choice: ThemeChoice) {
    ctx.set_theme(match choice {
        ThemeChoice::System => ThemePreference::System,
        ThemeChoice::Dark => ThemePreference::Dark,
        ThemeChoice::Light => ThemePreference::Light,
    });

    ctx.all_styles_mut(|style| {
        let dark = style.visuals.dark_mode;
        let p = palette(dark);
        let mut v = if dark { Visuals::dark() } else { Visuals::light() };
        v.override_text_color = Some(p.text);
        v.weak_text_color = Some(p.muted);
        v.panel_fill = p.bg;
        v.window_fill = p.card;
        v.window_stroke = Stroke::new(1.0, p.line);
        v.window_corner_radius = CornerRadius::same(14);
        v.menu_corner_radius = CornerRadius::same(12);
        v.extreme_bg_color = p.well;
        v.text_edit_bg_color = Some(p.well);
        v.selection.bg_fill = p.violet.gamma_multiply(0.45);
        v.selection.stroke = Stroke::new(1.0, p.text);
        v.hyperlink_color = p.accent_ink;

        let w = &mut v.widgets;
        for (state, fill, line) in [
            (&mut w.noninteractive, p.card, p.line),
            (&mut w.inactive, p.well, Color32::TRANSPARENT),
            (&mut w.hovered, p.well_hover, p.violet.gamma_multiply(0.6)),
            (&mut w.active, p.well_hover, p.violet),
            (&mut w.open, p.well_hover, p.violet),
        ] {
            state.bg_fill = fill;
            state.weak_bg_fill = fill;
            state.bg_stroke = Stroke::new(1.0, line);
            state.fg_stroke = Stroke::new(1.5, p.text);
            state.corner_radius = CornerRadius::same(10);
            state.expansion = 0.0;
        }
        style.visuals = v;

        style.text_styles = [
            (TextStyle::Small, body(12.0)),
            (TextStyle::Body, body(14.0)),
            (TextStyle::Button, bold(14.0)),
            (TextStyle::Heading, display(17.0)),
            (TextStyle::Monospace, mono(12.5)),
        ]
        .into();
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 7.0);
        style.spacing.interact_size = egui::vec2(36.0, 32.0);
        style.spacing.menu_margin = Margin::same(8);
        style.spacing.scroll = egui::style::ScrollStyle::floating();
        style.spacing.scroll.fade.strength = 0.0;
        style.spacing.scroll.foreground_color = false;
        style.interaction.selectable_labels = false;
    });
}

/// Severity of a status chip or toast.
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
    pub fn color(self, p: &Palette) -> Color32 {
        match self {
            Level::Ok => p.teal,
            Level::Warn => p.amber,
            Level::Err => p.red,
            Level::Idle => p.muted,
        }
    }
}
