use egui::{vec2, Align2, Color32, CornerRadius, CursorIcon, Rect, Sense, Stroke, StrokeKind, Ui};
use vts_render::{BackdropStyle, GRADIENT_PRESETS, SOLID_PRESETS};

use super::widgets::{button, caption, card, glow, gradient_fill, hint, icon_button, mix, segmented, Look};
use crate::config;
use crate::state::{apply_scene_preset, leave_background_mode, AppState, BackgroundMode};
use crate::theme::{self, icon, pal};

pub fn show(ui: &mut Ui, state: &mut AppState) {
    card(ui, icon::PALETTE, "Background", |ui| {
        let previous = state.background_mode;
        let modes = [
            (BackgroundMode::Backdrop, icon::PALETTE, "Colour"),
            (BackgroundMode::File, icon::FILM, "Video"),
            (BackgroundMode::Image, icon::IMAGE, "Image"),
        ];
        if segmented(ui, "background", &mut state.background_mode, &modes) {
            leave_background_mode(state, previous);
        }
        ui.add_space(4.0);
        match state.background_mode {
            BackgroundMode::Backdrop => backdrops(ui, state),
            BackgroundMode::File => {
                hint(ui, "Loops an mp4, mov, webm, mkv, avi or GIF.");
                file_name(ui, state.background_path.as_deref());
                if button(ui, Look::Secondary, icon::FILM, "Choose a video", None).clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("video/gif", &["mp4", "mov", "webm", "mkv", "gif", "avi"])
                        .pick_file()
                {
                    state.pending_background_video = Some(path);
                }
            }
            BackgroundMode::Image => {
                hint(ui, "Any still picture. It's cropped to fit, never stretched.");
                file_name(ui, state.image_backdrop_path.as_deref());
                if button(ui, Look::Secondary, icon::IMAGE, "Choose an image", None).clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("image", &["png", "jpg", "jpeg", "bmp", "webp", "tiff", "tga"])
                        .pick_file()
                {
                    state.pending_image_backdrop = Some(path);
                }
            }
        }
    });
    presets(ui, state);
}

fn file_name(ui: &mut Ui, path: Option<&std::path::Path>) {
    if let Some(name) = path.and_then(|p| p.file_name()) {
        ui.add(egui::Label::new(egui::RichText::new(name.to_string_lossy()).font(theme::bold(14.0))).truncate());
    }
}

fn backdrops(ui: &mut Ui, state: &mut AppState) {
    let gradients: Vec<_> = GRADIENT_PRESETS
        .iter()
        .map(|&(name, from, to, angle_deg)| (name, BackdropStyle::Gradient { from, to, angle_deg }))
        .collect();
    let solids: Vec<_> = SOLID_PRESETS.iter().map(|&(name, rgb)| (name, BackdropStyle::Solid(rgb))).collect();
    caption(ui, "Gradients");
    swatches(ui, state, &gradients);
    ui.add_space(2.0);
    caption(ui, "Solid, and green screen");
    swatches(ui, state, &solids);
}

fn swatches(ui: &mut Ui, state: &mut AppState, options: &[(&str, BackdropStyle)]) {
    const COLUMNS: usize = 4;
    const GAP: f32 = 10.0;
    let width = (ui.available_width() - GAP * (COLUMNS as f32 - 1.0)) / COLUMNS as f32;
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing = vec2(GAP, GAP);
        for row in options.chunks(COLUMNS) {
            ui.horizontal(|ui| {
                for (name, style) in row {
                    if swatch(ui, name, *style, state.backdrop_style == *style, vec2(width, 46.0)) {
                        state.backdrop_style = *style;
                    }
                }
            });
        }
    });
}

fn swatch(ui: &mut Ui, name: &str, style: BackdropStyle, selected: bool, size: egui::Vec2) -> bool {
    let p = pal(ui);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let hover = ui.ctx().animate_bool_responsive(response.id, response.hovered() || response.has_focus());
    let on = ui.ctx().animate_bool_responsive(response.id.with("on"), selected);
    let rgb = |c: [u8; 3]| Color32::from_rgb(c[0], c[1], c[2]);
    let (from, to, angle) = match style {
        BackdropStyle::Solid(c) => (rgb(c), rgb(c), 0.0),
        BackdropStyle::Gradient { from, to, angle_deg } => (rgb(from), rgb(to), angle_deg.to_radians()),
    };
    if on > 0.0 {
        glow(ui.painter(), rect.shrink(4.0), 14, 18.0, mix(from, to, 0.6).gamma_multiply(0.7 * on));
    }
    let dir = vec2(angle.cos(), angle.sin());
    let reach = (rect.width() * dir.x.abs() + rect.height() * dir.y.abs()) * 0.5;
    gradient_fill(ui.painter(), rect, 14.0, |at| mix(from, to, 0.5 + (at - rect.center()).dot(dir) / (2.0 * reach)));
    ui.painter().rect_stroke(rect, CornerRadius::same(14), Stroke::new(1.0, p.text.gamma_multiply(0.14)), StrokeKind::Inside);
    if on + hover > 0.0 {
        let color = mix(p.muted, p.text, on).gamma_multiply(on.max(hover));
        ui.painter().rect_stroke(rect.expand(3.0), CornerRadius::same(17), Stroke::new(2.0, color), StrokeKind::Outside);
    }
    if on > 0.0 {
        let badge = Rect::from_center_size(rect.center(), vec2(24.0, 24.0));
        ui.painter().circle_filled(badge.center(), 12.0 * on, Color32::from_black_alpha(150));
        ui.painter().text(badge.center(), Align2::CENTER_CENTER, icon::CHECK, theme::body(14.0 * on), Color32::WHITE);
    }
    response.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::RadioButton, true, selected, name));
    response.on_hover_text(name).on_hover_cursor(CursorIcon::PointingHand).clicked()
}

fn presets(ui: &mut Ui, state: &mut AppState) {
    card(ui, icon::SAVE, "Saved scenes", |ui| {
        if state.scene_presets.is_empty() {
            hint(ui, "Save this background and idle pose under a name, then switch back in one click.");
        }
        let (mut apply, mut delete) = (None, None);
        for (i, preset) in state.scene_presets.iter().enumerate() {
            ui.horizontal(|ui| {
                let width = ui.available_width() - 42.0;
                if button(ui, Look::Secondary, "", &preset.name, Some(width)).clicked() {
                    apply = Some(i);
                }
                if icon_button(ui, icon::TRASH, &format!("Delete {}", preset.name), 34.0).clicked() {
                    delete = Some(i);
                }
            });
        }
        ui.horizontal(|ui| {
            let field = egui::TextEdit::singleline(&mut state.new_preset_name)
                .hint_text("Name this scene")
                .char_limit(32)
                .margin(egui::Margin::symmetric(12, 8))
                .desired_width(ui.available_width() - 112.0);
            let field = ui.add(field);
            let submitted = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let name = state.new_preset_name.trim().to_string();
            let save = ui.add_enabled_ui(!name.is_empty(), |ui| button(ui, Look::Secondary, icon::SAVE, "Save", None)).inner;
            if (save.clicked() || submitted) && !name.is_empty() {
                let preset = config::ScenePreset {
                    name: name.clone(),
                    background: state.current_background_config(),
                    pose_preset: state.pose_preset,
                };
                match state.scene_presets.iter_mut().find(|p| p.name == name) {
                    Some(existing) => *existing = preset,
                    None => state.scene_presets.push(preset),
                }
                state.new_preset_name.clear();
            }
        });
        if let Some(preset) = apply.and_then(|i| state.scene_presets.get(i).cloned()) {
            apply_scene_preset(state, &preset);
        }
        if let Some(i) = delete {
            state.scene_presets.remove(i);
        }
    });
}
