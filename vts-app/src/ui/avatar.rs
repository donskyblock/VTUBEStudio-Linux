use std::path::{Path, PathBuf};

use egui::{pos2, vec2, Align2, Color32, CornerRadius, CursorIcon, Rect, Sense, Stroke, StrokeKind, Ui};

use super::widgets::{button, card, cover_image, glow, gradient_rect, hint, mix, segmented, Look};
use crate::library::{import_into_avatar_library, same_file, scan_avatar_library, thumbnail_path_for, DEFAULT_AVATAR_PATH};
use crate::state::{AppState, AvatarAction};
use crate::theme::{self, icon, pal, Level};

const COLUMNS: usize = 2;
const GAP: f32 = 12.0;

enum Tile {
    Import,
    Placeholder,
    Model { path: PathBuf, name: String, imported: bool },
}

pub fn show(ui: &mut Ui, state: &mut AppState) {
    let mut tiles = Vec::new();
    if Path::new(DEFAULT_AVATAR_PATH).exists() {
        tiles.push(Tile::Model { path: DEFAULT_AVATAR_PATH.into(), name: "Default".into(), imported: false });
    }
    tiles.extend(state.avatar_library.iter().map(|path| Tile::Model {
        path: path.clone(),
        name: path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        imported: true,
    }));
    tiles.push(Tile::Placeholder);
    tiles.push(Tile::Import);

    let width = (ui.available_width() - GAP) / COLUMNS as f32;
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing = vec2(GAP, GAP);
        for row in tiles.chunks(COLUMNS) {
            ui.horizontal(|ui| {
                for tile in row {
                    show_tile(ui, state, tile, width);
                }
            });
        }
    });

    if let Some(path) = state.confirm_delete.clone() {
        confirm_delete(ui, state, &path);
    }

    card(ui, icon::POSE, "Idle pose", |ui| {
        hint(ui, "How your avatar stands when nothing is tracking its arms.");
        let poses: Vec<_> = vts_vrm::presets::ALL
            .iter()
            .enumerate()
            .map(|(i, (label, _))| (i, "", if *label == "Hand Raised" { "Hand up" } else { *label }))
            .collect();
        segmented(ui, "pose", &mut state.pose_preset, &poses);
    });
}

fn show_tile(ui: &mut Ui, state: &mut AppState, tile: &Tile, width: f32) {
    let p = pal(ui);
    let (rect, response) = ui.allocate_exact_size(vec2(width, width * 1.12), Sense::click());
    let response = response.on_hover_cursor(CursorIcon::PointingHand);
    let hover = ui.ctx().animate_bool_responsive(response.id, response.hovered() || response.has_focus());
    let current = match tile {
        Tile::Import => false,
        Tile::Placeholder => state.avatar_path.is_none(),
        Tile::Model { path, .. } => state.avatar_path.as_deref().is_some_and(|c| same_file(c, path)),
    };
    let on = ui.ctx().animate_bool(response.id.with("on"), current);

    let painter = ui.painter();
    if on > 0.0 {
        glow(painter, rect.shrink(6.0), 18, 26.0, p.violet.gamma_multiply(0.45 * on));
        gradient_rect(painter, rect.expand(3.0), 21.0, p.pink.gamma_multiply(on), p.violet.gamma_multiply(on));
    }
    painter.rect_filled(rect, CornerRadius::same(18), mix(p.card, p.well, hover));
    if !current {
        painter.rect_stroke(rect, CornerRadius::same(18), Stroke::new(1.0, mix(p.line, p.violet, hover)), StrokeKind::Inside);
    }
    let picture = Rect::from_min_max(rect.min + vec2(5.0, 5.0), pos2(rect.right() - 5.0, rect.bottom() - 38.0));
    let caption = |text: &str, color: Color32| {
        let galley = painter.layout_job({
            let mut job = egui::text::LayoutJob::simple_singleline(text.to_owned(), theme::bold(14.0), color);
            job.wrap = egui::text::TextWrapping::truncate_at_width(rect.width() - 24.0);
            job
        });
        let at = pos2(rect.center().x - galley.size().x * 0.5, rect.bottom() - 19.0 - galley.size().y * 0.5);
        painter.galley(at, galley, color);
    };
    let glyph = |text: &str| {
        painter.rect_filled(picture, CornerRadius::same(14), p.well.gamma_multiply(0.6));
        painter.text(picture.center(), Align2::CENTER_CENTER, text, theme::body(38.0), mix(p.muted, p.violet, hover.max(on)));
    };
    let label = match tile {
        Tile::Import => "Import a model",
        Tile::Placeholder => "Placeholder",
        Tile::Model { name, .. } => name,
    };
    match tile {
        Tile::Import => glyph(icon::PLUS),
        Tile::Placeholder => glyph(icon::CUBE),
        Tile::Model { path, .. } => match state.avatar_thumbnails.get(path).and_then(|t| t.as_ref()) {
            Some(texture) => {
                painter.rect_filled(picture, CornerRadius::same(14), mix(p.well, p.violet, 0.10 + 0.12 * hover.max(on)));
                cover_image(painter, picture, 14, texture.id(), texture.size_vec2(), Color32::WHITE);
            }
            None => glyph(icon::MASK),
        },
    }
    caption(label, mix(p.muted, p.text, hover.max(on)));
    response.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::RadioButton, true, current, label));

    if let Tile::Model { path, imported: true, .. } = tile {
        let corner = Rect::from_center_size(picture.right_top() + vec2(-18.0, 18.0), vec2(28.0, 28.0));
        let trash = ui.interact(corner, response.id.with("delete"), Sense::click());
        if response.contains_pointer() || trash.has_focus() {
            super::widgets::paint_icon_button(ui, corner, &trash, icon::TRASH);
        }
        trash.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, format!("Delete {label}")));
        if trash.on_hover_text("Delete this model").clicked() {
            state.confirm_delete = Some(path.clone());
            return;
        }
    }
    if response.clicked() {
        match tile {
            Tile::Import => import(state),
            Tile::Placeholder => state.pending_avatar_action = Some(AvatarAction::ResetPlaceholder),
            Tile::Model { path, .. } => {
                state.pending_avatar_action = Some(AvatarAction::LoadFile(path.clone()));
            }
        }
    }
}

fn import(state: &mut AppState) {
    let Some(path) = rfd::FileDialog::new().add_filter("VRM / glTF", &["vrm", "glb", "gltf"]).pick_file() else {
        return;
    };
    match import_into_avatar_library(&path) {
        Ok(imported) => {
            state.avatar_library = scan_avatar_library();
            state.pending_avatar_action = Some(AvatarAction::LoadFile(imported));
        }
        Err(e) => {
            state.avatar_status = format!("import failed: {e:#}");
            log::error!("avatar import failed: {e:#}");
            state.toast(Level::Err, "Couldn't copy that model into the library.");
        }
    }
}

fn confirm_delete(ui: &mut Ui, state: &mut AppState, path: &Path) {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    card(ui, icon::TRASH, "Delete this model?", |ui| {
        hint(ui, format!("{name} will be removed from your library. The file you imported it from isn't touched."));
        ui.horizontal(|ui| {
            if button(ui, Look::Secondary, "", "Delete", None).clicked() {
                state.confirm_delete = None;
                match std::fs::remove_file(path) {
                    Ok(()) => {
                        let _ = std::fs::remove_file(thumbnail_path_for(path));
                        state.avatar_thumbnails.remove(path);
                        state.avatar_library = scan_avatar_library();
                    }
                    Err(e) => {
                        state.avatar_status = format!("couldn't delete {}: {e}", path.display());
                        state.toast(Level::Err, format!("Couldn't delete {name}."));
                    }
                }
            }
            if button(ui, Look::Quiet, "", "Keep it", None).clicked() {
                state.confirm_delete = None;
            }
        });
    });
}
