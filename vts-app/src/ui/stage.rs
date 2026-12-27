//! The stage: exactly the picture the virtual camera sends, plus the dock of things you reach for
//! while streaming.

use egui::{pos2, vec2, Align, Align2, Color32, CornerRadius, CursorIcon, Layout, Rect, Sense, Stroke, StrokeKind, Ui, UiBuilder};

use super::widgets::{self, button, chip, cover_image, glow, icon_button, segmented_index, Look};
use super::{DEFAULT_FRAMING, FRAMINGS};
use crate::state::{AppState, BackgroundMode, TrackingState, VCAM_HEIGHT, VCAM_WIDTH};
use crate::theme::{self, icon, pal, Level};

const HEADER: f32 = 44.0;
const DOCK: f32 = 64.0;
const GAP: f32 = 16.0;
const RADIUS: u8 = 22;

pub fn show(ui: &mut Ui, state: &mut AppState) {
    let area = ui.max_rect().shrink2(vec2(24.0, 18.0));
    let aspect = VCAM_WIDTH as f32 / VCAM_HEIGHT as f32;
    let room = area.height() - HEADER - DOCK - 2.0 * GAP;
    let width = area.width().min(room * aspect).max(160.0);
    let size = vec2(width, width / aspect);
    let top = area.center().y - (size.y + HEADER + DOCK + 2.0 * GAP) * 0.5;
    let left = area.center().x - width * 0.5;
    let stage = Rect::from_min_size(pos2(left, top + HEADER + GAP), size);
    let header = Rect::from_min_size(pos2(left, top), vec2(width, HEADER));
    let dock = Rect::from_min_size(pos2(left, stage.bottom() + GAP), vec2(width, DOCK));

    paint_stage(ui, stage, state);
    camera_controls(ui, stage, state);
    ui.scope_builder(UiBuilder::new().max_rect(header).layout(Layout::left_to_right(Align::Center)), |ui| {
        header_row(ui, state)
    });
    dock_row(ui, dock, state);
    toasts(ui, stage, state);
}

fn paint_stage(ui: &Ui, stage: Rect, state: &mut AppState) {
    let p = pal(ui);
    let live = ui.ctx().animate_bool(ui.id().with("live"), state.is_live());
    let painter = ui.painter();
    let aura = |c: Color32| c.gamma_multiply(p.glow as f32 / 255.0 * (1.0 + 0.7 * live));
    widgets::gradient_glow(painter, stage.shrink(10.0), RADIUS as f32, 130.0, aura(p.pink), aura(p.violet));

    painter.rect_filled(stage, CornerRadius::same(RADIUS), Color32::BLACK);
    let background = match state.background_mode {
        BackgroundMode::File => state.background_texture.as_ref(),
        BackgroundMode::Image => state.image_backdrop_texture.as_ref(),
        BackgroundMode::Backdrop => state.backdrop_texture.as_ref(),
    };
    match background {
        Some(texture) => cover_image(painter, stage, RADIUS, texture.id(), texture.size_vec2(), Color32::WHITE),
        None => {
            painter.text(
                pos2(stage.center().x, stage.top() + 28.0),
                Align2::CENTER_CENTER,
                "No background yet. Choose one in the Scene panel.",
                theme::body(14.0),
                Color32::from_gray(190),
            );
        }
    }
    // The avatar is rendered offscreen on transparency, so it simply goes on top.
    if let Some(id) = state.avatar_texture_id {
        cover_image(painter, stage, RADIUS, id, stage.size(), Color32::WHITE);
    }
    let edge = widgets::mix(p.line, p.teal, live);
    painter.rect_stroke(stage, CornerRadius::same(RADIUS), Stroke::new(1.0 + live, edge), StrokeKind::Outside);

    let scale = ui.ctx().pixels_per_point();
    state.stage_px = [(stage.width() * scale).round() as u32, (stage.height() * scale).round() as u32];
}

/// Drag to move the avatar, scroll or pinch to zoom, double-click to go back to the default.
fn camera_controls(ui: &Ui, stage: Rect, state: &mut AppState) {
    let response = ui.interact(stage, ui.id().with("stage"), Sense::click_and_drag());
    let mut framing = state.framing_target;
    let per_point = state.view_span / framing.zoom / stage.height();
    if response.dragged() {
        let delta = response.drag_delta() * per_point;
        framing.x = (framing.x - delta.x).clamp(-1.0, 1.0);
        framing.y = (framing.y + delta.y).clamp(-0.75, 0.75);
        // Under the pointer means now, not eased.
        state.framing = framing;
        ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
    } else if response.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::Grab);
    }
    if response.contains_pointer() {
        let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta()));
        framing.zoom = (framing.zoom * (scroll * 0.0022).exp() * pinch).clamp(0.6, 7.0);
    }
    if response.double_clicked() {
        framing = FRAMINGS[DEFAULT_FRAMING].1;
    }
    state.framing_target = framing;
}

fn header_row(ui: &mut Ui, state: &mut AppState) {
    let p = pal(ui);
    ui.spacing_mut().item_spacing.x = 10.0;
    let toggle_label = if state.panel_open { "Hide panel (H)" } else { "Show panel (H)" };
    if icon_button(ui, icon::SIDEBAR, toggle_label, 36.0).clicked() {
        state.panel_open = !state.panel_open;
    }
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        if state.is_live() {
            chip(ui, Level::Ok, "Live");
        }
        let (level, text) = match state.tracking_state() {
            TrackingState::Live => (Level::Ok, "Tracking"),
            TrackingState::Searching => (Level::Warn, "Looking for you"),
            TrackingState::Off => (Level::Idle, "Not tracking"),
        };
        chip(ui, level, text);
        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
            ui.add(
                egui::Label::new(egui::RichText::new(&state.avatar_name).font(theme::bold(16.0)).color(p.text))
                    .truncate(),
            );
        });
    });
}

fn dock_row(ui: &mut Ui, dock: Rect, state: &mut AppState) {
    let p = pal(ui);
    ui.painter().rect(
        dock,
        CornerRadius::same(32),
        p.card,
        Stroke::new(1.0, p.line),
        StrokeKind::Inside,
    );
    let inner = dock.shrink2(vec2(12.0, 12.0));
    let running = state.tracking_running();
    ui.scope_builder(UiBuilder::new().max_rect(inner).layout(Layout::left_to_right(Align::Center)), |ui| {
        let (look, glyph, label) =
            if running { (Look::Running, icon::STOP, "Stop tracking") } else { (Look::Secondary, icon::FACE_SCAN, "Start tracking") };
        if button(ui, look, glyph, label, Some(158.0)).clicked() {
            state.toggle_tracking();
        }
        if icon_button(ui, icon::CROSSHAIR, "Recenter: this is me looking straight ahead (R)", 40.0).clicked() {
            state.calibration.recenter_requested = true;
        }
    });
    ui.scope_builder(UiBuilder::new().max_rect(inner).layout(Layout::right_to_left(Align::Center)), |ui| {
        let live = state.is_live();
        let (look, glyph, label) =
            if live { (Look::Running, icon::STOP, "Stop camera") } else { (Look::Primary, icon::BROADCAST, "Go live") };
        let response = button(ui, look, glyph, label, Some(132.0));
        if response.on_hover_text("Turn the virtual camera on or off (L)").clicked() {
            state.toggle_live();
        }
    });
    // Framing takes the middle when there's room for it.
    let middle = Rect::from_min_max(pos2(inner.left() + 214.0, inner.top()), pos2(inner.right() - 144.0, inner.bottom()));
    if middle.width() >= 230.0 {
        let width = middle.width().min(320.0);
        let slot = Rect::from_center_size(middle.center(), vec2(width, 38.0));
        ui.scope_builder(UiBuilder::new().max_rect(slot), |ui| {
            let now = state.framing_target;
            let near = |a: f32, b: f32| (a - b).abs() < 0.004;
            let current = FRAMINGS
                .iter()
                .position(|(_, f)| near(f.zoom, now.zoom) && near(f.x, now.x) && near(f.y, now.y));
            if let Some(i) = segmented_index(ui, "framing", current, &FRAMINGS.map(|(label, _)| ("", label))) {
                state.frame_to(FRAMINGS[i].1);
            }
        });
    }
}

fn toasts(ui: &Ui, stage: Rect, state: &mut AppState) {
    const HOLD: f64 = 5.0;
    const FADE: f64 = 0.25;
    let now = ui.input(|i| i.time);
    let p = pal(ui);
    let painter = ui.painter();
    let mut y = stage.top() + 16.0;
    state.toasts.retain_mut(|toast| {
        let age = now - *toast.shown_at.get_or_insert(now);
        if age > HOLD {
            return false;
        }
        let alpha = (age / FADE).min((HOLD - age) / FADE).clamp(0.0, 1.0) as f32;
        let color = toast.level.color(p);
        let galley = painter.layout(toast.text.clone(), theme::bold(14.0), p.text, stage.width() - 110.0);
        let size = galley.size() + vec2(58.0, 22.0);
        let rect = Rect::from_min_size(pos2(stage.center().x - size.x * 0.5, y - 10.0 * (1.0 - alpha)), size);
        let mut painter = painter.clone();
        painter.set_opacity(alpha);
        glow(&painter, rect, 20, 24.0, Color32::from_black_alpha(110));
        painter.rect(rect, CornerRadius::same(20), p.card, Stroke::new(1.0, widgets::mix(p.line, color, 0.6)), StrokeKind::Inside);
        let glyph = match toast.level {
            Level::Ok => icon::CHECK,
            Level::Idle => icon::INFO,
            Level::Warn | Level::Err => icon::WARNING,
        };
        painter.text(pos2(rect.left() + 26.0, rect.center().y), Align2::CENTER_CENTER, glyph, theme::body(18.0), color);
        painter.galley(rect.min + vec2(42.0, 11.0), galley, p.text);
        y += size.y + 8.0;
        true
    });
}
