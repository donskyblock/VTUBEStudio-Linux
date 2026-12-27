//! The window: a rail of panels on the left, the stage, and the dock under it.

mod avatar;
mod output;
mod scene;
mod stage;
mod status;
mod tracking;
pub mod widgets;

use egui::{pos2, vec2, Align2, CentralPanel, CornerRadius, CursorIcon, Frame, Key, Margin, Panel, Rect, Sense, Ui};
use vts_render::Framing;

use crate::config::ThemeChoice;
use crate::state::{AppState, TrackingState, UiTab};
use crate::theme::{self, icon, pal, Level};
use widgets::{gradient_rect, mix};

/// The camera presets in the dock.
pub const FRAMINGS: [(&str, Framing); 4] = [
    ("Full", Framing { zoom: 1.0, x: 0.0, y: 0.0 }),
    ("Waist", Framing { zoom: 2.0, x: 0.0, y: 0.235 }),
    ("Bust", Framing { zoom: 2.9, x: 0.0, y: 0.325 }),
    ("Face", Framing { zoom: 4.8, x: 0.0, y: 0.395 }),
];
pub const DEFAULT_FRAMING: usize = 2;

const RAIL_WIDTH: f32 = 84.0;
const PANEL_WIDTH: f32 = 372.0;

const TABS: [(UiTab, &str, &str, &str); 5] = [
    (UiTab::Avatar, icon::MASK, "Avatar", "Pick who's on screen."),
    (UiTab::Scene, icon::IMAGE, "Scene", "What's behind your avatar."),
    (UiTab::Tracking, icon::FACE_SCAN, "Tracking", "What moves your avatar."),
    (UiTab::Output, icon::BROADCAST, "Output", "Send it to OBS, Discord or a browser."),
    (UiTab::Status, icon::PULSE, "Status", "How everything is running."),
];

pub fn build(ui: &mut Ui, state: &mut AppState) {
    shortcuts(ui, state);
    let p = pal(ui);
    let screen = ui.max_rect();
    ui.painter().rect_filled(screen, CornerRadius::ZERO, p.bg);

    Panel::left("rail")
        .exact_size(RAIL_WIDTH)
        .resizable(false)
        .show_separator_line(false)
        .frame(Frame::new().fill(p.rail))
        .show(ui, |ui| rail(ui, state));

    let mut open = state.panel_open;
    Panel::left("panel")
        .exact_size(PANEL_WIDTH)
        .resizable(false)
        .show_separator_line(false)
        .frame(Frame::new().fill(p.panel))
        .show_collapsible(ui, &mut open, |ui| panel(ui, state));

    CentralPanel::default().frame(Frame::NONE).show(ui, |ui| stage::show(ui, state));
}

fn shortcuts(ui: &Ui, state: &mut AppState) {
    if ui.ctx().text_edit_focused() {
        return;
    }
    let (hide, recenter, live) = ui.input(|i| {
        let plain = i.modifiers.is_none();
        (
            plain && i.key_pressed(Key::H),
            plain && i.key_pressed(Key::R),
            plain && i.key_pressed(Key::L),
        )
    });
    if hide {
        state.panel_open = !state.panel_open;
    }
    if recenter {
        state.calibration.recenter_requested = true;
    }
    if live {
        state.toggle_live();
    }
}

fn rail(ui: &mut Ui, state: &mut AppState) {
    let p = pal(ui);
    ui.spacing_mut().item_spacing.y = 6.0;
    ui.vertical_centered(|ui| {
        ui.add_space(20.0);
        let (rect, _) = ui.allocate_exact_size(vec2(46.0, 46.0), Sense::hover());
        logo(ui, rect, state.is_live());
        ui.add_space(16.0);

        for (tab, icon, label, _) in TABS {
            let badge = match tab {
                UiTab::Tracking => match state.tracking_state() {
                    TrackingState::Live => Some(Level::Ok),
                    TrackingState::Searching => Some(Level::Warn),
                    TrackingState::Off => None,
                },
                UiTab::Output => state.is_live().then_some(Level::Ok),
                UiTab::Status => state.has_problem().then_some(Level::Err),
                _ => None,
            };
            let selected = state.panel_open && state.ui_tab == tab;
            if rail_item(ui, icon, label, selected, badge) {
                // Clicking the open tab again puts the panel away.
                state.panel_open = !selected;
                state.ui_tab = tab;
            }
        }
    });

    let bottom = Rect::from_center_size(pos2(ui.max_rect().center().x, ui.max_rect().bottom() - 38.0), vec2(40.0, 40.0));
    let (glyph, label, next) = match state.theme {
        ThemeChoice::Dark => (icon::MOON, "Theme: dark", ThemeChoice::Light),
        ThemeChoice::Light => (icon::SUN, "Theme: light", ThemeChoice::System),
        ThemeChoice::System => (icon::DESKTOP, "Theme: follows your system", ThemeChoice::Dark),
    };
    let response = ui.interact(bottom, ui.id().with("theme"), Sense::click());
    widgets::paint_icon_button(ui, bottom, &response, glyph);
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, label));
    if response.on_hover_text(label).on_hover_cursor(CursorIcon::PointingHand).clicked() {
        state.theme = next;
    }
    ui.painter().vline(ui.max_rect().right(), ui.max_rect().y_range(), egui::Stroke::new(1.0, p.line.gamma_multiply(0.6)));
}

/// The app icon: a lens ring and a tracking dot. The dot lights up while the camera is live.
fn logo(ui: &Ui, rect: Rect, live: bool) {
    let p = pal(ui);
    let on = ui.ctx().animate_bool(ui.id().with("logo"), live);
    let c = rect.center();
    widgets::glow(ui.painter(), rect.shrink(8.0), 15, 18.0, p.pink.gamma_multiply(0.35));
    let ring: Vec<_> = (0..64)
        .map(|i| {
            let a = i as f32 / 64.0 * std::f32::consts::TAU;
            c + 14.0 * vec2(a.cos(), a.sin())
        })
        .collect();
    widgets::gradient_loop(ui.painter(), &ring, 6.0, |at| mix(p.pink, p.violet, 0.5 + (at.x - c.x) / 28.0));
    let dot = c + vec2(14.0, -14.0);
    ui.painter().circle_filled(dot, 7.5, p.rail);
    ui.painter().circle_filled(dot, 4.5 + 5.0 * on, p.teal.gamma_multiply(0.25 * on));
    ui.painter().circle_filled(dot, 4.5, p.teal);
}

fn rail_item(ui: &mut Ui, icon: &str, label: &str, selected: bool, badge: Option<Level>) -> bool {
    let p = pal(ui);
    let (rect, response) = ui.allocate_exact_size(vec2(68.0, 62.0), Sense::click());
    let on = ui.ctx().animate_bool_responsive(response.id, selected);
    let hover = ui.ctx().animate_bool_responsive(response.id.with("hover"), response.hovered() || response.has_focus());
    let pill = Rect::from_center_size(rect.center_top() + vec2(0.0, 20.0), vec2(48.0 + 6.0 * on, 34.0));
    if on > 0.0 {
        widgets::glow(ui.painter(), pill.shrink(4.0), 16, 18.0, p.violet.gamma_multiply(0.40 * on));
        gradient_rect(ui.painter(), pill, 17.0, p.pink.gamma_multiply(on), p.violet.gamma_multiply(on));
    }
    ui.painter().rect_filled(pill, CornerRadius::same(17), p.well.gamma_multiply(hover * (1.0 - on)));
    let idle = mix(p.muted, p.text, hover);
    ui.painter().text(pill.center(), Align2::CENTER_CENTER, icon, theme::body(21.0), mix(idle, p.on_accent, on));
    ui.painter().text(rect.center_bottom() - vec2(0.0, 13.0), Align2::CENTER_CENTER, label, theme::bold(12.0), mix(idle, p.text, on));
    if let Some(level) = badge {
        let at = pill.right_top() + vec2(-6.0, 5.0);
        ui.painter().circle_filled(at, 7.0, p.rail);
        ui.painter().circle_filled(at, 4.5, level.color(p));
    }
    if response.has_focus() {
        ui.painter().rect_stroke(rect, CornerRadius::same(14), egui::Stroke::new(2.0, p.violet), egui::StrokeKind::Inside);
    }
    response.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::RadioButton, true, selected, label));
    response.on_hover_cursor(CursorIcon::PointingHand).clicked()
}

fn panel(ui: &mut Ui, state: &mut AppState) {
    let p = pal(ui);
    let (_, _, title, about) = TABS[TABS.iter().position(|t| t.0 == state.ui_tab).unwrap_or(0)];
    Frame::new().inner_margin(Margin { left: 22, right: 22, top: 24, bottom: 10 }).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 5.0;
        ui.label(egui::RichText::new(title).font(theme::display(21.0)));
        ui.label(egui::RichText::new(about).size(14.0).color(p.muted));
    });
    egui::ScrollArea::vertical()
        .id_salt(title)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            Frame::new().inner_margin(Margin { left: 16, right: 16, top: 6, bottom: 20 }).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing.y = 12.0;
                match state.ui_tab {
                    UiTab::Avatar => avatar::show(ui, state),
                    UiTab::Scene => scene::show(ui, state),
                    UiTab::Tracking => tracking::show(ui, state),
                    UiTab::Output => output::show(ui, state),
                    UiTab::Status => status::show(ui, state),
                }
            });
        });
}
