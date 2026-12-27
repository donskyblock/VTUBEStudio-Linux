use egui::{lerp, pos2, vec2, Align, Color32, Layout, Mesh, Sense, Shape, Stroke, Ui};

use super::widgets::{card, chip, hint, mix, segmented};
use crate::config::ThemeChoice;
use crate::state::AppState;
use crate::theme::{self, icon, pal, Level};

fn failed(status: &str) -> bool {
    let status = status.to_ascii_lowercase();
    ["fail", "unavailable", "error", "denied", "busy"].iter().any(|k| status.contains(k))
}

impl AppState {
    fn subsystems(&self) -> [(&'static str, bool, &str); 5] {
        [
            ("Webcam", self.capture.is_some() || self.demo.tracking, self.camera_status.as_str()),
            ("Face tracker", self.face_tracker.is_some() || self.demo.tracking, self.face_tracker_status.as_str()),
            ("Arm tracker", self.pose_tracker.is_some(), self.pose_tracker_status.as_str()),
            ("Phone link", self.phone_link.is_some(), self.phone_status.as_str()),
            ("Virtual camera", self.is_live(), self.vcam_status.as_str()),
        ]
    }

    pub fn has_problem(&self) -> bool {
        self.subsystems().iter().any(|(_, running, status)| !running && failed(status))
    }
}

pub fn show(ui: &mut Ui, state: &mut AppState) {
    card(ui, icon::PULSE, "Frame rate", |ui| {
        let p = pal(ui);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(format!("{:.0}", state.fps)).font(theme::display(30.0)));
            let ms = if state.fps > 0.0 { 1000.0 / state.fps } else { 0.0 };
            ui.label(egui::RichText::new(format!("frames a second, {ms:.1} ms each")).color(p.muted));
        });
        graph(ui, &state.fps_history);
    });
    card(ui, "", "Running", |ui| {
        for (name, running, status) in state.subsystems() {
            let (level, word) = if running {
                (Level::Ok, "On")
            } else if failed(status) {
                (Level::Err, "Problem")
            } else {
                (Level::Idle, "Off")
            };
            ui.horizontal(|ui| {
                ui.set_min_height(26.0);
                ui.label(name);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| chip(ui, level, word));
            });
            if level == Level::Err {
                hint(ui, status);
            }
        }
    });
    card(ui, "", "App", |ui| {
        let themes = [
            (ThemeChoice::Dark, icon::MOON, "Dark"),
            (ThemeChoice::Light, icon::SUN, "Light"),
            (ThemeChoice::System, icon::DESKTOP, "System"),
        ];
        segmented(ui, "theme", &mut state.theme, &themes);
        hint(ui, format!("Avatar: {}", state.avatar_status));
        hint(ui, format!("Settings: {}", home_relative(state.persister.path())));
        hint(ui, format!("Phone protocol {}. Shortcuts: H hides the panel, R recenters, L goes live.", vts_net::PROTOCOL_VERSION));
    });
}

/// `~/...` instead of the full home path: shorter, and safe to have on screen while streaming.
fn home_relative(path: &std::path::Path) -> String {
    match std::env::var_os("HOME").and_then(|home| path.strip_prefix(home).ok()) {
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}

fn graph(ui: &mut Ui, history: &std::collections::VecDeque<f32>) {
    let p = pal(ui);
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 56.0), Sense::hover());
    if history.len() < 2 {
        return;
    }
    let top = history.iter().copied().fold(60.0f32, f32::max) * 1.1;
    let points: Vec<_> = history
        .iter()
        .enumerate()
        .map(|(i, &fps)| {
            let x = i as f32 / (history.len() - 1) as f32;
            pos2(lerp(rect.x_range(), x), lerp(rect.bottom()..=rect.top(), fps / top))
        })
        .collect();
    let mut fill = Mesh::default();
    for (i, &at) in points.iter().enumerate() {
        fill.colored_vertex(at, p.violet.gamma_multiply(0.35));
        fill.colored_vertex(pos2(at.x, rect.bottom()), Color32::TRANSPARENT);
        if i > 0 {
            let v = 2 * i as u32;
            fill.add_triangle(v - 2, v - 1, v);
            fill.add_triangle(v - 1, v, v + 1);
        }
    }
    ui.painter().add(Shape::mesh(fill));
    ui.painter().add(Shape::line(points, Stroke::new(2.0, mix(p.pink, p.violet, 0.6))));
}
