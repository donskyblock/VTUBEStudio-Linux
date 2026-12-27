use egui::Ui;

use super::widgets::{button, caption, card, chip, command, hint, Look};
use crate::state::{AppState, VCAM_HEIGHT, VCAM_WIDTH};
use crate::theme::{self, icon, Level};

pub fn show(ui: &mut Ui, state: &mut AppState) {
    let live = state.is_live();
    card(ui, icon::BROADCAST, "Virtual camera", |ui| {
        hint(ui, "Your avatar and background, without any of these controls, as a webcam other apps can pick.");
        ui.horizontal(|ui| {
            if live {
                chip(ui, Level::Ok, "Live");
            } else if state.vcam_status.starts_with("fail") || state.vcam_status.starts_with("write") {
                chip(ui, Level::Err, "Couldn't start");
            } else {
                chip(ui, Level::Idle, "Off");
            }
            ui.label(format!("{VCAM_WIDTH} \u{d7} {VCAM_HEIGHT}"));
        });
        if !live && state.vcam_status != "stopped" {
            hint(ui, state.vcam_status.as_str());
        }
        caption(ui, "Device");
        ui.add_enabled(
            !live,
            egui::TextEdit::singleline(&mut state.vcam_device_path)
                .font(theme::mono(13.0))
                .margin(egui::Margin::symmetric(12, 8))
                .desired_width(f32::INFINITY),
        );
        ui.add_space(4.0);
        let width = ui.available_width();
        let (look, glyph, label) =
            if live { (Look::Running, icon::STOP, "Stop camera") } else { (Look::Primary, icon::BROADCAST, "Go live") };
        if button(ui, look, glyph, label, Some(width)).clicked() {
            state.toggle_live();
        }
    });
    card(ui, icon::INFO, "First time?", |ui| {
        hint(ui, "Linux needs the v4l2loopback module for a virtual camera. Run this once from the app's folder:");
        command(ui, "sudo scripts/setup_v4l2loopback.sh");
        hint(ui, format!("Then press Go live and pick {} as the camera in OBS, Discord or your browser.", state.vcam_device_path));
    });
}
