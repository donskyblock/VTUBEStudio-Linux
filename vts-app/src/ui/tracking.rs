use std::collections::HashMap;

use egui::{pos2, vec2, Color32, CornerRadius, Rect, Sense, Ui};

use super::widgets::{
    button, caption, card, chip, cover_image, face_gauge, folding_card, hint, icon_button, meter, segmented, slider,
    toggle, Look,
};
use crate::calibration::{AxisCal, BodyDynamics, TrackingCalibration};
use crate::state::{switch_tracking_source, AppState, TrackingSource, TrackingState};
use crate::theme::{self, icon, pal, Level};

/// The signals worth watching, in plain words.
const METERS: [(&str, &[&str]); 5] = [
    ("Mouth open", &["jawOpen"]),
    ("Smile", &["mouthSmileLeft", "mouthSmileRight"]),
    ("Left eye shut", &["eyeBlinkLeft"]),
    ("Right eye shut", &["eyeBlinkRight"]),
    ("Brows up", &["browInnerUp", "browOuterUpLeft", "browOuterUpRight"]),
];

pub fn show(ui: &mut Ui, state: &mut AppState) {
    card(ui, "", "", |ui| {
        let previous = state.tracking_source;
        let sources = [(TrackingSource::Webcam, icon::WEBCAM, "Webcam"), (TrackingSource::Phone, icon::PHONE, "Phone")];
        if segmented(ui, "source", &mut state.tracking_source, &sources) {
            switch_tracking_source(state, previous);
        }
        ui.add_space(2.0);
        monitor(ui, state);
        readout(ui, state);
        let running = state.tracking_running();
        let (look, glyph, label) = match (running, state.tracking_source) {
            (true, _) => (Look::Running, icon::STOP, "Stop tracking"),
            (false, TrackingSource::Webcam) => (Look::Primary, icon::FACE_SCAN, "Start tracking"),
            (false, TrackingSource::Phone) => (Look::Primary, icon::PHONE, "Wait for a phone"),
        };
        ui.add_space(4.0);
        let width = ui.available_width();
        if button(ui, look, glyph, label, Some(width)).clicked() {
            state.toggle_tracking();
        }
    });
    match state.tracking_source {
        TrackingSource::Webcam => webcam(ui, state),
        TrackingSource::Phone => phone(ui, state),
    }
    calibration(ui, state);
    motion(ui, state);
}

/// The tracker's view of you: a schematic face, or the raw camera if you ask for it.
fn monitor(ui: &mut Ui, state: &mut AppState) {
    let p = pal(ui);
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 176.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(14), p.panel);
    let camera = state.camera_texture.as_ref().filter(|_| state.show_camera_preview);
    match camera {
        Some(texture) => cover_image(ui.painter(), rect, 14, texture.id(), texture.size_vec2(), Color32::WHITE),
        None => face_gauge(ui, rect, state.last_head_angles, state.signals.as_ref()),
    }
    if state.tracking_source == TrackingSource::Webcam {
        let corner = Rect::from_center_size(rect.right_bottom() - vec2(24.0, 24.0), vec2(32.0, 32.0));
        let (glyph, label) = if state.show_camera_preview {
            (icon::EYE_OFF, "Hide the camera picture")
        } else {
            (icon::EYE, "Show the camera picture")
        };
        ui.scope_builder(egui::UiBuilder::new().max_rect(corner), |ui| {
            if icon_button(ui, glyph, label, 32.0).clicked() {
                state.show_camera_preview = !state.show_camera_preview;
                state.camera_texture = None;
            }
        });
    }
}

fn readout(ui: &mut Ui, state: &AppState) {
    match (state.tracking_state(), &state.signals) {
        (TrackingState::Live, Some(signals)) => meters(ui, signals),
        (TrackingState::Searching, _) if state.tracking_source == TrackingSource::Webcam && state.face_tracker.is_none() => {
            hint(ui, "The camera is on, but face tracking isn't set up yet. Run scripts/setup_mediapipe.sh once, then start again.")
        }
        (TrackingState::Searching, _) => match state.tracking_source {
            TrackingSource::Webcam => hint(ui, "No face in view. Check the light and face the camera."),
            TrackingSource::Phone => hint(ui, "Waiting for a phone to connect."),
        },
        _ => hint(ui, "Your avatar follows your head, eyes and mouth. The picture never leaves this computer."),
    }
}

fn meters(ui: &mut Ui, signals: &HashMap<String, f32>) {
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        for (label, names) in METERS {
            let value = names.iter().filter_map(|n| signals.get(*n)).fold(0.0f32, |a, &b| a.max(b));
            meter(ui, label, value);
        }
    });
}

fn webcam(ui: &mut Ui, state: &mut AppState) {
    card(ui, icon::WEBCAM, "Camera", |ui| {
        let running = state.capture.is_some();
        if state.devices.is_empty() {
            hint(ui, "No cameras found.");
        }
        ui.horizontal(|ui| {
            let width = ui.available_width() - 44.0;
            ui.add_enabled_ui(!running && !state.devices.is_empty(), |ui| {
                let name = state.devices.get(state.selected_device).map_or("None", |d| d.name.as_str());
                egui::ComboBox::from_id_salt("camera").width(width).truncate().selected_text(name).show_ui(ui, |ui| {
                    for (i, device) in state.devices.iter().enumerate() {
                        ui.selectable_value(&mut state.selected_device, i, &device.name);
                    }
                });
            });
            if icon_button(ui, icon::RESET, "Look for cameras again", 34.0).clicked() {
                state.refresh_devices();
            }
        });
        let mut body = state.body_tracking_enabled;
        if toggle(ui, &mut body, "Follow my arms too") {
            state.set_body_tracking(body);
        }
        hint(ui, "A rough guess from one camera, with no sense of depth.");
        if let Some(tracker) = &state.pose_tracker {
            let mut smoothing = tracker.pose_smoothing();
            slider(ui, &mut smoothing, 0.0..=0.9, "Arm smoothing", "Higher is steadier but slower to react.");
            tracker.set_smoothing(smoothing);
        }
        if state.body_tracking_enabled && state.pose_tracker_status.starts_with("unavailable") {
            hint(ui, format!("Arm tracking {}", state.pose_tracker_status));
        }
    });
}

fn phone(ui: &mut Ui, state: &mut AppState) {
    card(ui, icon::PHONE, "Connect a phone", |ui| {
        hint(ui, "The companion apps aren't out yet. The protocol is published, so you can also build your own.");
        let Some(link) = &state.phone_link else {
            ui.horizontal(|ui| {
                ui.label("Port");
                ui.add(egui::DragValue::new(&mut state.phone_port).range(1024..=65535));
            });
            return;
        };
        let status = link.status();
        match &status.peer {
            Some(peer) => {
                ui.horizontal(|ui| {
                    chip(ui, Level::Ok, &peer.device);
                    ui.label(format!("{:.0} updates a second", status.frame_hz));
                });
            }
            None => {
                caption(ui, "On Wi-Fi, point the app at");
                let addresses = vts_net::local_ipv4_addresses();
                if addresses.is_empty() {
                    hint(ui, "No network address found.");
                }
                for ip in addresses.iter().take(3) {
                    super::widgets::command(ui, &format!("{ip}:{}", state.phone_port));
                }
            }
        }
        let mut usb = state.adb_bridge.is_some();
        if toggle(ui, &mut usb, "Android over USB (adb)") {
            state.adb_bridge = usb.then(|| vts_net::adb::AdbBridge::start(state.phone_port));
        }
        if let Some(bridge) = &state.adb_bridge {
            let s = bridge.status();
            if !s.adb_present {
                hint(ui, "adb isn't installed. Get Android platform-tools, then plug the phone in again.");
            } else if let Some(serial) = &s.tunnel_serial {
                hint(ui, format!("Tunnel open to {serial}. Point the app at 127.0.0.1:{}.", state.phone_port));
            } else if let Some(error) = &s.last_error {
                hint(ui, error.as_str());
            } else {
                hint(ui, format!("{} device(s) found, no tunnel yet.", s.devices.len()));
            }
        }
    });
}

fn calibration(ui: &mut Ui, state: &mut AppState) {
    folding_card(ui, icon::SLIDERS, "Head calibration", |ui| {
        ui.horizontal(|ui| {
            if button(ui, Look::Secondary, icon::CROSSHAIR, "Recenter", None).clicked() {
                state.calibration.recenter_requested = true;
            }
            if button(ui, Look::Quiet, icon::RESET, "Reset", None).clicked() {
                state.calibration = match state.tracking_source {
                    TrackingSource::Phone => TrackingCalibration::for_phone(),
                    TrackingSource::Webcam => TrackingCalibration::default(),
                };
            }
        });
        slider(ui, &mut state.calibration.smoothing, 0.0..=0.95, "Smoothing", "0 follows you instantly. Higher is steadier.");
        let angles = state.last_head_angles;
        axis(ui, "Turn", angles.map(|a| a[0]), &mut state.calibration.yaw);
        axis(ui, "Nod", angles.map(|a| a[1]), &mut state.calibration.pitch);
        axis(ui, "Tilt", angles.map(|a| a[2]), &mut state.calibration.roll);
    });
}

fn axis(ui: &mut Ui, label: &str, angle: Option<f32>, axis: &mut AxisCal) {
    let p = pal(ui);
    ui.add_space(4.0);
    let line = ui.available_rect_before_wrap();
    ui.painter().hline(line.x_range(), line.top(), egui::Stroke::new(1.0, p.line));
    ui.add_space(6.0);
    ui.push_id(label, |ui| {
        toggle(ui, &mut axis.enabled, label);
        if let Some(angle) = angle {
            let y = ui.min_rect().top() + 14.0;
            ui.painter().text(
                pos2(ui.min_rect().left() + 56.0, y),
                egui::Align2::LEFT_CENTER,
                format!("{angle:+.0}\u{b0}"),
                theme::mono(12.5),
                p.muted,
            );
        }
        ui.add_enabled_ui(axis.enabled, |ui| {
            toggle(ui, &mut axis.invert, "Flip direction");
            slider(ui, &mut axis.gain, 0.0..=3.0, "Strength", "1 matches your real head.");
        });
    });
}

fn motion(ui: &mut Ui, state: &mut AppState) {
    card(ui, icon::WIND, "Body motion", |ui| {
        slider(
            ui,
            &mut state.body_dynamics.head_follow,
            0.0..=0.9,
            "Lean with my head",
            "How far the neck, chest and spine turn with your head.",
        );
        slider(ui, &mut state.body_dynamics.idle_motion, 0.0..=1.0, "Breathing and sway", "Keeps the avatar alive while you sit still.");
        if button(ui, Look::Quiet, icon::RESET, "Reset", None).clicked() {
            state.body_dynamics = BodyDynamics::default();
        }
    });
}
