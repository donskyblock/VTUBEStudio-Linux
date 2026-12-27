//! The app's own controls: cards, gradient buttons, segmented switches, sliders, meters.

use egui::{
    lerp, pos2, vec2, Align, Align2, Color32, CornerRadius, CursorIcon, FontId, Layout, Margin, Mesh,
    Painter, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, TextureId, Ui, UiBuilder, Vec2,
    WidgetInfo, WidgetType,
};

use crate::theme::{self, icon, pal, Level, Palette};

pub const CARD_RADIUS: u8 = 18;

pub fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    a.lerp_to_gamma(b, t.clamp(0.0, 1.0))
}

/// Points around a rounded rectangle, clockwise.
fn rounded_outline(rect: Rect, radius: f32) -> Vec<Pos2> {
    const STEPS: usize = 10;
    let r = radius.min(rect.width() * 0.5).min(rect.height() * 0.5);
    let corners = [
        (pos2(rect.right() - r, rect.top() + r), -90f32),
        (pos2(rect.right() - r, rect.bottom() - r), 0.0),
        (pos2(rect.left() + r, rect.bottom() - r), 90.0),
        (pos2(rect.left() + r, rect.top() + r), 180.0),
    ];
    let mut points = Vec::with_capacity(4 * (STEPS + 1));
    for (centre, from) in corners {
        for i in 0..=STEPS {
            let a = (from + 90.0 * i as f32 / STEPS as f32).to_radians();
            points.push(centre + r * vec2(a.cos(), a.sin()));
        }
    }
    points
}

/// Fills a rounded rectangle with a left-to-right gradient, with a feathered edge (egui only
/// anti-aliases its own shapes, and those can't hold a gradient).
pub fn gradient_rect(painter: &Painter, rect: Rect, radius: f32, from: Color32, to: Color32) {
    gradient_fill(painter, rect, radius, |p| {
        mix(from, to, (p.x - rect.left()) / rect.width().max(1.0))
    });
}

pub fn gradient_fill(painter: &Painter, rect: Rect, radius: f32, color_at: impl Fn(Pos2) -> Color32) {
    if !rect.is_positive() {
        return;
    }
    let feather = 0.5 / painter.pixels_per_point();
    let inner = rounded_outline(rect.shrink(feather), radius - feather);
    let outer = rounded_outline(rect.expand(feather), radius + feather);
    let n = inner.len() as u32;
    let mut mesh = Mesh::default();
    mesh.colored_vertex(rect.center(), color_at(rect.center()));
    for &p in &inner {
        mesh.colored_vertex(p, color_at(p));
    }
    for &p in &outer {
        mesh.colored_vertex(p, Color32::TRANSPARENT);
    }
    for i in 0..n {
        let j = (i + 1) % n;
        mesh.add_triangle(0, 1 + i, 1 + j);
        mesh.add_triangle(1 + i, 1 + n + i, 1 + j);
        mesh.add_triangle(1 + j, 1 + n + i, 1 + n + j);
    }
    painter.add(Shape::mesh(mesh));
}

/// A soft coloured light behind something.
pub fn glow(painter: &Painter, rect: Rect, radius: u8, blur: f32, color: Color32) {
    gradient_glow(painter, rect, radius as f32, blur, color, color);
}

/// Light that spills `blur` points past `rect` and fades out smoothly. (egui's own blur falls off
/// in a straight line, which leaves a visible edge at large sizes.)
pub fn gradient_glow(painter: &Painter, rect: Rect, radius: f32, blur: f32, from: Color32, to: Color32) {
    const RINGS: u32 = 12;
    if !rect.is_positive() {
        return;
    }
    let mut mesh = Mesh::default();
    let color = |p: Pos2, a: f32| mix(from, to, (p.x - rect.left()) / rect.width()).gamma_multiply(a);
    mesh.colored_vertex(rect.center(), color(rect.center(), 1.0));
    let mut n = 0;
    for ring in 0..=RINGS {
        let t = ring as f32 / RINGS as f32;
        let fall = (1.0 - t) * (1.0 - t) * (1.0 + 2.0 * t);
        let points = rounded_outline(rect.expand(blur * t), radius + blur * t);
        n = points.len() as u32;
        for p in points {
            mesh.colored_vertex(p, color(p, fall * fall));
        }
    }
    for i in 0..n {
        let j = (i + 1) % n;
        mesh.add_triangle(0, 1 + i, 1 + j);
        for ring in 0..RINGS {
            let (a, b) = (1 + ring * n, 1 + (ring + 1) * n);
            mesh.add_triangle(a + i, b + i, a + j);
            mesh.add_triangle(a + j, b + i, b + j);
        }
    }
    painter.add(Shape::mesh(mesh));
}

/// A closed stroke whose colour can change along its length. `points` go around once.
pub fn gradient_loop(painter: &Painter, points: &[Pos2], width: f32, color_at: impl Fn(Pos2) -> Color32) {
    let n = points.len();
    let feather = 0.5 / painter.pixels_per_point();
    let half = width * 0.5;
    let mut mesh = Mesh::default();
    for i in 0..n {
        let along = points[(i + 1) % n] - points[(i + n - 1) % n];
        let out = vec2(along.y, -along.x).normalized();
        let color = color_at(points[i]);
        mesh.colored_vertex(points[i] + out * (half + feather), Color32::TRANSPARENT);
        mesh.colored_vertex(points[i] + out * (half - feather), color);
        mesh.colored_vertex(points[i] - out * (half - feather), color);
        mesh.colored_vertex(points[i] - out * (half + feather), Color32::TRANSPARENT);
    }
    for i in 0..n as u32 {
        let (a, b) = (4 * i, 4 * ((i + 1) % n as u32));
        for k in 0..3 {
            mesh.add_triangle(a + k, a + k + 1, b + k);
            mesh.add_triangle(b + k, a + k + 1, b + k + 1);
        }
    }
    painter.add(Shape::mesh(mesh));
}

/// A texture cropped to fill `rect`, with rounded corners.
pub fn cover_image(painter: &Painter, rect: Rect, radius: u8, id: TextureId, size: Vec2, tint: Color32) {
    let scale = (rect.width() / size.x).max(rect.height() / size.y);
    let used = vec2(rect.width() / (size.x * scale), rect.height() / (size.y * scale));
    let uv = Rect::from_center_size(pos2(0.5, 0.5), used);
    painter.add(
        egui::epaint::RectShape::filled(rect, CornerRadius::same(radius), tint).with_texture(id, uv),
    );
}

fn focus_ring(ui: &Ui, response: &Response, rect: Rect, radius: u8) {
    if response.has_focus() {
        let p = pal(ui);
        ui.painter().rect_stroke(
            rect.expand(2.0),
            CornerRadius::same(radius.saturating_add(2)),
            Stroke::new(2.0, p.violet),
            StrokeKind::Outside,
        );
    }
}

fn text_width(ui: &Ui, text: &str, font: FontId) -> f32 {
    ui.painter().layout_no_wrap(text.to_owned(), font, Color32::WHITE).size().x
}

/// Draws an icon and a label as one centred group.
fn icon_label(ui: &Ui, rect: Rect, icon: &str, label: &str, size: f32, color: Color32) {
    let gap = if icon.is_empty() || label.is_empty() { 0.0 } else { 7.0 };
    let icon_font = theme::body(size + 3.0);
    let icon_w = if icon.is_empty() { 0.0 } else { text_width(ui, icon, icon_font.clone()) };
    let label_w = text_width(ui, label, theme::bold(size));
    let mut x = rect.center().x - (icon_w + gap + label_w) * 0.5;
    if !icon.is_empty() {
        ui.painter().text(pos2(x, rect.center().y), Align2::LEFT_CENTER, icon, icon_font, color);
        x += icon_w + gap;
    }
    ui.painter().text(pos2(x, rect.center().y), Align2::LEFT_CENTER, label, theme::bold(size), color);
}

#[derive(Clone, Copy, PartialEq)]
pub enum Look {
    /// Accent gradient with a glow: the one main action in view.
    Primary,
    Secondary,
    /// No fill until hovered.
    Quiet,
    /// A running thing that this button stops.
    Running,
}

/// A pill button. `width` of `None` fits the label.
pub fn button(ui: &mut Ui, look: Look, icon: &str, label: &str, width: Option<f32>) -> Response {
    let height = if look == Look::Primary || look == Look::Running { 40.0 } else { 34.0 };
    let size = if height > 36.0 { 15.0 } else { 14.0 };
    let natural = text_width(ui, label, theme::bold(size))
        + if icon.is_empty() { 0.0 } else { size + 10.0 }
        + height * 0.9;
    let width = width.unwrap_or(natural);
    let (rect, response) = ui.allocate_exact_size(vec2(width, height), Sense::click());
    paint_button(ui, rect, &response, look, icon, label, size);
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), label));
    response.on_hover_cursor(CursorIcon::PointingHand)
}

fn paint_button(ui: &Ui, rect: Rect, response: &Response, look: Look, icon: &str, label: &str, size: f32) {
    let p = pal(ui);
    let hover = ui.ctx().animate_bool_responsive(response.id, response.hovered() || response.has_focus());
    let rect = if response.is_pointer_button_down_on() { rect.shrink(1.5) } else { rect };
    let radius = (rect.height() * 0.5) as u8;
    let painter = ui.painter();
    let color = match look {
        Look::Primary => {
            let light = |c: Color32| c.gamma_multiply(0.45 + 0.25 * hover);
            gradient_glow(painter, rect.shrink(2.0), radius as f32, 18.0 + 8.0 * hover, light(p.pink), light(p.violet));
            let lift = |c| mix(c, Color32::WHITE, 0.14 * hover);
            gradient_rect(painter, rect, radius as f32, lift(p.pink), lift(p.violet));
            p.on_accent
        }
        Look::Running => {
            painter.rect(
                rect,
                CornerRadius::same(radius),
                mix(p.card, p.teal, 0.12 + 0.10 * hover),
                Stroke::new(1.5, p.teal.gamma_multiply(0.8)),
                StrokeKind::Inside,
            );
            p.teal
        }
        Look::Secondary => {
            painter.rect_filled(rect, CornerRadius::same(radius), mix(p.well, p.well_hover, hover));
            p.text
        }
        Look::Quiet => {
            painter.rect_filled(rect, CornerRadius::same(radius), p.well.gamma_multiply(hover));
            mix(p.muted, p.text, hover)
        }
    };
    icon_label(ui, rect, icon, label, size, color);
    focus_ring(ui, response, rect, radius);
}

/// A round icon-only button. `label` is what screen readers and the tooltip say.
pub fn icon_button(ui: &mut Ui, icon: &str, label: &str, size: f32) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), Sense::click());
    paint_icon_button(ui, rect, &response, icon);
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), label));
    response.on_hover_text(label).on_hover_cursor(CursorIcon::PointingHand)
}

pub fn paint_icon_button(ui: &Ui, rect: Rect, response: &Response, icon: &str) {
    let p = pal(ui);
    let hover = ui.ctx().animate_bool_responsive(response.id, response.hovered() || response.has_focus());
    let radius = (rect.height() * 0.5) as u8;
    ui.painter().rect_filled(rect, CornerRadius::same(radius), mix(p.well, p.well_hover, hover));
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        icon,
        theme::body(rect.height() * 0.48),
        mix(p.muted, p.text, hover),
    );
    focus_ring(ui, response, rect, radius);
}

/// A titled card. `icon` may be empty.
pub fn card<R>(ui: &mut Ui, icon: &str, title: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    let p = pal(ui);
    card_frame(p)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            if !title.is_empty() {
                card_title(ui, icon, title);
                ui.add_space(2.0);
            }
            add(ui)
        })
        .inner
}

fn card_frame(p: &Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(p.card)
        .stroke(Stroke::new(1.0, p.line))
        .corner_radius(CornerRadius::same(CARD_RADIUS))
        .inner_margin(Margin::same(16))
}

fn card_title(ui: &mut Ui, icon: &str, title: &str) {
    let p = pal(ui);
    ui.spacing_mut().interact_size.y = 22.0;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        if !icon.is_empty() {
            ui.label(egui::RichText::new(icon).font(theme::body(18.0)).color(p.accent_ink));
        }
        ui.label(egui::RichText::new(title).font(theme::bold(15.0)));
    });
}

/// A card whose body folds away. Starts closed: it's for tuning, not for every session.
pub fn folding_card(ui: &mut Ui, icon: &str, title: &str, add: impl FnOnce(&mut Ui)) {
    let p = pal(ui);
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        let id = ui.make_persistent_id(title);
        let mut fold =
            egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, false);
        let (rect, response) =
            ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::click());
        ui.scope_builder(
            UiBuilder::new().max_rect(rect).layout(Layout::left_to_right(Align::Center)),
            |ui| card_title(ui, icon, title),
        );
        let openness = fold.openness(ui.ctx());
        let centre = pos2(rect.right() - 8.0, rect.center().y);
        let tip = lerp(1.0..=-1.0, openness) * 2.5;
        let color = if response.hovered() { p.text } else { p.muted };
        for side in [-1.0, 1.0] {
            ui.painter().line_segment(
                [centre + vec2(0.0, tip), centre + vec2(side * 5.0, -tip)],
                Stroke::new(2.0, color),
            );
        }
        focus_ring(ui, &response, rect, 8);
        if response.clicked() {
            fold.toggle(ui);
        }
        response.widget_info(|| WidgetInfo::labeled(WidgetType::CollapsingHeader, true, title));
        response.on_hover_cursor(CursorIcon::PointingHand);
        fold.show_body_unindented(ui, |ui| {
            ui.add_space(6.0);
            add(ui);
        });
    });
}

/// Small explanatory text.
pub fn hint(ui: &mut Ui, text: impl Into<String>) {
    let color = pal(ui).muted;
    ui.add(egui::Label::new(egui::RichText::new(text).size(13.0).color(color)).wrap());
}

/// A label for a group of controls inside a card.
pub fn caption(ui: &mut Ui, text: &str) {
    let color = pal(ui).muted;
    ui.label(egui::RichText::new(text).font(theme::bold(13.0)).color(color));
}

/// One choice out of a few, as a pill with a sliding highlight. Returns true if it changed.
pub fn segmented<T: PartialEq + Copy>(
    ui: &mut Ui,
    id: &str,
    value: &mut T,
    options: &[(T, &str, &str)],
) -> bool {
    let current = options.iter().position(|(v, ..)| v == value);
    let labels: Vec<_> = options.iter().map(|&(_, icon, label)| (icon, label)).collect();
    match segmented_index(ui, id, current, &labels) {
        Some(i) if Some(i) != current => {
            *value = options[i].0;
            true
        }
        _ => false,
    }
}

/// [`segmented`] by index, where nothing may be selected. Returns the clicked option.
pub fn segmented_index(
    ui: &mut Ui,
    id: &str,
    current: Option<usize>,
    options: &[(&str, &str)],
) -> Option<usize> {
    let p = pal(ui);
    let id = ui.make_persistent_id(id);
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 38.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(19), p.well);
    let track = rect.shrink(3.0);
    let cell_w = track.width() / options.len() as f32;
    let cell = |i: f32| Rect::from_min_size(track.min + vec2(cell_w * i, 0.0), vec2(cell_w, track.height()));

    let shown = ui.ctx().animate_bool_responsive(id.with("shown"), current.is_some());
    // Remember where the highlight was, so it can fade out in place.
    let last = ui.data_mut(|d| {
        let slot = d.get_temp_mut_or(id.with("last"), current.unwrap_or(0));
        *slot = current.unwrap_or(*slot);
        *slot
    });
    let at = ui.ctx().animate_value_with_time(id.with("at"), last as f32, 0.16);
    if shown > 0.0 {
        let fade = |c: Color32| c.gamma_multiply(shown);
        gradient_rect(ui.painter(), cell(at), 16.0, fade(p.pink), fade(p.violet));
    }

    let mut clicked = None;
    for (i, (icon, label)) in options.iter().enumerate() {
        let cell = cell(i as f32);
        let response = ui.interact(cell, id.with(i), Sense::click());
        let near = (1.0 - (at - i as f32).abs()).clamp(0.0, 1.0) * shown;
        let base = if response.hovered() { p.text } else { p.muted };
        icon_label(ui, cell, icon, label, 13.5, mix(base, p.on_accent, near));
        focus_ring(ui, &response, cell, 16);
        response.widget_info(|| {
            WidgetInfo::selected(WidgetType::RadioButton, ui.is_enabled(), current == Some(i), *label)
        });
        if response.on_hover_cursor(CursorIcon::PointingHand).clicked() {
            clicked = Some(i);
        }
    }
    clicked
}

/// A labelled on/off switch across the full width. Returns true if it changed.
pub fn toggle(ui: &mut Ui, value: &mut bool, label: &str) -> bool {
    let p = pal(ui);
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 28.0), Sense::click());
    if response.clicked() {
        *value = !*value;
    }
    let on = ui.ctx().animate_bool_responsive(response.id, *value);
    ui.painter().text(rect.left_center(), Align2::LEFT_CENTER, label, theme::body(14.0), p.text);
    let track = Rect::from_min_size(pos2(rect.right() - 44.0, rect.center().y - 12.0), vec2(44.0, 24.0));
    ui.painter().rect_filled(
        track,
        CornerRadius::same(12),
        if response.hovered() { p.well_hover } else { p.well },
    );
    if on > 0.0 {
        gradient_rect(ui.painter(), track, 12.0, p.pink.gamma_multiply(on), p.violet.gamma_multiply(on));
    }
    let knob = pos2(lerp(track.left() + 12.0..=track.right() - 12.0, on), track.center().y);
    ui.painter().circle_filled(knob, 8.5, mix(p.muted, Color32::WHITE, on));
    focus_ring(ui, &response, track, 12);
    response.widget_info(|| WidgetInfo::selected(WidgetType::Checkbox, ui.is_enabled(), *value, label));
    let changed = response.clicked();
    response.on_hover_cursor(CursorIcon::PointingHand);
    changed
}

/// A labelled slider. The number on the right can be dragged, or clicked and typed into.
pub fn slider(ui: &mut Ui, value: &mut f32, range: std::ops::RangeInclusive<f32>, label: &str, tip: &str) {
    let p = pal(ui);
    let (lo, hi) = (*range.start(), *range.end());
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.horizontal(|ui| {
            let text = ui.label(label);
            if !tip.is_empty() {
                text.on_hover_text(tip);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().interact_size = vec2(46.0, 22.0);
                ui.spacing_mut().button_padding = vec2(6.0, 2.0);
                ui.add(egui::DragValue::new(value).range(range.clone()).speed((hi - lo) * 0.004).fixed_decimals(2));
            });
        });
        let (rect, mut response) =
            ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::click_and_drag());
        let track = Rect::from_center_size(rect.center(), vec2(rect.width() - 16.0, 6.0));
        if let Some(pointer) = response.interact_pointer_pos() {
            *value = lerp(lo..=hi, ((pointer.x - track.left()) / track.width()).clamp(0.0, 1.0));
            response.mark_changed();
        }
        if response.has_focus() {
            let steps = ui.input(|i| {
                i.num_presses(egui::Key::ArrowRight) as f32 - i.num_presses(egui::Key::ArrowLeft) as f32
            });
            ui.memory_mut(|m| {
                m.set_focus_lock_filter(
                    response.id,
                    egui::EventFilter { horizontal_arrows: true, ..Default::default() },
                )
            });
            *value = (*value + steps * (hi - lo) * 0.02).clamp(lo, hi);
        }
        let t = ((*value - lo) / (hi - lo)).clamp(0.0, 1.0);
        let hot = ui.ctx().animate_bool_responsive(response.id, response.hovered() || response.dragged());
        ui.painter().rect_filled(track, CornerRadius::same(3), p.well);
        let knob = pos2(lerp(track.left()..=track.right(), t), track.center().y);
        let done = Rect::from_min_max(track.min, pos2(knob.x, track.bottom()));
        if done.width() > 1.0 {
            gradient_rect(ui.painter(), done, 3.0, p.pink, mix(p.pink, p.violet, t));
        }
        let color = mix(p.pink, p.violet, t);
        ui.painter().circle_filled(knob, 11.0 + 3.0 * hot, color.gamma_multiply(0.25 * hot));
        ui.painter().circle(knob, 7.5, Color32::WHITE, Stroke::new(2.5, color));
        focus_ring(ui, &response, rect, 8);
        response.widget_info(|| WidgetInfo::slider(ui.is_enabled(), *value as f64, label));
        response.on_hover_cursor(CursorIcon::PointingHand);
    });
}

/// A coloured dot and a word, e.g. "Tracking".
pub fn chip(ui: &mut Ui, level: Level, text: &str) -> Response {
    let p = pal(ui);
    let color = level.color(p);
    let font = theme::bold(13.0);
    let width = text_width(ui, text, font.clone()) + 34.0;
    let (rect, response) = ui.allocate_exact_size(vec2(width, 26.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(13), mix(p.card, color, 0.14));
    let dot = pos2(rect.left() + 14.0, rect.center().y);
    if level == Level::Ok {
        ui.painter().circle_filled(dot, 6.5, color.gamma_multiply(0.3));
    }
    ui.painter().circle_filled(dot, 3.5, color);
    let ink = if level == Level::Idle { p.muted } else { mix(color, p.text, 0.25) };
    ui.painter().text(pos2(rect.left() + 24.0, rect.center().y), Align2::LEFT_CENTER, text, font, ink);
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Label, true, text));
    response
}

/// A name and a filled bar, for a 0-1 signal.
pub fn meter(ui: &mut Ui, label: &str, value: f32) {
    let p = pal(ui);
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover());
    ui.painter().text(rect.left_center(), Align2::LEFT_CENTER, label, theme::body(13.0), p.muted);
    let track = Rect::from_min_max(
        pos2(rect.left() + rect.width() * 0.42, rect.center().y - 4.0),
        pos2(rect.right(), rect.center().y + 4.0),
    );
    ui.painter().rect_filled(track, CornerRadius::same(4), p.well);
    let t = value.clamp(0.0, 1.0);
    if t > 0.01 {
        let done = Rect::from_min_size(track.min, vec2((track.width() * t).max(8.0), track.height()));
        gradient_rect(ui.painter(), done, 4.0, p.pink, mix(p.pink, p.violet, t));
    }
}

/// A command with a copy button.
pub fn command(ui: &mut Ui, text: &str) {
    let p = pal(ui);
    egui::Frame::new()
        .fill(p.well)
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin { left: 12, right: 6, top: 5, bottom: 5 })
        .show(ui, |ui| {
            let size = vec2(ui.available_width(), 28.0);
            ui.allocate_ui_with_layout(size, Layout::right_to_left(Align::Center), |ui| {
                let id = ui.make_persistent_id(("copied", text));
                let now = ui.input(|i| i.time);
                let copied = ui.data(|d| d.get_temp::<f64>(id)).is_some_and(|t| now - t < 1.5);
                if icon_button(ui, if copied { icon::CHECK } else { icon::COPY }, "Copy", 28.0).clicked() {
                    ui.ctx().copy_text(text.to_owned());
                    ui.data_mut(|d| d.insert_temp(id, now));
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(egui::RichText::new(text).font(theme::mono(12.0)))
                            .truncate()
                            .selectable(true),
                    );
                });
            });
        });
}

/// Schematic of what the tracker sees: head angle, eyelids and mouth. Lets you check tracking
/// without putting your actual face on screen.
pub fn face_gauge(
    ui: &Ui,
    rect: Rect,
    head: Option<[f32; 3]>,
    signals: Option<&std::collections::HashMap<String, f32>>,
) {
    let p = pal(ui);
    let awake = ui.ctx().animate_bool_with_time(ui.make_persistent_id("face-awake"), signals.is_some(), 0.25);
    let get = |name: &str| signals.and_then(|s| s.get(name)).copied().unwrap_or(0.0).clamp(0.0, 1.0);
    let [yaw, pitch, roll] = head.unwrap_or_default().map(|d| d.clamp(-45.0, 45.0).to_radians());

    let r = rect.height() * 0.36;
    let centre = rect.center() + vec2(yaw.sin() * r * 0.35, pitch.sin() * r * 0.3);
    let (sin, cos) = roll.sin_cos();
    // Features slide further than the outline, which reads as the head turning.
    let at = |x: f32, y: f32| {
        let v = vec2(x + yaw.sin() * 0.55, y + pitch.sin() * 0.45) * r;
        centre + vec2(v.x * cos + v.y * sin, -v.x * sin + v.y * cos)
    };
    let painter = ui.painter();
    let accent = |t: f32| mix(p.muted, mix(p.pink, p.violet, t), awake);
    glow(painter, Rect::from_center_size(centre, Vec2::splat(r * 1.7)), (r * 0.85).min(255.0) as u8, r * 0.7, p.violet.gamma_multiply(0.22 * awake));

    let outline: Vec<Pos2> = (0..96)
        .map(|i| {
            let a = i as f32 / 96.0 * std::f32::consts::TAU;
            let v = vec2(a.cos() * 0.94, a.sin() * if a.sin() > 0.0 { 1.08 } else { 1.0 }) * r;
            centre + vec2(v.x * cos + v.y * sin, -v.x * sin + v.y * cos)
        })
        .collect();
    gradient_loop(painter, &outline, (r * 0.085).max(2.0), |at| accent(0.5 + (at.x - centre.x) / (2.0 * r)));

    let ink = mix(p.muted, p.text, awake);
    let stroke = |points: Vec<Pos2>, width: f32, color: Color32| {
        for &end in [points.first(), points.last()].into_iter().flatten() {
            painter.circle_filled(end, width * 0.5, color);
        }
        painter.add(Shape::line(points, Stroke::new(width, color)));
    };
    for (side, blink, brow) in [
        // The avatar's own left is on the right of the screen.
        (1.0, get("eyeBlinkLeft"), "browOuterUpLeft"),
        (-1.0, get("eyeBlinkRight"), "browOuterUpRight"),
    ] {
        let open = (1.0 - blink * 1.15).max(0.0) * awake;
        let half = 0.17 * open;
        stroke(vec![at(side * 0.36, -0.10 - half), at(side * 0.36, -0.10 + half + 0.001)], r * 0.17, ink);
        let raise = 0.16 * get(brow).max(get("browInnerUp"));
        stroke(
            vec![at(side * 0.50, -0.46 - raise), at(side * 0.36, -0.52 - raise), at(side * 0.22, -0.48 - raise)],
            r * 0.06,
            ink.gamma_multiply(0.75),
        );
        painter.circle_filled(at(side * 0.62, 0.22), r * 0.11, p.pink.gamma_multiply(0.35 * awake));
    }

    let open = (get("jawOpen") * 1.3).min(1.0);
    let smile = get("mouthSmileLeft").max(get("mouthSmileRight"));
    let half = 0.20 + 0.16 * smile - 0.10 * get("mouthPucker").max(get("mouthFunnel"));
    let edge = |sign: f32, depth: f32| -> Vec<Pos2> {
        (0..=16)
            .map(|i| {
                let x = i as f32 / 8.0 - 1.0;
                at(x * half * sign, 0.40 - 0.10 * smile * x * x * 1.4 + depth * (1.0 - x * x))
            })
            .collect()
    };
    if open > 0.06 {
        let mut mouth = edge(1.0, 0.02);
        mouth.extend(edge(-1.0, 0.06 + 0.42 * open));
        painter.add(Shape::Path(egui::epaint::PathShape {
            points: mouth,
            closed: true,
            fill: p.pink.gamma_multiply(awake),
            stroke: Stroke::new(r * 0.05, ink).into(),
        }));
    } else {
        stroke(edge(1.0, 0.03 + 0.10 * smile), r * 0.075, ink);
    }
}
