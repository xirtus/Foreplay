// SPDX-License-Identifier: GPL-3.0-only
//! The look of the window, and the few things it is drawn with.

use egui::{
    Align2, Color32, CornerRadius, FontId, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind,
    Ui, Vec2, pos2, vec2,
};

use crate::knobs::Area;

pub const PINK: Color32 = Color32::from_rgb(255, 92, 178);
pub const MINT: Color32 = Color32::from_rgb(92, 240, 214);
/// Behind everything.
pub const NIGHT: Color32 = Color32::from_rgb(17, 12, 24);
/// Panels.
pub const PLUM: Color32 = Color32::from_rgb(29, 21, 40);
/// Cards and grooves on panels.
pub const VIOLET: Color32 = Color32::from_rgb(50, 37, 67);
pub const PALE: Color32 = Color32::from_rgb(240, 230, 246);
pub const DIM: Color32 = Color32::from_rgb(168, 150, 184);

/// Colours and spacing for everything egui draws itself.
pub fn dress(ui: &mut Ui) {
    let s = ui.style_mut();
    s.spacing.item_spacing = vec2(8.0, 8.0);
    s.spacing.button_padding = vec2(12.0, 6.0);
    let v = &mut s.visuals;
    *v = egui::Visuals::dark();
    v.override_text_color = Some(PALE);
    v.panel_fill = PLUM;
    v.window_fill = PLUM;
    v.extreme_bg_color = NIGHT;
    v.selection.bg_fill = PINK.gamma_multiply(0.55);
    v.selection.stroke = Stroke::new(1.0, PALE);
    v.hyperlink_color = MINT;
    let round = CornerRadius::same(9);
    for (w, fill, line) in [
        (&mut v.widgets.inactive, VIOLET, Color32::TRANSPARENT),
        (
            &mut v.widgets.hovered,
            Color32::from_rgb(72, 52, 94),
            PINK.gamma_multiply(0.7),
        ),
        (&mut v.widgets.active, PINK.gamma_multiply(0.6), PINK),
        (
            &mut v.widgets.open,
            Color32::from_rgb(72, 52, 94),
            PINK.gamma_multiply(0.7),
        ),
    ] {
        w.bg_fill = fill;
        w.weak_bg_fill = fill;
        w.bg_stroke = Stroke::new(1.0, line);
        w.corner_radius = round;
        w.fg_stroke = Stroke::new(1.5, PALE);
        w.expansion = 0.0;
    }
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, VIOLET);
}

/// A word to switch on and off, as a rounded chip.
pub fn chip(ui: &mut Ui, on: bool, text: &str) -> Response {
    let font = FontId::proportional(13.0);
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font, if on { NIGHT } else { PALE });
    let (rect, r) = ui.allocate_exact_size(galley.size() + vec2(20.0, 10.0), Sense::click());
    let fill = match (on, r.hovered() || r.has_focus()) {
        (true, _) => PINK,
        (false, true) => Color32::from_rgb(72, 52, 94),
        (false, false) => VIOLET,
    };
    ui.painter().rect_filled(rect, rect.height() * 0.5, fill);
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, PALE);
    r.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, on, text));
    r
}

/// A small heading.
pub fn heading(ui: &mut Ui, text: &str) {
    ui.add_space(4.0);
    ui.label(egui::RichText::new(text).size(15.0).strong());
}

/// Smaller text for hints.
pub fn hint(ui: &mut Ui, text: impl Into<String>) {
    ui.label(egui::RichText::new(text).size(12.5).color(DIM));
}

/// What a [`dial`] shows.
#[derive(Debug)]
pub struct Dial<'a> {
    pub title: &'a str,
    pub ends: [&'a str; 2],
    pub range: [f32; 2],
    pub value: f32,
    /// The value in words.
    pub said: String,
    /// Moved from the person's own.
    pub moved: bool,
}

/// What happened to a [`dial`].
#[derive(Debug)]
pub enum Turned {
    To(f32),
    Reset,
}

/// A dial: its name with what both ends look like, over a track to drag along.
/// Double-click puts it back; arrow keys move it by a hundredth.
pub fn dial(ui: &mut Ui, d: &Dial<'_>) -> (Rect, Option<Turned>) {
    let (area, r) =
        ui.allocate_exact_size(vec2(ui.available_width(), 38.0), Sense::click_and_drag());
    let track = Rect::from_min_max(
        pos2(area.left() + 7.0, area.bottom() - 13.0),
        pos2(area.right() - 7.0, area.bottom() - 8.0),
    );
    let [lo, hi] = d.range;
    let at = |v: f32| track.left() + track.width() * ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
    let hot = r.hovered() || r.dragged() || r.has_focus();
    let p = ui.painter();
    let small = FontId::proportional(11.5);
    let line = area.top() + 10.0;
    p.text(
        pos2(area.left() + 2.0, line),
        Align2::LEFT_CENTER,
        d.ends[0],
        small.clone(),
        DIM,
    );
    p.text(
        pos2(area.right() - 2.0, line),
        Align2::RIGHT_CENTER,
        d.ends[1],
        small,
        DIM,
    );
    let title = if hot {
        format!("{}  {}", d.title, d.said)
    } else {
        d.title.to_owned()
    };
    p.text(
        pos2(area.center().x, line),
        Align2::CENTER_CENTER,
        title,
        FontId::proportional(13.5),
        if d.moved { PINK } else { PALE },
    );
    p.rect_filled(track, 2.5, VIOLET);
    let zero = if lo < 0.0 { 0.0 } else { lo };
    let (a, b) = (at(zero), at(d.value));
    p.rect_filled(
        Rect::from_x_y_ranges(a.min(b)..=a.max(b), track.y_range()),
        2.5,
        if d.moved {
            PINK
        } else {
            DIM.gamma_multiply(0.7)
        },
    );
    if lo < 0.0 {
        p.vline(
            a,
            track.y_range().expand(3.0),
            Stroke::new(1.5, DIM.gamma_multiply(0.6)),
        );
    }
    let knob = pos2(b, track.center().y);
    p.circle_filled(
        knob,
        if hot { 8.0 } else { 6.5 },
        if d.moved { PINK } else { PALE },
    );
    if r.has_focus() {
        p.circle_stroke(knob, 10.5, Stroke::new(1.5, MINT));
    }
    r.widget_info(|| egui::WidgetInfo::slider(true, f64::from(d.value), d.title));
    if r.double_clicked() {
        return (area, Some(Turned::Reset));
    }
    let mut to = None;
    if (r.dragged() || r.clicked())
        && let Some(m) = r.interact_pointer_pos()
        // The names above the track only take a drag, not a stray click.
        && (r.dragged() || m.y > track.top() - 8.0)
    {
        let v = lo + (hi - lo) * ((m.x - track.left()) / track.width()).clamp(0.0, 1.0);
        // It catches on the middle.
        to = Some(if lo < 0.0 && v.abs() < 0.02 * (hi - lo) {
            0.0
        } else {
            v
        });
    }
    if r.has_focus() {
        let (l, right) = ui.input_mut(|i| {
            (
                i.count_and_consume_key(egui::Modifiers::NONE, egui::Key::ArrowLeft),
                i.count_and_consume_key(egui::Modifiers::NONE, egui::Key::ArrowRight),
            )
        });
        if l + right > 0 {
            to = Some((d.value + (hi - lo) * 0.01 * (right as f32 - l as f32)).clamp(lo, hi));
        }
    }
    if r.clicked() || r.dragged() {
        r.request_focus();
    }
    (area, to.filter(|v| *v != d.value).map(Turned::To))
}

/// What is on a [`card`].
#[derive(Debug)]
pub enum Face<'a> {
    /// Part of a texture.
    Picture(egui::TextureId, Rect),
    /// The same in another colour.
    Tinted(egui::TextureId, Rect, Color32),
    /// Plain colours: the middle and the rest, for eyes, skin and hair.
    Swatch(Color32, Color32),
    /// Still being drawn.
    Waiting(&'a str),
}

impl Face<'_> {
    /// A white thing dyed, in linear RGB.
    #[must_use]
    pub fn tinted(self, dye: [f32; 3]) -> Self {
        match self {
            // So that black cloth still shows its threads.
            Self::Picture(id, uv) => Self::Tinted(id, uv, shown(dye.map(|v| v + 0.012), 1.25)),
            other => other,
        }
    }
}

/// A picture to click, with a name under it.
pub fn card(ui: &mut Ui, size: Vec2, on: bool, name: &str, face: &Face<'_>) -> Response {
    let (rect, r) = ui.allocate_exact_size(size, Sense::click());
    if !ui.is_rect_visible(rect) {
        return r;
    }
    let hot = r.hovered() || r.has_focus();
    let p = ui.painter();
    p.rect_filled(
        rect,
        11.0,
        if hot {
            Color32::from_rgb(72, 52, 94)
        } else {
            VIOLET
        },
    );
    let label = if name.is_empty() { 0.0 } else { 20.0 };
    let pic = Rect::from_min_max(rect.min + vec2(3.0, 3.0), rect.max - vec2(3.0, 3.0 + label));
    match face {
        Face::Picture(id, uv) => {
            egui::Image::from_texture((*id, pic.size()))
                .uv(*uv)
                .corner_radius(9.0)
                .paint_at(ui, pic);
        }
        Face::Tinted(id, uv, colour) => {
            egui::Image::from_texture((*id, pic.size()))
                .uv(*uv)
                .tint(*colour)
                .corner_radius(9.0)
                .paint_at(ui, pic);
        }
        Face::Swatch(inner, outer) => {
            p.rect_filled(pic, 9.0, NIGHT);
            let r = pic.width().min(pic.height()) * 0.42;
            p.circle_filled(pic.center(), r, *outer);
            if inner != outer {
                p.circle_filled(pic.center(), r * 0.58, *inner);
                p.circle_filled(pic.center(), r * 0.34, Color32::from_rgb(5, 4, 6));
                p.circle_filled(pic.center() - vec2(r, r) * 0.3, r * 0.12, Color32::WHITE);
            }
        }
        Face::Waiting(first) => {
            p.rect_filled(pic, 9.0, NIGHT);
            p.text(
                pic.center(),
                Align2::CENTER_CENTER,
                *first,
                FontId::proportional(12.0),
                DIM,
            );
        }
    }
    let p = ui.painter();
    if !name.is_empty() {
        let mut job = egui::text::LayoutJob::simple_singleline(
            name.to_owned(),
            FontId::proportional(12.0),
            if on { PINK } else { PALE },
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width(rect.width() - 8.0);
        let g = p.layout_job(job);
        p.galley(
            pos2(
                rect.center().x - g.size().x * 0.5,
                rect.bottom() - 11.5 - g.size().y * 0.5,
            ),
            g,
            PALE,
        );
    }
    if on || r.has_focus() {
        p.rect_stroke(
            rect,
            11.0,
            Stroke::new(2.5, if on { PINK } else { MINT }),
            StrokeKind::Inside,
        );
    }
    r.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, on, name));
    r
}

/// Linear RGB as a colour on screen.
pub fn shown(c: [f32; 3], bright: f32) -> Color32 {
    let [r, g, b] = c.map(|v| ((v * bright).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8);
    Color32::from_rgb(r, g, b)
}

/// The sign of an area, drawn with lines inside a circle of radius `r`.
pub fn sign(p: &egui::Painter, a: Area, c: Pos2, r: f32, colour: Color32) {
    let s = Stroke::new(r * 0.16, colour);
    let at = |x: f32, y: f32| c + vec2(x, y) * r;
    let curve = |pts: [(f32, f32); 4], fill: bool| {
        let q = pts.map(|(x, y)| at(x, y));
        p.add(Shape::CubicBezier(
            egui::epaint::CubicBezierShape::from_points_stroke(
                q,
                false,
                if fill { colour } else { Color32::TRANSPARENT },
                s,
            ),
        ));
    };
    let line = |pts: &[(f32, f32)]| {
        p.add(Shape::line(pts.iter().map(|&(x, y)| at(x, y)).collect(), s));
    };
    let ellipse = |x: f32, y: f32, w: f32, h: f32| {
        p.add(Shape::ellipse_stroke(at(x, y), vec2(w, h) * r, s));
    };
    match a {
        Area::People => {
            for (x, k) in [(-0.42, 0.85), (0.42, 0.85)] {
                ellipse(x, -0.35, 0.28 * k, 0.32 * k);
                curve(
                    [
                        (x - 0.45, 0.65),
                        (x - 0.4, -0.05),
                        (x + 0.4, -0.05),
                        (x + 0.45, 0.65),
                    ],
                    false,
                );
            }
        }
        Area::Face => {
            ellipse(0.0, 0.0, 0.62, 0.85);
            line(&[(-0.28, -0.12), (-0.16, -0.12)]);
            line(&[(0.16, -0.12), (0.28, -0.12)]);
            curve(
                [(-0.22, 0.38), (-0.1, 0.5), (0.1, 0.5), (0.22, 0.38)],
                false,
            );
        }
        Area::Eyes => {
            curve(
                [(-0.9, 0.05), (-0.4, -0.7), (0.4, -0.7), (0.9, 0.05)],
                false,
            );
            curve(
                [(-0.9, 0.05), (-0.4, 0.65), (0.4, 0.65), (0.9, 0.05)],
                false,
            );
            p.circle_filled(at(0.0, 0.0), r * 0.3, colour);
        }
        Area::Mouth => {
            curve(
                [(-0.9, 0.0), (-0.3, -0.75), (-0.15, -0.35), (0.0, -0.32)],
                false,
            );
            curve(
                [(0.9, 0.0), (0.3, -0.75), (0.15, -0.35), (0.0, -0.32)],
                false,
            );
            curve([(-0.9, 0.0), (-0.4, 0.85), (0.4, 0.85), (0.9, 0.0)], false);
            curve([(-0.9, 0.0), (-0.3, 0.12), (0.3, 0.12), (0.9, 0.0)], false);
        }
        Area::Skin => {
            curve([(0.0, -0.85), (-0.9, 0.2), (-0.6, 0.8), (0.0, 0.8)], false);
            curve([(0.0, -0.85), (0.9, 0.2), (0.6, 0.8), (0.0, 0.8)], false);
            curve(
                [(-0.3, 0.2), (-0.32, 0.4), (-0.2, 0.52), (-0.02, 0.54)],
                false,
            );
        }
        Area::Hair => {
            for (x, l) in [(-0.55, 0.55), (-0.18, 0.8), (0.18, 0.8), (0.55, 0.55)] {
                curve(
                    [(x * 0.7, -0.75), (x - 0.35, -0.2), (x + 0.35, 0.2), (x, l)],
                    false,
                );
            }
        }
        Area::Body => {
            ellipse(0.0, -0.68, 0.18, 0.22);
            curve(
                [(-0.45, -0.25), (-0.2, 0.0), (-0.25, 0.1), (-0.3, 0.9)],
                false,
            );
            curve([(0.45, -0.25), (0.2, 0.0), (0.25, 0.1), (0.3, 0.9)], false);
            line(&[(-0.45, -0.25), (0.45, -0.25)]);
            line(&[(0.0, 0.35), (0.0, 0.9)]);
        }
        Area::Clothes => {
            line(&[
                (-0.3, -0.7),
                (-0.9, -0.35),
                (-0.7, 0.05),
                (-0.45, -0.1),
                (-0.45, 0.75),
                (0.45, 0.75),
                (0.45, -0.1),
                (0.7, 0.05),
                (0.9, -0.35),
                (0.3, -0.7),
            ]);
            curve(
                [(-0.3, -0.7), (-0.2, -0.38), (0.2, -0.38), (0.3, -0.7)],
                false,
            );
        }
        Area::Age => {
            line(&[(-0.5, -0.8), (0.5, -0.8)]);
            line(&[(-0.5, 0.8), (0.5, 0.8)]);
            line(&[(-0.4, -0.8), (-0.4, -0.45), (0.4, 0.45), (0.4, 0.8)]);
            line(&[(0.4, -0.8), (0.4, -0.45), (-0.4, 0.45), (-0.4, 0.8)]);
        }
        Area::Feelings => {
            p.circle_stroke(c, r * 0.8, s);
            p.circle_filled(at(-0.28, -0.2), r * 0.1, colour);
            p.circle_filled(at(0.28, -0.2), r * 0.1, colour);
            curve(
                [(-0.42, 0.15), (-0.25, 0.6), (0.25, 0.6), (0.42, 0.15)],
                false,
            );
        }
    }
}
