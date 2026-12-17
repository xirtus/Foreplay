// SPDX-License-Identifier: MPL-2.0
//! Keyboard, pointer and 120 Hz clock share one current selection.
use super::*;
use egui::{Color32 as Ink, Mesh, Pos2, Shape, Stroke};
use std::f32::consts::TAU;
const PAPER: Ink = Ink::from_rgb(246, 250, 242);
const METAL: Ink = Ink::from_rgb(255, 211, 134);
const PALE: Ink = Ink::from_rgb(186, 207, 211);
const NIGHT: Ink = Ink::from_rgb(7, 18, 26);
fn font(size: f32) -> FontId {
    FontId::new(
        size,
        FontFamily::Name(
            if size >= 24. {
                "Coast Display"
            } else if size <= 14. {
                "Coast Figures"
            } else {
                "Coast"
            }
            .into(),
        ),
    )
}
fn fade(p: &egui::Painter, r: Rect, a: Ink, b: Ink, horizontal: bool) {
    let mut m = Mesh::default();
    for (q, i) in [
        (r.left_top(), a),
        (r.right_top(), if horizontal { b } else { a }),
        (r.right_bottom(), b),
        (r.left_bottom(), if horizontal { a } else { b }),
    ] {
        m.colored_vertex(q, i);
    }
    m.add_triangle(0, 1, 2);
    m.add_triangle(0, 2, 3);
    p.add(Shape::mesh(m));
}
fn compass(p: &egui::Painter, center: Pos2, t: f32, scale: f32, accent: Ink) {
    let point = |u: f32, r: f32| {
        let a = u * TAU;
        center + vec2(a.sin(), -a.cos()) * (scale * r)
    };
    for (i, r) in [1., 0.75, 0.52].iter().copied().enumerate() {
        let spin = if i % 2 == 0 { t } else { -t } * 0.041;
        p.circle_stroke(
            center,
            r * scale,
            Stroke::new(1., accent.gamma_multiply(0.27)),
        );
        for j in 0..4 {
            let a = j as f32 * 0.25 + spin;
            let shape = (0..=28).map(|k| point(a + k as f32 / 159., r)).collect();
            p.add(Shape::line(
                shape,
                Stroke::new(1.75, if i == 1 { METAL } else { accent }),
            ));
            p.circle_filled(point(a, r), (scale * 0.05).max(1.6), PAPER);
        }
    }
    let vertices = (0..8)
        .map(|i| point(i as f32 * 0.125, if i % 2 == 0 { 0.39 } else { 0.1 }))
        .collect::<Vec<_>>();
    for i in 0..8 {
        p.add(Shape::convex_polygon(
            vec![center, vertices[i], vertices[(i + 1) % 8]],
            if i % 2 == 0 { METAL } else { PAPER },
            Stroke::NONE,
        ));
    }
}
pub(super) fn paint(ui: &egui::Ui, room: &mut Room, d: &Overview) {
    let p = ui.painter();
    let bounds = ui.max_rect();
    let origin = bounds.center() - vec2(640., 360.);
    let at = |x, y| origin + vec2(x, y);
    let night = |a| Ink::from_rgba_unmultiplied(5, 13, 20, a);
    let text = |a, b, align, s: &str, size, f| {
        p.text(at(a, b), align, s, font(size), f);
    };
    let mid = Align2::CENTER_CENTER;
    let left = Align2::LEFT_CENTER;
    let right = Align2::RIGHT_CENTER;
    let definition = d.definition(room.mode.unwrap_or(Cinematic));
    let tint = definition.accent;
    let accent = Ink::from(egui::Rgba::from_rgba_unmultiplied(
        tint[0], tint[1], tint[2], 1.,
    ));
    let seconds = room.time();
    let t = if room.reduced { 0. } else { seconds };
    let motion = if room.reduced {
        "F1   Restore motion"
    } else {
        "F1   Less motion"
    };
    room.menu.clear();
    let Some(mode) = room.mode else {
        fade(
            p,
            Rect::from_min_max(bounds.min, pos2(origin.x + 825., bounds.max.y)),
            night(252),
            night(0),
            true,
        );
        fade(
            p,
            Rect::from_min_max(pos2(bounds.min.x, at(0., 530.).y), bounds.max),
            night(0),
            night(155),
            false,
        );
        compass(p, at(71., 66.), t, 18., accent);
        text(
            111.,
            66.,
            left,
            "H Y P E R    /    S T U D I O",
            13.,
            accent,
        );
        text(54., 134., left, "Loading screens", 47., PAPER);
        text(56., 184., left, "Choose a 20-second preview.", 18., PALE);
        for (i, (label, hint)) in [
            ("Cinematic", "Camera and motion"),
            ("Interactive", "Walk and jump"),
            ("Minimal", "Emblem and tips"),
            ("Artwork", "Still composition"),
            ("Model showcase", "Orbit a sculpture"),
        ]
        .into_iter()
        .enumerate()
        {
            let on = i == room.selection;
            let y = 257. + i as f32 * 73.;
            let r = Rect::from_min_size(at(54., y - 31.), vec2(449., 62.));
            room.menu.push(r);
            p.rect_filled(r, 6., if on { PAPER } else { night(177) });
            let ink = if on { NIGHT } else { PAPER };
            text(
                76.,
                y,
                left,
                &format!("0{}", i + 1),
                14.,
                if on { NIGHT } else { accent },
            );
            text(124., y, left, label, 21., ink);
            text(480., y, right, hint, 14., if on { NIGHT } else { PALE });
        }
        text(
            56.,
            638.,
            left,
            "1–5   Preview       Enter   Select       Esc   Leave",
            16.,
            PAPER,
        );
        text(1227., 650., right, motion, 15., PAPER);
        return;
    };
    let index = ((seconds / 8.) as usize) % definition.tips.len();
    let tip = &definition.tips[index];
    let minimal = mode == Minimal;
    if minimal {
        p.rect_filled(bounds, 0., NIGHT);
    }
    if !minimal {
        fade(
            p,
            Rect::from_min_max(bounds.min, pos2(bounds.max.x, at(0., 132.).y)),
            night(198),
            night(0),
            false,
        );
        fade(
            p,
            Rect::from_min_max(pos2(bounds.min.x, at(0., 414.).y), bounds.max),
            night(0),
            night(247),
            false,
        );
    }
    if mode == Artwork {
        let border = Rect::from_min_max(at(42., 88.), at(1238., 514.));
        p.rect_stroke(
            border,
            0.,
            Stroke::new(1., PAPER.gamma_multiply(0.55)),
            egui::StrokeKind::Inside,
        );
        for (u, v) in [(0., 0.), (0., 1.), (1., 0.), (1., 1.)] {
            let corner = border.min + border.size() * vec2(u, v);
            for delta in [vec2(22. - 44. * u, 0.), vec2(0., 22. - 44. * v)] {
                p.line_segment([corner, corner + delta], Stroke::new(2.25, METAL));
            }
        }
    }
    let action = match mode {
        Interactive => "Move   WASD      Jump   Space      Look   Drag",
        Model => "Drag   Orbit      Wheel   Zoom      Home   Reset",
        Artwork => "Still frame",
        Minimal => "Minimal",
        Cinematic => "Cinematic",
    };
    text(56., 46., left, action, 16., PAPER);
    text(
        1224.,
        46.,
        right,
        &format!("{motion}      Esc   Styles"),
        16.,
        PAPER,
    );
    if minimal {
        compass(p, at(640., 273.), t, 62., accent);
        text(640., 416., mid, &definition.title, 42., PAPER);
        text(640., 476., mid, tip, 20., PALE);
    } else {
        text(55., 574., left, &definition.title, 42., PAPER);
        text(57., 622., left, tip, 19., PALE);
        compass(p, at(1174., 591.), t, 31., accent);
    }
    let t = (seconds / d.duration).clamp(0., 1.);
    let a = at(57., 673.);
    let b = at(1111., 673.);
    p.line_segment([a, b], Stroke::new(2., PAPER.gamma_multiply(0.23)));
    p.line_segment([a, a.lerp(b, t)], Stroke::new(2., accent));
    p.circle_filled(a.lerp(b, t), 3., PAPER);
    text(
        1224.,
        673.,
        right,
        &format!("{:02} s  LEFT", (d.duration - seconds).ceil() as u32),
        14.,
        accent,
    );
}
