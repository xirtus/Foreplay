// SPDX-License-Identifier: MPL-2.0
//! A private practice instrument. All motion is taken from campaign ticks.
use egui::{Align2, Color32, FontFamily, FontId, Pos2, Rect, Shape, Stroke, Vec2, vec2};
use foreplay_player::hyper::session::StarwheelView;
use std::f32::consts::TAU;

fn direction(t: f32) -> Vec2 {
    let (s, c) = (TAU * t).sin_cos();
    vec2(s, -c)
}
fn star(p: &egui::Painter, at: Pos2, r: f32, ink: Color32) {
    for i in 0..4 {
        let axis = direction(i as f32 * 0.25);
        let side = axis.rot90() * r * 0.23;
        p.add(Shape::convex_polygon(
            vec![at - side, at + axis * r, at + side],
            ink,
            Stroke::NONE,
        ));
    }
    p.circle_filled(at, r * 0.21, ink);
}
pub(crate) fn draw(ui: &egui::Ui, w: StarwheelView) {
    let screen = ui.max_rect();
    let scale = (screen.height() / 688.).min(screen.width() / 716.);
    let p = ui.painter();
    let center = screen.center();
    let c = center - vec2(0., 9. * scale);
    let panel = Rect::from_center_size(center, vec2(610., 602.) * scale);
    let cyan = Color32::from_rgb(96, 238, 212);
    let amber = Color32::from_rgb(255, 203, 111);
    let ivory = Color32::from_rgb(255, 244, 217);
    let coral = Color32::from_rgb(255, 128, 95);
    let dim = Color32::from_rgb(152, 186, 200);
    let edge = Color32::from_rgb(51, 84, 98);
    let ink = Color32::from_rgb(10, 27, 43);
    let finished = w.complete == 4;
    let cooling = w.cooldown > 0.;
    let active = if cooling {
        coral
    } else if w.aligned {
        cyan
    } else {
        amber
    };
    p.rect_filled(screen, 0., Color32::from_black_alpha(86));
    p.rect_filled(panel.expand(3. * scale), 18., edge);
    p.rect_filled(panel, 16., ink);
    let text = |y: f32, sz: f32, t: &str, color| {
        p.text(
            center + vec2(0., y * scale),
            Align2::CENTER_CENTER,
            t,
            FontId::new(sz * scale, FontFamily::Name("Coast".into())),
            color,
        );
    };
    text(
        -269.,
        15.,
        "W A Y F A R E R     /     P R A C T I C E",
        amber,
    );
    text(-234., 32., "The Starwheel", ivory);
    for i in 0..93 {
        let theta = (i as f32 * 0.618_034).fract();
        let r = 202. + (i * 71 % 87) as f32;
        let at = c + direction(theta) * r * scale;
        if (at.y - c.y).abs() < 181. * scale {
            let radius = (0.55 + (i % 5) as f32 * 0.21) * scale;
            p.circle_filled(at, radius, dim);
        }
    }
    p.circle_filled(c, 171. * scale, Color32::from_rgb(5, 17, 31));
    let ring = |r: f32, col| {
        p.circle_stroke(c, r * scale, Stroke::new(scale, col));
    };
    let arc = |radius: f32, from: f32, span: f32, weight: f32, col| {
        if span <= 0. {
            return;
        }
        let steps = (span * 180.).ceil().max(2.) as usize;
        let xy = (0..=steps)
            .map(|i| c + direction(from + span * i as f32 / steps as f32) * (radius * scale))
            .collect();
        p.add(Shape::line(xy, Stroke::new(weight * scale, col)));
    };
    for r in [88., 118., 148., 171., 191.] {
        ring(r, edge)
    }
    for i in 0..96 {
        let axis = direction(i as f32 / 96.) * scale;
        let major = i % 8 == 0;
        let r = if major { 169. } else { 176. };
        p.line_segment(
            [c + axis * r, c + axis * 184.],
            Stroke::new(
                if major { 2. } else { 1. } * scale,
                if major { amber } else { edge },
            ),
        );
    }
    if !finished {
        arc(
            146.,
            w.target - w.halo,
            w.halo * 2.,
            18.,
            Color32::from_rgb(104, 82, 55),
        );
        arc(146., w.target - w.radius, w.radius * 2., 18., cyan);
        star(p, c + direction(w.target) * 146. * scale, 13. * scale, ink);
        let axis = direction(w.phase) * scale;
        let side = axis.rot90();
        p.add(Shape::convex_polygon(
            vec![
                c + axis * 139.,
                c + axis * 174. - side * 8.,
                c + axis * 174. + side * 8.,
            ],
            ivory,
            Stroke::NONE,
        ));
        p.line_segment(
            [c + axis * 87., c + axis * 142.],
            Stroke::new(2. * scale, ivory),
        );
        p.circle_filled(c + axis * 118., 6. * scale, ivory);
    }
    arc(94., 0., w.charge, 5., cyan);
    arc(102., -w.heat / 2., w.heat, 4., coral);
    for i in 0..4 {
        star(
            p,
            c + vec2((i as f32 - 1.5) * 29., -36.) * scale,
            10. * scale,
            if i < w.complete { amber } else { edge },
        );
    }
    let status = if finished {
        "Complete"
    } else if cooling {
        "Cooling"
    } else if w.aligned {
        if w.charging { "Charging" } else { "Aligned" }
    } else if w.heat > 0. {
        "Overheat"
    } else {
        "Find the star"
    };
    text(-6., 21., status, active);
    let detail = if cooling {
        format!("{:.1} s", w.cooldown)
    } else if finished {
        "4 of 4".into()
    } else {
        format!("Star {} / 4", w.complete + 1)
    };
    text(24., 16., &detail, dim);
    let message = if finished {
        "Constellation lit. The chest remains sealed."
    } else if cooling {
        "Let the dial cool, then try again."
    } else if w.aligned {
        "Hold Space to fill the turquoise ring."
    } else if w.heat > 0. {
        "Release the charge and realign the dial."
    } else {
        "Turn the ivory pointer to the turquoise arc."
    };
    text(215., 18., message, ivory);
    text(
        253.,
        16.,
        "A / D   Turn       Space   Hold       Enter   Toggle       Backspace   Leave",
        amber,
    );
    text(
        280.,
        13.,
        "Training only    /    No inventory or experience changes",
        dim,
    );
}
