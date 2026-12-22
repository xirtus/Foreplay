// SPDX-License-Identifier: MPL-2.0
use crate::game::Game;
pub fn fonts(ctx: &egui::Context) {
    let mut f = egui::FontDefinitions::default();
    f.font_data.insert(
        "valley".into(),
        egui::FontData::from_static(include_bytes!("../../../assets/geist/Geist-SemiBold.ttf"))
            .into(),
    );
    f.families
        .get_mut(&egui::FontFamily::Proportional)
        .unwrap()
        .insert(0, "valley".into());
    ctx.set_fonts(f);
}
use egui::{Align2, Color32 as Color, FontId, Rect, Stroke, StrokeKind, pos2, vec2};
use foreplay_core::ladder::Phase;
const INK: Color = Color::from_rgb(18, 41, 54);
const MINT: Color = Color::from_rgb(116, 232, 187);
const SUN: Color = Color::from_rgb(255, 199, 67);
const PAPER: Color = Color::from_rgb(253, 248, 227);
pub fn draw(ui: &egui::Ui, g: &Game, o: egui::Vec2, paused: bool) {
    let pt = |x, y| pos2(x, y) + o;
    let p = ui.painter();
    let panel = |x, y, w, h| {
        let r = Rect::from_min_size(pt(x, y), vec2(w, h));
        p.rect_filled(r, 14, Color::from_rgba_unmultiplied(14, 34, 48, 236));
        p.rect_stroke(
            r,
            14,
            Stroke::new(1., Color::from_white_alpha(71)),
            StrokeKind::Inside,
        );
    };
    let text = |x, y, msg: &str, size, c| {
        p.text(
            pt(x, y),
            Align2::LEFT_CENTER,
            msg,
            FontId::proportional(size),
            c,
        );
    };
    panel(27., 25., 352., 108.);
    text(
        50.,
        50.,
        &format!("CLIFF COURIER     /     {} of 8", g.next),
        15.,
        SUN,
    );
    let hint = if let Some(c) = g.climb {
        match c.pose().phase {
            Phase::Slide => "Sliding to the jetty",
            Phase::Mount => "Climbing over the edge",
            Phase::Crest => "Pulling onto the platform",
            _ if g.next == 6 => "S    Hold to slide",
            _ => "W    Climb the ladder",
        }
    } else if g.step.is_some() {
        [
            "Clearing the beam",
            "Vaulting the table",
            "Climbing the terrace",
        ][g.next]
    } else {
        [
            "Space    Hurdle the beam",
            "Space    Vault the table",
            "Space    Climb the terrace",
            "C    Crouch under the gate",
            "E    Take the ladder",
            "E    Collect the parcel",
            "E    Descend the ladder",
            "E    Deliver to the postbox",
            "Parcel delivered",
        ][g.next]
    };
    text(49., 83., hint, 21., PAPER);
    for i in 0..8 {
        p.rect_filled(
            Rect::from_min_size(pt(48. + i as f32 * 39., 110.), vec2(34., 5.)),
            2,
            if i < g.next {
                MINT
            } else if i == g.next {
                SUN
            } else {
                Color::from_white_alpha(71)
            },
        );
    }
    panel(958., 25., 294., 86.);
    text(
        980.,
        50.,
        if g.tired { "REST" } else { "STAMINA" },
        15.,
        PAPER,
    );
    text(1134., 50., &format!("{:.1} m", g.feet.y), 17., SUN);
    let meter = Rect::from_min_size(pt(981., 78.), vec2(246., 10.));
    p.rect_filled(meter, 5, Color::from_white_alpha(48));
    p.rect_filled(
        Rect::from_min_size(meter.min, vec2(246. * g.endurance, 10.)),
        5,
        if g.tired { SUN } else { MINT },
    );
    if !g.done() && g.climb.is_none() && g.step.is_none() {
        let size = vec2(1280., 720.) + o * 2.;
        let clip = crate::land::camera(g, size.x / size.y).0;
        let pos = clip * (g.target() + bevy_math::Vec3::Y * 1.52).extend(1.);
        let v = vec2(pos.x * size.x, -pos.y * size.y) * 0.5 / pos.w.abs().max(0.31);
        let mark = pt(640., 360.) + v.clamp(vec2(-496., -176.), vec2(496., 205.));
        let key = if g.ready() && g.next != 3 {
            if g.next < 3 {
                "Space".to_string()
            } else {
                "E".to_string()
            }
        } else if g.next == 3 {
            "C".to_string()
        } else {
            format!("{:.1} m", g.feet.distance(g.target()))
        };
        p.rect_filled(Rect::from_center_size(mark, vec2(79., 33.)), 12, SUN);
        p.text(
            mark,
            Align2::CENTER_CENTER,
            key,
            FontId::proportional(18.),
            INK,
        );
    }
    panel(179., 648., 922., 49.);
    p.text(pt(640.,673.),Align2::CENTER_CENTER,"WASD   Move     Shift   Sprint     Space   Traverse     C   Crouch     E   Use     M   Style     P   Pause     R   Reset",FontId::proportional(16.),PAPER);
    if g.ticks < g.until {
        panel(420., 562., 440., 49.);
        p.text(
            pt(640., 587.),
            Align2::CENTER_CENTER,
            g.hint,
            FontId::proportional(17.),
            SUN,
        );
    }
    if g.done() || paused {
        let off = if g.done() { -331. } else { 0. };
        panel(429. + off, 268., 422., 174.);
        p.text(
            pt(640. + off, 302.),
            Align2::CENTER_CENTER,
            if g.k.mounted {
                "CLIFF COURIER   /   LOCAL GAIT"
            } else {
                "CLIFF COURIER   /   ORIGINAL GAIT"
            },
            FontId::proportional(16.),
            MINT,
        );
        let score = if paused {
            "Paused".to_string()
        } else {
            format!("Delivered in {:.2} s", g.ticks as f32 / 60.)
        };
        p.text(
            pt(640. + off, 350.),
            Align2::CENTER_CENTER,
            score,
            FontId::proportional(31.),
            PAPER,
        );
        p.text(
            pt(640. + off, 404.),
            Align2::CENTER_CENTER,
            if paused {
                "P   Resume      Esc   Quit"
            } else {
                "R   Run again      Esc   Quit"
            },
            FontId::proportional(18.),
            SUN,
        );
    }
}
