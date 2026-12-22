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
use crate::game::{NAMES, xyz};
use egui::{Align2, Color32 as Color, FontId, Rect, Stroke, StrokeKind, pos2, vec2};
use foreplay_core::control_points::Outcome;
const BLUE: Color = Color::from_rgb(68, 213, 251);
const RED: Color = Color::from_rgb(255, 112, 83);
const GOLD: Color = Color::from_rgb(255, 210, 74);
const WHITE: Color = Color::from_rgb(249, 247, 239);
const INK: Color = Color::from_rgb(17, 32, 54);
pub fn draw(ui: &egui::Ui, g: &Game, o: egui::Vec2, paused: bool) {
    let p = ui.painter();
    let pt = |x, y| pos2(x, y) + o;
    let panel = |x, y, w, h| {
        let rect = Rect::from_min_size(pt(x, y), vec2(w, h));
        p.rect_filled(rect, 14, Color::from_rgba_unmultiplied(11, 30, 51, 233));
        p.rect_stroke(
            rect,
            14,
            Stroke::new(1., Color::from_white_alpha(64)),
            StrokeKind::Inside,
        );
    };
    let text = |x, y, msg: &str, size, c| {
        p.text(
            pt(x, y),
            Align2::CENTER_CENTER,
            msg,
            FontId::proportional(size),
            c,
        );
    };
    let colors = [BLUE, RED];
    panel(30., 209., 206., 54.);
    text(133., 226., "1   /   2   /   3     Send ally", 15., WHITE);
    text(
        133.,
        248.,
        &format!("Tide runner   •   {}", NAMES[g.orders]),
        14.,
        BLUE,
    );
    let screen = vec2(1280., 720.) + o * 2.;
    let clip = crate::land::camera(g, screen.x / screen.y).0;
    panel(334., 21., 612., 78.);
    for (i, x) in [(0, 438.), (1, 842.)] {
        let score = g.round.scores()[i];
        text(
            x - 25.,
            51.,
            if i == 0 { "TIDE" } else { "FLARE" },
            17.,
            colors[i],
        );
        text(x + 45., 51., &score.to_string(), 29., WHITE);
        let bar = Rect::from_min_size(pt(x - 77., 76.), vec2(154., 6.));
        p.rect_filled(bar, 3, Color::from_white_alpha(42));
        p.rect_filled(
            Rect::from_min_size(
                bar.min,
                vec2(154. * (score as f32 / g.round.target() as f32).min(1.), 6.),
            ),
            3,
            colors[i],
        );
    }
    text(
        640.,
        43.,
        &format!("FIRST TO {}", g.round.target()),
        14.,
        WHITE,
    );
    panel(30., 25., 206., 178.);
    let radar = |q: bevy_math::Vec2| pt(133. + q.x * 5.38, 114. + q.y * 5.38);
    for w in &g.k.walls {
        p.rect_filled(
            Rect::from_center_size(
                radar(bevy_math::vec2(w.p.x, w.p.z)),
                vec2(w.half.x, w.half.z) * 10.76,
            ),
            1,
            Color::from_white_alpha(62),
        );
    }
    for (i, point) in g.round.points().iter().enumerate() {
        let pos = g.k.points[i];
        let c = if point.contested {
            GOLD
        } else {
            point.owner.map_or(WHITE, |id| colors[id as usize])
        };
        let x = 640. + (i as f32 - 1.) * 45.;
        let tag = ["A", "B", "C"][i];
        p.circle_filled(pt(x, 73.), 14., c);
        text(x, 73., tag, 17., INK);
        p.circle_stroke(radar(pos), 13., Stroke::new(2., c));
        p.text(
            radar(pos) + vec2(0., -22.),
            Align2::CENTER_CENTER,
            tag,
            FontId::proportional(13.),
            c,
        );
        let anchor = clip * xyz(pos, 2.69).extend(1.);
        if anchor.w > 1. && pos.distance(g.pos) > 3.2 {
            let v = vec2(
                0.5 + 0.5 * anchor.x / anchor.w,
                0.5 - 0.5 * anchor.y / anchor.w,
            ) * screen;
            let mark = pos2(v.x, (v.y - 55.).max(141. + o.y));
            if mark.x > 54.
                && mark.x < screen.x - 54.
                && mark.y < screen.y - 124.
                && !(mark.x < 252. + o.x && mark.y < 270. + o.y)
            {
                p.rect_filled(Rect::from_center_size(mark, vec2(96., 33.)), 12, INK);
                p.text(
                    mark,
                    Align2::CENTER_CENTER,
                    format!("{tag}   {:.0} m", pos.distance(g.pos)),
                    FontId::proportional(17.),
                    c,
                );
            }
        }
        if pos.distance(g.pos) <= crate::game::RANGE {
            panel(515., 575., 302., 59.);
            let name = if point.contested {
                "Contested"
            } else if point.owner == Some(0) {
                "Holding"
            } else {
                "Claiming"
            };
            text(666., 599., &format!("{}    /    {name}", NAMES[i]), 19., c);
            let width = if point.owner == Some(0) {
                266.
            } else {
                266. * point.elapsed as f32 / g.k.profile.rules().capture_ticks as f32
            };
            p.rect_filled(Rect::from_min_size(pt(533., 618.), vec2(width, 6.)), 3, c);
        }
    }
    for (i, a) in g.bots.iter().enumerate() {
        let center = radar(a.p);
        if i == 0 {
            let dir = vec2(g.yaw.sin(), -g.yaw.cos());
            p.add(egui::Shape::convex_polygon(
                vec![
                    center + dir * 10.,
                    center - dir * 5. - dir.rot90() * 6.,
                    center - dir * 5. + dir.rot90() * 6.,
                ],
                WHITE,
                Stroke::new(1.5, INK),
            ));
        } else {
            p.circle_filled(center, 4., colors[a.team]);
        }
    }
    panel(1039., 26., 211., 65.);
    let cd = g.bots[0].ability.cooldown();
    text(
        1145.,
        51.,
        &if cd == 0 {
            "E    DASH READY".to_string()
        } else {
            format!("DASH     {:.1}s", cd as f32 / 60.)
        },
        17.,
        if cd == 0 { BLUE } else { WHITE },
    );
    p.rect_filled(
        Rect::from_min_size(
            pt(1056., 71.),
            vec2(
                176. * (1. - cd as f32 / g.k.profile.rules().cooldown_ticks as f32),
                5.,
            ),
        ),
        2,
        BLUE,
    );
    if g.ticks < 117
        && !g
            .k
            .points
            .iter()
            .any(|p| g.pos.distance(*p) < crate::game::RANGE)
    {
        panel(432., 583., 416., 52.);
        text(
            640.,
            609.,
            &format!(
                "Stand in a circle for {} s to claim it",
                g.k.profile.rules().capture_ticks / 60
            ),
            19.,
            WHITE,
        );
    }
    panel(152., 645., 976., 51.);
    text(
        640.,
        670.,
        "WASD  Move    Shift  Run    Space  Jump    E  Dash    C  Crouch    Arrows  Look    M  Style    P  Pause    R  Retry",
        17.,
        WHITE,
    );
    if g.arm < 0.34 {
        panel(523., 121., 234., 36.);
        text(640., 139., "Close view   /   Home to reset", 15., WHITE);
    }
    if paused || g.round.outcome() != Outcome::Running {
        let (s, c) = match g.round.outcome() {
            Outcome::Winner(0) => ("Tide wins", BLUE),
            Outcome::Winner(_) => ("Flare wins", RED),
            Outcome::Draw => ("Draw", GOLD),
            _ => ("Relay paused", WHITE),
        };
        panel(424., 264., 432., 172.);
        text(
            640.,
            301.,
            if g.k.mounted {
                "HARBOR RELAY    /    LOCAL RULES"
            } else {
                "HARBOR RELAY    /    ORIGINAL RULES"
            },
            15.,
            WHITE,
        );
        text(640., 348., s, 38., c);
        text(
            640.,
            403.,
            if paused {
                "P   Resume     Esc   Quit"
            } else {
                "R   Play again     Esc   Quit"
            },
            17.,
            WHITE,
        );
    }
}
