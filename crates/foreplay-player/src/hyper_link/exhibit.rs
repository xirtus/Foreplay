// SPDX-License-Identifier: MPL-2.0
//! In-world exhibit cues share the camera that rendered this frame.
//! Drawing never advances a timer or modifies the running session.
use super::*;
use egui::{Align2, Color32 as Ink, FontId, Painter, Pos2, Rect, Stroke, vec2};
const GOLD: Ink = Ink::from_rgb(251, 202, 123);
const CREAM: Ink = Ink::from_rgb(250, 243, 225);
const SEA: Ink = Ink::from_rgb(135, 231, 210);
const DIM: Ink = Ink::from_rgb(193, 207, 211);
const TRACK: Ink = Ink::from_rgb(58, 72, 81);
fn title(size: f32) -> FontId {
    FontId::new(size, egui::FontFamily::Name("Coast Display".into()))
}

struct Panel<'a> {
    p: &'a Painter,
    rect: Rect,
}
impl<'a> Panel<'a> {
    fn new(ui: &'a egui::Ui, width: f32, height: f32) -> Self {
        let rect = Rect::from_min_size(ui.max_rect().min + vec2(24., 112.), vec2(width, height));
        let p = ui.painter();
        p.rect_filled(rect, 7., Ink::from_rgba_unmultiplied(9, 20, 27, 230));
        Self { p, rect }
    }
    fn line(&self, y: f32, left: &str, right: &str, ink: Ink) {
        let font = FontId::proportional(15.);
        self.p.text(
            self.rect.min + vec2(17., y),
            Align2::LEFT_CENTER,
            left,
            font.clone(),
            ink,
        );
        self.p.text(
            self.rect.right_top() + vec2(-17., y),
            Align2::RIGHT_CENTER,
            right,
            font,
            ink,
        );
    }
    fn meter(&self, y: f32, part: f32, ink: Ink) {
        let a = self.rect.min + vec2(18., y);
        let width = self.rect.width() - 36.;
        self.p
            .line_segment([a, a + vec2(width, 0.)], Stroke::new(3., TRACK));
        self.p.line_segment(
            [a, a + vec2(width * part.clamp(0., 1.), 0.)],
            Stroke::new(3., ink),
        );
    }
}

pub(super) fn paint(ui: &egui::Ui, game: &Campaign, clip: Mat4) {
    if !game.play.walking() {
        return;
    }
    let frame = ui.max_rect();
    let p = ui.painter();
    let project = |position: Vec3| -> Option<(Pos2, f32)> {
        let c = clip * position.extend(1.);
        if c.w <= 0.18 || c.w >= 38. || c.z < 0. || c.z > c.w || c.x.abs() > c.w || c.y.abs() > c.w
        {
            return None;
        }
        Some((
            frame.center() + vec2(c.x, -c.y) * frame.size() * (0.5 / c.w),
            c.w,
        ))
    };
    for beacon in game.play.information_beacons(game.player.position) {
        let Some((at, _)) = project(beacon.position) else {
            continue;
        };
        let text = beacon.title.chars().take(42).collect::<String>();
        let ink = if beacon.in_range { GOLD } else { CREAM };
        let detail = if beacon.in_range {
            "Read".to_owned()
        } else {
            format!("{:.0} m", beacon.distance)
        };
        let label = p.layout_no_wrap(text, FontId::proportional(16.), ink);
        let hint = p.layout_no_wrap(detail, FontId::proportional(13.), DIM);
        let width = label.size().x.max(hint.size().x) + 30.;
        let card = Rect::from_center_size(at - vec2(0., 22.), vec2(width, 49.));
        p.rect_filled(card, 6., Ink::from_rgba_unmultiplied(9, 20, 27, 232));
        p.galley(
            card.center_top() + vec2(-label.size().x * 0.5, 5.),
            label,
            ink,
        );
        p.galley(
            card.center_bottom() - vec2(hint.size().x * 0.5, 19.),
            hint,
            DIM,
        );
        p.circle_filled(card.center_bottom() + vec2(0., 6.), 2.5, ink);
    }
    let hues = [
        Ink::from_rgb(255, 169, 143),
        SEA,
        Ink::from_rgb(210, 173, 255),
        Ink::from_rgb(238, 164, 203),
        Ink::from_rgb(223, 217, 145),
        Ink::from_rgb(144, 222, 166),
        Ink::from_rgb(164, 192, 255),
        GOLD,
    ];
    for (id, point) in game.painted_boards() {
        if let Some((at, depth)) = project(point) {
            let r = (98. / depth).clamp(5., 21.);
            let ink = hues[usize::from(id - 1)];
            p.circle_filled(at, r * 1.4, ink.gamma_multiply(0.28));
            p.circle_stroke(at, r, Stroke::new(2., ink));
            p.circle_filled(at, r * 0.26, ink);
        }
    }
    if let Some(palette) = game.palette_view() {
        let panel = Panel::new(ui, 355., 107.);
        let ink = hues[usize::from(palette.id - 1)];
        panel.line(
            22.,
            "WAYFARER  /  LIGHT PAINT",
            &format!("{} / {}", palette.score, palette.total),
            GOLD,
        );
        let cue = if palette.cooldown > 0 {
            "Recharging"
        } else if palette.painted {
            "Try a different board"
        } else if palette.locked {
            "Period   Paint with light"
        } else {
            "Comma   Focus on a board"
        };
        panel.line(51., cue, &format!("{:.0} mana", palette.mana), CREAM);
        panel.meter(77., 1. - palette.cooldown as f32 / 72., ink);
        if let Some((at, _)) = project(palette.position) {
            if palette.locked {
                p.circle_stroke(at, 25., Stroke::new(1.8, ink));
            }
            if palette.flash > 0 {
                let k = palette.flash as f32 / 48.;
                p.circle_stroke(
                    at,
                    26. + 36. * (1. - k),
                    Stroke::new(3., ink.gamma_multiply(k)),
                );
            }
        }
        return;
    }
    if let Some(view) = game.pool_display()
        && view
            .origins
            .iter()
            .any(|v| v.distance_squared(game.player.position) < 17. * 17.)
    {
        // One cached number shape shared by all visible leases.
        let font = title(21.);
        let n = p.layout_no_wrap("25".into(), font, Ink::WHITE);
        for mark in game.pool_marks() {
            let anchor = mark.position
                + Vec3::Y
                    * if mark.label {
                        1.25
                    } else {
                        0.58 + 2.45 * mark.age
                    };
            let Some((xy, depth)) = project(anchor) else {
                continue;
            };
            let opacity = ((1. - mark.age) * 3.7).min(1.) * (mark.age * 28. + 0.3).min(1.);
            if mark.label {
                let at = xy - n.size() * 0.5;
                p.galley_with_override_text_color(
                    at + vec2(1., 1.8),
                    n.clone(),
                    Ink::BLACK.gamma_multiply(opacity * 0.72),
                );
                p.galley_with_override_text_color(
                    at,
                    n.clone(),
                    Ink::WHITE.gamma_multiply(opacity),
                );
            } else {
                let r = (90. / depth).clamp(3., 14.) * (1. - 0.64 * mark.age);
                let center = xy + vec2((mark.age * 11.).sin() * 7., 0.);
                for (f, t) in [(2., 0.09), (1., 0.28), (0.41, 0.82)] {
                    p.circle_filled(center, r * f, GOLD.gamma_multiply(t * opacity));
                }
                for axis in [vec2(0., 1.8), vec2(0.8, 0.)] {
                    p.line_segment(
                        [center - axis * r, center + axis * r],
                        Stroke::new(1.2, CREAM.gamma_multiply(opacity)),
                    );
                }
            }
        }
        let panel = Panel::new(ui, 336., 171.);
        panel.line(
            23.,
            "ACTOR POOL",
            &format!("{} / 3 timers", view.started.iter().filter(|v| **v).count()),
            GOLD,
        );
        for (i, noun) in ["Text actors", "Light motes"].iter().enumerate() {
            let y = 52. + 42. * i as f32;
            panel.line(
                y,
                noun,
                &format!("{} / {} active", view.live[i], view.capacity[i]),
                CREAM,
            );
            panel.meter(
                y + 16.,
                view.live[i] as f32 / view.capacity[i] as f32,
                [SEA, GOLD][i],
            );
        }
        panel.line(
            134.,
            "Requests",
            &view.requests.map(u64::from).iter().sum::<u64>().to_string(),
            DIM,
        );
        panel.line(154., "Step back onto a ring to stop its timer.", "", DIM);
        return;
    }
    if let Some(f) = game.focus_view() {
        let warm = f.timing <= 0.1 || f.timing >= 0.9;
        if let Some((at, depth)) = project(f.position) {
            let dial = f.locked && f.practice;
            let color = if dial && warm || f.flash != 0 {
                SEA
            } else {
                GOLD
            };
            let radius = if dial {
                38.
            } else {
                (115. / depth).clamp(12., 34.)
            };
            if f.locked {
                p.circle_stroke(at, radius, Stroke::new(3.5, Ink::from_black_alpha(114)));
                p.circle_stroke(at, radius, Stroke::new(1.5, color));
            }
            for axis in [vec2(0., 1.), vec2(0., -1.), vec2(1., 0.), vec2(-1., 0.)] {
                p.line_segment(
                    [at + axis * (radius - 2.), at + axis * (radius + 5.)],
                    Stroke::new(2., color),
                );
            }
            if dial {
                for i in -9..=9 {
                    let arm = egui::Vec2::angled(std::f32::consts::TAU * (i as f32 / 90. - 0.25));
                    p.circle_filled(at + arm * radius, 2.6, SEA);
                }
                let cursor =
                    at + egui::Vec2::angled(std::f32::consts::TAU * (f.timing - 0.25)) * radius;
                p.circle_filled(cursor, 6., TRACK);
                p.circle_filled(cursor, 4., CREAM);
                if f.guard_flash > 0 {
                    let fade = f.guard_flash as f32 / 48.;
                    p.circle_stroke(
                        at,
                        radius + 12. + 39. * (1. - fade),
                        Stroke::new(3., Ink::from_rgb(188, 157, 255).gamma_multiply(fade)),
                    );
                }
                if f.flash > 0 {
                    let k = f.flash as f32 / 48.;
                    p.circle_stroke(
                        at,
                        radius + (1. - k) * 47.,
                        Stroke::new(2., SEA.gamma_multiply(k)),
                    );
                }
            }
        }
        let panel = Panel::new(ui, 329., if f.practice && f.locked { 167. } else { 74. });
        panel.line(
            23.,
            if f.practice {
                "WAYFARER  /  CHIMES"
            } else {
                "FOCUS"
            },
            f.label,
            GOLD,
        );
        panel.line(
            51.,
            if f.locked {
                "Comma    Release focus"
            } else {
                "Comma    Follow with camera"
            },
            "",
            CREAM,
        );
        if f.practice && f.locked {
            let cue = if f.cooldown > 0 {
                "Recharging"
            } else if f.mana < 8. {
                "Needs 8 mana"
            } else if warm {
                "Period    Chime now"
            } else {
                "Wait for the green arc"
            };
            panel.line(
                78.,
                cue,
                &format!("{:.0} mana", f.mana),
                if warm && f.cooldown == 0 { SEA } else { DIM },
            );
            panel.meter(95., 1. - f.cooldown as f32 / 72., SEA);
            panel.line(
                119.,
                &format!("{} chimes", f.score),
                &format!("{} in a row", f.chain),
                CREAM,
            );
            panel.line(
                145.,
                if f.guard_recovery > 0 {
                    "Guard recovering"
                } else {
                    "Shift+Period   Guard"
                },
                &format!("{} deflected", f.guarded),
                Ink::from_rgb(205, 179, 244),
            );
        }
        return;
    }
    if let Some(guide) = game.leader_hint() {
        let panel = Panel::new(ui, 335., 77.);
        let active = guide.following || guide.waiting;
        let state = if guide.waiting {
            "Waiting"
        } else if guide.following {
            "Following"
        } else {
            "Nearby"
        };
        panel.line(
            22.,
            "WAYFARER   /   GUIDE",
            &format!("{state}    {:.1} m", guide.distance),
            GOLD,
        );
        panel.line(
            51.,
            "Apostrophe",
            guide.action,
            if active { SEA } else { CREAM },
        );
        if let Some((at, _)) = project(guide.position + Vec3::Y * 2.22) {
            let hue = if active { SEA } else { GOLD };
            p.circle_filled(at, 9., Ink::from_black_alpha(154));
            p.circle_stroke(at, 6., Stroke::new(1.6, hue));
            for dx in [-5., 5.] {
                p.line_segment(
                    [at + vec2(0., 16.), at + vec2(dx, 11.)],
                    Stroke::new(2., hue),
                );
            }
        }
        return;
    }
    if let Some(f) = game.field_hint() {
        for site in game.field_sites() {
            if site.kind == foreplay_player::hyper::session::FieldKind::Shore && site.planted {
                continue;
            }
            if let Some((at, d)) = project(site.position + Vec3::Y * 1.42)
                && d < 19.
                && site.position.distance(game.player.position) < 16.
            {
                let tone = if site.ready { SEA } else { GOLD };
                let tag = p.layout_no_wrap(site.label.to_owned(), FontId::proportional(14.), tone);
                let panel = Rect::from_center_size(at, tag.size() + vec2(20., 10.));
                p.rect_filled(panel, 5., Ink::from_rgba_unmultiplied(10, 23, 29, 210));
                p.galley(panel.min + vec2(10., 5.), tag, tone);
                p.circle_filled(panel.center_bottom() + vec2(0., 6.), 2.5, tone);
            }
        }
        let panel = Panel::new(ui, 375., 121.);
        panel.line(
            23.,
            "WAYFARER   /   FIELD WORK",
            &format!("Mastery   {}", f.mastery),
            GOLD,
        );
        panel.line(48., f.title, &format!("{:.1} m", f.meters), CREAM);
        let lead = if f.ready { "\\     " } else { "" };
        panel.line(
            77.,
            &format!("{lead}{}", f.detail),
            "",
            if f.ready { SEA } else { DIM },
        );
        if let Some(progress) = f.progress {
            panel.meter(94., progress, SEA);
        }
        if let Some(time) = f.seconds {
            panel.line(107., "", &format!("{time:.1} s"), DIM);
        }
    }
}
