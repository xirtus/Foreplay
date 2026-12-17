// SPDX-License-Identifier: MPL-2.0
//! Compact objectives and personal or station crafting. A bearing and an
//! unoccluded destination badge refer to the same world point as the atlas.
//! The needle is a compass, never an assertion that a straight path is clear.
use super::*;
use bevy_math::Vec3;
use foreplay_player::hyper::session::Campaign;
use foreplay_player::hyper_play::Guidance;
const INK: Color = Color::from_rgba_premultiplied(10, 17, 23, 233);
const TEAL: Color = Color::from_rgb(132, 230, 212);

fn direction(feet: Vec3, to: Vec3, yaw: f32) -> Vec2 {
    let delta = to - feet;
    let angle = delta.x.atan2(-delta.z) - yaw;
    vec2(angle.sin(), -angle.cos())
}
fn text(c: &Canvas<'_>, line: Rect, s: &str, sz: f32, color: Color) {
    let font = |v| FontId::new(v, egui::FontFamily::Name("Coast".into()));
    let face = c
        .painter
        .layout_no_wrap(s.into(), font(sz * c.scale), color);
    let ratio = (line.width() / face.size().x.max(1.)).min(1.);
    c.painter.with_clip_rect(line).text(
        line.left_center(),
        Align2::LEFT_CENTER,
        s,
        font(sz * c.scale * ratio),
        color,
    );
}
fn card(c: &Canvas<'_>, w: f32, h: f32) -> Rect {
    let box_rect = Rect::from_min_size(
        c.rect.right_top() + vec2(-36. - w, 36.) * c.scale,
        vec2(w, h) * c.scale,
    );
    c.painter.rect_filled(box_rect, 8., INK);
    c.painter.rect_filled(
        Rect::from_min_size(box_rect.min, vec2(4., h) * c.scale),
        1.,
        GOLD,
    );
    box_rect
}
fn distance_marker(c: &Canvas<'_>, game: &Campaign, h: &Guidance, mid: Pos2, width: f32) {
    let Some(to) = h.position else {
        return;
    };
    let distance = to.distance(game.player.position);
    let v = direction(game.player.position, to, game.yaw);
    let w = vec2(-v.y, v.x);
    let t = c.scale;
    c.painter.circle_stroke(
        mid,
        18. * t,
        egui::Stroke::new(1., TEAL.gamma_multiply(0.62)),
    );
    if distance < 1.2 {
        c.painter.circle_filled(mid, 6. * t, TEAL);
    } else {
        let a = mid + v * 13. * t;
        for s in [1., -1.] {
            c.painter.add(egui::Shape::convex_polygon(
                vec![a, mid + (-v * 9. + w * 9. * s) * t, mid - v * 4. * t],
                if s > 0. {
                    TEAL
                } else {
                    Color::from_rgb(50, 152, 149)
                },
                egui::Stroke::NONE,
            ));
        }
    }
    let label = format!("{}     {:0.0} m", h.destination, distance);
    text(
        c,
        c.bounds(mid + vec2(width * 0.5 + 34., 0.) * t, width, 36.),
        &label,
        21.,
        TEAL,
    );
}

pub(super) fn paint(c: &Canvas<'_>, game: &Campaign, menu: Option<&str>, guided: bool) {
    let hint = || game.play.guidance(game.player.position);
    let row = |r: Rect, y: f32| {
        c.bounds(
            r.center_top() + vec2(0., y) * c.scale,
            r.width() / c.scale - 60.,
            42.,
        )
    };
    if let Some(item) = game.play.recipe_inspection() {
        let count = item.lines.len().min(4);
        let h = 158. + count as f32 * 47.;
        let marker = hint();
        let has_point = marker.as_ref().is_some_and(|m| m.position.is_some());
        let visible_hint = marker.as_ref().is_some_and(|m| !m.detail.is_empty());
        let r = card(
            c,
            712.,
            h + 44. * f32::from(visible_hint) + 60. * f32::from(has_point),
        );
        text(c, row(r, 36.), "RECIPE", 19., GOLD);
        text(c, row(r, 79.), &item.title, 31., LIGHT);
        text(c, row(r, 119.), &item.detail, 22., LOW);
        for (i, s) in item.lines.iter().take(count).enumerate() {
            let line = row(r, 171. + 47. * i as f32);
            c.painter.hline(
                line.x_range(),
                line.top() - 3.,
                egui::Stroke::new(1., Color::from_white_alpha(25)),
            );
            text(
                c,
                line,
                s,
                23.,
                if s.contains("  need ") { GOLD } else { TEAL },
            );
        }
        if let Some(m) = marker {
            if visible_hint {
                text(c, row(r, h + 12.), &m.detail, 22., LOW);
            }
            distance_marker(
                c,
                game,
                &m,
                r.left_bottom() + vec2(50., -38.) * c.scale,
                570.,
            );
        }
    } else if (menu == Some("Quests") || menu.is_none() && !guided)
        && let Some(goal) = hint()
    {
        let r = card(
            c,
            if menu.is_none() { 612. } else { 712. },
            if goal.position.is_some() { 161. } else { 110. },
        );
        text(c, row(r, 36.), &goal.title, 25., GOLD);
        text(c, row(r, 78.), &goal.detail, 21., LIGHT);
        distance_marker(
            c,
            game,
            &goal,
            r.left_top() + vec2(50., 121.) * c.scale,
            r.width() / c.scale - 116.,
        );
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compass_turns_with_the_camera() {
        assert!((direction(Vec3::ZERO, Vec3::NEG_Z, 0.) - (-Vec2::Y)).length() < 1e-5);
        assert!((direction(Vec3::ZERO, Vec3::X, 0.) - (Vec2::X)).length() < 1e-5);
        assert!(
            (direction(Vec3::ZERO, Vec3::X, std::f32::consts::FRAC_PI_2) - (-Vec2::Y)).length()
                < 1e-5
        );
    }
}
