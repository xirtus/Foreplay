// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_InteractionPad_InformationPrompt (LI_Information). The input
//! owns the lifetime and the anchor. Layout keeps the permanent HUD legible.
use super::*;
use foreplay_player::hyper_play::InformationPrompt;

fn slot(frame: Rect, row: u8, col: u8) -> Rect {
    let x = match col {
        0 => frame.left() + 180.,
        1 => frame.center().x + 20.,
        _ => frame.right() - 180.,
    };
    let y = match (row, col) {
        (0, 0) => frame.top() + 162.,
        (0, 2) => frame.top() + 189.,
        (0, _) => frame.top() + 65.,
        (2, 2) => frame.bottom() - 286.,
        (2, _) => frame.bottom() - 138.,
        (1, 2) => frame.center().y - 48.,
        _ => frame.center().y,
    };
    Rect::from_center_size(pos2(x, y), vec2(312., 92.))
}

pub(super) fn paint(ui: &egui::Ui, prompt: InformationPrompt<'_>, input: &str) {
    let panel = slot(ui.max_rect(), prompt.row, prompt.column);
    let p = ui.painter();
    let accent = if prompt.custom {
        Color32::from_rgb(125, 233, 213)
    } else {
        Color32::from_rgb(251, 201, 120)
    };
    let alpha = (prompt.remaining / 0.30).clamp(0., 1.);
    let fade = |c: Color32| c.gamma_multiply(alpha);
    let font = |s| FontId::new(s, FontFamily::Name("Coast".into()));
    p.rect_filled(
        panel.translate(vec2(0., 4.)),
        7.,
        fade(Color32::from_black_alpha(50)),
    );
    p.rect_filled(
        panel,
        7.,
        fade(Color32::from_rgba_unmultiplied(9, 19, 27, 240)),
    );
    let at = panel.left_top() + vec2(16., 12.);
    let mark = at + vec2(9., 10.);
    if prompt.custom {
        p.add(egui::Shape::convex_polygon(
            vec![
                mark - vec2(0., 9.),
                mark + vec2(9., 0.),
                mark + vec2(0., 9.),
                mark - vec2(9., 0.),
            ],
            fade(accent),
            egui::Stroke::NONE,
        ));
    } else {
        p.circle_stroke(mark, 8., egui::Stroke::new(1.4, fade(accent)));
        p.text(mark, Align2::CENTER_CENTER, "i", font(13.), fade(accent));
    }
    p.text(
        at + vec2(28., 0.),
        Align2::LEFT_TOP,
        if prompt.interact {
            format!("{input}    ·    {}", prompt.title)
        } else {
            prompt.title.to_owned()
        },
        font(17.),
        fade(accent),
    );
    let tint = fade(Color32::from_rgb(241, 238, 228));
    let body = p.layout(prompt.body.to_owned(), font(14.), tint, panel.width() - 32.);
    p.galley(at + vec2(0., 26.), body, tint);
    let bar = Rect::from_min_size(
        panel.left_bottom() + vec2(8., -3.),
        vec2(
            (panel.width() - 16.) * (prompt.remaining / prompt.duration).clamp(0., 1.),
            2.,
        ),
    );
    p.rect_filled(bar, 1., fade(accent));
}

#[test]
fn anchors_are_distinct_in_the_virtual_viewport() {
    for (x, y) in [(1280., 720.), (1700., 720.), (1280., 1180.)] {
        let frame = Rect::from_min_size(egui::Pos2::ZERO, vec2(x, y));
        for i in 0..9 {
            let panel = slot(frame, i / 3, i % 3);
            assert!(frame.contains_rect(panel));
            assert!((0..i).all(|j| !panel.intersects(slot(frame, j / 3, j % 3))));
        }
    }
}

// DT_Guides::How_To_Move uses IA_MoveForward, Left, Backward, Right.
// Resolve at paint time, including when re-reading a discovered guide.
pub(super) fn instructions(mut text: String, keys: &[(String, String)]) -> String {
    if text.contains("{0}{1}{2}{3}") && keys.len() >= 4 {
        let labels = [0, 2, 1, 3].map(|i| keys[i].1.as_str());
        text = text.replace("{0}{1}{2}{3}", &labels.join(" "));
    }
    text
}

pub(super) fn guide(
    ui: &egui::Ui,
    note: foreplay_player::hyper_play::GuidePrompt<'_>,
    keys: &[(String, String)],
) {
    let p = ui.painter();
    let a = (note.remaining * 4.).clamp(0., 1.);
    let fade = |c: Color32| c.gamma_multiply(a);
    let font = |s| FontId::new(s, FontFamily::Name("Coast".into()));
    let accent = fade(if note.denied {
        Color32::from_rgb(255, 153, 103)
    } else {
        Color32::from_rgb(239, 197, 124)
    });
    let pale = fade(Color32::from_rgb(245, 241, 227));
    let title = p.layout(note.title.to_owned(), font(20.), accent, 372.);
    let lines = p.layout(
        instructions(note.body.to_owned(), keys),
        font(16.),
        pale,
        372.,
    );
    let height = title.size().y + lines.size().y + 52.;
    let r = Rect::from_min_size(ui.max_rect().min + vec2(24., 112.), vec2(416., height));
    p.rect_filled(
        r.translate(vec2(0., 4.)),
        8.,
        fade(Color32::from_black_alpha(48)),
    );
    p.rect_filled(r, 8., fade(Color32::from_rgba_unmultiplied(8, 18, 25, 235)));
    let body = r.min + vec2(22., title.size().y + 26.);
    p.galley(r.min + vec2(22., 15.), title, accent);
    p.galley(body, lines, pale);
    let start = r.left_bottom() + vec2(14., -6.);
    let end = r.right_bottom() - vec2(14., 6.);
    p.line_segment(
        [start, end],
        egui::Stroke::new(1., fade(Color32::from_white_alpha(35))),
    );
    p.line_segment(
        [
            start,
            start.lerp(end, (note.remaining / note.duration).clamp(0., 1.)),
        ],
        egui::Stroke::new(2., accent),
    );
}

#[test]
fn movement_guide_uses_current_keyboard_mapping() {
    let keys = ["I", "K", "J", "L"].map(|value| (String::new(), value.to_owned()));
    assert_eq!(
        instructions("Use {0}{1}{2}{3} to explore".into(), &keys),
        "Use I J K L to explore"
    );
    assert_eq!(instructions("Page {0}".into(), &keys), "Page {0}");
}
