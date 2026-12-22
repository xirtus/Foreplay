// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_State_Effect. Labels, next pulse and recovery are read from the
//! simulation, so the UI never has to guess whether a treatment can be used.
use super::*;

pub(super) fn conditions(
    c: &Canvas<'_>,
    mut active: Vec<foreplay_player::hyper_play::ConditionView>,
    pack: &str,
    inventory: bool,
) {
    active.sort_by(|a, b| a.pulse.total_cmp(&b.pulse));
    let count = active.len();
    let line = |x: f32, y: f32, w: f32, h: f32| {
        c.bounds(c.rect.left_bottom() + vec2(x, y) * c.scale, w, h)
    };
    for (i, e) in active.into_iter().take(3).enumerate() {
        let x = if inventory { 1168. } else { 244. };
        let y = -199. - 111. * i as f32;
        let pane = line(x, y, 386., 101.);
        let ink = if e.pulse < 0. {
            Color::from_rgb(255, 161, 121)
        } else if e.pulse > 0. {
            Color::from_rgb(126, 227, 204)
        } else {
            GOLD
        };
        c.painter
            .rect_filled(pane, 7., Color::from_rgba_unmultiplied(9, 19, 27, 228));
        c.line(
            line(x - 53., y - 21., 231., 32.),
            &e.label.to_uppercase(),
            22.,
            ink,
            Align2::LEFT_CENTER,
        );
        let duration = e
            .remaining
            .map_or_else(|| "Active".into(), |v| format!("{v:.1} s"));
        c.line(
            line(x + 115., y - 21., 106., 32.),
            &duration,
            22.,
            LIGHT,
            Align2::RIGHT_CENTER,
        );
        let pulse = match e.next_pulse {
            Some(t) if e.pulse != 0. => format!("{:+.0} HP in {t:.1}s", e.pulse),
            _ => String::new(),
        };
        let action = match e.remedy {
            Some(s) if !inventory => format!("{pack}   {s}"),
            Some(s) => s,
            None => String::new(),
        };
        c.line(
            line(x - 87., y + 9., 162., 29.),
            &pulse,
            19.,
            LIGHT,
            Align2::LEFT_CENTER,
        );
        c.line(
            line(x + 86., y + 9., 162., 29.),
            &action,
            19.,
            GOLD,
            Align2::RIGHT_CENTER,
        );
        let bar = line(x, y + 33., 336., 5.);
        c.fill(bar, Color::from_white_alpha(40));
        let percent = match (e.remaining, e.duration) {
            (Some(n), Some(d)) if d > 0. => (n / d).clamp(0., 1.),
            _ => 1.,
        };
        c.fill(
            Rect::from_min_size(bar.min, vec2(bar.width() * percent, bar.height())),
            ink,
        );
        if count > 3 && i == 2 {
            let chip = line(x - 115., y - 71., 150., 32.);
            c.painter.rect_filled(chip, 5., Color::from_rgb(11, 21, 26));
            c.text(
                chip.center(),
                136.,
                &format!("+{} active", count - 3),
                19.,
                LOW,
            );
        }
    }
}

/// The original portable container has four columns and sixteen slots.
/// The left panel selects the source of a transfer. When taking from the
/// pack, occupied cells on the current page also accept a pointer tap.
pub(super) fn pack(
    c: &Canvas<'_>,
    contents: &foreplay_player::hyper_play::BackpackPanel,
    page: usize,
    hits: &mut Vec<(Rect, usize)>,
) {
    let scale = c.scale;
    let center = c.rect.left_center() + vec2(1118., -35.) * scale;
    let paper = c.bounds(center, 670., 798.);
    c.painter
        .rect_filled(paper, 9., Color::from_rgba_unmultiplied(11, 22, 28, 243));
    c.image(8404, paper, Color::from_white_alpha(54));
    let head = c.bounds(paper.center_top() + vec2(0., 54.) * scale, 598., 58.);
    c.line(head, "PACK CONTENTS", 29., LIGHT, Align2::LEFT_CENTER);
    c.line(
        head,
        &format!(
            "{} / 16    ·    {:.1} wt",
            contents.cells.len(),
            contents.weight
        ),
        24.,
        GOLD,
        Align2::RIGHT_CENTER,
    );
    c.fill(
        c.bounds(center - vec2(0., 311.) * scale, 598., 2.),
        Color::from_white_alpha(48),
    );
    let start = (page.saturating_sub(1)) * 9;
    for i in 0..16 {
        let pos =
            paper.min + vec2(105.5 + 153. * (i % 4) as f32, 181. + 153. * (i / 4) as f32) * scale;
        let r = c.bounds(pos, 143., 143.);
        let dark = Color::from_rgb(12, 23, 30);
        c.painter.rect_filled(r, 6., dark);
        let Some(item) = contents.cells.get(i) else {
            c.painter.rect_stroke(
                r,
                6.,
                egui::Stroke::new(1., Color::from_white_alpha(31)),
                egui::StrokeKind::Inside,
            );
            c.text(
                pos,
                87.,
                &(i + 1).to_string(),
                22.,
                Color::from_white_alpha(75),
            );
            continue;
        };
        if let Some(choice) = item.choice.filter(|i| (start..start + 9).contains(i)) {
            hits.push((r, choice - start));
        }
        let selected = item.selected;
        c.image(8366, r, if selected { GOLD } else { LIGHT });
        if selected {
            c.trim(r);
        }
        let fg = if selected { GOLD } else { LIGHT };
        if let Some(icon) = item.icon {
            c.image(
                icon,
                c.bounds(pos - vec2(0., 15.) * scale, 81., 81.),
                Color::WHITE,
            );
        }
        let badge = c.bounds(r.right_top() + vec2(-25., 23.) * scale, 47., 31.);
        c.painter
            .rect_filled(badge, 4., Color::from_rgba_unmultiplied(9, 17, 23, 234));
        c.text(badge.center(), 41., &item.count.to_string(), 22., fg);
        c.text(pos + vec2(0., 39.) * scale, 128., &item.label, 19., fg);
        if let Some(pct) = item.freshness {
            let bar = c.bounds(pos + vec2(0., 59.) * scale, 113., 5.);
            c.fill(bar, Color::from_white_alpha(34));
            c.fill(
                Rect::from_min_size(
                    bar.min,
                    vec2(bar.width() * pct.min(100) as f32 / 100., bar.height()),
                ),
                if pct > 20 {
                    Color::from_rgb(99, 210, 165)
                } else {
                    Color::from_rgb(251, 147, 96)
                },
            );
        }
    }
    let note = if contents.deposit {
        "Select an item on the left to store it"
    } else {
        "Select a stack to take it out"
    };
    c.text(
        paper.center_bottom() - vec2(0., 43.) * scale,
        590.,
        note,
        22.,
        LOW,
    );
}

pub(super) fn loadouts(
    c: &Canvas<'_>,
    panel: &foreplay_player::hyper_play::LoadoutPanel,
    hits: &mut Vec<Rect>,
) {
    let scale = c.scale;
    let sheet = c.bounds(c.rect.center(), 1180., 810.);
    c.painter
        .rect_filled(sheet, 10., Color::from_rgba_unmultiplied(8, 19, 27, 245));
    let heading = c.bounds(sheet.center_top() + vec2(0., 62.) * scale, 1060., 64.);
    c.line(
        heading,
        "Equipment presets",
        45.,
        LIGHT,
        Align2::LEFT_CENTER,
    );
    for (i, entry) in panel.rows.iter().enumerate() {
        let row = c.bounds(
            sheet.center_top() + vec2(0., 183. + i as f32 * 141.) * scale,
            1060.,
            126.,
        );
        let selected = i == panel.cursor;
        let background = if selected {
            Color::from_rgb(56, 48, 35)
        } else {
            Color::from_rgb(18, 31, 41)
        };
        c.painter.rect_filled(row, 7., background);
        if selected {
            c.trim(row);
        }
        hits.push(row);
        let at = row.left_top() + vec2(27., 24.) * scale;
        let label = format!("{}    {}", i + 1, entry.title);
        c.line(
            Rect::from_min_size(at, vec2(935., 36.) * scale),
            &label,
            28.,
            LIGHT,
            Align2::LEFT_CENTER,
        );
        let detail = if !entry.saved {
            "Press E to save your current gear and shortcuts".to_owned()
        } else if !entry.missing.is_empty() {
            format!("Missing {}", entry.missing.join(", "))
        } else {
            let pinned = entry
                .shortcuts
                .iter()
                .map(|(slot, item)| format!("{slot} {item}"))
                .collect::<Vec<_>>()
                .join("  ·  ");
            let gear = entry.gear.join(", ");
            if pinned.is_empty() {
                gear
            } else if gear.is_empty() {
                pinned
            } else {
                format!("{gear}    /    {pinned}")
            }
        };
        let ink = if entry.missing.is_empty() { LOW } else { GOLD };
        c.line(
            Rect::from_min_size(at + vec2(0., 46.) * scale, vec2(935., 30.) * scale),
            &detail,
            22.,
            ink,
            Align2::LEFT_CENTER,
        );
        if panel.active == Some(i) {
            let tag = Rect::from_min_size(
                row.right_top() + vec2(-174., 22.) * scale,
                vec2(145., 29.) * scale,
            );
            c.line(tag, "EQUIPPED", 19., GOLD, Align2::RIGHT_CENTER);
        }
    }
    c.text(
        sheet.center_bottom() - vec2(0., 42.) * scale,
        1060.,
        "Arrows   Select     E   Save     Enter   Equip     Shift+E   Clear     Backspace   Close",
        22.,
        LOW,
    );
}

pub(super) fn classes(
    c: &Canvas<'_>,
    cursor: usize,
    selected: Option<usize>,
    classes: &[foreplay_player::hyper_play::wayfarer::ClassInfo<'_>; 3],
    hits: &mut Vec<Rect>,
) {
    let scale = c.scale;
    let sheet = c.bounds(c.rect.center(), 1160., 753.);
    c.painter
        .rect_filled(sheet, 10., Color::from_rgba_unmultiplied(8, 19, 27, 244));
    let header = c.bounds(sheet.center_top() + vec2(0., 61.) * scale, 1040., 72.);
    c.line(header, "Choose a class", 45., LIGHT, Align2::LEFT_CENTER);
    for (i, class) in classes.iter().enumerate() {
        let row = c.bounds(
            sheet.center_top() + vec2(0., 190. + i as f32 * 168.) * scale,
            1040.,
            149.,
        );
        c.painter.rect_filled(
            row,
            7.,
            if cursor == i {
                Color::from_rgb(56, 48, 35)
            } else {
                Color::from_rgb(18, 31, 41)
            },
        );
        if cursor == i {
            c.trim(row);
        }
        hits.push(row);
        let at = row.left_top() + vec2(27., 18.) * scale;
        for (y, text, size, ink) in [
            (0., class.name, 32., LIGHT),
            (47., class.passive, 24., GOLD),
            (89., class.description, 21., LOW),
        ] {
            c.line(
                Rect::from_min_size(at + vec2(0., y) * scale, vec2(936., 35.) * scale),
                text,
                size,
                ink,
                Align2::LEFT_CENTER,
            );
        }
        if selected == Some(i) {
            c.line(
                c.bounds(row.right_top() + vec2(-106., 31.) * scale, 176., 29.),
                "SELECTED",
                19.,
                GOLD,
                Align2::RIGHT_CENTER,
            );
        }
    }
    c.text(
        sheet.center_bottom() - vec2(0., 40.) * scale,
        1040.,
        "Arrows   Select     Enter   Apply     Shift+E   Clear     Esc   Close",
        22.,
        LOW,
    );
}
