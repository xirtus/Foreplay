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
use foreplay_rpg::moore_story::{Choice, Phase};
const NIGHT: Color = Color::from_rgb(25, 46, 53);
const SUN: Color = Color::from_rgb(255, 205, 98);
const CREAM: Color = Color::from_rgb(255, 245, 215);
const MINT: Color = Color::from_rgb(154, 228, 190);

pub fn draw(ui: &egui::Ui, g: &Game, o: egui::Vec2, paused: bool) {
    let p = ui.painter();
    let pt = |x, y| pos2(x, y) + o;
    let label = |x: f32, y: f32, s: &str, sz: f32, c: Color| {
        p.text(
            pt(x, y),
            Align2::LEFT_CENTER,
            s,
            FontId::proportional(sz),
            c,
        );
    };
    let center = |x: f32, y: f32, s: &str, sz: f32, c: Color| {
        p.text(
            pt(x, y),
            Align2::CENTER_CENTER,
            s,
            FontId::proportional(sz),
            c,
        );
    };
    let panel = |x, y, w, h, r: u8| {
        let rect = Rect::from_min_size(pt(x, y), vec2(w, h));
        p.rect_filled(rect.translate(vec2(0., 4.)), r, Color::from_black_alpha(38));
        p.rect_filled(rect, r, Color::from_rgba_unmultiplied(19, 42, 49, 237));
        p.rect_stroke(
            rect.shrink(3.),
            r.saturating_sub(2),
            Stroke::new(1., Color::from_rgba_unmultiplied(255, 222, 156, 76)),
            StrokeKind::Inside,
        );
    };
    let fruit = |x, y| {
        for a in [-4., 4.] {
            p.circle_filled(pt(x + a, y), 8., Color::from_rgb(236, 89, 51));
        }
        p.circle_filled(pt(x - 5., y - 3.), 2.5, CREAM);
        p.line_segment([pt(x, y - 6.), pt(x + 4., y - 13.)], Stroke::new(3., MINT));
        p.circle_filled(pt(x + 6., y - 12.), 3.3, MINT);
    };
    if !paused && g.river.page.is_some() {
        river_hud(ui, g, o);
        return;
    }
    let (_, title, near) = g.target();
    let where_to = g.marker();
    let stage = g.phase(g.job());
    let chapter = if g.lit() {
        "HOME AGAIN"
    } else if g.complete() {
        "03   /   SONG OF THE TIDE"
    } else if g.job() == 0 {
        "01   /   THE FIRST PRESS"
    } else {
        "02   /   ACROSS THE FORD"
    };
    panel(26., 24., 350., 86., 16);
    if g.complete() {
        for a in 0..8 {
            let v = egui::Vec2::angled(a as f32 * std::f32::consts::FRAC_PI_4);
            p.line_segment(
                [pt(57., 69.) + v * 5., pt(57., 69.) + v * 15.],
                Stroke::new(2., SUN),
            );
        }
        p.circle_filled(pt(57., 69.), 4., MINT);
    } else {
        fruit(57., 69.);
    }
    label(85., 49., chapter, 14., SUN);
    label(84., 80., title, 22., CREAM);
    panel(939., 24., 315., 56., 18);
    fruit(965., 55.);
    label(988., 51., &g.story.fruit().to_string(), 19., CREAM);
    label(
        1057.,
        51.,
        &format!("{} XP", g.story.wallet().xp),
        18.,
        MINT,
    );
    p.circle_filled(pt(1160., 52.), 9., SUN);
    p.circle_stroke(pt(1160., 52.), 5., Stroke::new(1., NIGHT));
    label(1179., 51., &g.story.wallet().gold.to_string(), 18., CREAM);
    if let Some(line) = g.story.conversation() {
        panel(219., 510., 842., 182., 21);
        let name = [
            "NORI   /   BAKER",
            "BRAM   /   RIVER KEEPER",
            "NELL   /   MILLER",
        ][g.talking];
        label(248., 541., name, 16., SUN);
        let msg = match (g.talking, stage) {
            (0, Phase::Offered) => format!(
                "I need {} pickings for the cider. Can you try the trees up the lane?",
                g.k.need
            ),
            (0, _) => "Just in time. I'll send a warm loaf to the landing for you.".into(),
            (1, Phase::Offered) => {
                "Nell's waiting across the river. Will you walk her back to the landing?".into()
            }
            (1, Phase::Visit) => "Look for the lantern ring beyond the wooden bridge.".into(),
            (1, _) => "Both home safe. Stay for the lighting of the harvest fires.".into(),
            _ => "That water is quick today. Lead the way and I'll follow you.".into(),
        };
        label(248., 582., &msg, 21., CREAM);
        if line.seconds > 0 {
            label(
                248.,
                644.,
                &format!("{} s    /    Listening", line.seconds),
                17.,
                MINT,
            );
            for i in 0..line.seconds.min(15) {
                p.rect_filled(
                    Rect::from_min_size(pt(406. + i as f32 * 22., 642.), vec2(17., 5.)),
                    2,
                    SUN,
                );
            }
        } else {
            for (i, r) in g.story.replies().iter().enumerate() {
                let action = match r.act {
                    Choice::Accept => "I'll go",
                    Choice::Leave => "Maybe later",
                    Choice::Invite => "Walk with me",
                    Choice::Finish => "Collect reward",
                };
                let x = 247. + i as f32 * 275.;
                p.rect_filled(
                    Rect::from_min_size(pt(x, 622.), vec2(247., 43.)),
                    10,
                    if r.act != Choice::Leave { SUN } else { MINT },
                );
                label(
                    x + 17.,
                    643.,
                    &format!("{}    {}", i + 1, action),
                    19.,
                    NIGHT,
                );
            }
        }
    } else if g.lit() {
        panel(365., 514., 550., 162., 20);
        center(640., 547., "T I D E   M I L L", 16., SUN);
        center(640., 591., "The river sings", 36., CREAM);
        center(
            640.,
            640.,
            &format!(
                "3 lanterns lit     /     +{} magic XP     /     R   Restart",
                g.river.book.xp()
            ),
            18.,
            MINT,
        );
    } else {
        let window = vec2(1280., 720.) + 2. * o;
        let clip = crate::land::clip(g, window.x / window.y);
        let pos = bevy_math::vec3(where_to.x, if near { 2.65 } else { 2.72 }, where_to.y);
        let a = clip * pos.extend(1.);
        let v = vec2(a.x * window.x, -a.y * window.y) * 0.5 / a.w.abs().max(0.1);
        let marker = pt(640., 360.) + v.clamp(vec2(-525., -215.), vec2(525., 214.));
        let dist = g.pos.distance(where_to);
        let text = if near && g.complete() {
            "+".into()
        } else if near {
            "E".into()
        } else {
            format!("{dist:.0} m")
        };
        let w = if near { 37. } else { 62. };
        p.rect_filled(Rect::from_center_size(marker, vec2(w, 36.)), 14, SUN);
        p.add(egui::Shape::convex_polygon(
            vec![
                marker + vec2(-8., 16.),
                marker + vec2(8., 16.),
                marker + vec2(0., 24.),
            ],
            SUN,
            Stroke::NONE,
        ));
        p.text(
            marker,
            Align2::CENTER_CENTER,
            text,
            FontId::proportional(18.),
            NIGHT,
        );
        if g.river.ttl == 0 && g.ticks < g.until && !g.notice.is_empty() {
            panel(493., 113., 294., 41., 19);
            center(640., 133., &g.notice, 17., MINT);
        }
        panel(279., 641., 722., 54., 17);
        center(
            640.,
            668.,
            if g.complete() {
                "WASD  Move      Space  Left      Q  Right      B  Spellbook      M  Style      P  Pause"
            } else {
                "WASD  Move     Shift  Run     E  Talk / Pick     B  Spellbook     M  Style     P  Pause     R  Retry"
            },
            17.,
            CREAM,
        );
    }
    if g.story.conversation().is_none() {
        river_hud(ui, g, o);
    }
    if paused {
        p.rect_filled(ui.max_rect(), 0, Color::from_black_alpha(122));
        panel(435., 280., 410., 160., 20);
        center(640., 320., "Tide Mill", 34., CREAM);
        center(
            640.,
            363.,
            if g.k.mounted {
                "Local story profile"
            } else {
                "Original story profile"
            },
            17.,
            MINT,
        );
        center(640., 404., "P   Resume       Esc   Quit", 19., SUN);
    }
}

fn river_hud(ui: &egui::Ui, g: &Game, o: egui::Vec2) {
    use crate::river::HANDS;
    let r = &g.river;
    let p = ui.painter();
    let pt = |x, y| pos2(x, y) + o;
    let panel = |x, y, w, h, c| {
        let area = Rect::from_min_size(pt(x, y), vec2(w, h));
        p.rect_filled(area, 13, c);
        p.rect_stroke(
            area.shrink(2.),
            11,
            Stroke::new(1., Color::from_rgba_unmultiplied(254, 233, 174, 56)),
            StrokeKind::Inside,
        );
    };
    let text = |x, y, s: &str, size, c| {
        p.text(
            pt(x, y),
            Align2::LEFT_CENTER,
            s,
            FontId::proportional(size),
            c,
        );
    };
    let meter = |x, y, w, value: f32, c| {
        p.rect_filled(
            Rect::from_min_size(pt(x, y), vec2(w, 5.)),
            2,
            Color::from_rgb(63, 85, 86),
        );
        p.rect_filled(
            Rect::from_min_size(pt(x, y), vec2(w * value.clamp(0., 1.), 5.)),
            2,
            c,
        );
    };
    let slate = Color::from_rgb(31, 60, 65);
    let mist = Color::from_rgb(180, 205, 196);
    let iris = Color::from_rgb(169, 196, 255);
    let hues = [MINT, iris];
    let stars = |x, y, radius: f32, n: usize, c| {
        let center = pt(x, y);
        let point = |i: usize| {
            center
                + egui::Vec2::angled(
                    i as f32 * std::f32::consts::TAU / (n * 2) as f32 - std::f32::consts::FRAC_PI_2,
                ) * radius
                    * if i % 2 == 0 { 1. } else { 0.46 }
        };
        p.circle_stroke(center, radius * 1.17, Stroke::new(1., c));
        for i in 0..n * 2 {
            p.line_segment([point(i), point(i + 1)], Stroke::new(1.6, c));
        }
        p.circle_filled(center, radius * 0.18, c);
    };
    if let Some(index) = r.page {
        p.rect_filled(ui.max_rect(), 0, Color::from_black_alpha(145));
        panel(187., 106., 906., 508., NIGHT);
        text(222., 151., "The river book", 31., CREAM);
        text(
            222.,
            190.,
            if r.favorites {
                "FAVOURITES"
            } else {
                "KNOWN SPELLS"
            },
            13.,
            MINT,
        );
        let first = index / 6 * 6;
        text(
            482.,
            190.,
            &format!("{} / {}", index + 1, r.list().count()),
            14.,
            mist,
        );
        for (j, s) in r.list().skip(first).take(6).enumerate() {
            let y = 232. + j as f32 * 48.;
            let selected = j + first == index;
            let c = if selected { NIGHT } else { CREAM };
            if selected {
                panel(211., y - 22., 342., 44., SUN);
            }
            stars(238., y, 10., 5 + s.school as usize % 4, c);
            text(263., y, r.name(s), 18., c);
            if r.favorite(s.id) {
                text(419., y, "Fav", 13., c);
            }
            for (i, h) in HANDS.into_iter().enumerate() {
                if r.book.equipped(h) == Some(s) {
                    text(478. + i as f32 * 30., y, ["L", "R"][i], 16., c);
                }
            }
        }
        let selected = r.list().nth(index).unwrap();
        let skill = r.book.skill(selected.school).unwrap();
        panel(580., 133., 484., 365., slate);
        text(
            610.,
            166.,
            if r.mounted {
                "LOCAL SPELLS"
            } else {
                "MILL SPELLS"
            },
            13.,
            MINT,
        );
        text(609., 205., r.name(selected), 30., CREAM);
        stars(990., 198., 37., 5 + selected.school as usize % 4, SUN);
        let mode = if selected.dual {
            "Paired or single"
        } else {
            "Single hand"
        };
        let hold = if selected.hold_ticks > 0 {
            format!("{:.1} s hold", selected.hold_ticks as f32 / 60.)
        } else {
            "Instant".into()
        };
        text(
            610.,
            245.,
            &format!("{mode}    /    {hold}    /    {} power", selected.cost),
            17.,
            CREAM,
        );
        text(
            610.,
            278.,
            &format!(
                "Magnitude {}       Duration {} s",
                selected.magnitude, selected.duration_seconds
            ),
            16.,
            mist,
        );
        text(
            610.,
            334.,
            &format!(
                "School {}      Level {}      {}% trained",
                selected.school + 1,
                skill.level,
                skill.progress
            ),
            17.,
            MINT,
        );
        meter(610., 354., 421., skill.progress as f32 / 100., MINT);
        text(
            610.,
            393.,
            &format!(
                "{} / 100 power         {} magic XP",
                r.book.power(),
                r.book.xp()
            ),
            17.,
            iris,
        );
        meter(610., 413., 421., r.book.power() as f32 / 100., iris);
        text(
            610.,
            461.,
            if r.ttl > 0 {
                r.message
            } else {
                "Release after the hand bar fills."
            },
            17.,
            SUN,
        );
        text(
            222.,
            531.,
            "W / S    Browse      F    Favourite      Tab    Filter      Space    Left      Q    Right      Enter    Both",
            16.,
            CREAM,
        );
        text(
            222.,
            573.,
            "H    Restore Lantern tide        B    Close",
            16.,
            SUN,
        );
        return;
    }
    if g.lit() {
        return;
    }
    if r.ttl > 0 {
        panel(475., 108., 330., 42., NIGHT);
        p.text(
            pt(640., 129.),
            Align2::CENTER_CENTER,
            r.message,
            FontId::proportional(17.),
            MINT,
        );
    }
    if g.complete() {
        panel(26., 118., 350., 109., NIGHT);
        text(
            48.,
            142.,
            &format!("LANTERN TIDE      {} / 3 LIT", r.stage),
            14.,
            SUN,
        );
        for (i, &note) in r.song().iter().enumerate() {
            let c = if i == r.notes {
                SUN
            } else if i < r.notes {
                MINT
            } else {
                mist
            };
            text(
                48. + 96. * i as f32,
                172.,
                match note {
                    1 => "Space",
                    2 => "Q",
                    _ => "Space + Q",
                },
                16.,
                c,
            );
        }
        text(
            48.,
            204.,
            if !r.tuned() {
                "B then H to restore both hands"
            } else if !g.target().2 {
                "Step inside the lantern ring"
            } else {
                "Hold to fill, then release on gold"
            },
            16.,
            CREAM,
        );
    }
    if g.complete()
        || r.ttl > 0
        || r.book.power() < 100
        || HANDS.iter().any(|h| r.book.charge(*h) > 0)
    {
        panel(386., 558., 508., 72., NIGHT);
        for (i, h) in HANDS.into_iter().enumerate() {
            let s = r.book.equipped(h).unwrap();
            let x = 408. + 286. * i as f32;
            let c = if r.ready(h) { SUN } else { hues[i] };
            text(
                x,
                582.,
                &format!("{}   {}", ["Space", "Q"][i], r.name(s)),
                15.,
                c,
            );
            meter(
                x,
                604.,
                173.,
                r.book.charge(h) as f32 / s.hold_ticks.max(1) as f32,
                c,
            );
        }
        p.text(
            pt(640., 582.),
            Align2::CENTER_CENTER,
            r.book.power().to_string(),
            FontId::proportional(21.),
            CREAM,
        );
        meter(603., 604., 74., r.book.power() as f32 / 100., SUN);
    }
}
