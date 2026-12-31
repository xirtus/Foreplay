// SPDX-License-Identifier: MPL-2.0
//! The right side, with the dials of what is chosen, and the bar with the tools.

use super::shelf::Choosing;
use super::{DIM, INK, Mode, PALE, PINK, PLUM, Scope, Tool, small};
use crate::map::{Extent, Start};
use crate::world::whole;
use egui::{Color32, RichText, Sense};
use foreplay_bouquet::{Family, Follow, FollowWhat, Formula, PatchId, Plan, Rules, Setting, SettingKind, Settings, Shape, Value};

/// Colours to start from, linear.
const CANDY: [[f32; 3]; 12] = [
    [0.80, 0.78, 0.74],
    [0.03, 0.03, 0.035],
    [0.62, 0.02, 0.03],
    [0.80, 0.16, 0.01],
    [0.80, 0.50, 0.02],
    [0.13, 0.36, 0.03],
    [0.01, 0.20, 0.09],
    [0.01, 0.34, 0.42],
    [0.02, 0.08, 0.50],
    [0.22, 0.03, 0.46],
    [0.80, 0.06, 0.32],
    [0.20, 0.09, 0.035],
];

/// What one frame of a control says.
struct Told<T> {
    value: T,
    /// The control it came from, for one undo step a drag.
    from: egui::Id,
    /// It is being dragged, so quick and rough will do.
    held: bool,
}

/// A slider with its name above. `log` gives small and large factors the same room.
#[allow(clippy::too_many_arguments)]
fn dial(ui: &mut egui::Ui, name: &str, hint: &str, v: f32, [lo, hi]: [f32; 2], usual: f32, unit: &str, whole: bool, log: bool, named: &mut Vec<(String, egui::Pos2)>) -> Option<Told<f32>> {
    let mut n = v;
    let mut out = None;
    ui.horizontal(|ui| {
        ui.label(RichText::new(name).size(12.5)).on_hover_text(hint);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            // back to how it came
            if (v - usual).abs() > 1.0e-4 && ui.add(egui::Button::new(small("↺")).frame(false)).on_hover_text("Back to usual").clicked() {
                n = usual;
            }
        });
    });
    let range = f64::from(hi - lo);
    let places = if whole { 0 } else if range < 0.2 { 3 } else if range > 30.0 { 1 } else { 2 };
    let mut s = egui::Slider::new(&mut n, lo..=hi).max_decimals(places);
    if whole {
        s = s.step_by(1.0);
    }
    if log {
        s = s.logarithmic(true);
    }
    if !unit.is_empty() {
        s = s.suffix(if unit == "×" { "×".to_string() } else { format!(" {unit}") });
    }
    let r = ui.add(s).on_hover_text(hint);
    named.push((format!("dial {name}"), egui::pos2(r.rect.left() + 98.0, r.rect.center().y)));
    if n.to_bits() != v.to_bits() {
        out = Some(Told { value: n, from: r.id, held: r.dragged() });
    }
    out
}

/// The colour as egui paints it.
fn shown(c: [f32; 3]) -> Color32 {
    egui::Rgba::from_rgb(c[0], c[1], c[2]).into()
}

fn colour(ui: &mut egui::Ui, name: &str, hint: &str, v: Option<[f32; 3]>, named: &mut Vec<(String, egui::Pos2)>) -> Option<Told<Option<[f32; 3]>>> {
    let mut out = None;
    ui.label(RichText::new(name).size(12.5)).on_hover_text(hint);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
        let dot = |ui: &mut egui::Ui, c: Option<[f32; 3]>, tip: &str| {
            let (rect, r) = ui.allocate_exact_size(egui::vec2(27.0, 27.0), Sense::click());
            let p = ui.painter();
            let at = rect.center();
            match c {
                Some(c) => {
                    p.circle_filled(at, 11.5, shown(c));
                }
                None => {
                    // as it grows by itself
                    p.circle_filled(at, 11.5, PLUM);
                    p.text(at, egui::Align2::CENTER_CENTER, "🌿", egui::FontId::proportional(13.0), PALE);
                }
            }
            if v == c {
                p.circle_stroke(at, 12.5, egui::Stroke::new(2.0, PALE));
            }
            r.on_hover_text(tip)
        };
        let r = dot(ui, None, "Its own colour");
        if r.clicked() {
            out = Some(Told { value: None, from: r.id, held: false });
        }
        for (i, c) in CANDY.iter().enumerate() {
            let r = dot(ui, Some(*c), "This colour");
            named.push((format!("{name} {i}"), r.rect.center()));
            if r.clicked() {
                out = Some(Told { value: Some(*c), from: r.id, held: false });
            }
        }
        let mut own = v.unwrap_or([0.5, 0.2, 0.6]);
        let r = ui.color_edit_button_rgb(&mut own).on_hover_text("Any colour at all");
        if r.changed() {
            out = Some(Told { value: Some(own), from: r.id, held: false });
        }
    });
    out
}

/// One setting of a kind.
fn setting(ui: &mut egui::Ui, s: &Setting, now: &Settings, named: &mut Vec<(String, egui::Pos2)>) -> Option<Told<Value>> {
    let v = now.get(s);
    ui.push_id(s.key, |ui| match (s.kind, v) {
        (SettingKind::Dial(d), Value::Number(n)) => {
            let log = d.lowest > 0.0 && d.highest / d.lowest > 12.0;
            dial(ui, s.label, s.hint, n, [d.lowest, d.highest], d.usual, d.unit, d.whole, log, named).map(|t| Told { value: Value::Number(t.value), from: t.from, held: t.held })
        }
        (SettingKind::Choice { options, .. }, Value::Choice(c)) => {
            let mut out = None;
            ui.label(RichText::new(s.label).size(12.5)).on_hover_text(s.hint);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                for (key, name) in options {
                    let r = ui.selectable_label(*key == c, *name);
                    if r.clicked() && *key != c {
                        out = Some(Told { value: Value::Choice((*key).into()), from: r.id, held: false });
                    }
                }
            });
            out
        }
        (SettingKind::Colour { .. }, Value::Colour(c)) => colour(ui, s.label, s.hint, c, named).map(|t| Told { value: Value::Colour(t.value), from: t.from, held: false }),
        (SettingKind::Switch { .. }, Value::Switch(mut b)) => {
            let r = ui.checkbox(&mut b, s.label).on_hover_text(s.hint);
            r.changed().then_some(Told { value: Value::Switch(b), from: r.id, held: false })
        }
        _ => None,
    })
    .inner
}

const FOLLOWS: [(&str, FollowWhat, [f32; 2]); 6] = [
    ("height of the land", FollowWhat::Height, [0.0, 60.0]),
    ("steepness", FollowWhat::Slope, [0.0, 45.0]),
    ("depth of the water", FollowWhat::Depth, [0.0, 20.0]),
    ("way in from the edge", FollowWhat::Edge, [0.0, 10.0]),
    ("distance to a road", FollowWhat::Way, [0.0, 20.0]),
    ("patches here and there", FollowWhat::Patchy(12.0), [0.35, 0.65]),
];

/// "Follows": a rule that changes with the land.
fn follows(ui: &mut egui::Ui, title: &str, all: &mut Vec<Follow>) -> bool {
    let before = all.clone();
    ui.label(small(title));
    let mut gone = None;
    for (i, f) in all.iter_mut().enumerate() {
        ui.push_id((title, i), |ui| {
            ui.horizontal(|ui| {
                let now = std::mem::discriminant(&f.what);
                let same = |a: &FollowWhat| std::mem::discriminant(a) == now;
                let name = FOLLOWS.iter().find(|w| same(&w.1)).map_or("", |w| w.0);
                egui::ComboBox::from_id_salt("what").selected_text(name).width(170.0).show_ui(ui, |ui| {
                    for (name, what, range) in FOLLOWS {
                        if ui.selectable_label(same(&what), name).clicked() {
                            (f.what, f.from_to) = (what, range);
                        }
                    }
                });
                if ui.button("✕").clicked() {
                    gone = Some(i);
                }
            });
            egui::Grid::new("numbers").num_columns(4).spacing([5.0, 4.0]).show(ui, |ui| {
                for (k, word) in ["at", "at"].into_iter().enumerate() {
                    ui.label(small(word));
                    ui.add(egui::DragValue::new(&mut f.from_to[k]).speed(0.1).max_decimals(2));
                    ui.label(small("it is"));
                    ui.add(egui::DragValue::new(&mut f.factor[k]).speed(0.01).range(0.0..=5.0).suffix("×").max_decimals(2));
                    ui.end_row();
                }
                if let FollowWhat::Patchy(m) = &mut f.what {
                    ui.label(small("size"));
                    ui.add(egui::DragValue::new(m).speed(0.1).range(0.5..=200.0).suffix(" m"));
                    ui.end_row();
                }
            });
        });
    }
    if let Some(i) = gone {
        all.remove(i);
    }
    if ui.button(small("+ Follow the land")).clicked() {
        all.push(Follow { what: FollowWhat::Height, from_to: [0.0, 60.0], factor: [1.0, 0.0] });
    }
    *all != before
}

fn rule_dials(ui: &mut egui::Ui, r: &mut Rules, front: bool, named: &mut Vec<(String, egui::Pos2)>) -> Option<(egui::Id, bool)> {
    let mut told = None;
    let mut turn = |ui: &mut egui::Ui, name: &str, hint: &str, v: &mut f32, range, usual, unit: &str, log| {
        if let Some(t) = dial(ui, name, hint, *v, range, usual, unit, false, log, named) {
            *v = t.value;
            told = Some((t.from, t.held));
        }
    };
    if front {
        turn(ui, "How many", "New ones come between the old ones; nothing jumps", &mut r.thick, [0.05, 8.0], 1.0, "×", true);
        turn(ui, "How big", "Makes all of them larger or smaller", &mut r.size, [0.2, 5.0], 1.0, "×", true);
        turn(ui, "Grown up", "From bare ground to full grown", &mut r.grown, [0.0, 1.0], 1.0, "", false);
        return told;
    }
    turn(ui, "Spread out", "Push the edge out or pull it in", &mut r.wider, [-20.0, 40.0], 0.0, "m", false);
    turn(ui, "All different", "0 is all the same size", &mut r.vary, [0.0, 3.0], 1.0, "×", false);
    turn(ui, "Soft edge", "Thins out towards the edge", &mut r.soft_edge, [0.0, 20.0], 1.0, "m", false);
    let mut own = r.clump.unwrap_or(0.5);
    turn(ui, "In groups", "0 is evenly spread, 1 is in tight groups", &mut own, [0.0, 1.0], r.clump.unwrap_or(0.5), "", false);
    let mut lean = r.tilt.unwrap_or(0.0);
    turn(ui, "Lean with the hill", "0 stands straight up", &mut lean, [0.0, 1.0], r.tilt.unwrap_or(0.0), "", false);
    if own.to_bits() != r.clump.unwrap_or(0.5).to_bits() {
        r.clump = Some(own);
    }
    if lean.to_bits() != r.tilt.unwrap_or(0.0).to_bits() {
        r.tilt = Some(lean);
    }
    told
}

impl Tool {
    /// Before a control changes something: one undo step for one drag.
    fn touch(&mut self, from: egui::Id, held: bool, patch: PatchId) {
        if self.dragging != Some(from) && self.typing != Some(from) {
            self.remember();
            self.dragging = Some(from);
        }
        self.held = held.then_some(patch);
    }

    pub(super) fn patch_panel(&mut self, ui: &mut egui::Ui) {
        let Some(id) = self.chosen else { return };
        let Some(mut p) = self.plan.get(id).cloned() else { return };
        let mut named = Vec::new();
        ui.add_space(10.0);
        let mut told: Option<(egui::Id, bool)> = None;
        let mut typed = None;
        // rules of other patches ask for this one by its name
        let old_name = p.name.clone();
        let r = ui.add(egui::TextEdit::singleline(&mut p.name).font(egui::FontId::proportional(19.0)).frame(egui::Frame::NONE).desired_width(f32::INFINITY)).on_hover_text("Its name. Click to change it");
        named.push(("its name".into(), r.rect.left_center() + egui::vec2(20.0, 0.0)));
        if r.changed() {
            typed = Some(r.id);
        }
        let area = p.mix.iter().all(|m| self.shelf.get(&m.kind).is_some_and(|k| k.card().family == Family::Areas));
        let count = self.world.get(id).map_or(0, |w| w.stands().len());
        let all_whole = p.mix.iter().all(|m| self.shelf.get(&m.kind).is_none_or(|k| whole(&**k, &k.habits(&m.settings), &p.shape)));
        if area {
            ui.label(small("Nobody sees it in the game. It tells people and animals what this place is for."));
        } else if !all_whole {
            let near = self.world.get(id).is_some_and(|w| w.partly);
            ui.label(small(format!("{count} {}", if near { "around here" } else { "on the map" })));
        }
        for t in self.world.get(id).map_or(&[][..], |w| &w.trouble) {
            ui.label(RichText::new(t).size(12.0).color(PINK));
        }
        if self.one.is_some() && !all_whole && !matches!(&p.shape, Shape::Spots(s) if s.len() == 1) {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.scope, Scope::All, "All of them");
                ui.selectable_value(&mut self.scope, Scope::One, "Only this one");
            });
        }
        if let (Scope::One, Some(key)) = (self.scope, self.one) {
            told = self.one_panel(ui, &mut p, key, &mut named);
        } else {
            ui.horizontal(|ui| {
                let r = ui.button("🎲 Shuffle").on_hover_text("The same, but another way");
                if r.clicked() {
                    p.seed = p.seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1) >> 20;
                    told = Some((r.id, false));
                }
                let r = ui.button(if p.hidden { "Show" } else { "Hide" });
                if r.clicked() {
                    p.hidden = !p.hidden;
                    told = Some((r.id, false));
                }
                if ui.button("🗑 Remove").clicked() {
                    self.remove();
                }
            });
            if self.plan.get(id).is_none() {
                return;
            }
            ui.separator();
            if !all_whole && !area {
                told = rule_dials(ui, &mut p.rules, true, &mut named).or(told);
            }
            if let Shape::Line { width, .. } = &mut p.shape
                && let Some(t) = dial(ui, "Width", "How wide the line is", *width, [0.5, 60.0], *width, "m", false, true, &mut named)
            {
                *width = t.value;
                told = Some((t.from, t.held));
            }
            let many = p.mix.len() > 1;
            let shelf = self.shelf.clone();
            let mut out = None;
            for (i, m) in p.mix.iter_mut().enumerate() {
                let Some(k) = shelf.get(&m.kind) else { continue };
                ui.push_id(("mix", i), |ui| {
                    ui.separator();
                    ui.horizontal(|ui| {
                        if many {
                            ui.label(RichText::new(&k.card().name).size(15.0).color(PINK));
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if many && ui.button("✕").on_hover_text("Out of the mix").clicked() {
                                out = Some(i);
                            }
                            if ui.button("Swap").on_hover_text("Something else in the same places").clicked() {
                                self.choosing = Some(Choosing::Swap(id, i));
                            }
                        });
                    });
                    if many && let Some(t) = dial(ui, "Share", "How much of it is in the mix", m.share, [0.0, 4.0], 1.0, "", false, false, &mut named) {
                        m.share = t.value;
                        told = Some((t.from, t.held));
                    }
                    told = kind_dials(ui, k.settings(), &mut m.settings, &mut named).or(told);
                });
            }
            if let Some(i) = out {
                p.mix.remove(i);
                told = Some((egui::Id::new("out of the mix"), false));
            }
            if area {
                let mut turn = |ui: &mut egui::Ui, name: &str, hint: &str, v: &mut f32, range| {
                    if let Some(t) = dial(ui, name, hint, *v, range, if name == "Soft edge" { 1.0 } else { 0.0 }, "m", false, false, &mut named) {
                        *v = t.value;
                        told = Some((t.from, t.held));
                    }
                };
                turn(ui, "Spread out", "Push the edge out or pull it in", &mut p.rules.wider, [-20.0, 40.0]);
                turn(ui, "Soft edge", "Fades out towards the edge", &mut p.rules.soft_edge, [0.0, 20.0]);
            }
            if !all_whole && !area {
                ui.separator();
                if ui.button("+ Mix something in").clicked() {
                    self.choosing = Some(Choosing::Add(id));
                }
                egui::CollapsingHeader::new("More rules").show(ui, |ui| {
                    told = rule_dials(ui, &mut p.rules, false, &mut named).or(told);
                    let r = ui.checkbox(&mut p.rules.anywhere, "Grows anywhere").on_hover_text("On rock, under water, up a cliff");
                    if r.changed() {
                        told = Some((r.id, false));
                    }
                    let mut same = p.rules.facing.is_some();
                    let r = ui.checkbox(&mut same, "All face the same way").on_hover_text("Like trees that one wind has bent");
                    if r.changed() {
                        p.rules.facing = same.then_some(90.0);
                        told = Some((r.id, false));
                    }
                    if let Some(f) = &mut p.rules.facing
                        && let Some(t) = dial(ui, "Way they face", "Turn all of them together", *f, [0.0, 360.0], 90.0, "°", false, false, &mut named)
                    {
                        *f = t.value;
                        told = Some((t.from, t.held));
                    }
                    ui.add_space(4.0);
                    if follows(ui, "How many follows the land", &mut p.rules.thick_follows) {
                        told = Some((egui::Id::new("thick follows"), false));
                    }
                    if follows(ui, "How big follows the land", &mut p.rules.size_follows) {
                        told = Some((egui::Id::new("size follows"), false));
                    }
                    ui.add_space(4.0);
                    let r = egui::CollapsingHeader::new("Write your own").show(ui, |ui| {
                        if let Some(id) = self.formulas(ui, &mut p, &mut named) {
                            typed = Some(id);
                        }
                    });
                    named.push(("write your own".into(), r.header_response.rect.left_center() + egui::vec2(30.0, 0.0)));
                });
            }
        }
        ui.add_space(12.0);
        if self.seen.is_some() {
            self.named.append(&mut named);
        }
        if let Some(from) = typed {
            self.touch(from, false, id);
            self.typing = Some(from);
        } else if told.is_some() {
            self.typing = None;
        }
        if old_name != p.name {
            let (old, new) = (format!("\"{old_name}\""), format!("\"{}\"", p.name.replace('"', "'")));
            for o in self.plan.patches.iter_mut().map(|p| &mut p.rules.own).chain([&mut p.rules.own]) {
                for t in [&mut o.thick, &mut o.size, &mut o.facing] {
                    *t = t.replace(&old, &new);
                }
            }
        }
        if let Some((from, held)) = told.or(typed.map(|t| (t, false))) {
            self.touch(from, held, id);
            if let Some(q) = self.plan.get_mut(id) {
                *q = p;
            }
            self.regrow();
        }
    }

    /// Rules written as formulas. Returns the field in which one has just become a new rule.
    fn formulas(&mut self, ui: &mut egui::Ui, p: &mut foreplay_bouquet::Patch, named: &mut Vec<(String, egui::Pos2)>) -> Option<egui::Id> {
        let mut told = None;
        for i in 0..3 {
            let (title, hint) = [("How many", "slope < 20 and noise(30) > 0.4"), ("How big", "1 - 0.7 * smooth(20, 60, height)"), ("Which way they face", "to_road")][i];
            let rule = [&p.rules.own.thick, &p.rules.own.size, &p.rules.own.facing][i].clone();
            let mut text = self.writing.as_ref().filter(|w| (w.0, w.1) == (p.id, i)).map_or_else(|| rule.clone(), |w| w.2.clone());
            ui.label(small(title));
            let r = ui.add(egui::TextEdit::multiline(&mut text).code_editor().hint_text(hint).desired_rows(1).desired_width(f32::INFINITY));
            named.push((format!("rule {title}"), r.rect.center()));
            let understood = Formula::read(&text).and_then(|f| {
                let there = |n: &&str| !self.plan.patches.iter().any(|o| o.name.eq_ignore_ascii_case(n));
                match f.as_ref().and_then(|f| f.patches().into_iter().find(there)) {
                    Some(n) => Err(format!("Nothing on this map is called \"{n}\"")),
                    None => Ok(()),
                }
            });
            if r.changed() {
                self.writing = Some((p.id, i, text.clone()));
                // half a formula would make everything jump, so the old one holds until it is whole
                if understood.is_ok() && text != rule {
                    *[&mut p.rules.own.thick, &mut p.rules.own.size, &mut p.rules.own.facing][i] = text.clone();
                    told = Some(r.id);
                }
            }
            if let Err(e) = understood {
                ui.label(RichText::new(e).size(12.0).color(PINK));
            }
        }
        egui::CollapsingHeader::new(small("Words you can use")).show(ui, |ui| {
            for (word, what) in foreplay_bouquet::formula::WORDS {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(*word).monospace().size(11.5).color(PALE));
                    ui.label(small(*what));
                });
            }
        });
        told
    }

    /// The dials of one thing.
    fn one_panel(&mut self, ui: &mut egui::Ui, p: &mut foreplay_bouquet::Patch, key: u64, named: &mut Vec<(String, egui::Pos2)>) -> Option<(egui::Id, bool)> {
        let mut told = None;
        let stand = self.world.get(p.id).and_then(|w| w.stands().iter().find(|s| s.place.key == key)).copied();
        let Some(stand) = stand else {
            ui.label(small("It is not there any more."));
            return None;
        };
        let old = p.edits.get(&key).cloned().unwrap_or_default();
        let mut e = old.clone();
        ui.horizontal(|ui| {
            let r = ui.button("🎲 Another one").on_hover_text("A different one of the same kind");
            if r.clicked() {
                let seed = e.seed.unwrap_or(key ^ p.seed);
                e.seed = Some(seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E) >> 8);
                told = Some((r.id, false));
            }
            if ui.button("🗑 Remove").clicked() {
                self.remove();
            }
        });
        if self.one.is_none() {
            return None;
        }
        if old != Default::default() && ui.button("↺ Put it back").on_hover_text("As it was before you touched it").clicked() {
            p.edits.remove(&key);
            return Some((egui::Id::new("put it back"), false));
        }
        ui.separator();
        let mut turn = |v: Option<Told<f32>>, to: &mut Option<f32>| {
            if let Some(t) = v {
                *to = Some(t.value);
                told = Some((t.from, t.held));
            }
        };
        turn(dial(ui, "How big", "Only this one", e.scale.unwrap_or(1.0), [0.1, 8.0], 1.0, "×", false, true, named), &mut e.scale);
        let f = stand.place.turn * bevy_math::Vec3::Z;
        let now = e.yaw.unwrap_or_else(|| f.x.atan2(f.z).to_degrees().rem_euclid(360.0));
        turn(dial(ui, "Turn", "Which way it looks", now, [0.0, 360.0], now, "°", false, false, named), &mut e.yaw);
        turn(dial(ui, "Up and down", "Lift it off the ground or sink it in", e.lift.unwrap_or(0.0), [-3.0, 20.0], 0.0, "m", false, false, named), &mut e.lift);
        ui.separator();
        let mut pick = e.pick.clone().or_else(|| p.mix.get(stand.place.pick).cloned())?;
        if let Some(k) = self.shelf.clone().get(&pick.kind)
            && let Some(t) = kind_dials(ui, k.settings(), &mut pick.settings, named)
        {
            e.pick = Some(pick);
            told = Some(t);
        }
        if told.is_some() {
            p.edits.insert(key, e);
        }
        told
    }

    pub(super) fn bar(&mut self, ui: &mut egui::Ui) {
        let mut named = Vec::new();
        ui.horizontal_centered(|ui| {
            for (m, icon, name, tip) in [
                (Mode::Hand, "✋", "Hand", "Choose things, move them, look around"),
                (Mode::Paint, "✏", "Paint", "Fill the ground"),
                (Mode::Line, "〰", "Line", "Along a line: a road, a row of trees"),
                (Mode::Spot, "📍", "One", "One at a time"),
                (Mode::Rubber, "✖", "Rub out", "Take away"),
            ] {
                let on = self.mode == m;
                let b = egui::Button::new(RichText::new(format!("{icon} {name}")).size(15.0)).fill(if on { PINK.gamma_multiply(0.6) } else { PLUM }).min_size(egui::vec2(0.0, 38.0));
                let r = ui.add(b).on_hover_text(tip);
                named.push((format!("mode {name}"), r.rect.center()));
                if r.clicked() {
                    self.mode = m;
                    self.still = 0;
                }
            }
            if matches!(self.mode, Mode::Paint | Mode::Rubber) {
                ui.label(small("BRUSH"));
                ui.spacing_mut().slider_width = 110.0;
                ui.add(egui::Slider::new(&mut self.brush, 0.5..=(self.map.size_m() * 0.15).max(60.0)).logarithmic(true).show_value(false)).on_hover_text("How wide the brush is");
            }
            if self.mode == Mode::Paint && self.picked.is_some() && ui.button("Everywhere").on_hover_text("All over the map").clicked() {
                self.everywhere();
            }
            ui.separator();
            if ui.add_enabled(!self.undo.is_empty(), egui::Button::new("Undo")).clicked() {
                self.step(true);
            }
            if ui.add_enabled(!self.redo.is_empty(), egui::Button::new("Redo")).clicked() {
                self.step(false);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(egui::Button::new(RichText::new("Save").color(INK).strong()).fill(PALE)).clicked() {
                    self.save();
                }
                ui.spacing_mut().slider_width = 90.0;
                ui.add(egui::Slider::new(&mut self.hour, 5.0..=21.0).show_value(false)).on_hover_text("Morning to evening");
                ui.label(small("SUN"));
                ui.checkbox(&mut self.alive, RichText::new("Wind").size(12.0).color(DIM));
                if !self.world.areas.all.is_empty() && ui.checkbox(&mut self.show_areas, RichText::new("Areas").size(12.0).color(DIM)).on_hover_text("Show the ground that means something").changed() {
                    self.tinted = None;
                    self.still = 0;
                }
            });
        });
        if self.seen.is_some() {
            self.named.append(&mut named);
        }
    }

    pub(super) fn map_menu(&mut self, ui: &mut egui::Ui) {
        ui.label(small("START A NEW MAP"));
        for e in Extent::ALL {
            ui.radio_value(&mut self.extent, e, e.name());
        }
        ui.add_space(4.0);
        for s in Start::ALL {
            if ui.button(s.name()).clicked() {
                let seed = self.place.1 + u64::from(s == self.place.0);
                self.go_to((s, seed, self.extent), Plan::default());
                ui.close();
            }
        }
        if self.viewer().is_some() {
            ui.separator();
            ui.label(small("HOW FAR THINGS GROW")).on_hover_text("Further looks better and is slower");
            let r = ui.add(egui::Slider::new(&mut self.far, 0.25..=4.0).logarithmic(true).suffix("×"));
            if r.changed() {
                self.still = 0;
            }
        }
        ui.separator();
        ui.label(small("OPEN"));
        let dir = self.file.parent().filter(|d| !d.as_os_str().is_empty()).map_or_else(|| ".".into(), std::path::Path::to_path_buf);
        let mut all: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.to_string_lossy().ends_with(".florist.json")).collect();
        all.sort();
        if all.is_empty() {
            ui.label(small("Nothing is saved yet"));
        }
        for p in all {
            let name = p.file_name().map_or_else(String::new, |n| n.to_string_lossy().trim_end_matches(".florist.json").to_string());
            if ui.button(name).clicked() {
                if let Err(e) = self.open(&p) {
                    self.message = e;
                }
                ui.close();
            }
        }
    }
}

/// The dials a person should meet first, and the rest behind a fold.
fn kind_dials(ui: &mut egui::Ui, all: &[Setting], now: &mut Settings, named: &mut Vec<(String, egui::Pos2)>) -> Option<(egui::Id, bool)> {
    let mut told = None;
    let mut turn = |ui: &mut egui::Ui, s: &Setting, named: &mut Vec<(String, egui::Pos2)>| {
        if let Some(t) = setting(ui, s, now, named) {
            now.set(s, &t.value);
            told = Some((t.from, t.held));
        }
    };
    for s in all.iter().filter(|s| s.front) {
        turn(ui, s, named);
    }
    if all.iter().any(|s| !s.front) {
        egui::CollapsingHeader::new("More").show(ui, |ui| {
            for s in all.iter().filter(|s| !s.front) {
                turn(ui, s, named);
            }
        });
    }
    told
}
