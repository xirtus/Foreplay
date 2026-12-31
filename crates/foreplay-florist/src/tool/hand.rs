// SPDX-License-Identifier: MPL-2.0
//! The pointer on the map: painting, drawing lines, putting things down, moving them.

use super::{Mode, PALE, PINK, Scope, Tool};
use crate::look::Ring;
use bevy_math::{Vec2, Vec3};
use egui::{Color32, Sense};
use foreplay_bouquet::{Family, Ground, Patch, PatchId, Pick, Shape, SlotKey, Spot, Stroke, Why};

/// What a held button is doing.
#[derive(Clone, Debug)]
pub(super) enum Pull {
    /// Painting into a patch, or drawing its line.
    Draw(PatchId),
    Rub,
    /// Moving one thing, or the whole patch. Where the pointer was on the ground.
    Move(PatchId, Option<SlotKey>, Vec2, bool),
    /// Moving one point of a line.
    Bend(PatchId, usize),
    Turn,
}

const fn flat(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

/// Some places on the drawn ground.
pub(super) fn samples(s: &Shape) -> Vec<Vec2> {
    let few = |p: &[Vec2]| p.iter().step_by(p.len() / 12 + 1).copied().collect::<Vec<_>>();
    match s {
        Shape::Painted(s) => s.iter().filter(|s| !s.erase).flat_map(|s| few(&s.points)).collect(),
        Shape::Outline { points, .. } => vec![points.iter().sum::<Vec2>() / points.len().max(1) as f32],
        Shape::Line { points, .. } => few(points),
        Shape::Spots(s) => s.iter().map(|s| s.at).collect(),
    }
}

/// Adds a point to a pull of the brush when it has gone far enough.
fn along(points: &mut Vec<Vec2>, p: Vec2, step: f32) -> bool {
    if points.last().is_some_and(|q| q.distance(p) < step) {
        return false;
    }
    points.push(p);
    true
}

/// Rubs a disc out of a shape. True when something of it was there.
fn rub(p: &mut Patch, at: Vec2, radius: f32, first: bool) -> bool {
    match &mut p.shape {
        Shape::Painted(strokes) | Shape::Outline { strokes, .. } => {
            let last = strokes.last_mut().filter(|s| s.erase && !first && (s.radius - radius).abs() < 1.0e-3);
            match last {
                Some(s) => along(&mut s.points, at, radius * 0.2),
                None => {
                    if p.shape.edge(at) > radius {
                        return false;
                    }
                    let (Shape::Painted(s) | Shape::Outline { strokes: s, .. }) = &mut p.shape else { return false };
                    s.push(Stroke { points: vec![at], radius, amount: 1.0, erase: true });
                    true
                }
            }
        }
        Shape::Line { points, .. } => {
            let n = points.len();
            // only its ends come off, a gap would make it two lines
            while points.last().is_some_and(|q| q.distance(at) < radius) {
                points.pop();
            }
            while points.first().is_some_and(|q| q.distance(at) < radius) {
                points.remove(0);
            }
            n != points.len()
        }
        Shape::Spots(s) => {
            let n = s.len();
            s.retain(|s| s.at.distance(at) > radius);
            n != s.len()
        }
    }
}

fn empty(s: &Shape) -> bool {
    match s {
        Shape::Painted(s) => !s.iter().any(|s| !s.erase),
        Shape::Outline { points, .. } => points.len() < 3,
        Shape::Line { points, .. } => points.len() < 2,
        Shape::Spots(s) => s.is_empty(),
    }
}

impl Tool {
    /// Draws what is picked, or goes on with a patch of the same that is chosen already.
    fn begin(&mut self, at: Vec2) {
        let Some(kind) = self.picked.clone().and_then(|k| self.shelf.get(&k).cloned()) else {
            self.message = "First pick something on the left.".into();
            return;
        };
        self.remember();
        let id = &kind.card().id;
        let same = self.chosen_patch().filter(|p| p.mix.iter().any(|m| m.kind == *id) && !p.locked).map(|p| p.id);
        let stroke = Stroke { points: vec![at], radius: self.brush, amount: 1.0, erase: false };
        let mode = self.mode;
        if let Some(p) = same.and_then(|id| self.plan.get_mut(id)) {
            let more = match (&mut p.shape, mode) {
                (Shape::Painted(s) | Shape::Outline { strokes: s, .. }, Mode::Paint) => {
                    s.push(stroke.clone());
                    true
                }
                (Shape::Spots(s), Mode::Spot) => {
                    s.push(Spot { at, yaw: None, scale: 1.0 });
                    true
                }
                _ => false,
            };
            if more {
                self.pull = Some(Pull::Draw(p.id));
                self.one = None;
                self.scope = Scope::All;
                return self.regrow();
            }
        }
        let mut pick = Pick::new(id.clone());
        let habits = kind.habits(&pick.settings);
        pick.cell = Some(habits.spacing);
        pick.edition = Some(kind.edition());
        let shape = match mode {
            Mode::Line => Shape::Line { points: vec![at], width: self.line_width(&habits) },
            Mode::Spot => Shape::Spots(vec![Spot { at, yaw: None, scale: 1.0 }]),
            _ => Shape::Painted(vec![stroke]),
        };
        let name = kind.card().name.clone();
        let new = self.plan.add(name, shape, vec![pick]);
        self.choose(Some(new), None);
        self.pull = Some(Pull::Draw(new));
        self.regrow();
    }

    /// A patch of what is picked all over the map.
    pub(super) fn everywhere(&mut self) {
        let Some(kind) = self.picked.clone().and_then(|k| self.shelf.get(&k).cloned()) else { return };
        self.remember();
        let mut pick = Pick::new(kind.card().id.clone());
        pick.cell = Some(kind.habits(&pick.settings).spacing);
        pick.edition = Some(kind.edition());
        let [lo, hi] = self.map.bounds();
        // a little beyond the rim, so that it is not thinner there
        let (lo, hi) = (Vec2::from(lo) - 10.0, Vec2::from(hi) + 10.0);
        let shape = Shape::Outline { points: vec![lo, Vec2::new(hi.x, lo.y), hi, Vec2::new(lo.x, hi.y)], strokes: Vec::new() };
        let new = self.plan.add(kind.card().name.clone(), shape, vec![pick]);
        self.choose(Some(new), None);
        self.mode = Mode::Hand;
        self.regrow();
    }

    fn line_width(&self, h: &foreplay_bouquet::Habits) -> f32 {
        match h.on_line {
            foreplay_bouquet::OnLine::Along if h.rank > 0 && h.on.is_empty() => 6.0,
            foreplay_bouquet::OnLine::Along => 5.0,
            _ => self.brush * 2.0,
        }
    }

    fn go_on(&mut self, at: Vec2, first: bool) {
        let changed = match self.pull.clone() {
            Some(Pull::Draw(id)) => {
                let brush = self.brush;
                self.plan.get_mut(id).is_some_and(|p| match &mut p.shape {
                    Shape::Painted(s) | Shape::Outline { strokes: s, .. } => {
                        s.last_mut().is_some_and(|s| along(&mut s.points, at, (brush * 0.25).max(0.15)))
                    }
                    Shape::Line { points, .. } => along(points, at, 4.0),
                    // until it is let go, a new thing follows the pointer
                    Shape::Spots(s) => s.last_mut().is_some_and(|s| std::mem::replace(&mut s.at, at).distance(at) > 0.02),
                })
            }
            Some(Pull::Rub) => {
                let (r, only) = (self.brush, self.chosen);
                let mut any = false;
                for p in self.plan.patches.iter_mut().filter(|p| !p.locked && !p.hidden && only.is_none_or(|o| o == p.id)) {
                    any |= rub(p, at, r, first);
                }
                any
            }
            Some(Pull::Move(id, one, from, moved)) => {
                let by = at - from;
                // a click is not a move
                if !moved && by.length() < self.look.away * 0.006 {
                    return;
                }
                if !moved {
                    self.remember();
                }
                self.pull = Some(Pull::Move(id, one, at, true));
                let foot = one.and_then(|k| self.world.get(id)?.stands().iter().find(|s| s.place.key == k).map(|s| flat(s.place.at)));
                let Some(p) = self.plan.get_mut(id) else { return };
                match (one, foot) {
                    (Some(k), Some(foot)) => {
                        let e = p.edits.entry(k).or_default();
                        e.at = Some(e.at.unwrap_or(foot) + by);
                    }
                    (Some(_), None) => return,
                    (None, _) => {
                        p.shape.shift(by);
                        p.edits.values_mut().filter_map(|e| e.at.as_mut()).for_each(|a| *a += by);
                    }
                }
                true
            }
            Some(Pull::Bend(id, i)) => self.plan.get_mut(id).is_some_and(|p| {
                let (Shape::Line { points, .. } | Shape::Outline { points, .. }) = &mut p.shape else { return false };
                points.get_mut(i).is_some_and(|q| std::mem::replace(q, at).distance(at) > 0.02)
            }),
            Some(Pull::Turn) | None => false,
        };
        if changed {
            self.regrow();
        }
    }

    fn let_go(&mut self) {
        let Some(was) = self.pull.take() else { return };
        let before = self.plan.patches.len();
        self.plan.patches.retain(|p| !empty(&p.shape));
        if self.chosen.is_some_and(|c| self.plan.get(c).is_none()) {
            self.choose(None, None);
        }
        if before != self.plan.patches.len() {
            self.regrow();
        }
        if matches!(was, Pull::Draw(_)) {
            self.bare = None;
        }
    }

    /// The map and everything the pointer does on it.
    pub(super) fn scene(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        let r = ui.allocate_rect(rect, Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let size = ((rect.width() * ppp).round() as u32, (rect.height() * ppp).round() as u32);
        if size != self.size {
            self.size = size;
            self.still = 0;
        }
        if let Some(p) = self.picture {
            let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
            ui.painter().image(p, rect, uv, Color32::WHITE);
        }
        self.name("the map", rect.center());
        self.steer(ui, &r);
        let aspect = rect.aspect_ratio();
        let bent = self.bend_points(ui, &r, rect, aspect);

        let pointer = ui.input(|i| i.pointer.latest_pos()).filter(|p| rect.contains(*p) || self.pull.is_some());
        let over = pointer.filter(|_| r.hovered() || r.is_pointer_button_down_on() || self.pull.is_some());
        let (ground, thing) = over.map_or((None, None), |p| {
            let q = (p - rect.min) / rect.size();
            self.aim(Vec2::new(q.x, q.y), aspect)
        });
        let left = ui.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_down()));
        let drawing = matches!(self.mode, Mode::Paint | Mode::Line | Mode::Spot | Mode::Rubber);
        self.ring = match (self.mode, ground) {
            (Mode::Rubber, Some(g)) => Ring::Erase(flat(g), self.brush),
            (Mode::Paint, Some(g)) => Ring::Paint(flat(g), self.brush),
            (Mode::Line | Mode::Spot, Some(g)) => Ring::Paint(flat(g), (self.look.away * 0.008).max(0.12)),
            _ => Ring::None,
        };
        let chosen = self.chosen.zip(self.one).filter(|_| self.scope == Scope::One);
        self.marks.chosen = chosen;
        self.marks.under_pointer = thing.filter(|t| self.mode == Mode::Hand && self.pull.is_none() && Some(*t) != chosen);

        if left.0 && r.is_pointer_button_down_on() && self.pull.is_none() && bent.is_none() {
            match (self.mode, ground, thing) {
                (Mode::Hand, Some(g), Some((id, key))) if Some(id) == self.chosen => {
                    let one = (self.scope == Scope::One).then_some(key);
                    self.pull = Some(Pull::Move(id, one, flat(g), false));
                }
                (Mode::Hand, ..) => self.pull = Some(Pull::Turn),
                (Mode::Rubber, Some(g), _) => {
                    self.remember();
                    self.pull = Some(Pull::Rub);
                    self.go_on(flat(g), true);
                }
                (_, Some(g), _) => self.begin(flat(g)),
                _ => {}
            }
        } else if let Some((id, i)) = bent {
            self.remember();
            self.pull = Some(Pull::Bend(id, i));
        }
        if left.1 {
            if let Some(g) = ground {
                self.go_on(flat(g), false);
            }
        } else {
            self.let_go();
        }
        if self.mode == Mode::Hand && r.clicked() {
            match thing {
                Some((id, key)) => self.choose(Some(id), Some(key)),
                None => {
                    // roads and hills are picked by the ground they were drawn on
                    let area = |id: PatchId, at: Vec2| self.show_areas && self.world.areas.all.iter().any(|a| a.patch == id && a.edge(at) < 0.0);
                    let hit = ground.and_then(|g| self.plan.patches.iter().rev().find(|p| !p.hidden && !p.locked && (p.shape.edge(flat(g)) < 0.0 || area(p.id, flat(g)))).map(|p| p.id));
                    self.choose(hit, None);
                }
            }
        }
        if r.hovered() {
            ui.ctx().set_cursor_icon(match (self.mode, thing.is_some()) {
                (Mode::Hand, true) => egui::CursorIcon::PointingHand,
                (Mode::Hand, false) => egui::CursorIcon::Grab,
                _ if drawing => egui::CursorIcon::Crosshair,
                _ => egui::CursorIcon::Default,
            });
        }
        self.hints(ui, rect, ground.map(flat));
    }

    /// Turning, sliding and coming closer.
    fn steer(&mut self, ui: &egui::Ui, r: &egui::Response) {
        use egui::PointerButton::{Middle, Secondary};
        let l = &mut self.look;
        let before = *l;
        let (scroll, zoom, shift) = ui.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta(), i.modifiers.shift));
        let side = Vec3::new(-l.yaw.cos(), 0.0, l.yaw.sin());
        let ahead = Vec3::new(l.yaw.sin(), 0.0, l.yaw.cos());
        let drag = r.drag_delta();
        let turning = r.dragged_by(Secondary) || matches!(self.pull, Some(Pull::Turn));
        if r.dragged_by(Middle) || turning && shift {
            let k = l.away * 0.0014;
            l.at += (ahead * drag.y - side * drag.x) * k;
        } else if turning {
            l.yaw -= drag.x * 0.006;
            l.pitch -= drag.y * 0.005;
        }
        if r.hovered() && (scroll != 0.0 || zoom != 1.0) {
            l.away = (l.away * (-scroll * 0.0022).exp() / zoom).clamp(1.5, (self.world.map.size_m() * 0.8).max(380.0));
        }
        if !ui.ctx().egui_wants_keyboard_input() {
            let (go, right, turn, dt) = ui.input(|i| {
                use egui::Key;
                let on = |a, b| f32::from(u8::from(i.key_down(a) || i.key_down(b)));
                let free = f32::from(u8::from(!i.modifiers.command));
                (
                    (on(Key::W, Key::ArrowUp) - on(Key::S, Key::ArrowDown)) * free,
                    (on(Key::D, Key::ArrowRight) - on(Key::A, Key::ArrowLeft)) * free,
                    on(Key::E, Key::E) - on(Key::Q, Key::Q),
                    i.stable_dt.min(0.1),
                )
            });
            l.at += (ahead * go + side * right) * dt * l.away * if shift { 1.6 } else { 0.7 };
            l.yaw -= turn * dt * 1.4;
        }
        if *l != before {
            l.settle(&self.world.map);
        }
    }

    /// Knobs on the points of a chosen line, to bend it. Returns the one that was just grabbed.
    fn bend_points(&mut self, ui: &egui::Ui, r: &egui::Response, rect: egui::Rect, aspect: f32) -> Option<(PatchId, usize)> {
        let p = self.chosen_patch()?;
        let (Shape::Line { points, .. } | Shape::Outline { points, .. }) = &p.shape else { return None };
        if self.mode != Mode::Hand || matches!(self.pull, Some(Pull::Draw(_))) {
            return None;
        }
        let (id, map) = (p.id, &self.world.map);
        let (press, at) = ui.input(|i| (i.pointer.primary_pressed(), i.pointer.latest_pos()));
        let mut grabbed = None;
        for (i, q) in points.iter().enumerate() {
            let Some(s) = self.look.on_screen(Vec3::new(q.x, map.height(q.x, q.y) + 0.2, q.y), aspect) else { continue };
            let s = rect.min + egui::vec2(s.x, s.y) * rect.size();
            if !rect.contains(s) {
                continue;
            }
            let near = at.is_some_and(|a| a.distance(s) < 13.0);
            let held = matches!(self.pull, Some(Pull::Bend(_, j)) if i == j);
            ui.painter().circle(s, if near || held { 9.0 } else { 6.5 }, if near || held { PINK } else { PALE }, egui::Stroke::new(2.0, Color32::from_black_alpha(170)));
            if near && press && r.is_pointer_button_down_on() {
                grabbed = Some((id, i));
            }
        }
        grabbed
    }

    /// One sentence on what to do now, and what is wrong with what was just drawn.
    fn hints(&mut self, ui: &mut egui::Ui, rect: egui::Rect, at: Option<Vec2>) {
        let name = self.picked.as_ref().and_then(|k| self.shelf.get(k)).map(|k| k.card().name.to_lowercase());
        let say = match (self.mode, name) {
            (Mode::Hand, _) if self.plan.patches.is_empty() => "Pick something on the left, then paint it on the land.".to_string(),
            (Mode::Hand, _) if self.chosen.is_some() => "Drag it to move it. Drag the land to look around.".to_string(),
            (Mode::Hand, _) => "Click anything to change it. Drag the land to look around.".to_string(),
            (Mode::Rubber, _) => "Rub out what you don't want.".to_string(),
            (_, None) => "Pick something on the left first.".to_string(),
            (Mode::Paint, Some(n)) => format!("Paint with {n}. Hold the right button to look around."),
            (Mode::Line, Some(n)) => format!("Draw a line of {n}."),
            (Mode::Spot, Some(n)) => format!("Click where you want {n}."),
        };
        let growing = self.worker.busy();
        let mut say = if self.message.is_empty() { say } else { self.message.clone() };
        if self.making.is_some() {
            say.push_str("   ·   making the new land…");
        } else if growing {
            say.push_str("   ·   growing…");
        }
        let chip = |ui: &egui::Ui, at: egui::Pos2, text: &str, size: f32| {
            let g = ui.painter().layout_no_wrap(text.to_string(), egui::FontId::proportional(size), PALE);
            let r = egui::Rect::from_min_size(at, g.size()).expand2(egui::vec2(12.0, 7.0));
            ui.painter().rect_filled(r, 10.0, Color32::from_rgba_unmultiplied(17, 15, 22, 205));
            ui.painter().galley(at, g, PALE);
            r
        };
        chip(ui, rect.left_top() + egui::vec2(24.0, 18.0), &say, 14.5);
        // what the tinted ground is called
        if self.show_areas {
            let aspect = rect.aspect_ratio();
            let mut names: Vec<(egui::Pos2, String)> = Vec::new();
            for a in &self.world.areas.all {
                let Some(p) = self.plan.get(a.patch) else { continue };
                let spots = samples(&p.shape);
                let Some(q) = spots.get(spots.len() / 2) else { continue };
                let at = Vec3::new(q.x, self.world.map.height(q.x, q.y) + 0.3, q.y);
                if at.distance(self.look.eye().at) > self.look.away * 6.0 + 60.0 {
                    continue;
                }
                let Some(s) = self.look.on_screen(at, aspect) else { continue };
                let s = rect.min + egui::vec2(s.x, s.y) * rect.size();
                if rect.shrink(40.0).contains(s) {
                    names.push((s, format!("{} {}", crate::stock::areas::sign(&a.kind).0, a.name)));
                }
            }
            for (s, name) in names {
                chip(ui, s, &name, 12.5);
            }
        }
        // why it is not growing right here
        if let (Some(at), Some(id), Mode::Paint | Mode::Spot) = (at, self.chosen, self.mode)
            && self.pull.is_none()
            && self.bare.is_none()
            && self.plan.get(id).is_some_and(|p| p.shape.edge(at) < 0.0 && !p.mix.iter().all(|m| self.shelf.get(&m.kind).is_some_and(|k| k.card().family == Family::Areas)))
            && let Some(why) = self.world.why(&self.plan, &self.shelf, id, at)
            && !matches!(why, Why::Fits | Why::Outside | Why::Taken(_))
            && let Some(p) = ui.input(|i| i.pointer.latest_pos())
        {
            chip(ui, p + egui::vec2(20.0, 20.0), why.words(), 13.0);
        }
        if let Some((id, why)) = self.bare {
            let g = egui::Rect::from_min_size(rect.left_top() + egui::vec2(12.0, 58.0), egui::vec2(430.0, 46.0));
            ui.painter().rect_filled(g, 10.0, Color32::from_rgba_unmultiplied(70, 16, 48, 235));
            let mut fix = false;
            ui.scope_builder(egui::UiBuilder::new().max_rect(g.shrink2(egui::vec2(12.0, 6.0))), |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(why.words());
                    let can = !matches!(why, Why::OffTheMap | Why::Blocked);
                    fix = can && ui.button("Grow it here anyway").clicked();
                });
            });
            if fix {
                self.remember();
                if let Some(p) = self.plan.get_mut(id) {
                    p.rules.anywhere = true;
                }
                self.bare = None;
                self.regrow();
            }
        }
    }
}
