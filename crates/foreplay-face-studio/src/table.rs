// SPDX-License-Identifier: GPL-3.0-only
//! The cutting table: the flat pieces of what somebody wears, beside the person
//! who wears them. Drag an edge and the piece is cut anew; look at the seams to
//! see which edges are sewn together; or start from another pattern.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

use bevy_math::Vec2 as Spot;
use egui::epaint::{Mesh, Vertex};
use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, Ui, Vec2, pos2, vec2};
use foreplay_drape::{Edge, Pattern};
use foreplay_people::Dressed;
use foreplay_people::flat::{Flat, Handle, Small};
use foreplay_people::tailored::{Finished, Outfit, Own, cut_dial};
use foreplay_persona::person_draft::PersonDraft;

use crate::FaceStudioPanel;
use crate::clothes::every_piece;
use crate::knobs::{Page, words};
use crate::theme::{DIM, Face, MINT, NIGHT, PALE, PINK, card, chip, heading, hint, shown};

/// Edges sewn together have one ink and one number.
const INKS: [Color32; 6] = [
    Color32::from_rgb(255, 107, 129),
    Color32::from_rgb(64, 196, 255),
    Color32::from_rgb(255, 200, 87),
    Color32::from_rgb(178, 148, 255),
    Color32::from_rgb(105, 230, 160),
    Color32::from_rgb(255, 150, 90),
];
const MAT: Color32 = Color32::from_rgb(20, 27, 33);
/// Cloth outside the seam, metres.
const ALLOWANCE: f32 = 0.010;
/// How near the mouse must come to a handle, points.
const REACH: f32 = 13.0;

/// What is on the table.
#[derive(Default)]
pub(crate) struct Table {
    cutter: Option<Cutter>,
    asked: Option<(PersonDraft, Own)>,
    body: u32,
    flat: Option<(Own, Flat)>,
    /// Patterns to start from, as they are for this person.
    presets: HashMap<&'static str, Pattern>,
    sewing: bool,
    /// The seam that is looked at.
    seam: Option<usize>,
    drag: Option<Drag>,
}

impl std::fmt::Debug for Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Table").finish_non_exhaustive()
    }
}

struct Drag {
    handle: Handle,
    /// The table does not move while a hand is on it.
    lay: Lay,
    /// Which way round the piece lies, and where.
    sign: f32,
    off: Spot,
}

struct Ask {
    /// Counts the bodies: an answer for another one is of no use.
    body: u32,
    draft: Box<PersonDraft>,
    own: Own,
    presets: Vec<&'static str>,
}

enum Answer {
    Flat(u32, Own, Box<Flat>),
    Preset(u32, &'static str, Pattern),
    Failed(String),
}

/// Draws patterns on a thread of its own.
struct Cutter {
    ask: Sender<Ask>,
    answers: Receiver<Answer>,
}

impl Cutter {
    fn start(wake: impl Fn() + Send + 'static) -> Self {
        let (ask, asked) = channel::<Ask>();
        let (tell, answers) = channel();
        std::thread::spawn(move || {
            let mut on: Option<(Box<PersonDraft>, Dressed)> = None;
            let mut next = asked.recv().ok();
            while let Some(mut a) = next.take() {
                // only the newest counts
                while let Ok(newer) = asked.try_recv() {
                    a = newer;
                }
                if on.as_ref().is_none_or(|o| o.0 != a.draft) {
                    let made = a.draft.person().map_err(|e| e.to_string());
                    match made.and_then(|p| Dressed::new(&p).map_err(|e| e.to_string())) {
                        Ok(d) => on = Some((a.draft, d)),
                        Err(e) => {
                            let _ = tell.send(Answer::Failed(e));
                            wake();
                            next = asked.recv().ok();
                            continue;
                        }
                    }
                }
                let Some((_, d)) = &on else { return };
                if let Some(f) = Flat::of(&a.own, d) {
                    if tell.send(Answer::Flat(a.body, a.own, Box::new(f))).is_err() {
                        return;
                    }
                    wake();
                }
                for name in a.presets {
                    match asked.try_recv() {
                        Ok(newer) => {
                            next = Some(newer);
                            break;
                        }
                        Err(TryRecvError::Disconnected) => return,
                        Err(TryRecvError::Empty) => {}
                    }
                    if let Some(Finished::Sewn(g)) = Own::new(name).map(|o| o.finished()) {
                        let p = d.as_worn(&g.design).pieces(d.measures());
                        let _ = tell.send(Answer::Preset(a.body, name, p));
                        wake();
                    }
                }
                if next.is_none() {
                    next = asked.recv().ok();
                }
            }
        });
        Self { ask, answers }
    }
}

/// One piece as it lies on the table: a half and its other half, or a leg.
#[derive(Clone, Debug)]
struct Laid {
    name: String,
    /// Which half it is made of, and which way round that lies.
    halves: Vec<(usize, f32)>,
    outline: Vec<Spot>,
    /// Folded cloth: the middle is no edge.
    fold: bool,
    off: Spot,
}

/// Where everything lies, metres; `y` goes up.
#[derive(Clone, Debug)]
struct Lay {
    pieces: Vec<Laid>,
    size: Spot,
}

fn bounds(line: &[Spot]) -> (Spot, Spot) {
    line.iter().fold((Spot::MAX, Spot::MIN), |a, p| (a.0.min(*p), a.1.max(*p)))
}

fn half(p: &Pattern, n: usize) -> Vec<Spot> {
    p.pieces.get(n).map_or(Vec::new(), |x| x.edges.iter().flat_map(|e| e.1.iter().copied()).collect())
}

fn tidy(mut line: Vec<Spot>) -> Vec<Spot> {
    line.dedup_by(|a, b| a.distance(*b) < 5e-4);
    while line.len() > 2 && line[0].distance(line[line.len() - 1]) < 5e-4 {
        line.pop();
    }
    line
}

/// The left half, then the right one from the bottom up.
fn joined(left: Vec<Spot>, right: &[Spot]) -> Vec<Spot> {
    let other = right.iter().rev().map(|p| Spot::new(-p.x, p.y));
    tidy(left.into_iter().chain(other).collect())
}

/// The table is as wide as its widest piece.
fn widest(wide: f32, small: &[Small]) -> f32 {
    small.iter().map(|x| { let (lo, hi) = bounds(&x.outline); hi.x - lo.x }).fold(wide, f32::max)
}

impl Lay {
    /// Lays them out in rows, so that they are as large as they can be on a table this `shape`
    /// (width over height).
    fn of(p: &Pattern, small: &[Small], shape: f32) -> Self {
        let mut all = Vec::new();
        for (n, x) in p.pieces.iter().enumerate() {
            let one = |name: &str, halves, outline, fold| Laid { name: name.to_owned(), halves, outline, fold, off: Spot::ZERO };
            if !x.edge(Edge::Rise).is_empty() {
                all.push(one(&format!("{}, cut 2", x.name), vec![(n, 1.0)], tidy(half(p, n)), false));
            } else if x.name == "sleeve front" {
                let back = p.pieces.iter().position(|x| x.name == "sleeve back").unwrap_or(n);
                all.push(one("sleeve, cut 2", vec![(n, 1.0), (back, -1.0)], joined(half(p, n), &half(p, back)), false));
            } else if x.name == "front" && half(p, n).iter().all(|q| q.x > 1e-3) {
                // it stands open: a left and a right one
                all.push(one("front, cut 2", vec![(n, 1.0)], tidy(half(p, n)), false));
            } else if x.name != "sleeve back" {
                let h = half(p, n);
                all.push(one(x.name, vec![(n, 1.0), (n, -1.0)], joined(h.clone(), &h), true));
            }
        }
        let gap = 0.07;
        let sizes: Vec<Spot> = all.iter().map(|x| { let (lo, hi) = bounds(&x.outline); hi - lo }).collect();
        let rows = |across: usize| {
            let row = |r: &[Spot]| Spot::new(r.iter().map(|s| s.x + gap).sum::<f32>() - gap, r.iter().map(|s| s.y).fold(0.0, f32::max));
            let all: Vec<Spot> = sizes.chunks(across).map(row).collect();
            let size = Spot::new(all.iter().map(|r| r.x).fold(0.0, f32::max), all.iter().map(|r| r.y + gap).sum::<f32>() - gap);
            // what is sewn on comes underneath, row by row
            let wide = widest(size.x, small);
            let (mut at, mut low, mut deep) = (0.0f32, size.y + gap, 0.0f32);
            let spots: Vec<Spot> = small.iter().map(|x| {
                let (lo, hi) = bounds(&x.outline);
                if at > 0.0 && at + hi.x - lo.x > wide {
                    (at, low, deep) = (0.0, low + deep + 0.045, 0.0);
                }
                let spot = Spot::new(at, low);
                at += hi.x - lo.x + 0.05;
                deep = deep.max(hi.y - lo.y);
                spot
            }).collect();
            let size = if small.is_empty() { size } else { Spot::new(wide, low + deep) };
            (all, size, spots)
        };
        let big = |s: Spot| (shape / s.x.max(0.01)).min(1.0 / s.y.max(0.01));
        let across = (1..=all.len().max(1)).max_by(|a, b| big(rows(*a).1).total_cmp(&big(rows(*b).1))).unwrap_or(1);
        let (lines, size, spots) = rows(across);
        let mut top = size.y;
        for (row, line) in all.chunks_mut(across).zip(&lines) {
            let mut x = (size.x - line.x) / 2.0;
            for l in row {
                let (lo, hi) = bounds(&l.outline);
                l.off = Spot::new(x - lo.x, top - hi.y);
                x += hi.x - lo.x + gap;
            }
            top -= line.y + gap;
        }
        for (s, spot) in small.iter().zip(spots) {
            let (lo, hi) = bounds(&s.outline);
            let name = if s.count > 1 { format!("{}, cut {}", s.name, s.count) } else { s.name.to_owned() };
            all.push(Laid { name, halves: vec![], outline: s.outline.clone(), fold: false, off: Spot::new(spot.x - lo.x, size.y - spot.y - hi.y) });
        }
        Self { pieces: all, size }
    }
}

/// Cuts a shape into triangles, ear by ear.
fn ears(line: &[Spot]) -> Vec<[u32; 3]> {
    let area: f32 = (0..line.len()).map(|i| line[i].perp_dot(line[(i + 1) % line.len()])).sum();
    let mut left: Vec<usize> = (0..line.len()).collect();
    if area < 0.0 {
        left.reverse();
    }
    let turn = |a: usize, b: usize, c: usize| (line[b] - line[a]).perp_dot(line[c] - line[b]);
    let mut out = Vec::new();
    while left.len() > 3 {
        let n = left.len();
        let ear = (0..n).find(|&i| {
            let (a, b, c) = (left[(i + n - 1) % n], left[i], left[(i + 1) % n]);
            turn(a, b, c) > 0.0
                && left.iter().all(|&p| {
                    p == a || p == b || p == c || {
                        let q = line[p];
                        let side = |u: usize, v: usize| (line[v] - line[u]).perp_dot(q - line[u]);
                        !(side(a, b) >= 0.0 && side(b, c) >= 0.0 && side(c, a) >= 0.0)
                    }
                })
        });
        // a flat corner takes nothing with it
        let i = ear.or_else(|| (0..n).min_by(|&i, &j| {
            let flat = |i: usize| turn(left[(i + n - 1) % n], left[i], left[(i + 1) % n]).abs();
            flat(i).total_cmp(&flat(j))
        })).unwrap_or(0);
        out.push([left[(i + n - 1) % n] as u32, left[i] as u32, left[(i + 1) % n] as u32]);
        left.remove(i);
    }
    if let [a, b, c] = left[..] {
        out.push([a as u32, b as u32, c as u32]);
    }
    out
}

/// The outline moved out by `by`.
fn wider(line: &[Spot], by: f32) -> Vec<Spot> {
    let n = line.len();
    let area: f32 = (0..n).map(|i| line[i].perp_dot(line[(i + 1) % n])).sum();
    (0..n).map(|i| {
        let way = |a: Spot, b: Spot| (b - a).normalize_or_zero().perp() * -area.signum();
        let (u, v) = (way(line[(i + n - 1) % n], line[i]), way(line[i], line[(i + 1) % n]));
        let mid = (u + v).normalize_or_zero();
        line[i] + mid * by / mid.dot(u).max(0.5)
    }).collect()
}

fn fill(p: &egui::Painter, at: &[Pos2], tris: &[[u32; 3]], colour: Color32) {
    let mut mesh = Mesh::default();
    mesh.vertices = at.iter().map(|q| Vertex { pos: *q, uv: egui::epaint::WHITE_UV, color: colour }).collect();
    mesh.indices = tris.iter().flatten().copied().collect();
    p.add(Shape::mesh(mesh));
}

/// What the eye takes for the middle of a line.
fn middle(line: &[Spot]) -> Spot {
    let long: f32 = line.windows(2).map(|w| w[0].distance(w[1])).sum();
    let mut left = long / 2.0;
    for w in line.windows(2) {
        let l = w[0].distance(w[1]);
        if left <= l {
            return w[0].lerp(w[1], left / l.max(1e-9));
        }
        left -= l;
    }
    line.last().copied().unwrap_or_default()
}

fn edge_name(e: Edge) -> &'static str {
    match e {
        Edge::Neck => "neck",
        Edge::Shoulder => "shoulder",
        Edge::Armhole => "armhole",
        Edge::Side => "side",
        Edge::Hem => "hem",
        Edge::Cuff => "sleeve end",
        Edge::Waist => "waist",
        Edge::Rise => "middle",
        Edge::Inseam => "inside leg",
    }
}

fn sewn(own: &Own) -> bool {
    matches!(own.finished(), Finished::Sewn(_))
}

/// A pattern drawn small.
fn small(p: &egui::Painter, at: Rect, pattern: &Pattern, colour: Color32) {
    let lay = Lay::of(pattern, &[], at.width() / at.height());
    let k = (at.width() / lay.size.x).min(at.height() / lay.size.y);
    let from = at.center() - vec2(lay.size.x, -lay.size.y) * k * 0.5;
    for l in &lay.pieces {
        let line: Vec<Pos2> = l.outline.iter().map(|q| from + vec2(q.x + l.off.x, -q.y - l.off.y) * k).collect();
        fill(p, &line, &ears(&l.outline), colour);
        p.add(Shape::closed_line(line, Stroke::new(1.0, PALE)));
    }
}

impl FaceStudioPanel {
    /// The sewn piece on the table: the one that is open, or the first there is.
    fn on_table(&self) -> Option<Own> {
        let all = self.draft.wear.pieces();
        let open = all.iter().find(|p| Some(p.name()) == self.dressing.piece && sewn(p));
        open.or_else(|| all.iter().rev().find(|p| sewn(p))).cloned()
    }

    /// The pattern on the table is the newest one, and all patterns to start from are drawn.
    #[must_use]
    pub(crate) fn table_ready(&self) -> bool {
        self.page != Page::Pattern
            || self.on_table().is_none_or(|o| {
                self.table.flat.as_ref().is_some_and(|f| f.0 == o)
                    && every_piece().filter(|p| p.slot() == o.slot() && sewn(p)).all(|p| self.table.presets.contains_key(p.name()))
            })
    }

    fn cut_anew(&mut self, ui: &Ui, own: &Own) {
        let ctx = ui.ctx();
        let bare = PersonDraft { wear: Outfit::default(), ..self.draft.clone() };
        let t = &mut self.table;
        let cutter = t.cutter.get_or_insert_with(|| {
            let wake = ctx.clone();
            Cutter::start(move || wake.request_repaint())
        });
        let slot = |a: &Own| a.slot();
        let same_body = t.asked.as_ref().is_some_and(|a| a.0 == bare);
        if !same_body {
            t.body += 1;
            (t.flat, t.seam) = (None, None);
            t.presets.clear();
        }
        while let Ok(a) = cutter.answers.try_recv() {
            match a {
                // an older cut of the same garment shows while a hand drags; another garment or body does not
                Answer::Flat(body, o, f) if body == t.body && o.name() == own.name() => t.flat = Some((o, *f)),
                Answer::Preset(body, name, p) if body == t.body => {
                    t.presets.insert(name, p);
                }
                Answer::Failed(e) => self.message = e,
                _ => {}
            }
        }
        if same_body && t.asked.as_ref().is_some_and(|a| a.1 == *own) {
            return;
        }
        if t.flat.as_ref().is_some_and(|f| f.0.name() != own.name()) {
            (t.flat, t.seam) = (None, None);
        }
        let presets = every_piece().filter(|p| slot(p) == slot(own) && sewn(p) && !t.presets.contains_key(p.name())).map(|p| p.name()).collect();
        let _ = cutter.ask.send(Ask { body: t.body, draft: Box::new(bare.clone()), own: own.clone(), presets });
        t.asked = Some((bare, own.clone()));
    }

    /// The table itself, in the middle of the window.
    pub(crate) fn table(&mut self, ui: &mut Ui, area: Rect) {
        let p = ui.painter_at(area);
        p.rect_filled(area, 14.0, MAT);
        let Some(own) = self.on_table() else {
            p.text(area.center(), Align2::CENTER_CENTER, "Put on something sewn to see its pattern", FontId::proportional(16.0), DIM);
            return;
        };
        self.cut_anew(ui, &own);
        let mut bar = ui.new_child(egui::UiBuilder::new().max_rect(Rect::from_min_size(area.min + vec2(14.0, 12.0), vec2(area.width() - 28.0, 26.0))).id_salt("table bar").layout(egui::Layout::left_to_right(egui::Align::Center)));
        for (title, sewing) in [("Cut", false), ("Sew", true)] {
            let r = chip(&mut bar, self.table.sewing == sewing, title);
            self.name(format!("table {title}"), r.rect);
            if r.clicked() {
                (self.table.sewing, self.table.seam) = (sewing, None);
            }
        }
        let room = area.shrink2(vec2(34.0, 46.0));
        let Some((_, flat)) = self.table.flat.clone() else {
            p.text(area.center(), Align2::CENTER_CENTER, "Laying out the pieces", FontId::proportional(18.0), DIM);
            return;
        };
        let lay = self.table.drag.as_ref().map_or_else(|| Lay::of(&flat.pattern, &flat.small, room.width() / room.height()), |d| {
            // as it lay when the hand came, with the new outlines
            let mut now = Lay::of(&flat.pattern, &flat.small, room.width() / room.height());
            for (n, old) in now.pieces.iter_mut().zip(&d.lay.pieces) {
                n.off = old.off;
            }
            Lay { size: d.lay.size, ..now }
        });
        let k = (room.width() / lay.size.x).min(room.height() / lay.size.y);
        let from = room.center() - vec2(lay.size.x, -lay.size.y) * k * 0.5;
        let at = |q: Spot, off: Spot| from + vec2(q.x + off.x, -q.y - off.y) * k;

        // A line every five centimetres, a stronger one every ten times five.
        let step = 0.05 * k;
        for vertical in [true, false] {
            let (lo, hi, zero) = if vertical { (area.left(), area.right(), from.x) } else { (area.top(), area.bottom(), from.y) };
            for i in ((lo - zero) / step).ceil() as i32..=((hi - zero) / step).floor() as i32 {
                let v = zero + i as f32 * step;
                let line = Stroke::new(1.0, Color32::from_rgba_unmultiplied(120, 190, 190, if i % 10 == 0 { 46 } else { 16 }));
                if vertical { p.vline(v, area.y_range(), line) } else { p.hline(area.x_range(), v, line) };
            }
        }

        let dye = own.colours()[0];
        let cloth = shown(dye.map(|v| v + 0.02), 1.1);
        let light = dye.iter().sum::<f32>() > 0.6;
        let ink = if light { NIGHT } else { PALE };
        for l in &lay.pieces {
            let place = |line: &[Spot]| line.iter().map(|q| at(*q, l.off)).collect::<Vec<_>>();
            let out = wider(&l.outline, ALLOWANCE);
            let edge = place(&out);
            fill(&p, &edge.iter().map(|q| *q + vec2(3.0, 5.0)).collect::<Vec<_>>(), &ears(&out), Color32::from_black_alpha(90));
            fill(&p, &edge, &ears(&out), cloth);
            p.add(Shape::closed_line(edge, Stroke::new(1.2, ink.gamma_multiply(0.65))));
            let (lo, hi) = bounds(&l.outline);
            let (x, y) = ((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5);
            if l.fold {
                let of = &flat.pattern.pieces[l.halves[0].0].edges;
                if let (Some(a), Some(b)) = (of.first().and_then(|e| e.1.first()), of.last().and_then(|e| e.1.last())) {
                    p.extend(Shape::dashed_line(&[at(*a, l.off), at(*b, l.off)], Stroke::new(1.0, ink.gamma_multiply(0.35)), 7.0, 6.0));
                }
            }
            for d in l.halves.iter().flat_map(|(n, sign)| flat.pattern.pieces[*n].darts.iter().map(move |d| d.map(|q| Spot::new(q.x * sign, q.y)))) {
                p.add(Shape::closed_line(place(&d), Stroke::new(1.2, ink.gamma_multiply(0.8))));
            }
            if l.halves.is_empty() {
                // a narrow piece has its name underneath
                p.add(Shape::closed_line(place(&l.outline), Stroke::new(1.2, Color32::from_white_alpha(120))));
                let under = at(Spot::new(lo.x, lo.y - ALLOWANCE), l.off) + vec2(0.0, 3.0);
                p.text(under, Align2::LEFT_TOP, words(&l.name), FontId::proportional(11.5), DIM);
                continue;
            }
            // the way the threads run: beside the fold, or under the words
            let (gx, gy) = if l.fold { (x + 0.27 * (hi.x - lo.x), y) } else { (x, y - 0.12) };
            let grain = [Spot::new(gx, gy - 0.07), Spot::new(gx, gy + 0.07)].map(|q| at(q, l.off));
            let line = Stroke::new(1.2, ink.gamma_multiply(0.55));
            p.line_segment(grain, line);
            for (end, down) in [(grain[0], -1.0), (grain[1], 1.0)] {
                p.line_segment([end, end + vec2(-4.0, 7.0 * down)], line);
                p.line_segment([end, end + vec2(4.0, 7.0 * down)], line);
            }
            p.text(at(Spot::new(x, y), l.off) - vec2(0.0, 10.0), Align2::CENTER_CENTER, words(&l.name), FontId::proportional(14.0), ink);
            let size = format!("{:.0} × {:.0} cm", (hi.x - lo.x + 2.0 * ALLOWANCE) * 100.0, (hi.y - lo.y + 2.0 * ALLOWANCE) * 100.0);
            p.text(at(Spot::new(x, y), l.off) + vec2(0.0, 8.0), Align2::CENTER_CENTER, size, FontId::proportional(11.5), ink.gamma_multiply(0.7));
        }

        self.seams(ui, &p, area, &flat, &lay, &at);
        if !self.table.sewing {
            self.handles(ui, &p, &own, &flat, &lay, k, from);
        }

        let say = if self.table.sewing { "Edges with the same number are sewn together. Point at one." } else { "Drag a point to cut it anew. Double-click puts it back." };
        p.text(area.center_bottom() - vec2(0.0, 16.0), Align2::CENTER_CENTER, say, FontId::proportional(12.5), DIM);
    }

    /// Every edge in the ink of its seam, with its number.
    fn seams(&mut self, ui: &Ui, p: &egui::Painter, area: Rect, flat: &Flat, lay: &Lay, at: &dyn Fn(Spot, Spot) -> Pos2) {
        let sewing = self.table.sewing;
        let mouse = ui.input(|i| i.pointer.hover_pos()).filter(|m| sewing && area.contains(*m));
        let mut near: Option<(f32, usize)> = None;
        // where the numbers of each seam lie
        let mut knots: Vec<Vec<(usize, Edge, Pos2)>> = vec![Vec::new(); flat.pattern.seams.len()];
        for l in &lay.pieces {
            let (lo, hi) = bounds(&l.outline);
            let centre = at((lo + hi) * 0.5, l.off);
            for (n, sign) in &l.halves {
                for (e, line) in &flat.pattern.pieces[*n].edges {
                    let seam = flat.pattern.seams.iter().position(|s| s.a == (*n, *e) || s.b == (*n, *e));
                    // the two backs, and the two fronts, are sewn to each other along the middle
                    let line: Vec<Pos2> = line.iter().map(|q| at(Spot::new(q.x * sign, q.y), l.off)).collect();
                    let ink = seam.map(|s| INKS[s % INKS.len()]);
                    if let (Some(s), Some(m)) = (seam, mouse) {
                        let far = line.windows(2).map(|w| {
                            let (a, b) = (w[0], w[1] - w[0]);
                            let t = ((m - a).dot(b) / b.length_sq().max(1e-6)).clamp(0.0, 1.0);
                            (a + b * t).distance(m)
                        }).fold(f32::MAX, f32::min);
                        if far < 14.0 && near.is_none_or(|x| far < x.0) {
                            near = Some((far, s));
                        }
                    }
                    let looked = seam.is_some() && seam == self.table.seam;
                    let wide = if looked { 5.0 } else if sewing && seam.is_some() { 3.0 } else { 1.8 };
                    let colour = ink.unwrap_or(Color32::from_white_alpha(120));
                    p.add(Shape::line(line.clone(), Stroke::new(wide, colour)));
                    if let Some(s) = seam {
                        let spots: Vec<Spot> = line.iter().map(|q| Spot::new(q.x, q.y)).collect();
                        let m = middle(&spots);
                        let m = pos2(m.x, m.y);
                        // inside the piece, clear of the line
                        let place = m + (centre - m).normalized() * 17.0;
                        knots[s].push((*n, *e, place));
                    }
                }
            }
        }
        if sewing {
            if mouse.is_some() {
                self.table.seam = near.map(|n| n.1);
            }
            for (s, ends) in knots.iter().enumerate() {
                let seam = &flat.pattern.seams[s];
                let looked = self.table.seam == Some(s);
                if self.table.seam.is_some() && !looked {
                    continue;
                }
                let ink = INKS[s % INKS.len()].gamma_multiply(if looked { 1.0 } else { 0.45 });
                let of = |x: (usize, Edge)| ends.iter().filter(move |k| (k.0, k.1) == x).map(|k| k.2);
                let mut free: Vec<Pos2> = of(seam.b).collect();
                for a in of(seam.a) {
                    // each to the nearest that is left, so that threads do not cross
                    let Some(i) = (0..free.len()).min_by(|i, j| free[*i].distance(a).total_cmp(&free[*j].distance(a))) else { break };
                    let b = free.swap_remove(i);
                    let sag = vec2(0.0, 0.18 * a.distance(b));
                    let curve = |t: f32| { let u = 1.0 - t; (a.to_vec2() * u * u + ((a.to_vec2() + b.to_vec2()) * 0.5 + sag) * 2.0 * u * t + b.to_vec2() * t * t).to_pos2() };
                    let line: Vec<Pos2> = (0..=32).map(|k| curve(k as f32 / 32.0)).collect();
                    p.extend(Shape::dashed_line(&line, Stroke::new(if looked { 2.5 } else { 1.3 }, ink), 6.0, 5.0));
                }
            }
        }
        for (s, ends) in knots.iter().enumerate() {
            for (_, _, q) in ends {
                let r = if sewing { 10.0 } else { 7.5 };
                p.circle_filled(*q, r, INKS[s % INKS.len()]);
                p.text(*q, Align2::CENTER_CENTER, s + 1, FontId::proportional(r * 1.35), NIGHT);
            }
        }
    }

    /// The points to drag.
    #[allow(clippy::too_many_arguments)]
    fn handles(&mut self, ui: &mut Ui, p: &egui::Painter, own: &Own, flat: &Flat, lay: &Lay, k: f32, from: Pos2) {
        let at = |q: Spot, off: Spot| from + vec2(q.x + off.x, -q.y - off.y) * k;
        let mut turned: Option<(&'static str, f32)> = None;
        for (l, (n, sign)) in lay.pieces.iter().flat_map(|l| l.halves.iter().map(move |h| (l, *h))) {
            for h in flat.handles.iter().filter(|h| h.piece == n) {
                // one in the middle is only there once
                if sign < 0.0 && l.fold && h.at.x.abs() < 0.002 {
                    continue;
                }
                let turn = |q: Spot| Spot::new(q.x * sign, q.y);
                let q = at(turn(h.at), l.off);
                let id = ui.id().with(("cut handle", n, sign > 0.0, h.dial));
                let r = ui.interact(Rect::from_center_size(q, Vec2::splat(REACH * 1.6)), id, Sense::click_and_drag());
                if sign > 0.0 {
                    self.name(format!("table {} {}", n, h.dial), Rect::from_center_size(q, Vec2::splat(6.0)));
                }
                if r.drag_started() {
                    self.table.drag = Some(Drag { handle: *h, lay: lay.clone(), sign, off: l.off });
                }
                if r.dragged()
                    && let (Some(d), Some(m)) = (&self.table.drag, r.interact_pointer_pos())
                {
                    let there = Spot::new((m.x - from.x) / k - d.off.x, -(m.y - from.y) / k - d.off.y);
                    turned = Some((d.handle.dial, d.handle.turned(Spot::new(there.x * d.sign, there.y))));
                }
                if r.double_clicked() {
                    turned = Some((h.dial, 0.0));
                }
                let held = r.dragged();
                let hot = held || r.hovered();
                if hot {
                    // as far as it goes
                    let way: Vec<Pos2> = h.way.iter().map(|q| at(turn(*q), l.off)).collect();
                    p.add(Shape::line(way.clone(), Stroke::new(2.0, MINT.gamma_multiply(0.7))));
                    for end in [way[0], way[4]] {
                        p.circle_filled(end, 3.0, MINT);
                    }
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                }
                let moved = own.get(h.dial) != 0.0;
                p.circle_filled(q, if hot { 7.5 } else { 5.5 }, if hot { MINT } else if moved { PINK } else { PALE });
                p.circle_stroke(q, if hot { 7.5 } else { 5.5 }, Stroke::new(1.5, NIGHT));
                if hot {
                    let title = cut_dial(h.dial).map_or(h.dial, |d| d.title);
                    let by = h.at.distance(h.way[2]) * 100.0;
                    let v = own.get(h.dial);
                    let text = if v == 0.0 { format!("{title}, as it came") } else { format!("{title} {} by {by:.1} cm", cut_dial(h.dial).map_or("", |d| d.ends[usize::from(v > 0.0)])) };
                    let g = p.layout_no_wrap(text, FontId::proportional(13.0), PALE);
                    let place = Rect::from_min_size(q + vec2(14.0, -30.0), g.size() + vec2(16.0, 8.0));
                    let place = place.translate(vec2((p.clip_rect().right() - 6.0 - place.right()).min(0.0), 0.0));
                    p.rect_filled(place, 9.0, Color32::from_black_alpha(215));
                    p.galley(place.min + vec2(8.0, 4.0), g, PALE);
                }
            }
        }
        if let Some((dial, v)) = turned {
            let was = self.draft.clone();
            if let Some(o) = self.draft.wear.get_mut(own.name()) {
                o.set(dial, v);
            }
            if self.draft != was {
                self.before.get_or_insert(was);
            }
        }
        if !ui.input(|i| i.pointer.any_down()) {
            self.table.drag = None;
        }
    }

    /// The page beside the table.
    pub(crate) fn pattern(&mut self, ui: &mut Ui) {
        self.worn(ui);
        let Some(own) = self.on_table() else {
            hint(ui, "Put on something sewn first. Swimwear, sportswear and shoes have no flat pieces.");
            return;
        };
        heading(ui, &words(own.name()));
        ui.horizontal(|ui| {
            let r = ui.add_enabled(!own.is_plain(), egui::Button::new("As it came").small());
            self.name("pattern plain", r.rect);
            if r.clicked()
                && let Some(plain) = Own::new(own.name())
            {
                self.change(own.name(), |p| *p = plain);
            }
            let ready = self.table.flat.as_ref().is_some_and(|f| f.0 == own);
            let r = ui.add_enabled(ready, egui::Button::new("Save the pattern").small()).on_hover_text("As a drawing (SVG), one unit to the centimetre, to print or open elsewhere.");
            self.name("pattern save", r.rect);
            if r.clicked()
                && let Some((_, f)) = self.table.flat.as_ref().filter(|f| f.0 == own)
            {
                let path = PathBuf::from(&self.path).with_extension("svg");
                self.message = match std::fs::write(&path, f.svg()) {
                    Ok(()) => format!("Saved {}", path.display()),
                    Err(e) => format!("Could not save {}: {e}", path.display()),
                };
            }
        });
        if self.table.sewing {
            self.seam_list(ui);
        } else {
            for d in own.dials() {
                self.cut(ui, &own, d, None);
            }
        }
        heading(ui, "Start from another pattern");
        let slot = own.slot();
        let tint = shown(own.colours()[0].map(|v| v + 0.02), 1.1);
        let all: Vec<Own> = every_piece().filter(|p| p.slot() == slot && sewn(p)).collect();
        // Cut from real pieces first, then the loose ones.
        let real = |o: &Own| matches!(o.finished(), Finished::Sewn(g) if g.design.block.is_some() || g.design.trousers.is_some());
        for (title, fitted) in [("Cut to fit", true), ("Loose", false)] {
            let some: Vec<&Own> = all.iter().filter(|o| real(o) == fitted).collect();
            if some.is_empty() {
                continue;
            }
            hint(ui, title);
            for row in some.chunks(3) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 7.0;
                    let wide = ((ui.available_width() - 14.0) / 3.0).floor();
                    for o in row {
                        let drawn = self.table.presets.get(o.name());
                        let face = Face::Waiting(if drawn.is_some() { "" } else { "drawing" });
                        let r = card(ui, vec2(wide, wide * 0.86 + 20.0), o.name() == own.name(), &words(o.name()), &face);
                        if let Some(d) = drawn
                            && ui.is_rect_visible(r.rect)
                        {
                            let pic = Rect::from_min_max(r.rect.min + vec2(9.0, 9.0), r.rect.max - vec2(9.0, 29.0));
                            small(ui.painter(), pic, d, tint);
                        }
                        self.name(format!("pattern {}", o.name()), r.rect);
                        if r.clicked() && o.name() != own.name() {
                            let mut new = (*o).clone();
                            // the cloth on the table stays there
                            (new.dye, new.cloth, new.print) = (own.dye, own.cloth, own.print);
                            self.edit(|d| d.wear.put_on(new));
                            self.dressing.piece = Some(o.name());
                        }
                    }
                });
            }
        }
    }

    /// Which edge is sewn to which, and whether they fit.
    fn seam_list(&mut self, ui: &mut Ui) {
        let Some((_, f)) = self.table.flat.clone() else { return };
        for (n, s) in f.pattern.seams.iter().enumerate() {
            let (rect, r) = ui.allocate_exact_size(vec2(ui.available_width(), 34.0), Sense::hover());
            self.name(format!("seam {}", n + 1), rect);
            if r.hovered() {
                self.table.seam = Some(n);
            }
            let p = ui.painter();
            if self.table.seam == Some(n) {
                p.rect_filled(rect, 9.0, crate::theme::VIOLET);
            }
            let mid = rect.left_center() + vec2(17.0, 0.0);
            p.circle_filled(mid, 10.0, INKS[n % INKS.len()]);
            p.text(mid, Align2::CENTER_CENTER, n + 1, FontId::proportional(13.5), NIGHT);
            let side = |(i, e): (usize, Edge)| (format!("{} {}", f.pattern.pieces[i].name, edge_name(e)), f.pattern.pieces[i].long(e));
            let ((a, la), (b, lb)) = (side(s.a), side(s.b));
            p.text(rect.left_center() + vec2(36.0, -7.0), Align2::LEFT_CENTER, format!("{} to {b}", words(&a)), FontId::proportional(13.0), PALE);
            let more = la - lb;
            let fits = if more.abs() < 0.003 { "they fit".to_owned() } else { format!("{:.1} cm eased in", more.abs() * 100.0) };
            p.text(rect.left_center() + vec2(36.0, 8.0), Align2::LEFT_CENTER, format!("{:.1} cm to {:.1} cm, {fits}", la * 100.0, lb * 100.0), FontId::proportional(11.5), DIM);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shape_with_a_dent_is_covered_once() {
        let line = [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [2.0, 1.0], [0.0, 3.0]].map(Spot::from);
        for line in [line.to_vec(), line.iter().rev().copied().collect()] {
            let all: f32 = ears(&line).iter().map(|t| { let [a, b, c] = t.map(|i| line[i as usize]); (b - a).perp_dot(c - a) / 2.0 }).sum();
            assert!((all - 8.0).abs() < 1e-4, "{all}");
            let (lo, hi) = bounds(&wider(&line, 0.5));
            assert!(lo.x < -0.4 && hi.x > 4.4 && lo.y < -0.4);
        }
    }
}
