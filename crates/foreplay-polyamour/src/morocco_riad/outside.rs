//! The outside of a house that stood in a medina for centuries: walls that end at many heights,
//! rooms built on the terrace, an upper room that hangs over the lane, windows of all sizes,
//! screened boxes, battered feet, washing on the line.
//!
//! Such houses look inwards, so the lane sees few openings and none in a row; what is added on
//! top is added by whoever needed a room. Everything here is drawn by the seed of the house.

use super::{at_side, lattice, moved, rect, top_of, Levels, RiadSpec, Side};
use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::{soft_box, tube};
use crate::classical::turned;
use crate::handmade_kit::{cord, hang, pole, slab, v2, v3, Rng};
use crate::moorish_arch::{merlon, opening, MoorishHead};
use crate::wall_layup::{prism, whole, Core, Layup, Skin, Wall};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::PI;

/// Tints of what belongs to the outside, so that a town can paint them.
pub const RAW: f32 = 1.0;
pub const FRONT: f32 = 2.0;
pub const ADDED: f32 = 3.0;
pub const SHUTTER: f32 = 4.0;

/// Thickness of the walls of what was added on the terrace.
const THIN: f64 = 0.32;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// A small hole with iron bars.
    Bars,
    /// Two board shutters that stand open.
    Shutters,
    /// A box of cedar lattice that stands out over the lane.
    Screen,
}

#[derive(Clone, Copy, Debug)]
struct Window {
    u: f64,
    /// Above the floor of the upper storey.
    sill: f64,
    wide: f64,
    spring: f64,
    kind: Kind,
}

impl Window {
    fn hole(&self) -> Vec<DVec2> {
        opening(self.wide, self.spring, MoorishHead::ROUND)
    }
}

/// How far the head of an opening `wide` across rises over its spring.
fn rise(wide: f64) -> f64 {
    top_of(&opening(wide, wide, MoorishHead::ROUND)) - wide
}

/// A room on the terrace, over the range of side `k` from `u0` to `u1`.
#[derive(Clone, Copy, Debug)]
struct Added {
    k: usize,
    u0: f64,
    u1: f64,
    top: f64,
}

/// A piece of the top of an outside wall.
#[derive(Clone, Copy, Debug)]
struct Crest {
    u0: f64,
    u1: f64,
    top: f64,
    room: bool,
}

/// The upper room that hangs over the lane: from `u0` to `u1`, `out` metres.
#[derive(Clone, Copy, Debug)]
struct Jetty {
    u0: f64,
    u1: f64,
    out: f64,
    high: f64,
}

#[derive(Debug)]
pub(super) struct Outside {
    windows: [Vec<Window>; 4],
    crests: [Vec<Crest>; 4],
    added: Vec<Added>,
    jetty: Option<Jetty>,
    merlons: bool,
    tiled: bool,
    /// 0 the tiled frame with its little roof, 1 the stone arch alone, 2 the arch and the roof.
    pub(super) door: usize,
}

impl Outside {
    pub(super) fn of(s: &RiadSpec, lv: &Levels) -> Self {
        let mut r = Rng::new(s.seed.wrapping_mul(0x9e37_79b9).wrapping_add(77));
        let c = s.court * 0.5;
        let o = s.half();
        let inner = o - s.outer_wall;
        let up = |r: &mut Rng, a: f64, b: f64| lv.roof + r.span(a, b);
        // ----- what was built on the terrace; the stair comes up in the corner after side 3
        let head = Added { k: 3, u0: c, u1: o, top: up(&mut r, 2.5, 2.9) };
        let room = up(&mut r, 2.9, 3.5);
        let added = match s.seed % 5 {
            0 => vec![head, Added { k: 2, u0: -o, u1: o, top: room }],
            1 => vec![head, Added { k: 1, u0: -o, u1: c * r.span(-0.2, 0.6), top: room }],
            2 => vec![Added { k: 0, u0: -o, u1: c * r.span(-0.3, 0.5), top: room }],
            3 => vec![head, Added { k: 2, u0: -c * r.span(0.0, 0.7), u1: o, top: room }],
            _ => vec![head],
        };
        // ----- the lane side: a hanging room on some houses, beside the street door
        let door_u = c + s.wall + s.room * 0.5;
        let jetty = (s.seed % 3 != 1).then(|| {
            let wide = r.span(2.3, 3.6).min(door_u + o - 2.2);
            let u0 = -o + r.span(0.5, 0.9);
            Jetty { u0, u1: u0 + wide, out: r.span(0.55, 0.85), high: s.upper_storey * r.span(0.80, 0.9) }
        });
        let windows = [0, 1, 2, 3].map(|k| {
            let from = if k == 0 { jetty.map_or(-o + 1.0, |j| j.u1 + 0.8) } else { -inner + 0.7 };
            let mut out = Vec::new();
            let mut u = from + r.span(0.0, 0.9);
            while u < inner - 0.7 {
                let kind = match (k % 2, r.below(6)) {
                    (0, 0 | 1) => Kind::Screen,
                    (0, 2 | 3) => Kind::Shutters,
                    _ => Kind::Bars,
                };
                let (wide, spring, sill) = match kind {
                    Kind::Screen => (0.95, 1.15, 0.80),
                    Kind::Shutters => (r.span(0.7, 0.95), r.span(1.0, 1.25), r.span(0.85, 1.05)),
                    Kind::Bars => (r.span(0.38, 0.6), r.span(0.35, 0.7), r.span(1.0, 1.7)),
                };
                // the hole stays under the beams of the roof
                let sill = f64::min(sill, s.upper_storey - 0.35 - spring - rise(wide));
                out.push(Window { u, sill: sill.max(0.45), wide, spring, kind });
                u += if k % 2 == 0 { r.span(1.9, 3.3) } else { r.span(2.6, 6.0) };
            }
            out
        });
        // ----- the tops of the walls
        let crests = [0, 1, 2, 3].map(|k: usize| {
            let end = if k % 2 == 0 { o } else { inner };
            let mut rooms: Vec<Crest> = Vec::new();
            for a in &added {
                let mut put = |u0: f64, u1: f64| rooms.push(Crest { u0: u0.max(-end), u1: u1.min(end), top: a.top, room: true });
                if a.k == k {
                    put(a.u0, a.u1);
                } else if a.u1 >= o && (a.k + 1) % 4 == k {
                    put(-o, -c);
                } else if a.u0 <= -o && (a.k + 3) % 4 == k {
                    put(c, o);
                }
            }
            rooms.sort_by(|p, q| p.u0.total_cmp(&q.u0));
            let low = r.span(0.75, 1.25);
            let mut out = Vec::new();
            let mut at = -end;
            for next in rooms.iter().copied().map(Some).chain([None]) {
                let to = next.map_or(end, |n| n.u0);
                if to - at > 0.05 {
                    let n = if to - at > 5.0 { 1 + r.below(3) } else { 1 };
                    let mut u = at;
                    for i in 0..n {
                        let u1 = if i + 1 == n { to } else { at + (to - at) * (f64::from(i as u32 + 1) + r.pm(0.25)) / f64::from(n as u32) };
                        out.push(Crest { u0: u, u1, top: lv.roof + low + r.pm(0.32), room: false });
                        u = u1;
                    }
                }
                if let Some(n) = next {
                    out.push(n);
                    at = n.u1;
                }
            }
            out
        });
        let (merlons, tiled) = (r.below(4) == 0, r.below(3) == 0);
        Self { windows, crests, added, jetty, merlons, tiled, door: r.below(3) }
    }

    /// What is left open in the outside wall of side `k` on the upper storey, whose floor is at 0.
    pub(super) fn holes(&self, k: usize) -> Vec<Vec<DVec2>> {
        let mut out: Vec<_> = self.windows[k].iter().map(|w| moved(w.hole(), v2(w.u, w.sill))).collect();
        if let Some(j) = self.jetty.filter(|_| k == 0) {
            let wide = ((j.u1 - j.u0) * 0.5).min(1.5);
            out.push(moved(opening(wide, 1.6_f64.min(j.high - 0.45 - rise(wide)), MoorishHead::ROUND), v2((j.u0 + j.u1) * 0.5, 0.26)));
        }
        out
    }

    /// Everything above the roof beams and in front of the walls.
    pub(super) fn build(&self, m: &mut BuildingModel, s: &RiadSpec, lv: &Levels) {
        let mut r = Rng::new(s.seed.wrapping_add(4021));
        m.bears = true;
        m.storey = 1;
        self.tops(m, &mut r, s, lv);
        for a in &self.added {
            self.room(m, &mut r, s, lv, a);
        }
        self.inner_parapet(m, &mut r, s, lv);
        if let Some(j) = &self.jetty {
            hanging_room(m, &mut r, s, lv, j);
        }
        batter(m, &mut r, s, lv);
        m.bears = false;
        let o = s.half();
        for (k, list) in self.windows.iter().enumerate() {
            for w in list {
                fit(m, &mut r, Side::of(k), w, lv.upper, o, s.outer_wall);
            }
        }
        self.washing(m, &mut r, s, lv);
        m.tint = 0.0;
        m.storey = 0;
    }

    fn tops(&self, m: &mut BuildingModel, r: &mut Rng, s: &RiadSpec, lv: &Levels) {
        let o = s.half();
        let mut layup = Layup::default();
        for (k, list) in self.crests.iter().enumerate() {
            let sd = Side::of(k);
            for c in list {
                let (wide, mid) = (c.u1 - c.u0, (c.u0 + c.u1) * 0.5);
                let mut holes = Vec::new();
                if c.room && wide > 1.7 && r.below(4) > 0 {
                    let across = r.span(0.5, 0.75);
                    let w = Window { u: mid + r.pm(wide * 0.12), sill: 0.95, wide: across, spring: r.span(0.6, 0.85).min(c.top - lv.roof - 1.2 - rise(across)), kind: if k % 2 == 0 { Kind::Shutters } else { Kind::Bars } };
                    holes.push(moved(w.hole(), v2(w.u, w.sill)));
                    let bears = std::mem::replace(&mut m.bears, false);
                    fit(m, r, sd, &w, lv.roof, o, s.outer_wall);
                    m.bears = bears;
                }
                m.tint = if c.room { ADDED } else if k == 0 { FRONT } else { RAW };
                lay(m, r, &mut layup, s, &rect(c.u0, c.u1, 0.0, c.top - lv.roof), &holes, s.outer_wall, sd.p(0.0, lv.roof, o - s.outer_wall * 0.5), sd.turn());
                let bears = std::mem::replace(&mut m.bears, false);
                if self.merlons && !c.room && k == 0 {
                    let id = m.shape(merlon(0.5, 0.55, 2, s.outer_wall * 0.7), Stuff::Plaster);
                    let n = (wide / 0.95).floor() as u32;
                    for i in 0..n {
                        m.place(id, sd.p(c.u0 + wide * (f64::from(i) + 0.5) / f64::from(n), c.top - 0.002, o - s.outer_wall * 0.5), sd.turn(), DVec3::ONE);
                    }
                } else {
                    // a coping, laid by hand: lengths that do not quite line up
                    let n = (wide / 1.7).ceil() as u32;
                    let stuff = if self.tiled && k == 0 { Stuff::GlazedTile } else { Stuff::Plaster };
                    for i in 0..n {
                        let (a, b) = (c.u0 + wide * f64::from(i) / f64::from(n), c.u0 + wide * f64::from(i + 1) / f64::from(n));
                        let (high, out) = (r.span(0.07, 0.12), r.span(0.03, 0.07));
                        m.once(at_side(soft_box(v3(a, -0.002, o - s.outer_wall - 0.03), v3(b - 0.004, high, o + out), 0.02), sd, v3(0.0, c.top, 0.0)), stuff);
                    }
                }
                m.bears = bears;
            }
        }
    }

    /// The other walls of a room on the terrace, its roof and its door.
    fn room(&self, m: &mut BuildingModel, r: &mut Rng, s: &RiadSpec, lv: &Levels, a: &Added) {
        let c = s.court * 0.5;
        let o = s.half();
        let inner = o - s.outer_wall;
        let sd = Side::of(a.k);
        let mut layup = Layup::default();
        let (u0, u1) = (a.u0.max(-inner), a.u1.min(inner));
        m.tint = ADDED;
        // towards the court, on the court wall
        let mut holes = Vec::new();
        if u1 - u0 > 3.2 {
            let n = ((u1 - u0) / 2.6).floor() as u32;
            for i in 0..n {
                let u = u0 + (u1 - u0) * (f64::from(i) + 0.5) / f64::from(n);
                holes.push(moved(opening(0.8, f64::min(1.0, a.top - lv.roof - 1.15 - rise(0.8)), MoorishHead::ROUND), v2(u, 0.95)));
            }
        }
        lay(m, r, &mut layup, s, &rect(u0, u1, 0.0, a.top - lv.roof), &holes, s.wall, sd.p(0.0, lv.roof, c + s.wall * 0.5), sd.turn());
        // the ends that stand on the terrace
        let (w0, w1) = (c + s.wall, inner);
        let turn = DMat3::from_cols(sd.n, DVec3::Y, -sd.a);
        let (mut r0, mut r1) = (u0, u1);
        for (open, u, sg) in [(a.u0 > -inner, a.u0, 1.0), (a.u1 < inner, a.u1, -1.0)] {
            if !open {
                continue;
            }
            let door = moved(opening(0.85, f64::min(1.75, a.top - lv.roof - 0.52 - rise(0.85)), MoorishHead::ROUND), v2((w0 + w1) * 0.5, 0.12));
            lay(m, r, &mut layup, s, &rect(w0, w1, 0.0, a.top - lv.roof - 0.2), &[door], THIN, sd.p(u + sg * THIN * 0.5, lv.roof + 0.2, 0.0), turn);
            if sg > 0.0 { r0 = u + THIN } else { r1 = u - THIN }
        }
        m.tint = 0.0;
        // its edges lie in the walls, behind the plaster
        let bed = 0.06;
        m.once(at_side(soft_box(v3(r0 - bed, -0.5, w0 - bed), v3(r1 + bed, -0.24, w1 + bed), 0.02), sd, v3(0.0, a.top, 0.0)), Stuff::Adobe);
    }

    /// Low walls round the court, so that nobody falls in.
    fn inner_parapet(&self, m: &mut BuildingModel, r: &mut Rng, s: &RiadSpec, lv: &Levels) {
        let c = s.court * 0.5;
        let mut layup = Layup::default();
        m.tint = RAW;
        for k in 0..4 {
            let end = if k % 2 == 0 { c + s.wall } else { c };
            // where a room looks on the court its wall stands there instead
            let (mut a, mut b) = (-end, end);
            for x in self.added.iter().filter(|x| x.k == k) {
                if x.u0 <= a { a = a.max(x.u1) } else if x.u0 < b { b = x.u0 }
            }
            if b - a > 0.1 {
                let sd = Side::of(k);
                let high = r.span(0.75, 1.0);
                lay(m, r, &mut layup, s, &rect(a, b, 0.0, high), &[], s.wall, sd.p(0.0, lv.roof, c + s.wall * 0.5), sd.turn());
            }
        }
    }

    /// The terrace in use: washing, a rug over the wall, a dish.
    fn washing(&self, m: &mut BuildingModel, r: &mut Rng, s: &RiadSpec, lv: &Levels) {
        let c = s.court * 0.5;
        let o = s.half();
        let w = c + s.wall + s.room * 0.5;
        // on a side without a room
        let free = |k: usize| !self.added.iter().any(|a| a.k == k && a.u1 - a.u0 > s.room + 2.0);
        if let Some(k) = [1, 3, 0, 2].into_iter().find(|&k| free(k)) {
            let sd = Side::of(k);
            let y = lv.roof + 1.95;
            let (a, b) = (-c, c - 0.2);
            m.tint = 0.0;
            for u in [a, b] {
                m.once(pole(sd.p(u, lv.roof + 0.2, w), sd.p(u, y + 0.05, w), 0.03, r.seed()), Stuff::Timber);
            }
            let line = hang(sd.p(a, y, w), sd.p(b, y, w), 0.10, 12);
            m.once(cord(&line, 0.008), Stuff::Rope);
            let mut u = a + 0.25;
            while u < b - 0.6 {
                let (wide, long) = (r.span(0.5, 1.1).min(b - 0.15 - u), r.span(0.6, 1.3));
                let t = (u + wide * 0.5 - a) / (b - a);
                let top = y - 0.40 * t * (1.0 - t);
                let (p, q) = (r.span(0.0, 6.0), r.span(0.03, 0.07));
                let rows: Vec<Vec<DVec3>> = (0..=4u32)
                    .map(|i| {
                        let d = f64::from(i) / 4.0;
                        (0..=8u32).map(|j| { let x = f64::from(j) / 8.0; sd.p(u + wide * x, top - long * d, w + q * d * (x * 9.0 + p).sin()) }).collect()
                    })
                    .collect();
                m.tint = r.below(6) as f32;
                m.once(slab(&rows, 0.02), Stuff::Cloth);
                u += wide + r.span(0.08, 0.5);
            }
        }
        // a rug airing over the front parapet
        if let Some(c) = self.crests[0].iter().find(|c| !c.room && c.u1 - c.u0 > 2.0).filter(|_| r.below(5) < 3) {
            let sd = Side::of(0);
            let u = (c.u0 + c.u1) * 0.5;
            let (half, long) = (r.span(0.5, 0.8), r.span(0.9, 1.5));
            let over = c.top + if self.merlons { 0.6 } else { 0.14 };
            let (front, back) = (o + 0.10, o - s.outer_wall - 0.05);
            let path = [(back, over - 0.6), (back, over - 0.05), (back + 0.08, over), (front - 0.08, over), (front, over - 0.06), (front + 0.01, over - long * 0.5), (front, over - long)];
            let rows: Vec<Vec<DVec3>> = path.iter().map(|&(w, y)| [-1.0, -0.4, 0.3, 1.0].map(|x: f64| sd.p(u + half * x, y, w + 0.012 * (x * 4.0).sin())).to_vec()).collect();
            m.tint = r.below(6) as f32;
            m.once(slab(&rows, 0.035), Stuff::Cloth);
        }
        if r.below(2) == 0 {
            // a dish that looks up at the sky, on a post in the free corner after side 1
            let foot = Side::of(1).p(w + 0.3, lv.roof + 0.2, w + 0.3);
            m.tint = 0.0;
            m.once(tube(&[foot, foot + DVec3::Y * 1.25], 0.03, 6), Stuff::Steel);
            let rim = |i: u32| 0.42 * f64::from(i) / 6.0;
            let bowl: Vec<DVec2> = (0..=6).map(|i| v2(rim(i), rim(i).powi(2) * 0.6 - 0.025)).chain((0..=6).rev().map(|i| v2(rim(i), rim(i).powi(2) * 0.6))).collect();
            let id = m.shape(turned(&bowl, 16), Stuff::Lead);
            m.place(id, foot + DVec3::Y * 1.27, DMat3::from_rotation_y(0.4) * DMat3::from_rotation_x(0.8), DVec3::ONE);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lay(m: &mut BuildingModel, r: &mut Rng, layup: &mut Layup, s: &RiadSpec, outer: &[DVec2], holes: &[Vec<DVec2>], thick: f64, at: DVec3, turn: DMat3) {
    let w = Wall { outer, holes, thick, at, turn, core: Core::brickwork(), skins: [Some(Skin::lime(0.0)), Some(Skin::lime(m.tint))] };
    if s.near {
        layup.lay(m, r, &w);
    } else {
        whole(m, &w, Stuff::Plaster);
    }
}

/// A room of the upper storey that hangs over the lane on cedar beams.
fn hanging_room(m: &mut BuildingModel, r: &mut Rng, s: &RiadSpec, lv: &Levels, j: &Jetty) {
    let sd = Side::of(0);
    let o = s.half();
    let (t, wide, mid) = (0.18, j.u1 - j.u0, (j.u0 + j.u1) * 0.5);
    let front = o + j.out;
    let mut layup = Layup::default();
    // beams right through the wall, each with a carved bracket under it
    let n = (wide / 0.55).round().max(2.0) as u32;
    m.tint = 0.0;
    let beam = m.shape(soft_box(v3(-0.075, -0.18, -s.outer_wall), v3(0.075, 0.0, j.out + 0.12), 0.015), Stuff::PaintedWood);
    let bracket = m.shape(prism(&[v2(0.0, -0.75), v2(0.10, -0.72), v2(0.16, -0.50), v2(0.34, -0.32), v2(j.out * 0.85, -0.17), v2(j.out * 0.85, 0.0), v2(0.0, 0.0)], 0.12), Stuff::PaintedWood);
    for i in 0..n {
        let u = j.u0 + 0.12 + (wide - 0.24) * f64::from(i) / f64::from(n - 1);
        m.place(beam, sd.p(u, lv.upper + r.pm(0.002), o), sd.turn(), DVec3::ONE);
        m.place(bracket, sd.p(u, lv.upper - 0.178, o - 0.002), DMat3::from_cols(sd.n, DVec3::Y, -sd.a), DVec3::ONE);
    }
    m.once(at_side(soft_box(v3(j.u0, 0.0, o), v3(j.u1, 0.09, front + 0.03), 0.012), sd, v3(0.0, lv.upper, 0.0)), Stuff::PaintedWood);
    // three thin walls
    let y = lv.upper + 0.09;
    let count = if wide > 2.9 { 2 } else { 1 };
    let panes: Vec<Window> = (0..count)
        .map(|i| Window { u: j.u0 + wide * (f64::from(i) + 0.5) / f64::from(count), sill: 0.75, wide: 0.8, spring: (j.high - 0.95 - rise(0.8)).min(1.2), kind: Kind::Shutters })
        .collect();
    let holes: Vec<_> = panes.iter().map(|w| moved(w.hole(), v2(w.u, w.sill))).collect();
    m.tint = FRONT;
    lay(m, r, &mut layup, s, &rect(j.u0, j.u1, 0.0, j.high), &holes, t, sd.p(0.0, y, front - t * 0.5), sd.turn());
    let turn = DMat3::from_cols(sd.n, DVec3::Y, -sd.a);
    for u in [j.u0 + t * 0.5, j.u1 - t * 0.5] {
        lay(m, r, &mut layup, s, &rect(o, front - t, 0.0, j.high), &[], t, sd.p(u, y, 0.0), turn);
    }
    // its roof: boards that fall to the lane, under a row of tiles
    let top = y + j.high;
    m.tint = 0.0;
    let fall = 0.22;
    let rows: Vec<Vec<DVec3>> = [(o - 0.02, fall + 0.05), (front + 0.28, 0.0)].map(|(w, h)| [j.u0 - 0.18, mid, j.u1 + 0.18].map(|u| sd.p(u, top + 0.03 + h, w)).to_vec()).to_vec();
    m.once(slab(&rows, 0.07), Stuff::PaintedWood);
    let long = j.out + 0.34;
    let n = (wide / 0.2).round() as u32;
    let bears = std::mem::replace(&mut m.bears, false);
    let tile = m.shape(tube(&[v3(0.0, 0.0, 0.0), v3(0.0, -fall * 1.18, long)], 0.055, 6), Stuff::Terracotta);
    for i in 0..n {
        let u = j.u0 - 0.12 + (wide + 0.24) * (f64::from(i) + 0.5) / f64::from(n);
        m.place(tile, sd.p(u, top + 0.125 + fall + r.pm(0.006), o - 0.01), sd.turn(), DVec3::ONE);
    }
    for w in &panes {
        fit(m, r, sd, w, y, front, t);
    }
    m.bears = bears;
}

/// The wall is thicker at its foot, where rain splashes and carts scrape.
fn batter(m: &mut BuildingModel, r: &mut Rng, s: &RiadSpec, lv: &Levels) {
    let o = s.half();
    let door = s.court * 0.5 + s.wall + s.room * 0.5 - 1.45;
    for (k, u0, u1) in [(0, -o, door), (2, -o, o)] {
        let sd = Side::of(k);
        m.tint = if k == 0 { FRONT } else { RAW };
        // a coat drawn up along the whole wall, higher here and lower there, thin at both ends
        let n = ((u1 - u0) / 0.9).ceil().max(2.0) as u32;
        let (p, q) = (r.span(0.0, 6.0), r.span(0.16, 0.30));
        let at: Vec<(f64, f64, f64)> = (0..=n)
            .map(|i| {
                let t = f64::from(i) / f64::from(n);
                let u = u0 + (u1 - u0) * t;
                let ends = (t.min(1.0 - t) * 5.0).min(1.0);
                (u, 0.03 + q * ends * (0.8 + 0.2 * (u * 1.3 + p).sin()), lv.floor + 0.5 + ends * (0.6 + 0.35 * (u * 0.8 + p).sin() + r.pm(0.08)))
            })
            .collect();
        // down the profile: how much of the height, how much of the thickness
        let rows: Vec<Vec<DVec3>> = [(1.0, 0.0), (0.8, 0.10), (0.5, 0.45), (0.15, 0.85), (-0.2, 1.0)]
            .iter()
            .map(|&(h, w)| at.iter().map(|&(u, foot, high)| sd.p(u, lv.floor + (high - lv.floor) * h, o - 0.055 + (foot + 0.055) * w)).collect())
            .chain([at.iter().map(|&(u, foot, _)| sd.p(u, lv.foot, o + foot)).collect()])
            .collect();
        m.once(slab(&rows, 0.10), Stuff::Plaster);
    }
}

/// Puts into a window what it has; the wall's face lies at `face`.
fn fit(m: &mut BuildingModel, r: &mut Rng, sd: Side, w: &Window, floor: f64, face: f64, thick: f64) {
    let y = floor + w.sill;
    let high = w.spring + rise(w.wide) * 0.8;
    let put = |m: &mut BuildingModel, lo: DVec3, hi: DVec3, soft: f64, stuff: Stuff| {
        m.once(at_side(soft_box(lo, hi, soft), sd, v3(w.u, y, face)), stuff);
    };
    let h = w.wide * 0.5;
    if w.kind != Kind::Screen {
        // iron bars, and a sill that throws the rain off
        m.tint = 0.0;
        let bar = m.shape(tube(&[v3(0.0, -0.03, 0.0), v3(0.0, high + 0.1, 0.0)], 0.011, 5), Stuff::WroughtIron);
        let n = (w.wide / 0.13).floor() as u32;
        for i in 0..n {
            let u = w.u - h + w.wide * (f64::from(i) + 0.5) / f64::from(n);
            m.place(bar, sd.p(u, y, face - thick * 0.4), DMat3::IDENTITY, DVec3::ONE);
        }
        put(m, v3(-h - 0.08, -0.07, -0.05), v3(h + 0.08, 0.0, 0.07), 0.015, Stuff::Sandstone);
    }
    match w.kind {
        Kind::Bars => {}
        Kind::Shutters => {
            m.tint = SHUTTER;
            let leaf = m.shape(super::leaf_mesh(h, w.spring + 0.1, 0.045), Stuff::PaintedWood);
            for sg in [-1.0, 1.0] {
                // swung open to different sides of flat against the wall
                let open: f64 = r.span(0.05, 0.5);
                let d = (sd.a * sg * open.cos() + sd.n * open.sin()).normalize();
                m.place(leaf, sd.p(w.u + sg * h, y, face + 0.035), DMat3::from_cols(d, DVec3::Y, d.cross(DVec3::Y)), DVec3::ONE);
            }
        }
        Kind::Screen => {
            let (half, out, tall) = (h + 0.18, 0.45, w.spring + rise(w.wide) + 0.15);
            m.tint = 0.0;
            for (lo, hi) in [
                (v3(-half - 0.05, -0.20, -0.02), v3(half + 0.05, -0.10, out + 0.05)),
                (v3(-half - 0.05, tall - 0.12, -0.02), v3(half + 0.05, tall, out + 0.05)),
                (v3(-half - 0.02, 0.42, -0.02), v3(half + 0.02, 0.50, out + 0.02)),
            ] {
                put(m, lo, hi, 0.012, Stuff::PaintedWood);
            }
            for u in [-half, half] {
                put(m, v3(u - 0.04, -0.12, out - 0.06), v3(u + 0.04, tall - 0.1, out + 0.015), 0.01, Stuff::PaintedWood);
                put(m, v3(u - 0.05, -0.55, -0.02), v3(u + 0.05, -0.18, out * 0.55), 0.03, Stuff::PaintedWood);
            }
            // boards below, lattice above, on three sides
            let screen = m.shape(lattice(2.0 * half - 0.06, tall - 0.58, 0.21, 0.035), Stuff::PaintedWood);
            let cheek = m.shape(lattice(out - 0.02, tall - 0.58, 0.21, 0.035), Stuff::PaintedWood);
            m.place(screen, sd.p(w.u, y + 0.48, face + out - 0.03), sd.turn(), DVec3::ONE);
            put(m, v3(-half, -0.12, out - 0.045), v3(half, 0.44, out - 0.015), 0.006, Stuff::PaintedWood);
            for u in [-half, half] {
                m.place(cheek, sd.p(w.u + u, y + 0.48, face + out * 0.5 - 0.01), DMat3::from_rotation_y(PI * 0.5) * sd.turn(), DVec3::ONE);
                put(m, v3(u - 0.015, -0.12, -0.01), v3(u + 0.015, 0.44, out - 0.04), 0.006, Stuff::PaintedWood);
            }
            // a sloping lid
            let rows: Vec<Vec<DVec3>> = [(-0.02, 0.24), (out + 0.16, 0.02)].map(|(d, up)| [-half - 0.12, 0.0, half + 0.12].map(|u| sd.p(w.u + u, y + tall + up, face + d)).to_vec()).to_vec();
            m.once(slab(&rows, 0.05), Stuff::PaintedWood);
        }
    }
}

/// A landing before the street door, and steps down along the wall, as deep as the ground may lie.
pub(super) fn landing(m: &mut BuildingModel, r: &mut Rng, s: &RiadSpec, lv: &Levels, down: f64) {
    let sd = Side::of(0);
    let o = s.half();
    let mid = s.court * 0.5 + s.wall + s.room * 0.5;
    m.once(at_side(soft_box(v3(-0.95, lv.foot, 0.0), v3(0.95, lv.floor - 0.02, 1.05), 0.03), sd, v3(mid, 0.0, o)), Stuff::Sandstone);
    let n = (down / 0.17).ceil() as u32;
    for i in 1..=n {
        let i = f64::from(i);
        let (u, y) = (mid - 0.95 - 0.29 * i, lv.floor - 0.02 - 0.17 * i);
        if y <= lv.foot + 0.05 || u < -o {
            break;
        }
        m.once(at_side(soft_box(v3(0.0, lv.foot, 0.0), v3(0.30, y - r.span(0.0, 0.012), 0.92 + r.pm(0.03)), 0.022), sd, v3(u, 0.0, o)), Stuff::Sandstone);
    }
}
