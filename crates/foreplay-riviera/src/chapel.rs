// SPDX-License-Identifier: MPL-2.0
//! Two small chapels: one of ochre plaster and stone on the harbour, one of thick white walls with
//! a blue dome in the island village.
//!
//! The floor is height 0, the front looks along +z.

use crate::church::{Structure, GREEN, PALE, Site, Wall, cell, half_round, ledge, round_arch, side, top_cornice};
use crate::house::{self, block, face_marked, wall_panel};
use crate::sculpt::{v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::Stuff;
use foreplay_polyamour::building_openings::{OpeningHead, opening_outline};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{TrimPart, join, lathe, panel_door, plate, sweep, tube};
use foreplay_polyamour::dome_kit::{Finial, finial};
use foreplay_polyamour::gothic::{Light, RoseSpec, cell_turn, pane, rose, round_ring};
use foreplay_polyamour::roman_arch::{Cell, outward, ring_cells};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Tints of stucco beside those of the houses: the blue of a dome, and whitewash.
pub const BLUE: f32 = 0.3;
pub const WHITE: f32 = 1.0;

#[derive(Clone, Debug, PartialEq)]
pub struct ChapelSpec {
    /// White walls and a blue dome; else plaster, stone and tiles.
    pub white: bool,
    pub wide: f64,
    pub deep: f64,
    /// Height of the walls.
    pub high: f64,
    /// How far the walls and the steps go on under the floor.
    pub sunk: f64,
    /// Bells over the front.
    pub bells: u32,
    pub seed: u64,
}

impl ChapelSpec {
    #[must_use]
    pub fn new(white: bool) -> Self {
        Self { white, wide: 5.8, deep: 9.2, high: 4.9, sunk: 3.0, bells: if white { 3 } else { 2 }, seed: 1 }
    }
}

/// Builds a chapel.
#[must_use]
pub fn chapel(s: &ChapelSpec) -> Structure {
    let mut y = Site::new(s.seed ^ 0xC4A9, true);
    let (hw, hd, high) = (s.wide * 0.5, s.deep * 0.5, s.high);
    let wall = if s.white { WHITE } else { house::WALL };
    let front = side(v3(0.0, 0.0, hd), 0.0, hw);

    // the front: the doorway below, a round or an arched light above
    let (door_w, door_h) = (1.34, 2.72);
    let split = 3.05;
    let door = hole(hw, 0.0, door_w, door_h);
    plaster(&mut y, &front, [0.0, s.wide], [-s.sunk, 0.0], None, wall);
    plaster(&mut y, &front, [0.0, s.wide], [0.0, split], Some(&door), wall);
    let eye = (split + high) * 0.5 + if s.white { 0.0 } else { 0.10 };
    if s.white {
        let light = hole(hw, eye - 0.55, 0.52, 1.05);
        plaster(&mut y, &front, [0.0, s.wide], [split, high], Some(&light), wall);
        glass(&mut y, &front, hw, [eye - 0.55, eye + 0.24], 0.26);
    } else {
        let light: Vec<DVec2> = (0..20).map(|i| v2(hw, eye) + DVec2::from_angle(TAU * f64::from(i) / 20.0) * 0.62).collect();
        plaster(&mut y, &front, [0.0, s.wide], [split, high], Some(&light), wall);
        rose(&mut y.m, &front, hw, eye, &RoseSpec { radius: 0.46, petals: 6, rings: 1, z: [-0.34, -0.16], bar: 0.075, stuff: PALE });
        let ring = [v2(0.43, -0.4), v2(0.43, -0.08), v2(0.48, 0.0), v2(0.53, 0.07), v2(0.62, 0.08), v2(0.67, 0.03), v2(0.72, 0.03), v2(0.72, -0.4)];
        round_ring(&mut y.m, &front, hw, eye, 0.0, &ring, 12, PALE);
    }

    // the sides, two tall lights in each, and the back
    for e in [-1.0, 1.0] {
        let c = side(v3(e * hw, 0.0, 0.0), e * FRAC_PI_2, hd);
        let third = s.deep / 2.0;
        plaster(&mut y, &c, [0.0, s.deep], [-s.sunk, 0.0], None, wall);
        for k in 0..2 {
            let u = third * (f64::from(k) + 0.5);
            plaster(&mut y, &c, [third * f64::from(k), third * f64::from(k + 1)], [0.0, high], Some(&hole(u, 1.95, 0.60, 1.62)), wall);
            glass(&mut y, &c, u, [1.95, 1.95 + 1.62 - 0.30], 0.30);
            y.m.tint = wall;
            let sill = [v2(-0.38, 0.05), v2(-0.38, -0.09), v2(0.06, -0.09), v2(0.075, -0.06), v2(0.075, -0.03), v2(0.05, -0.01)];
            y.run(&c, [u - 0.40, u + 0.40], 1.95, &sill, 9.0, if s.white { Stuff::Stucco } else { PALE });
            y.m.tint = 0.0;
        }
    }
    let back = side(v3(0.0, 0.0, -hd), PI, hw);
    plaster(&mut y, &back, [0.0, s.wide], [-s.sunk, high], None, wall);

    doorway(&mut y, s, &front, [door_w, door_h]);
    apse(&mut y, s, wall);
    // steps down to the street; those that lie in the ground are not seen
    for k in 0..5 {
        let (top, z) = (-0.17 * f64::from(k), hd + 0.36 * f64::from(k));
        let half = 1.25 + 0.10 * f64::from(k);
        for (a, b) in if k % 2 == 0 { vec![(-half, -0.35), (-0.35, half)] } else { vec![(-half, 0.42), (0.42, half)] } {
            let sag = y.r.pm(0.005);
            y.m.once(block(v3(a + 0.002, -s.sunk, z - 0.45), v3(b - 0.002, top + sag, z + 0.38), 0.022), PALE);
        }
    }
    if s.white {
        white_top(&mut y, s);
    } else {
        tiled_top(&mut y, s);
    }
    Structure { model: y.m, roofs: y.roofs, eave: high }
}

fn hole(u: f64, sill: f64, w: f64, h: f64) -> Vec<DVec2> {
    opening_outline(u, sill, w, h, OpeningHead::Round, 14)
}

/// A panel of plastered wall, 45 cm thick.
fn plaster(y: &mut Site, c: &Cell, u: [f64; 2], h: [f64; 2], hole: Option<&[DVec2]>, tint: f32) {
    y.m.tint = tint;
    y.m.once(c.bend(wall_panel(u, h, 0.45, hole, false)), Stuff::Stucco);
    y.m.tint = 0.0;
}

/// Leaded glass with thin irons before it.
fn glass(y: &mut Site, c: &Cell, u: f64, h: [f64; 2], half: f64) {
    let light = Light::Lancet { x: u, sill: h[0], spring: h[1], arch: foreplay_polyamour::gothic::Pointed::new(half * 2.0 + 0.06, 0.5) };
    y.m.once(c.bend(pane(&light, -0.34)), Stuff::Glass);
    let mut iron = PieceMesh::default();
    let n = 5;
    for i in 1..n {
        let v = h[0] + (h[1] - h[0]) * f64::from(i) / f64::from(n - 1);
        join(&mut iron, &block(v3(u - half - 0.02, v - 0.010, -0.30), v3(u + half + 0.02, v + 0.010, -0.28), 0.003));
    }
    for x in [-0.33, 0.33] {
        join(&mut iron, &block(v3(u + x * half - 0.010, h[0], -0.285), v3(u + x * half + 0.010, h[1] + half * 0.93, -0.265), 0.003));
    }
    y.m.once(c.bend(iron), Stuff::WroughtIron);
}

fn doorway(y: &mut Site, s: &ChapelSpec, c: &Cell, [w, h]: [f64; 2]) {
    let (u, half) = (s.wide * 0.5, w * 0.5);
    let turn = cell_turn(c);
    let spring = h - half;
    // the leaves and what fills the arch
    for (part, mesh) in panel_door(w + 0.04, h + 0.02, OpeningHead::Round, spring - 0.05, 0.0) {
        let (stuff, tint) = match part {
            TrimPart::Glass => (Stuff::Glass, 0.0),
            TrimPart::Brass => (Stuff::Bronze, 0.0),
            TrimPart::Stone => (PALE, 0.0),
            TrimPart::Joinery | TrimPart::DoorLeaf => (Stuff::PaintedWood, if s.white { house::SHUTTER } else { house::DOOR }),
        };
        y.m.tint = tint;
        let id = y.m.shape(mesh, stuff);
        y.m.place(id, c.at(u, 0.0, -0.24), turn, DVec3::ONE);
    }
    y.m.tint = 0.0;
    if s.white {
        // a raised band of plaster, thick and round like all the rest
        let p: Vec<DVec2> = [v2(0.0, -0.02), v2(0.24, -0.02), v2(0.24, 0.02), v2(0.21, 0.05), v2(0.04, 0.05), v2(0.0, 0.02)].into();
        let mut line = vec![v3(u + half, 0.0, 0.0)];
        line.extend((0..=14).map(|i| { let a = PI * f64::from(i) / 14.0; v3(u + a.cos() * half, spring + a.sin() * half, 0.0) }));
        line.push(v3(u - half, 0.0, 0.0));
        y.m.tint = WHITE;
        let line: Vec<DVec3> = line.into_iter().map(|q| c.at(q.x, q.y, 0.0)).collect();
        y.m.once(outward(sweep(&p, &line, c.out(), false)), Stuff::Stucco);
        y.m.tint = 0.0;
        return;
    }
    y.arch(c, u, [0.0, spring], half, 0.34, [-0.20, 0.07]);
    // columns that carry a little gable
    for e in [-1.0, 1.0] {
        let at = c.at(u + e * (half + 0.52), 0.0, 0.17);
        y.kit.block(&mut y.m, at, v3(0.34, 0.40, 0.34), turn);
        y.kit.colonnette(&mut y.m, at + DVec3::Y * 0.40, 0.10, h - 0.10, turn);
        y.m.once(c.bend(block(v3(u + e * (half + 0.52) - 0.20, h + 0.30, -0.05), v3(u + e * (half + 0.52) + 0.20, h + 0.52, 0.37), 0.015)), PALE);
    }
    let (wide, foot, rise) = (half + 0.84, h + 0.52, 0.62);
    let tri = [v2(u - wide, foot), v2(u + wide, foot), v2(u, foot + rise)];
    y.m.once(c.bend(plate(&tri, -0.05, 0.27, 0.012)), PALE);
    let line = [c.at(u - wide - 0.06, foot - 0.02, 0.27), c.at(u, foot + rise + 0.02, 0.27), c.at(u + wide + 0.06, foot - 0.02, 0.27)];
    let mut p = ledge(0.13, 0.17, 0.33);
    p.iter_mut().for_each(|q| q.y -= 0.02);
    y.path(&line, &p, 0.9, PALE);
}

fn apse(y: &mut Site, s: &ChapelSpec, wall: f32) {
    let (r, high, n) = (1.75, 3.4, 7);
    let mid = v3(0.0, 0.0, -s.deep * 0.5 + 0.05);
    let p = half_round(mid, r, n);
    let mut round = p.clone();
    round.push(mid + v3(0.0, 0.0, 2.0));
    for (k, c) in ring_cells(&round).iter().take(n).enumerate() {
        let w = c.width();
        if k == n / 2 {
            plaster(y, c, [0.0, w], [-s.sunk, 0.0], None, wall);
            plaster(y, c, [0.0, w], [0.0, high], Some(&hole(w * 0.5, 1.35, 0.40, 1.15)), wall);
            glass(y, c, w * 0.5, [1.35, 2.30], 0.20);
        } else {
            plaster(y, c, [0.0, w], [-s.sunk, high], None, wall);
        }
        if !s.white {
            y.arches(c, [0.02, w - 0.02], |_| high - 0.26, 0.10);
        }
    }
    let up: Vec<DVec3> = p.iter().map(|q| *q + DVec3::Y * (high - 0.26)).collect();
    if s.white {
        // half a dome, smooth
        y.m.tint = WHITE;
        y.m.once(bowl(mid + DVec3::Y * (high - 0.05), r + 0.05, 1.25, [-FRAC_PI_2, FRAC_PI_2], PI), Stuff::Stucco);
        y.m.tint = 0.0;
        return;
    }
    y.path(&up, &top_cornice(0.26, 0.26), 9.0, PALE);
    let peak = mid + DVec3::Y * (high + 0.95);
    for w in p.windows(2) {
        let low = |q: DVec3| mid + (q - mid) * ((r + 0.34) / r) + DVec3::Y * (high - 0.02);
        y.slope(vec![low(w[0]), low(w[1]), peak]);
        y.ridge(low(w[1]), peak);
    }
}

/// A smooth bowl upside down over `mid`, `h` high, between two angles from the direction `yaw`.
fn bowl(mid: DVec3, r: f64, h: f64, a: [f64; 2], yaw: f64) -> PieceMesh {
    let n = ((a[1] - a[0]) / TAU * 32.0).round() as usize;
    let k = 10;
    let at = |i: usize, j: usize| {
        let w = yaw + a[0] + (a[1] - a[0]) * i as f64 / n as f64;
        let t = FRAC_PI_2 * j as f64 / k as f64;
        mid + v3(w.sin() * r * t.cos(), h * t.sin(), w.cos() * r * t.cos())
    };
    let mut m = PieceMesh::default();
    for j in 0..k {
        for i in 0..n {
            if j == k - 1 {
                face_marked(&mut m, &[at(i, j), at(i + 1, j), at(i, k)], 0.3);
            } else {
                face_marked(&mut m, &[at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], 0.3);
            }
        }
    }
    m
}

/// Bell with its mouth at the origin, `r` wide at the lip.
fn bell(r: f64) -> PieceMesh {
    let p = [v2(0.0, 0.10), v2(0.86, 0.02), v2(1.0, 0.0), v2(1.0, 0.05), v2(0.90, 0.20), v2(0.74, 0.55), v2(0.66, 1.0), v2(0.52, 1.30), v2(0.20, 1.42), v2(0.13, 1.44), v2(0.0, 1.60)].map(|q| q * r);
    lathe(&p, DVec3::ZERO, 20)
}

fn tiled_top(y: &mut Site, s: &ChapelSpec) {
    let (hw, hd, high) = (s.wide * 0.5, s.deep * 0.5, s.high);
    let slope = 0.52;
    let peak = high + hw * slope;
    // gables of plaster before and behind
    for (z, yaw) in [(hd, 0.0), (-hd, PI)] {
        let c = side(v3(0.0, 0.0, z), yaw, hw);
        y.m.tint = house::WALL;
        y.m.once(c.bend(plate(&[v2(0.0, high), v2(s.wide, high), v2(hw, peak)], -0.45, 0.0, 0.0)), Stuff::Stucco);
        y.m.tint = 0.0;
        let hang = |u: f64| peak - (u - hw).abs() * slope - 0.18;
        y.arches(&c, [0.55, hw], hang, 0.10);
        y.arches(&c, [hw, s.wide - 0.55], hang, 0.10);
        let foot = |u: f64| c.at(u, peak - (hw + 0.38) * slope - 0.06, 0.0);
        y.path(&[foot(-0.38), c.at(hw, peak - 0.06, 0.0), foot(s.wide + 0.38)], &top_cornice(0.28, 0.30), 1.1, PALE);
    }
    // stones up the corners, long and short, pale and green
    for (x, z) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        let mut h = -s.sunk;
        let mut k = 0;
        while h < high - 0.05 {
            let green = k % 5 == 4;
            let top = (h + if green { 0.20 } else { 0.38 }).min(high);
            let (a, b) = if k % 2 == 0 { (0.62, 0.40) } else { (0.40, 0.62) };
            let p = v3(x * (hw + 0.035), 0.0, z * (hd + 0.035));
            let q = p - v3(x * a, 0.0, z * b);
            let (lo, hi) = (p.min(q), p.max(q));
            y.m.once(block(lo.with_y(h + 0.002), hi.with_y(top - 0.002), 0.012), if green { GREEN } else { PALE });
            h = top;
            k += 1;
        }
    }
    for e in [-1.0, 1.0] {
        let c = side(v3(e * hw, 0.0, 0.0), e * FRAC_PI_2, hd);
        y.arches(&c, [0.65, s.deep - 0.65], |_| high - 0.30, 0.10);
        y.run(&c, [-0.05, s.deep + 0.05], high - 0.30, &top_cornice(0.32, 0.30), 1.2, PALE);
        let over = 0.42;
        let (low, top) = (high - 0.02, high - 0.02 + (hw + over) * slope);
        let p = |x: f64, h: f64, z: f64| v3(e * x, h, z);
        let mut q = vec![p(hw + over, low, hd + 0.02), p(hw + over, low, -hd - 0.02), p(0.0, top, -hd - 0.02), p(0.0, top, hd + 0.02)];
        if e < 0.0 {
            q = vec![q[1], q[0], q[3], q[2]];
        }
        y.slope(q);
        if e > 0.0 {
            y.ridge(v3(0.0, top, -hd - 0.1), v3(0.0, top, hd - 0.55));
        }
    }
    // the bell wall astride the front gable
    let n = s.bells.max(1);
    let (w, pitch) = (1.16 * f64::from(n) + 0.34, 1.16);
    let c = side(v3(0.0, 0.0, hd - 0.02), 0.0, w * 0.5);
    let foot = peak - w * 0.5 * slope;
    let (sill, spring, top) = (peak + 0.62, peak + 1.55, peak + 2.25);
    let gaps: Vec<_> = (0..n).map(|i| round_arch(w * 0.5 + pitch * (f64::from(i) - f64::from(n - 1) * 0.5), sill, spring, 0.30, 0.14)).collect();
    y.wall(&c, &Wall { u: [0.0, w], y: [foot, top], gaps: &gaps, ends: true, back: Some(0.48), ..Wall::default() });
    y.run(&c, [-0.08, w + 0.08], sill - 0.16, &[v2(-0.54, 0.0), v2(0.05, 0.0), v2(0.09, 0.05), v2(0.09, 0.11), v2(0.04, 0.15), v2(-0.54, 0.15)], 9.0, PALE);
    let turn = cell_turn(&c);
    for i in 0..n {
        let u = w * 0.5 + pitch * (f64::from(i) - f64::from(n - 1) * 0.5);
        y.arch(&c, u, [sill, spring], 0.30, 0.14, [-0.50, 0.03]);
        hang_bell(y, c.at(u, spring - 0.30, -0.24), turn, 0.22);
    }
    // a small gable over the bells
    let tri = [v2(-0.10, top), v2(w + 0.10, top), v2(w * 0.5, top + 0.62)];
    y.m.once(c.bend(plate(&tri, -0.48, 0.0, 0.012)), PALE);
    let mut p = ledge(0.13, 0.16, 0.62);
    p.iter_mut().for_each(|q| q.y -= 0.02);
    y.path(&[c.at(-0.20, top - 0.04, 0.0), c.at(w * 0.5, top + 0.64, 0.0), c.at(w + 0.20, top - 0.04, 0.0)], &p, 0.9, PALE);
    finial(&mut y.m, c.at(w * 0.5, top + 0.74, -0.24), 0.95, Finial::Cross, Stuff::WroughtIron);
}

/// A bell on a wooden yoke, its top at `at`.
fn hang_bell(y: &mut Site, at: DVec3, turn: DMat3, r: f64) {
    let id = y.m.shape(bell(r), Stuff::Bronze);
    y.m.place(id, at - DVec3::Y * r * 1.5, turn, DVec3::ONE);
    let id = y.m.shape(block(v3(-0.31, -0.05, -0.05), v3(0.31, 0.07, 0.05), 0.012), Stuff::Timber);
    y.m.place(id, at, turn, DVec3::ONE);
}

fn white_top(y: &mut Site, s: &ChapelSpec) {
    let (hw, hd, high) = (s.wide * 0.5, s.deep * 0.5, s.high);
    y.m.tint = WHITE;
    // a soft roll along the head of the walls
    let ring = [v3(-hw, high, hd), v3(hw, high, hd), v3(hw, high, -hd), v3(-hw, high, -hd)];
    let roll: Vec<DVec2> = (0..=8).map(|i| { let a = -FRAC_PI_2 + PI * f64::from(i) / 8.0; v2(0.02 + 0.09 * a.cos(), 0.02 + 0.11 * a.sin()) }).chain([v2(-0.45, 0.13), v2(-0.45, -0.09)]).collect();
    y.m.once(outward(sweep(&roll, &ring, DVec3::Y, true)), Stuff::Stucco);
    // the barrel over the nave
    let rise = hw * 0.62;
    let n = 18;
    let at = |i: usize, z: f64| { let a = PI * i as f64 / n as f64; v3(a.cos() * (hw - 0.10), high + 0.05 + a.sin() * rise, z) };
    let mut vault = PieceMesh::default();
    for i in 0..n {
        for k in 0..6 {
            let z = [k, k + 1].map(|k| hd - 0.12 - (s.deep - 0.24) * f64::from(k) / 6.0);
            face_marked(&mut vault, &[at(i, z[0]), at(i, z[1]), at(i + 1, z[1]), at(i + 1, z[0])], 0.3);
        }
    }
    for (z, flip) in [(hd - 0.12, false), (-hd + 0.12, true)] {
        let mut p: Vec<DVec3> = (0..=n).map(|i| at(i, z)).collect();
        if flip {
            p.reverse();
        }
        face_marked(&mut vault, &p, 0.3);
    }
    y.m.once(vault, Stuff::Stucco);
    // buttresses that lean on the sides, as in all these villages
    for e in [-1.0, 1.0] {
        for z in [-hd + 0.45, 0.0, hd - 0.45] {
            let p = [v2(-0.05, -s.sunk), v2(0.62, -s.sunk), v2(0.55, 0.4), v2(0.34, 2.5), v2(0.20, 3.3), v2(0.06, 3.62), v2(-0.05, 3.64)];
            let c = side(v3(e * hw, 0.0, z), e * FRAC_PI_2, 0.28);
            y.m.once(outward(sweep(&p, &[c.at(0.0, 0.0, 0.0), c.at(0.56, 0.0, 0.0)], DVec3::Y, false)), Stuff::Stucco);
        }
    }

    // the drum, eight small arches in it, and the blue dome
    let foot = v3(0.0, high + rise - 0.55, 0.35);
    let (r, h) = (1.62, 1.95);
    let pts: Vec<DVec3> = (0..8).map(|k| { let a = -PI / 8.0 + TAU * f64::from(k) / 8.0; foot + v3(a.sin(), 0.0, a.cos()) * r }).collect();
    for c in &ring_cells(&pts) {
        let w = c.width();
        plaster(y, c, [0.0, w], [0.0, h], Some(&hole(w * 0.5, 0.78, 0.38, 0.92)), WHITE);
        glass(y, c, w * 0.5, [0.78, 1.51], 0.19);
    }
    y.m.tint = WHITE;
    let up: Vec<DVec3> = pts.iter().map(|p| *p + DVec3::Y * h).collect();
    y.m.once(outward(sweep(&roll, &up, DVec3::Y, true)), Stuff::Stucco);
    let spring = foot + DVec3::Y * (h + 0.10);
    y.m.tint = BLUE;
    y.m.once(bowl(spring, r * 0.97, r * 1.06, [0.0, TAU], 0.0), Stuff::Stucco);
    for k in 0..8 {
        let a = TAU * f64::from(k) / 8.0 + PI / 8.0;
        let line: Vec<DVec3> = (0..=9).map(|i| { let t = FRAC_PI_2 * f64::from(i) / 9.0 * 0.96; spring + v3(a.sin() * r * 0.97 * t.cos(), r * 1.06 * t.sin(), a.cos() * r * 0.97 * t.cos()) }).collect();
        y.m.once(tube(&line, 0.045, 7), Stuff::Stucco);
    }
    y.m.tint = WHITE;
    let tip = spring + DVec3::Y * (r * 1.06 - 0.04);
    y.m.once(lathe(&[v2(0.20, 0.0), v2(0.20, 0.16), v2(0.25, 0.20), v2(0.22, 0.28), v2(0.10, 0.36), v2(0.0, 0.38)], tip, 16), Stuff::Stucco);
    y.m.tint = 0.0;
    finial(&mut y.m, tip + DVec3::Y * 0.34, 0.85, Finial::Cross, Stuff::WroughtIron);

    // the bell wall: arches of plaster, one fewer in each row
    let turn = DMat3::IDENTITY;
    let unit = 0.86;
    let n = s.bells.clamp(1, 3);
    let (lower, base) = (if n > 1 { n - 1 } else { 1 }, high + 0.10);
    let rows: &[u32] = if n > 1 { &[lower, 1] } else { &[1] };
    let mut h = base;
    for (k, &count) in rows.iter().enumerate() {
        let wide = unit * f64::from(count) + 0.34;
        let tall = if k == 0 { 1.62 + if n > 1 { 0.0 } else { 0.3 } } else { 1.42 };
        let c = cell(v3(-wide * 0.5, 0.0, hd - 0.04), v3(wide * 0.5, 0.0, hd - 0.04));
        let deep = 0.42;
        for i in 0..count {
            let x0 = if i == 0 { 0.0 } else { 0.17 + unit * f64::from(i) };
            let x1 = if i + 1 == count { wide } else { 0.17 + unit * f64::from(i + 1) };
            let u = 0.17 + unit * (f64::from(i) + 0.5);
            let foot = if k == 0 { 0.52 } else { 0.22 };
            y.m.tint = WHITE;
            y.m.once(c.bend(wall_panel([x0, x1], [h, h + tall], deep, Some(&hole(u, h + foot, 0.54, tall - foot - 0.22)), true)), Stuff::Stucco);
            y.m.tint = 0.0;
            hang_bell(y, c.at(u, h + tall - 0.52, -deep * 0.5), turn, 0.19);
        }
        y.m.tint = WHITE;
        h += tall;
        let lid = [v3(-wide * 0.5, h, hd - 0.04), v3(wide * 0.5, h, hd - 0.04), v3(wide * 0.5, h, hd - 0.46), v3(-wide * 0.5, h, hd - 0.46)];
        let slab: Vec<DVec2> = roll.iter().map(|q| v2(q.x.max(-0.21), q.y * 0.7)).collect();
        y.m.once(outward(sweep(&slab, &lid, DVec3::Y, true)), Stuff::Stucco);
        h += 0.07;
    }
    y.m.tint = 0.0;
    finial(&mut y.m, v3(0.0, h - 0.03, hd - 0.25), 0.75, Finial::Cross, Stuff::WroughtIron);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_chapels_keep_to_their_plot() {
        for white in [false, true] {
            let s = ChapelSpec::new(white);
            let c = chapel(&s);
            let (lo, hi) = c.model.bounds().unwrap();
            assert!(lo.y > -3.1 && (9.0..14.0).contains(&hi.y), "{lo} {hi}");
            assert!(lo.x > -3.7 && hi.x < 3.7 && lo.z > -6.9 && hi.z < 6.6, "{lo} {hi}");
            assert_eq!(c.roofs.is_empty(), white);
            assert!(c.roofs.iter().all(|r| (r[1] - r[0]).cross(r[2] - r[0]).y > 0.0));
        }
    }
}
