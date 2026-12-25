// SPDX-License-Identifier: MPL-2.0
//! The church over the harbour: pale stone in even courses with thin bands of green stone, a
//! doorway of three stepped arches, a gallery and a rose window over it, rows of little arches
//! under every eave, and glazed scale tiles on the dome and on the bell tower's spire.
//!
//! The paving is height 0, the front looks along +z.

use crate::bake::{Baked, Care, bake_with};
use crate::house::{self, TOUCHES, block, face_marked, roof_slab};
use crate::sculpt::{dolphin, v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_openings::{OpeningHead, inset_outline};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{TrimPart, cornice_profile, join, lathe, panel_door, plate, stone_paths, sweep};
use foreplay_polyamour::dome_kit::{DomeForm, DomeProfile, Finial, LanternSpec, finial, lantern};
use foreplay_polyamour::gothic::{Gap, Kit, Light, Pointed, RoseSpec, cell_turn, order_section, pane, pointed_ring, rose, round_ring, wall_round};
use foreplay_polyamour::handmade_kit::Rng;
use foreplay_polyamour::roman_arch::{Cell, outward, ring_cells};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// The pale stone and the green one of the bands.
pub(crate) const PALE: Stuff = Stuff::Limestone;
pub(crate) const GREEN: Stuff = Stuff::Slate;

/// `edge` of the face of a wall stone. It is always kept, also where its corners lie behind the
/// stone beside it and find no light there.
pub(crate) const SEEN: f32 = 0.31;

/// Tints of glazed tile, darkest first: deep blue, sea, foam, cream.
pub(crate) const GLAZES: [f32; 4] = [0.1, 0.35, 0.6, 0.9];

#[derive(Clone, Debug, PartialEq)]
pub struct ChurchSpec {
    /// How far the foundation goes on under the paving.
    pub sunk: f64,
    /// Bands of green stone.
    pub bands: bool,
    pub dome: bool,
    pub tower: bool,
    /// Petals of the rose window.
    pub petals: u32,
    /// Metres from the paving to the top of the bell tower's spire.
    pub tower_h: f64,
    pub seed: u64,
}

impl Default for ChurchSpec {
    fn default() -> Self {
        Self { sunk: 0.8, bands: true, dome: true, tower: true, petals: 12, tower_h: 33.4, seed: 1 }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Structure {
    pub model: BuildingModel,
    /// Planes of the tiled roofs, eave first, for whoever lays the tiles.
    pub roofs: Vec<Vec<DVec3>>,
    /// Height of the eaves, down from which walls get their streaks.
    pub eave: f64,
}

impl Structure {
    /// The church as one mesh, without what nobody can see.
    #[must_use]
    pub fn baked(&self) -> Baked {
        let mut b = bake_with(&self.model, Care { reach: 1.4, rays: 36, alike: false });
        for p in b.points.iter_mut().filter(|p| p.edge == SEEN) {
            p.open = p.open.max(0.5);
        }
        b.drop_where(|t| t.iter().all(|p| p.edge == TOUCHES) || t.iter().all(|p| p.open < 0.015 && !matches!(p.stuff, Stuff::Glass | Stuff::StainedGlass | Stuff::WroughtIron | Stuff::Bronze)));
        b
    }
}

/// Floor over the paving.
pub const FLOOR: f64 = 0.9;
/// Half the width of the nave, of the front, and of the crossing.
const NAVE: f64 = 5.5;
const FRONT: f64 = 6.2;
const CROSS: f64 = 5.8;
/// Face of the front.
const FACE: f64 = 9.7;
const NAVE_EAVE: f64 = 13.0;
const PITCH: f64 = 0.45;

pub(crate) struct Site {
    pub(crate) m: BuildingModel,
    pub(crate) kit: Kit,
    pub(crate) r: Rng,
    pub(crate) roofs: Vec<Vec<DVec3>>,
    pub(crate) bands: bool,
}

/// A wall to lay: along the cell, up, and what is open.
pub(crate) struct Wall<'a> {
    pub(crate) u: [f64; 2],
    pub(crate) y: [f64; 2],
    pub(crate) gaps: &'a [Gap],
    /// Both ends can be seen.
    pub(crate) ends: bool,
    /// The wall can be seen from behind, and is this thick there.
    pub(crate) back: Option<f64>,
    /// Only what lies under this line: a gable, by its peak and its slope.
    pub(crate) under: Option<(DVec2, f64)>,
}

impl Default for Wall<'_> {
    fn default() -> Self {
        Self { u: [0.0; 2], y: [0.0; 2], gaps: &[], ends: false, back: None, under: None }
    }
}

/// Height of a pale course, and of a green one.
const COURSE: f64 = 0.44;
const BAND: f64 = 0.24;

/// The part of a convex outline on the lower side of the line through `at` with the normal `n`.
fn clip(p: &[DVec2], at: DVec2, n: DVec2) -> Vec<DVec2> {
    let mut out = Vec::new();
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        let (da, db) = ((a - at).dot(n), (b - at).dot(n));
        if da <= 0.0 {
            out.push(a);
        }
        if (da < 0.0) != (db < 0.0) && da != 0.0 && db != 0.0 {
            out.push(a.lerp(b, da / (da - db)));
        }
    }
    out.dedup_by(|a, b| a.distance(*b) < 0.004);
    while out.len() > 2 && out[0].distance(out[out.len() - 1]) < 0.004 {
        out.pop();
    }
    out
}

/// From where to where an opening breaks a course.
fn reach(g: &Gap, y: [f64; 2]) -> Option<[f64; 2]> {
    let (u, half, low, high) = match *g {
        Gap::Arch { u, sill, spring, arch, d } => (u, arch.span * 0.5 + d, sill, spring + arch.rise(d)),
        Gap::Round { u, y, r } => (u, r, y - r, y + r),
        Gap::Box { u, y } => ((u[0] + u[1]) * 0.5, (u[1] - u[0]) * 0.5, y[0], y[1]),
    };
    (low < y[1] - 1e-6 && high > y[0] + 1e-6).then_some([u - half, u + half])
}

fn area(p: &[DVec2]) -> f64 {
    (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f64>() * 0.5
}

/// A cut stone with worn edges. `shows` says of every side whether it can be seen.
pub(crate) fn ashlar(p: &[DVec2], z: [f64; 2], wear: f64, back: bool, shows: impl Fn(DVec2) -> bool) -> PieceMesh {
    let mut m = PieceMesh::default();
    let small = inset_outline(p, wear);
    if area(&small) < 0.002 {
        return m;
    }
    face_marked(&mut m, &small.iter().map(|q| q.extend(z[1])).collect::<Vec<_>>(), SEEN);
    let n = p.len();
    for i in 0..n {
        let j = (i + 1) % n;
        let mark = if shows((p[i] + p[j]) * 0.5) { 0.3 } else { TOUCHES };
        face_marked(&mut m, &[p[i].extend(z[1] - wear), p[j].extend(z[1] - wear), small[j].extend(z[1]), small[i].extend(z[1])], 0.3);
        face_marked(&mut m, &[p[i].extend(z[0]), p[j].extend(z[0]), p[j].extend(z[1] - wear), p[i].extend(z[1] - wear)], mark);
    }
    face_marked(&mut m, &p.iter().rev().map(|q| q.extend(z[0])).collect::<Vec<_>>(), if back { 0.3 } else { TOUCHES });
    m
}

pub(crate) fn cell(a: DVec3, b: DVec3) -> Cell {
    Cell::flat(a, b)
}

/// A wall `half` to both sides of `mid`, looking along `yaw`; `u` runs from 0 to twice `half`.
pub(crate) fn side(mid: DVec3, yaw: f64, half: f64) -> Cell {
    let x = DMat3::from_rotation_y(yaw) * DVec3::X * half;
    cell(mid - x, mid + x)
}

pub(crate) fn round_arch(u: f64, sill: f64, spring: f64, half: f64, ring: f64) -> Gap {
    Gap::Arch { u, sill, spring, arch: Pointed::new(half * 2.0, 0.5), d: ring }
}

impl Site {
    pub(crate) fn new(seed: u64, bands: bool) -> Self {
        let mut m = BuildingModel::default();
        let mut kit = Kit::new(&mut m, PALE);
        // many small columns stand far above the eye: plain leaves do
        kit.base = m.shape(lathe(&[v2(1.5, 0.45), v2(1.5, 0.50), v2(1.58, 0.62), v2(1.50, 0.78), v2(1.18, 0.86), v2(1.12, 1.02), v2(1.22, 1.14), v2(1.16, 1.28), v2(1.0, 1.36), v2(1.0, 1.5)], DVec3::ZERO, 14), PALE);
        join_into(&mut m, kit.base, &block(v3(-1.62, 0.0, -1.62), v3(1.62, 0.46, 1.62), 0.05));
        kit.cap = m.shape(capital(), PALE);
        kit.spire = m.shape(spirelet(), PALE);
        Self { m, kit, r: Rng::new(seed), roofs: Vec::new(), bands }
    }

    /// Lays a wall in courses, every sixth one a thin green band. Its face is at z = 0 of the cell.
    pub(crate) fn wall(&mut self, c: &Cell, w: &Wall<'_>) {
        let mut y = w.y[0];
        let mut k = 0usize;
        let thick = w.back.unwrap_or(0.34);
        while y < w.y[1] - 0.02 {
            let green = self.bands && k % 6 == 5;
            let mut top = y + if green { BAND } else { COURSE };
            if w.y[1] - top < 0.12 {
                top = w.y[1];
            }
            // only the outlines are wanted, so they are laid on a flat board
            let mut plan = BuildingModel::default();
            let shift = self.r.next();
            let long = if green { 1.15 } else { 0.82 } * (0.88 + 0.24 * shift);
            let flat = cell(DVec3::ZERO, DVec3::X);
            // only beside an opening does a course follow it
            let mut from = w.u[0];
            let mut near: Vec<([f64; 2], &Gap)> = w.gaps.iter().filter_map(|g| reach(g, [y, top]).map(|r| (r, g))).collect();
            near.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
            for (i, &(r, g)) in near.iter().enumerate() {
                let to = (r[0] - 0.30 - 0.35 * shift).max(from);
                if to - from > 0.45 {
                    wall_round(&mut plan, &flat, [from, to], [y, top], [0.0, 0.1], v2(long, 1.0), &[], 0.0, PALE);
                    from = to;
                }
                let end = (r[1] + 0.30 + 0.35 * (1.0 - shift)).min(w.u[1]);
                // two openings side by side share the pier between them
                let end = match near.get(i + 1) {
                    Some((next, _)) => end.min((r[1] + next[0]) * 0.5),
                    None if w.u[1] - end < 0.45 => w.u[1],
                    None => end,
                };
                wall_round(&mut plan, &flat, [from, end], [y, top], [0.0, 0.1], v2(long, 1.0), std::slice::from_ref(g), 0.0, PALE);
                from = end;
            }
            if w.u[1] - from > 0.01 {
                wall_round(&mut plan, &flat, [from, w.u[1]], [y, top], [0.0, 0.1], v2(long, 1.0), &[], 0.0, PALE);
            }
            for q in &plan.pieces {
                let at = v2(f64::from(q.m[0][3]), f64::from(q.m[1][3]));
                let mesh = &plan.shapes[q.shape as usize].lods[0].mesh;
                let mut p: Vec<DVec2> = mesh.vertices.iter().filter(|v| v.normal[2] > 0.9).map(|v| v2(f64::from(v.pos[0]), f64::from(v.pos[1])) + at).collect();
                if let Some((peak, slope)) = w.under {
                    for e in [-1.0, 1.0] {
                        p = clip(&p, peak, v2(e * slope, 1.0));
                    }
                }
                if p.len() < 3 || area(&p) < 0.004 {
                    continue;
                }
                let proud = if green { -0.008 } else { self.r.pm(0.007) };
                let ends = |x: DVec2| w.ends && ((x.x - w.u[0]).abs() < 0.01 || (x.x - w.u[1]).abs() < 0.01 || (x.y - w.y[1]).abs() < 0.01);
                let s = ashlar(&p, [-thick, proud], 0.013, w.back.is_some(), ends);
                self.m.once(c.bend(s), if green { GREEN } else { PALE });
            }
            y = top;
            k += 1;
        }
    }

    /// Wedge stones round an arch, pale and green in turn, and long and short stones down its sides.
    pub(crate) fn arch(&mut self, c: &Cell, u: f64, [sill, spring]: [f64; 2], half: f64, ring: f64, z: [f64; 2]) {
        let n = ((PI * (half + ring * 0.5) / 0.30).round() as usize | 1).max(5);
        for i in 0..n {
            let a = [i, i + 1].map(|k| PI * k as f64 / n as f64);
            let mut p: Vec<DVec2> = Vec::new();
            let at = |a: f64, r: f64| v2(u + a.cos() * r, spring + a.sin() * r);
            p.extend((0..=2).map(|k| at(a[0] + (a[1] - a[0]) * f64::from(k) / 2.0, half + ring)));
            p.extend((0..=2).rev().map(|k| at(a[0] + (a[1] - a[0]) * f64::from(k) / 2.0, half)));
            let green = self.bands && i % 2 == 1;
            let s = ashlar(&p, z, 0.012, false, |_| true);
            self.m.once(c.bend(s), if green { GREEN } else { PALE });
        }
        let k = ((spring - sill) / 0.46).round().max(1.0) as usize;
        for i in 0..k {
            let y = [i, i + 1].map(|j| sill + (spring - sill) * j as f64 / k as f64);
            for e in [-1.0, 1.0] {
                let (a, b) = (u + e * half, u + e * (half + ring));
                let (a, b) = (a.min(b), a.max(b));
                let s = ashlar(&[v2(a, y[0]), v2(b, y[0]), v2(b, y[1]), v2(a, y[1])], z, 0.012, false, |_| true);
                self.m.once(c.bend(s), PALE);
            }
        }
    }

    /// A round-headed window: stone round it, a sloping sill, an iron grid and glass.
    pub(crate) fn window(&mut self, c: &Cell, u: f64, y: [f64; 2], half: f64, ring: f64) {
        self.arch(c, u, y, half, ring, [-0.62, 0.035]);
        let sill = [v2(-0.60, 0.10), v2(-0.60, -0.16), v2(0.02, -0.16), v2(0.055, -0.13), v2(0.055, -0.07), v2(0.03, -0.05)];
        let x = [u - half - ring * 0.8, u + half + ring * 0.8];
        self.run(c, x, y[0], &sill, 9.0, PALE);
        let light = Light::Lancet { x: u, sill: y[0], spring: y[1], arch: Pointed::new(half * 2.0, 0.5) };
        self.m.once(c.bend(pane(&light, -0.44)), Stuff::Glass);
        let mut iron = PieceMesh::default();
        let tall = y[1] + half - y[0];
        for i in 1..(tall / 0.42).round() as usize {
            let h = y[0] + tall * i as f64 / (tall / 0.42).round();
            let w = if h > y[1] { (half * half - (h - y[1]).powi(2)).max(0.0).sqrt() } else { half };
            join(&mut iron, &block(v3(u - w, h - 0.011, -0.42), v3(u + w, h + 0.011, -0.398), 0.004));
        }
        let bars = (half / 0.21).round().max(1.0) as i32;
        for i in 1 - bars..bars {
            let x = half * f64::from(i) / f64::from(bars);
            let top = y[1] + (half * half - x * x).sqrt();
            join(&mut iron, &block(v3(u + x - 0.011, y[0], -0.40), v3(u + x + 0.011, top, -0.378), 0.004));
        }
        self.m.once(c.bend(iron), Stuff::WroughtIron);
    }

    /// A moulding along a cell from `x[0]` to `x[1]`, in stones of `long`. The profile is out and up.
    pub(crate) fn run(&mut self, c: &Cell, x: [f64; 2], y: f64, profile: &[DVec2], long: f64, stuff: Stuff) {
        self.path(&[c.at(x[0], y, 0.0), c.at(x[1], y, 0.0)], profile, long, stuff);
    }
    pub(crate) fn path(&mut self, line: &[DVec3], profile: &[DVec2], long: f64, stuff: Stuff) {
        for p in stone_paths(line, long, 0.003) {
            self.m.once(outward(sweep(profile, &p, DVec3::Y, false)), stuff);
        }
    }

    /// A row of little round arches on corbels, hung under an eave: from `x[0]` to `x[1]` with the
    /// tops at `top`, which can climb.
    pub(crate) fn arches(&mut self, c: &Cell, x: [f64; 2], top: impl Fn(f64) -> f64, z: f64) {
        let n = ((x[1] - x[0]) / 0.62).round().max(1.0);
        let w = (x[1] - x[0]) / n;
        let (r, h) = (w * 0.36, w * 0.36 + 0.34);
        // the head follows the slope of what lies on it
        let plan = |from: f64, to: f64| {
            let mut p = vec![v2(-w * 0.5, -h), v2(-r, -h)];
            p.extend((1..=8).map(|i| { let a = PI * (1.0 - f64::from(i) / 9.0); v2(a.cos() * r, -h + 0.03 + a.sin() * r) }));
            p.extend([v2(r, -h), v2(w * 0.5, -h), v2(w * 0.5, to), v2(-w * 0.5, from)]);
            plate(&p, -0.02, z, 0.010)
        };
        let mut arch = None;
        // a corbel with a rolled foot
        let mut foot = vec![v2(0.0, -0.20), v2(0.05, -0.20)];
        foot.extend((0..=5).map(|i| { let a = -FRAC_PI_2 + FRAC_PI_2 * f64::from(i) / 5.0; v2(0.04 + (z - 0.01) * a.cos(), -0.10 + 0.10 * a.sin()) }));
        foot.extend([v2(z + 0.03, 0.0), v2(0.0, 0.0)]);
        let corbel = {
            let half = (w * 0.5 - r) * 0.92;
            self.m.shape(outward(sweep(&foot, &[v3(-half, 0.0, 0.0), v3(half, 0.0, 0.0)], DVec3::Y, false)), PALE)
        };
        let yaw = c.yaw();
        for i in 0..n as usize {
            let u = x[0] + w * (i as f64 + 0.5);
            let y = top(u);
            let ends = [top(u - w * 0.5) - y, top(u + w * 0.5) - y];
            let id = match arch {
                Some((e, id)) if e == ends => id,
                _ => self.m.shape(plan(ends[0], ends[1]), PALE),
            };
            arch = Some((ends, id));
            self.m.stand(id, c.at(u, y, 0.0), yaw);
            self.m.stand(corbel, c.at(u - w * 0.5, y - h, 0.0), yaw);
        }
        self.m.stand(corbel, c.at(x[1], top(x[1] - w * 0.5) - h, 0.0), yaw);
    }

    /// A flat strip of stones that runs up a wall, out by `z`.
    pub(crate) fn strip(&mut self, c: &Cell, x: [f64; 2], y: [f64; 2], z: f64) {
        let c = c.moved(-z, 0.0);
        // the outer corners show the thickness of the strip
        self.wall(&c, &Wall { u: x, y, ends: true, ..Wall::default() });
    }

    /// Slab, eave and ridge of a roof plane; the tiles are left to the level.
    pub(crate) fn slope(&mut self, p: Vec<DVec3>) {
        self.m.tint = 0.0;
        self.m.once(roof_slab(&p, 0.12), Stuff::Terracotta);
        self.roofs.push(p);
    }
    pub(crate) fn ridge(&mut self, a: DVec3, b: DVec3) {
        for m in house::ridge_tiles(a, b, 0.13, &mut self.r) {
            self.m.tint = 0.5 + self.r.pm(0.4) as f32;
            self.m.once(m, Stuff::Terracotta);
        }
        self.m.tint = 0.0;
    }

    /// Glazed scale tiles over a dome or a spire, in chevrons of four glazes.
    pub(crate) fn scales(&mut self, mid: DVec3, form: &DomeForm, size: f64, zig: f64) {
        // a tile 1 wide and 1.5 long with a round foot, hung at its head at the origin
        let mut o = vec![v2(0.5, 0.0), v2(-0.5, 0.0)];
        o.extend((0..=5).map(|i| { let a = PI + PI * f64::from(i) / 5.0; v2(0.5 * a.cos(), -1.0 + 0.5 * a.sin()) }));
        let tile = self.m.shape(plate(&o, 0.0, 0.085, 0.035), Stuff::GlazedTile);
        // walk up the line of the dome in even steps
        let mut t = 0.0;
        let mut row = 0usize;
        let step = size * 0.78;
        while t < 0.985 {
            let here = form.line(t);
            let mut next = t;
            while next < 1.0 && form.line(next).distance(here) < step {
                next += 0.002;
            }
            let top = next.min(1.0);
            let sides = form.sides.max(1);
            let per = ((TAU * here.x / size / f64::from(sides)).round() as usize).max(1);
            let count = per * sides as usize;
            for i in 0..count {
                let shift = if form.sides < 3 { 0.5 * (row % 2) as f64 } else if row % 2 == 0 { 0.5 } else { 0.0 };
                let a = form.turn + TAU * (i as f64 + shift) / count as f64;
                let (p, n) = (form.point(a, top, 0.012), form.normal(a + 1e-6, top));
                let foot = form.point(a, t, 0.030);
                let up = (p - foot).normalize_or(DVec3::Y);
                let x = up.cross(n).normalize_or(DVec3::X);
                let z = x.cross(up);
                // zigzag, eight points round the dome
                let turn = (i as f64 + shift) / count as f64 * 8.0;
                let wave = (turn.fract() - 0.5).abs() * 2.0;
                let k = ((row as f64 + wave * zig) / 2.0).floor() as usize % 6;
                self.m.tint = GLAZES[[0, 1, 1, 3, 2, 3][k]];
                let wide = TAU * here.x / count as f64 * if form.sides > 2 { DomeForm::flat(form.sides, form.turn, a) } else { 1.0 };
                self.m.place(tile, mid + p, DMat3::from_cols(x, up, z), v3(wide * 0.985, p.distance(foot) * 0.96, size));
            }
            t = next;
            row += 1;
        }
        self.m.tint = 0.0;
        // what the tiles hang on
        let line: Vec<DVec2> = (0..=24).map(|i| form.line(f64::from(i) / 24.0) * v2(0.985, 0.995)).collect();
        let n = if form.sides > 2 { form.sides as usize } else { 40 };
        let mut under = PieceMesh::default();
        for w in line.windows(2) {
            for i in 0..n {
                let at = |i: usize, q: DVec2| { let a = form.turn + TAU * i as f64 / n as f64; mid + v3(a.sin() * q.x, q.y, a.cos() * q.x) };
                face_marked(&mut under, &[at(i, w[0]), at(i + 1, w[0]), at(i + 1, w[1]), at(i, w[1])], 0.3);
            }
        }
        self.m.once(under, Stuff::Mortar);
    }

    /// Round stone bars over the corners of an eight-sided dome.
    pub(crate) fn ribs(&mut self, mid: DVec3, form: &DomeForm, r: f64) {
        for k in 0..form.sides {
            let a = form.turn + TAU * f64::from(k) / f64::from(form.sides);
            for j in 0..6 {
                let line: Vec<DVec3> = (0..=5).map(|i| mid + form.point(a, (f64::from(j) + f64::from(i) / 5.0) / 6.0 * 0.985, 0.02)).collect();
                self.m.once(foreplay_polyamour::building_trim::tube(&line, r * (1.0 - 0.07 * f64::from(j)), 8), PALE);
            }
        }
    }
}

fn join_into(m: &mut BuildingModel, shape: u32, more: &PieceMesh) {
    join(&mut m.shapes[shape as usize].lods[0].mesh, more);
}

/// Capital for a shaft of radius 1, 2.2 high: a bell with eight leaves that curl over, four of
/// them longer and under the corners of a square slab.
fn capital() -> PieceMesh {
    let mut m = lathe(&[v2(1.0, 0.0), v2(1.14, 0.05), v2(1.14, 0.16), v2(1.0, 0.22), v2(1.04, 0.9), v2(1.22, 1.45), v2(1.44, 1.78)], DVec3::ZERO, 14);
    join(&mut m, &block(v3(-1.72, 1.76, -1.72), v3(1.72, 2.2, 1.72), 0.09));
    for k in 0..8 {
        let a = PI * f64::from(k) / 4.0 + PI / 4.0;
        let long = k % 2 == 0;
        let (out, up) = if long { (2.18, 1.72) } else { (1.62, 1.12) };
        // the middle of the leaf, half its width, along its length
        let line = [(1.02, 0.24, 0.40), (1.12, up * 0.45, 0.50), (1.22 + 0.2 * (out - 1.2), up * 0.78, 0.42), (out - 0.12, up, 0.26), (out, up - 0.16, 0.17), (out - 0.10, up - 0.30, 0.05)];
        let t = DMat3::from_rotation_y(a);
        let row = |q: (f64, f64, f64), lift: f64| [-1.0, 0.0, 1.0].map(|e| t * v3(e * q.2, q.1, q.0 + lift - e.abs() * 0.10));
        for w in line.windows(2) {
            let (p, q) = (row(w[0], 0.06), row(w[1], 0.06));
            let (b, c) = (row(w[0], -0.05), row(w[1], -0.05));
            for i in 0..2 {
                face_marked(&mut m, &[p[i], p[i + 1], q[i + 1], q[i]], 0.3);
            }
            if w[1].0 > 1.35 {
                face_marked(&mut m, &[b[2], b[0], c[0], c[2]], 0.3);
            }
        }
    }
    m
}

/// Eight-sided spire 1 high on a radius of 0.2, with two rolls and a knob.
fn spirelet() -> PieceMesh {
    let mut m = lathe(&[v2(0.21, 0.0), v2(0.21, 0.04), v2(0.17, 0.07), v2(0.11, 0.42), v2(0.135, 0.445), v2(0.10, 0.47), v2(0.045, 0.82), v2(0.065, 0.84), v2(0.04, 0.86)], DVec3::ZERO, 8);
    let ball: Vec<DVec2> = (0..=6).map(|i| { let a = -FRAC_PI_2 * 0.8 + PI * 0.9 * f64::from(i) / 6.0; v2(0.075 * a.cos().max(0.0), 0.93 + 0.07 * a.sin()) }).collect();
    join(&mut m, &lathe(&ball, DVec3::ZERO, 10));
    m
}

/// Points of a half circle round `mid`, from +x over -z to -x.
pub(crate) fn half_round(mid: DVec3, r: f64, n: usize) -> Vec<DVec3> {
    (0..=n).map(|i| { let a = PI * i as f64 / n as f64; mid + v3(a.cos(), 0.0, -a.sin()) * r }).collect()
}

/// Little cornice: a roll, a hollow and a square edge.
pub(crate) fn ledge(out: f64, h: f64, back: f64) -> Vec<DVec2> {
    let mut p = vec![v2(-back, 0.0), v2(out * 0.10, 0.0)];
    p.extend((0..=4).map(|i| { let a = -FRAC_PI_2 + PI * f64::from(i) / 4.0; v2(out * (0.14 + 0.16 * a.cos()), h * (0.16 + 0.13 * a.sin())) }));
    p.extend((0..=4).map(|i| { let a = FRAC_PI_2 * f64::from(i) / 4.0; v2(out * (0.92 - 0.72 * a.cos()), h * (0.34 + 0.32 * a.sin())) }));
    p.extend([v2(out, h * 0.70), v2(out, h * 0.90), v2(out * 0.94, h), v2(-back, h)]);
    p
}

pub(crate) fn top_cornice(out: f64, h: f64) -> Vec<DVec2> {
    let mut p = cornice_profile(out, h);
    p.extend([v2(-0.25, h), v2(-0.25, 0.0)]);
    p
}

/// Builds the church.
#[must_use]
pub fn church(s: &ChurchSpec) -> Structure {
    let mut y = Site::new(s.seed ^ 0xC4_0C4, s.bands);
    podium(&mut y, s);
    front(&mut y, s);
    nave(&mut y);
    crossing(&mut y, s);
    apse(&mut y);
    if s.tower {
        tower(&mut y, s);
    }
    Structure { model: y.m, roofs: y.roofs, eave: NAVE_EAVE }
}

fn podium(y: &mut Site, s: &ChurchSpec) {
    // walked anticlockwise from the left corner of the front
    let mut p = vec![v3(-6.4, 0.0, 9.8), v3(6.4, 0.0, 9.8), v3(6.4, 0.0, -2.4), v3(10.6, 0.0, -2.4), v3(10.6, 0.0, -9.6)];
    p.extend(half_round(v3(0.0, 0.0, -9.6), 4.85, 9));
    p.extend([v3(-10.6, 0.0, -9.6), v3(-10.6, 0.0, -2.4), v3(-6.4, 0.0, -2.4)]);
    for c in ring_cells(&p) {
        y.wall(&c, &Wall { u: [0.0, c.width()], y: [-s.sunk, FLOOR - 0.20], ..Wall::default() });
    }
    let edge = [v2(-1.05, 0.0), v2(0.02, 0.0), v2(0.09, 0.03), v2(0.12, 0.08), v2(0.10, 0.14), v2(0.05, 0.17), v2(0.03, 0.20), v2(-1.05, 0.20)];
    // the moulding goes round in legs, each cut into stones
    let up: Vec<DVec3> = p.iter().map(|q| *q + DVec3::Y * (FLOOR - 0.20)).collect();
    y.m.once(outward(sweep(&edge, &up, DVec3::Y, true)), PALE);
    // five steps between two low walls
    for k in 0..5 {
        let z = 9.8 + 0.42 * f64::from(k);
        let top = FLOOR - 0.18 * f64::from(k + 1);
        let n = 5;
        let shift = if k % 2 == 0 { 0.0 } else { 0.5 };
        let mut x = -4.6;
        for i in 0..=n {
            let to = (-4.6 + 9.2 * (f64::from(i) + 1.0 - shift) / f64::from(n)).min(4.6);
            if to - x > 0.1 {
                let sag = y.r.pm(0.006);
                y.m.once(block(v3(x + 0.002, -s.sunk, z - 0.05), v3(to - 0.002, top + sag, z + 0.44), 0.022), PALE);
            }
            x = to;
        }
    }
    for e in [-1.0f64, 1.0] {
        let (a, b) = (e * 4.62, e * 5.24);
        let (a, b) = (a.min(b), a.max(b));
        y.m.once(block(v3(a, -s.sunk, 9.75), v3(b, FLOOR - 0.03, 12.0), 0.02), PALE);
        y.m.once(block(v3(a - 0.05, FLOOR - 0.03, 9.75), v3(b + 0.05, FLOOR + 0.15, 12.06), 0.035), PALE);
        // a ball on the end, as sailors' churches have them
        let ball: Vec<DVec2> = (0..=14).map(|i| { let a = -FRAC_PI_2 + PI * f64::from(i) / 14.0; v2(a.cos() * 0.24, 0.40 + a.sin() * 0.24) }).collect();
        let mut line = vec![v2(0.22, 0.0), v2(0.22, 0.05), v2(0.13, 0.09), v2(0.11, 0.16), v2(0.15, 0.19)];
        line.extend(ball.into_iter().skip(4));
        y.m.once(lathe(&line, v3((a + b) * 0.5, FLOOR + 0.15, 11.72), 24), PALE);
    }
}

fn front(y: &mut Site, s: &ChurchSpec) {
    let c = cell(v3(-FRONT, 0.0, FACE), v3(FRONT, 0.0, FACE));
    let mid = FRONT;
    let peak = v2(mid, 18.25);
    let slope = 0.74;
    let eave = peak.y - FRONT * slope;
    let (door, step, orders) = (1.18, 0.30, 3);
    let lintel = FLOOR + 3.35;
    let wide = door + step * f64::from(orders);
    let (rose_y, rose_r) = (11.15, 1.62);
    let gallery = [7.35, 8.75];
    let gaps = [
        round_arch(mid, FLOOR, lintel, wide, 0.0),
        Gap::Box { u: [mid - 2.94, mid + 2.94], y: gallery },
        Gap::Round { u: mid, y: rose_y, r: rose_r + 0.30 },
        Gap::Round { u: mid, y: 14.9, r: 0.62 },
    ];
    y.wall(&c, &Wall { u: [0.0, 2.0 * FRONT], y: [FLOOR, peak.y], gaps: &gaps, ends: false, back: None, under: Some((peak, slope)) });
    // the sides and the back of the front, where it stands before and above the nave
    for e in [-1.0, 1.0] {
        let k = side(v3(e * FRONT, 0.0, 9.0), e * FRAC_PI_2, 0.7);
        y.wall(&k, &Wall { u: [0.0, 1.4], y: [FLOOR, eave], ..Wall::default() });
    }
    let back = side(v3(0.0, 0.0, 9.0), PI, FRONT);
    y.wall(&back, &Wall { u: [0.0, 2.0 * FRONT], y: [NAVE_EAVE - 0.6, peak.y], under: Some((peak, slope)), ..Wall::default() });
    let rear = side(v3(0.0, 0.0, 8.3), PI, FRONT);
    for x in [[0.0, FRONT - NAVE], [FRONT + NAVE, 2.0 * FRONT]] {
        y.wall(&rear, &Wall { u: x, y: [FLOOR, eave], ..Wall::default() });
    }

    // the doorway: three stepped arches on columns
    let turn = cell_turn(&c);
    let deep = 0.30;
    for k in 0..orders {
        let h = door + step * f64::from(orders - 1 - k);
        let z1 = 0.03 - deep * f64::from(k);
        let arch = Pointed::new(2.0 * h, 0.5);
        let stuff = if y.bands && k == 1 { GREEN } else { PALE };
        pointed_ring(&mut y.m, &c, mid, lintel, &arch, &order_section(step + 0.10, [z1 - deep - 0.05, z1]), 9, stuff);
        for e in [-1.0, 1.0] {
            for i in 0..7 {
                let (a, b) = (FLOOR + 0.5 * f64::from(i) * (lintel - FLOOR) / 3.5, FLOOR + 0.5 * f64::from(i + 1) * (lintel - FLOOR) / 3.5);
                let grow = if i == 0 { 0.03 } else { 0.0 };
                let (x0, x1) = (h - grow, h + step + 0.10);
                let (x0, x1) = if e > 0.0 { (mid + x0, mid + x1) } else { (mid - x1, mid - x0) };
                let stuff = if y.bands && i % 2 == 1 { GREEN } else { PALE };
                y.m.once(c.bend(block(v3(x0, a, z1 - deep - 0.05), v3(x1, b - 0.002, z1 - 0.02 + grow), 0.012)), stuff);
            }
            let r = 0.082;
            let foot = c.at(mid + e * (h + 0.02), FLOOR, z1 + 0.055);
            y.kit.block(&mut y.m, foot, v3(0.27, 0.42, 0.27), turn);
            y.kit.colonnette(&mut y.m, foot + DVec3::Y * 0.42, r, lintel - FLOOR - 0.42, turn);
        }
    }
    // a hood over it all
    let hood: Vec<DVec2> = vec![v2(0.0, -0.05), v2(0.0, 0.10), v2(0.05, 0.15), v2(0.09, 0.15), v2(0.15, 0.08), v2(0.19, 0.06), v2(0.19, -0.05)];
    pointed_ring(&mut y.m, &c, mid, lintel, &Pointed::new(2.0 * wide + 0.02, 0.5), &hood, 9, PALE);
    // the field over the door: two dolphins and a star
    let z = 0.03 - deep * f64::from(orders) - 0.18;
    let mut field: Vec<DVec2> = (0..=20).map(|i| { let a = PI * f64::from(i) / 20.0; v2(mid + a.cos() * (door + 0.06), lintel + a.sin() * (door + 0.06)) }).collect();
    field.dedup();
    y.m.once(c.bend(plate(&field, z - 0.2, z, 0.0)), PALE);
    y.m.once(c.bend(block(v3(mid - door - 0.08, lintel - 0.36, z - 0.2), v3(mid + door + 0.08, lintel, z + 0.10), 0.014)), PALE);
    let fish = y.m.shape(dolphin(0.030), PALE);
    for e in [-1.0, 1.0] {
        let t = turn * DMat3::from_rotation_y(e * FRAC_PI_2);
        y.m.place(fish, c.at(mid + e * 0.42, lintel + 0.01, z + 0.10), t, v3(1.25, 0.62, 0.72));
    }
    let mut star: Vec<DVec2> = Vec::new();
    for i in 0..16 {
        let a = FRAC_PI_2 + TAU * f64::from(i) / 16.0;
        star.push(v2(mid, lintel + 0.80) + DVec2::from_angle(a) * if i % 2 == 0 { 0.24 } else { 0.095 });
    }
    y.m.once(c.bend(plate(&star, z - 0.01, z + 0.07, 0.022)), PALE);
    // two leaves of old wood
    let high = lintel - 0.36 - FLOOR;
    for e in [-1.0, 1.0] {
        for (part, mesh) in panel_door(door - 0.01, high, OpeningHead::Flat, high - 0.02, 0.0) {
            let (stuff, tint) = match part {
                TrimPart::Glass => (Stuff::Glass, 0.0),
                TrimPart::Brass => (Stuff::Bronze, 0.0),
                TrimPart::Stone => continue,
                TrimPart::Joinery | TrimPart::DoorLeaf => (Stuff::PaintedWood, house::DOOR),
            };
            y.m.tint = tint;
            let id = y.m.shape(mesh, stuff);
            y.m.place(id, c.at(mid + e * door * 0.5, FLOOR, z - 0.02), turn, DVec3::ONE);
        }
    }
    y.m.tint = 0.0;
    y.m.once(c.bend(block(v3(mid - door, FLOOR, z - 0.24), v3(mid + door, lintel, z - 0.20), 0.0)), Stuff::Dark);
    y.m.once(block(v3(-wide, FLOOR - 0.15, FACE - 1.5), v3(wide, FLOOR + 0.02, FACE + 0.10), 0.02), PALE);

    // the gallery: nine little arches on columns before a dark wall
    let (x0, x1) = (mid - 2.94, mid + 2.94);
    let n = 9;
    let w = (x1 - x0) / f64::from(n);
    let spring = gallery[1] - w * 0.40 - 0.10;
    let mut p = vec![v2(-w * 0.5, spring), v2(-w * 0.39, spring)];
    p.extend((1..10).map(|i| { let a = PI * (1.0 - f64::from(i) / 10.0); v2(a.cos() * w * 0.39, spring + a.sin() * w * 0.39) }));
    p.extend([v2(w * 0.39, spring), v2(w * 0.5, spring), v2(w * 0.5, gallery[1]), v2(-w * 0.5, gallery[1])]);
    let arch = y.m.shape(plate(&p, -0.30, 0.02, 0.012), PALE);
    for i in 0..n {
        y.m.place(arch, c.at(x0 + w * (f64::from(i) + 0.5), 0.0, 0.0), turn, DVec3::ONE);
    }
    for i in 0..=n {
        let at = c.at(x0 + w * f64::from(i), gallery[0] + 0.02, -0.14);
        y.kit.colonnette(&mut y.m, at, 0.058, spring - gallery[0] - 0.02, turn);
    }
    let inner = c.moved(0.62, 0.0);
    y.wall(&inner, &Wall { u: [x0 - 0.1, x1 + 0.1], y: [gallery[0] - 0.1, gallery[1] + 0.1], ..Wall::default() });
    y.m.once(c.bend(block(v3(x0 - 0.02, gallery[0] - 0.12, -0.64), v3(x1 + 0.02, gallery[0], 0.0), 0.01)), PALE);
    y.m.once(c.bend(block(v3(x0 - 0.02, gallery[1], -0.64), v3(x1 + 0.02, gallery[1] + 0.12, -0.02), 0.01)), PALE);
    for e in [x0 - 0.13, x1 + 0.01] {
        y.m.once(c.bend(block(v3(e, gallery[0] - 0.1, -0.64), v3(e + 0.12, gallery[1] + 0.1, -0.01), 0.01)), PALE);
    }
    y.run(&c, [x0 - 0.16, x1 + 0.16], gallery[0] - 0.17, &ledge(0.15, 0.17, 0.05), 1.2, PALE);
    y.run(&c, [x0 - 0.16, x1 + 0.16], gallery[1] + 0.02, &ledge(0.15, 0.17, 0.05), 1.2, PALE);

    // the rose
    let bar = 0.11;
    rose(&mut y.m, &c, mid, rose_y, &RoseSpec { radius: rose_r - 0.10, petals: s.petals, rings: 1, z: [-0.52, -0.26], bar, stuff: PALE });
    // a roll on the inner edge, a hollow and a flat outside
    let ring = |a: f64, b: f64, z: [f64; 2]| -> Vec<DVec2> {
        let r = (b - a) * 0.28;
        let mut p = vec![v2(a, z[0]), v2(a, z[1] - 2.4 * r)];
        p.extend((0..=6).map(|i| { let t = PI * (1.0 - 0.9 * f64::from(i) / 6.0); v2(a + r + r * t.cos(), z[1] - r + r * t.sin()) }));
        p.extend([v2(b, z[1] - r * 0.6), v2(b, z[0])]);
        p
    };
    round_ring(&mut y.m, &c, mid, rose_y, 0.0, &ring(rose_r - 0.12, rose_r + 0.03, [-0.60, -0.16]), 24, if y.bands { GREEN } else { PALE });
    round_ring(&mut y.m, &c, mid, rose_y, 0.0, &ring(rose_r + 0.03, rose_r + 0.32, [-0.50, 0.09]), 24, PALE);
    // a small round window in the gable
    round_ring(&mut y.m, &c, mid, 14.9, 0.0, &ring(0.40, 0.64, [-0.50, 0.08]), 12, PALE);
    y.m.once(c.bend(pane(&Light::Round { c: v2(mid, 14.9), r: 0.42 }, -0.36)), Stuff::Glass);
    for a in 0..4 {
        let d = DMat3::from_rotation_z(PI * f64::from(a) / 4.0);
        let id = y.m.shape(block(v3(-0.41, -0.016, -0.35), v3(0.41, 0.016, -0.32), 0.004), Stuff::WroughtIron);
        y.m.place(id, c.at(mid, 14.9, 0.0), turn * d, DVec3::ONE);
    }

    // strips up the corners and beside the middle, and arches between them
    let line = |u: f64| peak.y - (u - mid).abs() * slope;
    let z = 0.20;
    for x in [[0.0, 0.85], [2.0 * FRONT - 0.85, 2.0 * FRONT]] {
        y.strip(&c, x, [FLOOR, eave + 0.30], z);
        // their base
        y.run(&c, x, FLOOR, &[v2(0.0, 0.0), v2(z + 0.10, 0.0), v2(z + 0.10, 0.34), v2(z + 0.05, 0.40), v2(z + 0.015, 0.44), v2(0.0, 0.44)], 9.0, PALE);
    }
    let z = 0.13;
    for x in [[2.35, 2.85], [2.0 * FRONT - 2.85, 2.0 * FRONT - 2.35]] {
        y.strip(&c, x, [FLOOR, line(x[if x[0] < mid { 0 } else { 1 }]) - 0.72], z);
        y.run(&c, x, FLOOR, &[v2(0.0, 0.0), v2(z + 0.08, 0.0), v2(z + 0.08, 0.34), v2(z + 0.04, 0.40), v2(z + 0.01, 0.44), v2(0.0, 0.44)], 9.0, PALE);
    }
    let hang = |u: f64| line(u) - 0.20;
    y.arches(&c, [0.85, 2.35], hang, 0.13);
    y.arches(&c, [2.0 * FRONT - 2.35, 2.0 * FRONT - 0.85], hang, 0.13);
    y.arches(&c, [2.85, mid], hang, 0.13);
    y.arches(&c, [mid, 2.0 * FRONT - 2.85], hang, 0.13);
    // the sloping cornice
    let out = 0.42;
    let foot = |e: f64| c.at(mid + e * (FRONT + 0.30), peak.y - (FRONT + 0.30) * slope - 0.10, 0.0);
    let line = [foot(-1.0), c.at(mid, peak.y - 0.10, 0.0), foot(1.0)];
    let mut p = cornice_profile(out, 0.52);
    p.extend([v2(-1.55, 0.52), v2(-1.55, 0.30), v2(-0.05, 0.0)]);
    y.path(&line, &p, 1.3, PALE);
    // stones at the ends and a cross on the peak
    for e in [-1.0, 1.0] {
        let at = c.at(mid + e * (FRONT - 0.1), eave + 0.45, -0.45);
        y.kit.pinnacle(&mut y.m, at, turn, 0.52, 2.1);
    }
    let top = c.at(mid, peak.y + 0.52, -0.40);
    y.m.once(block(top + v3(-0.32, -0.30, -0.32), top + v3(0.32, 0.22, 0.32), 0.03), PALE);
    finial(&mut y.m, top + DVec3::Y * 0.22, 1.9, Finial::Cross, Stuff::WroughtIron);
}

fn nave(y: &mut Site) {
    let len = 9.0 + 2.6;
    for e in [-1.0, 1.0] {
        let c = side(v3(e * NAVE, 0.0, 3.2), e * FRAC_PI_2, len * 0.5);
        // u along the wall of a place at z
        let at = |z: f64| len * 0.5 - e * (z - 3.2);
        let win = [0.95, 4.85];
        let gaps: Vec<Gap> = { let mut w = win.map(at); w.sort_by(f64::total_cmp); w.map(|u| round_arch(u, 5.0, 8.6, 0.56, 0.26)).to_vec() };
        y.wall(&c, &Wall { u: [0.0, len], y: [FLOOR, NAVE_EAVE], gaps: &gaps, ..Wall::default() });
        for z in win {
            y.window(&c, at(z), [5.0, 8.6], 0.56, 0.26);
        }
        // buttresses in two steps with sloping tops
        for z in [-1.0, 2.9, 6.8] {
            for (deep, foot, top) in [(0.66, FLOOR, 5.6), (0.40, 5.6, 9.7)] {
                let b = side(v3(e * (NAVE + deep), 0.0, z), e * FRAC_PI_2, 0.42);
                y.wall(&b, &Wall { u: [0.0, 0.84], y: [foot, top], ..Wall::default() });
                for f in [-1.0, 1.0] {
                    let b = side(v3(e * (NAVE + deep * 0.5), 0.0, z + f * 0.42), if f > 0.0 { 0.0 } else { PI }, deep * 0.5);
                    y.wall(&b, &Wall { u: [0.0, deep], y: [foot, top], ..Wall::default() });
                }
                let cap = [v2(-0.02, 0.0), v2(deep + 0.05, 0.0), v2(deep + 0.07, 0.03), v2(deep + 0.07, 0.09), v2(deep - 0.24, 0.42), v2(-0.02, 0.62)];
                y.run(&c, [at(z) - 0.47, at(z) + 0.47], top, &cap, 9.0, PALE);
            }
        }
        y.run(&c, [0.0, len], 4.35, &ledge(0.12, 0.20, 0.05), 1.1, PALE);
        y.arches(&c, [0.05, len - 0.05], |_| NAVE_EAVE - 0.42, 0.13);
        y.run(&c, [0.0, len], NAVE_EAVE - 0.42, &top_cornice(0.40, 0.42), 1.3, PALE);
        // the roof
        let over = 0.50;
        let low = NAVE_EAVE - 0.02;
        let high = low + (NAVE + over) * PITCH;
        let p = |x: f64, y: f64, z: f64| v3(e * x, y, z);
        let mut q = vec![p(NAVE + over, low, 9.0), p(NAVE + over, low, -2.6), p(0.0, high, -2.6), p(0.0, high, 9.0)];
        if e < 0.0 {
            q = vec![q[1], q[0], q[3], q[2]];
        }
        y.slope(q);
        if e > 0.0 {
            y.ridge(v3(0.0, high, -2.6), v3(0.0, high, 9.0));
        }
    }
}

fn crossing(y: &mut Site, s: &ChurchSpec) {
    let top = 15.6;
    let mid = v3(0.0, 0.0, -5.9);
    let deep = 3.3;
    for (yaw, half, out) in [(0.0, CROSS, deep), (FRAC_PI_2, deep, CROSS), (PI, CROSS, deep), (-FRAC_PI_2, deep, CROSS)] {
        let c = side(mid + DMat3::from_rotation_y(yaw) * DVec3::Z * out, yaw, half);
        let from = if yaw == 0.0 { 12.4 } else { FLOOR };
        y.wall(&c, &Wall { u: [0.0, 2.0 * half], y: [from, top], ..Wall::default() });
        y.arches(&c, [0.05, 2.0 * half - 0.05], |_| top - 0.42, 0.13);
        if yaw == 0.0 {
            // the narrow steps where the nave meets it
            for u in [[0.0, CROSS - NAVE + 0.1], [CROSS + NAVE - 0.1, 2.0 * CROSS]] {
                y.wall(&c, &Wall { u, y: [FLOOR, from], ..Wall::default() });
            }
        }
    }
    let q = |x: f64, z: f64| mid + v3(x * CROSS, top - 0.42, z * deep);
    let ring = [q(-1.0, 1.0), q(1.0, 1.0), q(1.0, -1.0), q(-1.0, -1.0)];
    y.m.once(outward(sweep(&top_cornice(0.40, 0.42), &ring, DVec3::Y, true)), PALE);
    // a low slope from the cornice up to the drum
    let up = top + 0.75;
    let k = 0.55;
    for (a, b) in [([-1.0, 1.0], [1.0, 1.0]), ([1.0, 1.0], [1.0, -1.0]), ([1.0, -1.0], [-1.0, -1.0]), ([-1.0, -1.0], [-1.0, 1.0])] {
        let low = |p: [f64; 2]| mid + v3(p[0] * (CROSS + 0.36), top, p[1] * (deep + 0.36));
        let high = |p: [f64; 2]| mid + v3(p[0] * CROSS * k, up, p[1] * deep * k);
        y.slope(vec![low(a), low(b), high(b), high(a)]);
    }

    // arms to both sides
    for e in [-1.0, 1.0] {
        let eave = 11.6;
        let (x0, x1, half) = (CROSS, 10.2, 2.7);
        let long = x1 - x0;
        for f in [-1.0, 1.0] {
            let c = side(v3(e * (x0 + x1) * 0.5, 0.0, -5.9 + f * half), if f > 0.0 { 0.0 } else { PI }, long * 0.5);
            y.wall(&c, &Wall { u: [0.0, long], y: [FLOOR, eave], ..Wall::default() });
            y.arches(&c, [0.05, long - 0.05], |_| eave - 0.36, 0.13);
            y.run(&c, [if e * f > 0.0 { 0.0 } else { -0.3 }, if e * f > 0.0 { long + 0.3 } else { long }], eave - 0.36, &top_cornice(0.36, 0.36), 1.2, PALE);
            y.run(&c, [0.0, long], 4.35, &ledge(0.12, 0.20, 0.05), 1.1, PALE);
        }
        let c = side(v3(e * x1, 0.0, -5.9), e * FRAC_PI_2, half);
        let peak = v2(half, eave + 0.12 + half * PITCH);
        let gaps = [round_arch(half, 3.0, 5.4, 0.46, 0.22), Gap::Round { u: half, y: 8.6, r: 1.0 }];
        y.wall(&c, &Wall { u: [0.0, 2.0 * half], y: [FLOOR, peak.y], gaps: &gaps, under: Some((peak, PITCH)), ..Wall::default() });
        y.window(&c, half, [3.0, 5.4], 0.46, 0.22);
        rose(&mut y.m, &c, half, 8.6, &RoseSpec { radius: 0.74, petals: 8, rings: 1, z: [-0.46, -0.24], bar: 0.09, stuff: PALE });
        let ring = [v2(0.70, -0.5), v2(0.70, -0.12), v2(0.76, -0.05), v2(0.80, 0.07), v2(0.90, 0.08), v2(0.95, 0.03), v2(1.02, 0.03), v2(1.02, -0.5)];
        round_ring(&mut y.m, &c, half, 8.6, 0.0, &ring, 16, PALE);
        let line = |u: f64| peak.y - (u - half).abs() * PITCH;
        for x in [[0.0, 0.62], [2.0 * half - 0.62, 2.0 * half]] {
            y.strip(&c, x, [FLOOR, eave - 0.10], 0.13);
        }
        let hang = |u: f64| line(u) - 0.16;
        y.arches(&c, [0.62, half], hang, 0.13);
        y.arches(&c, [half, 2.0 * half - 0.62], hang, 0.13);
        let q = |u: f64| c.at(u, line(u) - 0.10, 0.0);
        y.path(&[c.at(-0.42, peak.y - (half + 0.42) * PITCH - 0.10, 0.0), q(half), c.at(2.0 * half + 0.42, peak.y - (half + 0.42) * PITCH - 0.10, 0.0)], &top_cornice(0.34, 0.36), 1.2, PALE);
        y.m.once(block(c.at(half, peak.y + 0.2, -0.1) - v3(0.2, 0.0, 0.2), c.at(half, peak.y + 0.62, -0.1) + v3(0.2, 0.0, 0.2), 0.03), PALE);
        finial(&mut y.m, c.at(half, peak.y + 0.62, -0.1), 1.0, Finial::Cross, Stuff::WroughtIron);
        let over = 0.42;
        let low = eave - 0.02;
        let high = low + (half + over) * PITCH;
        let (a, b) = (e * x0, e * (x1 + 0.10));
        let (a, b) = (a.min(b), a.max(b));
        y.slope(vec![v3(a, low, -5.9 + half + over), v3(b, low, -5.9 + half + over), v3(b, high, -5.9), v3(a, high, -5.9)]);
        y.slope(vec![v3(b, low, -5.9 - half - over), v3(a, low, -5.9 - half - over), v3(a, high, -5.9), v3(b, high, -5.9)]);
        y.ridge(v3(e * x0, high, -5.9), v3(e * (x1 + 0.1), high, -5.9));
    }
    if !s.dome {
        return;
    }

    // eight-sided drum
    let foot = mid + DVec3::Y * (top + 0.10);
    let h = 4.15;
    let r = 4.3;
    let turn = PI / 8.0;
    // flat sides look along the axes, walked anticlockwise from the side that looks along +z
    let corner = |k: usize, r: f64| { let a = -turn + TAU * k as f64 / 8.0; foot + v3(a.sin(), 0.0, a.cos()) * r };
    let pts: Vec<DVec3> = (0..8).map(|k| corner(k, r)).collect();
    for (k, c) in ring_cells(&pts).iter().enumerate() {
        let w = c.width();
        let gap = [round_arch(w * 0.5, 1.15, 2.45, 0.46, 0.24)];
        y.wall(c, &Wall { u: [0.0, w], y: [0.0, h - 0.4], gaps: &gap, ..Wall::default() });
        y.window(c, w * 0.5, [1.15, 2.45], 0.46, 0.24);
        y.arches(c, [0.22, w - 0.22], |_| h - 0.44, 0.12);
        let p = corner(k, r + 0.02);
        let out = (p - foot).with_y(0.0).normalize();
        let t = DMat3::from_rotation_y(out.x.atan2(out.z));
        y.kit.block(&mut y.m, p - DVec3::Y * 0.05, v3(0.46, 0.55, 0.40), t);
        y.kit.colonnette(&mut y.m, p + DVec3::Y * 0.5, 0.125, h - 0.42 - 0.5, t);
    }
    let up: Vec<DVec3> = pts.iter().map(|p| *p + DVec3::Y * (h - 0.42)).collect();
    y.m.once(outward(sweep(&top_cornice(0.42, 0.42), &up, DVec3::Y, true)), PALE);
    let base: Vec<DVec3> = pts.iter().map(|p| *p + DVec3::Y * 0.55).collect();
    y.m.once(outward(sweep(&ledge(0.12, 0.18, 0.05), &base, DVec3::Y, true)), PALE);
    let spring = foot + DVec3::Y * h;
    let form = DomeForm { radius: r + 0.12, profile: DomeProfile::Pointed { arc: 0.62 }, sides: 8, turn, eye: 0.95 };
    y.scales(spring, &form, 0.34, 5.0);
    y.ribs(spring, &form, 0.095);
    lantern(&mut y.m, spring + DVec3::Y * (form.height() - 0.10), &LanternSpec {
        columns: 0,
        scrolls: false,
        cover: foreplay_polyamour::dome_kit::Cover::Copper,
        finial: Finial::BallCross,
        finial_height: 1.9,
        finial_stuff: Stuff::Bronze,
        stuff: PALE,
        ..LanternSpec::new(0.86, 2.9)
    });
}

fn apse(y: &mut Site) {
    let n = 9;
    let r = 4.5;
    let mid = v3(0.0, 0.0, -9.2);
    let high = 11.0;
    let p = half_round(mid, r, n);
    let cells: Vec<Cell> = ring_cells(&{ let mut q = p.clone(); q.push(mid + v3(0.0, 0.0, 3.0)); q }).into_iter().take(n).collect();
    for (k, c) in cells.iter().enumerate() {
        let w = c.width();
        let open = matches!(k, 1 | 4 | 7);
        let gap = [round_arch(w * 0.5, 4.8, 7.4, 0.36, 0.20)];
        y.wall(c, &Wall { u: [0.0, w], y: [FLOOR, high], gaps: if open { &gap } else { &[] }, ..Wall::default() });
        if open {
            y.window(c, w * 0.5, [4.8, 7.4], 0.36, 0.20);
        }
        y.arches(c, [0.12, w - 0.12], |_| high - 0.38, 0.13);
        // a slender column on every second corner
        let out = (p[k] - mid).with_y(0.0).normalize();
        let t = DMat3::from_rotation_y(out.x.atan2(out.z));
        if k > 0 {
            let at = p[k] + out * 0.02;
            y.kit.block(&mut y.m, at + DVec3::Y * FLOOR, v3(0.40, 0.55, 0.36), t);
            y.kit.colonnette(&mut y.m, at + DVec3::Y * (FLOOR + 0.55), 0.10, high - 0.40 - FLOOR - 0.55, t);
        }
    }
    let line: Vec<DVec3> = p.iter().map(|q| *q + DVec3::Y * (high - 0.38)).collect();
    y.path(&line, &top_cornice(0.38, 0.38), 9.0, PALE);
    let peak = mid + DVec3::Y * (high + 2.1);
    for w in p.windows(2) {
        let low = |q: DVec3| mid + (q - mid) * ((r + 0.46) / r) + DVec3::Y * (high - 0.02);
        y.slope(vec![low(w[0]), low(w[1]), peak]);
        y.ridge(low(w[1]), peak);
    }
}

fn tower(y: &mut Site, s: &ChurchSpec) {
    let mid = v3(9.9, 0.0, 4.8);
    let h = 2.8;
    let top = s.tower_h - 10.4;
    let bell = [top, top + 5.3];
    let faces = [0.0, FRAC_PI_2, PI, -FRAC_PI_2];
    let base = 1.5;
    // stages between string courses, with more openings the higher they are
    let stage = (top - base) / 3.0;
    let square = |r: f64, y: f64| [v3(-r, y, r), v3(r, y, r), v3(r, y, -r), v3(-r, y, -r)].map(|p| mid + p);
    for (f, yaw) in faces.into_iter().enumerate() {
        let c = side(mid + DMat3::from_rotation_y(yaw) * DVec3::Z * (h + 0.22), yaw, h + 0.22);
        y.wall(&c, &Wall { u: [0.0, c.width()], y: [-s.sunk, base - 0.1], ..Wall::default() });
        let c = side(mid + DMat3::from_rotation_y(yaw) * DVec3::Z * h, yaw, h);
        let w = 2.0 * h;
        for k in 0..3 {
            let (a, b) = (base + stage * f64::from(k), base + stage * f64::from(k + 1));
            // windows of the stage: a slit, one light, two lights
            let clock = f == 0 && k == 2;
            let open: Vec<Gap> = match k {
                0 => vec![round_arch(h, a + 2.6, a + 4.0, 0.14, 0.24)],
                1 => vec![round_arch(h, a + 2.3, a + 3.9, 0.36, 0.24)],
                _ if clock => vec![Gap::Round { u: h, y: b - 2.75, r: 1.22 }],
                _ => vec![Gap::Box { u: [h - 0.98, h + 0.98], y: [a + 2.2, a + 4.6] }],
            };
            y.wall(&c, &Wall { u: [0.0, w], y: [a, b], gaps: &open, ..Wall::default() });
            match k {
                0 => y.window(&c, h, [a + 2.6, a + 4.0], 0.14, 0.24),
                1 => y.window(&c, h, [a + 2.3, a + 3.9], 0.36, 0.24),
                _ if clock => face_of_clock(y, &c, v2(h, b - 2.75)),
                _ => lights(y, &c, [h - 0.98, h + 0.98], [a + 2.2, a + 4.6], 2, true),
            }
            for x in [[0.0, 0.62], [w - 0.62, w]] {
                y.strip(&c, x, [a, b - 0.02], 0.12);
            }
            y.arches(&c, [0.62, w - 0.62], |_| b - 0.05, 0.12);
        }
        // the bell room: three open arches in walls that can be seen from inside
        let gap = [Gap::Box { u: [0.80, w - 0.80], y: [bell[0] + 0.95, bell[1] - 1.0] }];
        y.wall(&c, &Wall { u: [0.0, w], y: bell, gaps: &gap, back: Some(0.55), ..Wall::default() });
        lights(y, &c, [0.80, w - 0.80], [bell[0] + 0.95, bell[1] - 1.0], 3, false);
        for x in [[0.0, 0.62], [w - 0.62, w]] {
            y.strip(&c, x, [bell[0] + 0.2, bell[1] - 0.05], 0.12);
        }
        y.arches(&c, [0.62, w - 0.62], |_| bell[1] - 0.05, 0.12);
    }
    y.m.once(outward(sweep(&[v2(-0.2, 0.0), v2(0.30, 0.0), v2(0.30, 0.06), v2(0.22, 0.12), v2(0.10, 0.20), v2(0.06, 0.26), v2(-0.2, 0.26)], &square(h, base - 0.1), DVec3::Y, true)), PALE);
    for k in 1..=3 {
        y.m.once(outward(sweep(&ledge(0.30, 0.28, 0.1), &square(h, base + stage * f64::from(k) - 0.06), DVec3::Y, true)), PALE);
    }
    y.m.once(outward(sweep(&top_cornice(0.55, 0.62), &square(h, bell[1] - 0.05), DVec3::Y, true)), PALE);
    // floor and ceiling of the bell room, and its bells
    let slab = |r: f64, a: f64, b: f64| block(mid + v3(-r, a, -r), mid + v3(r, b, r), 0.01);
    y.m.once(slab(h - 0.3, bell[0] + 0.70, bell[0] + 0.92), PALE);
    y.m.once(slab(h + 0.02, bell[1] + 0.40, bell[1] + 0.58), PALE);
    let beam = bell[1] - 1.15;
    for (x, r) in [(-0.95, 0.52), (0.55, 0.78)] {
        let at = mid + v3(x, 0.0, 0.0);
        y.m.once(block(at + v3(-0.09, beam, -2.4), at + v3(0.09, beam + 0.22, 2.4), 0.01), Stuff::Timber);
        // thin lip, waist, shoulder
        let p = [v2(0.0, 0.10), v2(0.86, 0.02), v2(0.98, 0.0), v2(1.0, 0.05), v2(0.93, 0.16), v2(0.80, 0.34), v2(0.70, 0.62), v2(0.64, 0.95), v2(0.60, 1.18), v2(0.50, 1.32), v2(0.30, 1.40), v2(0.14, 1.42), v2(0.12, 1.56), v2(0.0, 1.58)].map(|q| q * r);
        y.m.once(lathe(&p, at + DVec3::Y * (beam - 1.56 * r), 28), Stuff::Bronze);
    }
    // an eight-sided spire of glazed scales between four small ones
    let spring = mid + DVec3::Y * (bell[1] + 0.56);
    let form = DomeForm { radius: h * 0.99, profile: DomeProfile::Cone { rise: (s.tower_h - spring.y) / (h * 0.99) }, sides: 8, turn: PI / 8.0, eye: 0.12 };
    y.scales(spring, &form, 0.30, 4.0);
    y.ribs(spring, &form, 0.075);
    for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        y.kit.pinnacle(&mut y.m, spring + v3(x * 2.62, 0.0, z * 2.62), DMat3::IDENTITY, 0.50, 2.3);
    }
    let tip = spring + DVec3::Y * (form.height() - 0.05);
    finial(&mut y.m, tip, 1.9, Finial::BallCross, Stuff::Bronze);
}

/// An opening filled with `n` round arches on slender columns, glazed or open.
fn lights(y: &mut Site, c: &Cell, x: [f64; 2], h: [f64; 2], n: u32, glazed: bool) {
    let turn = cell_turn(c);
    let w = (x[1] - x[0]) / f64::from(n);
    let half = w * 0.5 - 0.10;
    let spring = h[1] - half - 0.16;
    let z = if glazed { [-0.50, 0.03] } else { [-0.55, 0.03] };
    for i in 0..n {
        let u = x[0] + w * (f64::from(i) + 0.5);
        let mut p = vec![v2(-w * 0.5, spring), v2(-half, spring)];
        p.extend((1..12).map(|i| { let a = PI * (1.0 - f64::from(i) / 12.0); v2(a.cos() * half, spring + a.sin() * half) }));
        p.extend([v2(half, spring), v2(w * 0.5, spring), v2(w * 0.5, h[1]), v2(-w * 0.5, h[1])]);
        let id = y.m.shape(plate(&p, z[0], z[1], 0.014), PALE);
        y.m.place(id, c.at(u, 0.0, 0.0), turn, DVec3::ONE);
    }
    let r = 0.095;
    for i in 0..=n {
        let u = x[0] + w * f64::from(i);
        for z in if glazed { vec![-0.12] } else { vec![-0.10, -0.42] } {
            y.kit.colonnette(&mut y.m, c.at(u, h[0], z), r, spring - h[0], turn);
        }
    }
    y.run(c, [x[0] - 0.12, x[1] + 0.12], h[0] - 0.18, &ledge(0.16, 0.18, 0.55), 1.2, PALE);
    if glazed {
        y.m.once(c.bend(block(v3(x[0], h[0], -0.52), v3(x[1], h[1], -0.46), 0.0)), Stuff::Glass);
    } else {
        // louvres of a rail between the columns
        y.m.once(c.bend(block(v3(x[0], h[0] + 0.62, -0.28), v3(x[1], h[0] + 0.66, -0.24), 0.008)), Stuff::WroughtIron);
    }
}

fn face_of_clock(y: &mut Site, c: &Cell, at: DVec2) {
    let turn = cell_turn(c);
    let ring = [v2(1.00, -0.30), v2(1.00, -0.02), v2(1.06, 0.06), v2(1.13, 0.09), v2(1.19, 0.05), v2(1.24, 0.03), v2(1.24, -0.30)];
    round_ring(&mut y.m, c, at.x, at.y, 0.0, &ring, 16, PALE);
    let disc: Vec<DVec2> = (0..40).map(|i| DVec2::from_angle(TAU * f64::from(i) / 40.0) * 1.02).collect();
    let put = |y: &mut Site, mesh: PieceMesh, stuff: Stuff, a: f64, tint: f32| {
        y.m.tint = tint;
        let id = y.m.shape(mesh, stuff);
        y.m.place(id, c.at(at.x, at.y, 0.0), turn * DMat3::from_rotation_z(a), DVec3::ONE);
        y.m.tint = 0.0;
    };
    put(y, plate(&disc, -0.30, -0.10, 0.0), Stuff::GlazedTile, 0.0, GLAZES[3]);
    let small: Vec<DVec2> = disc.iter().map(|p| *p * 0.52).collect();
    put(y, plate(&small, -0.11, -0.085, 0.01), Stuff::GlazedTile, 0.0, GLAZES[0]);
    for i in 0..12 {
        let (w, l) = if i % 3 == 0 { (0.045, 0.20) } else { (0.026, 0.14) };
        put(y, block(v3(-w, 0.92 - l, -0.11), v3(w, 0.92, -0.075), 0.006), Stuff::Bronze, -TAU * f64::from(i) / 12.0, 0.0);
    }
    for (a, l, w, z) in [(-1.0, 0.52, 0.045, -0.055), (-3.5, 0.82, 0.030, -0.035)] {
        let hand = [v2(-w * 0.6, -0.16), v2(w * 0.6, -0.16), v2(w, l * 0.62), v2(w * 2.0, l * 0.70), v2(0.0, l), v2(-w * 2.0, l * 0.70), v2(-w, l * 0.62)];
        put(y, plate(&hand, z - 0.014, z, 0.003), Stuff::WroughtIron, a, 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_church_stands_on_its_podium() {
        let c = church(&ChurchSpec { sunk: 1.0, ..ChurchSpec::default() });
        let (lo, hi) = c.model.bounds().unwrap();
        assert!(lo.y > -1.05 && (33.0..37.5).contains(&hi.y), "{lo} {hi}");
        assert!(lo.x > -12.0 && hi.x < 13.6 && lo.z > -15.0 && hi.z < 12.4, "{lo} {hi}");
        assert!(c.model.pieces.iter().all(|p| p.m.iter().flatten().all(|x| x.is_finite())));
        // an eave is level, and every roof looks up
        for r in &c.roofs {
            assert!((r[0].y - r[1].y).abs() < 1e-6);
            assert!((r[1] - r[0]).cross(r[2] - r[0]).y > 0.0, "{r:?}");
        }
    }
}
