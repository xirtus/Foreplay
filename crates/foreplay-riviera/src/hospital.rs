// SPDX-License-Identifier: MPL-2.0
//! The small hospital of the harbour town: one storey under a tiled hip roof, white walls with
//! dressed corners, a stone portal and a vaulted porch, and inside it every room to walk through.
//!
//! ```text
//!   ward, six beds             | operating room | staff
//!   ---------------------------------------------------
//!   corridor
//!   ---------------------------------------------------
//!   treatment | waiting room   | porch with arches
//! ```
//!
//! The floor is height 0, the front lies at z = 0 and looks along +z. [`spots`] says where people
//! go in it and [`blocks`] what stands in their way, both in the same frame as the model.

use crate::boat::{self, COAT, coat};
use crate::chapel::WHITE;
use crate::church::{PALE, SEEN, Structure};
use crate::house::{FRAME, SHUTTER, TOUCHES, architrave, block, casement, face_marked, frame_profile, hood, ridge_tiles, roof_slab, shutter, wall_panel};
use crate::kinds::{CLEAR, LAMP, TEAL};
use crate::sculpt::{v2, v3};
use crate::station::bent;
use crate::street::{IRON, chair, slat, stone_bench, wall_lamp};
use crate::paving::lane;
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_openings::{OpeningHead, opening_outline};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{frame_ring, join, lathe, plate, scroll_bracket, soft_box, sweep, tube, window_sill};
use foreplay_polyamour::handmade_kit::Rng;
use foreplay_polyamour::roman_arch::outward;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Debug, PartialEq)]
pub struct HospitalSpec {
    /// Length of the paved forecourt, 0 for none.
    pub court: f64,
    /// How far the walls go on under the floor.
    pub sunk: f64,
    pub seed: u64,
}

impl Default for HospitalSpec {
    fn default() -> Self {
        Self { court: 6.0, sunk: 0.6, seed: 1 }
    }
}

/// Half its width, and its depth, over the walls.
pub const HALF: f64 = 8.4;
pub const DEEP: f64 = 12.12;
/// Height of the rooms, and of the wall head.
pub const CEILING: f64 = 3.0;
const HEAD: f64 = 3.3;
/// How far the roof stands over the walls, and how steep it is.
const OVER: f64 = 0.45;
const PITCH: f64 = 0.42;
/// Width of the forecourt.
pub const COURT: f64 = 8.0;

/// Walls across the house: where their front and their back lie.
const FRONT: [f64; 2] = [-0.4, 0.0];
const NEAR: [f64; 2] = [-4.56, -4.4];
const FAR: [f64; 2] = [-6.72, -6.56];
const BACK: [f64; 2] = [-DEEP, -11.72];
/// Walls along it.
const LEFT: [f64; 2] = [-HALF, -8.0];
const CARE: [f64; 2] = [-3.9, -3.74];
const PORCH: [f64; 2] = [2.2, 2.6];
const RIGHT: [f64; 2] = [8.0, HALF];
const WARD: [f64; 2] = [0.0, 0.16];
const STAFF: [f64; 2] = [4.76, 4.92];

/// Height of the tiles on the walls.
const TILED: f64 = 1.40;
/// How far tiles and plaster stand before the masonry.
const COATED: f64 = 0.014;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fill {
    Window,
    /// Leaves, and on which side of the wall they stand open: +1 is towards +z or +x.
    Door(u32, i8),
    /// Lined with wood, no leaves.
    Passage,
    Arch,
}

/// An opening: its middle along the wall, width, sill and height.
#[derive(Clone, Copy, Debug)]
struct Gap {
    mid: f64,
    wide: f64,
    sill: f64,
    high: f64,
    fill: Fill,
}

const fn window(mid: f64, wide: f64, sill: f64, high: f64) -> Gap {
    Gap { mid, wide, sill, high, fill: Fill::Window }
}

const fn door(mid: f64, wide: f64, leaves: u32, to: i8) -> Gap {
    Gap { mid, wide, sill: 0.0, high: 2.3, fill: Fill::Door(leaves, to) }
}

impl Gap {
    fn u(&self) -> [f64; 2] {
        [self.mid - self.wide * 0.5, self.mid + self.wide * 0.5]
    }
    fn walks(&self) -> bool {
        self.sill == 0.0
    }
}

struct Wall {
    /// Runs along x, not along z.
    along: bool,
    at: [f64; 2],
    span: [f64; 2],
    /// Which way its outside looks, 0 for a wall between two rooms.
    out: f64,
    gaps: &'static [Gap],
}

const ENTRANCE: Gap = door(-0.75, 1.8, 2, -1);
const INWARD: Gap = Gap { mid: 0.4, wide: 1.4, sill: 0.0, high: 2.3, fill: Fill::Passage };
const TO_CARE: Gap = door(-5.2, 1.1, 1, 1);
const TO_PORCH: Gap = door(5.3, 1.5, 2, 1);
const TO_WARD: Gap = door(-0.98, 1.3, 2, -1);
const TO_THEATRE: Gap = door(2.46, 1.5, 2, -1);
const TO_STAFF: Gap = door(6.46, 1.1, 1, -1);

const fn arch(mid: f64, wide: f64) -> Gap {
    Gap { mid, wide, sill: 0.0, high: 2.72, fill: Fill::Arch }
}

const WALLS: [Wall; 11] = [
    Wall { along: true, at: FRONT, span: [-HALF, 2.6], out: 1.0, gaps: &[window(-5.9, 1.5, 0.95, 1.5), window(-2.72, 0.95, 0.95, 1.5), ENTRANCE, window(1.15, 0.95, 0.95, 1.5)] },
    Wall { along: true, at: FRONT, span: [2.6, HALF], out: 1.0, gaps: &[arch(3.98, 2.05), arch(6.62, 2.05)] },
    Wall { along: false, at: RIGHT, span: [-4.4, 0.0], out: 1.0, gaps: &[arch(-2.35, 2.3)] },
    Wall { along: false, at: RIGHT, span: [-DEEP, -4.4], out: 1.0, gaps: &[window(-9.2, 1.3, 0.95, 1.5), window(-5.56, 1.0, 0.95, 1.5)] },
    Wall { along: true, at: BACK, span: [-HALF, HALF], out: -1.0, gaps: &[window(-6.85, 1.1, 1.3, 1.2), window(-4.75, 1.1, 1.3, 1.2), window(-2.65, 1.1, 1.3, 1.2), window(-0.85, 0.8, 1.3, 1.2), window(2.46, 1.7, 1.3, 1.2), window(6.46, 1.1, 0.95, 1.5)] },
    Wall { along: false, at: LEFT, span: [-DEEP, 0.0], out: -1.0, gaps: &[window(-9.22, 1.4, 0.95, 1.5), window(-5.56, 1.0, 0.95, 1.5), window(-2.4, 1.0, 1.3, 1.2)] },
    Wall { along: false, at: PORCH, span: [-4.4, -0.4], out: 1.0, gaps: &[] },
    Wall { along: true, at: NEAR, span: [2.6, 8.0], out: 1.0, gaps: &[TO_PORCH] },
    Wall { along: true, at: NEAR, span: [-8.0, 2.6], out: 0.0, gaps: &[TO_CARE, INWARD] },
    Wall { along: true, at: FAR, span: [-8.0, 8.0], out: 0.0, gaps: &[TO_WARD, TO_THEATRE, TO_STAFF] },
    Wall { along: false, at: CARE, span: [-4.4, -0.4], out: 0.0, gaps: &[] },
];
/// The two walls between the rooms at the back.
const BETWEEN: [Wall; 2] = [
    Wall { along: false, at: WARD, span: [-11.72, -6.72], out: 0.0, gaps: &[] },
    Wall { along: false, at: STAFF, span: [-11.72, -6.72], out: 0.0, gaps: &[] },
];

fn walls() -> impl Iterator<Item = &'static Wall> {
    WALLS.iter().chain(&BETWEEN)
}

impl Wall {
    /// Frame of the face that looks along `dir` (+1 or -1): origin at the start of its span,
    /// x along it, y up, z out of the wall.
    fn face(&self, dir: f64) -> Face {
        let c = if dir > 0.0 { self.at[1] } else { self.at[0] };
        let long = self.span[1] - self.span[0];
        // x = y × z of the face
        let (at, turn, flip) = match (self.along, dir > 0.0) {
            (true, true) => (v3(self.span[0], 0.0, c), 0.0, false),
            (true, false) => (v3(self.span[1], 0.0, c), PI, true),
            (false, true) => (v3(c, 0.0, self.span[1]), FRAC_PI_2, true),
            (false, false) => (v3(c, 0.0, self.span[0]), -FRAC_PI_2, false),
        };
        Face { at, yaw: turn, from: self.span, flip, long }
    }
    fn thick(&self) -> f64 {
        self.at[1] - self.at[0]
    }
}

#[derive(Clone, Copy)]
struct Face {
    at: DVec3,
    yaw: f64,
    from: [f64; 2],
    flip: bool,
    long: f64,
}

impl Face {
    /// From a place along the wall to a place along the face.
    fn u(&self, w: f64) -> f64 {
        if self.flip { self.from[1] - w } else { w - self.from[0] }
    }
    fn p(&self, q: DVec3) -> DVec3 {
        self.at + DMat3::from_rotation_y(self.yaw) * q
    }
}

/// A hole in a face: along it and up.
type Hole = [[f64; 2]; 2];

fn seen_from_behind(mut m: PieceMesh) -> PieceMesh {
    m.vertices.iter_mut().filter(|v| v.edge == TOUCHES && v.normal[2] < -0.9).for_each(|v| v.edge = 0.3);
    m
}

/// A coat on a wall or a ceiling, its face at `thick`, with one net of lines through all its
/// holes, so that no crack opens between its fields.
fn sheet(x: [f64; 2], y: [f64; 2], holes: &[Hole], thick: f64) -> PieceMesh {
    let lines = |r: [f64; 2], k: usize| {
        let mut l = vec![r[0], r[1]];
        l.extend(holes.iter().flat_map(|h| h[k]).filter(|v| *v > r[0] + 1e-6 && *v < r[1] - 1e-6));
        l.sort_by(f64::total_cmp);
        l.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        let mut out = vec![l[0]];
        for w in l.windows(2) {
            let n = ((w[1] - w[0]) / 0.62).ceil().max(1.0) as usize;
            out.extend((1..=n).map(|i| w[0] + (w[1] - w[0]) * i as f64 / n as f64));
        }
        out
    };
    let (xs, ys) = (lines(x, 0), lines(y, 1));
    let open = |i: usize, j: usize| {
        let c = v2((xs[i] + xs[i + 1]) * 0.5, (ys[j] + ys[j + 1]) * 0.5);
        holes.iter().any(|h| c.x > h[0][0] && c.x < h[0][1] && c.y > h[1][0] && c.y < h[1][1])
    };
    let (nx, ny) = (xs.len() - 1, ys.len() - 1);
    let mut m = PieceMesh::default();
    for i in 0..nx {
        for j in 0..ny {
            if open(i, j) {
                continue;
            }
            let c = [v2(xs[i], ys[j]), v2(xs[i + 1], ys[j]), v2(xs[i + 1], ys[j + 1]), v2(xs[i], ys[j + 1])];
            face_marked(&mut m, &c.map(|p| p.extend(thick)), 0.3);
            face_marked(&mut m, &[3, 2, 1, 0].map(|k| c[k].extend(0.0)), TOUCHES);
            let rim = [j == 0 || open(i, j - 1), i + 1 == nx || open(i + 1, j), j + 1 == ny || open(i, j + 1), i == 0 || open(i - 1, j)];
            for k in (0..4).filter(|k| rim[*k]) {
                let (a, b) = (c[k], c[(k + 1) % 4]);
                face_marked(&mut m, &[a.extend(0.0), b.extend(0.0), b.extend(thick), a.extend(thick)], TOUCHES);
            }
        }
    }
    m
}

/// A glazed tile with soft edges, its back at z = 0.
fn tile(wide: f64, high: f64, thick: f64) -> PieceMesh {
    let (e, g) = (0.004, 0.0008);
    let r = |g: f64, z: f64| [v3(g, g, z), v3(wide - g, g, z), v3(wide - g, high - g, z), v3(g, high - g, z)];
    let (low, top) = (r(g, 0.0), r(g + e, thick));
    let mut m = PieceMesh::default();
    face_marked(&mut m, &top, SEEN);
    face_marked(&mut m, &[low[3], low[2], low[1], low[0]], TOUCHES);
    for k in 0..4 {
        let j = (k + 1) % 4;
        face_marked(&mut m, &[low[k], low[j], top[j], top[k]], 0.3);
    }
    m
}

/// What is left of a field after the holes are cut out of it.
fn cut(x: [f64; 2], y: [f64; 2], holes: &[Hole]) -> Vec<Hole> {
    let mut left = vec![[x, y]];
    for h in holes {
        left = left
            .into_iter()
            .flat_map(|[x, y]| {
                if h[0][0] >= x[1] || h[0][1] <= x[0] || h[1][0] >= y[1] || h[1][1] <= y[0] {
                    return vec![[x, y]];
                }
                let mid = [x[0].max(h[0][0]), x[1].min(h[0][1])];
                vec![[[x[0], h[0][0]], y], [[h[0][1], x[1]], y], [mid, [y[0], h[1][0]]], [mid, [h[1][1], y[1]]]]
            })
            .filter(|[x, y]| x[1] - x[0] > 0.012 && y[1] - y[0] > 0.012)
            .collect();
    }
    left
}

/// Something upholstered: a box with round edges that swells by `puff` in the middle of its sides.
fn soft(lo: DVec3, hi: DVec3, round: f64, puff: f64) -> PieceMesh {
    let (c, h) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
    let r = round.min(h.min_element() * 0.95);
    let steps = [-1.0, -0.92, -0.72, -0.36, 0.0, 0.36, 0.72, 0.92, 1.0];
    let mut m = PieceMesh::default();
    for ax in 0..3 {
        for s in [-1.0, 1.0] {
            let at = |a: f64, b: f64| {
                let mut q = DVec3::ZERO;
                q[ax] = s;
                q[(ax + 1) % 3] = a * s;
                q[(ax + 2) % 3] = b;
                // onto a smaller box, and out from there by the radius
                let on = q * h;
                let core = on.clamp(-(h - r), h - r);
                let swell = (1.0 - a * a) * (1.0 - b * b) * puff;
                let mut p = core + (on - core).normalize_or_zero() * r;
                p[ax] += s * swell;
                c + p
            };
            for i in 0..steps.len() - 1 {
                for j in 0..steps.len() - 1 {
                    let (a, b) = ([steps[i], steps[i + 1]], [steps[j], steps[j + 1]]);
                    face_marked(&mut m, &[at(a[0], b[0]), at(a[1], b[0]), at(a[1], b[1]), at(a[0], b[1])], 0.3);
                }
            }
        }
    }
    outward(m)
}

struct Site {
    m: BuildingModel,
    r: Rng,
}

impl Site {
    /// Puts a mesh made on a face where it belongs.
    fn on(&mut self, f: &Face, at: DVec3, mesh: PieceMesh, stuff: Stuff, tint: f32) {
        self.m.tint = tint;
        let id = self.m.shape(mesh, stuff);
        self.m.stand(id, f.p(at), f.yaw);
        self.m.tint = 0.0;
    }

    fn put(&mut self, mesh: PieceMesh, stuff: Stuff, tint: f32) {
        self.m.tint = tint;
        self.m.once(mesh, stuff);
        self.m.tint = 0.0;
    }

    /// The masonry of a wall: outside in one skin with its render, between rooms in brick.
    fn masonry(&mut self, w: &Wall, sunk: f64) {
        if w.out == 0.0 {
            let f = w.face(1.0);
            let holes: Vec<Hole> = w.gaps.iter().map(|g| { let u = [f.u(g.u()[0]), f.u(g.u()[1])]; [[u[0].min(u[1]), u[0].max(u[1])], [-1.0, g.high]] }).collect();
            for [x, y] in cut([0.0, f.long], [-0.1, HEAD - 0.1], &holes) {
                let mut b = block(v3(x[0], y[0], -w.thick() + COATED), v3(x[1], y[1], -COATED), 0.0);
                b.vertices.iter_mut().for_each(|v| v.edge = TOUCHES);
                self.on(&f, DVec3::ZERO, b, Stuff::Brick, 0.0);
            }
            return;
        }
        let f = w.face(w.out);
        let mut gaps: Vec<&Gap> = w.gaps.iter().collect();
        gaps.sort_by(|a, b| f.u(a.mid).total_cmp(&f.u(b.mid)));
        let porch = w.gaps.iter().any(|g| g.fill == Fill::Arch);
        let mut cuts = vec![0.0];
        cuts.extend(gaps.windows(2).map(|g| {
            let e = |g: &Gap, s: f64| f.u(g.mid) + s * g.wide * 0.5;
            0.5 * (e(g[0], 1.0) + e(g[1], -1.0))
        }));
        cuts.push(f.long);
        for (k, c) in cuts.windows(2).enumerate() {
            let hole = gaps.get(k).map(|g| opening_outline(f.u(g.mid), g.sill, g.wide, g.high - if g.fill == Fill::Window { 0.0 } else { g.sill }, if g.fill == Fill::Arch { OpeningHead::Round } else { OpeningHead::Flat }, 20));
            let thick = w.thick() - if porch { 0.0 } else { COATED };
            let p = wall_panel([c[0], c[1]], [-sunk, HEAD], thick, hole.as_deref(), false);
            self.on(&f, DVec3::ZERO, if porch { seen_from_behind(p) } else { p }, Stuff::Stucco, WHITE);
        }
        for g in gaps {
            self.stand_in(&f, g, w.thick());
        }
    }

    /// Windows and what is carved round the openings outside.
    fn stand_in(&mut self, f: &Face, g: &Gap, thick: f64) {
        let (w, h) = (g.wide, g.high);
        let at = v3(f.u(g.mid), g.sill, 0.0);
        match g.fill {
            Fill::Window => {
                for (stuff, tint, mesh) in casement(w, h, OpeningHead::Flat) {
                    self.on(f, at - DVec3::Z * 0.19, mesh, stuff, if stuff == Stuff::Glass { CLEAR } else { tint });
                }
                self.on(f, at, architrave(w, h, OpeningHead::Flat, &frame_profile(0.15, 0.05)), PALE, 0.0);
                self.on(f, at - DVec3::Y * 0.075, window_sill(w + 0.34, 0.075, 0.10, 0.18), PALE, 0.0);
                // a board of marble inside
                self.on(f, at, soft_box(v3(-w * 0.5 - 0.10, -0.052, -thick - 0.05), v3(w * 0.5 + 0.10, 0.004, -0.27), 0.008), Stuff::Marble, 0.0);
                let leaf = w * 0.5 - 0.006;
                for s in [-1.0, 1.0] {
                    let a = 0.03 + 0.05 * self.r.next();
                    let turn = if s > 0.0 { -a } else { PI + a };
                    let hinge = at + v3(s * (w * 0.5 + 0.004), 0.01, 0.066 + if s > 0.0 { 0.0 } else { 0.038 });
                    for (stuff, tint, mesh) in shutter(leaf, h - 0.02, false) {
                        self.m.tint = tint;
                        let id = self.m.shape(mesh, stuff);
                        self.m.stand(id, f.p(hinge), f.yaw + turn);
                    }
                }
                self.m.tint = 0.0;
            }
            Fill::Door(..) => self.on(f, at, architrave(w, h, OpeningHead::Flat, &frame_profile(0.19, 0.06)), PALE, 0.0),
            Fill::Arch => {
                // a capping stone where the arch springs, and a ring of cut stone on it
                let (half, spring) = (w * 0.5, h - w * 0.5);
                for s in [-1.0, 1.0] {
                    let x = [s * half - 0.05 * s, s * (half + 0.28)];
                    self.on(f, at, soft_box(v3(x[0].min(x[1]), spring - 0.13, -thick - 0.03), v3(x[0].max(x[1]), spring, 0.05), 0.012), PALE, 0.0);
                }
                let n = 13;
                for i in 0..n {
                    let a = [i, i + 1].map(|k| PI * f64::from(k) / f64::from(n) + if k == i { 0.002 } else { -0.002 });
                    let far = half + if i == n / 2 { 0.32 } else { 0.25 };
                    let p = |a: f64, r: f64| v2(a.cos() * r, spring + a.sin() * r);
                    let mid = (a[0] + a[1]) * 0.5;
                    let stone = plate(&[p(a[0], half - 0.012), p(a[0], far), p(mid, far), p(a[1], far), p(a[1], half - 0.012), p(mid, half - 0.012)], -0.10, if i == n / 2 { 0.05 } else { 0.03 }, 0.010);
                    self.on(f, at, stone, PALE, 0.0);
                }
            }
            Fill::Passage => {}
        }
    }

    /// Tiles, plaster and floor of a room, and its ceiling. `glaze` is the colour of the floor's
    /// border and of the row that ends the tiles; `high` is how far they go up.
    fn room(&mut self, x: [f64; 2], z: [f64; 2], glaze: f32, high: f64) {
        for w in walls() {
            for dir in [-1.0, 1.0] {
                let c = if dir > 0.0 { w.at[1] } else { w.at[0] };
                let (mine, along) = if w.along { (z, x) } else { (x, z) };
                let near = if dir > 0.0 { mine[0] } else { mine[1] };
                if (c - near).abs() > 1e-6 || w.span[0] >= along[1] - 1e-6 || w.span[1] <= along[0] + 1e-6 {
                    continue;
                }
                let mut f = w.face(dir);
                // only the stretch in this room
                let part = [w.span[0].max(along[0]), w.span[1].min(along[1])];
                let from = [f.u(part[0]), f.u(part[1])];
                let from = [from[0].min(from[1]), from[0].max(from[1])];
                f.at -= DMat3::from_rotation_y(f.yaw) * DVec3::Z * COATED;
                // the splay of an outer wall is wider inside
                let grow = if w.out == 0.0 { 0.0 } else { 0.05 };
                let holes: Vec<Hole> = w
                    .gaps
                    .iter()
                    .map(|g| {
                        let u = [f.u(g.u()[0]), f.u(g.u()[1])];
                        let low = if g.walks() { -1.0 } else { g.sill - grow };
                        let top = if g.walks() { g.high } else { g.sill + g.high };
                        [[u[0].min(u[1]) - grow, u[0].max(u[1]) + grow], [low, top + grow]]
                    })
                    .collect();
                self.tiles(&f, from, high, glaze, &holes);
                self.on(&f, DVec3::ZERO, sheet(from, [high, CEILING], &holes, COATED), Stuff::Plaster, 0.0);
            }
        }
        // a hollow moulding under the ceiling
        let path = [v3(x[0], CEILING, z[1]), v3(x[0], CEILING, z[0]), v3(x[1], CEILING, z[0]), v3(x[1], CEILING, z[1])];
        let cove: Vec<DVec2> = [(0.0, -0.13), (0.012, -0.13), (0.016, -0.115), (0.025, -0.07), (0.05, -0.035), (0.085, -0.016), (0.10, -0.012), (0.10, 0.0), (0.0, 0.0)].iter().map(|p| v2(p.0, p.1)).collect();
        let long = path[0].distance(path[1]) > 0.0;
        let turned: Vec<DVec3> = if long { path.iter().rev().copied().collect() } else { path.into() };
        for k in 0..4 {
            let (a, b) = (turned[k], turned[(k + 1) % 4]);
            let d = (b - a).normalize();
            let inward = v3((x[0] + x[1]) * 0.5, CEILING, (z[0] + z[1]) * 0.5) - (a + b) * 0.5;
            let side = d.cross(DVec3::Y);
            let s = if side.dot(inward) > 0.0 { 1.0 } else { -1.0 };
            // mitred: each profile point runs in as far as it stands out
            let row = |q: DVec2| [a + side * s * q.x + d * q.x + DVec3::Y * q.y, b + side * s * q.x - d * q.x + DVec3::Y * q.y];
            let mut m = PieceMesh::default();
            for i in 0..cove.len() {
                let (p, q) = (row(cove[i]), row(cove[(i + 1) % cove.len()]));
                face_marked(&mut m, &[p[0], p[1], q[1], q[0]], if i + 2 < cove.len() { SEEN } else { TOUCHES });
            }
            let ends = [0, 1].map(|e| cove.iter().map(|q| row(*q)[e]).collect::<Vec<_>>());
            for i in 1..cove.len() - 1 {
                for e in &ends {
                    face_marked(&mut m, &[e[0], e[i], e[i + 1]], TOUCHES);
                }
            }
            self.put(closed(m), Stuff::Plaster, 0.0);
        }
        // the ceiling, its face down
        let mut c = sheet([0.0, x[1] - x[0]], [0.0, z[1] - z[0]], &[], 0.02);
        let turn = DMat3::from_rotation_x(FRAC_PI_2);
        turn_mesh(&mut c, turn);
        let id = self.m.shape(c, Stuff::Plaster);
        self.m.place(id, v3(x[0], CEILING + 0.02, z[0]), DMat3::IDENTITY, DVec3::ONE);
        self.floor(x, z, glaze);
    }

    fn tiles(&mut self, f: &Face, x: [f64; 2], high: f64, glaze: f32, holes: &[Hole]) {
        let cap = 0.075;
        let rows = ((high - cap) / 0.2).round().max(1.0);
        let step = (high - cap) / rows;
        let n = ((x[1] - x[0]) / 0.2).round().max(1.0);
        let wide = (x[1] - x[0]) / n;
        for j in 0..rows as usize {
            for i in 0..n as usize {
                let (a, b) = (x[0] + wide * i as f64, step * j as f64);
                for [x, y] in cut([a, a + wide], [b, b + step], holes) {
                    self.on(f, v3(x[0], y[0], 0.0), tile(x[1] - x[0], y[1] - y[0], COATED + 0.003), Stuff::GlazedTile, 0.9);
                }
            }
        }
        // a rounded row ends them
        let half = (x[1] - x[0]) / (n * 0.5).ceil();
        for i in 0..(n * 0.5).ceil() as usize {
            let a = x[0] + half * i as f64;
            for [x, y] in cut([a, a + half], [high - cap, high], holes) {
                if y[1] - y[0] < cap - 0.001 {
                    continue;
                }
                let p = [v2(0.0, 0.0), v2(0.024, 0.004), v2(0.030, 0.018), v2(0.030, 0.045), v2(0.024, 0.064), v2(0.010, cap - 0.001), v2(0.0, cap - 0.001)];
                let bar = outward(sweep(&p, &[v3(x[0] + 0.001, 0.0, 0.0), v3(x[1] - 0.001, 0.0, 0.0)], DVec3::Y, false));
                self.on(f, v3(0.0, y[0], 0.0), bar, Stuff::GlazedTile, glaze);
            }
        }
    }

    /// Square tiles underfoot with a border.
    fn floor(&mut self, x: [f64; 2], z: [f64; 2], glaze: f32) {
        let n = [x, z].map(|r| ((r[1] - r[0]) / 0.3).round() as usize);
        let s = v2((x[1] - x[0]) / n[0] as f64, (z[1] - z[0]) / n[1] as f64);
        let mut t = tile(s.x, s.y, 0.02);
        turn_mesh(&mut t, DMat3::from_rotation_x(-FRAC_PI_2));
        let id = self.m.shape(t, Stuff::GlazedTile);
        for i in 0..n[0] {
            for j in 0..n[1] {
                let edge = i.min(n[0] - 1 - i).min(j.min(n[1] - 1 - j));
                self.m.tint = if edge == 1 { glaze } else { 0.9 };
                self.m.place(id, v3(x[0] + s.x * i as f64, -0.02 + self.r.pm(0.0006), z[0] + s.y * (j + 1) as f64), DMat3::IDENTITY, DVec3::ONE);
            }
        }
        self.m.tint = 0.0;
        let mut bed = block(v3(x[0], -0.12, z[0]), v3(x[1], -0.022, z[1]), 0.0);
        bed.vertices.iter_mut().filter(|v| v.normal[1] < 0.9).for_each(|v| v.edge = TOUCHES);
        self.put(bed, Stuff::Mortar, 0.0);
    }

    /// Lining, leaves and threshold of a doorway.
    fn doorway(&mut self, w: &Wall, g: &Gap) {
        let (from, to) = (w.at[0], w.at[1]);
        let f = w.face(1.0);
        let at = v3(f.u(g.mid), 0.0, 0.0);
        let (half, h, t) = (g.wide * 0.5, g.high, to - from);
        self.on(&f, at, soft_box(v3(-half, -0.10, -t), v3(half, 0.006, 0.0), 0.006), Stuff::Marble, 0.0);
        // boards against the masonry, and a moulded frame where a room looks at it
        if w.out == 0.0 {
            for s in [-1.0, 1.0] {
                let x = [s * half, s * (half - 0.03)];
                self.on(&f, at, block(v3(x[0].min(x[1]), 0.006, -t - 0.01), v3(x[0].max(x[1]), h - 0.03, 0.01), 0.003), Stuff::PaintedWood, FRAME);
            }
            self.on(&f, at, block(v3(-half, h - 0.03, -t - 0.01), v3(half, h, 0.01), 0.003), Stuff::PaintedWood, FRAME);
        }
        let trim = |site: &mut Self, dir: f64| {
            let f = w.face(dir);
            let grow = if w.out == 0.0 { 0.0 } else { 0.10 };
            let at = v3(f.u(g.mid), 0.0, COATED * f64::from(u8::from(w.out == 0.0)));
            site.on(&f, at, architrave(g.wide + grow, h + grow * 0.5, OpeningHead::Flat, &frame_profile(0.11, 0.028)), Stuff::PaintedWood, FRAME);
        };
        if w.out <= 0.0 {
            trim(self, 1.0);
        }
        if w.out >= 0.0 {
            trim(self, -1.0);
        }
        let Fill::Door(leaves, dir) = g.fill else { return };
        // the frame the leaves hang in
        let f = w.face(f64::from(dir));
        let mid = f.u(g.mid);
        let back = if w.out == 0.0 { 0.012 } else { -t * 0.45 };
        let clear = half - 0.032;
        if w.out != 0.0 {
            let o = opening_outline(0.0, 0.0, g.wide, h, OpeningHead::Flat, 4);
            let mut ring = frame_ring(&o, 0.045, -0.07, 0.0, 0.01);
            // no bar across the floor
            ring = without(ring, |p| p.y < 0.05 && p.x.abs() < half - 0.05);
            self.on(&f, v3(mid, 0.006, back), ring, Stuff::PaintedWood, SHUTTER);
        }
        let wide = clear * 2.0 / f64::from(leaves) - 0.004;
        for k in 0..leaves {
            let s = if k == 0 { -1.0 } else { 1.0 };
            let open = 1.62 + 0.10 * self.r.next();
            // turns out of the wall about its edge
            let hinge = v3(mid + s * clear, 0.014, back);
            let yaw = if s < 0.0 { -open } else { PI + open };
            for (stuff, tint, mesh) in leaf(wide, h - 0.05, s < 0.0, w.out != 0.0) {
                self.m.tint = tint;
                let id = self.m.shape(mesh, stuff);
                self.m.stand(id, f.p(hinge), f.yaw + yaw);
            }
            self.m.tint = 0.0;
        }
    }

    fn whole(&mut self, m: &BuildingModel, at: DVec3, yaw: f64) {
        self.m.append(m, at, yaw);
    }
}

/// Keeps the triangles whose middle does not lie in `gone`.
fn without(mut m: PieceMesh, gone: impl Fn(DVec3) -> bool) -> PieceMesh {
    let at = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
    m.indices = m.indices.chunks_exact(3).filter(|t| !gone((at(t[0]) + at(t[1]) + at(t[2])) / 3.0)).flatten().copied().collect();
    m
}

fn closed(mut m: PieceMesh) -> PieceMesh {
    let edges: Vec<f32> = m.vertices.iter().map(|v| v.edge).collect();
    m = outward(m);
    m.vertices.iter_mut().zip(edges).for_each(|(v, e)| v.edge = e);
    m
}

fn turn_mesh(m: &mut PieceMesh, t: DMat3) {
    for v in &mut m.vertices {
        let f = |q: [f32; 3]| (t * DVec3::from(q.map(f64::from))).as_vec3().to_array();
        (v.pos, v.normal) = (f(v.pos), f(v.normal));
    }
}

/// A door leaf hung at x = 0, reaching to +x: a panel below, panes above, a brass plate and a
/// handle on both sides. `left` says on which face the bead lies.
fn leaf(wide: f64, high: f64, left: bool, outer: bool) -> Vec<(Stuff, f32, PieceMesh)> {
    let (mut wood, mut glass, mut brass) = (PieceMesh::default(), PieceMesh::default(), PieceMesh::default());
    let t = 0.022;
    let (stile, foot, mid) = (0.095f64.min(wide * 0.17), 0.21, 0.92);
    let frame = |m: &mut PieceMesh, a: DVec2, b: DVec2| join(m, &soft_box(a.extend(-t), b.extend(t), 0.004));
    frame(&mut wood, v2(0.0, 0.0), v2(stile, high));
    frame(&mut wood, v2(wide - stile, 0.0), v2(wide, high));
    for y in [[0.0, foot], [mid, mid + 0.13], [high - 0.11, high]] {
        frame(&mut wood, v2(stile, y[0]), v2(wide - stile, y[1]));
    }
    // a raised panel
    let (a, b) = (v2(stile, foot), v2(wide - stile, mid));
    join(&mut wood, &block(a.extend(-0.009), b.extend(0.009), 0.0));
    for s in [-1.0, 1.0] {
        let z: [f64; 2] = [s * 0.009, s * 0.017];
        join(&mut wood, &soft_box((a + 0.045).extend(z[0].min(z[1])), (b - 0.045).extend(z[0].max(z[1])), 0.004));
    }
    // panes, two across and three up
    let (lo, hi) = (v2(stile, mid + 0.13), v2(wide - stile, high - 0.11));
    join(&mut glass, &plate(&[lo, v2(hi.x, lo.y), hi, v2(lo.x, hi.y)], -0.002, 0.002, 0.0));
    let across = if wide > 0.6 { 2 } else { 1 };
    for k in 1..across {
        let x = lo.x + (hi.x - lo.x) * f64::from(k) / f64::from(across);
        join(&mut wood, &soft_box(v3(x - 0.012, lo.y, -0.014), v3(x + 0.012, hi.y, 0.014), 0.005));
    }
    for k in 1..3 {
        let y = lo.y + (hi.y - lo.y) * f64::from(k) / 3.0;
        join(&mut wood, &soft_box(v3(lo.x, y - 0.012, -0.014), v3(hi.x, y + 0.012, 0.014), 0.005));
    }
    for s in [-1.0, 1.0] {
        let x = wide - stile * 0.5;
        let c = v3(x, 1.02, s * t);
        join(&mut brass, &soft_box(c + v3(-0.022, -0.11, -0.003), c + v3(0.022, 0.11, 0.003), 0.002));
        join(&mut brass, &tube(&[c, c + v3(0.0, 0.0, s * 0.045), c + v3(-0.02, 0.0, s * 0.058), c + v3(-0.115, 0.004, s * 0.056)], 0.0085, 7));
        // against shoes and trolleys
        join(&mut brass, &soft_box(v3(0.03, 0.03, s * (t + 0.001) - 0.0015), v3(wide - 0.03, 0.19, s * (t + 0.001) + 0.0015), 0.001));
    }
    for y in [0.22, high * 0.5, high - 0.25] {
        join(&mut brass, &tube(&[v3(0.0, y, if left { -t } else { t }), v3(0.0, y + 0.10, if left { -t } else { t })], 0.009, 7));
    }
    let paint = if outer { SHUTTER } else { FRAME };
    vec![(Stuff::PaintedWood, paint, wood), (Stuff::Glass, CLEAR, glass), (Stuff::Bronze, 0.0, brass)]
}

fn enamel(m: &mut BuildingModel, p: PieceMesh) {
    m.tint = coat(boat::WHITE);
    m.once(p, COAT);
    m.tint = 0.0;
}

fn cloth(m: &mut BuildingModel, p: PieceMesh, tint: f32) {
    m.tint = tint;
    m.once(p, Stuff::Cloth);
    m.tint = 0.0;
}

const LINEN: f32 = 0.1;
const BLANKET: f32 = 0.55;
const NAVY: f32 = 0.7;

/// Height of a mattress, of the couch and of the operating table.
pub const MATTRESS: f64 = 0.62;
pub const COUCH: f64 = 0.74;
pub const TABLE: f64 = 0.90;

/// An iron ward bed, its head towards -z, 2 m by 0.9 m.
fn bed(m: &mut BuildingModel, r: &mut Rng) {
    let (x, z) = (0.43, 0.98);
    for (z, high) in [(-z, 1.12), (z, 0.92)] {
        let e = 0.10;
        let mut hoop = vec![v3(-x, 0.09, z), v3(-x, high - e, z)];
        hoop.extend((1..=5).map(|i| { let a = FRAC_PI_2 * f64::from(i) / 5.0; v3(-x + e - e * a.cos(), high - e + e * a.sin(), z) }));
        hoop.extend((0..=5).map(|i| { let a = FRAC_PI_2 * (1.0 - f64::from(i) / 5.0); v3(x - e + e * a.cos(), high - e + e * a.sin(), z) }));
        hoop.push(v3(x, 0.09, z));
        enamel(m, tube(&hoop, 0.017, 9));
        let mut bars = tube(&[v3(-x, 0.50, z), v3(x, 0.50, z)], 0.012, 7);
        for i in 1..7 {
            let q = -x + 2.0 * x * f64::from(i) / 7.0;
            join(&mut bars, &tube(&[v3(q, 0.50, z), v3(q, high, z)], 0.0075, 6));
        }
        enamel(m, bars);
        for sx in [-1.0, 1.0] {
            // a castor in its fork
            m.once(outward(turned(&lathe(&[v2(0.0, -0.014), v2(0.034, -0.014), v2(0.042, -0.007), v2(0.042, 0.007), v2(0.034, 0.014), v2(0.0, 0.014)], DVec3::ZERO, 16), DMat3::from_rotation_z(FRAC_PI_2), v3(sx * x, 0.042, z + 0.012))), Stuff::Dark);
            m.once(tube(&[v3(sx * x, 0.04, z + 0.012), v3(sx * x, 0.10, z)], 0.011, 6), Stuff::Aluminium);
            m.once(lathe(&[v2(0.0, high - 0.004), v2(0.0, high - 0.004)], v3(sx * x, 0.0, z), 5), IRON);
        }
    }
    let mut frame = PieceMesh::default();
    for sx in [-1.0, 1.0] {
        join(&mut frame, &soft_box(v3(sx * (x - 0.012) - 0.012, 0.40, -z), v3(sx * (x - 0.012) + 0.012, 0.455, z), 0.004));
    }
    for i in 0..9 {
        let q = -z + 2.0 * z * (f64::from(i) + 0.5) / 9.0;
        join(&mut frame, &soft_box(v3(-x, 0.43, q - 0.02), v3(x, 0.44, q + 0.02), 0.002));
    }
    enamel(m, frame);
    cloth(m, soft(v3(-0.44, 0.45, -0.96), v3(0.44, MATTRESS - 0.01, 0.96), 0.05, 0.006), LINEN);
    // the pillow with a dent where a head was
    let mut pillow = soft(v3(-0.33, MATTRESS - 0.012, -0.90), v3(0.33, MATTRESS + 0.105, -0.50), 0.055, 0.02);
    let dent = r.pm(0.06);
    for v in &mut pillow.vertices {
        let d = v2(f64::from(v.pos[0]) - dent, (f64::from(v.pos[2]) + 0.69) * 1.5).length();
        v.pos[1] -= (0.03 * (-(d / 0.14).powi(2)).exp()) as f32 * f32::from(u8::from(v.normal[1] > 0.0));
    }
    cloth(m, pillow, LINEN);
    // sheet turned down over a blanket that hangs to both sides
    let over = |z: [f64; 2], lift: f64, drop: f64, seed: f64| {
        let line: Vec<DVec2> = [(-1.0, -drop), (-1.0, -drop * 0.5), (-1.0, -0.05), (-0.97, -0.012), (-0.90, 0.0), (-0.45, 0.004), (0.0, 0.006), (0.45, 0.004), (0.90, 0.0), (0.97, -0.012), (1.0, -0.05), (1.0, -drop * 0.5), (1.0, -drop)].iter().map(|p| v2(p.0 * (0.452 + lift), MATTRESS + lift + p.1)).collect();
        let n = 18;
        let wave = |i: usize, k: usize, t: f64| {
            let side = (line[k].y - MATTRESS).min(0.0).abs();
            v3(line[k].x + line[k].x.signum() * side * 0.10 * (t * 23.0 + seed + i as f64 * 0.01).sin(), line[k].y + 0.0035 * (t * 9.0 + k as f64 * 1.7 + seed).sin(), 0.0)
        };
        let row = |i: usize, thick: f64| -> Vec<DVec3> {
            let t = i as f64 / n as f64;
            let q = z[0] + (z[1] - z[0]) * t;
            (0..line.len()).map(|k| { let p = wave(i, k, q); let out = v2(if line[k].y < MATTRESS - 0.02 { p.x.signum() } else { 0.0 }, if line[k].y < MATTRESS - 0.02 { 0.0 } else { 1.0 }); v3(p.x + out.x * thick, p.y + out.y * thick, q) }).collect()
        };
        let mut m = PieceMesh::default();
        for i in 0..n {
            let (a, b, c, d) = (row(i, 0.007), row(i + 1, 0.007), row(i, 0.0), row(i + 1, 0.0));
            for k in 0..line.len() - 1 {
                face_marked(&mut m, &[a[k], b[k], b[k + 1], a[k + 1]], 0.3);
                face_marked(&mut m, &[c[k + 1], d[k + 1], d[k], c[k]], 0.3);
                if i == 0 {
                    face_marked(&mut m, &[a[k + 1], c[k + 1], c[k], a[k]], 0.3);
                }
                if i + 1 == n {
                    face_marked(&mut m, &[b[k], d[k], d[k + 1], b[k + 1]], 0.3);
                }
            }
            for k in [0, line.len() - 1] {
                let q = [a[k], c[k], d[k], b[k]];
                face_marked(&mut m, &if k == 0 { [q[0], q[1], q[2], q[3]] } else { [q[3], q[2], q[1], q[0]] }, 0.3);
            }
        }
        closed(m)
    };
    let s = r.next() * 6.0;
    cloth(m, over([-0.42, 0.965], 0.004, 0.24, s), LINEN);
    cloth(m, over([-0.16, 0.970], 0.016, 0.21, s), BLANKET);
    cloth(m, over([-0.30, -0.08], 0.028, 0.19, s), LINEN);
    // the card at its foot
    m.once(soft_box(v3(-0.11, 0.60, 1.0), v3(0.11, 0.88, 1.006), 0.002), Stuff::Timber);
    m.once(soft_box(v3(-0.095, 0.62, 1.0062), v3(0.095, 0.85, 1.008), 0.0006), Stuff::Marble);
}

fn turned(m: &PieceMesh, t: DMat3, at: DVec3) -> PieceMesh {
    let mut m = m.clone();
    turn_mesh(&mut m, t);
    for v in &mut m.vertices {
        v.pos = (DVec3::from(v.pos.map(f64::from)) + at).as_vec3().to_array();
    }
    m
}

/// A curtain rail over the side of a bed, with the curtain pushed to the wall at z = 0. It runs
/// along +z for `long` and hangs from the ceiling.
fn curtain(m: &mut BuildingModel, long: f64, r: &mut Rng) {
    let y = 2.12;
    m.once(tube(&[v3(0.0, y, 0.0), v3(0.0, y, long)], 0.0125, 8), Stuff::Aluminium);
    for z in [0.35, long - 0.02] {
        m.once(tube(&[v3(0.0, y, z), v3(0.0, CEILING - 0.002, z)], 0.007, 6), Stuff::Aluminium);
    }
    m.once(lathe(&[v2(0.0, -0.016), v2(0.012, -0.012), v2(0.017, 0.0), v2(0.012, 0.012), v2(0.0, 0.016)], v3(0.0, y, long + 0.012), 10), Stuff::Aluminium);
    // eleven folds close together, wider at the foot
    let (folds, wide) = (11.0, 0.62);
    let n = 132;
    let seed = r.next() * 9.0;
    let at = |i: usize, h: f64, off: f64| {
        let t = i as f64 / f64::from(n);
        let a = t * folds * TAU;
        let deep = (0.030 + 0.026 * h) * (1.0 + 0.35 * (t * 17.0 + seed).sin());
        let lean = 0.012 * h * (t * 5.0 + seed).cos();
        let side = v2(a.sin() * deep + off * (0.5 + 0.5 * a.cos().abs()), 0.06 + t * wide * (1.0 + 0.05 * h) + 0.014 * (a * 2.0).sin() * h);
        v3(side.x + lean, 0.0, side.y)
    };
    let rows = [0.0, 0.03, 0.10, 0.3, 0.6, 0.85, 0.985, 1.0];
    let (top, foot) = (y - 0.03, 0.32);
    let point = |i: usize, k: usize, off: f64| at(i, rows[k], off) + DVec3::Y * (top + (foot - top) * rows[k]);
    let mut c = PieceMesh::default();
    for i in 0..n as usize {
        for k in 0..rows.len() - 1 {
            for (off, flip) in [(0.002, false), (-0.002, true)] {
                let q = [point(i, k, off), point(i + 1, k, off), point(i + 1, k + 1, off), point(i, k + 1, off)];
                face_marked(&mut c, &if flip { q } else { [q[3], q[2], q[1], q[0]] }, 0.3);
            }
        }
        if i % 12 == 3 {
            let p = point(i, 0, 0.0);
            let ring: Vec<DVec3> = (0..=10).map(|j| TAU * f64::from(j) / 10.0).map(|a| v3(0.019 * a.cos(), y + 0.019 * a.sin() - 0.004, p.z)).collect();
            m.once(tube(&ring, 0.0022, 4), Stuff::Aluminium);
        }
    }
    cloth(m, smooth(c), LINEN);
}

/// Rounds the normals of a cloth whose two faces lie close together.
fn smooth(mut m: PieceMesh) -> PieceMesh {
    let key = |p: [f32; 3]| p.map(|v| (v * 20000.0).round() as i64);
    let mut sum = std::collections::HashMap::<_, DVec3>::new();
    for v in &m.vertices {
        *sum.entry(key(v.pos)).or_default() += DVec3::from(v.normal.map(f64::from));
    }
    for v in &mut m.vertices {
        v.normal = sum[&key(v.pos)].normalize_or(DVec3::Z).as_vec3().to_array();
    }
    m
}

/// A stool that screws up and down.
fn stool(m: &mut BuildingModel) {
    cloth(m, lathe(&[v2(0.0, 0.485), v2(0.150, 0.485), v2(0.170, 0.497), v2(0.176, 0.515), v2(0.168, 0.533), v2(0.13, 0.546), v2(0.0, 0.550)], DVec3::ZERO, 26), NAVY);
    m.once(lathe(&[v2(0.0, 0.468), v2(0.155, 0.468), v2(0.155, 0.486), v2(0.0, 0.486)], DVec3::ZERO, 22), Stuff::Aluminium);
    m.once(lathe(&[v2(0.013, 0.20), v2(0.013, 0.47)], DVec3::ZERO, 10), Stuff::Aluminium);
    for k in 0..4 {
        let t = DMat3::from_rotation_y(TAU * (f64::from(k) + 0.5) / 4.0);
        enamel(m, bent(&[t * v3(0.03, 0.31, 0.0), t * v3(0.09, 0.29, 0.0), t * v3(0.15, 0.16, 0.0), t * v3(0.205, 0.012, 0.0)], 0.0105, 7));
    }
    enamel(m, tube(&(0..=24).map(|i| TAU * f64::from(i) / 24.0).map(|a| v3(a.cos(), 0.0, a.sin()) * 0.163 + DVec3::Y * 0.135).collect::<Vec<_>>(), 0.008, 6));
    enamel(m, lathe(&[v2(0.0, 0.20), v2(0.026, 0.20), v2(0.034, 0.215), v2(0.034, 0.315), v2(0.022, 0.33), v2(0.0, 0.33)], DVec3::ZERO, 14));
}

/// The couch of the treatment room: its head, raised a little, towards -z.
fn couch(m: &mut BuildingModel) {
    for (x, z) in [(-0.26, -0.80), (0.26, -0.80), (-0.26, 0.80), (0.26, 0.80)] {
        enamel(m, tube(&[v3(x, 0.02, z), v3(x, 0.63, z)], 0.017, 9));
        m.once(lathe(&[v2(0.0, 0.0), v2(0.026, 0.0), v2(0.026, 0.02), v2(0.018, 0.035), v2(0.0, 0.035)], v3(x, 0.0, z), 12), Stuff::Dark);
    }
    let mut rails = PieceMesh::default();
    for x in [-0.26, 0.26] {
        join(&mut rails, &tube(&[v3(x, 0.24, -0.80), v3(x, 0.24, 0.80)], 0.010, 7));
        join(&mut rails, &soft_box(v3(x - 0.014, 0.60, -0.92), v3(x + 0.014, 0.645, 0.92), 0.004));
    }
    for z in [-0.80, 0.80] {
        join(&mut rails, &tube(&[v3(-0.26, 0.24, z), v3(0.26, 0.24, z)], 0.010, 7));
        join(&mut rails, &soft_box(v3(-0.26, 0.60, z - 0.012), v3(0.26, 0.64, z + 0.012), 0.004));
    }
    enamel(m, rails);
    cloth(m, soft(v3(-0.32, 0.645, -0.38), v3(0.32, COUCH, 0.95), 0.035, 0.004), NAVY);
    let back = soft(v3(-0.32, 0.0, -0.58), v3(0.32, 0.095, 0.0), 0.035, 0.004);
    cloth(m, turned(&back, DMat3::from_rotation_x(0.34), v3(0.0, 0.645, -0.385)), NAVY);
    // clean paper from a roll
    let paper = [v3(0.0, 0.925, -0.90), v3(0.0, 0.750, -0.40), v3(0.0, COUCH + 0.006, -0.33), v3(0.0, COUCH + 0.006, 0.30), v3(0.0, COUCH + 0.006, 0.80)];
    m.once(outward(sweep(&[v2(-0.24, -0.0012), v2(0.24, -0.0012), v2(0.24, 0.0012), v2(-0.24, 0.0012)], &paper, DVec3::Y, false)), Stuff::Marble);
    m.once(outward(turned(&lathe(&[v2(0.0, -0.25), v2(0.05, -0.25), v2(0.05, 0.25), v2(0.0, 0.25)], DVec3::ZERO, 18), DMat3::from_rotation_z(FRAC_PI_2), v3(0.0, 0.86, -0.99))), Stuff::Marble);
}

/// A cupboard with glass doors, 0.9 m wide and as high as a person, its back at z = 0.
fn cupboard(m: &mut BuildingModel, r: &mut Rng, wide: f64) {
    let (h, d, w) = (1.82, 0.38, wide * 0.5);
    let mut body = PieceMesh::default();
    for x in [-w, w - 0.02] {
        join(&mut body, &soft_box(v3(x, 0.10, 0.004), v3(x + 0.02, h, d - 0.02), 0.003));
    }
    join(&mut body, &soft_box(v3(-w, 0.10, 0.004), v3(w, h, 0.016), 0.002));
    for (y, t) in [(0.10, 0.025), (0.62, 0.025), (h - 0.03, 0.03)] {
        join(&mut body, &soft_box(v3(-w + 0.004, y, 0.004), v3(w - 0.004, y + t, d - 0.02), 0.003));
    }
    // a moulded head and turned feet
    join(&mut body, &soft_box(v3(-w - 0.02, h, 0.004), v3(w + 0.02, h + 0.035, d + 0.02), 0.010));
    for (x, z) in [(-w + 0.05, 0.06), (w - 0.05, 0.06), (-w + 0.05, d - 0.07), (w - 0.05, d - 0.07)] {
        join(&mut body, &lathe(&[v2(0.0, 0.0), v2(0.014, 0.0), v2(0.018, 0.02), v2(0.026, 0.09), v2(0.026, 0.10), v2(0.0, 0.10)], v3(x, 0.0, z), 10));
    }
    enamel(m, body);
    let (mut doors, mut panes) = (PieceMesh::default(), PieceMesh::default());
    for s in [-1.0, 1.0] {
        let x = [s * 0.002, s * (w - 0.002)];
        let (a, b) = (x[0].min(x[1]), x[0].max(x[1]));
        // drawers' worth of plain door below, a pane above
        join(&mut doors, &soft_box(v3(a, 0.105, d - 0.02), v3(b, 0.63, d), 0.004));
        let o = [v2(a, 0.645), v2(b, 0.645), v2(b, h - 0.005), v2(a, h - 0.005)];
        join(&mut doors, &frame_ring(&o, 0.045, d - 0.02, d, 0.005));
        join(&mut panes, &plate(&[v2(a + 0.04, 0.685), v2(b - 0.04, 0.685), v2(b - 0.04, h - 0.045), v2(a + 0.04, h - 0.045)], d - 0.012, d - 0.009, 0.0));
        for y in [0.40, 1.15] {
            m.once(lathe(&[v2(0.0, 0.0), v2(0.006, 0.0), v2(0.006, 0.012), v2(0.013, 0.020), v2(0.012, 0.030), v2(0.0, 0.034)], DVec3::ZERO, 10), Stuff::Bronze);
            let k = m.pieces.len() - 1;
            // out of the door
            m.pieces[k].m = [[1.0, 0.0, 0.0, (s * 0.03) as f32], [0.0, 0.0, -1.0, y as f32], [0.0, 1.0, 0.0, (d + 0.017) as f32]];
        }
    }
    enamel(m, doors);
    m.tint = CLEAR;
    m.once(panes, Stuff::Glass);
    m.tint = 0.0;
    for (k, y) in [0.645, 0.98, 1.31].into_iter().enumerate() {
        if k > 0 {
            m.once(block(v3(-w + 0.022, y - 0.012, 0.02), v3(w - 0.022, y, d - 0.05), 0.003), Stuff::Aluminium);
        }
        let mut x = -w + 0.08;
        while x < w - 0.07 {
            let z = 0.15 + r.pm(0.04);
            bottle(m, r, v3(x, y, z));
            x += 0.085 + 0.05 * r.next();
        }
    }
}

/// A chemist's bottle, a tin or a roll of bandage.
fn bottle(m: &mut BuildingModel, r: &mut Rng, at: DVec3) {
    let (kind, s) = (r.below(4), 0.85 + 0.35 * r.next());
    let mut line = |p: &[(f64, f64)], stuff: Stuff, tint: f32| {
        m.tint = tint;
        m.once(lathe(&p.iter().map(|q| v2(q.0 * s, q.1 * s)).collect::<Vec<_>>(), at, 14), stuff);
        m.tint = 0.0;
    };
    match kind {
        0 | 1 => {
            // brown or blue glass with a paper label and a stopper
            line(&[(0.0, 0.0), (0.030, 0.0), (0.033, 0.006), (0.033, 0.105), (0.026, 0.125), (0.013, 0.138), (0.012, 0.165), (0.017, 0.168), (0.017, 0.174), (0.0, 0.174)], if kind == 0 { Stuff::StainedGlass } else { Stuff::GlazedTile }, 0.1);
            line(&[(0.0332, 0.035), (0.0337, 0.035), (0.0337, 0.085), (0.0332, 0.085)], Stuff::Marble, 0.0);
            line(&[(0.0, 0.172), (0.010, 0.174), (0.018, 0.186), (0.016, 0.198), (0.0, 0.204)], Stuff::Marble, 0.0);
        }
        2 => {
            line(&[(0.0, 0.0), (0.036, 0.0), (0.036, 0.080), (0.0, 0.080)], COAT, coat(boat::WHITE));
            line(&[(0.0, 0.080), (0.0375, 0.080), (0.0375, 0.098), (0.034, 0.102), (0.0, 0.102)], Stuff::Steel, TEAL);
        }
        _ => line(&[(0.012, 0.0), (0.034, 0.0), (0.036, 0.003), (0.036, 0.057), (0.034, 0.060), (0.012, 0.060), (0.012, 0.0)], Stuff::Cloth, LINEN),
    }
}

/// A basin on the wall with two taps and a mirror over it; the wall is z = 0, the floor height 0.
fn basin(m: &mut BuildingModel) {
    let y = 0.84;
    let oval = |r: f64, h: f64, n: usize| -> Vec<DVec3> { (0..=n).map(|i| TAU * i as f64 / n as f64).map(|a| v3(a.cos() * r, h, 0.24 + a.sin() * r * 0.80)).collect() };
    let line = [(0.06, -0.16), (0.16, -0.14), (0.24, -0.08), (0.275, -0.015), (0.285, 0.0), (0.275, 0.010), (0.258, 0.004), (0.235, -0.030), (0.16, -0.095), (0.05, -0.115), (0.0, -0.117)];
    let n = 28;
    let mut bowl = PieceMesh::default();
    let rows: Vec<Vec<DVec3>> = line.iter().map(|q| oval(q.0, y + q.1, n)).collect();
    for r in rows.windows(2) {
        for i in 0..n {
            face_marked(&mut bowl, &[r[0][i + 1], r[0][i], r[1][i], r[1][i + 1]], 0.3);
        }
    }
    face_marked(&mut bowl, &rows[0][..n].to_vec(), 0.3);
    join(&mut bowl, &soft_box(v3(-0.27, y - 0.10, 0.002), v3(0.27, y + 0.012, 0.075), 0.012));
    enamel(m, closed(bowl));
    m.once(lathe(&[v2(0.028, 0.04), v2(0.028, 0.60), v2(0.034, 0.63), v2(0.034, y - 0.15)], v3(0.0, 0.0, 0.24), 12), Stuff::Aluminium);
    for s in [-1.0, 1.0] {
        let c = v3(s * 0.10, y + 0.012, 0.045);
        m.once(tube(&[c, c + DVec3::Y * 0.055, c + v3(-s * 0.012, 0.085, 0.02), c + v3(-s * 0.02, 0.082, 0.085), c + v3(-s * 0.02, 0.062, 0.10)], 0.010, 8), Stuff::Aluminium);
        for a in [0.0, FRAC_PI_2] {
            let d = v3(a.cos(), 0.0, a.sin()) * 0.026;
            m.once(tube(&[c + DVec3::Y * 0.112 - d, c + DVec3::Y * 0.112 + d], 0.005, 6), Stuff::Aluminium);
        }
        m.once(tube(&[c + DVec3::Y * 0.05, c + DVec3::Y * 0.114], 0.0065, 6), Stuff::Aluminium);
    }
    let o = [v2(-0.22, 1.42), v2(0.22, 1.42), v2(0.22, 2.0), v2(-0.22, 2.0)];
    m.tint = FRAME;
    m.once(frame_ring(&o, 0.03, 0.002, 0.024, 0.006), Stuff::PaintedWood);
    m.tint = 0.0;
    m.once(plate(&[v2(-0.195, 1.445), v2(0.195, 1.445), v2(0.195, 1.975), v2(-0.195, 1.975)], 0.002, 0.012, 0.0), Stuff::Glass);
}

/// The operating table, its head towards -z, with the board for an arm at its left.
fn table(m: &mut BuildingModel) {
    enamel(m, soft(v3(-0.27, 0.03, -0.42), v3(0.27, 0.13, 0.42), 0.035, 0.0));
    for (x, z) in [(-0.21, -0.34), (0.21, -0.34), (-0.21, 0.34), (0.21, 0.34)] {
        m.once(lathe(&[v2(0.0, 0.0), v2(0.032, 0.0), v2(0.036, 0.012), v2(0.032, 0.034), v2(0.0, 0.034)], v3(x, 0.0, z), 12), Stuff::Dark);
    }
    enamel(m, soft_box(v3(-0.13, 0.12, -0.17), v3(0.13, 0.50, 0.17), 0.02));
    m.once(soft_box(v3(-0.095, 0.49, -0.13), v3(0.095, 0.74, 0.13), 0.015), Stuff::Aluminium);
    m.once(soft_box(v3(-0.24, 0.735, -0.90), v3(0.24, 0.775, 0.98), 0.008), Stuff::Aluminium);
    for x in [-0.27, 0.27] {
        // the rails that everything clamps to
        m.once(soft_box(v3(x - 0.006, 0.765, -0.55), v3(x + 0.006, 0.793, 0.92), 0.002), Stuff::Aluminium);
        for z in [-0.45, 0.0, 0.45, 0.85] {
            m.once(tube(&[v3(x, 0.778, z), v3(x * 0.86, 0.765, z)], 0.007, 6), Stuff::Aluminium);
        }
    }
    for z in [[-1.02, -0.62], [-0.61, 0.12], [0.13, 0.99]] {
        let w = if z[0] < -1.0 { 0.15 } else { 0.255 };
        cloth(m, soft(v3(-w, 0.780, z[0]), v3(w, TABLE, z[1]), 0.03, 0.003), BLANKET);
    }
    cloth(m, soft(v3(-0.13, TABLE - 0.01, -0.99), v3(0.13, TABLE + 0.06, -0.70), 0.035, 0.008), LINEN);
    cloth(m, soft(v3(-0.92, 0.80, -0.44), v3(-0.30, 0.875, -0.27), 0.025, 0.002), BLANKET);
    m.once(soft_box(v3(-0.90, 0.780, -0.38), v3(-0.27, 0.80, -0.33), 0.004), Stuff::Aluminium);
    // wheel and pedal that raise it
    m.once(tube(&(0..=20).map(|i| TAU * f64::from(i) / 20.0).map(|a| v3(0.20, 0.36 + 0.085 * a.cos(), 0.085 * a.sin())).collect::<Vec<_>>(), 0.008, 7), Stuff::Aluminium);
    m.once(tube(&[v3(0.12, 0.36, 0.0), v3(0.215, 0.36, 0.0)], 0.010, 7), Stuff::Aluminium);
    for a in [0.0, FRAC_PI_2] {
        let d = v3(0.0, a.cos(), a.sin()) * 0.083;
        m.once(tube(&[v3(0.20, 0.36, 0.0) - d, v3(0.20, 0.36, 0.0) + d], 0.005, 6), Stuff::Aluminium);
    }
}

/// A big lamp of seven lights on a jointed arm: height 0 is the ceiling, its light falls at the
/// origin.
fn theatre_lamp(m: &mut BuildingModel) {
    let (dish, post) = (v3(0.0, -0.98, 0.0), v3(0.62, 0.0, 0.10));
    m.once(lathe(&[v2(0.0, -0.05), v2(0.05, -0.05), v2(0.11, -0.03), v2(0.12, 0.0), v2(0.0, 0.0)], post, 20), Stuff::Aluminium);
    enamel(m, tube(&[post, post - DVec3::Y * 0.42], 0.026, 10));
    enamel(m, lathe(&[v2(0.0, -0.50), v2(0.034, -0.49), v2(0.042, -0.45), v2(0.042, -0.40), v2(0.030, -0.38), v2(0.0, -0.38)], post, 14));
    enamel(m, bent(&[post - DVec3::Y * 0.45, v3(0.42, -0.50, 0.07), v3(0.20, -0.62, 0.02), v3(0.03, -0.72, 0.0), dish + DVec3::Y * 0.10], 0.018, 9));
    enamel(m, lathe(&[v2(0.0, -0.02), v2(0.30, -0.045), v2(0.375, -0.055), v2(0.39, -0.040), v2(0.375, -0.010), v2(0.28, 0.045), v2(0.14, 0.085), v2(0.045, 0.10), v2(0.045, 0.13), v2(0.0, 0.13)], dish, 40));
    for k in 0..7 {
        let a = TAU * f64::from(k) / 6.0;
        let c = dish + if k == 6 { v3(0.0, -0.022, 0.0) } else { v3(a.cos() * 0.24, -0.042, a.sin() * 0.24) };
        m.once(lathe(&[v2(0.078, -0.016), v2(0.088, -0.012), v2(0.088, 0.02), v2(0.074, 0.02), v2(0.074, -0.012), v2(0.078, -0.016)], c, 24), Stuff::Aluminium);
        m.tint = LAMP;
        m.once(lathe(&[v2(0.0, -0.022), v2(0.045, -0.018), v2(0.074, -0.008), v2(0.074, 0.004), v2(0.0, 0.004)], c, 20), Stuff::Glass);
        m.tint = 0.0;
    }
    enamel(m, tube(&(0..=6).map(|i| { let t = f64::from(i) / 6.0; dish + v3(0.0, -0.06 - 0.11 * (PI * t).sin(), -0.09 + 0.18 * t) }).collect::<Vec<_>>(), 0.008, 7));
}

/// A trolley with two trays, instruments and a bowl.
fn trolley(m: &mut BuildingModel, r: &mut Rng) {
    let mut frame = PieceMesh::default();
    for (x, z) in [(-0.32, -0.20), (0.32, -0.20), (-0.32, 0.20), (0.32, 0.20)] {
        join(&mut frame, &tube(&[v3(x, 0.07, z), v3(x, 0.84, z)], 0.0105, 8));
        m.once(outward(turned(&lathe(&[v2(0.0, -0.011), v2(0.030, -0.011), v2(0.035, 0.0), v2(0.030, 0.011), v2(0.0, 0.011)], DVec3::ZERO, 14), DMat3::from_rotation_z(FRAC_PI_2), v3(x, 0.035, z))), Stuff::Dark);
    }
    enamel(m, frame);
    for y in [0.32, 0.82] {
        let mut t = soft_box(v3(-0.32, y, -0.20), v3(0.32, y + 0.008, 0.20), 0.002);
        let path = [v3(-0.32, y, 0.20), v3(0.32, y, 0.20), v3(0.32, y, -0.20), v3(-0.32, y, -0.20)];
        join(&mut t, &outward(sweep(&[v2(-0.004, 0.0), v2(0.004, 0.0), v2(0.006, 0.030), v2(-0.004, 0.030)], &path, DVec3::Y, true)));
        m.once(t, Stuff::Aluminium);
    }
    cloth(m, soft(v3(-0.27, 0.828, -0.155), v3(0.06, 0.838, 0.155), 0.004, 0.0), LINEN);
    for k in 0..6 {
        let x = -0.24 + 0.05 * f64::from(k);
        let long = 0.07 + 0.03 * r.next();
        let c = v3(x, 0.842, r.pm(0.02));
        m.once(tube(&[c - DVec3::Z * long, c + v3(0.004, 0.002, 0.0), c + DVec3::Z * long], 0.0030, 6), Stuff::Aluminium);
        if k % 2 == 0 {
            // scissors and clamps have rings for the fingers
            for s in [-1.0, 1.0] {
                m.once(tube(&(0..=10).map(|i| TAU * f64::from(i) / 10.0).map(|a| c + v3(s * 0.012 + 0.010 * a.cos(), 0.0, long + 0.012 + 0.013 * a.sin())).collect::<Vec<_>>(), 0.0022, 5), Stuff::Aluminium);
            }
        }
    }
    enamel(m, lathe(&[v2(0.0, 0.0), v2(0.05, 0.0), v2(0.075, 0.02), v2(0.095, 0.055), v2(0.102, 0.058), v2(0.099, 0.062), v2(0.090, 0.058), v2(0.068, 0.022), v2(0.045, 0.006), v2(0.0, 0.006)], v3(0.19, 0.828, 0.02), 26));
    for x in [-0.18, -0.06, 0.08, 0.20] {
        let z = r.pm(0.08);
        bottle(m, r, v3(x, 0.328, z));
    }
}

/// A stand with a bag of salt water, its line hanging.
fn drip(m: &mut BuildingModel) {
    for k in 0..5 {
        let t = DMat3::from_rotation_y(TAU * f64::from(k) / 5.0);
        m.once(bent(&[t * v3(0.015, 0.11, 0.0), t * v3(0.08, 0.095, 0.0), t * v3(0.22, 0.05, 0.0)], 0.009, 7), Stuff::Aluminium);
        m.once(lathe(&[v2(0.0, 0.0), v2(0.018, 0.008), v2(0.022, 0.022), v2(0.018, 0.036), v2(0.0, 0.044)], t * v3(0.22, 0.0, 0.0), 10), Stuff::Dark);
    }
    m.once(tube(&[v3(0.0, 0.10, 0.0), v3(0.0, 1.20, 0.0)], 0.0125, 9), Stuff::Aluminium);
    m.once(tube(&[v3(0.0, 1.15, 0.0), v3(0.0, 1.94, 0.0)], 0.0085, 8), Stuff::Aluminium);
    m.once(lathe(&[v2(0.0085, 1.17), v2(0.020, 1.175), v2(0.020, 1.215), v2(0.0085, 1.22)], DVec3::ZERO, 12), Stuff::Dark);
    for s in [-1.0, 1.0] {
        m.once(bent(&[v3(0.0, 1.93, 0.0), v3(s * 0.05, 1.96, 0.0), v3(s * 0.11, 1.94, 0.0), v3(s * 0.135, 1.965, 0.0)], 0.0055, 7), Stuff::Aluminium);
    }
    let c = v3(0.11, 1.70, 0.0);
    m.tint = CLEAR;
    m.once(soft(c + v3(-0.055, 0.0, -0.022), c + v3(0.055, 0.20, 0.022), 0.022, 0.006), Stuff::Glass);
    m.tint = 0.0;
    m.once(tube(&[c + DVec3::Y * 0.198, c + DVec3::Y * 0.236], 0.004, 5), Stuff::Aluminium);
    m.once(soft_box(c + v3(-0.038, 0.05, 0.0275), c + v3(0.038, 0.15, 0.0282), 0.0003), Stuff::Marble);
    m.once(bent(&[c, c + v3(0.0, -0.18, 0.0), c + v3(-0.02, -0.55, 0.03), c + v3(-0.09, -0.86, 0.06), c + v3(-0.115, -0.62, 0.02), c + v3(-0.11, -0.50, 0.0)], 0.0024, 5), Stuff::Marble);
}

/// The desk of the waiting room: the clerk sits at -z, patients stand at +z. 1.9 m long.
fn desk(m: &mut BuildingModel, r: &mut Rng) {
    let (l, h) = (0.95, 1.02);
    m.tint = SHUTTER;
    let mut wood = soft_box(v3(-l, 0.08, 0.16), v3(l, h - 0.04, 0.20), 0.004);
    for s in [-1.0, 1.0] {
        join(&mut wood, &soft_box(v3(s * (l - 0.02) - 0.02, 0.08, -0.30), v3(s * (l - 0.02) + 0.02, h - 0.04, 0.17), 0.004));
    }
    // raised panels between stiles
    for k in 0..4 {
        let x = -l + 0.06 + k as f64 * (2.0 * l - 0.12) / 4.0;
        let w = (2.0 * l - 0.12) / 4.0;
        let o = [v2(x + 0.03, 0.20), v2(x + w - 0.03, 0.20), v2(x + w - 0.03, h - 0.13), v2(x + 0.03, h - 0.13)];
        join(&mut wood, &frame_ring(&o, 0.028, 0.195, 0.216, 0.010));
        join(&mut wood, &soft_box((o[0] + 0.065).extend(0.195), (o[2] - 0.065).extend(0.212), 0.008));
    }
    join(&mut wood, &soft_box(v3(-l - 0.02, 0.0, -0.26), v3(l + 0.02, 0.09, 0.225), 0.008));
    m.once(wood, Stuff::PaintedWood);
    m.tint = 0.35;
    m.once(soft_box(v3(-l + 0.03, 0.735, -0.42), v3(l - 0.03, 0.765, 0.165), 0.006), Stuff::Timber);
    m.tint = 0.0;
    m.once(soft_box(v3(-l - 0.05, h - 0.04, -0.06), v3(l + 0.05, h, 0.27), 0.012), Stuff::Marble);
    // a bell, a register with a pen, a lamp
    let b = v3(0.55, h, 0.13);
    m.once(lathe(&[v2(0.0, 0.0), v2(0.044, 0.0), v2(0.044, 0.008), v2(0.0, 0.008)], b, 20), Stuff::Dark);
    m.once(lathe(&[v2(0.0, 0.012), v2(0.040, 0.012), v2(0.041, 0.017), v2(0.036, 0.032), v2(0.022, 0.045), v2(0.006, 0.050), v2(0.006, 0.058), v2(0.011, 0.062), v2(0.0, 0.068)], b, 22), Stuff::Bronze);
    for s in [-1.0, 1.0] {
        let page = [v2(0.0, 0.0), v2(0.155, 0.0), v2(0.158, 0.008), v2(0.09, 0.017), v2(0.03, 0.018), v2(0.0, 0.010)];
        let leafs = plate(&page.map(|q| q + v2(0.0, 0.766)), -0.36, -0.13, 0.001);
        m.once(outward(turned(&leafs, DMat3::from_diagonal(v3(s, 1.0, 1.0)), v3(-0.05, 0.0, 0.0))), Stuff::Marble);
    }
    m.once(tube(&[v3(0.02, 0.789, -0.30), v3(0.09, 0.792, -0.19)], 0.004, 6), Stuff::Dark);
    let c = v3(-0.62, 0.765, -0.10);
    m.once(lathe(&[v2(0.0, 0.0), v2(0.072, 0.0), v2(0.074, 0.010), v2(0.03, 0.022), v2(0.011, 0.034), v2(0.009, 0.05)], c, 22), Stuff::Bronze);
    m.once(bent(&[c + DVec3::Y * 0.04, c + DVec3::Y * 0.24, c + v3(0.0, 0.35, -0.04), c + v3(0.0, 0.375, -0.115)], 0.0075, 8), Stuff::Bronze);
    m.tint = 0.6;
    m.once(outward(turned(&lathe(&[v2(0.018, 0.05), v2(0.055, 0.025), v2(0.068, -0.015), v2(0.064, -0.015), v2(0.050, 0.020), v2(0.014, 0.044), v2(0.018, 0.05)], DVec3::ZERO, 20), DMat3::from_diagonal(v3(1.7, 1.0, 1.0)), c + v3(0.0, 0.345, -0.125))), Stuff::GlazedTile);
    m.tint = LAMP;
    m.once(lathe(&[v2(0.0, -0.012), v2(0.022, -0.008), v2(0.026, 0.006), v2(0.0, 0.02)], c + v3(0.0, 0.35, -0.125), 12), Stuff::Glass);
    m.tint = 0.0;
    for k in 0..3 {
        // papers left on the lower board
        let y = 0.766 + 0.0022 * f64::from(k);
        let p = soft_box(v3(-0.105, y, -0.148), v3(0.105, y + 0.002, 0.148), 0.0005);
        m.once(turned(&p, DMat3::from_rotation_y(r.pm(0.2)), v3(0.62, 0.0, -0.20)), Stuff::Marble);
    }
}

/// An opal globe under the ceiling; height 0 is the ceiling.
fn globe(m: &mut BuildingModel, drop: f64) {
    m.once(lathe(&[v2(0.0, -0.035), v2(0.02, -0.035), v2(0.055, -0.018), v2(0.062, 0.0), v2(0.0, 0.0)], DVec3::ZERO, 18), Stuff::Bronze);
    m.once(tube(&[v3(0.0, -0.02, 0.0), v3(0.0, -drop, 0.0)], 0.006, 7), Stuff::Bronze);
    m.once(lathe(&[v2(0.0, -0.045), v2(0.052, -0.045), v2(0.056, -0.030), v2(0.030, 0.0), v2(0.010, 0.015), v2(0.0, 0.015)], v3(0.0, -drop, 0.0), 18), Stuff::Bronze);
    let r = 0.125;
    let ball: Vec<DVec2> = (0..=12).map(|i| PI * f64::from(i) / 12.0).map(|a| v2(r * a.sin(), -r * a.cos())).collect();
    m.tint = LAMP;
    m.once(lathe(&ball, v3(0.0, -drop - 0.04 - r * 0.92, 0.0), 26), Stuff::Glass);
    m.tint = 0.0;
}

/// A round enamel sign on an iron arm: a white cross on sea green, as pharmacies have it.
fn sign(m: &mut BuildingModel) {
    let c = v3(0.0, 0.0, 0.62);
    m.once(plate(&[v2(-0.05, -0.12), v2(0.05, -0.12), v2(0.05, 0.62), v2(-0.05, 0.62)], 0.0, 0.012, 0.003), IRON);
    m.once(tube(&[v3(0.0, 0.52, 0.01), v3(0.0, 0.52, 1.02)], 0.014, 8), IRON);
    m.once(bent(&[v3(0.0, -0.06, 0.012), v3(0.0, 0.10, 0.10), v3(0.0, 0.34, 0.16), v3(0.0, 0.48, 0.34), v3(0.0, 0.515, 0.50)], 0.010, 7), IRON);
    for z in [-0.17, 0.17] {
        m.once(tube(&[c + v3(0.0, 0.52, z), c + v3(0.0, 0.31, z)], 0.006, 6), IRON);
    }
    let disc = |r: f64| -> Vec<DVec2> { (0..36).map(|i| TAU * f64::from(i) / 36.0).map(|a| v2(a.cos(), a.sin()) * r).collect() };
    let turn = |p: PieceMesh| turned(&p, DMat3::from_rotation_y(FRAC_PI_2), c);
    m.tint = TEAL;
    m.once(turn(plate(&disc(0.36), -0.012, 0.012, 0.004)), Stuff::Steel);
    m.tint = 0.0;
    m.once(turn(frame_ring(&disc(0.375), 0.022, -0.020, 0.020, 0.006)), IRON);
    let (a, b) = (0.075, 0.23);
    let cross = [v2(-a, -b), v2(a, -b), v2(a, -a), v2(b, -a), v2(b, a), v2(a, a), v2(a, b), v2(-a, b), v2(-a, a), v2(-b, a), v2(-b, -a), v2(-a, -a)];
    for s in [0.0, PI] {
        let mut arms = PieceMesh::default();
        // three plain fields: the outline is not convex
        for f in [[cross[0], cross[1], cross[6], cross[7]], [cross[3], cross[4], cross[5], cross[2]], [cross[9], cross[10], cross[11], cross[8]]] {
            let (lo, hi) = (f.iter().fold(DVec2::MAX, |a, b| a.min(*b)), f.iter().fold(DVec2::MIN, |a, b| a.max(*b)));
            join(&mut arms, &plate(&[lo, v2(hi.x, lo.y), hi, v2(lo.x, hi.y)], 0.0125, 0.0150, 0.0));
        }
        turn_mesh(&mut arms, DMat3::from_rotation_y(s));
        enamel(m, turn(arms));
    }
}

/// A place and which way someone there looks: along +z when `yaw` is 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    pub at: DVec3,
    pub yaw: f64,
}

/// Where people go. Heights are what they stand, sit or lie on.
#[derive(Clone, Debug, PartialEq)]
pub struct Spots {
    /// On the forecourt, before the door.
    pub street: Spot,
    /// In the doorway, looking in.
    pub door: Spot,
    pub clerk: Spot,
    pub asks: Spot,
    /// Seats of the waiting room.
    pub chairs: Vec<Spot>,
    /// Middle of the couch, of the operating table and of the beds; `yaw` is where the head lies.
    pub couch: Spot,
    pub couch_side: Spot,
    /// The doctor's stool.
    pub stool: Spot,
    pub table: Spot,
    pub table_side: Spot,
    pub beds: Vec<Spot>,
    /// Beside each bed, to stand and look at it.
    pub bed_side: Vec<Spot>,
    /// A chair beside each bed.
    pub bed_chairs: Vec<Spot>,
    /// Seats in the staff room.
    pub staff: Vec<Spot>,
    /// Bench in the porch.
    pub porch: Vec<Spot>,
    /// The way from the forecourt into the corridor, and from there into every room.
    pub into: Vec<DVec3>,
    pub to_care: Vec<DVec3>,
    pub to_ward: Vec<DVec3>,
    pub to_theatre: Vec<DVec3>,
    pub to_staff: Vec<DVec3>,
    pub to_porch: Vec<DVec3>,
}

const DESK: DVec3 = DVec3::new(-2.55, 0.0, -2.35);
const COUCH_AT: DVec3 = DVec3::new(-7.35, 0.0, -2.45);
const STOOL_AT: DVec3 = DVec3::new(-6.45, 0.0, -2.75);
const TABLE_AT: DVec3 = DVec3::new(2.46, 0.0, -9.35);
const BED_X: [f64; 3] = [-6.85, -4.75, -2.65];
const BED_Z: [f64; 2] = [-10.68, -7.76];
const STAFF_AT: DVec3 = DVec3::new(6.5, 0.0, -9.3);
const SEAT: f64 = 0.455;

/// Seats of the waiting room: four along the wall of the porch, two under the window.
const CHAIRS: [(f64, f64, f64); 6] = [(1.86, -1.62, -FRAC_PI_2), (1.86, -2.24, -FRAC_PI_2), (1.86, -2.86, -FRAC_PI_2), (1.86, -3.48, -FRAC_PI_2), (0.86, -0.76, PI), (1.48, -0.76, PI)];

/// The table of [`Spots`], in the frame of the model.
#[must_use]
pub fn spots() -> Spots {
    let s = |x: f64, y: f64, z: f64, yaw: f64| Spot { at: v3(x, y, z), yaw };
    let on = |x: f64, z: f64| v3(x, 0.0, z);
    let beds: Vec<Spot> = BED_Z.iter().flat_map(|z| BED_X.map(|x| s(x, MATTRESS, *z, if *z < -9.0 { PI } else { 0.0 }))).collect();
    let gate = |g: &Gap, w: [f64; 2]| on(g.mid, (w[0] + w[1]) * 0.5);
    let hall = |x: f64| on(x, -5.56);
    Spots {
        street: s(ENTRANCE.mid, 0.0, 3.0, PI),
        door: s(ENTRANCE.mid, 0.0, -0.2, PI),
        clerk: s(DESK.x - 0.80, 0.0, DESK.z, FRAC_PI_2),
        asks: s(DESK.x + 0.72, 0.0, DESK.z, -FRAC_PI_2),
        chairs: CHAIRS.map(|(x, z, yaw)| s(x, SEAT, z, yaw)).into(),
        couch: s(COUCH_AT.x, COUCH, COUCH_AT.z, PI),
        couch_side: s(COUCH_AT.x + 0.75, 0.0, COUCH_AT.z + 0.45, -FRAC_PI_2),
        stool: s(STOOL_AT.x, 0.55, STOOL_AT.z, -FRAC_PI_2),
        table: s(TABLE_AT.x, TABLE, TABLE_AT.z, PI),
        table_side: s(TABLE_AT.x + 0.70, 0.0, TABLE_AT.z, -FRAC_PI_2),
        bed_side: beds.iter().map(|b| s(b.at.x - 0.82, 0.0, b.at.z, FRAC_PI_2)).collect(),
        bed_chairs: beds.iter().map(|b| s(b.at.x + 0.84, SEAT, b.at.z + if b.yaw == PI { -0.35 } else { 0.35 }, -FRAC_PI_2)).collect(),
        beds,
        staff: vec![s(STAFF_AT.x, SEAT, STAFF_AT.z + 0.72, PI), s(STAFF_AT.x, SEAT, STAFF_AT.z - 0.72, 0.0)],
        porch: vec![s(3.03, 0.50, -1.6, FRAC_PI_2), s(3.03, 0.50, -2.4, FRAC_PI_2)],
        into: vec![on(ENTRANCE.mid, 3.0), gate(&ENTRANCE, FRONT), on(-0.3, -2.4), gate(&INWARD, NEAR), hall(INWARD.mid)],
        to_care: vec![hall(TO_CARE.mid), gate(&TO_CARE, NEAR), on(TO_CARE.mid, -3.3), on(-6.0, -1.9)],
        to_ward: vec![hall(TO_WARD.mid), gate(&TO_WARD, FAR), on(TO_WARD.mid, -8.4), on(-1.3, -9.22), on(-7.3, -9.22)],
        to_theatre: vec![hall(TO_THEATRE.mid), gate(&TO_THEATRE, FAR), on(TO_THEATRE.mid, -7.7), on(3.2, -7.8)],
        to_staff: vec![hall(TO_STAFF.mid), gate(&TO_STAFF, FAR), on(TO_STAFF.mid, -7.6)],
        to_porch: vec![hall(TO_PORCH.mid), gate(&TO_PORCH, NEAR), on(TO_PORCH.mid, -2.6), on(6.62, -0.2), on(6.62, 1.2)],
    }
}

/// Boxes that nobody walks through: walls between their doorways, what is over the doors, the
/// roof, and the heavy furniture.
#[must_use]
pub fn blocks() -> Vec<[DVec3; 2]> {
    let mut out = Vec::new();
    for w in walls() {
        let put = |out: &mut Vec<[DVec3; 2]>, u: [f64; 2], y: [f64; 2]| {
            if u[1] - u[0] > 1e-6 {
                out.push(if w.along { [v3(u[0], y[0], w.at[0]), v3(u[1], y[1], w.at[1])] } else { [v3(w.at[0], y[0], u[0]), v3(w.at[1], y[1], u[1])] });
            }
        };
        let mut from = w.span[0];
        let mut ways: Vec<&Gap> = w.gaps.iter().filter(|g| g.walks()).collect();
        ways.sort_by(|a, b| a.mid.total_cmp(&b.mid));
        for g in ways {
            put(&mut out, [from, g.u()[0]], [-0.3, CEILING]);
            put(&mut out, g.u(), [g.high, CEILING]);
            from = g.u()[1];
        }
        put(&mut out, [from, w.span[1]], [-0.3, CEILING]);
    }
    let on = |c: DVec3, half: DVec2, high: f64| [v3(c.x - half.x, 0.0, c.z - half.y), v3(c.x + half.x, high, c.z + half.y)];
    let s = spots();
    out.extend(s.beds.iter().map(|b| on(b.at, v2(0.45, 1.0), MATTRESS)));
    out.push(on(DESK, v2(0.24, 0.95), 1.02));
    out.push(on(COUCH_AT, v2(0.32, 0.96), COUCH));
    out.push(on(TABLE_AT, v2(0.27, 1.0), TABLE));
    out.push(on(STAFF_AT, v2(0.4, 0.4), 0.76));
    out.extend(CUPBOARDS.map(|(x, z, yaw, wide)| {
        let half = if f64::abs(yaw.sin()) > 0.5 { v2(0.19, wide * 0.5) } else { v2(wide * 0.5, 0.19) };
        on(v3(x + yaw.sin() * 0.19, 0.0, z + yaw.cos() * 0.19), half, 1.85)
    }));
    out.push([v3(-HALF - OVER, CEILING, -DEEP - OVER), v3(HALF + OVER, HEAD + 0.9, OVER)]);
    out
}

/// Cupboards with their backs to a wall: x, z, where they look, width.
const CUPBOARDS: [(f64, f64, f64, f64); 5] = [(-4.42, -0.42, PI, 0.9), (0.18, -8.6, FRAC_PI_2, 1.0), (4.74, -10.6, -FRAC_PI_2, 1.0), (7.98, -7.6, -FRAC_PI_2, 1.0), (7.98, -10.9, -FRAC_PI_2, 1.0)];

/// Builds it.
#[must_use]
pub fn hospital(s: &HospitalSpec) -> Structure {
    let mut y = Site { m: BuildingModel::default(), r: Rng::new(s.seed ^ 0x4e55_7253) };
    for w in walls() {
        y.masonry(w, s.sunk);
        for g in w.gaps.iter().filter(|g| matches!(g.fill, Fill::Door(..) | Fill::Passage)) {
            y.doorway(w, g);
        }
    }
    let (sea, blue) = (0.6, 0.35);
    y.room([-8.0, -3.9], [-4.4, -0.4], sea, TILED);
    y.room([-3.74, 2.2], [-4.4, -0.4], blue, TILED);
    y.room([-8.0, 8.0], [-6.56, -4.56], sea, TILED);
    y.room([-8.0, 0.0], [-11.72, -6.72], sea, TILED);
    y.room([0.16, 4.76], [-11.72, -6.72], sea, 2.22);
    y.room([4.92, 8.0], [-11.72, -6.72], blue, TILED);
    porch(&mut y, s);
    dress(&mut y, s);
    let roofs = roof(&mut y);
    furnish(&mut y);
    if s.court > 0.5 {
        let mut c = lane(s.court, COURT, s.seed);
        // its granite bed goes down as far as the walls
        c.once(block(v3(-COURT * 0.5 + 0.02, -s.sunk, 0.05), v3(COURT * 0.5 - 0.02, -0.19, s.court - 0.02), 0.01), Stuff::Granite);
        y.whole(&c, v3(-0.75, -0.035, 0.0), 0.0);
    }
    Structure { model: y.m, roofs, eave: HEAD }
}

/// Floor, beams and bench of the porch.
fn porch(y: &mut Site, s: &HospitalSpec) {
    let (x, z) = ([2.6, HALF + 0.05], [-4.4, 0.05]);
    let n = [11usize, 8];
    let t = v2((x[1] - x[0]) / n[0] as f64, (z[1] - z[0]) / n[1] as f64);
    for j in 0..n[1] {
        let mut a = x[0];
        let mut i = 0;
        while a < x[1] - 0.05 {
            let long = if (i + j) % 3 == 0 { 1.5 } else { 1.0 } * t.x;
            let b = if x[1] - a - long < t.x * 0.6 { x[1] } else { a + long };
            let lift = y.r.pm(0.0025);
            y.put(soft_box(v3(a + 0.003, -0.09, z[0] + t.y * j as f64 + 0.003), v3(b - 0.003, lift, z[0] + t.y * (j + 1) as f64 - 0.003), 0.006), Stuff::Paving, 0.0);
            a = b;
            i += 1;
        }
    }
    y.put(block(v3(x[0], -s.sunk, z[0]), v3(x[1] - 0.02, -0.02, z[1] - 0.02), 0.0), Stuff::Granite, 0.0);
    // boards on six beams
    for k in 0..6 {
        let x = 3.05 + 0.90 * f64::from(k);
        let tint = 0.35 + 0.2 * y.r.next() as f32;
        y.put(soft_box(v3(x - 0.07, CEILING - 0.20, -4.4), v3(x + 0.07, CEILING, -0.4), 0.012), Stuff::Timber, tint);
    }
    for k in 0..20 {
        let z = [-4.4 + 0.2 * f64::from(k), -4.4 + 0.2 * f64::from(k + 1)];
        let tint = 0.2 + 0.4 * y.r.next() as f32;
        y.put(soft_box(v3(2.6, CEILING, z[0] + 0.002), v3(8.0, CEILING + 0.03, z[1] - 0.002), 0.004), Stuff::Timber, tint);
    }
    let mut b = BuildingModel::default();
    stone_bench(&mut b, &mut y.r);
    y.whole(&b, v3(2.92, 0.0, -2.0), FRAC_PI_2);
    let mut g = BuildingModel::default();
    globe(&mut g, 0.42);
    y.whole(&g, v3(5.3, CEILING - 0.03, -2.2), 0.0);
}

/// Dressed corners, foot, eaves, portal, sign and lamps.
fn dress(y: &mut Site, s: &HospitalSpec) {
    for (x, z, ex, ez) in [(-HALF, 0.0, 1.0, -1.0), (HALF, 0.0, -1.0, -1.0), (-HALF, -DEEP, 1.0, 1.0), (HALF, -DEEP, -1.0, 1.0)] {
        let n = 7;
        let (from, to) = (0.46, HEAD - 0.20);
        for k in 0..n {
            let h = [k, k + 1].map(|k| from + (to - from) * f64::from(k) / f64::from(n));
            let (a, b) = if k % 2 == 0 { (0.46, 0.28) } else { (0.28, 0.46) };
            let o = 0.026 + y.r.pm(0.003);
            let (p, q) = (v3(x - ex * o, h[0] + 0.003, z - ez * o), v3(x + ex * a, h[1] - 0.003, z + ez * b));
            y.put(soft_box(p.min(q), p.max(q), 0.010), PALE, 0.0);
        }
    }
    // a foot of stone round the house, broken by the ways in
    for w in walls().filter(|w| w.out != 0.0 && w.at != NEAR && w.at != PORCH) {
        let f = w.face(w.out);
        let holes: Vec<Hole> = w.gaps.iter().filter(|g| g.walks()).map(|g| { let m = f.u(g.mid); let half = g.wide * 0.5 + if g.fill == Fill::Arch { 0.0 } else { 0.19 }; [[m - half, m + half], [-9.0, 9.0]] }).collect();
        for [x, _] in cut([-0.04, f.long + 0.04], [-s.sunk, 0.46], &holes) {
            let n = ((x[1] - x[0]) / 1.05).round().max(1.0);
            for i in 0..n as usize {
                let u = [i, i + 1].map(|k| x[0] + (x[1] - x[0]) * k as f64 / n);
                let out = 0.042 + y.r.pm(0.004);
                y.on(&f, DVec3::ZERO, soft_box(v3(u[0] + 0.0025, -s.sunk, -0.06), v3(u[1] - 0.0025, 0.46, out), 0.014), PALE, 0.0);
            }
        }
    }
    // a moulding under the eaves
    let ring = [v3(-HALF, HEAD - 0.20, 0.0), v3(HALF, HEAD - 0.20, 0.0), v3(HALF, HEAD - 0.20, -DEEP), v3(-HALF, HEAD - 0.20, -DEEP)];
    let p = [v2(-0.05, 0.0), v2(0.022, 0.0), v2(0.028, 0.02), v2(0.028, 0.05), v2(0.055, 0.075), v2(0.085, 0.105), v2(0.095, 0.135), v2(0.095, 0.17), v2(-0.05, 0.17)];
    y.put(outward(sweep(&p, &ring, DVec3::Y, true)), PALE, 0.0);
    // the portal's hood on two scrolls
    let f = walls().next().map(|w| w.face(1.0)).expect("the front");
    let (u, h, half) = (f.u(ENTRANCE.mid), ENTRANCE.high, ENTRANCE.wide * 0.5);
    y.on(&f, v3(u, h + 0.24, 0.0), hood(ENTRANCE.wide + 0.62, true), PALE, 0.0);
    for e in [-1.0, 1.0] {
        y.on(&f, v3(u + e * (half + 0.245), h - 0.12, 0.0), scroll_bracket(0.10, 0.34, 0.14), PALE, 0.0);
        let mut l = BuildingModel::default();
        wall_lamp(&mut l);
        y.whole(&l, v3(ENTRANCE.mid + e * 1.42, 2.02, 0.0), 0.0);
    }
    let mut b = BuildingModel::default();
    sign(&mut b);
    y.whole(&b, v3(2.36, 2.36, 0.0), 0.0);
}

/// Tiles on a hip roof, rafters under it, and a louvred turret that lets the warm air out.
fn roof(y: &mut Site) -> Vec<Vec<DVec3>> {
    let mid = -DEEP * 0.5;
    let (lx, lz) = (HALF + OVER, DEEP * 0.5 + OVER);
    let low = HEAD - OVER * PITCH + 0.10;
    let high = low + lz * PITCH;
    let r = lx - lz;
    let p = |x: f64, h: f64, z: f64| v3(x, h, z + mid);
    let out = vec![
        vec![p(-lx, low, lz), p(lx, low, lz), p(r, high, 0.0), p(-r, high, 0.0)],
        vec![p(lx, low, -lz), p(-lx, low, -lz), p(-r, high, 0.0), p(r, high, 0.0)],
        vec![p(lx, low, lz), p(lx, low, -lz), p(r, high, 0.0)],
        vec![p(-lx, low, -lz), p(-lx, low, lz), p(-r, high, 0.0)],
    ];
    for q in &out {
        y.m.once(roof_slab(q, 0.11), Stuff::Terracotta);
    }
    let mut lines: Vec<[DVec3; 2]> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(a, b)| [p(a * lx, low, b * lz), p(a * r, high, 0.0)]).into();
    for e in [-1.0, 1.0] {
        lines.push([p(e * r, high, 0.0), p(e * 0.62, high, 0.0)]);
    }
    for [a, b] in lines {
        for m in ridge_tiles(a, b, 0.115, &mut y.r) {
            let tint = 0.5 + y.r.pm(0.4) as f32;
            y.put(m, Stuff::Terracotta, tint);
        }
    }
    // rafters with rounded ends
    let slope = PITCH.atan();
    let mut o = vec![v2(0.55, 0.0), v2(0.55, 0.11), v2(-0.02, 0.11), v2(-0.02, 0.07)];
    o.extend((0..4).map(|i| FRAC_PI_2 * f64::from(i) / 3.0).map(|a| v2(0.06 - 0.08 * a.cos(), 0.07 - 0.07 * a.sin())));
    let mut tail = plate(&o.iter().rev().copied().collect::<Vec<_>>(), -0.04, 0.04, 0.005);
    let (sn, cs) = slope.sin_cos();
    for v in &mut tail.vertices {
        let f = |q: [f32; 3]| { let q = DVec3::from(q.map(f64::from)); v3(q.z, q.x * sn + q.y * cs, -(q.x * cs - q.y * sn)).as_vec3().to_array() };
        (v.pos, v.normal) = (f(v.pos), f(v.normal));
    }
    let id = y.m.shape(outward(tail), Stuff::Timber);
    y.m.tint = 0.3;
    for (yaw, half, far) in [(0.0, HALF, lz), (PI, HALF, lz), (FRAC_PI_2, DEEP * 0.5, lx), (-FRAC_PI_2, DEEP * 0.5, lx)] {
        let n = (half * 2.0 / 0.52).round();
        for i in 0..=n as usize {
            let x = -half + 0.05 + (half * 2.0 - 0.1) * i as f64 / n;
            y.m.stand(id, v3(0.0, 0.0, mid) + DMat3::from_rotation_y(yaw) * v3(x, low - 0.11 - 0.112, far - 0.05), yaw);
        }
    }
    y.m.tint = 0.0;
    turret(y, v3(0.0, high, mid));
    out
}

fn turret(y: &mut Site, at: DVec3) {
    let (w, from, h) = (0.52, -0.55, 0.78);
    y.put(soft_box(at + v3(-w - 0.05, from, -w - 0.05), at + v3(w + 0.05, 0.10, w + 0.05), 0.015), Stuff::Stucco, WHITE);
    for (ex, ez) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let c = at + v3(ex * (w - 0.05), 0.0, ez * (w - 0.05));
        y.put(soft_box(c + v3(-0.05, 0.08, -0.05), c + v3(0.05, h, 0.05), 0.008), Stuff::PaintedWood, FRAME);
    }
    for k in 0..4 {
        let yaw = FRAC_PI_2 * f64::from(k);
        for (stuff, tint, mesh) in shutter(2.0 * w - 0.2, h - 0.14, false) {
            y.m.tint = tint;
            let id = y.m.shape(mesh, stuff);
            y.m.stand(id, at + DVec3::Y * 0.11 + DMat3::from_rotation_y(yaw) * v3(-w + 0.10, 0.0, w - 0.07), yaw);
        }
    }
    y.put(soft_box(at + v3(-w, h - 0.04, -w), at + v3(w, h + 0.05, w), 0.01), Stuff::PaintedWood, FRAME);
    // a small bell roof in zinc
    let line = [(0.78, 0.05), (0.79, 0.07), (0.60, 0.15), (0.40, 0.28), (0.22, 0.44), (0.09, 0.60), (0.045, 0.70), (0.0, 0.72)];
    let ring = |r: f64, up: f64| [v3(-r, up, r), v3(r, up, r), v3(r, up, -r), v3(-r, up, -r)].map(|q| at + v3(q.x, q.y + h, q.z));
    let mut m = PieceMesh::default();
    for p in line.windows(2) {
        let (a, b) = (ring(p[0].0, p[0].1), ring(p[1].0, p[1].1));
        for k in 0..4 {
            let j = (k + 1) % 4;
            face_marked(&mut m, &[a[k], a[j], b[j], b[k]], 0.3);
        }
    }
    let foot = ring(line[0].0, line[0].1);
    face_marked(&mut m, &[foot[3], foot[2], foot[1], foot[0]], 0.3);
    y.put(m, Stuff::Zinc, 0.0);
    y.put(lathe(&[v2(0.012, 0.0), v2(0.012, 0.10), v2(0.05, 0.13), v2(0.062, 0.17), v2(0.05, 0.21), v2(0.012, 0.24), v2(0.008, 0.52), v2(0.0, 0.56)], at + DVec3::Y * (h + 0.70), 14), Stuff::Bronze, 0.0);
}

fn furnish(y: &mut Site) {
    let s = spots();
    let mut one = |make: &mut dyn FnMut(&mut BuildingModel, &mut Rng), places: &[(DVec3, f64)]| {
        for (at, yaw) in places {
            let mut m = BuildingModel::default();
            make(&mut m, &mut y.r);
            y.m.append(&m, *at, *yaw);
        }
    };
    let floor = |p: &Spot| (p.at.with_y(0.0), p.yaw);
    // beds are made with their heads towards -z
    let beds: Vec<_> = s.beds.iter().map(|b| (b.at.with_y(0.0), b.yaw + PI)).collect();
    one(&mut |m, r| bed(m, r), &beds);
    one(&mut |m, _| drip(m), &[(beds[1].0 + v3(-0.68, 0.0, -0.80), 0.4), (beds[5].0 + v3(-0.68, 0.0, 0.80), 2.6)]);
    let mut rails = Vec::new();
    for (z, yaw) in [(-11.72, 0.0), (-6.72, PI)] {
        rails.extend([-5.62, -3.52].map(|x| (v3(x, 0.0, z), yaw)));
    }
    rails.push((v3(-1.42, 0.0, -11.72), 0.0));
    one(&mut |m, r| curtain(m, 2.05, r), &rails);
    let seats: Vec<_> = s.chairs.iter().chain(&s.bed_chairs).chain(&s.staff).map(floor).chain([(v3(DESK.x - 0.78, 0.0, DESK.z), FRAC_PI_2)]).collect();
    one(&mut |m, r| {
        let paint = SHUTTER + 0.02 * r.next() as f32;
        for (id, tint) in chair(m, paint) {
            m.tint = tint;
            m.place(id, DVec3::ZERO, DMat3::from_rotation_y(r.pm(0.03)), DVec3::ONE);
        }
        m.tint = 0.0;
    }, &seats);
    one(&mut |m, r| desk(m, r), &[(DESK, FRAC_PI_2)]);
    one(&mut |m, _| couch(m), &[(COUCH_AT, 0.0)]);
    one(&mut |m, _| stool(m), &[(STOOL_AT, 0.0), (TABLE_AT + v3(-0.2, 0.0, -1.45), 0.7)]);
    one(&mut |m, _| table(m), &[(TABLE_AT, 0.0)]);
    one(&mut |m, _| theatre_lamp(m), &[(TABLE_AT.with_y(CEILING) + v3(0.0, 0.0, -0.1), 0.0)]);
    one(&mut |m, r| trolley(m, r), &[(v3(3.75, 0.0, -9.1), FRAC_PI_2 + 0.1), (v3(-5.05, 0.0, -0.9), 0.0)]);
    for (x, z, yaw, wide) in CUPBOARDS {
        one(&mut |m, r| cupboard(m, r, wide), &[(v3(x, 0.0, z), yaw)]);
    }
    one(&mut |m, _| basin(m), &[(v3(-6.85, 0.0, -4.382), 0.0), (v3(4.05, 0.0, -6.738), PI), (v3(-0.018, 0.0, -9.6), -FRAC_PI_2)]);
    // staff: a round table with cups
    one(&mut |m, r| {
        m.once(lathe(&[v2(0.0, 0.725), v2(0.385, 0.725), v2(0.398, 0.732), v2(0.40, 0.742), v2(0.396, 0.752), v2(0.38, 0.757), v2(0.0, 0.757)], DVec3::ZERO, 32), Stuff::Marble);
        m.once(lathe(&[v2(0.17, 0.0), v2(0.17, 0.02), v2(0.06, 0.05), v2(0.034, 0.10), v2(0.028, 0.40), v2(0.036, 0.64), v2(0.07, 0.70), v2(0.12, 0.725)], DVec3::ZERO, 18), IRON);
        for k in 0..2 {
            let a = PI * f64::from(k) + r.pm(0.4);
            let at = v3(a.sin() * 0.22, 0.757, a.cos() * 0.22);
            enamel(m, lathe(&[v2(0.0, 0.0), v2(0.028, 0.0), v2(0.036, 0.012), v2(0.039, 0.075), v2(0.036, 0.075), v2(0.033, 0.014), v2(0.0, 0.006)], at, 18));
        }
    }, &[(STAFF_AT, 0.0)]);
    // hooks for coats in the staff room
    one(&mut |m, _| {
        m.tint = 0.3;
        m.once(slat(v3(-0.55, 1.72, 0.012), v3(0.55, 1.72, 0.012), DVec3::Y, 0.10, 0.022), Stuff::Timber);
        m.tint = 0.0;
        for k in 0..5 {
            let x = -0.44 + 0.22 * f64::from(k);
            m.once(bent(&[v3(x, 1.73, 0.02), v3(x, 1.70, 0.06), v3(x, 1.71, 0.09), v3(x, 1.75, 0.10)], 0.006, 7), Stuff::Bronze);
        }
    }, &[(v3(4.938, 0.0, -10.4), FRAC_PI_2)]);
    let lights = [(-5.95, -2.4), (-0.75, -2.4), (-6.0, -5.56), (-1.5, -5.56), (3.2, -5.56), (6.6, -5.56), (-5.8, -9.22), (-1.9, -9.22), (1.1, -7.6), (6.46, -9.3)];
    one(&mut |m, _| globe(m, 0.32), &lights.map(|(x, z)| (v3(x, CEILING, z), 0.0)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everybody_finds_room() {
        let s = spots();
        let walls = blocks();
        let hits = |p: DVec3, r: f64, from: f64| walls.iter().find(|b| p.x > b[0].x - r && p.x < b[1].x + r && p.z > b[0].z - r && p.z < b[1].z + r && b[1].y > from && b[0].y < 1.9);
        // every way can be walked with half a metre to spare across
        for way in [&s.into, &s.to_care, &s.to_ward, &s.to_theatre, &s.to_staff, &s.to_porch] {
            for w in way.windows(2) {
                for k in 0..=40 {
                    let p = w[0].lerp(w[1], f64::from(k) / 40.0);
                    assert!(hits(p, 0.28, 0.1).is_none(), "{p} runs into {:?}", hits(p, 0.28, 0.1));
                }
            }
        }
        for p in s.bed_side.iter().chain([&s.asks, &s.clerk, &s.couch_side, &s.table_side, &s.street, &s.door]) {
            assert!(hits(p.at, 0.2, 0.1).is_none(), "{p:?} stands in {:?}", hits(p.at, 0.2, 0.1));
        }
        assert_eq!((s.beds.len(), s.bed_chairs.len(), s.chairs.len()), (6, 6, 6));
    }

    #[test]
    fn it_keeps_to_its_lot_and_to_its_budget() {
        let h = hospital(&HospitalSpec::default());
        let (lo, hi) = h.model.bounds().expect("a house");
        assert!(lo.x > -HALF - 0.6 && hi.x < HALF + 0.6 && lo.z > -DEEP - 0.6 && hi.z < 6.2, "{lo} {hi}");
        let b = h.baked();
        println!("{} pieces, {} triangles", h.model.pieces.len(), b.indices.len() / 3);
        assert!(b.points.iter().all(|p| p.pos.is_finite() && p.normal.is_finite()));
        assert!(b.indices.len() / 3 < 420_000);
    }
}
