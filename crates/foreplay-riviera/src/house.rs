// SPDX-License-Identifier: MPL-2.0
//! Houses of the harbour and the hill town: our own coast, a little Liguria and a little Aegean.
//!
//! Thick walls in panels with real holes, splayed jambs, casement windows, louvred shutters in
//! painted wood, carved surrounds, hoods and pediments, stone portals with panelled doors,
//! balconies of slate on scrolled brackets with bellied iron, rows of vaults behind an arcade,
//! deep eaves on rafters or on a moulded cornice, tiled roofs, chimneys with little houses on top.
//!
//! The floor of the ground storey is height 0, the front looks along +z.

use crate::bake::{Baked, Care, bake_with};
use crate::sculpt::{grid, v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Storey, Stuff};
use foreplay_polyamour::building_openings::{OpeningHead, inset_outline, opening_outline};
use foreplay_polyamour::building_pieces::{PieceMesh, PieceVertex};
use foreplay_polyamour::building_trim::{TrimPart, cornice_profile, frame_ring, join, lathe, panel_door, plate, scroll_bracket, soft_box, stone_paths, sweep, tube, window_sill};
use foreplay_polyamour::handmade_kit::Rng;
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Tints of painted wood: which paint of the house.
pub const SHUTTER: f32 = 0.1;
pub const DOOR: f32 = 0.4;
pub const FRAME: f32 = 0.7;
/// Tints of stucco: the wall, and what is painted pale on it.
pub const WALL: f32 = 0.0;
pub const PALE: f32 = 0.9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// Up in the old town: plain, tall, much stone.
    Hill,
    /// On the harbour: painted, with mouldings.
    Harbour,
    /// The same over a vaulted arcade.
    Arcade,
    /// White cubes with round edges and a roof to sit on.
    White,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Roof {
    Hip,
    /// Ridge along the street.
    Gable,
    /// Gable towards the street.
    GableFront,
    Terrace,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trim {
    /// Only sills.
    Bare,
    /// A pale painted band.
    Band,
    /// A carved frame.
    Frame,
    /// Frames, and hoods or gables over the best floor.
    Hood,
}

/// An outside stair: it starts at the front corner and climbs towards the back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stair {
    /// On the left side, seen from inside looking out; else on the right.
    pub left: bool,
    /// Height of the street at its foot, over the floor.
    pub ground: f64,
}

/// Sizes in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct HouseSpec {
    pub wide: f64,
    pub deep: f64,
    pub floors: u32,
    pub ground_h: f64,
    pub floor_h: f64,
    /// How far the walls go on under the floor.
    pub sunk: f64,
    pub style: Style,
    pub roof: Roof,
    /// Height of the roof for each metre inwards.
    pub pitch: f64,
    pub trim: Trim,
    /// Corner stones.
    pub quoins: bool,
    /// Shop windows on the ground floor.
    pub shop: bool,
    pub balcony: bool,
    /// Left, right and back stand free.
    pub open: [bool; 3],
    /// An outbuilding: no front door.
    pub annex: bool,
    /// A stone stair along a free side up to a door of the first storey.
    pub stair: Option<Stair>,
    pub seed: u64,
}

impl HouseSpec {
    /// A house of a style; everything not said comes from the seed.
    #[must_use]
    pub fn new(style: Style, wide: f64, deep: f64, floors: u32, seed: u64) -> Self {
        let mut r = Rng::new(seed ^ 0x5EED_4075);
        let roof = match (style, r.next()) {
            (Style::White, _) => Roof::Terrace,
            (_, x) if x < 0.46 => Roof::Hip,
            (_, x) if x < 0.78 => Roof::Gable,
            (_, x) if x < 0.90 => Roof::GableFront,
            _ => Roof::Terrace,
        };
        let trim = match (style, r.next()) {
            (Style::White, x) => if x < 0.6 { Trim::Bare } else { Trim::Band },
            (Style::Hill, x) if x < 0.30 => Trim::Bare,
            (Style::Hill, x) if x < 0.55 => Trim::Band,
            (Style::Hill, x) if x < 0.88 => Trim::Frame,
            (Style::Hill, _) => Trim::Hood,
            (_, x) if x < 0.22 => Trim::Band,
            (_, x) if x < 0.55 => Trim::Frame,
            _ => Trim::Hood,
        };
        Self {
            wide,
            deep,
            floors: floors.max(1),
            ground_h: if matches!(style, Style::Arcade | Style::Harbour) { r.span(3.4, 3.8) } else { r.span(2.95, 3.4) },
            floor_h: r.span(2.85, 3.2),
            sunk: 0.5,
            style,
            roof,
            pitch: r.span(0.36, 0.47),
            trim,
            quoins: style != Style::White && r.next() < 0.36,
            shop: style == Style::Arcade || (style == Style::Harbour && r.next() < 0.45),
            balcony: floors > 1 && r.next() < if style == Style::Hill { 0.35 } else { 0.55 },
            open: [true; 3],
            annex: false,
            stair: None,
            seed,
        }
    }
    /// Floor of a storey.
    #[must_use]
    pub fn floor(&self, k: u32) -> f64 {
        if k == 0 { 0.0 } else { self.ground_h + self.floor_h * f64::from(k - 1) }
    }
    /// How high openings of a storey may go.
    fn ceiling(&self, k: u32) -> f64 {
        let over = if self.trim == Trim::Hood { 0.44 } else { 0.24 };
        let last = if self.roof == Roof::Terrace { 0.15 } else if cornice(self) { 0.46 } else { 0.30 };
        if k + 1 == self.floors { self.eave() - last - over } else { self.floor(k + 1) - 0.42 }
    }
    /// Top of the walls under the roof, or the terrace itself.
    #[must_use]
    pub fn eave(&self) -> f64 {
        self.floor(self.floors) + 0.15 + 0.4 * ((self.seed >> 7) % 100) as f64 / 100.0
    }
    /// Top of the walls, with the parapet of a terrace.
    #[must_use]
    pub fn top(&self) -> f64 {
        self.eave() + if self.roof == Roof::Terrace { PARAPET } else { 0.0 }
    }
}

const PARAPET: f64 = 0.95;
/// Thickness of the walls.
const THICK: f64 = 0.45;
/// Depth of the arcade behind the front.
pub const ARCADE: f64 = 2.6;

/// Colours of a house, as linear light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Paints {
    pub wall: [f32; 3],
    pub pale: [f32; 3],
    pub shutter: [f32; 3],
    pub door: [f32; 3],
    pub frame: [f32; 3],
}

/// Sun-bleached lime paints and dark or sea-worn woodwork, by seed.
#[must_use]
pub fn paints(style: Style, seed: u64) -> Paints {
    let mut r = Rng::new(seed ^ 0xC010_0125);
    let walls: &[[f32; 3]] = &[[0.62, 0.36, 0.17], [0.66, 0.47, 0.23], [0.58, 0.26, 0.17], [0.68, 0.55, 0.38], [0.60, 0.40, 0.31], [0.52, 0.20, 0.13], [0.66, 0.60, 0.48], [0.63, 0.42, 0.13], [0.42, 0.47, 0.40]];
    let woods: &[[f32; 3]] = &[[0.035, 0.13, 0.085], [0.05, 0.17, 0.15], [0.07, 0.16, 0.24], [0.16, 0.065, 0.035], [0.13, 0.17, 0.13], [0.22, 0.25, 0.23]];
    let blues: &[[f32; 3]] = &[[0.025, 0.11, 0.32], [0.04, 0.20, 0.36], [0.09, 0.27, 0.36], [0.12, 0.20, 0.12]];
    let white = style == Style::White;
    let wood = if white { blues } else { woods };
    let mut any = |from: &[[f32; 3]]| from[r.below(from.len())];
    let shutter = any(wood);
    Paints {
        wall: if white { [0.80, 0.79, 0.75] } else { any(walls) },
        pale: if white { [0.82, 0.81, 0.78] } else { [0.70, 0.64, 0.53] },
        shutter,
        door: if any(wood) == shutter { [0.13, 0.055, 0.030] } else { any(wood) },
        frame: if white { shutter } else { [0.60, 0.57, 0.50] },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hole {
    Window,
    Door,
    Shop,
    /// Down to the floor, behind a balcony.
    French,
}

/// An opening of the front, in metres along it and up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opening {
    pub kind: Hole,
    pub x: [f64; 2],
    pub y: [f64; 2],
    pub head: OpeningHead,
}

/// Where something living or shining belongs; the level decides what.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkKind {
    /// Flower box on a sill. Size: its length.
    SillBox,
    /// Pots on a balcony. Size: length, -, depth.
    Balcony,
    /// Pots beside a door. Size: half the width of the step.
    Doorstep,
    Lantern,
    /// Pots on a roof terrace.
    Terrace,
    /// A pot on a step.
    Step,
    /// Leaves over a pergola. Size: across, -, along.
    Pergola,
    /// A climber at the foot of something. Size: height.
    Climber,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mark {
    pub kind: MarkKind,
    pub at: DVec3,
    pub yaw: f64,
    pub size: DVec3,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct House {
    pub model: BuildingModel,
    /// Openings of the front.
    pub openings: Vec<Opening>,
    pub marks: Vec<Mark>,
    /// Planes of the tiled roof, their lowest edge first.
    pub roofs: Vec<Vec<DVec3>>,
    pub eave: f64,
    pub top: f64,
    /// Nothing inside this box can be seen from outside.
    pub inner: [DVec3; 2],
}

impl House {
    /// The house as one mesh, without what nobody can see.
    #[must_use]
    pub fn baked(&self) -> Baked {
        let mut b = bake_with(&self.model, Care { reach: 1.1, rays: 40, alike: true });
        let [lo, hi] = self.inner.map(|p| p.as_vec3());
        b.drop_where(|t| {
            let touches = t.iter().all(|p| p.edge == TOUCHES);
            let within = t.iter().all(|p| p.pos.cmpge(lo).all() && p.pos.cmple(hi).all());
            touches || within || t.iter().all(|p| p.open < 0.015 && p.stuff != Stuff::Glass)
        });
        b
    }
}

/// Adds a flat face with metres for uv.
pub(crate) fn face(m: &mut PieceMesh, p: &[DVec3]) {
    face_marked(m, p, 0.3);
}

pub(crate) fn face_marked(m: &mut PieceMesh, p: &[DVec3], edge: f32) {
    let n = (p[1] - p[0]).cross(p[p.len() - 1] - p[0]).normalize_or(DVec3::Z);
    let a = n.abs();
    let k = m.vertices.len() as u32;
    for q in p {
        let uv = if a.z >= a.x && a.z >= a.y { [q.x, q.y] } else if a.x >= a.y { [q.z, q.y] } else { [q.x, q.z] };
        m.vertices.push(PieceVertex { pos: q.as_vec3().to_array(), normal: n.as_vec3().to_array(), uv: uv.map(|x| x as f32), edge });
    }
    for i in 1..p.len() as u32 - 1 {
        m.indices.extend([k, k + i, k + i + 1]);
    }
}

/// Where a ray from inside a convex outline leaves it.
fn leave(o: &[DVec2], c: DVec2, d: DVec2) -> DVec2 {
    let n = o.len();
    for i in 0..n {
        let (a, b) = (o[i] - c, o[(i + 1) % n] - c);
        let e = b - a;
        let det = d.perp_dot(e);
        if det > 1e-12 {
            let s = a.perp_dot(e) / det;
            let t = a.perp_dot(d) / det;
            if s >= 0.0 && (-1e-9..=1.0 + 1e-9).contains(&t) {
                return c + d * s;
            }
        }
    }
    c
}

/// `edge` of faces that lie against another panel.
pub(crate) const TOUCHES: f32 = 9.0;

/// A piece of wall from `x0, y0` to `x1, y1`, its face at z = 0, with one hole that opens a little
/// towards the inside and has a worn edge. `ends`: its narrow sides can be seen.
#[must_use]
pub fn wall_panel(x: [f64; 2], y: [f64; 2], thick: f64, hole: Option<&[DVec2]>, ends: bool) -> PieceMesh {
    // what touches the next panel is marked, so that it can be left out of a finished picture
    let mark = if ends { 0.3 } else { TOUCHES };
    let mut m = PieceMesh::default();
    let rect = [v2(x[0], y[0]), v2(x[1], y[0]), v2(x[1], y[1]), v2(x[0], y[1])];
    let Some(hole) = hole else {
        // a field of quads, so that the wall can belly
        let n = [((x[1] - x[0]) / 1.6).ceil().max(1.0) as usize, ((y[1] - y[0]) / 1.6).ceil().max(1.0) as usize];
        let at = |i: usize, j: usize| v3(x[0] + (x[1] - x[0]) * i as f64 / n[0] as f64, y[0] + (y[1] - y[0]) * j as f64 / n[1] as f64, 0.0);
        for i in 0..n[0] {
            for j in 0..n[1] {
                face(&mut m, &[at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
            let (a, b) = (at(i, 0), at(i + 1, 0));
            let back = |p: DVec3| p.with_z(-thick);
            face_marked(&mut m, &[back(a), back(b), b, a], mark);
            let (a, b) = (at(i, n[1]), at(i + 1, n[1]));
            face_marked(&mut m, &[a, b, back(b), back(a)], mark);
        }
        for j in 0..n[1] {
            let (a, b) = (at(0, j), at(0, j + 1));
            face_marked(&mut m, &[a, b, b.with_z(-thick), a.with_z(-thick)], mark);
            let (a, b) = (at(n[0], j), at(n[0], j + 1));
            face_marked(&mut m, &[a, a.with_z(-thick), b.with_z(-thick), b], mark);
        }
        let r = rect.map(|p| p.extend(-thick));
        face_marked(&mut m, &[r[1], r[0], r[3], r[2]], mark);
        return m;
    };
    let c = hole.iter().sum::<DVec2>() / hole.len() as f64;
    let mut dirs: Vec<DVec2> = hole.iter().chain(&rect).map(|p| (*p - c).normalize_or_zero()).collect();
    for (k, a) in rect.iter().enumerate() {
        let b = rect[(k + 1) % 4];
        let n = (a.distance(b) / 1.3).ceil() as usize;
        dirs.extend((1..n).map(|i| (a.lerp(b, i as f64 / n as f64) - c).normalize_or_zero()));
    }
    dirs.sort_by(|a, b| a.y.atan2(a.x).total_cmp(&b.y.atan2(b.x)));
    dirs.dedup_by(|a, b| a.distance(*b) < 0.004);
    let soft = 0.014;
    let edge = inset_outline(hole, -soft);
    let back = inset_outline(hole, -0.05);
    let outer: Vec<DVec2> = dirs.iter().map(|d| leave(&rect, c, *d)).collect();
    let ring = |o: &[DVec2], z: f64| dirs.iter().zip(&outer).map(|(d, far)| {
        let p = leave(o, c, *d);
        // never past the edge of the panel, as at the foot of a door
        let p = if p.distance(c) > far.distance(c) { *far } else { p };
        p.extend(z)
    }).collect::<Vec<DVec3>>();
    let rows = [
        outer.iter().map(|p| p.extend(-thick)).collect::<Vec<_>>(),
        outer.iter().map(|p| p.extend(0.0)).collect(),
        ring(&edge, 0.0),
        ring(hole, -soft),
        ring(&back, -thick),
        outer.iter().map(|p| p.extend(-thick)).collect(),
    ];
    let n = dirs.len();
    for (k, w) in rows.windows(2).enumerate() {
        for i in 0..n {
            let j = (i + 1) % n;
            let q = [w[0][i], w[0][j], w[1][j], w[1][i]];
            for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                if (t[1] - t[0]).cross(t[2] - t[0]).length_squared() > 1e-14 {
                    face_marked(&mut m, &t, if k == 0 || k == 4 { mark } else { 0.3 });
                }
            }
        }
    }
    m
}

/// One side of the house: its middle at floor height, and which way it looks.
#[derive(Clone, Copy, Debug)]
struct Side {
    at: DVec3,
    yaw: f64,
    half: f64,
}

impl Side {
    fn p(&self, x: f64, y: f64, z: f64) -> DVec3 {
        self.at + DMat3::from_rotation_y(self.yaw) * v3(x, y, z)
    }
}

struct Yard<'a> {
    s: &'a HouseSpec,
    m: BuildingModel,
    r: Rng,
    front: Vec<Opening>,
    kept: HashMap<(&'static str, [i64; 3]), Vec<(u32, f32)>>,
    marks: Vec<Mark>,
}

impl<'a> Yard<'a> {
    fn new(s: &'a HouseSpec) -> Self {
        Self { s, m: BuildingModel::default(), r: Rng::new(s.seed), front: Vec::new(), kept: HashMap::new(), marks: Vec::new() }
    }
}

fn q(x: f64) -> i64 {
    (x * 200.0).round() as i64
}

impl Yard<'_> {
    fn put(&mut self, mesh: PieceMesh, stuff: Stuff, side: Side, at: DVec3) {
        if mesh.indices.is_empty() {
            return;
        }
        let id = self.m.shape(mesh, stuff);
        self.m.stand(id, side.p(at.x, at.y, at.z), side.yaw);
    }
    /// The same parts as before when the name and the sizes are the same.
    fn again(&mut self, name: &'static str, size: [f64; 3], side: Side, at: DVec3, turn: f64, make: impl FnOnce() -> Vec<(Stuff, f32, PieceMesh)>) {
        let key = (name, size.map(q));
        if !self.kept.contains_key(&key) {
            let parts = make().into_iter().filter(|p| !p.2.indices.is_empty()).map(|(s, t, mesh)| (self.m.shape(mesh, s), t)).collect();
            self.kept.insert(key, parts);
        }
        for (id, tint) in self.kept[&key].clone() {
            self.m.tint = tint;
            self.m.stand(id, side.p(at.x, at.y, at.z), side.yaw + turn);
        }
        self.m.tint = 0.0;
    }
    fn mark(&mut self, kind: MarkKind, side: Side, at: DVec3, size: DVec3) {
        self.marks.push(Mark { kind, at: side.p(at.x, at.y, at.z), yaw: side.yaw, size });
    }
}

/// Two leaves with three panes each, or one light under an arch. Origin in the middle of the sill,
/// the outside at z = 0.
pub(crate) fn casement(w: f64, h: f64, head: OpeningHead) -> Vec<(Stuff, f32, PieceMesh)> {
    let (mut wood, mut glass) = (PieceMesh::default(), PieceMesh::default());
    let o = opening_outline(0.0, 0.0, w, h, head, 14);
    join(&mut wood, &frame_ring(&o, 0.055, -0.09, 0.0, 0.012));
    let i = inset_outline(&o, 0.052);
    join(&mut glass, &plate(&i, -0.050, -0.046, 0.0));
    let spring = o[2].y.min(h);
    let bar = |m: &mut PieceMesh, a: DVec2, b: DVec2, z: f64| {
        let c = [a.extend(z - 0.035), v3(b.x, a.y, z - 0.035), b.extend(z - 0.035), v3(a.x, b.y, z - 0.035)];
        // the face stands a little inside its foot, like a glazing bar
        let mid = (c[0] + c[2]) * 0.5;
        let up = c.map(|p| {
            let e = p - mid;
            let slim = |x: f64, long: bool| if long { x } else { x * 0.6 };
            let wide = (b.x - a.x) > (b.y - a.y);
            mid + v3(slim(e.x, wide), slim(e.y, !wide), 0.035)
        });
        face(m, &up);
        for k in 0..4 {
            let j = (k + 1) % 4;
            face(m, &[c[k], c[j], up[j], up[k]]);
        }
    };
    let (l, r) = (i[0].x, i[1].x);
    let y0 = i[0].y;
    let y1 = if head == OpeningHead::Flat { h - 0.052 } else { spring };
    for (a, b) in [(l, -0.004), (0.004, r)] {
        let leaf = [v2(a, y0), v2(b, y0), v2(b, y1), v2(a, y1)];
        join(&mut wood, &frame_ring(&leaf, 0.048, -0.062, -0.014, 0.012));
        for k in 1..3 {
            let y = y0 + (y1 - y0) * f64::from(k) / 3.0;
            bar(&mut wood, v2(a + 0.04, y - 0.010), v2(b - 0.04, y + 0.010), -0.024);
        }
    }
    bar(&mut wood, v2(-0.022, y0 + 0.02), v2(0.022, y1 - 0.02), -0.006);
    if head != OpeningHead::Flat {
        bar(&mut wood, v2(l, spring - 0.03), v2(r, spring + 0.03), -0.010);
        bar(&mut wood, v2(-0.013, spring), v2(0.013, h - 0.05), -0.024);
    }
    vec![(Stuff::PaintedWood, FRAME, wood), (Stuff::Glass, 0.0, glass)]
}

/// A board from `lo` to `hi`, its two faces a little smaller than its middle: soft edges for ten
/// quads.
fn board(m: &mut PieceMesh, lo: DVec2, hi: DVec2, z: [f64; 2]) {
    slab(m, lo, hi, z, 0.005);
}

/// A cut stone set in a wall, its face to the front.
pub(crate) fn block(lo: DVec3, hi: DVec3, e: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    slab(&mut m, lo.truncate(), hi.truncate(), [lo.z, hi.z], e);
    m
}

fn slab(m: &mut PieceMesh, lo: DVec2, hi: DVec2, z: [f64; 2], e: f64) {
    let ring = |g: f64, z: f64| [v3(lo.x + g, lo.y + g, z), v3(hi.x - g, lo.y + g, z), v3(hi.x - g, hi.y - g, z), v3(lo.x + g, hi.y - g, z)];
    let (back, mid, front) = (ring(e, z[0]), ring(0.0, z[1] - e), ring(e, z[1]));
    face(m, &front);
    face(m, &[back[3], back[2], back[1], back[0]]);
    for k in 0..4 {
        let j = (k + 1) % 4;
        face(m, &[mid[k], mid[j], front[j], front[k]]);
        face(m, &[back[k], back[j], mid[j], mid[k]]);
    }
}

/// A louvred leaf hung on its left edge: x from 0 to `w`, its back at z = 0. The lowest third can
/// be a solid panel.
pub(crate) fn shutter(w: f64, h: f64, solid: bool) -> Vec<(Stuff, f32, PieceMesh)> {
    let mut m = PieceMesh::default();
    let (stile, t) = (0.062, 0.038);
    let mut b = |lo: DVec2, hi: DVec2, z: [f64; 2], _: f64| board(&mut m, lo, hi, z);
    b(v2(0.0, 0.0), v2(stile, h), [0.0, t], 0.006);
    b(v2(w - stile, 0.0), v2(w, h), [0.0, t], 0.006);
    let mid = if solid { h * 0.36 } else { h * 0.47 };
    let rails = [(0.0, 0.095), (mid, mid + 0.07), (h - 0.07, h)];
    for (a, c) in rails {
        b(v2(stile, a), v2(w - stile, c), [0.002, t - 0.002], 0.005);
    }
    if solid {
        b(v2(stile, 0.095), v2(w - stile, mid), [0.012, 0.024], 0.0);
        b(v2(stile + 0.03, 0.125), v2(w - stile - 0.03, mid - 0.03), [0.012, 0.032], 0.012);
    }
    // slats: thin boards that lean out at their foot
    for (k, (from, to)) in [(rails[0].1, rails[1].0), (rails[1].1, rails[2].0)].into_iter().enumerate() {
        if solid && k == 0 {
            continue;
        }
        let n = ((to - from) / 0.052).round().max(1.0);
        let step = (to - from) / n;
        for i in 0..n as usize {
            let y = from + step * i as f64;
            let (x0, x1) = (stile - 0.004, w - stile + 0.004);
            let (lo, hi) = (v2(t - 0.005, y + 0.003), v2(0.005, y + step + 0.008));
            let p = [v3(x0, lo.y, lo.x), v3(x1, lo.y, lo.x), v3(x1, hi.y, hi.x), v3(x0, hi.y, hi.x)];
            face(&mut m, &p);
            face(&mut m, &[p[3], p[2], p[1], p[0]]);
        }
    }
    vec![(Stuff::PaintedWood, SHUTTER, m)]
}

/// A moulding up one side of an opening, over it and down again.
pub(crate) fn architrave(w: f64, h: f64, head: OpeningHead, profile: &[DVec2]) -> PieceMesh {
    let o = opening_outline(0.0, 0.0, w, h, head, 14);
    let path: Vec<DVec3> = o[1..].iter().chain(&o[..1]).map(|p| p.extend(0.0)).collect();
    sweep(profile, &path, DVec3::Z, false)
}

/// Moulded frame, `(out, up)` from its outer edge to the opening.
pub(crate) fn frame_profile(w: f64, up: f64) -> Vec<DVec2> {
    [(1.0, -0.4), (1.0, 0.85), (0.97, 1.0), (0.80, 1.0), (0.74, 0.86), (0.70, 0.66), (0.42, 0.62), (0.40, 0.46), (0.10, 0.42), (0.04, 0.34), (0.0, 0.2), (0.0, -0.4)]
        .iter()
        .map(|p| v2(p.0 * w, p.1 * up))
        .collect()
}

/// Cornice over an opening on two scrolls; with `gable` a small pediment stands on it.
pub(crate) fn hood(w: f64, gable: bool) -> PieceMesh {
    let half = w * 0.5;
    let mut m = PieceMesh::default();
    let profile = cornice_profile(0.17, 0.17);
    join(&mut m, &sweep(&profile, &[v3(-half, 0.0, 0.0), v3(half, 0.0, 0.0)], DVec3::Y, false));
    if gable {
        let rise = w * 0.21;
        let thin: Vec<DVec2> = profile.iter().map(|p| v2(p.x * 1.02, p.y * 0.62)).collect();
        join(&mut m, &sweep(&thin, &[v3(-half, 0.14, 0.0), v3(0.0, 0.14 + rise, 0.0), v3(half, 0.14, 0.0)], DVec3::Y, false));
        join(&mut m, &plate(&[v2(-half + 0.12, 0.15), v2(half - 0.12, 0.15), v2(0.0, 0.16 + rise)], -0.02, 0.045, 0.006));
        // a shell in the field
        let r = rise * 0.62;
        let mut rows = Vec::new();
        for i in 0..=5 {
            let t = f64::from(i) / 5.0;
            rows.push((0..=22).map(|j| {
                let a = PI * f64::from(j) / 22.0;
                let rib = 0.5 + 0.5 * (a * 18.0).cos();
                let q = v2(-a.cos(), a.sin()) * r * t * (1.0 - 0.06 * rib * t);
                v3(q.x, 0.19 + q.y, 0.045 + 0.030 * (PI * (0.15 + 0.7 * t)).sin() * (0.55 + 0.45 * rib))
            }).collect());
        }
        let mut shell = grid(&rows, false);
        foreplay_polyamour::handmade_kit::outward(&mut shell);
        for v in &mut shell.vertices {
            if v.normal[2] < 0.0 {
                v.normal = v.normal.map(|x| -x);
            }
        }
        for t in shell.indices.chunks_exact_mut(3) {
            let p = [t[0], t[1], t[2]].map(|i| DVec3::from(shell.vertices[i as usize].pos.map(f64::from)));
            if (p[1] - p[0]).cross(p[2] - p[0]).z < 0.0 {
                t.swap(1, 2);
            }
        }
        join(&mut m, &shell);
    }
    m
}

/// Bellied iron railing round a balcony `w` wide and `d` deep, standing on height 0.
fn railing(w: f64, d: f64, pattern: u64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let (half, z, top) = (w * 0.5 - 0.05, d - 0.06, 0.98);
    let bar = |m: &mut PieceMesh, a: DVec3, b: DVec3, r: f64| {
        let e = (b - a).normalize();
        let side = if e.y.abs() > 0.5 { DVec3::X } else { DVec3::Y };
        let t = e.cross(side) * r;
        let s = side * r * if e.y.abs() > 0.5 { 1.0 } else { 0.6 };
        let four = [t + s, s - t, -t - s, t - s];
        let three = [s * 1.5, -s * 0.75 - t * 1.3, -s * 0.75 + t * 1.3];
        let c: &[DVec3] = if r < 0.008 { &three } else { &four };
        for k in 0..c.len() {
            let j = (k + 1) % c.len();
            face(m, &[a + c[k], a + c[j], b + c[j], b + c[k]]);
        }
    };
    let corners = [v3(-half, 0.0, 0.0), v3(-half, 0.0, z), v3(half, 0.0, z), v3(half, 0.0, 0.0)];
    for (y, r) in [(top, 0.024), (top - 0.13, 0.009), (0.07, 0.011)] {
        for c in corners.windows(2) {
            bar(&mut m, c[0] + DVec3::Y * y, c[1] + DVec3::Y * y, r);
        }
    }
    let belly = |t: f64| 0.105 * (PI * (t * 1.9).min(1.0)).sin().powi(2) * f64::from(u8::from(pattern % 3 != 0));
    for (k, c) in corners.windows(2).enumerate() {
        let e = (c[1] - c[0]).normalize();
        let out = e.cross(DVec3::Y);
        let l = c[0].distance(c[1]);
        let n = (l / 0.118).round().max(2.0) as usize;
        for i in usize::from(k > 0)..=n {
            let at = c[0] + e * (l * i as f64 / n as f64);
            let rows = 4;
            let line: Vec<DVec3> = (0..=rows).map(|j| f64::from(j) / f64::from(rows)).map(|t| at + DVec3::Y * (0.07 + (top - 0.07) * t) + out * belly(t)).collect();
            for p in line.windows(2) {
                bar(&mut m, p[0], p[1], 0.0065);
            }
            // rings under the rail, or a collar on every other bar
            if pattern % 2 == 0 && i < n {
                let c = at + e * (l * 0.5 / n as f64) + DVec3::Y * (top - 0.068);
                let ring: Vec<DVec3> = (0..=8).map(|j| TAU * f64::from(j) / 8.0).map(|a| c + (e * a.cos() + DVec3::Y * a.sin()) * 0.050).collect();
                join(&mut m, &tube(&ring, 0.006, 3));
            } else if i % 2 == 0 {
                join(&mut m, &soft_box(at + out * belly(0.5) + v3(-0.016, 0.50, -0.016), at + out * belly(0.5) + v3(0.016, 0.545, 0.016), 0.005));
            }
        }
    }
    m
}

/// A wedge stone of an arch round the origin, from radius `r` out by `t`.
fn wedge(a: [f64; 2], r: f64, t: f64, z: f64) -> PieceMesh {
    let gap = 0.0035 / r;
    let (a0, a1) = (a[0] + gap, a[1] - gap);
    let p = |a: f64, r: f64| v2(a.cos(), a.sin()) * r;
    let mid = 0.5 * (a0 + a1);
    plate(&[p(a0, r), p(a0, r + t), p(mid, r + t), p(a1, r + t), p(a1, r), p(mid, r)], -0.10, z, 0.014)
}

/// Builds one.
#[must_use]
pub fn house(s: &HouseSpec) -> House {
    let mut y = Yard::new(s);
    let (hw, hd) = (s.wide * 0.5, s.deep * 0.5);
    let (eave, top) = (s.eave(), s.top());
    let foot = [v2(-hw, -hd), v2(hw, -hd), v2(hw, hd), v2(-hw, hd)];
    y.m.storeys = (0..s.floors).map(|k| Storey { elevation: s.floor(k), height: if k == 0 { s.ground_h } else { s.floor_h }, outline: foot.to_vec(), holes: Vec::new() }).collect();
    let front = Side { at: v3(0.0, 0.0, hd), yaw: 0.0, half: hw };
    let right = Side { at: v3(hw, 0.0, 0.0), yaw: FRAC_PI_2, half: hd };
    let back = Side { at: v3(0.0, 0.0, -hd), yaw: PI, half: hw };
    let left = Side { at: v3(-hw, 0.0, 0.0), yaw: -FRAC_PI_2, half: hd };
    let openings = plan_front(&mut y);
    y.front.clone_from(&openings);
    let arcade = s.style == Style::Arcade;
    // how far the front of the ground floor stands back
    let deep = if arcade { ARCADE } else { 0.0 };
    let shopfront = Side { at: front.at - DVec3::Z * deep, ..front };

    // front, storey by storey
    for k in 0..s.floors {
        y.m.storey = k as u16;
        let mine: Vec<Opening> = openings.iter().copied().filter(|o| o.y[0] >= s.floor(k) - 0.01 && o.y[0] < s.floor(k + 1) - 0.01).collect();
        let hy = [if k == 0 { -s.sunk } else { s.floor(k) }, if k + 1 == s.floors { top } else { s.floor(k + 1) }];
        let side = if k == 0 { shopfront } else { front };
        wall(&mut y, side, [-hw, hw], hy, &mine);
        for o in &mine {
            fill(&mut y, side, o, k);
        }
    }
    if arcade {
        vaults(&mut y, front);
    }
    // the other sides
    for (k, side) in [(0usize, left), (1, right), (2, back)] {
        for f in 0..s.floors {
            y.m.storey = f as u16;
            let hy = [if f == 0 { -s.sunk } else { s.floor(f) }, if f + 1 == s.floors { top } else { s.floor(f + 1) }];
            // the walk behind the arches runs through
            let xs = if arcade && f == 0 && k < 2 { if k == 0 { [-side.half, side.half - ARCADE] } else { [-side.half + ARCADE, side.half] } } else { [-side.half, side.half] };
            let climbs = s.stair.is_some_and(|t| k == usize::from(!t.left)) && f < 2;
            let mine = if climbs { Vec::new() } else if s.open[k] { plan_side(&mut y, xs, f, k == 2) } else { Vec::new() };
            let mine = if climbs && f == 1 { outside_stair(&mut y, side).into_iter().collect() } else { mine };
            wall(&mut y, side, xs, hy, &mine);
            for o in &mine {
                fill(&mut y, side, o, f);
            }
        }
    }
    y.m.storey = s.floors as u16 - 1;
    dress_walls(&mut y, front, &openings, eave);
    let roofs = roof(&mut y, eave, top);
    // tie rods between the floors end in iron crosses
    if y.r.next() < 0.3 && s.floors > 1 && s.style != Style::White {
        for k in 1..s.floors {
            for x in [-0.36, 0.36] {
                y.again("tie", [0.0; 3], front, v3(x * s.wide, s.floor(k) - 0.12, 0.0), 0.0, || {
                    let mut m = PieceMesh::default();
                    for a in [PI * 0.25, -PI * 0.25] {
                        let d = v3(a.cos(), a.sin(), 0.0) * 0.27;
                        join(&mut m, &tube(&[-d + DVec3::Z * 0.018, d + DVec3::Z * 0.018], 0.022, 5));
                    }
                    join(&mut m, &soft_box(v3(-0.045, -0.045, 0.0), v3(0.045, 0.045, 0.05), 0.012));
                    vec![(Stuff::WroughtIron, 0.0, m)]
                });
            }
        }
    }
    let inner = [v3(-hw + THICK - 0.02, -s.sunk - 1.0, -hd + THICK - 0.02), v3(hw - THICK + 0.02, eave - 0.3, hd - THICK + 0.02 - deep)];
    House { model: y.m, openings, marks: y.marks, roofs, eave, top, inner }
}

/// The openings of the front of [`house`], without building the rest: where somebody goes in.
/// Metres along the front from its middle; over arches the front stands [`ARCADE`] back.
#[must_use]
pub fn front(s: &HouseSpec) -> Vec<Opening> {
    plan_front(&mut Yard::new(s))
}

/// The openings of the front: a door, shop windows or windows, and rows of windows above.
fn plan_front(y: &mut Yard) -> Vec<Opening> {
    let s = y.s;
    let mut out = Vec::new();
    if s.annex {
        return out;
    }
    let r = &mut y.r;
    let clear = s.wide - 0.8;
    let n = ((clear / r.span(1.95, 2.45)).floor() as usize).clamp(1, 5);
    let col = |i: usize| -0.5 * clear + clear * (i as f64 + 0.5) / n as f64;
    let (w, h) = (r.span(0.86, 1.05).min(clear / n as f64 - 0.5), r.span(1.42, 1.72));
    let door = r.below(n);
    let round_door = r.next() < if s.style == Style::White { 0.2 } else { 0.45 };
    // one floor with arched windows, on the finer houses
    let arched = if s.trim == Trim::Hood && r.next() < 0.35 { 1 + r.below(2) as u32 } else { 99 };
    let bal = if s.balcony && s.floors > 1 { (1 + r.below(s.floors as usize - 1) as u32, r.below(n), r.next() < 0.3) } else { (99, 0, false) };
    let uneven = if s.style == Style::Hill || s.style == Style::White { 0.14 } else { 0.03 };
    for i in 0..n {
        let x = col(i);
        if i == door {
            let dw = r.span(1.02, 1.22);
            let head = if round_door { OpeningHead::Round } else { OpeningHead::Flat };
            let dh = (if round_door { 2.15 + dw * 0.5 } else { r.span(2.45, 2.75) }).min(s.ground_h - 0.55);
            out.push(Opening { kind: Hole::Door, x: [x - dw * 0.5, x + dw * 0.5], y: [0.0, dh], head });
        } else if s.shop {
            let sw = (clear / n as f64 - 0.62).clamp(1.1, 2.5);
            out.push(Opening { kind: Hole::Shop, x: [x - sw * 0.5, x + sw * 0.5], y: [0.0, (s.ground_h - 0.75).min(2.75)], head: if r.next() < 0.5 { OpeningHead::Segmental { rise: 0.14 } } else { OpeningHead::Flat } });
        } else {
            let gw = w * 0.92;
            out.push(Opening { kind: Hole::Window, x: [x - gw * 0.5, x + gw * 0.5], y: [1.02, (1.02 + h * 0.9).min(s.ground_h - 0.5)], head: OpeningHead::Flat });
        }
    }
    for f in 1..s.floors {
        let y0 = s.floor(f);
        let attic = f + 1 == s.floors && s.floors > 2 && r.next() < 0.45;
        for i in 0..n {
            let x = col(i) + r.pm(uneven);
            if f == bal.0 && (i == bal.1 || bal.2) {
                let fw = w + 0.12;
                out.push(Opening { kind: Hole::French, x: [x - fw * 0.5, x + fw * 0.5], y: [y0 + 0.02, (y0 + 2.32).min(s.ceiling(f))], head: OpeningHead::Flat });
                continue;
            }
            let (sill, h) = if attic { (y0 + 1.0, h * 0.62) } else { (y0 + 0.84, h) };
            let head = if f == arched { OpeningHead::Round } else { OpeningHead::Flat };
            out.push(Opening { kind: Hole::Window, x: [x - w * 0.5, x + w * 0.5], y: [sill, (sill + h).min(s.ceiling(f))], head });
        }
    }
    out
}

/// Fewer and smaller windows, as they came to be over the years.
fn plan_side(y: &mut Yard, x: [f64; 2], f: u32, back: bool) -> Vec<Opening> {
    let s = y.s;
    let r = &mut y.r;
    let long = x[1] - x[0];
    let n = (((long - 1.2) / 2.8).floor() as usize).clamp(1, 3);
    let mut out = Vec::new();
    for i in 0..n {
        if r.next() < 0.34 {
            continue;
        }
        let c = x[0] + 0.6 + (long - 1.2) * (i as f64 + 0.5) / n as f64 + r.pm(0.15);
        let w = r.span(0.68, 0.92);
        if f == 0 && back && i == 0 && r.next() < 0.5 {
            out.push(Opening { kind: Hole::Door, x: [c - 0.47, c + 0.47], y: [0.0, 2.2], head: OpeningHead::Flat });
        } else {
            let y0 = s.floor(f) + 1.0;
            out.push(Opening { kind: Hole::Window, x: [c - w * 0.5, c + w * 0.5], y: [y0, (y0 + r.span(1.05, 1.4)).min(s.ceiling(f))], head: OpeningHead::Flat });
        }
    }
    out
}

/// A stone stair with a wall beside it; gives the door at its top, if there is room.
fn outside_stair(y: &mut Yard, side: Side) -> Option<Opening> {
    let s = y.s;
    let t = s.stair?;
    let d = if t.left { -1.0 } else { 1.0 };
    let landing = s.floor(1) - 0.17;
    let n = ((landing - t.ground) / 0.175).ceil().max(2.0) as usize;
    let (rise, run, w) = ((landing - t.ground) / n as f64, 0.28, 1.0);
    let foot = side.half - 0.7;
    if n as f64 * run + 1.5 > side.half * 2.0 - 1.1 {
        return None;
    }
    let x = |i: f64| d * (run * i - foot);
    let (x0, x1, x2) = (x(0.0), x(n as f64), x(n as f64) + d * 1.4);
    let order = |a: f64, b: f64| if a < b { (a, b) } else { (b, a) };
    let (rock, pale) = stone(s);
    y.m.tint = pale;
    for i in 0..n {
        let (a, b) = order(x(i as f64) - d * 0.03, x(i as f64 + 1.0));
        let top = t.ground + rise * (i as f64 + 1.0) + y.r.pm(0.004);
        y.put(soft_box(v3(a, top - rise - 0.08, -0.05), v3(b, top, w - 0.10), 0.014), rock, side, DVec3::ZERO);
        if i % 3 == 2 && y.r.next() < 0.5 {
            y.mark(MarkKind::Step, side, v3(0.5 * (a + b), top, 0.18), v3(0.5, 1.0, 0.5));
        }
    }
    let (a, b) = order(x1, x2);
    y.put(soft_box(v3(a, landing - 0.16, -0.05), v3(b, landing, w - 0.10), 0.010), rock, side, DVec3::ZERO);
    // the wall that carries it goes on as a parapet
    y.m.tint = WALL;
    let high = 0.82;
    let mut line = vec![v2(x0, -s.sunk + t.ground.min(0.0)), v2(x2, -s.sunk + t.ground.min(0.0)), v2(x2, landing + high), v2(x1, landing + high), v2(x0, t.ground + rise + high)];
    if d < 0.0 {
        line.reverse();
    }
    y.put(plate(&line, w - 0.16, w, 0.010), Stuff::Stucco, side, DVec3::ZERO);
    let (a, b) = order(x2 - d * 0.16, x2);
    y.put(soft_box(v3(a, -s.sunk, -0.02), v3(b, landing + high, w - 0.01), 0.010), Stuff::Stucco, side, DVec3::ZERO);
    // coping
    y.m.tint = pale;
    let cope: Vec<DVec2> = [(-0.20, -0.02), (0.035, -0.02), (0.045, 0.0), (0.045, 0.045), (0.03, 0.06), (-0.195, 0.06), (-0.21, 0.045), (-0.21, 0.0), (-0.20, -0.02)].iter().map(|p| v2(p.0, p.1)).collect();
    let mut path = vec![v3(x0 - d * 0.03, t.ground + rise + high, w), v3(x1, landing + high, w), v3(x2, landing + high, w), v3(x2, landing + high, 0.0)];
    if d < 0.0 {
        path.reverse();
    }
    y.put(sweep(&cope, &path, DVec3::Y, false), rock, side, DVec3::ZERO);
    y.m.tint = 0.0;
    let c = 0.5 * (x1 + x2) - d * 0.05;
    Some(Opening { kind: Hole::Door, x: [c - 0.43, c + 0.43], y: [s.floor(1), s.floor(1) + 2.08], head: OpeningHead::Flat })
}

/// A storey of wall in panels up to 3 m, each with at most one opening.
fn wall(y: &mut Yard, side: Side, x: [f64; 2], h: [f64; 2], holes: &[Opening]) {
    let mut sorted = holes.to_vec();
    sorted.sort_by(|a, b| a.x[0].total_cmp(&b.x[0]));
    let mut cuts = vec![x[0]];
    cuts.extend(sorted.windows(2).map(|w| 0.5 * (w[0].x[1] + w[1].x[0])));
    cuts.push(x[1]);
    y.m.bears = true;
    y.m.tint = WALL;
    for (k, c) in cuts.windows(2).enumerate() {
        let Some(o) = sorted.get(k) else {
            let n = ((c[1] - c[0]) / 3.0).ceil().max(1.0) as usize;
            for i in 0..n {
                let at = |i: usize| c[0] + (c[1] - c[0]) * i as f64 / n as f64;
                y.put(wall_panel([at(i), at(i + 1)], h, THICK, None, false), Stuff::Stucco, side, DVec3::ZERO);
            }
            continue;
        };
        // what is wider than a panel gets a plain one beside it
        let c = [c[0].max(o.x[0] - 1.6), c[1].min(o.x[1] + 1.6)];
        let all = [cuts[k], cuts[k + 1]];
        for rest in [[all[0], c[0]], [c[1], all[1]]] {
            if rest[1] - rest[0] > 1e-6 {
                y.put(wall_panel(rest, h, THICK, None, false), Stuff::Stucco, side, DVec3::ZERO);
            }
        }
        let mid = 0.5 * (o.x[0] + o.x[1]);
        let hole = opening_outline(mid, o.y[0], o.x[1] - o.x[0], o.y[1] - o.y[0], o.head, 14);
        y.put(wall_panel(c, h, THICK, Some(&hole), false), Stuff::Stucco, side, DVec3::ZERO);
    }
    y.m.bears = false;
}

fn stone(s: &HouseSpec) -> (Stuff, f32) {
    if s.style == Style::White { (Stuff::Stucco, PALE) } else { (Stuff::Limestone, 0.0) }
}

/// What stands in an opening and round it.
fn fill(y: &mut Yard, side: Side, o: &Opening, storey: u32) {
    let s = y.s;
    let (w, h) = (o.x[1] - o.x[0], o.y[1] - o.y[0]);
    let at = v3(0.5 * (o.x[0] + o.x[1]), o.y[0], 0.0);
    let (rock, pale) = stone(s);
    let is_front = side.yaw == 0.0;
    let flat = o.head == OpeningHead::Flat;
    let kind = f64::from(u8::from(!flat));
    match o.kind {
        Hole::Window | Hole::French => {
            y.again("casement", [w, h, kind], side, at - DVec3::Z * 0.20, 0.0, || casement(w, h, o.head));
            let french = o.kind == Hole::French;
            // shutters: folded back, ajar, one of two, or shut
            let x = y.r.next();
            let mode = if x < 0.50 { 0 } else if x < 0.70 { 1 } else if x < 0.80 { 2 } else if x < 0.93 { 3 } else { 4 };
            let solid = s.seed % 3 == 0;
            let leaf_h = if flat { h - 0.02 } else { h - w * 0.5 };
            let leaf_w = w * 0.5 - 0.006;
            let trimmed = is_front && matches!(s.trim, Trim::Frame | Trim::Hood);
            // clear of a carved frame when folded back
            let proud = if trimmed { 0.075 } else { 0.018 };
            if mode != 4 || is_front {
                for sx in [-1.0, 1.0] {
                    let shut = mode == 3 || (mode == 2 && sx > 0.0);
                    let (hinge, turn) = if shut {
                        (v3(sx * (w * 0.5 - 0.003), 0.01, -0.10), 0.0)
                    } else {
                        let a = if mode == 1 { y.r.span(0.35, 1.25) } else { y.r.span(0.015, 0.07) };
                        (v3(sx * (w * 0.5 + 0.004), 0.01, proud), a)
                    };
                    // the leaf hangs from x = 0 to +w: outwards on the right, turned round on the left
                    let (yaw, lift) = match (sx > 0.0, shut) {
                        (true, false) => (-turn, 0.0),
                        (true, true) => (PI, 0.038),
                        (false, false) => (PI + turn, 0.038),
                        (false, true) => (0.0, 0.0),
                    };
                    let hinge = hinge + v3(0.0, 0.0, lift);
                    y.again("shutter", [leaf_w, leaf_h, f64::from(u8::from(solid))], side, at + hinge, yaw, || shutter(leaf_w, leaf_h, solid));
                }
            }
            if !french {
                y.again("sill", [w, 0.0, 0.0], side, at - DVec3::Y * 0.075, 0.0, || {
                    let mut m = window_sill(w + 0.22, 0.075, 0.095, 0.19);
                    for v in &mut m.vertices {
                        v.uv = [v.pos[0], v.pos[1] + v.pos[2]];
                    }
                    vec![(rock, pale, m)]
                });
                let boxed = is_front && storey > 0 && mode < 2 && y.r.next() < 0.26;
                if boxed {
                    y.mark(MarkKind::SillBox, side, at, v3(w + 0.05, 1.0, 1.0));
                }
            }
            if is_front {
                surround(y, side, at, w, h, o, storey);
            } else if s.trim != Trim::Bare {
                y.again("lintel", [w, 0.0, 0.0], side, at + DVec3::Y * h, 0.0, || vec![(rock, pale, block(v3(-w * 0.5 - 0.12, 0.0, -0.12), v3(w * 0.5 + 0.12, 0.17, 0.022), 0.008))]);
            }
            if french {
                balcony(y, side, at, w);
            }
        }
        Hole::Door => door(y, side, at, w, h, o.head, is_front),
        Hole::Shop => shop(y, side, at, w, h, o.head),
    }
}

fn surround(y: &mut Yard, side: Side, at: DVec3, w: f64, h: f64, o: &Opening, storey: u32) {
    let s = y.s;
    let (rock, pale) = stone(s);
    let french = o.kind == Hole::French;
    let round = o.head != OpeningHead::Flat;
    let key = [w, h, f64::from(u8::from(round))];
    match s.trim {
        Trim::Bare => {}
        Trim::Band => y.again("band", key, side, at, 0.0, || {
            let p = [v2(0.15, -0.02), v2(0.15, 0.012), v2(0.142, 0.018), v2(0.008, 0.018), v2(0.0, 0.010), v2(0.0, -0.02)];
            vec![(Stuff::Stucco, PALE, architrave(w, h, o.head, &p))]
        }),
        Trim::Frame | Trim::Hood => {
            y.again("frame", key, side, at, 0.0, || vec![(rock, pale, architrave(w, h, o.head, &frame_profile(0.165, 0.058)))]);
            let head_y = at.y + h;
            let clear = !y.front.iter().any(|b| b.kind == Hole::French && b.y[0] > head_y && b.y[0] < head_y + 1.3 && b.x[0] - 0.5 < at.x + w * 0.5 && b.x[1] + 0.5 > at.x - w * 0.5);
            if !clear {
                return;
            }
            let best = s.trim == Trim::Hood && storey >= 1 && (storey == 1 || s.seed % 2 == 0) && h > 1.2;
            if best && !round {
                let gable = storey == 1 && s.seed % 5 < 2;
                let wide = w + 0.52;
                y.again("hood", [wide, f64::from(u8::from(gable)), 0.0], side, at + DVec3::Y * (h + 0.17), 0.0, || vec![(rock, pale, hood(wide, gable))]);
                for x in [-1.0, 1.0] {
                    y.again("scroll", [0.09, 0.26, 0.12], side, at + v3(x * (w * 0.5 + 0.205), h - 0.09, 0.0), 0.0, || vec![(rock, pale, scroll_bracket(0.085, 0.26, 0.125))]);
                }
            } else if round {
                y.again("key", [0.2, 0.3, 0.1], side, at + DVec3::Y * (h - 0.03), 0.0, || vec![(rock, pale, scroll_bracket(0.15, 0.30, 0.115))]);
            } else if !french {
                y.again("cap", [w, 0.0, 0.0], side, at + DVec3::Y * (h + 0.165), 0.0, || {
                    let p = [v2(0.0, 0.0), v2(0.05, 0.0), v2(0.06, 0.015), v2(0.06, 0.035), v2(0.085, 0.055), v2(0.085, 0.075), v2(0.0, 0.095)];
                    vec![(rock, pale, sweep(&p, &[v3(-w * 0.5 - 0.2, 0.0, 0.0), v3(w * 0.5 + 0.2, 0.0, 0.0)], DVec3::Y, false))]
                });
            }
        }
    }
}

fn balcony(y: &mut Yard, side: Side, at: DVec3, w: f64) {
    let s = y.s;
    let deep = 0.72 + 0.22 * ((s.seed >> 5) % 10) as f64 / 10.0;
    let wide = w + 0.95;
    let pattern = s.seed >> 3;
    let (rock, pale) = stone(s);
    let at = at - DVec3::Y * 0.02;
    y.again("balcony", [wide, deep, 0.0], side, at, 0.0, || {
        let h = wide * 0.5;
        let mut edge = vec![v2(-0.06, -0.15), v2(-0.025, -0.15), v2(-0.02, -0.135), v2(-0.02, -0.115)];
        edge.extend((0..=5).map(|i| f64::from(i) / 5.0 * FRAC_PI_2).map(|a| v2(-0.02 + 0.055 * a.sin(), -0.06 - 0.05 * a.cos())));
        edge.extend([v2(0.04, -0.055), v2(0.04, -0.008), v2(0.032, 0.0), v2(-0.06, 0.0)]);
        let path = [v3(-h, 0.0, 0.0), v3(-h, 0.0, deep), v3(h, 0.0, deep), v3(h, 0.0, 0.0)];
        let mut slab = sweep(&edge, &path, DVec3::Y, false);
        join(&mut slab, &soft_box(v3(-h + 0.05, -0.145, -0.1), v3(h - 0.05, -0.002, deep - 0.05), 0.004));
        vec![(rock, pale, slab), (Stuff::WroughtIron, 0.0, railing(wide, deep, pattern))]
    });
    let n = if wide > 2.4 { 3 } else { 2 };
    for i in 0..n {
        let x = -0.5 * wide + 0.24 + (wide - 0.48) * f64::from(i) / f64::from(n - 1);
        y.again("bracket", [0.16, 0.5, deep], side, at + v3(x, -0.65, 0.0), 0.0, || vec![(rock, pale, scroll_bracket(0.155, 0.50, deep * 0.80))]);
    }
    if y.r.next() < 0.8 {
        y.mark(MarkKind::Balcony, side, at, v3(wide, 1.0, deep));
    }
}

/// A portal: jambs in courses, wedge stones or a carved frame with a frieze, steps, and a panelled
/// door with a light over it.
fn door(y: &mut Yard, side: Side, at: DVec3, w: f64, h: f64, head: OpeningHead, is_front: bool) {
    let s = y.s;
    let (rock, pale) = stone(s);
    let round = head != OpeningHead::Flat;
    let leaf = if round { h - w * 0.5 - 0.09 } else if h > 2.3 { h - 0.46 } else { h - 0.10 };
    y.again("door", [w, h, leaf], side, at - DVec3::Z * 0.16, 0.0, || {
        // a ring to knock with
        let mut ring = PieceMesh::default();
        let c = v3(0.0, leaf * 0.62, 0.030);
        join(&mut ring, &tube(&(0..=10).map(|i| TAU * f64::from(i) / 10.0).map(|a| c + v3(a.sin() * 0.055, a.cos() * 0.055 - 0.05, 0.012)).collect::<Vec<_>>(), 0.009, 5));
        join(&mut ring, &soft_box(c - v3(0.028, 0.02, 0.035), c + v3(0.028, 0.035, 0.012), 0.008));
        panel_door(w, h, head, leaf, 0.0)
            .into_iter()
            .filter(|p| p.0 != TrimPart::Brass)
            .chain([(TrimPart::Brass, ring)])
            .map(|(part, mesh)| match part {
                TrimPart::Glass => (Stuff::Glass, 0.0, mesh),
                TrimPart::Brass => (Stuff::Bronze, 0.0, mesh),
                TrimPart::Stone => (Stuff::Limestone, 0.0, mesh),
                TrimPart::Joinery => (Stuff::PaintedWood, FRAME, mesh),
                TrimPart::DoorLeaf => (Stuff::PaintedWood, DOOR, mesh),
            })
            .collect()
    });
    let half = w * 0.5;
    if is_front && s.trim != Trim::Bare && s.style != Style::White {
        if round {
            let spring = h - half;
            // stones long and short in turn
            let n = (spring / 0.34).round().max(3.0) as usize;
            for i in 0..n {
                let (y0, y1) = (spring * i as f64 / n as f64, spring * (i + 1) as f64 / n as f64);
                let long = if i % 2 == 0 { 0.42 } else { 0.29 };
                for sx in [-1.0, 1.0] {
                    let (a, b) = (half + 0.001, half + long);
                    let (x0, x1) = if sx > 0.0 { (a, b) } else { (-b, -a) };
                    y.put(block(v3(x0, y0 + 0.003, -0.10), v3(x1, y1 - 0.003, 0.062), 0.014), rock, side, at);
                }
            }
            let n = 11;
            for i in 0..n {
                let a = [PI * f64::from(i) / f64::from(n), PI * f64::from(i + 1) / f64::from(n)];
                let t = if i == n / 2 { 0.44 } else if i % 2 == 0 { 0.38 } else { 0.30 };
                y.put(wedge(a, half + 0.001, t, if i == n / 2 { 0.10 } else { 0.062 }), rock, side, at + DVec3::Y * spring);
            }
            y.again("key", [0.2, 0.3, 0.1], side, at + v3(0.0, h + 0.04, 0.09), 0.0, || vec![(rock, pale, scroll_bracket(0.15, 0.30, 0.115))]);
        } else {
            y.put(architrave(w, h, head, &frame_profile(0.20, 0.072)), rock, side, at);
            let wide = w + 0.52;
            y.put(soft_box(v3(-w * 0.5 - 0.17, h + 0.2, -0.05), v3(w * 0.5 + 0.17, h + 0.36, 0.045), 0.008), rock, side, at);
            y.again("hood", [wide, 0.0, 0.0], side, at + DVec3::Y * (h + 0.35), 0.0, || vec![(rock, pale, hood(wide, false))]);
        }
    } else {
        let p = [v2(0.15, -0.02), v2(0.15, 0.014), v2(0.142, 0.022), v2(0.008, 0.022), v2(0.0, 0.012), v2(0.0, -0.02)];
        y.m.tint = PALE;
        y.put(architrave(w, h, head, &p), Stuff::Stucco, side, at);
        y.m.tint = 0.0;
    }
    // two worn steps down to the street
    y.put(soft_box(v3(-half - 0.16, -0.17, -THICK), v3(half + 0.16, 0.0, 0.34), 0.018), Stuff::Limestone, side, at);
    if at.y < 0.1 {
        y.put(soft_box(v3(-half - 0.34, -0.36 - s.sunk, -0.05), v3(half + 0.34, -0.172, 0.66), 0.020), Stuff::Limestone, side, at);
    }
    if is_front {
        if y.r.next() < 0.58 {
            y.mark(MarkKind::Doorstep, side, at + DVec3::Z * 0.42, v3(half + 0.2, 1.0, 1.0));
        }
        if y.r.next() < 0.4 {
            y.mark(MarkKind::Lantern, side, at + v3(half + 0.62, 2.45, 0.0), DVec3::ONE);
        }
    }
}

/// Shop window: panelled foot, slim bars, a fascia on two brackets, and an awning now and then.
fn shop(y: &mut Yard, side: Side, at: DVec3, w: f64, h: f64, head: OpeningHead) {
    let stall = 0.52;
    let n = (w / 0.62).round().max(2.0) as usize;
    y.again("shop", [w, h, f64::from(u8::from(head != OpeningHead::Flat))], side, at - DVec3::Z * 0.17, 0.0, || {
        let (mut wood, mut frame, mut glass) = (PieceMesh::default(), PieceMesh::default(), PieceMesh::default());
        let o = opening_outline(0.0, 0.0, w, h, head, 14);
        join(&mut frame, &frame_ring(&o, 0.075, -0.12, 0.0, 0.018));
        let i = inset_outline(&o, 0.07);
        let light: Vec<DVec2> = [v2(i[0].x, stall), v2(i[1].x, stall)].into_iter().chain(i[2..].iter().copied()).collect();
        join(&mut glass, &plate(&light, -0.055, -0.050, 0.0));
        let half = w * 0.5 - 0.07;
        join(&mut wood, &soft_box(v3(-half, 0.05, -0.09), v3(half, stall, -0.045), 0.0));
        join(&mut frame, &soft_box(v3(-half, stall - 0.03, -0.09), v3(half, stall + 0.035, 0.012), 0.010));
        let spring = o[2].y.min(h) - 0.07;
        let cross = spring - 0.42;
        join(&mut frame, &soft_box(v3(-half, cross - 0.022, -0.085), v3(half, cross + 0.022, -0.020), 0.008));
        for k in 0..n {
            let x = |k: usize| -half + 2.0 * half * k as f64 / n as f64;
            join(&mut wood, &soft_box(v3(x(k) + 0.05, 0.12, -0.07), v3(x(k + 1) - 0.05, stall - 0.08, -0.022), 0.016));
            if k > 0 {
                join(&mut frame, &soft_box(v3(x(k) - 0.017, stall, -0.085), v3(x(k) + 0.017, spring + 0.03, -0.024), 0.008));
            }
        }
        vec![(Stuff::PaintedWood, DOOR, wood), (Stuff::PaintedWood, DOOR, frame), (Stuff::Glass, 0.0, glass)]
    });
    let (rock, pale) = stone(y.s);
    y.again("shopframe", [w, h, f64::from(u8::from(head != OpeningHead::Flat))], side, at, 0.0, || vec![(rock, pale, architrave(w, h, head, &frame_profile(0.19, 0.055)))]);
    y.put(soft_box(v3(-w * 0.5 - 0.05, -0.20, -THICK), v3(w * 0.5 + 0.05, 0.0, 0.05), 0.012), Stuff::Limestone, side, at);
    let arcade = y.s.style == Style::Arcade;
    if !arcade && y.r.next() < 0.6 {
        let (out, a) = (y.r.span(0.95, 1.3), h + 0.55);
        let half = w * 0.5 + 0.22;
        // cloth that hangs a little between its arms, with a scalloped edge
        let cols = ((half * 2.0 / 0.11).round() as usize).max(8);
        let mut rows: Vec<Vec<DVec3>> = Vec::new();
        for (t, drop, wave) in [(0.0, 0.0, 0.0), (0.33, 0.0, 0.0), (0.66, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.12, 0.0), (1.0, 0.21, 1.0)] {
            rows.push((0..=cols).map(|i| {
                let u = i as f64 / cols as f64;
                let sag = 0.05 * (PI * t).sin() + 0.015 * (u * TAU * 3.0).cos() * t;
                v3(-half + 2.0 * half * u, a - 0.52 * t - sag - drop - wave * 0.035 * (u * cols as f64 * PI * 0.5).sin().abs(), 0.04 + out * t)
            }).collect());
        }
        let mut cloth = PieceMesh::default();
        for w in rows.windows(2) {
            for i in 0..cols {
                let q = [w[0][i], w[1][i], w[1][i + 1], w[0][i + 1]];
                face(&mut cloth, &q);
                let under = q.map(|p| p - v3(0.0, 0.006, 0.006));
                face(&mut cloth, &[under[3], under[2], under[1], under[0]]);
            }
        }
        // stripes run down: u says which
        for v in &mut cloth.vertices {
            v.uv = [v.pos[0], v.pos[2]];
        }
        y.put(cloth, Stuff::Cloth, side, at);
        for x in [-half + 0.03, half - 0.03] {
            y.put(tube(&[v3(x, a - 0.60, 0.02), v3(x, a - 0.545, out + 0.03)], 0.012, 6), Stuff::WroughtIron, side, at);
        }
    }
}

/// Arches on stone piers along the front, a groined vault over every bay, and a paved walk.
fn vaults(y: &mut Yard, front: Side) {
    let s = y.s;
    let hw = s.wide * 0.5;
    let n = ((s.wide - 0.3) / 3.1).round().max(1.0) as usize;
    let bay = s.wide / n as f64;
    let pier = 0.62;
    let half = (bay - pier) * 0.5;
    let ceil = s.ground_h - 0.02;
    let r = half.min(ceil - 0.42 - 1.75);
    let head = if r < half - 1e-6 { OpeningHead::Segmental { rise: r / (2.0 * half) } } else { OpeningHead::Round };
    let tall = ceil - 0.40;
    let spring = tall - r;
    y.m.storey = 0;
    for b in 0..n {
        let x = -hw + bay * (b as f64 + 0.5);
        let hole = opening_outline(x, -0.02, half * 2.0, tall + 0.02, head, 18);
        y.m.bears = true;
        y.put(wall_panel([x - bay * 0.5, x + bay * 0.5], [-s.sunk, s.floor(1)], THICK, Some(&hole), b == 0 || b + 1 == n), Stuff::Stucco, front, DVec3::ZERO);
        y.m.bears = false;
        let at = v3(x, 0.0, 0.0);
        // carved arch, and a key with a scroll
        let o = opening_outline(0.0, spring, half * 2.0, r, head, 18);
        let path: Vec<DVec3> = o[2..].iter().map(|p| p.extend(0.0)).collect();
        let n_st = 9;
        for st in stone_paths(&path, length(&path) / f64::from(n_st), 0.004) {
            y.put(sweep(&frame_profile(0.24, 0.062), &st, DVec3::Z, false), Stuff::Limestone, front, at);
        }
        y.again("arckey", [0.0; 3], front, at + v3(0.0, tall - 0.06, 0.0), 0.0, || vec![(Stuff::Limestone, 0.0, scroll_bracket(0.22, 0.40, 0.16))]);
    }
    // piers: base, shaft in stone courses, and an impost all round
    for b in 0..=n {
        let x = -hw + bay * b as f64;
        let (a, c) = (if b == 0 { 0.0 } else { -pier * 0.5 }, if b == n { 0.0 } else { pier * 0.5 });
        let round = |g: f64| [v3(a - if b == 0 { 0.0 } else { g }, 0.0, -THICK - g), v3(a - if b == 0 { 0.0 } else { g }, 0.0, g), v3(c + if b == n { 0.0 } else { g }, 0.0, g), v3(c + if b == n { 0.0 } else { g }, 0.0, -THICK - g)];
        let at = v3(x, 0.0, 0.0);
        let base = [v2(0.0, -0.25), v2(0.075, -0.25), v2(0.075, 0.20), v2(0.062, 0.215), v2(0.050, 0.235), v2(0.058, 0.26), v2(0.050, 0.285), v2(0.022, 0.31), v2(0.0, 0.32)];
        y.put(sweep(&base, &round(0.0), DVec3::Y, false), Stuff::Limestone, front, at);
        let imp: Vec<DVec2> = [(0.0, -0.20), (0.02, -0.20), (0.03, -0.185), (0.03, -0.165), (0.02, -0.15), (0.02, -0.10), (0.045, -0.075), (0.07, -0.05), (0.07, -0.012), (0.062, 0.0), (0.0, 0.0)].iter().map(|p| v2(p.0, p.1)).collect();
        y.put(sweep(&imp, &round(0.0), DVec3::Y, false), Stuff::Limestone, front, at + DVec3::Y * spring);
        // stones on the face of the pier
        let k = ((spring - 0.52) / 0.42).round().max(2.0) as usize;
        for i in 0..k {
            let (y0, y1) = (0.32 + (spring - 0.52) * i as f64 / k as f64, 0.32 + (spring - 0.52) * (i + 1) as f64 / k as f64);
            y.put(soft_box(v3(a - if b == 0 { 0.0 } else { 0.012 }, y0 + 0.002, -THICK - 0.012), v3(c + if b == n { 0.0 } else { 0.012 }, y1 - 0.002, 0.020), 0.012), Stuff::Limestone, front, at);
        }
    }
    // groins: two barrels cut through one another
    let (z0, z1) = (-ARCADE, -THICK);
    let vault_h = (r + 0.18).min(ceil - spring - 0.03);
    for b in 0..n {
        let x = -hw + bay * (b as f64 + 0.5);
        let k = 14;
        let rows: Vec<Vec<DVec3>> = (0..=k)
            .map(|i| {
                let v = -1.0 + 2.0 * f64::from(i) / f64::from(k);
                (0..=k)
                    .map(|j| {
                        let u = -1.0 + 2.0 * f64::from(j) / f64::from(k);
                        let rise = |t: f64| (1.0 - (t * 0.985).powi(2)).max(0.0).sqrt();
                        v3(x + u * bay * 0.5, spring + vault_h * rise(u).max(rise(v)), 0.5 * (z0 + z1) + v * 0.5 * (z1 - z0))
                    })
                    .collect()
            })
            .collect();
        let mut m = PieceMesh::default();
        for w in rows.windows(2) {
            for j in 0..k as usize {
                // seen from below
                face(&mut m, &[w[0][j], w[0][j + 1], w[1][j + 1], w[1][j]]);
            }
        }
        y.m.tint = PALE;
        y.put(m, Stuff::Stucco, front, DVec3::ZERO);
        y.m.tint = 0.0;
        y.mark(MarkKind::Lantern, Side { yaw: 0.0, ..front }, v3(x, spring + 0.05, -ARCADE), DVec3::ONE);
    }
    // the ends of the walk open sideways through a smaller arch
    for (free, side) in [(s.open[0], Side { at: v3(-hw, 0.0, 0.0), yaw: -FRAC_PI_2, half: 1.0 }), (s.open[1], Side { at: v3(hw, 0.0, 0.0), yaw: FRAC_PI_2, half: -1.0 })] {
        if !free {
            continue;
        }
        let z = [s.deep * 0.5 - ARCADE, s.deep * 0.5 - THICK];
        let x = if side.half > 0.0 { z } else { [-z[1], -z[0]] };
        let w = z[1] - z[0] - 0.24;
        let mid = 0.5 * (x[0] + x[1]);
        let top = (spring + w * 0.5).min(ceil - 0.25);
        let hole = opening_outline(mid, -0.02, w, top + 0.02, OpeningHead::Round, 16);
        y.put(wall_panel(x, [-s.sunk, s.floor(1)], 0.36, Some(&hole), true), Stuff::Stucco, side, DVec3::ZERO);
        let ring = architrave(w, top, OpeningHead::Round, &frame_profile(0.11, 0.045));
        y.put(ring, Stuff::Limestone, side, v3(mid, 0.0, 0.0));
    }
    // worn flags
    let k = [(s.wide / 0.72).round() as usize, 4];
    for i in 0..k[0] {
        for j in 0..k[1] {
            let shift = if j % 2 == 0 { 0.0 } else { 0.5 };
            let at = |i: f64| (-hw + s.wide * (i + shift) / k[0] as f64).min(hw);
            let z = |j: usize| -ARCADE + (ARCADE + 0.06) * j as f64 / k[1] as f64;
            if at(i as f64 + 1.0) - at(i as f64) > 0.05 {
                let h = y.r.pm(0.004);
                y.put(soft_box(v3(at(i as f64) + 0.003, -0.12, z(j) + 0.003), v3(at(i as f64 + 1.0) - 0.003, h, z(j + 1) - 0.003), 0.008), Stuff::Limestone, front, DVec3::ZERO);
            }
        }
        if i == 0 {
            // the half stones where the rows start
            for j in [1usize, 3] {
                let z = |j: usize| -ARCADE + (ARCADE + 0.06) * j as f64 / k[1] as f64;
                y.put(soft_box(v3(-hw, -0.12, z(j) + 0.003), v3(-hw + 0.5 * s.wide / k[0] as f64 - 0.003, 0.0, z(j + 1) - 0.003), 0.008), Stuff::Limestone, front, DVec3::ZERO);
            }
        }
    }
}

pub(crate) fn length(p: &[DVec3]) -> f64 {
    p.windows(2).map(|w| w[0].distance(w[1])).sum()
}

/// Runs round the free sides from the left back corner over the front to the right back corner.
fn round_free(s: &HouseSpec, h: f64) -> Vec<DVec3> {
    let (hw, hd) = (s.wide * 0.5, s.deep * 0.5);
    let mut p = Vec::new();
    if s.open[0] {
        p.push(v3(-hw, h, -hd));
    }
    p.extend([v3(-hw, h, hd), v3(hw, h, hd)]);
    if s.open[1] {
        p.push(v3(hw, h, -hd));
    }
    p
}

/// Plinth, corner stones, bands between the storeys, and what carries the eaves.
fn dress_walls(y: &mut Yard, front: Side, openings: &[Opening], eave: f64) {
    let s = y.s;
    let hw = s.wide * 0.5;
    let arcade = s.style == Style::Arcade;
    if s.style != Style::White && !arcade {
        // plinth in big stones, left out at doors and shops
        let top = 0.34 + 0.3 * ((s.seed >> 11) % 10) as f64 / 10.0;
        let sides = [(front, true), (Side { at: v3(hw, 0.0, 0.0), yaw: FRAC_PI_2, half: s.deep * 0.5 }, s.open[1]), (Side { at: v3(-hw, 0.0, 0.0), yaw: -FRAC_PI_2, half: s.deep * 0.5 }, s.open[0])];
        for (side, on) in sides {
            if !on {
                continue;
            }
            let gaps: Vec<[f64; 2]> = if side.yaw == 0.0 { openings.iter().filter(|o| o.y[0] < 0.2).map(|o| [o.x[0] - 0.19, o.x[1] + 0.19]).collect() } else { Vec::new() };
            let mut x = -side.half - 0.05;
            while x < side.half + 0.04 {
                let mut end = (x + y.r.span(0.55, 1.05)).min(side.half + 0.05);
                if side.half + 0.05 - end < 0.25 {
                    end = side.half + 0.05;
                }
                if let Some(g) = gaps.iter().find(|g| x < g[1] && end > g[0]) {
                    if g[0] - x < 0.08 {
                        x = g[1];
                        continue;
                    }
                    end = g[0];
                }
                let out = 0.052 + y.r.pm(0.007);
                y.put(block(v3(x + 0.002, -s.sunk, -0.06), v3(end - 0.002, top, out), 0.016), Stuff::Limestone, side, DVec3::ZERO);
                x = end;
            }
        }
    }
    let base = if arcade { s.ground_h + 0.05 } else { 0.66 };
    if s.quoins && !s.annex {
        let n = ((eave - 0.55 - base) / 0.40).floor() as usize;
        for (corner, on) in [(-1.0, true), (1.0, true)] {
            for i in 0..if on { n } else { 0 } {
                let (a, b) = if i % 2 == 0 { (0.56, 0.32) } else { (0.32, 0.56) };
                let y0 = base + 0.40 * i as f64;
                let (x0, x1) = if corner > 0.0 { (hw - a, hw + 0.034) } else { (-hw - 0.034, -hw + a) };
                y.put(block(v3(x0, y0 + 0.003, -b), v3(x1, y0 + 0.397, 0.034), 0.016), Stuff::Limestone, front, DVec3::ZERO);
            }
        }
    }
    if s.floors > 1 && matches!(s.trim, Trim::Frame | Trim::Hood) || arcade {
        let (rock, _) = stone(s);
        let belt: Vec<DVec2> = [(0.0, 0.0), (0.02, 0.0), (0.03, 0.012), (0.03, 0.05), (0.045, 0.065), (0.075, 0.09), (0.085, 0.11), (0.085, 0.145), (0.07, 0.155), (0.0, 0.175)].iter().map(|p| v2(p.0, p.1)).collect();
        for k in 1..s.floors {
            // broken where a balcony stands
            if k > 1 && s.trim != Trim::Hood || openings.iter().any(|o| o.kind == Hole::French && (o.y[0] - s.floor(k)).abs() < 0.1) {
                continue;
            }
            for st in stone_paths(&round_free(s, s.floor(k) - 0.10), 2.3, 0.003) {
                y.put(sweep(&belt, &st, DVec3::Y, false), rock, Side { at: DVec3::ZERO, yaw: 0.0, half: 0.0 }, DVec3::ZERO);
            }
        }
    }
    if s.roof != Roof::Terrace && cornice(s) {
        let p: Vec<DVec2> = cornice_profile(0.30, 0.42);
        for st in stone_paths(&round_free(s, eave - 0.44), 2.3, 0.003) {
            y.m.tint = PALE;
            let stuff = if s.seed % 4 < 2 { Stuff::Stucco } else { Stuff::Limestone };
            y.put(sweep(&p, &st, DVec3::Y, false), stuff, Side { at: DVec3::ZERO, yaw: 0.0, half: 0.0 }, DVec3::ZERO);
            y.m.tint = 0.0;
        }
    }
}

/// Moulded eaves on the finer houses, rafters on the others.
fn cornice(s: &HouseSpec) -> bool {
    s.trim == Trim::Hood || (s.trim == Trim::Frame && s.seed % 2 == 0)
}

/// A slab of roof with its tiles' uv: along the eave, and up the slope.
pub(crate) fn roof_slab(p: &[DVec3], thick: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let along = (p[1] - p[0]).normalize();
    let up = {
        let q = p[2] - p[0];
        (q - along * q.dot(along)).normalize()
    };
    face(&mut m, p);
    for v in &mut m.vertices {
        let q = DVec3::from(v.pos.map(f64::from)) - p[0];
        v.uv = [q.dot(along) as f32, q.dot(up) as f32];
    }
    let low: Vec<DVec3> = p.iter().map(|q| *q - DVec3::Y * thick).collect();
    for i in 0..p.len() {
        let j = (i + 1) % p.len();
        face(&mut m, &[low[i], low[j], p[j], p[i]]);
    }
    face(&mut m, &low.iter().rev().copied().collect::<Vec<_>>());
    m
}

/// Round tiles over a ridge or a hip, each lapping the one below.
pub(crate) fn ridge_tiles(a: DVec3, b: DVec3, r: f64, rng: &mut Rng) -> Vec<PieceMesh> {
    let l = a.distance(b);
    let e = (b - a) / l;
    let side = e.cross(DVec3::Y).normalize_or(DVec3::X);
    let up = side.cross(e);
    let n = (l / 0.36).round().max(1.0) as usize;
    (0..n)
        .map(|i| {
            let (t0, t1) = (l * i as f64 / n as f64 - 0.05, l * (i + 1) as f64 / n as f64);
            let k = 6;
            let arc = |t: f64, r: f64, lift: f64| (0..=k).map(|j| PI * f64::from(j) / f64::from(k)).map(|w| a + e * t + side * (w.cos() * r) + up * (w.sin() * r * 0.8 + lift)).collect::<Vec<_>>();
            let wob = rng.pm(0.006);
            let (lo, hi) = (arc(t0, r * 1.06, 0.018 + wob), arc(t1, r * 0.92, wob));
            let mut m = PieceMesh::default();
            for j in 0..k as usize {
                face(&mut m, &[hi[j], hi[j + 1], lo[j + 1], lo[j]]);
                let d = up * 0.022;
                face(&mut m, &[lo[j], lo[j + 1], lo[j + 1] - d, lo[j] - d]);
            }
            m
        })
        .collect()
}

fn ridge(y: &mut Yard, a: DVec3, b: DVec3, r: f64) {
    for m in ridge_tiles(a, b, r, &mut y.r) {
        y.m.tint = 0.5 + y.r.pm(0.4) as f32;
        y.m.once(m, Stuff::Terracotta);
    }
    y.m.tint = 0.0;
}

fn roof(y: &mut Yard, eave: f64, top: f64) -> Vec<Vec<DVec3>> {
    let s = y.s;
    let (hw, hd) = (s.wide * 0.5, s.deep * 0.5);
    if s.roof == Roof::Terrace {
        terrace(y, eave, top);
        return Vec::new();
    }
    let over = if cornice(s) { 0.42 } else { 0.55 };
    let t = 0.11;
    // the slab rests on the wall head
    let low = eave - over * s.pitch + 0.10;
    let across = s.roof == Roof::GableFront;
    // work with the ridge along x; a gable to the street turns everything by a quarter
    let turn = |p: DVec3| if across { v3(p.z, p.y, -p.x) } else { p };
    let (long, short) = if across { (hd, hw) } else { (hw, hd) };
    let mut out: Vec<Vec<DVec3>> = Vec::new();
    let mut hips: Vec<[DVec3; 2]> = Vec::new();
    let high;
    if s.roof == Roof::Hip {
        let flip = hw < hd;
        let turn = |p: DVec3| if flip { v3(p.z, p.y, -p.x) } else { p };
        let (lx, lz) = if flip { (hd + over, hw + over) } else { (hw + over, hd + over) };
        high = low + lz * s.pitch;
        let p = |x: f64, y: f64, z: f64| turn(v3(x, y, z));
        let r = lx - lz;
        out.push(vec![p(-lx, low, lz), p(lx, low, lz), p(r, high, 0.0), p(-r, high, 0.0)]);
        out.push(vec![p(lx, low, -lz), p(-lx, low, -lz), p(-r, high, 0.0), p(r, high, 0.0)]);
        out.push(vec![p(lx, low, lz), p(lx, low, -lz), p(r, high, 0.0)]);
        out.push(vec![p(-lx, low, -lz), p(-lx, low, lz), p(-r, high, 0.0)]);
        for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            hips.push([p(x * lx, low, z * lz), p(x * r, high, 0.0)]);
        }
        if r > 0.1 {
            hips.push([p(-r, high, 0.0), p(r, high, 0.0)]);
        }
    } else {
        let (lx, lz) = (long + 0.16, short + over);
        high = low + lz * s.pitch;
        let p = |x: f64, y: f64, z: f64| turn(v3(x, y, z));
        out.push(vec![p(-lx, low, lz), p(lx, low, lz), p(lx, high, 0.0), p(-lx, high, 0.0)]);
        out.push(vec![p(lx, low, -lz), p(-lx, low, -lz), p(-lx, high, 0.0), p(lx, high, 0.0)]);
        hips.push([p(-lx, high, 0.0), p(lx, high, 0.0)]);
        for x in [-lx + 0.05, lx - 0.05] {
            for z in [-lz, lz] {
                hips.push([p(x, low, z), p(x, high, 0.0)]);
            }
        }
        // the walls go on up to the ridge, with a round vent
        for sx in [-1.0, 1.0] {
            let yaw = if across { if sx > 0.0 { PI } else { 0.0 } } else { sx * FRAC_PI_2 };
            let side = Side { at: if across { v3(0.0, 0.0, -sx * long) } else { v3(sx * long, 0.0, 0.0) }, yaw, half: short };
            let rise = high - t - 0.02 - eave - 0.10;
            let tri = [v2(-short, eave), v2(short, eave), v2(short, eave + 0.02), v2(0.0, eave + rise), v2(-short, eave + 0.02)];
            y.m.tint = WALL;
            let mut m = PieceMesh::default();
            let (f, b): (Vec<DVec3>, Vec<DVec3>) = (tri.iter().map(|p| p.extend(0.0)).collect(), tri.iter().map(|p| p.extend(-0.3)).collect());
            face(&mut m, &[f[0], f[1], f[3]]);
            face(&mut m, &[f[1], f[2], f[3]]);
            face(&mut m, &[f[0], f[3], f[4]]);
            face(&mut m, &[b[1], b[0], b[3]]);
            for i in 0..5 {
                let j = (i + 1) % 5;
                face(&mut m, &[f[i], b[i], b[j], f[j]]);
            }
            y.put(m, Stuff::Stucco, side, DVec3::ZERO);
            y.again("vent", [0.0; 3], side, v3(0.0, eave + rise * 0.42, 0.0), 0.0, || {
                let ring: Vec<DVec3> = (0..=16).map(|i| TAU * f64::from(i) / 16.0).map(|a| v3(a.cos(), a.sin(), 0.0) * 0.17).collect();
                let mut m = tube(&ring, 0.035, 6);
                for a in [0.0, FRAC_PI_2] {
                    let d = v3(a.cos(), a.sin(), 0.0) * 0.16;
                    join(&mut m, &tube(&[-d, d], 0.012, 4));
                }
                let disc: Vec<DVec2> = (0..14).map(|i| TAU * f64::from(i) / 14.0).map(|a| v2(a.cos(), a.sin()) * 0.165).collect();
                vec![(Stuff::Limestone, 0.0, m), (Stuff::Dark, 0.0, plate(&disc, -0.02, 0.006, 0.0))]
            });
        }
    }
    for p in &out {
        y.m.once(roof_slab(p, t), Stuff::Terracotta);
    }
    for h in hips {
        ridge(y, h[0], h[1], 0.115);
    }
    if !cornice(s) {
        // rafters with rounded ends under the overhang
        let slope = s.pitch.atan();
        let tail = || {
            let mut p = vec![v2(0.62, 0.0), v2(0.62, 0.115), v2(-0.02, 0.115), v2(-0.02, 0.07)];
            p.extend((0..4).map(|i| FRAC_PI_2 * f64::from(i) / 3.0).map(|a| v2(0.06 - 0.08 * a.cos(), 0.07 - 0.07 * a.sin())));
            let mut m = plate(&p.iter().rev().copied().collect::<Vec<_>>(), -0.04, 0.04, 0.005);
            // from a side view into place: x along -z, sloping up
            for v in &mut m.vertices {
                let f = |q: [f32; 3]| {
                    let (a, b, c) = (f64::from(q[0]), f64::from(q[1]), f64::from(q[2]));
                    let (s, k) = slope.sin_cos();
                    v3(c, a * s + b * k, -(a * k - b * s)).as_vec3().to_array()
                };
                (v.pos, v.normal) = (f(v.pos), f(v.normal));
            }
            foreplay_polyamour::handmade_kit::outward(&mut m);
            vec![(Stuff::Timber, 0.3, m)]
        };
        let eaves: Vec<(Side, bool)> = [
            (Side { at: v3(0.0, 0.0, hd), yaw: 0.0, half: hw }, !across),
            (Side { at: v3(0.0, 0.0, -hd), yaw: PI, half: hw }, !across),
            (Side { at: v3(hw, 0.0, 0.0), yaw: FRAC_PI_2, half: hd }, s.roof != Roof::Gable && s.open[1]),
            (Side { at: v3(-hw, 0.0, 0.0), yaw: -FRAC_PI_2, half: hd }, s.roof != Roof::Gable && s.open[0]),
        ]
        .into();
        for (side, on) in eaves {
            if on {
                let n = (side.half * 2.0 / 0.52).round() as usize;
                for i in 0..=n {
                    let x = -side.half + 0.05 + (side.half * 2.0 - 0.1) * i as f64 / n as f64;
                    y.again("rafter", [slope, 0.0, 0.0], side, v3(x, low - t - 0.118, over - 0.05), 0.0, tail);
                }
            }
        }
    }
    // gutter and downpipe
    if y.r.next() < 0.6 && !across {
        let copper = if y.r.next() < 0.5 { Stuff::Verdigris } else { Stuff::Zinc };
        let (z, h) = (hd + over + 0.045, low - 0.03);
        let run: Vec<DVec3> = vec![v3(-hw - 0.1, h, z), v3(hw + 0.1, h, z)];
        y.m.once(tube(&run, 0.062, 8), copper);
        let x = (hw - 0.17) * if y.r.next() < 0.5 { -1.0 } else { 1.0 };
        let w = hd + 0.10;
        let foot = if s.style == Style::Arcade { s.ground_h + 0.1 } else { 0.12 };
        let pipe = [v3(x, h, z), v3(x, h - 0.16, z - 0.02), v3(x, h - 0.50, w + 0.06), v3(x, h - 0.66, w), v3(x, foot + 0.12, w), v3(x, foot, w + 0.09)];
        y.m.once(tube(&pipe, 0.043, 8), copper);
        let mut b = foot + 0.7;
        while b < h - 0.9 {
            y.m.once(tube(&[v3(x, b, w), v3(x, b + 0.035, w)], 0.052, 8), copper);
            b += 1.7;
        }
    }
    if y.r.next() < 0.65 {
        let x = (hw - y.r.span(0.8, 1.6)).max(0.0) * if y.r.next() < 0.5 { -1.0 } else { 1.0 };
        let z = -hd * y.r.span(0.1, 0.45);
        chimney(y, v3(x, eave - 0.3, z), high + y.r.clone().span(0.55, 0.95));
    }
    out
}

/// A shaft with a moulded head and a small tiled house on it, for the smoke.
fn chimney(y: &mut Yard, at: DVec3, top: f64) {
    let (a, b) = (0.30, 0.24);
    let here = Side { at: at.with_y(0.0), yaw: 0.0, half: a };
    y.m.tint = WALL;
    y.put(soft_box(v3(-a, at.y, -b), v3(a, top, b), 0.02), Stuff::Stucco, here, DVec3::ZERO);
    y.m.tint = 0.0;
    let ring = [v3(-a, 0.0, b), v3(a, 0.0, b), v3(a, 0.0, -b), v3(-a, 0.0, -b)];
    let p: Vec<DVec2> = [(0.0, 0.0), (0.03, 0.0), (0.035, 0.03), (0.06, 0.05), (0.075, 0.07), (0.075, 0.11), (0.0, 0.12)].iter().map(|p| v2(p.0, p.1)).collect();
    y.put(sweep(&p, &ring, DVec3::Y, true), Stuff::Limestone, here, DVec3::Y * (top - 0.11));
    for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 1.0), (0.0, -1.0)] {
        let c = v3(x * (a - 0.06), top, z * (b - 0.05));
        y.put(soft_box(c - v3(0.05, 0.0, 0.045), c + v3(0.05, 0.25, 0.045), 0.006), Stuff::Brick, here, DVec3::ZERO);
    }
    let (hx, hz, lo) = (a + 0.09, b + 0.11, top + 0.25);
    let hi = lo + hz * 0.75;
    for z in [-1.0, 1.0] {
        let p = [v3(-hx * z, lo, hz * z), v3(hx * z, lo, hz * z), v3(hx * z, hi, 0.0), v3(-hx * z, hi, 0.0)];
        y.put(roof_slab(&p, 0.035), Stuff::Terracotta, here, DVec3::ZERO);
    }
    ridge(y, here.p(-hx, hi, 0.0), here.p(hx, hi, 0.0), 0.075);
    for x in [-1.0, 1.0] {
        let t = [v2(-hz + 0.08, lo - 0.02), v2(hz - 0.08, lo - 0.02), v2(0.0, hi - 0.05)];
        let side = Side { at: here.p(x * (a + 0.02), 0.0, 0.0), yaw: x * FRAC_PI_2, half: hz };
        y.m.tint = WALL;
        y.put(plate(&t, -0.06, 0.0, 0.004), Stuff::Stucco, side, DVec3::ZERO);
        y.m.tint = 0.0;
    }
}

/// A roof to sit on: coping or balusters, a stair house, and a pergola.
fn terrace(y: &mut Yard, floor: f64, top: f64) {
    let s = y.s;
    let (hw, hd) = (s.wide * 0.5, s.deep * 0.5);
    let white = s.style == Style::White;
    let (rock, pale) = stone(s);
    // tiles of the floor
    let n = [(s.wide / 1.5).ceil() as usize, (s.deep / 1.5).ceil() as usize];
    for i in 0..n[0] {
        for j in 0..n[1] {
            let c = |k: usize, n: usize, h: f64| -h + 0.3 + (2.0 * h - 0.6) * k as f64 / n as f64;
            y.m.bears = true;
            y.m.once(soft_box(v3(c(i, n[0], hw), floor - 0.18, c(j, n[1], hd)), v3(c(i + 1, n[0], hw), floor, c(j + 1, n[1], hd)), 0.004), Stuff::Paving);
        }
    }
    y.m.bears = false;
    // the coping: round on the white houses
    let cope: Vec<DVec2> = if white {
        (0..=8).map(|i| PI * f64::from(i) / 8.0).map(|a| v2(-THICK * 0.5 + (THICK * 0.5 + 0.012) * a.cos(), 0.17 * a.sin())).collect()
    } else {
        [(-THICK - 0.05, 0.0), (0.02, 0.0), (0.03, 0.012), (0.055, 0.022), (0.055, 0.075), (0.045, 0.09), (-0.2, 0.105), (-THICK - 0.05, 0.09)].iter().map(|p| v2(p.0, p.1)).collect()
    };
    let ring = [v3(-hw, top, hd), v3(hw, top, hd), v3(hw, top, -hd), v3(-hw, top, -hd)];
    y.m.tint = pale;
    y.m.once(sweep(&cope, &ring, DVec3::Y, true), rock);
    y.m.tint = 0.0;
    let mut house_side = 0.0;
    if y.r.next() < 0.7 && s.wide > 4.2 && s.deep > 4.6 {
        // the stair house
        let sx = if y.r.next() < 0.5 { -1.0 } else { 1.0 };
        house_side = sx;
        let c = v3(sx * (hw - THICK - 1.0), floor, -hd + THICK + 1.15);
        let h = 2.35;
        let here = Side { at: c + DVec3::Z * 1.15, yaw: 0.0, half: 1.0 };
        let hole = opening_outline(0.0, 0.02, 0.82, 1.96, OpeningHead::Flat, 4);
        y.m.tint = WALL;
        y.put(wall_panel([-1.0, 1.0], [0.0, h], 0.25, Some(&hole), false), Stuff::Stucco, here, DVec3::ZERO);
        for (yaw, half, at) in [(FRAC_PI_2, 1.15, v3(1.0, 0.0, 0.0)), (-FRAC_PI_2, 1.15, v3(-1.0, 0.0, 0.0)), (PI, 1.0, v3(0.0, 0.0, -1.15))] {
            y.put(wall_panel([-half, half], [0.0, h], 0.25, None, false), Stuff::Stucco, Side { at: c + at, yaw, half }, DVec3::ZERO);
        }
        y.m.tint = 0.0;
        y.again("door", [0.82, 1.96, 1.86], here, v3(0.0, 0.02, -0.10), 0.0, || panel_door(0.82, 1.96, OpeningHead::Flat, 1.86, 0.0).into_iter().filter(|p| matches!(p.0, TrimPart::Joinery | TrimPart::DoorLeaf)).map(|(p, m)| (Stuff::PaintedWood, if p == TrimPart::DoorLeaf { DOOR } else { FRAME }, m)).collect());
        if white {
            let dome = lathe(&(0..=10).map(|i| FRAC_PI_2 * f64::from(i) / 10.0).map(|a| v2(0.98 * a.cos(), 0.62 * a.sin())).collect::<Vec<_>>(), DVec3::ZERO, 28);
            y.m.tint = WALL;
            y.put(soft_box(v3(-1.07, h, -1.22), v3(1.07, h + 0.14, 1.22), 0.05), Stuff::Stucco, Side { at: c, yaw: 0.0, half: 1.0 }, DVec3::ZERO);
            y.put(dome, Stuff::Stucco, Side { at: c, yaw: 0.0, half: 1.0 }, DVec3::Y * (h + 0.13));
            y.m.tint = 0.0;
        } else {
            let p = [v3(-1.2, h + 0.02, 1.4), v3(1.2, h + 0.02, 1.4), v3(1.2, h + 0.72, -1.35), v3(-1.2, h + 0.72, -1.35)];
            y.put(roof_slab(&p, 0.09), Stuff::Terracotta, Side { at: c, yaw: 0.0, half: 1.0 }, DVec3::ZERO);
        }
    }
    if y.r.next() < 0.55 && s.wide > 4.4 && s.deep > 5.2 {
        // pergola of round poles
        let (x0, x1) = (-hw + THICK + 0.25, hw - THICK - 0.25);
        let (z0, z1) = (if house_side == 0.0 { -hd * 0.3 } else { 0.35 }, hd - THICK - 0.25);
        let h = floor + 2.3;
        let mut pole = |a: DVec3, b: DVec3, r: f64| {
            let seed = y.r.seed();
            y.m.once(foreplay_polyamour::handmade_kit::pole(a, b, r, seed), Stuff::Timber);
        };
        for (x, z) in [(x0, z0), (x1, z0), (x0, z1), (x1, z1)] {
            pole(v3(x, floor, z), v3(x, h, z), 0.055);
        }
        for z in [z0, z1] {
            pole(v3(x0 - 0.25, h + 0.05, z), v3(x1 + 0.25, h + 0.05, z), 0.050);
        }
        let n = ((x1 - x0) / 0.5).round() as usize;
        for i in 0..=n {
            let x = x0 + (x1 - x0) * i as f64 / n as f64;
            pole(v3(x, h + 0.13, z0 - 0.3), v3(x, h + 0.13, z1 + 0.3), 0.032);
        }
        let up = Side { at: DVec3::ZERO, yaw: 0.0, half: hw };
        let cover = y.r.span(0.6, 1.0);
        y.mark(MarkKind::Pergola, up, v3(0.5 * (x0 + x1), h + 0.17, 0.5 * (z0 + z1)), v3((x1 - x0) * cover, 1.0, z1 - z0));
        y.mark(MarkKind::Climber, Side { yaw: -FRAC_PI_2, ..up }.turned(v3(x0 + 0.1, floor, z1 - 0.1)), DVec3::ZERO, DVec3::splat(2.7));
    }
    for k in 0..1 + y.r.below(2) {
        let x = if k == 0 { -hw + THICK + 0.9 } else { hw - THICK - 1.1 };
        let z = y.r.span(-hd * 0.2, hd - THICK - 0.8);
        y.mark(MarkKind::Terrace, Side { at: DVec3::ZERO, yaw: 0.0, half: hw }, v3(x, floor, z), DVec3::ONE);
    }
}

impl Side {
    fn turned(self, at: DVec3) -> Self {
        Self { at, ..self }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn houses_of_every_style_stand_and_keep_to_their_plot() {
        for (k, style) in [Style::Hill, Style::Harbour, Style::Arcade, Style::White].into_iter().enumerate() {
            for seed in 0..12u64 {
                let s = HouseSpec::new(style, 5.0 + (seed % 5) as f64 * 1.3, 7.5, 1 + (seed % 4) as u32, seed * 77 + k as u64);
                let s = HouseSpec { stair: (seed % 3 == 0 && s.floors > 1).then_some(Stair { left: seed % 2 == 0, ground: -0.2 }), ..s };
                let h = house(&s);
                let (lo, hi) = h.model.bounds().unwrap();
                assert!(lo.y > -s.sunk - 0.8 && hi.y > h.eave && hi.y < h.eave + 6.5, "{style:?} {lo} {hi}");
                assert!(hi.x < s.wide * 0.5 + 1.0 && hi.z < s.deep * 0.5 + 1.8);
                assert!(h.openings.iter().any(|o| o.kind == Hole::Door));
                let mut o = h.openings.clone();
                o.sort_by(|a, b| a.x[0].total_cmp(&b.x[0]));
                for a in &o {
                    for b in &o {
                        let apart = a.x[1] < b.x[0] || b.x[1] < a.x[0] || a.y[1] < b.y[0] || b.y[1] < a.y[0];
                        assert!(a == b || apart, "{a:?} {b:?}");
                    }
                }
                let finite = h.model.shapes.iter().all(|s| s.lods[0].mesh.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite())));
                assert!(finite);
                assert_eq!(h, house(&s));
            }
        }
    }

    #[test]
    fn a_panel_with_a_hole_faces_out() {
        let hole = opening_outline(0.0, 0.5, 0.9, 1.4, OpeningHead::Round, 12);
        for m in [wall_panel([-1.0, 1.0], [0.0, 3.0], 0.45, Some(&hole), true), wall_panel([-1.0, 1.0], [0.0, 3.0], 0.45, None, true)] {
            let v = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
            let volume: f64 = m.indices.chunks_exact(3).map(|t| v(t[0]).dot(v(t[1]).cross(v(t[2]))) / 6.0).sum();
            assert!(volume > 1.5 && volume < 2.8, "{volume}");
        }
    }
}
