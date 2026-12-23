// SPDX-License-Identifier: MPL-2.0
//! Pyramids laid stone by stone round their passages (`foreplay-polyamour::giza_pyramid`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Metres, Y up, north = -Z, east = +X, the middle of the base at the origin and the pavement at
//! height 0. Everything inside a Giza pyramid runs north to south, so a stone here is a convex
//! outline in the plane `(z, y)` with a width along X, and a passage is one too. That makes cutting
//! simple: a stone minus a passage is a few smaller stones, each still closed.
//!
//! [`Masonry`] keeps the open spaces and the stones that line them, [`raise`] lays the courses
//! round them: casing, the row of blocks behind it, and the mass, whose blocks are of real size
//! round the passages and larger deep inside.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_openings::inset_outline;
use crate::building_pieces::{PieceLod, PieceMesh, PieceVertex};
use crate::building_trim::soft_box;
use crate::roman_arch::prism;
use crate::us_stone::loft_stone;
use crate::worn_stone::{heap, worn_lods};
use bevy_math::{DMat3, DVec2, DVec3};
use std::collections::HashMap;

/// What a piece is, in [`crate::building_model::ModelPiece::tint`].
pub mod kind {
    /// Rough blocks of the mass.
    pub const CORE: f32 = 0.0;
    /// Smooth white outer stones.
    pub const CASING: f32 = 1.0;
    /// Dressed stones round passages and rooms.
    pub const LINING: f32 = 2.0;
    /// Living rock.
    pub const ROCK: f32 = 3.0;
    /// Things that stand or lie in the rooms: portcullises, plugs, coffers.
    pub const FITTING: f32 = 4.0;
    /// Chips and mortar rubble packed between the blocks, and lying on them.
    pub const RUBBLE: f32 = 5.0;
    /// Sand that the wind left between the stones.
    pub const SAND: f32 = 6.0;
}

/// How much is known about a space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sure {
    /// People have been in it, or a camera has.
    Seen,
    /// Several independent scans agree that it is there; nobody has seen it, and its shape is
    /// partly a guess.
    Scanned,
    /// One study or a disputed claim.
    Suggested,
}

/// An open space inside a pyramid.
#[derive(Clone, Debug, PartialEq)]
pub struct Space {
    pub name: &'static str,
    pub sure: Sure,
    /// Convex outline as `(z, y)`, anticlockwise.
    pub outline: Vec<DVec2>,
    /// West and east side.
    pub x: [f64; 2],
}

impl Space {
    #[must_use]
    pub fn middle(&self) -> DVec3 {
        let (lo, hi) = span(&self.outline);
        DVec3::new(
            (self.x[0] + self.x[1]) * 0.5,
            (lo.y + hi.y) * 0.5,
            (lo.x + hi.x) * 0.5,
        )
    }
}

/// How finely the outside is cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Detail {
    /// Outer stones of their real size, casing and blocks behind it: 150,000 pieces and more.
    Full,
    /// Longer outer stones, so that the whole stays within what the wrecker takes at once.
    Near,
    /// The outside only, courses merged.
    Far,
}

/// When.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Age {
    /// Finished, with its casing.
    New,
    /// What people have left of it; weather is not in here.
    Today,
}

#[derive(Clone, Debug)]
struct Void {
    p: Vec<DVec2>,
    x: [f64; 2],
    lo: DVec2,
    hi: DVec2,
}

impl Void {
    fn new(p: Vec<DVec2>, x: [f64; 2]) -> Self {
        let (lo, hi) = span(&p);
        Self { p, x, lo, hi }
    }
    fn near(&self, lo: DVec3, hi: DVec3) -> bool {
        self.x[0] < hi.x
            && self.x[1] > lo.x
            && self.lo.y < hi.y
            && self.hi.y > lo.y
            && self.lo.x < hi.z
            && self.hi.x > lo.z
    }
}

/// One stone on its way into the model.
#[derive(Clone, Debug)]
pub struct Block {
    pub p: Vec<DVec2>,
    pub x: [f64; 2],
    /// Slope of its bed from south to north, radians; its box is turned by this.
    pub tilt: f64,
    pub stuff: Stuff,
    pub kind: f32,
    pub bears: bool,
    /// Worn edge.
    pub wear: f64,
}

pub(crate) fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}

fn span(p: &[DVec2]) -> (DVec2, DVec2) {
    p.iter()
        .fold((DVec2::MAX, DVec2::MIN), |(a, b), q| (a.min(*q), b.max(*q)))
}

/// Rectangle in `(z, y)`.
pub(crate) fn rect(z: [f64; 2], y: [f64; 2]) -> Vec<DVec2> {
    vec![
        v2(z[0], y[0]),
        v2(z[1], y[0]),
        v2(z[1], y[1]),
        v2(z[0], y[1]),
    ]
}

fn area(p: &[DVec2]) -> f64 {
    (0..p.len())
        .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
        .sum::<f64>()
        * 0.5
}

/// The part of a convex outline on the left of the line from `a` to `b`.
fn clip(p: &[DVec2], a: DVec2, b: DVec2) -> Vec<DVec2> {
    let d = (b - a).normalize_or_zero();
    let side = |q: DVec2| d.perp_dot(q - a);
    let mut out: Vec<DVec2> = Vec::with_capacity(p.len() + 1);
    for i in 0..p.len() {
        let (q, r) = (p[i], p[(i + 1) % p.len()]);
        let (s, t) = (side(q), side(r));
        if s >= -1e-9 {
            out.push(q);
        }
        if (s > 1e-9 && t < -1e-9) || (s < -1e-9 && t > 1e-9) {
            out.push(q.lerp(r, s / (s - t)));
        }
    }
    out.dedup_by(|a, b| a.distance_squared(*b) < 1e-10);
    if out.len() > 1 && out[0].distance_squared(out[out.len() - 1]) < 1e-10 {
        out.pop();
    }
    out
}

/// Narrowest width of a convex outline.
fn thin(p: &[DVec2]) -> f64 {
    (0..p.len())
        .map(|i| {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            let d = (b - a).normalize_or_zero();
            p.iter().map(|q| d.perp_dot(*q - a)).fold(0.0, f64::max)
        })
        .fold(f64::MAX, f64::min)
}

/// Chips below these are not worth a piece.
const CHIP: f64 = 0.06;

impl Block {
    /// A plain block with a level bed.
    #[must_use]
    pub fn level(lo: DVec3, hi: DVec3, stuff: Stuff, kind: f32) -> Self {
        Self {
            p: rect([lo.z, hi.z], [lo.y, hi.y]),
            x: [lo.x, hi.x],
            tilt: 0.0,
            stuff,
            kind,
            bears: true,
            wear: 0.012,
        }
    }

    fn sound(&self) -> bool {
        self.p.len() >= 3 && self.x[1] - self.x[0] > CHIP && thin(&self.p) > CHIP
    }

    fn corners(&self) -> (DVec3, DVec3) {
        let (lo, hi) = span(&self.p);
        (
            DVec3::new(self.x[0], lo.y, lo.x),
            DVec3::new(self.x[1], hi.y, hi.x),
        )
    }

    /// What is left of it round a space.
    fn minus(self, v: &Void, out: &mut Vec<Self>) {
        let (lo, hi) = self.corners();
        if !v.near(lo + 1e-6, hi - 1e-6) {
            out.push(self);
            return;
        }
        let n = v.p.len();
        let mut inside = self.p.clone();
        for i in 0..n {
            inside = clip(&inside, v.p[i], v.p[(i + 1) % n]);
        }
        if inside.len() < 3 || area(&inside) < 1e-4 {
            out.push(self);
            return;
        }
        // the piece above comes first, so that it spans the space in one
        let mut order: Vec<usize> = (0..n).collect();
        let up = |i: usize| (v.p[(i + 1) % n] - v.p[i]).normalize_or_zero().x;
        order.sort_by(|&a, &b| up(a).total_cmp(&up(b)));
        let mut rest = self.p.clone();
        for i in order {
            let (a, b) = (v.p[i], v.p[(i + 1) % n]);
            let part = Self {
                p: clip(&rest, b, a),
                ..self.clone()
            };
            if part.sound() {
                out.push(part);
            }
            rest = clip(&rest, a, b);
        }
        for x in [
            [self.x[0], v.x[0].min(self.x[1])],
            [v.x[1].max(self.x[0]), self.x[1]],
        ] {
            let part = Self {
                p: rest.clone(),
                x,
                ..self.clone()
            };
            if part.sound() {
                out.push(part);
            }
        }
    }
}

fn cut<'a>(b: Block, voids: impl Iterator<Item = &'a Void>) -> Vec<Block> {
    let mut now = vec![b];
    for v in voids {
        let mut next = Vec::with_capacity(now.len());
        for b in now {
            b.minus(v, &mut next);
        }
        now = next;
    }
    now
}

/// From the frame of a [`prism`], which stands along its own Z, to the plane `(z, y)`.
fn frame(tilt: f64) -> DMat3 {
    DMat3::from_cols(DVec3::Z, DVec3::Y, -DVec3::X) * DMat3::from_rotation_z(tilt)
}

fn dice(a: u64, b: u64) -> f64 {
    let mut h = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xD1B5_4A32_D192_ED03);
    h = (h ^ (h >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Lengths that fill `total`, each about `want`, no two neighbours alike.
fn lengths(total: f64, want: f64, seed: u64) -> Vec<f64> {
    let n = (total / want).round().max(1.0) as usize;
    let w: Vec<f64> = (0..n).map(|i| 0.72 + 0.56 * dice(seed, i as u64)).collect();
    let k = total / w.iter().sum::<f64>();
    w.iter().map(|x| x * k).collect()
}

/// Like [`lengths`], but as uneven as the blocks of the core: short ones beside long ones.
fn uneven(total: f64, want: f64, seed: u64) -> Vec<f64> {
    let n = (total / want).round().max(1.0) as usize;
    let w: Vec<f64> = (0..n)
        .map(|i| 0.45 + 1.25 * dice(seed ^ 0x51, i as u64).powf(1.3))
        .collect();
    let k = total / w.iter().sum::<f64>();
    w.iter().map(|x| x * k).collect()
}

/// A quarried block: rounded edges, faces a little out of true. `rough` is how far they wander.
#[must_use]
pub fn quarried(size: DVec3, edge: f64, rough: f64, seed: u64) -> PieceMesh {
    let h = size * 0.5;
    let b = edge.min(h.min_element() * 0.4);
    let mut m = PieceMesh::default();
    let ticks = |h: f64| [-h, -h + b, -h * 0.35, h * 0.35, h - b, h];
    // the same place on two faces moves the same way, so the block stays closed
    let shift = |p: DVec3| {
        let k = |x: f64| (x * 512.0).round() as i64 as u64;
        let key = k(p.x).wrapping_mul(73_856_093)
            ^ k(p.y).wrapping_mul(19_349_663)
            ^ k(p.z).wrapping_mul(83_492_791);
        DVec3::new(dice(seed, key), dice(seed ^ 1, key), dice(seed ^ 2, key)) * 2.0 - 1.0
    };
    let mut at: HashMap<[i64; 3], DVec3> = HashMap::new();
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for s in [-1.0, 1.0] {
            let base = m.vertices.len() as u32;
            let (tu, tv) = (ticks(h[u]), ticks(h[v]));
            for &pv in &tv {
                for &pu in &tu {
                    let mut p = DVec3::ZERO;
                    p[axis] = s * h[axis];
                    p[u] = pu;
                    p[v] = pv;
                    let q = p.clamp(-h + b, h - b);
                    let r = (p - q).normalize_or_zero();
                    let round = if (p - q).length() > b * 1.01 {
                        q + r * b * 1.15
                    } else {
                        p
                    };
                    let w = round + shift(p) * rough;
                    m.vertices.push(PieceVertex {
                        pos: w.as_vec3().to_array(),
                        normal: [0.0; 3],
                        uv: v2(pu, pv).as_vec2().to_array(),
                        edge: if (p - q).length() > b * 1.01 {
                            1.0
                        } else {
                            0.0
                        },
                    });
                }
            }
            for j in 0..5u32 {
                for i in 0..5u32 {
                    let k = |i: u32, j: u32| base + j * 6 + i;
                    let q = [k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)];
                    let q = if s > 0.0 { q } else { [q[0], q[3], q[2], q[1]] };
                    m.indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
                }
            }
        }
    }
    let key = |p: [f32; 3]| p.map(|x| (f64::from(x) * 1.0e4).round() as i64);
    for t in m.indices.chunks_exact(3) {
        let p = [0, 1, 2].map(|i| DVec3::from(m.vertices[t[i] as usize].pos.map(f64::from)));
        let n = (p[1] - p[0]).cross(p[2] - p[0]);
        for &i in t {
            *at.entry(key(m.vertices[i as usize].pos)).or_default() += n;
        }
    }
    for v in &mut m.vertices {
        v.normal = at[&key(v.pos)].normalize_or(DVec3::Y).as_vec3().to_array();
    }
    m
}

/// A straight passage to be lined: from `a` to `b` along the floor, as `(z, y)`.
#[derive(Clone, Debug)]
pub struct Lane {
    pub name: &'static str,
    pub sure: Sure,
    pub a: DVec2,
    pub b: DVec2,
    /// Middle, along X.
    pub x: f64,
    pub width: f64,
    /// Square to the floor.
    pub height: f64,
    /// Thickness of floor, walls and roof; 0 leaves the bare blocks.
    pub thick: [f64; 3],
    pub stone: f64,
    pub stuff: Stuff,
    pub kind: f32,
}

/// A room with upright walls to be lined.
#[derive(Clone, Debug)]
pub struct Room {
    pub name: &'static str,
    pub sure: Sure,
    pub x: [f64; 2],
    pub y: [f64; 2],
    pub z: [f64; 2],
    pub courses: usize,
    pub thick: [f64; 2],
    pub stone: f64,
    pub stuff: Stuff,
    pub kind: f32,
}

/// Spaces, and the stones laid round them.
#[derive(Default)]
#[allow(missing_debug_implementations)]
pub struct Masonry {
    pub model: BuildingModel,
    pub spaces: Vec<Space>,
    clear: Vec<Void>,
    /// Where stones of the lining already are.
    taken: Vec<Void>,
    lanes: Vec<Lane>,
    rooms: Vec<Room>,
    known: HashMap<(Vec<[i64; 2]>, i64, Stuff, i64), u32>,
    rough: HashMap<([i64; 3], u64), (u32, DVec3)>,
    /// Heights at which a new storey begins.
    pub floors: Vec<f64>,
    special: Vec<Special>,
    /// How worn the stones laid now are (see [`crate::worn_stone`]); none are plain blocks that
    /// nobody sees.
    wear: Option<f64>,
    /// Size of the smallest detail on worn stones.
    grain: f64,
    old: HashMap<([i64; 3], u64), u32>,
}

/// Lays stones that are no plain lane or room.
type Special = Box<dyn FnOnce(&mut Masonry)>;

impl Masonry {
    /// Keeps a space free. All spaces come before the first stone.
    pub fn open(&mut self, name: &'static str, sure: Sure, outline: Vec<DVec2>, x: [f64; 2]) {
        self.clear.push(Void::new(outline.clone(), x));
        self.spaces.push(Space {
            name,
            sure,
            outline,
            x,
        });
    }

    /// Keeps a niche or a slot free without listing it as a space.
    pub fn carve(&mut self, outline: Vec<DVec2>, x: [f64; 2]) {
        self.clear.push(Void::new(outline, x));
    }

    pub fn lane(&mut self, l: Lane) {
        let up = (l.b - l.a).normalize_or_zero().perp() * l.height;
        // seen from the east a lane that runs north has its outline the other way round
        let mut p = vec![l.a, l.b, l.b + up, l.a + up];
        if area(&p) < 0.0 {
            p.reverse();
        }
        self.open(
            l.name,
            l.sure,
            p,
            [l.x - l.width * 0.5, l.x + l.width * 0.5],
        );
        self.lanes.push(l);
    }

    pub fn room(&mut self, r: Room) {
        self.open(r.name, r.sure, rect(r.z, r.y), r.x);
        self.rooms.push(r);
    }

    /// Lays one stone where there is room for it and keeps its place.
    pub fn set(&mut self, b: Block) {
        let own = Void::new(b.p.clone(), b.x);
        self.lay(b);
        self.taken.push(own);
    }

    /// Lays a stone, cut round all spaces and stones that are there.
    fn lay(&mut self, b: Block) {
        let parts = cut(b, self.clear.iter().chain(&self.taken));
        for b in parts {
            self.put(&b, false);
        }
    }

    /// Has `f` lay its stones before the lanes and rooms are lined, once all spaces are known.
    pub fn line_first(&mut self, f: impl FnOnce(&mut Self) + 'static) {
        self.special.push(Box::new(f));
    }

    /// Keeps a place for stones that are put there without cutting.
    pub fn keep(&mut self, outline: Vec<DVec2>, x: [f64; 2]) {
        self.taken.push(Void::new(outline, x));
    }

    /// One slab of a pair that lean on each other over a passage running north, their feet
    /// `reach` to either side of `foot`, `steep` in degrees. `side` is -1 west, 1 east.
    #[allow(clippy::too_many_arguments)]
    pub fn leaning(
        &mut self,
        foot: DVec3,
        side: f64,
        reach: f64,
        steep: f64,
        thick: f64,
        long: f64,
        stuff: Stuff,
    ) {
        let steep = steep.to_radians();
        let (a, ridge) = (v2(reach, 0.0), v2(0.0, reach * steep.tan()));
        let d = (ridge - a).normalize_or_zero();
        let n = -d.perp();
        let p = [
            a,
            a + n * thick,
            ridge + v2(0.0, thick / steep.cos()),
            ridge,
        ];
        let p: Vec<DVec2> = if side > 0.0 {
            p.to_vec()
        } else {
            p.iter().rev().map(|q| v2(-q.x, q.y)).collect()
        };
        let mesh = prism(&p, -long * 0.5, long * 0.5, 0.015);
        self.model.tint = kind::LINING;
        self.model.bears = true;
        self.model.storey = self.storey_at(foot.y);
        let s = self.model.shape(mesh, stuff);
        self.model.place(s, foot, DMat3::IDENTITY, DVec3::ONE);
    }

    /// Lines every lane and room.
    pub fn line(&mut self) {
        for f in std::mem::take(&mut self.special) {
            f(self);
        }
        for r in std::mem::take(&mut self.rooms) {
            self.line_room(&r);
        }
        for (i, l) in std::mem::take(&mut self.lanes).into_iter().enumerate() {
            self.line_lane(&l, i as u64);
        }
    }

    fn line_room(&mut self, r: &Room) {
        let [tf, tw] = r.thick;
        let stone = |x: [f64; 2], y: [f64; 2], z: [f64; 2]| {
            Block::level(
                DVec3::new(x[0], y[0], z[0]),
                DVec3::new(x[1], y[1], z[1]),
                r.stuff,
                r.kind,
            )
        };
        let runs = |from: f64, to: f64, seed: u64| {
            let mut at = from;
            lengths(to - from, r.stone, seed)
                .into_iter()
                .map(|l| {
                    at += l;
                    [at - l, at]
                })
                .collect::<Vec<_>>()
        };
        if tf > 0.0 {
            for x in runs(r.x[0], r.x[1], 5) {
                for z in runs(r.z[0], r.z[1], (x[0] * 100.0) as i64 as u64) {
                    self.lay(stone(x, [r.y[0] - tf, r.y[0]], z));
                }
            }
        }
        if tw > 0.0 {
            let h = (r.y[1] - r.y[0]) / r.courses as f64;
            for c in 0..r.courses {
                let y = [r.y[0] + h * c as f64, r.y[0] + h * (c + 1) as f64];
                let k = c as u64 * 7;
                for (x0, x1) in runs(r.x[0] - tw, r.x[1] + tw, k + 11)
                    .into_iter()
                    .map(|x| (x[0], x[1]))
                {
                    self.lay(stone([x0, x1], y, [r.z[0] - tw, r.z[0]]));
                }
                for (x0, x1) in runs(r.x[0] - tw, r.x[1] + tw, k + 12)
                    .into_iter()
                    .map(|x| (x[0], x[1]))
                {
                    self.lay(stone([x0, x1], y, [r.z[1], r.z[1] + tw]));
                }
                for (i, x) in [[r.x[0] - tw, r.x[0]], [r.x[1], r.x[1] + tw]]
                    .into_iter()
                    .enumerate()
                {
                    for z in runs(r.z[0], r.z[1], k + 13 + i as u64) {
                        self.lay(stone(x, y, z));
                    }
                }
            }
        }
        self.taken.push(Void::new(
            rect([r.z[0] - tw, r.z[1] + tw], [r.y[0] - tf, r.y[1]]),
            [r.x[0] - tw, r.x[1] + tw],
        ));
    }

    fn line_lane(&mut self, l: &Lane, seed: u64) {
        let [tf, tw, tr] = l.thick;
        let d = l.b - l.a;
        let len = d.length();
        // along from north to south, so that up is up
        let (from, dir) = if d.x >= 0.0 {
            (l.a, d / len)
        } else {
            (l.b, -d / len)
        };
        let up = dir.perp();
        let tilt = dir.to_angle();
        let (x0, x1) = (l.x - l.width * 0.5, l.x + l.width * 0.5);
        let mut course = |from_h: f64, to_h: f64, x: [f64; 2], k: u64| {
            if to_h - from_h < CHIP || x[1] - x[0] < CHIP {
                return;
            }
            let mut s = 0.0;
            for w in lengths(len, l.stone, seed * 97 + k) {
                let q = |s: f64, h: f64| from + dir * s + up * h;
                let p = vec![q(s, from_h), q(s + w, from_h), q(s + w, to_h), q(s, to_h)];
                self.lay(Block {
                    p,
                    x,
                    tilt,
                    stuff: l.stuff,
                    kind: l.kind,
                    bears: true,
                    wear: 0.006,
                });
                s += w;
            }
        };
        course(-tf, 0.0, [x0 - tw, x1 + tw], 1);
        course(0.0, l.height, [x0 - tw, x0], 2);
        course(0.0, l.height, [x1, x1 + tw], 3);
        course(l.height, l.height + tr, [x0 - tw, x1 + tw], 4);
        if tf + tw + tr > 0.0 {
            let q = |s: f64, h: f64| from + dir * s + up * h;
            self.taken.push(Void::new(
                vec![
                    q(0.0, -tf),
                    q(len, -tf),
                    q(len, l.height + tr),
                    q(0.0, l.height + tr),
                ],
                [x0 - tw, x1 + tw],
            ));
        }
    }

    /// Two rows of slabs leaning on each other over a room, from the wall heads at `z`, `y` up to
    /// the ridge.
    pub fn gable(
        &mut self,
        x: [f64; 2],
        z: [f64; 2],
        y: [f64; 2],
        thick: f64,
        into: f64,
        count: usize,
        stuff: Stuff,
    ) {
        let mid = (z[0] + z[1]) * 0.5;
        let ridge = v2(mid, y[1]);
        for side in [0, 1] {
            let foot = v2(z[side], y[0]);
            let d = (ridge - foot).normalize_or_zero();
            let up = if side == 0 { d.perp() } else { -d.perp() };
            let (a, b) = (foot - d * into, ridge + d * thick * 2.0);
            let mut p = vec![a, b, b + up * thick, a + up * thick];
            if side == 1 {
                p.reverse();
            }
            let (lo, hi) = (v2(mid, -1.0e4), v2(mid, 1.0e4));
            let p = if side == 0 {
                clip(&p, lo, hi)
            } else {
                clip(&p, hi, lo)
            };
            let tilt = if side == 0 {
                d.to_angle()
            } else {
                (-d).to_angle()
            };
            let w = (x[1] - x[0]) / count as f64;
            for i in 0..count {
                let x = [x[0] + w * i as f64, x[0] + w * (i + 1) as f64];
                self.lay(Block {
                    p: p.clone(),
                    x,
                    tilt,
                    stuff,
                    kind: kind::LINING,
                    bears: true,
                    wear: 0.01,
                });
            }
            self.taken.push(Void::new(p, x));
        }
    }

    fn storey_at(&self, y: f64) -> u16 {
        (self.floors.iter().filter(|f| **f <= y).count().max(1) - 1) as u16
    }

    /// Puts a stone into the model as it is.
    pub fn put(&mut self, b: &Block, rough: bool) {
        if !b.sound() {
            return;
        }
        let (lo, hi) = b.corners();
        let mid = (lo + hi) * 0.5;
        self.model.tint = b.kind;
        self.model.bears = b.bears;
        self.model.storey = self.storey_at(mid.y);
        let square = b.p.len() == 4 && (area(&b.p) - (hi.y - lo.y) * (hi.z - lo.z)).abs() < 1e-6;
        if rough && square {
            self.put_rough(mid, hi - lo, b.stuff);
            return;
        }
        let turn = DMat3::from_rotation_z(-b.tilt);
        let flat: Vec<DVec2> =
            b.p.iter()
                .map(|q| (turn * q.extend(0.0)).truncate())
                .collect();
        let (a, c) = span(&flat);
        let centre = (a + c) * 0.5;
        let own: Vec<DVec2> = flat.iter().map(|q| *q - centre).collect();
        let half = (b.x[1] - b.x[0]) * 0.5;
        let key = |x: f64| (x * 2000.0).round() as i64;
        let wear = if own.len() == 4 {
            b.wear
        } else {
            b.wear.min(thin(&own) * 0.15)
        };
        let id = (
            own.iter().map(|q| [key(q.x), key(q.y)]).collect(),
            key(half),
            b.stuff,
            key(wear),
        );
        let stuff = b.stuff;
        let model = &mut self.model;
        let s = *self.known.entry(id).or_insert_with(|| {
            // a corner that is nearly sharp cannot give way to a bevel
            let bevel = if sharpest(&own) > 0.5 { wear } else { 0.0 };
            let fine = prism(&own, -half, half, bevel);
            let lods = if bevel > 0.0 {
                vec![
                    PieceLod {
                        mesh: fine,
                        min_px: 40.0,
                    },
                    PieceLod {
                        mesh: prism(&own, -half, half, 0.0),
                        min_px: 0.0,
                    },
                ]
            } else {
                vec![PieceLod {
                    mesh: fine,
                    min_px: 0.0,
                }]
            };
            model.shape_lods(lods, stuff)
        });
        let c = DMat3::from_rotation_z(b.tilt) * centre.extend(0.0);
        self.model.place(
            s,
            DVec3::new((b.x[0] + b.x[1]) * 0.5, c.y, c.x),
            frame(b.tilt),
            DVec3::ONE,
        );
    }

    fn put_rough(&mut self, mid: DVec3, size: DVec3, stuff: Stuff) {
        let step = |x: f64| {
            if x < 4.0 {
                (x * 2.5).round().max(1.0) / 2.5
            } else {
                x.round()
            }
        };
        let near = DVec3::new(
            step(size.x),
            (size.y * 5.0).round().max(1.0) / 5.0,
            step(size.z),
        );
        let n = self.model.pieces.len() as u64;
        if let Some(wear) = self.wear {
            self.put_worn(mid, size, stuff, wear, n);
            return;
        }
        let which = (dice(n, 77) * 3.0) as u64;
        let key = (
            near.to_array().map(|x| (x * 10.0).round() as i64),
            which + 8 * stuff as u64,
        );
        let model = &mut self.model;
        let (s, made) = *self.rough.entry(key).or_insert_with(|| {
            let edge = 0.05;
            let mesh = quarried(near, edge, 0.032, which + 3);
            let b = soft_box(near * -0.5, near * 0.5, edge);
            // far off the joints are too thin to draw, so the plain block fills its place
            let (lo, hi) = bounds(&mesh);
            let c = soft_box(lo, hi, 0.0);
            let id = model.shape_lods(
                vec![
                    PieceLod { mesh, min_px: 60.0 },
                    PieceLod {
                        mesh: b,
                        min_px: 12.0,
                    },
                    PieceLod {
                        mesh: c,
                        min_px: 0.0,
                    },
                ],
                stuff,
            );
            (
                id,
                model.shapes[id as usize].hi - model.shapes[id as usize].lo,
            )
        });
        // the wandering faces stay inside the joint
        self.model.place(s, mid, DMat3::IDENTITY, size / made);
    }

    /// A stone from a stock of worn ones, stretched a little to its place, turned a little out of
    /// line when it has stood in the open.
    fn put_worn(&mut self, mid: DVec3, size: DVec3, stuff: Stuff, wear: f64, n: u64) {
        let step = |x: f64, by: f64| (x / by).round().clamp(1.0, 8.0) * by;
        let near = if size.max_element() < 0.6 {
            DVec3::splat(step(size.max_element(), 0.2))
        } else {
            DVec3::new(step(size.x, 0.45), step(size.y, 0.3), step(size.z, 0.45))
        };
        let which = (dice(n, 78) * 5.0) as u64;
        let key = (
            near.to_array().map(|x| (x * 20.0).round() as i64),
            which + 8 * stuff as u64 + 1024 * (wear * 8.0) as u64,
        );
        // stones inside, seen only in a cut from far off, need less detail
        let grain = if self.grain <= 0.0 {
            0.06
        } else if wear < 0.4 {
            self.grain.max(0.085)
        } else {
            self.grain
        };
        let model = &mut self.model;
        let s = *self.old.entry(key).or_insert_with(|| {
            let seed = which * 7919 + key.0.iter().fold(17, |a, k| a * 31 + *k as u64);
            model.shape_lods(worn_lods(near, wear, seed, grain), stuff)
        });
        let half = if dice(n, 79) < 0.5 {
            std::f64::consts::PI
        } else {
            0.0
        };
        let odd = |k: u64, by: f64| (dice(n, k) * 2.0 - 1.0) * by * wear;
        let turn = DMat3::from_rotation_y(half + odd(80, 0.055))
            * DMat3::from_rotation_x(odd(81, 0.018))
            * DMat3::from_rotation_z(odd(82, 0.018));
        self.model.place(s, mid, turn, size / near);
    }

    /// Sand blown into a gap or on to a ledge: `lo` and `hi` are its box, and it lies against the
    /// stone behind it. `out` points away from the pyramid.
    fn drift(&mut self, lo: DVec3, hi: DVec3, out: DVec3) {
        let (mid, size) = ((lo + hi) * 0.5, hi - lo);
        let size = if out.x.abs() > 0.5 {
            DVec3::new(size.z, size.y, size.x)
        } else {
            size
        };
        let n = self.model.pieces.len() as u64;
        let near = (size / 0.25).round().max(DVec3::ONE) * 0.25;
        let which = (dice(n, 95) * 4.0) as u64;
        let key = (
            near.to_array().map(|x| (x * 20.0).round() as i64),
            1 << 40 | which,
        );
        let model = &mut self.model;
        let s = *self
            .old
            .entry(key)
            .or_insert_with(|| model.shape_lods(heap(near, which + 40), Stuff::Limestone));
        let was = (self.model.bears, self.model.tint, self.model.storey);
        (self.model.bears, self.model.tint, self.model.storey) =
            (false, kind::SAND, self.storey_at(mid.y));
        self.model.place(
            s,
            mid,
            DMat3::from_rotation_y(out.x.atan2(out.z)),
            size / near,
        );
        (self.model.bears, self.model.tint, self.model.storey) = was;
    }

    /// Chips and rubble: in the joints, and on the ledges.
    fn chip(&mut self, at: DVec3, size: DVec3) {
        let was = (self.wear, self.model.bears, self.model.tint);
        (self.wear, self.model.bears, self.model.tint) = (Some(0.5), false, kind::RUBBLE);
        self.model.storey = self.storey_at(at.y);
        self.put_rough(at, size, Stuff::Limestone);
        (self.wear, self.model.bears, self.model.tint) = was;
    }
}

fn bounds(m: &PieceMesh) -> (DVec3, DVec3) {
    let all = || m.vertices.iter().map(|v| DVec3::from(v.pos.map(f64::from)));
    (
        all().fold(DVec3::INFINITY, DVec3::min),
        all().fold(DVec3::NEG_INFINITY, DVec3::max),
    )
}

/// Sine of the sharpest corner of a convex outline.
fn sharpest(p: &[DVec2]) -> f64 {
    let n = p.len();
    (0..n)
        .map(|i| {
            let (a, b) = (
                (p[(i + n - 1) % n] - p[i]).normalize_or_zero(),
                (p[(i + 1) % n] - p[i]).normalize_or_zero(),
            );
            if a.dot(b) < 0.0 {
                1.0
            } else {
                a.perp_dot(b).abs()
            }
        })
        .fold(1.0, f64::min)
}

/// The body of a pyramid.
#[allow(missing_debug_implementations)]
pub struct Mass<'a> {
    /// Half the side of the base, outside of the casing.
    pub half: f64,
    pub height: f64,
    /// Heights of the courses from the ground up; the last ones are stretched to the cap.
    pub courses: Vec<f64>,
    /// Depth of the casing at the head of a stone.
    pub casing: f64,
    /// How far the middle of each face of the mass lies back.
    pub hollow: f64,
    /// Material of the casing by course.
    pub skin: &'a dyn Fn(usize) -> Stuff,
    /// Whether a casing stone is there: course, side (0 south, 1 east, 2 north, 3 west), place
    /// along the side from its middle.
    pub cased: &'a dyn Fn(usize, usize, f64) -> bool,
    /// Whether the face of a casing stone was left rough, as the masons delivered it.
    pub boss: &'a dyn Fn(usize, usize, f64) -> bool,
    /// Whether a block behind the casing is there: its middle.
    pub there: &'a dyn Fn(DVec3) -> bool,
    /// Courses that are left.
    pub left: usize,
    /// Living rock is left standing below this, inside this half side.
    pub rock: [f64; 2],
    pub cap: Stuff,
    /// Between these places along X every stone inside is a real one, for pictures of a cut.
    pub show: Option<[f64; 2]>,
}

/// What [`raise`] needs to know about sizes.
struct Sizes {
    casing: f64,
    row: f64,
    deep: f64,
    lift: f64,
    fine: f64,
}

impl Mass<'_> {
    /// Half the side of the casing at a height.
    fn face(&self, y: f64) -> f64 {
        self.half * (1.0 - y / self.height).max(0.0)
    }

    /// Bottom and top of every course below the capstone.
    #[must_use]
    pub fn beds(&self) -> Vec<[f64; 2]> {
        let mut y = 0.0;
        let mut out = Vec::new();
        for h in &self.courses {
            if self.face(y + h) < 0.75 {
                break;
            }
            out.push([y, y + h]);
            y += h;
        }
        out
    }
}

/// Turns a rectangle that runs along a side (`u` along it, `v` outwards) into `x` and `z`.
fn side_box(q: usize, u: [f64; 2], v: [f64; 2]) -> ([f64; 2], [f64; 2]) {
    match q {
        0 => (u, v),
        1 => (v, [-u[1], -u[0]]),
        2 => ([-u[1], -u[0]], [-v[1], -v[0]]),
        _ => ([-v[1], -v[0]], u),
    }
}

/// Lays the courses round everything that is lined already.
pub fn raise(w: &mut Masonry, b: &Mass<'_>, detail: Detail, age: Age) {
    if detail == Detail::Far {
        far(w, b, age);
        return;
    }
    let full = detail == Detail::Full;
    w.grain = if full { 0.055 } else { 0.14 };
    let s = if full {
        Sizes {
            casing: 1.5,
            row: 1.5,
            deep: 9.0,
            lift: 2.9,
            fine: 1.5,
        }
    } else {
        Sizes {
            casing: 2.9,
            row: if age == Age::New { 9.0 } else { 2.6 },
            deep: 10.5,
            lift: 3.3,
            fine: 3.0,
        }
    };
    let beds = b.beds();
    let zones: Vec<Void> = w.taken.iter().chain(&w.clear).cloned().collect();
    // the mass stands this far inside the casing
    let mass = |k: usize| b.face(beds[k][1]) - b.casing;
    let left = b.left.min(beds.len());
    let mut from = 0;
    let mut layer = 0u64;
    while from < left {
        let mut to = from + 1;
        while to < left && beds[to][1] - beds[from][0] < s.lift {
            to += 1;
        }
        let inner = mass(to - 1) - 1.6;
        if inner > 2.0 {
            cells(w, b, &zones, &beds[from..to], inner, &s, layer);
        }
        for k in from..to {
            strips(
                w,
                b,
                &zones,
                k,
                beds[k],
                mass(k),
                if inner > 2.0 { inner } else { 0.0 },
                &s,
                full,
                age,
            );
        }
        from = to;
        layer += 1;
    }
    casing(w, b, &beds[..left], s.casing, full);
    if left == beds.len() {
        let y = beds.last().map_or(0.0, |k| k[1]);
        let (h, tip) = (b.face(y), 0.03);
        let sq = |h: f64| [v2(h, h), v2(-h, h), v2(-h, -h), v2(h, -h)];
        w.model.tint = kind::CASING;
        w.model.bears = full;
        w.model.storey = w.storey_at(y);
        w.model.once(
            loft_stone(&sq(h), &sq(tip), y, b.height * (1.0 - tip / b.half), 0.004),
            b.cap,
        );
    }
}

/// The inside of a few courses: large blocks, and real ones where a space or its lining comes near.
fn cells(
    w: &mut Masonry,
    b: &Mass<'_>,
    zones: &[Void],
    beds: &[[f64; 2]],
    half: f64,
    s: &Sizes,
    layer: u64,
) {
    let y = [beds[0][0], beds[beds.len() - 1][1]];
    let n = (2.0 * half / s.deep).ceil().max(1.0);
    let step = 2.0 * half / n;
    // joints of one layer fall on the middles of the next
    let mut lines: Vec<f64> = vec![-half];
    let off = if layer % 2 == 1 && n > 1.0 {
        step * 0.5
    } else {
        step
    };
    lines.extend(
        (0..n as usize)
            .map(|i| -half + off + step * i as f64)
            .filter(|x| *x < half - 0.1),
    );
    lines.push(half);
    let rock = |p: DVec3| p.y < b.rock[0] && p.x.abs().max(p.z.abs()) < b.rock[1];
    let made = |lo: DVec3, hi: DVec3| {
        let stone = Block::level(lo, hi, Stuff::Limestone, kind::CORE);
        if rock((lo + hi) * 0.5) {
            Block {
                kind: kind::ROCK,
                ..stone
            }
        } else {
            stone
        }
    };
    for x in lines.windows(2) {
        for z in lines.windows(2) {
            let (lo, hi) = (DVec3::new(x[0], y[0], z[0]), DVec3::new(x[1], y[1], z[1]));
            let near: Vec<&Void> = zones
                .iter()
                .filter(|v| v.near(lo, hi) && meets(v, lo, hi))
                .collect();
            let shown = b
                .show
                .map(|s| [s[0].max(lo.x), s[1].min(hi.x)])
                .filter(|s| s[1] - s[0] > 0.3);
            let mut x = [x[0], x[1]];
            if near.is_empty() {
                let Some(s) = shown else {
                    w.put(&made(lo, hi), true);
                    continue;
                };
                if s[0] - lo.x > 0.3 {
                    w.put(&made(lo, DVec3::new(s[0], hi.y, hi.z)), true);
                    x[0] = s[0];
                }
                if hi.x - s[1] > 0.3 {
                    w.put(&made(DVec3::new(s[1], lo.y, lo.z), hi), true);
                    x[1] = s[1];
                }
            }
            // thin courses go two and two
            let mut rows: Vec<[f64; 2]> = Vec::new();
            for c in beds {
                match rows.last_mut() {
                    Some(r) if c[1] - r[0] < s.fine * 0.62 => r[1] = c[1],
                    _ => rows.push(*c),
                }
            }
            for (j, r) in rows.iter().enumerate() {
                let seed = (layer * 31 + j as u64)
                    ^ ((x[0] * 10.0) as i64 as u64) << 20
                    ^ ((z[0] * 10.0) as i64 as u64) << 40;
                let split = |t: f64, seed: u64| {
                    if b.show.is_some() {
                        uneven(t, s.fine * 0.85, seed)
                    } else {
                        lengths(t, s.fine, seed)
                    }
                };
                let mut z0 = z[0];
                for dz in split(z[1] - z[0], seed) {
                    let mut x0 = x[0];
                    for dx in split(x[1] - x[0], seed ^ (z0 * 100.0) as i64 as u64) {
                        let (lo, hi) =
                            (DVec3::new(x0, r[0], z0), DVec3::new(x0 + dx, r[1], z0 + dz));
                        x0 += dx;
                        let seen = b.show.is_some_and(|s| hi.x > s[0] && lo.x < s[1]);
                        let n = w.model.pieces.len() as u64;
                        // here and there two flat stones make up one high one
                        let mid = r[0] + (r[1] - r[0]) * (0.35 + 0.3 * dice(n, 90));
                        let flat = seen && r[1] - r[0] > 0.8 && dice(n, 91) < 0.30;
                        let parts = if flat {
                            vec![[r[0], mid], [mid, r[1]]]
                        } else {
                            vec![*r]
                        };
                        w.wear = seen.then_some(0.25);
                        for y in parts {
                            for p in cut(
                                made(DVec3::new(lo.x, y[0], lo.z), DVec3::new(hi.x, y[1], hi.z)),
                                near.iter().copied(),
                            ) {
                                w.put(&p, true);
                            }
                        }
                        w.wear = None;
                        if seen && near.is_empty() {
                            // the joints are packed with chips and mortar
                            for k in 0..2 {
                                let a = |i: u64| dice(n, 92 + i + 10 * k);
                                let size = DVec3::new(
                                    0.3 + 0.3 * a(0),
                                    0.12 + 0.25 * a(1),
                                    0.10 + 0.14 * a(2),
                                );
                                w.chip(
                                    DVec3::new(
                                        hi.x - 0.35 * a(3) - 0.1,
                                        r[0] + (r[1] - r[0]) * a(4),
                                        hi.z,
                                    ),
                                    size,
                                );
                            }
                        }
                    }
                    z0 += dz;
                }
            }
        }
    }
}

fn meets(v: &Void, lo: DVec3, hi: DVec3) -> bool {
    let mut p = rect([lo.z, hi.z], [lo.y, hi.y]);
    for i in 0..v.p.len() {
        p = clip(&p, v.p[i], v.p[(i + 1) % v.p.len()]);
    }
    p.len() > 2 && area(&p) > 1e-4
}

/// The rows of one course outside of the large blocks; the last of them shows once the casing goes.
#[allow(clippy::too_many_arguments)]
fn strips(
    w: &mut Masonry,
    b: &Mass<'_>,
    zones: &[Void],
    k: usize,
    y: [f64; 2],
    out: f64,
    inner: f64,
    s: &Sizes,
    full: bool,
    age: Age,
) {
    let depth = out - inner;
    if depth < 0.1 {
        return;
    }
    let mut rows: Vec<([f64; 2], f64)> = Vec::new();
    let front = if !full && s.row > 5.0 && inner > 0.0 {
        depth
    } else if inner == 0.0 {
        depth.min(1.4)
    } else {
        1.6_f64.min(depth)
    };
    let back = depth - front;
    if back > 0.05 {
        let n = if full || inner == 0.0 {
            (back / 1.5).ceil()
        } else {
            1.0
        };
        let long = if full { 1.8 } else { 9.0 };
        rows.extend((0..n as usize).map(|i| {
            (
                [
                    inner + back / n * i as f64,
                    inner + back / n * (i + 1) as f64,
                ],
                long,
            )
        }));
    }
    rows.push(([inner + back, out], s.row));
    let count = rows.len();
    for (i, (v, long)) in rows.into_iter().enumerate() {
        for q in 0..4 {
            // each side takes one corner; which one changes from course to course
            let u = if k % 2 == 0 {
                [-v[0], v[1]]
            } else {
                [-v[1], v[0]]
            };
            if u[1] - u[0] < 0.05 {
                continue;
            }
            let mut at = u[0];
            let seed = (k * 4 + q) as u64 * 13 + i as u64;
            let away = {
                let (x, z) = side_box(q, [-0.5, 0.5], [0.5, 1.5]);
                DVec3::new(x[0] + x[1], 0.0, z[0] + z[1]) * 0.5
            };
            // stones that show today, and the ones behind them where some are gone
            let open = age == Age::Today && i + 2 >= count;
            let run = if open {
                uneven(u[1] - u[0], long * if full { 0.95 } else { 1.0 }, seed)
            } else {
                lengths(u[1] - u[0], long, seed)
            };
            for (j, l) in run.into_iter().enumerate() {
                let mid = at + l * 0.5;
                let last = i + 1 == count;
                let mut v = v;
                if last {
                    // no two blocks were set quite alike, and the edges of the pyramid lost the most
                    let d = |i: u64| dice((k * 4 + q) as u64 ^ i << 20, j as u64);
                    let edge = (1.0 - (out - mid.abs()) / 4.0).clamp(0.0, 1.0);
                    let odd = if age == Age::Today {
                        0.45 * d(0).powf(1.5) + 0.8 * edge * d(1)
                    } else {
                        0.06 * d(0)
                    };
                    v[1] = (v[1] - hollow(b, mid, out) - if b.casing > 0.0 { odd } else { 0.0 })
                        .max(v[0] + 0.3);
                    if full && open && k > 0 && d(2) < 0.035 + 0.16 * edge {
                        // this one is gone; its chips are left, and sand
                        let (x, z) = side_box(q, [at, at + l], [v[0], v[1]]);
                        let (lo, hi) = (
                            DVec3::new(x[0], y[0], z[0]),
                            DVec3::new(x[1], y[0] + (y[1] - y[0]) * (0.30 + 0.4 * d(13)), z[1]),
                        );
                        if (b.there)((lo + hi) * 0.5)
                            && !zones.iter().any(|v| v.near(lo - 0.3, hi + 0.3))
                        {
                            w.drift(lo, hi, away);
                        }
                        for c in 0..3 {
                            let (x, z) = side_box(
                                q,
                                [at + l * d(3 + c), at + l],
                                [v[0] + 0.2 + 0.7 * d(6 + c), v[1]],
                            );
                            let size = 0.18 + 0.35 * d(9 + c);
                            let gone = DVec3::new(
                                if q % 2 == 0 {
                                    x[0]
                                } else {
                                    (x[0] + x[1]) * 0.5
                                },
                                y[0] + size * 0.3,
                                (z[0] + z[1]) * 0.5,
                            );
                            if (b.there)(gone)
                                && !zones.iter().any(|v| v.near(gone - 0.5, gone + 0.5))
                            {
                                w.chip(gone, DVec3::new(size, size * 0.7, size * 0.9));
                            }
                        }
                        at += l;
                        continue;
                    }
                }
                let (x, z) = side_box(q, [at, at + l], v);
                at += l;
                let stone = Block {
                    bears: full,
                    ..Block::level(
                        DVec3::new(x[0], y[0], z[0]),
                        DVec3::new(x[1], y[1], z[1]),
                        Stuff::Limestone,
                        kind::CORE,
                    )
                };
                let (lo, hi) = stone.corners();
                if !(b.there)((lo + hi) * 0.5) {
                    continue;
                }
                let near: Vec<&Void> = zones.iter().filter(|z| z.near(lo, hi)).collect();
                w.wear = open.then_some(1.0);
                for p in cut(stone, near.into_iter()) {
                    w.put(&p, true);
                }
                w.wear = None;
                if last && open && full && zones.iter().all(|z| !z.near(lo - 0.6, hi + 0.6)) {
                    let d = |i: u64| dice((k * 4 + q) as u64 ^ i << 24, j as u64);
                    // rubble in the joint beside it
                    if d(1) < 0.65 {
                        let (x, z) = side_box(
                            q,
                            [at - 0.16, at + 0.16],
                            [v[1] - 0.75, v[1] - 0.18 - 0.2 * d(2)],
                        );
                        let tall = (y[1] - y[0]) * (0.35 + 0.45 * d(3));
                        w.chip(
                            DVec3::new((x[0] + x[1]) * 0.5, y[0] + tall * 0.5, (z[0] + z[1]) * 0.5),
                            DVec3::new(x[1] - x[0], tall, z[1] - z[0]),
                        );
                    }
                    // sand on the ledge, against the next course
                    if i > 0 && d(8) < 0.22 {
                        let (x, z) = side_box(q, [at - l, at], [v[1] - 1.0, v[1] - 0.34]);
                        w.drift(
                            DVec3::new(x[0], y[1] - 0.06, z[0]),
                            DVec3::new(x[1], y[1] + 0.08 + 0.30 * d(9), z[1]),
                            away,
                        );
                    }
                    // and chips that came to rest on the ledge
                    if d(4) < 0.40 {
                        let size = 0.07 + 0.50 * d(5).powi(4);
                        let (x, z) = side_box(
                            q,
                            [at - l * d(6), at - l * d(6) + size],
                            [v[1] - 0.25 - 0.4 * d(7), v[1] - 0.25 - 0.4 * d(7) + size],
                        );
                        w.chip(
                            DVec3::new(
                                (x[0] + x[1]) * 0.5,
                                y[1] + size * 0.22,
                                (z[0] + z[1]) * 0.5,
                            ),
                            DVec3::new(size, size * 0.6, size * 0.85),
                        );
                    }
                }
            }
        }
    }
}

/// How far the mass lies back at `u` from the middle of a side, in steps.
fn hollow(b: &Mass<'_>, u: f64, out: f64) -> f64 {
    (b.hollow * (1.0 - u.abs() / out).max(0.0) * 4.0).round() / 4.0
}

fn casing(w: &mut Masonry, b: &Mass<'_>, beds: &[[f64; 2]], long: f64, full: bool) {
    for (k, y) in beds.iter().enumerate() {
        let stuff = (b.skin)(k);
        let (foot, head) = (b.face(y[0]), b.face(y[1]));
        let back = head - b.casing;
        w.model.tint = kind::CASING;
        w.model.bears = full;
        w.model.storey = w.storey_at(y[0]);
        if back < 0.4 {
            // near the top a course is one stone
            if (b.cased)(k, 0, 0.0) {
                let sq = |h: f64| [v2(h, h), v2(-h, h), v2(-h, -h), v2(h, -h)];
                w.model
                    .once(loft_stone(&sq(foot), &sq(head), y[0], y[1], 0.004), stuff);
            }
            continue;
        }
        let h = y[1] - y[0];
        let mut shapes: HashMap<i64, u32> = HashMap::new();
        let sq = |out: f64| {
            [
                v2(back, -out),
                v2(out, -out),
                v2(out, -back),
                v2(back, -back),
            ]
        };
        let mid = DVec3::new((back + foot) * 0.5, 0.0, (back + foot) * 0.5);
        let about = |q: [DVec2; 4]| q.map(|p| v2(p.x - mid.x, p.y + mid.z));
        let corner = w.model.shape(
            loft_stone(&about(sq(foot)), &about(sq(head)), -h * 0.5, h * 0.5, 0.004),
            stuff,
        );
        for q in 0..4 {
            let yaw = q as f64 * std::f64::consts::FRAC_PI_2;
            let turn = DMat3::from_rotation_y(yaw);
            if (b.cased)(k, q, back) {
                w.model
                    .stand(corner, turn * (mid + DVec3::Y * (y[0] + h * 0.5)), yaw);
            }
            let mut at = -back;
            for l in lengths(back * 2.0, long, (k * 4 + q) as u64 * 29 + 3) {
                let u = at + l * 0.5;
                at += l;
                if !(b.cased)(k, q, u) {
                    continue;
                }
                let dip = hollow(b, u, back);
                let deep = foot - back + dip;
                let boss = (b.boss)(k, q, u);
                let s = *shapes
                    .entry((dip * 100.0) as i64 * 2 + i64::from(boss))
                    .or_insert_with(|| {
                        if boss {
                            // the face swells between margins that are cut back to the joint
                            let run = foot - head;
                            let at =
                                |t: f64, out: f64| v2(deep * 0.5 - run * t + out, (t - 0.5) * h);
                            let p = [
                                v2(-deep * 0.5, -h * 0.5),
                                at(0.0, 0.0),
                                at(0.12, 0.07),
                                at(0.35, 0.13),
                                at(0.65, 0.13),
                                at(0.88, 0.07),
                                at(1.0, 0.0),
                                v2(-deep * 0.5, h * 0.5),
                            ];
                            return w.model.shape(prism(&p, -0.5, 0.5, 0.035), stuff);
                        }
                        let p = [
                            v2(-deep * 0.5, -h * 0.5),
                            v2(deep * 0.5, -h * 0.5),
                            v2(deep * 0.5 - (foot - head), h * 0.5),
                            v2(-deep * 0.5, h * 0.5),
                        ];
                        let lods = vec![
                            PieceLod {
                                mesh: prism(&p, -0.5, 0.5, 0.003),
                                min_px: 90.0,
                            },
                            PieceLod {
                                mesh: prism(&p, -0.5, 0.5, 0.0),
                                min_px: 0.0,
                            },
                        ];
                        w.model.shape_lods(lods, stuff)
                    });
                let c = DVec3::new(u, y[0] + h * 0.5, foot - deep * 0.5);
                w.model
                    .place(s, turn * c, turn * frame(0.0), DVec3::new(1.0, 1.0, l));
            }
        }
    }
}

/// The outside alone: smooth faces, or one slab a course.
fn far(w: &mut Masonry, b: &Mass<'_>, age: Age) {
    let beds = b.beds();
    let sq = |h: f64| [v2(h, h), v2(-h, h), v2(-h, -h), v2(h, -h)];
    w.model.bears = true;
    let left = b.left.min(beds.len());
    let mut k = 0;
    while k < left {
        let y0 = beds[k][0];
        let cased = (b.cased)(k, 2, b.face(y0) * 0.5) && (b.cased)(k, 0, b.face(y0) * 0.5);
        let stuff = if cased { (b.skin)(k) } else { Stuff::Limestone };
        let mut to = k + 1;
        if cased {
            while to < left
                && beds[to][1] - y0 < 9.0
                && (b.skin)(to) == stuff
                && (b.cased)(to, 2, b.face(beds[to][0]) * 0.5)
            {
                to += 1;
            }
        }
        let y1 = beds[to - 1][1];
        w.model.tint = if cased { kind::CASING } else { kind::CORE };
        w.model.storey = w.storey_at(y0);
        if cased {
            w.model.once(
                loft_stone(&sq(b.face(y0)), &sq(b.face(y1)), y0, y1, 0.0),
                stuff,
            );
        } else {
            let h = b.face(y1) - b.casing - b.hollow * 0.5;
            w.model.once(
                soft_box(DVec3::new(-h, y0, -h), DVec3::new(h, y1, h), 0.05),
                stuff,
            );
        }
        k = to;
    }
    if age == Age::New && left == beds.len() {
        let y = beds.last().map_or(0.0, |k| k[1]);
        w.model.tint = kind::CASING;
        w.model.once(
            loft_stone(&sq(b.face(y)), &sq(0.03), y, b.height, 0.0),
            b.cap,
        );
    }
}

/// Course heights for a pyramid whose own were never listed: `low` thick ones, then thinner ones
/// up to the top, each a little different.
pub(crate) fn courses(height: f64, low: usize, thick: f64, thin: f64) -> Vec<f64> {
    let mut y = 0.0;
    let mut out = Vec::new();
    while y < height {
        let k = out.len();
        let t = (k.saturating_sub(low) as f64 / (height / thin * 0.35)).min(1.0);
        let h = (thick + (thin - thick) * t)
            * if k < low {
                1.0
            } else {
                0.93 + 0.14 * dice(k as u64, 41)
            };
        out.push(h);
        y += h;
    }
    out
}

/// Square outlines at the floors of a pyramid, for planners and the wrecker.
pub(crate) fn storeys(w: &mut Masonry, half: f64, height: f64) {
    let f = w.floors.clone();
    for (i, y) in f.iter().enumerate() {
        let h = half * (1.0 - y.max(0.0) / height);
        w.model.storeys.push(Storey {
            outline: inset_outline(&[v2(h, h), v2(-h, h), v2(-h, -h), v2(h, -h)], 2.0),
            holes: vec![],
            elevation: *y,
            height: f.get(i + 1).copied().unwrap_or(height) - y,
        });
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn a_stone_round_a_passage_keeps_its_volume() {
        let b = Block::level(
            DVec3::ZERO,
            DVec3::new(3.0, 2.0, 4.0),
            Stuff::Limestone,
            kind::CORE,
        );
        let slope = vec![v2(-1.0, 0.0), v2(5.0, 1.5), v2(5.0, 2.7), v2(-1.0, 1.2)];
        let v = Void::new(slope, [1.0, 2.0]);
        let mut hole = b.p.clone();
        for i in 0..4 {
            hole = clip(&hole, v.p[i], v.p[(i + 1) % 4]);
        }
        let volume = |b: &Block| area(&b.p) * (b.x[1] - b.x[0]);
        let left: f64 = cut(b.clone(), std::iter::once(&v)).iter().map(volume).sum();
        assert!((left + area(&hole) - volume(&b)).abs() < 0.03, "{left}");
    }

    #[test]
    fn quarried_blocks_are_closed() {
        let m = quarried(DVec3::new(1.4, 0.8, 1.2), 0.045, 0.018, 4);
        assert!(crate::demolish::open_edges(&m) < 1e-9);
    }

    /// Whether a point lies in the stone itself: it does when a line up from it leaves once more
    /// than it enters.
    fn fills(m: &BuildingModel, p: &crate::building_model::ModelPiece, at: DVec3) -> bool {
        let c = |k: usize| DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][k])));
        let s = &m.shapes[p.shape as usize];
        let q = DMat3::from_cols(c(0), c(1), c(2)).inverse() * (at - c(3));
        if q.cmple(s.lo).any() || q.cmpge(s.hi).any() {
            return false;
        }
        let mesh = &s.lods[s.lods.len() - 1].mesh;
        let v = |i: u32| DVec3::from(mesh.vertices[i as usize].pos.map(f64::from)) - q;
        let dir = DVec3::new(0.0123, 1.0, 0.0077);
        let crossed = |t: &[u32]| {
            let (a, b, c) = (v(t[0]), v(t[1]), v(t[2]));
            let side = |a: DVec3, b: DVec3| dir.dot(a.cross(b));
            let (u, w, z) = (side(a, b), side(b, c), side(c, a));
            let one = (u > 0.0) == (w > 0.0) && (w > 0.0) == (z > 0.0);
            let n = (b - a).cross(c - a);
            one && n.dot(a) / n.dot(dir) > 0.0
        };
        mesh.indices.chunks_exact(3).filter(|t| crossed(t)).count() % 2 == 1
    }

    /// Names of the spaces that have a stone in their middle.
    pub(crate) fn in_the_way(m: &BuildingModel, spaces: &[Space]) -> Vec<String> {
        let hit = |r: &&Space| {
            m.pieces
                .iter()
                .any(|p| p.tint != kind::FITTING && fills(m, p, r.middle()))
        };
        spaces
            .iter()
            .filter(hit)
            .map(|r| format!("{} at {}", r.name, r.middle()))
            .collect()
    }
}
