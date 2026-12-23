// SPDX-License-Identifier: MPL-2.0
//! The buildings between the landmarks (`foreplay-polyamour::skyline_street`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A real skyline is a hundred and fifty years of different ideas standing side by side. Each
//! [`TowerKind`] is one of them, with its own plan, structure, windows, stone and roof: brownstone
//! rows, tenements with fire escapes, lofts, apartment houses with light courts, the stepped
//! towers of the 1916 zoning law, Art Deco shafts, classical towers under copper roofs, glass
//! slabs on podiums, ribbon windows, concrete grids, granite towers with cut corners, round and
//! tapering glass, and pencil towers.
//!
//! From afar a wall is one slab and the renderer draws the windows on it: `tint` is then
//! `10 x (1 + pattern) + colour`, see [`Pattern`].

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::skyline_kit::{Bays, EdgeFrame, Floor, Frame, Kit, Mesher, Tier, TowerFacts, grow, lay_tiers, lay_tiers_far, notched, rect};
use bevy_math::{DVec2, DVec3};

/// How the windows of a wall are laid out. The number is what the renderer goes by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    /// One sash window a bay.
    Single = 0,
    /// Windows in pairs.
    Pairs = 1,
    /// Bands of glass round the building.
    Ribbon = 2,
    /// Piers from the street to the sky, dark panels between the windows.
    Piers = 3,
    /// A deep grid with a large square pane in each field.
    Grid = 4,
    /// Wide loft windows in three parts.
    Loft = 5,
    /// All glass.
    Curtain = 6,
    /// Tall slits between close-set columns.
    Slits = 7,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TowerKind {
    Brownstone,
    Tenement,
    Loft,
    /// Wings round light courts on a common base.
    Apartments,
    /// Steps back as the 1916 zoning law asked, a little differently on every side.
    WeddingCake,
    Deco,
    /// Base, shaft and a crown under a copper or slate roof.
    Classical,
    /// A glass slab on a podium.
    GlassSlab,
    Ribbon,
    Concrete,
    /// Granite with cut corners and a pointed or cut-off top.
    Postmodern,
    Round,
    /// Glass that narrows or turns as it rises.
    Tapered,
    Pencil,
}

impl TowerKind {
    pub const ALL: [Self; 14] = [
        Self::Brownstone,
        Self::Tenement,
        Self::Loft,
        Self::Apartments,
        Self::WeddingCake,
        Self::Deco,
        Self::Classical,
        Self::GlassSlab,
        Self::Ribbon,
        Self::Concrete,
        Self::Postmodern,
        Self::Round,
        Self::Tapered,
        Self::Pencil,
    ];

    /// A kind that suits a lot of half size `half` and a height in floors.
    pub fn pick(seed: u32, half: DVec2, floors: usize) -> Self {
        let r = unit(seed, 90);
        let of = |v: &[(Self, f64)]| {
            let all: f64 = v.iter().map(|k| k.1).sum();
            let mut at = r * all;
            for &(k, w) in v {
                at -= w;
                if at <= 0.0 {
                    return k;
                }
            }
            v[0].0
        };
        let slim = half.min_element();
        if floors <= 5 && slim < 5.0 {
            return Self::Brownstone;
        }
        match floors {
            0..=7 => of(&[(Self::Tenement, 5.0), (Self::Loft, 3.0), (Self::Ribbon, 0.6)]),
            8..=14 => of(&[(Self::Loft, 4.0), (Self::Apartments, if slim > 9.0 { 4.0 } else { 0.0 }), (Self::WeddingCake, 1.5), (Self::Ribbon, 1.2), (Self::Concrete, 0.8), (Self::Classical, 1.0)]),
            15..=26 => of(&[(Self::WeddingCake, 4.0), (Self::Classical, 2.5), (Self::Deco, 1.5), (Self::GlassSlab, 2.0), (Self::Ribbon, 2.0), (Self::Concrete, 1.5), (Self::Round, 0.7), (Self::Postmodern, 1.0)]),
            _ => of(&[(Self::Deco, 3.0), (Self::GlassSlab, 3.0), (Self::Postmodern, 2.5), (Self::Tapered, 2.5), (Self::Classical, 1.6), (Self::Concrete, 1.5), (Self::WeddingCake, 1.2), (Self::Round, 1.3), (Self::Pencil, 1.6), (Self::Ribbon, 0.8)]),
        }
    }
}

/// How much of a building is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Detail {
    /// One slab a side; the renderer draws the windows.
    Far,
    /// Every window and pier as a piece, nothing inside.
    Walls,
    /// Columns, beams, slabs and core as well: it can be demolished.
    Whole,
}

/// One building on its lot.
#[derive(Clone, Debug, PartialEq)]
pub struct StreetTower {
    /// Lot centre and half size in plan.
    pub centre: DVec2,
    pub half: DVec2,
    pub floors: usize,
    pub seed: u32,
    pub detail: Detail,
    pub kind: TowerKind,
}

fn hash(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

fn unit(seed: u32, k: u32) -> f64 {
    f64::from(hash(seed.wrapping_mul(0x9e37_79b9).wrapping_add(k)) >> 8) / f64::from(1u32 << 24)
}

/// Height of a typical floor; the renderer's patterns go by it.
const STOREY: f64 = 3.6;
const GROUND: f64 = 4.6;

/// Wall and trim of a building: what of, and which colour.
#[derive(Clone, Copy, Debug)]
struct Look {
    wall: Stuff,
    colour: f32,
    trim: Stuff,
    trim_colour: f32,
    pattern: Pattern,
    /// Colour of the glass.
    glass: f32,
}

/// Brick colours: 0 white, 1 grey, 2 black, 3 red, 4 oxblood, 5 buff, 6 cream, 7 orange. Limestone:
/// 0 buff, 2 grey, 3 pale, 4 brownstone. Granite: 0 grey, 1 black, 2 pink, 3 white. Concrete: 0
/// grey, 1 ivory, 2 pale, 3 white. Glass: 0 dark, 1 blue, 2 bronze, 3 silver, 4 green.
fn look(kind: TowerKind, r: &dyn Fn(u32) -> f64) -> Look {
    let one = |k: u32, v: &[f32]| v[((r(k) * v.len() as f64) as usize).min(v.len() - 1)];
    let base = Look { wall: Stuff::Brick, colour: 3.0, trim: Stuff::Limestone, trim_colour: 0.0, pattern: Pattern::Single, glass: 0.0 };
    match kind {
        TowerKind::Brownstone if r(50) < 0.55 => Look { wall: Stuff::Limestone, colour: 4.0, trim_colour: 4.0, ..base },
        TowerKind::Brownstone => Look { colour: one(51, &[3.0, 4.0, 3.0, 0.0]), trim_colour: one(52, &[4.0, 0.0]), ..base },
        TowerKind::Tenement => Look { colour: one(51, &[3.0, 4.0, 5.0, 7.0, 6.0]), trim_colour: one(52, &[4.0, 0.0, 2.0]), ..base },
        TowerKind::Loft => {
            let iron = r(50) < 0.3;
            Look {
                wall: if iron { Stuff::Concrete } else { Stuff::Brick },
                colour: if iron { one(51, &[1.0, 3.0]) } else { one(51, &[3.0, 5.0, 4.0, 6.0]) },
                pattern: Pattern::Loft,
                ..base
            }
        }
        TowerKind::Apartments => Look { colour: one(51, &[3.0, 5.0, 6.0, 0.0, 7.0]), pattern: if r(50) < 0.6 { Pattern::Pairs } else { Pattern::Single }, ..base },
        TowerKind::WeddingCake => Look {
            wall: if r(50) < 0.35 { Stuff::Limestone } else { Stuff::Brick },
            colour: if r(50) < 0.35 { one(51, &[0.0, 2.0, 3.0]) } else { one(51, &[5.0, 3.0, 6.0, 1.0, 5.0]) },
            pattern: if r(53) < 0.45 { Pattern::Pairs } else { Pattern::Single },
            ..base
        },
        TowerKind::Deco => Look {
            wall: if r(50) < 0.5 { Stuff::Limestone } else { Stuff::Brick },
            colour: if r(50) < 0.5 { one(51, &[0.0, 2.0, 3.0]) } else { one(51, &[5.0, 7.0, 0.0, 2.0]) },
            pattern: Pattern::Piers,
            ..base
        },
        TowerKind::Classical => Look { wall: Stuff::Limestone, colour: one(51, &[0.0, 2.0, 3.0]), pattern: if r(53) < 0.4 { Pattern::Pairs } else { Pattern::Single }, ..base },
        TowerKind::GlassSlab => Look { wall: Stuff::Glass, colour: one(51, &[0.0, 1.0, 2.0, 3.0, 4.0]), trim: Stuff::Aluminium, pattern: Pattern::Curtain, glass: one(51, &[0.0, 1.0, 2.0, 3.0, 4.0]), ..base },
        TowerKind::Ribbon => Look {
            wall: if r(50) < 0.5 { Stuff::Concrete } else { Stuff::Brick },
            colour: if r(50) < 0.5 { one(51, &[3.0, 1.0, 2.0]) } else { one(51, &[0.0, 6.0, 1.0]) },
            trim: Stuff::Aluminium,
            pattern: Pattern::Ribbon,
            ..base
        },
        TowerKind::Concrete => Look { wall: Stuff::Concrete, colour: one(51, &[0.0, 2.0, 0.0, 1.0]), trim: Stuff::Concrete, pattern: if r(53) < 0.5 { Pattern::Grid } else { Pattern::Slits }, ..base },
        TowerKind::Postmodern => Look { wall: Stuff::Granite, colour: one(51, &[2.0, 0.0, 3.0, 1.0]), trim: Stuff::Granite, pattern: if r(53) < 0.5 { Pattern::Grid } else { Pattern::Single }, glass: 1.0, ..base },
        TowerKind::Round | TowerKind::Tapered => {
            let c = one(51, &[1.0, 3.0, 4.0, 0.0, 1.0]);
            Look { wall: Stuff::Glass, colour: c, trim: Stuff::Aluminium, pattern: Pattern::Curtain, glass: c, ..base }
        }
        TowerKind::Pencil => Look { wall: Stuff::Concrete, colour: one(51, &[3.0, 2.0]), trim: Stuff::Concrete, pattern: Pattern::Grid, ..base },
    }
}

/// The same layout of windows with every one a piece.
fn bays(l: &Look) -> Bays {
    let glass = Some(if l.glass > 0.0 { 8.0 + 0.2 * (l.glass - 1.0) } else { 0.0 });
    let b = Bays { glass, pier: l.wall, spandrel: l.wall, pier_tint: l.colour, spandrel_tint: l.colour, ..Bays::brick(2.1, 1.05, 1.9, 0.85) };
    match l.pattern {
        Pattern::Single => b,
        Pattern::Pairs => Bays { bay: 3.8, window_w: 2.1, lights: 2, ..b },
        Pattern::Ribbon => Bays { bay: 3.0, window_w: 2.94, window_h: 1.75, sill: 1.05, lights: 2, rows: 1, end: 0.35, reveal: 0.1, frame: Stuff::Aluminium, ..b },
        Pattern::Piers => Bays { bay: 2.6, window_w: 1.35, window_h: 2.0, sill: 0.8, spandrel: Stuff::Aluminium, spandrel_tint: 1.0, spandrel_out: -0.16, reveal: 0.26, end: 0.8, ..b },
        Pattern::Grid => Bays { bay: 3.0, window_w: 2.4, window_h: 2.8, sill: 0.5, lights: 1, rows: 1, depth: 0.6, reveal: 0.45, end: 0.3, frame: Stuff::Aluminium, ..b },
        Pattern::Loft => Bays { bay: 5.2, window_w: 4.4, window_h: 2.45, sill: 0.75, lights: 3, reveal: 0.22, ..b },
        Pattern::Curtain => Bays {
            bay: 1.5,
            window_w: 1.42,
            window_h: 2.6,
            sill: 0.95,
            depth: 0.25,
            reveal: 0.03,
            lights: 1,
            rows: 1,
            pier: Stuff::Aluminium,
            pier_tint: 0.0,
            spandrel: Stuff::Glass,
            spandrel_tint: 5.0,
            spandrel_out: -0.01,
            end: 0.06,
            frame: Stuff::Aluminium,
            glass,
        },
        Pattern::Slits => Bays { bay: 1.5, window_w: 0.62, window_h: 3.0, sill: 0.3, rows: 1, depth: 0.7, reveal: 0.42, end: 0.45, ..b },
    }
}

/// A lens or circle with `n` sides, in kit order.
fn round(c: DVec2, half: DVec2, n: usize) -> Vec<DVec2> {
    (0..n)
        .map(|i| {
            let a = std::f64::consts::TAU * (i as f64 + 0.5) / n as f64 - std::f64::consts::FRAC_PI_2;
            c + DVec2::new(a.cos(), a.sin()) * half
        })
        .collect()
}

/// Rectangle with its corners cut off, in kit order.
fn cut(c: DVec2, half: DVec2, k: f64) -> Vec<DVec2> {
    let (x, z) = (half.x, half.y);
    [(-x + k, -z), (x - k, -z), (x, -z + k), (x, z - k), (x - k, z), (-x + k, z), (-x, z - k), (-x, -z + k)].iter().map(|&(a, b)| c + DVec2::new(a, b)).collect()
}

/// A course round an outline from `y[0]` to `y[1]`, standing `d` out, mitred by overlap at the
/// corners whatever their angle.
fn band(m: &mut BuildingModel, kit: &mut Kit, p: &[DVec2], y: [f64; 2], d: f64, stuff: Stuff) {
    let n = p.len();
    let way = |i: usize| (p[(i + 1) % n] - p[i % n]).normalize_or(DVec2::X);
    let ext = |i: usize| {
        let (a, b) = (way((i + n - 1) % n), way(i));
        d * (a.perp_dot(b).atan2(a.dot(b)) * 0.5).tan().clamp(-1.0, 1.0)
    };
    for e in 0..n {
        let f = EdgeFrame::new(p[e], p[(e + 1) % n]);
        kit.slab_in(m, &f, [-ext(e), f.len + ext((e + 1) % n)], y, [-0.1, d], stuff);
    }
}

/// A hollow roof over a convex outline: rings of plates, each ring `(share of the outline, height
/// above y)`, standing on one another. Pyramids, mansards, domes and stepped crowns.
fn crown(m: &mut BuildingModel, p: &[DVec2], y: f64, rings: &[(f64, f64)], stuff: Stuff, most: f64) {
    let n = p.len();
    let c = p.iter().sum::<DVec2>() / n as f64;
    let wide = p.iter().map(|q| q.distance(c)).fold(0.0, f64::max);
    let at = |q: DVec2, k: f64, h: f64| {
        let v = c + (q - c) * k;
        DVec3::new(v.x, y + h, v.y)
    };
    let inner = |k: f64| (k - 0.14 / wide).max(0.0);
    for w in rings.windows(2) {
        let ((k0, h0), (k1, h1)) = (w[0], w[1]);
        for e in 0..n {
            let (a, b) = (p[e], p[(e + 1) % n]);
            let parts = ((a.distance(b) * k0.max(k1) / most).ceil() as usize).max(1);
            for i in 0..parts {
                let (qa, qb) = (a.lerp(b, i as f64 / parts as f64), a.lerp(b, (i + 1) as f64 / parts as f64));
                let v = [at(qa, k0, h0), at(qb, k0, h0), at(qb, k1, h1), at(qa, k1, h1), at(qa, inner(k0), h0), at(qb, inner(k0), h0), at(qb, inner(k1), h1), at(qa, inner(k1), h1)];
                m.once(hexa(&v), stuff);
            }
        }
    }
    if let Some(&(k, h)) = rings.last()
        && k * wide > 0.3
    {
        let q: Vec<DVec2> = p.iter().map(|q| c + (*q - c) * k).collect();
        m.once(crate::skyline_kit::extrude(&q, y + h - 0.05, y + h + 0.2), stuff);
    }
}

/// A closed solid with eight corners: 0..4 its outer face, 4..8 the inner one behind it.
fn hexa(v: &[DVec3; 8]) -> PieceMesh {
    let mid = v.iter().sum::<DVec3>() / 8.0;
    let mut me = Mesher::default();
    for q in [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [3, 2, 6, 7], [0, 3, 7, 4], [1, 2, 6, 5]] {
        let mut f = q.map(|i| v[i]);
        let n = (f[2] - f[0]).cross(f[3] - f[1]);
        if n.length_squared() < 1e-9 {
            continue;
        }
        if n.dot((f[0] + f[1] + f[2] + f[3]) * 0.25 - mid) < 0.0 {
            f.reverse();
        }
        me.face(&f, 0.5);
    }
    me.done()
}

/// A closed solid between two outlines of as many corners.
fn loft(p: &[DVec2], y0: f64, q: &[DVec2], y1: impl Fn(DVec2) -> f64) -> PieceMesh {
    let n = p.len();
    let lo: Vec<DVec3> = p.iter().map(|v| DVec3::new(v.x, y0, v.y)).collect();
    let hi: Vec<DVec3> = q.iter().map(|v| DVec3::new(v.x, y1(*v), v.y)).collect();
    let mut me = Mesher::default();
    for i in 0..n {
        let j = (i + 1) % n;
        // twisted sides are two triangles
        me.face(&[lo[i], hi[i], hi[j]], 0.5);
        me.face(&[lo[i], hi[j], lo[j]], 0.5);
    }
    me.face(&lo, 0.5);
    let up: Vec<DVec3> = hi.iter().rev().copied().collect();
    me.face(&up, 0.5);
    me.done()
}

/// What stands on a building's roof.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Top {
    Flat,
    Pyramid,
    Mansard,
    Dome,
    /// Smaller and smaller storeys, and a mast.
    Steps,
    Spire,
}

/// Lays a building and all that stands on it.
pub fn street_tower(m: &mut BuildingModel, kit: &mut Kit, t: &StreetTower) -> TowerFacts {
    let r = |k| unit(t.seed, k);
    let far = t.detail == Detail::Far;
    // what narrows or turns has no frame of its own yet
    let kind = if t.kind == TowerKind::Tapered && t.detail == Detail::Whole { TowerKind::GlassSlab } else { t.kind };
    let l = look(kind, &r);
    let n = t.floors.max(2);
    let lv: Vec<f64> = (0..=n).map(|i| if i == 0 { 0.0 } else { GROUND + STOREY * (i - 1) as f64 }).collect();
    let (c, h) = (t.centre, t.half);
    if kind == TowerKind::Tapered {
        return tapered(m, kit, t, &l, &lv);
    }
    let mut tiers: Vec<Tier> = Vec::new();
    let mut tier = |outline: Vec<DVec2>, a: usize, b: usize| {
        if b > a {
            tiers.push(Tier { outline, floors: [a, b] });
        }
    };
    let share = |f: f64| ((n as f64 * f).round() as usize).clamp(1, n);
    let mut top = Top::Flat;
    match kind {
        TowerKind::Brownstone | TowerKind::Tenement | TowerKind::Loft => tier(rect(c, h), 0, n),
        TowerKind::Apartments => {
            // two or three wings on a common base, with courts for light between them
            let base = share(0.12 + 0.15 * r(10));
            tier(rect(c, h), 0, base);
            let along = if h.x >= h.y { DVec2::X } else { DVec2::Y };
            let (len, wings) = (h.dot(along), if h.dot(along) > 24.0 { 3 } else { 2 });
            let court = 5.0 + 2.0 * r(11);
            let w = (2.0 * len - court * (wings - 1) as f64) / wings as f64;
            if w < 7.0 {
                tier(rect(c, h), base, n);
            } else {
                for i in 0..wings {
                    let off = -len + w * 0.5 + i as f64 * (w + court);
                    let less = if r(12 + i as u32) < 0.4 { 1 + (r(16 + i as u32) * 2.0) as usize } else { 0 };
                    tier(rect(c + along * off, along * w * 0.5 + (h - along * len)), base, (n - less).max(base + 1));
                }
            }
        }
        TowerKind::WeddingCake => {
            let steps = if n < 12 { 1 } else { 2 + (r(10) * 3.0) as usize };
            let (mut lo, mut hi, mut a) = (c - h, c + h, 0);
            for s in 0..=steps {
                let b = if s == steps { n } else { share(0.42 + 0.5 * (s as f64 + 0.5 * r(20 + s as u32)) / steps as f64).max(a + 1) };
                tier(rect((lo + hi) * 0.5, (hi - lo) * 0.5), a, b.min(n));
                a = b.min(n);
                // back from the street on some sides more than on others
                let k = |i: u32| if r(30 + 4 * s as u32 + i) < 0.3 { 0.0 } else { 1.5 + 3.5 * r(60 + 4 * s as u32 + i) };
                let (nl, nh) = (lo + DVec2::new(k(0), k(1)), hi - DVec2::new(k(2), k(3)));
                if (nh - nl).min_element() > 10.0 {
                    (lo, hi) = (nl, nh);
                }
            }
            top = if r(44) < 0.2 { Top::Pyramid } else { Top::Flat };
        }
        TowerKind::Deco => {
            let k = (h.min_element() * 0.16).clamp(1.0, 2.6);
            let slim = (h * DVec2::new(0.62 + 0.16 * r(11), 0.66 + 0.16 * r(12))).max(DVec2::splat(7.0)).min(h);
            let (a, b) = (share(0.18 + 0.12 * r(13)), share(0.72 + 0.1 * r(14)));
            tier(rect(c, h), 0, a);
            tier(notched(c, slim, k), a, b.max(a));
            tier(notched(c, (slim - DVec2::splat(k)).max(DVec2::splat(5.5)), k), b.max(a), n);
            top = if r(44) < 0.55 { Top::Steps } else { Top::Spire };
        }
        TowerKind::Classical => {
            let slim = if h.min_element() > 14.0 && n > 16 { h * 0.68 } else { h };
            let a = if slim == h { 0 } else { share(0.3) };
            tier(rect(c, h), 0, a);
            tier(rect(c, slim), a, n);
            top = match (r(44) * 4.0) as u32 {
                0 => Top::Pyramid,
                1 => Top::Dome,
                _ => Top::Mansard,
            };
        }
        TowerKind::GlassSlab | TowerKind::Ribbon => {
            let podium = if n > 14 { 2 + (r(10) * 3.0) as usize } else { 0 };
            let x = if h.x >= h.y { DVec2::new(0.86, 0.62 + 0.2 * r(11)) } else { DVec2::new(0.62 + 0.2 * r(11), 0.86) };
            let s = if podium > 0 { (h * x).max(DVec2::splat(7.0)).min(h) } else { h };
            tier(rect(c, h), 0, podium);
            let off = (h - s) * DVec2::new(r(12) * 2.0 - 1.0, r(13) * 2.0 - 1.0);
            let soft = kind == TowerKind::Ribbon && r(14) < 0.5;
            tier(if soft { cut(c + off, s, 2.5) } else { rect(c + off, s) }, podium, n);
        }
        TowerKind::Concrete => {
            let s = if n > 12 { h * (0.75 + 0.2 * r(10)) } else { h };
            tier(rect(c, s), 0, n);
        }
        TowerKind::Postmodern => {
            let k = h.min_element() * (0.2 + 0.18 * r(10));
            let (a, b) = (share(0.12), share(0.8));
            tier(rect(c, h), 0, a);
            tier(cut(c, h * 0.86, k), a, b.max(a));
            tier(cut(c, h * 0.68, k * 0.8), b.max(a), n);
            top = if r(44) < 0.6 { Top::Pyramid } else { Top::Steps };
        }
        TowerKind::Round => {
            let a = if n > 14 { 2 } else { 0 };
            tier(rect(c, h), 0, a);
            let e = if r(10) < 0.5 { DVec2::splat(h.min_element()) } else { h };
            tier(round(c, e * 0.94, 24), a, n);
        }
        TowerKind::Pencil => {
            let s = DVec2::splat((6.5 + 2.5 * r(10)).min(h.min_element()));
            tier(rect(c, h * 0.9), 0, 3.min(n));
            tier(rect(c, s), 3.min(n), n);
        }
        TowerKind::Tapered => {}
    }
    let coping = if l.trim == Stuff::Aluminium { Stuff::Steel } else { l.trim };
    let old_tint = m.tint;
    let old_bears = m.bears;
    m.bears = false;
    dress(m, kit, t, kind, &l, &tiers, &lv, top);
    m.bears = old_bears;
    let facts = if far {
        lay_tiers_far(m, kit, &tiers, &lv, l.wall, 10.0 * f32::from(l.pattern as u8) + l.colour, coping)
    } else {
        let b = bays(&l);
        let shop = Bays { window_w: 3.0, window_h: 3.3, sill: 0.45, bay: 3.8, lights: 2, rows: 1, end: 0.5, pier: if l.wall == Stuff::Glass { Stuff::Granite } else { l.wall }, pier_tint: if l.wall == Stuff::Glass { 1.0 } else { l.colour }, reveal: 0.2, ..b };
        let top_bays = Bays { spandrel: l.trim, pier: l.trim, pier_tint: l.trim_colour, spandrel_tint: l.trim_colour, ..b };
        let crowned = kind == TowerKind::Classical;
        let style = move |fl: usize, _: usize, _: &Tier| Floor::Bays(if fl == 0 { shop } else if crowned && fl + 3 > n { top_bays } else { b });
        // whole towers are built of their real pieces so they can come down: a steel frame, tile
        // walls round the lifts of the older ones, a concrete core in the later ones
        let given = kit.frame;
        if given.is_none() && t.detail == Detail::Whole {
            let new = matches!(kind, TowerKind::GlassSlab | TowerKind::Concrete | TowerKind::Postmodern | TowerKind::Round | TowerKind::Pencil);
            kit.frame = Some(Frame {
                core: if new { Stuff::Concrete } else { Stuff::Terracotta },
                core_bears: new,
                grid: DVec2::splat(7.0 + r(7) * 2.0),
                origin: c,
                column_max: 0.35 + 0.015 * n as f64,
                ..Frame::default()
            });
        }
        m.tint = 0.0;
        let facts = lay_tiers(m, kit, &tiers, &lv, &style, coping);
        kit.frame = given;
        facts
    };
    m.tint = old_tint;
    facts
}

/// Glass that narrows, turns, or grows cut corners as it rises, and ends in a slanting top.
fn tapered(m: &mut BuildingModel, kit: &mut Kit, t: &StreetTower, l: &Look, lv: &[f64]) -> TowerFacts {
    let r = |k| unit(t.seed, k);
    let (c, n) = (t.centre, t.floors.max(2));
    let base = t.half.min(DVec2::splat(t.half.min_element() * 1.5)) * 0.95;
    let (less, twist, slant) = match (r(10) * 3.0) as u32 {
        0 => (0.45 + 0.2 * r(11), 0.0, 0.0),
        1 => (0.8, 0.5 + 0.7 * r(12), 0.0),
        _ => (0.85, 0.0, 0.9),
    };
    let high = lv[n];
    let at = |f: f64| -> Vec<DVec2> {
        let half = base * (1.0 + (less - 1.0) * f);
        let q = cut(DVec2::ZERO, half, half.min_element() * (0.04 + 0.5 * f * r(13)).clamp(0.02, 0.6));
        let turn = DVec2::from_angle(twist * f);
        q.iter().map(|p| c + turn.rotate(*p)).collect()
    };
    let old = m.tint;
    let steps = if twist > 0.0 { 14 } else { 3 };
    m.tint = 10.0 * (1.0 + Pattern::Curtain as u8 as f32) + l.colour;
    for i in 0..steps {
        let (f0, f1) = (i as f64 / steps as f64, (i + 1) as f64 / steps as f64);
        let last = i + 1 == steps;
        let q = at(f1);
        let rise = |p: DVec2| high * f1 + if last { slant * (p.x - c.x + base.x) * 0.9 } else { 0.0 };
        m.once(loft(&at(f0), high * f0, &q, rise), l.wall);
    }
    m.tint = 0.0;
    if slant == 0.0 {
        let q = at(1.0);
        band(m, kit, &q, [high - 0.1, high + 2.4], 0.1, Stuff::Aluminium);
        plant(m, c, base * less * 0.6, high, t.seed, false);
        if r(14) < 0.4 {
            mast(m, c, high, 18.0 + 30.0 * r(15));
        }
    }
    m.tint = old;
    TowerFacts { floors: n, top_floor: lv[n - 1], ..TowerFacts::default() }
}

fn mast(m: &mut BuildingModel, c: DVec2, y: f64, h: f64) {
    let at = DVec3::new(c.x, y, c.y);
    let w = (h * 0.03).clamp(0.25, 0.9);
    m.once(crate::building_trim::lathe(&[DVec2::new(0.0, 0.0), DVec2::new(w, 0.0), DVec2::new(w * 0.8, h * 0.4), DVec2::new(w * 0.45, h * 0.42), DVec2::new(w * 0.2, h), DVec2::new(0.0, h)], at, 8), Stuff::Stainless);
}

/// Boxes, fans and stair heads of a flat roof within `half` round `c`; `old` roofs have timber
/// water tanks.
fn plant(m: &mut BuildingModel, c: DVec2, half: DVec2, y: f64, seed: u32, old: bool) {
    let r = |k| unit(seed, k);
    if half.min_element() < 1.8 {
        return;
    }
    // the lift house, set to one side
    let ph = half * DVec2::new(0.28 + 0.3 * r(140), 0.28 + 0.3 * r(141));
    let off = (half - ph) * DVec2::new(r(142) * 1.6 - 0.8, r(143) * 1.6 - 0.8);
    let hc = c + off;
    let tall = 2.8 + 3.2 * r(144);
    let tint = m.tint;
    m.tint = (r(145) * 3.0).floor() as f32;
    m.block(DVec3::new(hc.x - ph.x, y, hc.y - ph.y), DVec3::new(hc.x + ph.x, y + tall, hc.y + ph.y), 0.05, if old { Stuff::Brick } else { Stuff::Concrete });
    m.tint = 0.0;
    let free = |p: DVec2, k: f64| (p - hc).abs().cmpgt(ph + DVec2::splat(k + 0.2)).any() && (p - c).abs().cmple(half - DVec2::splat(k)).all();
    let tanks = if old && half.min_element() > 4.0 { 1 + (r(146) * 2.2) as u32 } else { 0 };
    for i in 0..tanks {
        let p = c + (half - DVec2::splat(2.2)).max(DVec2::ZERO) * DVec2::new(r(150 + i) * 2.0 - 1.0, r(155 + i) * 2.0 - 1.0);
        if !free(p, 2.0) {
            continue;
        }
        let at = DVec3::new(p.x, y, p.y);
        for (dx, dz) in [(-1.1, -1.1), (1.1, -1.1), (1.1, 1.1), (-1.1, 1.1)] {
            m.once(crate::building_trim::tube(&[at + DVec3::new(dx, 0.0, dz), at + DVec3::new(dx, 3.2, dz)], 0.09, 6), Stuff::PaintedSteel);
        }
        m.once(crate::building_trim::lathe(&[DVec2::new(0.0, 3.2), DVec2::new(1.9, 3.2), DVec2::new(1.75, 6.8), DVec2::new(1.9, 6.9), DVec2::new(0.0, 8.4)], at, 14), Stuff::Timber);
    }
    let boxes = (half.x * half.y * 0.05).clamp(1.0, 9.0) as u32;
    for i in 0..boxes {
        let p = c + half * DVec2::new(r(160 + i) * 1.8 - 0.9, r(175 + i) * 1.8 - 0.9);
        let s = DVec3::new(0.6 + 1.3 * r(190 + i), 0.9 + 1.6 * r(205 + i), 0.6 + 0.9 * r(220 + i));
        if free(p, s.x.max(s.z)) {
            m.block(DVec3::new(p.x - s.x, y, p.y - s.z), DVec3::new(p.x + s.x, y + s.y, p.y + s.z), 0.03, Stuff::Aluminium);
        }
    }
    m.tint = tint;
}

/// Courses, cornices, piers, fire escapes and roofs.
#[allow(clippy::too_many_arguments)]
fn dress(m: &mut BuildingModel, kit: &mut Kit, t: &StreetTower, kind: TowerKind, l: &Look, tiers: &[Tier], lv: &[f64], top: Top) {
    let r = |k| unit(t.seed, k);
    let far = t.detail == Detail::Far;
    let n = t.floors.max(2);
    let old = matches!(kind, TowerKind::Brownstone | TowerKind::Tenement | TowerKind::Loft | TowerKind::Apartments | TowerKind::WeddingCake | TowerKind::Classical | TowerKind::Deco);
    m.tint = l.trim_colour;
    for (i, tier) in tiers.iter().enumerate() {
        let [f0, f1] = tier.floors;
        let y = lv[f1];
        m.storey = (f1 - 1) as u16;
        if old && kind != TowerKind::Deco {
            // frieze, corona and cap; deepest on small old houses and at the very top
            let out = match kind {
                TowerKind::WeddingCake => 0.28,
                TowerKind::Apartments => 0.4,
                _ => 0.65 + 0.4 * r(70),
            } * if f1 == n { 1.0 } else { 0.7 };
            band(m, kit, &tier.outline, [y - 1.2, y - 0.6], out * 0.25, l.trim);
            band(m, kit, &tier.outline, [y - 0.6, y - 0.2], out, l.trim);
            band(m, kit, &tier.outline, [y - 0.2, y + 0.12], out * 0.85, l.trim);
        } else {
            band(m, kit, &tier.outline, [y - 0.3, y + 1.15], 0.13, l.trim);
        }
        if f0 == 0 && old {
            m.storey = 0;
            band(m, kit, &tier.outline, [lv[1] - 0.5, lv[1]], 0.25, l.trim);
            if n > 12 && f1 > 4 && kind != TowerKind::Deco {
                m.storey = 3;
                band(m, kit, &tier.outline, [lv[4] - 0.3, lv[4]], 0.2, l.trim);
            }
        }
        // piers and fins that stand out from the wall and throw shadows
        let fins = match (kind, l.pattern) {
            (TowerKind::Deco, _) => Some((5.2, 0.55, 0.34, l.wall, l.colour)),
            (TowerKind::GlassSlab, _) if r(71) < 0.6 => Some((3.0, 0.14, 0.3, Stuff::Aluminium, 0.0)),
            (TowerKind::Concrete, Pattern::Slits) => Some((6.0, 0.7, 0.5, l.wall, l.colour)),
            _ => None,
        };
        let high = tier.outline.len() < 13;
        if let Some((pitch, wide, out, stuff, colour)) = fins.filter(|_| high) {
            m.tint = colour;
            for e in 0..tier.outline.len() {
                let f = EdgeFrame::new(tier.outline[e], tier.outline[(e + 1) % tier.outline.len()]);
                // the renderer's patterns start from the world's middle
                let zero = if far { -f.a.dot(f.along) } else { f.len * 0.5 };
                let first = ((0.4 - zero) / pitch).ceil() as i64;
                let last = ((f.len - 0.4 - zero) / pitch).floor() as i64;
                for k in first..=last {
                    let u = zero + k as f64 * pitch;
                    let step = if far { f1 - f0 } else { 2 };
                    let mut a = f0.max(1);
                    while a < f1 {
                        let b = (a + step).min(f1);
                        m.storey = a as u16;
                        let rise = if b == f1 && kind == TowerKind::Deco { 1.6 } else { -0.3 };
                        kit.slab_in(m, &f, [u - wide * 0.5, u + wide * 0.5], [lv[a], lv[b] + rise], [0.0, out], stuff);
                        a = b;
                    }
                }
            }
            m.tint = l.trim_colour;
        }
        // roofs of lower tiers carry a little too
        let half = tier.outline.iter().fold((DVec2::MAX, DVec2::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
        let (mid, half) = ((half.0 + half.1) * 0.5, (half.1 - half.0) * 0.5);
        m.storey = (f1 - 1) as u16;
        let highest = tiers.iter().all(|o| o.floors[1] <= f0.max(f1)) && !tiers.iter().skip(i + 1).any(|o| o.floors[0] >= f1);
        if !highest && kind != TowerKind::Apartments {
            continue;
        }
        if kind == TowerKind::Apartments && f1 + 4 < n {
            continue;
        }
        let green = r(72) < 0.4;
        match top {
            Top::Flat => plant(m, mid, half - DVec2::splat(1.2), y, t.seed.wrapping_add(i as u32), old),
            Top::Pyramid | Top::Mansard | Top::Dome => {
                m.tint = if green { 0.0 } else { 1.0 };
                let stuff = if kind == TowerKind::Postmodern && !green { l.trim } else if green { Stuff::Verdigris } else { Stuff::Slate };
                if stuff == l.trim {
                    m.tint = l.trim_colour;
                }
                let p = grow(&tier.outline, -0.8);
                let size = half.min_element();
                let rings: Vec<(f64, f64)> = match top {
                    Top::Mansard => vec![(1.0, 0.0), (0.88, 3.4), (0.80, 6.4), (0.5, 7.6)],
                    Top::Dome => (0..=8).map(|k| (f64::from(k) / 8.0 * 1.45).sin_cos()).map(|(s, c)| (c.max(0.08), s * size * 0.95)).collect(),
                    _ => {
                        let high = size * (0.9 + 1.3 * r(73));
                        (0..=4).map(|k| f64::from(k) / 4.0).map(|f| (1.0 - 0.93 * f, high * f)).collect()
                    }
                };
                m.bears = true;
                crown(m, &p, y, &rings, stuff, if far { 1e3 } else { 6.0 });
                m.bears = false;
                if top != Top::Mansard && far {
                    mast(m, mid, y + rings.last().map_or(0.0, |k| k.1), 5.0 + 5.0 * r(74));
                }
            }
            Top::Steps | Top::Spire => {
                m.tint = l.colour;
                let p = grow(&tier.outline, -1.4);
                let (mut k, mut h) = (1.0, 0.0);
                let mut rings = vec![(1.0, 0.0)];
                let thin = if top == Top::Spire { 0.6 } else { 0.76 };
                for i in 0..if top == Top::Spire { 5 } else { 3 } {
                    h += 3.2 + 1.5 * r(75 + i);
                    rings.push((k * 0.985, h));
                    k *= thin;
                    rings.push((k, h + 0.15));
                }
                m.bears = true;
                crown(m, &p, y, &rings, l.wall, if far { 1e3 } else { 6.0 });
                m.bears = false;
                if far {
                    mast(m, mid, y + h, if top == Top::Spire { 16.0 + 14.0 * r(76) } else { 4.0 + 8.0 * r(76) });
                }
            }
        }
    }
    if kind == TowerKind::Tenement {
        // the fire escape down the street side: gratings with rails, and a stair from each to the next
        m.tint = 0.0;
        let p = &tiers[0].outline;
        for e in [0, 2] {
            let f = EdgeFrame::new(p[e], p[(e + 1) % p.len()]);
            let mid = f.len * (0.35 + 0.3 * r(77));
            let w = (f.len * 0.3).min(2.4);
            for fl in 1..n {
                m.storey = fl as u16;
                let y = lv[fl] + 0.75;
                kit.slab_in(m, &f, [mid - w, mid + w], [y - 0.06, y], [0.0, 1.05], Stuff::CastIron);
                for (a, b) in [(0.5, 0.54), (0.96, 1.0)] {
                    kit.slab_in(m, &f, [mid - w, mid + w], [y + a, y + b], [1.0, 1.05], Stuff::CastIron);
                }
                for k in 0..=if far { 1 } else { 8 } {
                    let u = mid - w + 2.0 * w * f64::from(k) / if far { 1.0 } else { 8.0 };
                    kit.slab_in(m, &f, [u - 0.015, u + 0.015], [y - 0.05, y + 1.0], [1.0, 1.04], Stuff::CastIron);
                }
                if fl + 1 < n {
                    let (a, b) = (f.at(mid - w * 0.7, y, 0.7), f.at(mid + w * 0.6, y + STOREY - 0.05, 0.7));
                    let side = DVec3::new(f.out.x, 0.0, f.out.y) * 0.28;
                    let up = DVec3::Y * 0.12;
                    m.once(hexa(&[a - side, b - side, b - side + up, a - side + up, a + side, b + side, b + side + up, a + side + up]), Stuff::CastIron);
                }
            }
        }
    }
    m.storey = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lay(kind: TowerKind, floors: usize, seed: u32, detail: Detail) -> (BuildingModel, TowerFacts) {
        let mut m = BuildingModel::default();
        let half = if kind == TowerKind::Brownstone { DVec2::new(3.4, 9.0) } else { DVec2::new(14.0 + f64::from(seed), 11.0) };
        let f = street_tower(&mut m, &mut Kit::default(), &StreetTower { centre: DVec2::new(10.0, -5.0), half, floors, seed, detail, kind });
        (m, f)
    }

    #[test]
    fn every_kind_can_be_demolished() {
        for kind in TowerKind::ALL {
            for seed in 0..3 {
                let floors = match kind {
                    TowerKind::Brownstone => 4,
                    TowerKind::Tenement => 6,
                    TowerKind::Loft => 9,
                    _ => 13 + seed as usize * 6,
                };
                let (m, _) = lay(kind, floors, seed, Detail::Whole);
                let f = crate::demolish::Findings::of(&m);
                assert!(f.faults().is_empty(), "{kind:?} seed {seed}: {:?}", f.faults());
                assert!(m.pieces.iter().all(|p| (p.storey as usize) < m.storeys.len()));
            }
        }
    }

    #[test]
    fn far_towers_are_few_pieces_and_say_which_windows_they_have() {
        let mut tints = std::collections::BTreeSet::new();
        for kind in TowerKind::ALL {
            let small = matches!(kind, TowerKind::Brownstone | TowerKind::Tenement);
            let (m, _) = lay(kind, if small { 7 } else { 30 }, 2, Detail::Far);
            assert!(m.pieces.len() < 700, "{kind:?}: {} pieces", m.pieces.len());
            tints.extend(m.pieces.iter().filter(|p| p.tint >= 9.5).map(|p| (p.tint / 10.0) as u32));
        }
        assert!(tints.len() >= 5, "{tints:?}");
    }

    #[test]
    fn a_tower_counts_its_windows() {
        let (m, f) = lay(TowerKind::WeddingCake, 20, 3, Detail::Walls);
        assert_eq!(f.floors, 20);
        assert!(f.windows > 20 * 20, "{}", f.windows);
        assert!(m.shapes.len() < 250, "{} shapes", m.shapes.len());
    }
}
