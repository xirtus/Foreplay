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
//! Walls are modelled bay by bay, see [`crate::facade`]: no window is drawn on.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::soft_box;
use crate::facade::{
    Bay, Cut, HeadCut, PanelCut, PierCut, Role, WindowCut, air_handler, code, cornice, course,
    fire_escape, water_tank,
};
use crate::skyline_kit::{
    Bays, EdgeFrame, Floor, Frame, Kit, Mesher, Tier, TowerFacts, grow, lay_tiers, notched, rect,
};
use bevy_math::{DMat3, DVec2, DVec3};

/// How the windows of a wall are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    /// One sash window a bay.
    Single,
    /// Windows in pairs.
    Pairs,
    /// Bands of glass round the building.
    Ribbon,
    /// Piers from the street to the sky, dark panels between the windows.
    Piers,
    /// A deep grid with a large square pane in each field.
    Grid,
    /// Wide loft windows in three parts.
    Loft,
    /// All glass.
    Curtain,
    /// Tall slits between close-set columns.
    Slits,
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
            0..=7 => of(&[
                (Self::Tenement, 5.0),
                (Self::Loft, 3.0),
                (Self::Ribbon, 0.6),
            ]),
            8..=14 => of(&[
                (Self::Loft, 4.0),
                (Self::Apartments, if slim > 9.0 { 4.0 } else { 0.0 }),
                (Self::WeddingCake, 1.5),
                (Self::Ribbon, 1.2),
                (Self::Concrete, 0.8),
                (Self::Classical, 1.0),
            ]),
            15..=26 => of(&[
                (Self::WeddingCake, 4.0),
                (Self::Classical, 2.5),
                (Self::Deco, 1.5),
                (Self::GlassSlab, 2.0),
                (Self::Ribbon, 2.0),
                (Self::Concrete, 1.5),
                (Self::Round, 0.7),
                (Self::Postmodern, 1.0),
            ]),
            _ => of(&[
                (Self::Deco, 3.0),
                (Self::GlassSlab, 3.0),
                (Self::Postmodern, 2.5),
                (Self::Tapered, 2.5),
                (Self::Classical, 1.6),
                (Self::Concrete, 1.5),
                (Self::WeddingCake, 1.2),
                (Self::Round, 1.3),
                (Self::Pencil, 1.6),
                (Self::Ribbon, 0.8),
            ]),
        }
    }
}

/// How much of a building is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Detail {
    /// Modelled walls in tiles, one shape a bay, that get lighter with distance. Nothing inside:
    /// the renderer puts rooms behind the panes.
    Skin,
    /// Every pier, panel, window and pane its own piece on a real frame of columns, beams and
    /// slabs: it can be demolished.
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
    /// Sides that stand against a neighbour, one bit an edge in the order of [`rect`] (-z, +x,
    /// +z, -x): mostly blank wall.
    pub party: u8,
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

/// Height of a typical floor.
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
    let base = Look {
        wall: Stuff::Brick,
        colour: 3.0,
        trim: Stuff::Limestone,
        trim_colour: 0.0,
        pattern: Pattern::Single,
        glass: 0.0,
    };
    match kind {
        TowerKind::Brownstone if r(50) < 0.55 => Look {
            wall: Stuff::Limestone,
            colour: 4.0,
            trim_colour: 4.0,
            ..base
        },
        TowerKind::Brownstone => Look {
            colour: one(51, &[3.0, 4.0, 3.0, 0.0]),
            trim_colour: one(52, &[4.0, 0.0]),
            ..base
        },
        TowerKind::Tenement => Look {
            colour: one(51, &[3.0, 4.0, 5.0, 7.0, 6.0]),
            trim_colour: one(52, &[4.0, 0.0, 2.0]),
            ..base
        },
        TowerKind::Loft => {
            let iron = r(50) < 0.3;
            Look {
                wall: if iron { Stuff::Concrete } else { Stuff::Brick },
                colour: if iron {
                    one(51, &[1.0, 3.0])
                } else {
                    one(51, &[3.0, 5.0, 4.0, 6.0])
                },
                pattern: Pattern::Loft,
                ..base
            }
        }
        TowerKind::Apartments => Look {
            colour: one(51, &[3.0, 5.0, 6.0, 4.0, 7.0]),
            pattern: if r(50) < 0.6 {
                Pattern::Pairs
            } else {
                Pattern::Single
            },
            ..base
        },
        TowerKind::WeddingCake => Look {
            wall: if r(50) < 0.35 {
                Stuff::Limestone
            } else {
                Stuff::Brick
            },
            colour: if r(50) < 0.35 {
                one(51, &[0.0, 2.0, 0.0])
            } else {
                one(51, &[5.0, 3.0, 6.0, 7.0, 5.0])
            },
            pattern: if r(53) < 0.45 {
                Pattern::Pairs
            } else {
                Pattern::Single
            },
            ..base
        },
        TowerKind::Deco => Look {
            wall: if r(50) < 0.5 {
                Stuff::Limestone
            } else {
                Stuff::Brick
            },
            colour: if r(50) < 0.5 {
                one(51, &[0.0, 0.0, 3.0])
            } else {
                one(51, &[5.0, 7.0, 6.0, 2.0])
            },
            pattern: Pattern::Piers,
            ..base
        },
        TowerKind::Classical => Look {
            wall: Stuff::Limestone,
            colour: one(51, &[0.0, 2.0, 3.0]),
            pattern: if r(53) < 0.4 {
                Pattern::Pairs
            } else {
                Pattern::Single
            },
            ..base
        },
        TowerKind::GlassSlab => Look {
            wall: Stuff::Glass,
            colour: one(51, &[0.0, 1.0, 2.0, 3.0, 4.0]),
            trim: Stuff::Aluminium,
            pattern: Pattern::Curtain,
            glass: one(51, &[0.0, 1.0, 2.0, 3.0, 4.0]),
            ..base
        },
        TowerKind::Ribbon => Look {
            wall: if r(50) < 0.5 {
                Stuff::Concrete
            } else {
                Stuff::Brick
            },
            colour: if r(50) < 0.5 {
                one(51, &[3.0, 1.0, 2.0])
            } else {
                one(51, &[0.0, 6.0, 1.0])
            },
            trim: Stuff::Aluminium,
            pattern: Pattern::Ribbon,
            ..base
        },
        TowerKind::Concrete => Look {
            wall: Stuff::Concrete,
            colour: one(51, &[0.0, 2.0, 1.0, 1.0]),
            trim: Stuff::Concrete,
            pattern: if r(53) < 0.5 {
                Pattern::Grid
            } else {
                Pattern::Slits
            },
            ..base
        },
        TowerKind::Postmodern => Look {
            wall: Stuff::Granite,
            colour: one(51, &[2.0, 0.0, 3.0, 1.0]),
            trim: Stuff::Granite,
            pattern: if r(53) < 0.5 {
                Pattern::Grid
            } else {
                Pattern::Single
            },
            glass: 1.0,
            ..base
        },
        TowerKind::Round | TowerKind::Tapered => {
            let c = one(51, &[1.0, 3.0, 4.0, 0.0, 1.0]);
            Look {
                wall: Stuff::Glass,
                colour: c,
                trim: Stuff::Aluminium,
                pattern: Pattern::Curtain,
                glass: c,
                ..base
            }
        }
        TowerKind::Pencil => Look {
            wall: Stuff::Concrete,
            colour: one(51, &[3.0, 2.0]),
            trim: Stuff::Concrete,
            pattern: Pattern::Grid,
            ..base
        },
    }
}

/// The same layout of windows with every one a piece.
fn bays(l: &Look) -> Bays {
    let glass = Some(if l.glass > 0.0 {
        8.0 + 0.2 * (l.glass - 1.0)
    } else {
        0.0
    });
    let b = Bays {
        glass,
        pier: l.wall,
        spandrel: l.wall,
        pier_tint: l.colour,
        spandrel_tint: l.colour,
        reveal: 0.2,
        ..Bays::brick(2.1, 1.05, 1.9, 0.85)
    };
    match l.pattern {
        Pattern::Single => b,
        Pattern::Pairs => Bays {
            bay: 3.8,
            window_w: 2.1,
            lights: 2,
            ..b
        },
        Pattern::Ribbon => Bays {
            bay: 3.0,
            window_w: 2.94,
            window_h: 1.75,
            sill: 1.05,
            lights: 2,
            rows: 1,
            end: 0.35,
            reveal: 0.1,
            frame: Stuff::Aluminium,
            ..b
        },
        Pattern::Piers => Bays {
            bay: 2.6,
            window_w: 1.35,
            window_h: 2.0,
            sill: 0.8,
            spandrel: Stuff::Aluminium,
            spandrel_tint: 1.0,
            spandrel_out: -0.2,
            reveal: 0.32,
            end: 0.8,
            ..b
        },
        Pattern::Grid => Bays {
            bay: 3.0,
            window_w: 2.4,
            window_h: 2.8,
            sill: 0.5,
            lights: 1,
            rows: 1,
            depth: 0.6,
            reveal: 0.45,
            end: 0.3,
            frame: Stuff::Aluminium,
            ..b
        },
        Pattern::Loft => Bays {
            bay: 5.2,
            window_w: 4.4,
            window_h: 2.45,
            sill: 0.75,
            lights: 3,
            reveal: 0.22,
            ..b
        },
        Pattern::Curtain => Bays {
            bay: 3.0,
            window_w: 2.92,
            window_h: 2.6,
            sill: 0.95,
            depth: 0.25,
            reveal: 0.04,
            lights: 2,
            rows: 1,
            pier: Stuff::Aluminium,
            pier_tint: 0.0,
            spandrel: Stuff::Glass,
            spandrel_tint: 5.0,
            spandrel_out: -0.01,
            end: 0.06,
            frame: Stuff::Aluminium,
            glass,
            cut: None,
        },
        Pattern::Slits => Bays {
            bay: 1.5,
            window_w: 0.62,
            window_h: 3.0,
            sill: 0.3,
            rows: 1,
            depth: 0.7,
            reveal: 0.42,
            end: 0.45,
            ..b
        },
    }
}

/// A lens or circle with `n` sides, in kit order.
fn round(c: DVec2, half: DVec2, n: usize) -> Vec<DVec2> {
    (0..n)
        .map(|i| {
            let a =
                std::f64::consts::TAU * (i as f64 + 0.5) / n as f64 - std::f64::consts::FRAC_PI_2;
            c + DVec2::new(a.cos(), a.sin()) * half
        })
        .collect()
}

/// Rectangle with its corners cut off, in kit order.
fn cut(c: DVec2, half: DVec2, k: f64) -> Vec<DVec2> {
    let (x, z) = (half.x, half.y);
    [
        (-x + k, -z),
        (x - k, -z),
        (x, -z + k),
        (x, z - k),
        (x - k, z),
        (-x + k, z),
        (-x, z - k),
        (-x, -z + k),
    ]
    .iter()
    .map(|&(a, b)| c + DVec2::new(a, b))
    .collect()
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
        kit.slab_in(
            m,
            &f,
            [-ext(e), f.len + ext((e + 1) % n)],
            y,
            [-0.1, d],
            stuff,
        );
    }
}

/// A hollow roof over a convex outline: rings of plates, each ring `(share of the outline, height
/// above y)`, standing on one another. Pyramids, mansards, domes and stepped crowns.
fn crown(
    m: &mut BuildingModel,
    p: &[DVec2],
    y: f64,
    rings: &[(f64, f64)],
    stuff: Stuff,
    most: f64,
) {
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
                let (qa, qb) = (
                    a.lerp(b, i as f64 / parts as f64),
                    a.lerp(b, (i + 1) as f64 / parts as f64),
                );
                let v = [
                    at(qa, k0, h0),
                    at(qb, k0, h0),
                    at(qb, k1, h1),
                    at(qa, k1, h1),
                    at(qa, inner(k0), h0),
                    at(qb, inner(k0), h0),
                    at(qb, inner(k1), h1),
                    at(qa, inner(k1), h1),
                ];
                m.once(hexa(&v), stuff);
            }
        }
    }
    if let Some(&(k, h)) = rings.last()
        && k * wide > 0.3
    {
        let q: Vec<DVec2> = p.iter().map(|q| c + (*q - c) * k).collect();
        m.once(
            crate::skyline_kit::extrude(&q, y + h - 0.05, y + h + 0.2),
            stuff,
        );
    }
}

/// A closed solid with eight corners: 0..4 its outer face, 4..8 the inner one behind it.
fn hexa(v: &[DVec3; 8]) -> PieceMesh {
    let mid = v.iter().sum::<DVec3>() / 8.0;
    let mut me = Mesher::default();
    for q in [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [3, 2, 6, 7],
        [0, 3, 7, 4],
        [1, 2, 6, 5],
    ] {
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
    let far = t.detail != Detail::Whole;
    // what narrows or turns has no frame of its own yet
    let kind = if t.kind == TowerKind::Tapered && t.detail == Detail::Whole {
        TowerKind::GlassSlab
    } else {
        t.kind
    };
    let l = look(kind, &r);
    let n = t.floors.max(2);
    let lv: Vec<f64> = (0..=n)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                GROUND + STOREY * (i - 1) as f64
            }
        })
        .collect();
    let (c, h) = (t.centre, t.half);
    if kind == TowerKind::Tapered {
        return tapered(m, kit, t, &l, &lv);
    }
    let mut tiers: Vec<Tier> = Vec::new();
    let mut tier = |outline: Vec<DVec2>, a: usize, b: usize| {
        if b > a {
            tiers.push(Tier {
                outline,
                floors: [a, b],
            });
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
                    let less = if r(12 + i as u32) < 0.4 {
                        1 + (r(16 + i as u32) * 2.0) as usize
                    } else {
                        0
                    };
                    tier(
                        rect(c + along * off, along * w * 0.5 + (h - along * len)),
                        base,
                        (n - less).max(base + 1),
                    );
                }
            }
        }
        TowerKind::WeddingCake => {
            let steps = if n < 12 {
                1
            } else {
                2 + (r(10) * 3.0) as usize
            };
            let (mut lo, mut hi, mut a) = (c - h, c + h, 0);
            for s in 0..=steps {
                let b = if s == steps {
                    n
                } else {
                    share(0.42 + 0.5 * (s as f64 + 0.5 * r(20 + s as u32)) / steps as f64)
                        .max(a + 1)
                };
                tier(rect((lo + hi) * 0.5, (hi - lo) * 0.5), a, b.min(n));
                a = b.min(n);
                // back from the street on some sides more than on others
                let k = |i: u32| {
                    if r(30 + 4 * s as u32 + i) < 0.3 {
                        0.0
                    } else {
                        1.5 + 3.5 * r(60 + 4 * s as u32 + i)
                    }
                };
                let (nl, nh) = (lo + DVec2::new(k(0), k(1)), hi - DVec2::new(k(2), k(3)));
                if (nh - nl).min_element() > 10.0 {
                    (lo, hi) = (nl, nh);
                }
            }
            top = if r(44) < 0.2 { Top::Pyramid } else { Top::Flat };
        }
        TowerKind::Deco => {
            let k = (h.min_element() * 0.16).clamp(1.0, 2.6);
            let slim = (h * DVec2::new(0.62 + 0.16 * r(11), 0.66 + 0.16 * r(12)))
                .max(DVec2::splat(7.0))
                .min(h);
            let (a, b) = (share(0.18 + 0.12 * r(13)), share(0.72 + 0.1 * r(14)));
            tier(rect(c, h), 0, a);
            tier(notched(c, slim, k), a, b.max(a));
            // the crown is real floors too, each smaller than the last
            let up = if n > 24 { (n - b.max(a)) / 2 } else { 0 };
            let last = (slim - DVec2::splat(k)).max(DVec2::splat(5.5));
            tier(notched(c, last, k), b.max(a), n - up);
            if up >= 2 {
                tier(notched(c, last * 0.8, k * 0.8), n - up, n - up / 2);
                tier(notched(c, last * 0.6, k * 0.6), n - up / 2, n);
            }
            top = if r(44) < 0.55 { Top::Steps } else { Top::Spire };
        }
        TowerKind::Classical => {
            let slim = if h.min_element() > 14.0 && n > 16 {
                h * 0.68
            } else {
                h
            };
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
            let podium = if n > 14 {
                2 + (r(10) * 3.0) as usize
            } else {
                0
            };
            let x = if h.x >= h.y {
                DVec2::new(0.86, 0.62 + 0.2 * r(11))
            } else {
                DVec2::new(0.62 + 0.2 * r(11), 0.86)
            };
            let s = if podium > 0 {
                (h * x).max(DVec2::splat(7.0)).min(h)
            } else {
                h
            };
            tier(rect(c, h), 0, podium);
            let off = (h - s) * DVec2::new(r(12) * 2.0 - 1.0, r(13) * 2.0 - 1.0);
            let soft = kind == TowerKind::Ribbon && r(14) < 0.5;
            tier(
                if soft {
                    cut(c + off, s, 2.5)
                } else {
                    rect(c + off, s)
                },
                podium,
                n,
            );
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
            top = if r(44) < 0.6 {
                Top::Pyramid
            } else {
                Top::Steps
            };
        }
        TowerKind::Round => {
            let a = if n > 14 { 2 } else { 0 };
            tier(rect(c, h), 0, a);
            let e = if r(10) < 0.5 {
                DVec2::splat(h.min_element())
            } else {
                h
            };
            tier(round(c, e * 0.94, 24), a, n);
        }
        TowerKind::Pencil => {
            let s = DVec2::splat((6.5 + 2.5 * r(10)).min(h.min_element()));
            tier(rect(c, h * 0.9), 0, 3.min(n));
            tier(rect(c, s), 3.min(n), n);
        }
        TowerKind::Tapered => {}
    }
    let coping = if l.trim == Stuff::Aluminium {
        Stuff::Steel
    } else {
        l.trim
    };
    let old_tint = m.tint;
    let old_bears = m.bears;
    m.bears = false;
    dress(m, kit, t, kind, &l, &tiers, &lv, top);
    m.bears = old_bears;
    let skins = Skins::of(kind, &l, t, n);
    let facts = if far {
        tiled(m, kit, &tiers, &lv, &skins, &l, t.party)
    } else {
        let style = |fl: usize, _: usize, _: &Tier| Floor::Bays(skins.at(fl).bays);
        // whole towers are built of their real pieces so they can come down: a steel frame, tile
        // walls round the lifts of the older ones, a concrete core in the later ones
        let given = kit.frame;
        if given.is_none() {
            let new = matches!(
                kind,
                TowerKind::GlassSlab
                    | TowerKind::Concrete
                    | TowerKind::Postmodern
                    | TowerKind::Round
                    | TowerKind::Pencil
            );
            kit.frame = Some(Frame {
                core: if new {
                    Stuff::Concrete
                } else {
                    Stuff::Terracotta
                },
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

/// Glass that narrows, turns, or grows cut corners as it rises, floor by floor, and ends in a
/// screen of glass that may slant.
fn tapered(
    m: &mut BuildingModel,
    kit: &mut Kit,
    t: &StreetTower,
    l: &Look,
    lv: &[f64],
) -> TowerFacts {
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
        let q = cut(
            DVec2::ZERO,
            half,
            half.min_element() * (0.04 + 0.5 * f * r(13)).clamp(0.02, 0.6),
        );
        let turn = DVec2::from_angle(twist * f);
        q.iter().map(|p| c + turn.rotate(*p)).collect()
    };
    let old = m.tint;
    let skins = Skins::of(TowerKind::Tapered, l, t, n);
    let mut windows = 0;
    for fl in 0..n {
        m.storey = fl as u16;
        windows += ring(
            m,
            kit,
            &at(lv[fl] / high),
            [lv[fl], lv[fl + 1]],
            fl,
            &skins,
            0,
        );
    }
    m.tint = 0.0;
    let q = at(1.0);
    m.once(
        crate::skyline_kit::extrude(&grow(&q, -0.2), high - 0.3, high + 0.1),
        Stuff::Concrete,
    );
    if slant > 0.0 {
        // the glass runs on above the roof and is cut off on the slant
        let rise = |p: DVec2| 1.2 + slant * (p.x - c.x + base.x) * 0.9;
        m.tint = if l.glass > 0.0 {
            8.0 + 0.2 * f32::from((l.glass - 1.0) as u8)
        } else {
            5.0
        };
        let k = q.len();
        for e in 0..k {
            let f = EdgeFrame::new(q[e], q[(e + 1) % k]);
            let parts = (f.len / 1.5).ceil().max(1.0) as usize;
            for i in 0..parts {
                let u = [
                    f.len * i as f64 / parts as f64,
                    f.len * (i + 1) as f64 / parts as f64,
                ];
                let h = u.map(|u| rise(f.a + f.along * u));
                let v = |u: f64, y: f64, d: f64| f.at(u, high + y, d);
                let w = [u[0] + 0.03, u[1] - 0.03];
                m.once(
                    hexa(&[
                        v(w[0], 0.0, 0.0),
                        v(w[1], 0.0, 0.0),
                        v(w[1], h[1], 0.0),
                        v(w[0], h[0], 0.0),
                        v(w[0], 0.0, -0.03),
                        v(w[1], 0.0, -0.03),
                        v(w[1], h[1], -0.03),
                        v(w[0], h[0], -0.03),
                    ]),
                    Stuff::Glass,
                );
                let tint = m.tint;
                m.tint = 0.0;
                kit.slab_in(
                    m,
                    &f,
                    [u[0] - 0.03, u[0] + 0.03],
                    [high, high + h[0] + 0.1],
                    [-0.35, 0.12],
                    Stuff::Aluminium,
                );
                m.tint = tint;
            }
        }
    } else {
        band(m, kit, &q, [high - 0.1, high + 2.4], 0.1, Stuff::Aluminium);
        plant(m, kit, c, base * less * 0.6, high, t.seed, false);
        if r(14) < 0.4 {
            mast(m, c, high, 18.0 + 30.0 * r(15));
        }
    }
    m.tint = old;
    TowerFacts {
        floors: n,
        windows,
        top_floor: lv[n - 1],
        ..TowerFacts::default()
    }
}

/// The walls of a building: which bay goes where. A building has a foot, a shaft and a head, each
/// with windows of its own, and small differences from bay to bay.
struct Skins {
    foot: Skin,
    /// Floors over the street in the stone of the foot.
    second: Skin,
    shaft: Skin,
    head: Skin,
    /// Where the second and the head begin and end.
    second_to: usize,
    head_from: usize,
    seed: u32,
    /// Share of windows that stand open, and that hold an air conditioner.
    open: f64,
    cooler: f64,
    awning: f64,
    door: Skin,
    quoins: bool,
    /// Floors up to which a neighbour hides the side walls.
    party_to: usize,
}

#[derive(Clone, Copy, Debug)]
struct Skin {
    bays: Bays,
    /// Stuffs and colours in one number, see [`crate::facade::code`].
    code: f32,
}

impl Skins {
    fn of(kind: TowerKind, l: &Look, t: &StreetTower, n: usize) -> Self {
        use TowerKind as K;
        let r = |k| unit(t.seed, k);
        let b = bays(l);
        let own = cut_of(kind, l, &r);
        let metal = matches!(l.pattern, Pattern::Piers | Pattern::Curtain);
        let (trim, trim_colour) = if l.pattern == Pattern::Ribbon {
            (l.wall, l.colour)
        } else {
            (l.trim, l.trim_colour)
        };
        let glass = l.glass + if metal { 5.0 } else { 0.0 };
        let made = |bays: Bays, cut: Cut, wall: Stuff, colour: f32| Skin {
            bays: Bays {
                cut: Some((cut, trim, trim_colour)),
                ..bays
            },
            code: code(wall, colour, trim, trim_colour, glass),
        };
        let shaft = made(b, own, l.wall, l.colour);
        let old = matches!(
            kind,
            K::Brownstone
                | K::Tenement
                | K::Loft
                | K::Apartments
                | K::WeddingCake
                | K::Classical
                | K::Deco
        );
        let (stone, stone_colour) = match (kind, l.wall) {
            (_, Stuff::Glass) => (Stuff::Granite, 1.0),
            (_, Stuff::Brick) if old => (l.trim, l.trim_colour),
            _ => (l.wall, l.colour),
        };
        let shop = Bays {
            window_w: 3.1,
            window_h: 3.35,
            sill: 0.42,
            bay: 3.8,
            lights: 2,
            rows: 1,
            end: b.end.max(0.4),
            depth: 0.5,
            reveal: 0.32,
            spandrel_out: 0.0,
            frame: Stuff::PaintedSteel,
            ..b
        };
        let mut foot = made(
            shop,
            Cut {
                pier: if old && kind != K::Tenement {
                    PierCut::Fluted
                } else {
                    PierCut::Plain
                },
                panel: PanelCut::Coffer,
                head: HeadCut::None,
                window: WindowCut::Shop,
                sill: false,
            },
            stone,
            stone_colour,
        );
        let door = made(
            Bays {
                sill: 0.05,
                window_h: 3.7,
                ..shop
            },
            Cut {
                window: WindowCut::Door,
                sill: false,
                head: HeadCut::None,
                panel: PanelCut::Coffer,
                ..own
            },
            stone,
            stone_colour,
        );
        let mut second = shaft;
        let mut head = shaft;
        let (mut second_to, mut head_from) = (1, n);
        let tall = Bays {
            window_h: b.window_h.min(1.75),
            ..b
        };
        match kind {
            // rooms, not shops, behind a stoop
            K::Brownstone => {
                foot = made(
                    Bays {
                        sill: 1.0,
                        window_h: 2.5,
                        end: b.end,
                        ..b
                    },
                    Cut {
                        head: HeadCut::Hood,
                        ..own
                    },
                    stone,
                    stone_colour,
                )
            }
            K::Classical | K::Apartments | K::WeddingCake if n > 8 => {
                second_to = 3;
                second = made(
                    b,
                    Cut {
                        pier: PierCut::Plain,
                        head: HeadCut::Hood,
                        panel: PanelCut::Coffer,
                        ..own
                    },
                    stone,
                    stone_colour,
                );
                head_from = n - if kind == K::Classical { 3 } else { 1 };
                head = made(
                    tall,
                    Cut {
                        pier: if kind == K::Classical {
                            PierCut::Fluted
                        } else {
                            PierCut::Plain
                        },
                        head: HeadCut::Arch,
                        panel: PanelCut::Swag,
                        ..own
                    },
                    stone,
                    stone_colour,
                );
            }
            K::Deco => {
                second_to = 3.min(n);
                second = made(
                    b,
                    Cut {
                        panel: PanelCut::Fan,
                        ..own
                    },
                    stone,
                    stone_colour,
                );
                head_from = n - 2.min(n / 3);
                head = made(
                    b,
                    Cut {
                        panel: PanelCut::Fan,
                        pier: PierCut::Fluted,
                        ..own
                    },
                    l.trim,
                    l.trim_colour,
                );
            }
            K::Loft => {
                head_from = n - 1;
                head = made(
                    Bays {
                        window_h: b.window_h.min(1.9),
                        ..b
                    },
                    Cut {
                        head: if r(130) < 0.5 {
                            HeadCut::Arch
                        } else {
                            own.head
                        },
                        ..own
                    },
                    l.wall,
                    l.colour,
                );
                // an arch over a loft's wide window would not fit under the cornice
                if b.window_w > 2.6 {
                    head = shaft;
                }
            }
            _ => {}
        }
        if n <= 2 {
            head_from = n;
        }
        let lived = matches!(
            kind,
            K::Brownstone | K::Tenement | K::Apartments | K::WeddingCake
        );
        Self {
            foot,
            second,
            shaft,
            head,
            second_to,
            head_from,
            seed: t.seed,
            open: if lived { 0.10 } else { 0.03 },
            cooler: if matches!(kind, K::Tenement | K::Apartments) {
                0.20
            } else if lived {
                0.09
            } else {
                0.0
            },
            awning: if old { 0.35 } else { 0.0 },
            door,
            party_to: if matches!(kind, K::Brownstone | K::Tenement | K::Loft) {
                usize::MAX
            } else {
                4 + (r(132) * 5.0) as usize
            },
            quoins: matches!(
                kind,
                K::Tenement | K::Apartments | K::Classical | K::WeddingCake
            ) && l.wall != l.trim
                && r(131) < 0.6,
        }
    }

    fn at(&self, fl: usize) -> &Skin {
        if fl == 0 {
            &self.foot
        } else if fl >= self.head_from {
            &self.head
        } else if fl < self.second_to {
            &self.second
        } else {
            &self.shaft
        }
    }
}

/// How a kind cuts its piers, panels and window heads.
fn cut_of(kind: TowerKind, l: &Look, r: &dyn Fn(u32) -> f64) -> Cut {
    use TowerKind as K;
    let of = |k: u32, v: &[HeadCut]| v[((r(k) * v.len() as f64) as usize).min(v.len() - 1)];
    let metal = Cut {
        pier: PierCut::Mullion,
        panel: PanelCut::Plain,
        head: HeadCut::None,
        window: WindowCut::Metal,
        sill: false,
    };
    let c = Cut::default();
    match kind {
        K::Brownstone => Cut {
            head: of(120, &[HeadCut::Hood, HeadCut::Lintel, HeadCut::Hood]),
            ..c
        },
        K::Tenement => Cut {
            head: of(
                120,
                &[HeadCut::Jack, HeadCut::Hood, HeadCut::Lintel, HeadCut::Arch],
            ),
            ..c
        },
        K::Loft if l.wall == Stuff::Concrete => Cut {
            pier: PierCut::Column,
            panel: PanelCut::Coffer,
            head: HeadCut::None,
            window: WindowCut::Chicago,
            sill: true,
        },
        K::Loft => Cut {
            head: of(120, &[HeadCut::Jack, HeadCut::Lintel]),
            window: if r(121) < 0.5 {
                WindowCut::Metal
            } else {
                WindowCut::Chicago
            },
            ..c
        },
        K::Apartments => Cut {
            head: of(120, &[HeadCut::Jack, HeadCut::Lintel, HeadCut::None]),
            ..c
        },
        K::WeddingCake => Cut {
            head: of(120, &[HeadCut::None, HeadCut::Lintel, HeadCut::Jack]),
            panel: if l.wall == Stuff::Limestone {
                PanelCut::Coffer
            } else {
                PanelCut::Plain
            },
            ..c
        },
        K::Classical => Cut {
            head: of(120, &[HeadCut::Lintel, HeadCut::Hood, HeadCut::Jack]),
            panel: PanelCut::Coffer,
            ..c
        },
        K::Deco => Cut {
            pier: if r(121) < 0.6 {
                PierCut::Stepped
            } else {
                PierCut::Fluted
            },
            panel: [PanelCut::Chevron, PanelCut::Reeds, PanelCut::Fan]
                [((r(122) * 3.0) as usize).min(2)],
            head: HeadCut::None,
            window: WindowCut::Sash,
            sill: false,
        },
        K::GlassSlab | K::Round | K::Tapered | K::Ribbon => metal,
        K::Concrete => Cut {
            pier: if l.pattern == Pattern::Slits {
                PierCut::Fin
            } else {
                PierCut::Plain
            },
            panel: if l.pattern == Pattern::Slits {
                PanelCut::Plain
            } else {
                PanelCut::Coffer
            },
            ..metal
        },
        K::Postmodern => Cut {
            pier: PierCut::Plain,
            panel: PanelCut::Coffer,
            head: if l.pattern == Pattern::Single {
                HeadCut::Lintel
            } else {
                HeadCut::None
            },
            ..metal
        },
        K::Pencil => Cut {
            pier: PierCut::Plain,
            ..metal
        },
    }
}

/// Lays one floor of wall round an outline in tiles. Edges in `party` stand against a neighbour.
/// Returns the windows laid.
fn ring(
    m: &mut BuildingModel,
    kit: &mut Kit,
    p: &[DVec2],
    y: [f64; 2],
    fl: usize,
    s: &Skins,
    party: u8,
) -> usize {
    let skin = s.at(fl);
    let b = skin.bays;
    let h = y[1] - y[0];
    let old = m.tint;
    m.tint = skin.code;
    let mut laid = 0;
    let cut = b.cut.map_or(Cut::default(), |c| c.0);
    let stuff = b.pier;
    for e in 0..p.len() {
        let f = EdgeFrame::new(p[e], p[(e + 1) % p.len()]);
        let turn = f.window_turn();
        let wall = |m: &mut BuildingModel, kit: &mut Kit, u: [f64; 2], quoins: bool| {
            if u[1] - u[0] > 0.01 {
                kit.tiles.wall(
                    m,
                    Role::Wall,
                    DVec3::new(u[1] - u[0], h, b.depth),
                    quoins,
                    f.at((u[0] + u[1]) * 0.5, y[0], 0.0),
                    turn,
                    stuff,
                );
            }
        };
        let blank = party >> e.min(7) & 1 == 1;
        // glass runs from corner to corner
        let end = if b.end < 0.2 { 0.0 } else { b.end };
        let n = ((f.len - 2.0 * end) / b.bay)
            .round()
            .max(if f.len > 1.2 + 2.0 * end { 1.0 } else { 0.0 }) as usize;
        if n == 0 {
            wall(m, kit, [0.0, f.len], false);
            continue;
        }
        let bay = (f.len - 2.0 * end) / n as f64;
        if end > 0.0 {
            let quoins = s.quoins && fl > 0 && !blank;
            wall(m, kit, [0.0, end], quoins);
            wall(m, kit, [f.len - end, f.len], quoins);
        }
        let door = if fl == 0 {
            (unit(s.seed, 300 + e as u32) * n as f64) as usize
        } else {
            usize::MAX
        };
        let mut from = end;
        for i in 0..n {
            let u = end + bay * (i as f64 + 0.5);
            let dice = unit(s.seed, 1000 + (fl * 977 + e * 131 + i) as u32);
            // a side wall has a few windows, one above the other, over the neighbour's roof
            if blank && (fl < 2 || unit(s.seed, 700 + (e * 41 + i) as u32) > 0.22) {
                if i + 1 == n {
                    wall(m, kit, [from, f.len - end], false);
                }
                continue;
            }
            if blank {
                wall(m, kit, [from, u - bay * 0.5], false);
                from = u + bay * 0.5;
            }
            let (b, cut) = if i == door {
                (s.door.bays, s.door.bays.cut.map_or(cut, |c| c.0))
            } else {
                (b, cut)
            };
            let habit = if fl == 0 {
                u8::from(dice < s.awning)
            } else if dice < s.open {
                1
            } else if dice < s.open + s.cooler {
                2
            } else {
                0
            };
            let one = Bay {
                cut,
                width: bay,
                height: h,
                window: DVec2::new(
                    b.window_w.min(
                        bay - if cut.pier == PierCut::Mullion {
                            0.05
                        } else {
                            0.2
                        },
                    ),
                    b.window_h.min(h - b.sill - 0.1),
                ),
                sill: b.sill,
                depth: b.depth,
                reveal: b.reveal,
                panel_out: b.spandrel_out,
                lights: b.lights,
                rows: b.rows,
                habit,
            };
            kit.tiles.bay(m, &one, f.at(u, y[0], 0.0), turn, stuff);
            laid += 1;
        }
    }
    m.tint = old;
    laid
}

/// Lays the walls of all tiers in tiles, with roofs and parapets.
fn tiled(
    m: &mut BuildingModel,
    kit: &mut Kit,
    tiers: &[Tier],
    lv: &[f64],
    s: &Skins,
    l: &Look,
    party: u8,
) -> TowerFacts {
    let mut facts = TowerFacts::default();
    let old = m.tint;
    for t in tiers {
        let [f0, f1] = t.floors;
        for fl in f0..f1 {
            m.storey = fl as u16;
            // a large building looks out over its neighbours
            let party = if t.outline.len() == 4 && fl < s.party_to {
                party
            } else {
                0
            };
            facts.windows += ring(m, kit, &t.outline, [lv[fl], lv[fl + 1]], fl, s, party);
        }
        let y = lv[f1];
        m.tint = 0.0;
        m.once(
            crate::skyline_kit::extrude(&grow(&t.outline, -0.2), y - 0.25, y + 0.12),
            Stuff::Concrete,
        );
        // the parapet's back and top
        let (stuff, tint) = if l.wall == Stuff::Glass {
            (Stuff::Aluminium, 0.0)
        } else {
            (l.wall, l.colour)
        };
        m.tint = tint;
        for e in 0..t.outline.len() {
            let f = EdgeFrame::new(t.outline[e], t.outline[(e + 1) % t.outline.len()]);
            kit.slab_in(m, &f, [0.0, f.len], [y, y + 1.05], [-0.32, -0.005], stuff);
            kit.slab_in(
                m,
                &f,
                [-0.05, f.len + 0.05],
                [y + 1.05, y + 1.17],
                [-0.38, 0.06],
                if l.trim == Stuff::Aluminium {
                    Stuff::Aluminium
                } else {
                    l.trim
                },
            );
        }
        if f0 == 0 {
            // plinth, deep enough for ground that falls away
            m.tint = 1.0;
            m.storey = 0;
            band(m, kit, &t.outline, [-1.6, 0.32], 0.05, Stuff::Granite);
        }
        facts.floors = facts.floors.max(f1);
        facts.floor_area += crate::skyline_kit::signed_area(&t.outline).abs() * (f1 - f0) as f64;
    }
    m.tint = old;
    facts.top_floor = lv[facts.floors.max(1) - 1];
    facts
}

/// A moulding round an outline, mitred at the corners, its foot at `y`; `blocks` as in
/// [`course`]. Lengths of at most `most`.
#[allow(clippy::too_many_arguments)]
fn moulding(
    m: &mut BuildingModel,
    p: &[DVec2],
    y: f64,
    out: f64,
    h: f64,
    blocks: Option<([f64; 5], bool)>,
    stuff: Stuff,
    most: f64,
    party: u8,
    coarse: bool,
) {
    let n = p.len();
    let way = |i: usize| (p[(i + 1) % n] - p[i % n]).normalize_or(DVec2::X);
    let miter = |i: usize| {
        let (a, b) = (way((i + n - 1) % n), way(i));
        (a.perp_dot(b).atan2(a.dot(b)) * 0.5).tan().clamp(-1.0, 1.0)
    };
    for e in 0..n {
        if n == 4 && party >> e & 1 == 1 {
            continue;
        }
        let f = EdgeFrame::new(p[e], p[(e + 1) % n]);
        // against a neighbour a moulding ends square
        let shut = |k: usize| n == 4 && party >> (k % n) & 1 == 1;
        let ends = [
            if shut(e + n - 1) { 0.0 } else { miter(e) },
            if shut(e + 1) { 0.0 } else { miter((e + 1) % n) },
        ];
        let parts = (f.len / most).ceil().max(1.0) as usize;
        for i in 0..parts {
            let (a, b) = (
                f.len * i as f64 / parts as f64,
                f.len * (i + 1) as f64 / parts as f64,
            );
            let k = [
                if i == 0 { ends[0] } else { 0.0 },
                if i + 1 == parts { ends[1] } else { 0.0 },
            ];
            // the turned frame runs against the edge
            // brackets become plain blocks and then nothing with distance
            let lods = [(0u8, 420.0f32), (1, 90.0), (2, 0.0)].map(|(level, min_px)| {
                let blocks = blocks
                    .filter(|_| level < 2)
                    .map(|(size, scroll)| (size, scroll && level == 0));
                crate::building_pieces::PieceLod {
                    mesh: course(&cornice(out, h, level), b - a, [k[1], k[0]], blocks),
                    min_px,
                }
            });
            let id = m.shape_lods(lods[usize::from(coarse)..].to_vec(), stuff);
            m.place(id, f.at(b, y, 0.0), f.window_turn(), DVec3::ONE);
        }
    }
}

fn mast(m: &mut BuildingModel, c: DVec2, y: f64, h: f64) {
    let at = DVec3::new(c.x, y, c.y);
    let w = (h * 0.03).clamp(0.25, 0.9);
    m.once(
        crate::building_trim::lathe(
            &[
                DVec2::new(0.0, 0.0),
                DVec2::new(w, 0.0),
                DVec2::new(w * 0.8, h * 0.4),
                DVec2::new(w * 0.45, h * 0.42),
                DVec2::new(w * 0.2, h),
                DVec2::new(0.0, h),
            ],
            at,
            8,
        ),
        Stuff::Stainless,
    );
}

/// Lift house, stair head, tanks, machines and pipes of a flat roof within `half` round `c`; `old`
/// roofs have timber water tanks.
fn plant(
    m: &mut BuildingModel,
    kit: &mut Kit,
    c: DVec2,
    half: DVec2,
    y: f64,
    seed: u32,
    old: bool,
) {
    let r = |k| unit(seed, k);
    if half.min_element() < 1.8 {
        return;
    }
    // from afar a tank is a barrel with a cone and a machine a box
    let one = |m: Vec<(Stuff, PieceMesh)>, far: PieceMesh| {
        m.into_iter()
            .enumerate()
            .map(|(i, (s, mesh))| {
                let far = if i == 0 {
                    far.clone()
                } else {
                    soft_box(DVec3::new(-0.1, 0.0, -0.1), DVec3::new(0.1, 2.4, 0.1), 0.0)
                };
                (
                    s,
                    vec![
                        crate::building_pieces::PieceLod { mesh, min_px: 24.0 },
                        crate::building_pieces::PieceLod {
                            mesh: far,
                            min_px: 0.0,
                        },
                    ],
                )
            })
            .collect::<Vec<_>>()
    };
    let turned = |p: &[(f64, f64)], n| {
        crate::building_trim::lathe(
            &p.iter().map(|&(x, h)| DVec2::new(x, h)).collect::<Vec<_>>(),
            DVec3::ZERO,
            n,
        )
    };
    let quarter = |k: u32| {
        DMat3::from_rotation_y(f64::from((r(k) * 4.0) as u32) * std::f64::consts::FRAC_PI_2)
    };
    // the lift house, set to one side, with a coping and louvres
    let ph = half * DVec2::new(0.28 + 0.3 * r(140), 0.28 + 0.3 * r(141));
    let off = (half - ph) * DVec2::new(r(142) * 1.6 - 0.8, r(143) * 1.6 - 0.8);
    let hc = c + off;
    let tall = 2.8 + 3.2 * r(144);
    let tint = m.tint;
    let wall = if old { Stuff::Brick } else { Stuff::Concrete };
    m.tint = (r(145) * 3.0).floor() as f32 + if old { 3.0 } else { 0.0 };
    m.block(
        DVec3::new(hc.x - ph.x, y, hc.y - ph.y),
        DVec3::new(hc.x + ph.x, y + tall, hc.y + ph.y),
        0.02,
        wall,
    );
    m.tint = 0.0;
    band(
        m,
        kit,
        &rect(hc, ph),
        [y + tall - 0.12, y + tall + 0.14],
        0.08,
        if old {
            Stuff::Limestone
        } else {
            Stuff::Aluminium
        },
    );
    for (k, e) in [(146, 0), (147, 1), (148, 2)] {
        let q = rect(hc, ph);
        let f = EdgeFrame::new(q[e], q[(e + 1) % 4]);
        if f.len < 2.6 {
            continue;
        }
        let u = f.len * (0.3 + 0.4 * r(k));
        if e == 0 {
            // a steel door in its frame
            m.tint = 1.0;
            kit.slab_in(
                m,
                &f,
                [u - 0.55, u + 0.55],
                [y, y + 2.2],
                [-0.02, 0.05],
                Stuff::Steel,
            );
            kit.slab_in(
                m,
                &f,
                [u - 0.45, u + 0.45],
                [y + 0.12, y + 2.1],
                [0.0, 0.07],
                Stuff::Steel,
            );
            m.tint = 0.0;
        } else {
            for i in 0..9 {
                let a = y + 0.9 + 0.13 * f64::from(i);
                kit.slab_in(
                    m,
                    &f,
                    [u - 0.7, u + 0.7],
                    [a, a + 0.07],
                    [-0.02, 0.06],
                    Stuff::Aluminium,
                );
            }
        }
    }
    let mut taken: Vec<(DVec2, f64)> = Vec::new();
    let mut free = |p: DVec2, k: f64| {
        let ok = (p - hc).abs().cmpgt(ph + DVec2::splat(k + 0.2)).any()
            && (p - c).abs().cmple(half - DVec2::splat(k)).all()
            && taken.iter().all(|t| t.0.distance(p) > t.1 + k);
        if ok {
            taken.push((p, k));
        }
        ok
    };
    let tanks = if old && half.min_element() > 4.0 {
        1 + (r(146) * 2.2) as u32
    } else {
        0
    };
    for i in 0..tanks * 3 {
        let p = c
            + (half - DVec2::splat(2.2)).max(DVec2::ZERO)
                * DVec2::new(r(150 + i) * 2.0 - 1.0, r(155 + i) * 2.0 - 1.0);
        let big = (r(330 + i) * 3.0).floor();
        let (rad, legs) = (1.6 + 0.3 * big, 2.6 + 0.8 * big);
        if !free(p, rad + 0.2) {
            continue;
        }
        for id in kit.tiles.part(m, 1, [rad, legs], || {
            one(
                water_tank(rad, legs),
                turned(
                    &[
                        (0.0, legs),
                        (rad, legs),
                        (rad * 0.95, legs + rad * 2.0),
                        (0.0, legs + rad * 2.8),
                    ],
                    9,
                ),
            )
        }) {
            m.place(
                id,
                DVec3::new(p.x, y, p.y),
                DMat3::from_rotation_y(r(340 + i) * 6.0),
                DVec3::ONE,
            );
        }
    }
    let boxes = (half.x * half.y * 0.05).clamp(1.0, 9.0) as u32;
    for i in 0..boxes {
        let p = c + half * DVec2::new(r(160 + i) * 1.8 - 0.9, r(175 + i) * 1.8 - 0.9);
        let big = f64::from((r(190 + i) * 4.0) as u32);
        let s = DVec3::new(1.6 + 1.1 * big, 1.3 + 0.35 * big, 1.5 + 0.4 * big);
        if free(p, s.x.max(s.z) * 0.6) {
            for id in kit.tiles.part(m, 2, [big, 0.0], || {
                one(
                    vec![(Stuff::Aluminium, air_handler(s, 1 + big as u32))],
                    soft_box(
                        DVec3::new(-s.x, 0.0, -s.z) * 0.5,
                        DVec3::new(s.x * 0.5, s.y, s.z * 0.5),
                        0.0,
                    ),
                )
            }) {
                m.place(
                    id,
                    DVec3::new(p.x, y + 0.1, p.y),
                    quarter(205 + i),
                    DVec3::ONE,
                );
            }
        }
    }
    // vents and pipes
    for i in 0..(half.x * half.y * 0.04).clamp(2.0, 12.0) as u32 {
        let p = c + half * DVec2::new(r(230 + i) * 1.9 - 0.95, r(250 + i) * 1.9 - 0.95);
        if free(p, 0.3) {
            let id = kit.tiles.part(m, 3, [0.0; 2], || {
                let v = |x: f64, h: f64| DVec2::new(x, h);
                one(
                    vec![(
                        Stuff::Zinc,
                        crate::building_trim::lathe(
                            &[
                                v(0.0, 0.0),
                                v(0.22, 0.0),
                                v(0.13, 0.12),
                                v(0.13, 0.95),
                                v(0.27, 1.02),
                                v(0.24, 1.2),
                                v(0.0, 1.32),
                            ],
                            DVec3::ZERO,
                            12,
                        ),
                    )],
                    turned(&[(0.0, 0.0), (0.16, 0.0), (0.2, 1.25), (0.0, 1.3)], 5),
                )
            })[0];
            m.place(
                id,
                DVec3::new(p.x, y + 0.1, p.y),
                DMat3::IDENTITY,
                DVec3::splat(0.8 + 0.9 * r(270 + i)),
            );
        }
    }
    m.tint = tint;
}

/// Standing seams on the slopes of a roof of `rings` over `p`, `pitch` apart.
fn seams(
    m: &mut BuildingModel,
    p: &[DVec2],
    y: f64,
    rings: &[(f64, f64)],
    pitch: f64,
    stuff: Stuff,
) {
    let c = p.iter().sum::<DVec2>() / p.len() as f64;
    let mut all = PieceMesh::default();
    for w in rings.windows(2) {
        let ((k0, h0), (k1, h1)) = (w[0], w[1]);
        for e in 0..p.len() {
            let (a, b) = (p[e], p[(e + 1) % p.len()]);
            let n = (a.distance(b) * k0 / pitch).round().max(1.0) as usize;
            for i in 0..n {
                let q = a.lerp(b, i as f64 / n as f64);
                let at = |k: f64, h: f64| {
                    let v = c + (q - c) * k;
                    DVec3::new(v.x, y + h, v.y)
                };
                // hips are thicker than seams
                let r = if i == 0 { 0.09 } else { 0.03 };
                if at(k0, h0).distance(at(k1, h1)) > 0.2 {
                    crate::building_trim::join(
                        &mut all,
                        &crate::building_trim::tube(&[at(k0, h0), at(k1, h1)], r, 4),
                    );
                }
            }
        }
    }
    m.once(all, stuff);
}

/// Dormers with round-headed windows on the lower slope of a mansard over `p`.
fn dormers(
    m: &mut BuildingModel,
    kit: &mut Kit,
    p: &[DVec2],
    y: f64,
    code: f32,
    stuff: Stuff,
    roof: Stuff,
) {
    let b = Bay {
        cut: Cut {
            head: HeadCut::Arch,
            ..Cut::default()
        },
        width: 1.8,
        height: 2.6,
        window: DVec2::new(1.0, 1.3),
        sill: 0.4,
        depth: 0.4,
        reveal: 0.16,
        panel_out: 0.0,
        lights: 1,
        rows: 2,
        habit: 0,
    };
    let old = m.tint;
    for e in 0..p.len() {
        let f = EdgeFrame::new(p[e], p[(e + 1) % p.len()]);
        let n = ((f.len - 2.0) / 4.2).floor().max(0.0) as usize;
        for i in 0..n {
            let u = f.len * 0.5 + (i as f64 - (n - 1) as f64 * 0.5) * 4.2;
            m.tint = code;
            kit.tiles
                .bay(m, &b, f.at(u, y + 0.35, -0.05), f.window_turn(), stuff);
            m.tint = old;
            kit.slab_in(
                m,
                &f,
                [u - 0.88, u + 0.88],
                [y + 0.35, y + 2.95],
                [-2.4, -0.42],
                roof,
            );
            let g = |u: f64, y1: f64, d: f64| f.at(u, y + y1, d);
            for s in [-1.0, 1.0] {
                m.once(
                    hexa(&[
                        g(u, 3.55, 0.12),
                        g(u + 1.05 * s, 2.9, 0.12),
                        g(u + 1.05 * s, 2.9, -2.6),
                        g(u, 3.55, -2.6),
                        g(u, 3.43, 0.12),
                        g(u + 1.05 * s, 2.78, 0.12),
                        g(u + 1.05 * s, 2.78, -2.6),
                        g(u, 3.43, -2.6),
                    ]),
                    roof,
                );
            }
            m.tint = code;
            kit.tiles.wall(
                m,
                Role::Trim,
                DVec3::new(1.7, 0.6, 0.3),
                false,
                f.at(u, y + 2.9, -0.1),
                f.window_turn(),
                stuff,
            );
            m.tint = old;
        }
    }
}

/// Courses, cornices, piers, fire escapes and roofs.
#[allow(clippy::too_many_arguments)]
fn dress(
    m: &mut BuildingModel,
    kit: &mut Kit,
    t: &StreetTower,
    kind: TowerKind,
    l: &Look,
    tiers: &[Tier],
    lv: &[f64],
    top: Top,
) {
    let r = |k| unit(t.seed, k);
    let far = t.detail != Detail::Whole;
    let n = t.floors.max(2);
    let old = matches!(
        kind,
        TowerKind::Brownstone
            | TowerKind::Tenement
            | TowerKind::Loft
            | TowerKind::Apartments
            | TowerKind::WeddingCake
            | TowerKind::Classical
            | TowerKind::Deco
    );
    m.tint = l.trim_colour;
    for (i, tier) in tiers.iter().enumerate() {
        let [f0, f1] = tier.floors;
        let y = lv[f1];
        m.storey = (f1 - 1) as u16;
        let party = if tier.outline.len() == 4 { t.party } else { 0 };
        // pieces of a building that comes down are hung a few metres at a time
        let most = if far { 1e3 } else { 5.0 };
        if old && kind != TowerKind::Deco {
            // deepest on small old houses and at the very top, on brackets or over dentils
            let out = match kind {
                TowerKind::WeddingCake => 0.34,
                TowerKind::Apartments => 0.5,
                _ => 0.75 + 0.4 * r(70),
            } * if f1 == n { 1.0 } else { 0.7 };
            let h = 0.9 + out * 0.6;
            let blocks = if out > 0.5 {
                (
                    [0.2, h * 0.62, out * 0.72, h * 0.02, 0.95 + 0.5 * r(78)],
                    true,
                )
            } else {
                ([0.12, 0.16, out * 0.5, h * 0.42, 0.3], false)
            };
            moulding(
                m,
                &tier.outline,
                y - h + 0.2,
                out,
                h,
                Some(blocks),
                l.trim,
                most,
                party,
                kit.tiles.coarse,
            );
        } else {
            band(m, kit, &tier.outline, [y - 0.3, y + 1.15], 0.13, l.trim);
            if kind == TowerKind::Deco {
                moulding(
                    m,
                    &tier.outline,
                    y + 0.55,
                    0.32,
                    0.6,
                    Some(([0.45, 1.5, 0.22, -1.3, 1.3], false)),
                    l.trim,
                    most,
                    0,
                    kit.tiles.coarse,
                );
            }
        }
        if f0 == 0 && old {
            m.storey = 0;
            if kind != TowerKind::Brownstone {
                moulding(
                    m,
                    &tier.outline,
                    lv[1] - 0.34,
                    0.34,
                    0.42,
                    Some(([0.1, 0.12, 0.16, 0.16, 0.26], false)),
                    l.trim,
                    most,
                    party,
                    kit.tiles.coarse,
                );
            }
            if n > 12 && f1 > 4 && kind != TowerKind::Deco {
                m.storey = 3;
                moulding(
                    m,
                    &tier.outline,
                    lv[3] - 0.2,
                    0.28,
                    0.4,
                    None,
                    l.trim,
                    most,
                    party,
                    kit.tiles.coarse,
                );
            }
        }
        if n > 12
            && f1 == n
            && f1 - f0 > 5
            && matches!(kind, TowerKind::Classical | TowerKind::WeddingCake)
        {
            m.storey = (n - 3) as u16;
            moulding(
                m,
                &tier.outline,
                lv[n - if kind == TowerKind::Classical { 3 } else { 1 }] - 0.25,
                0.3,
                0.42,
                None,
                l.trim,
                most,
                party,
                kit.tiles.coarse,
            );
        }
        // roofs of lower tiers carry a little too
        let half = tier
            .outline
            .iter()
            .fold((DVec2::MAX, DVec2::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
        let (mid, half) = ((half.0 + half.1) * 0.5, (half.1 - half.0) * 0.5);
        m.storey = (f1 - 1) as u16;
        let highest = tiers.iter().all(|o| o.floors[1] <= f0.max(f1))
            && !tiers.iter().skip(i + 1).any(|o| o.floors[0] >= f1);
        if !highest && kind != TowerKind::Apartments {
            continue;
        }
        if kind == TowerKind::Apartments && f1 + 4 < n {
            continue;
        }
        let green = r(72) < 0.4;
        match top {
            Top::Flat => plant(
                m,
                kit,
                mid,
                half - DVec2::splat(1.2),
                y,
                t.seed.wrapping_add(i as u32),
                old,
            ),
            Top::Pyramid | Top::Mansard | Top::Dome => {
                m.tint = if green { 0.0 } else { 1.0 };
                let stuff = if kind == TowerKind::Postmodern && !green {
                    l.trim
                } else if green {
                    Stuff::Verdigris
                } else {
                    Stuff::Slate
                };
                if stuff == l.trim {
                    m.tint = l.trim_colour;
                }
                let p = grow(&tier.outline, -0.8);
                let size = half.min_element();
                let rings: Vec<(f64, f64)> = match top {
                    Top::Mansard => vec![(1.0, 0.0), (0.88, 3.4), (0.80, 6.4), (0.5, 7.6)],
                    Top::Dome => (0..=8)
                        .map(|k| (f64::from(k) / 8.0 * 1.45).sin_cos())
                        .map(|(s, c)| (c.max(0.08), s * size * 0.95))
                        .collect(),
                    _ => {
                        let high = size * (0.9 + 1.3 * r(73));
                        (0..=4)
                            .map(|k| f64::from(k) / 4.0)
                            .map(|f| (1.0 - 0.93 * f, high * f))
                            .collect()
                    }
                };
                m.bears = true;
                crown(m, &p, y, &rings, stuff, if far { 1e3 } else { 6.0 });
                m.bears = false;
                if far && top != Top::Dome && stuff != l.trim {
                    seams(m, &p, y, &rings, 0.9, stuff);
                }
                if far && top == Top::Mansard {
                    let c = code(l.trim, l.trim_colour, l.trim, l.trim_colour, 0.0);
                    dormers(m, kit, &p, y, c, l.trim, stuff);
                }
                if top != Top::Mansard && far {
                    mast(
                        m,
                        mid,
                        y + rings.last().map_or(0.0, |k| k.1),
                        5.0 + 5.0 * r(74),
                    );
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
                    mast(
                        m,
                        mid,
                        y + h,
                        if top == Top::Spire {
                            16.0 + 14.0 * r(76)
                        } else {
                            4.0 + 8.0 * r(76)
                        },
                    );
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
            let w = ((f.len * 0.3).min(2.4) * 5.0).round() / 5.0;
            if t.party >> e & 1 == 1 {
                continue;
            }
            for fl in 1..n {
                m.storey = fl as u16;
                let stair = fl + 1 < n;
                // stairs lead one way and back
                let back = fl % 2 == 1;
                let id = kit.tiles.part(
                    m,
                    4 + u32::from(stair) + 2 * u32::from(back),
                    [w, 0.0],
                    || {
                        let lods = [(0u8, 60.0f32), (1, 0.0)].map(|(level, min_px)| {
                            crate::building_pieces::PieceLod {
                                mesh: fire_escape(w * 2.0, STOREY, level, stair, back),
                                min_px,
                            }
                        });
                        vec![(Stuff::CastIron, lods.to_vec())]
                    },
                )[0];
                m.place(
                    id,
                    f.at(mid, lv[fl] + 0.75, 0.0),
                    f.window_turn(),
                    DVec3::ONE,
                );
            }
        }
    }
    m.storey = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lay(
        kind: TowerKind,
        floors: usize,
        seed: u32,
        detail: Detail,
    ) -> (BuildingModel, TowerFacts) {
        let mut m = BuildingModel::default();
        let half = if kind == TowerKind::Brownstone {
            DVec2::new(3.4, 9.0)
        } else {
            DVec2::new(14.0 + f64::from(seed), 11.0)
        };
        let f = street_tower(
            &mut m,
            &mut Kit::default(),
            &StreetTower {
                centre: DVec2::new(10.0, -5.0),
                half,
                floors,
                seed,
                detail,
                kind,
                party: 0,
            },
        );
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
                assert!(
                    f.faults().is_empty(),
                    "{kind:?} seed {seed}: {:?}",
                    f.faults()
                );
                assert!(
                    m.pieces
                        .iter()
                        .all(|p| (p.storey as usize) < m.storeys.len())
                );
            }
        }
    }

    #[test]
    fn walls_are_modelled_and_share_their_shapes() {
        for kind in TowerKind::ALL {
            let small = matches!(kind, TowerKind::Brownstone | TowerKind::Tenement);
            let (m, f) = lay(kind, if small { 7 } else { 30 }, 2, Detail::Skin);
            assert!(f.windows > 40, "{kind:?}: {} windows", f.windows);
            assert!(
                m.pieces.len() < f.windows * 2 + 900,
                "{kind:?}: {} pieces for {} windows",
                m.pieces.len(),
                f.windows
            );
            assert!(m.shapes.len() < 260, "{kind:?}: {} shapes", m.shapes.len());
            // far away a bay is a few triangles
            let far: usize = m
                .pieces
                .iter()
                .map(|p| {
                    m.shapes[p.shape as usize]
                        .lods
                        .last()
                        .map_or(0, |l| l.mesh.indices.len() / 3)
                })
                .sum();
            assert!(
                far < f.windows * 110 + 90_000,
                "{kind:?}: {far} triangles for {} windows",
                f.windows
            );
        }
    }

    #[test]
    fn a_tower_counts_its_windows() {
        let (m, f) = lay(TowerKind::WeddingCake, 20, 3, Detail::Skin);
        assert_eq!(f.floors, 20);
        assert!(f.windows > 20 * 20, "{}", f.windows);
        assert!(m.shapes.len() < 250, "{} shapes", m.shapes.len());
    }
}
