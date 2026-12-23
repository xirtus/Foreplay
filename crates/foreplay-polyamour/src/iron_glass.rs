// SPDX-License-Identifier: MPL-2.0
//! Iron-and-glass buildings (`foreplay-polyamour::iron_glass`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Riveted girders and arched ribs, cast columns, purlins, glazing with one thin slab per pane,
//! ridge lanterns, fan screens, galleries, seating and stairs. [`lay_hall`] turns a cross-section
//! (side by side aisles), a bay length and a number of bays into a standing [`BuildingModel`].
//! The hall runs along x, sections lie in the plane of z and y, metres, y up.
//!
//! Members meet at their ends face to face. Along a rib neighbouring pieces and their contact
//! areas are listed, because boxes round curved pieces do not show how they press.

use crate::building_model::{BuildingModel, Contact, Storey, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::{join, lathe, plate, soft_box, sweep, tube};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{PI, TAU};

#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum IronError {
    #[error("{0} must be a positive finite number; set it to a size in metres")]
    BadSize(&'static str),
    #[error("{what} is {value:.2}, outside {min:.2} to {max:.2}; choose a value in that range")]
    OutOfRange {
        what: &'static str,
        value: f64,
        min: f64,
        max: f64,
    },
    #[error("a hall needs at least one aisle and two bays")]
    EmptyHall,
    #[error(
        "about {0} pieces asked for, over the limit of {1}; use longer bays, larger panes or a shorter hall"
    )]
    TooMany(usize, usize),
}

/// Most pieces one hall may have.
pub const MAX_HALL_PIECES: usize = 60_000;

pub(crate) fn size(what: &'static str, v: f64) -> Result<(), IronError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(IronError::BadSize(what))
    }
}

pub(crate) fn within(what: &'static str, value: f64, min: f64, max: f64) -> Result<(), IronError> {
    if value >= min && value <= max {
        Ok(())
    } else {
        Err(IronError::OutOfRange {
            what,
            value,
            min,
            max,
        })
    }
}

pub(crate) fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
pub(crate) fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Uniform 0..1 from a counter.
pub(crate) fn chance(i: u32) -> f64 {
    let h = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    f64::from((h >> 22) ^ h) / f64::from(u32::MAX)
}

/// Turns a mesh drawn in the XY plane into the section plane: its x becomes z of the hall.
pub(crate) fn section_turn() -> DMat3 {
    DMat3::from_rotation_y(-PI * 0.5)
}

// ---------------------------------------------------------------------------------------------
// Rolled sections and rivets
// ---------------------------------------------------------------------------------------------

/// Cross-section of a rolled bar, as (out, up), counter-clockwise and closed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rolled {
    /// Width and height.
    Flat(f64, f64),
    /// Leg and thickness; legs run out and up from the corner.
    Angle(f64, f64),
    /// Two angles back to back: width of the flange, depth of the web, thickness. Flange on top.
    Tee(f64, f64, f64),
    /// Flange, depth, thickness; open towards "out".
    Channel(f64, f64, f64),
    /// Flange, depth, thickness.
    Joist(f64, f64, f64),
}

impl Rolled {
    pub fn outline(self) -> Vec<DVec2> {
        let mut p: Vec<DVec2> = match self {
            Self::Flat(w, h) => vec![
                v2(-w * 0.5, -h * 0.5),
                v2(w * 0.5, -h * 0.5),
                v2(w * 0.5, h * 0.5),
                v2(-w * 0.5, h * 0.5),
            ],
            Self::Angle(l, t) => vec![
                v2(0.0, 0.0),
                v2(l, 0.0),
                v2(l, t),
                v2(t, t),
                v2(t, l),
                v2(0.0, l),
            ],
            Self::Tee(w, d, t) => vec![
                v2(-t * 0.5, -d),
                v2(t * 0.5, -d),
                v2(t * 0.5, -t),
                v2(w * 0.5, -t),
                v2(w * 0.5, 0.0),
                v2(-w * 0.5, 0.0),
                v2(-w * 0.5, -t),
                v2(-t * 0.5, -t),
            ],
            Self::Channel(f, d, t) => vec![
                v2(0.0, 0.0),
                v2(f, 0.0),
                v2(f, t),
                v2(t, t),
                v2(t, d - t),
                v2(f, d - t),
                v2(f, d),
                v2(0.0, d),
            ],
            Self::Joist(w, d, t) => {
                let (w, h, s) = (w * 0.5, d * 0.5, t * 0.5);
                vec![
                    v2(-w, -h),
                    v2(w, -h),
                    v2(w, -h + t),
                    v2(s, -h + t),
                    v2(s, h - t),
                    v2(w, h - t),
                    v2(w, h),
                    v2(-w, h),
                    v2(-w, h - t),
                    v2(-s, h - t),
                    v2(-s, -h + t),
                    v2(-w, -h + t),
                ]
            }
        };
        p.push(p[0]);
        p
    }
}

/// Straight rolled bar from `a` to `b` with its "up" side towards `up`.
pub fn bar(s: Rolled, a: DVec3, b: DVec3, up: DVec3) -> PieceMesh {
    sweep(&s.outline(), &[a, b], up, false)
}

/// One rivet head: a low cone frustum with its axis along `n`.
fn rivet(m: &mut PieceMesh, at: DVec3, n: DVec3, r: f64) {
    let turn = DMat3::from_quat(bevy_math::DQuat::from_rotation_arc(DVec3::Y, n));
    let mut k = lathe(
        &[
            v2(0.0, 0.0),
            v2(r, 0.0),
            v2(r * 0.78, r * 0.55),
            v2(0.0, r * 0.72),
        ],
        DVec3::ZERO,
        6,
    );
    for v in &mut k.vertices {
        let p = turn * DVec3::from(v.pos.map(f64::from)) + at;
        v.pos = p.as_vec3().to_array();
        v.normal = (turn * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    join(m, &k);
}

/// A row of rivet heads about `pitch` apart, clear of both ends.
pub fn rivets(m: &mut PieceMesh, a: DVec3, b: DVec3, n: DVec3, pitch: f64, r: f64) {
    let k = (a.distance(b) / pitch).round().max(1.0);
    for i in 0..k as usize {
        rivet(m, a.lerp(b, (i as f64 + 0.5) / k), n, r);
    }
}

fn at_levels(make: impl Fn(u32) -> PieceMesh, min_px: [f32; 2]) -> Vec<PieceLod> {
    vec![
        PieceLod {
            mesh: make(0),
            min_px: min_px[0],
        },
        PieceLod {
            mesh: make(1),
            min_px: min_px[1],
        },
        PieceLod {
            mesh: make(2),
            min_px: 0.0,
        },
    ]
}

/// One field of a lattice between four corners in the XY plane: outer and inner chord, a post at
/// the start, crossed diagonals, gusset plates and rivets. Corners: outer start, outer end, inner
/// end, inner start.
pub fn lattice_field(q: [DVec2; 4], w: f64, posts: [bool; 2], level: u32) -> PieceMesh {
    let mut m = PieceMesh::default();
    let p = q.map(|p| p.extend(0.0));
    let t = (w * 0.08).max(0.008);
    let (oa, ob, ib, ia) = (p[0], p[1], p[2], p[3]);
    let up = |a: DVec3, b: DVec3, away: DVec3| {
        let d = (b - a).normalize_or_zero();
        let u = v3(-d.y, d.x, 0.0);
        if u.dot(a - away) >= 0.0 { u } else { -u }
    };
    let (uo, ui) = (up(oa, ob, ia), up(ia, ib, oa));
    if level < 2 {
        join(&mut m, &bar(Rolled::Tee(w, w * 0.75, t), oa, ob, uo));
        join(&mut m, &bar(Rolled::Tee(w, w * 0.75, t), ia, ib, ui));
    } else {
        let flat = Rolled::Flat(w, w * 0.45);
        join(&mut m, &bar(flat, oa - uo * w * 0.2, ob - uo * w * 0.2, uo));
        join(&mut m, &bar(flat, ia - ui * w * 0.2, ib - ui * w * 0.2, ui));
    }
    let mid = (oa + ob + ia + ib) * 0.25;
    let thin = Rolled::Flat(t, w * 0.55);
    let cross = |a: DVec3, b: DVec3, z: f64| {
        let d = (b - a).normalize_or_zero();
        let o = DVec3::Z * z;
        bar(
            thin,
            a + d * w * 0.4 + o,
            b - d * w * 0.4 + o,
            v3(-d.y, d.x, 0.0),
        )
    };
    join(&mut m, &cross(oa, ib, t));
    join(&mut m, &cross(ia, ob, -t));
    let ends = [(oa, ia), (ob, ib)];
    for (e, (a, b)) in ends.into_iter().enumerate() {
        if !posts[e] {
            continue;
        }
        // the post stays on this side of the joint
        let d = (b - a).normalize_or_zero();
        let side = v3(-d.y, d.x, 0.0);
        let side = if side.dot(mid - a) > 0.0 { side } else { -side };
        let h = w * 0.22;
        for z in [-1.0, 1.0] {
            let o = side * (h * 0.5) + DVec3::Z * z * w * 0.28;
            join(
                &mut m,
                &bar(
                    Rolled::Flat(w * 0.34, h),
                    a + d * t + o,
                    b - d * t + o,
                    side,
                ),
            );
            if level == 2 {
                break;
            }
        }
    }
    if level < 2 {
        // gusset plates at the four corners, riveted
        for (c, along, down) in [
            (oa, (ob - oa).normalize_or_zero(), -uo),
            (ob, (oa - ob).normalize_or_zero(), -uo),
            (ia, (ib - ia).normalize_or_zero(), -ui),
            (ib, (ia - ib).normalize_or_zero(), -ui),
        ] {
            let g = w * 1.9;
            let mut ring = vec![
                c.truncate(),
                (c + along * g).truncate(),
                (c + along * g * 0.55 + down * g * 0.75).truncate(),
                (c + down * g).truncate(),
            ];
            let twice: f64 = (0..4).map(|i| ring[i].perp_dot(ring[(i + 1) % 4])).sum();
            if twice < 0.0 {
                ring.reverse();
            }
            for z in [-1.0, 1.0] {
                let (z0, z1) = (z * t * 1.6 - t * 0.4, z * t * 1.6 + t * 0.4);
                join(&mut m, &plate(&ring, z0, z1, t * 0.1));
                // the plate drawn from behind as well
                let back: Vec<DVec2> = ring.iter().rev().map(|p| v2(-p.x, p.y)).collect();
                let mut b = plate(&back, -z1, -z0, t * 0.1);
                for v in &mut b.vertices {
                    v.pos = [-v.pos[0], v.pos[1], -v.pos[2]];
                    v.normal = [-v.normal[0], v.normal[1], -v.normal[2]];
                }
                join(&mut m, &b);
                if level == 0 {
                    let n = DVec3::Z * z;
                    let f = DVec3::Z * (z * t * 2.0);
                    let r = w * 0.075;
                    rivets(
                        &mut m,
                        c + along * w * 0.3 + down * w * 0.42 + f,
                        c + along * g * 0.9 + down * w * 0.42 + f,
                        n,
                        w * 0.42,
                        r,
                    );
                    rivets(
                        &mut m,
                        c + along * w * 0.6 + down * w * 0.8 + f,
                        c + along * g * 0.55 + down * g * 0.62 + f,
                        n,
                        w * 0.42,
                        r,
                    );
                }
            }
        }
        if level == 0 {
            for (a, b, u) in [(oa, ob, uo), (ia, ib, ui)] {
                for z in [-0.32, 0.32] {
                    let o = DVec3::Z * (z * w);
                    rivets(&mut m, a + o, b + o, u, w * 0.9, w * 0.07);
                }
            }
        }
    }
    m
}

/// Straight lattice girder along x from 0 to `len`, its top at `y = 0`.
pub fn lattice_girder(len: f64, depth: f64, w: f64, level: u32) -> PieceMesh {
    let n = (len / depth).round().max(1.0) as usize;
    let mut m = PieceMesh::default();
    for i in 0..n {
        let (a, b) = (len * i as f64 / n as f64, len * (i + 1) as f64 / n as f64);
        let q = [v2(a, 0.0), v2(b, 0.0), v2(b, -depth), v2(a, -depth)];
        join(&mut m, &lattice_field(q, w, [true, i == n - 1], level));
    }
    m
}

/// Built-up plate girder along x from 0 to `len`, its top at `y = 0`: web, flange plates, angles,
/// stiffeners and rivets.
pub fn plate_girder(len: f64, depth: f64, w: f64, level: u32) -> PieceMesh {
    let t = (w * 0.07).max(0.008);
    let mut m = soft_box(v3(0.0, -depth, -t * 0.5), v3(len, 0.0, t * 0.5), t * 0.1);
    for (y, s) in [(0.0, -1.0), (-depth, 1.0)] {
        let (a, b) = (y, y + s * t);
        join(
            &mut m,
            &soft_box(
                v3(0.0, a.min(b), -w * 0.5),
                v3(len, a.max(b), w * 0.5),
                t * 0.15,
            ),
        );
        if level < 2 {
            for z in [-1.0, 1.0] {
                let (a, b) = (y + s * t, y + s * (t + w * 0.3));
                join(
                    &mut m,
                    &soft_box(
                        v3(0.0, a.min(b), z * t - t * 0.5),
                        v3(len, a.max(b), z * t + t * 0.5),
                        t * 0.1,
                    ),
                );
                if level == 0 {
                    let y = y + s * (t + w * 0.17);
                    rivets(
                        &mut m,
                        v3(0.0, y, z * t * 1.5),
                        v3(len, y, z * t * 1.5),
                        DVec3::Z * z,
                        w * 0.5,
                        w * 0.05,
                    );
                }
            }
        }
    }
    let n = (len / (depth * 1.2)).round().max(1.0) as usize;
    for i in 1..n {
        let x = len * i as f64 / n as f64;
        for z in [-1.0, 1.0] {
            let (a, b) = (z * t * 0.5, z * w * 0.42);
            join(
                &mut m,
                &soft_box(
                    v3(x - t * 0.5, -depth + t, a.min(b)),
                    v3(x + t * 0.5, -t, a.max(b)),
                    t * 0.1,
                ),
            );
        }
    }
    m
}

// ---------------------------------------------------------------------------------------------
// Arched ribs
// ---------------------------------------------------------------------------------------------

/// Shape of a roof over one aisle, springing at `y = 0`, middle at `x = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RoofLine {
    /// Part of a circle.
    Arch { rise: f64 },
    /// Two straight slopes; the ridge sits at `ridge` across the span, 0.5 in the middle.
    Gable { rise: f64, ridge: f64 },
    /// Two leaning arcs that meet at a hinge in the crown, steep at the foot.
    ThreeHinged { rise: f64 },
}

impl RoofLine {
    pub fn rise(self) -> f64 {
        match self {
            Self::Arch { rise } | Self::Gable { rise, .. } | Self::ThreeHinged { rise } => rise,
        }
    }

    /// `n + 1` points from one springing to the other, about evenly spaced. For a gable `n` is
    /// split so that one point is the ridge.
    pub fn points(self, span: f64, n: usize) -> Vec<DVec2> {
        let h = span * 0.5;
        match self {
            Self::Arch { rise } => {
                let r = (h * h + rise * rise) / (2.0 * rise);
                let half = (h / r).min(1.0).asin();
                let half = if rise > h { PI - half } else { half };
                (0..=n)
                    .map(|i| {
                        let a = half * (2.0 * i as f64 / n as f64 - 1.0);
                        v2(r * a.sin(), rise - r + r * a.cos())
                    })
                    .collect()
            }
            Self::Gable { rise, ridge } => {
                let x = -h + span * ridge;
                let (a, b) = ((x + h).hypot(rise), (h - x).hypot(rise));
                let k = ((n as f64 * a / (a + b)).round() as usize).clamp(1, n - 1);
                (0..=n)
                    .map(|i| {
                        if i <= k {
                            v2(-h, 0.0).lerp(v2(x, rise), i as f64 / k as f64)
                        } else {
                            v2(x, rise).lerp(v2(h, 0.0), (i - k) as f64 / (n - k) as f64)
                        }
                    })
                    .collect()
            }
            Self::ThreeHinged { rise } => {
                // a quarter of a superellipse on each side, resampled by length
                let e = 2.35;
                let fine: Vec<DVec2> = (0..=400)
                    .map(|i| {
                        let a = PI * (1.0 - f64::from(i) / 400.0);
                        let (s, c) = a.sin_cos();
                        v2(
                            h * c.signum() * c.abs().powf(2.0 / e),
                            rise * (0.90 * s.max(0.0).powf(2.0 / e) + 0.10 * (1.0 - c.abs())),
                        )
                    })
                    .collect();
                resample(&fine, n)
            }
        }
    }
}

fn resample(p: &[DVec2], n: usize) -> Vec<DVec2> {
    let mut run = vec![0.0];
    for w in p.windows(2) {
        run.push(run[run.len() - 1] + w[0].distance(w[1]));
    }
    let total = run[run.len() - 1];
    (0..=n)
        .map(|i| {
            let t = total * i as f64 / n as f64;
            let k = run.partition_point(|r| *r < t).clamp(1, p.len() - 1);
            let f = ((t - run[k - 1]) / (run[k] - run[k - 1]).max(1e-12)).clamp(0.0, 1.0);
            p[k - 1].lerp(p[k], f)
        })
        .collect()
}

/// A shape kept with its own middle, so that it can be placed many times and still move alone.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub shape: u32,
    pub mid: DVec3,
}

/// Adds levels of detail as a shape centred on itself.
pub fn part(m: &mut BuildingModel, mut lods: Vec<PieceLod>, stuff: Stuff) -> Part {
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for v in lods.first().iter().flat_map(|l| &l.mesh.vertices) {
        let p = DVec3::from(v.pos.map(f64::from));
        (lo, hi) = (lo.min(p), hi.max(p));
    }
    let mid = if lo.x > hi.x {
        DVec3::ZERO
    } else {
        (lo + hi) * 0.5
    };
    for v in lods.iter_mut().flat_map(|l| &mut l.mesh.vertices) {
        v.pos = (DVec3::from(v.pos.map(f64::from)) - mid)
            .as_vec3()
            .to_array();
    }
    Part {
        shape: m.shape_lods(lods, stuff),
        mid,
    }
}

pub fn part_one(m: &mut BuildingModel, mesh: PieceMesh, stuff: Stuff) -> Part {
    part(m, vec![PieceLod { mesh, min_px: 0.0 }], stuff)
}

/// Places a part so that its drawing origin lands on `at`.
pub fn put(m: &mut BuildingModel, p: Part, at: DVec3, turn: DMat3) -> u32 {
    m.place(p.shape, at + turn * p.mid, turn, DVec3::ONE)
}

/// A riveted lattice rib, cut into fields that are each one piece.
#[derive(Clone, Debug)]
pub struct Rib {
    /// Outer chord, one point more than there are fields.
    pub outer: Vec<DVec2>,
    pub inner: Vec<DVec2>,
    fields: Vec<Part>,
    width: f64,
}

/// Builds the fields of a rib along `line`. `depth` is measured at the springing and the crown; a
/// three-hinged rib is deepest at its haunch and thin at the hinges.
pub fn arch_rib(
    m: &mut BuildingModel,
    line: RoofLine,
    span: f64,
    n: usize,
    depth: [f64; 2],
    width: f64,
) -> Rib {
    let outer = line.points(span, n);
    let hinged = matches!(line, RoofLine::ThreeHinged { .. });
    let inner: Vec<DVec2> = (0..=n)
        .map(|i| {
            let a = outer[i.max(1) - 1];
            let b = outer[(i + 1).min(n)];
            let d = (b - a).normalize_or(DVec2::X);
            let inn = v2(d.y, -d.x);
            let t = i as f64 / n as f64;
            let k = 1.0 - (2.0 * t - 1.0).abs();
            let deep = if hinged {
                let w = (PI * k).sin().max(0.0).powf(0.7);
                (depth[0] - depth[1]) * w + depth[1]
            } else {
                depth[0] + (depth[1] - depth[0]) * k
            };
            outer[i] + inn * deep
        })
        .collect();
    let fields = (0..n)
        .map(|i| {
            let q = [outer[i], outer[i + 1], inner[i + 1], inner[i]];
            part(
                m,
                at_levels(
                    |l| lattice_field(q, width, [true, i == n - 1], l),
                    [150.0, 34.0],
                ),
                Stuff::WroughtIron,
            )
        })
        .collect();
    Rib {
        outer,
        inner,
        fields,
        width,
    }
}

impl Rib {
    /// Stands the rib with its springing line at `at`; returns its pieces from one foot to the
    /// other, and lists how they press on each other.
    pub fn stand(&self, m: &mut BuildingModel, at: DVec3) -> Vec<u32> {
        let turn = section_turn();
        let ids: Vec<u32> = self.fields.iter().map(|f| put(m, *f, at, turn)).collect();
        for (i, w) in ids.windows(2).enumerate() {
            let (a, b) = (self.outer[i + 1], self.inner[i + 1]);
            let d = (self.outer[i + 2] - self.outer[i]).normalize_or(DVec2::X);
            m.contacts.push(Contact {
                a: w[0],
                b: w[1],
                point: at + turn * ((a + b) * 0.5).extend(0.0),
                normal: turn * d.extend(0.0),
                // both chords
                area: 2.0 * self.width * self.width * 0.14,
            });
        }
        ids
    }
}

// ---------------------------------------------------------------------------------------------
// Cast work
// ---------------------------------------------------------------------------------------------

/// Slender cast column: moulded base, shaft with a slight taper and two collars, leafy cushion cap
/// and a square abacus. Stands on `y = 0`.
pub fn iron_column(h: f64, r: f64, level: u32) -> PieceMesh {
    let sides = [20, 12, 6][level.min(2) as usize];
    let b = r * 1.9;
    let mut m = soft_box(v3(-b, 0.0, -b), v3(b, r * 0.7, b), r * 0.06);
    let y = |k: f64| r * k;
    let shaft = |t: f64| r * (1.0 - 0.18 * t * t);
    let top = h - y(2.6);
    let mut p = vec![v2(y(1.75), y(0.7)), v2(y(1.8), y(0.95))];
    if level < 2 {
        p.extend([
            v2(y(1.5), y(1.2)),
            v2(y(1.42), y(1.7)),
            v2(y(1.2), y(1.95)),
            v2(y(1.3), y(2.1)),
            v2(y(1.05), y(2.4)),
        ]);
    }
    p.push(v2(r, y(2.6)));
    let collar = h * 0.3;
    if level < 2 {
        let c = shaft(0.3);
        p.extend([
            v2(c, collar),
            v2(c * 1.28, collar + r * 0.12),
            v2(c * 1.28, collar + r * 0.4),
            v2(c, collar + r * 0.52),
        ]);
    }
    p.push(v2(shaft(1.0), top));
    p.extend([
        v2(y(1.05), top + y(0.1)),
        v2(y(1.05), top + y(0.3)),
        v2(y(0.86), top + y(0.45)),
        v2(y(0.95), top + y(1.0)),
        v2(y(1.35), top + y(1.7)),
        v2(y(1.65), top + y(2.0)),
        v2(0.0, top + y(2.0)),
    ]);
    join(&mut m, &lathe(&p, DVec3::ZERO, sides));
    let a = r * 1.75;
    join(
        &mut m,
        &soft_box(v3(-a, h - y(0.6), -a), v3(a, h, a), r * 0.08),
    );
    m
}

/// Flat pierced ring in the XY plane.
fn ring(m: &mut PieceMesh, c: DVec2, r: f64, bar_r: f64, sides: usize) {
    let p: Vec<DVec3> = (0..=sides)
        .map(|i| {
            let a = TAU * i as f64 / sides as f64;
            v3(c.x + r * a.cos(), c.y + r * a.sin(), 0.0)
        })
        .collect();
    join(m, &tube(&p, bar_r, 6));
}

/// Pierced cast spandrel in the XY plane: it fills the corner between a column at `x = 0` (going
/// down from `y = 0`) and a beam along `y = 0`, `w` out and `h` down.
pub fn spandrel(w: f64, h: f64, t: f64, level: u32) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = [14, 8, 5][level.min(2) as usize];
    let arc: Vec<DVec3> = (0..=n)
        .map(|i| {
            let a = PI * 0.5 * f64::from(i) / f64::from(n);
            v3(w * (1.0 - a.cos()), -h * (1.0 - a.sin()), 0.0)
        })
        .collect();
    join(
        &mut m,
        &sweep(&Rolled::Flat(t, t * 0.7).outline(), &arc, DVec3::Z, false),
    );
    join(
        &mut m,
        &soft_box(v3(0.0, -h, -t * 0.5), v3(t * 0.6, 0.0, t * 0.5), t * 0.1),
    );
    join(
        &mut m,
        &soft_box(
            v3(t * 0.6, -t * 0.6, -t * 0.5),
            v3(w, 0.0, t * 0.5),
            t * 0.1,
        ),
    );
    if level < 2 {
        // circles shrinking along the corner, each touching beam, post and curve
        let (s, sides) = (w.min(h), [18, 9][level as usize]);
        let k = 0.17;
        ring(
            &mut m,
            v2(w * k + t * 0.4, -h * k - t * 0.4),
            s * k - t * 0.2,
            t * 0.22,
            sides,
        );
        for (x, y, r) in [
            (0.42, 0.085, 0.065),
            (0.085, 0.42, 0.065),
            (0.58, 0.055, 0.036),
            (0.055, 0.58, 0.036),
        ] {
            ring(
                &mut m,
                v2(w * x, -h * y - t * 0.1),
                s * r,
                t * 0.18,
                sides - 3,
            );
        }
    }
    m
}

/// One length of cast railing from `x = 0` to `len`: posts at the start, hand rail, foot rail and
/// a frieze of rings over upright bars with small knobs.
pub fn railing_panel(len: f64, h: f64, level: u32) -> PieceMesh {
    let mut m = soft_box(v3(-0.028, 0.0, -0.028), v3(0.028, h + 0.02, 0.028), 0.004);
    if level < 2 {
        let knob = [
            v2(0.026, 0.0),
            v2(0.018, 0.02),
            v2(0.036, 0.05),
            v2(0.03, 0.08),
            v2(0.0, 0.10),
        ];
        join(&mut m, &lathe(&knob, v3(0.0, h + 0.02, 0.0), 8));
    }
    let hand = Rolled::Flat(0.075, 0.045);
    let foot = Rolled::Flat(0.035, 0.03);
    let line = |s: Rolled, y: f64| bar(s, v3(0.028, y, 0.0), v3(len - 0.028, y, 0.0), DVec3::Y);
    join(&mut m, &line(hand, h - 0.022));
    join(&mut m, &line(foot, 0.10));
    let f = h - 0.22;
    join(&mut m, &line(foot, f));
    let step = 0.155;
    let n = ((len - 0.05) / step).round().max(1.0) as usize;
    for i in 0..n {
        let x = len * (i as f64 + 0.5) / n as f64;
        let r = if level == 2 { 0.014 } else { 0.009 };
        let sides = [6, 4, 3][level.min(2) as usize];
        join(
            &mut m,
            &tube(&[v3(x, 0.115, 0.0), v3(x, f - 0.015, 0.0)], r, sides),
        );
        if level == 0 {
            ring(&mut m, v2(x, (f + h - 0.03) * 0.5), 0.066, 0.008, 12);
            join(
                &mut m,
                &lathe(
                    &[v2(0.009, 0.0), v2(0.022, 0.02), v2(0.009, 0.04)],
                    v3(x, 0.45, 0.0),
                    6,
                ),
            );
        } else if level == 1 {
            ring(&mut m, v2(x, (f + h - 0.03) * 0.5), 0.066, 0.009, 6);
        }
    }
    m
}

/// A railing with panels about `pitch` long, from `a` to `b`; `lift` is the slope per metre.
pub fn railing(m: &mut BuildingModel, a: DVec3, b: DVec3, h: f64) {
    let flat = v3(b.x - a.x, 0.0, b.z - a.z);
    let len = flat.length();
    if len < 0.1 {
        return;
    }
    let n = (len / 1.9).round().max(1.0) as usize;
    let l = len / n as f64;
    // a sloping rail is the same panel sheared, posts stay upright
    let slope = (b.y - a.y) / len;
    let make = |level: u32| {
        let mut g = railing_panel(l, h, level);
        for v in &mut g.vertices {
            v.pos[1] += (f64::from(v.pos[0]) * slope) as f32;
        }
        g
    };
    let p = part(m, at_levels(make, [130.0, 45.0]), Stuff::CastIron);
    let yaw = -flat.z.atan2(flat.x);
    for i in 0..n {
        put(
            m,
            p,
            a.lerp(b, i as f64 / n as f64),
            DMat3::from_rotation_y(yaw),
        );
    }
}

/// Straight flight going down along +x from a landing at `y = rise`: treads with nosing, closed
/// risers, strings at both sides. `width` along z from 0. One mesh per tread, plus the strings.
pub fn flight(m: &mut BuildingModel, at: DVec3, yaw: f64, width: f64, run: f64, rise: f64) {
    let n = (rise / 0.165).round().max(1.0) as usize;
    let (g, r) = (run / n as f64, rise / n as f64);
    let turn = DMat3::from_rotation_y(yaw);
    let mut t = soft_box(v3(-0.03, -0.045, 0.0), v3(g, 0.0, width), 0.012);
    join(
        &mut t,
        &soft_box(
            v3(g - 0.05, -r, 0.02),
            v3(g - 0.02, -0.045, width - 0.02),
            0.004,
        ),
    );
    let tread = part_one(m, t, Stuff::Timber);
    for i in 0..n {
        let o = v3(g * i as f64, rise - r * i as f64, 0.0);
        put(m, tread, at + turn * o, turn);
    }
    let string = plate(
        &[
            v2(0.0, rise - 0.35),
            v2(run, -0.0),
            v2(run + g * 0.4, 0.0),
            v2(run + g * 0.4, 0.12),
            v2(0.0, rise + 0.06),
        ],
        -0.03,
        0.03,
        0.004,
    );
    let string = part_one(m, string, Stuff::PaintedWood);
    for z in [-0.035, width + 0.035] {
        put(m, string, at + turn * v3(0.0, 0.0, z), turn);
    }
    for z in [-0.035, width + 0.035] {
        railing(
            m,
            at + turn * v3(0.0, rise + 0.06, z),
            at + turn * v3(run, 0.12, z),
            0.95,
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Glazing
// ---------------------------------------------------------------------------------------------

/// How glass is cut and laid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glazing {
    /// Width aimed at for a pane.
    pub pane: DVec2,
    pub thickness: f64,
    /// How far a pane covers the one below.
    pub lap: f64,
    /// Largest random lean, radians.
    pub tilt: f64,
}

impl Default for Glazing {
    fn default() -> Self {
        Self {
            pane: v2(0.76, 1.35),
            thickness: 0.006,
            lap: 0.04,
            tilt: 0.011,
        }
    }
}

/// Glazes the slope `a`-`b` (points as (z, y), low to high, upright or rising towards -z) between `x0` and `x1`: one grid of T-shaped bars
/// and one thin slab per pane, laid like shingles. Returns the glass area.
pub fn glaze(
    m: &mut BuildingModel,
    g: &Glazing,
    a: DVec2,
    b: DVec2,
    x: [f64; 2],
    seed: u32,
    cache: &mut GlazeCache,
) -> f64 {
    let len = a.distance(b);
    let wide = x[1] - x[0];
    if len < 0.05 || wide < 0.05 {
        return 0.0;
    }
    let (nx, ny) = (
        (wide / g.pane.x).round().max(1.0) as usize,
        (len / g.pane.y).round().max(1.0) as usize,
    );
    let (w, h) = (wide / nx as f64, len / ny as f64);
    let key = [wide, len].map(|v| (v * 1e4).round() as i64);
    let (bars, pane) = match cache.0.iter().find(|c| c.0 == key) {
        Some(c) => (c.1, c.2),
        None => {
            // drawn lying: x along the hall, y up the slope, z out
            let make = |level: u32| {
                let mut f = PieceMesh::default();
                for i in 0..=nx {
                    let q = w * i as f64;
                    let s = if level < 2 {
                        Rolled::Tee(0.045, 0.05, 0.009)
                    } else {
                        Rolled::Flat(0.04, 0.03)
                    };
                    join(&mut f, &bar(s, v3(q, 0.0, 0.0), v3(q, len, 0.0), DVec3::Z));
                }
                f
            };
            let bars = part(m, at_levels(make, [500.0, 120.0]), Stuff::Steel);
            let t = g.thickness;
            let slab = soft_box(v3(0.012, 0.0, 0.0), v3(w - 0.012, h + g.lap, t), t * 0.2);
            let pane = part_one(m, slab, Stuff::Glass);
            cache.0.push((key, bars, pane));
            (bars, pane)
        }
    };
    let up = v3(0.0, b.y - a.y, b.x - a.x) / len;
    let out = DVec3::X.cross(up);
    let turn = DMat3::from_cols(DVec3::X, up, out);
    let o = v3(x[0], a.y, a.x);
    put(m, bars, o, turn);
    for i in 0..nx {
        for j in 0..ny {
            let k = seed
                .wrapping_mul(7919)
                .wrapping_add((i * 131 + j) as u32 * 3);
            // the foot rides on the head of the pane below
            let lean = -(g.thickness * 1.3) / h;
            let r = DMat3::from_rotation_x(lean + (chance(k) - 0.5) * 0.5 * g.tilt)
                * DMat3::from_rotation_y((chance(k + 1) - 0.5) * g.tilt)
                * DMat3::from_rotation_z((chance(k + 2) - 0.5) * 0.003);
            let at = o + turn * v3(w * i as f64, h * j as f64, 0.011);
            put(m, pane, at, turn * r);
        }
    }
    wide * len
}

/// Bars and pane shapes already made, by field size.
#[derive(Clone, Debug, Default)]
pub struct GlazeCache(Vec<([i64; 2], Part, Part)>);

/// Upright glass screen under a roof line, in the XY plane, for the end of an aisle: a fan of
/// radiating bars with two rings, frame round it, and panes between. Returns the glass area.
pub fn end_screen(
    m: &mut BuildingModel,
    line: &[DVec2],
    at: DVec3,
    turn: DMat3,
    fan: usize,
) -> f64 {
    let n = line.len() - 1;
    let (lo, hi) = (line[0], line[n]);
    let mid = (lo + hi) * 0.5;
    let rise = line.iter().map(|p| p.y).fold(0.0, f64::max);
    let mut m2 = |mesh: PieceMesh, stuff: Stuff| {
        let p = part_one(m, mesh, stuff);
        put(m, p, at, turn);
    };
    // where a ray from the middle meets the roof line
    let hit = |a: f64| -> DVec2 {
        let d = v2(-a.cos(), a.sin());
        line.windows(2)
            .filter_map(|w| {
                let e = w[1] - w[0];
                let den = d.perp_dot(e);
                if den.abs() < 1e-12 {
                    return None;
                }
                let q = w[0] - mid;
                let (t, s) = (q.perp_dot(e) / den, q.perp_dot(d) / den);
                (t > 0.0 && (-1e-6..=1.0 + 1e-6).contains(&s)).then(|| mid + d * t)
            })
            .next()
            .unwrap_or(if a < PI * 0.5 { lo } else { hi })
    };
    let rays: Vec<DVec2> = (0..=fan)
        .map(|i| hit((PI * i as f64 / fan as f64).clamp(1e-6, PI - 1e-6)))
        .collect();
    let rings = [0.18, 0.46, 0.75, 1.0];
    let mut area = 0.0;
    for (k, t) in rings.iter().enumerate() {
        let path: Vec<DVec3> = rays.iter().map(|p| mid.lerp(*p, *t).extend(0.0)).collect();
        let w = if k == 3 { 0.24 } else { 0.11 };
        m2(
            sweep(&Rolled::Flat(w, w * 0.8).outline(), &path, DVec3::Z, false),
            Stuff::PaintedWood,
        );
    }
    let deep = if rise > 6.0 { 0.16 } else { 0.10 };
    let thin = Rolled::Flat(0.07, deep);
    for (i, p) in rays.iter().enumerate() {
        m2(
            bar(
                thin,
                mid.lerp(*p, rings[0]).extend(0.0),
                p.extend(0.0),
                DVec3::Z,
            ),
            Stuff::PaintedWood,
        );
        if i == fan {
            break;
        }
        // finer bars towards the outside
        let q = rays[i + 1];
        for (k, w) in rings.windows(2).enumerate() {
            let cells = k + 1;
            let edge = |s: f64, t: f64| mid.lerp(p.lerp(q, s), t);
            for c in 0..cells {
                let (s0, s1) = (c as f64 / cells as f64, (c + 1) as f64 / cells as f64);
                if c > 0 {
                    m2(
                        bar(
                            Rolled::Flat(0.04, 0.07),
                            edge(s0, w[0]).extend(0.0),
                            edge(s0, w[1]).extend(0.0),
                            DVec3::Z,
                        ),
                        Stuff::PaintedWood,
                    );
                }
                let mut o = vec![
                    edge(s0, w[0]),
                    edge(s1, w[0]),
                    edge(s1, w[1]),
                    edge(s0, w[1]),
                ];
                let twice: f64 = (0..4).map(|i| o[i].perp_dot(o[(i + 1) % 4])).sum();
                area += twice.abs() * 0.5;
                if twice < 0.0 {
                    o.reverse();
                }
                m2(two_faced(&o, 0.003), Stuff::Glass);
            }
        }
    }
    area
}

/// Thin sheet about `z = 0` with both faces.
pub fn two_faced(o: &[DVec2], half: f64) -> PieceMesh {
    let mut p = plate(o, -half, half, half * 0.2);
    let back: Vec<DVec2> = o.iter().rev().map(|p| v2(-p.x, p.y)).collect();
    let mut b = plate(&back, 0.0, half, half * 0.2);
    for v in &mut b.vertices {
        v.pos = [-v.pos[0], v.pos[1], -v.pos[2]];
        v.normal = [-v.normal[0], v.normal[1], -v.normal[2]];
    }
    join(&mut p, &b);
    p
}

// ---------------------------------------------------------------------------------------------
// The hall
// ---------------------------------------------------------------------------------------------

/// One roof running the length of the hall.
#[derive(Clone, Debug, PartialEq)]
pub struct Aisle {
    pub span: f64,
    /// Height of the springing over the floor.
    pub spring: f64,
    pub line: RoofLine,
    /// Fields of a rib; purlins sit between them.
    pub fields: usize,
    /// Depth of the rib at the foot (haunch if hinged) and at the crown.
    pub depth: [f64; 2],
    /// Width of the chords.
    pub chord: f64,
    /// Fields glazed, first and one past the last; the others are boarded.
    pub glazed: [usize; 2],
    /// Lowest fields on each side without any skin, open to what stands beside the hall.
    pub open: usize,
    /// Ridge lantern: width and height of its upright sides, 0 for none.
    pub lantern: [f64; 2],
    /// Fan screens at both ends.
    pub screens: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HallSpec {
    pub bay: f64,
    pub bays: usize,
    /// From -z to +z.
    pub aisles: Vec<Aisle>,
    pub glazing: Glazing,
    /// Radius of the columns between the aisles; 0 leaves them out (ribs then stand on the floor).
    pub column: f64,
    /// Depth of the lattice girders along the column heads.
    pub girder: f64,
}

/// What [`lay_hall`] found out while building.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HallFacts {
    pub length: f64,
    pub width: f64,
    /// Column lines, from -z to +z.
    pub lines: Vec<f64>,
    pub glass_area: f64,
    /// Highest point of the roof.
    pub top: f64,
}

impl HallSpec {
    pub fn check(&self) -> Result<(), IronError> {
        if self.aisles.is_empty() || self.bays < 2 {
            return Err(IronError::EmptyHall);
        }
        size("bay", self.bay)?;
        size("pane width", self.glazing.pane.x)?;
        size("pane length", self.glazing.pane.y)?;
        size("pane thickness", self.glazing.thickness)?;
        within("glass tilt", self.glazing.tilt, 0.0, 0.1)?;
        within("bay length", self.bay, 1.0, 40.0)?;
        within("column radius", self.column, 0.0, 2.0)?;
        within("girder depth", self.girder, 0.1, 5.0)?;
        let mut panes = 0.0;
        for a in &self.aisles {
            size("span", a.span)?;
            size("springing height", a.spring)?;
            size("rise", a.line.rise())?;
            size("rib depth", a.depth[0].min(a.depth[1]))?;
            size("chord width", a.chord)?;
            within("fields of a rib", a.fields as f64, 4.0, 80.0)?;
            within("rib depth", a.depth[0], 0.0, a.span * 0.2)?;
            within("rise", a.line.rise(), a.span * 0.05, a.span * 1.5)?;
            within("open fields", a.open as f64, 0.0, a.fields as f64 * 0.4)?;
            if a.glazed[0] > a.glazed[1] || a.glazed[1] > a.fields {
                return Err(IronError::OutOfRange {
                    what: "end of the glazed fields",
                    value: a.glazed[1] as f64,
                    min: a.glazed[0] as f64,
                    max: a.fields as f64,
                });
            }
            let roof = 1.3 * a.span * (a.glazed[1] - a.glazed[0]) as f64 / a.fields as f64;
            panes +=
                roof * self.bay * self.bays as f64 / (self.glazing.pane.x * self.glazing.pane.y);
        }
        if panes > MAX_HALL_PIECES as f64 {
            return Err(IronError::TooMany(panes as usize, MAX_HALL_PIECES));
        }
        Ok(())
    }

    pub fn width(&self) -> f64 {
        self.aisles.iter().map(|a| a.span).sum()
    }
}

/// Ribs, columns, girders, purlins, glass, boarded fields, lanterns, gutters and end screens. The
/// middle of the floor is the origin. Floors and side walls are the caller's.
pub fn lay_hall(m: &mut BuildingModel, s: &HallSpec) -> Result<HallFacts, IronError> {
    s.check()?;
    let mut cache = GlazeCache::default();
    let len = s.bay * s.bays as f64;
    let width = s.width();
    let mut f = HallFacts {
        length: len,
        width,
        lines: vec![-width * 0.5],
        ..Default::default()
    };
    for a in &s.aisles {
        f.lines.push(f.lines[f.lines.len() - 1] + a.span);
    }
    let xs: Vec<f64> = (0..=s.bays)
        .map(|i| -len * 0.5 + s.bay * i as f64)
        .collect();
    let turn = section_turn();
    let along = DMat3::IDENTITY;
    // ---- columns and the girders along their heads ----
    let spring = |i: usize| -> f64 {
        let l = i.checked_sub(1).and_then(|k| s.aisles.get(k));
        let r = s.aisles.get(i);
        [l, r]
            .into_iter()
            .flatten()
            .map(|a| a.spring)
            .fold(0.0, f64::max)
    };
    // column and block over it, per line and bay
    let mut heads: Vec<Vec<[u32; 2]>> = vec![vec![]; f.lines.len()];
    if s.column > 0.0 {
        // a cast block on each column fills the depth of the girders, which butt against it
        let (g, w, b) = (s.girder, s.column * 0.8, s.column * 1.3);
        let mut seat = soft_box(v3(-b, 0.0, -b), v3(b, g, b), b * 0.08);
        for y in [0.0, g - b * 0.35] {
            join(
                &mut seat,
                &soft_box(
                    v3(-b * 1.25, y, -b * 1.25),
                    v3(b * 1.25, y + b * 0.35, b * 1.25),
                    b * 0.08,
                ),
            );
        }
        let seat = part_one(m, seat, Stuff::CastIron);
        let girder = part(
            m,
            at_levels(|l| lattice_girder(s.bay - 2.0 * b, g, w, l), [320.0, 90.0]),
            Stuff::WroughtIron,
        );
        let sw = (s.bay * 0.36).min(3.4);
        let sp = part(
            m,
            at_levels(
                |l| spandrel(sw, sw * 0.8, s.column * 0.55, l),
                [140.0, 40.0],
            ),
            Stuff::CastIron,
        );
        let mut made: Vec<(f64, Part)> = vec![];
        for (i, z) in f.lines.clone().into_iter().enumerate() {
            let top = spring(i);
            let h = top - g;
            let c = match made.iter().find(|c| (c.0 - h).abs() < 1e-9) {
                Some(c) => c.1,
                None => {
                    let p = part(
                        m,
                        at_levels(|l| iron_column(h, s.column, l), [200.0, 70.0]),
                        Stuff::CastIron,
                    );
                    made.push((h, p));
                    p
                }
            };
            for (k, x) in xs.iter().enumerate() {
                m.bears = true;
                let post = put(m, c, v3(*x, 0.0, z), along);
                let block = put(m, seat, v3(*x, h, z), along);
                m.contacts.push(Contact {
                    a: post,
                    b: block,
                    point: v3(*x, h, z),
                    normal: DVec3::Y,
                    area: 4.0 * b * b,
                });
                heads[i].push([post, block]);
                if k < s.bays {
                    put(m, girder, v3(*x + b, top, z), along);
                }
                m.bears = false;
                let y = h - s.column * 0.62;
                let r = s.column * 0.86;
                if k < s.bays {
                    put(m, sp, v3(x + r, y, z), along);
                }
                if k > 0 {
                    put(m, sp, v3(x - r, y, z), DMat3::from_rotation_y(PI));
                }
            }
        }
    }
    // ---- roofs ----
    for (i, a) in s.aisles.iter().enumerate() {
        let zc = (f.lines[i] + f.lines[i + 1]) * 0.5;
        m.bears = true;
        let foot = if s.column > 0.0 { a.spring } else { 0.0 };
        let rib = arch_rib(m, a.line, a.span, a.fields, a.depth, a.chord);
        for (k, x) in xs.iter().enumerate() {
            let ids = rib.stand(m, v3(*x, foot, zc));
            if s.column > 0.0 {
                for (line, id) in [(i, ids[0]), (i + 1, ids[ids.len() - 1])] {
                    // a lower roof leans its feet against the side of a taller column
                    let on_top = foot + 1e-6 > spring(line);
                    let [post, block] = heads[line][k];
                    let side = if line == i { DVec3::Z } else { -DVec3::Z };
                    m.contacts.push(Contact {
                        a: if on_top { block } else { post },
                        b: id,
                        point: v3(*x, foot, f.lines[line]),
                        normal: if on_top { DVec3::Y } else { side },
                        area: (s.column * 1.6).powi(2),
                    });
                }
            }
        }
        let n = a.fields;
        // purlins stand on the outer chord, their backs up the slope
        let pd = (s.bay * 0.028).clamp(0.10, 0.45);
        let pw = pd * 0.5;
        let purlin = part_one(
            m,
            {
                let mut p = bar(
                    Rolled::Joist(pw, pd, pd * 0.09),
                    v3(0.0, pd * 0.5, 0.0),
                    v3(s.bay, pd * 0.5, 0.0),
                    DVec3::Y,
                );
                p.vertices.iter_mut().for_each(|v| v.edge = 0.3);
                p
            },
            Stuff::WroughtIron,
        );
        let nor = |k: usize| {
            let d = (rib.outer[(k + 1).min(n)] - rib.outer[k.max(1) - 1]).normalize_or(DVec2::X);
            v2(-d.y, d.x)
        };
        let ridge = (0..=n)
            .max_by(|p, q| rib.outer[*p].y.total_cmp(&rib.outer[*q].y))
            .unwrap_or(n / 2);
        for k in 0..=n {
            let (p, o) = (rib.outer[k], nor(k));
            let t = DMat3::from_cols(DVec3::X, v3(0.0, o.y, o.x), v3(0.0, -o.x, o.y));
            for x in &xs[..s.bays] {
                put(m, purlin, v3(*x, foot + p.y, zc + p.x), t);
            }
        }
        m.bears = false;
        // the skin rides on the purlins
        let lift = pd + 0.05;
        let skin: Vec<DVec2> = (0..=n)
            .map(|k| rib.outer[k] + nor(k) * lift + v2(zc, foot))
            .collect();
        f.top = f.top.max(skin[ridge].y);
        let [lw, lh] = a.lantern;
        // fields under the lantern stay open
        let open = |k: usize| {
            lh > 0.0
                && (rib.outer[k].x - rib.outer[ridge].x).abs() < lw * 0.5
                && (rib.outer[k + 1].x - rib.outer[ridge].x).abs() < lw * 0.5
        };
        for k in 0..n {
            if open(k) || k < a.open || k + a.open >= n {
                continue;
            }
            let (p, q) = (skin[k], skin[k + 1]);
            // always from the low edge up
            let rising = p.y <= q.y;
            if (a.glazed[0]..a.glazed[1]).contains(&k) {
                for (b, x) in xs.windows(2).enumerate() {
                    let seed = (i * 10_000 + k * 200 + b) as u32;
                    let ex = [x[0], x[1]];
                    let (lo, hi) = if rising { (p, q) } else { (q, p) };
                    f.glass_area += if rising {
                        glaze_far(m, &s.glazing, lo, hi, ex, seed, &mut cache)
                    } else {
                        glaze(m, &s.glazing, lo, hi, ex, seed, &mut cache)
                    };
                }
            } else {
                let d = q - p;
                let l = d.length();
                // boards seen from inside, lead over them
                let nb = (l / 0.16).round().max(1.0) as usize;
                let mut boards = PieceMesh::default();
                for b in 0..nb {
                    let (y0, y1) = (l * b as f64 / nb as f64, l * (b + 1) as f64 / nb as f64);
                    join(
                        &mut boards,
                        &soft_box(v3(0.0, y0, -0.03), v3(s.bay, y1, 0.0), 0.003),
                    );
                }
                let boards = part_one(m, boards, Stuff::PaintedWood);
                let mut lead = soft_box(
                    v3(-0.02, -0.08, 0.0),
                    v3(s.bay + 0.02, l + 0.08, 0.030),
                    0.004,
                );
                let rolls = (s.bay / 0.7).round() as usize;
                for r in 0..rolls {
                    let x = s.bay * (r as f64 + 0.5) / rolls as f64;
                    join(
                        &mut lead,
                        &tube(&[v3(x, 0.0, 0.03), v3(x, l, 0.03)], 0.024, 6),
                    );
                }
                let lead = part_one(m, lead, Stuff::Lead);
                let u = v3(0.0, d.y, d.x) / l;
                // out of the roof: the frame is mirrored in x to stay right-handed
                let out = v3(0.0, d.x, -d.y) / l;
                let t = DMat3::from_cols(u.cross(out), u, out);
                for x in xs.windows(2) {
                    let o = v3(if t.x_axis.x > 0.0 { x[0] } else { x[1] }, p.y, p.x);
                    put(m, boards, o, t);
                    put(m, lead, o, t);
                }
            }
        }
        if lh > 0.0 {
            let base = skin
                .iter()
                .zip(&rib.outer)
                .filter(|(_, r)| (r.x - rib.outer[ridge].x).abs() <= lw * 0.5)
                .map(|(p, _)| p.y)
                .fold(f64::MAX, f64::min);
            let c = v2(zc + rib.outer[ridge].x, base);
            f.glass_area += lantern(m, &xs, c, lw, lh, &s.glazing, &mut cache);
            f.top = f.top.max(base + lh + lw * 0.25);
        }
        if a.screens {
            for (e, x) in [(0, xs[0]), (1, xs[s.bays])] {
                // just inside the first and last rib
                let inset = if e == 0 { -a.chord } else { a.chord };
                let fan = ((a.span / 2.2) as usize).clamp(8, 20) / 2 * 2;
                f.glass_area += end_screen(m, &rib.outer, v3(x + inset, foot, zc), turn, fan);
            }
        }
    }
    // ---- gutters over the column lines ----
    if s.column > 0.0 {
        for (i, z) in f.lines.clone().into_iter().enumerate() {
            let gut = [
                v2(-0.30, 0.0),
                v2(0.30, 0.0),
                v2(0.42, 0.30),
                v2(0.36, 0.30),
                v2(0.26, 0.06),
                v2(-0.26, 0.06),
                v2(-0.36, 0.30),
                v2(-0.42, 0.30),
                v2(-0.30, 0.0),
            ];
            let g = part_one(
                m,
                sweep(&gut, &[DVec3::ZERO, v3(s.bay, 0.0, 0.0)], DVec3::Y, false),
                Stuff::Lead,
            );
            for x in &xs[..s.bays] {
                put(m, g, v3(*x, spring(i) + 0.02, z), along);
            }
        }
    }
    if m.pieces.len() > MAX_HALL_PIECES {
        return Err(IronError::TooMany(m.pieces.len(), MAX_HALL_PIECES));
    }
    Ok(f)
}

/// [`glaze`] for a slope that rises towards +z.
fn glaze_far(
    m: &mut BuildingModel,
    g: &Glazing,
    a: DVec2,
    b: DVec2,
    x: [f64; 2],
    seed: u32,
    cache: &mut GlazeCache,
) -> f64 {
    let first = m.pieces.len();
    // glazed as a near slope, then turned half round about the upright
    let r = glaze(
        m,
        g,
        v2(-a.x, a.y),
        v2(-b.x, b.y),
        [-x[1], -x[0]],
        seed,
        cache,
    );
    for p in &mut m.pieces[first..] {
        for k in 0..4 {
            p.m[0][k] = -p.m[0][k];
            p.m[2][k] = -p.m[2][k];
        }
    }
    r
}

/// Ridge lantern over `c` (z, y): posts, louvres on both sides and its own little glass roof.
fn lantern(
    m: &mut BuildingModel,
    xs: &[f64],
    c: DVec2,
    w: f64,
    h: f64,
    g: &Glazing,
    cache: &mut GlazeCache,
) -> f64 {
    let bay = xs[1] - xs[0];
    let n = (bay / 1.9).round().max(1.0) as usize;
    let pitch = bay / n as f64;
    let post = part_one(
        m,
        soft_box(v3(-0.05, 0.0, -0.05), v3(0.05, h, 0.05), 0.008),
        Stuff::PaintedWood,
    );
    let slats = (h / 0.14).round().max(2.0) as usize;
    let mut l = PieceMesh::default();
    for i in 0..slats {
        let y = h * (i as f64 + 0.5) / slats as f64;
        let mut b = soft_box(
            v3(0.05, -0.006, -0.075),
            v3(pitch - 0.05, 0.006, 0.075),
            0.002,
        );
        let t = DMat3::from_rotation_x(0.7);
        for v in &mut b.vertices {
            v.pos = (t * DVec3::from(v.pos.map(f64::from)) + DVec3::Y * y)
                .as_vec3()
                .to_array();
            v.normal = (t * DVec3::from(v.normal.map(f64::from)))
                .as_vec3()
                .to_array();
        }
        join(&mut l, &b);
    }
    let shut = soft_box(v3(0.05, 0.0, -0.05), v3(pitch - 0.05, h, 0.05), 0.002);
    let louvre = part(
        m,
        vec![
            PieceLod {
                mesh: l,
                min_px: 60.0,
            },
            PieceLod {
                mesh: shut,
                min_px: 0.0,
            },
        ],
        Stuff::PaintedWood,
    );
    let plate_ = part_one(
        m,
        soft_box(v3(0.0, -0.1, -0.09), v3(bay, 0.0, 0.09), 0.01),
        Stuff::PaintedWood,
    );
    let mut area = 0.0;
    let rise = w * 0.25;
    for (b, x) in xs.windows(2).enumerate() {
        for side in [-1.0, 1.0] {
            let z = c.x + side * w * 0.5;
            let yaw = if side > 0.0 { 0.0 } else { PI };
            let t = DMat3::from_rotation_y(yaw);
            for i in 0..n {
                let e = if side > 0.0 { i } else { i + 1 };
                put(m, louvre, v3(x[0] + pitch * e as f64, c.y, z), t);
                put(m, post, v3(x[0] + pitch * i as f64, c.y, z), t);
            }
            put(m, plate_, v3(x[0], c.y, z), DMat3::IDENTITY);
            put(m, plate_, v3(x[0], c.y + h + 0.1, z), DMat3::IDENTITY);
        }
        let eave = v2(w * 0.5 + 0.18, 0.0);
        let (lo, hi) = (c + v2(-eave.x, h + 0.12), c + v2(0.0, h + 0.12 + rise));
        let seed = 900_000 + b as u32;
        area += glaze_far(m, g, lo, hi, [x[0], x[1]], seed, cache);
        let lo = c + v2(eave.x, h + 0.12);
        area += glaze(m, g, lo, hi, [x[0], x[1]], seed + 500, cache);
    }
    let cap = part_one(
        m,
        sweep(
            &[
                v2(-0.16, -0.05),
                v2(0.16, -0.05),
                v2(0.05, 0.04),
                v2(0.0, 0.09),
                v2(-0.05, 0.04),
                v2(-0.16, -0.05),
            ],
            &[DVec3::ZERO, v3(bay, 0.0, 0.0)],
            DVec3::Y,
            false,
        ),
        Stuff::Lead,
    );
    for x in &xs[..xs.len() - 1] {
        put(m, cap, v3(*x, c.y + h + 0.17 + rise, c.x), DMat3::IDENTITY);
    }
    area
}

/// Half dome of ribs and glass that closes the end of an arched aisle, axis upright at `at`,
/// bulging towards +x of `turn`. Returns the glass area.
pub fn half_dome(
    m: &mut BuildingModel,
    radius: f64,
    rise: f64,
    ribs: usize,
    rows: usize,
    at: DVec3,
    turn: DMat3,
) -> Result<f64, IronError> {
    size("dome radius", radius)?;
    size("dome rise", rise)?;
    within("dome ribs", ribs as f64, 3.0, 64.0)?;
    within("dome rows", rows as f64, 2.0, 32.0)?;
    let point = |i: usize, j: usize| {
        let a = PI * (i as f64 / ribs as f64 - 0.5);
        let e = PI * 0.5 * j as f64 / rows as f64;
        v3(
            radius * e.cos() * a.cos(),
            rise * e.sin(),
            radius * e.cos() * a.sin(),
        )
    };
    let mut area = 0.0;
    for i in 0..=ribs {
        let path: Vec<DVec3> = (0..=rows).map(|j| point(i, j)).collect();
        let up = (path[1] - path[0]).cross(DVec3::Y).normalize_or(DVec3::Z);
        let r = part_one(
            m,
            sweep(&Rolled::Flat(0.16, 0.09).outline(), &path, up, false),
            Stuff::WroughtIron,
        );
        put(m, r, at, turn);
    }
    for j in 0..rows {
        let path: Vec<DVec3> = (0..=ribs).map(|i| point(i, j)).collect();
        let r = part_one(
            m,
            sweep(&Rolled::Flat(0.08, 0.10).outline(), &path, DVec3::Y, false),
            Stuff::Steel,
        );
        put(m, r, at, turn);
        for i in 0..ribs {
            // the pane in its own plane
            let (a, b, c, d) = (
                point(i, j),
                point(i + 1, j),
                point(i + 1, j + 1),
                point(i, j + 1),
            );
            let x = (b - a).normalize_or(DVec3::X);
            let n = x
                .cross((c + d) * 0.5 - (a + b) * 0.5)
                .normalize_or(DVec3::Y);
            let y = n.cross(x);
            let q = |p: DVec3| v2((p - a).dot(x), (p - a).dot(y));
            let mut o = vec![q(a), q(b), q(c), q(d)];
            if j + 1 == rows {
                o.pop();
            }
            area += (0..o.len())
                .map(|k| o[k].perp_dot(o[(k + 1) % o.len()]))
                .sum::<f64>()
                .abs()
                * 0.5;
            let p = part_one(m, two_faced(&o, 0.003), Stuff::Glass);
            put(m, p, at + turn * a, turn * DMat3::from_cols(x, y, n));
        }
    }
    Ok(area)
}

/// Sizes of stepped seating.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeatTiers {
    pub rows: usize,
    pub going: f64,
    pub rise: f64,
    /// Width given to one person.
    pub place: f64,
    /// Width of the stair aisles and distance between them.
    pub aisle: f64,
    pub block: f64,
}

impl Default for SeatTiers {
    fn default() -> Self {
        Self {
            rows: 11,
            going: 0.80,
            rise: 0.42,
            place: 0.50,
            aisle: 1.2,
            block: 15.0,
        }
    }
}

/// Stepped seating that climbs towards `-z` from the line `z` between `x[0]` and `x[1]`: boarded
/// steps with a plank bench on each, and stair aisles between blocks. Returns the places.
pub fn seat_tiers(
    m: &mut BuildingModel,
    s: &SeatTiers,
    x: [f64; 2],
    y: f64,
    z: f64,
) -> Result<usize, IronError> {
    for (n, v) in [
        ("going of a tier", s.going),
        ("rise of a tier", s.rise),
        ("width of a place", s.place),
        ("aisle", s.aisle),
        ("block", s.block),
    ] {
        size(n, v)?;
    }
    let len = x[1] - x[0];
    let blocks = (len / s.block).round().max(1.0) as usize;
    let pitch = len / blocks as f64;
    let seat = pitch - s.aisle;
    size("seat length between aisles", seat)?;
    let places = (seat / s.place).floor() as usize;
    let mut step = soft_box(v3(0.0, -0.05, -s.going), v3(pitch, 0.0, 0.02), 0.01);
    join(
        &mut step,
        &soft_box(v3(0.0, -s.rise, -0.03), v3(pitch, -0.05, 0.0), 0.004),
    );
    let step = part_one(m, step, Stuff::Timber);
    // a bench: two planks on cast legs
    let mut bench = PieceMesh::default();
    for z in [-0.33, -0.17] {
        join(
            &mut bench,
            &soft_box(v3(0.0, 0.40, z - 0.072), v3(seat, 0.435, z + 0.072), 0.008),
        );
    }
    let legs = (seat / 1.5).round().max(1.0) as usize;
    for i in 0..=legs {
        let q = 0.06 + (seat - 0.12) * i as f64 / legs as f64;
        join(
            &mut bench,
            &soft_box(v3(q - 0.02, 0.0, -0.38), v3(q + 0.02, 0.40, -0.12), 0.004),
        );
    }
    let bench = part_one(m, bench, Stuff::PaintedWood);
    let half = part_one(
        m,
        soft_box(
            v3(0.0, 0.0, -s.going * 0.5),
            v3(s.aisle * 0.96, s.rise * 0.5, 0.0),
            0.01,
        ),
        Stuff::Timber,
    );
    for r in 0..s.rows {
        let (yy, zz) = (y + s.rise * (r + 1) as f64, z - s.going * r as f64);
        for b in 0..blocks {
            let q = x[0] + pitch * b as f64;
            m.bears = true;
            put(m, step, v3(q, yy, zz), DMat3::IDENTITY);
            m.bears = false;
            put(m, bench, v3(q + s.aisle, yy, zz - 0.22), DMat3::IDENTITY);
            if r + 1 < s.rows {
                let back = zz - s.going * 0.5 - 0.001;
                put(m, half, v3(q + 0.02, yy, back), DMat3::IDENTITY);
            }
        }
    }
    Ok(places * blocks * s.rows)
}

/// Floor plan of one level as a counter-clockwise ring in (x, -z).
pub(crate) fn storey(len: f64, z: [f64; 2], elevation: f64, height: f64) -> Storey {
    let h = len * 0.5;
    Storey {
        outline: vec![v2(-h, -z[1]), v2(h, -z[1]), v2(h, -z[0]), v2(-h, -z[0])],
        holes: vec![],
        elevation,
        height,
    }
}
