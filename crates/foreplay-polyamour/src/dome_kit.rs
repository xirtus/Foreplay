// SPDX-License-Identifier: MPL-2.0
//! Domes with all their parts, at any size (`foreplay-polyamour::dome_kit`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A dome is stacked from the bottom up, and every part returns the height of its top:
//!
//! 1. [`pendentives`] lead from a square to a circle;
//! 2. [`drum`] is a wall with windows, round or with flat sides, [`peristyle`] a ring of columns
//!    before it with some bays filled, both with cornice and balustrade;
//! 3. [`shell`] is the outside skin: a [`DomeForm`] (hemisphere, pointed, bulb; round or
//!    octagonal) with ribs, lead, copper, tiles or cast-iron panels and rows of [`Lucarne`]s;
//! 4. [`inner_shell`] is the vault seen from inside, plain or with coffers and an eye;
//! 5. [`lantern`] stands on the eye and ends in a [`Finial`].
//!
//! Angles start at +Z and grow towards +X. Heights are metres above the point a part is given.
//! ```
//! # use foreplay_polyamour::{building_model::*, dome_kit::*};
//! let mut m = BuildingModel::default();
//! let form = DomeForm::round(10.0, DomeProfile::Pointed { arc: 0.8 }).with_eye(1.5);
//! let top = shell(&mut m, bevy_math::DVec3::ZERO, &ShellSpec::new(form, Cover::Lead));
//! lantern(&mut m, bevy_math::DVec3::Y * top, &LanternSpec::new(1.5, 6.0));
//! ```

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::*;
use crate::classical::*;
use crate::classical_column::*;
use crate::classical_run::*;
use crate::classical_wall::{ring_slab, surround};
use crate::roman_arch::*;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

// ---------------------------------------------------------------------------------------------
// Form

/// Section of a dome, as shares of the radius at the springing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DomeProfile {
    /// Half an ellipse `rise` high; 1 is a hemisphere.
    Round { rise: f64 },
    /// Two arcs that meet in a point, each with a radius of `arc` diameters: 0.8 is the "pointed
    /// fifth" of Florence, 0.5 a half circle.
    Pointed { arc: f64 },
    /// Onion: `swell` is how far the belly stands out over the springing, `rise` the height.
    Bulb { swell: f64, rise: f64 },
    /// Straight sides.
    Cone { rise: f64 },
    /// Hollow foot under a round top, for the caps of towers.
    Bell { rise: f64 },
}

/// Smooth line through (radius, height) points, `x` in points from the first.
fn through(k: &[(f64, f64)], rise: f64, t: f64) -> DVec2 {
    let n = k.len() - 1;
    let x = t.clamp(0.0, 1.0) * n as f64;
    let i = (x.floor() as usize).min(n - 1);
    let f = x - i as f64;
    let p = |j: isize| {
        let q = k[(i as isize + j).clamp(0, n as isize) as usize];
        v2(q.0, q.1 * rise)
    };
    let (a, b, c, d) = (p(-1), p(0), p(1), p(2));
    let q = b * 2.0
        + (c - a) * f
        + (a * 2.0 - b * 5.0 + c * 4.0 - d) * f * f
        + (b * 3.0 - a - c * 3.0 + d) * f * f * f;
    v2((q.x * 0.5).max(0.0), q.y * 0.5)
}

impl DomeProfile {
    /// Radius and height at `t`, 0 at the springing and 1 at the crown.
    pub fn at(&self, t: f64) -> DVec2 {
        match *self {
            Self::Round { rise } => {
                let (s, c) = (t * FRAC_PI_2).sin_cos();
                v2(c, s * rise)
            }
            Self::Pointed { arc } => {
                let r = (2.0 * arc).max(0.55);
                let full = ((r - 1.0) / r).acos();
                let (s, c) = (full * t).sin_cos();
                v2((r * c - (r - 1.0)).max(0.0), r * s)
            }
            Self::Cone { rise } => v2(1.0 - t, rise * t),
            Self::Bulb { swell, rise } => {
                let k = [
                    (1.0, 0.0),
                    (1.0 + 0.72 * swell, 0.11),
                    (1.0 + swell, 0.25),
                    (1.0 + 0.55 * swell, 0.42),
                    (0.66 + 0.1 * swell, 0.59),
                    (0.28, 0.74),
                    (0.09, 0.87),
                    (0.0, 1.0),
                ];
                through(&k, rise, t)
            }
            Self::Bell { rise } => {
                let k = [
                    (1.0, 0.0),
                    (0.86, 0.07),
                    (0.77, 0.20),
                    (0.72, 0.36),
                    (0.645, 0.53),
                    (0.50, 0.70),
                    (0.29, 0.86),
                    (0.0, 1.0),
                ];
                through(&k, rise, t)
            }
        }
    }
}

/// The surface of a dome over its springing centre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DomeForm {
    /// At the springing; to the corners when it has flat sides.
    pub radius: f64,
    pub profile: DomeProfile,
    /// 0 for a round dome, 8 for an octagon.
    pub sides: u32,
    /// Angle of the first corner, and of the first rib.
    pub turn: f64,
    /// Radius of the opening on top, metres.
    pub eye: f64,
}

impl DomeForm {
    pub fn round(radius: f64, profile: DomeProfile) -> Self {
        Self {
            radius,
            profile,
            sides: 0,
            turn: 0.0,
            eye: 0.0,
        }
    }
    /// Eight flat sides, one of them towards +Z.
    pub fn octagon(radius: f64, profile: DomeProfile) -> Self {
        Self {
            sides: 8,
            turn: PI / 8.0,
            ..Self::round(radius, profile)
        }
    }
    pub fn with_eye(self, eye: f64) -> Self {
        Self { eye, ..self }
    }
    fn cut(&self) -> f64 {
        let (mut a, mut b) = (0.25, 1.0);
        let e = self.eye / self.radius.max(1e-6);
        if e <= 0.0 || self.profile.at(a).x < e {
            return 1.0;
        }
        for _ in 0..50 {
            let c = (a + b) * 0.5;
            if self.profile.at(c).x > e {
                a = c;
            } else {
                b = c;
            }
        }
        a
    }
    /// Radius and height in metres at `t`, 0 at the springing and 1 at the eye.
    pub fn line(&self, t: f64) -> DVec2 {
        self.profile.at(t * self.cut()) * self.radius
    }
    /// Height of the eye over the springing.
    pub fn height(&self) -> f64 {
        self.line(1.0).y
    }
    /// How much nearer the middle a flat side is than its corners at the angle `a`.
    pub fn flat(sides: u32, turn: f64, a: f64) -> f64 {
        if sides < 3 {
            return 1.0;
        }
        let w = TAU / f64::from(sides);
        let x = (a - turn).rem_euclid(w) - w * 0.5;
        (w * 0.5).cos() / x.cos()
    }
    /// Radius and height at `t`, moved out by `d`, and the outward normal there.
    fn moved(&self, t: f64, d: f64) -> (DVec2, DVec2) {
        let cut = self.cut();
        let e = 1e-4;
        let f = |t: f64| self.profile.at((t * cut).clamp(0.0, 1.0)) * self.radius;
        let g = (f(t + e) - f(t - e)).normalize_or(DVec2::Y);
        let n = v2(g.y, -g.x);
        (f(t) + n * d, n)
    }
    /// Point at the angle `a` and height share `t`, `d` metres outside the surface.
    pub fn point(&self, a: f64, t: f64, d: f64) -> DVec3 {
        let (p, _) = self.moved(t, d);
        let r = p.x.max(0.0) * Self::flat(self.sides, self.turn, a);
        v3(r * a.sin(), p.y, r * a.cos())
    }
    pub fn normal(&self, a: f64, t: f64) -> DVec3 {
        let (_, n) = self.moved(t, 0.0);
        let a = if self.sides < 3 {
            a
        } else {
            let w = TAU / f64::from(self.sides);
            self.turn + ((a - self.turn) / w).floor() * w + w * 0.5
        };
        v3(a.sin() * n.x, n.y, a.cos() * n.x)
    }
}

// ---------------------------------------------------------------------------------------------
// Helpers other recipes may want too

/// Closed line round `mid`, a circle or a polygon with a corner at `turn`, for the functions that
/// take a [`Run`].
pub fn ring_run(mid: DVec3, radius: f64, sides: u32, turn: f64) -> Run {
    let n = if sides < 3 {
        ((radius * 5.0) as u32).clamp(32, 128)
    } else {
        sides
    };
    Run::new(
        (0..n)
            .map(|i| {
                let a = turn + TAU * f64::from(i) / f64::from(n);
                mid + v3(a.sin(), 0.0, a.cos()) * radius
            })
            .collect(),
        true,
    )
}

/// Runs a closed profile `(out, up)` round a ring, cut into stones.
#[allow(clippy::too_many_arguments)]
pub fn ring_moulding(
    m: &mut BuildingModel,
    mid: DVec3,
    radius: f64,
    sides: u32,
    turn: f64,
    profile: &[DVec2],
    stone: f64,
    stuff: Stuff,
) {
    let run = ring_run(mid, radius, sides, turn);
    for (a, b) in run.stones(stone, &[]) {
        m.once(run_profile(profile, &run.frames(a, b), false), stuff);
    }
}

/// Cornice for a ring: stands out by `out`, `h` high, reaching `back` into the wall.
pub fn ring_cornice(out: f64, h: f64, back: f64) -> Vec<DVec2> {
    let mut p = cornice_profile(out, h);
    p.extend([v2(-back, h), v2(-back, 0.0)]);
    p
}

/// Places a mesh made round the axis at every angle, each copy with its own middle as origin.
pub fn around(
    m: &mut BuildingModel,
    mid: DVec3,
    mesh: PieceMesh,
    stuff: Stuff,
    angles: impl IntoIterator<Item = f64>,
) -> Vec<u32> {
    around_far(m, mid, mesh, None, stuff, angles)
}

/// The same with a plainer mesh for pieces that are smaller than so many pixels on the screen.
fn around_far(
    m: &mut BuildingModel,
    mid: DVec3,
    mut mesh: PieceMesh,
    far: Option<(PieceMesh, f32)>,
    stuff: Stuff,
    angles: impl IntoIterator<Item = f64>,
) -> Vec<u32> {
    if mesh.indices.is_empty() {
        return Vec::new();
    }
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for v in &mesh.vertices {
        let p = DVec3::from(v.pos.map(f64::from));
        (lo, hi) = (lo.min(p), hi.max(p));
    }
    let c = (lo + hi) * 0.5;
    mesh = shifted(mesh, -c);
    let s = match far {
        Some((plain, px)) => m.shape_lods(
            vec![
                PieceLod { mesh, min_px: px },
                PieceLod {
                    mesh: shifted(plain, -c),
                    min_px: 0.0,
                },
            ],
            stuff,
        ),
        None => m.shape(mesh, stuff),
    };
    angles
        .into_iter()
        .map(|a| {
            let t = DMat3::from_rotation_y(a);
            m.place(s, mid + t * c, t, DVec3::ONE)
        })
        .collect()
}

fn turns(n: u32) -> impl Iterator<Item = f64> {
    (0..n).map(move |i| TAU * f64::from(i) / f64::from(n))
}

/// Solid patch of a surface between two angles; `section` is a closed line of `(t, d)`, up the
/// outside and down the inside.
fn patch(form: &DomeForm, a: [f64; 2], section: &[DVec2], fine: usize) -> PieceMesh {
    let n = fine.max(1);
    let at = |i: usize, q: &DVec2| form.point(a[0] + (a[1] - a[0]) * i as f64 / n as f64, q.x, q.y);
    let rows: Vec<Vec<DVec3>> = section
        .iter()
        .chain(section.first())
        .map(|q| (0..=n).map(|i| at(i, q)).collect())
        .collect();
    let mut m = skin(&rows, false);
    for (i, s) in [(0, -1.0), (n, 1.0)] {
        let ring: Vec<DVec3> = section.iter().map(|q| at(i, q)).collect();
        let e = a[if i == 0 { 0 } else { 1 }];
        join(&mut m, &lid(&ring, v3(e.cos(), 0.0, -e.sin()) * s));
    }
    outward(m)
}

/// Outline with a round or flat head, anticlockwise from the lower right corner; the foot is Y = 0.
fn opening(w: f64, h: f64, kind: Opening) -> Vec<DVec2> {
    let r = w * 0.5;
    match kind {
        Opening::Flat => vec![v2(-r, 0.0), v2(r, 0.0), v2(r, h), v2(-r, h)],
        Opening::Arched => {
            let mut p = vec![v2(-r, 0.0), v2(r, 0.0)];
            p.extend((0..=14).map(|i| {
                let a = PI * f64::from(i) / 14.0;
                v2(r * a.cos(), h - r + r * a.sin())
            }));
            p
        }
        Opening::Round => (0..28)
            .map(|i| {
                let a = TAU * f64::from(i) / 28.0;
                v2(r * a.cos(), r + r * a.sin())
            })
            .collect(),
    }
}

/// Head of a window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opening {
    Flat,
    Arched,
    /// Whole circle; the height is not used.
    Round,
}

/// Frame, glazing bars and pane of a window with its foot at the origin, looking along +Z.
pub fn glazing(m: &mut BuildingModel, w: f64, h: f64, kind: Opening) -> [u32; 2] {
    let p = opening(w, h, kind);
    let b = (w * 0.035).clamp(0.03, 0.12);
    let mut f = frame_ring(&p, b * 1.6, -0.10, 0.0, b * 0.3);
    let h = if kind == Opening::Round { w } else { h };
    let top = |x: f64| match kind {
        Opening::Flat => h,
        _ => h - w * 0.5 + (w * w * 0.25 - x * x).max(0.0).sqrt(),
    };
    let nx = (w / 0.62).round().clamp(2.0, 6.0) as i32;
    for i in 1..nx {
        let x = w * (f64::from(i) / f64::from(nx) - 0.5);
        let foot = if kind == Opening::Round {
            h - top(x)
        } else {
            0.0
        };
        join(
            &mut f,
            &soft_box(
                v3(x - b * 0.4, foot, -0.09),
                v3(x + b * 0.4, top(x), -0.02),
                0.004,
            ),
        );
    }
    let ny = (h / 0.85).round().clamp(2.0, 14.0) as i32;
    for i in 1..ny {
        let y = h * f64::from(i) / f64::from(ny);
        let r = w * 0.5;
        let up = (y - (h - r)).max(if kind == Opening::Round {
            (r - y).max(0.0)
        } else {
            0.0
        });
        let x = if kind == Opening::Flat {
            r
        } else {
            (r * r - up * up).max(0.0).sqrt()
        };
        join(
            &mut f,
            &soft_box(
                v3(-x, y - b * 0.35, -0.085),
                v3(x, y + b * 0.35, -0.025),
                0.004,
            ),
        );
    }
    [
        m.shape(f, Stuff::CastIron),
        m.shape(plate(&p, -0.07, -0.05, 0.0), Stuff::Glass),
    ]
}

/// Robed stone figure `h` high on its own small base, looking along +Z. `kind` changes the arms and
/// what it holds: 0 book, 1 staff, 2 raised arm.
pub fn statue(h: f64, kind: u32) -> PieceMesh {
    let k = h / 2.0;
    let side = if kind % 2 == 0 { 1.0 } else { -1.0 };
    // half width, half depth, height, forward
    let rows = [
        (0.30, 0.27, 0.10, 0.0),
        (0.29, 0.25, 0.35, 0.0),
        (0.25, 0.20, 0.75, 0.01),
        (0.235, 0.175, 1.02, 0.01),
        (0.21, 0.15, 1.18, 0.0),
        (0.245, 0.155, 1.38, 0.0),
        (0.265, 0.14, 1.52, -0.01),
        (0.20, 0.11, 1.60, -0.01),
        (0.075, 0.075, 1.655, 0.0),
        (0.062, 0.065, 1.71, 0.01),
    ];
    let g: Vec<Vec<DVec3>> = rows
        .iter()
        .map(|&(x, z, y, f): &(f64, f64, f64, f64)| {
            (0..32)
                .map(|i| {
                    let a = TAU * f64::from(i) / 32.0;
                    let fold = 0.075
                        * (1.25 - y).clamp(0.12, 1.0)
                        * ((a * 9.0 + y * 2.2 * side).sin() + 0.5 * (a * 5.0 - y * 3.0).sin());
                    let q = 1.0 + fold;
                    let lean = 0.035 * side * (y * 2.1).sin();
                    v3(a.sin() * x * q + lean, y, a.cos() * z * q + f) * k
                })
                .collect()
        })
        .collect();
    let mut m = skin(&g, true);
    join(
        &mut m,
        &ball(v3(0.0, 1.83, 0.025) * k, v3(0.098, 0.135, 0.118) * k, 9),
    );
    join(
        &mut m,
        &ball(v3(0.0, 1.75, 0.085) * k, v3(0.07, 0.10, 0.07) * k, 6),
    );
    let arm = |p: [DVec3; 3], r: f64| tube(&p.map(|q| q * k), r * k, 8);
    let s = side;
    join(
        &mut m,
        &arm(
            [
                v3(-0.25 * s, 1.50, 0.0),
                v3(-0.33 * s, 1.20, 0.03),
                v3(-0.14 * s, 1.14, 0.22),
            ],
            0.072,
        ),
    );
    match kind % 3 {
        2 => join(
            &mut m,
            &arm(
                [
                    v3(0.24 * s, 1.50, 0.0),
                    v3(0.42 * s, 1.66, 0.08),
                    v3(0.47 * s, 1.98, 0.14),
                ],
                0.066,
            ),
        ),
        1 => {
            join(
                &mut m,
                &arm(
                    [
                        v3(0.25 * s, 1.50, 0.0),
                        v3(0.37 * s, 1.26, 0.06),
                        v3(0.42 * s, 1.36, 0.24),
                    ],
                    0.070,
                ),
            );
            join(
                &mut m,
                &tube(
                    &[v3(0.42 * s, 0.05, 0.24) * k, v3(0.42 * s, 2.05, 0.24) * k],
                    0.024 * k,
                    6,
                ),
            );
        }
        _ => {
            join(
                &mut m,
                &arm(
                    [
                        v3(0.25 * s, 1.50, 0.0),
                        v3(0.35 * s, 1.22, 0.03),
                        v3(0.17 * s, 1.20, 0.23),
                    ],
                    0.072,
                ),
            );
            join(
                &mut m,
                &shifted(
                    soft_box(v3(-0.12, 0.0, -0.03) * k, v3(0.12, 0.30, 0.04) * k, 0.01),
                    v3(0.10 * s, 1.14, 0.24) * k,
                ),
            );
        }
    }
    // cloak over one shoulder
    join(
        &mut m,
        &tube(
            &[
                v3(0.20 * s, 1.55, 0.07) * k,
                v3(0.02, 1.30, 0.19) * k,
                v3(-0.22 * s, 1.02, 0.12) * k,
            ],
            0.06 * k,
            7,
        ),
    );
    join(
        &mut m,
        &plan_solid(&rect(0.36 * k, 0.33 * k), &worn(0.0, 0.12 * k, 0.012)),
    );
    m
}

/// Hanging garland of fruit and leaves `w` wide with tied ends; the ends are at Y = 0, the wall Z = 0.
pub fn swag(w: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let (n, sag) = (13, w * 0.20);
    for i in 0..n {
        let t = f64::from(i) / f64::from(n - 1) * 2.0 - 1.0;
        let y = -sag * (1.0 - t * t);
        let r = w * (0.045 + 0.045 * (1.0 - t * t));
        for q in 0..3 {
            let a = f64::from(i * 5 + q * 7);
            let d = v3(a.sin() * 0.35, a.cos() * 0.55, 0.25 + 0.3 * (a * 1.7).sin()) * r;
            join(
                &mut m,
                &ball(v3(t * w * 0.42, y, r * 0.35) + d, DVec3::splat(r * 0.66), 5),
            );
        }
    }
    for e in [-1.0, 1.0] {
        join(
            &mut m,
            &ball(
                v3(e * w * 0.45, 0.0, w * 0.02),
                v3(w * 0.055, w * 0.055, w * 0.04),
                6,
            ),
        );
        join(
            &mut m,
            &tube(
                &[
                    v3(e * w * 0.45, 0.0, 0.02),
                    v3(e * w * 0.48, -w * 0.13, w * 0.03),
                    v3(e * w * 0.46, -w * 0.26, 0.01),
                ],
                w * 0.028,
                6,
            ),
        );
    }
    m
}

// ---------------------------------------------------------------------------------------------
// Outer shell

/// What lies on the outside of a dome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cover {
    /// Sheets with rolled joints.
    Lead,
    /// Sheets with narrow standing seams, green.
    Copper,
    /// Rows of overlapping tiles.
    Tiles,
    /// Panels with a raised margin, painted.
    CastIron,
    /// Plain dressed stone or plaster.
    Stone(Stuff),
}

impl Cover {
    pub fn stuff(self) -> Stuff {
        match self {
            Self::Lead => Stuff::Lead,
            Self::Copper => Stuff::Verdigris,
            Self::Tiles => Stuff::Terracotta,
            Self::CastIron => Stuff::CastIron,
            Self::Stone(s) => s,
        }
    }
}

/// Raised ribs from the springing to the eye; on a dome with flat sides they sit on the corners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RibSpec {
    pub count: u32,
    /// At the bottom and at the top.
    pub width: [f64; 2],
    pub height: f64,
    /// Rounded like a lead roll when true, a stone band with a raised middle when false.
    pub rolled: bool,
    pub stuff: Stuff,
}

/// Small dormer windows in one row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lucarne {
    /// Share of the way from the springing to the eye.
    pub t: f64,
    pub count: u32,
    /// Moves the row round, as a share of the distance between two of them.
    pub shift: f64,
    pub width: f64,
    pub height: f64,
    pub head: Opening,
    pub stuff: Stuff,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShellSpec {
    pub form: DomeForm,
    pub cover: Cover,
    pub thick: f64,
    /// Sheets across a bay (between two ribs) and from the bottom to the top.
    pub sheets: [u32; 2],
    /// Bays when there are no ribs and no flat sides.
    pub bays: u32,
    pub ribs: Option<RibSpec>,
    pub lucarnes: Vec<Lucarne>,
}

impl ShellSpec {
    /// Sheets of about a tenth of the radius, no ribs, no windows.
    pub fn new(form: DomeForm, cover: Cover) -> Self {
        let bays = if form.sides > 2 { form.sides } else { 16 };
        let size = (form.radius * 0.11).clamp(0.4, 2.2);
        let n = |l: f64| (l / size).round().clamp(1.0, 40.0) as u32;
        Self {
            form,
            cover,
            thick: (form.radius * 0.012).clamp(0.04, 0.3),
            sheets: [
                n(TAU * form.radius / f64::from(bays)),
                n(form.height() * 1.25).max(3),
            ],
            bays,
            ribs: None,
            lucarnes: Vec::new(),
        }
    }
    pub fn check(&self) -> Result<(), ClassicalError> {
        let f = &self.form;
        check_size("dome radius", f.radius, 0.2, 80.0)?;
        check_size("eye of the dome", f.eye, 0.0, f.radius * 0.9)?;
        check_count("sheets across", self.sheets[0], 1, 60)?;
        check_count("sheets up", self.sheets[1], 1, 80)
    }
}

/// Lays the outer shell springing at `mid`. Returns the height of the eye above `mid`.
pub fn shell(m: &mut BuildingModel, mid: DVec3, s: &ShellSpec) -> f64 {
    let f = &s.form;
    let stuff = s.cover.stuff();
    let bays = match (f.sides, s.ribs) {
        (0..3, Some(r)) => r.count.max(1),
        (0..3, None) => s.bays.max(1),
        _ => f.sides,
    };
    let (na, nt) = (s.sheets[0].max(1), s.sheets[1].max(1));
    let w = TAU / f64::from(bays);
    let fine = if f.sides > 2 {
        1
    } else {
        ((w / f64::from(na)) / 0.05).ceil().clamp(1.0, 8.0) as usize
    };
    let len = f.height() * 1.2 / f64::from(nt);
    for j in 0..nt {
        let (t0, t1) = (
            f64::from(j) / f64::from(nt),
            f64::from(j + 1) / f64::from(nt),
        );
        let dt = t1 - t0;
        let mut p: Vec<DVec2> = Vec::new();
        let mm = |x: f64| x / len * dt;
        match s.cover {
            Cover::Lead | Cover::Copper => {
                // the foot laps over the sheet below
                p.push(v2(t0 - mm(0.05), 0.020));
                p.push(v2(t0 - mm(0.05), 0.045));
                p.extend((1..=6).map(|i| {
                    v2(
                        t0 + dt * f64::from(i) / 6.0,
                        0.012 * (1.0 - f64::from(i) / 6.0),
                    )
                }));
            }
            Cover::Tiles => {
                let rows = (len / 0.42).round().max(1.0);
                for i in 0..rows as usize {
                    let a = t0 + dt * i as f64 / rows;
                    p.extend([v2(a, 0.0), v2(a, 0.035), v2(a + dt / rows, 0.0)]);
                }
            }
            Cover::CastIron => {
                let e = mm((len * 0.10).min(0.14));
                p.extend([v2(t0, 0.05), v2(t0 + e, 0.055), v2(t0 + e * 1.3, 0.0)]);
                p.extend(
                    (1..5).map(|i| v2(t0 + e * 1.3 + (dt - 2.6 * e) * f64::from(i) / 5.0, 0.0)),
                );
                p.extend([v2(t1 - e * 1.3, 0.0), v2(t1 - e, 0.055), v2(t1, 0.05)]);
            }
            Cover::Stone(_) => {
                let e = mm(0.012);
                p.push(v2(t0, -0.012));
                p.push(v2(t0 + e, 0.0));
                p.extend((1..5).map(|i| v2(t0 + dt * f64::from(i) / 5.0, 0.0)));
                p.extend([v2(t1 - e, 0.0), v2(t1, -0.012)]);
            }
        }
        p.extend(
            (0..=3)
                .rev()
                .map(|i| v2(t0 + dt * f64::from(i) / 3.0, -s.thick)),
        );
        for k in 0..na {
            let a = [k, k + 1].map(|k| f.turn + w * f64::from(k) / f64::from(na));
            // from afar the rows of tiles are left to the colour
            let far = (s.cover == Cover::Tiles).then(|| {
                let q: Vec<DVec2> = (0..=4)
                    .map(|i| v2(t0 + dt * f64::from(i) / 4.0, 0.017))
                    .chain(
                        (0..=3)
                            .rev()
                            .map(|i| v2(t0 + dt * f64::from(i) / 3.0, -s.thick)),
                    )
                    .collect();
                (patch(f, a, &q, fine), 260.0)
            });
            around_far(m, mid, patch(f, a, &p, fine), far, stuff, turns(bays));
        }
    }
    let bears = m.bears;
    m.bears = false;
    let up = (nt * 3).clamp(12, 48) as usize;
    let meridian = |a: f64, d: f64| -> Vec<DVec3> {
        (0..=up)
            .map(|i| f.point(a, i as f64 / up as f64, d))
            .collect()
    };
    // joints that run up the dome; fewer of them where they come close together
    let roll = match s.cover {
        Cover::Lead => 0.050,
        Cover::Copper => 0.028,
        Cover::CastIron => 0.07,
        _ => 0.0,
    };
    if roll > 0.0 {
        for k in 0..na {
            if k == 0 && (s.ribs.is_some()) {
                continue;
            }
            let a = f.turn + w * f64::from(k) / f64::from(na);
            let r = roll * (f.radius / 12.0).clamp(0.35, 1.3);
            around(
                m,
                mid,
                tube(&meridian(a, r * 0.4), r, 6),
                stuff,
                turns(bays),
            );
        }
    }
    if let Some(r) = s.ribs {
        let h = r.height;
        // half section, (out, across) as shares
        let sec: Vec<DVec2> = if r.rolled {
            (0..=10)
                .map(|i| {
                    let a = PI * f64::from(i) / 10.0;
                    v2(a.sin(), -a.cos())
                })
                .collect()
        } else {
            vec![
                v2(0.0, -1.0),
                v2(0.55, -0.96),
                v2(0.60, -0.90),
                v2(0.60, -0.62),
                v2(0.95, -0.55),
                v2(1.0, -0.48),
                v2(1.0, 0.48),
                v2(0.95, 0.55),
                v2(0.60, 0.62),
                v2(0.60, 0.90),
                v2(0.55, 0.96),
                v2(0.0, 1.0),
            ]
        };
        let corner = f.sides > 2;
        for j in 0..nt {
            let n = 6;
            let rows_at = |i: i32| {
                let t = (f64::from(j) + f64::from(i) / f64::from(n)) / f64::from(nt);
                let wide = (r.width[0] + (r.width[1] - r.width[0]) * t) * 0.5;
                let (q, nn) = f.moved(t, 0.0);
                let (o, side) = (
                    v3(f.turn.sin(), 0.0, f.turn.cos()),
                    v3(f.turn.cos(), 0.0, -f.turn.sin()),
                );
                let at = o * q.x + DVec3::Y * q.y;
                let out = o * nn.x + DVec3::Y * nn.y;
                let bend = if corner {
                    wide * (PI / f64::from(f.sides)).sin()
                } else {
                    0.0
                };
                let mut ring: Vec<DVec3> = sec
                    .iter()
                    .map(|p| at + out * (p.x * h - bend * p.y.abs()) + side * p.y * wide)
                    .collect();
                ring.push(at - out * 0.25 + side * wide * 0.9);
                ring.push(at - out * 0.25 - side * wide * 0.9);
                (ring, out)
            };
            let cut: Vec<(Vec<DVec3>, DVec3)> = (0..=n).map(rows_at).collect();
            let rows: Vec<Vec<DVec3>> = cut.iter().map(|c| c.0.clone()).collect();
            let mut mesh = skin(&rows, true);
            for (e, k) in [(0usize, 1usize), (n as usize, n as usize - 1)] {
                join(
                    &mut mesh,
                    &lid(&rows[e], (rows[e][0] - rows[k][0]).normalize_or(DVec3::Y)),
                );
            }
            around(
                m,
                mid,
                outward(mesh),
                r.stuff,
                turns(if corner { f.sides } else { r.count }),
            );
        }
    }
    for l in &s.lucarnes {
        let gap = TAU / f64::from(l.count.max(1));
        let p = opening(l.width, l.height, l.head);
        let tall = if l.head == Opening::Round {
            l.width
        } else {
            l.height
        };
        // the front stands where its foot leaves the shell; the back goes in until the shell covers it
        let half = tall / f.height().max(0.1) * 0.5;
        let (lo, hi) = (f.line((l.t - half).max(0.0)), f.line((l.t + half).min(1.0)));
        let front =
            lo.x * DomeForm::flat(f.sides, 0.0, PI / f64::from(f.sides.max(3))) + 0.10 * l.width;
        let deep = (lo.x - hi.x).abs() + 0.5 * l.width;
        let b = l.width * 0.17;
        let big: Vec<DVec2> = opening(
            l.width + 2.0 * b,
            tall + if l.head == Opening::Round { 2.0 * b } else { b },
            l.head,
        );
        let big: Vec<DVec2> = if l.head == Opening::Round {
            big.iter().map(|q| *q - v2(0.0, b)).collect()
        } else {
            big
        };
        let mut body = plate(&big, -deep, -0.02, 0.01);
        join(&mut body, &frame_ring(&big, b, -0.03, b * 0.6, b * 0.35));
        let hw = l.width * 0.5 + b * 1.7;
        join(
            &mut body,
            &soft_box(
                v3(-hw, -b * 1.3, -deep * 0.4),
                v3(hw, -b * 0.7 + 0.02, b * 0.9),
                0.01,
            ),
        );
        let at = v3(0.0, lo.y, front);
        let a0 = f.turn + gap * l.shift;
        let angles: Vec<f64> = (0..l.count).map(|i| a0 + gap * f64::from(i)).collect();
        around(m, mid, shifted(body, at), l.stuff, angles.iter().copied());
        around(
            m,
            mid,
            shifted(plate(&p, -0.02, 0.012, 0.0), at),
            Stuff::Dark,
            angles,
        );
    }
    m.bears = bears;
    f.height()
}

// ---------------------------------------------------------------------------------------------
// Inner shell and pendentives

/// Vault under a dome, seen from inside.
#[derive(Clone, Debug, PartialEq)]
pub struct InnerSpec {
    pub form: DomeForm,
    /// Stones round and from the springing to the eye.
    pub stones: [u32; 2],
    pub thick: f64,
    pub coffer: Option<Coffer>,
    pub stuff: Stuff,
}

/// Lays the inner shell; its surface is the form, the stones lie outside it. Returns the stones.
pub fn inner_shell(m: &mut BuildingModel, mid: DVec3, s: &InnerSpec) -> Vec<u32> {
    let at = |u: f64, v: f64, d: f64| mid + s.form.point(s.form.turn + TAU * u, v, d);
    vault_web(m, &at, s.stones, s.thick, s.coffer, 3, true, s.stuff)
}

/// Four curved triangles from a square of the half side `half` up to the circle that touches its
/// sides. `mid` is the middle at the springing of the arches; the circle lies `half` above it, which
/// is returned. `n` stones along and up each.
pub fn pendentives(
    m: &mut BuildingModel,
    mid: DVec3,
    half: f64,
    thick: f64,
    n: [u32; 2],
    stuff: Stuff,
) -> f64 {
    let e = 0.012;
    for q in 0..4 {
        let at = |u: f64, v: f64, d: f64| {
            let a = e + (FRAC_PI_2 - 2.0 * e) * u;
            let c = a.sin().max(a.cos());
            let low = half * (2.0 - 1.0 / (c * c)).max(0.0).sqrt();
            let y = low + (half - low) * v;
            let r = (2.0 * half * half - y * y).max(0.0).sqrt();
            let b = a + FRAC_PI_2 * f64::from(q);
            let o = v3(r * b.sin(), y, r * b.cos());
            mid + o * (1.0 + d / (half * std::f64::consts::SQRT_2))
        };
        vault_web(m, &at, n, thick, None, 4, false, stuff);
    }
    half
}

// ---------------------------------------------------------------------------------------------
// Drum and peristyle

/// Windows of a drum, one in every bay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrumWindow {
    pub width: f64,
    /// With its head.
    pub height: f64,
    /// Over the foot of the drum.
    pub sill: f64,
    pub head: Opening,
    /// Every how many bays one stands; 1 for all.
    pub every: u32,
}

/// Wall in a ring.
#[derive(Clone, Debug, PartialEq)]
pub struct DrumSpec {
    /// Outer face; to the corners when it has flat sides.
    pub radius: f64,
    pub height: f64,
    pub thick: f64,
    /// 0 for round.
    pub sides: u32,
    /// Bays all round; a multiple of `sides`.
    pub bays: u32,
    /// Angle of the first corner; bay 0 starts here.
    pub turn: f64,
    pub window: Option<DrumWindow>,
    /// Order and width of the pilasters between the bays.
    pub pilaster: Option<(Order, f64)>,
    /// Height of the cornice on top; it is part of `height`.
    pub cornice: f64,
    /// Height of the plinth at the foot.
    pub plinth: f64,
    pub course: f64,
    pub stuff: Stuff,
}

impl DrumSpec {
    /// Plain round wall; the middle of bay 0 looks along +Z.
    pub fn new(radius: f64, height: f64, bays: u32, stuff: Stuff) -> Self {
        Self {
            radius,
            height,
            thick: (radius * 0.08).clamp(0.3, 2.0),
            sides: 0,
            bays,
            turn: -PI / f64::from(bays.max(1)),
            window: None,
            pilaster: None,
            cornice: height * 0.10,
            plinth: height * 0.08,
            course: (height * 0.09).clamp(0.25, 0.8),
            stuff,
        }
    }
    pub fn check(&self) -> Result<(), ClassicalError> {
        check_size("drum radius", self.radius, 0.2, 90.0)?;
        check_size("drum height", self.height, 0.2, 80.0)?;
        check_count("drum bays", self.bays, 3, 256)?;
        if self.sides > 2 && self.bays % self.sides != 0 {
            return Err(ClassicalError::Count {
                what: "drum bays (a multiple of the sides)",
                value: self.bays,
                min: self.sides,
                max: self.sides * 8,
            });
        }
        Ok(())
    }
    /// Cells of the bays with their feet at `foot`.
    pub fn cells(&self, foot: DVec3) -> Vec<Cell> {
        let n = self.bays;
        let w = TAU / f64::from(n);
        if self.sides > 2 {
            let k = (n / self.sides).max(1);
            let pts: Vec<DVec3> = (0..self.sides)
                .map(|i| {
                    let a = self.turn + TAU * f64::from(i) / f64::from(self.sides);
                    foot + v3(a.sin(), 0.0, a.cos()) * self.radius
                })
                .collect();
            ring_cells(&pts)
                .into_iter()
                .flat_map(|c| {
                    (0..k).map(move |i| {
                        c.part(f64::from(i) / f64::from(k), f64::from(i + 1) / f64::from(k))
                    })
                })
                .collect()
        } else {
            let pts: Vec<DVec3> = (0..n)
                .map(|i| {
                    let a = self.turn + w * f64::from(i);
                    foot + v3(a.sin(), 0.0, a.cos()) * self.radius
                })
                .collect();
            ring_cells(&pts)
        }
    }
}

/// Wall of one bay with a window in the middle, from the foot of the cell up to `height`.
pub fn window_bay(
    m: &mut BuildingModel,
    cell: &Cell,
    height: f64,
    thick: f64,
    course: f64,
    w: &DrumWindow,
    glass: [u32; 2],
    stuff: Stuff,
) {
    let wide = cell.width();
    let all = |_: DVec2| true;
    let size = v2((course * 2.2).min(wide * 0.5), course);
    let r = w.width * 0.5;
    let wear = 0.012;
    match w.head {
        Opening::Flat => {
            let hole = [
                v2(wide * 0.5 - r, w.sill),
                v2(wide * 0.5 + r, w.sill + w.height),
            ];
            wall_bay(
                m,
                cell,
                [0.0, height],
                thick,
                size,
                Some(hole),
                wear,
                stuff,
                &all,
            );
        }
        Opening::Arched => {
            if w.sill > 0.02 {
                wall_bay(m, cell, [0.0, w.sill], thick, size, None, wear, stuff, &all);
            }
            let depth = (r * 0.38).min((wide * 0.5 - r) * 0.85).max(0.05);
            let ring = ArchRing {
                wear,
                ..ArchRing::new(w.width, depth, 11)
            };
            let bay = ArcadeSpec {
                height: height - w.sill,
                spring: w.height - r,
                ring,
                thick,
                course,
                length: course * 2.4,
                wear,
                impost: 0.0,
                rings: 1,
                stuff,
            };
            arcade_bay(m, &cell.moved(0.0, w.sill), &bay, &all);
        }
        Opening::Round => {
            // eight stones round the circle, and courses above and below
            let k = r * 1.45;
            let c = v2(wide * 0.5, w.sill + r);
            let (y0, y1) = (c.y - k, c.y + k);
            if y0 > 0.03 {
                wall_bay(m, cell, [0.0, y0], thick, size, None, wear, stuff, &all);
            }
            if height - y1 > 0.03 {
                wall_bay(m, cell, [y1, height], thick, size, None, wear, stuff, &all);
            }
            for (a, b) in [(0.0, c.x - k), (c.x + k, wide)] {
                if b - a > 0.05 {
                    let p = cell.part(a / wide, b / wide);
                    wall_bay(
                        m,
                        &p,
                        [y0.max(0.0), y1.min(height)],
                        thick,
                        size,
                        None,
                        wear,
                        stuff,
                        &all,
                    );
                }
            }
            for i in 0..8 {
                let a0 = PI * 0.25 * f64::from(i);
                let sq = |a: f64| {
                    let d = v2(a.cos(), a.sin());
                    c + d * k / d.x.abs().max(d.y.abs())
                };
                let mut p = vec![sq(a0), sq(a0 + PI * 0.25)];
                p.extend((0..=4).rev().map(|j| {
                    c + v2(
                        (a0 + PI * 0.0625 * f64::from(j)).cos(),
                        (a0 + PI * 0.0625 * f64::from(j)).sin(),
                    ) * r
                }));
                stone(m, cell, &p, [-thick, 0.0], wear, stuff);
            }
            let bears = m.bears;
            m.bears = false;
            let out: Vec<DVec2> = opening(w.width + r * 0.5, 0.0, Opening::Round)
                .iter()
                .map(|q| *q - v2(0.0, r * 0.25))
                .collect();
            let s = m.shape(frame_ring(&out, r * 0.25, -0.05, r * 0.10, r * 0.12), stuff);
            m.stand(s, cell.at(c.x, w.sill, 0.0), cell.yaw());
            m.bears = bears;
        }
    }
    let bears = m.bears;
    m.bears = false;
    for g in glass {
        m.stand(g, cell.at(wide * 0.5, w.sill, -thick * 0.55), cell.yaw());
    }
    m.bears = bears;
}

/// Builds a drum with its foot at `foot`. Returns its height.
pub fn drum(m: &mut BuildingModel, foot: DVec3, s: &DrumSpec) -> f64 {
    let wall = s.height - s.cornice;
    let glass = s.window.map(|w| glazing(m, w.width, w.height, w.head));
    let all = |_: DVec2| true;
    for (i, cell) in s.cells(foot).iter().enumerate() {
        match (s.window, glass) {
            (Some(w), Some(g)) if i as u32 % w.every.max(1) == 0 => {
                window_bay(m, cell, wall, s.thick, s.course, &w, g, s.stuff);
            }
            _ => wall_bay(
                m,
                cell,
                [0.0, wall],
                s.thick,
                v2((s.course * 2.2).min(cell.width() * 0.5), s.course),
                None,
                0.012,
                s.stuff,
                &all,
            ),
        }
    }
    if let (Some(w), 0..3) = (s.window.filter(|w| w.head == Opening::Flat), s.sides) {
        let sh = m.shape(surround(w.width, w.height, w.width * 0.16), s.stuff);
        for (i, c) in s.cells(foot).iter().enumerate() {
            if i as u32 % w.every.max(1) == 0 {
                m.stand(sh, c.at(c.width() * 0.5, w.sill, 0.0), c.yaw());
            }
        }
    }
    let out = s.pilaster.map_or(0.0, |p| p.1 * 0.22);
    if let Some((order, w)) = s.pilaster {
        let spec = ColumnSpec {
            height: Some(wall - s.plinth),
            fluted: false,
            ..ColumnSpec::new(order, w / 0.88, s.stuff)
        };
        let p = pilaster_shapes(m, &spec, w, out);
        for c in s.cells(foot) {
            // round drums carry one at every joint, flat ones keep clear of the corners
            let places: Vec<(DVec3, f64)> = if s.sides > 2 {
                vec![
                    (c.at(w * 0.62, s.plinth, 0.0), c.yaw()),
                    (c.at(c.width() - w * 0.62, s.plinth, 0.0), c.yaw()),
                ]
            } else {
                vec![(c.a + DVec3::Y * s.plinth, c.na.x.atan2(c.na.z))]
            };
            for (q, yaw) in places {
                stand_column(m, &p, q, yaw, DVec3::ONE);
            }
        }
    }
    let bears = m.bears;
    m.bears = false;
    if s.plinth > 0.0 {
        let o = out + 0.05;
        let b = (s.plinth * 0.12).min(0.05);
        ring_moulding(
            m,
            foot,
            s.radius,
            s.sides,
            s.turn,
            &[
                v2(-0.05, 0.0),
                v2(o, 0.0),
                v2(o, s.plinth - b * 2.0),
                v2(o - b, s.plinth - b * 0.5),
                v2(o - b * 2.0, s.plinth),
                v2(-0.05, s.plinth),
            ],
            2.2,
            s.stuff,
        );
    }
    m.bears = bears;
    if s.cornice > 0.0 {
        let p = ring_cornice(out + s.cornice * 0.75, s.cornice, s.thick);
        ring_moulding(
            m,
            foot + DVec3::Y * wall,
            s.radius,
            s.sides,
            s.turn,
            &p,
            1.8,
            s.stuff,
        );
    }
    s.height
}

/// Ring of columns before a drum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeristyleSpec {
    /// Of the middles of the columns.
    pub radius: f64,
    /// Outer face of the wall behind.
    pub wall: f64,
    pub count: u32,
    pub column: ColumnSpec,
    /// Every n-th gap is a solid pier with a niche, as at St Paul's; 0 for none.
    pub solid_every: u32,
    /// Height of the block under the columns.
    pub pedestal: f64,
    /// Height of the balustrade over the cornice; 0 for none.
    pub balustrade: f64,
}

impl PeristyleSpec {
    /// Height of the top of the cornice over the foot.
    pub fn height(&self) -> f64 {
        self.pedestal
            + self.column.full_height()
            + self.column.order.canon().entablature() * self.column.diameter
    }
    pub fn check(&self) -> Result<(), ClassicalError> {
        check_size("peristyle radius", self.radius, 0.3, 90.0)?;
        check_size(
            "wall behind the peristyle",
            self.wall,
            0.1,
            self.radius - self.column.diameter * 0.5,
        )?;
        check_count("peristyle columns", self.count, 4, 128)?;
        let gap = TAU * self.radius / f64::from(self.count);
        check_size("column diameter", self.column.diameter, 0.03, gap * 0.8)
    }
}

/// Stands the columns with their entablature, floor, ceiling and balustrade. The middle of a gap
/// looks along +Z. Returns the height of the top of the cornice.
pub fn peristyle(m: &mut BuildingModel, foot: DVec3, s: &PeristyleSpec) -> f64 {
    let (n, d, st) = (s.count, s.column.diameter, s.column.stuff);
    let gap = TAU / f64::from(n);
    let h = s.column.full_height();
    let run = ring_run(foot + DVec3::Y * s.pedestal, s.radius, 0, 0.0);
    let l = run.length();
    let axes: Vec<f64> = (0..n)
        .map(|i| (f64::from(i) + 0.5) / f64::from(n) * l)
        .collect();
    if s.pedestal > 0.0 {
        ring_slab(
            m,
            foot,
            [s.wall, s.radius + d * 0.78],
            [0.0, TAU],
            [0.0, s.pedestal],
            n as usize,
            0.02,
            st,
        );
    }
    colonnade(
        m,
        &run,
        &ColonnadeSpec {
            column: s.column,
            axes: axes.clone(),
            triglyphs_between: 2,
            tall: 1.0,
            back: d * 0.42,
            stone: 2.0,
            crown: true,
        },
    );
    let top = s.height();
    let over = s.pedestal + h;
    ring_slab(
        m,
        foot,
        [s.wall - 0.05, s.radius - d * 0.40],
        [0.0, TAU],
        [over + 0.02, over + d * 0.5],
        n as usize,
        0.006,
        st,
    );
    // floor of the gallery on top
    ring_slab(
        m,
        foot,
        [s.wall - 0.4, s.radius - d * 0.35],
        [0.0, TAU],
        [top - d * 0.3, top - 0.02],
        n as usize,
        0.01,
        st,
    );
    if s.solid_every > 0 {
        let e = s.solid_every;
        let clear = gap - d * 0.62 / s.radius * 2.0;
        let (r0, r1) = (s.wall - 0.05, s.radius - d * 0.20);
        let cell_w = 2.0 * r1 * (clear * 0.5).sin();
        let all = |_: DVec2| true;
        for i in (0..n).filter(|i| i % e == e / 2) {
            let a = gap * f64::from(i);
            let base = foot + DVec3::Y * s.pedestal;
            let p = |t: f64| base + v3((a + t).sin(), 0.0, (a + t).cos()) * r1;
            let cell = Cell::flat(p(-clear * 0.5), p(clear * 0.5));
            let w = cell_w * 0.58;
            let sill = h * 0.10;
            let deep = (w * 0.42).min((r1 - r0) * 0.6);
            let niche = DrumWindow {
                width: w,
                height: h * 0.62,
                sill,
                head: Opening::Arched,
                every: 1,
            };
            // the arch without glass, then a rounded back
            let c2 = (h * 0.075).clamp(0.2, 0.9);
            wall_bay(
                m,
                &cell,
                [0.0, sill],
                deep,
                v2(cell_w * 0.5, c2),
                None,
                0.01,
                st,
                &all,
            );
            arcade_bay(
                m,
                &cell.moved(0.0, sill),
                &ArcadeSpec {
                    height: h - sill,
                    spring: niche.height - w * 0.5,
                    ring: ArchRing::new(w, (cell_w - w) * 0.36, 9),
                    thick: deep,
                    course: c2,
                    length: cell_w,
                    wear: 0.01,
                    impost: 0.0,
                    rings: 1,
                    stuff: st,
                },
                &all,
            );
            around(
                m,
                base,
                plan_solid(
                    &sector(r0, r1 - deep, -clear * 0.5, clear * 0.5, 4),
                    &worn(0.0, h, 0.0),
                ),
                st,
                [a],
            );
        }
    }
    if s.balustrade > 0.0 {
        let b = ring_run(foot + DVec3::Y * top, s.radius + d * 0.30, 0, 0.0);
        let posts: Vec<f64> = (0..n)
            .map(|i| (f64::from(i) + 0.5) / f64::from(n) * b.length())
            .collect();
        balustrade(
            m,
            &b,
            &posts,
            &BalustradeSpec {
                post: d * 1.0,
                ..BalustradeSpec::new(s.balustrade, st)
            },
        );
    }
    top
}

// ---------------------------------------------------------------------------------------------
// Lantern and finials

/// What stands on the very top.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finial {
    None,
    Ball,
    BallCross,
    Cross,
    Spike,
    Pineapple,
    /// Crescent on three balls.
    Crescent,
}

/// Puts a finial `h` high on `at`; crosses look along +Z.
pub fn finial(m: &mut BuildingModel, at: DVec3, h: f64, kind: Finial, stuff: Stuff) {
    let bears = m.bears;
    m.bears = false;
    let foot = |r: f64, y: f64| {
        vec![
            v2(r, 0.0),
            v2(r * 0.95, y * 0.25),
            v2(r * 0.45, y * 0.45),
            v2(r * 0.38, y * 0.8),
            v2(r * 0.6, y),
        ]
    };
    let cross = |y0: f64, y1: f64| {
        let (l, t) = (y1 - y0, (y1 - y0) * 0.055);
        let y = y0 + l * 0.64;
        let mut c = soft_box(v3(-t, y0, -t * 0.8), v3(t, y1, t * 0.8), t * 0.3);
        join(
            &mut c,
            &soft_box(
                v3(-l * 0.30, y - t, -t * 0.75),
                v3(l * 0.30, y + t, t * 0.75),
                t * 0.3,
            ),
        );
        // wider ends
        for (x, yy, a, b) in [
            (-l * 0.30, y, t * 0.6, t * 1.9),
            (l * 0.30, y, t * 0.6, t * 1.9),
            (0.0, y1, t * 1.9, t * 0.6),
        ] {
            join(
                &mut c,
                &soft_box(v3(x - a, yy - b, -t), v3(x + a, yy + b, t), t * 0.3),
            );
        }
        join(
            &mut c,
            &ball(v3(0.0, y, 0.0), v3(t * 1.7, t * 1.7, t * 1.2), 7),
        );
        c
    };
    let mesh = match kind {
        Finial::None => PieceMesh::default(),
        Finial::Ball => {
            let mut a = turned(&foot(h * 0.35, h * 0.3), 20);
            join(
                &mut a,
                &ball(v3(0.0, h * 0.64, 0.0), DVec3::splat(h * 0.36), 14),
            );
            a
        }
        Finial::BallCross => {
            let r = h * 0.135;
            let mut a = turned(&foot(r * 0.9, h * 0.16), 24);
            join(
                &mut a,
                &ball(v3(0.0, h * 0.15 + r, 0.0), DVec3::splat(r), 18),
            );
            join(
                &mut a,
                &turned(
                    &[
                        v2(r * 0.42, h * 0.40),
                        v2(r * 0.30, h * 0.43),
                        v2(r * 0.22, h * 0.47),
                    ],
                    14,
                ),
            );
            join(&mut a, &cross(h * 0.44, h));
            a
        }
        Finial::Cross => {
            let mut a = turned(&foot(h * 0.12, h * 0.2), 18);
            join(&mut a, &cross(h * 0.18, h));
            a
        }
        Finial::Spike => {
            let mut a = turned(&foot(h * 0.12, h * 0.2), 16);
            join(
                &mut a,
                &ball(v3(0.0, h * 0.26, 0.0), DVec3::splat(h * 0.09), 10),
            );
            join(
                &mut a,
                &turned(
                    &[v2(h * 0.035, h * 0.33), v2(h * 0.02, h * 0.7), v2(0.0, h)],
                    10,
                ),
            );
            a
        }
        Finial::Crescent => {
            let mut a = turned(&foot(h * 0.10, h * 0.12), 16);
            for (y, r) in [(0.20, 0.10), (0.37, 0.075), (0.50, 0.055)] {
                join(&mut a, &ball(v3(0.0, h * y, 0.0), DVec3::splat(h * r), 10));
            }
            let p: Vec<DVec3> = (0..=20)
                .map(|i| {
                    let t = -2.5 + 5.0 * f64::from(i) / 20.0 - FRAC_PI_2;
                    v3(t.cos(), t.sin(), 0.0) * h * 0.17 + v3(0.0, h * 0.78, 0.0)
                })
                .collect();
            for (i, w) in p.windows(2).enumerate() {
                let k = 1.0 - ((i as f64 + 0.5) / 10.0 - 1.0).abs();
                join(&mut a, &tube(w, h * (0.006 + 0.030 * k), 8));
            }
            a
        }
        Finial::Pineapple => {
            let r = h * 0.27;
            let mut a = turned(&foot(r * 0.9, h * 0.24), 20);
            join(
                &mut a,
                &ball(v3(0.0, h * 0.56, 0.0), v3(r, h * 0.33, r), 14),
            );
            // scales in spirals
            for j in 0..9 {
                let e = -1.15 + 2.4 * f64::from(j) / 9.0;
                let k = ((e.cos() * 13.0) as i32).max(3);
                for i in 0..k {
                    let q = TAU * (f64::from(i) + 0.5 * f64::from(j % 2)) / f64::from(k);
                    let c = v3(
                        q.sin() * e.cos() * r,
                        h * 0.56 + e.sin() * h * 0.33,
                        q.cos() * e.cos() * r,
                    );
                    join(&mut a, &ball(c, DVec3::splat(r * 0.17), 4));
                }
            }
            join(
                &mut a,
                &turned(
                    &[v2(r * 0.30, h * 0.86), v2(r * 0.42, h * 0.93), v2(0.0, h)],
                    10,
                ),
            );
            a
        }
    };
    m.once(shifted(mesh, at), stuff);
    m.bears = bears;
}

/// Little temple on the eye of a dome.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LanternSpec {
    /// Of the columns' middles, or of the core when there are none.
    pub radius: f64,
    /// From the foot to the top of the small dome, without the finial.
    pub height: f64,
    /// Openings all round.
    pub bays: u32,
    /// 0, 1 or 2 columns between two openings.
    pub columns: u32,
    pub order: Order,
    /// Shares of the height: gallery at the foot, order, attic; the small dome takes the rest.
    pub parts: [f64; 3],
    /// Volutes against the attic.
    pub scrolls: bool,
    pub cap: DomeProfile,
    pub cover: Cover,
    pub finial: Finial,
    pub finial_height: f64,
    pub finial_stuff: Stuff,
    pub stuff: Stuff,
}

impl LanternSpec {
    pub fn new(radius: f64, height: f64) -> Self {
        Self {
            radius,
            height,
            bays: 8,
            columns: 1,
            order: Order::Corinthian,
            parts: [0.08, 0.54, 0.16],
            scrolls: true,
            cap: DomeProfile::Round { rise: 1.1 },
            cover: Cover::Lead,
            finial: Finial::BallCross,
            finial_height: height * 0.3,
            finial_stuff: Stuff::Gilt,
            stuff: Stuff::Limestone,
        }
    }
    pub fn check(&self) -> Result<(), ClassicalError> {
        check_size("lantern radius", self.radius, 0.15, 20.0)?;
        check_size(
            "lantern height",
            self.height,
            self.radius,
            self.radius * 14.0,
        )?;
        check_count("lantern bays", self.bays, 4, 32)?;
        check_size(
            "sum of the lantern's parts",
            self.parts.iter().sum(),
            0.2,
            0.95,
        )
    }
}

/// Builds a lantern on `at`. Returns the height of its finial's top.
pub fn lantern(m: &mut BuildingModel, at: DVec3, s: &LanternSpec) -> f64 {
    let [y0, y1, y2] = {
        let p = s.parts.map(|p| p * s.height);
        [p[0], p[0] + p[1], p[0] + p[1] + p[2]]
    };
    let (r, n, st) = (s.radius, s.bays, s.stuff);
    let k = s.order.canon();
    let d = (y1 - y0) / (k.height + k.entablature());
    // gallery floor
    ring_moulding(
        m,
        at,
        r * 1.18,
        0,
        0.0,
        &ring_cornice(r * 0.10, y0, r * 0.9),
        1.2,
        st,
    );
    let core = if s.columns > 0 { r - d * 0.95 } else { r };
    let gap = TAU / f64::from(n);
    let wide = core * gap;
    let order_h = d * k.height;
    let window = DrumWindow {
        width: wide * if s.columns > 0 { 0.52 } else { 0.62 },
        height: order_h * 0.80,
        sill: order_h * 0.06,
        head: Opening::Arched,
        every: 1,
    };
    drum(
        m,
        at + DVec3::Y * y0,
        &DrumSpec {
            thick: core * 0.22,
            cornice: if s.columns > 0 {
                0.0
            } else {
                y1 - y0 - order_h
            },
            plinth: 0.0,
            course: order_h * 0.11,
            window: Some(window),
            ..DrumSpec::new(core, if s.columns > 0 { order_h } else { y1 - y0 }, n, st)
        },
    );
    if s.columns > 0 {
        let run = ring_run(at + DVec3::Y * y0, r, 0, 0.0);
        let l = run.length();
        let mut axes = Vec::new();
        for i in 0..n {
            let a = (f64::from(i) + 0.5) / f64::from(n) * l;
            if s.columns == 1 {
                axes.push(a);
            } else {
                let e = (d * 0.72).min(l / f64::from(n) * 0.24);
                axes.extend([a - e, a + e]);
            }
        }
        colonnade(
            m,
            &run,
            &ColonnadeSpec {
                column: ColumnSpec {
                    fluted: false,
                    ..ColumnSpec::new(s.order, d, st)
                },
                axes,
                triglyphs_between: 1,
                tall: 1.0,
                back: d * 1.4,
                stone: 1.0,
                crown: true,
            },
        );
    }
    let attic = core * 0.90;
    drum(
        m,
        at + DVec3::Y * y1,
        &DrumSpec {
            thick: attic * 0.25,
            cornice: (y2 - y1) * 0.22,
            plinth: (y2 - y1) * 0.14,
            course: (y2 - y1) * 0.2,
            ..DrumSpec::new(attic, y2 - y1, n.max(12), st)
        },
    );
    if s.scrolls {
        let h = (y2 - y1) * 0.95;
        let w = (d * 0.62).min(wide * 0.3);
        let p: Vec<DVec2> = (0..=12)
            .map(|i| {
                let t = f64::from(i) / 12.0;
                v2(
                    attic + (r + d * 0.3 - attic) * (1.0 - t).powf(1.8) + 0.05 * w,
                    h * t,
                )
            })
            .chain([v2(attic - 0.05, h), v2(attic - 0.05, 0.0)])
            .collect();
        let ring = |x: f64| -> Vec<DVec3> { p.iter().map(|q| v3(x, q.y, q.x)).collect() };
        let mut c = skin(&[ring(w * 0.5), ring(-w * 0.5)], true);
        join(&mut c, &lid(&ring(w * 0.5), DVec3::X));
        join(&mut c, &lid(&ring(-w * 0.5), DVec3::NEG_X));
        around(
            m,
            at + DVec3::Y * y1,
            outward(c),
            st,
            turns(n).map(|a| a + gap * 0.5),
        );
    }
    let cap = s.height - y2;
    let form = DomeForm::round(
        attic * 1.02,
        match s.cap {
            DomeProfile::Round { .. } => DomeProfile::Round {
                rise: cap / (attic * 1.02),
            },
            DomeProfile::Bulb { swell, .. } => DomeProfile::Bulb {
                swell,
                rise: cap / (attic * 1.02),
            },
            DomeProfile::Cone { .. } => DomeProfile::Cone {
                rise: cap / (attic * 1.02),
            },
            DomeProfile::Bell { .. } => DomeProfile::Bell {
                rise: cap / (attic * 1.02),
            },
            p => p,
        },
    );
    let form = form.with_eye(attic * 0.10);
    let top = shell(
        m,
        at + DVec3::Y * y2,
        &ShellSpec {
            bays: n,
            sheets: [2, 5],
            thick: 0.05,
            ..ShellSpec::new(form, s.cover)
        },
    );
    finial(
        m,
        at + DVec3::Y * (y2 + top - 0.02),
        s.finial_height,
        s.finial,
        s.finial_stuff,
    );
    y2 + top - 0.02 + s.finial_height
}
