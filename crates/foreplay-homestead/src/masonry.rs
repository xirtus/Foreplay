// SPDX-License-Identifier: MPL-2.0
//! Brick and stone: walls laid in a real bond with wedge-brick arches, chimneys, string
//! courses, worn steps and the ironwork beside them.
//!
//! The bricks come from [`foreplay_polyamour::building_pieces`]; here each one is closed at the
//! back, so that it can be sawn or knocked out, and gets the colour it took in the kiln.

use crate::craft::{curve, slab, sweep};
use crate::dress::{plate, scheme};
use crate::look::{Look, fbm};
use crate::mainstreet;
use crate::mesh::{P, Pen, Stain};
use bevy_math::{DVec2, EulerRot, Quat, Vec3};
use foreplay_hometown::model::*;
use foreplay_polyamour::brickwork::{self, Hand};
use foreplay_polyamour::building_openings::WallFrame;
use foreplay_polyamour::building_pieces::{
    BrickBond, HeadCourse, PieceTag, WallCover, WallCoverSpec, WallEnd,
};

type C = [f32; 3];
/// How far the face of a brick wall stands outside the face of the sheathing.
pub(crate) const PROUD: f32 = 0.070;
pub(crate) const LIMESTONE: C = [0.56, 0.52, 0.44];
const IRON: C = [0.018, 0.018, 0.020];
/// American modular brick with its joint: 203 x 57 mm on a 67 mm course.
const COURSE: f64 = 0.0667;

/// Colours of one load of bricks: mostly the first ones, a few burnt headers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clay {
    pub common: [C; 4],
    pub burnt: C,
    pub mortar: C,
}

pub const RED: Clay = Clay {
    common: [
        [0.265, 0.086, 0.056],
        [0.300, 0.106, 0.066],
        [0.225, 0.072, 0.052],
        [0.325, 0.134, 0.086],
    ],
    burnt: [0.125, 0.056, 0.050],
    mortar: [0.44, 0.41, 0.355],
};
pub const PLUM: Clay = Clay {
    common: [
        [0.215, 0.078, 0.060],
        [0.265, 0.105, 0.075],
        [0.170, 0.062, 0.054],
        [0.310, 0.140, 0.095],
    ],
    burnt: [0.070, 0.045, 0.046],
    mortar: [0.40, 0.385, 0.35],
};
pub const BUFF: Clay = Clay {
    common: [
        [0.420, 0.318, 0.220],
        [0.470, 0.368, 0.262],
        [0.385, 0.282, 0.188],
        [0.405, 0.285, 0.195],
    ],
    burnt: [0.245, 0.172, 0.125],
    mortar: [0.43, 0.40, 0.35],
};

impl Clay {
    /// Bricks sorted for a street front: each `k` of the way to the average of the load.
    #[must_use]
    pub fn even(mut self, k: f32) -> Self {
        let mean: C = std::array::from_fn(|i| self.common.iter().map(|c| c[i]).sum::<f32>() / 4.0);
        for c in self.common.iter_mut().chain([&mut self.burnt]) {
            *c = std::array::from_fn(|i| c[i] + (mean[i] - c[i]) * k);
        }
        self
    }

    pub(crate) fn pick(&self, r: f32, s: f32) -> C {
        let c = if r > 0.95 {
            self.burnt
        } else {
            self.common[(r / 0.95 * 3.999) as usize]
        };
        // yellow bricks are pale all through, the voussoirs a touch brighter
        c.map(|v| v * (0.86 + 0.24 * s))
    }
}

fn spec(bond: BrickBond, heads: HeadCourse, ends: [WallEnd; 2], depth: f64) -> WallCoverSpec {
    WallCoverSpec {
        cover: WallCover::Brick {
            bond,
            length: 0.1937,
            height: 0.0572,
            depth,
            joint: 0.0095,
            recess: 0.007,
        },
        heads,
        ends,
        course_origin: 0.0,
        wobble: 1.15,
    }
}

/// Lays a brick wall in the pen's own axes: X along the wall, faces towards -Y at `y`.
#[allow(clippy::too_many_arguments)]
fn lay(
    p: &mut Pen,
    clay: &Clay,
    outline: &[P],
    holes: &[Vec<P>],
    y: f32,
    back: f32,
    ends: [WallEnd; 2],
    heads: HeadCourse,
    zero: f64,
    seed: u64,
) {
    let v = |q: &P| DVec2::new(f64::from(q[0]), f64::from(q[1]));
    let frame = WallFrame {
        origin: DVec2::new(0.0, f64::from(y)),
        along: DVec2::X,
        inward: DVec2::Y,
    };
    let depth = 0.0920;
    let mut s = spec(BrickBond::Flemish, heads, ends, depth);
    s.course_origin = zero;
    let out: Vec<DVec2> = outline.iter().map(v).collect();
    let cut: Vec<Vec<DVec2>> = holes.iter().map(|h| h.iter().map(v).collect()).collect();
    // one field over the whole house, so courses meet round the corners and between storeys
    let hand = Hand {
        amount: f64::from(p.mesh.by_hand),
        origin: p.origin.as_dvec3(),
        yaw: f64::from(p.turn.to_euler(EulerRot::ZYX).0),
        seed: 1890,
    };
    let Ok(work) = brickwork::lay(
        &frame,
        &out,
        &cut,
        &s,
        &hand,
        f64::from(back - y - 0.002),
        seed,
    ) else {
        return;
    };
    let set = work.bricks;
    let (lo, hi) = outline
        .iter()
        .fold((f32::MAX, f32::MIN), |a, q| (a.0.min(q[0]), a.1.max(q[0])));
    for (n, i) in set.instances.iter().enumerate() {
        let shape = &set.shapes[i.shape as usize];
        let mesh = &shape.lods[0].mesh;
        let m = i.m;
        let at = |q: Vec3| {
            Vec3::new(
                m[0][0] * q.x + m[0][1] * q.y + m[0][2] * q.z + m[0][3],
                m[1][0] * q.x + m[1][1] * q.y + m[1][2] * q.z + m[1][3],
                m[2][0] * q.x + m[2][1] * q.y + m[2][2] * q.z + m[2][3],
            )
        };
        let turn = |q: Vec3| {
            Vec3::new(
                m[0][0] * q.x + m[0][1] * q.y + m[0][2] * q.z,
                m[1][0] * q.x + m[1][1] * q.y + m[1][2] * q.z,
                m[2][0] * q.x + m[2][1] * q.y + m[2][2] * q.z,
            )
        };
        let r = p.chance(n as u32 * 2 + 11 + seed as u32);
        let mut c = clay.pick(i.rand, r);
        if i.tag == PieceTag::Voussoir {
            // rubbed bricks of an arch are picked for an even, bright red
            c = clay.common[1].map(|v| v * (1.02 + 0.16 * r));
        }
        let piece = p.begin(Look::Brick, c);
        let first = p.mesh.positions.len() as u32;
        // only the bricks that turn a corner keep their full depth
        let mid = m[0][3];
        let corner = matches!(ends[0], WallEnd::Corner { .. }) && mid < lo + 0.12
            || matches!(ends[1], WallEnd::Corner { .. }) && mid > hi - 0.12;
        let deep = if corner { y + depth as f32 } else { back };
        for w in &mesh.vertices {
            let l = Vec3::from(w.pos);
            let mut q = at(l);
            q.y = q.y.min(deep);
            p.vertex(q, turn(Vec3::from(w.normal)), l);
        }
        for t in mesh.indices.chunks_exact(3) {
            p.tri_of_solid(piece, [first + t[0], first + t[1], first + t[2]]);
        }
    }
    for bed in &work.mortar {
        let piece = p.begin(Look::Concrete, clay.mortar);
        let first = p.mesh.positions.len() as u32;
        for v in &bed.vertices {
            let q = Vec3::from(v.pos);
            p.vertex(q, Vec3::from(v.normal), q);
        }
        for t in bed.indices.chunks_exact(3) {
            p.tri_of_solid(piece, [first + t[0], first + t[1], first + t[2]]);
        }
    }
}

/// How uneven the brickwork of a building is: hand-moulded bricks for the old ones.
pub(crate) fn by_hand(b: &Building) -> f32 {
    if b.era == Era::Victorian { 1.0 } else { 0.6 }
}

/// What covers a wall of the house.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cladding {
    Siding,
    /// Brick towards the street, boards on the other sides.
    BrickFront,
    Brick,
}

#[must_use]
pub fn is_brick(b: &Building, wall: &Wall) -> bool {
    wall.is_exterior() && wall.assembly == WallAssembly::OldBrick
        || wall.is_exterior()
            && b.usage != Usage::Shop
            && match scheme(b).cladding {
                Cladding::Siding => false,
                Cladding::Brick => true,
                Cladding::BrickFront => wall.b[0] - wall.a[0] > 0.9 * wall.length(),
            }
}

/// How the cover of an outside wall meets the next one at the end `c` of the wall.
#[derive(Clone, Copy, PartialEq)]
enum Meets {
    Outside(bool),
    Inside,
    Weather,
    On,
}

fn meets(b: &Building, st: &Storey, wall: &Wall, c: P2) -> Meets {
    let l = wall.length();
    let d = [(wall.b[0] - wall.a[0]) / l, (wall.b[1] - wall.a[1]) / l];
    let same = |a: P2| (a[0] - c[0]).abs() < 1e-4 && (a[1] - c[1]).abs() < 1e-4;
    for o in st.walls.iter().filter(|o| o.id != wall.id) {
        let far = if same(o.a) {
            o.b
        } else if same(o.b) {
            o.a
        } else {
            continue;
        };
        let right = (far[0] - c[0]) * d[1] - (far[1] - c[1]) * d[0];
        if o.is_exterior() && right.abs() > 1e-3 {
            return if right > 0.0 {
                Meets::Inside
            } else {
                Meets::Outside(is_brick(b, o))
            };
        }
        if right > 1e-3 {
            return Meets::Weather;
        }
    }
    Meets::On
}

/// Top of the brick parapet of a shop over its last wall.
pub(crate) const PARAPET: f32 = 0.985;

/// Points of a flat brick arch between two sides, from right to left, without its ends.
pub(crate) fn arc(x: P, spring: f32) -> Vec<P> {
    let (c, half) = ((x[0] + x[1]) / 2.0, (x[1] - x[0]) / 2.0);
    let rise = half * 0.34;
    let r = (half * half + rise * rise) / (2.0 * rise);
    let wide = (half / r).asin();
    (1..16)
        .map(|k| {
            let t = wide * (1.0 - k as f32 / 8.0);
            [c + r * t.sin(), spring + rise - r + r * t.cos()]
        })
        .collect()
}

/// The bricks of one storey of an outside wall, stone sills, arches and the band above it.
/// `pen` has X along the wall and Z = 0 at the floor.
pub(crate) fn wall(b: &Building, s: usize, w: usize, half: f32, pen: &mut Pen) {
    let st = &b.storeys[s];
    let wall = &st.walls[w];
    let clay = scheme(b).clay;
    let len = wall.length() as f32;
    let end = |c: P2, own: bool| match meets(b, st, wall, c) {
        Meets::Outside(true) => (half + PROUD, WallEnd::Corner { own_even: own }),
        Meets::Outside(false) => (half, WallEnd::Stop),
        Meets::Inside => (-half - PROUD, WallEnd::Stop),
        Meets::Weather => (-0.072, WallEnd::Stop),
        Meets::On => (0.0, WallEnd::Stop),
    };
    let (e0, e1) = (end(wall.a, true), end(wall.b, false));
    let (x0, x1) = (-e0.0, len + e1.0);
    let y = -half - PROUD;
    let above = s + 1 < b.storeys.len();
    let foot = if s == 0 {
        -(st.elevation as f32) - 0.10
    } else {
        0.10
    };
    let shop = mainstreet::is_shop(b);
    // brick runs on past the roof as a parapet
    let top = st.height as f32
        + if above {
            -0.075
        } else if shop {
            PARAPET
        } else {
            0.0
        };
    let holes: Vec<Vec<P>> = wall
        .openings
        .iter()
        .map(|o| {
            let g = 0.052;
            let (a, z) = (
                (o.along - o.width / 2.0) as f32 - g,
                (o.along + o.width / 2.0) as f32 + g,
            );
            let (p, q) = (
                if o.style.is_window() {
                    o.sill as f32 - 0.075
                } else {
                    foot - 0.02
                },
                (o.sill + o.height) as f32 + 0.050,
            );
            let mut hole = vec![[a, p], [z, p], [z, q]];
            if shop {
                hole.extend(arc([a, z], q));
            }
            hole.push([a, q]);
            hole
        })
        .collect();
    // courses run level around the whole house
    let zero = -(st.elevation).rem_euclid(COURSE);
    let (wide, usual): (Vec<_>, Vec<_>) =
        holes.iter().cloned().partition(|h| h[1][0] - h[0][0] > 2.2);
    let heads = if wide.is_empty() {
        HeadCourse::FlatArch
    } else {
        HeadCourse::Soldier
    };
    let all: Vec<Vec<P>> = usual.iter().chain(&wide).cloned().collect();
    lay(
        pen,
        &clay,
        &[[x0, foot], [x1, foot], [x1, top], [x0, top]],
        &all,
        y,
        -half - 0.012,
        [e0.1, e1.1],
        heads,
        zero,
        wall.id.0.wrapping_mul(31).wrapping_add(s as u64),
    );

    if shop && !above && wall.b[0] - wall.a[0] > 0.9 * wall.length() {
        relief(
            pen,
            &clay,
            [x0, x1],
            y,
            [foot, st.height as f32],
            zero as f32,
            &all,
            b.seed,
        );
    }

    // stone: sills with worn drips, keystones, and a band at the floor above
    for (o, h) in wall.openings.iter().zip(&holes) {
        let (a, z, q) = (h[0][0], h[1][0], h[2][1]);
        let mid = (a + z) / 2.0;
        if o.style.is_window() {
            let t = h[0][1];
            sill(pen, [a - 0.055, z + 0.055], y, t, -half);
            let (l, r) = (pen.at(Vec3::new(a, y, t)), pen.at(Vec3::new(z, y, t)));
            pen.mesh.stains.push(Stain {
                a: l,
                b: r,
                long: 0.75,
            });
        }
        if z - a < 2.2 && !shop {
            // keystone stands a little out of the arch
            let k = [
                [mid - 0.058, q - 0.006],
                [mid + 0.058, q - 0.006],
                [mid + 0.092, q + 0.232],
                [mid - 0.092, q + 0.232],
            ];
            plate(pen, Look::Stone, LIMESTONE, &k, y - 0.020, y + 0.05);
            plate(
                pen,
                Look::Stone,
                LIMESTONE,
                &[
                    [mid - 0.104, q + 0.232],
                    [mid + 0.104, q + 0.232],
                    [mid + 0.110, q + 0.262],
                    [mid - 0.110, q + 0.262],
                ],
                y - 0.034,
                y + 0.05,
            );
        }
    }
    if above {
        let (h, c) = (st.height as f32, pen.chance(40));
        let n = ((x1 - x0) / 1.3).ceil().max(1.0) as usize;
        for k in 0..n {
            let (a, z) = (
                x0 + (x1 - x0) * k as f32 / n as f32,
                x0 + (x1 - x0) * (k + 1) as f32 / n as f32,
            );
            let grow = |on: bool| if on { 0.022 } else { -0.0015 };
            let tone = LIMESTONE.map(|v| v * (0.93 + 0.12 * pen.chance(k as u32 + 41) + 0.02 * c));
            const BAND: [P; 9] = [
                [0.09, -0.078],
                [-0.012, -0.078],
                [-0.014, -0.030],
                [-0.024, -0.018],
                [-0.030, 0.008],
                [-0.044, 0.030],
                [-0.044, 0.058],
                [-0.020, 0.084],
                [0.09, 0.103],
            ];
            let outer = |e: WallEnd| e != WallEnd::Stop;
            pen.mould(
                Look::Stone,
                tone,
                &BAND.map(|q| [(y + q[0]).min(-half - 0.012), h + q[1]]),
                a - if k == 0 { grow(outer(e0.1)) } else { 0.0 },
                z + if k + 1 == n {
                    grow(outer(e1.1))
                } else {
                    -0.0015
                },
                [[0.0; 2]; 2],
            );
        }
        let (l, r) = (
            pen.at(Vec3::new(x0, y, h - 0.078)),
            pen.at(Vec3::new(x1, y, h - 0.078)),
        );
        pen.mesh.stains.push(Stain {
            a: l,
            b: r,
            long: 0.35,
        });
    }
}

/// Brickwork that stands out of a street front: piers up its ends, a row of dentils and courses
/// that step out to carry the cornice.
#[allow(clippy::too_many_arguments)]
fn relief(p: &mut Pen, clay: &Clay, x: P, y: f32, z: P, zero: f32, holes: &[Vec<P>], seed: u64) {
    let c = COURSE as f32;
    let brick = 0.0572;
    // underside of course `k`, counted down from the cornice
    let top = ((z[1] - 0.03 - zero) / c).floor();
    let at = |k: usize| zero + (top - k as f32) * c;
    let steps = 3 + (seed % 2) as usize;
    let course = |p: &mut Pen, x: P, k: usize, tall: usize, proud: f32, s: u64| {
        let z = [at(k), at(k) + c * (tall as f32 - 1.0) + brick];
        strip(p, clay, x, y - proud, z, proud, [None; 2], seed * 71 + s);
    };
    for k in 0..steps {
        let proud = 0.016 * (steps - k) as f32 + 0.030;
        course(p, x, k + 1, 1, proud, 100 + k as u64);
    }
    // dentils: headers with a gap of the same width, two courses high
    let n = ((x[1] - x[0]) / 0.195).round() as usize;
    for i in 0..n {
        let u = x[0] + (x[1] - x[0]) * (i as f32 + 0.5) / n as f32;
        course(
            p,
            [u - 0.047, u + 0.047],
            steps + 2,
            2,
            0.040,
            200 + i as u64,
        );
    }
    // piers at the ends, and between the windows on every other house
    let low = at(steps + 2) - (c - brick);
    let wide = 0.300;
    let mut piers = vec![[x[0], x[0] + wide], [x[1] - wide, x[1]]];
    if seed % 2 == 0 {
        let mut u: Vec<P> = holes.iter().map(|h| [h[0][0], h[1][0]]).collect();
        u.sort_by(|a, b| a[0].total_cmp(&b[0]));
        piers.extend(u.windows(2).filter(|w| w[1][0] - w[0][1] > 0.75).map(|w| {
            let m = (w[0][1] + w[1][0]) / 2.0;
            [m - 0.148, m + 0.148]
        }));
    }
    for (i, u) in piers.into_iter().enumerate() {
        strip(
            p,
            clay,
            u,
            y - 0.045,
            [z[0], low],
            0.045,
            [None; 2],
            seed * 71 + 300 + i as u64,
        );
    }
}

/// Stone window sill: slopes to the weather, rounded front, a groove under it.
fn sill(p: &mut Pen, x: [f32; 2], y: f32, z: f32, back: f32) {
    let prof: [P; 9] = [
        [back, z - 0.012],
        [y - 0.030, z - 0.012],
        [y - 0.032, z - 0.004],
        [y - 0.040, z - 0.004],
        [y - 0.046, z + 0.006],
        [y - 0.046, z + 0.042],
        [y - 0.038, z + 0.052],
        [y + 0.04, z + 0.066],
        [back, z + 0.075],
    ];
    p.mould(Look::Stone, LIMESTONE, &prof, x[0], x[1], [[0.0; 2]; 2]);
}

/// Bricks over a rectangle that faces -Y, for porches and garden walls.
pub(crate) fn panel(
    p: &mut Pen,
    clay: &Clay,
    x: [f32; 2],
    y: f32,
    z: [f32; 2],
    corners: [Option<bool>; 2],
    seed: u64,
) {
    strip(p, clay, x, y, z, 0.05, corners, seed);
}

/// The same with bricks cut off `deep` behind their face, to stand them on another wall.
#[allow(clippy::too_many_arguments)]
fn strip(
    p: &mut Pen,
    clay: &Clay,
    x: [f32; 2],
    y: f32,
    z: [f32; 2],
    deep: f32,
    corners: [Option<bool>; 2],
    seed: u64,
) {
    let e = |c: Option<bool>| c.map_or(WallEnd::Stop, |own_even| WallEnd::Corner { own_even });
    lay(
        p,
        clay,
        &[[x[0], z[0]], [x[1], z[0]], [x[1], z[1]], [x[0], z[1]]],
        &[],
        y,
        y + deep,
        [e(corners[0]), e(corners[1])],
        HeadCourse::None,
        f64::from(z[1]) + 0.0095,
        seed,
    );
}

/// Four walls of brick around a box, for piers and chimneys: outer size `w` by `d` round the
/// pen's origin.
pub(crate) fn stack(p: &mut Pen, clay: &Clay, w: f32, d: f32, z: [f32; 2], seed: u64) {
    for (k, (len, off)) in [(w, d), (d, w), (w, d), (d, w)].into_iter().enumerate() {
        let mut q = p.within(
            Vec3::ZERO,
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2 * k as f32),
        );
        panel(
            &mut q,
            clay,
            [-len / 2.0, len / 2.0],
            -off / 2.0,
            z,
            [Some(k % 2 == 0), Some(k % 2 == 0)],
            seed + k as u64,
        );
    }
    p.block(
        Look::Concrete,
        clay.mortar,
        [-w / 2.0 + 0.045, -d / 2.0 + 0.045, z[0]],
        [w / 2.0 - 0.045, d / 2.0 - 0.045, z[1] - 0.004],
        0.0,
    );
}

/// Chimney from `z[0]` to `z[1]` with corbelled courses, a stone cap and clay pots.
pub(crate) fn chimney(p: &mut Pen, clay: &Clay, w: f32, d: f32, z: [f32; 2], seed: u64) {
    let c = COURSE as f32;
    stack(p, clay, w, d, [z[0], z[1] - 5.0 * c], seed);
    for (k, grow) in [0.030f32, 0.060, 0.060, 0.030, 0.030]
        .into_iter()
        .enumerate()
    {
        let a = z[1] - (5 - k) as f32 * c;
        stack(
            p,
            clay,
            w + 2.0 * grow,
            d + 2.0 * grow,
            [a, a + c - 0.0095],
            seed + 7 + k as u64,
        );
        p.block(
            Look::Concrete,
            clay.mortar,
            [-w / 2.0 - grow + 0.012, -d / 2.0 - grow + 0.012, a - 0.0095],
            [w / 2.0 + grow - 0.012, d / 2.0 + grow - 0.012, a],
            0.0,
        );
    }
    slab(
        p,
        Look::Stone,
        LIMESTONE,
        [w / 2.0 + 0.075, d / 2.0 + 0.075],
        0.012,
        &[
            [0.012, z[1] - 0.006],
            [0.0, z[1] + 0.008],
            [0.0, z[1] + 0.052],
            [0.014, z[1] + 0.066],
            [0.10, z[1] + 0.092],
        ],
    );
    const POT: [P; 15] = [
        [0.120, 0.0],
        [0.128, 0.02],
        [0.126, 0.05],
        [0.104, 0.075],
        [0.096, 0.30],
        [0.099, 0.315],
        [0.118, 0.33],
        [0.120, 0.365],
        [0.100, 0.385],
        [0.097, 0.42],
        [0.110, 0.435],
        [0.110, 0.455],
        [0.086, 0.460],
        [0.080, 0.30],
        [0.0, 0.29],
    ];
    let n = if w.max(d) > 0.8 { 2 } else { 1 };
    for k in 0..n {
        let u = if n == 1 { 0.0 } else { (k as f32 - 0.5) * 0.36 };
        let (x, y) = if w > d { (u, 0.0) } else { (0.0, u) };
        p.lathe(
            Look::Brick,
            [0.42, 0.185, 0.090],
            [x, y, z[1] + 0.085],
            &POT,
            24,
        );
    }
}

/// Stone tread worn hollow by feet, with a rounded nose towards -Y. Top at Z = 0.
pub(crate) fn worn_tread(p: &mut Pen, half: f32, front: f32, back: f32, t: f32, seed: u32) {
    let salt = seed as f32 * 3.7;
    let rows: Vec<Vec<Vec3>> = (0..=120)
        .map(|i| {
            let x = -half + 2.0 * half * i as f32 / 120.0;
            (0..=22)
                .map(|j| {
                    // closer rows at the rounded nose
                    let v = (j as f32 / 22.0).powf(2.6);
                    let y = front + (back - front) * v;
                    let u = x / half;
                    let worn =
                        0.013 * (-(u * 1.9).powi(2)).exp() * (0.35 + 0.65 * (1.0 - v).powf(0.7));
                    let chip = (fbm(Vec3::new(x * 9.0, salt, 0.0), 17, 3) - 0.62).max(0.0)
                        * 0.035
                        * (1.0 - v * 9.0).max(0.0);
                    let nose = 0.014;
                    let d = (nose - (y - front).abs()).max(0.0);
                    let round = nose - (nose * nose - d * d).sqrt();
                    let rough = (fbm(Vec3::new(x * 6.0, y * 6.0, salt), 3, 3) - 0.5) * 0.004;
                    Vec3::new(x, y + chip, t / 2.0 - worn - chip - round + rough)
                })
                .collect()
        })
        .collect();
    p.worn(
        Look::Stone,
        LIMESTONE.map(|v| v * (0.86 + 0.14 * p.chance(seed))),
        &rows,
        -t / 2.0,
    );
}

/// Wrought-iron railing along a line of feet: spear bars, an urn post at each end and a rail
/// that ends in a scroll over the first post. `floor` gives the height of the step under X, Y.
pub(crate) fn railing(p: &mut Pen, line: &[Vec3], floor: &dyn Fn(Vec3) -> f32, scroll: bool) {
    let h = 0.90;
    let path = curve(line, 12);
    let len: f32 = path
        .windows(2)
        .map(|w| w[0].truncate().distance(w[1].truncate()))
        .sum();
    let at = |d: f32| {
        let mut left = d;
        for w in path.windows(2) {
            let l = w[0].truncate().distance(w[1].truncate());
            if left <= l {
                return w[0].lerp(w[1], left / l.max(1e-6));
            }
            left -= l;
        }
        path[path.len() - 1]
    };
    const SPEAR: [P; 8] = [
        [0.0, 0.0],
        [0.011, 0.002],
        [0.0145, 0.012],
        [0.0080, 0.021],
        [0.0090, 0.032],
        [0.0175, 0.055],
        [0.0115, 0.085],
        [0.0, 0.130],
    ];
    const URN: [P; 12] = [
        [0.030, 0.0],
        [0.031, 0.013],
        [0.015, 0.026],
        [0.017, 0.040],
        [0.036, 0.066],
        [0.042, 0.090],
        [0.033, 0.112],
        [0.016, 0.126],
        [0.020, 0.136],
        [0.009, 0.158],
        [0.005, 0.172],
        [0.0, 0.180],
    ];
    let n = (len / 0.112).round().max(2.0) as usize;
    for k in 0..=n {
        let q = at(len * k as f32 / n as f32);
        let z = floor(q);
        let post = k == 0 || k == n;
        let r = if post { 0.0190 } else { 0.0075 };
        let top = q.z + h - if post { 0.0 } else { 0.012 };
        p.block(
            Look::BlackMetal,
            IRON,
            [q.x - r, q.y - r, z - 0.05],
            [q.x + r, q.y + r, top + if post { 0.055 } else { 0.0 }],
            0.002,
        );
        if post {
            slab(
                &mut p.within(Vec3::new(q.x, q.y, 0.0), Quat::IDENTITY),
                Look::BlackMetal,
                IRON,
                [0.034, 0.034],
                0.004,
                &[[0.0, z], [0.0, z + 0.012], [0.012, z + 0.030]],
            );
            p.lathe(Look::BlackMetal, IRON, [q.x, q.y, top + 0.055], &URN, 16);
        } else {
            p.lathe(Look::BlackMetal, IRON, [q.x, q.y, top - 0.012], &SPEAR, 10);
            // a collar half way up every second bar
            if k % 2 == 0 {
                p.cushion(
                    Look::BlackMetal,
                    IRON,
                    [q.x - 0.015, q.y - 0.015, z + 0.44],
                    [q.x + 0.015, q.y + 0.015, z + 0.475],
                    0.9,
                );
            }
        }
    }
    let up = |d: f32| Vec3::Z * d;
    let rail: Vec<Vec3> = path.iter().map(|q| *q + up(h - 0.075)).collect();
    sweep(p, Look::BlackMetal, IRON, &rail, Vec3::Z, 6.0, 10, |_| {
        [0.017, 0.0055]
    });
    let low: Vec<Vec3> = path.iter().map(|q| *q + up(0.115)).collect();
    sweep(p, Look::BlackMetal, IRON, &low, Vec3::Z, 6.0, 10, |_| {
        [0.013, 0.0050]
    });
    if scroll {
        let (a, b) = (path[0], path[1]);
        let d = (a - b).with_z(0.0).normalize_or(Vec3::NEG_Y);
        let mut v = Vec::new();
        for k in 0..=30 {
            let t = k as f32 / 30.0;
            let ang = t * std::f32::consts::TAU * 1.15;
            let r = 0.075 * (1.0 - 0.80 * t);
            v.push(
                a + up(h - 0.075 - 0.075)
                    + d * (0.020 + r * ang.sin())
                    + up(0.075 * (1.0 - t) * ang.cos() + 0.0),
            );
        }
        sweep(
            p,
            Look::BlackMetal,
            IRON,
            &v,
            d.cross(Vec3::Z),
            5.0,
            10,
            |t| [0.015 - 0.005 * t, 0.0055],
        );
    }
}
