// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Turn any adult body model into our sliders.
//!
//! Give [`fit`] the triangles of a body model in any mesh layout, any
//! units, Y or Z up, facing any way, in a T-pose, A-pose or arms down. It
//! stands the model up ([`align`]), takes the same tape measurements on it
//! and on our own body ([`Profile`]), and moves sex, mass and the 19
//! [`BodyShape`] sliders until the two agree. The answer is a
//! [`BodyPreset`]: a dozen numbers that rebuild the body with our own smooth
//! procedural mesh, skeleton and muscles. Nothing of the model itself is
//! kept: no vertex, triangle or texture ends up in the preset.
//!
//! Measurements are taken in horizontal slices, like a tape measure, at 48
//! heights from the ankles to the chin: girth around every piece of the
//! slice, how far the front and the back stand out on the middle line, and
//! how far the body reaches to each side. Our body is first posed with the
//! same arm and leg angles, so a T-pose model and our T-pose rest body are
//! compared the same way as two A-poses. Hands, feet, head and face are not
//! fitted, and neither is detail between the legs: a tape slice there sees
//! only the outline, and our body stays smooth.
//!
//! Adults only: the answer is always inside our adult range (sliders held to
//! +-3 standard deviations, adult mass per height).

use crate::body_shape::{AREAS, BodyArea, BodyShape};
use crate::person::{Person, PersonError, PersonRecipe};
use foreplay_anatomy::pose::PoseSpec;
use std::collections::HashMap;
use std::fmt::Write as _;

/// A triangle mesh: positions and triangles (indices into positions).
#[derive(Clone, Debug, Default)]
pub struct FitMesh {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Why a model could not be fitted.
#[derive(Debug)]
pub enum FitError {
    /// No triangles, or indices outside the positions.
    Empty,
    /// The model's size could not be read as a standing adult; pass its
    /// height in [`FitOptions::height_m`].
    UnknownUnits(f32),
    /// Building one of our bodies failed.
    Person(PersonError),
}

impl std::fmt::Display for FitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "the model has no usable triangles"),
            Self::UnknownUnits(h) => write!(
                f,
                "the model is {h} units tall and that does not read as metres, centimetres, millimetres or inches of a standing adult; give its height in metres"
            ),
            Self::Person(e) => write!(f, "could not build our body: {e:?}"),
        }
    }
}

impl std::error::Error for FitError {}

impl From<PersonError> for FitError {
    fn from(e: PersonError) -> Self {
        Self::Person(e)
    }
}

/// How the model was stood up.
#[derive(Clone, Debug, PartialEq)]
pub struct Alignment {
    /// Which source axis was up: "+Y", "-Z" and so on.
    pub up: String,
    /// Which source axis the person faces.
    pub facing: String,
    /// Source units per metre that were divided out (1 = metres, 100 = cm).
    pub units_per_metre: f32,
    /// True when the facing came from the feet; false when it was a guess.
    pub facing_from_feet: bool,
}

/// Choices for [`fit`].
#[derive(Clone, Debug)]
pub struct FitOptions {
    /// The person's real height, metres, when the model's units are unknown.
    pub height_m: Option<f32>,
    /// 0 woman .. 1 man, when known; `None` lets the fit choose.
    pub sex: Option<f32>,
    /// Body fat fraction for the preset (sets density, so it changes the
    /// mass that comes out, not the shape).
    pub body_fat: f32,
    /// Gauss-Newton rounds.
    pub rounds: usize,
    /// Threads for building bodies (0 = all cores).
    pub threads: usize,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            height_m: None,
            sex: None,
            body_fat: 0.25,
            rounds: 5,
            threads: 0,
        }
    }
}

// ---------------------------------------------------------------- align

fn bounds(p: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for v in p {
        for a in 0..3 {
            lo[a] = lo[a].min(v[a]);
            hi[a] = hi[a].max(v[a]);
        }
    }
    (lo, hi)
}

const AXES: [&str; 3] = ["X", "Y", "Z"];

/// Stands a model up in our space: metres, feet at y = 0, +Y up, facing +Z,
/// centred on the middle line. `height_m` overrides the unit guess.
///
/// # Errors
/// If the mesh is empty or its units can't be read.
pub fn align(mesh: &FitMesh, height_m: Option<f32>) -> Result<(FitMesh, Alignment), FitError> {
    let n = mesh.positions.len() as u32;
    if mesh.triangles.is_empty() || mesh.triangles.iter().flatten().any(|&i| i >= n) {
        return Err(FitError::Empty);
    }
    // Up: the axis along which the skin spreads most, weighting by surface
    // area. Torso and legs, most of the skin, run the full height; arms are
    // thin, so even a T-pose (as wide as it is tall) reads right.
    let mut sum = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    let mut total = 0.0f64;
    for t in &mesh.triangles {
        let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let w = f64::from((n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt());
        total += w;
        for k in 0..3 {
            let m = f64::from(a[k] + b[k] + c[k]) / 3.0;
            sum[k] += w * m;
            sq[k] += w * m * m;
        }
    }
    let var = |k: usize| sq[k] / total.max(1e-30) - (sum[k] / total.max(1e-30)).powi(2);
    let up = (0..3)
        .max_by(|&a, &b| var(a).total_cmp(&var(b)))
        .unwrap_or(1);
    let mut p: Vec<[f32; 3]> = mesh.positions.clone();
    // Rotate so `up` becomes +Y (sign fixed below).
    for v in &mut p {
        *v = match up {
            1 => *v,
            2 => [v[0], v[2], -v[1]],
            _ => [-v[1], v[0], v[2]],
        };
    }
    let (lo, hi) = bounds(&p);
    let h = hi[1] - lo[1];
    // Feet at the bottom: the bottom 4% (two feet) spreads wider than the
    // top 4% (crown of the head).
    let band_area = |from: f32, to: f32| {
        let pts: Vec<[f32; 3]> = p
            .iter()
            .filter(|v| v[1] >= from && v[1] <= to)
            .cloned()
            .collect();
        if pts.is_empty() {
            return 0.0;
        }
        let (a, b) = bounds(&pts);
        (b[0] - a[0]) * (b[2] - a[2])
    };
    let flipped = band_area(hi[1] - 0.04 * h, hi[1]) > band_area(lo[1], lo[1] + 0.04 * h) * 1.15;
    if flipped {
        for v in &mut p {
            *v = [v[0], -v[1], -v[2]];
        }
    }
    // Units.
    let scale = match height_m {
        Some(m) => h / m,
        None => [1.0, 100.0, 1000.0, 39.37, 10.0]
            .into_iter()
            .find(|u| (1.2..=2.4).contains(&(h / u)))
            .ok_or(FitError::UnknownUnits(h))?,
    };
    let (lo, _) = bounds(&p);
    for v in &mut p {
        *v = [v[0] / scale, (v[1] - lo[1]) / scale, v[2] / scale];
    }
    let h = h / scale;
    // Width axis: the torso is wider than deep. Covariance of the points
    // between hips and chest, in the ground plane.
    let torso: Vec<[f32; 2]> = p
        .iter()
        .filter(|v| v[1] > 0.5 * h && v[1] < 0.68 * h)
        .map(|v| [v[0], v[2]])
        .collect();
    let c = torso
        .iter()
        .fold([0.0, 0.0], |a, q| [a[0] + q[0], a[1] + q[1]]);
    let c = [
        c[0] / torso.len().max(1) as f32,
        c[1] / torso.len().max(1) as f32,
    ];
    let (mut sxx, mut szz, mut sxz) = (0.0, 0.0, 0.0);
    for q in &torso {
        let (dx, dz) = (q[0] - c[0], q[1] - c[1]);
        sxx += dx * dx;
        szz += dz * dz;
        sxz += dx * dz;
    }
    let angle = 0.5 * (2.0 * sxz).atan2(sxx - szz); // major axis from +X
    let (s, co) = angle.sin_cos();
    for v in &mut p {
        let (x, z) = (v[0] - c[0], v[2] - c[1]);
        *v = [x * co + z * s, v[1], -x * s + z * co];
    }
    // Facing: toes reach further from the ankles than the heels do.
    let ank: Vec<&[f32; 3]> = p
        .iter()
        .filter(|v| v[1] > 0.055 * h && v[1] < 0.075 * h)
        .collect();
    let foot: Vec<&[f32; 3]> = p.iter().filter(|v| v[1] < 0.025 * h).collect();
    let mut facing_from_feet = false;
    let mut turn = false;
    if !ank.is_empty() && !foot.is_empty() {
        let az = ank.iter().map(|v| v[2]).sum::<f32>() / ank.len() as f32;
        let (fmin, fmax) = foot
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v[2]), b.max(v[2])));
        let (fore, back) = (fmax - az, az - fmin);
        if (fore - back).abs() > 0.02 {
            facing_from_feet = true;
            turn = back > fore;
        }
    }
    if !facing_from_feet {
        // Buttocks stand out further behind the hip line than the belly
        // does in front, on most adults.
        let hips: Vec<f32> = p
            .iter()
            .filter(|v| v[1] > 0.47 * h && v[1] < 0.53 * h && v[0].abs() < 0.05 * h)
            .map(|v| v[2])
            .collect();
        if !hips.is_empty() {
            let m = hips.iter().sum::<f32>() / hips.len() as f32;
            let fwd = hips.iter().cloned().fold(f32::MIN, f32::max) - m;
            let bwd = m - hips.iter().cloned().fold(f32::MAX, f32::min);
            turn = fwd > bwd;
        }
    }
    if turn {
        for v in &mut p {
            *v = [-v[0], v[1], -v[2]];
        }
    }
    // Name the source axes that became up and front.
    let to_ours = |v: [f32; 3]| {
        let v = match up {
            1 => v,
            2 => [v[0], v[2], -v[1]],
            _ => [-v[1], v[0], v[2]],
        };
        let v = if flipped { [v[0], -v[1], -v[2]] } else { v };
        let v = [v[0] * co + v[2] * s, v[1], -v[0] * s + v[2] * co];
        if turn { [-v[0], v[1], -v[2]] } else { v }
    };
    let name_of = |want: usize| {
        let mut best = (0.0f32, String::new());
        for a in 0..3 {
            let mut e = [0.0; 3];
            e[a] = 1.0;
            let d = to_ours(e)[want];
            if d.abs() > best.0 {
                best = (
                    d.abs(),
                    format!("{}{}", if d > 0.0 { "+" } else { "-" }, AXES[a]),
                );
            }
        }
        best.1
    };
    let (up_name, facing) = (name_of(1), name_of(2));
    Ok((
        FitMesh {
            positions: p,
            triangles: mesh.triangles.clone(),
        },
        Alignment {
            up: up_name,
            facing,
            units_per_metre: scale,
            facing_from_feet,
        },
    ))
}

// ---------------------------------------------------------------- slices

/// Points where a horizontal plane cuts the mesh, grouped into the closed
/// pieces a tape would go around (torso, each leg, each arm).
fn slice(p: &[[f32; 3]], tris: &[[u32; 3]], y: f32) -> Vec<Vec<[f32; 2]>> {
    let mut pts: Vec<[f32; 2]> = Vec::new();
    let mut keys: HashMap<(i32, i32), usize> = HashMap::new();
    let mut parent: Vec<usize> = Vec::new();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut id = |q: [f32; 2], pts: &mut Vec<[f32; 2]>, parent: &mut Vec<usize>| {
        let k = (
            (q[0] * 5000.0).round() as i32,
            (q[1] * 5000.0).round() as i32,
        );
        *keys.entry(k).or_insert_with(|| {
            pts.push(q);
            parent.push(pts.len() - 1);
            pts.len() - 1
        })
    };
    for t in tris {
        let v = t.map(|i| p[i as usize]);
        let mut cut: [[f32; 2]; 3] = [[0.0; 2]; 3];
        let mut n = 0;
        for e in 0..3 {
            let (a, b) = (v[e], v[(e + 1) % 3]);
            if (a[1] < y) != (b[1] < y) {
                let s = (y - a[1]) / (b[1] - a[1]);
                cut[n] = [a[0] + s * (b[0] - a[0]), a[2] + s * (b[2] - a[2])];
                n += 1;
            }
        }
        if n == 2 {
            let i = id(cut[0], &mut pts, &mut parent);
            let j = id(cut[1], &mut pts, &mut parent);
            let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
            if ri != rj {
                parent[ri] = rj;
            }
        }
    }
    let mut groups: HashMap<usize, Vec<[f32; 2]>> = HashMap::new();
    for i in 0..pts.len() {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(pts[i]);
    }
    let mut out: Vec<Vec<[f32; 2]>> = groups.into_values().filter(|g| g.len() >= 6).collect();
    // Bits of a model (buttons, an unwelded seam) that sit inside a bigger
    // piece are not separate limbs: fold pieces whose box lies inside another.
    out.sort_by_key(|g| std::cmp::Reverse(g.len()));
    let mut kept: Vec<Vec<[f32; 2]>> = Vec::new();
    for g in out {
        let gb = box2(&g);
        if let Some(k) = kept.iter_mut().find(|k| {
            let kb = box2(k);
            gb[0] >= kb[0] - 0.005
                && gb[1] >= kb[1] - 0.005
                && gb[2] <= kb[2] + 0.005
                && gb[3] <= kb[3] + 0.005
        }) {
            k.extend(g);
        } else {
            kept.push(g);
        }
    }
    kept
}

fn box2(g: &[[f32; 2]]) -> [f32; 4] {
    g.iter()
        .fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |b, q| {
            [
                b[0].min(q[0]),
                b[1].min(q[1]),
                b[2].max(q[0]),
                b[3].max(q[1]),
            ]
        })
}

/// Perimeter of the convex hull: what a tape measure reads.
fn hull_perimeter(pts: &[[f32; 2]]) -> f32 {
    let mut p: Vec<[f32; 2]> = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return 0.0;
    }
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut h: Vec<[f32; 2]> = Vec::with_capacity(2 * p.len());
    for pass in 0..2 {
        let start = h.len();
        let it: Box<dyn Iterator<Item = &[f32; 2]>> = if pass == 0 {
            Box::new(p.iter())
        } else {
            Box::new(p.iter().rev())
        };
        for &q in it {
            while h.len() >= start + 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
    }
    (0..h.len())
        .map(|i| {
            let (a, b) = (h[i], h[(i + 1) % h.len()]);
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
        })
        .sum()
}

/// Slice heights, as fractions of standing height: ankles to chin.
pub const SLICES: usize = 48;

/// Bands of standing height for reporting fit error by body region:
/// (name, from, to) with `from` inclusive and `to` exclusive.
pub const REGION_BANDS: [(&str, f32, f32); 6] = [
    ("lower legs", 0.0, 0.29),
    ("thighs", 0.29, 0.47),
    ("hips/buttocks", 0.47, 0.56),
    ("waist/belly", 0.56, 0.66),
    ("chest/breasts", 0.66, 0.76),
    ("shoulders/neck", 0.76, 1.0),
];

fn slice_height(i: usize) -> f32 {
    0.04 + 0.82 * i as f32 / (SLICES - 1) as f32
}

/// The tape measurements of one standing body.
#[derive(Clone, Debug)]
pub struct Profile {
    /// Standing height, metres.
    pub height_m: f32,
    /// How far each arm hangs below horizontal, degrees (0 = T-pose).
    pub arm_drop_deg: f32,
    /// Gap between the ankles over leg length, as an angle, degrees.
    pub leg_spread_deg: f32,
    /// Per slice: sum of the girths of every piece, metres.
    pub girth: [f32; SLICES],
    /// Per slice: girth of the cut pieces that contain the middle line,
    /// metres.  Where the cut has no such piece (the two legs below the
    /// crotch) this is the sum of every piece, like `girth`.  Above the
    /// crotch it is the torso piece only: arms and hands hanging beside the
    /// torso do not stand in for the chest and waist.  When an arm is still
    /// joined to the torso in the cut, they are one piece and its girth is
    /// used.
    pub core_girth: [f32; SLICES],
    /// Per slice: front of the body on the middle line, metres (+Z).
    pub front: [f32; SLICES],
    /// Per slice: back of the body on the middle line, metres (-Z).
    pub back: [f32; SLICES],
    /// Per slice: half the full width (left reach + right reach) / 2.
    pub reach: [f32; SLICES],
    /// Named tape measures for the report, centimetres.
    pub tape: Vec<(&'static str, f32)>,
    /// Middle of the waist, front to back, before centring (metres).
    pub mid_z: f32,
}

impl Profile {
    /// Measures an aligned body (metres, +Y up, feet at 0, facing +Z).
    #[must_use]
    pub fn measure(p: &[[f32; 3]], tris: &[[u32; 3]]) -> Self {
        let (lo, hi) = bounds(p);
        let h = hi[1] - lo[1];
        let mut girth = [0.0; SLICES];
        let mut core_girth = [0.0; SLICES];
        let mut front = [0.0; SLICES];
        let mut back = [0.0; SLICES];
        let mut reach = [0.0; SLICES];
        let band = 0.045 * h;
        // Middle line depth: at the waist, so a body leaning a little does
        // not move every front and back.
        let mut torso_pieces = Vec::with_capacity(SLICES);
        for i in 0..SLICES {
            let y = lo[1] + slice_height(i) * h;
            let pieces = slice(p, tris, y);
            girth[i] = pieces.iter().map(|g| hull_perimeter(g)).sum();
            let centre: f32 = pieces
                .iter()
                .filter(|g| {
                    let b = box2(g);
                    b[0] <= 0.0 && b[2] >= 0.0
                })
                .map(|g| hull_perimeter(g))
                .sum();
            core_girth[i] = if centre > 0.0 { centre } else { girth[i] };
            let mid: Vec<f32> = pieces
                .iter()
                .flatten()
                .filter(|q| q[0].abs() < band)
                .map(|q| q[1])
                .collect();
            // Between the legs there is no middle line: use the nearest
            // points to it instead.
            let (f, b) = if mid.is_empty() {
                let near = pieces
                    .iter()
                    .flatten()
                    .fold(f32::MAX, |m, q| m.min(q[0].abs()));
                let ring: Vec<f32> = pieces
                    .iter()
                    .flatten()
                    .filter(|q| q[0].abs() < near + band)
                    .map(|q| q[1])
                    .collect();
                (
                    ring.iter().cloned().fold(f32::MIN, f32::max),
                    ring.iter().cloned().fold(f32::MAX, f32::min),
                )
            } else {
                (
                    mid.iter().cloned().fold(f32::MIN, f32::max),
                    mid.iter().cloned().fold(f32::MAX, f32::min),
                )
            };
            front[i] = if f.is_finite() && f > f32::MIN {
                f
            } else {
                0.0
            };
            back[i] = if b.is_finite() && b < f32::MAX {
                b
            } else {
                0.0
            };
            let (l, r) = pieces
                .iter()
                .flatten()
                .fold((0.0f32, 0.0f32), |(l, r), q| (l.max(q[0]), r.max(-q[0])));
            reach[i] = 0.5 * (l + r);
            torso_pieces.push(pieces);
        }
        let waist_i = (0..SLICES)
            .find(|&i| slice_height(i) >= 0.61)
            .unwrap_or(SLICES / 2);
        let zc = 0.5 * (front[waist_i] + back[waist_i]);
        for i in 0..SLICES {
            front[i] -= zc;
            back[i] -= zc;
        }
        // Arm angle: the points beyond the shoulders, above the hips.
        let mut drops = Vec::new();
        for side in [1.0f32, -1.0] {
            let arm: Vec<[f32; 2]> = p
                .iter()
                .filter(|v| v[0] * side > 0.2 * h && v[1] > lo[1] + 0.4 * h)
                .map(|v| [v[0] * side, v[1]])
                .collect();
            if arm.len() < 30 {
                drops.push(80.0);
                continue;
            }
            let n = arm.len() as f32;
            let c = arm
                .iter()
                .fold([0.0, 0.0], |a, q| [a[0] + q[0] / n, a[1] + q[1] / n]);
            let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
            for q in &arm {
                let (dx, dy) = (q[0] - c[0], q[1] - c[1]);
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
            let a = 0.5 * (2.0 * sxy).atan2(sxx - syy);
            drops.push((-a).to_degrees().clamp(-30.0, 85.0));
        }
        let arm_drop_deg = 0.5 * (drops[0] + drops[1]);
        // Leg spread: ankle centres apart, against crotch height.
        let ank = slice(p, tris, lo[1] + 0.06 * h);
        let mut cx: Vec<f32> = ank
            .iter()
            .map(|g| g.iter().map(|q| q[0]).sum::<f32>() / g.len() as f32)
            .collect();
        cx.sort_by(f32::total_cmp);
        let gap = if cx.len() >= 2 {
            cx[cx.len() - 1] - cx[0]
        } else {
            0.0
        };
        let leg_spread_deg = (0.5 * gap / (0.45 * h)).atan().to_degrees();
        let at = |f: f32| {
            let i = ((f - 0.04) / 0.82 * (SLICES - 1) as f32).round() as usize;
            i.min(SLICES - 1)
        };
        // Named tapes (report only): the biggest or smallest torso piece in
        // each zone.
        let torso_girth = |i: usize| {
            torso_pieces[i]
                .iter()
                .filter(|g| g.iter().any(|q| q[0].abs() < band))
                .map(|g| hull_perimeter(g))
                .fold(0.0f32, f32::max)
        };
        let limb = |i: usize| {
            let mut gs: Vec<f32> = torso_pieces[i].iter().map(|g| hull_perimeter(g)).collect();
            gs.sort_by(|a, b| b.total_cmp(a));
            gs.first().copied().unwrap_or(0.0)
        };
        let zone_max = |a: f32, b: f32, f: &dyn Fn(usize) -> f32| {
            (at(a)..=at(b)).map(f).fold(0.0f32, f32::max)
        };
        let zone_min = |a: f32, b: f32, f: &dyn Fn(usize) -> f32| {
            let m = (at(a)..=at(b))
                .map(f)
                .filter(|&g| g > 0.0)
                .fold(f32::MAX, f32::min);
            if m == f32::MAX { 0.0 } else { m }
        };
        let tape = vec![
            ("height", h * 100.0),
            ("chest / bust", zone_max(0.68, 0.71, &torso_girth) * 100.0),
            ("waist", zone_min(0.57, 0.66, &torso_girth) * 100.0),
            ("hips", zone_max(0.46, 0.54, &torso_girth) * 100.0),
            ("thigh", zone_max(0.38, 0.44, &limb) * 100.0),
            ("calf", zone_max(0.15, 0.25, &limb) * 100.0),
            (
                "bust depth",
                zone_max(0.66, 0.76, &|i| front[i] - back[i]) * 100.0,
            ),
            (
                "seat depth",
                zone_max(0.44, 0.54, &|i| front[i] - back[i]) * 100.0,
            ),
        ];
        Self {
            height_m: h,
            arm_drop_deg,
            leg_spread_deg,
            girth,
            core_girth,
            front,
            back,
            reach,
            tape,
            mid_z: zc,
        }
    }

    /// Mean absolute tape difference per [`REGION_BANDS`] region,
    /// centimetres.  The four readings are the ones [`Profile::residuals`]
    /// uses: half the girth difference, the front and back differences, and
    /// half the side-reach difference, averaged over the slices in the band.
    #[must_use]
    pub fn region_errors_cm(&self, target: &Profile) -> [f32; 6] {
        let mut sum = [0.0f64; 6];
        let mut count = [0usize; 6];
        for i in 0..SLICES {
            let h = slice_height(i);
            let r = {
                let g = 100.0 * (self.core_girth[i] - target.core_girth[i]) * 0.5;
                let f = 100.0 * (self.front[i] - target.front[i]);
                let b = 100.0 * (self.back[i] - target.back[i]);
                let s = 100.0 * (self.reach[i] - target.reach[i]) * 0.5;
                (g.abs() + f.abs() + b.abs() + s.abs()) as f64
            };
            if let Some(k) = REGION_BANDS
                .iter()
                .position(|&(_, from, to)| h >= from && h < to)
            {
                sum[k] += r;
                count[k] += 1;
            }
        }
        std::array::from_fn(|k| {
            if count[k] == 0 {
                0.0
            } else {
                (sum[k] / (4 * count[k]) as f64) as f32
            }
        })
    }

    /// Differences from `target`, centimetres, one number per measurement
    /// (girths, fronts, backs, side reach).
    #[must_use]
    pub fn residuals(&self, target: &Profile) -> Vec<f32> {
        let mut r = Vec::with_capacity(4 * SLICES);
        for i in 0..SLICES {
            r.push(100.0 * (self.core_girth[i] - target.core_girth[i]) * 0.5);
            r.push(100.0 * (self.front[i] - target.front[i]));
            r.push(100.0 * (self.back[i] - target.back[i]));
            r.push(100.0 * (self.reach[i] - target.reach[i]) * 0.5);
        }
        r
    }
}

// ---------------------------------------------------------------- preset

/// A body that came out of [`fit`]: only numbers, nothing of the source.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyPreset {
    pub name: String,
    /// 0 woman .. 1 man.
    pub sex: f32,
    pub height_m: f32,
    /// Mass asked of the scan body before the sliders, kg.
    pub mass_kg: f32,
    pub body_fat: f32,
    pub shape: BodyShape,
}

impl BodyPreset {
    /// The recipe that builds this body (mean scan body, so the sliders say
    /// everything). Faces and skin come from `seed` as usual.
    #[must_use]
    pub fn recipe(&self, seed: u64) -> PersonRecipe {
        PersonRecipe {
            seed,
            sex: self.sex,
            height_m: self.height_m,
            mass_kg: Some(self.mass_kg),
            body_fat: self.body_fat,
            variety: 0.0,
            body: self.shape,
            ..PersonRecipe::default()
        }
    }

    /// The preset as a small text file (`.fpbody`).
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "# Foreplay body preset: our own procedural body, fitted by tape measure."
        );
        let _ = writeln!(
            s,
            "# Load with foreplay_people::body_fit::BodyPreset::from_text."
        );
        let _ = writeln!(s, "name = {:?}", self.name);
        let _ = writeln!(s, "sex = {:.3}", self.sex);
        let _ = writeln!(s, "height_m = {:.3}", self.height_m);
        let _ = writeln!(s, "mass_kg = {:.1}", self.mass_kg);
        let _ = writeln!(s, "body_fat = {:.3}", self.body_fat);
        for a in BodyArea::ALL {
            let _ = writeln!(s, "{} = {:.2}", a.name(), self.shape.get(a));
        }
        s
    }

    /// Reads [`BodyPreset::to_text`]. Unknown lines are skipped, missing
    /// sliders stay 0.
    #[must_use]
    pub fn from_text(text: &str) -> Self {
        let mut p = BodyPreset {
            name: String::new(),
            sex: 0.5,
            height_m: 1.70,
            mass_kg: 65.0,
            body_fat: 0.25,
            shape: BodyShape::SCAN,
        };
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let (k, v) = (k.trim(), v.trim());
            if k == "name" {
                p.name = v.trim_matches('"').to_string();
                continue;
            }
            let Ok(x) = v.parse::<f32>() else { continue };
            match k {
                "sex" => p.sex = x.clamp(0.0, 1.0),
                "height_m" => p.height_m = x,
                "mass_kg" => p.mass_kg = x,
                "body_fat" => p.body_fat = x,
                _ => {
                    if let Some(a) = BodyArea::from_name(k) {
                        p.shape.set(a, x);
                    }
                }
            }
        }
        p
    }
}

// ---------------------------------------------------------------- fit

/// What [`fit`] found.
#[derive(Clone, Debug)]
pub struct BodyFit {
    pub preset: BodyPreset,
    pub alignment: Alignment,
    /// The source model, stood up (for pictures; never saved by us).
    pub source: FitMesh,
    pub source_profile: Profile,
    pub fitted_profile: Profile,
    /// Our body, posed like the source.
    pub fitted: FitMesh,
    /// Root mean square of every tape difference, centimetres.
    pub rms_cm: f32,
    /// Same, before any slider moved (the average body of that height).
    pub start_rms_cm: f32,
    /// How many of our bodies were built.
    pub builds: usize,
}

/// Parameters the fit moves: sex, mass per height squared, then sliders.
const P: usize = 2 + AREAS;
const SLIDER_LIMIT: f32 = 3.0;

fn preset_of(x: &[f32; P], height: f32, body_fat: f32) -> BodyPreset {
    let mut shape = BodyShape::SCAN;
    for (k, a) in BodyArea::ALL.into_iter().enumerate() {
        shape.set(a, x[2 + k].clamp(-SLIDER_LIMIT, SLIDER_LIMIT));
    }
    BodyPreset {
        name: String::new(),
        sex: x[0].clamp(0.0, 1.0),
        height_m: height,
        mass_kg: x[1].clamp(15.0, 45.0) * height * height,
        body_fat,
        shape,
    }
}

fn pose_of(arm: f32, legs: f32) -> PoseSpec {
    let mut p = PoseSpec::rest();
    p.rotate_sym("humerus", [0.0, 0.0, 1.0], -arm);
    p.rotate_sym("femur", [0.0, 0.0, 1.0], legs);
    p
}

/// Our body for a preset, posed, as a mesh.
fn body_mesh(preset: &BodyPreset, arm: f32, legs: f32) -> Result<FitMesh, PersonError> {
    let person = Person::new(&preset.recipe(1))?;
    let positions = person.pose(&pose_of(arm, legs))?;
    let (lo, _) = bounds(&positions);
    let positions = positions
        .into_iter()
        .map(|v| [v[0], v[1] - lo[1], v[2]])
        .collect();
    Ok(FitMesh {
        positions,
        triangles: person.triangles().to_vec(),
    })
}

fn run_parallel<T: Send, F: Fn(usize) -> T + Sync>(n: usize, threads: usize, f: F) -> Vec<T> {
    let threads = if threads == 0 {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    } else {
        threads
    }
    .clamp(1, n.max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let slots: Vec<std::sync::Mutex<Option<T>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let v = f(i);
                    *slots[i].lock().unwrap() = Some(v);
                }
            });
        }
    });
    for (o, s) in out.iter_mut().zip(slots) {
        *o = s.into_inner().unwrap();
    }
    out.into_iter().map(|o| o.expect("every job ran")).collect()
}

fn cost(r: &[f32]) -> f32 {
    // Huber at 3 cm: one bad slice (a hand touching a hip) can't pull the
    // whole fit.
    r.iter()
        .map(|&e| {
            let a = e.abs();
            if a < 3.0 { e * e } else { 6.0 * a - 9.0 }
        })
        .sum()
}

/// How much a slider standard deviation costs, in centimetres of tape
/// difference: keeps sliders that the tape can't see at 0.
const PRIOR_CM: f32 = 0.6;

/// Fits sex, mass and the body sliders to a body model.
///
/// # Errors
/// If the model can't be read or our body can't be built.
pub fn fit(mesh: &FitMesh, opt: &FitOptions) -> Result<BodyFit, FitError> {
    let (source, alignment) = align(mesh, opt.height_m)?;
    let target = Profile::measure(&source.positions, &source.triangles);
    let height = target.height_m;
    let bmi0 = 22.0;
    let sexes: Vec<f32> = match opt.sex {
        Some(s) => vec![s.clamp(0.0, 1.0)],
        None => vec![0.0, 0.5, 1.0],
    };
    let mut builds = 0usize;
    // Pose: match arm and leg angles on the average body (cheap: one build,
    // many poses).
    let probe = preset_of(
        &{
            let mut x = [0.0; P];
            x[0] = sexes[sexes.len() / 2];
            x[1] = bmi0;
            x
        },
        height,
        opt.body_fat,
    );
    let person = Person::new(&probe.recipe(1))?;
    builds += 1;
    let tris = person.triangles().to_vec();
    let (mut arm, mut legs) = (target.arm_drop_deg, target.leg_spread_deg);
    for _ in 0..4 {
        let pos = person.pose(&pose_of(arm, legs))?;
        let (lo, _) = bounds(&pos);
        let pos: Vec<[f32; 3]> = pos
            .into_iter()
            .map(|v| [v[0], v[1] - lo[1], v[2]])
            .collect();
        let m = Profile::measure(&pos, &tris);
        arm += target.arm_drop_deg - m.arm_drop_deg;
        legs += target.leg_spread_deg - m.leg_spread_deg;
        arm = arm.clamp(-30.0, 88.0);
        legs = legs.clamp(-5.0, 30.0);
    }
    let eval = |x: &[f32; P]| -> Result<(Vec<f32>, Profile), PersonError> {
        let preset = preset_of(x, height, opt.body_fat);
        let m = body_mesh(&preset, arm, legs)?;
        let prof = Profile::measure(&m.positions, &m.triangles);
        let mut r = prof.residuals(&target);
        for k in 0..AREAS {
            r.push(PRIOR_CM * x[2 + k]);
        }
        Ok((r, prof))
    };
    // Start: for each sex, the mass whose girths match best (a few tries),
    // then keep the best sex.
    let masses = [16.5f32, 19.0, 22.0, 26.0, 31.0, 37.0];
    let starts: Vec<[f32; P]> = sexes
        .iter()
        .flat_map(|&s| {
            masses.iter().map(move |&b| {
                let mut x = [0.0; P];
                x[0] = s;
                x[1] = b;
                x
            })
        })
        .collect();
    let tried = run_parallel(starts.len(), opt.threads, |i| {
        eval(&starts[i]).map(|(r, _)| cost(&r))
    });
    builds += starts.len();
    let mut best = (0, f32::MAX);
    for (i, c) in tried.into_iter().enumerate() {
        let c = c?;
        if c < best.1 {
            best = (i, c);
        }
    }
    let best = best.0;
    let mut x = starts[best];
    let (mut r, _) = eval(&x)?;
    builds += 1;
    let start_rms = rms(&r[..4 * SLICES]);
    let free_sex = opt.sex.is_none();
    for _ in 0..opt.rounds {
        // Jacobian by finite differences, one body per parameter.
        let steps: Vec<f32> = (0..P)
            .map(|k| match k {
                0 => {
                    if x[0] > 0.5 {
                        -0.15
                    } else {
                        0.15
                    }
                }
                1 => 1.0,
                _ => {
                    if x[k] > 0.0 {
                        -0.35
                    } else {
                        0.35
                    }
                }
            })
            .collect();
        let cols = run_parallel(P, opt.threads, |k| {
            if k == 0 && !free_sex {
                return Ok(vec![0.0; r.len()]);
            }
            let mut y = x;
            y[k] += steps[k];
            eval(&y).map(|(d, _)| {
                d.iter()
                    .zip(&r)
                    .map(|(a, b)| (a - b) / steps[k])
                    .collect::<Vec<f32>>()
            })
        });
        builds += P;
        let mut jac: Vec<Vec<f32>> = Vec::with_capacity(P);
        for c in cols {
            jac.push(c?);
        }
        // Weighted normal equations (Huber weights), Levenberg damping.
        let w: Vec<f32> = r
            .iter()
            .map(|e| if e.abs() < 3.0 { 1.0 } else { 3.0 / e.abs() })
            .collect();
        let mut a = [[0.0f32; P]; P];
        let mut b = [0.0f32; P];
        for i in 0..P {
            for j in 0..P {
                a[i][j] = (0..r.len()).map(|n| w[n] * jac[i][n] * jac[j][n]).sum();
            }
            b[i] = -(0..r.len()).map(|n| w[n] * jac[i][n] * r[n]).sum::<f32>();
        }
        let c0 = cost(&r);
        let mut improved = false;
        for lambda in [0.05f32, 0.5, 5.0] {
            let mut m = a;
            for i in 0..P {
                m[i][i] += lambda * (a[i][i] + 1.0);
            }
            if !free_sex {
                for j in 0..P {
                    m[0][j] = 0.0;
                    m[j][0] = 0.0;
                }
                m[0][0] = 1.0;
            }
            let mut rhs = b;
            if !free_sex {
                rhs[0] = 0.0;
            }
            let step = solve_n(m, rhs);
            let mut y = x;
            for k in 0..P {
                y[k] += step[k];
            }
            y[0] = y[0].clamp(0.0, 1.0);
            y[1] = y[1].clamp(15.0, 45.0);
            for k in 2..P {
                y[k] = y[k].clamp(-SLIDER_LIMIT, SLIDER_LIMIT);
            }
            let (d, _) = eval(&y)?;
            builds += 1;
            if cost(&d) < c0 {
                x = y;
                r = d;
                improved = true;
                break;
            }
        }
        if !improved {
            break;
        }
    }
    let mut preset = preset_of(&x, height, opt.body_fat);
    // Mass that comes out is what the body weighs at its density.
    let fitted = body_mesh(&preset, arm, legs)?;
    builds += 1;
    let fitted_profile = Profile::measure(&fitted.positions, &fitted.triangles);
    let rms_cm = rms(&fitted_profile.residuals(&target));
    // Both stand on the same middle line for pictures.
    let centre = |m: &mut FitMesh, z: f32| m.positions.iter_mut().for_each(|v| v[2] -= z);
    let mut fitted = fitted;
    let mut source = source;
    centre(&mut fitted, fitted_profile.mid_z);
    centre(&mut source, target.mid_z);
    preset.mass_kg = (preset.mass_kg * 10.0).round() / 10.0;
    Ok(BodyFit {
        preset,
        alignment,
        source,
        source_profile: target,
        fitted_profile,
        fitted,
        rms_cm,
        start_rms_cm: start_rms,
        builds,
    })
}

fn rms(r: &[f32]) -> f32 {
    (r.iter().map(|e| e * e).sum::<f32>() / r.len().max(1) as f32).sqrt()
}

fn solve_n(mut a: [[f32; P]; P], mut b: [f32; P]) -> [f32; P] {
    for c in 0..P {
        let piv = (c..P)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap();
        a.swap(c, piv);
        b.swap(c, piv);
        let d = a[c][c];
        if d.abs() < 1e-9 {
            continue;
        }
        for r in 0..P {
            if r != c {
                let f = a[r][c] / d;
                for k in c..P {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    std::array::from_fn(|i| {
        if a[i][i].abs() < 1e-9 {
            0.0
        } else {
            b[i] / a[i][i]
        }
    })
}

// ---------------------------------------------------------------- files

/// Reads the plain binary mesh that `scripts/people/fit_body.py` writes:
/// magic `FPM1`, u32 vertex count, u32 triangle count, f32 xyz per vertex,
/// u32 x3 per triangle, little endian.
///
/// # Errors
/// If the bytes are not such a mesh.
pub fn read_fpm(bytes: &[u8]) -> Result<FitMesh, FitError> {
    if bytes.len() < 12 || &bytes[..4] != b"FPM1" {
        return Err(FitError::Empty);
    }
    let u = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let (nv, nt) = (u(4) as usize, u(8) as usize);
    if bytes.len() < 12 + 12 * nv + 12 * nt {
        return Err(FitError::Empty);
    }
    let f = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let positions = (0..nv)
        .map(|i| {
            let o = 12 + 12 * i;
            [f(o), f(o + 4), f(o + 8)]
        })
        .collect();
    let base = 12 + 12 * nv;
    let triangles = (0..nt)
        .map(|i| {
            let o = base + 12 * i;
            [u(o), u(o + 4), u(o + 8)]
        })
        .collect();
    Ok(FitMesh {
        positions,
        triangles,
    })
}

/// Reads the vertices and faces of a Wavefront OBJ (polygons are fanned).
#[must_use]
pub fn read_obj(text: &str) -> FitMesh {
    let mut m = FitMesh::default();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let c: Vec<f32> = it.take(3).filter_map(|s| s.parse().ok()).collect();
                if c.len() == 3 {
                    m.positions.push([c[0], c[1], c[2]]);
                }
            }
            Some("f") => {
                let n = m.positions.len() as i64;
                let idx: Vec<u32> = it
                    .filter_map(|s| s.split('/').next()?.parse::<i64>().ok())
                    .map(|i| {
                        if i < 0 {
                            (n + i) as u32
                        } else {
                            (i - 1) as u32
                        }
                    })
                    .collect();
                for k in 1..idx.len().saturating_sub(1) {
                    m.triangles.push([idx[0], idx[k], idx[k + 1]]);
                }
            }
            _ => {}
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn our(recipe: &PersonRecipe, arm: f32) -> FitMesh {
        let p = Person::new(recipe).unwrap();
        FitMesh {
            positions: p.pose(&pose_of(arm, 0.0)).unwrap(),
            triangles: p.triangles().to_vec(),
        }
    }

    #[test]
    fn preset_text_round_trips() {
        let p = BodyPreset {
            name: "Test".into(),
            sex: 0.2,
            height_m: 1.66,
            mass_kg: 58.5,
            body_fat: 0.24,
            shape: BodyShape::of(&[(BodyArea::Waist, -1.25), (BodyArea::Hips, 0.75)]),
        };
        assert_eq!(BodyPreset::from_text(&p.to_text()), p);
    }

    #[test]
    fn stands_up_a_z_up_centimetre_model_facing_x() {
        let m = our(&PersonRecipe::woman(3, 1.70, 62.0), 40.0);
        // Z up, centimetres, facing +X, moved somewhere else.
        let turned = FitMesh {
            positions: m
                .positions
                .iter()
                .map(|v| [100.0 * v[2] + 30.0, -100.0 * v[0], 100.0 * v[1] + 7.0])
                .collect(),
            triangles: m.triangles.clone(),
        };
        let (a, al) = align(&turned, None).unwrap();
        assert_eq!(al.units_per_metre, 100.0);
        assert_eq!(al.up, "+Z");
        assert_eq!(al.facing, "+X");
        let pa = Profile::measure(&a.positions, &a.triangles);
        let (lo, _) = bounds(&m.positions);
        let mm: Vec<[f32; 3]> = m
            .positions
            .iter()
            .map(|v| [v[0], v[1] - lo[1], v[2]])
            .collect();
        let pm = Profile::measure(&mm, &m.triangles);
        let r = rms(&pa.residuals(&pm));
        assert!(r < 1.0, "realigned profile differs by {r} cm");
    }

    /// Builds a body with known sliders in an A-pose, scrambles its layout,
    /// and checks the fit finds the sliders again. Slow in debug builds:
    /// `cargo test --release -p foreplay-people body_fit -- --ignored`.
    #[test]
    #[ignore = "builds about 130 bodies; run in release"]
    fn finds_known_sliders_again() {
        let mut r = PersonRecipe::woman(5, 1.64, 58.0);
        r.variety = 0.0;
        r.body = BodyShape::of(&[
            (BodyArea::Waist, -1.0),
            (BodyArea::Hips, 1.2),
            (BodyArea::Thighs, 0.6),
        ]);
        let m = our(&r, 50.0);
        let soup = FitMesh {
            positions: m
                .triangles
                .iter()
                .rev()
                .flat_map(|t| t.map(|i| m.positions[i as usize]))
                .collect(),
            triangles: (0..m.triangles.len() as u32)
                .map(|k| [3 * k, 3 * k + 1, 3 * k + 2])
                .collect(),
        };
        let f = fit(&soup, &FitOptions::default()).unwrap();
        assert!(f.rms_cm < 0.4, "rms {}", f.rms_cm);
        for (a, want) in [
            (BodyArea::Waist, -1.0),
            (BodyArea::Hips, 1.2),
            (BodyArea::Thighs, 0.6),
        ] {
            let got = f.preset.shape.get(a);
            assert!((got - want).abs() < 0.3, "{a:?}: {got} vs {want}");
        }
        assert!(f.preset.sex < 0.2);
    }

    fn box_mesh(x0: f32, x1: f32, z0: f32, z1: f32, y0: f32, y1: f32) -> FitMesh {
        let positions = vec![
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y0, z1],
            [x0, y0, z1],
            [x0, y1, z0],
            [x1, y1, z0],
            [x1, y1, z1],
            [x0, y1, z1],
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        FitMesh {
            positions,
            triangles,
        }
    }

    #[test]
    fn core_girth_leaves_out_an_arm_beside_the_torso() {
        let mut m = box_mesh(-0.05, 0.05, -0.05, 0.05, 0.0, 1.6);
        let arm = box_mesh(0.20, 0.25, -0.02, 0.02, 0.0, 1.6);
        let off = m.positions.len() as u32;
        m.positions.extend(arm.positions);
        m.triangles
            .extend(arm.triangles.iter().map(|t| t.map(|i| i + off)));
        let p = Profile::measure(&m.positions, &m.triangles);
        let i = 20;
        assert!((p.girth[i] - 0.58).abs() < 0.01, "girth {}", p.girth[i]);
        assert!(
            (p.core_girth[i] - 0.40).abs() < 0.01,
            "core {}",
            p.core_girth[i]
        );
        assert!(p.core_girth[i] < p.girth[i]);
    }

    #[test]
    fn region_bands_cover_every_slice() {
        let mut n = [0usize; REGION_BANDS.len()];
        for i in 0..SLICES {
            let h = slice_height(i);
            n[REGION_BANDS
                .iter()
                .position(|&(_, from, to)| h >= from && h < to)
                .unwrap()] += 1;
        }
        assert_eq!(n, [15, 10, 5, 6, 6, 6]);
    }
}
