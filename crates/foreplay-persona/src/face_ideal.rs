// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Faces with ideal proportions that are still faces somebody could have.
//!
//! [`FaceSizes::of`] measures a face in millimetres. [`ideal_face`] starts from
//! any scanned face ([`ScanFaces`]) and finds the likeliest real one near it
//! that has given sizes and two equal sides. The answer stays within what real
//! heads vary by, so nothing is stretched the way a slider stretches it.
//!
//! [`IDEAL_WOMAN`] and [`IDEAL_MAN`] come from published measurements of
//! groups of people, never of one person:
//! * 21 women and 21 men known for their looks, doi 10.1093/asjof/ojad046:
//!   face, eye, nose and jaw widths, tilt of the eyes, thirds of the face;
//! * attractive women measured in 3D (Galantucci and others, "Three-dimensional
//!   anthropometric database of attractive Caucasian women"): nose length
//!   50.3 mm, nose to chin 48.1, mouth 45.7, red of the lips 18.0, eyes corner
//!   to corner 84.0, face 131.5;
//! * the Nefertiti bust, doi 10.1055/s-0042-1759496: eye, gap between the eyes
//!   and nose all one width.
//!
//! Where a paper's landmark is not one of our points (chin, jaw corner,
//! tilt), the scans' average is moved by the difference the paper found.

use std::sync::OnceLock;

use bevy_math::Vec3;
use foreplay_people::ScanFaces;
use foreplay_people::basis::Basis;
use foreplay_people::scan_face::IDENTITY;

use crate::face_control::{Side, handle_position, handles, on_midline};

/// Number of sizes in [`FaceSizes`].
pub const SIZES: usize = 19;

/// Names of [`FaceSizes`], in order: millimetres, the tilt in degrees.
pub const SIZE_NAMES: [&str; SIZES] = [
    "between eyes", "across eyes", "nose width", "mouth width", "face width", "jaw corners", "jaw middle",
    "nose length", "nose to chin", "lip height", "nose to lip", "brow to eye", "eye opening", "eye tilt",
    "jaw front", "chin width", "nose sides", "nostrils", "low cheeks",
];

/// The sizes that decide a face's proportions, at the scans' own scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceSizes(pub [f32; SIZES]);

/// What women admired for their looks have in common.
pub const IDEAL_WOMAN: FaceSizes =
    FaceSizes([
    32.2, 86.0, 25.0, 47.0, 131.0, 88.0, 76.0, 49.0, 49.0, 19.5, 12.5, 30.0, 14.3, 6.3, 62.0, 36.5, 16.5, 11.0, 85.0,
]);

/// What men admired for their looks have in common.
pub const IDEAL_MAN: FaceSizes =
    FaceSizes([
    33.0, 88.0, 29.0, 51.0, 136.0, 106.0, 94.0, 51.5, 55.0, 17.5, 14.5, 26.5, 13.0, 4.5, 74.0, 43.5, 18.5, 12.5, 90.0,
]);

impl FaceSizes {
    /// Measures `skin` (metres), whose vertices are in the order of `mean_cm`.
    ///
    /// # Panics
    /// If `skin` has no vertices.
    #[must_use]
    pub fn of(mean_cm: &[Vec3], skin: &[Vec3]) -> Self {
        Self::from_points(|name, side| handle_position(name, side, mean_cm, skin).expect("a face point"))
    }

    fn from_points(at: impl Fn(&str, Side) -> Vec3) -> Self {
        let l = |n: &str| at(n, Side::Left) * 1000.0;
        let r = |n: &str| at(n, Side::Right) * 1000.0;
        let wide = |n: &str| (l(n) - r(n)).length();
        let long = |a: &str, b: &str| (l(a) - l(b)).length();
        let y = |n: &str| 0.5 * (l(n).y + r(n).y);
        let (inner, outer) = (wide("eye_inner"), wide("eye_outer"));
        Self([
            inner,
            outer,
            wide("nose_wing"),
            wide("mouth_corner"),
            wide("cheekbone_side"),
            wide("jaw_corner"),
            wide("jaw_middle"),
            long("nose_root", "nose_base"),
            long("nose_base", "chin"),
            long("lip_top", "lip_bottom"),
            long("nose_base", "lip_top"),
            y("brow_middle") - 0.5 * (y("eye_upper") + y("eye_lower")),
            y("eye_upper") - y("eye_lower"),
            (y("eye_outer") - y("eye_inner")).atan2(0.5 * (outer - inner)).to_degrees(),
            wide("jaw_line"),
            wide("chin_side"),
            wide("nose_flank"),
            wide("nostril"),
            wide("cheek_low"),
        ])
    }

    /// Part of the way to other sizes.
    #[must_use]
    pub fn toward(self, other: Self, amount: f32) -> Self {
        Self(std::array::from_fn(|k| self.0[k] + amount * (other.0[k] - self.0[k])))
    }
}

/// The named points of a face: where they are when every number is 0, and what
/// each number does to them.
struct Points {
    /// Their names; the lists below have the left and the right one of each.
    named: Vec<&'static str>,
    zero: Vec<Vec3>,
    modes: Vec<Vec<Vec3>>,
}

impl Points {
    fn get() -> &'static Self {
        static P: OnceLock<Points> = OnceLock::new();
        P.get_or_init(Self::new)
    }

    fn new() -> Self {
        let (b, scan) = (Basis::builtin(), ScanFaces::builtin());
        let mean_cm: Vec<Vec3> = b.base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
        let index: Vec<Vec3> = (0..mean_cm.len()).map(|i| Vec3::splat(i as f32)).collect();
        let named: Vec<&str> = handles().collect();
        let used: Vec<usize> = named
            .iter()
            .flat_map(|n| [Side::Left, Side::Right].map(|s| handle_position(n, s, &mean_cm, &index).expect("a point").x as usize))
            .collect();
        let pick = |v: &[[f32; 3]]| used.iter().map(|&i| Vec3::from(v[i])).collect::<Vec<_>>();
        let mut zero = b.base.clone();
        scan.add_into(&mut zero, &[0.0; IDENTITY], 1.0);
        let modes = (0..IDENTITY)
            .map(|k| {
                let mut one = [0.0; IDENTITY];
                one[k] = 1.0;
                let mut v = vec![[0.0; 3]; b.base.len()];
                scan.identity.add_into(&mut v, &one, 1.0);
                pick(&v)
            })
            .collect();
        Self { named, zero: pick(&zero), modes }
    }

    fn at(&self, face: &[f32]) -> Vec<Vec3> {
        let mut at = self.zero.clone();
        for (m, w) in self.modes.iter().zip(face) {
            at.iter_mut().zip(m).for_each(|(p, d)| *p += *w * *d);
        }
        at
    }

    fn sizes(&self, p: &[Vec3]) -> FaceSizes {
        FaceSizes::from_points(|name, side| {
            let k = self.named.iter().position(|n| *n == name).expect("a point");
            p[2 * k + usize::from(side == Side::Right)]
        })
    }

    /// The sizes, then, with `even`, how far apart the two sides are.
    fn measure(&self, p: &[Vec3], even: bool) -> Vec<f32> {
        let mut out = self.sizes(p).0.to_vec();
        for (k, name) in self.named.iter().enumerate().filter(|_| even) {
            let (l, r) = (p[2 * k] * 1000.0, p[2 * k + 1] * 1000.0);
            if on_midline(name) {
                out.push(l.x);
            } else {
                out.extend([l.x + r.x, l.y - r.y, l.z - r.z]);
            }
        }
        out
    }
}

/// The likeliest real face near `start` with these sizes and equal sides.
///
/// `start` and the answer are numbers for [`ScanFaces`]. Sizes are met to a
/// fraction of a millimetre unless they contradict each other.
#[must_use]
pub fn ideal_face(start: &[f32], sizes: &FaceSizes) -> [f32; IDENTITY] {
    nearest(start, sizes, true)
}

/// The face `start` with one of its sizes ([`SIZE_NAMES`]) changed by `more`
/// millimetres (degrees for the tilt). The other sizes stay, and the rest of
/// the face moves only as far as it must to join up. Takes a few milliseconds.
///
/// # Panics
/// If there is no size number `size`.
#[must_use]
pub fn resize(start: &[f32], size: usize, more: f32) -> [f32; IDENTITY] {
    let mut sizes = sizes_of(start);
    sizes.0[size] += more;
    nearest(start, &sizes, false)
}

/// The sizes of a face given by its [`ScanFaces`] numbers.
#[must_use]
pub fn sizes_of(face: &[f32]) -> FaceSizes {
    let points = Points::get();
    points.sizes(&points.at(face))
}

fn nearest(start: &[f32], sizes: &FaceSizes, even: bool) -> [f32; IDENTITY] {
    let (points, scan) = (Points::get(), ScanFaces::builtin());
    let start: [f32; IDENTITY] = std::array::from_fn(|k| start.get(k).copied().unwrap_or(0.0));
    let mut c = start;
    for _ in 0..5 {
        let at = points.at(&c);
        let now = points.measure(&at, even);
        let rows = now.len();
        // How each size answers to each number, in steps of real variety.
        let slope: Vec<Vec<f32>> = points
            .modes
            .iter()
            .zip(&scan.spread)
            .map(|(m, s)| {
                let e = 0.05 * s.max(1e-4);
                let moved: Vec<Vec3> = at.iter().zip(m).map(|(p, d)| *p + e * *d).collect();
                points.measure(&moved, even).iter().zip(&now).map(|(a, b)| (a - b) / 0.05).collect()
            })
            .collect();
        let mut a = vec![vec![0.0f64; rows + 1]; rows];
        for i in 0..rows {
            for j in 0..rows {
                a[i][j] = slope.iter().map(|s| f64::from(s[i]) * f64::from(s[j])).sum();
            }
            // Allowed miss: 0.3 mm in a size, 0.2 mm between the sides.
            a[i][i] += if i < SIZES { 0.09 } else { 0.04 };
            let want = if i < SIZES { sizes.0[i] } else { 0.0 };
            let from_start: f32 =
                (0..IDENTITY).map(|k| slope[k][i] * (c[k] - start[k]) / scan.spread[k].max(1e-4)).sum();
            a[i][rows] = f64::from(want - now[i] + from_start);
        }
        let x = solve(a);
        for k in 0..IDENTITY {
            let step: f64 = x.iter().zip(&slope[k]).map(|(x, s)| x * f64::from(*s)).sum();
            c[k] = start[k] + scan.spread[k] * step as f32;
        }
    }
    c
}

/// Solves a symmetric positive system whose last column is the right side.
fn solve(mut a: Vec<Vec<f64>>) -> Vec<f64> {
    let n = a.len();
    for i in 0..n {
        let top = a[i].clone();
        for row in &mut a[i + 1..] {
            let f = row[i] / top[i];
            row[i..].iter_mut().zip(&top[i..]).for_each(|(r, t)| *r -= f * t);
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let done: f64 = (i + 1..n).map(|j| a[i][j] * x[j]).sum();
        x[i] = (a[i][n] - done) / a[i][i];
    }
    x
}

/// How unusual a face is: 1 is as far from the average of its sex as real
/// people are.
#[must_use]
pub fn rarity(face: &[f32], sex: f32) -> f32 {
    let scan = ScanFaces::builtin();
    let average = scan.average(sex, [1.0; 4]);
    let sum: f32 = face
        .iter()
        .zip(&average)
        .zip(&scan.spread)
        .map(|((c, a), s)| ((c - a) / s.max(1e-4)).powi(2))
        .sum();
    (sum / IDENTITY as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ideal_faces_have_the_sizes_and_stay_human() {
        let (b, scan) = (Basis::builtin(), ScanFaces::builtin());
        let mean_cm: Vec<Vec3> = b.base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
        for (sex, sizes) in [(0.0, IDEAL_WOMAN), (1.0, IDEAL_MAN)] {
            for seed in 0..2 {
                let c = ideal_face(&scan.random(seed, sex, 0.6), &sizes);
                assert!(rarity(&c, sex) < 1.4, "seed {seed}: {}", rarity(&c, sex));
                let mut v = b.base.clone();
                scan.add_into(&mut v, &c, 1.0);
                let v: Vec<Vec3> = v.into_iter().map(Vec3::from).collect();
                let got = FaceSizes::of(&mean_cm, &v);
                for k in 0..SIZES {
                    assert!((got.0[k] - sizes.0[k]).abs() < 0.8, "{}: {} for {}", SIZE_NAMES[k], got.0[k], sizes.0[k]);
                }
            }
        }
    }

    #[test]
    fn one_size_changes_and_the_others_stay() {
        let start = ScanFaces::builtin().random(4, 1.0, 0.8);
        let was = sizes_of(&start);
        for (size, more) in [(2, 5.0), (3, -4.0), (7, 6.0), (15, 4.0)] {
            let got = sizes_of(&resize(&start, size, more));
            for k in 0..SIZES {
                let want = was.0[k] + if k == size { more } else { 0.0 };
                assert!((got.0[k] - want).abs() < 0.8, "{} for {}: {} not {want}", SIZE_NAMES[k], SIZE_NAMES[size], got.0[k]);
            }
        }
    }
}
