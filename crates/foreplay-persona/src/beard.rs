// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Grown beards: moustache, lip patch, chin, jaw and cheeks, each with its own
//! length, so that a full beard, a moustache alone or a goatee are the same
//! thing with other numbers.
//!
//! Places are kept on the mean head (centimetres), so a beard sits where it
//! should on every face. The hairs lie along the skin the way they grow, lift
//! off it as they get longer, and never go into it. Stubble of a few days is
//! [`FaceParams::stubble`](crate::face_space::FaceParams::stubble).

use std::collections::HashMap;

use bevy_math::{IVec3, Vec3};

use crate::face_space::{HairStrand, rand01, smoothstep, tri_area};

/// A beard. Lengths are 0 none .. 1 long (about 4 cm); all 0 is clean shaven.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beard {
    pub moustache: f32,
    /// The patch right under the lower lip.
    pub patch: f32,
    pub chin: f32,
    pub jaw: f32,
    /// Between the jaw's edge and the cheekbone, up to the sideburns.
    pub cheeks: f32,
    /// How thickly it grows, 0 sparse .. 1 dense.
    pub density: f32,
    /// How far the moustache comes down past the corners of the mouth, 0 .. 1.
    pub droop: f32,
    /// How wavy the hairs are, 0 .. 1.
    pub curl: f32,
    /// Share of pale or grey hairs, 0 .. 1.
    pub grey: f32,
    /// Darker or lighter than the hair on the head, -1 .. 1.
    pub shade: f32,
}

impl Default for Beard {
    fn default() -> Self {
        Self {
            moustache: 0.0,
            patch: 0.0,
            chin: 0.0,
            jaw: 0.0,
            cheeks: 0.0,
            density: 0.6,
            droop: 0.4,
            curl: 0.3,
            grey: 0.0,
            shade: 0.0,
        }
    }
}

/// Longest hair, metres.
const LONGEST: f32 = 0.04;
/// Hairs per square centimetre where a beard is densest.
const DENSEST: f32 = 150.0;
/// Pieces of a hair.
const STEPS: usize = 10;

/// One part of a beard at a place: how likely a hair is and how long.
#[derive(Clone, Copy, Default)]
struct Growth {
    cover: f32,
    length: f32,
    /// Sideways part of the way it grows, away from the middle.
    out: f32,
    /// How far it stands off the skin, 0 flat .. 1 upright.
    lift: f32,
}

impl Beard {
    /// Whether there is nothing to grow.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.parts().iter().all(|v| *v <= 0.0)
    }

    fn parts(&self) -> [f32; 5] {
        [self.moustache, self.patch, self.chin, self.jaw, self.cheeks]
    }

    /// What grows at a place on the mean head, centimetres.
    fn at(&self, q: Vec3) -> Growth {
        let x = q.x.abs();
        let y = q.y;
        if q.z < 1.0 || !(147.0..161.5).contains(&y) {
            return Growth::default();
        }
        let band = |v: f32, lo: f32, hi: f32, soft: f32| {
            smoothstep(lo - soft, lo + soft, v) * smoothstep(hi + soft, hi - soft, v)
        };
        let front = smoothstep(10.2, 11.2, q.z);

        // Moustache: under the nose, falling away past the mouth's corner. Its
        // lower edge leaves a strip of skin over the lip.
        let end = 2.75 + 0.75 * self.droop;
        let top = 157.95 - 0.12 * (x - 1.0).max(0.0) - 0.42 * (x - 1.9).max(0.0).powf(1.4);
        let low = 156.85 - 0.95 * smoothstep(1.9, 2.8, x) * (0.35 + 0.65 * self.droop);
        let lip = front
            * band(y, low, top, 0.22)
            * smoothstep(end + 0.25, end - 0.45, x)
            * (0.22 + 0.78 * smoothstep(0.25, 1.0, x));
        // Lip patch: dense in the middle, thin beside it.
        let patch = front * band(y, 153.75, 154.85, 0.18) * smoothstep(1.35, 0.35, x);
        // Chin: the front below the patch, with a thinner line down its middle.
        let chin_y = band(y, 149.6, 153.0 - 0.25 * (x - 1.0).max(0.0), 0.75);
        let chin = smoothstep(9.0, 10.6, q.z)
            * chin_y
            * smoothstep(3.9, 2.6, x)
            * (0.5 + 0.5 * smoothstep(0.05, 0.8, x));
        // Jaw: along its edge, chin to ear. Cheeks: above it, to a line that
        // climbs from the mouth's corner to the sideburn.
        let edge = 152.4 + 2.6 * smoothstep(3.2, 6.6, x);
        let side = smoothstep(2.4, 3.8, x) * smoothstep(3.0, 4.6, q.z);
        let jaw = side * band(y, edge - 1.9, edge + 1.1, 0.65);
        let line = 153.9 + 6.8 * smoothstep(3.1, 6.9, x);
        let cheeks = side * smoothstep(line + 0.7, line - 1.1, y) * smoothstep(edge - 0.2, edge + 1.2, y);

        let grown = |share: f32, length: f32, out: f32, lift: f32| Growth {
            cover: share * smoothstep(0.0, 0.05, length),
            length,
            out,
            lift,
        };
        let all = [
            grown(lip, self.moustache, 0.35 + 0.55 * smoothstep(0.2, 1.6, x) - 0.75 * smoothstep(2.3, 3.2, x), 0.42),
            grown(patch, self.patch, 0.05 * x, 0.5),
            grown(0.8 * chin, self.chin, 0.08 * x, 0.45),
            grown(0.85 * jaw, self.jaw, -0.12, 0.38),
            grown(0.55 * cheeks, self.cheeks, -0.18, 0.34),
        ];
        let sum: f32 = all.iter().map(|g| g.cover).sum();
        if sum <= 1.0e-4 {
            return Growth::default();
        }
        // Between two parts lengths and directions run into each other.
        let mean = |f: fn(&Growth) -> f32| all.iter().map(|g| g.cover * f(g)).sum::<f32>() / sum;
        Growth { cover: sum.min(1.0), length: mean(|g| g.length), out: mean(|g| g.out), lift: mean(|g| g.lift) }
    }

    /// How much of the skin's light the beard's roots and shadow take, 0 .. 1.
    #[must_use]
    pub fn cover(&self, rest_cm: Vec3) -> f32 {
        if self.is_none() {
            return 0.0;
        }
        self.at(rest_cm).cover * (0.35 + 0.65 * self.density.clamp(0.0, 1.0))
    }

    /// Grows it on a face. `rest_cm` is the mean head, `positions` and
    /// `normals` the face as it stands, metres. Each hair comes with its colour.
    #[must_use]
    pub fn grow(
        &self,
        rest_cm: &[Vec3],
        faces: &[[u32; 3]],
        positions: &[Vec3],
        normals: &[Vec3],
        hair: Vec3,
        seed: u32,
    ) -> Vec<(HairStrand, Vec3)> {
        let mut out = Vec::new();
        if self.is_none() {
            return out;
        }
        let near = Near::new(rest_cm, positions, normals);
        let base = hair * if self.shade > 0.0 { 1.0 + 1.6 * self.shade } else { 1.0 + 0.7 * self.shade };
        let dense = DENSEST * (0.2 + 0.8 * self.density.clamp(0.0, 1.0));
        for (fi, f) in faces.iter().enumerate() {
            let f = f.map(|i| i as usize);
            let most = f.iter().map(|&i| self.at(rest_cm[i]).cover).fold(0.0, f32::max);
            if most < 0.01 {
                continue;
            }
            let id = (fi as u32).wrapping_mul(64);
            let [a, b, c] = f.map(|i| positions[i]);
            let count = (tri_area(a, b, c) * 1.0e4 * dense + rand01(seed ^ 0xBEA0, id)) as u32;
            for h in 0..count.min(63) {
                let r = |s: u32| rand01(seed ^ (0xBEA1_0000 + s), id + h);
                let (mut u, mut v) = (r(1), r(2));
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                let bary = [1.0 - u - v, u, v];
                let mix = |x: &[Vec3]| (0..3).map(|k| x[f[k]] * bary[k]).sum::<Vec3>();
                let q = mix(rest_cm);
                let g = self.at(q);
                // Hairs come in loose tufts, so a beard is never an even lawn.
                let tuft = (q * 2.6 + Vec3::splat(40.0)).floor();
                let tuft_id = (tuft.x as u32) ^ ((tuft.y as u32) << 9) ^ ((tuft.z as u32) << 18);
                let lean = rand01(seed ^ 0x70F7, tuft_id) - 0.5;
                if r(3) > g.cover * (0.86 + 0.5 * lean) {
                    continue;
                }
                let root = mix(positions);
                let n = mix(normals).normalize_or(Vec3::Z);
                let side = if q.x < 0.0 { -1.0 } else { 1.0 };
                let sway = 0.55 * (r(4) - 0.5) + 0.5 * lean;
                let fall = Vec3::new(side * g.out + sway, -1.0, 0.25 * (r(5) - 0.3));
                let along = |n: Vec3| (fall - n * fall.dot(n)).normalize_or(-Vec3::Y);
                // A few hairs stay short; the rest are nearly of one length.
                let share = if r(6) < 0.18 { 0.25 + 0.5 * r(7) } else { 0.72 + 0.4 * r(7) };
                let step = (LONGEST * g.length * share).max(0.0012) / STEPS as f32;
                let lift = g.lift * (0.6 + 0.8 * r(8));
                let mut d = (along(n) + n * lift * 1.5).normalize_or(n);
                let bend = Vec3::new(r(9) - 0.5, 0.4 * (r(10) - 0.5), r(11) - 0.5) * 0.35 * self.curl;
                let turn = 6.3 * r(12);
                let mut p = root;
                let mut points = Vec::with_capacity(STEPS + 1);
                points.push(p);
                for s in 1..=STEPS {
                    let t = s as f32 / STEPS as f32;
                    let (floor, nn) = near.surface(p, n).unwrap_or((root, n));
                    // It falls back towards the skin, but stays over it by
                    // what lies under it already.
                    let want = along(nn) + nn * lift * (1.0 - 0.95 * t) + bend * (turn + 5.0 * t).sin();
                    d = (d * 0.72 + want.normalize_or(d) * 0.28).normalize_or(d);
                    p += d * step;
                    let over = (p - floor).dot(nn);
                    let least = (0.0003 + 0.0016 * r(13)) * t.min(0.6) / 0.6;
                    if over < least {
                        p += nn * (least - over);
                    }
                    points.push(p);
                }
                let pale = r(14) < self.grey * (0.6 + 0.8 * r(15));
                let tone = 0.62 + 0.85 * r(16) * r(16);
                let colour = if pale {
                    Vec3::new(0.36, 0.30, 0.24) * (0.7 + 0.5 * r(17))
                } else {
                    // Beards run redder than the hair on the head.
                    base * tone * Vec3::new(1.0 + 0.22 * r(17), 1.0, 1.0 - 0.1 * r(17))
                };
                out.push((
                    HairStrand { points, root_width: 0.00014 + 0.00004 * r(18), tip_width: 0.00005 },
                    colour,
                ));
            }
        }
        out
    }
}

/// The nearest skin to a place near the face's front.
struct Near<'a> {
    cells: HashMap<IVec3, Vec<u32>>,
    positions: &'a [Vec3],
    normals: &'a [Vec3],
}

impl<'a> Near<'a> {
    const CELL: f32 = 0.006;

    fn new(rest_cm: &[Vec3], positions: &'a [Vec3], normals: &'a [Vec3]) -> Self {
        let mut cells: HashMap<IVec3, Vec<u32>> = HashMap::new();
        for (i, (q, p)) in rest_cm.iter().zip(positions).enumerate() {
            if q.z > 0.0 && (144.0..162.0).contains(&q.y) {
                cells.entry(Self::cell(*p)).or_default().push(i as u32);
            }
        }
        Self { cells, positions, normals }
    }

    fn cell(p: Vec3) -> IVec3 {
        (p / Self::CELL).floor().as_ivec3()
    }

    fn surface(&self, p: Vec3, from: Vec3) -> Option<(Vec3, Vec3)> {
        let c = Self::cell(p);
        let mut best = (f32::MAX, None);
        for k in 0..27 {
            let o = IVec3::new(k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1);
            for &i in self.cells.get(&(c + o)).into_iter().flatten() {
                let i = i as usize;
                // The inside of the mouth faces away from the hairs' root.
                if self.normals[i].dot(from) < -0.2 {
                    continue;
                }
                let d = self.positions[i].distance_squared(p);
                if d < best.0 {
                    best = (d, Some((self.positions[i], self.normals[i])));
                }
            }
        }
        best.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A patch of skin in front of the mouth and chin: the mean face's places
    /// on a gentle bowl.
    fn skin() -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<Vec3>, Vec<Vec3>) {
        let (w, h) = (41usize, 61usize);
        let mut rest = Vec::new();
        for j in 0..h {
            for i in 0..w {
                let (x, y) = (-7.0 + 14.0 * i as f32 / 40.0, 148.0 + 13.0 * j as f32 / 60.0);
                rest.push(Vec3::new(x, y, 13.6 - 0.15 * x * x));
            }
        }
        let mut faces = Vec::new();
        for j in 0..h - 1 {
            for i in 0..w - 1 {
                let a = (j * w + i) as u32;
                let up = a + w as u32;
                faces.extend([[a, a + 1, up], [a + 1, up + 1, up]]);
            }
        }
        let pos: Vec<Vec3> = rest.iter().map(|p| *p * 0.01).collect();
        let nrm = rest.iter().map(|p| Vec3::new(0.3 * p.x, 0.0, 1.0).normalize()).collect();
        (rest, faces, pos, nrm)
    }

    fn grown(b: Beard) -> Vec<(HairStrand, Vec3)> {
        let (rest, faces, pos, nrm) = skin();
        b.grow(&rest, &faces, &pos, &nrm, Vec3::new(0.05, 0.03, 0.02), 7)
    }

    #[test]
    fn a_shaven_face_grows_nothing() {
        assert!(Beard::default().is_none());
        assert!(grown(Beard::default()).is_empty());
        assert_eq!(Beard::default().cover(Vec3::new(1.5, 157.4, 13.0)), 0.0);
    }

    #[test]
    fn each_part_grows_in_its_own_place() {
        let one = |f: fn(&mut Beard)| {
            let mut b = Beard::default();
            f(&mut b);
            let hairs = grown(b);
            assert!(hairs.len() > 100, "{}", hairs.len());
            let n = hairs.len() as f32;
            hairs.iter().map(|h| h.0.points[0]).fold(Vec3::ZERO, |a, p| a + Vec3::new(p.x.abs(), p.y, p.z)) * 100.0 / n
        };
        let lip = one(|b| b.moustache = 0.3);
        let patch = one(|b| b.patch = 0.3);
        let chin = one(|b| b.chin = 0.3);
        let jaw = one(|b| b.jaw = 0.3);
        let cheeks = one(|b| b.cheeks = 0.3);
        assert!(lip.y > 156.0 && patch.y < 155.0 && chin.y < patch.y, "{lip} {patch} {chin}");
        assert!(jaw.x > chin.x + 1.0 && cheeks.y > jaw.y + 1.0, "{chin} {jaw} {cheeks}");
    }

    #[test]
    fn hairs_stay_out_of_the_skin_and_keep_their_length() {
        let b = Beard { moustache: 0.3, patch: 0.2, chin: 0.5, jaw: 0.4, cheeks: 0.2, density: 1.0, ..Beard::default() };
        let hairs = grown(b);
        assert!(hairs.len() > 3000, "{}", hairs.len());
        for (h, _) in &hairs {
            for p in &h.points {
                let q = *p * 100.0;
                let depth = q.z - (13.6 - 0.15 * q.x * q.x);
                assert!(p.is_finite() && depth > -0.12, "{depth} cm at {q}");
            }
            let l: f32 = h.points.windows(2).map(|w| w[0].distance(w[1])).sum();
            assert!(l < LONGEST * 0.75, "{l}");
        }
        // Denser means more hairs, and longer ones reach further down.
        assert!(grown(Beard { density: 0.3, ..b }).len() * 3 < hairs.len() * 2);
        let low = |v: &[(HairStrand, Vec3)]| v.iter().flat_map(|h| &h.0.points).map(|p| p.y).fold(f32::MAX, f32::min);
        assert!(low(&grown(Beard { chin: 1.0, ..b })) < low(&hairs) - 0.005);
    }
}
