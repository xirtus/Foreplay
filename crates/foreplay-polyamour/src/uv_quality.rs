// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]
//! Numbers that say whether a UV map is usable: flips, overlap, stretch, fill.

use serde::{Deserialize, Serialize};

/// Area ratio limits that count as "good" in [`UvQuality::good_area_fraction`].
pub const GOOD_AREA_RATIO: [f64; 2] = [0.8, 1.25];

/// Two triangles count as overlapping when they share more than this part of
/// the smaller one. Neighbours that only touch differ by float round-off.
const OVERLAP_NOISE: f64 = 1e-4;

/// Quality of a set of UV triangles against their 3D triangles.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UvQuality {
    pub triangles: u32,
    /// Triangles whose UV winding is opposite to the 3D face, or empty.
    pub flipped: u32,
    /// UV area covered twice / UV area.
    pub overlap: f64,
    /// Part of the surface with area stretch in [`GOOD_AREA_RATIO`].
    pub good_area_fraction: f64,
    /// Area stretch: UV area over surface area, 1 = the mean density.
    pub area_min: f64,
    pub area_max: f64,
    /// Angle stretch: long over short axis, 1 = none.
    pub angle_mean: f64,
    pub angle_max: f64,
    pub world_area: f64,
    pub uv_area: f64,
}

fn signed(t: &[[f64; 2]; 3]) -> f64 {
    0.5 * ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]))
}

/// Measures `uv` against `world`. Triangles without 3D area are ignored.
pub fn measure(world: &[[[f64; 3]; 3]], uv: &[[[f64; 2]; 3]]) -> UvQuality {
    let mut q = UvQuality {
        area_min: 1.0,
        area_max: 1.0,
        angle_mean: 1.0,
        angle_max: 1.0,
        good_area_fraction: 1.0,
        ..UvQuality::default()
    };
    let mut rows = Vec::with_capacity(world.len());
    for (p, u) in world.iter().zip(uv) {
        let e = |i: usize| [p[i][0] - p[0][0], p[i][1] - p[0][1], p[i][2] - p[0][2]];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (a, b) = (e(1), e(2));
        let (aa, ab, bb) = (dot(a, a), dot(a, b), dot(b, b));
        let area = 0.5 * (aa * bb - ab * ab).max(0.0).sqrt();
        if !(area > 1e-6 * aa.max(bb)) {
            continue;
        }
        let s = signed(u);
        q.triangles += 1;
        q.flipped += u32::from(!(s > 0.0));
        q.world_area += area;
        q.uv_area += s.abs();
        // Dirichlet energy of the map gives sigma1^2 + sigma2^2.
        let d = |i: usize| [u[i][0] - u[0][0], u[i][1] - u[0][1]];
        let (x, y) = (d(1), d(2));
        let g = 4.0 * area * area;
        let mut sum = 0.0;
        for k in 0..2 {
            sum += (x[k] * x[k] * bb - 2.0 * x[k] * y[k] * ab + y[k] * y[k] * aa) / g;
        }
        rows.push((area, s.abs() / area, sum));
    }
    if q.uv_area <= 0.0 || q.world_area <= 0.0 {
        q.good_area_fraction = if q.triangles == 0 { 1.0 } else { 0.0 };
        return q;
    }
    let mean = q.uv_area / q.world_area;
    let (mut good, mut angle) = (0.0, 0.0);
    q.area_min = f64::INFINITY;
    q.area_max = 0.0;
    for (area, r, sum) in rows {
        let rel = r / mean;
        q.area_min = q.area_min.min(rel);
        q.area_max = q.area_max.max(rel);
        if rel >= GOOD_AREA_RATIO[0] && rel <= GOOD_AREA_RATIO[1] {
            good += area;
        }
        // sigma1 / sigma2 from sum = s1^2 + s2^2 and r = s1 s2.
        let h = 0.5 * sum / r.max(1e-300);
        let ratio = (h + (h * h - 1.0).max(0.0).sqrt()).min(1e6);
        angle += area * ratio;
        q.angle_max = q.angle_max.max(ratio);
    }
    q.good_area_fraction = good / q.world_area;
    q.angle_mean = angle / q.world_area;
    q.overlap = overlap_area(uv) / q.uv_area;
    q
}

/// `(surface area, UV area)`.
pub fn measure_areas(world: &[[[f64; 3]; 3]], uv: &[[[f64; 2]; 3]]) -> (f64, f64) {
    let area = |p: &[[f64; 3]; 3]| {
        let e = |i: usize, k: usize| p[i][k] - p[0][k];
        (0..3)
            .map(|k| {
                let (a, b) = ((k + 1) % 3, (k + 2) % 3);
                (e(1, a) * e(2, b) - e(1, b) * e(2, a)).powi(2)
            })
            .sum::<f64>()
            .sqrt()
            * 0.5
    };
    (
        world.iter().map(area).sum(),
        uv.iter().map(|t| signed(t).abs()).sum(),
    )
}

/// Area covered by more than one triangle, summed over pairs.
pub fn overlap_area(uv: &[[[f64; 2]; 3]]) -> f64 {
    let n = uv.len();
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    let mut boxes = Vec::with_capacity(n);
    let mut area = 0.0;
    for t in uv {
        let mut b = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for p in t {
            for k in 0..2 {
                b[k] = b[k].min(p[k]);
                b[k + 2] = b[k + 2].max(p[k]);
            }
        }
        for k in 0..2 {
            lo[k] = lo[k].min(b[k]);
            hi[k] = hi[k].max(b[k + 2]);
        }
        area += signed(t).abs();
        boxes.push(b);
    }
    let size = [hi[0] - lo[0], hi[1] - lo[1]];
    if n < 2 || !(size[0] > 0.0 && size[1] > 0.0) || !(size[0] * size[1]).is_finite() {
        return 0.0;
    }
    let cell = (2.0 * area / n as f64)
        .sqrt()
        .max((size[0] * size[1] / (4.0 * n as f64 + 16.0)).sqrt())
        .max(size[0].max(size[1]) / 4096.0);
    let at = |v: f64, k: usize| ((v - lo[k]) / cell).max(0.0) as u32;
    let mut bins: Vec<(u32, u32, u32)> = Vec::with_capacity(4 * n);
    for (i, b) in boxes.iter().enumerate() {
        for y in at(b[1], 1)..=at(b[3], 1) {
            for x in at(b[0], 0)..=at(b[2], 0) {
                bins.push((y, x, i as u32));
            }
        }
    }
    bins.sort_unstable();
    let mut total = 0.0;
    for run in bins.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        for (k, &(y, x, i)) in run.iter().enumerate() {
            let a = &boxes[i as usize];
            for &(_, _, j) in &run[k + 1..] {
                let b = &boxes[j as usize];
                let l = [a[0].max(b[0]), a[1].max(b[1])];
                if l[0] >= a[2].min(b[2]) || l[1] >= a[3].min(b[3]) {
                    continue;
                }
                // Count each pair once, in the cell of the common corner.
                if at(l[0], 0) != x || at(l[1], 1) != y {
                    continue;
                }
                let (s, t) = (&uv[i as usize], &uv[j as usize]);
                let small = signed(s).abs().min(signed(t).abs());
                let c = clip(s, t);
                if c > OVERLAP_NOISE * small {
                    total += c;
                }
            }
        }
    }
    total
}

/// Area of the intersection of two triangles.
fn clip(a: &[[f64; 2]; 3], b: &[[f64; 2]; 3]) -> f64 {
    let mut poly = [[0.0; 2]; 9];
    let mut n = 3;
    poly[..3].copy_from_slice(a);
    let s = signed(b).signum();
    for k in 0..3 {
        let (p, q) = (b[k], b[(k + 1) % 3]);
        let side =
            |x: [f64; 2]| s * ((q[0] - p[0]) * (x[1] - p[1]) - (q[1] - p[1]) * (x[0] - p[0]));
        let mut out = [[0.0; 2]; 9];
        let mut m = 0;
        for i in 0..n {
            let (u, v) = (poly[i], poly[(i + 1) % n]);
            let (du, dv) = (side(u), side(v));
            if du >= 0.0 && m < 9 {
                out[m] = u;
                m += 1;
            }
            if ((du > 0.0 && dv < 0.0) || (du < 0.0 && dv > 0.0)) && m < 9 {
                let t = du / (du - dv);
                out[m] = [u[0] + t * (v[0] - u[0]), u[1] + t * (v[1] - u[1])];
                m += 1;
            }
        }
        if m < 3 {
            return 0.0;
        }
        poly = out;
        n = m;
    }
    (1..n - 1)
        .map(|i| signed(&[poly[0], poly[i], poly[i + 1]]))
        .sum::<f64>()
        .abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uv_quality_overlap_is_the_shared_area() {
        let t = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let moved = t.map(|p| [p[0] + 0.5, p[1]]);
        assert!((overlap_area(&[t, moved]) - 0.125).abs() < 1e-12);
        assert!((overlap_area(&[t, t]) - 0.5).abs() < 1e-12);
        // Two halves of a square only touch.
        assert_eq!(
            overlap_area(&[t, [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]]),
            0.0
        );
    }

    #[test]
    fn uv_quality_reads_stretch_and_flips() {
        let w = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let u = [[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]];
        let q = measure(&[w], &[u]);
        assert!((q.angle_max - 2.0).abs() < 1e-9 && q.flipped == 0);
        let q = measure(&[w], &[[u[0], u[2], u[1]]]);
        assert_eq!(q.flipped, 1);
    }
}
