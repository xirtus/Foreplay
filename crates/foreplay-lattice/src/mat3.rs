// SPDX-License-Identifier: MPL-2.0
//! The pieces of MLS-MPM that do not depend on the material: 3x3 matrices, their SVD and polar
//! rotation, the quadratic B-spline weights and grid contact. Snow and sand both step on these.
use crate::util::*;

pub type M3 = [f32; 9]; // row major
pub const I3: M3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

#[inline(always)]
pub fn mm(a: &M3, b: &M3) -> M3 {
    let mut r = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
        }
    }
    r
}
#[inline(always)]
pub fn mt(a: &M3) -> M3 {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}
#[inline(always)]
pub fn det(a: &M3) -> f32 {
    a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6])
        + a[2] * (a[3] * a[7] - a[4] * a[6])
}
/// Symmetric `A^T * A` (upper triangle `[00, 01, 02, 11, 12, 22]`).
#[inline(always)]
fn gram_sym(a: &M3) -> [f32; 6] {
    [
        a[0] * a[0] + a[3] * a[3] + a[6] * a[6],
        a[0] * a[1] + a[3] * a[4] + a[6] * a[7],
        a[0] * a[2] + a[3] * a[5] + a[6] * a[8],
        a[1] * a[1] + a[4] * a[4] + a[7] * a[7],
        a[1] * a[2] + a[4] * a[5] + a[7] * a[8],
        a[2] * a[2] + a[5] * a[5] + a[8] * a[8],
    ]
}

/// F = U diag(s) V^T by symmetric Jacobi sweeps on F^T F with early convergence exit.
/// U is rebuilt so that both are rotations when det F > 0.
pub fn svd(f: &M3) -> (M3, [f32; 3], M3) {
    let g = gram_sym(f);
    let mut s = [g[0], g[1], g[2], g[1], g[3], g[4], g[2], g[4], g[5]];
    let mut v = I3;
    for _ in 0..4 {
        let max_off = s[1].abs().max(s[2].abs()).max(s[5].abs());
        if max_off < 1e-9 {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = s[p * 3 + q];
            if apq.abs() < 1e-9 {
                continue;
            }
            let tau = (s[q * 3 + q] - s[p * 3 + p]) / (2.0 * apq);
            let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
            let c = 1.0 / (1.0 + t * t).sqrt();
            let sn = t * c;
            for k in 0..3 {
                let (a, b) = (s[k * 3 + p], s[k * 3 + q]);
                s[k * 3 + p] = c * a - sn * b;
                s[k * 3 + q] = sn * a + c * b;
            }
            for k in 0..3 {
                let (a, b) = (s[p * 3 + k], s[q * 3 + k]);
                s[p * 3 + k] = c * a - sn * b;
                s[q * 3 + k] = sn * a + c * b;
            }
            for k in 0..3 {
                let (a, b) = (v[k * 3 + p], v[k * 3 + q]);
                v[k * 3 + p] = c * a - sn * b;
                v[k * 3 + q] = sn * a + c * b;
            }
        }
    }
    let sg = [
        s[0].max(1e-12).sqrt(),
        s[4].max(1e-12).sqrt(),
        s[8].max(1e-12).sqrt(),
    ];
    let fv = mm(f, &v);
    let (i0, i1, i2) = (1.0 / sg[0], 1.0 / sg[1], 1.0 / sg[2]);
    let u = [
        fv[0] * i0, fv[1] * i1, fv[2] * i2,
        fv[3] * i0, fv[4] * i1, fv[5] * i2,
        fv[6] * i0, fv[7] * i1, fv[8] * i2,
    ];
    (u, sg, v)
}

/// Quadratic B-spline weights of the three nodes around a particle, from its offset in cells.
#[inline(always)]
pub fn weights(f: V3) -> [V3; 3] {
    let a = |t: f32| 0.5 * (1.5 - t) * (1.5 - t);
    let b = |t: f32| 0.75 - (t - 1.0) * (t - 1.0);
    let c = |t: f32| 0.5 * (t - 0.5) * (t - 0.5);
    [
        v3(a(f.x), a(f.y), a(f.z)),
        v3(b(f.x), b(f.y), b(f.z)),
        v3(c(f.x), c(f.y), c(f.z)),
    ]
}
/// Rotation of a matrix that is already near one (strain is a few percent):
/// two Newton steps exploiting `R^T R` symmetry.
#[inline(always)]
pub fn polar(f: &M3) -> M3 {
    let mut r = *f;
    for _ in 0..2 {
        let g = gram_sym(&r);
        let mut rr = [0.0f32; 9];
        for row in 0..3 {
            let (a, b, c) = (r[row * 3], r[row * 3 + 1], r[row * 3 + 2]);
            rr[row * 3] = a * g[0] + b * g[1] + c * g[2];
            rr[row * 3 + 1] = a * g[1] + b * g[3] + c * g[4];
            rr[row * 3 + 2] = a * g[2] + b * g[4] + c * g[5];
        }
        for i in 0..9 {
            r[i] = 1.5 * r[i] - 0.5 * rr[i];
        }
    }
    r
}
/// Contact: remove inward normal velocity, Coulomb friction on the rest, optional adhesion.
#[inline(always)]
pub fn slide(v: V3, vc: V3, n: V3, mu: f32, stick: f32) -> V3 {
    let r = v - vc;
    let vn = r.dot(n);
    if vn > stick {
        return v;
    }
    let t = r - n * vn;
    let l = t.len();
    let j = (-vn).max(0.0) * mu + stick;
    if l <= j + 1e-6 {
        vc
    } else {
        vc + t * (1.0 - j / l)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_svd_and_polar_reconstruct_and_orthogonalize() {
        let mats = [
            I3,
            [1.04, 0.02, -0.01, -0.02, 0.96, 0.03, 0.01, -0.03, 1.02],
            [0.85, 0.35, -0.10, -0.32, 0.92, 0.14, 0.08, -0.11, 1.05],
        ];
        for f in mats {
            let (u, s, v) = svd(&f);
            let us = [
                u[0] * s[0], u[1] * s[1], u[2] * s[2],
                u[3] * s[0], u[4] * s[1], u[5] * s[2],
                u[6] * s[0], u[7] * s[1], u[8] * s[2],
            ];
            let rec = mm(&us, &mt(&v));
            let err = f.iter().zip(&rec).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-4, "svd reconstruction err={err}");
        }
        let near_rot = [1.02, -0.03, 0.01, 0.03, 0.98, -0.02, -0.01, 0.02, 1.01];
        let r = polar(&near_rot);
        let rt_r = mm(&mt(&r), &r);
        let ortho_err = rt_r.iter().zip(&I3).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(ortho_err < 1e-3, "polar ortho err={ortho_err}");
    }
}
