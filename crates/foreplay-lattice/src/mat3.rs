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
/// F = U diag(s) V^T by Jacobi sweeps on F^T F. U is rebuilt so that both are rotations when det F > 0.
pub fn svd(f: &M3) -> (M3, [f32; 3], M3) {
    let mut s = mm(&mt(f), f);
    let mut v = I3;
    for _ in 0..4 {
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
    let mut u = [0.0; 9];
    for c in 0..3 {
        let i = 1.0 / sg[c];
        for r in 0..3 {
            u[r * 3 + c] = fv[r * 3 + c] * i;
        }
    }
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
/// Rotation of a matrix that is already near one (strain is a few percent): two Newton steps.
#[inline(always)]
pub fn polar(f: &M3) -> M3 {
    let mut r = *f;
    for _ in 0..2 {
        let rr = mm(&r, &mm(&mt(&r), &r));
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
