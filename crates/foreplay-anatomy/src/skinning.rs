// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Skin that keeps its thickness round a bent joint.
//!
//! Averaging bone matrices pulls the skin between two bones toward the joint:
//! a hip raised for a kick or a folded elbow creases like paper. Here each
//! point turns about the joint instead (dual quaternion blending, Kavan et
//! al. 2007). Between trunk and upper arm the plain average stays, because
//! [`GennyBody::raise_arms`](crate::rigged::GennyBody::raise_arms) already
//! mends that joint for it.

use crate::pose::{Affine, affine_point};

const NORM_EPS: f32 = 1e-12;
const STACK_BONES: usize = 128;

/// A bone's turn and shift: a unit quaternion (x, y, z, w) and its dual part.
#[derive(Clone, Copy, Debug)]
struct Dual {
    real: [f32; 4],
    dual: [f32; 4],
}

impl Dual {
    const IDENTITY: Self = Self {
        real: [0.0, 0.0, 0.0, 1.0],
        dual: [0.0; 4],
    };

    /// `m` must be a turn and a shift only.
    #[inline]
    fn new(m: &Affine) -> Self {
        let r = turn(m);
        let [x, y, z, w] = r;
        let tx = if m[0][3].is_finite() { 0.5 * m[0][3] } else { 0.0 };
        let ty = if m[1][3].is_finite() { 0.5 * m[1][3] } else { 0.0 };
        let tz = if m[2][3].is_finite() { 0.5 * m[2][3] } else { 0.0 };
        let dual = [
            tx * w + ty * z - tz * y,
            -tx * z + ty * w + tz * x,
            tx * y - ty * x + tz * w,
            -(tx * x + ty * y + tz * z),
        ];
        if dual.iter().all(|v| v.is_finite()) {
            Self { real: r, dual }
        } else {
            Self::IDENTITY
        }
    }
}

/// Reusable scratch buffers for allocation-free skinning across frames.
#[derive(Clone, Debug, Default)]
pub struct SkinningScratch {
    duals: Vec<Dual>,
}

impl SkinningScratch {
    /// Creates an empty scratch buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a scratch buffer pre-sized for `bones` joint matrices.
    #[must_use]
    pub fn with_bone_capacity(bones: usize) -> Self {
        Self {
            duals: Vec::with_capacity(bones),
        }
    }
}

/// The unit quaternion of a rotation matrix, falling back to identity on
/// degenerate, zero-norm, or non-finite inputs.
#[inline]
fn turn(m: &Affine) -> [f32; 4] {
    let (a, b, c) = (m[0][0], m[1][1], m[2][2]);
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let q = if a + b + c > 0.0 {
        [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1], 1.0 + a + b + c]
    } else if a >= b && a >= c {
        [1.0 + a - b - c, m[0][1] + m[1][0], m[0][2] + m[2][0], m[2][1] - m[1][2]]
    } else if b >= c {
        [m[0][1] + m[1][0], 1.0 + b - a - c, m[1][2] + m[2][1], m[0][2] - m[2][0]]
    } else {
        [m[0][2] + m[2][0], m[1][2] + m[2][1], 1.0 + c - a - b, m[1][0] - m[0][1]]
    };
    let len_sq = dot(q, q);
    if !len_sq.is_finite() {
        let max_c = q[0].abs().max(q[1].abs()).max(q[2].abs()).max(q[3].abs());
        if !max_c.is_finite() || max_c <= NORM_EPS {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let qs = q.map(|v| v / max_c);
        let len = dot(qs, qs).sqrt().max(NORM_EPS);
        let n = len.recip();
        let out = qs.map(|v| v * n);
        return if out.iter().all(|v| v.is_finite()) { out } else { [0.0, 0.0, 0.0, 1.0] };
    }
    let len = len_sq.sqrt();
    if len <= NORM_EPS {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let n = len.max(NORM_EPS).recip();
    let out = q.map(|v| v * n);
    if out.iter().all(|v| v.is_finite()) { out } else { [0.0, 0.0, 0.0, 1.0] }
}

#[inline]
fn dot(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn apply_unit_dual(r: [f32; 4], d: [f32; 4], p: [f32; 3]) -> [f32; 3] {
    let v = [r[0], r[1], r[2]];
    let e = [d[0], d[1], d[2]];
    let inner = cross(v, p);
    let swing = cross(v, [inner[0] + r[3] * p[0], inner[1] + r[3] * p[1], inner[2] + r[3] * p[2]]);
    let side = cross(v, e);
    let out = [
        p[0] + 2.0 * (swing[0] + r[3] * e[0] - d[3] * v[0] + side[0]),
        p[1] + 2.0 * (swing[1] + r[3] * e[1] - d[3] * v[1] + side[1]),
        p[2] + 2.0 * (swing[2] + r[3] * e[2] - d[3] * v[2] + side[2]),
    ];
    if (out[0] + out[1] + out[2]).is_finite() { out } else { p }
}

/// Blends a rest skin into `out`, reusing `scratch` and `out` with zero heap
/// allocations once both buffers have capacity for `mats.len()` and `rest.len()`.
pub fn blend_into(
    rest: &[[f32; 3]],
    bones: &[[u32; 4]],
    weights: &[[f32; 4]],
    mats: &[Affine],
    arms: [Arm; 2],
    scratch: &mut SkinningScratch,
    out: &mut Vec<[f32; 3]>,
) {
    scratch.duals.clear();
    scratch.duals.extend(mats.iter().map(Dual::new));
    blend_with_duals(rest, bones, weights, mats, &scratch.duals, arms, out);
}

/// Blends a rest skin between bones, up to four per point. `arms` are the
/// upper arm bones.
pub fn blend(rest: &[[f32; 3]], bones: &[[u32; 4]], weights: &[[f32; 4]], mats: &[Affine], arms: [Arm; 2]) -> Vec<[f32; 3]> {
    let n = rest.len().min(bones.len()).min(weights.len());
    let mut out = Vec::with_capacity(n);
    if mats.len() <= STACK_BONES {
        let mut stack_duals = [Dual::IDENTITY; STACK_BONES];
        for (dst, m) in stack_duals.iter_mut().zip(mats.iter()) {
            *dst = Dual::new(m);
        }
        blend_with_duals(rest, bones, weights, mats, &stack_duals[..mats.len()], arms, &mut out);
    } else {
        let mut scratch = SkinningScratch::with_bone_capacity(mats.len());
        blend_into(rest, bones, weights, mats, arms, &mut scratch, &mut out);
    }
    out
}

fn blend_with_duals(
    rest: &[[f32; 3]],
    bones: &[[u32; 4]],
    weights: &[[f32; 4]],
    mats: &[Affine],
    duals: &[Dual],
    arms: [Arm; 2],
    out: &mut Vec<[f32; 3]>,
) {
    let n = rest.len().min(bones.len()).min(weights.len());
    if out.len() != n {
        out.resize(n, [0.0; 3]);
    }
    let h0 = arms[0].humerus;
    let h1 = arms[1].humerus;
    let f0 = arms[0].forearm;
    let f1 = arms[1].forearm;

    for ((dst, &p), (b, w)) in out.iter_mut().zip(&rest[..n]).zip(bones[..n].iter().zip(&weights[..n])) {
        if !(p[0] + p[1] + p[2]).is_finite() {
            *dst = [0.0; 3];
            continue;
        }
        let flat = shoulder_fast(b, w, h0, h1, f0, f1);
        let round = if flat < 1.0 { about(duals, b, w, p) } else { [0.0; 3] };
        if flat <= 0.0 {
            *dst = round;
            continue;
        }
        let mut plain = [0.0f32; 3];
        let mut w_sum = 0.0f32;
        let mut skipped_invalid = false;
        for (&bk, &wk) in b.iter().zip(w.iter()) {
            if wk > 0.0 {
                if let Some(m) = mats.get(bk as usize) {
                    let q = affine_point(m, p);
                    if (q[0] + q[1] + q[2]).is_finite() {
                        plain[0] += q[0] * wk;
                        plain[1] += q[1] * wk;
                        plain[2] += q[2] * wk;
                        w_sum += wk;
                    } else {
                        skipped_invalid = true;
                    }
                } else {
                    skipped_invalid = true;
                }
            }
        }
        let plain = if !w_sum.is_finite() || w_sum <= NORM_EPS {
            p
        } else if skipped_invalid {
            let inv = w_sum.recip();
            [plain[0] * inv, plain[1] * inv, plain[2] * inv]
        } else {
            plain
        };
        let blended = [
            round[0] + (plain[0] - round[0]) * flat,
            round[1] + (plain[1] - round[1]) * flat,
            round[2] + (plain[2] - round[2]) * flat,
        ];
        *dst = if (blended[0] + blended[1] + blended[2]).is_finite() { blended } else { p };
    }
}

/// The bones of one arm that meet at its elbow.
#[derive(Clone, Copy, Debug, Default)]
pub struct Arm {
    pub humerus: u32,
    pub forearm: u32,
}

/// How far a point lies on a shoulder joint: 1 where trunk and upper arm both
/// pull on it, 0 out on either of them.
#[inline]
fn shoulder_fast(b: &[u32; 4], w: &[f32; 4], h0: u32, h1: u32, f0: u32, f1: u32) -> f32 {
    let (mut arm, mut trunk) = (0.0f32, 0.0f32);
    for (&bk, &wk) in b.iter().zip(w.iter()) {
        if wk > 0.0 {
            if bk == h0 || bk == h1 {
                arm += wk;
            } else if bk != f0 && bk != f1 {
                trunk += wk;
            }
        }
    }
    (arm.min(trunk) * 10.0).clamp(0.0, 1.0)
}

/// `p` carried by the blended turn and shift.
#[inline]
fn about(duals: &[Dual], b: &[u32; 4], w: &[f32; 4], p: [f32; 3]) -> [f32; 3] {
    // Hot path: slot 0 is in bounds and positively weighted (standard skinned vertex).
    let w0 = w[0];
    if w0 > 0.0
        && let Some(q0) = duals.get(b[0] as usize)
    {
        let first = q0.real;
        let mut r = [first[0] * w0, first[1] * w0, first[2] * w0, first[3] * w0];
        let mut d = [q0.dual[0] * w0, q0.dual[1] * w0, q0.dual[2] * w0, q0.dual[3] * w0];
        for (&bk, &wk) in b[1..].iter().zip(w[1..].iter()) {
            if wk > 0.0
                && let Some(q) = duals.get(bk as usize)
            {
                let s = if dot(q.real, first) < 0.0 { -wk } else { wk };
                r[0] += q.real[0] * s;
                r[1] += q.real[1] * s;
                r[2] += q.real[2] * s;
                r[3] += q.real[3] * s;
                d[0] += q.dual[0] * s;
                d[1] += q.dual[1] * s;
                d[2] += q.dual[2] * s;
                d[3] += q.dual[3] * s;
            }
        }
        let len = dot(r, r).sqrt();
        if !len.is_finite() || len <= NORM_EPS {
            return p;
        }
        let n = len.recip();
        return apply_unit_dual(
            [r[0] * n, r[1] * n, r[2] * n, r[3] * n],
            [d[0] * n, d[1] * n, d[2] * n, d[3] * n],
            p,
        );
    }

    // Cold path: slot 0 is unweighted, non-finite, or out of bounds.
    let mut first: Option<[f32; 4]> = None;
    let (mut r, mut d) = ([0.0f32; 4], [0.0f32; 4]);
    for (&bk, &wk) in b.iter().zip(w.iter()) {
        if wk > 0.0
            && let Some(q) = duals.get(bk as usize)
        {
            let s = match first {
                Some(ref_q) => {
                    if dot(q.real, ref_q) < 0.0 { -wk } else { wk }
                }
                None => {
                    first = Some(q.real);
                    wk
                }
            };
            r[0] += q.real[0] * s;
            r[1] += q.real[1] * s;
            r[2] += q.real[2] * s;
            r[3] += q.real[3] * s;
            d[0] += q.dual[0] * s;
            d[1] += q.dual[1] * s;
            d[2] += q.dual[2] * s;
            d[3] += q.dual[3] * s;
        }
    }
    if first.is_none() {
        return p;
    }
    let len = dot(r, r).sqrt();
    if !len.is_finite() || len <= NORM_EPS {
        return p;
    }
    let n = len.recip();
    apply_unit_dual(
        [r[0] * n, r[1] * n, r[2] * n, r[3] * n],
        [d[0] * n, d[1] * n, d[2] * n, d[3] * n],
        p,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A turn by `deg` about the z axis through `at`.
    fn bend(deg: f32, at: [f32; 3]) -> Affine {
        let (s, c) = deg.to_radians().sin_cos();
        [[c, -s, 0.0, at[0] - c * at[0] + s * at[1]], [s, c, 0.0, at[1] - s * at[0] - c * at[1]], [0.0, 0.0, 1.0, 0.0]]
    }

    #[test]
    fn a_single_bone_carries_its_skin_exactly() {
        for deg in [-179.0, -120.0, -5.0, 0.0, 60.0, 175.0] {
            let m = bend(deg, [0.3, 1.1, -0.2]);
            let p = [0.7, 0.9, 0.1];
            let got = blend(&[p], &[[0; 4]], &[[1.0, 0.0, 0.0, 0.0]], &[m], [Arm { humerus: 9, forearm: 9 }; 2])[0];
            let want = affine_point(&m, p);
            assert!((0..3).all(|a| (got[a] - want[a]).abs() < 1e-5), "{deg}: {got:?} {want:?}");
        }
    }

    #[test]
    fn a_folded_joint_keeps_its_thickness() {
        let still = bend(0.0, [0.0; 3]);
        let at = [0.2, 1.0, 0.0];
        let p = [0.2, 1.06, 0.0];
        let arms = [Arm { humerus: 9, forearm: 9 }; 2];
        for deg in [30.0, 90.0, 140.0] {
            let q = blend(&[p], &[[0, 1, 0, 0]], &[[0.5, 0.5, 0.0, 0.0]], &[still, bend(deg, at)], arms)[0];
            let r = ((q[0] - at[0]).powi(2) + (q[1] - at[1]).powi(2) + q[2].powi(2)).sqrt();
            assert!((r - 0.06).abs() < 1e-4, "{deg}: {r}");
        }
    }

    #[test]
    fn oob_bone_indices_and_empty_mats_never_panic_and_stay_finite() {
        let p = [0.4, 1.2, -0.1];
        let m = bend(45.0, [0.0, 1.0, 0.0]);
        let arms = [Arm { humerus: 1, forearm: 2 }, Arm { humerus: 99, forearm: 100 }];

        // Empty matrices: returns rest position cleanly without panicking.
        let out_empty = blend(&[p], &[[0, 1, 2, 3]], &[[0.5, 0.5, 0.0, 0.0]], &[], arms);
        assert_eq!(out_empty, vec![p]);

        // OOB slot 0 even with w[0] == 0.0, plus valid slot 1.
        let out_oob0 = blend(&[p], &[[999, 0, 888, 777]], &[[0.0, 1.0, 0.0, 0.0]], &[m], arms);
        let want = affine_point(&m, p);
        assert!((0..3).all(|a| (out_oob0[0][a] - want[a]).abs() < 1e-5));

        // OOB on shoulder LBS blend path (humerus = 1 is OOB, trunk = 0 is valid).
        let out_shoulder = blend(&[p], &[[0, 1, 42, 0]], &[[0.5, 0.5, 0.0, 0.0]], &[m], arms);
        assert!(out_shoulder[0].iter().all(|c| c.is_finite()));
        assert!((0..3).all(|a| (out_shoulder[0][a] - want[a]).abs() < 1e-5));

        // All OOB indices: falls back to rest position.
        let out_all_oob = blend(&[p], &[[50, 51, 52, 53]], &[[0.25, 0.25, 0.25, 0.25]], &[m], arms);
        assert_eq!(out_all_oob, vec![p]);

        // Mismatched slice lengths truncate cleanly to min length.
        let out_trunc = blend(&[p, [1.0, 2.0, 3.0]], &[[0; 4]], &[[1.0, 0.0, 0.0, 0.0]], &[m], arms);
        assert_eq!(out_trunc.len(), 1);
    }

    #[test]
    fn degenerate_zero_and_nonfinite_inputs_produce_no_nans() {
        let p = [0.3, 0.8, 0.2];
        let arms = [Arm { humerus: 9, forearm: 9 }; 2];
        let zero_mat: Affine = [[0.0; 4]; 3];
        let nan_mat: Affine = [[f32::NAN; 4]; 3];
        let inf_mat: Affine = [[f32::INFINITY; 4]; 3];
        let huge_mat: Affine = [[1e25, 0.0, 0.0, 0.0], [0.0, 1e25, 0.0, 0.0], [0.0, 0.0, 1e25, 0.0]];

        for mat in [zero_mat, nan_mat, inf_mat, huge_mat] {
            let q = turn(&mat);
            assert!(q.iter().all(|c| c.is_finite()), "non-finite quaternion for {mat:?}: {q:?}");
            let norm = dot(q, q).sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "unnormalized quaternion: {q:?}");
            let got = blend(&[p], &[[0; 4]], &[[1.0, 0.0, 0.0, 0.0]], &[mat], arms)[0];
            assert!(got.iter().all(|c| c.is_finite()), "non-finite blended point: {got:?}");
        }

        // Zero weights and negative/NaN weights must not divide by 0 or propagate NaN.
        let m = bend(60.0, [0.0; 3]);
        for w in [[0.0; 4], [-1.0, 0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0, 0.0]] {
            let got = blend(&[p], &[[0; 4]], &[w], &[m], arms)[0];
            assert_eq!(got, p);
        }

        // Non-finite rest point stays finite.
        let got_nan_p = blend(&[[f32::NAN, 1.0, 2.0]], &[[0; 4]], &[[1.0, 0.0, 0.0, 0.0]], &[m], arms)[0];
        assert!(got_nan_p.iter().all(|c| c.is_finite()));
    }

    #[test]
    fn blend_into_matches_blend_and_reuses_buffers_without_reallocation() {
        let bone_count = 68usize;
        let vert_count = 2_048usize;
        let mats: Vec<Affine> = (0..bone_count)
            .map(|i| bend((i as f32 * 7.5) % 160.0 - 80.0, [0.01 * i as f32, 0.02 * i as f32, 0.0]))
            .collect();
        let rest: Vec<[f32; 3]> = (0..vert_count)
            .map(|i| [(i % 37) as f32 * 0.02, (i / 37) as f32 * 0.03, ((i * 3) % 19) as f32 * 0.01])
            .collect();
        let bones: Vec<[u32; 4]> = (0..vert_count)
            .map(|i| [(i % bone_count) as u32, ((i + 1) % bone_count) as u32, ((i + 2) % bone_count) as u32, 0])
            .collect();
        let weights: Vec<[f32; 4]> = (0..vert_count)
            .map(|i| if i % 3 == 0 { [1.0, 0.0, 0.0, 0.0] } else { [0.5, 0.35, 0.15, 0.0] })
            .collect();
        let arms = [Arm { humerus: 10, forearm: 11 }, Arm { humerus: 20, forearm: 21 }];

        let expected = blend(&rest, &bones, &weights, &mats, arms);

        let mut scratch = SkinningScratch::with_bone_capacity(bone_count);
        let mut out = Vec::with_capacity(vert_count);
        blend_into(&rest, &bones, &weights, &mats, arms, &mut scratch, &mut out);
        assert_eq!(out, expected);

        let scratch_ptr = scratch.duals.as_ptr();
        let scratch_cap = scratch.duals.capacity();
        let out_ptr = out.as_ptr();
        let out_cap = out.capacity();

        // Repeated frames must reuse exact backing buffers with zero reallocations.
        for frame in 0..8 {
            let shifted_mats: Vec<Affine> = (0..bone_count)
                .map(|i| bend(((i + frame) as f32 * 7.5) % 160.0 - 80.0, [0.01 * i as f32, 0.02 * i as f32, 0.0]))
                .collect();
            blend_into(&rest, &bones, &weights, &shifted_mats, arms, &mut scratch, &mut out);
            assert_eq!(scratch.duals.as_ptr(), scratch_ptr);
            assert_eq!(scratch.duals.capacity(), scratch_cap);
            assert_eq!(out.as_ptr(), out_ptr);
            assert_eq!(out.capacity(), out_cap);
            assert_eq!(out.len(), vert_count);
        }
    }

    #[test]
    #[ignore = "w14a release microbenchmark"]
    fn bench_w14a_skinning_blend_vs_blend_into() {
        use std::hint::black_box;
        use std::time::Instant;

        // Exact original BEFORE implementation (per-call duals + output Vec allocation).
        fn shoulder_before(b: &[u32; 4], w: &[f32; 4], arms: &[Arm; 2]) -> f32 {
            let (mut arm, mut trunk) = (0.0f32, 0.0f32);
            for (&bk, &wk) in b.iter().zip(w.iter()) {
                if arms.iter().any(|a| a.humerus == bk) {
                    arm += wk;
                } else if !arms.iter().any(|a| a.forearm == bk) {
                    trunk += wk;
                }
            }
            (arm.min(trunk) * 10.0).min(1.0)
        }

        fn about_before(duals: &[Dual], b: &[u32; 4], w: &[f32; 4], p: [f32; 3]) -> [f32; 3] {
            let first = duals[b[0] as usize].real;
            let (mut r, mut d) = ([0.0f32; 4], [0.0f32; 4]);
            for (&bk, &wk) in b.iter().zip(w.iter()) {
                if wk > 0.0 {
                    let q = &duals[bk as usize];
                    let s = if dot(q.real, first) < 0.0 { -wk } else { wk };
                    for a in 0..4 {
                        r[a] += q.real[a] * s;
                        d[a] += q.dual[a] * s;
                    }
                }
            }
            let n = dot(r, r).sqrt().max(1e-9).recip();
            let (r, d) = (r.map(|v| v * n), d.map(|v| v * n));
            let (v, e) = ([r[0], r[1], r[2]], [d[0], d[1], d[2]]);
            let inner = cross(v, p);
            let swing = cross(v, [inner[0] + r[3] * p[0], inner[1] + r[3] * p[1], inner[2] + r[3] * p[2]]);
            let side = cross(v, e);
            [0, 1, 2].map(|a| p[a] + 2.0 * (swing[a] + r[3] * e[a] - d[3] * v[a] + side[a]))
        }

        fn blend_before_alloc(
            rest: &[[f32; 3]],
            bones: &[[u32; 4]],
            weights: &[[f32; 4]],
            mats: &[Affine],
            arms: [Arm; 2],
        ) -> Vec<[f32; 3]> {
            let duals: Vec<Dual> = mats.iter().map(Dual::new).collect();
            rest.iter()
                .zip(bones.iter().zip(weights))
                .map(|(p, (b, w))| {
                    let flat = shoulder_before(b, w, &arms);
                    let round = if flat < 1.0 { about_before(&duals, b, w, *p) } else { [0.0; 3] };
                    if flat <= 0.0 {
                        return round;
                    }
                    let mut plain = [0.0f32; 3];
                    for (&bk, &wk) in b.iter().zip(w.iter()) {
                        if wk > 0.0 {
                            let q = affine_point(&mats[bk as usize], *p);
                            plain[0] += q[0] * wk;
                            plain[1] += q[1] * wk;
                            plain[2] += q[2] * wk;
                        }
                    }
                    [0, 1, 2].map(|a| round[a] + (plain[a] - round[a]) * flat)
                })
                .collect()
        }

        let bone_count = 68usize;
        let vert_count = 16_384usize;
        let iters = 300usize;
        let mats: Vec<Affine> = (0..bone_count)
            .map(|i| bend((i as f32 * 5.0) % 150.0 - 75.0, [0.01 * i as f32, 0.02 * i as f32, 0.0]))
            .collect();
        let rest: Vec<[f32; 3]> = (0..vert_count)
            .map(|i| [(i % 64) as f32 * 0.01, (i / 64) as f32 * 0.01, ((i * 7) % 31) as f32 * 0.01])
            .collect();
        let bones: Vec<[u32; 4]> = (0..vert_count)
            .map(|i| [(i % bone_count) as u32, ((i + 1) % bone_count) as u32, ((i + 2) % bone_count) as u32, 0])
            .collect();
        let weights: Vec<[f32; 4]> = (0..vert_count)
            .map(|i| match i % 4 {
                0 => [1.0, 0.0, 0.0, 0.0],
                1 => [0.6, 0.4, 0.0, 0.0],
                _ => [0.5, 0.3, 0.2, 0.0],
            })
            .collect();
        let arms = [Arm { humerus: 10, forearm: 11 }, Arm { humerus: 20, forearm: 21 }];

        // Warmup
        let mut scratch = SkinningScratch::with_bone_capacity(bone_count);
        let mut out = Vec::with_capacity(vert_count);
        blend_into(&rest, &bones, &weights, &mats, arms, &mut scratch, &mut out);
        let ref_out = blend_before_alloc(&rest, &bones, &weights, &mats, arms);
        assert_eq!(out, ref_out);

        let t0 = Instant::now();
        let mut acc_before = 0.0f32;
        for _ in 0..iters {
            let v = blend_before_alloc(
                black_box(&rest),
                black_box(&bones),
                black_box(&weights),
                black_box(&mats),
                black_box(arms),
            );
            acc_before += black_box(v[0][0]);
        }
        let before_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        let mut acc_after = 0.0f32;
        for _ in 0..iters {
            blend_into(
                black_box(&rest),
                black_box(&bones),
                black_box(&weights),
                black_box(&mats),
                black_box(arms),
                &mut scratch,
                &mut out,
            );
            acc_after += black_box(out[0][0]);
        }
        let after_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        assert!((acc_before - acc_after).abs() < 1e-3);

        println!(
            "[bench_w14a_skinning] verts={vert_count} bones={bone_count} iters={iters} | BEFORE={:.1} us/frame | AFTER(blend_into, 0-alloc)={:.1} us/frame | speedup={:.2}x",
            before_ns / 1_000.0,
            after_ns / 1_000.0,
            before_ns / after_ns.max(1.0),
        );
    }
}
