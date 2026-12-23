// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Crotch resurfacing: a midline cleft the vulva and perineum can sit on.
//!
//! The reference plate's corrected frame (docs/people/vulva-visual-review-14.md
//! addendum 3, docs/people/anus-perineum-corrected-frame.md) puts the
//! fourchette, perineal body and anus core on a near-straight midline arc that
//! the MHR body's sealed crotch does not have: our crotch is a convex
//! underside 13–79 mm below that arc. This pass lifts the midline underside
//! strip onto the arc and leaves everything else alone. It moves rest
//! positions only — same vertices, same triangles, same weights — so the body
//! stays one closed manifold and every pose path keeps working.
//!
//! Width is deliberately the proven-safe one: the fixed midline seed strip
//! (11 basis vertices, ±5 mm). Wider smooth and step weights were tried and
//! pushed the MHR crotch's tiny fold pairs through each other; this strip
//! gives 0 crotch-zone triangle crossings (0 before), 0 non-manifold edges
//! and the three reference landmarks within 2 mm. A position-threshold weight
//! was rejected too: a 1 cm fat-pad move changed the lift by 7.7 cm. The
//! seed set is a topology mask, so a shape change cannot make it flip.
//! Widening needs the folded midline band rebuilt (next slice).
//!
//! Only numbers derived from the reference measurements are used here; no
//! reference tessellation, image or texture is included.

/// Height at which the reference targets were measured (m).
pub(crate) const REF_HEIGHT: f32 = 1.663_43;
/// z_pubis at [`REF_HEIGHT`] (m): the target z offsets are relative to it.
const REF_Z_PUBIS: f32 = 0.071_676_52;

/// Fixed basis-vertex midline seeds (woman 12's |x| ≤ 5 mm floor rows:
/// 5723..5730, 5833..5835). The basis topology is the same for every body,
/// so these are the same anatomical strip on every person; unlike an x/y
/// threshold they never flip when a fat pad moves the skin. They are basis
/// vertex indices, not reference data.
const MIDLINE_SEEDS: [usize; 11] = [
    5723, 5724, 5725, 5726, 5727, 5728, 5729, 5730, 5833, 5834, 5835,
];

/// Reference-derived midline targets in `(z, y)`: fourchette, perineal body,
/// anus core. Scaled with the person's rest height and anchored at the
/// anatomical pubis.
pub fn targets(y_pubis: f32, z_pubis: f32, height: f32) -> [(f32, f32); 3] {
    let s = height / REF_HEIGHT;
    let zf = z_pubis + (0.065 - REF_Z_PUBIS) * s;
    let zp = z_pubis + (0.030 - REF_Z_PUBIS) * s;
    let za = z_pubis + (-0.006 - REF_Z_PUBIS) * s;
    [
        (zf, y_pubis - 0.0034 * height),
        (zp, y_pubis + 0.0021 * height),
        (za, y_pubis + 0.0076 * height),
    ]
}

/// y of the (near-straight) target arc at `z`: the quadratic through the three
/// landmarks, extrapolated linearly outside the measured span.
pub fn arc_y(z: f32, t: [(f32, f32); 3]) -> f32 {
    let (z0, y0) = t[0];
    let (z1, y1) = t[1];
    let (z2, y2) = t[2];
    let l0 = (z - z1) * (z - z2) / ((z0 - z1) * (z0 - z2));
    let l1 = (z - z0) * (z - z2) / ((z1 - z0) * (z1 - z2));
    let l2 = (z - z0) * (z - z1) / ((z2 - z0) * (z2 - z1));
    y0 * l0 + y1 * l1 + y2 * l2
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Raise the fixed midline underside strip onto the target arc. Returns the
/// number of vertices moved. `sex` blends the lift (0 = woman, 1 = no change).
pub fn resurface(pos: &mut [[f32; 3]], y_pubis: f32, z_pubis: f32, height: f32, sex: f32) -> usize {
    let strength = (1.0 - sex).clamp(0.0, 1.0);
    if strength <= 0.0 {
        return 0;
    }
    let t = targets(y_pubis, z_pubis, height);
    let s = height / REF_HEIGHT;
    let (za, _) = t[2];
    let z_hold = za - 0.010 * s;
    let z_back = za - 0.030 * s;
    let mut moved = 0usize;
    for &i in MIDLINE_SEEDS.iter() {
        let p = &mut pos[i];
        let wz = if p[2] < z_hold {
            smooth((p[2] - z_back) / (z_hold - z_back))
        } else {
            1.0
        };
        let w = wz * strength;
        let d = (arc_y(p[2], t) - p[1]).max(0.0);
        if w > 1e-6 && d > 0.0 {
            p[1] += w * d;
            moved += 1;
        }
    }
    moved
}

/// Rest height of a vertex list (m).
pub(crate) fn rest_height_of(pos: &[[f32; 3]]) -> f32 {
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for p in pos {
        lo = lo.min(p[1]);
        hi = hi.max(p[1]);
    }
    hi - lo
}

// ---- anterior recess (vulva-registration slice) ----------------------------
//
// With the PCHIP Y map the vulva landmarks sit at the right heights but the
// anterior skin is too far forward for the height field to land the
// reference depths: glans z .083 -> target .0704, introitus .0767 -> .0689,
// fourchette .0754 -> .0648. The anterior skin block is only two vertex rows
// tall (y_pubis - .00281 h and +.00963 h); a linear z shift between them is
// the only profile the unchanged topology can carry. The two shift values
// below are the minimax fit: glans +1.66 mm, introitus -1.77 mm,
// fourchette +1.70 mm from the reference targets on woman 12 after
// `rebuild_pelvic`. (A 3-point exact fit would need a third row; the global
// Basis topology is shared, so no vertex may be added.)
const FRONT_ROW_A_T: f32 = -0.010;
const FRONT_ROW_B_T: f32 = 0.014;
const FRONT_SHIFT_A_H: f32 = 0.005066;
const FRONT_SHIFT_B_H: f32 = 0.007382;
const FRONT_TAPER_LO_H: f32 = 0.00240;
const FRONT_TAPER_HI_H: f32 = 0.00361;
const FRONT_HALF_W_H: f32 = 0.01803;

/// Recede the anterior vulva skin in z: a smooth cosine falloff in x, a
/// linear (two-row) depth profile in y that is minimax-fitted to the three
/// registered landmark depths, and smooth tapers to zero below/above the
/// block. z and y only; topology, weights and the rest of the body stay.
/// `sex` blends it (0 = woman, 1 = nothing).
/// Extra recess (mm, scaled by h below) so the re-registered landmarks land
/// on the corrected reference depths: the pass-2 linear ramp was tuned to the
/// old boundary-snapped glans row (the aperture rim), not to the registered
/// mound top. After the aperture was re-derived (semi-axis 0.00060 h) the
/// glans row is a real field vertex and sits 4.1 mm too far forward; the
/// introitus is 1.9 mm too far back. These four corrections are a smooth
/// tent over the registered vulva window only, zero outside it.
const FRONT_FIX_T: [f32; 4] = [-0.0042, -0.0034, -0.0019, -0.0007];
const FRONT_FIX_MM: [f32; 4] = [0.0, 1.53, -1.94, 4.10];
const FRONT_FIX_END_T: f32 = 0.0008;

#[allow(dead_code)]
fn front_depth_fix(t: f32, height: f32) -> f32 {
    if t <= FRONT_FIX_T[0] || t >= FRONT_FIX_END_T {
        return 0.0;
    }
    if t >= FRONT_FIX_T[3] {
        let u = (t - FRONT_FIX_T[3]) / (FRONT_FIX_END_T - FRONT_FIX_T[3]);
        return FRONT_FIX_MM[3] * (1.0 - u) * 0.001 * height;
    }
    for w in FRONT_FIX_T.windows(2) {
        if t <= w[1] {
            let (t0, t1) = (w[0], w[1]);
            let i = FRONT_FIX_T.iter().position(|&x| x == t0).unwrap();
            let u = (t - t0) / (t1 - t0);
            return (FRONT_FIX_MM[i] + (FRONT_FIX_MM[i + 1] - FRONT_FIX_MM[i]) * u) * 0.001 * height;
        }
    }
    0.0
}

/// Positive depth (m) the pass-2 anterior recess takes off a body vertex at
/// `(x, y, z)` before the `sex` blend. Zero outside the recess support.
///
/// This is the shape the coarse MHR lattice currently samples (the pass-2
/// rectangular bench). The dense skin-bed patch (`skin_bed.rs`) needs the
/// same number per vertex to recover the un-recessed ("natural") surface it
/// re-samples; keep the two in lockstep through this one function.
pub(crate) fn front_recess_amount(
    x: f32,
    y: f32,
    z: f32,
    y_pubis: f32,
    z_pubis: f32,
    height: f32,
) -> f32 {
    let ya = y_pubis + FRONT_ROW_A_T * height;
    let yb = y_pubis + FRONT_ROW_B_T * height;
    let da = FRONT_SHIFT_A_H * height;
    let db = FRONT_SHIFT_B_H * height;
    let taper_lo = FRONT_TAPER_LO_H * height;
    let taper_hi = FRONT_TAPER_HI_H * height;
    let xw = FRONT_HALF_W_H * height;
    let z_min = z_pubis - 0.03 * height;
    if z < z_min || y < ya - taper_lo || y > yb + taper_hi {
        return 0.0;
    }
    let u = ((y - ya) / (yb - ya)).clamp(0.0, 1.0);
    let mut d = da + u * (db - da);
    if y < ya {
        d *= ((y - (ya - taper_lo)) / taper_lo).clamp(0.0, 1.0);
    } else if y > yb {
        d *= (1.0 - (y - yb) / taper_hi).clamp(0.0, 1.0);
    }
    // Flat plateau over the vulva: the body mesh has vertices only at
    // |x| 0/15/26/28 mm here, so a cosine from the midline made the recess
    // 1.7x deeper at x=0 than at the +-4 mm groove and flattened the whole
    // registered mound (mid-side 6.7 -> 2.48 mm). Hold the full shift out
    // to the old half-width, then taper to zero outside it so the relative
    // vulva relief is preserved.
    let outer = xw + 0.010 * height;
    let ax = x.abs();
    if ax >= outer || d <= 0.0 {
        return 0.0;
    }
    let wx = if ax <= xw {
        1.0
    } else {
        let u = (ax - xw) / (outer - xw);
        1.0 - u * u * (3.0 - 2.0 * u)
    };
    d * wx
}

pub fn resurface_front(
    pos: &mut [[f32; 3]],
    y_pubis: f32,
    z_pubis: f32,
    height: f32,
    sex: f32,
) -> usize {
    let strength = (1.0 - sex).clamp(0.0, 1.0);
    if strength <= 0.0 {
        return 0;
    }
    let mut moved = 0usize;
    for v in pos.iter_mut() {
        let shift = front_recess_amount(v[0], v[1], v[2], y_pubis, z_pubis, height) * strength;
        if shift > 1e-7 {
            v[2] -= shift;
            moved += 1;
        }
    }
    moved
}
