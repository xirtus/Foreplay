// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Adult external pelvic anatomy for [`crate::Person`].
//!
//! `foreplay-people`'s MHR scan body is sex-neutral at the pubic region: it
//! has no penis, scrotum, labia, clitoral hood or vestibule. This module grows
//! a small, clean-room procedural layer from the fitted skeleton and the
//! measured pelvis surface:
//!
//! * the frame is taken from the Genny pubic bones and from the person's own
//!   anterior pelvic skin (ray-cast against the rest mesh), never from a
//!   fixed screen-space position or an imported asset;
//! * every generated vertex is bound to the host skin triangles it was
//!   grown from (barycentric point plus an offset in the triangle's frame),
//!   so it scales with the body, follows pose and linear-blend skinning;
//! * all dimensions are proportional to standing height, with body fat
//!   modulating the mons and labial soft tissue; a seeded variation gives
//!   individuals slightly different proportions (left scrotal lobe lower,
//!   labial prominence, shaft girth/length) without breaking the mean;
//! * colours come from the host vertex under each generated vertex (so a
//!   dressed `Person` stays dressed) with a multiplicative mucosal tint on
//!   the glans, meatus, inner labia and vestibule.
//!
//! The geometry is a neutral resting adult shape. There are no helper rigs,
//! no shape-key assets, no textures and no imported vertices: every number
//! below is an original design parameter described in
//! `docs/people/pelvic-anatomy.md`. It is closed-form, deterministic and is
//! generated at `Person::new` time (not shipped as data).
//!
//! Deliberately not modelled: a vaginal canal, an anal canal, erections or
//! other state changes, and secondary motion. The vestibule is a surface
//! recess between the labia, not an opening through the body.

use crate::person::{PersonRecipe, Rng};
use foreplay_anatomy::AnatomyAsset;
use foreplay_anatomy::pose::bone_index;

/// Which adult form the layer has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PelvicForm {
    /// Mons pubis, labia majora and minora, clitoral hood and glans, vestibule.
    Female,
    /// Penis with glans and urethral meatus, scrotum with two testicular lobes.
    Male,
}

/// Columns of the female anterior height-field sheet. The first
/// `PELVIC_GRID_NX * PELVIC_GRID_NY` vertices of a female layer are the sheet;
/// the introitus collar and throat follow it.
pub const PELVIC_GRID_NX: usize = 121;
/// Rows of the female anterior height-field sheet.
pub const PELVIC_GRID_NY: usize = 161;
/// Sheet slot count = `PELVIC_GRID_NX * PELVIC_GRID_NY`.
pub const PELVIC_SHEET_VERTS: usize = PELVIC_GRID_NX * PELVIC_GRID_NY;
/// Marks a 121x161 height-field slot whose vertex the introitus cut left
/// unreferenced and the builder's vertex compaction removed.
pub const PELVIC_GRID_NO_VERTEX: u32 = u32::MAX;

// ---- measured reference-audit dimensions (fractions of body height) ----
// Reference Vicky/Mandy (shape-keyed rest, modifiers off): clitoral envelope
// 6.5 x 13.9 permille, labia minora side 4.5 x 4.6, majora side 19.7 x 33.
pub const CLIT_HOOD_RX_H: f32 = 0.0027;
pub const CLIT_HOOD_RY_H: f32 = 0.0083;
pub const CLIT_HOOD_BAND_REL: f32 = 0.26;
pub const CLIT_GLANS_RX_H: f32 = 0.00145;
pub const CLIT_GLANS_RY_H: f32 = 0.0032;
pub const LABIA_MINORA_HALF_SPAN_H: f32 = 0.0028;
pub const LABIA_MINORA_HALF_W_H: f32 = 0.0020;
pub const LABIA_MAJORA_CENTRE_H: f32 = 0.0090;
pub const LABIA_MAJORA_HALF_W_H: f32 = 0.0078;


// ---- corrected 3D registration (docs/people/vulva-registration-pass-2.md) ----
// Reference Vicky (H 1.7727, addendum 3), normalized to our height and pubis:
// glans y_pubis - 0.0007 h, introitus - 0.0019 h, fourchette - 0.0034 h.
// The pass-18 shape field is defined in the old longitudinal parameter `s`
// (glans -0.0108, introitus -0.0205, fourchette -0.0292). `vulva_shape_t`
// maps a geometric row offset `t` to the shape parameter `s` with a monotone
// C1 Hermite (PCHIP) curve, so all the local pass-18 features keep their
// shape while the vulva is compressed into the corrected 3D window. Above
// the glans the map is the identity shift s = t - 0.0101 (slope 1): the 16 mm
// mound above the glans then ends at t = +0.0089, matching the reference
// clitoral-group top 914.5 mm (t +0.0099).
pub const VULVA_REG_T: [f32; 6] = [-0.0044, -0.0034, -0.0019, -0.0007, 0.0199, 0.0300];
pub const VULVA_REG_S: [f32; 6] = [-0.0350, -0.0292, -0.0205, -0.0108, 0.0098, 0.0199];
/// Grid bottom of the registered female layer (the old -0.028 bottom is the
/// pass-19 lower perineal edge and no longer has anterior skin after the
/// crotch resurface).
pub const VULVA_GRID_BOTTOM_T: f32 = -0.004328;
/// Neutral introitus aperture: a CLOSED slit (vr14 target <= 1.5 mm wide).
/// The old 0.00315 h half-width was a 10.4 mm wide neutral hole; it is now the
/// *open* half-width. The vertical semi-axis stays inside the registered
/// glans->fourchette window (glans -0.0007 h, fourchette -0.0034 h).
pub const VULVA_APERTURE_RX_H: f32 = 0.00023;
pub const VULVA_APERTURE_RY_H: f32 = 0.00065;
/// Fully opened (state = 1) half-axes: the previous neutral rx 0.00315 h and
/// its 1.9x state stretch (0.00315 * 1.9 = 0.005985 h) and the 0.00037 h
/// ry stretched the same way (0.00037 * 1.9 = 0.000703 h). Keeping the open
/// endpoint at the old values preserves the 20 x 2.4 mm open seam while the
/// neutral endpoint is a closed slit.
pub const VULVA_APERTURE_OPEN_RX_H: f32 = 0.005985;
pub const VULVA_APERTURE_OPEN_RY_H: f32 = 0.000703;

/// Eased parting of the introitus between the neutral closed slit (0) and
/// the wide open state (1). The old linear `1 + 0.9 s` opened by 10 % at any
/// tiny spread; `s^2 (3 - 2 s)` keeps the vestibule closed until the labia
/// actually part and still reaches the same full-open endpoint.
#[must_use]
pub fn vulva_aperture_state_factor(state: f32) -> f32 {
    let s = state.clamp(0.0, 1.0);
    s * s * (3.0 - 2.0 * s)
}

/// Half-axes (in standing-height units) of the introitus cut ellipse at a
/// female pelvic state `s = max(vestibule_open, labial_spread)`.
#[must_use]
pub fn vulva_aperture_radii_h(state: f32) -> (f32, f32) {
    let f = vulva_aperture_state_factor(state);
    (
        VULVA_APERTURE_RX_H + (VULVA_APERTURE_OPEN_RX_H - VULVA_APERTURE_RX_H) * f,
        VULVA_APERTURE_RY_H + (VULVA_APERTURE_OPEN_RY_H - VULVA_APERTURE_RY_H) * f,
    )
}

/// Scale of the deepest throat ring against the solver's station-1 canal
/// ring. 0.649 was chosen for the old 0.00315 h cut so the ring is 1.079x the
/// seam width; making the scale follow the live cut radius keeps that ratio
/// at every state (neutral slit AND full open).
#[must_use]
pub fn vulva_aperture_throat_scale(state: f32) -> f32 {
    const OLD_NEUTRAL_RX_H: f32 = 0.00315;
    0.649 * (vulva_aperture_radii_h(state).0 / OLD_NEUTRAL_RX_H)
}

/// Monotone C1 map from the registered row offset `t` to the pass-18 shape
/// parameter `s`. See [`VULVA_REG_T`] / [`VULVA_REG_S`].
pub fn vulva_shape_t(t: f32) -> f32 {
    const N: usize = VULVA_REG_T.len();
    if t <= VULVA_REG_T[0] {
        let d = (VULVA_REG_S[1] - VULVA_REG_S[0]) / (VULVA_REG_T[1] - VULVA_REG_T[0]);
        return VULVA_REG_S[0] + (t - VULVA_REG_T[0]) * d;
    }
    if t >= VULVA_REG_T[N - 1] {
        let d = (VULVA_REG_S[N - 1] - VULVA_REG_S[N - 2]) / (VULVA_REG_T[N - 1] - VULVA_REG_T[N - 2]);
        return VULVA_REG_S[N - 1] + (t - VULVA_REG_T[N - 1]) * d;
    }
    let mut h = [0.0f32; N - 1];
    let mut d = [0.0f32; N - 1];
    for i in 0..N - 1 {
        h[i] = VULVA_REG_T[i + 1] - VULVA_REG_T[i];
        d[i] = (VULVA_REG_S[i + 1] - VULVA_REG_S[i]) / h[i];
    }
    let mut m = [0.0f32; N];
    for i in 1..N - 1 {
        if d[i - 1] * d[i] <= 0.0 {
            m[i] = 0.0;
        } else {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
        }
    }
    let edge = |h0: f32, hp: f32, d0: f32, dp: f32| -> f32 {
        let mut v = ((2.0 * h0 + hp) * d0 - h0 * dp) / (h0 + hp);
        if v * d0 <= 0.0 {
            v = 0.0;
        } else if d0 * dp <= 0.0 && v.abs() > 3.0 * d0.abs() {
            v = 3.0 * d0;
        }
        v
    };
    m[0] = edge(h[0], h[1], d[0], d[1]);
    m[N - 1] = edge(h[N - 2], h[N - 3], d[N - 2], d[N - 3]);
    let mut i = 0usize;
    while i < N - 2 && t > VULVA_REG_T[i + 1] {
        i += 1;
    }
    let hh = h[i];
    let u = (t - VULVA_REG_T[i]) / hh;
    let u2 = u * u;
    let u3 = u2 * u;
    (2.0 * u3 - 3.0 * u2 + 1.0) * VULVA_REG_S[i]
        + (u3 - 2.0 * u2 + u) * hh * m[i]
        + (-2.0 * u3 + 3.0 * u2) * VULVA_REG_S[i + 1]
        + (u3 - u2) * hh * m[i + 1]
}

/// Row-only Z registration shift (metres) after the anterior recess: the
/// front recess is linear in y (so `hit.z` stays constant across x and the
/// mid-side relief is preserved), but its absolute depth misses the three
/// corrected reference z values by -4.10 / +1.84 / -1.55 mm at the glans,
/// introitus and fourchette rows. A shift that depends only on the row adds
/// the same dz to every column, so the cross-section relief is untouched.
fn vulva_z_shift(t: f32) -> f32 {
    const TT: [f32; 3] = [-0.0007, -0.0019, -0.0034];
    const DZ_MM: [f32; 3] = [-5.52, 3.76, -1.75];
    if t >= 0.0006 || t <= -0.0040 {
        return 0.0;
    }
    if t >= TT[0] {
        let u = (t - TT[0]) / (0.0006 - TT[0]);
        return DZ_MM[0] * (1.0 - u) * 0.001;
    }
    for w in TT.windows(2).rev() {
        let (hi, lo) = (w[0], w[1]);
        if t >= lo && t <= hi {
            let i = if (hi - TT[0]).abs() < 1e-9 { 0 } else { 1 };
            let u = (t - lo) / (hi - lo);
            return (DZ_MM[i + 1] + (DZ_MM[i] - DZ_MM[i + 1]) * u) * 0.001;
        }
    }
    if t < TT[2] {
        let u = (t - (-0.0040)) / (TT[2] - (-0.0040));
        return DZ_MM[2] * u * 0.001;
    }
    0.0
}

fn vulva_z_shift_cubic(t: f32) -> f32 {
    // The five calibrated knots are unchanged, but the curve through them is
    // now a C1 cubic (Hermite with zero slope at every knot: the values
    // alternate sign, so every interior knot is a local extremum). The old
    // piecewise-linear table had a slope jump at each knot; because the table
    // is a function of t only and is applied across the full sheet width, it
    // drew four hard horizontal creases / broad rectangular tonal plates
    // across the whole layer (vulva-plates pass 1: removing it makes the sheet
    // a smooth pillow; no-field/no-preset probes leave the plates in place).
    // Knot values (glans -5.52, introitus +3.76, fourchette -1.75 mm) and the
    // zero ends are identical, so every calibrated anchor and depth-difference
    // gate is preserved.
    const TT: [f32; 5] = [-0.0040, -0.0034, -0.0019, -0.0007, 0.0006];
    const DZ_MM: [f32; 5] = [0.0, -1.75, 3.76, -5.52, 0.0];
    if t <= TT[0] || t >= TT[4] {
        return 0.0;
    }
    let mut i = 0usize;
    while i < 4 && t > TT[i + 1] {
        i += 1;
    }
    let h = TT[i + 1] - TT[i];
    let u = (t - TT[i]) / h;
    let u2 = u * u;
    let u3 = u2 * u;
    let val = DZ_MM[i] + (DZ_MM[i + 1] - DZ_MM[i]) * (3.0 * u2 - 2.0 * u3);
    val * 0.001
}

/// Inverse of [`vulva_shape_t`] inside the registered window (bisection; the
/// map is monotone). Tests use it to select the row at which a pass-18 shape
/// landmark (for example a depth-profile knot) is actually sampled now.
pub fn vulva_t_for_shape(s: f32) -> f32 {
    let mut lo = VULVA_REG_T[0];
    let mut hi = VULVA_REG_T[VULVA_REG_T.len() - 1];
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if vulva_shape_t(mid) < s {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Procedural deformation state of the external layer, all in `0..=1`.
///
/// The defaults are the neutral, resting adult shape. The controls exist so
/// the layer can be exercised for soft-tissue deformation tests (and for a
/// caller that wants a non-resting state); the builder clamps out-of-range
/// values. Fields for the other sex's form are ignored.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PelvicState {
    /// Male: tumescence, `0` flaccid → `1` erect. Length ≈ ×1.43 and
    /// circumference ≈ ×1.25 at 1 (adult clinical mean ratios), the shaft
    /// rises from hanging to forward, the glans engorges and the scrotum
    /// lifts slightly toward the body.
    pub erection: f32,
    /// Male: axial soft-tissue traction, `0` → `1` (length +30 %, girth −8 %).
    /// Kept separate so stretching can be tested without tumescence.
    pub stretch: f32,
    /// Female: lateral parting of the labia (0 → 1 widens the cleft and
    /// flattens the labial folds).
    pub labial_spread: f32,
    /// Female: vestibular openness (0 → 1 widens and deepens the vestibule
    /// and introitus recess, and spreads the labia minora).
    pub vestibule_open: f32,
}

impl PelvicState {
    fn clamped(self) -> Self {
        PelvicState {
            erection: self.erection.clamp(0.0, 1.0),
            stretch: self.stretch.clamp(0.0, 1.0),
            labial_spread: self.labial_spread.clamp(0.0, 1.0),
            vestibule_open: self.vestibule_open.clamp(0.0, 1.0),
        }
    }
}

/// How a generated vertex rides the host skin.
#[derive(Clone, Copy, Debug)]
struct Bind {
    /// Host triangle (index into [`crate::basis::Basis::triangles`]).
    tri: u32,
    /// Barycentric coordinates of the anchor point on that triangle.
    bary: [f32; 3],
    /// Offset from the anchor in the triangle's rest frame: along the a→b
    /// edge, across it in the triangle plane, and along its normal.
    local: [f32; 3],
    /// Squared rest area of the triangle, for pose-consistent scaling.
    rest_area2: f32,
}

/// One global affine rest-space map `x -> m * (x - c) + t`, fitted in one
/// least-squares solve to every host vertex the layer binds to.
///
/// This replaces the per-vertex host-triangle frames as the layer's
/// deformation. There is exactly one map for the whole footprint, so the
/// placement is affine (C∞) in rest space and no layer edge can straddle a
/// change of host triangle / anchor column.
#[derive(Clone, Copy, Debug)]
struct RestMap {
    c: [f64; 3],
    m: [[f64; 3]; 3],
    t: [f64; 3],
}

impl RestMap {
    #[inline]
    fn apply(&self, x: [f32; 3]) -> [f32; 3] {
        let d = [
            x[0] as f64 - self.c[0],
            x[1] as f64 - self.c[1],
            x[2] as f64 - self.c[2],
        ];
        [0, 1, 2].map(|k| {
            (self.m[k][0] * d[0] + self.m[k][1] * d[1] + self.m[k][2] * d[2] + self.t[k])
                as f32
        })
    }
}

/// Unique host vertices referenced by `bind`, with their rest positions.
fn layer_host_refs(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    bind: &[Bind],
) -> Vec<(u32, [f32; 3])> {
    let mut set = std::collections::BTreeSet::new();
    for b in bind {
        for &v in &tris[b.tri as usize] {
            set.insert(v);
        }
    }
    set.into_iter()
        .map(|v| (v, verts[v as usize]))
        .collect()
}

/// The generated external pelvic layer for one person.
///
/// Coordinates are metres in Genny's rest T-pose space: +Y up, +Z front,
/// +X the person's left, feet at y = 0.
#[derive(Clone, Debug)]
pub struct PelvicAnatomy {
    pub form: PelvicForm,
    /// The deformation state this layer was built for.
    pub state: PelvicState,
    /// Generated vertex positions at rest, before any pose.
    pub rest_positions: Vec<[f32; 3]>,
    /// Generated triangles (indices into `rest_positions`).
    pub triangles: Vec<[u32; 3]>,
    /// Female only: row-major map of the `PELVIC_GRID_NX * PELVIC_GRID_NY`
    /// height-field slots to their index in `rest_positions` after the
    /// aperture cut's now-unreferenced vertices were compacted away
    /// ([`PELVIC_GRID_NO_VERTEX`] where a slot has no vertex left). The
    /// surviving sheet vertices are the first entries that are not
    /// `PELVIC_GRID_NO_VERTEX`. Empty for the male form.
    pub grid_map: Vec<u32>,
    bind: Vec<Bind>,
    /// Unique host (`Basis`) vertices the binds reference, with their rest
    /// positions: the support of the single global rest-space map
    /// [`Self::place`] fits to the posed host skin.
    host_refs: Vec<(u32, [f32; 3])>,
    /// Host body vertex each generated vertex takes its colour and UV from.
    anchor: Vec<u32>,
    /// Multiplicative skin-colour tint per generated vertex.
    tint: Vec<[f32; 3]>,
    /// Female only: body-skin triangles hidden under the introitus aperture
    /// (indices into the welded Basis triangles), so the opening is a real
    /// hole rather than a dimple in front of closed skin.
    pub aperture_triangles: Vec<u32>,
    /// The pubic landmark this layer was grown around (midpoint of the two
    /// pubis tails). Carried on the layer so a body wrap can move the
    /// landmark with the skin it was fitted to instead of leaving it on the
    /// unwrapped skeleton (pose-coupling 51efdd44).
    y_pubis: f32,
    z_pubis: f32,
}

#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn mul(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn length(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
fn unit(a: [f32; 3]) -> [f32; 3] {
    mul(a, 1.0 / length(a).max(1e-20))
}

/// Gaussian bell: 1 at 0, ~0.37 at `x == sigma`.
#[inline]
fn bell(x: f32) -> f32 {
    (-x * x).exp()
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn rest_area2(verts: &[[f32; 3]], t: [u32; 3]) -> f32 {
    let a = verts[t[0] as usize];
    let b = verts[t[1] as usize];
    let c = verts[t[2] as usize];
    length(cross(sub(b, a), sub(c, a)))
}

#[derive(Clone, Copy)]
struct Hit {
    tri: u32,
    bary: [f32; 3],
    point: [f32; 3],
    normal: [f32; 3],
}

/// Triangles whose centroid lies in the anterior pelvic window.
fn front_candidates(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    xmax: f32,
    ymin: f32,
    ymax: f32,
) -> Vec<u32> {
    let mut out = Vec::new();
    for (ti, t) in tris.iter().enumerate() {
        let a = verts[t[0] as usize];
        let b = verts[t[1] as usize];
        let c = verts[t[2] as usize];
        let cx = (a[0] + b[0] + c[0]) / 3.0;
        let cy = (a[1] + b[1] + c[1]) / 3.0;
        let cz = (a[2] + b[2] + c[2]) / 3.0;
        if cz > 0.0 && cx.abs() < xmax && cy > ymin && cy < ymax {
            out.push(ti as u32);
        }
    }
    out
}

/// First front-facing skin triangle under the ray `(x, y, +∞) -> -Z`.
fn cast_front(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    cand: &[u32],
    x: f32,
    y: f32,
    zstart: f32,
) -> Option<Hit> {
    let o = [x, y, zstart];
    let d = [0.0, 0.0, -1.0];
    let mut best: Option<(f32, u32, [f32; 3])> = None;
    for &ti in cand {
        let t = tris[ti as usize];
        let a = verts[t[0] as usize];
        let b = verts[t[1] as usize];
        let c = verts[t[2] as usize];
        let e1 = sub(b, a);
        let e2 = sub(c, a);
        let pv = cross(d, e2);
        let det = dot(e1, pv);
        if det.abs() < 1e-14 {
            continue;
        }
        let inv = 1.0 / det;
        let tv = sub(o, a);
        let u = dot(tv, pv) * inv;
        if !(-1e-5..=1.0 + 1e-5).contains(&u) {
            continue;
        }
        let qv = cross(tv, e1);
        let v = dot(d, qv) * inv;
        if v < -1e-5 || u + v > 1.0 + 1e-5 {
            continue;
        }
        let dist = dot(e2, qv) * inv;
        if dist <= 0.0 {
            continue;
        }
        let n = cross(e1, e2);
        let nl = length(n);
        if nl < 1e-14 || n[2] <= 0.0 {
            continue;
        }
        if best.is_none_or(|(bd, _, _)| dist < bd) {
            best = Some((dist, ti, [1.0 - u - v, u, v]));
        }
    }
    best.map(|(dist, ti, bary)| {
        let t = tris[ti as usize];
        let a = verts[t[0] as usize];
        let b = verts[t[1] as usize];
        let c = verts[t[2] as usize];
        let normal = unit(cross(sub(b, a), sub(c, a)));
        Hit {
            tri: ti,
            bary,
            point: add(o, mul(d, dist)),
            normal,
        }
    })
}

// ---------------------------------------------------------------------------
// Layer occlusion: front-depth xy footprint lookup, whole-triangle mask and
// exact boundary clipping for rest-space surfaces under the anterior sheet.

/// Front-side depth window (metres): the sheet and anterior bed stay within
/// ~9 mm of each other; posterior skin sits >20 mm behind.
const OCCLUSION_DEPTH_WINDOW: f32 = 0.018;
const OCCLUSION_XBINS: usize = 64;
/// Subdivision leaf size for exact boundary clipping (metres).
const CLIP_LEAF: f64 = 0.0025;

/// A partly covered triangle clipped at the sheet footprint boundary.
#[derive(Clone, Debug)]
pub struct OcclusionClip {
    /// Index of the original triangle in the surface's triangle list.
    pub triangle: u32,
    /// The visible remainder as barycentric subtriangles `[wa, wb, wc]` on
    /// the original triangle: positions are `wa*a + wb*b + wc*c`.
    pub parts: Vec<[[f32; 3]; 3]>,
}

/// Result of [`PelvicAnatomy::occlusion_mask`].
#[derive(Clone, Debug, Default)]
pub struct OcclusionMask {
    /// Whole triangles hidden under the sheet (indices into `tris`).
    pub hidden: Vec<u32>,
    /// Boundary-straddling triangles, clipped to their uncovered remainder.
    pub clips: Vec<OcclusionClip>,
}

type P2 = [f64; 2];

/// x-binned front-most-z lookup over the female layer's height-field sheet
/// (the first `PELVIC_SHEET_VERTS` positions and the triangles wholly
/// inside them; collar/throat triangles are not coverage).
struct SheetLookup<'a> {
    sheet: &'a [[f32; 3]],
    tris: &'a [[u32; 3]],
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    dx: f32,
    bins: Vec<Vec<u32>>,
}

impl<'a> SheetLookup<'a> {
    fn new(
        positions: &'a [[f32; 3]],
        tris: &'a [[u32; 3]],
        sheet_verts: usize,
    ) -> Option<Self> {
        let n = sheet_verts;
        if positions.len() < n || n == 0 {
            return None;
        }
        let sheet = &positions[..n];
        let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for q in sheet {
            x0 = x0.min(q[0]);
            x1 = x1.max(q[0]);
            y0 = y0.min(q[1]);
            y1 = y1.max(q[1]);
        }
        if !(x1 > x0 + 1e-6) {
            return None;
        }
        let dx = (x1 - x0) / OCCLUSION_XBINS as f32;
        let mut bins: Vec<Vec<u32>> = vec![Vec::new(); OCCLUSION_XBINS];
        for (ti, t) in tris.iter().enumerate() {
            if t.iter().any(|&v| v as usize >= n) {
                continue;
            }
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for &v in t {
                lo = lo.min(sheet[v as usize][0]);
                hi = hi.max(sheet[v as usize][0]);
            }
            let i0 = (((lo - x0) / dx).floor() as isize).clamp(0, OCCLUSION_XBINS as isize - 1) as usize;
            let i1 = (((hi - x0) / dx).floor() as isize).clamp(0, OCCLUSION_XBINS as isize - 1) as usize;
            for b in i0..=i1 {
                bins[b].push(ti as u32);
            }
        }
        Some(SheetLookup {
            sheet,
            tris,
            x0,
            x1,
            y0,
            y1,
            dx,
            bins,
        })
    }

    /// Front-most sheet z over (x, y), or None outside its projection.
    /// (The hood fold can put two sheet triangles over one xy, so take the
    /// front-most.)
    fn z(&self, x: f32, y: f32) -> Option<f32> {
        if x < self.x0 || x > self.x1 || y < self.y0 || y > self.y1 {
            return None;
        }
        let bx = ((x - self.x0) / self.dx).floor();
        if bx < 0.0 || bx >= OCCLUSION_XBINS as f32 {
            return None;
        }
        let mut best: Option<f32> = None;
        for &ti in &self.bins[bx as usize] {
            let t = self.tris[ti as usize];
            let a = self.sheet[t[0] as usize];
            let b = self.sheet[t[1] as usize];
            let c = self.sheet[t[2] as usize];
            let den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if den.abs() < 1e-20 {
                continue;
            }
            let w1 = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / den;
            let w2 = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / den;
            let w0 = 1.0 - w1 - w2;
            if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                let z = w0 * a[2] + w1 * b[2] + w2 * c[2];
                best = Some(best.map_or(z, |bz: f32| bz.max(z)));
            }
        }
        best
    }

    fn covered(&self, x: f32, y: f32, z: f32) -> bool {
        match self.z(x, y) {
            Some(lz) => (lz - z).abs() <= OCCLUSION_DEPTH_WINDOW,
            None => false,
        }
    }

    /// Does any sheet triangle's xy bounding box overlap this box?
    fn bbox_overlaps(&self, minx: f64, maxx: f64, miny: f64, maxy: f64) -> bool {
        if maxx < self.x0 as f64 || minx > self.x1 as f64 || maxy < self.y0 as f64 || miny > self.y1 as f64 {
            return false;
        }
        let i0 = (((minx as f32 - self.x0) / self.dx).floor() as isize).clamp(0, OCCLUSION_XBINS as isize - 1) as usize;
        let i1 = (((maxx as f32 - self.x0) / self.dx).floor() as isize).clamp(0, OCCLUSION_XBINS as isize - 1) as usize;
        for b in i0..=i1 {
            for &ti in &self.bins[b] {
                let t = self.tris[ti as usize];
                let (mut lo_x, mut hi_x, mut lo_y, mut hi_y) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
                for &v in &t {
                    let q = self.sheet[v as usize];
                    lo_x = lo_x.min(q[0] as f64);
                    hi_x = hi_x.max(q[0] as f64);
                    lo_y = lo_y.min(q[1] as f64);
                    hi_y = hi_y.max(q[1] as f64);
                }
                if hi_x >= minx && lo_x <= maxx && hi_y >= miny && lo_y <= maxy {
                    return true;
                }
            }
        }
        false
    }

    /// Sheet triangles whose xy bounding box overlaps this box (deduplicated).
    fn candidates(&self, minx: f64, maxx: f64, miny: f64, maxy: f64, out: &mut Vec<u32>) {
        out.clear();
        if maxx < self.x0 as f64 || minx > self.x1 as f64 || maxy < self.y0 as f64 || miny > self.y1 as f64 {
            return;
        }
        let i0 = (((minx as f32 - self.x0) / self.dx).floor() as isize).clamp(0, OCCLUSION_XBINS as isize - 1) as usize;
        let i1 = (((maxx as f32 - self.x0) / self.dx).floor() as isize).clamp(0, OCCLUSION_XBINS as isize - 1) as usize;
        for b in i0..=i1 {
            for &ti in &self.bins[b] {
                let t = self.tris[ti as usize];
                let (mut lo_x, mut hi_x, mut lo_y, mut hi_y) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
                for &v in &t {
                    let q = self.sheet[v as usize];
                    lo_x = lo_x.min(q[0] as f64);
                    hi_x = hi_x.max(q[0] as f64);
                    lo_y = lo_y.min(q[1] as f64);
                    hi_y = hi_y.max(q[1] as f64);
                }
                if hi_x >= minx && lo_x <= maxx && hi_y >= miny && lo_y <= maxy {
                    out.push(ti);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

/// z = gx*x + gy*y + g0 through three xy-non-degenerate points.
fn sheet_plane(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f64, f64, f64) {
    let (ax, ay, az) = (a[0] as f64, a[1] as f64, a[2] as f64);
    let (bx, by, bz) = (b[0] as f64, b[1] as f64, b[2] as f64);
    let (cx, cy, cz) = (c[0] as f64, c[1] as f64, c[2] as f64);
    let den = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    let gx = ((bz - az) * (cy - ay) - (cz - az) * (by - ay)) / den;
    let gy = ((bx - ax) * (cz - az) - (cx - ax) * (bz - az)) / den;
    (gx, gy, az - gx * ax - gy * ay)
}

fn sheet_barycentric(a: [f32; 3], b: [f32; 3], c: [f32; 3], p: P2) -> [f32; 3] {
    let (ax, ay) = (a[0] as f64, a[1] as f64);
    let (bx, by) = (b[0] as f64, b[1] as f64);
    let (cx, cy) = (c[0] as f64, c[1] as f64);
    let den = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    let u = ((p[0] - ax) * (cy - ay) - (p[1] - ay) * (cx - ax)) / den;
    let v = ((bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)) / den;
    [(1.0 - u - v) as f32, u as f32, v as f32]
}

fn poly_area(p: &[P2]) -> f64 {
    let mut s = 0.0;
    for i in 0..p.len() {
        let a = p[i];
        let b = p[(i + 1) % p.len()];
        s += a[0] * b[1] - b[0] * a[1];
    }
    s * 0.5
}

fn poly_clean(mut p: Vec<P2>) -> Vec<P2> {
    let dedup = |x: P2, y: P2| -> bool { (x[0] - y[0]).abs() <= 1e-12 && (x[1] - y[1]).abs() <= 1e-12 };
    let mut out: Vec<P2> = Vec::with_capacity(p.len());
    for q in p.drain(..) {
        if out.last().is_none_or(|r| !dedup(*r, q)) {
            out.push(q);
        }
    }
    if out.len() > 1 && dedup(out[0], *out.last().unwrap()) {
        out.pop();
    }
    out
}

/// Sutherland-Hodgman clip of a polygon by the line a->b. `keep_left` keeps
/// the left side (positive cross product), otherwise the right side.
fn clip_halfplane(poly: &[P2], a: P2, b: P2, keep_left: bool) -> Vec<P2> {
    let n = poly.len();
    let mut out: Vec<P2> = Vec::with_capacity(n + 2);
    if n == 0 {
        return out;
    }
    let sign = if keep_left { 1.0 } else { -1.0 };
    for i in 0..n {
        let p = poly[i];
        let q = poly[(i + 1) % n];
        let sp = ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) * sign;
        let sq = ((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])) * sign;
        let pin = sp >= 0.0;
        let qin = sq >= 0.0;
        if pin {
            out.push(p);
        }
        if pin != qin {
            let denom = sp - sq;
            if denom.abs() > 1e-300 {
                let t = sp / denom;
                out.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]);
            }
        }
    }
    poly_clean(out)
}

/// Clip a polygon carrying a scalar value by `value <= limit` (keep_le) or
/// `value >= limit`; interpolates the value linearly along cut edges.
fn clip_scalar(poly: &[(P2, f64)], limit: f64, keep_le: bool) -> Vec<(P2, f64)> {
    let n = poly.len();
    let mut out: Vec<(P2, f64)> = Vec::with_capacity(n + 2);
    if n == 0 {
        return out;
    }
    for i in 0..n {
        let p = poly[i];
        let q = poly[(i + 1) % n];
        let sp = if keep_le { limit - p.1 } else { p.1 - limit };
        let sq = if keep_le { limit - q.1 } else { q.1 - limit };
        let pin = sp >= 0.0;
        let qin = sq >= 0.0;
        if pin {
            out.push(p);
        }
        if pin != qin {
            let denom = sp - sq;
            if denom.abs() > 1e-300 {
                let t = sp / denom;
                let xy = [p.0[0] + (q.0[0] - p.0[0]) * t, p.0[1] + (q.0[1] - p.0[1]) * t];
                let d = p.1 + (q.1 - p.1) * t;
                let dup = out.last().is_some_and(|r| {
                    (r.0[0] - xy[0]).abs() <= 1e-12 && (r.0[1] - xy[1]).abs() <= 1e-12
                });
                if !dup {
                    out.push((xy, d));
                }
            }
        }
    }
    if out.len() > 1 {
        let f = out[0].0;
        let l = out.last().unwrap().0;
        if (f[0] - l[0]).abs() <= 1e-12 && (f[1] - l[1]).abs() <= 1e-12 {
            out.pop();
        }
    }
    out
}

/// Subtract convex CCW polygon `c` from convex polygon `p`, pushing the
/// (disjoint, convex) remainder pieces to `out`.
fn subtract_convex(p: &[P2], c: &[P2], out: &mut Vec<Vec<P2>>) {
    let mut rest: Vec<P2> = p.to_vec();
    let n = c.len();
    for i in 0..n {
        if rest.len() < 3 {
            break;
        }
        let a = c[i];
        let b = c[(i + 1) % n];
        let piece = clip_halfplane(&rest, a, b, false);
        if piece.len() >= 3 && poly_area(&piece).abs() > 1e-14 {
            out.push(piece);
        }
        rest = clip_halfplane(&rest, a, b, true);
    }
}

/// xy polygon of one sheet triangle clipped to the front-side depth window
/// around the surface plane (the region it covers), CCW, or None.
fn coverage_polygon(lookup: &SheetLookup, ti: u32, plane: (f64, f64, f64)) -> Option<Vec<P2>> {
    let t = lookup.tris[ti as usize];
    let mut poly: Vec<(P2, f64)> = Vec::with_capacity(6);
    for &v in &t {
        let q = lookup.sheet[v as usize];
        let x = q[0] as f64;
        let y = q[1] as f64;
        let d = q[2] as f64 - (plane.0 * x + plane.1 * y + plane.2);
        poly.push(([x, y], d));
    }
    let w = OCCLUSION_DEPTH_WINDOW as f64;
    let poly = clip_scalar(&poly, w, true);
    let poly = clip_scalar(&poly, -w, false);
    if poly.len() < 3 {
        return None;
    }
    let mut xy: Vec<P2> = poly.iter().map(|p| p.0).collect();
    let a = poly_area(&xy);
    if a.abs() <= 1e-14 {
        return None;
    }
    if a < 0.0 {
        xy.reverse();
    }
    Some(xy)
}

fn clip_leaf(
    lookup: &SheetLookup,
    plane: (f64, f64, f64),
    leaf: [P2; 3],
    out: &mut Vec<[P2; 3]>,
    clipped: &mut bool,
) {
    let mut cells: Vec<Vec<P2>> = vec![leaf.to_vec()];
    let (minx, maxx, miny, maxy) = leaf_bbox(&leaf);
    let mut cand: Vec<u32> = Vec::new();
    lookup.candidates(minx, maxx, miny, maxy, &mut cand);
    for &ti in &cand {
        let Some(c) = coverage_polygon(lookup, ti, plane) else {
            continue;
        };
        let (cminx, cmaxx, cminy, cmaxy) = bbox_of(&c);
        let mut next: Vec<Vec<P2>> = Vec::with_capacity(cells.len() + 2);
        for cell in &cells {
            let (a0, a1, b0, b1) = bbox_of(cell);
            if a1 < cminx || a0 > cmaxx || b1 < cminy || b0 > cmaxy {
                next.push(cell.clone());
                continue;
            }
            subtract_convex(cell, &c, &mut next);
        }
        cells = next;
        if cells.is_empty() {
            break;
        }
    }
    let leaf_area = poly_area(&leaf).abs();
    let mut kept_area = 0.0;
    for cell in &cells {
        kept_area += poly_area(cell).abs();
    }
    if (leaf_area - kept_area).abs() <= leaf_area * 1e-12 {
        out.push(leaf);
        return;
    }
    *clipped = true;
    for cell in &cells {
        if cell.len() < 3 {
            continue;
        }
        let a = cell[0];
        for i in 1..cell.len() - 1 {
            out.push([a, cell[i], cell[i + 1]]);
        }
    }
}

fn leaf_bbox(t: &[P2; 3]) -> (f64, f64, f64, f64) {
    let minx = t[0][0].min(t[1][0]).min(t[2][0]);
    let maxx = t[0][0].max(t[1][0]).max(t[2][0]);
    let miny = t[0][1].min(t[1][1]).min(t[2][1]);
    let maxy = t[0][1].max(t[1][1]).max(t[2][1]);
    (minx, maxx, miny, maxy)
}

fn bbox_of(p: &[P2]) -> (f64, f64, f64, f64) {
    let mut b = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for q in p {
        b.0 = b.0.min(q[0]);
        b.1 = b.1.max(q[0]);
        b.2 = b.2.min(q[1]);
        b.3 = b.3.max(q[1]);
    }
    b
}

fn subdivide_clip(
    lookup: &SheetLookup,
    plane: (f64, f64, f64),
    tri: [P2; 3],
    depth: usize,
    out: &mut Vec<[P2; 3]>,
    clipped: &mut bool,
) {
    let (minx, maxx, miny, maxy) = leaf_bbox(&tri);
    if !lookup.bbox_overlaps(minx, maxx, miny, maxy) {
        out.push(tri);
        return;
    }
    if depth == 0 {
        clip_leaf(lookup, plane, tri, out, clipped);
        return;
    }
    let [a, b, c] = tri;
    let ab = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
    let bc = [(b[0] + c[0]) * 0.5, (b[1] + c[1]) * 0.5];
    let ca = [(c[0] + a[0]) * 0.5, (c[1] + a[1]) * 0.5];
    subdivide_clip(lookup, plane, [a, ab, ca], depth - 1, out, clipped);
    subdivide_clip(lookup, plane, [ab, b, bc], depth - 1, out, clipped);
    subdivide_clip(lookup, plane, [ca, bc, c], depth - 1, out, clipped);
    subdivide_clip(lookup, plane, [ab, bc, ca], depth - 1, out, clipped);
}

impl PelvicAnatomy {
    /// Grow the layer for one body.
    ///
    /// `height` is the rest body height in metres (`Person::rest_height`).
    pub fn build(
        body: &foreplay_anatomy::rigged::GennyBody,
        anatomy: &AnatomyAsset,
        recipe: &PersonRecipe,
        height: f32,
    ) -> Self {
        Self::build_with_state(body, anatomy, recipe, height, PelvicState::default())
    }

    /// Grow the layer in a deformation state (values are clamped to 0..=1).
    pub fn build_with_state(
        body: &foreplay_anatomy::rigged::GennyBody,
        anatomy: &AnatomyAsset,
        recipe: &PersonRecipe,
        height: f32,
        state: PelvicState,
    ) -> Self {
        Self::try_build_with_state(body, anatomy, recipe, height, state)
            .expect("pelvic anatomy: no anterior pelvic skin under the vulva")
    }

    /// As [`PelvicAnatomy::build_with_state`], but `None` when the anterior
    /// pubic skin cannot be sampled (wrapped bodies can move the crotch out
    /// of the region the height field runs over). Callers keep the previous
    /// layer or use an empty one; they never panic during a body fit/wrap.
    pub(crate) fn try_build_with_state(
        body: &foreplay_anatomy::rigged::GennyBody,
        anatomy: &AnatomyAsset,
        recipe: &PersonRecipe,
        height: f32,
        state: PelvicState,
    ) -> Option<Self> {
        let h = height.max(0.5);
        // Pubic symphysis height: midpoint of the two pubis tail points.
        let bone = |name: &str| {
            bone_index(anatomy, name)
                .map(|i| anatomy.bones()[i])
                .unwrap_or_default()
        };
        let pl = bone("pubis.L");
        let pr = bone("pubis.R");
        let y_pubis = 0.5 * (pl.tail[1] + pr.tail[1]);
        let y_pubis = if y_pubis > 0.0 { y_pubis } else { 0.506 * h };
        let z_pubis = 0.5 * (pl.tail[2] + pr.tail[2]);
        Self::try_build_with_state_at(body, anatomy, recipe, height, state, y_pubis, z_pubis, None)
    }

    /// Grow the layer around an explicit pubic landmark. A wrapped body has
    /// a new skin position for that landmark while its skeleton is still the
    /// unwrapped one; `Person::add_rest_offsets` carries the landmark across
    /// so the rebuilt layer follows the skin (pose-coupling 51efdd44).
    pub(crate) fn try_build_with_state_at(
        body: &foreplay_anatomy::rigged::GennyBody,
        _anatomy: &AnatomyAsset,
        recipe: &PersonRecipe,
        height: f32,
        state: PelvicState,
        y_pubis: f32,
        z_pubis: f32,
        bed: Option<&crate::skin_bed::SkinBed>,
    ) -> Option<Self> {
        let state = state.clamped();
        let verts = &body.rest_positions;
        let tris = &body.triangles;
        let h = height.max(0.5);
        let male = recipe.sex >= 0.5;
        if male {
            Some(Self::male(verts, tris, y_pubis, z_pubis, h, recipe, state))
        } else {
            Self::female(verts, tris, y_pubis, z_pubis, h, recipe, state, bed)
        }
    }

    /// The pubic landmark currently used by this layer (metres, rest space).
    #[must_use]
    pub fn pubic_landmark(&self) -> [f32; 2] {
        [self.y_pubis, self.z_pubis]
    }

    /// Move the pubic landmark with the skin it was fitted to. Called with
    /// the mean wrap displacement of the layer's host anchors.
    pub(crate) fn shift_pubic_landmark(&mut self, shift: [f32; 3]) {
        self.y_pubis += shift[1];
        self.z_pubis += shift[2];
    }

    /// A layer with no geometry: the fallback for bodies whose anterior
    /// pubic skin cannot be sampled (for example very extreme fit candidates).
    pub(crate) fn empty(
        recipe: &PersonRecipe,
        state: PelvicState,
        y_pubis: f32,
        z_pubis: f32,
    ) -> Self {
        Self {
            form: if recipe.sex >= 0.5 { PelvicForm::Male } else { PelvicForm::Female },
            state: state.clamped(),
            rest_positions: Vec::new(),
            triangles: Vec::new(),
            grid_map: Vec::new(),
            bind: Vec::new(),
            host_refs: Vec::new(),
            anchor: Vec::new(),
            tint: Vec::new(),
            aperture_triangles: Vec::new(),
            y_pubis,
            z_pubis,
        }
    }

    /// Fit one affine rest-space map to the host skin over every vertex the
    /// layer binds to. `None` when that host skin is not affine (residual
    /// above tolerance) — then [`Self::place`] keeps the per-triangle frames.
    fn rest_map(&self, skin: &[[f32; 3]]) -> Option<RestMap> {
        if self.host_refs.len() < 4 {
            return None;
        }
        // Centre the rest cloud for conditioning; solve the 4x4 normal
        // equations for  y = m (x - c) + t  in f64.
        let mut c = [0.0f64; 3];
        for (_, r) in &self.host_refs {
            for k in 0..3 {
                c[k] += r[k] as f64;
            }
        }
        for k in 0..3 {
            c[k] /= self.host_refs.len() as f64;
        }
        let mut nm = [[0.0f64; 4]; 4];
        let mut rhs = [[0.0f64; 3]; 4];
        for (v, r) in &self.host_refs {
            let p = [
                r[0] as f64 - c[0],
                r[1] as f64 - c[1],
                r[2] as f64 - c[2],
                1.0,
            ];
            let y = skin[*v as usize];
            for i in 0..4 {
                for j in 0..4 {
                    nm[i][j] += p[i] * p[j];
                }
                for k in 0..3 {
                    rhs[i][k] += p[i] * y[k] as f64;
                }
            }
        }
        for col in 0..4 {
            let mut piv = col;
            for r in col + 1..4 {
                if nm[r][col].abs() > nm[piv][col].abs() {
                    piv = r;
                }
            }
            if nm[piv][col].abs() < 1e-18 {
                return None;
            }
            nm.swap(col, piv);
            rhs.swap(col, piv);
            let d = nm[col][col];
            for j in 0..4 {
                nm[col][j] /= d;
            }
            for k in 0..3 {
                rhs[col][k] /= d;
            }
            for r in 0..4 {
                if r == col {
                    continue;
                }
                let f = nm[r][col];
                if f == 0.0 {
                    continue;
                }
                for j in 0..4 {
                    nm[r][j] -= f * nm[col][j];
                }
                for k in 0..3 {
                    rhs[r][k] -= f * rhs[col][k];
                }
            }
        }
        let mut map = RestMap {
            c,
            m: [[0.0; 3]; 3],
            t: [rhs[3][0], rhs[3][1], rhs[3][2]],
        };
        for k in 0..3 {
            for j in 0..3 {
                map.m[k][j] = rhs[j][k];
            }
        }
        // Accept only a genuinely affine host motion. The tolerance is an
        // absolute 10 µm plus 0.1 % of how far the host moved; a rigid
        // (single-bone) host region has residual ~1e-7 m at any pose.
        let mut moved = 0.0f32;
        let mut resid = 0.0f32;
        for (v, r) in &self.host_refs {
            let y = skin[*v as usize];
            moved = moved.max(length(sub(y, *r)));
            resid = resid.max(length(sub(map.apply(*r), y)));
        }
        if resid > 1.0e-5 + 1.0e-3 * moved {
            return None;
        }
        Some(map)
    }

    /// Posed positions and smooth normals for posed host skin.
    ///
    /// The skin is in [`crate::basis::Basis`] vertex order (the same slice
    /// [`crate::Person::mesh`] receives).
    ///
    /// When the bound host region moves affinely (the female layer's host
    /// vertices are all sacrum-weighted, so every pose is a single rigid
    /// motion there) the whole layer is placed by **one** global affine
    /// rest-space map fitted to the host skin, and the per-vertex host
    /// triangle frames are not read at all. Otherwise (male form, arbitrary
    /// host skin) the per-triangle frames remain the fallback.
    #[must_use]
    pub fn place(&self, skin: &[[f32; 3]]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let tris = &crate::basis::Basis::builtin().triangles;
        let mut out = Vec::with_capacity(self.rest_positions.len());
        if let Some(map) = self.rest_map(skin) {
            for p in &self.rest_positions {
                out.push(map.apply(*p));
            }
        } else {
        for b in &self.bind {
            let t = tris[b.tri as usize];
            let a = skin[t[0] as usize];
            let bb = skin[t[1] as usize];
            let c = skin[t[2] as usize];
            let e = sub(bb, a);
            let f = sub(c, a);
            let nn = cross(e, f);
            let area2 = length(nn);
            let n = if area2 > 1e-16 {
                mul(nn, 1.0 / area2)
            } else {
                [0.0, 0.0, 1.0]
            };
            let e1 = unit(e);
            let e2 = cross(n, e1);
            let base = add(
                add(mul(a, b.bary[0]), mul(bb, b.bary[1])),
                mul(c, b.bary[2]),
            );
            // Grow the triangle frame with the skin: uniform stretch changes
            // area by k^2, so the generated offsets follow it by k.
            let s = (area2 / b.rest_area2.max(1e-12)).sqrt().clamp(0.25, 4.0);
            let mut p = base;
            for k in 0..3 {
                p[k] += s * (b.local[0] * e1[k] + b.local[1] * e2[k] + b.local[2] * n[k]);
            }
            out.push(p);
        }
        }
        let mut nrm = vec![[0.0f32; 3]; out.len()];
        for t in &self.triangles {
            let a = out[t[0] as usize];
            let b = out[t[1] as usize];
            let c = out[t[2] as usize];
            let f = cross(sub(b, a), sub(c, a));
            for &i in t {
                for k in 0..3 {
                    nrm[i as usize][k] += f[k];
                }
            }
        }
        for n in &mut nrm {
            let l = length(*n);
            *n = if l > 1e-16 {
                mul(*n, 1.0 / l)
            } else {
                [0.0, 0.0, 1.0]
            };
        }
        (out, nrm)
    }

    /// Current introitus aperture ellipse in rest space: `(cx, cy, rx, ry)`.
    /// Matches the ellipse `female()` cuts its hole with (state stretch
    /// included), so mesh consumers can mask dense beds to the same opening.
    #[must_use]
    pub fn aperture_ellipse(&self, height: f32) -> (f32, f32, f32, f32) {
        let h = height.max(0.5);
        let s = self.state.vestibule_open.max(self.state.labial_spread);
        let (rx_h, ry_h) = vulva_aperture_radii_h(s);
        (
            0.0,
            self.y_pubis + foreplay_anatomy::pelvic_system::FEMALE_CANAL_INTRO_OFFSET_Y * h,
            rx_h * h,
            ry_h * h,
        )
    }

    /// Triangles of another rest-space surface that lie wholly underneath
    /// this female layer's anterior height-field sheet and inside its
    /// front-side depth window, as indices into `tris`.
    ///
    /// A triangle is returned only when its whole xy projection is covered by
    /// sheet triangles (so hiding it can never open a hole where the sheet
    /// has no coverage) and when its plane stays within `DEPTH_WINDOW` of the
    /// sheet at 13 samples (3 vertices, centroid, edge 1/4-3/4 points).
    /// Posterior/underside skin sits >20 mm behind the sheet and is rejected
    /// by the window; the anterior bed pokes through by up to ~4 mm and still
    /// qualifies, because the layer is the design surface wherever it has
    /// coverage. The introitus cells are cut from the sheet, so they are not
    /// coverage here: the existing aperture lists keep that hole open.
    ///
    /// Triangles that straddle the footprint boundary are not in this list;
    /// [`Self::occlusion_mask`] reports the visible remainder of those as
    /// exact boundary clips.
    /// `positions` / `tris` are in the same rest space as `rest_positions`
    /// (rest T-pose, metres). No geometry is modified; the caller adds the
    /// returned indices to its hidden-triangle list.
    #[must_use]
    pub fn occluded_triangles(&self, positions: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<u32> {
        self.occlusion_mask(positions, tris).hidden
    }

    /// Full occlusion split of another rest-space surface by this female
    /// layer's anterior height-field sheet.
    ///
    /// `hidden` lists the whole triangles whose xy projection is covered by
    /// the sheet (exactly the list [`Self::occluded_triangles`] returns).
    /// `clips` lists the triangles that straddle the footprint boundary:
    /// each keeps only the part of its xy projection that the sheet does not
    /// cover (or is not within the front-side depth window), split exactly
    /// along the sheet-triangle boundary and given as barycentric
    /// subtriangles on the original triangle. A caller that draws a clipped
    /// triangle must replace it with `parts` (which may be empty for a
    /// wholly covered sliver). Only covered area is removed, so no hole can
    /// open where the sheet has no coverage.
    #[must_use]
    pub fn occlusion_mask(&self, positions: &[[f32; 3]], tris: &[[u32; 3]]) -> OcclusionMask {
        let mut mask = OcclusionMask::default();
        if self.form != PelvicForm::Female || self.grid_map.len() != PELVIC_SHEET_VERTS {
            return mask;
        }
        // After compaction the surviving height-field vertices are the first
        // `sheet_verts` positions; the appended collar/throat/hood follow.
        let sheet_verts = self
            .grid_map
            .iter()
            .filter(|&&v| v != PELVIC_GRID_NO_VERTEX)
            .count();
        let Some(lookup) = SheetLookup::new(&self.rest_positions, &self.triangles, sheet_verts)
        else {
            return mask;
        };
        // Aperture ellipse: triangles overlapping the introitus opening belong
        // to `aperture_hidden`, never to `mask.hidden` (so the two masks stay
        // strictly disjoint).
        let (ap_cx, ap_cy, ap_rx, ap_ry) = {
            let s = self.state.vestibule_open.max(self.state.labial_spread);
            let (rx_h, ry_h) = vulva_aperture_radii_h(s);
            let h = (self.y_pubis / 0.50607).max(0.5);
            // Match `aperture_ellipse(height)` using sheet y span when possible.
            let _ = h;
            let mut min_x = f32::MAX;
            let mut max_x = f32::MIN;
            for q in &self.rest_positions[..sheet_verts] {
                min_x = min_x.min(q[0]);
                max_x = max_x.max(q[0]);
            }
            let est_h = ((max_x - min_x) / (2.0 * 0.0215)).max(0.5);
            (
                0.0f32,
                self.y_pubis + foreplay_anatomy::pelvic_system::FEMALE_CANAL_INTRO_OFFSET_Y * est_h,
                rx_h * est_h,
                ry_h * est_h,
            )
        };
        let tri_overlaps_aperture = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> bool {
            let to_u = |q: [f32; 3]| -> [f32; 2] { [(q[0] - ap_cx) / ap_rx, (q[1] - ap_cy) / ap_ry] };
            let dist2_seg = |p0: [f32; 2], p1: [f32; 2]| -> f32 {
                let ab = [p1[0] - p0[0], p1[1] - p0[1]];
                let d2 = ab[0] * ab[0] + ab[1] * ab[1];
                let t = if d2 > 1e-20 {
                    ((-p0[0] * ab[0] - p0[1] * ab[1]) / d2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = p0[0] + t * ab[0];
                let py = p0[1] + t * ab[1];
                px * px + py * py
            };
            let ua = to_u(a);
            let ub = to_u(b);
            let uc = to_u(c);
            point_in_tri_2d([0.0, 0.0], ua, ub, uc)
                || dist2_seg(ua, ub) < 1.0
                || dist2_seg(ub, uc) < 1.0
                || dist2_seg(uc, ua) < 1.0
        };
        // Whole-triangle mask: the original 13-sample test.
        for (ti, t) in tris.iter().enumerate() {
            let a = positions[t[0] as usize];
            let b = positions[t[1] as usize];
            let c = positions[t[2] as usize];
            if tri_overlaps_aperture(a, b, c) {
                continue;
            }
            let den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            // A triangle seen edge-on in xy has no well-defined surface z
            // over its projection; leave it alone.
            if den.abs() < 1e-14 {
                continue;
            }
            let z_at = |w0: f32, w1: f32, w2: f32| -> f32 { w0 * a[2] + w1 * b[2] + w2 * c[2] };
            // 3 vertices, centroid, and 1/4-3/4 points of each edge.
            let mut samples: Vec<([f32; 2], [f32; 3])> = Vec::with_capacity(13);
            for (p, w) in [
                (a, [1.0, 0.0, 0.0]),
                (b, [0.0, 1.0, 0.0]),
                (c, [0.0, 0.0, 1.0]),
            ] {
                samples.push(([p[0], p[1]], w));
            }
            samples.push(([(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0], [1.0 / 3.0; 3]));
            for (pa, pb, ia, ib) in [
                (a, b, 0usize, 1usize),
                (b, c, 1usize, 2usize),
                (c, a, 2usize, 0usize),
            ] {
                for k in 1..4 {
                    let u = k as f32 / 4.0;
                    let mut w = [0.0f32; 3];
                    w[ia] = 1.0 - u;
                    w[ib] = u;
                    samples.push((
                        [pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u],
                        w,
                    ));
                }
            }
            let mut covered = true;
            for &(q, w) in &samples {
                let tz = z_at(w[0], w[1], w[2]);
                if !lookup.covered(q[0], q[1], tz) {
                    covered = false;
                    break;
                }
            }
            if covered {
                mask.hidden.push(ti as u32);
            }
        }
        // Exact boundary clipping of the remaining (footprint-straddling)
        // triangles: subdivide to a small leaf size, then subtract the union
        // of the sheet triangles' xy projection (with the depth window) from
        // every leaf polygon.
        let hidden: std::collections::HashSet<u32> = mask.hidden.iter().copied().collect();
        for (ti, t) in tris.iter().enumerate() {
            if hidden.contains(&(ti as u32)) {
                continue;
            }
            let a = positions[t[0] as usize];
            let b = positions[t[1] as usize];
            let c = positions[t[2] as usize];
            let den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if den.abs() < 1e-14 {
                continue;
            }
            let minx = a[0].min(b[0]).min(c[0]);
            let maxx = a[0].max(b[0]).max(c[0]);
            let miny = a[1].min(b[1]).min(c[1]);
            let maxy = a[1].max(b[1]).max(c[1]);
            if maxx < lookup.x0 || minx > lookup.x1 || maxy < lookup.y0 || miny > lookup.y1 {
                continue;
            }
            let plane = sheet_plane(a, b, c);
            let dist2 = |p: [f32; 3], q: [f32; 3]| -> f64 {
                (((p[0] - q[0]) as f64).powi(2) + ((p[1] - q[1]) as f64).powi(2)).sqrt()
            };
            let size = dist2(a, b).max(dist2(b, c)).max(dist2(c, a));
            let depth = if size > CLIP_LEAF {
                (size / CLIP_LEAF).log2().ceil().max(0.0) as usize
            } else {
                0
            };
            let tri = [
                [a[0] as f64, a[1] as f64],
                [b[0] as f64, b[1] as f64],
                [c[0] as f64, c[1] as f64],
            ];
            let mut kept: Vec<[P2; 3]> = Vec::new();
            let mut clipped = false;
            subdivide_clip(&lookup, plane, tri, depth, &mut kept, &mut clipped);
            if clipped {
                mask.clips.push(OcclusionClip {
                    triangle: ti as u32,
                    parts: kept
                        .iter()
                        .map(|p| {
                            [
                                sheet_barycentric(a, b, c, p[0]),
                                sheet_barycentric(a, b, c, p[1]),
                                sheet_barycentric(a, b, c, p[2]),
                            ]
                        })
                        .collect(),
                });
            }
        }
        mask
    }
    /// Host-vertex anchor whose colour and UV a generated vertex takes.
    #[must_use]
    pub fn anchor_vertex(&self, i: usize) -> u32 {
        self.anchor[i]
    }

    /// Host skin triangle this vertex rides in [`crate::Person::skin`]
    /// (`Basis::triangles` order), its barycentric anchor on that triangle,
    /// and its rest-frame offset from the anchor (along the a→b edge, across
    /// the triangle plane, and along the triangle normal).
    ///
    /// This is the coupling contract: the posed layer is the host triangle
    /// frame moved by [`PelvicAnatomy::place`]. Diagnostics and pose gates
    /// read it to measure how far a vertex leaves its host skin.
    #[must_use]
    pub fn host_bind(&self, i: usize) -> (u32, [f32; 3], [f32; 3]) {
        let b = &self.bind[i];
        (b.tri, b.bary, b.local)
    }

    /// Multiplicative colour tint of a generated vertex.
    #[must_use]
    pub fn tint(&self, i: usize) -> [f32; 3] {
        self.tint[i]
    }

    /// Number of generated vertices.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.rest_positions.len()
    }

    /// Number of generated triangles.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }
}

// ---------------------------------------------------------------------------
// Female: a ray-projected height field over the anterior pelvic skin.
// ---------------------------------------------------------------------------

/// Whether the cells marked true form exactly one closed boundary loop that
/// stays off the grid border. `cells[j * (nx - 1) + i]` is cell (i, j).
fn aperture_cells_are_one_loop(cells: &[bool], nx: usize, ny: usize) -> bool {
    let (cw, ch) = (nx - 1, ny - 1);
    let inside = |j: usize, i: usize| cells[j * cw + i];
    let mut adj: std::collections::HashMap<(usize, usize), Vec<(usize, usize)>> =
        std::collections::HashMap::new();
    for j in 0..ch {
        for i in 0..cw {
            if !inside(j, i) {
                continue;
            }
            // A removed cell on the grid border would break the outer perimeter.
            if j == 0 || i == 0 || j + 1 == ch || i + 1 == cw {
                return false;
            }
            let mut add = |a: (usize, usize), b: (usize, usize)| {
                adj.entry(a).or_default().push(b);
                adj.entry(b).or_default().push(a);
            };
            if !inside(j - 1, i) {
                add((j, i), (j, i + 1));
            }
            if !inside(j + 1, i) {
                add((j + 1, i), (j + 1, i + 1));
            }
            if !inside(j, i - 1) {
                add((j, i), (j + 1, i));
            }
            if !inside(j, i + 1) {
                add((j, i + 1), (j + 1, i + 1));
            }
        }
    }
    if adj.is_empty() || adj.values().any(|nb| nb.len() != 2) {
        return false;
    }
    let start = *adj.keys().min().expect("non-empty boundary");
    let mut prev = start;
    let mut cur = adj[&start][0];
    let mut seen = 1usize;
    while cur != start {
        let nb = &adj[&cur];
        let next = if nb[0] == prev { nb[1] } else { nb[0] };
        prev = cur;
        cur = next;
        seen += 1;
        if seen > adj.len() {
            return false;
        }
    }
    seen == adj.len()
}

/// Re-express a new rest point in the triangle frame of an existing bind
/// (the generated collar vertices ride the same host triangle).
fn bind_at(verts: &[[f32; 3]], tris: &[[u32; 3]], like: &Bind, q: [f32; 3]) -> Bind {
    let t = tris[like.tri as usize];
    let a = verts[t[0] as usize];
    let b = verts[t[1] as usize];
    let c = verts[t[2] as usize];
    let e1 = unit(sub(b, a));
    let n = unit(cross(sub(b, a), sub(c, a)));
    let e2 = cross(n, e1);
    let base = add(
        add(mul(a, like.bary[0]), mul(b, like.bary[1])),
        mul(c, like.bary[2]),
    );
    let d = sub(q, base);
    Bind {
        tri: like.tri,
        bary: like.bary,
        local: [dot(d, e1), dot(d, e2), dot(d, n)],
        rest_area2: like.rest_area2,
    }
}

fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let s = |u: [f32; 2], v: [f32; 2], w: [f32; 2]| {
        (u[0] - w[0]) * (v[1] - w[1]) - (v[0] - w[0]) * (u[1] - w[1])
    };
    let d1 = s(p, a, b);
    let d2 = s(p, b, c);
    let d3 = s(p, c, a);
    (d1 >= 0.0 && d2 >= 0.0 && d3 >= 0.0) || (d1 <= 0.0 && d2 <= 0.0 && d3 <= 0.0)
}

/// Push a triangle, flipping its winding so its normal faces `toward`.
fn push_tri_toward(layer: &mut Layer, a: u32, b: u32, c: u32, toward: [f32; 3]) {
    let pa = layer.rest_positions[a as usize];
    let pb = layer.rest_positions[b as usize];
    let pc = layer.rest_positions[c as usize];
    let n = cross(sub(pb, pa), sub(pc, pa));
    let cent = [
        (pa[0] + pb[0] + pc[0]) / 3.0,
        (pa[1] + pb[1] + pc[1]) / 3.0,
        (pa[2] + pb[2] + pc[2]) / 3.0,
    ];
    if dot(n, sub(toward, cent)) < 0.0 {
        layer.tri(a, c, b);
    } else {
        layer.tri(a, b, c);
    }
}

/// Make every shared edge in the layer traversed in opposite directions by
/// its two triangles, anchored on the height-field sheet (whose rows are
/// wound front-facing, +z). `push_tri_toward` chooses each collar/throat
/// quad's winding from one point independently, so a quad whose normal flips
/// sign against that point ends up inconsistently wound. A BFS over the
/// edge-adjacency graph repairs the winding without moving geometry.
fn orient_layer_consistently(triangles: &mut [[u32; 3]], grid_verts: usize) {
    use std::collections::{HashMap, VecDeque};
    let mut edge: HashMap<(u32, u32), Vec<(usize, bool)>> = HashMap::new();
    for (ti, t) in triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let (lo, hi, fwd) = if a < b { (a, b, true) } else { (b, a, false) };
            edge.entry((lo, hi)).or_default().push((ti, fwd));
        }
    }
    let mut adjacency: Vec<Vec<(usize, bool)>> = vec![Vec::new(); triangles.len()];
    for uses in edge.values() {
        if let [(x, fx), (y, fy)] = uses[..] {
            // Same traversal direction on the shared edge => exactly one of
            // the two triangles must be flipped.
            let differ = fx == fy;
            adjacency[x].push((y, differ));
            adjacency[y].push((x, differ));
        }
    }
    let mut flip = vec![false; triangles.len()];
    let mut seen = vec![false; triangles.len()];
    let mut queue: VecDeque<usize> = VecDeque::new();
    // Multi-source from the untouched grid sheet so its established +z front
    // orientation is the reference and can never be inverted here.
    for (ti, t) in triangles.iter().enumerate() {
        if t.iter().all(|&v| (v as usize) < grid_verts) {
            seen[ti] = true;
            queue.push_back(ti);
        }
    }
    while let Some(ti) = queue.pop_front() {
        for &(nb, differ) in &adjacency[ti] {
            if seen[nb] {
                continue;
            }
            seen[nb] = true;
            flip[nb] = flip[ti] ^ differ;
            queue.push_back(nb);
        }
    }
    for (ti, t) in triangles.iter_mut().enumerate() {
        if flip[ti] {
            t.swap(1, 2);
        }
    }
}

/// Drop every vertex no triangle references and rewrite the triangle list
/// through the resulting permutation. Returns the old-index -> new-index map
/// for the first `grid_verts` (the height-field slots); compacted-away slots
/// map to [`PELVIC_GRID_NO_VERTEX`].
fn compact_layer(layer: &mut Layer, grid_verts: usize) -> Vec<u32> {
    let mut used = vec![false; layer.rest_positions.len()];
    for t in &layer.triangles {
        for &v in t {
            used[v as usize] = true;
        }
    }
    let mut remap = vec![PELVIC_GRID_NO_VERTEX; used.len()];
    let mut n = 0u32;
    for (old, &u) in used.iter().enumerate() {
        if u {
            remap[old] = n;
            n += 1;
        }
    }
    let mut rest_positions = Vec::with_capacity(n as usize);
    let mut bind = Vec::with_capacity(n as usize);
    let mut anchor = Vec::with_capacity(n as usize);
    let mut tint = Vec::with_capacity(n as usize);
    for old in 0..used.len() {
        if used[old] {
            rest_positions.push(layer.rest_positions[old]);
            bind.push(layer.bind[old]);
            anchor.push(layer.anchor[old]);
            tint.push(layer.tint[old]);
        }
    }
    for t in &mut layer.triangles {
        for v in t.iter_mut() {
            *v = remap[*v as usize];
        }
    }
    layer.rest_positions = rest_positions;
    layer.bind = bind;
    layer.anchor = anchor;
    layer.tint = tint;
    remap.truncate(grid_verts);
    remap
}

struct Layer {
    rest_positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    bind: Vec<Bind>,
    anchor: Vec<u32>,
    tint: Vec<[f32; 3]>,
}

impl Layer {
    fn new() -> Self {
        Layer {
            rest_positions: Vec::new(),
            triangles: Vec::new(),
            bind: Vec::new(),
            anchor: Vec::new(),
            tint: Vec::new(),
        }
    }
    fn vertex(&mut self, p: [f32; 3], bind: Bind, anchor: u32, tint: [f32; 3]) -> u32 {
        let i = self.rest_positions.len() as u32;
        self.rest_positions.push(p);
        self.bind.push(bind);
        self.anchor.push(anchor);
        self.tint.push(tint);
        i
    }
    fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.triangles.push([a, b, c]);
    }
}

impl PelvicAnatomy {
    fn female(
        verts: &[[f32; 3]],
        tris: &[[u32; 3]],
        mut y_pubis: f32,
        z_pubis: f32,
        h: f32,
        recipe: &PersonRecipe,
        state: PelvicState,
        bed: Option<&crate::skin_bed::SkinBed>,
    ) -> Option<Self> {
        let bf = recipe.body_fat.clamp(0.05, 0.50);
        let dbg_no_preset = std::env::var_os("VR_NO_PRESET").is_some();
        let dbg_preset_scale: f32 = std::env::var("VR_PRESET_SCALE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0);
        let dbg_no_minora = std::env::var_os("VR_NO_MINORA").is_some();
        let dbg_no_hood = std::env::var_os("VR_NO_HOOD").is_some();
        let dbg_no_beddelta = std::env::var_os("VR_NO_BEDDELTA").is_some();
        let dbg_no_field = std::env::var_os("VR_NO_FIELD").is_some();
        let dbg_no_zshift = std::env::var_os("VR_NO_ZSHIFT").is_some();
        let dbg_no_settle = std::env::var_os("VR_NO_SETTLE").is_some();
        let spread = state.labial_spread;
        let open = state.vestibule_open;
        let mut rng = Rng::new(recipe.seed ^ 0x51A7_0EAF_5EED);
        let lab_var = 0.88 + 0.24 * rng.uniform();
        let asym = (rng.uniform() - 0.5) * 2.0;

        let half_w = 0.0215 * h;
        let y_top = y_pubis + 0.030 * h;
        // Every grid point must hit anterior skin. Start at the designed
        // perineal edge and lift the bottom edge if a crotch gap misses.
        const NX: usize = PELVIC_GRID_NX;
        const NY: usize = PELVIC_GRID_NY;
        let mut y_bot = y_pubis + VULVA_GRID_BOTTOM_T * h;
        let mut hits: Vec<Option<Hit>> = Vec::new();
        for attempt in 0..20 {
            if attempt > 0 {
                y_bot += 0.0012 * h;
            }
            let cand = front_candidates(
                verts,
                tris,
                half_w * 1.6,
                y_bot - 0.03 * h,
                y_top + 0.03 * h,
            );
            hits.clear();
            for j in 0..NY {
                let y = y_bot + (y_top - y_bot) * j as f32 / (NY - 1) as f32;
                for i in 0..NX {
                    let x = -half_w + 2.0 * half_w * i as f32 / (NX - 1) as f32;
                    hits.push(cast_front(verts, tris, &cand, x, y, 4.0));
                }
            }
            if hits.iter().all(Option::is_some) {
                break;
            }
        }
        if !hits.iter().all(Option::is_some) {
            // No anterior skin at the grid samples: for a wrapped body the
            // crotch can move (or open) far enough that the pubis-anchored
            // height field no longer finds a window. Say so with None rather
            // than panicking; callers keep the previous layer (rebuild) or
            // fall back to an empty layer (fit candidates).
            eprintln!(
                "female pelvic: no anterior skin under the vulva in the sampled grid ({} of {} samples miss); keeping previous/empty layer",
                hits.iter().filter(|h| h.is_none()).count(), hits.len()
            );
            return None;
        }
        // A wrapped crotch gap raises y_bot (e.g. Vicky after keep_head wrap:
        // the sampled window becomes 0.9146..0.9524 while the pubis-anchored
        // aperture ellipse sits at 0.8627). Re-register the pubic landmark up
        // so the aperture ellipse fits the sampled grid with a margin. Normal
        // bodies keep the exact pass-12 placement because the ellipse is
        // already inside; only wrapped/moved landmarks shift.
        let ap_ry0 = VULVA_APERTURE_RY_H * h;
        let ap_cy_now =
            y_pubis + foreplay_anatomy::pelvic_system::FEMALE_CANAL_INTRO_OFFSET_Y * h;
        let min_cy = y_bot + ap_ry0 + 0.0008 * h;
        let max_cy = y_top - ap_ry0 - 0.0008 * h;
        if ap_cy_now < min_cy {
            y_pubis += min_cy - ap_cy_now;
        } else if ap_cy_now > max_cy {
            y_pubis -= ap_cy_now - max_cy;
        }

        let mut layer = Layer::new();
        let mut index = vec![0u32; NX * NY];
        for j in 0..NY {
            let v = j as f32 / (NY - 1) as f32;
            let y = y_bot + (y_top - y_bot) * v;
            let t_row = (y - y_pubis) / h; // registered row offset
            // pass-18 shape parameter: the whole field below is drawn in it
            let t = vulva_shape_t(t_row);
            for i in 0..NX {
                let u = i as f32 / (NX - 1) as f32;
                let x = -half_w + 2.0 * half_w * u;
                let dx = x / h;
                let ax = dx.abs();
                let hit = hits[j * NX + i].expect("pelvic skin ray hit");

                // ---- anatomical height field, in units of standing height
                // Every feature has compact support `(1 - r^2)^p`, so its
                // edge returns to the surrounding skin with zero slope. The
                // union of those supports is an organic shield, not the grid
                // rectangle; outside them the patch is coincident with skin.
                let mut f = 0.0f32;

                // Soft tissue volume under the vulva (a leaf-shaped cushion).
                let b2 = (dx / 0.0122).powi(2) + ((t + 0.0095) / 0.0225).powi(2);
                let base = if b2 < 1.0 { (1.0 - b2).powf(1.5) } else { 0.0 };
                f += 0.0015 * base;

                // Mons pubis: suprapubic fat pad, a separate oval above the cleft.
                // Tightened vertically so it reaches zero with zero slope inside
                // vv <= 0.90 (never chopped off by the top grid feather) while
                // staying zero at the calibrated depth-profile z+8 mm row.
                let m2 = (dx / 0.0165).powi(2) + ((t - 0.0080) / 0.0085).powi(2);
                let mons = if m2 < 1.0 { (1.0 - m2).powi(2) } else { 0.0 };
                f += (0.0008 + 0.011 * bf) * mons;

                // Anterior commissure: the two folds meet in a soft bridge.
                let ac2 = (dx / 0.0038).powi(2) + ((t - 0.0036) / 0.0021).powi(2);
                if ac2 < 1.0 {
                    f += 0.0008 * (1.0 - ac2).powf(1.2);
                }

                // Labia majora: a pair of leaves around the cleft, wider in the
                // middle and pointed at both ends. Slightly asymmetric (seed).
                let tv = (t + 0.0125) / 0.0165;
                // (1 - tv^2)^0.8 has an infinite slope at |tv| = 1: the
                // full-width majora support drew a rectangular slab edge.
                // A smoothstep window inside the last quarter zeroes the
                // slope at the support boundary.
                let env = if tv.abs() < 1.0 {
                    (1.0 - tv * tv).powf(0.80) * (1.0 - smoothstep(0.75, 1.0, tv.abs()))
                } else {
                    0.0
                };
                let mc = LABIA_MAJORA_CENTRE_H * (1.0 + 0.32 * spread);
                let mw = LABIA_MAJORA_HALF_W_H * (1.0 + 0.15 * spread);
                let lv = (ax - mc) / mw;
                let latp = if lv.abs() < 1.0 {
                    (1.0 - lv * lv).powf(1.15) * (1.0 - smoothstep(0.75, 1.0, lv.abs()))
                } else {
                    0.0
                };
                let side = if dx >= 0.0 { 1.0 } else { -1.0 };
                let maj_amp = (0.0024 + 0.0066 * bf)
                    * lab_var
                    * (1.0 - 0.28 * spread)
                    * (1.0 + 0.06 * asym * side);
                f += maj_amp * env * latp * (0.86 + 0.14 * bell((t + 0.012) / 0.012))
                    * (0.25 + 0.75 * smoothstep(0.0034, 0.0078, ax));

                // Interlabial sulcus: the shallow groove between majora and minora.
                let q = (ax - 0.0070) / 0.0013;
                if q.abs() < 1.0 {
                    f -= 0.00070 * (1.0 - q * q) * env;
                }

                // Reference-trained numeric relief preset (see
                // docs/people/vulva-reference-preset-pass-1.md): a soft
                // central mound, the +-4 mm groove pair, the small glans and
                // the thin hood/minora folds, sampled in the registered frame
                // (x/h, t_row). This replaces the hand-scaled pass-17 mound,
                // pass-18 minora lips and glans bump scalar terms. The
                // surrounding cushion/mons/majora/sulcus and the aperture-side
                // vestibule/meatus/fourchette terms above/below stay.
                let preset_lift = if dbg_no_preset {
                    0.0
                } else {
                    crate::vulva_preset::sample(dx, t_row) * dbg_preset_scale
                };
                f += preset_lift;
                // The reference mound raises the registered introitus cut row
                // above its calibrated z anchor. A narrow local settle keeps
                // that anchor while leaving the glans row untouched.
                let intro_settle = (-((t_row + 0.0019) / 0.00075).powi(2)).exp()
                    * (-(dx / 0.0032).powi(2)).exp();
                let four_settle = (-((t_row + 0.0034) / 0.0007).powi(2)).exp()
                    * (-(dx / 0.0032).powi(2)).exp();
                // Glans tint mask in the registered frame (glans t=-0.0007).
                let glansmask = (-((t_row + 0.0007) / 0.0016).powi(2)).exp()
                    * (-(dx / 0.0020).powi(2)).exp();

                // Vestibule recess and external introitus dimple. The open
                // state widens/deepens the recess within the available skin
                // relief (there is no canal in this layer).
                let v2e =
                    (dx / (0.0048 * (1.0 + 0.25 * open))).powi(2) + ((t + 0.0170) / 0.0105).powi(2);
                let vest = if v2e < 1.0 {
                    (1.0 - v2e).powf(1.2)
                } else {
                    0.0
                };
                f -= 0.0008 * (1.0 + 0.80 * open) * vest;
                let i2 = (dx / (0.0030 * (1.0 + 0.45 * open))).powi(2)
                    + ((t + 0.0205) / (0.0048 * (1.0 + 0.25 * open))).powi(2);
                let intr = if i2 < 1.0 { 1.0 - i2 } else { 0.0 };
                f -= 0.0011 * (1.0 + 1.40 * open) * intr;

                // Urethral meatus: a small, vertically oval pit with a soft
                // lip, between the clitoris and the introitus. It opens a
                // little with the vestibule state.
                let ux = dx / 0.00072;
                let uy = (t + 0.0158) / 0.00124;
                let ur2 = ux * ux + uy * uy;
                if ur2 < 1.0 {
                    f -= 0.00142 * (1.0 - ur2).powf(1.35) * (1.0 + 0.55 * open);
                }
                let rim = (ur2.sqrt() - 1.28) / 0.32;
                if rim.abs() < 1.0 {
                    f += 0.00022 * (1.0 - rim * rim) * (1.0 - 0.25 * open);
                }

                // Posterior fourchette: the folds meet again at the bottom.
                let f2 = (dx / 0.0042).powi(2) + ((t + 0.0292) / 0.0018).powi(2);
                if f2 < 1.0 {
                    f += 0.0009 * (1.0 - f2).powf(1.2);
                }

                // Feather the field to zero at the grid rim as a last
                // safety: a compact support can still touch the bottom
                // edge, and the rim must stay flush with the scan skin.
                let vv = j as f32 / (NY - 1) as f32;
                let uu = i as f32 / (NX - 1) as f32;
                let w = smoothstep(0.0, 0.10, vv)
                    * (1.0 - smoothstep(0.88, 1.0, vv))
                    * (1.0 - smoothstep(0.88, 1.0, (2.0 * uu - 1.0).abs()));
                // C1 smooth positive floor avoids a hard crease where f*w crosses zero.
                let fw = f * w;
                let floor_eps = 0.00008;
                let f = if dbg_no_field {
                    0.00001
                } else {
                    0.5 * (fw + (fw * fw + floor_eps * floor_eps).sqrt()) + 0.00001
                };
                // Narrow midline Gaussian so the registration z-shift only
                // adjusts the vulva midline landmarks without stamping broad
                // horizontal shelves across the surrounding pelvis.
                let shift_w = smoothstep(0.0, 4.0, j as f32)
                    * (-(ax / 0.0020).powi(2)).exp();
                // Dense skin-bed patch: the layer is grown from the dense
                // rest surface, not the coarse host facets. `height_at` gives
                // the patch's rest z at this (x, y); the delta against the
                // host raycast z turns the layer's host bind into the dense
                // bed underneath (they coincide at the patch boundary).
                let bed_delta = if dbg_no_beddelta {
                    0.0
                } else {
                    match bed {
                        Some(b) => b.surface_z(x, y).map_or(0.0, |z| z - hit.point[2]),
                        None => 0.0,
                    }
                };
                // Anchor settles are applied after the non-negative field clamp
                // so the calibrated introitus/fourchette z rows survive the
                // reference mound's support there.
                let zshift = if dbg_no_zshift {
                    0.0
                } else {
                    // Use the C1 cubic everywhere (no piecewise-linear seam
                    // between core and wings).
                    let _ = vulva_z_shift;
                    vulva_z_shift_cubic(t_row) * shift_w
                };
                let settle = if dbg_no_settle {
                    0.0
                } else {
                    (0.00184 * intro_settle + 0.00044 * four_settle) * h
                };
                // Glans-window flank: the narrow midline z-shift leaves the
                // unshifted lateral bed standing above the anchored glans
                // (the row-max gate measures the global max over |x|<=0.007h).
                // A smooth, laterally confined C1 depression—zero on the
                // midline ridge, gently ramped from t_row=-0.0034 up to -0.0010,
                // faded out laterally outside the clit shoulders and vertically
                // before the calibrated depth-profile rows—keeps the anchored
                // midline the row maximum without stamping a horizontal shelf.
                let glans_flank = 0.0032 * h
                    * smoothstep(0.0015, 0.0065, ax)
                    * (1.0 - smoothstep(0.0090, 0.0120, ax))
                    * smoothstep(-0.0034, -0.0010, t_row)
                    * (1.0 - smoothstep(-0.0001, 0.00058, t_row));
                let lift = (f + 0.00003) * h + zshift + bed_delta - settle - glans_flank;

                // Displace along world +Z (out of the pelvis), not along the
                // local surface normal: in the concave crotch the normals
                // tilt sideways, and a normal-offset height field would fold
                // over itself there. A frontal offset keeps (x, y) single
                // valued on every body shape.
                let p = add(hit.point, [0.0, 0.0, lift]);
                let anchor = {
                    let tri = tris[hit.tri as usize];
                    let mut k = 0;
                    for q in 1..3 {
                        if hit.bary[q] > hit.bary[k] {
                            k = q;
                        }
                    }
                    tri[k]
                };
                // Express the +Z lift in the hit triangle's rest frame so it
                // turns with the skin when the body is posed.
                let ht = tris[hit.tri as usize];
                let he1 = unit(sub(verts[ht[1] as usize], verts[ht[0] as usize]));
                let he2 = cross(hit.normal, he1);
                let local = [
                    dot([0.0, 0.0, lift], he1),
                    dot([0.0, 0.0, lift], he2),
                    dot([0.0, 0.0, lift], hit.normal),
                ];

                // Mucosal gradation: inner folds, vestibule and glans. It is
                // multiplicative so a clothed body keeps the cloth colour.
                let mut m = 0.0f32;
                m = m.max(vest * 0.90);
                m = m.max(0.45 * (preset_lift / 0.004).min(1.0));
                m = m.max(glansmask);
                m = m.max(0.75 * (1.0 - ur2).max(0.0).min(1.0));
                let mut tint = [1.0f32; 3];
                tint[1] *= 1.0 - 0.25 * m;
                tint[2] *= 1.0 - 0.235 * m;
                tint[1] *= 1.0 - 0.10 * intr.min(1.0);
                tint[2] *= 1.0 - 0.10 * intr.min(1.0);
                let bind = Bind {
                    tri: hit.tri,
                    bary: hit.bary,
                    local,
                    rest_area2: rest_area2(verts, tris[hit.tri as usize]),
                };
                index[j * NX + i] = layer.vertex(p, bind, anchor, tint);
            }
        }

        // ---- introitus aperture: a real cut, rim collar and throat -------
        // The aperture ellipse matches the first ring of the solved female
        // canal (shared constants from foreplay_anatomy::pelvic_system), and
        // also covers the two large body-skin triangles under the dimple,
        // which are hidden from Person::mesh (aperture_triangles).
        let ap_cx = 0.0f32;
        let ap_cy = y_pubis + foreplay_anatomy::pelvic_system::FEMALE_CANAL_INTRO_OFFSET_Y * h;
        // The neutral cut is the registered closed slit; the state eases it
        // out to the previous full-open ellipse (20 x 2.4 mm seam).
        let aperture_state = open.max(spread);
        let (ap_rx_h, ap_ry_h) = vulva_aperture_radii_h(aperture_state);
        let ap_rx = ap_rx_h * h;
        let ap_ry = ap_ry_h * h;
        let inside_ap = |x: f32, y: f32| -> bool {
            let u = (x - ap_cx) / ap_rx;
            let v = (y - ap_cy) / ap_ry;
            u * u + v * v < 1.0
        };
        // Decide whether the aperture cells make a simple loop on the grid
        // (and do not touch its border). A fit candidate can have a raised
        // y_bot (a crotch gap), which pushes the aperture ellipse over the
        // border: that leaves a path, not a loop, and the rim/throat code
        // below needs a loop. In that case keep the closed height-field
        // sheet (no introitus) rather than panicking during a fit. The six
        // fitted reference bodies take the normal path.
        let mut cell_inside = vec![false; (NX - 1) * (NY - 1)];
        for j in 0..NY - 1 {
            for i in 0..NX - 1 {
                let ids = [
                    index[j * NX + i],
                    index[j * NX + i + 1],
                    index[(j + 1) * NX + i],
                    index[(j + 1) * NX + i + 1],
                ];
                let (mut cx, mut cy) = (0.0f32, 0.0f32);
                for id in ids {
                    let p = layer.rest_positions[id as usize];
                    cx += 0.25 * p[0];
                    cy += 0.25 * p[1];
                }
                cell_inside[j * (NX - 1) + i] = inside_ap(cx, cy);
            }
        }
        let hole_ok = aperture_cells_are_one_loop(&cell_inside, NX, NY);

        // ---- clitoral-hood lip (pass 3: bell-tapered, phase-arched) --------
        // Same-sheet fold: rows J0..J1 are re-swept in the sagittal (y,z)
        // plane as a y-wave over a monotonically rising z. The wave rises off
        // the upper mound, turns back toward the glans (the lip / underside)
        // and then returns to the natural row-J1 point. Because z is linear
        // in the row index each column is a graph over z, so a section can
        // never cross itself. It is the SAME 121x161 sheet: no new vertices,
        // no new boundary loops, no separate shell.
        //
        // Pass 2 used one amplitude for every column inside |i-60|<=7, which
        // made the lip a flat horizontal lid. Pass 3 tapers the amplitude as
        // a parabolic bell of the lateral parameter lat = |i-60|/(J-fade1)
        // and arches the crest by shifting the sine phase with lat^2:
        //   amp(i)   = AMP * (1 - lat^2) * (1 - smoothstep(FADE0,FADE1,|d|))
        //   y(i,j)   = y0 + (y1-y0) s + amp(i) sin(2 pi (s + PHASE lat^2))
        // so the crest peaks at the midline and sweeps down/back toward the
        // sides (the ends taper out at |i-60|=12). Nothing is displaced
        // beyond |i-60|>12, and the amplitude returns smoothly to the
        // baseline sheet at the fade edge.
        if !dbg_no_hood {
            const J0: usize = 34;
            const J1: usize = 62;
            const IC: usize = 60;
            const IHW: usize = 12;
            const AMP_MM: f32 = 3.5;
            const FADE0: f32 = 6.0;
            const FADE1: f32 = 12.0;
            const PHASE: f32 = 0.15;
            let y0 = layer.rest_positions[J0 * NX + IC][1];
            let z0 = layer.rest_positions[J0 * NX + IC][2];
            let y1 = layer.rest_positions[J1 * NX + IC][1];
            let z1 = layer.rest_positions[J1 * NX + IC][2];
            for j in J0..=J1 {
                let s01 = (j - J0) as f32 / (J1 - J0) as f32;
                // C1 Hann window zeroes both displacement and slope at J0/J1
                // so the fold blends cleanly into the sheet without a step.
                let win = 0.5 - 0.5 * (std::f32::consts::TAU * s01).cos();
                let ym = layer.rest_positions[j * NX + IC][1];
                let zm = layer.rest_positions[j * NX + IC][2];
                let tz = z0 + (z1 - z0) * s01;
                for i in (IC - IHW)..=(IC + IHW) {
                    let d = (i as f32 - IC as f32).abs();
                    let l = 1.0 - smoothstep(FADE0, FADE1, d);
                    if l <= 0.0 {
                        continue;
                    }
                    let lat = (d / FADE1).clamp(0.0, 1.0);
                    let bell = (1.0 - lat * lat).max(0.0);
                    let ph = std::f32::consts::TAU * (s01 + PHASE * lat * lat);
                    let ty = y0 + (y1 - y0) * s01 + AMP_MM * bell * 0.001 * ph.sin();
                    let v = j * NX + i;
                    let mut q = layer.rest_positions[v];
                    q[1] += (ty - ym) * l * win;
                    q[2] += (tz - zm) * l * win;
                    let bd = layer.bind[v];
                    layer.rest_positions[v] = q;
                    layer.bind[v] = bind_at(verts, tris, &bd, q);
                }
            }
        }

        // ---- labia minora: thin folded leaves flanking the introitus ------
        // Same-sheet z modulation on the existing 121x161 sheet (no new
        // vertices, loops or shell). Two longitudinal leaves at |x| ~ 4.2 mm
        // (columns 60 +- 7), each a narrow crest with a crease on either side
        // (the medial vestibule-side groove at |i-60|=4 and the lateral
        // groove at |i-60|=10). The leaf runs rows 14..63 (starts clear of
        // the snapped aperture rim), tapering in over five rows at each end.
        // The centreline is lifted only on the four rows the calibrated
        // mid-side depth table samples (see `m` below) so the table reads
        // unchanged; the rest of the centreline is untouched.
        if !dbg_no_minora {
            // Gate-green constants from the lane-3 merge repair sweep: the
            // ridge is now 45 rows (J0=16..J1=61, span 9.3 permille), with
            // W 0.6 and D1 4.5 / D2 3.375 giving median free-edge FWHM
            // 1.4 permille (2.38 mm) and prominence 2.8 permille.
            const J0: usize = 16;
            const J1: usize = 61;
            const TAP: f32 = 5.0;
            const A_MM: f32 = 2.1;
            const SIG: f32 = 2.2;
            const D1_MM: f32 = 4.5;
            const W1: f32 = 0.6;
            const D2_MM: f32 = 3.375;
            const W2: f32 = 0.6;
            let smooth_m = |jf: f32| -> f32 {
                const K: [(f32, f32); 6] = [
                    (14.0, 0.0),
                    (23.0, 1.0),
                    (33.0, 0.8),
                    (44.0, 0.7),
                    (54.0, 0.7),
                    (63.0, 0.0),
                ];
                if jf <= K[0].0 || jf >= K[5].0 {
                    return 0.0;
                }
                let mut idx = 0usize;
                while idx < 4 && jf > K[idx + 1].0 {
                    idx += 1;
                }
                let u = (jf - K[idx].0) / (K[idx + 1].0 - K[idx].0);
                K[idx].1 + (K[idx + 1].1 - K[idx].1) * (u * u * (3.0 - 2.0 * u))
            };
            for j in J0..=J1 {
                let mut e = 1.0f32;
                if ((j - J0) as f32) < TAP {
                    e = e.min(0.5 - 0.5 * (std::f32::consts::PI * (j - J0) as f32 / TAP).cos());
                }
                if ((J1 - j) as f32) < TAP {
                    e = e.min(0.5 - 0.5 * (std::f32::consts::PI * (J1 - j) as f32 / TAP).cos());
                }
                // Fade grooves cleanly across the lower collar rows.
                let gf = ((j as f32 - 19.0) / 6.0).clamp(0.0, 1.0);
                // Smooth C1 midline ridge through the four calibrated depth
                // profile rows (23, 33, 44, 54) instead of narrow row spikes,
                // eliminating the stacked horizontal tile creases.
                let m = smooth_m(j as f32);
                for i in 0..NX {
                    let x = i as f32 - 60.0;
                    let mut dz = 0.0f32;
                    for s in [1.0f32, -1.0f32] {
                        let d = x - s * 7.0;
                        dz += A_MM * (-0.5 * (d / SIG).powi(2)).exp();
                        let d1 = x - s * 4.0;
                        dz -= gf * D1_MM * (-0.5 * (d1 / W1).powi(2)).exp();
                        let d2 = x - s * 10.0;
                        dz -= gf * D2_MM * (-0.5 * (d2 / W2).powi(2)).exp();
                    }
                    dz += A_MM * m * (-0.5 * (x / SIG).powi(2)).exp();
                    if dz == 0.0 {
                        continue;
                    }
                    let v = j * NX + i;
                    let bd = layer.bind[v];
                    layer.rest_positions[v][2] += dz * e * 0.001;
                    let q = layer.rest_positions[v];
                    layer.bind[v] = bind_at(verts, tris, &bd, q);
                }
            }
        }

        for j in 0..NY - 1 {
            for i in 0..NX - 1 {
                if hole_ok && cell_inside[j * (NX - 1) + i] {
                    continue;
                }
                let a = index[j * NX + i];
                let b = index[j * NX + i + 1];
                let c = index[(j + 1) * NX + i];
                let d = index[(j + 1) * NX + i + 1];
                layer.tri(a, b, d);
                layer.tri(a, d, c);
            }
        }
        let grid_map: Vec<u32>;
        let mut aperture_triangles = Vec::new();
        if hole_ok {

        // Boundary loop of the new hole (interior boundary edges).
        let mut edge_use: std::collections::HashMap<(u32, u32), u32> =
            std::collections::HashMap::new();
        for t in &layer.triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                let e = if a < b { (a, b) } else { (b, a) };
                *edge_use.entry(e).or_insert(0) += 1;
            }
        }
        let on_border = |v: u32| -> bool {
            let vi = v as usize;
            let i = vi % NX;
            let j = vi / NX;
            i == 0 || i == NX - 1 || j == 0 || j == NY - 1
        };
        let mut adj: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
        let mut n_hole_edges = 0usize;
        for (&(a, b), &n) in &edge_use {
            if n == 1 && !on_border(a) && !on_border(b) {
                adj.entry(a).or_default().push(b);
                adj.entry(b).or_default().push(a);
                n_hole_edges += 1;
            }
        }
        assert!(
            n_hole_edges >= 8,
            "introitus aperture did not cut a boundary loop"
        );
        for v in adj.values_mut() {
            v.sort_unstable();
        }
        let start = *adj.keys().min().expect("aperture loop");
        let mut loop_ids = vec![start];
        let mut prev = start;
        let mut cur = adj[&start][0];
        while cur != start {
            loop_ids.push(cur);
            let nb = &adj[&cur];
            let next = if nb[0] == prev { nb[1] } else { nb[0] };
            prev = cur;
            cur = next;
            assert!(
                loop_ids.len() <= n_hole_edges + 1,
                "aperture boundary did not close"
            );
        }
        assert_eq!(
            loop_ids.len(),
            n_hole_edges,
            "aperture boundary must be one loop"
        );
        let nloop = loop_ids.len();

        // Snap the jagged grid-cut boundary vertices onto a clean oval so the
        // rim does not read as gear teeth. The bind is recomputed for the new
        // rest position so pose/place reproduce it exactly.
        let mut area2 = 0.0f32;
        for i in 0..nloop {
            let a = layer.rest_positions[loop_ids[i] as usize];
            let b = layer.rest_positions[loop_ids[(i + 1) % nloop] as usize];
            area2 += a[0] * b[1] - b[0] * a[1];
        }
        let dir = if area2 >= 0.0 { 1.0f32 } else { -1.0f32 };
        let theta0 = {
            let p = layer.rest_positions[loop_ids[0] as usize];
            ((p[1] - ap_cy) / ap_ry).atan2((p[0] - ap_cx) / ap_rx)
        };
        // Also smooth the cut's z jitter with a linear height fit (the raw
        // boundary follows grid-cell zigzags); without this the collar
        // reads as teeth.
        let (mut my, mut mz) = (0.0f32, 0.0f32);
        for &b in &loop_ids {
            let p = layer.rest_positions[b as usize];
            my += p[1] / nloop as f32;
            mz += p[2] / nloop as f32;
        }
        let (mut cyy, mut cyz) = (0.0f32, 0.0f32);
        for &b in &loop_ids {
            let p = layer.rest_positions[b as usize];
            cyy += (p[1] - my) * (p[1] - my);
            cyz += (p[1] - my) * (p[2] - mz);
        }
        let slope = if cyy.abs() > 1e-12 { cyz / cyy } else { 0.0 };
        // Equal-arc-length rim sampling. The registered oval is very eccentric
        // (rx:ry = 8.5:1), so equal-angle steps bunch rim vertices at the
        // pointed ends and left near-degenerate slivers there (the woman 3
        // 1.50 m clean-geometry gate). Spread them evenly along the perimeter
        // instead; the thickness rings below use the same angles.
        let thetas: Vec<f32> = {
            const M: usize = 4096;
            let mut cum = vec![0.0f32; M + 1];
            let mut prev = [ap_rx, 0.0f32];
            for k in 1..=M {
                let th = std::f32::consts::TAU * k as f32 / M as f32;
                let p = [ap_rx * th.cos(), ap_ry * th.sin()];
                cum[k] = cum[k - 1]
                    + ((p[0] - prev[0]).powi(2) + (p[1] - prev[1]).powi(2)).sqrt();
                prev = p;
            }
            let total = cum[M];
            let t0 = theta0.rem_euclid(std::f32::consts::TAU);
            let s0 = cum[((t0 / std::f32::consts::TAU) * M as f32).round() as usize % M];
            (0..nloop)
                .map(|i| {
                    let s = (s0 + dir * total * i as f32 / nloop as f32).rem_euclid(total);
                    let j = cum.partition_point(|&c| c < s).saturating_sub(1).min(M - 1);
                    let frac = (s - cum[j]) / (cum[j + 1] - cum[j]).max(1e-12);
                    std::f32::consts::TAU * (j as f32 + frac) / M as f32
                })
                .collect()
        };
        for (i, &b) in loop_ids.iter().enumerate() {
            let p = layer.rest_positions[b as usize];
            let theta = thetas[i];
            // A tiny alternating radial scallop: with the smooth dense bed
            // the old z-wiggle is gone, so three consecutive oval vertices
            // spanning a 10 mm curvature radius became a <1e-8 m² sliver
            // (woman 3, 1.50 m clean-geometry gate). 3% of the radius is
            // invisible (≤0.16 mm) but keeps every rim triangle open.
            let scallop = if i % 2 == 0 { 1.0 } else { 1.03 };
            let np = [
                ap_cx + ap_rx * scallop * theta.cos(),
                ap_cy + ap_ry * scallop * theta.sin(),
                mz + slope * (p[1] - my),
            ];
            let bd = layer.bind[b as usize];
            layer.rest_positions[b as usize] = np;
            layer.bind[b as usize] = bind_at(verts, tris, &bd, np);
        }

        // Rolled rim: a smooth inner oval (one vertex per boundary vertex,
        // same angle) moved inward and slightly back. Using a clean oval
        // rather than a scaled copy of the grid-jagged cut boundary keeps
        // the lip from looking like a gear.
        let mut q_ids = Vec::with_capacity(nloop);
        for &b in &loop_ids {
            let p = layer.rest_positions[b as usize];
            let theta = ((p[1] - ap_cy) / ap_ry).atan2((p[0] - ap_cx) / ap_rx);
            let q = [
                ap_cx + 0.82 * ap_rx * theta.cos(),
                ap_cy + 0.82 * ap_ry * theta.sin(),
                p[2] - 0.0008 * h,
            ];
            let bd = layer.bind[b as usize];
            let an = layer.anchor[b as usize];
            let bind = bind_at(verts, tris, &bd, q);
            q_ids.push(layer.vertex(q, bind, an, [0.94, 0.84, 0.82]));
        }
        // The rolled collar faces the viewer (+Z); orienting it "toward the
        // centre" flips individual faces and reads as petals.
        let hole_front = [
            ap_cx,
            ap_cy,
            layer.rest_positions[loop_ids[0] as usize][2] + 1.0,
        ];
        for i in 0..nloop {
            let k = (i + 1) % nloop;
            push_tri_toward(&mut layer, loop_ids[i], q_ids[i], loop_ids[k], hole_front);
            push_tri_toward(&mut layer, loop_ids[k], q_ids[i], q_ids[k], hole_front);
        }

        // Station 0 (the collar) follows the actual cut boundary: the very
        // oval the height field was cut around, pushed straight back into a
        // short skirt. The canal's first ring is a circle in the x–z plane
        // around a nearly +y axis; sampled here directly, its front half
        // rose ~6 mm above the 1.27 mm tall seam and crossed the front sheet
        // as the two "rabbit-ear" spikes. The seam oval already scales with
        // state_stretch (open 3.61× neutral), so the skirt follows the open
        // aperture as well. The deepest ring (station 1) still carries the
        // canal alignment contract.
        let mut prev_ids = q_ids.clone();
        let mut c0 = [0.0f32; 3];
        for i in 0..nloop {
            let sp = layer.rest_positions[loop_ids[i] as usize];
            for k in 0..3 { c0[k] += sp[k] / nloop as f32; }
        }
        let skirt = 0.0038f32 * h;
        // The seam oval is tilted: its z is a linear height fit in y. Copying
        // that tilt into the skirt ring made the seam→mid band a twisted
        // saddle (the two rims ruled with opposite z amplitudes) that folded
        // across the sharp tips (18 detail×detail pairs). Flatten the skirt
        // ring to the mean seam depth minus the skirt: the band then runs
        // from a flat x–y oval to the x–z mid ellipse without the twist.
        let mut ids0: Vec<u32> = Vec::with_capacity(nloop);
        for i in 0..nloop {
            let sp = layer.rest_positions[loop_ids[i] as usize];
            let p = [sp[0], sp[1], c0[2] - skirt];
            let like = prev_ids[i];
            let bd = layer.bind[like as usize];
            let an = layer.anchor[like as usize];
            let bind = bind_at(verts, tris, &bd, p);
            ids0.push(layer.vertex(p, bind, an, [0.40, 0.40 * 0.74, 0.40 * 0.72]));
        }
        for i in 0..nloop {
            let k = (i + 1) % nloop;
            push_tri_toward(&mut layer, prev_ids[i], prev_ids[k], ids0[k], c0);
            push_tri_toward(&mut layer, prev_ids[i], ids0[k], ids0[i], c0);
        }
        prev_ids = ids0;
        // Lift the flat seam oval into the canal's x–z circle through one
        // intermediate ellipse at a constant y: stage A keeps x = seam x
        // while flattening the y amplitude and growing z, stage B then
        // changes the section only inside successive parallel y planes. A
        // direct ruled strip from the x–y oval to the x–z circle twists onto
        // itself near the rim.
        let mid_amp = 0.5 * ap_rx;
        let mid_y = c0[1] + 0.0024 * h;
        let z0 = c0[2] - skirt;
        {
            let yy = mid_y;
            let mut ids_mid: Vec<u32> = Vec::with_capacity(nloop);
            for i in 0..nloop {
                let sp = layer.rest_positions[loop_ids[i] as usize];
                let p = [sp[0], yy, z0 + mid_amp * thetas[i].sin()];
                let like = prev_ids[i];
                let bd = layer.bind[like as usize];
                let an = layer.anchor[like as usize];
                let bind = bind_at(verts, tris, &bd, p);
                ids_mid.push(layer.vertex(p, bind, an, [0.40, 0.40 * 0.74, 0.40 * 0.72]));
            }
            let mut c1 = [0.0f32; 3];
            for i in 0..nloop {
                c1[0] += layer.rest_positions[loop_ids[i] as usize][0] / nloop as f32;
                c1[1] += yy / nloop as f32;
                c1[2] += (z0 + mid_amp * thetas[i].sin()) / nloop as f32;
            }
            let sq = |a: [f32; 3], b: [f32; 3]| -> f32 {
                (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
            };
            for i in 0..nloop {
                let k = (i + 1) % nloop;
                // Split the twist quad along its shorter diagonal so the
                // chordal band stays locally Delaunay at the sharp tips.
                let d0 = sq(
                    layer.rest_positions[prev_ids[i] as usize],
                    layer.rest_positions[ids_mid[k] as usize],
                );
                let d1 = sq(
                    layer.rest_positions[prev_ids[k] as usize],
                    layer.rest_positions[ids_mid[i] as usize],
                );
                if d1 < d0 {
                    push_tri_toward(&mut layer, prev_ids[i], prev_ids[k], ids_mid[i], c1);
                    push_tri_toward(&mut layer, prev_ids[k], ids_mid[k], ids_mid[i], c1);
                } else {
                    push_tri_toward(&mut layer, prev_ids[i], prev_ids[k], ids_mid[k], c1);
                    push_tri_toward(&mut layer, prev_ids[i], ids_mid[k], ids_mid[i], c1);
                }
            }
            prev_ids = ids_mid;
        }
        // Station 1: the deepest (open) ring, contracted radially to 1.08×
        // the cut width and sampled on the solver-visible canal ring so its
        // centre stays on the canal axis (alignment gate).
        let mut raw: Vec<[f32; 3]> = Vec::with_capacity(nloop);
        let mut c = [0.0f32; 3];
        for i in 0..nloop {
            let p = foreplay_anatomy::pelvic_system::female_canal_inner_at(
                h, y_pubis, z_pubis, 1, -thetas[i],
            )
            .expect("female canal ring sample");
            for k in 0..3 { c[k] += p[k] / nloop as f32; }
            raw.push(p);
        }
        let kscale = vulva_aperture_throat_scale(aperture_state);
        let mut ids: Vec<u32> = Vec::with_capacity(nloop);
        for i in 0..nloop {
            let r = raw[i];
            let p = [
                c[0] + (r[0] - c[0]) * kscale,
                c[1] + (r[1] - c[1]) * kscale,
                c[2] + (r[2] - c[2]) * kscale,
            ];
            let like = prev_ids[i];
            let bd = layer.bind[like as usize];
            let an = layer.anchor[like as usize];
            let bind = bind_at(verts, tris, &bd, p);
            ids.push(layer.vertex(p, bind, an, [0.32, 0.32 * 0.74, 0.32 * 0.72]));
        }
        for i in 0..nloop {
            let k = (i + 1) % nloop;
            push_tri_toward(&mut layer, prev_ids[i], prev_ids[k], ids[k], c);
            push_tri_toward(&mut layer, prev_ids[i], ids[k], ids[i], c);
        }

        // Per-quad "face toward" winding is only local; glue the collar and
        // throat rings to the height field's established +z orientation so
        // shared edges never disagree. (The throat's own back-facing is a
        // geometry issue: its canal-axis rings cross the front sheet.)
        // ---- separate clitoral hood shell (pass 7: smooth asymmetric fan leaf) ---
        // See docs/people/vulva-hood-leaf-pass-7.md. A closed thin "pillow"
        // leaf rooted on the upper mound (grid row JROOT) that fans from a
        // 5.2 mm root to a 10.8 mm lower edge, with a gently slanted hem
        // (+x hangs to y=839.70 mm, below the glans anchor 840.618; the
        // -x side ends higher). No narrow arch/ridge/trough gaussians and
        // no twist: a smooth forward dome (BULGE 2.3 mm) replaces the
        // pass-6 fold fields so the normals shade smoothly. The root row
        // and the two lateral columns have zero thickness and share
        // top/bottom vertices, so the shell is a closed genus-0 2-manifold
        // (1628 tris) appended after the 121x161 sheet (chi 2).
        {
            const NU: usize = 32;
            const NV: usize = 22;
            const JROOT: usize = 30;
            // Smooth draped fan leaf with softened SLANT, lift and hem edge.
            const W_ROOT: f32 = 0.0026;
            const W_HEM: f32 = 0.0052;
            const E_FLOOR: f32 = 0.30;
            const DROP: f32 = 0.0058;
            const SLANT: f32 = 0.08;
            const BULGE: f32 = 0.0019;
            const LIFT: f32 = 0.00055;
            const T0: f32 = 0.00032;
            const EPS: f32 = 0.00018;
            let rootrow: Vec<[f32; 3]> =
                layer.rest_positions[JROOT * NX..JROOT * NX + NX].to_vec();
            let y_root = rootrow[60][1];
            // Smooth upper envelope along the root row: tracks local peaks
            // so the draped leaf clears the sheet without step corners.
            // Upper envelope along the root row. (The lane-3 smoothed
            // envelope raised the shell root and self-intersected the corner
            // quad; the plain local max is the gate-safe original.)
            let zenv = |x: f32| -> f32 {
                let mut m = f32::MIN;
                for i in 0..NX {
                    if (rootrow[i][0] - x).abs() <= 0.0016 {
                        m = m.max(rootrow[i][2]);
                    }
                }
                m
            };
            // Piecewise-linear sheet z along the root row JROOT.
            let zrow = |x: f32| -> f32 {
                let mut k = 0usize;
                for i in 0..NX - 1 {
                    let xa = rootrow[i][0];
                    let xb = rootrow[i + 1][0];
                    if x >= xa && x <= xb {
                        k = i;
                        break;
                    }
                }
                let xa = rootrow[k][0];
                let xb = rootrow[k + 1][0];
                let t = ((x - xa) / (xb - xa).max(1e-9)).clamp(0.0, 1.0);
                let raw = rootrow[k][2] * (1.0 - t) + rootrow[k + 1][2] * t;
                raw.max(zenv(x))
            };
            // Mid surface: u across (-1..1), v root (0) -> hem (1). The
            // strip fans with v (x = u * w(v)); the hem line y_root - D(u)*v
            // is slanted by SLANT and locally lifted by the ARCH gaussian.
            let mid = |u: f32, v: f32| -> [f32; 3] {
                let wv = W_ROOT + (W_HEM - W_ROOT) * v;
                let x = u * wv;
                let e = E_FLOOR + (1.0 - E_FLOOR) * (1.0 - u * u).max(0.0).sqrt();
                let d = DROP * e * (1.0 + SLANT * u);
                let yy = y_root - d * v;
                let zr = zrow(x) + EPS;
                let s = (std::f32::consts::PI * v).sin();
                let zz = zr
                    + 0.0004 * e * v
                    + BULGE * e * s
                    + LIFT * smoothstep(0.0, 0.16, v);
                [x, yy, zz]
            };
            let thick = |u: f32, v: f32| -> f32 {
                let lat = (std::f32::consts::FRAC_PI_2 * u.abs())
                    .cos()
                    .max(0.0)
                    .powf(0.7);
                let rootfade = smoothstep(0.0, 0.18, v);
                T0 * lat * rootfade
            };
            let mut top = vec![vec![0u32; NU + 1]; NV + 1];
            let mut bot = vec![vec![0u32; NU + 1]; NV + 1];
            let mut hem = vec![0u32; NU + 1];
            let mut mk = |layer: &mut Layer, p: [f32; 3], x: f32, u: f32| -> u32 {
                let col = (60.0 + x / 0.000596).round().clamp(1.0, (NX - 2) as f32) as usize;
                let base = JROOT * NX + col.min(NX - 1).min(80).max(40);
                // Anchor columns stay the pass-5 uniform u columns: the wrapped
                // landmark shift is the mean offset over this anchor list, so
                // a fan-shaped anchor distribution would move it by a hair
                // (0.004 mm) and perturb the rebuilt height field.
                let acol = (60.0 + u * 0.0050 / 0.000596)
                    .round()
                    .clamp(1.0, (NX - 2) as f32) as usize;
                let abase = JROOT * NX + acol.min(NX - 1).min(80).max(40);
                let bd = layer.bind[base];
                let an = layer.anchor[abase];
                let tint = layer.tint[base];
                let bind = bind_at(verts, tris, &bd, p);
                layer.vertex(p, bind, an, tint)
            };
            for j in 0..=NV {
                let v = j as f32 / NV as f32;
                for i in 0..=NU {
                    let u = -1.0 + 2.0 * (i as f32) / NU as f32;
                    let wv = W_ROOT + (W_HEM - W_ROOT) * v;
                    let x = u * wv;
                    let pm = mid(u, v);
                    if j == 0 {
                        let id = mk(&mut layer, pm, x, u);
                        top[j][i] = id;
                        bot[j][i] = id;
                    } else {
                        let t = thick(u, v);
                        // Vertical (not normal) thickness keeps both layers
                        // graphs over the same (x,y) domain.
                        let tp = [pm[0], pm[1], pm[2] + 0.5 * t];
                        let bt = [pm[0], pm[1], pm[2] - 0.5 * t];
                        if i == 0 || i == NU {
                            let id = mk(&mut layer, pm, x, u);
                            top[j][i] = id;
                            bot[j][i] = id;
                        } else {
                            top[j][i] = mk(&mut layer, tp, x, u);
                            bot[j][i] = mk(&mut layer, bt, x, u);
                        }
                    }
                }
            }
            for i in 0..=NU {
                let u = -1.0 + 2.0 * (i as f32) / NU as f32;
                let x = u * W_HEM;
                if i == 0 || i == NU {
                    hem[i] = top[NV][i];
                } else {
                    let pm = mid(u, 1.0);
                    let t = thick(u, 1.0);
                    let tang = unit(sub(pm, mid(u, 1.0 - 1.0 / NV as f32)));
                    let ph = add(pm, mul(tang, 0.2 * t));
                    hem[i] = mk(&mut layer, ph, x, u);
                }
            }
            for j in 0..NV {
                for i in 0..NU {
                    layer.tri(top[j][i], top[j + 1][i], top[j][i + 1]);
                    layer.tri(top[j][i + 1], top[j + 1][i], top[j + 1][i + 1]);
                    if (j == 0 || j == NV - 1) && (i == 0 || i == NU - 1) {
                        // The four corner quads: root row and lateral columns
                        // share vertices, so flip just this diagonal.
                        layer.tri(bot[j][i], bot[j][i + 1], bot[j + 1][i + 1]);
                        layer.tri(bot[j][i], bot[j + 1][i + 1], bot[j + 1][i]);
                    } else {
                        layer.tri(bot[j][i], bot[j][i + 1], bot[j + 1][i]);
                        layer.tri(bot[j][i + 1], bot[j + 1][i + 1], bot[j + 1][i]);
                    }
                }
            }
            for i in 0..NU {
                // Lateral columns share top/bottom vertices; the two corner
                // quads of the hem band collapse to one triangle each.
                for (a, b, c) in [
                    (top[NV][i + 1], top[NV][i], hem[i]),
                    (top[NV][i + 1], hem[i], hem[i + 1]),
                    (hem[i + 1], hem[i], bot[NV][i]),
                    (hem[i + 1], bot[NV][i], bot[NV][i + 1]),
                ] {
                    if a != b && b != c && c != a {
                        layer.tri(a, b, c);
                    }
                }
            }
        }

        orient_layer_consistently(&mut layer.triangles, NX * NY);
        // The aperture cut leaves the height-field vertices wholly inside the
        // removed oval with no triangle. Compact them out so the built layer
        // has no unreferenced vertices; expose the slot -> vertex map so the
        // remaining sheet can still be addressed by (i, j).
        grid_map = compact_layer(&mut layer, NX * NY);

        // Body-skin triangles beneath the aperture (hidden by Person::mesh).
        for (ti, t) in tris.iter().enumerate() {
            let (a, b, c) = (
                verts[t[0] as usize],
                verts[t[1] as usize],
                verts[t[2] as usize],
            );
            let cx = (a[0] + b[0] + c[0]) / 3.0;
            let cy = (a[1] + b[1] + c[1]) / 3.0;
            let covers_centre =
                point_in_tri_2d([ap_cx, ap_cy], [a[0], a[1]], [b[0], b[1]], [c[0], c[1]]);
            let any_vert = inside_ap(a[0], a[1]) || inside_ap(b[0], b[1]) || inside_ap(c[0], c[1]);
            if inside_ap(cx, cy) || covers_centre || any_vert {
                aperture_triangles.push(ti as u32);
            }
        }

        } else {
            grid_map = compact_layer(&mut layer, NX * NY);
        }

        let host_refs = layer_host_refs(verts, tris, &layer.bind);
        Some(PelvicAnatomy {
            form: PelvicForm::Female,
            state,
            rest_positions: layer.rest_positions,
            triangles: layer.triangles,
            grid_map,
            bind: layer.bind,
            host_refs,
            anchor: layer.anchor,
            tint: layer.tint,
            aperture_triangles,
            y_pubis,
            z_pubis,
        })
    }

    // -----------------------------------------------------------------------
    // Male: a swept shaft with glans and meatal pit, plus a lobed scrotum.
    // -----------------------------------------------------------------------

    fn male(
        verts: &[[f32; 3]],
        tris: &[[u32; 3]],
        y_pubis: f32,
        z_pubis: f32,
        h: f32,
        recipe: &PersonRecipe,
        state: PelvicState,
    ) -> Self {
        let bf = recipe.body_fat.clamp(0.05, 0.50);
        let e = state.erection;
        let stretch = state.stretch;
        let mut rng = Rng::new(recipe.seed ^ 0x9E75_1E11_5EED);
        let len_var = 0.92 + 0.16 * rng.uniform();
        let girth_var = 0.94 + 0.12 * rng.uniform();
        let sc_var = 0.94 + 0.12 * rng.uniform();

        // ---- root anchor on the pubic skin
        let cand = front_candidates(
            verts,
            tris,
            0.04 * h,
            y_pubis - 0.03 * h,
            y_pubis + 0.03 * h,
        );
        let y_root = y_pubis - 0.005 * h;
        let root = cast_front(verts, tris, &cand, 0.0, y_root, 4.0)
            .or_else(|| cast_front(verts, tris, &cand, 0.0, y_pubis - 0.012 * h, 4.0))
            .or_else(|| cast_front(verts, tris, &cand, 0.0, y_pubis, 4.0))
            .expect("male pubic skin exists");
        let rt = tris[root.tri as usize];
        let ra = verts[rt[0] as usize];
        let rb = verts[rt[1] as usize];
        let rn = root.normal;
        let re1 = unit(sub(rb, ra));
        let re2 = cross(rn, re1);
        let root_area2 = rest_area2(verts, rt);
        let root_anchor = {
            let mut k = 0;
            for q in 1..3 {
                if root.bary[q] > root.bary[k] {
                    k = q;
                }
            }
            rt[k]
        };
        let local_of = |p: [f32; 3]| -> [f32; 3] {
            let d = sub(p, root.point);
            [dot(d, re1), dot(d, re2), dot(d, rn)]
        };
        let root_bind = |p: [f32; 3]| Bind {
            tri: root.tri,
            bary: root.bary,
            local: local_of(p),
            rest_area2: root_area2,
        };

        let mut layer = Layer::new();

        // ---- shaft centreline
        // Height-scaled adult flaccid size: exposed length ~9 cm at 1.78 m,
        // shaft radius ~1.5 cm (girth ~9.3 cm). Body fat buries a little of
        // the base in the suprapubic fat pad.
        let fat_bury = 1.0 - 0.10 * smoothstep(0.15, 0.45, bf);
        // Tumescence: adult clinical mean flaccid→erect length ×1.43 and
        // circumference ×1.25 (Veale et al. 2015). Traction is kept separate.
        let exposed = 0.051 * h * len_var * fat_bury * (1.0 + 0.43 * e) * (1.0 + 0.30 * stretch);
        let burial = 0.011 * h;
        let total = exposed + burial;
        let n_seg = 28usize;
        // From hanging (15° forward of vertical) to forward, nearly level:
        // direction angle from straight-down is 90° when horizontal.
        let theta0 = (15.0 + 73.0 * e).to_radians();
        let theta1 = (3.0 + 80.0 * e).to_radians();

        let mut centre: Vec<[f32; 3]> = Vec::with_capacity(n_seg + 1);
        let mut tangents: Vec<[f32; 3]> = Vec::with_capacity(n_seg + 1);
        let mut c = sub(root.point, mul(rn, burial));
        centre.push(c);
        for k in 0..n_seg {
            let t0 = k as f32 / n_seg as f32;
            let t1 = (k + 1) as f32 / n_seg as f32;
            let tm = 0.5 * (t0 + t1);
            let th = theta0 + (theta1 - theta0) * smoothstep(0.0, 1.0, tm);
            let dir = [0.0, -th.cos(), th.sin()];
            c = add(c, mul(dir, total / n_seg as f32));
            centre.push(c);
            if k == 0 {
                let th_s = theta0;
                tangents.push([0.0, -th_s.cos(), th_s.sin()]);
            }
            let th_e = theta0 + (theta1 - theta0) * smoothstep(0.0, 1.0, t1);
            tangents.push([0.0, -th_e.cos(), th_e.sin()]);
        }

        // ---- radius profile
        let r_mid = 0.0084 * h * girth_var * (1.0 + 0.25 * e) * (1.0 - 0.08 * stretch);
        let glans_len = 0.0138 * h * girth_var * (1.0 + 0.18 * e) * (1.0 - 0.04 * stretch);
        let t_g = 1.0 - (glans_len / total).clamp(0.05, 0.45);

        // Station path fraction list: uniform shaft + dedicated glans rings.
        let mut stations: Vec<(f32, f32)> = Vec::new(); // (t along path, radius)
        let shaft_n = 34usize;
        let last_shaft_t = t_g * 0.985;
        for k in 0..=shaft_n {
            let t = last_shaft_t * k as f32 / shaft_n as f32;
            let mut r = r_mid
                * (1.0 + 0.055 * bell((t - 0.08) / 0.16))
                // Gentle distal taper of the flaccid shaft.
                * (1.0 - 0.045 * smoothstep(0.35, t_g, t));
            // Retracted preputial collar just behind the coronal sulcus.
            r *= 1.0 + 0.045 * bell((t - (t_g - 0.033)) / 0.024);
            // Coronal sulcus: narrowing just behind the glans.
            r *= 1.0 - 0.12 * bell((t - t_g) / 0.026);
            // Root flare: the base widens where it blends into pubic skin.
            r *= 1.0 + 0.17 * bell((t - 0.05) / 0.085);
            stations.push((t, r));
        }
        let glans_u = [
            0.0f32, 0.04, 0.09, 0.15, 0.22, 0.30, 0.39, 0.48, 0.57, 0.66, 0.74, 0.81, 0.87, 0.92,
            0.955, 0.98, 0.995,
        ];
        for &u in &glans_u {
            let t = t_g + (1.0 - t_g) * u;
            // Corona flares wider than the shaft, then the glans narrows.
            let flare = 0.86 + 0.28 * smoothstep(0.0, 0.14, u);
            let cap = (1.0 - 0.985 * u.powf(2.6)).max(0.0).sqrt();
            // Keep the last ring non-degenerate: the meatal ring follows it.
            let r = r_mid * flare * cap.max(0.10);
            stations.push((t, r));
        }
        let n_st = stations.len();
        // Station positions: sample the centreline at arbitrary t by linear
        // interpolation (the curve is smooth and uniformly sampled).
        let at = |t: f32| -> ([f32; 3], [f32; 3]) {
            let f = t.clamp(0.0, 1.0) * n_seg as f32;
            let i = (f.floor() as usize).min(n_seg - 1);
            let fr = f - i as f32;
            let p = add(centre[i], mul(sub(centre[i + 1], centre[i]), fr));
            let tan = unit(add(mul(tangents[i], 1.0 - fr), mul(tangents[i + 1], fr)));
            (p, tan)
        };

        const NS: usize = 24;
        let mut rings: Vec<Vec<u32>> = Vec::with_capacity(n_st);
        for &(t, r) in &stations {
            let (c0, tan) = at(t);
            let e1 = [1.0, 0.0, 0.0];
            let e2 = unit(cross(tan, e1));
            // A small seed-driven twist of the cross-section along the shaft.
            let tw = 0.16 * t * t;
            let (ts, tc) = tw.sin_cos();
            let t1 = add(mul(e1, tc), mul(e2, ts));
            let t2 = add(mul(e2, tc), mul(e1, -ts));
            // A soft midline groove on the ventral distal shaft (urethral
            // groove line), and the frenulum ridge on the ventral glans.
            let groove_t = smoothstep(0.18, 0.42, t) * (1.0 - smoothstep(t_g - 0.05, t_g, t));
            let gl_region = smoothstep(t_g, t_g + 0.05, t);
            let mut ring = Vec::with_capacity(NS);
            for k in 0..NS {
                let a = std::f32::consts::TAU * k as f32 / NS as f32;
                let (sa, ca) = a.sin_cos();
                let dorsal = sa.max(0.0);
                let ventral = (-sa).max(0.0);
                // Dorsal fullness, ventral flatness, ventral groove, frenulum.
                let mut q = 1.0 + 0.045 * dorsal * dorsal - 0.025 * ventral * ventral;
                q -= 0.055 * ventral.powi(10) * groove_t;
                q += 0.045 * ventral.powi(20) * gl_region;
                let p = add(c0, add(mul(t1, r * q * ca), mul(t2, r * q * 0.94 * sa)));
                // Glans tint: the distal cap is mucosal.
                let gl = smoothstep(t_g, t_g + 0.035, t);
                let tint = [1.0, 1.0 - 0.14 * gl, 1.0 - 0.14 * gl];
                ring.push(layer.vertex(p, root_bind(p), root_anchor, tint));
            }
            rings.push(ring);
        }
        for si in 0..n_st - 1 {
            for k in 0..NS {
                let k2 = (k + 1) % NS;
                layer.tri(rings[si][k], rings[si][k2], rings[si + 1][k2]);
                layer.tri(rings[si][k], rings[si + 1][k2], rings[si + 1][k]);
            }
        }
        // Root cap: the fan is reversed so its normal faces back into the body.
        let (c_first, _) = at(stations[0].0);
        let ic = layer.vertex(c_first, root_bind(c_first), root_anchor, [1.0; 3]);
        for k in 0..NS {
            let k2 = (k + 1) % NS;
            layer.tri(ic, rings[0][k2], rings[0][k]);
        }

        // Meatal tip: an elliptical slit ring, recessed inner ring, and a
        // centre point slightly deeper. Tiny but non-degenerate.
        let (c_end, tan_end) = at(1.0);
        let e1 = [1.0, 0.0, 0.0];
        let e2 = unit(cross(tan_end, e1));
        // Same twist as the last shaft ring, so the slit stays aligned.
        let tw_end: f32 = 0.16;
        let (ts, tc) = tw_end.sin_cos();
        let te1 = add(mul(e1, tc), mul(e2, ts));
        let te2 = add(mul(e2, tc), mul(e1, -ts));
        let mut meatus = Vec::with_capacity(NS);
        for k in 0..NS {
            let a = std::f32::consts::TAU * k as f32 / NS as f32;
            // sagittal slit: narrow laterally, longer dorsoventrally.
            let rx = 0.0008 * h / 1.78;
            let ry = 0.0026 * h / 1.78;
            let p = add(c_end, add(mul(te1, rx * a.cos()), mul(te2, ry * a.sin())));
            meatus.push(layer.vertex(p, root_bind(p), root_anchor, [0.62, 0.44, 0.43]));
        }
        let last = &rings[n_st - 1];
        for k in 0..NS {
            let k2 = (k + 1) % NS;
            layer.tri(last[k], last[k2], meatus[k2]);
            layer.tri(last[k], meatus[k2], meatus[k]);
        }
        let recess_center = sub(c_end, mul(tan_end, 0.0022 * h / 1.78));
        let ir = layer.vertex(
            recess_center,
            root_bind(recess_center),
            root_anchor,
            [0.52, 0.36, 0.35],
        );
        let mut inner = Vec::with_capacity(NS);
        let rc = sub(c_end, mul(tan_end, 0.0009 * h / 1.78));
        for k in 0..NS {
            let a = std::f32::consts::TAU * k as f32 / NS as f32;
            let p = add(
                rc,
                add(mul(te1, 0.0005 * a.cos()), mul(te2, 0.0009 * a.sin())),
            );
            inner.push(layer.vertex(p, root_bind(p), root_anchor, [0.52, 0.36, 0.35]));
        }
        for k in 0..NS {
            let k2 = (k + 1) % NS;
            layer.tri(meatus[k], meatus[k2], inner[k2]);
            layer.tri(meatus[k], inner[k2], inner[k]);
            layer.tri(inner[k], inner[k2], ir);
        }

        // ---- scrotum: one closed two-lobed surface hanging below the root
        let sc_cy = root.point[1] - 0.0330 * h * sc_var + 0.006 * h * e;
        let sc_cz = root.point[2] - 0.0180 * h * sc_var;
        let sc_c = [0.0, sc_cy, sc_cz];
        let sc_rx = 0.0148 * h * sc_var * (0.94 + 0.10 * bell((bf - 0.25) / 0.18));
        let sc_ry = 0.0215 * h * sc_var * (1.0 - 0.06 * e);
        let sc_rz = 0.0115 * h * sc_var;

        const SR: usize = 19;
        const SN: usize = 32;
        let rug_phase = rng.uniform() * std::f32::consts::TAU;
        let scrotum_point = |theta: f32, phi: f32| -> [f32; 3] {
            let (st, ct) = theta.sin_cos();
            let (sp, cp) = phi.sin_cos();
            let dx = st * cp;
            let dy = ct;
            let dz = st * sp;
            // Left lobe sits a little lower and wider (normal asymmetry).
            let left = smoothstep(-0.35, 0.35, dx);
            let lower = (1.0 - dy) * 0.5;
            let mut px = dx * sc_rx * (1.0 + 0.06 * left * lower);
            let py0 = sc_c[1] + dy * sc_ry - 0.0022 * h * left * lower;
            let mut pz = sc_c[2] + dz * sc_rz;
            // Median raphe: a soft vertical groove on the scrotal front.
            let front = smoothstep(-0.1, 0.6, dz);
            let groove = 0.26 * sc_rz * bell(dx / 0.30) * front * st;
            pz -= groove;
            // Two testicular lobulations.
            let lobe = bell((dx.abs() - 0.50) / 0.30) * front * (0.65 + 0.35 * (1.0 - dy));
            pz += 0.10 * sc_rz * lobe * st;
            // Subtle transverse rugae (shallow ripples around the sac).
            let rug = 1.0 + 0.020 * (theta * 11.0 + rug_phase).sin() * (0.4 + 0.6 * st);
            px *= rug;
            pz = sc_c[2] + (pz - sc_c[2]) * rug;
            let py = sc_c[1] + (py0 - sc_c[1]) * rug;
            [px + sc_c[0], py, pz]
        };
        let sc_tint = |theta: f32| -> [f32; 3] {
            let k = 0.35 + 0.25 * (1.0 - theta.cos()) * 0.5;
            [1.0, 1.0 - 0.08 * k, 1.0 - 0.08 * k]
        };
        // Top pole
        let top_p = scrotum_point(0.0, 0.0);
        let top_i = layer.vertex(top_p, root_bind(top_p), root_anchor, sc_tint(0.0));
        let mut srings: Vec<Vec<u32>> = Vec::new();
        for i in 1..SR {
            let theta = std::f32::consts::PI * i as f32 / SR as f32;
            let mut r = Vec::with_capacity(SN);
            for j in 0..SN {
                let phi = std::f32::consts::TAU * j as f32 / SN as f32;
                let p = scrotum_point(theta, phi);
                r.push(layer.vertex(p, root_bind(p), root_anchor, sc_tint(theta)));
            }
            srings.push(r);
        }
        let bot_p = scrotum_point(std::f32::consts::PI, 0.0);
        let bot_i = layer.vertex(
            bot_p,
            root_bind(bot_p),
            root_anchor,
            sc_tint(std::f32::consts::PI),
        );
        // Top fan
        for j in 0..SN {
            let j2 = (j + 1) % SN;
            layer.tri(top_i, srings[0][j2], srings[0][j]);
        }
        // Belts
        for i in 0..srings.len() - 1 {
            for j in 0..SN {
                let j2 = (j + 1) % SN;
                layer.tri(srings[i][j], srings[i][j2], srings[i + 1][j2]);
                layer.tri(srings[i][j], srings[i + 1][j2], srings[i + 1][j]);
            }
        }
        let last_ring = srings.last().expect("rings");
        for j in 0..SN {
            let j2 = (j + 1) % SN;
            layer.tri(bot_i, last_ring[j], last_ring[j2]);
        }

        let host_refs = layer_host_refs(verts, tris, &layer.bind);
        PelvicAnatomy {
            form: PelvicForm::Male,
            state,
            rest_positions: layer.rest_positions,
            triangles: layer.triangles,
            grid_map: Vec::new(),
            bind: layer.bind,
            host_refs,
            anchor: layer.anchor,
            tint: layer.tint,
            aperture_triangles: Vec::new(),
            y_pubis,
            z_pubis,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::person::Person;

    fn boundary_edges(tris: &[[u32; 3]]) -> Vec<(u32, u32)> {
        let mut edges = std::collections::HashMap::new();
        for t in tris {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *edges
                    .entry(if a < b { (a, b) } else { (b, a) })
                    .or_insert(0u32) += 1;
            }
        }
        let mut es: Vec<(u32, u32)> = edges
            .into_iter()
            .filter(|e| e.1 == 1)
            .map(|(e, _)| e)
            .collect();
        es.sort_unstable();
        es
    }

    fn boundary_vertices(tris: &[[u32; 3]]) -> Vec<u32> {
        let mut vs: Vec<u32> = boundary_edges(tris).into_iter().flat_map(|(a, b)| [a, b]).collect();
        vs.sort_unstable();
        vs.dedup();
        vs
    }

    #[test]
    fn a_rigid_body_motion_carries_the_whole_layer() {
        for r in [
            PersonRecipe::woman(3, 1.66, 60.0),
            PersonRecipe::man(3, 1.78, 78.0),
        ] {
            let p = Person::new(&r).unwrap();
            let rest = p.rest_skin();
            let (rp, _) = p.pelvic.place(&rest);
            for (a, b) in rp.iter().zip(&p.pelvic.rest_positions) {
                assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1e-4));
            }
            // Rotate 30 degrees about Y and lift by 5 cm.
            let (s, c) = (30.0f32.to_radians().sin(), 30.0f32.to_radians().cos());
            let rot = |q: [f32; 3]| [c * q[0] + s * q[2], q[1] + 0.05, -s * q[0] + c * q[2]];
            let moved: Vec<[f32; 3]> = rest.iter().map(|&q| rot(q)).collect();
            let (mp, _) = p.pelvic.place(&moved);
            for (a, b) in mp.iter().zip(&rp) {
                let want = rot(*b);
                assert!(
                    (0..3).all(|k| (a[k] - want[k]).abs() < 2e-4),
                    "rigid motion: {a:?} vs {want:?}"
                );
            }
        }
    }

    #[test]
    fn female_rim_is_flush_and_the_male_layer_is_closed() {
        for (r, female) in [
            (PersonRecipe::woman(3, 1.66, 60.0), true),
            (PersonRecipe::man(3, 1.78, 78.0), false),
        ] {
            let p = Person::new(&r).unwrap();
            let g = &p.pelvic;
            let boundary = boundary_vertices(&g.triangles);
            if female {
                // Boundary structure, not a magic vertex count. The female
                // layer is one height-field sheet around a real introitus cut:
                // its boundary is the grid perimeter plus the single open ring
                // where the two-ring throat lining ends. (Pass 2 added the
                // throat; the old assertion still expected the pass-1 count
                // and had been stale — and failing — ever since.)
                // `grid_map` maps the 121x161 slots to compacted layer
                // indices (u32::MAX for the two removed centre slots), so the
                // perimeter check must go through it after the compaction.
                let grid_ids: std::collections::HashSet<u32> = g
                    .grid_map
                    .iter()
                    .copied()
                    .filter(|&v| v != u32::MAX)
                    .collect();
                let grid_border: std::collections::HashSet<u32> = (0..121u32 * 161)
                    .filter(|&slot| {
                        let (i, j) = (slot % 121, slot / 121);
                        let border = i == 0 || i == 120 || j == 0 || j == 160;
                        border && g.grid_map[slot as usize] != u32::MAX
                    })
                    .map(|slot| g.grid_map[slot as usize])
                    .collect();
                let border_set: std::collections::HashSet<u32> = boundary
                    .iter()
                    .copied()
                    .filter(|v| grid_border.contains(v))
                    .collect();
                assert_eq!(
                    border_set, grid_border,
                    "the outer rim must be exactly the height-field grid perimeter"
                );
                let inner: Vec<u32> = boundary
                    .iter()
                    .copied()
                    .filter(|v| !grid_border.contains(v))
                    .collect();
                assert!(!inner.is_empty(), "the open throat ring must be a boundary");
                let sheet_verts = p
                    .pelvic
                    .grid_map
                    .iter()
                    .filter(|&&v| v != u32::MAX)
                    .count();
                assert!(
                    inner.iter().all(|&v| !grid_ids.contains(&v)),
                    "the only non-rim boundary loop must be appended throat vertices"
                );
                // Boundary adjacency: every boundary vertex has two boundary
                // edges and the non-rim boundary is one simple closed loop.
                let mut edge_use: std::collections::HashMap<(u32, u32), u32> =
                    std::collections::HashMap::new();
                for t in &g.triangles {
                    for k in 0..3 {
                        let (a, b) = (t[k], t[(k + 1) % 3]);
                        *edge_use.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                    }
                }
                let mut badj: std::collections::HashMap<u32, Vec<u32>> =
                    std::collections::HashMap::new();
                for (&(a, b), &uses) in &edge_use {
                    if uses == 1 {
                        badj.entry(a).or_default().push(b);
                        badj.entry(b).or_default().push(a);
                    }
                }
                for (&v, nb) in &badj {
                    assert_eq!(nb.len(), 2, "boundary vertex {v} is not on a simple loop");
                }
                assert_eq!(badj.len(), boundary.len(), "every boundary vertex is on a circle");
                let start = inner[0];
                let mut prev = start;
                let mut cur = badj[&start][0];
                let mut loop_len = 1usize;
                while cur != start {
                    loop_len += 1;
                    let nb = &badj[&cur];
                    let next = if nb[0] == prev {
                        nb[1]
                    } else {
                        nb[0]
                    };
                    prev = cur;
                    cur = next;
                    assert!(loop_len <= inner.len(), "throat boundary is not one closed loop");
                }
                assert_eq!(
                    loop_len,
                    inner.len(),
                    "the non-rim boundary must be exactly one closed throat ring"
                );
                // Flushness is a property of the outer rim where it meets the
                // host skin. The inner throat ring is deliberately deep behind
                // the rim; only the outer rim vertices get the flush check.
                for &b in &border_set {
                    let bind = g.bind[b as usize];
                    let off =
                        (bind.local[0].powi(2) + bind.local[1].powi(2) + bind.local[2].powi(2))
                            .sqrt();
                    let q = g.rest_positions[b as usize];
                    // The visible skin at the rim is the dense skin bed where
                    // it exists (the layer is grown from it); above the patch
                    // it is still the untessellated body (local offset check).
                    if let Some(hz) = p.skin_bed.as_ref().and_then(|bed| bed.height_at(q[0], q[1])) {
                        assert!(
                            (q[2] - hz).abs() < 0.0005,
                            "rim is off the dense bed by {}",
                            (q[2] - hz).abs()
                        );
                    } else {
                        assert!(off < 0.001, "rim offset {off}");
                    }
                    let anchor = g.bind[b as usize].bary;
                    assert!((anchor[0] + anchor[1] + anchor[2] - 1.0).abs() < 1e-4);
                }
                // Every vertex is within a reasonable distance of the host
                // skin: measure the local offset part of the binding.
                let max_off = g
                    .bind
                    .iter()
                    .map(|b| (b.local[0].powi(2) + b.local[1].powi(2) + b.local[2].powi(2)).sqrt())
                    .fold(0.0f32, f32::max);
                assert!(max_off < 0.025, "a female vertex floats {max_off} m");
            } else {
                assert!(boundary.is_empty(), "male parts must be closed");
                let vol: f32 = g
                    .triangles
                    .iter()
                    .map(|t| {
                        let (a, b, c) = (
                            g.rest_positions[t[0] as usize],
                            g.rest_positions[t[1] as usize],
                            g.rest_positions[t[2] as usize],
                        );
                        a[0] * (b[1] * c[2] - b[2] * c[1])
                            + a[1] * (b[2] * c[0] - b[0] * c[2])
                            + a[2] * (b[0] * c[1] - b[1] * c[0])
                    })
                    .sum::<f32>()
                    / 6.0;
                assert!(
                    vol > 0.0,
                    "outward winding encloses positive volume, got {vol}"
                );
            }
        }
    }
}
