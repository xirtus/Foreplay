// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Wave 3 (`soma-jepa-living-persona-2036`) facial tissue dynamics & biophysical
//! optics for `foreplay-persona` (`LIFELIKE`) faces:
//!
//! 1. **3D Regularized Kelvinlets** (de Goes & James, 2017) for volume-preserving
//!    elastic `Grab`, `Scale`, and `Pinch` sculpting and cheek/jowl recoil.
//! 2. **Metric-Tensor 2D Cauchy-Green Surface Strain Solver** (`C = (Dm^-1)^T G_posed Dm^-1`)
//!    over a sparse facial ROI with precomputed corner weights, zero-allocation
//!    `solve_into`, micro-buckling emboss, and anatomical wrinkle region summary
//!    mapping directly to [`crate::face_space::FaceParams`].
//! 3. **Viscoelastic Cheek & Jowl Secondary Dynamics** with unconditionally
//!    stable backward-Euler substepping (`7.5 Hz`, `zeta = 0.48`, `1/120 s` max
//!    substep) and Kelvinlet head coupling.
//! 4. **8-Band CIE 1931 x D65 Beer-Lambert Biophysical Skin Chromophores**,
//!    Christensen-Burley normalized subsurface diffusion, and ocular cornea
//!    Schlick Fresnel (`IOR = 1.336`).

#![forbid(unsafe_code)]

use std::f32::consts::{PI, TAU};

use bevy_math::{Vec3, vec3};

use crate::face_space::FaceParams;

// ============================================================================
// Shared Numeric Guards & Constants
// ============================================================================

/// Minimum allowed Kelvinlet regularization radius (meters).
const MIN_EPS: f32 = 1e-4;
/// Minimum allowed elastic shear modulus (Pa).
const MIN_SHEAR_MODULUS: f32 = 1.0;
/// Maximum allowed Poisson's ratio (clamped strictly below the 0.5 pole).
const MAX_POISSON: f32 = 0.49;
/// Minimum squared doubled triangle area (`(2 * area)^2 >= 4e-24`).
const MIN_DET_G: f32 = 4e-24;
/// Maximum substep duration (seconds) for viscoelastic secondary dynamics.
const MAX_DYNAMICS_SUBSTEP_S: f32 = 1.0 / 120.0;
/// Maximum total `dt_s` processed in a single `step` call to guard against stalls.
const MAX_STEP_DT_S: f32 = 0.5;
/// Minimum safe radius (meters) used to keep Burley `R(r)` finite at the origin.
const MIN_BURLEY_RADIUS_M: f32 = 1e-4;

/// Number of spectral sampling bands across the visible spectrum.
pub const SPECTRAL_BANDS: usize = 8;

/// Visible-spectrum wavelengths (nm) hitting the exact `HbO2` (542, 577 nm) and
/// deoxy-`Hb` (555 nm) Q-band peaks while resolving melanin slope and carotene blue absorption.
pub const SPECTRAL_WAVELENGTHS_NM: [f32; SPECTRAL_BANDS] = [
    430.0, 470.0, 510.0, 542.0, 555.0, 577.0, 620.0, 670.0,
];

/// Refractive index of the human ocular cornea (Gullstrand model).
pub const CORNEA_IOR: f32 = 1.336;

/// Normal-incidence Schlick Fresnel base reflectance `F0` for [`CORNEA_IOR`]:
/// `((1.336 - 1.0) / (1.336 + 1.0))^2 ≈ 0.020688685` (`~0.02069`).
pub const CORNEA_F0: f32 = ((CORNEA_IOR - 1.0) / (CORNEA_IOR + 1.0))
    * ((CORNEA_IOR - 1.0) / (CORNEA_IOR + 1.0));

/// Effective searchlight scaling factor converting true mean free path (`mfp_m`)
/// into Burley's diffuse distance parameter `d = mfp / 3.5` (Christensen & Burley 2015).
pub const BURLEY_SEARCHLIGHT_SCALE: f32 = 3.5;

/// CIE 1931 2-deg * D65 quadrature matrix mapping 8-band spectral reflectance
/// directly to linear sRGB (IEC 61966-2-1), normalized so flat `1.0` maps to `[1.0, 1.0, 1.0]`.
const SPECTRAL_TO_LINEAR_RGB: [[f32; SPECTRAL_BANDS]; 3] = [
    // R
    [
        0.04953, -0.07949, -0.29561, -0.09217, 0.02883, 0.44957, 0.85624, 0.08310,
    ],
    // G
    [
        -0.05586, 0.01399, 0.33588, 0.32134, 0.21912, 0.22875, -0.05372, -0.00943,
    ],
    // B
    [
        0.45228, 0.62798, 0.02905, -0.03418, -0.02698, -0.03725, -0.01056, -0.00050,
    ],
];

/// Calibrated dimensionless optical densities at [`SPECTRAL_WAVELENGTHS_NM`].
const EUMELANIN_SIGMA: [f32; SPECTRAL_BANDS] = [
    2.5750, 2.1079, 1.7541, 1.5296, 1.4502, 1.3287, 1.1303, 0.9493,
];

/// Pheomelanin steeper blue-to-red falloff yielding warm peach/golden undertones.
const PHEOMELANIN_SIGMA: [f32; SPECTRAL_BANDS] = [
    1.1296, 0.8164, 0.6060, 0.4853, 0.4451, 0.3862, 0.2971, 0.2238,
];

/// Oxy-hemoglobin (`HbO2`): classic twin Q-band peaks at 542 nm & 577 nm, minimal red absorption.
const HBO2_SIGMA: [f32; SPECTRAL_BANDS] = [0.62, 0.26, 0.22, 0.88, 0.56, 0.92, 0.05, 0.02];

/// Deoxy-hemoglobin (`Hb`): broad single Q-band at 555 nm and stronger red absorption.
const HB_SIGMA: [f32; SPECTRAL_BANDS] = [0.58, 0.28, 0.28, 0.62, 0.94, 0.60, 0.34, 0.24];

/// Beta-carotene: blue/violet absorption peaking around 450–480 nm.
const CAROTENE_SIGMA: [f32; SPECTRAL_BANDS] = [0.62, 0.92, 0.30, 0.04, 0.01, 0.00, 0.00, 0.00];

/// Dermal water and baseline tissue scattering absorption.
const BASELINE_WATER_SIGMA: [f32; SPECTRAL_BANDS] =
    [0.08, 0.06, 0.06, 0.05, 0.05, 0.06, 0.08, 0.11];

/// Stratum corneum / neutral keratin diffuse reflectance floor preventing crushed black shadows.
const KERATIN_SURFACE_FLOOR: f32 = 0.018;

/// Dermal collagen baseline scattering reflectance multiplier.
const DERMAL_SCATTER_ALBEDO: f32 = 0.95;

/// Effective dermal hemoglobin optical-path gain.
const DERMAL_BLOOD_GAIN: f32 = 1.40;

#[inline]
fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn sanitize_clamp(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

// ============================================================================
// 1. 3D Regularized Kelvinlets
// ============================================================================

/// Fundamental regularized elastic brush kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KelvinletKind {
    /// Regularized Kelvin point-load solution driven by `force`.
    Grab {
        /// Point load vector (N-equivalent scaled displacement force).
        force: Vec3,
    },
    /// Smooth radially symmetric inward dipole contraction (decays as `1 / r^4`).
    Pinch {
        /// Contraction strength (`> 0` pulls radially inward).
        strength: f32,
    },
    /// Smooth radially symmetric isotropic dilation / bulge (decays as `1 / r^2`).
    Scale {
        /// Dilation strength (`> 0` pushes radially outward).
        strength: f32,
    },
}

/// Parameters for a single 3D regularized Kelvinlet elastic brush.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KelvinletBrush {
    /// World/local center of the brush (meters).
    pub center: Vec3,
    /// Regularization radius `epsilon` (meters); clamped to `>= 1e-4`.
    pub radius: f32,
    /// Elastic shear modulus `mu` (Pa); clamped to `>= 1.0`.
    pub shear_modulus: f32,
    /// Poisson's ratio `nu`; clamped to `0.0..=0.49`.
    pub poisson: f32,
    /// Deformation kernel and load parameters.
    pub kind: KelvinletKind,
}

#[derive(Clone, Copy, Debug)]
struct PreparedKelvinlet {
    center: Vec3,
    eps2: f32,
    a: f32,
    b: f32,
    kind: KelvinletKind,
    valid: bool,
}

impl PreparedKelvinlet {
    #[inline]
    fn from_brush(brush: &KelvinletBrush) -> Self {
        if !brush.center.is_finite() {
            return Self {
                center: Vec3::ZERO,
                eps2: MIN_EPS * MIN_EPS,
                a: 0.0,
                b: 0.0,
                kind: KelvinletKind::Scale { strength: 0.0 },
                valid: false,
            };
        }

        let eps = sanitize_f32(brush.radius, MIN_EPS).max(MIN_EPS);
        let mu = sanitize_f32(brush.shear_modulus, MIN_SHEAR_MODULUS).max(MIN_SHEAR_MODULUS);
        let nu = sanitize_f32(brush.poisson, 0.45).clamp(0.0, MAX_POISSON);

        let a = 1.0 / (4.0 * PI * mu);
        let b = a / (4.0 * (1.0 - nu));
        let kind = match brush.kind {
            KelvinletKind::Grab { force } => {
                if !force.is_finite() {
                    return Self {
                        center: Vec3::ZERO,
                        eps2: eps * eps,
                        a: 0.0,
                        b: 0.0,
                        kind: KelvinletKind::Grab { force: Vec3::ZERO },
                        valid: false,
                    };
                }
                KelvinletKind::Grab { force }
            }
            KelvinletKind::Pinch { strength } => {
                if !strength.is_finite() {
                    return Self {
                        center: Vec3::ZERO,
                        eps2: eps * eps,
                        a: 0.0,
                        b: 0.0,
                        kind: KelvinletKind::Pinch { strength: 0.0 },
                        valid: false,
                    };
                }
                KelvinletKind::Pinch { strength }
            }
            KelvinletKind::Scale { strength } => {
                if !strength.is_finite() {
                    return Self {
                        center: Vec3::ZERO,
                        eps2: eps * eps,
                        a: 0.0,
                        b: 0.0,
                        kind: KelvinletKind::Scale { strength: 0.0 },
                        valid: false,
                    };
                }
                KelvinletKind::Scale { strength }
            }
        };

        Self {
            center: brush.center,
            eps2: eps * eps,
            a,
            b,
            kind,
            valid: true,
        }
    }

    #[inline]
    fn eval(&self, p: Vec3) -> Vec3 {
        if !self.valid || !p.is_finite() {
            return Vec3::ZERO;
        }

        let r = p - self.center;
        let r_eps2 = r.length_squared() + self.eps2;
        if !r_eps2.is_finite() || r_eps2 <= 0.0 {
            return Vec3::ZERO;
        }
        let inv_r_eps = 1.0 / r_eps2.sqrt();
        let inv_r_eps2 = 1.0 / r_eps2;
        let inv_r_eps3 = inv_r_eps * inv_r_eps2;

        let disp = match self.kind {
            KelvinletKind::Grab { force } => {
                // Exact regularized Kelvin fundamental solution (de Goes & James, 2017):
                // u(r) = ((a - b) / r_eps) * f + (b / r_eps^3) * r * (r . f)
                //      + ((a / 2) * eps^2 / r_eps^3) * f
                let f_coeff =
                    (self.a - self.b) * inv_r_eps + 0.5 * self.a * self.eps2 * inv_r_eps3;
                let r_coeff = self.b * r.dot(force) * inv_r_eps3;
                force * f_coeff + r * r_coeff
            }
            KelvinletKind::Scale { strength } => {
                // Regularized radial isotropic dilation:
                // finite and zero at r = 0, decays as 1 / r^2 as r -> infinity.
                let coeff = (self.a - self.b) * strength * inv_r_eps3;
                r * coeff
            }
            KelvinletKind::Pinch { strength } => {
                // Regularized radially symmetric inward dipole contraction:
                // finite and zero at r = 0, pulls inward for strength > 0, decays as 1 / r^4.
                let coeff =
                    -(self.a - self.b) * strength * (3.0 * self.eps2) * inv_r_eps3 * inv_r_eps2;
                r * coeff
            }
        };

        sanitize_vec3(disp)
    }
}

/// Evaluates the 3D displacement produced by a single regularized Kelvinlet at `p`.
///
/// Non-finite inputs return `Vec3::ZERO`.
#[must_use]
#[inline]
pub fn eval_kelvinlet(brush: &KelvinletBrush, p: Vec3) -> Vec3 {
    PreparedKelvinlet::from_brush(brush).eval(p)
}

/// Applies the superposition of `brushes` to `rest_positions`, writing the
/// displaced positions into `out_positions`.
///
/// Performs **zero heap allocations**, handles mismatched slice lengths safely,
/// and copies rest positions verbatim when `brushes` is empty.
pub fn apply_kelvinlets_into(
    brushes: &[KelvinletBrush],
    rest_positions: &[Vec3],
    out_positions: &mut [Vec3],
) {
    let n = rest_positions.len().min(out_positions.len());
    out_positions[..n].copy_from_slice(&rest_positions[..n]);
    if brushes.is_empty() || n == 0 {
        return;
    }

    for brush in brushes {
        let prep = PreparedKelvinlet::from_brush(brush);
        if !prep.valid {
            continue;
        }
        for i in 0..n {
            out_positions[i] += prep.eval(rest_positions[i]);
        }
    }
}

// ============================================================================
// 2. Metric-Tensor 2D Cauchy-Green Surface Strain Solver
// ============================================================================

/// Per-vertex principal surface strain and wrinkle ridge direction.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct StrainSample {
    /// Principal compression magnitude `(1 - sqrt(lambda_min))` clamped to `0..=1`.
    pub compression: f32,
    /// Principal stretch magnitude `(sqrt(lambda_max) - 1)` clamped to `0..=1`.
    pub stretch: f32,
    /// Unit posed 3D direction along which wrinkle ridges run (orthogonal to max compression).
    pub ridge_dir: Vec3,
    /// Smaller eigenvalue of `C = F^T F`.
    pub lambda_min: f32,
    /// Larger eigenvalue of `C = F^T F`.
    pub lambda_max: f32,
}

/// Aggregated anatomical facial wrinkle intensities in `0.0..=1.0`,
/// directly compatible with [`FaceParams`] expression & wrinkle weights.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct DynamicWrinkleSummary {
    /// Nasolabial fold & malar cheek compression (`0.0..=1.0`).
    pub smile_fold: f32,
    /// Horizontal frontalis forehead compression (`0.0..=1.0`).
    pub brow_raise: f32,
    /// Central glabella / corrugator vertical compression (`0.0..=1.0`).
    pub frown: f32,
    /// Lateral canthus / crow's-feet & lower-lid compression (`0.0..=1.0`).
    pub squint: f32,
}

#[derive(Clone, Copy, Debug)]
struct RestTriangle {
    i0: u32,
    i1: u32,
    i2: u32,
    /// Local ROI indices for corners (`u32::MAX` if corner lies outside ROI).
    l0: u32,
    l1: u32,
    l2: u32,
    /// Entries of upper-triangular inverse rest edge matrix `Dm^-1`.
    /// (`dm_inv10` is identically `0.0` because `e1` is aligned with `p1 - p0`.)
    dm_inv00: f32,
    dm_inv01: f32,
    dm_inv11: f32,
    /// Precomputed normalized area weights `area / sum_area(corner)` for each corner.
    w0: f32,
    w1: f32,
    w2: f32,
}

/// Sparse ROI 2D Cauchy-Green surface strain tensor solver.
#[derive(Clone, Debug, Default)]
pub struct SurfaceStrainSolver {
    roi_vertices: Vec<u32>,
    vert_inv_area: Vec<f32>,
    vert_tri_offsets: Vec<u32>,
    vert_tri_indices: Vec<u32>,
    /// Compact hot-loop triangle records (cold rest tangent bases live separately).
    tris: Vec<RestTriangle>,
    rest_bases: Vec<(Vec3, Vec3)>,
    /// Required minimum `posed_positions.len()` for the fast bounds-check-free loop.
    min_posed_len: usize,
}

impl SurfaceStrainSolver {
    /// Builds a sparse strain solver over all non-degenerate triangles touching `roi_vertices`
    /// from a flat triangle index buffer (`3 * num_tris`).
    ///
    /// Returns an empty solver gracefully if inputs are empty or invalid.
    /// Triangles with rest area `< 1e-12` or non-finite vertices are ignored.
    #[must_use]
    pub fn build(rest_positions: &[Vec3], indices: &[u32], roi_vertices: &[u32]) -> Self {
        Self::build_from_tri_iter(
            rest_positions,
            indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]),
            roi_vertices,
        )
    }

    /// Builds a sparse strain solver directly from triangle triples (`&[[u32; 3]]`),
    /// matching [`crate::PersonaShapeSpace::faces`] and [`foreplay_people::Person::triangles`].
    #[must_use]
    pub fn build_from_faces(
        rest_positions: &[Vec3],
        faces: &[[u32; 3]],
        roi_vertices: &[u32],
    ) -> Self {
        Self::build_from_tri_iter(rest_positions, faces.iter().copied(), roi_vertices)
    }

    fn build_from_tri_iter<I>(
        rest_positions: &[Vec3],
        tri_iter: I,
        roi_vertices: &[u32],
    ) -> Self
    where
        I: Iterator<Item = [u32; 3]>,
    {
        let num_verts = rest_positions.len();
        if num_verts == 0 || roi_vertices.is_empty() {
            return Self::default();
        }

        let mut roi: Vec<u32> = roi_vertices
            .iter()
            .copied()
            .filter(|&v| (v as usize) < num_verts)
            .collect();
        if roi.is_empty() {
            return Self::default();
        }
        roi.sort_unstable();
        roi.dedup();

        let mut global_to_local = vec![u32::MAX; num_verts];
        for (local_idx, &global_v) in roi.iter().enumerate() {
            global_to_local[global_v as usize] = local_idx as u32;
        }

        let num_roi = roi.len();
        let mut tris = Vec::new();
        let mut rest_bases = Vec::new();
        let mut min_posed_len = 0_usize;
        let mut vert_area_sum = vec![0.0_f32; num_roi];
        let mut vert_counts = vec![0_u32; num_roi];

        for tri in tri_iter {
            let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= num_verts || u1 >= num_verts || u2 >= num_verts {
                continue;
            }
            let l0 = global_to_local[u0];
            let l1 = global_to_local[u1];
            let l2 = global_to_local[u2];
            if l0 == u32::MAX && l1 == u32::MAX && l2 == u32::MAX {
                continue;
            }

            let p0 = rest_positions[u0];
            let p1 = rest_positions[u1];
            let p2 = rest_positions[u2];
            if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
                continue;
            }

            let d1 = p1 - p0;
            let d2 = p2 - p0;
            let n_rest = d1.cross(d2);
            let area2 = n_rest.length();
            if !area2.is_finite() || area2 < 2e-12 {
                continue;
            }

            let d1_len = d1.length();
            if !d1_len.is_finite() || d1_len <= 0.0 {
                continue;
            }
            let e1 = d1 / d1_len;
            let n_hat = n_rest / area2;
            let e2 = n_hat.cross(e1);

            let dm00 = d1_len;
            let dm01 = d2.dot(e1);
            let dm11 = d2.dot(e2);
            let det = dm00 * dm11;
            if !det.is_finite() || det.abs() < 2e-12 {
                continue;
            }

            let dm_inv00 = 1.0 / dm00;
            let dm_inv01 = -dm01 / det;
            let dm_inv11 = 1.0 / dm11;
            if !dm_inv00.is_finite() || !dm_inv01.is_finite() || !dm_inv11.is_finite() {
                continue;
            }

            let area = 0.5 * area2;
            min_posed_len = min_posed_len.max(u0.max(u1).max(u2) + 1);
            tris.push(RestTriangle {
                i0,
                i1,
                i2,
                l0,
                l1,
                l2,
                dm_inv00,
                dm_inv01,
                dm_inv11,
                w0: area,
                w1: area,
                w2: area,
            });
            rest_bases.push((e1, e2));

            for local in [l0, l1, l2] {
                if local != u32::MAX {
                    let idx = local as usize;
                    vert_area_sum[idx] += area;
                    vert_counts[idx] += 1;
                }
            }
        }

        // Sort triangles by minimum local ROI vertex index to maximize L1 cache
        // locality on both `posed_positions` gathers and `out_samples` scatters.
        let mut order: Vec<usize> = (0..tris.len()).collect();
        order.sort_unstable_by_key(|&k| {
            let t = tris[k];
            (t.l0.min(t.l1).min(t.l2), t.i0)
        });
        let mut sorted_tris = Vec::with_capacity(tris.len());
        let mut sorted_bases = Vec::with_capacity(rest_bases.len());
        for k in order {
            sorted_tris.push(tris[k]);
            sorted_bases.push(rest_bases[k]);
        }
        let mut tris = sorted_tris;
        let rest_bases = sorted_bases;

        // Build compact vertex-to-triangle CSR adjacency.
        let mut vert_tri_offsets = Vec::with_capacity(num_roi + 1);
        let mut cursor = 0_u32;
        for &count in &vert_counts {
            vert_tri_offsets.push(cursor);
            cursor += count;
        }
        vert_tri_offsets.push(cursor);

        let mut vert_tri_indices = vec![0_u32; cursor as usize];
        let mut write_heads = vert_tri_offsets[..num_roi].to_vec();
        for (tri_idx, rt) in tris.iter().enumerate() {
            for local in [rt.l0, rt.l1, rt.l2] {
                if local != u32::MAX {
                    let idx = local as usize;
                    let slot = write_heads[idx] as usize;
                    vert_tri_indices[slot] = tri_idx as u32;
                    write_heads[idx] += 1;
                }
            }
        }

        let vert_inv_area: Vec<f32> = vert_area_sum
            .into_iter()
            .map(|a| if a > 0.0 && a.is_finite() { 1.0 / a } else { 0.0 })
            .collect();

        // Bake normalized corner weights directly into RestTriangle so solve_into
        // avoids per-corner gathers from vert_inv_area.
        for rt in &mut tris {
            if let Some(&inv) = vert_inv_area.get(rt.l0 as usize) {
                rt.w0 *= inv;
            } else {
                rt.w0 = 0.0;
            }
            if let Some(&inv) = vert_inv_area.get(rt.l1 as usize) {
                rt.w1 *= inv;
            } else {
                rt.w1 = 0.0;
            }
            if let Some(&inv) = vert_inv_area.get(rt.l2 as usize) {
                rt.w2 *= inv;
            } else {
                rt.w2 = 0.0;
            }
        }

        Self {
            roi_vertices: roi,
            vert_inv_area,
            vert_tri_offsets,
            vert_tri_indices,
            tris,
            rest_bases,
            min_posed_len,
        }
    }

    /// Number of unique valid vertices tracked in the ROI.
    #[must_use]
    #[inline]
    pub fn roi_vertex_count(&self) -> usize {
        self.roi_vertices.len()
    }

    /// Number of non-degenerate triangles in the ROI.
    #[must_use]
    #[inline]
    pub fn roi_triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Sorted global mesh vertex indices in the ROI.
    #[must_use]
    #[inline]
    pub fn roi_vertices(&self) -> &[u32] {
        &self.roi_vertices
    }

    /// Compact CSR list of ROI triangle indices incident to `local_idx`.
    #[must_use]
    #[inline]
    pub fn incident_triangles(&self, local_idx: usize) -> &[u32] {
        if local_idx + 1 >= self.vert_tri_offsets.len() {
            return &[];
        }
        let start = self.vert_tri_offsets[local_idx] as usize;
        let end = self.vert_tri_offsets[local_idx + 1] as usize;
        &self.vert_tri_indices[start..end]
    }

    /// Rest orthonormal tangent basis `(e1, e2)` for ROI triangle `tri_idx`.
    #[must_use]
    #[inline]
    pub fn roi_triangle_rest_basis(&self, tri_idx: usize) -> Option<(Vec3, Vec3)> {
        self.rest_bases.get(tri_idx).copied()
    }

    /// Computes per-vertex 2D Cauchy-Green surface strain into `out_samples`.
    ///
    /// Performs **zero heap allocations**. Safely clamps output length when
    /// `out_samples.len() < self.roi_vertex_count()`.
    pub fn solve_into(&self, posed_positions: &[Vec3], out_samples: &mut [StrainSample]) {
        let n_roi = self.roi_vertices.len();
        let n_out = out_samples.len().min(n_roi);
        if n_out == 0 {
            return;
        }
        let out = &mut out_samples[..n_out];
        let inv_areas = &self.vert_inv_area[..n_out];

        for i in 0..n_out {
            out[i] = if inv_areas[i] == 0.0 {
                StrainSample {
                    compression: 0.0,
                    stretch: 0.0,
                    ridge_dir: Vec3::ZERO,
                    lambda_min: 1.0,
                    lambda_max: 1.0,
                }
            } else {
                StrainSample::default()
            };
        }

        let fast_pos = posed_positions.len() >= self.min_posed_len;
        let fast_out = n_out == n_roi;
        if fast_pos && fast_out {
            let pos = &posed_positions[..self.min_posed_len];
            for rt in &self.tris {
                let (comp, stretch, ridge, lmin, lmax) = eval_triangle_strain(
                    rt,
                    pos[rt.i0 as usize],
                    pos[rt.i1 as usize],
                    pos[rt.i2 as usize],
                );
                let ridge_w = comp + 1e-4;
                if let Some(dst) = out.get_mut(rt.l0 as usize) {
                    accumulate_strain(dst, rt.w0, comp, stretch, ridge, ridge_w, lmin, lmax);
                }
                if let Some(dst) = out.get_mut(rt.l1 as usize) {
                    accumulate_strain(dst, rt.w1, comp, stretch, ridge, ridge_w, lmin, lmax);
                }
                if let Some(dst) = out.get_mut(rt.l2 as usize) {
                    accumulate_strain(dst, rt.w2, comp, stretch, ridge, ridge_w, lmin, lmax);
                }
            }
        } else {
            let num_verts = posed_positions.len();
            for rt in &self.tris {
                let (u0, u1, u2) = (rt.i0 as usize, rt.i1 as usize, rt.i2 as usize);
                let (comp, stretch, ridge, lmin, lmax) =
                    if u0 < num_verts && u1 < num_verts && u2 < num_verts {
                        eval_triangle_strain(
                            rt,
                            posed_positions[u0],
                            posed_positions[u1],
                            posed_positions[u2],
                        )
                    } else {
                        (0.0, 0.0, Vec3::ZERO, 1.0, 1.0)
                    };

                let ridge_w = comp + 1e-4;
                for (local, w) in [(rt.l0, rt.w0), (rt.l1, rt.w1), (rt.l2, rt.w2)] {
                    if let Some(dst) = out.get_mut(local as usize) {
                        accumulate_strain(dst, w, comp, stretch, ridge, ridge_w, lmin, lmax);
                    }
                }
            }
        }

        for dst in out {
            dst.compression = sanitize_f32(dst.compression, 0.0).clamp(0.0, 1.0);
            dst.stretch = sanitize_f32(dst.stretch, 0.0).clamp(0.0, 1.0);
            dst.lambda_min = sanitize_f32(dst.lambda_min, 1.0).max(0.0);
            dst.lambda_max = sanitize_f32(dst.lambda_max, 1.0).max(dst.lambda_min);
            let r2 = dst.ridge_dir.length_squared();
            dst.ridge_dir = if r2 > 1e-24 && r2.is_finite() {
                dst.ridge_dir * (1.0 / r2.sqrt())
            } else {
                Vec3::ZERO
            };
        }
    }

    /// Summarizes per-vertex facial ROI compression into four normalized anatomical
    /// wrinkle channels (`smile_fold`, `brow_raise`, `frown`, `squint`) in `0.0..=1.0`,
    /// ready to drive [`FaceParams::smile`], [`FaceParams::brow_raise`],
    /// [`FaceParams::frown`], and [`FaceParams::squint`].
    ///
    /// Coordinates are scale-invariant relative to `eye_y - mouth_y`, and front-face
    /// gating automatically rejects occipital/rear-skull vertices. Performs **zero
    /// heap allocations**.
    #[must_use]
    pub fn summarize_wrinkle_regions(
        &self,
        samples: &[StrainSample],
        rest_positions: &[Vec3],
        eye_y: f32,
        brow_y: f32,
        mouth_y: f32,
    ) -> DynamicWrinkleSummary {
        let n = self.roi_vertices.len().min(samples.len());
        if n == 0
            || rest_positions.is_empty()
            || !eye_y.is_finite()
            || !brow_y.is_finite()
            || !mouth_y.is_finite()
        {
            return DynamicWrinkleSummary::default();
        }

        let span = (eye_y - mouth_y).abs().max(1e-3);
        let band_lo = mouth_y.min(eye_y) - 0.5 * span;
        let band_hi = brow_y.max(eye_y) + 1.2 * span;

        // Pass 1: find face symmetry X center and anterior Z extent across ROI.
        let mut sum_x = 0.0_f32;
        let mut count_band = 0_u32;
        let mut front_z = f32::NEG_INFINITY;
        for i in 0..n {
            let v = self.roi_vertices[i] as usize;
            let Some(&p) = rest_positions.get(v) else {
                continue;
            };
            if !p.is_finite() {
                continue;
            }
            if p.y >= band_lo && p.y <= band_hi {
                sum_x += p.x;
                count_band += 1;
                if p.z > front_z {
                    front_z = p.z;
                }
            }
        }
        if count_band == 0 || !front_z.is_finite() {
            return DynamicWrinkleSummary::default();
        }
        let mid_x = sum_x / (count_band as f32);

        // Pass 2: RMS + mean compression accumulation per anatomical wrinkle band.
        #[derive(Default)]
        struct BandAccum {
            sum_c: f32,
            sum_c2: f32,
            count: u32,
        }
        impl BandAccum {
            #[inline]
            fn push(&mut self, comp: f32) {
                self.sum_c += comp;
                self.sum_c2 += comp * comp;
                self.count += 1;
            }

            #[inline]
            fn finish(&self) -> f32 {
                if self.count == 0 {
                    return 0.0;
                }
                let inv_n = 1.0 / (self.count as f32);
                let mean = self.sum_c * inv_n;
                let rms = (self.sum_c2 * inv_n).sqrt();
                // Combine RMS energy and mean compression for smooth 0..=1 wrinkle
                // response without single-triangle seam spikes saturating the range.
                let score = (2.4 * rms + 0.8 * mean).clamp(0.0, 1.0);
                sanitize_clamp(score, 0.0, 1.0, 0.0)
            }
        }

        let mut smile_acc = BandAccum::default();
        let mut brow_acc = BandAccum::default();
        let mut frown_acc = BandAccum::default();
        let mut squint_acc = BandAccum::default();

        let smile_y_lo = mouth_y - 0.15 * span;
        let smile_y_hi = eye_y - 0.12 * span;
        let brow_y_lo = brow_y;
        let brow_y_hi = brow_y + 1.25 * span;
        let frown_y_lo = eye_y + 0.05 * span;
        let frown_y_hi = brow_y + 0.45 * span;
        let squint_y_lo = eye_y - 0.35 * span;
        let squint_y_hi = eye_y + 0.35 * span;

        let front_cut = front_z - 1.35 * span;
        let glabella_z_cut = front_z - 0.95 * span;

        for i in 0..n {
            let v = self.roi_vertices[i] as usize;
            let Some(&p) = rest_positions.get(v) else {
                continue;
            };
            if !p.is_finite() || p.z < front_cut {
                continue;
            }
            let comp = sanitize_clamp(samples[i].compression, 0.0, 1.0, 0.0);
            let ax = (p.x - mid_x).abs();

            // Nasolabial fold & malar cheek compression.
            if p.y >= smile_y_lo && p.y <= smile_y_hi && ax >= 0.18 * span && ax <= 1.35 * span {
                smile_acc.push(comp);
            }
            // Frontalis forehead horizontal wrinkles.
            if p.y >= brow_y_lo && p.y <= brow_y_hi && ax <= 1.25 * span {
                brow_acc.push(comp);
            }
            // Central glabella / corrugator vertical creases.
            if p.y >= frown_y_lo
                && p.y <= frown_y_hi
                && ax <= 0.40 * span
                && p.z >= glabella_z_cut
            {
                frown_acc.push(comp);
            }
            // Lateral canthus crow's-feet & lower-lid squint compression.
            if p.y >= squint_y_lo
                && p.y <= squint_y_hi
                && ax >= 0.55 * span
                && ax <= 1.45 * span
            {
                squint_acc.push(comp);
            }
        }

        DynamicWrinkleSummary {
            smile_fold: smile_acc.finish(),
            brow_raise: brow_acc.finish(),
            frown: frown_acc.finish(),
            squint: squint_acc.finish(),
        }
    }

    /// Embosses subtle geometric wrinkle ridges along vertex normals in the ROI.
    ///
    /// Weighted by `((sample.compression - threshold) / (1.0 - threshold)).clamp(0.0, 1.0)^2`.
    pub fn apply_micro_buckling_into(
        &self,
        samples: &[StrainSample],
        positions: &mut [Vec3],
        normals: &[Vec3],
        amplitude_m: f32,
        frequency_rad_m: f32,
        threshold: f32,
    ) {
        let amp = sanitize_f32(amplitude_m, 0.0);
        let freq = sanitize_f32(frequency_rad_m, 0.0);
        let thresh = sanitize_f32(threshold, 0.0).clamp(0.0, 0.9999);
        if amp == 0.0 || freq == 0.0 {
            return;
        }
        let inv_span = 1.0 / (1.0 - thresh);
        let n_roi = self.roi_vertices.len().min(samples.len());
        let n_pos = positions.len();
        let n_nrm = normals.len();

        for i in 0..n_roi {
            let s = samples[i];
            if !s.compression.is_finite() || !s.ridge_dir.is_finite() {
                continue;
            }
            let t = ((s.compression - thresh) * inv_span).clamp(0.0, 1.0);
            if t <= 0.0 {
                continue;
            }
            let v = self.roi_vertices[i] as usize;
            if v >= n_pos || v >= n_nrm {
                continue;
            }
            let p = positions[v];
            if !p.is_finite() {
                continue;
            }
            let n = normals[v].try_normalize().unwrap_or(Vec3::Y);
            // Oscillate perpendicular to the ridge direction in the local tangent plane.
            let wave_dir = n.cross(s.ridge_dir).try_normalize().unwrap_or(Vec3::X);
            let w = t * t;
            let disp = amp * w * (p.dot(wave_dir) * freq).sin();
            if disp.is_finite() {
                positions[v] = p + n * disp;
            }
        }
    }
}

#[inline(always)]
fn accumulate_strain(
    dst: &mut StrainSample,
    w: f32,
    comp: f32,
    stretch: f32,
    ridge: Vec3,
    ridge_w: f32,
    lmin: f32,
    lmax: f32,
) {
    dst.compression += w * comp;
    dst.stretch += w * stretch;
    dst.lambda_min += w * lmin;
    dst.lambda_max += w * lmax;
    let s = w * ridge_w;
    let rw = if dst.ridge_dir.dot(ridge) < 0.0 {
        -s
    } else {
        s
    };
    dst.ridge_dir += ridge * rw;
}

/// Computes exact 2D Cauchy-Green tensor `C = (Dm^-1)^T * G_posed * Dm^-1`
/// directly from the posed 3D first fundamental form `G_posed = [s1, s2]^T [s1, s2]`,
/// avoiding tangent-frame construction and cross products in the hot loop.
#[inline(always)]
fn eval_triangle_strain(
    rt: &RestTriangle,
    q0: Vec3,
    q1: Vec3,
    q2: Vec3,
) -> (f32, f32, Vec3, f32, f32) {
    let s1 = q1 - q0;
    let s2 = q2 - q0;

    let g00 = s1.dot(s1);
    let g01 = s1.dot(s2);
    let g11 = s2.dot(s2);
    let det_g = g00 * g11 - g01 * g01;
    if !det_g.is_finite() || det_g < MIN_DET_G {
        return (0.0, 0.0, Vec3::ZERO, 1.0, 1.0);
    }

    let m00 = rt.dm_inv00;
    let m01 = rt.dm_inv01;
    let m11 = rt.dm_inv11;

    // A = G_posed * Dm^-1
    let a00 = g00 * m00;
    let a01 = g00 * m01 + g01 * m11;
    let a11 = g01 * m01 + g11 * m11;

    // Symmetric right Cauchy-Green tensor C = (Dm^-1)^T * A
    let c00 = m00 * a00;
    let c01 = m00 * a01;
    let c11 = m01 * a01 + m11 * a11;

    let half_trace = 0.5 * (c00 + c11);
    let half_diff = 0.5 * (c00 - c11);
    let radius = (half_diff * half_diff + c01 * c01).sqrt();
    let lambda_max = (half_trace + radius).max(0.0);
    let lambda_min = (half_trace - radius).max(0.0);

    let sigma_min = lambda_min.sqrt();
    let sigma_max = lambda_max.sqrt();
    let compression = (1.0 - sigma_min).clamp(0.0, 1.0);
    let stretch = (sigma_max - 1.0).clamp(0.0, 1.0);

    // Rest-frame max-stretch eigenvector (vx, vy) of C, pushed forward directly
    // into posed 3D space via F_3d = [s1, s2] * Dm^-1.
    let (vx, vy) = if c01.abs() > 1e-12 {
        if c00 >= c11 {
            (lambda_max - c11, c01)
        } else {
            (c01, lambda_max - c00)
        }
    } else if c00 >= c11 {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };

    let wx = m00 * vx + m01 * vy;
    let wy = m11 * vy;
    let ridge_raw = s1 * wx + s2 * wy;
    let r2 = ridge_raw.length_squared();
    let ridge_dir = if r2 > 1e-24 && r2.is_finite() {
        ridge_raw * (1.0 / r2.sqrt())
    } else {
        Vec3::ZERO
    };
    (compression, stretch, ridge_dir, lambda_min, lambda_max)
}

// ============================================================================
// 3. Viscoelastic Cheek & Jowl Secondary Dynamics
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct Osc3 {
    pos: Vec3,
    vel: Vec3,
}

impl Osc3 {
    #[inline]
    fn reset(&mut self) {
        self.pos = Vec3::ZERO;
        self.vel = Vec3::ZERO;
    }

    #[inline]
    fn step_implicit(
        &mut self,
        h: f32,
        freq_hz: f32,
        damping_ratio: f32,
        accel_ext: Vec3,
        max_disp: f32,
    ) {
        let omega = TAU * freq_hz.max(0.1);
        let k = omega * omega;
        let c = 2.0 * damping_ratio.max(0.0) * omega;
        // Unconditionally stable backward Euler for linear damped harmonic oscillator.
        let denom = 1.0 + c * h + k * h * h;
        let next_vel = (self.vel + (accel_ext - self.pos * k) * h) / denom;
        let next_pos = self.pos + next_vel * h;

        if !next_pos.is_finite() || !next_vel.is_finite() {
            self.reset();
            return;
        }

        self.pos = next_pos;
        self.vel = next_vel;

        let max_d = max_disp.max(0.0);
        if max_d == 0.0 {
            self.reset();
            return;
        }
        let d2 = self.pos.length_squared();
        if d2 > max_d * max_d {
            let d = d2.sqrt();
            let dir = self.pos / d;
            self.pos = dir * max_d;
            let vr = self.vel.dot(dir);
            if vr > 0.0 {
                self.vel -= dir * vr;
            }
        }
    }
}

/// Secondary viscoelastic soft-tissue dynamics for left/right cheeks and submental jowl.
#[derive(Clone, Debug)]
pub struct CheekJiggleDynamics {
    /// Natural undamped frequency in Hz (default `7.5` Hz soft facial tissue).
    pub stiffness_hz: f32,
    /// Damping ratio `zeta` (default `0.48` underdamped viscoelastic recoil).
    pub damping_ratio: f32,
    /// Maximum displacement magnitude clamp in meters (default `0.008 * scale`).
    pub max_disp_m: f32,
    /// Character anatomical scale factor.
    pub scale: f32,
    cheek_l: Osc3,
    cheek_r: Osc3,
    jowl: Osc3,
}

impl Default for CheekJiggleDynamics {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl CheekJiggleDynamics {
    /// Creates a new viscoelastic cheek/jowl oscillator rig at anatomical `scale`.
    #[must_use]
    pub fn new(scale: f32) -> Self {
        let s = sanitize_f32(scale, 1.0).clamp(0.3, 3.0);
        Self {
            stiffness_hz: 7.5,
            damping_ratio: 0.48,
            max_disp_m: 0.008 * s,
            scale: s,
            cheek_l: Osc3::default(),
            cheek_r: Osc3::default(),
            jowl: Osc3::default(),
        }
    }

    /// Resets all oscillator displacements and velocities to zero.
    pub fn reset(&mut self) {
        self.cheek_l.reset();
        self.cheek_r.reset();
        self.jowl.reset();
    }

    /// Advances all three damped harmonic oscillators by `dt_s`.
    ///
    /// Automatically substeps at `<= 1/120 s` and safely handles non-finite inputs.
    pub fn step(&mut self, dt_s: f32, head_accel: Vec3, jaw_vel: f32, smile_vel_lr: [f32; 2]) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        let dt = dt_s.min(MAX_STEP_DT_S);
        let head_a = sanitize_vec3(head_accel);
        let j_vel = sanitize_f32(jaw_vel, 0.0);
        let sl_vel = sanitize_f32(smile_vel_lr[0], 0.0);
        let sr_vel = sanitize_f32(smile_vel_lr[1], 0.0);

        let s = sanitize_f32(self.scale, 1.0).clamp(0.3, 3.0);
        let freq = sanitize_f32(self.stiffness_hz, 7.5).clamp(0.5, 60.0);
        let zeta = sanitize_f32(self.damping_ratio, 0.48).clamp(0.0, 5.0);
        let max_d = sanitize_f32(self.max_disp_m, 0.008 * s).clamp(0.0, 0.05 * s);

        let steps = (dt / MAX_DYNAMICS_SUBSTEP_S).ceil().clamp(1.0, 64.0) as usize;
        let h = dt / (steps as f32);

        // Inertial lag opposes skull acceleration; muscle velocities inject directional impulses.
        let accel_l = -head_a + vec3(0.08, 0.16, 0.06) * (sl_vel * s);
        let accel_r = -head_a + vec3(-0.08, 0.16, 0.06) * (sr_vel * s);
        let accel_jowl = -head_a * 1.15 + vec3(0.0, -0.22, -0.07) * (j_vel * s);

        let jowl_freq = (freq * 0.82).max(0.5);
        let jowl_zeta = (zeta * 0.92).max(0.0);

        for _ in 0..steps {
            self.cheek_l.step_implicit(h, freq, zeta, accel_l, max_d);
            self.cheek_r.step_implicit(h, freq, zeta, accel_r, max_d);
            self.jowl
                .step_implicit(h, jowl_freq, jowl_zeta, accel_jowl, max_d);
        }
    }

    /// Returns current 3D displacements as `(cheek_l, cheek_r, jowl)`.
    #[must_use]
    #[inline]
    pub fn offsets(&self) -> (Vec3, Vec3, Vec3) {
        (self.cheek_l.pos, self.cheek_r.pos, self.jowl.pos)
    }

    /// Converts current secondary offsets into three regularized `Grab` Kelvinlets
    /// anchored at `cheek_l`, `cheek_r`, and `jowl` on any posed `foreplay-persona` head mesh,
    /// calibrated so `eval_kelvinlet(&brush, brush.center) == offset`.
    #[must_use]
    pub fn to_head_kelvinlets(
        &self,
        cheek_l: Vec3,
        cheek_r: Vec3,
        jowl: Vec3,
    ) -> [KelvinletBrush; 3] {
        let s = sanitize_f32(self.scale, 1.0).clamp(0.3, 3.0);
        let mu = 10_000.0;
        let nu = 0.45;
        let a = 1.0 / (4.0 * PI * mu);
        let b = a / (4.0 * (1.0 - nu));
        let center_gain_base = 1.5 * a - b;

        let make_grab = |center: Vec3, radius: f32, offset: Vec3| {
            let eps = radius.max(MIN_EPS);
            let force = sanitize_vec3(offset) * (eps / center_gain_base);
            KelvinletBrush {
                center: sanitize_vec3(center),
                radius: eps,
                shear_modulus: mu,
                poisson: nu,
                kind: KelvinletKind::Grab { force },
            }
        };

        let (dl, dr, dj) = self.offsets();
        [
            make_grab(cheek_l, 0.036 * s, dl),
            make_grab(cheek_r, 0.036 * s, dr),
            make_grab(jowl, 0.032 * s, dj),
        ]
    }
}

// ============================================================================
// 4. 8-Band CIE 1931 x D65 Beer-Lambert Biophysical Skin Chromophores & Burley SSS
// ============================================================================

/// Biophysical skin chromophore concentrations feeding the 8-band Beer-Lambert model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiophysicalChromophores {
    /// Eumelanin concentration (`0.0..=1.5`; Fitzpatrick I ~`0.06` -> VI ~`0.92`).
    pub eumelanin: f32,
    /// Pheomelanin concentration (`0.0..=1.0`; warm red-golden undertone).
    pub pheomelanin: f32,
    /// Dermal blood volume fraction (`0.0..=1.0`; perfusion, default ~`0.22`).
    pub blood_volume: f32,
    /// Oxygen saturation `SpO2` / `HbO2` fraction (`0.0..=1.0`; default ~`0.97`).
    pub oxygen_sat: f32,
    /// Beta-carotene concentration (`0.0..=1.0`; golden/olive undertone, default ~`0.12`).
    pub carotene: f32,
    /// Surface sebum/sweat moisture sheen (`0.0..=1.0`; default ~`0.15`).
    pub water_sheen: f32,
}

impl Default for BiophysicalChromophores {
    fn default() -> Self {
        Self::fitzpatrick(2)
    }
}

impl BiophysicalChromophores {
    /// Returns calibrated chromophore presets for Fitzpatrick skin phototypes I–VI.
    ///
    /// Out-of-range indices are safely clamped to `1..=6`.
    #[must_use]
    pub fn fitzpatrick(type_num: u8) -> Self {
        match type_num.clamp(1, 6) {
            1 => Self {
                eumelanin: 0.06,
                pheomelanin: 0.07,
                blood_volume: 0.21,
                oxygen_sat: 0.97,
                carotene: 0.06,
                water_sheen: 0.14,
            },
            2 => Self {
                eumelanin: 0.14,
                pheomelanin: 0.10,
                blood_volume: 0.22,
                oxygen_sat: 0.97,
                carotene: 0.09,
                water_sheen: 0.15,
            },
            3 => Self {
                eumelanin: 0.26,
                pheomelanin: 0.13,
                blood_volume: 0.22,
                oxygen_sat: 0.97,
                carotene: 0.12,
                water_sheen: 0.15,
            },
            4 => Self {
                eumelanin: 0.42,
                pheomelanin: 0.15,
                blood_volume: 0.22,
                oxygen_sat: 0.97,
                carotene: 0.13,
                water_sheen: 0.16,
            },
            5 => Self {
                eumelanin: 0.64,
                pheomelanin: 0.16,
                blood_volume: 0.21,
                oxygen_sat: 0.97,
                carotene: 0.12,
                water_sheen: 0.17,
            },
            _ => Self {
                eumelanin: 0.92,
                pheomelanin: 0.14,
                blood_volume: 0.20,
                oxygen_sat: 0.97,
                carotene: 0.10,
                water_sheen: 0.18,
            },
        }
    }

    /// Maps `foreplay-persona` [`FaceParams::melanin`] (`0.0..=1.0`) and
    /// [`FaceParams::flush`] (`0.0..=1.0`) smoothly onto biophysical chromophore
    /// concentrations aligned with Fitzpatrick phototypes I–VI.
    #[must_use]
    pub fn from_persona_melanin(melanin: f32, flush: f32) -> Self {
        let m = sanitize_clamp(melanin, 0.0, 1.0, 0.25);
        let fl = sanitize_clamp(flush, 0.0, 1.0, 0.0);

        // Strictly monotone quadratic fit across Fitzpatrick I (0.06) .. VI (0.92).
        let eumelanin = 0.06 + 0.34 * m + 0.52 * m * m;
        let pheomelanin = 0.07 + 0.17 * m - 0.10 * m * m;
        let carotene = 0.06 + 0.14 * m - 0.10 * m * m;
        let blood_volume = 0.16 + 0.26 * fl;
        let water_sheen = 0.14 + 0.04 * m;

        Self {
            eumelanin,
            pheomelanin,
            blood_volume,
            oxygen_sat: 0.97,
            carotene,
            water_sheen,
        }
        .sanitize()
    }

    /// Guards against `NaN`/`inf` and clamps all chromophore concentrations to physical bounds.
    #[must_use]
    pub fn sanitize(self) -> Self {
        Self {
            eumelanin: sanitize_clamp(self.eumelanin, 0.0, 1.5, 0.14),
            pheomelanin: sanitize_clamp(self.pheomelanin, 0.0, 1.0, 0.10),
            blood_volume: sanitize_clamp(self.blood_volume, 0.0, 1.0, 0.22),
            oxygen_sat: sanitize_clamp(self.oxygen_sat, 0.0, 1.0, 0.97),
            carotene: sanitize_clamp(self.carotene, 0.0, 1.0, 0.12),
            water_sheen: sanitize_clamp(self.water_sheen, 0.0, 1.0, 0.15),
        }
    }

    /// Evaluates the 8-band spectral skin reflectance curve via Beer-Lambert absorption
    /// through a double-pass epidermis and perfused dermal scattering layer.
    #[must_use]
    pub fn evaluate_spectrum(&self) -> [f32; SPECTRAL_BANDS] {
        let c = self.sanitize();
        let mut out = [0.0f32; SPECTRAL_BANDS];
        for i in 0..SPECTRAL_BANDS {
            let tau_epi = c.eumelanin * EUMELANIN_SIGMA[i]
                + c.pheomelanin * PHEOMELANIN_SIGMA[i]
                + c.carotene * CAROTENE_SIGMA[i];
            let t_epi = (-tau_epi).exp();

            let hb_eff = c.oxygen_sat * HBO2_SIGMA[i] + (1.0 - c.oxygen_sat) * HB_SIGMA[i];
            let tau_derm = DERMAL_BLOOD_GAIN * c.blood_volume * hb_eff + BASELINE_WATER_SIGMA[i];
            let t_derm = (-tau_derm).exp();

            out[i] = KERATIN_SURFACE_FLOOR + DERMAL_SCATTER_ALBEDO * (t_epi * t_epi) * t_derm;
        }
        out
    }

    /// Integrates the Beer-Lambert spectral reflectance into linear-light sRGB in `[0.01, 0.98]`.
    #[must_use]
    pub fn evaluate_skin_rgb(&self) -> [f32; 3] {
        let spec = self.evaluate_spectrum();
        let mut rgb = [0.0f32; 3];
        for (ch, weights) in SPECTRAL_TO_LINEAR_RGB.iter().enumerate() {
            let mut acc = 0.0f32;
            for i in 0..SPECTRAL_BANDS {
                acc += weights[i] * spec[i];
            }
            rgb[ch] = sanitize_clamp(acc, 0.01, 0.98, 0.5);
        }
        rgb
    }

    /// Modulates chromophore concentrations from live physiological vitals.
    ///
    /// - `flush` in `-1.0..=1.0`: positive values dilate dermal capillaries (raising
    ///   `blood_volume`); negative values blanch/vasoconstrict toward pale skin.
    /// - `spo2` in `0.0..=1.0`: arterial/capillary oxygen saturation (`HbO2` fraction).
    /// - `sweat` in `0.0..=1.0`: raises surface `water_sheen`.
    #[must_use]
    pub fn modulate_from_vitals(&self, flush: f32, spo2: f32, sweat: f32) -> Self {
        let base = self.sanitize();
        let fl = sanitize_clamp(flush, -1.0, 1.0, 0.0);
        let sat = if spo2.is_finite() {
            spo2.clamp(0.0, 1.0)
        } else {
            base.oxygen_sat
        };
        let sw = sanitize_clamp(sweat, 0.0, 1.0, 0.0);

        let blood_volume = if fl >= 0.0 {
            base.blood_volume + (1.0 - base.blood_volume) * (fl * 0.65)
        } else {
            base.blood_volume * (1.0 + fl * 0.72)
        };
        let water_sheen = base.water_sheen + (1.0 - base.water_sheen) * (sw * 0.85);

        Self {
            eumelanin: base.eumelanin,
            pheomelanin: base.pheomelanin,
            blood_volume,
            oxygen_sat: sat,
            carotene: base.carotene,
            water_sheen,
        }
        .sanitize()
    }

    /// Updates [`FaceParams::melanin`] and [`FaceParams::flush`] smoothly from this
    /// biophysical chromophore state while preserving `LIFELIKE` look calibration.
    ///
    /// Round-trips [`Self::from_persona_melanin`] cleanly with zero drift at nominal `SpO2`.
    pub fn apply_to_face_params(&self, params: &mut FaceParams) {
        let c = self.sanitize();
        // Exact analytical inverse of eumelanin(m) = 0.06 + 0.34*m + 0.52*m^2.
        let excess_e = (c.eumelanin - 0.06).max(0.0);
        let disc = (0.34 * 0.34 + 4.0 * 0.52 * excess_e).max(0.0);
        let mapped_melanin = ((-0.34 + disc.sqrt()) / (2.0 * 0.52)).clamp(0.0, 1.0);

        // Exact inverse of blood_volume(flush) = 0.16 + 0.26*flush, gently softened
        // under hypoxic SpO2 so cyanosis doesn't read as warm rosy blush.
        let oxy_warmth = (0.55 + 0.45 * ((c.oxygen_sat - 0.60) / 0.37).clamp(0.0, 1.0))
            .clamp(0.55, 1.0);
        let raw_flush = ((c.blood_volume - 0.16) / 0.26).clamp(0.0, 1.0);
        let mapped_flush = (raw_flush * oxy_warmth).clamp(0.0, 1.0);

        params.melanin = sanitize_clamp(mapped_melanin, 0.0, 1.0, params.melanin.clamp(0.0, 1.0));
        params.flush = sanitize_clamp(mapped_flush, 0.0, 1.0, params.flush.clamp(0.0, 1.0));
    }
}

/// Normalized Burley subsurface diffusion reflectance profile (Christensen & Burley 2015).
///
/// Exact radial form per RGB channel:
/// `R(r) = A * s * (exp(-s * r) + exp(-s * r / 3)) / (8 * PI * r)`
/// where `s = BURLEY_SEARCHLIGHT_SCALE / mfp_m` preserves exact total integral `A`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BurleyDiffusionProfile {
    /// Linear-light diffuse surface reflectance `A`.
    pub albedo_rgb: [f32; 3],
    /// Per-channel scattering mean free path in meters (`[R, G, B]`).
    /// Red scatters farthest (~`3.8 mm`) for natural subsurface ear/cheek/nose glow.
    pub mfp_m: [f32; 3],
}

impl Default for BurleyDiffusionProfile {
    fn default() -> Self {
        Self::from_chromophores(&BiophysicalChromophores::default())
    }
}

impl BurleyDiffusionProfile {
    /// Derives a physically calibrated diffusion profile from skin chromophores.
    ///
    /// Higher melanin attenuates diffuse reflectance `A` and slightly tightens
    /// shallow scatter distances while preserving the crimson-dominated `R > G > B` halo.
    #[must_use]
    pub fn from_chromophores(c: &BiophysicalChromophores) -> Self {
        let s = c.sanitize();
        let albedo_rgb = s.evaluate_skin_rgb();
        let mel_atten = 1.0 - 0.32 * (s.eumelanin / 1.5).clamp(0.0, 1.0);
        let blood_boost = 1.0 + 0.14 * s.blood_volume;
        Self {
            albedo_rgb,
            mfp_m: [
                0.0038 * mel_atten * blood_boost,
                0.0014 * mel_atten,
                0.0007 * mel_atten,
            ],
        }
    }

    /// Evaluates normalized radial diffusion reflectance `R(r)` at distance `radius_m` (meters).
    ///
    /// Safely clamps non-positive, zero, or non-finite radii so output is always finite and `>= 0`.
    #[must_use]
    pub fn eval_rgb(&self, radius_m: f32) -> [f32; 3] {
        let r = if radius_m.is_finite() {
            radius_m.max(MIN_BURLEY_RADIUS_M)
        } else {
            MIN_BURLEY_RADIUS_M
        };
        let denom = 8.0 * PI * r;
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let a = sanitize_clamp(self.albedo_rgb[i], 0.0, 1.0, 0.0);
            let mfp = if self.mfp_m[i].is_finite() && self.mfp_m[i] > 1e-6 {
                self.mfp_m[i]
            } else {
                1e-6
            };
            let s = BURLEY_SEARCHLIGHT_SCALE / mfp;
            let sr = s * r;
            let val = a * s * ((-sr).exp() + (-sr / 3.0).exp()) / denom;
            out[i] = if val.is_finite() && val >= 0.0 {
                val
            } else {
                0.0
            };
        }
        out
    }

    /// Fast analytic wrap-lighting + crimson-shifted backlit subsurface helper for
    /// CPU portrait renderers and preview shaders.
    ///
    /// - `ndotl`: dot product `N · L` in `-1.0..=1.0`.
    /// - `thickness_norm`: normalized local tissue thickness (`0.0` thin ear/nostril, `1.0` thick cheek).
    #[must_use]
    pub fn subsurface_wrap_rgb(&self, ndotl: f32, thickness_norm: f32) -> [f32; 3] {
        let nl = sanitize_clamp(ndotl, -1.0, 1.0, 0.0);
        let thick = sanitize_clamp(thickness_norm, 0.0, 1.0, 0.5);
        let max_mfp = self.mfp_m[0]
            .max(self.mfp_m[1])
            .max(self.mfp_m[2])
            .max(1e-6);

        let back = (-nl).max(0.0);
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let a = sanitize_clamp(self.albedo_rgb[i], 0.0, 1.0, 0.0);
            let mfp = if self.mfp_m[i].is_finite() && self.mfp_m[i] > 1e-6 {
                self.mfp_m[i]
            } else {
                1e-6
            };
            let norm_scatter = (mfp / max_mfp).clamp(0.05, 1.0);
            let wrap = 0.55 * norm_scatter;
            let diffuse_wrap = ((nl + wrap) / (1.0 + wrap)).clamp(0.0, 1.0);

            // Beer-Lambert optical attenuation through thin backlit features (ears, wings of nose).
            let optical_depth = (0.35 + 2.4 * thick) / norm_scatter;
            let transmit = back * (-optical_depth).exp() * 0.85;

            let v = a * (diffuse_wrap + transmit);
            out[i] = if v.is_finite() {
                v.clamp(0.0, 2.0)
            } else {
                0.0
            };
        }
        out
    }
}

/// Normal-incidence Schlick base reflectance `F0` for the ocular cornea (`IOR = 1.336`).
#[must_use]
pub const fn cornea_f0() -> f32 {
    CORNEA_F0
}

/// Schlick Fresnel approximation for the ocular cornea (`IOR = 1.336`).
///
/// `cos_theta` is clamped to `[0.0, 1.0]`, returning `F0 ≈ 0.02069` at normal incidence
/// (`cos_theta = 1.0`) and `1.0` at grazing angle (`cos_theta = 0.0`).
#[must_use]
pub fn cornea_fresnel_schlick(cos_theta: f32) -> f32 {
    let c = sanitize_clamp(cos_theta, 0.0, 1.0, 1.0);
    let f0 = cornea_f0();
    let m = 1.0 - c;
    let m2 = m * m;
    (f0 + (1.0 - f0) * m2 * m2 * m).clamp(0.0, 1.0)
}
