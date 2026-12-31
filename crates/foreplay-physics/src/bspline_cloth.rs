// SPDX-License-Identifier: MPL-2.0

//! $C^1$-smooth cubic B-spline finite-element cloth simulation (`BSplineClothPatch`).
//!
//! Represents a cloth surface on a coarse `(nu x nv)` control-point grid with open
//! clamped uniform knot vectors, yielding 16x–64x fewer degrees of freedom than an
//! equivalent triangle mesh while providing analytical $C^1$/$C^2$ positions, tangents,
//! normals, split membrane (reduced 1-point Gauss quadrature) + curvature bending
//! (2x2 Gauss quadrature) forces, and principal compression strain micro-wrinkle fields.
//!
//! Clean-room Rust implementation inspired by `Simulation-Intelligence/BS-Cloth`
//! (SIGGRAPH 2026).

#![forbid(unsafe_code)]

use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

const QUADRATIC_DEGREE: usize = 2;
const CUBIC_DEGREE: usize = 3;
const GAUSS_2PT: [f32; 2] = [0.211_324_87, 0.788_675_1];

fn default_cubic_degree() -> usize {
    CUBIC_DEGREE
}

/// Analytical evaluation of a cubic B-spline surface at `(u, v) in [0, 1]^2`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct BSplineSurfaceSample {
    pub position: Vec3,
    pub du: Vec3,
    pub dv: Vec3,
    pub duu: Vec3,
    pub dvv: Vec3,
    pub duv: Vec3,
    pub normal: Vec3,
}

/// Sampled triangle mesh produced from a [`BSplineClothPatch`] for rendering.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct BSplineRenderMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub triangles: Vec<[u32; 3]>,
}

/// Per-sample membrane compression strain and tangent direction for shader micro-wrinkles.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct MicroWrinkleSample {
    pub uv: Vec2,
    /// Normalized compression magnitude in `[0.0, 1.0]` (`0` = unstrained/stretched, `>0` = compressed).
    pub compression: f32,
    /// Maximum principal stretch ratio (`>= 1.0` when stretched).
    pub max_stretch: f32,
    /// Principal wrinkle crest direction in UV space (orthogonal to compression direction).
    pub wrinkle_dir_uv: Vec2,
    /// Principal wrinkle crest direction in world space.
    pub wrinkle_dir_world: Vec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct MembraneGaussPoint {
    span_u: usize,
    span_v: usize,
    u: f32,
    v: f32,
    rest_area_weight: f32,
    /// Inverse of 2x2 orthonormal rest frame columns `Dm^-1 = [m00, m01, m10, m11]`.
    dm_inv: [f32; 4],
    bu: [f32; 4],
    du: [f32; 4],
    bv: [f32; 4],
    dv: [f32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct BendingGaussPoint {
    span_u: usize,
    span_v: usize,
    rest_area_weight: f32,
    dm_inv: [f32; 4],
    /// Rest second fundamental form in orthonormal coordinates `[h00, h01, h11]`.
    rest_curvature: [f32; 3],
    bu: [f32; 4],
    du: [f32; 4],
    duu: [f32; 4],
    bv: [f32; 4],
    dv: [f32; 4],
    dvv: [f32; 4],
}

/// Per-render-vertex $O(1)$ B-spline upsampling stencil & weights extracted by
/// [`BSplineClothPatch::extract_control_cage_and_upsample_weights`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct BSplineUpsampleWeight {
    /// First active control point index along U (`span - degree`).
    pub span_start_u: u32,
    /// First active control point index along V (`span - degree`).
    pub span_start_v: u32,
    /// Active basis width per axis (`3` for $C^1$ quadratic, `4` for cubic).
    pub stencil_width: u8,
    pub bu: [f32; 4],
    pub du: [f32; 4],
    pub bv: [f32; 4],
    pub dv: [f32; 4],
    /// Top-4 dominant control-point indices for compact 4-tap GPU [`crate::neural_deform::CageBinding`].
    pub top4_indices: [u32; 4],
    /// Normalized top-4 basis weights summing to `1.0`.
    pub top4_weights: [f32; 4],
}

/// Sparse control cage + $O(1)$ fine-mesh upsampling weights extracted from a [`BSplineClothPatch`]
/// for GPU **Tiny-NeDO v3** (`neural_cloth_gpu.rs`) and CPU **AVBD** (`avbd.rs`) stepping.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct BSplineControlCageExtraction {
    pub nu: usize,
    pub nv: usize,
    pub degree: usize,
    pub control_points: Vec<Vec3>,
    pub rest_control_points: Vec<Vec3>,
    pub inv_mass: Vec<f32>,
    pub cage_edges: Vec<[u32; 2]>,
    pub cage_triangles: Vec<[u32; 3]>,
    pub upsample_weights: Vec<BSplineUpsampleWeight>,
}

impl BSplineControlCageExtraction {
    /// Converts the top-4 dominant B-spline stencil weights per render vertex into
    /// [`crate::neural_deform::CageBinding`] entries compatible with `GPU_CAGE_UPSAMPLE_WGSL`.
    #[must_use]
    pub fn to_gpu_cage_bindings(&self) -> Vec<crate::neural_deform::CageBinding> {
        self.upsample_weights
            .iter()
            .map(|w| crate::neural_deform::CageBinding {
                indices: w.top4_indices,
                weights: w.top4_weights,
                local_offset: Vec3::ZERO,
            })
            .collect()
    }

    /// Builds an [`crate::avbd::AvbdWorld`] stepping this sparse B-spline control cage with
    /// structural + diagonal shear constraints and pinned boundary control points.
    #[must_use]
    pub fn to_avbd_world(
        &self,
        stiffness: crate::avbd::AvbdStiffness,
    ) -> (crate::avbd::AvbdWorld, Vec<usize>) {
        let mut world = crate::avbd::AvbdWorld::default();
        let mut node_ids = Vec::with_capacity(self.control_points.len());
        for (i, &pos) in self.control_points.iter().enumerate() {
            let w = self.inv_mass.get(i).copied().unwrap_or(0.0);
            let mut node = if w <= 0.0 {
                crate::avbd::AvbdNode::pinned(pos)
            } else {
                crate::avbd::AvbdNode::dynamic(pos, 1.0 / w)
            };
            node.rest_position = self.rest_control_points.get(i).copied().unwrap_or(pos);
            node_ids.push(world.add_node(node));
        }
        for &[a, b] in &self.cage_edges {
            let ia = a as usize;
            let ib = b as usize;
            if ia < self.rest_control_points.len() && ib < self.rest_control_points.len() {
                let rest_len = self.rest_control_points[ia].distance(self.rest_control_points[ib]);
                world.add_distance_constraint(crate::avbd::AvbdDistanceConstraint::new(
                    node_ids[ia],
                    node_ids[ib],
                    rest_len,
                    stiffness,
                ));
            }
        }
        world.rebuild_deterministic_coloring();
        (world, node_ids)
    }
}

/// Reusable per-step scratch buffers for [`BSplineClothPatch`] (zero steady-state heap
/// allocations inside [`BSplineClothPatch::step`]).
#[derive(Debug, Clone, Default)]
pub struct BSplineScratch {
    forces: Vec<Vec3>,
    diag_stiff: Vec<f32>,
}

impl PartialEq for BSplineScratch {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct CollisionAxisStencil {
    span_start: usize,
    weights: [f32; 4],
}

/// Precomputed static 1D `(u, v)` Greville-grid basis weights for
/// [`BSplineClothPatch::resolve_collisions`], eliminating `2 * (nu + 2) * (nv + 2)` calls to
/// [`eval_basis_derivs_for_degree`] every substep.
#[derive(Debug, Clone, Default)]
struct GrevilleCollisionStencilCache {
    nu: usize,
    nv: usize,
    degree: usize,
    u_stencils: Vec<CollisionAxisStencil>,
    v_stencils: Vec<CollisionAxisStencil>,
}

impl GrevilleCollisionStencilCache {
    #[inline]
    fn is_valid_for(&self, nu: usize, nv: usize, degree: usize) -> bool {
        self.nu == nu
            && self.nv == nv
            && self.degree == degree
            && self.u_stencils.len() == nu + 2
            && self.v_stencils.len() == nv + 2
    }

    fn rebuild(
        &mut self,
        nu: usize,
        nv: usize,
        degree: usize,
        knots_u: &[f32],
        knots_v: &[f32],
    ) {
        self.nu = nu;
        self.nv = nv;
        self.degree = degree;
        self.u_stencils.clear();
        self.v_stencils.clear();
        if nu <= degree || nv <= degree || knots_u.len() <= nu || knots_v.len() <= nv {
            return;
        }
        let su_samples = nu + 2;
        let sv_samples = nv + 2;
        self.u_stencils.reserve(su_samples);
        self.v_stencils.reserve(sv_samples);
        for su_i in 0..su_samples {
            let u = su_i as f32 / (su_samples - 1) as f32;
            let (su, bu, _, _) = eval_basis_derivs_for_degree(degree, nu, knots_u, u);
            self.u_stencils.push(CollisionAxisStencil {
                span_start: su - degree,
                weights: bu,
            });
        }
        for sv_i in 0..sv_samples {
            let v = sv_i as f32 / (sv_samples - 1) as f32;
            let (sv, bv, _, _) = eval_basis_derivs_for_degree(degree, nv, knots_v, v);
            self.v_stencils.push(CollisionAxisStencil {
                span_start: sv - degree,
                weights: bv,
            });
        }
    }
}

impl PartialEq for GrevilleCollisionStencilCache {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// $C^1$-smooth quadratic/cubic B-spline finite-element cloth patch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BSplineClothPatch {
    pub nu: usize,
    pub nv: usize,
    #[serde(default = "default_cubic_degree")]
    pub degree: usize,
    pub knots_u: Vec<f32>,
    pub knots_v: Vec<f32>,
    pub control_points: Vec<Vec3>,
    pub prev_control_points: Vec<Vec3>,
    pub rest_control_points: Vec<Vec3>,
    pub inv_mass: Vec<f32>,
    /// Lamé first parameter for membrane stretch/area resistance (N/m).
    pub membrane_lambda: f32,
    /// Lamé second parameter (shear modulus) for membrane resistance (N/m).
    pub membrane_mu: f32,
    /// Koiter thin-shell bending stiffness (N*m).
    pub bending_stiffness: f32,
    /// Velocity damping factor per substep in `(0.0, 1.0]`.
    pub damping: f32,
    /// Collision thickness margin (meters).
    pub thickness: f32,
    membrane_qps: Vec<MembraneGaussPoint>,
    bending_qps: Vec<BendingGaussPoint>,
    #[serde(skip)]
    scratch: BSplineScratch,
    #[serde(skip)]
    collision_stencils: GrevilleCollisionStencilCache,
}

impl BSplineClothPatch {
    /// Builds an open clamped uniform cubic B-spline patch (`degree = 3`) from a `(nu x nv)`
    /// grid of initial control points (row-major `j * nu + i`).
    ///
    /// # Panics
    /// Panics if `nu < 4`, `nv < 4`, or `control_points.len() != nu * nv`.
    #[must_use]
    pub fn new(
        nu: usize,
        nv: usize,
        control_points: Vec<Vec3>,
        area_density: f32,
        membrane_mu: f32,
        membrane_lambda: f32,
        bending_stiffness: f32,
    ) -> Self {
        Self::new_with_degree(
            nu,
            nv,
            CUBIC_DEGREE,
            control_points,
            area_density,
            membrane_mu,
            membrane_lambda,
            bending_stiffness,
        )
    }

    /// Builds an open clamped uniform $C^1$ **quadratic** B-spline patch (`degree = 2`) from a
    /// `(nu x nv)` grid of initial control points (row-major `j * nu + i`).
    ///
    /// # Panics
    /// Panics if `nu < 3`, `nv < 3`, or `control_points.len() != nu * nv`.
    #[must_use]
    pub fn new_quadratic(
        nu: usize,
        nv: usize,
        control_points: Vec<Vec3>,
        area_density: f32,
        membrane_mu: f32,
        membrane_lambda: f32,
        bending_stiffness: f32,
    ) -> Self {
        Self::new_with_degree(
            nu,
            nv,
            QUADRATIC_DEGREE,
            control_points,
            area_density,
            membrane_mu,
            membrane_lambda,
            bending_stiffness,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_degree(
        nu: usize,
        nv: usize,
        degree: usize,
        control_points: Vec<Vec3>,
        area_density: f32,
        membrane_mu: f32,
        membrane_lambda: f32,
        bending_stiffness: f32,
    ) -> Self {
        assert!(
            degree == QUADRATIC_DEGREE || degree == CUBIC_DEGREE,
            "B-spline degree must be 2 (quadratic C1) or 3 (cubic C2)"
        );
        let min_cp = degree + 1;
        assert!(
            nu >= min_cp && nv >= min_cp,
            "degree-{degree} B-spline requires nu >= {min_cp} and nv >= {min_cp}"
        );
        assert_eq!(
            control_points.len(),
            nu * nv,
            "control_points length must equal nu * nv"
        );

        let knots_u = build_open_uniform_knots(nu, degree);
        let knots_v = build_open_uniform_knots(nv, degree);
        let prev_control_points = control_points.clone();
        let rest_control_points = control_points.clone();

        let mut patch = Self {
            nu,
            nv,
            degree,
            knots_u,
            knots_v,
            control_points,
            prev_control_points,
            rest_control_points,
            inv_mass: vec![1.0; nu * nv],
            membrane_lambda: membrane_lambda.max(0.0),
            membrane_mu: membrane_mu.max(0.0),
            bending_stiffness: bending_stiffness.max(0.0),
            damping: 0.992,
            thickness: 0.005,
            membrane_qps: Vec::new(),
            bending_qps: Vec::new(),
            scratch: BSplineScratch::default(),
            collision_stencils: GrevilleCollisionStencilCache::default(),
        };

        patch.precompute_quadrature(area_density.max(1.0e-3));
        patch
    }

    /// Creates a flat rectangular cubic B-spline cloth patch in the XZ or XY plane.
    #[must_use]
    pub fn rectangular(
        nu: usize,
        nv: usize,
        origin: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        membrane_mu: f32,
        bending_stiffness: f32,
    ) -> Self {
        let mut cps = Vec::with_capacity(nu * nv);
        for j in 0..nv {
            let tv = j as f32 / (nv - 1) as f32;
            for i in 0..nu {
                let tu = i as f32 / (nu - 1) as f32;
                cps.push(origin + axis_u * tu + axis_v * tv);
            }
        }
        Self::new(
            nu,
            nv,
            cps,
            0.25,
            membrane_mu,
            membrane_mu * 0.6,
            bending_stiffness,
        )
    }

    /// Creates a flat rectangular $C^1$ **quadratic** B-spline cloth patch (`degree = 2`).
    #[must_use]
    pub fn rectangular_quadratic(
        nu: usize,
        nv: usize,
        origin: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        membrane_mu: f32,
        bending_stiffness: f32,
    ) -> Self {
        let mut cps = Vec::with_capacity(nu * nv);
        for j in 0..nv {
            let tv = j as f32 / (nv - 1) as f32;
            for i in 0..nu {
                let tu = i as f32 / (nu - 1) as f32;
                cps.push(origin + axis_u * tu + axis_v * tv);
            }
        }
        Self::new_quadratic(
            nu,
            nv,
            cps,
            0.25,
            membrane_mu,
            membrane_mu * 0.6,
            bending_stiffness,
        )
    }

    /// Pins a control point `(i, j)` in space (`inv_mass = 0.0`).
    pub fn pin_control_point(&mut self, i: usize, j: usize) {
        if i < self.nu && j < self.nv {
            self.inv_mass[j * self.nu + i] = 0.0;
        }
    }

    /// Total number of control-point DOFs (`nu * nv`).
    #[must_use]
    pub fn control_point_count(&self) -> usize {
        self.control_points.len()
    }

    /// Evaluates the $C^1$-smooth B-spline surface position, first/second partial derivatives,
    /// and unit normal at parametric coordinates `(u, v) in [0, 1]^2`.
    #[must_use]
    pub fn eval_surface(&self, u: f32, v: f32) -> BSplineSurfaceSample {
        Self::eval_surface_from_grid(
            self.nu,
            self.nv,
            self.degree,
            &self.knots_u,
            &self.knots_v,
            &self.control_points,
            u,
            v,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_surface_from_grid(
        nu: usize,
        nv: usize,
        degree: usize,
        knots_u: &[f32],
        knots_v: &[f32],
        cps: &[Vec3],
        u: f32,
        v: f32,
    ) -> BSplineSurfaceSample {
        let (su, bu, du, duu) = eval_basis_derivs_for_degree(degree, nu, knots_u, u);
        let (sv, bv, dv, dvv) = eval_basis_derivs_for_degree(degree, nv, knots_v, v);
        let width = degree + 1;

        let mut pos = Vec3::ZERO;
        let mut xu = Vec3::ZERO;
        let mut xv = Vec3::ZERO;
        let mut xuu = Vec3::ZERO;
        let mut xvv = Vec3::ZERO;
        let mut xuv = Vec3::ZERO;

        for lv in 0..width {
            let j = sv - degree + lv;
            let row = j * nu;
            for lu in 0..width {
                let i = su - degree + lu;
                let cp = cps[row + i];
                pos += cp * (bu[lu] * bv[lv]);
                xu += cp * (du[lu] * bv[lv]);
                xv += cp * (bu[lu] * dv[lv]);
                xuu += cp * (duu[lu] * bv[lv]);
                xvv += cp * (bu[lu] * dvv[lv]);
                xuv += cp * (du[lu] * dv[lv]);
            }
        }

        let normal = xu.cross(xv).normalize_or_zero();
        BSplineSurfaceSample {
            position: pos,
            du: xu,
            dv: xv,
            duu: xuu,
            dvv: xvv,
            duv: xuv,
            normal,
        }
    }

    fn precompute_quadrature(&mut self, area_density: f32) {
        self.membrane_qps.clear();
        self.bending_qps.clear();
        let mut mass = vec![0.0_f32; self.nu * self.nv];
        let p = self.degree;
        let width = p + 1;

        for sv in p..(self.nv) {
            let v0 = self.knots_v[sv];
            let v1 = self.knots_v[sv + 1];
            let dv_span = v1 - v0;
            if dv_span <= 1.0e-7 {
                continue;
            }
            for su in p..(self.nu) {
                let u0 = self.knots_u[su];
                let u1 = self.knots_u[su + 1];
                let du_span = u1 - u0;
                if du_span <= 1.0e-7 {
                    continue;
                }

                // 1. Reduced 1-point Gauss quadrature for membrane (prevents locking)
                let um = 0.5 * (u0 + u1);
                let vm = 0.5 * (v0 + v1);
                let (_, bu, du, _) = eval_basis_derivs_for_degree(p, self.nu, &self.knots_u, um);
                let (_, bv, dv, _) = eval_basis_derivs_for_degree(p, self.nv, &self.knots_v, vm);
                let rest_m = Self::eval_surface_from_grid(
                    self.nu,
                    self.nv,
                    p,
                    &self.knots_u,
                    &self.knots_v,
                    &self.rest_control_points,
                    um,
                    vm,
                );
                let jac_m = rest_m.du.cross(rest_m.dv).length();
                let area_w = du_span * dv_span * jac_m;
                if area_w > 1.0e-10 {
                    let dm_inv = rest_orthonormal_dm_inv(rest_m.du, rest_m.dv);
                    self.membrane_qps.push(MembraneGaussPoint {
                        span_u: su,
                        span_v: sv,
                        u: um,
                        v: vm,
                        rest_area_weight: area_w,
                        dm_inv,
                        bu,
                        du,
                        bv,
                        dv,
                    });

                    // Distribute element rest mass consistently to control points
                    let elem_mass = area_w * area_density;
                    for (lv, &b_v) in bv.iter().enumerate().take(width) {
                        let j = sv - p + lv;
                        for (lu, &b_u) in bu.iter().enumerate().take(width) {
                            let i = su - p + lu;
                            mass[j * self.nu + i] += elem_mass * (b_u * b_v);
                        }
                    }
                }

                // 2. 2x2 Gauss quadrature for curvature bending
                for &gv in &GAUSS_2PT {
                    let vg = v0 + dv_span * gv;
                    let (_, bv_g, dv_g, dvv_g) =
                        eval_basis_derivs_for_degree(p, self.nv, &self.knots_v, vg);
                    for &gu in &GAUSS_2PT {
                        let ug = u0 + du_span * gu;
                        let (_, bu_g, du_g, duu_g) =
                            eval_basis_derivs_for_degree(p, self.nu, &self.knots_u, ug);
                        let rest_b = Self::eval_surface_from_grid(
                            self.nu,
                            self.nv,
                            p,
                            &self.knots_u,
                            &self.knots_v,
                            &self.rest_control_points,
                            ug,
                            vg,
                        );
                        let jac_b = rest_b.du.cross(rest_b.dv).length();
                        let w_b = 0.25 * du_span * dv_span * jac_b;
                        if w_b > 1.0e-10 {
                            let dm_inv = rest_orthonormal_dm_inv(rest_b.du, rest_b.dv);
                            let rest_curvature =
                                eval_second_fundamental_orthonormal(&rest_b, dm_inv);
                            self.bending_qps.push(BendingGaussPoint {
                                span_u: su,
                                span_v: sv,
                                rest_area_weight: w_b,
                                dm_inv,
                                rest_curvature,
                                bu: bu_g,
                                du: du_g,
                                duu: duu_g,
                                bv: bv_g,
                                dv: dv_g,
                                dvv: dvv_g,
                            });
                        }
                    }
                }
            }
        }

        for (idx, m) in mass.into_iter().enumerate() {
            if self.inv_mass[idx] > 0.0 {
                self.inv_mass[idx] = 1.0 / m.max(1.0e-4);
            }
        }
        self.collision_stencils.rebuild(
            self.nu,
            self.nv,
            self.degree,
            &self.knots_u,
            &self.knots_v,
        );
    }

    /// Accumulates split membrane (1-pt Gauss) + curvature bending (2x2 Gauss) internal
    /// forces and effective diagonal stiffness estimates per control point into `self.scratch`.
    fn compute_internal_forces(&mut self) {
        let n = self.control_points.len();
        self.scratch.forces.clear();
        self.scratch.forces.resize(n, Vec3::ZERO);
        self.scratch.diag_stiff.clear();
        self.scratch.diag_stiff.resize(n, 0.0_f32);
        let forces = &mut self.scratch.forces;
        let diag_stiff = &mut self.scratch.diag_stiff;
        let p = self.degree;
        let width = p + 1;

        // 1. Reduced 1-point Gauss membrane forces (Saint Venant-Kirchhoff in rest frame)
        for qp in &self.membrane_qps {
            let mut xu = Vec3::ZERO;
            let mut xv = Vec3::ZERO;
            for lv in 0..width {
                let j = qp.span_v - p + lv;
                let row = j * self.nu;
                for lu in 0..width {
                    let i = qp.span_u - p + lu;
                    let cp = self.control_points[row + i];
                    xu += cp * (qp.du[lu] * qp.bv[lv]);
                    xv += cp * (qp.bu[lu] * qp.dv[lv]);
                }
            }

            let [m00, m01, m10, m11] = qp.dm_inv;
            let f0 = xu * m00 + xv * m10;
            let f1 = xu * m01 + xv * m11;

            let e00 = 0.5 * (f0.dot(f0) - 1.0);
            let e11 = 0.5 * (f1.dot(f1) - 1.0);
            let e01 = 0.5 * f0.dot(f1);
            let trace_e = e00 + e11;

            let s00 = self.membrane_lambda * trace_e + 2.0 * self.membrane_mu * e00;
            let s11 = self.membrane_lambda * trace_e + 2.0 * self.membrane_mu * e11;
            let s01 = 2.0 * self.membrane_mu * e01;

            let p0 = f0 * s00 + f1 * s01;
            let p1 = f0 * s01 + f1 * s11;
            let k_eff = (self.membrane_lambda + 2.0 * self.membrane_mu) * qp.rest_area_weight;

            for lv in 0..width {
                let j = qp.span_v - p + lv;
                let row = j * self.nu;
                for lu in 0..width {
                    let i = qp.span_u - p + lu;
                    let gu = qp.du[lu] * qp.bv[lv];
                    let gv = qp.bu[lu] * qp.dv[lv];
                    let g0 = gu * m00 + gv * m10;
                    let g1 = gu * m01 + gv * m11;
                    let idx = row + i;
                    forces[idx] -= qp.rest_area_weight * (p0 * g0 + p1 * g1);
                    diag_stiff[idx] += k_eff * (g0 * g0 + g1 * g1);
                }
            }
        }

        // 2. 2x2 Gauss curvature bending forces (Koiter thin-shell second fundamental form)
        if self.bending_stiffness > 0.0 {
            for qp in &self.bending_qps {
                let mut xu = Vec3::ZERO;
                let mut xv = Vec3::ZERO;
                let mut xuu = Vec3::ZERO;
                let mut xvv = Vec3::ZERO;
                let mut xuv = Vec3::ZERO;
                for lv in 0..width {
                    let j = qp.span_v - p + lv;
                    let row = j * self.nu;
                    for lu in 0..width {
                        let i = qp.span_u - p + lu;
                        let cp = self.control_points[row + i];
                        xu += cp * (qp.du[lu] * qp.bv[lv]);
                        xv += cp * (qp.bu[lu] * qp.dv[lv]);
                        xuu += cp * (qp.duu[lu] * qp.bv[lv]);
                        xvv += cp * (qp.bu[lu] * qp.dvv[lv]);
                        xuv += cp * (qp.du[lu] * qp.dv[lv]);
                    }
                }
                let normal = xu.cross(xv).normalize_or_zero();
                let sample = BSplineSurfaceSample {
                    position: Vec3::ZERO,
                    du: xu,
                    dv: xv,
                    duu: xuu,
                    dvv: xvv,
                    duv: xuv,
                    normal,
                };
                let cur = eval_second_fundamental_orthonormal(&sample, qp.dm_inv);
                let dh00 = cur[0] - qp.rest_curvature[0];
                let dh01 = cur[1] - qp.rest_curvature[1];
                let dh11 = cur[2] - qp.rest_curvature[2];

                let [m00, m01, m10, m11] = qp.dm_inv;
                let w_bend = self.bending_stiffness * qp.rest_area_weight;

                for lv in 0..width {
                    let j = qp.span_v - p + lv;
                    let row = j * self.nu;
                    for lu in 0..width {
                        let i = qp.span_u - p + lu;
                        let phi_uu = qp.duu[lu] * qp.bv[lv];
                        let phi_vv = qp.bu[lu] * qp.dvv[lv];
                        let phi_uv = qp.du[lu] * qp.dv[lv];

                        // Transform second derivatives into orthonormal frame: Dm^-T * H_phi * Dm^-1
                        let h00 = m00 * (m00 * phi_uu + m10 * phi_uv)
                            + m10 * (m00 * phi_uv + m10 * phi_vv);
                        let h11 = m01 * (m01 * phi_uu + m11 * phi_uv)
                            + m11 * (m01 * phi_uv + m11 * phi_vv);
                        let h01 = m00 * (m01 * phi_uu + m11 * phi_uv)
                            + m10 * (m01 * phi_uv + m11 * phi_vv);

                        let d_e = dh00 * h00 + 2.0 * dh01 * h01 + dh11 * h11;
                        let idx = row + i;
                        forces[idx] -= (w_bend * d_e) * normal;
                        diag_stiff[idx] += w_bend * (h00 * h00 + 2.0 * h01 * h01 + h11 * h11);
                    }
                }
            }
        }
    }

    /// Advances the $C^1$ B-spline cloth simulation by `dt` seconds over `substeps`
    /// damped implicit-Euler / XPBD-stabilized steps with capsule and floor collision.
    pub fn step(
        &mut self,
        dt: f32,
        substeps: u32,
        gravity: Vec3,
        capsules: &[(Vec3, Vec3, f32)],
        floor_y: Option<f32>,
    ) {
        if !dt.is_finite() || dt <= 0.0 || self.control_points.is_empty() {
            return;
        }
        let steps = substeps.max(1);
        let sub_dt = dt / (steps as f32);
        let dt2 = sub_dt * sub_dt;

        for _ in 0..steps {
            self.compute_internal_forces();

            for i in 0..self.control_points.len() {
                let w = self.inv_mass[i];
                if w <= 0.0 {
                    self.prev_control_points[i] = self.control_points[i];
                    continue;
                }
                let vel = (self.control_points[i] - self.prev_control_points[i]) * self.damping;
                self.prev_control_points[i] = self.control_points[i];

                // Damped implicit-Euler diagonal stabilization: dx = f * dt^2 / (m + k_diag * dt^2)
                let m = 1.0 / w;
                let denom = (m + self.scratch.diag_stiff[i] * dt2).max(1.0e-8);
                let accel_step = (self.scratch.forces[i] + m * gravity) * (dt2 / denom);
                self.control_points[i] += vel + accel_step;
            }

            // Enforce collision on both control points and evaluated Greville-like samples
            self.resolve_collisions(capsules, floor_y);
        }
    }

    fn resolve_collisions(&mut self, capsules: &[(Vec3, Vec3, f32)], floor_y: Option<f32>) {
        if capsules.is_empty() && floor_y.is_none() {
            return;
        }
        // 1. Direct control-point projection
        for (i, cp) in self.control_points.iter_mut().enumerate() {
            if self.inv_mass[i] <= 0.0 {
                continue;
            }
            if let Some(fy) = floor_y
                && cp.y < fy + self.thickness
            {
                cp.y = fy + self.thickness;
            }
            for &(ca, cb, r) in capsules {
                let eff_r = r + self.thickness;
                let closest = closest_point_on_segment(*cp, ca, cb);
                let rel = *cp - closest;
                let d2 = rel.length_squared();
                if d2 < eff_r * eff_r {
                    let d = d2.sqrt();
                    let n = if d > 1.0e-6 { rel / d } else { Vec3::Y };
                    *cp = closest + n * eff_r;
                }
            }
        }

        // 2. Smooth surface sample projection (distributes push to active B-spline stencil)
        if !self
            .collision_stencils
            .is_valid_for(self.nu, self.nv, self.degree)
        {
            self.collision_stencils.rebuild(
                self.nu,
                self.nv,
                self.degree,
                &self.knots_u,
                &self.knots_v,
            );
        }
        let width = self.degree + 1;
        let nu = self.nu;
        let thickness = self.thickness;
        let inv_mass = &self.inv_mass;
        let control_points = &mut self.control_points;
        let u_stencils = &self.collision_stencils.u_stencils;
        let v_stencils = &self.collision_stencils.v_stencils;

        for v_st in v_stencils {
            for u_st in u_stencils {
                let mut pos = Vec3::ZERO;
                for (lv, &b_v) in v_st.weights.iter().enumerate().take(width) {
                    let row = (v_st.span_start + lv) * nu;
                    for (lu, &b_u) in u_st.weights.iter().enumerate().take(width) {
                        pos += control_points[row + u_st.span_start + lu] * (b_u * b_v);
                    }
                }

                let mut target = pos;
                if let Some(fy) = floor_y
                    && target.y < fy + thickness
                {
                    target.y = fy + thickness;
                }
                for &(ca, cb, r) in capsules {
                    let eff_r = r + thickness;
                    let closest = closest_point_on_segment(target, ca, cb);
                    let rel = target - closest;
                    let d2 = rel.length_squared();
                    if d2 < eff_r * eff_r {
                        let d = d2.sqrt();
                        let n = if d > 1.0e-6 { rel / d } else { Vec3::Y };
                        target = closest + n * eff_r;
                    }
                }

                let corr = target - pos;
                if corr.length_squared() <= 1.0e-12 {
                    continue;
                }

                let mut w_sq_sum = 0.0_f32;
                for (lv, &b_v) in v_st.weights.iter().enumerate().take(width) {
                    let row = (v_st.span_start + lv) * nu;
                    for (lu, &b_u) in u_st.weights.iter().enumerate().take(width) {
                        let idx = row + u_st.span_start + lu;
                        if inv_mass[idx] > 0.0 {
                            let w = b_u * b_v;
                            w_sq_sum += w * w;
                        }
                    }
                }
                if w_sq_sum <= 1.0e-10 {
                    continue;
                }
                let inv_w = 1.0 / w_sq_sum;
                for (lv, &b_v) in v_st.weights.iter().enumerate().take(width) {
                    let row = (v_st.span_start + lv) * nu;
                    for (lu, &b_u) in u_st.weights.iter().enumerate().take(width) {
                        let idx = row + u_st.span_start + lu;
                        if inv_mass[idx] > 0.0 {
                            let w = b_u * b_v;
                            control_points[idx] += corr * (w * inv_w);
                        }
                    }
                }
            }
        }
    }

    /// Evaluates a dense `(res_u x res_v)` smooth triangle mesh from the coarse control grid.
    ///
    /// # Panics
    /// Panics if `res_u < 2` or `res_v < 2`.
    #[must_use]
    pub fn sample_render_mesh(&self, res_u: usize, res_v: usize) -> BSplineRenderMesh {
        assert!(res_u >= 2 && res_v >= 2, "sample resolution must be >= 2x2");
        let total = res_u * res_v;
        let mut positions = Vec::with_capacity(total);
        let mut normals = Vec::with_capacity(total);
        let mut uvs = Vec::with_capacity(total);

        for j in 0..res_v {
            let v = j as f32 / (res_v - 1) as f32;
            for i in 0..res_u {
                let u = i as f32 / (res_u - 1) as f32;
                let s = self.eval_surface(u, v);
                positions.push(s.position);
                normals.push(s.normal);
                uvs.push(Vec2::new(u, v));
            }
        }

        let mut triangles = Vec::with_capacity((res_u - 1) * (res_v - 1) * 2);
        for j in 0..(res_v - 1) {
            for i in 0..(res_u - 1) {
                let a = (j * res_u + i) as u32;
                let b = a + 1;
                let c = a + res_u as u32;
                let d = c + 1;
                triangles.push([a, b, c]);
                triangles.push([b, d, c]);
            }
        }

        BSplineRenderMesh {
            positions,
            normals,
            uvs,
            triangles,
        }
    }

    /// Evaluates principal compression strain across a `(res_u x res_v)` grid to drive
    /// high-frequency shader micro-wrinkles orthogonal to compressive buckling.
    #[must_use]
    pub fn strain_micro_wrinkle_field(
        &self,
        res_u: usize,
        res_v: usize,
    ) -> Vec<MicroWrinkleSample> {
        let ru = res_u.max(2);
        let rv = res_v.max(2);
        let mut samples = Vec::with_capacity(ru * rv);

        for j in 0..rv {
            let v = j as f32 / (rv - 1) as f32;
            for i in 0..ru {
                let u = i as f32 / (ru - 1) as f32;
                let rest = Self::eval_surface_from_grid(
                    self.nu,
                    self.nv,
                    self.degree,
                    &self.knots_u,
                    &self.knots_v,
                    &self.rest_control_points,
                    u,
                    v,
                );
                let def = self.eval_surface(u, v);
                let dm_inv = rest_orthonormal_dm_inv(rest.du, rest.dv);
                let f0 = def.du * dm_inv[0] + def.dv * dm_inv[2];
                let f1 = def.du * dm_inv[1] + def.dv * dm_inv[3];

                // Right Cauchy-Green tensor C = F^T F = [c00, c01; c01, c11]
                let c00 = f0.dot(f0);
                let c11 = f1.dot(f1);
                let c01 = f0.dot(f1);

                let trace = c00 + c11;
                let diff = c00 - c11;
                let disc = (diff * diff + 4.0 * c01 * c01).sqrt();
                let lam_max = (0.5 * (trace + disc)).max(0.0);
                let lam_min = (0.5 * (trace - disc)).max(0.0);

                let min_stretch = lam_min.sqrt();
                let max_stretch = lam_max.sqrt();
                let compression = (1.0 - min_stretch).clamp(0.0, 1.0);

                // Principal eigenvector for lam_min (compression axis) -> orthogonal = wrinkle crest
                let comp_dir = if c01.abs() > 1.0e-6 {
                    Vec2::new(lam_min - c11, c01).normalize_or_zero()
                } else if c00 <= c11 {
                    Vec2::X
                } else {
                    Vec2::Y
                };
                let wrinkle_dir_uv = Vec2::new(-comp_dir.y, comp_dir.x).normalize_or_zero();
                let wrinkle_dir_world =
                    (f0 * wrinkle_dir_uv.x + f1 * wrinkle_dir_uv.y).normalize_or_zero();

                samples.push(MicroWrinkleSample {
                    uv: Vec2::new(u, v),
                    compression,
                    max_stretch,
                    wrinkle_dir_uv,
                    wrinkle_dir_world,
                });
            }
        }

        samples
    }

    /// Extracts the sparse `(nu x nv)` control cage topology (edges, triangles, inv_mass) and
    /// $O(1)$-per-vertex B-spline upsampling weights for every `(u, v)` in `fine_uvs`, enabling
    /// GPU **Tiny-NeDO v3** (`neural_cloth_gpu.rs`) or CPU **AVBD** (`avbd.rs`) to step the
    /// 16x–64x sparser control cage and push exact $C^1$ positions and normals onto dense render
    /// meshlets.
    #[must_use]
    pub fn extract_control_cage_and_upsample_weights(
        &self,
        fine_uvs: &[Vec2],
    ) -> BSplineControlCageExtraction {
        let p = self.degree;
        let width = p + 1;
        let mut cage_edges = Vec::with_capacity(self.nu * self.nv * 4);
        let mut cage_triangles = Vec::with_capacity((self.nu - 1) * (self.nv - 1) * 2);

        for j in 0..self.nv {
            for i in 0..self.nu {
                let idx = (j * self.nu + i) as u32;
                if i + 1 < self.nu {
                    cage_edges.push([idx, idx + 1]);
                }
                if j + 1 < self.nv {
                    cage_edges.push([idx, idx + self.nu as u32]);
                }
                if i + 1 < self.nu && j + 1 < self.nv {
                    let i00 = idx;
                    let i10 = idx + 1;
                    let i01 = idx + self.nu as u32;
                    let i11 = i01 + 1;
                    cage_edges.push([i00, i11]);
                    cage_edges.push([i10, i01]);
                    cage_triangles.push([i00, i01, i11]);
                    cage_triangles.push([i00, i11, i10]);
                }
            }
        }

        let mut upsample_weights = Vec::with_capacity(fine_uvs.len());
        for &uv in fine_uvs {
            let (su, bu, du, _) = eval_basis_derivs_for_degree(p, self.nu, &self.knots_u, uv.x);
            let (sv, bv, dv, _) = eval_basis_derivs_for_degree(p, self.nv, &self.knots_v, uv.y);
            let start_u = su - p;
            let start_v = sv - p;

            // Collect active stencil weights to extract top-4 dominant taps for GPU CageBinding
            let mut pairs: [(f32, u32); 16] = [(0.0, 0); 16];
            let mut count = 0_usize;
            for (lv, &bv_val) in bv.iter().enumerate().take(width) {
                let j = start_v + lv;
                for (lu, &bu_val) in bu.iter().enumerate().take(width) {
                    let i = start_u + lu;
                    pairs[count] = (bu_val * bv_val, (j * self.nu + i) as u32);
                    count += 1;
                }
            }
            pairs[..count].sort_by(|a, b| b.0.total_cmp(&a.0));
            let w_sum = (pairs[0].0 + pairs[1].0 + pairs[2].0 + pairs[3].0).max(1.0e-8);

            upsample_weights.push(BSplineUpsampleWeight {
                span_start_u: start_u as u32,
                span_start_v: start_v as u32,
                stencil_width: width as u8,
                bu,
                du,
                bv,
                dv,
                top4_indices: [pairs[0].1, pairs[1].1, pairs[2].1, pairs[3].1],
                top4_weights: [
                    pairs[0].0 / w_sum,
                    pairs[1].0 / w_sum,
                    pairs[2].0 / w_sum,
                    pairs[3].0 / w_sum,
                ],
            });
        }

        BSplineControlCageExtraction {
            nu: self.nu,
            nv: self.nv,
            degree: self.degree,
            control_points: self.control_points.clone(),
            rest_control_points: self.rest_control_points.clone(),
            inv_mass: self.inv_mass.clone(),
            cage_edges,
            cage_triangles,
            upsample_weights,
        }
    }

    /// Convenience wrapper extracting control cage + upsampling weights for a `(res_u x res_v)`
    /// uniform render grid.
    #[must_use]
    pub fn extract_grid_control_cage_and_upsample_weights(
        &self,
        res_u: usize,
        res_v: usize,
    ) -> BSplineControlCageExtraction {
        let ru = res_u.max(2);
        let rv = res_v.max(2);
        let mut uvs = Vec::with_capacity(ru * rv);
        for j in 0..rv {
            let v = j as f32 / (rv - 1) as f32;
            for i in 0..ru {
                let u = i as f32 / (ru - 1) as f32;
                uvs.push(Vec2::new(u, v));
            }
        }
        self.extract_control_cage_and_upsample_weights(&uvs)
    }

    /// Applies sparse control-cage displacements from an external solver (e.g. GPU Tiny-NeDO v3
    /// or CPU AVBD) onto free control points (`inv_mass > 0`) and pushes exact $C^1$ smooth
    /// positions and normals onto the dense render meshlet in $O(1)$ per vertex.
    pub fn apply_control_cage_displacements(
        &mut self,
        cage_displacements: &[Vec3],
        weights: &[BSplineUpsampleWeight],
        out_positions: &mut [Vec3],
        out_normals: &mut [Vec3],
    ) {
        let count = self.control_points.len().min(cage_displacements.len());
        for (i, &d) in cage_displacements.iter().enumerate().take(count) {
            self.prev_control_points[i] = self.control_points[i];
            if self.inv_mass[i] > 0.0 && d.is_finite() {
                self.control_points[i] += d;
            }
        }
        self.upsample_from_weights(weights, out_positions, out_normals);
    }

    /// Sets new sparse control-cage positions directly (for non-pinned control points) and
    /// upsamples smooth $C^1$ positions and normals onto the render meshlet in $O(1)$ per vertex.
    pub fn apply_control_cage_positions(
        &mut self,
        cage_positions: &[Vec3],
        weights: &[BSplineUpsampleWeight],
        out_positions: &mut [Vec3],
        out_normals: &mut [Vec3],
    ) {
        let count = self.control_points.len().min(cage_positions.len());
        for (i, &p) in cage_positions.iter().enumerate().take(count) {
            self.prev_control_points[i] = self.control_points[i];
            if self.inv_mass[i] > 0.0 && p.is_finite() {
                self.control_points[i] = p;
            }
        }
        self.upsample_from_weights(weights, out_positions, out_normals);
    }

    /// Evaluates exact $C^1$-smooth render vertex positions and normals in $O(1)$ per vertex
    /// using precomputed [`BSplineUpsampleWeight`] stencils.
    pub fn upsample_from_weights(
        &self,
        weights: &[BSplineUpsampleWeight],
        out_positions: &mut [Vec3],
        out_normals: &mut [Vec3],
    ) {
        let n = weights
            .len()
            .min(out_positions.len())
            .min(out_normals.len());
        for idx in 0..n {
            let w = &weights[idx];
            let width = (w.stencil_width as usize).clamp(1, 4);
            let su = w.span_start_u as usize;
            let sv = w.span_start_v as usize;

            let mut pos = Vec3::ZERO;
            let mut xu = Vec3::ZERO;
            let mut xv = Vec3::ZERO;
            for lv in 0..width {
                let row = (sv + lv) * self.nu;
                let bv = w.bv[lv];
                let dv = w.dv[lv];
                for lu in 0..width {
                    let cp = self.control_points[row + su + lu];
                    pos += cp * (w.bu[lu] * bv);
                    xu += cp * (w.du[lu] * bv);
                    xv += cp * (w.bu[lu] * dv);
                }
            }
            out_positions[idx] = pos;
            out_normals[idx] = xu.cross(xv).normalize_or_zero();
        }
    }
}

/// Builds an open clamped uniform knot vector of length `n + degree + 1` in `[0.0, 1.0]`.
#[must_use]
pub fn build_open_uniform_knots(num_control_points: usize, degree: usize) -> Vec<f32> {
    let m = num_control_points + degree + 1;
    let mut knots = vec![0.0_f32; m];
    let interior_spans = num_control_points - degree;
    for (i, slot) in knots
        .iter_mut()
        .enumerate()
        .take(num_control_points)
        .skip(degree + 1)
    {
        *slot = (i - degree) as f32 / (interior_spans as f32);
    }
    for k in &mut knots[num_control_points..] {
        *k = 1.0;
    }
    knots
}

/// Evaluates the active B-spline basis functions (`N`), first derivatives (`dN/du`),
/// and second derivatives (`d^2N/du^2`) for `degree` (`2` = quadratic $C^1$, `3` = cubic $C^2$).
#[must_use]
pub fn eval_basis_derivs_for_degree(
    degree: usize,
    num_control_points: usize,
    knots: &[f32],
    u: f32,
) -> (usize, [f32; 4], [f32; 4], [f32; 4]) {
    if degree == QUADRATIC_DEGREE {
        let (span, n3, d1, d2) = eval_quadratic_basis_derivs(num_control_points, knots, u);
        (
            span,
            [n3[0], n3[1], n3[2], 0.0],
            [d1[0], d1[1], d1[2], 0.0],
            [d2[0], d2[1], d2[2], 0.0],
        )
    } else {
        eval_cubic_basis_derivs(num_control_points, knots, u)
    }
}

/// Evaluates the 3 active $C^1$ quadratic B-spline basis functions (`N`), first derivatives
/// (`dN/du`), and second derivatives (`d^2N/du^2`) at `u in [0, 1]`, returning `(span, N, dN, d2N)`
/// for control points `span - 2 ..= span` (Piegl & Tiller Algorithm A2.3).
#[must_use]
pub fn eval_quadratic_basis_derivs(
    num_control_points: usize,
    knots: &[f32],
    u: f32,
) -> (usize, [f32; 3], [f32; 3], [f32; 3]) {
    let p = QUADRATIC_DEGREE;
    let n = num_control_points;
    let u_clamped = u.clamp(knots[p], knots[n]);

    let span = if u_clamped >= knots[n] {
        n - 1
    } else {
        let mut lo = p;
        let mut hi = n;
        let mut mid = (lo + hi) / 2;
        while u_clamped < knots[mid] || u_clamped >= knots[mid + 1] {
            if u_clamped < knots[mid] {
                hi = mid;
            } else {
                lo = mid;
            }
            mid = (lo + hi) / 2;
        }
        mid
    };

    let mut ndu = [[0.0_f32; 3]; 3];
    let mut left = [0.0_f32; 3];
    let mut right = [0.0_f32; 3];
    ndu[0][0] = 1.0;

    for j in 1..=p {
        left[j] = u_clamped - knots[span + 1 - j];
        right[j] = knots[span + j] - u_clamped;
        let mut saved = 0.0_f32;
        for r in 0..j {
            ndu[j][r] = right[r + 1] + left[j - r];
            let denom = ndu[j][r];
            let temp = if denom.abs() > 1.0e-12 {
                ndu[r][j - 1] / denom
            } else {
                0.0
            };
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }

    let mut ders = [[0.0_f32; 3]; 3];
    for j in 0..=p {
        ders[0][j] = ndu[j][p];
    }

    let mut a = [[0.0_f32; 3]; 2];
    for r in 0..=p {
        let mut s1 = 0_usize;
        let mut s2 = 1_usize;
        a[0][0] = 1.0;

        for k in 1..=2_usize {
            let mut d = 0.0_f32;
            let rk = r as isize - k as isize;
            let pk = (p - k) as isize;

            if (r as isize) >= (k as isize) {
                let denom = ndu[(pk + 1) as usize][rk as usize];
                a[s2][0] = if denom.abs() > 1.0e-12 {
                    a[s1][0] / denom
                } else {
                    0.0
                };
                d = a[s2][0] * ndu[rk as usize][pk as usize];
            }

            let j1 = if rk >= -1 { 1 } else { (-rk) as usize };
            let j2 = if (r as isize - 1) <= pk { k - 1 } else { p - r };

            for j in j1..=j2 {
                let idx = (rk + j as isize) as usize;
                let denom = ndu[(pk + 1) as usize][idx];
                a[s2][j] = if denom.abs() > 1.0e-12 {
                    (a[s1][j] - a[s1][j - 1]) / denom
                } else {
                    0.0
                };
                d += a[s2][j] * ndu[idx][pk as usize];
            }

            if (r as isize) <= pk {
                let denom = ndu[(pk + 1) as usize][r];
                a[s2][k] = if denom.abs() > 1.0e-12 {
                    -a[s1][k - 1] / denom
                } else {
                    0.0
                };
                d += a[s2][k] * ndu[r][pk as usize];
            }

            ders[k][r] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }

    let [_, first, second] = &mut ders;
    for (d1, d2) in first.iter_mut().zip(second.iter_mut()).take(p + 1) {
        *d1 *= 2.0;
        *d2 *= 2.0;
    }

    (span, ders[0], ders[1], ders[2])
}

/// Evaluates the 4 active cubic B-spline basis functions (`N`), first derivatives (`dN/du`),
/// and second derivatives (`d^2N/du^2`) at `u in [0, 1]`, returning `(span, N, dN, d2N)`
/// for control points `span - 3 ..= span` (Piegl & Tiller Algorithm A2.3).
#[must_use]
pub fn eval_cubic_basis_derivs(
    num_control_points: usize,
    knots: &[f32],
    u: f32,
) -> (usize, [f32; 4], [f32; 4], [f32; 4]) {
    let p = CUBIC_DEGREE;
    let n = num_control_points;
    let u_clamped = u.clamp(knots[p], knots[n]);

    let span = if u_clamped >= knots[n] {
        n - 1
    } else {
        let mut lo = p;
        let mut hi = n;
        let mut mid = (lo + hi) / 2;
        while u_clamped < knots[mid] || u_clamped >= knots[mid + 1] {
            if u_clamped < knots[mid] {
                hi = mid;
            } else {
                lo = mid;
            }
            mid = (lo + hi) / 2;
        }
        mid
    };

    let mut ndu = [[0.0_f32; 4]; 4];
    let mut left = [0.0_f32; 4];
    let mut right = [0.0_f32; 4];
    ndu[0][0] = 1.0;

    for j in 1..=p {
        left[j] = u_clamped - knots[span + 1 - j];
        right[j] = knots[span + j] - u_clamped;
        let mut saved = 0.0_f32;
        for r in 0..j {
            ndu[j][r] = right[r + 1] + left[j - r];
            let denom = ndu[j][r];
            let temp = if denom.abs() > 1.0e-12 {
                ndu[r][j - 1] / denom
            } else {
                0.0
            };
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }

    let mut ders = [[0.0_f32; 4]; 3];
    for j in 0..=p {
        ders[0][j] = ndu[j][p];
    }

    let mut a = [[0.0_f32; 4]; 2];
    for r in 0..=p {
        let mut s1 = 0_usize;
        let mut s2 = 1_usize;
        a[0][0] = 1.0;

        for k in 1..=2_usize {
            let mut d = 0.0_f32;
            let rk = r as isize - k as isize;
            let pk = (p - k) as isize;

            if (r as isize) >= (k as isize) {
                let denom = ndu[(pk + 1) as usize][rk as usize];
                a[s2][0] = if denom.abs() > 1.0e-12 {
                    a[s1][0] / denom
                } else {
                    0.0
                };
                d = a[s2][0] * ndu[rk as usize][pk as usize];
            }

            let j1 = if rk >= -1 { 1 } else { (-rk) as usize };
            let j2 = if (r as isize - 1) <= pk { k - 1 } else { p - r };

            for j in j1..=j2 {
                let idx = (rk + j as isize) as usize;
                let denom = ndu[(pk + 1) as usize][idx];
                a[s2][j] = if denom.abs() > 1.0e-12 {
                    (a[s1][j] - a[s1][j - 1]) / denom
                } else {
                    0.0
                };
                d += a[s2][j] * ndu[idx][pk as usize];
            }

            if (r as isize) <= pk {
                let denom = ndu[(pk + 1) as usize][r];
                a[s2][k] = if denom.abs() > 1.0e-12 {
                    -a[s1][k - 1] / denom
                } else {
                    0.0
                };
                d += a[s2][k] * ndu[r][pk as usize];
            }

            ders[k][r] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }

    let [_, first, second] = &mut ders;
    for (d1, d2) in first.iter_mut().zip(second.iter_mut()) {
        *d1 *= 3.0;
        *d2 *= 6.0;
    }

    (span, ders[0], ders[1], ders[2])
}

fn rest_orthonormal_dm_inv(xu: Vec3, xv: Vec3) -> [f32; 4] {
    let e1 = xu.normalize_or_zero();
    let n = xu.cross(xv).normalize_or_zero();
    let e2 = n.cross(e1).normalize_or_zero();
    let dm00 = xu.dot(e1);
    let dm10 = xu.dot(e2);
    let dm01 = xv.dot(e1);
    let dm11 = xv.dot(e2);
    let det = dm00 * dm11 - dm01 * dm10;
    if det.abs() > 1.0e-12 {
        let id = 1.0 / det;
        [dm11 * id, -dm01 * id, -dm10 * id, dm00 * id]
    } else {
        [1.0, 0.0, 0.0, 1.0]
    }
}

fn eval_second_fundamental_orthonormal(s: &BSplineSurfaceSample, dm_inv: [f32; 4]) -> [f32; 3] {
    let b00 = s.normal.dot(s.duu);
    let b01 = s.normal.dot(s.duv);
    let b11 = s.normal.dot(s.dvv);
    let [m00, m01, m10, m11] = dm_inv;
    let h00 = m00 * (m00 * b00 + m10 * b01) + m10 * (m00 * b01 + m10 * b11);
    let h11 = m01 * (m01 * b00 + m11 * b01) + m11 * (m01 * b01 + m11 * b11);
    let h01 = m00 * (m01 * b00 + m11 * b01) + m10 * (m01 * b01 + m11 * b11);
    [h00, h01, h11]
}

fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1.0e-8 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_basis_partition_of_unity_and_analytical_derivatives() {
        let n = 6;
        let knots = build_open_uniform_knots(n, CUBIC_DEGREE);
        let eps = 1.0e-3_f32;

        for step in 0..=20 {
            let u = step as f32 / 20.0;
            let (_, val, d1, d2) = eval_cubic_basis_derivs(n, &knots, u);
            let sum_val: f32 = val.iter().sum();
            let sum_d1: f32 = d1.iter().sum();
            let sum_d2: f32 = d2.iter().sum();

            assert!(
                (sum_val - 1.0).abs() < 1.0e-5,
                "partition of unity failed at u={u}: sum={sum_val}"
            );
            assert!(
                sum_d1.abs() < 1.0e-4,
                "first derivative sum non-zero at u={u}: sum={sum_d1}"
            );
            assert!(
                sum_d2.abs() < 1.0e-3,
                "second derivative sum non-zero at u={u}: sum={sum_d2}"
            );

            if u > 0.05 && u < 0.95 {
                let (s_m, v_m, d1_m, _) = eval_cubic_basis_derivs(n, &knots, u - eps);
                let (s_p, v_p, d1_p, _) = eval_cubic_basis_derivs(n, &knots, u + eps);
                let (s_c, _, _, _) = eval_cubic_basis_derivs(n, &knots, u);
                if s_m == s_c && s_p == s_c {
                    for k in 0..4 {
                        let fd1 = (v_p[k] - v_m[k]) / (2.0 * eps);
                        let fd2 = (d1_p[k] - d1_m[k]) / (2.0 * eps);
                        assert!((d1[k] - fd1).abs() < 5.0e-3);
                        assert!((d2[k] - fd2).abs() < 5.0e-2);
                    }
                }
            }
        }
    }

    #[test]
    fn c1_normal_smoothness_across_interior_knot_spans() {
        let mut patch = BSplineClothPatch::rectangular(
            6,
            6,
            Vec3::new(-0.5, 1.0, -0.5),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            120.0,
            0.2,
        );
        // Curve interior control points vertically to produce a non-planar surface
        for j in 0..6 {
            for i in 0..6 {
                let x = i as f32 / 5.0;
                let y = j as f32 / 5.0;
                patch.control_points[j * 6 + i].y += 0.25 * (x * std::f32::consts::PI).sin()
                    + 0.15 * (y * std::f32::consts::PI).sin();
            }
        }

        // Interior knot boundaries for n=6, p=3 are at u = 1/3 and u = 2/3
        let knot_u = 1.0_f32 / 3.0;
        let left = patch.eval_surface(knot_u - 1.0e-4, 0.5);
        let at_knot = patch.eval_surface(knot_u, 0.5);
        let right = patch.eval_surface(knot_u + 1.0e-4, 0.5);

        assert!(left.normal.dot(at_knot.normal) > 0.9999);
        assert!(right.normal.dot(at_knot.normal) > 0.9999);
        assert!(left.du.distance(right.du) < 1.0e-3);
    }

    #[test]
    fn dof_compression_ratio_and_micro_wrinkle_field() {
        let mut patch = BSplineClothPatch::rectangular(
            5,
            5,
            Vec3::new(-0.4, 1.2, -0.4),
            Vec3::new(0.8, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.8),
            100.0,
            0.1,
        );
        let mesh = patch.sample_render_mesh(25, 25);
        let ratio = mesh.positions.len() as f32 / patch.control_point_count() as f32;
        assert!(
            ratio >= 16.0,
            "expected >=16x DOF compression, got {ratio} ({} / {})",
            mesh.positions.len(),
            patch.control_point_count()
        );

        // Compress along U direction to induce micro-wrinkles
        for j in 0..5 {
            for i in 0..5 {
                patch.control_points[j * 5 + i].x *= 0.75;
            }
        }
        let wrinkles = patch.strain_micro_wrinkle_field(9, 9);
        assert_eq!(wrinkles.len(), 81);
        let center = &wrinkles[40];
        assert!(
            center.compression > 0.15,
            "expected compression > 0.15, got {}",
            center.compression
        );
        assert!(center.wrinkle_dir_world.length() > 0.99);
    }

    #[test]
    fn bspline_cloth_stable_gravity_and_capsule_drape() {
        let mut patch = BSplineClothPatch::rectangular(
            5,
            5,
            Vec3::new(-0.4, 1.35, -0.4),
            Vec3::new(0.8, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.8),
            80.0,
            0.15,
        );
        // Pin two opposite corners
        patch.pin_control_point(0, 0);
        patch.pin_control_point(4, 0);

        let capsule = (Vec3::new(0.0, 0.8, 0.0), Vec3::new(0.0, 1.15, 0.0), 0.22);
        let gravity = Vec3::new(0.0, -9.81, 0.0);

        for _ in 0..45 {
            patch.step(1.0 / 60.0, 4, gravity, &[capsule], Some(0.0));
        }

        for (idx, &cp) in patch.control_points.iter().enumerate() {
            assert!(cp.is_finite(), "control point {idx} non-finite: {cp:?}");
            assert!(cp.y >= 0.0, "control point {idx} fell below floor: {cp:?}");
        }

        let mesh = patch.sample_render_mesh(16, 16);
        for (idx, &p) in mesh.positions.iter().enumerate() {
            assert!(p.is_finite(), "sampled vertex {idx} non-finite");
            let closest = closest_point_on_segment(p, capsule.0, capsule.1);
            let dist = p.distance(closest);
            assert!(
                dist + 1.5e-2 >= capsule.2,
                "sampled surface point {idx} penetrated capsule: dist={dist} < {}",
                capsule.2
            );
        }
    }

    #[test]
    fn quadratic_c1_basis_partition_of_unity_and_knot_continuity() {
        let n = 5;
        let knots = build_open_uniform_knots(n, QUADRATIC_DEGREE);
        for step in 0..=20 {
            let u = step as f32 / 20.0;
            let (_, val, d1, d2) = eval_quadratic_basis_derivs(n, &knots, u);
            let sum_val: f32 = val.iter().sum();
            let sum_d1: f32 = d1.iter().sum();
            let sum_d2: f32 = d2.iter().sum();
            assert!((sum_val - 1.0).abs() < 1.0e-5, "sum_val={sum_val}");
            assert!(sum_d1.abs() < 1.0e-4, "sum_d1={sum_d1}");
            assert!(sum_d2.abs() < 1.0e-3, "sum_d2={sum_d2}");
        }

        let mut patch = BSplineClothPatch::rectangular_quadratic(
            5,
            5,
            Vec3::new(-0.5, 1.0, -0.5),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            120.0,
            0.15,
        );
        for j in 0..5 {
            for i in 0..5 {
                patch.control_points[j * 5 + i].y +=
                    0.2 * ((i as f32 / 4.0) * std::f32::consts::PI).sin();
            }
        }
        // Interior knot at u = 1/3 for n=5, p=2
        let knot_u = 1.0_f32 / 3.0;
        let left = patch.eval_surface(knot_u - 1.0e-4, 0.5);
        let at_knot = patch.eval_surface(knot_u, 0.5);
        let right = patch.eval_surface(knot_u + 1.0e-4, 0.5);
        assert!(left.normal.dot(at_knot.normal) > 0.9999);
        assert!(right.normal.dot(at_knot.normal) > 0.9999);
    }

    #[test]
    fn control_cage_extraction_avbd_step_and_o1_upsample_exact_c1_parity() {
        let mut patch = BSplineClothPatch::rectangular_quadratic(
            5,
            5,
            Vec3::new(-0.5, 1.5, -0.5),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            100.0,
            0.1,
        );
        // Pin top edge (j == 0)
        for i in 0..5 {
            patch.pin_control_point(i, 0);
        }

        // Dense 25x25 render mesh = 625 vertices vs 25 control points -> 25x DOF compression
        let res = 25_usize;
        let extraction = patch.extract_grid_control_cage_and_upsample_weights(res, res);
        assert_eq!(extraction.control_points.len(), 25);
        assert_eq!(extraction.upsample_weights.len(), res * res);
        assert_eq!(extraction.to_gpu_cage_bindings().len(), res * res);

        // Step the sparse control cage using AVBD
        let (mut avbd, node_ids) = extraction.to_avbd_world(crate::avbd::AvbdStiffness::Infinite);
        for _ in 0..20 {
            avbd.step(1.0 / 60.0);
        }
        let displacements: Vec<Vec3> = node_ids
            .iter()
            .enumerate()
            .map(|(i, &nid)| avbd.nodes[nid].position - patch.control_points[i])
            .collect();

        let mut out_pos = vec![Vec3::ZERO; res * res];
        let mut out_norm = vec![Vec3::ZERO; res * res];
        patch.apply_control_cage_displacements(
            &displacements,
            &extraction.upsample_weights,
            &mut out_pos,
            &mut out_norm,
        );

        // Compare O(1) upsampled positions & normals against exact analytical eval_surface
        for j in 0..res {
            let v = j as f32 / (res - 1) as f32;
            for i in 0..res {
                let u = i as f32 / (res - 1) as f32;
                let idx = j * res + i;
                let exact = patch.eval_surface(u, v);
                assert!(
                    out_pos[idx].distance(exact.position) < 1.0e-5,
                    "O(1) upsample pos mismatch at ({u},{v})"
                );
                assert!(
                    out_norm[idx].dot(exact.normal) > 0.9999,
                    "O(1) upsample normal mismatch at ({u},{v})"
                );
            }
        }
    }

    #[test]
    fn bspline_cloth_step_ignores_non_finite_and_non_positive_dt() {
        let mut patch = BSplineClothPatch::rectangular(
            5,
            5,
            Vec3::new(-0.4, 1.35, -0.4),
            Vec3::new(0.8, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.8),
            80.0,
            0.15,
        );
        patch.pin_control_point(0, 0);
        patch.pin_control_point(4, 0);

        let capsule = (Vec3::new(0.0, 0.8, 0.0), Vec3::new(0.0, 1.15, 0.0), 0.22);
        let gravity = Vec3::new(0.0, -9.81, 0.0);
        patch.step(1.0 / 60.0, 2, gravity, &[capsule], Some(0.0));

        let cps_before = patch.control_points.clone();
        let prev_before = patch.prev_control_points.clone();

        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.016] {
            patch.step(bad_dt, 4, gravity, &[capsule], Some(0.0));
            assert_eq!(
                patch.control_points, cps_before,
                "control_points mutated on bad dt={bad_dt}"
            );
            assert_eq!(
                patch.prev_control_points, prev_before,
                "prev_control_points mutated on bad dt={bad_dt}"
            );
            assert!(
                patch.control_points.iter().all(|p| p.is_finite()),
                "non-finite control_points after bad dt={bad_dt}"
            );
        }
    }

    #[test]
    fn bspline_cloth_scratch_and_collision_stencil_zero_steady_state_realloc_and_partial_eq() {
        let mut patch = BSplineClothPatch::rectangular(
            6,
            6,
            Vec3::new(-0.5, 1.25, -0.5),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            90.0,
            0.12,
        );
        patch.pin_control_point(0, 0);
        patch.pin_control_point(5, 0);
        let capsule = (Vec3::new(0.0, 0.7, 0.0), Vec3::new(0.0, 1.1, 0.0), 0.22);
        let gravity = Vec3::new(0.0, -9.81, 0.0);

        // Collision stencils are precomputed at construction time.
        assert!(patch.collision_stencils.is_valid_for(6, 6, CUBIC_DEGREE));
        let u_ptr_init = patch.collision_stencils.u_stencils.as_ptr();
        let u_cap_init = patch.collision_stencils.u_stencils.capacity();
        let v_ptr_init = patch.collision_stencils.v_stencils.as_ptr();
        let v_cap_init = patch.collision_stencils.v_stencils.capacity();

        // Warmup step allocates scratch once.
        patch.step(1.0 / 60.0, 3, gravity, &[capsule], Some(0.0));
        let forces_ptr = patch.scratch.forces.as_ptr();
        let forces_cap = patch.scratch.forces.capacity();
        let stiff_ptr = patch.scratch.diag_stiff.as_ptr();
        let stiff_cap = patch.scratch.diag_stiff.capacity();
        assert!(forces_cap >= patch.control_points.len());
        assert!(stiff_cap >= patch.control_points.len());

        for _ in 0..12 {
            patch.step(1.0 / 60.0, 4, gravity, &[capsule], Some(0.0));
            assert_eq!(patch.scratch.forces.as_ptr(), forces_ptr);
            assert_eq!(patch.scratch.forces.capacity(), forces_cap);
            assert_eq!(patch.scratch.diag_stiff.as_ptr(), stiff_ptr);
            assert_eq!(patch.scratch.diag_stiff.capacity(), stiff_cap);
            assert_eq!(patch.collision_stencils.u_stencils.as_ptr(), u_ptr_init);
            assert_eq!(patch.collision_stencils.u_stencils.capacity(), u_cap_init);
            assert_eq!(patch.collision_stencils.v_stencils.as_ptr(), v_ptr_init);
            assert_eq!(patch.collision_stencils.v_stencils.capacity(), v_cap_init);
        }

        // PartialEq must ignore skipped scratch & cached stencil state (e.g., after serde deserialize).
        let mut simulated_deserialized = patch.clone();
        simulated_deserialized.scratch = BSplineScratch::default();
        simulated_deserialized.collision_stencils = GrevilleCollisionStencilCache::default();
        assert_eq!(patch, simulated_deserialized);

        // Lazy rebuild after deserialization must produce bit-identical results.
        patch.step(1.0 / 60.0, 3, gravity, &[capsule], Some(0.0));
        simulated_deserialized.step(1.0 / 60.0, 3, gravity, &[capsule], Some(0.0));
        assert!(simulated_deserialized.collision_stencils.is_valid_for(6, 6, CUBIC_DEGREE));
        assert_eq!(patch.control_points, simulated_deserialized.control_points);
        assert_eq!(
            patch.prev_control_points,
            simulated_deserialized.prev_control_points
        );
    }

    fn reference_uncached_resolve_collisions(
        patch: &mut BSplineClothPatch,
        capsules: &[(Vec3, Vec3, f32)],
        floor_y: Option<f32>,
    ) {
        for (i, cp) in patch.control_points.iter_mut().enumerate() {
            if patch.inv_mass[i] <= 0.0 {
                continue;
            }
            if let Some(fy) = floor_y
                && cp.y < fy + patch.thickness
            {
                cp.y = fy + patch.thickness;
            }
            for &(ca, cb, r) in capsules {
                let eff_r = r + patch.thickness;
                let closest = closest_point_on_segment(*cp, ca, cb);
                let rel = *cp - closest;
                let d2 = rel.length_squared();
                if d2 < eff_r * eff_r {
                    let d = d2.sqrt();
                    let n = if d > 1.0e-6 { rel / d } else { Vec3::Y };
                    *cp = closest + n * eff_r;
                }
            }
        }

        let p = patch.degree;
        let width = p + 1;
        let su_samples = patch.nu + 2;
        let sv_samples = patch.nv + 2;
        for sv_i in 0..sv_samples {
            let v = sv_i as f32 / (sv_samples - 1) as f32;
            for su_i in 0..su_samples {
                let u = su_i as f32 / (su_samples - 1) as f32;
                let (su, bu, _, _) = eval_basis_derivs_for_degree(p, patch.nu, &patch.knots_u, u);
                let (sv, bv, _, _) = eval_basis_derivs_for_degree(p, patch.nv, &patch.knots_v, v);
                let mut pos = Vec3::ZERO;
                for (lv, &b_v) in bv.iter().enumerate().take(width) {
                    let j = sv - p + lv;
                    for (lu, &b_u) in bu.iter().enumerate().take(width) {
                        let i = su - p + lu;
                        pos += patch.control_points[j * patch.nu + i] * (b_u * b_v);
                    }
                }
                let mut target = pos;
                if let Some(fy) = floor_y
                    && target.y < fy + patch.thickness
                {
                    target.y = fy + patch.thickness;
                }
                for &(ca, cb, r) in capsules {
                    let eff_r = r + patch.thickness;
                    let closest = closest_point_on_segment(target, ca, cb);
                    let rel = target - closest;
                    let d2 = rel.length_squared();
                    if d2 < eff_r * eff_r {
                        let d = d2.sqrt();
                        let n = if d > 1.0e-6 { rel / d } else { Vec3::Y };
                        target = closest + n * eff_r;
                    }
                }
                let corr = target - pos;
                if corr.length_squared() <= 1.0e-12 {
                    continue;
                }
                let mut w_sq_sum = 0.0_f32;
                for (lv, &b_v) in bv.iter().enumerate().take(width) {
                    let j = sv - p + lv;
                    for (lu, &b_u) in bu.iter().enumerate().take(width) {
                        let i = su - p + lu;
                        let idx = j * patch.nu + i;
                        if patch.inv_mass[idx] > 0.0 {
                            let w = b_u * b_v;
                            w_sq_sum += w * w;
                        }
                    }
                }
                if w_sq_sum <= 1.0e-10 {
                    continue;
                }
                let inv_w = 1.0 / w_sq_sum;
                for (lv, &b_v) in bv.iter().enumerate().take(width) {
                    let j = sv - p + lv;
                    for (lu, &b_u) in bu.iter().enumerate().take(width) {
                        let i = su - p + lu;
                        let idx = j * patch.nu + i;
                        if patch.inv_mass[idx] > 0.0 {
                            let w = b_u * b_v;
                            patch.control_points[idx] += corr * (w * inv_w);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bspline_cloth_cached_stencil_and_scratch_exact_numerical_parity() {
        let capsule = (Vec3::new(0.0, 0.75, 0.0), Vec3::new(0.0, 1.15, 0.0), 0.24);
        let gravity = Vec3::new(0.0, -9.81, 0.0);

        for quadratic in [false, true] {
            let mut fast = if quadratic {
                BSplineClothPatch::rectangular_quadratic(
                    5,
                    5,
                    Vec3::new(-0.4, 1.3, -0.4),
                    Vec3::new(0.8, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 0.8),
                    85.0,
                    0.14,
                )
            } else {
                BSplineClothPatch::rectangular(
                    5,
                    5,
                    Vec3::new(-0.4, 1.3, -0.4),
                    Vec3::new(0.8, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 0.8),
                    85.0,
                    0.14,
                )
            };
            fast.pin_control_point(0, 0);
            fast.pin_control_point(4, 0);
            let mut reference = fast.clone();

            let dt = 1.0 / 60.0;
            let substeps = 3_u32;
            let sub_dt = dt / (substeps as f32);
            let dt2 = sub_dt * sub_dt;

            for _ in 0..25 {
                fast.step(dt, substeps, gravity, &[capsule], Some(0.0));

                for _ in 0..substeps {
                    reference.scratch = BSplineScratch::default();
                    reference.compute_internal_forces();
                    for i in 0..reference.control_points.len() {
                        let w = reference.inv_mass[i];
                        if w <= 0.0 {
                            reference.prev_control_points[i] = reference.control_points[i];
                            continue;
                        }
                        let vel = (reference.control_points[i] - reference.prev_control_points[i])
                            * reference.damping;
                        reference.prev_control_points[i] = reference.control_points[i];
                        let m = 1.0 / w;
                        let denom = (m + reference.scratch.diag_stiff[i] * dt2).max(1.0e-8);
                        let accel_step =
                            (reference.scratch.forces[i] + m * gravity) * (dt2 / denom);
                        reference.control_points[i] += vel + accel_step;
                    }
                    reference_uncached_resolve_collisions(&mut reference, &[capsule], Some(0.0));
                }
            }

            let mut max_err = 0.0_f32;
            for (&a, &b) in fast
                .control_points
                .iter()
                .zip(reference.control_points.iter())
            {
                max_err = max_err.max(a.distance(b));
            }
            assert!(
                max_err < 1.0e-6,
                "BSplineClothPatch cached vs uncached parity error={max_err} (quadratic={quadratic})"
            );
            assert_eq!(fast.control_points, reference.control_points);
        }
    }
}
