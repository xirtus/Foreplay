//! UE 5.9 `ChaosFlesh`, `ChaosModularVehicle`, `Voronoi`/`PlanarCut`, `NiagaraFluids` & UE 4.27 `Blast`
//! (`chaos_flesh_vehicles_fluids`).
//!
//! Clean-room, deterministic, zero-`unsafe` `MPL-2.0` physics implementations covering:
//! 1. **`ChaosFlesh` Tetrahedral Neo-Hookean XPBD Soft-Body Deformer**
//!    ([`TetSoftBodyParticle`], [`TetrahedronElement`], [`ChaosFleshTetMesh`]):
//!    Mirrors UE 5.9 `FXPBDCorotatedTetrahedralConstraints`, `NeohookeanModel` (`PsiNeohookeanMM` /
//!    `PNeohookeanMM`), and `FBlendedXPBDCorotatedTetrahedralConstraints` using coupled
//!    Macklin & Müller (2021) Neo-Hookean hydrostatic/deviatoric XPBD constraints plus proper-$SO(3)$
//!    SVD polar recovery when $\det(F) \le 0$ so severely crushed or inverted tetrahedra restore
//!    positive rest volume cleanly without NaNs.
//! 2. **`ChaosModularVehicle` Aerofoils, Thrusters & Differential Torque-Curve Drivetrain**
//!    ([`AerofoilSurface`], [`ModularThruster`], [`DifferentialSplitMode`],
//!    [`ArcadeTorqueControl`], [`ModularVehicleDynamics`], [`compute_aerofoil_wrench`]):
//!    Mirrors UE 5.9 `FAerofoilSimModule`, `FThrusterSimModule`, `FTransmissionUtility`,
//!    `FEngineSimModule`, and `FTorqueControlConfig` / `FTargetRotationControlConfig`.
//! 3. **Real-Time 3D Voronoi Half-Space Cell Cutter & `Blast` Hierarchical Stress Solver**
//!    ([`ConvexPolyhedron`], [`VoronoiShardCell`], [`slice_convex_hull_voronoi_cells`],
//!    [`BlastSupportHierarchy`]):
//!    Mirrors UE 5.9 `FVoronoiDiagram` / `FPlanarCells` half-space cell clipping and UE 4.27
//!    `Nv::Blast::ExtStressSolver` / `NvBlastActorSplit` hierarchical parent->child chunk
//!    promotion and world-anchored island detachment.
//! 4. **`NiagaraFluids` 3D Staggered MAC-Grid Eulerian Gas / Fire / Smoke Solver**
//!    ([`NiagaraGasGrid3D`], [`NiagaraGasConfig`], [`GasStepStats`]):
//!    Mirrors UE 5.9 `NiagaraFluids` 3D grid stages (`Grid3D_AdvectVector`, `Grid3D_AdvectScalar`,
//!    `Grid2D_Gas_3DBuoyancy`, `Grid3D_ComputeCurl`, `Grid3D_ComputeDivergence`,
//!    `Grid3D_ComputeGradient`) with MacCormack advection, combustion, Boussinesq buoyancy,
//!    vorticity confinement, and monotonic $L_2$ divergence-reducing pressure projection.

#![forbid(unsafe_code)]

use bevy_math::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

// ============================================================================
// 1. ChaosFlesh Tetrahedral Neo-Hookean + Inversion-Recovering XPBD
// ============================================================================

/// A tetrahedral soft-body vertex particle inside [`ChaosFleshTetMesh`].
///
/// Mirrors vertex mass (`MassAttribute`) and rest/deformed state in UE 5.9 `FFleshCollection`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TetSoftBodyParticle {
    /// Material-space rest position (m).
    pub rest_position: Vec3,
    /// Current world-space position (m).
    pub position: Vec3,
    /// Previous substep position (m) for velocity recovery.
    pub prev_position: Vec3,
    /// Linear velocity (m/s).
    pub velocity: Vec3,
    /// Inverse mass (`1.0 / mass_kg`), or `0.0` for kinematic/pinned vertices.
    pub inv_mass: f32,
}

impl TetSoftBodyParticle {
    /// Construct a dynamic or pinned tetrahedral particle at rest.
    #[must_use]
    pub fn new(rest_position: Vec3, mass_kg: f32) -> Self {
        let inv_mass = if mass_kg > 1e-6 && mass_kg.is_finite() {
            1.0 / mass_kg
        } else {
            0.0
        };
        Self {
            rest_position,
            position: rest_position,
            prev_position: rest_position,
            velocity: Vec3::ZERO,
            inv_mass,
        }
    }

    /// Construct a pinned (`inv_mass = 0`) particle.
    #[must_use]
    pub const fn pinned(rest_position: Vec3) -> Self {
        Self {
            rest_position,
            position: rest_position,
            prev_position: rest_position,
            velocity: Vec3::ZERO,
            inv_mass: 0.0,
        }
    }
}

/// A tetrahedral finite element with cached rest inverse material matrix $D_m^{-1}$
/// and Neo-Hookean Lamé parameters $(\mu, \lambda)$.
///
/// Mirrors a constraint entry in UE 5.9 `Chaos::Softs::FXPBDCorotatedTetrahedralConstraints`
/// and `Chaos::Softs::FGaussSeidelNeohookeanTetrahedralConstraints`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TetrahedronElement {
    /// Vertex indices `[i0, i1, i2, i3]` into [`ChaosFleshTetMesh::particles`].
    pub indices: [usize; 4],
    /// Cached inverse rest shape matrix $D_m^{-1} = [X_1 - X_0, X_2 - X_0, X_3 - X_0]^{-1}$.
    pub dm_inv: Mat3,
    /// Signed rest volume $V_0 = \frac{1}{6} \det(D_m)$.
    pub signed_rest_volume: f32,
    /// Positive rest volume $|V_0|$.
    pub rest_volume: f32,
    /// Lamé shear modulus $\mu = \frac{E}{2(1 + \nu)}$.
    pub mu: f32,
    /// Lamé first parameter $\lambda = \frac{E \nu}{(1 + \nu)(1 - 2\nu)}$.
    pub lambda: f32,
    /// Substep-accumulated deviatoric Lagrange multiplier.
    pub lambda_dev: f32,
    /// Substep-accumulated hydrostatic Lagrange multiplier.
    pub lambda_vol: f32,
}

impl TetrahedronElement {
    /// Build a tetrahedral element from rest vertex positions and isotropic $(E, \nu)$ material properties.
    ///
    /// Returns `None` if the rest tetrahedron is degenerate ($|V_0| \le 10^{-10}$).
    #[must_use]
    pub fn from_rest_positions(
        indices: [usize; 4],
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        youngs_modulus: f32,
        poissons_ratio: f32,
    ) -> Option<Self> {
        let dm = Mat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
        let det = dm.determinant();
        let signed_rest_volume = det / 6.0;
        let rest_volume = signed_rest_volume.abs();
        if !rest_volume.is_finite() || rest_volume <= 1e-10 {
            return None;
        }
        let dm_inv = dm.inverse();
        let e = youngs_modulus.max(1.0);
        let nu = poissons_ratio.clamp(0.0, 0.495);
        let mu = e / (2.0 * (1.0 + nu));
        let lambda = (e * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
        Some(Self {
            indices,
            dm_inv,
            signed_rest_volume,
            rest_volume,
            mu,
            lambda,
            lambda_dev: 0.0,
            lambda_vol: 0.0,
        })
    }

    /// Compute current shape matrix $D_s = [p_1 - p_0, p_2 - p_0, p_3 - p_0]$ and deformation gradient $F = D_s D_m^{-1}$.
    #[must_use]
    pub fn deformation_gradient(&self, particles: &[TetSoftBodyParticle]) -> Mat3 {
        let p0 = particles[self.indices[0]].position;
        let p1 = particles[self.indices[1]].position;
        let p2 = particles[self.indices[2]].position;
        let p3 = particles[self.indices[3]].position;
        let ds = Mat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
        ds * self.dm_inv
    }

    /// Current signed volume relative to rest orientation (`rest_volume * det(F)`).
    #[must_use]
    pub fn current_oriented_volume(&self, particles: &[TetSoftBodyParticle]) -> f32 {
        self.rest_volume * self.det_f(particles)
    }

    /// Deformation gradient determinant $J = \det(F)$.
    #[must_use]
    pub fn det_f(&self, particles: &[TetSoftBodyParticle]) -> f32 {
        self.deformation_gradient(particles).determinant()
    }

    /// Hydrostatic volume constraint $C_{\text{vol}} = \det(F) - (1 + \mu / \lambda)$.
    #[must_use]
    pub fn hydrostatic_constraint(&self, particles: &[TetSoftBodyParticle]) -> f32 {
        let gamma = 1.0 + self.mu / self.lambda.max(1e-6);
        self.det_f(particles) - gamma
    }

    /// Deviatoric Frobenius shear metric $C_{\text{dev,sq}} = \|F\|_F^2 - 3$.
    #[must_use]
    pub fn deviatoric_frobenius_error(&self, particles: &[TetSoftBodyParticle]) -> f32 {
        let f = self.deformation_gradient(particles);
        frobenius_norm_sq(&f) - 3.0
    }
}

/// Tetrahedral Neo-Hookean XPBD soft-body mesh solver (`ChaosFlesh` port).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ChaosFleshTetMesh {
    /// Vertex particle state array.
    pub particles: Vec<TetSoftBodyParticle>,
    /// Tetrahedral finite elements.
    pub elements: Vec<TetrahedronElement>,
    /// Uniform gravity acceleration ($m/s^2$).
    pub gravity: Vec3,
    /// Linear velocity damping rate ($s^{-1}$).
    pub damping: f32,
    /// Number of XPBD sub-steps per frame.
    pub substeps: u32,
    /// Number of Gauss-Seidel constraint passes per sub-step.
    pub solver_iterations: u32,
    /// Optional planar ground floor collision height ($y_{\text{floor}}$).
    pub floor_y: Option<f32>,
}

impl ChaosFleshTetMesh {
    /// Construct a tetrahedral soft-body mesh from rest positions, tetrahedron index tuples,
    /// total density (`kg/m^3`), Young's modulus ($Pa$), and Poisson's ratio $\nu \in [0, 0.495]$.
    #[must_use]
    pub fn new(
        rest_positions: &[Vec3],
        tets: &[[usize; 4]],
        density_kg_m3: f32,
        youngs_modulus: f32,
        poissons_ratio: f32,
    ) -> Self {
        let mut vertex_masses = vec![0.0_f32; rest_positions.len()];
        let mut elements = Vec::with_capacity(tets.len());
        let rho = density_kg_m3.max(1.0);

        for &idx in tets {
            if idx.iter().any(|&i| i >= rest_positions.len()) {
                continue;
            }
            if let Some(elem) = TetrahedronElement::from_rest_positions(
                idx,
                rest_positions[idx[0]],
                rest_positions[idx[1]],
                rest_positions[idx[2]],
                rest_positions[idx[3]],
                youngs_modulus,
                poissons_ratio,
            ) {
                let quarter_mass = 0.25 * elem.rest_volume * rho;
                for &v in &idx {
                    vertex_masses[v] += quarter_mass;
                }
                elements.push(elem);
            }
        }

        let particles = rest_positions
            .iter()
            .zip(vertex_masses.iter())
            .map(|(&pos, &mass)| TetSoftBodyParticle::new(pos, mass.max(1e-4)))
            .collect();

        Self {
            particles,
            elements,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            damping: 1.5,
            substeps: 8,
            solver_iterations: 4,
            floor_y: None,
        }
    }

    /// Pin a vertex (`inv_mass = 0`, velocity cleared).
    pub fn pin_particle(&mut self, index: usize) {
        if let Some(p) = self.particles.get_mut(index) {
            p.inv_mass = 0.0;
            p.velocity = Vec3::ZERO;
        }
    }

    /// Sum of rest element volumes ($m^3$).
    #[must_use]
    pub fn total_rest_volume(&self) -> f32 {
        self.elements.iter().map(|e| e.rest_volume).sum()
    }

    /// Sum of current oriented element volumes ($m^3$).
    #[must_use]
    pub fn total_current_volume(&self) -> f32 {
        self.elements
            .iter()
            .map(|e| e.current_oriented_volume(&self.particles))
            .sum()
    }

    /// Minimum $\det(F)$ across all tetrahedral elements.
    #[must_use]
    pub fn min_det_f(&self) -> f32 {
        self.elements
            .iter()
            .map(|e| e.det_f(&self.particles))
            .fold(f32::INFINITY, f32::min)
    }

    /// Count of elements currently inverted ($\det(F) \le 0$).
    #[must_use]
    pub fn inverted_element_count(&self) -> usize {
        self.elements
            .iter()
            .filter(|e| e.det_f(&self.particles) <= 0.0)
            .count()
    }

    /// Advance the tetrahedral soft body by `dt_seconds` using sub-stepped Neo-Hookean XPBD
    /// with automatic proper-$SO(3)$ SVD inversion recovery.
    pub fn step(&mut self, dt_seconds: f32) {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() || self.elements.is_empty() {
            return;
        }
        let substeps = self.substeps.max(1);
        let iters = self.solver_iterations.max(1);
        let sub_dt = dt_seconds / substeps as f32;
        let damp_factor = (-self.damping.max(0.0) * sub_dt).exp();

        for _ in 0..substeps {
            for p in &mut self.particles {
                p.prev_position = p.position;
                if p.inv_mass > 0.0 {
                    p.velocity += self.gravity * sub_dt;
                    p.velocity *= damp_factor;
                    p.position += p.velocity * sub_dt;
                } else {
                    p.velocity = Vec3::ZERO;
                }
            }

            for elem in &mut self.elements {
                elem.lambda_dev = 0.0;
                elem.lambda_vol = 0.0;
            }

            for _ in 0..iters {
                for elem in &mut self.elements {
                    solve_tet_element_xpbd(elem, &mut self.particles, sub_dt);
                }
                if let Some(floor_y) = self.floor_y {
                    for p in &mut self.particles {
                        if p.inv_mass > 0.0 && p.position.y < floor_y {
                            p.position.y = floor_y;
                        }
                    }
                }
            }

            for p in &mut self.particles {
                if p.inv_mass > 0.0 {
                    let vel = (p.position - p.prev_position) / sub_dt;
                    if vel.is_finite() {
                        p.velocity = vel;
                    }
                } else {
                    p.velocity = Vec3::ZERO;
                }
            }
        }
    }
}

#[inline]
fn frobenius_norm_sq(m: &Mat3) -> f32 {
    m.x_axis.length_squared() + m.y_axis.length_squared() + m.z_axis.length_squared()
}

#[inline]
fn matrix_cofactor(f: &Mat3) -> Mat3 {
    Mat3::from_cols(
        f.y_axis.cross(f.z_axis),
        f.z_axis.cross(f.x_axis),
        f.x_axis.cross(f.y_axis),
    )
}

#[inline]
fn gradients_from_matrix(df: &Mat3, dm_inv_t: &Mat3) -> [Vec3; 4] {
    let g = *df * *dm_inv_t;
    let g1 = g.x_axis;
    let g2 = g.y_axis;
    let g3 = g.z_axis;
    let g0 = -(g1 + g2 + g3);
    [g0, g1, g2, g3]
}

/// Extract the proper rotation $R \in SO(3)$ ($\det(R) = +1$) closest to $F$ via signed
/// 3x3 Jacobi SVD of $F^T F$, handling inverted ($\det(F) < 0$) and rank-deficient matrices.
#[must_use]
fn proper_rotation_so3(f: &Mat3) -> Mat3 {
    let ata = f.transpose() * *f;
    let mut d = [
        [ata.x_axis.x, ata.y_axis.x, ata.z_axis.x],
        [ata.x_axis.y, ata.y_axis.y, ata.z_axis.y],
        [ata.x_axis.z, ata.y_axis.z, ata.z_axis.z],
    ];
    let mut v = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..12 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = d[p][q];
            if apq.abs() < 1e-10 {
                continue;
            }
            let app = d[p][p];
            let aqq = d[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            d[p][p] = app - t * apq;
            d[q][q] = aqq + t * apq;
            d[p][q] = 0.0;
            d[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = d[r][p];
            let arq = d[r][q];
            d[r][p] = c * arp - s * arq;
            d[p][r] = d[r][p];
            d[r][q] = s * arp + c * arq;
            d[q][r] = d[r][q];
            for row in &mut v {
                let vrp = row[p];
                let vrq = row[q];
                row[p] = c * vrp - s * vrq;
                row[q] = s * vrp + c * vrq;
            }
        }
    }

    let mut cols = [
        Vec3::new(v[0][0], v[1][0], v[2][0]),
        Vec3::new(v[0][1], v[1][1], v[2][1]),
        Vec3::new(v[0][2], v[1][2], v[2][2]),
    ];
    let mut vals = [d[0][0].max(0.0), d[1][1].max(0.0), d[2][2].max(0.0)];

    // Sort eigenvalues descending so index 2 holds the smallest singular value.
    for i in 0..2 {
        for j in (i + 1)..3 {
            if vals[j] > vals[i] {
                vals.swap(i, j);
                cols.swap(i, j);
            }
        }
    }
    if cols[0].cross(cols[1]).dot(cols[2]) < 0.0 {
        cols[2] = -cols[2];
    }
    let v_mat = Mat3::from_cols(cols[0], cols[1], cols[2]);
    let s0 = vals[0].sqrt();
    let s1 = vals[1].sqrt();
    let s2 = vals[2].sqrt();

    let fv0 = *f * cols[0];
    let fv1 = *f * cols[1];
    let fv2 = *f * cols[2];

    if s0 <= 1e-6 {
        return Mat3::IDENTITY;
    }

    let u0 = (fv0 / s0).normalize_or_zero();
    let u1 = if s1 > 1e-6 {
        let proj = fv1 / s1;
        let ortho = proj - u0 * u0.dot(proj);
        if ortho.length_squared() > 1e-10 {
            ortho.normalize()
        } else {
            any_perpendicular_unit(u0)
        }
    } else {
        any_perpendicular_unit(u0)
    };
    let mut u2 = u0.cross(u1).normalize_or_zero();
    if s2 > 1e-6 && f.determinant() >= 0.0 {
        let candidate = fv2 / s2;
        if candidate.dot(u2) < 0.0 {
            u2 = -u2;
        }
    }

    let u_mat = Mat3::from_cols(u0, u1, u2);
    let r = u_mat * v_mat.transpose();
    if r.is_finite() { r } else { Mat3::IDENTITY }
}

#[inline]
fn any_perpendicular_unit(n: Vec3) -> Vec3 {
    let ref_axis = if n.x.abs() < 0.85 { Vec3::X } else { Vec3::Y };
    ref_axis.cross(n).normalize_or_zero()
}

fn solve_tet_element_xpbd(
    elem: &mut TetrahedronElement,
    particles: &mut [TetSoftBodyParticle],
    sub_dt: f32,
) {
    let idx = elem.indices;
    let w = [
        particles[idx[0]].inv_mass,
        particles[idx[1]].inv_mass,
        particles[idx[2]].inv_mass,
        particles[idx[3]].inv_mass,
    ];
    if w[0] + w[1] + w[2] + w[3] <= 0.0 {
        return;
    }

    let f = elem.deformation_gradient(particles);
    if !f.is_finite() {
        return;
    }
    let j = f.determinant();
    let dm_inv_t = elem.dm_inv.transpose();
    let dt2_vol = (sub_dt * sub_dt * elem.rest_volume).max(1e-12);

    // When J <= inversion threshold, recover proper SO(3) orientation via SVD polar projection
    // before engaging coupled Neo-Hookean hydrostatic/deviatoric XPBD.
    if j <= 1e-3 {
        elem.lambda_dev = 0.0;
        elem.lambda_vol = 0.0;

        let r = proper_rotation_so3(&f);
        let diff = f - r;
        let c_polar = frobenius_norm_sq(&diff).sqrt();
        if c_polar > 1e-6 {
            let df = diff / c_polar;
            let grads = gradients_from_matrix(&df, &dm_inv_t);
            let alpha_p = 1.0 / (elem.mu * dt2_vol);
            let mut denom = alpha_p;
            for k in 0..4 {
                denom += w[k] * grads[k].length_squared();
            }
            if denom > 1e-12 {
                let d_lambda = -c_polar / denom;
                for k in 0..4 {
                    if w[k] > 0.0 {
                        let delta = grads[k] * (w[k] * d_lambda);
                        if delta.is_finite() {
                            particles[idx[k]].position += delta;
                        }
                    }
                }
            }
        }
        return;
    }

    // Coupled 2x2 Macklin & Müller (2021) Neo-Hookean XPBD:
    //   C_dev = ||F||_F (deviatoric energy 0.5 * mu * (||F||_F^2 - 3))
    //   C_vol = det(F) - (1 + mu / lambda)
    let c_dev = frobenius_norm_sq(&f).sqrt();
    if c_dev <= 1e-8 {
        return;
    }
    let gamma = 1.0 + elem.mu / elem.lambda.max(1e-6);
    let c_vol = j - gamma;

    let df_dev = f / c_dev;
    let df_vol = matrix_cofactor(&f);
    let g_dev = gradients_from_matrix(&df_dev, &dm_inv_t);
    let g_vol = gradients_from_matrix(&df_vol, &dm_inv_t);

    let alpha_d = 1.0 / (elem.mu * dt2_vol);
    let alpha_v = 1.0 / (elem.lambda.max(1e-6) * dt2_vol);

    let mut a00 = alpha_d;
    let mut a11 = alpha_v;
    let mut a01 = 0.0_f32;
    for k in 0..4 {
        let wk = w[k];
        if wk > 0.0 {
            a00 += wk * g_dev[k].length_squared();
            a11 += wk * g_vol[k].length_squared();
            a01 += wk * g_dev[k].dot(g_vol[k]);
        }
    }

    let det2 = a00 * a11 - a01 * a01;
    if det2.abs() <= 1e-18 || !det2.is_finite() {
        return;
    }

    let b0 = -c_dev - alpha_d * elem.lambda_dev;
    let b1 = -c_vol - alpha_v * elem.lambda_vol;
    let d_lambda_d = (a11 * b0 - a01 * b1) / det2;
    let d_lambda_v = (a00 * b1 - a01 * b0) / det2;

    if !d_lambda_d.is_finite() || !d_lambda_v.is_finite() {
        return;
    }

    elem.lambda_dev += d_lambda_d;
    elem.lambda_vol += d_lambda_v;

    for k in 0..4 {
        if w[k] > 0.0 {
            let delta = (g_dev[k] * d_lambda_d + g_vol[k] * d_lambda_v) * w[k];
            if delta.is_finite() {
                particles[idx[k]].position += delta;
            }
        }
    }
}

// ============================================================================
// 2. ChaosModularVehicle Aerofoils, Thrusters & Differential Drivetrain
// ============================================================================

/// Classification of an aerodynamic control/downforce surface (`Chaos::EAerofoil`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum AerofoilKind {
    /// Fixed wing or rear downforce spoiler.
    FixedSpoiler,
    /// Roll-controlling main wing (aileron response).
    Wing,
    /// Pitch-controlling horizontal stabilizer.
    Elevator,
    /// Yaw-controlling vertical fin.
    Rudder,
}

/// Aerodynamic lifting/spoiler surface attached at a local chassis lever arm.
///
/// Mirrors UE 5.9 `Chaos::FAerofoilSettings` / `FAerofoilSimModule`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct AerofoilSurface {
    /// Aerofoil surface role.
    pub kind: AerofoilKind,
    /// Local attachment offset from vehicle center of mass (m).
    pub local_offset: Vec3,
    /// Local normal/lift axis (e.g. `Vec3::Y` for wing/spoiler, `Vec3::X` or `Vec3::Z` for rudder).
    pub force_axis: Vec3,
    /// Planform surface area ($m^2$).
    pub area_m2: f32,
    /// Aerofoil camber bias (degrees).
    pub camber_deg: f32,
    /// Static pitch mounting angle (degrees; negative for downforce spoilers).
    pub pitch_offset_deg: f32,
    /// Maximum active control surface deflection (degrees).
    pub max_control_angle_deg: f32,
    /// Stall angle of attack $\alpha_{\text{stall}}$ (degrees, typically ~`16.0`).
    pub stall_angle_deg: f32,
    /// Scalar multiplier on computed lift coefficient $C_L$.
    pub lift_multiplier: f32,
    /// Scalar multiplier on computed drag coefficient $C_D$.
    pub drag_multiplier: f32,
    /// Medium density ($kg/m^3$, sea-level air = `1.225`).
    pub air_density: f32,
}

impl AerofoilSurface {
    /// Construct a high-downforce rear spoiler surface at `local_offset` with negative pitch angle.
    #[must_use]
    pub fn spoiler(local_offset: Vec3, area_m2: f32, negative_pitch_deg: f32) -> Self {
        Self {
            kind: AerofoilKind::FixedSpoiler,
            local_offset,
            force_axis: Vec3::Y,
            area_m2: area_m2.max(0.01),
            camber_deg: 0.0,
            pitch_offset_deg: -negative_pitch_deg.abs(),
            max_control_angle_deg: 10.0,
            stall_angle_deg: 18.0,
            lift_multiplier: 1.0,
            drag_multiplier: 1.0,
            air_density: 1.225,
        }
    }

    /// Construct an aerodynamic wing/elevator/rudder surface.
    #[must_use]
    pub fn wing(kind: AerofoilKind, local_offset: Vec3, force_axis: Vec3, area_m2: f32) -> Self {
        Self {
            kind,
            local_offset,
            force_axis: force_axis.normalize_or(Vec3::Y),
            area_m2: area_m2.max(0.01),
            camber_deg: 2.5,
            pitch_offset_deg: 0.0,
            max_control_angle_deg: 15.0,
            stall_angle_deg: 16.0,
            lift_multiplier: 1.0,
            drag_multiplier: 1.0,
            air_density: 1.225,
        }
    }

    /// Evaluate UE 5.9 `FAerofoilSimModule::CalcLiftCoefficient` with smooth post-stall dropoff.
    #[must_use]
    pub fn lift_coefficient(&self, angle_of_attack_deg: f32, control_angle_deg: f32) -> f32 {
        let stall = self.stall_angle_deg.max(1.0);
        let total = angle_of_attack_deg + self.pitch_offset_deg + self.camber_deg + control_angle_deg;
        if total.abs() > stall * 2.0 {
            return 0.0;
        }
        let peak = 2.0_f32;
        ((total * std::f32::consts::FRAC_PI_2) / stall).sin() * peak * self.lift_multiplier
    }

    /// Evaluate UE 5.9 `FAerofoilSimModule::CalcDragCoefficient` (parasitic + induced drag).
    #[must_use]
    pub fn drag_coefficient(&self, angle_of_attack_deg: f32, control_angle_deg: f32) -> f32 {
        let mut aoa = angle_of_attack_deg + self.pitch_offset_deg;
        if aoa > 90.0 {
            aoa = 180.0 - aoa;
        } else if aoa < -90.0 {
            aoa = -180.0 - aoa;
        }
        let stall = self.stall_angle_deg.max(1.0);
        let total_ctrl = self.camber_deg + control_angle_deg;
        let ratio = (aoa + total_ctrl) / (stall + total_ctrl.abs());
        (0.05 + ratio * ratio) * self.drag_multiplier
    }
}

/// Result of evaluating an [`AerofoilSurface`] in world space.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct AerofoilWrench {
    /// Net world-space aerodynamic force (N).
    pub force_world: Vec3,
    /// Net world-space torque about vehicle COM (N·m).
    pub torque_world: Vec3,
    /// Computed angle of attack $\alpha$ (degrees).
    pub angle_of_attack_deg: f32,
    /// Lift coefficient $C_L(\alpha)$.
    pub lift_coefficient: f32,
    /// Drag coefficient $C_D(\alpha)$.
    pub drag_coefficient: f32,
    /// Dynamic air pressure $q = \frac{1}{2}\rho v^2$ (Pa).
    pub dynamic_pressure_pa: f32,
}

/// Evaluate world-space aerodynamic force and lever-arm torque for an [`AerofoilSurface`].
///
/// Mirrors UE 5.9 `FAerofoilSimModule::GetForce` + `UChaosVehicleSimulation::ApplyAerofoilForces`.
#[must_use]
pub fn compute_aerofoil_wrench(
    surface: &AerofoilSurface,
    body_orientation: Quat,
    body_velocity: Vec3,
    angular_velocity: Vec3,
    control_input: f32,
) -> AerofoilWrench {
    let world_offset = body_orientation * surface.local_offset;
    let point_vel_world = body_velocity + angular_velocity.cross(world_offset);
    let local_vel = body_orientation.inverse() * point_vel_world;
    let speed_sq = local_vel.length_squared();

    if speed_sq <= 1e-6 {
        return AerofoilWrench {
            force_world: Vec3::ZERO,
            torque_world: Vec3::ZERO,
            angle_of_attack_deg: 0.0,
            lift_coefficient: 0.0,
            drag_coefficient: 0.0,
            dynamic_pressure_pa: 0.0,
        };
    }

    let airflow_normal = -local_vel / speed_sq.sqrt();
    let force_axis = surface.force_axis.normalize_or(Vec3::Y);
    let dot_up = force_axis.dot(airflow_normal).clamp(-1.0, 1.0);
    let aoa_deg = dot_up.asin().to_degrees();
    let ctrl_deg = control_input.clamp(-1.0, 1.0) * surface.max_control_angle_deg;

    let q = 0.5 * surface.air_density.max(0.0) * speed_sq;
    let cl = surface.lift_coefficient(aoa_deg, ctrl_deg);
    let cd = surface.drag_coefficient(aoa_deg, ctrl_deg);

    let common = surface.area_m2.max(0.0) * q;
    let local_force = force_axis * (common * cl) + airflow_normal * (common * cd);
    let force_world = body_orientation * local_force;
    let torque_world = world_offset.cross(force_world);

    AerofoilWrench {
        force_world,
        torque_world,
        angle_of_attack_deg: aoa_deg,
        lift_coefficient: cl,
        drag_coefficient: cd,
        dynamic_pressure_pa: q,
    }
}

/// Vectorable rocket/jet/VTOL thruster module (`Chaos::FThrusterSimModule`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ModularThruster {
    /// Local attachment point relative to COM (m).
    pub local_offset: Vec3,
    /// Nominal thrust direction in vehicle local space.
    pub force_axis: Vec3,
    /// Gimbal pivot axis in vehicle local space.
    pub steering_axis: Vec3,
    /// Maximum continuous thrust force (N).
    pub max_thrust_force: f32,
    /// Maximum gimbal deflection angle (degrees).
    pub max_steering_angle_deg: f32,
    /// Extra multiplier added when boost is active (`1.0 + boost * boost_multiplier`).
    pub boost_multiplier: f32,
    /// Soft speed taper cap (m/s); `0.0` disables speed limiting.
    pub max_speed: f32,
    /// Whether vectoring/gimbal steering is enabled.
    pub steering_enabled: bool,
}

impl ModularThruster {
    /// Evaluate world-space `(force, torque)` produced by this thruster.
    #[must_use]
    pub fn evaluate_wrench(
        &self,
        body_orientation: Quat,
        body_velocity: Vec3,
        throttle: f32,
        boost: f32,
        steering_input: f32,
    ) -> (Vec3, Vec3) {
        let throttle = throttle.clamp(-1.0, 1.0);
        let boost = boost.clamp(0.0, 1.0);
        let steer_rad = if self.steering_enabled {
            (steering_input.clamp(-1.0, 1.0) * self.max_steering_angle_deg).to_radians()
        } else {
            0.0
        };
        let gimbal = Quat::from_axis_angle(self.steering_axis.normalize_or(Vec3::Y), steer_rad);
        let dir_local = gimbal * self.force_axis.normalize_or(Vec3::X);

        let speed_scale = if self.max_speed > 1e-3 {
            let speed = body_velocity.length();
            (1.0 - (speed / self.max_speed).clamp(0.0, 1.0)).max(0.0)
        } else {
            1.0
        };

        let mag = self.max_thrust_force * throttle * (1.0 + boost * self.boost_multiplier) * speed_scale;
        let force_world = body_orientation * (dir_local * mag);
        let torque_world = (body_orientation * self.local_offset).cross(force_world);
        (force_world, torque_world)
    }
}

/// Differential torque-routing behavior across an axle (`#043`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum DifferentialSplitMode {
    /// Standard open differential: always divides axle torque 50/50 regardless of wheel slip.
    Open,
    /// Solid locked spool: transfers torque strictly proportional to wheel traction capacity.
    LockedSpool,
    /// Helical/Torsen limited-slip differential routing up to `bias_ratio`:1 toward high-traction wheel.
    LimitedSlipTorsen { bias_ratio: f32 },
}

impl DifferentialSplitMode {
    /// Split `axle_torque` into `(left_torque, right_torque)` conserving `left + right == axle_torque`.
    #[must_use]
    pub fn split_axle_torque(
        &self,
        axle_torque: f32,
        left_traction: f32,
        right_traction: f32,
    ) -> (f32, f32) {
        let tl = left_traction.max(0.0);
        let tr = right_traction.max(0.0);
        match *self {
            Self::Open => (0.5 * axle_torque, 0.5 * axle_torque),
            Self::LockedSpool => {
                let sum = tl + tr;
                if sum <= 1e-6 {
                    (0.5 * axle_torque, 0.5 * axle_torque)
                } else {
                    (axle_torque * (tl / sum), axle_torque * (tr / sum))
                }
            }
            Self::LimitedSlipTorsen { bias_ratio } => {
                let bias = bias_ratio.max(1.0);
                if (tl - tr).abs() <= 1e-6 || (tl + tr) <= 1e-6 {
                    return (0.5 * axle_torque, 0.5 * axle_torque);
                }
                if tl > tr {
                    let ratio = (tl / tr.max(1e-4)).min(bias);
                    let f_l = ratio / (1.0 + ratio);
                    (axle_torque * f_l, axle_torque * (1.0 - f_l))
                } else {
                    let ratio = (tr / tl.max(1e-4)).min(bias);
                    let f_r = ratio / (1.0 + ratio);
                    (axle_torque * (1.0 - f_r), axle_torque * f_r)
                }
            }
        }
    }
}

/// Normalized engine torque-vs-RPM curve point (`FVehicleEngineConfig::TorqueCurve`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TorqueCurvePoint {
    pub rpm: f32,
    pub normalized_torque: f32,
}

/// Piecewise-linear engine torque curve and transmission ratios.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct TorqueCurveDrivetrain {
    pub curve: Vec<TorqueCurvePoint>,
    pub max_torque_nm: f32,
    pub idle_rpm: f32,
    pub max_rpm: f32,
    pub gear_ratios: Vec<f32>,
    pub final_drive_ratio: f32,
    /// `0.0` = FWD, `0.5` = 50/50 AWD, `1.0` = RWD.
    pub front_rear_split: f32,
    pub front_diff: DifferentialSplitMode,
    pub rear_diff: DifferentialSplitMode,
}

impl Default for TorqueCurveDrivetrain {
    fn default() -> Self {
        Self {
            curve: vec![
                TorqueCurvePoint { rpm: 1000.0, normalized_torque: 0.65 },
                TorqueCurvePoint { rpm: 3500.0, normalized_torque: 0.95 },
                TorqueCurvePoint { rpm: 5500.0, normalized_torque: 1.0 },
                TorqueCurvePoint { rpm: 7000.0, normalized_torque: 0.72 },
            ],
            max_torque_nm: 450.0,
            idle_rpm: 1000.0,
            max_rpm: 7000.0,
            gear_ratios: vec![3.2, 2.1, 1.45, 1.08, 0.85],
            final_drive_ratio: 3.7,
            front_rear_split: 0.6,
            front_diff: DifferentialSplitMode::Open,
            rear_diff: DifferentialSplitMode::LimitedSlipTorsen { bias_ratio: 3.5 },
        }
    }
}

impl TorqueCurveDrivetrain {
    /// Sample engine torque (N·m) at `rpm` and `throttle` $\in [0, 1]$.
    #[must_use]
    pub fn sample_engine_torque(&self, rpm: f32, throttle: f32) -> f32 {
        let throttle = throttle.clamp(0.0, 1.0);
        if self.curve.is_empty() || throttle <= 0.0 {
            return 0.0;
        }
        let clamped_rpm = rpm.clamp(self.idle_rpm, self.max_rpm);
        let norm = if clamped_rpm <= self.curve[0].rpm {
            self.curve[0].normalized_torque
        } else if clamped_rpm >= self.curve[self.curve.len() - 1].rpm {
            self.curve[self.curve.len() - 1].normalized_torque
        } else {
            let mut val = self.curve[0].normalized_torque;
            for win in self.curve.windows(2) {
                let a = win[0];
                let b = win[1];
                if clamped_rpm >= a.rpm && clamped_rpm <= b.rpm {
                    let span = (b.rpm - a.rpm).max(1e-3);
                    let t = (clamped_rpm - a.rpm) / span;
                    val = a.normalized_torque + t * (b.normalized_torque - a.normalized_torque);
                    break;
                }
            }
            val
        };
        throttle * self.max_torque_nm * norm.clamp(0.0, 2.0)
    }

    /// Distribute engine torque through gearbox, center split, and front/rear differentials
    /// to `[front_left, front_right, rear_left, rear_right]`.
    #[must_use]
    pub fn distribute_wheel_torques(
        &self,
        gear_index_1based: usize,
        engine_rpm: f32,
        throttle: f32,
        tractions: [f32; 4],
    ) -> [f32; 4] {
        let ratio = if gear_index_1based == 0 {
            0.0
        } else {
            self.gear_ratios
                .get(gear_index_1based - 1)
                .copied()
                .unwrap_or(1.0)
                * self.final_drive_ratio
        };
        let total_drive = self.sample_engine_torque(engine_rpm, throttle) * ratio;
        let rear_frac = self.front_rear_split.clamp(0.0, 1.0);
        let front_frac = 1.0 - rear_frac;
        let (fl, fr) = self
            .front_diff
            .split_axle_torque(total_drive * front_frac, tractions[0], tractions[1]);
        let (rl, rr) = self
            .rear_diff
            .split_axle_torque(total_drive * rear_frac, tractions[2], tractions[3]);
        [fl, fr, rl, rr]
    }
}

/// Airborne arcade torque & target-up attitude stabilization (`Chaos::FTorqueControlConfig` +
/// `FTargetRotationControlConfig`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ArcadeTorqueControl {
    pub enabled: bool,
    pub roll_torque_scaling: f32,
    pub pitch_torque_scaling: f32,
    pub yaw_torque_scaling: f32,
    pub rotation_damping: f32,
    pub auto_level_stiffness: f32,
    pub auto_level_damping: f32,
    pub max_auto_level_torque: f32,
}

impl Default for ArcadeTorqueControl {
    fn default() -> Self {
        Self {
            enabled: true,
            roll_torque_scaling: 2500.0,
            pitch_torque_scaling: 2500.0,
            yaw_torque_scaling: 1800.0,
            rotation_damping: 350.0,
            auto_level_stiffness: 1800.0,
            auto_level_damping: 300.0,
            max_auto_level_torque: 4500.0,
        }
    }
}

impl ArcadeTorqueControl {
    /// Compute world-space stabilization + pilot roll/pitch/yaw torque (N·m).
    #[must_use]
    pub fn compute_torque(
        &self,
        orientation: Quat,
        angular_velocity: Vec3,
        roll_input: f32,
        pitch_input: f32,
        yaw_input: f32,
    ) -> Vec3 {
        if !self.enabled {
            return Vec3::ZERO;
        }
        // Foreplay vehicle local basis: +X = right, +Y = up, -Z = forward (consistent with Quat identity)
        let local_right = orientation * Vec3::X;
        let local_up = orientation * Vec3::Y;
        let local_forward = orientation * Vec3::NEG_Z;

        let mut torque = local_forward * (roll_input.clamp(-1.0, 1.0) * self.roll_torque_scaling)
            + local_right * (pitch_input.clamp(-1.0, 1.0) * self.pitch_torque_scaling)
            + local_up * (yaw_input.clamp(-1.0, 1.0) * self.yaw_torque_scaling)
            - angular_velocity * self.rotation_damping;

        if self.auto_level_stiffness > 0.0 {
            let align = Quat::from_rotation_arc(local_up.normalize_or(Vec3::Y), Vec3::Y);
            let (axis, angle) = align.to_axis_angle();
            if angle.is_finite() && angle > 1e-5 {
                let rate = angular_velocity.dot(axis);
                let mag = (angle * self.auto_level_stiffness - rate * self.auto_level_damping)
                    .clamp(-self.max_auto_level_torque, self.max_auto_level_torque);
                torque += axis * mag;
            }
        }
        torque
    }
}

/// Control inputs to [`ModularVehicleDynamics::step`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct ModularVehicleInput {
    pub throttle: f32,
    pub boost: f32,
    pub steering: f32,
    pub roll: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub gear_1based: usize,
    pub engine_rpm: f32,
    pub airborne: bool,
    pub wheel_tractions: [f32; 4],
}

/// Telemetry returned from [`ModularVehicleDynamics::step`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct ModularVehicleStepOutput {
    pub net_aero_force: Vec3,
    pub net_aero_torque: Vec3,
    pub net_thruster_force: Vec3,
    pub net_thruster_torque: Vec3,
    pub arcade_torque: Vec3,
    pub wheel_torques: [f32; 4],
}

/// Composable modular vehicle physics body (`ChaosModularVehicle` + `ChaosVehiclesPlugin`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ModularVehicleDynamics {
    pub mass_kg: f32,
    pub inertia_diag: Vec3,
    pub position: Vec3,
    pub orientation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub gravity: Vec3,
    pub aerofoils: Vec<AerofoilSurface>,
    pub thrusters: Vec<ModularThruster>,
    pub drivetrain: TorqueCurveDrivetrain,
    pub arcade_control: ArcadeTorqueControl,
}

impl ModularVehicleDynamics {
    /// Construct a default modular vehicle chassis at `position`.
    #[must_use]
    pub fn new(mass_kg: f32, inertia_diag: Vec3, position: Vec3) -> Self {
        Self {
            mass_kg: mass_kg.max(1.0),
            inertia_diag: inertia_diag.max(Vec3::splat(10.0)),
            position,
            orientation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            aerofoils: Vec::new(),
            thrusters: Vec::new(),
            drivetrain: TorqueCurveDrivetrain::default(),
            arcade_control: ArcadeTorqueControl::default(),
        }
    }

    /// Step aerodynamic surfaces, gimbaled thrusters, drivetrain torque splits, and airborne
    /// stabilization forward by `dt_seconds`.
    pub fn step(&mut self, dt_seconds: f32, input: &ModularVehicleInput) -> ModularVehicleStepOutput {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return ModularVehicleStepOutput::default();
        }

        let mut net_aero_force = Vec3::ZERO;
        let mut net_aero_torque = Vec3::ZERO;
        for foil in &self.aerofoils {
            let ctrl = match foil.kind {
                AerofoilKind::FixedSpoiler => 0.0,
                AerofoilKind::Wing => input.roll,
                AerofoilKind::Elevator => input.pitch,
                AerofoilKind::Rudder => input.yaw,
            };
            let wrench = compute_aerofoil_wrench(
                foil,
                self.orientation,
                self.linear_velocity,
                self.angular_velocity,
                ctrl,
            );
            net_aero_force += wrench.force_world;
            net_aero_torque += wrench.torque_world;
        }

        let mut net_thruster_force = Vec3::ZERO;
        let mut net_thruster_torque = Vec3::ZERO;
        for thruster in &self.thrusters {
            let (f, t) = thruster.evaluate_wrench(
                self.orientation,
                self.linear_velocity,
                input.throttle,
                input.boost,
                input.steering,
            );
            net_thruster_force += f;
            net_thruster_torque += t;
        }

        let arcade_torque = if input.airborne {
            self.arcade_control.compute_torque(
                self.orientation,
                self.angular_velocity,
                input.roll,
                input.pitch,
                input.yaw,
            )
        } else {
            Vec3::ZERO
        };

        let wheel_torques = self.drivetrain.distribute_wheel_torques(
            input.gear_1based,
            input.engine_rpm,
            input.throttle,
            input.wheel_tractions,
        );

        let total_force = self.gravity * self.mass_kg + net_aero_force + net_thruster_force;
        let total_torque = net_aero_torque + net_thruster_torque + arcade_torque;

        self.linear_velocity += (total_force / self.mass_kg) * dt_seconds;
        self.position += self.linear_velocity * dt_seconds;

        let local_torque = self.orientation.inverse() * total_torque;
        let local_alpha = local_torque / self.inertia_diag;
        self.angular_velocity += (self.orientation * local_alpha) * dt_seconds;
        let omega_len = self.angular_velocity.length();
        if omega_len > 1e-6 {
            let dq = Quat::from_axis_angle(self.angular_velocity / omega_len, omega_len * dt_seconds);
            self.orientation = (dq * self.orientation).normalize();
        }

        ModularVehicleStepOutput {
            net_aero_force,
            net_aero_torque,
            net_thruster_force,
            net_thruster_torque,
            arcade_torque,
            wheel_torques,
        }
    }
}

// ============================================================================
// 3. 3D Voronoi Half-Space Convex Cell Cutter & Blast Support Stress Hierarchy
// ============================================================================

/// Watertight B-Rep convex polyhedron supporting exact half-space clipping and volume integration.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct ConvexPolyhedron {
    /// Unique vertex positions in local/world space.
    pub vertices: Vec<Vec3>,
    /// Counter-clockwise outward-wound polygon vertex loops.
    pub faces: Vec<Vec<usize>>,
    /// Neighbor Voronoi seed index that created each clipped face (`None` for exterior faces).
    pub face_neighbor_ids: Vec<Option<usize>>,
}

impl ConvexPolyhedron {
    /// Construct a closed, outward-wound axis-aligned box `[min, max]`.
    #[must_use]
    pub fn from_aabb(min: Vec3, max: Vec3) -> Self {
        let vertices = vec![
            Vec3::new(min.x, min.y, min.z), // 0
            Vec3::new(max.x, min.y, min.z), // 1
            Vec3::new(max.x, max.y, min.z), // 2
            Vec3::new(min.x, max.y, min.z), // 3
            Vec3::new(min.x, min.y, max.z), // 4
            Vec3::new(max.x, min.y, max.z), // 5
            Vec3::new(max.x, max.y, max.z), // 6
            Vec3::new(min.x, max.y, max.z), // 7
        ];
        // Every face is wound counter-clockwise when viewed from outside the box.
        let faces = vec![
            vec![0, 3, 2, 1], // -Z
            vec![4, 5, 6, 7], // +Z
            vec![0, 1, 5, 4], // -Y
            vec![3, 7, 6, 2], // +Y
            vec![0, 4, 7, 3], // -X
            vec![1, 2, 6, 5], // +X
        ];
        let face_neighbor_ids = vec![None; 6];
        Self {
            vertices,
            faces,
            face_neighbor_ids,
        }
    }

    /// True if this polyhedron has no remaining faces.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.faces.is_empty() || self.vertices.len() < 4
    }

    /// Compute exact signed volume and centroid via the Divergence Theorem over fan-triangulated faces.
    #[must_use]
    pub fn volume_and_centroid(&self) -> (f32, Vec3) {
        if self.is_empty() {
            return (0.0, Vec3::ZERO);
        }
        let inv_n = 1.0 / self.vertices.len() as f32;
        let origin = self.vertices.iter().copied().sum::<Vec3>() * inv_n;

        let mut total_vol = 0.0_f32;
        let mut weighted_centroid = Vec3::ZERO;
        for face in &self.faces {
            if face.len() < 3 {
                continue;
            }
            let a = self.vertices[face[0]] - origin;
            for k in 1..(face.len() - 1) {
                let b = self.vertices[face[k]] - origin;
                let c = self.vertices[face[k + 1]] - origin;
                let tet_vol = a.dot(b.cross(c)) / 6.0;
                let tet_centroid = origin + (a + b + c) * 0.25;
                total_vol += tet_vol;
                weighted_centroid += tet_centroid * tet_vol;
            }
        }
        if total_vol.abs() <= 1e-10 {
            return (0.0, origin);
        }
        (total_vol.abs(), weighted_centroid / total_vol)
    }

    /// Area and centroid of a face by index.
    #[must_use]
    pub fn face_area_and_centroid(&self, face_idx: usize) -> (f32, Vec3) {
        let Some(face) = self.faces.get(face_idx) else {
            return (0.0, Vec3::ZERO);
        };
        if face.len() < 3 {
            return (0.0, Vec3::ZERO);
        }
        let v0 = self.vertices[face[0]];
        let mut area_sum = 0.0_f32;
        let mut center_sum = Vec3::ZERO;
        for k in 1..(face.len() - 1) {
            let v1 = self.vertices[face[k]];
            let v2 = self.vertices[face[k + 1]];
            let tri_area = 0.5 * (v1 - v0).cross(v2 - v0).length();
            let tri_center = (v0 + v1 + v2) / 3.0;
            area_sum += tri_area;
            center_sum += tri_center * tri_area;
        }
        if area_sum <= 1e-10 {
            return (0.0, v0);
        }
        (area_sum, center_sum / area_sum)
    }

    /// Clip this convex polyhedron against the half-space `dot(p - plane_point, outward_normal) <= 0`.
    pub fn clip_half_space(
        &mut self,
        plane_point: Vec3,
        outward_normal: Vec3,
        neighbor_seed: Option<usize>,
    ) {
        const EPS: f32 = 1e-5;
        let n_len_sq = outward_normal.length_squared();
        if n_len_sq <= 1e-12 || self.is_empty() {
            return;
        }
        let n = outward_normal / n_len_sq.sqrt();
        let dists: Vec<f32> = self
            .vertices
            .iter()
            .map(|&v| n.dot(v - plane_point))
            .collect();

        if dists.iter().all(|&d| d <= EPS) {
            return;
        }
        if dists.iter().all(|&d| d >= -EPS) {
            self.vertices.clear();
            self.faces.clear();
            self.face_neighbor_ids.clear();
            return;
        }

        let mut new_vertices = self.vertices.clone();
        let mut edge_cuts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut cap_points: Vec<usize> = Vec::new();
        let mut new_faces: Vec<Vec<usize>> = Vec::with_capacity(self.faces.len() + 1);
        let mut new_neighbors: Vec<Option<usize>> = Vec::with_capacity(self.faces.len() + 1);

        for (face_idx, face) in self.faces.iter().enumerate() {
            if face.len() < 3 {
                continue;
            }
            let mut out_loop: Vec<usize> = Vec::with_capacity(face.len() + 2);
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                let da = dists[a];
                let db = dists[b];
                if da <= EPS {
                    out_loop.push(a);
                    if da.abs() <= EPS {
                        cap_points.push(a);
                    }
                }
                if (da < -EPS && db > EPS) || (da > EPS && db < -EPS) {
                    let key = if a < b { (a, b) } else { (b, a) };
                    let cut_v = *edge_cuts.entry(key).or_insert_with(|| {
                        let t = (-da / (db - da)).clamp(0.0, 1.0);
                        let pos = new_vertices[a].lerp(new_vertices[b], t);
                        let id = new_vertices.len();
                        new_vertices.push(pos);
                        id
                    });
                    out_loop.push(cut_v);
                    cap_points.push(cut_v);
                }
            }

            out_loop.dedup();
            if out_loop.len() >= 2 && out_loop.first() == out_loop.last() {
                out_loop.pop();
            }
            let all_on_plane = out_loop.iter().all(|&vid| {
                vid < dists.len() && dists[vid].abs() <= EPS || vid >= dists.len()
            });
            if out_loop.len() >= 3 && !all_on_plane {
                new_faces.push(out_loop);
                new_neighbors.push(self.face_neighbor_ids.get(face_idx).copied().flatten());
            }
        }

        // Deduplicate cap points spatially and sort CCW around cap centroid in plane (u, v).
        let mut unique_cap: Vec<usize> = Vec::new();
        for vid in cap_points {
            let p = new_vertices[vid];
            if !unique_cap
                .iter()
                .any(|&u| u == vid || (new_vertices[u] - p).length_squared() <= 1e-10)
            {
                unique_cap.push(vid);
            }
        }

        if unique_cap.len() >= 3 {
            let cap_center = unique_cap
                .iter()
                .map(|&v| new_vertices[v])
                .sum::<Vec3>()
                / unique_cap.len() as f32;
            let u = any_perpendicular_unit(n);
            let v = n.cross(u).normalize();
            unique_cap.sort_by(|&a, &b| {
                let da = new_vertices[a] - cap_center;
                let db = new_vertices[b] - cap_center;
                let ang_a = da.dot(v).atan2(da.dot(u));
                let ang_b = db.dot(v).atan2(db.dot(u));
                ang_a.total_cmp(&ang_b)
            });
            new_faces.push(unique_cap);
            new_neighbors.push(neighbor_seed);
        }

        // Compact unused vertices.
        let mut remap = vec![usize::MAX; new_vertices.len()];
        let mut compacted_verts = Vec::new();
        for face in &mut new_faces {
            for vid in face.iter_mut() {
                if remap[*vid] == usize::MAX {
                    remap[*vid] = compacted_verts.len();
                    compacted_verts.push(new_vertices[*vid]);
                }
                *vid = remap[*vid];
            }
        }

        self.vertices = compacted_verts;
        self.faces = new_faces;
        self.face_neighbor_ids = new_neighbors;
    }
}

/// A watertight convex Voronoi fracture shard produced by [`slice_convex_hull_voronoi_cells`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct VoronoiShardCell {
    pub seed_index: usize,
    pub seed_position: Vec3,
    pub polyhedron: ConvexPolyhedron,
    pub volume: f32,
    pub centroid: Vec3,
    /// Neighbor contact records `(neighbor_seed_index, shared_area, interface_centroid)`.
    pub neighbor_contacts: Vec<(usize, f32, Vec3)>,
}

/// Clip a convex polyhedron against 3D Voronoi seed bisecting planes
/// $\operatorname{dot}(p - \frac{s_i + s_j}{2}, s_j - s_i) \le 0$ to generate exact
/// watertight convex shard cells (`PlanarCut` / `FVoronoiDiagram`).
#[must_use]
pub fn slice_convex_hull_voronoi_cells(
    hull: &ConvexPolyhedron,
    seeds: &[Vec3],
) -> Vec<VoronoiShardCell> {
    if hull.is_empty() || seeds.is_empty() {
        return Vec::new();
    }

    let mut cells = Vec::with_capacity(seeds.len());
    for (i, &si) in seeds.iter().enumerate() {
        let mut poly = hull.clone();
        for (j, &sj) in seeds.iter().enumerate() {
            if i == j {
                continue;
            }
            let diff = sj - si;
            if diff.length_squared() <= 1e-10 {
                continue;
            }
            let midpoint = 0.5 * (si + sj);
            poly.clip_half_space(midpoint, diff, Some(j));
            if poly.is_empty() {
                break;
            }
        }
        let (volume, centroid) = poly.volume_and_centroid();
        if volume <= 1e-7 || poly.is_empty() {
            continue;
        }
        let mut neighbor_contacts = Vec::new();
        for (face_idx, nbr_opt) in poly.face_neighbor_ids.iter().enumerate() {
            if let Some(nbr) = *nbr_opt {
                let (area, face_center) = poly.face_area_and_centroid(face_idx);
                if area > 1e-7 {
                    neighbor_contacts.push((nbr, area, face_center));
                }
            }
        }
        cells.push(VoronoiShardCell {
            seed_index: i,
            seed_position: si,
            polyhedron: poly,
            volume,
            centroid,
            neighbor_contacts,
        });
    }
    cells
}

/// Convenience helper slicing an AABB `[min, max]` against 3D Voronoi seeds.
#[must_use]
pub fn slice_aabb_voronoi_cells(
    min: Vec3,
    max: Vec3,
    seeds: &[Vec3],
) -> Vec<VoronoiShardCell> {
    let hull = ConvexPolyhedron::from_aabb(min, max);
    slice_convex_hull_voronoi_cells(&hull, seeds)
}

/// Hierarchical chunk node inside [`BlastSupportHierarchy`] (`NvBlastChunk`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct BlastChunkNode {
    pub id: u32,
    pub parent_id: Option<u32>,
    pub children: Vec<u32>,
    pub centroid: Vec3,
    pub volume: f32,
    pub mass_kg: f32,
    pub is_world_anchored: bool,
    pub active_chunk: bool,
    pub health: f32,
}

/// Support graph bond connecting two Blast chunks (`NvBlastBond`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct BlastSupportBond {
    pub chunk_a: u32,
    pub chunk_b: u32,
    pub normal: Vec3,
    pub area: f32,
    pub centroid: Vec3,
    /// Maximum normal compressive/tensile stress (Pa-equivalent) before failure.
    pub max_compressive_stress: f32,
    /// Maximum shear/bending stress (Pa-equivalent) before failure.
    pub max_shear_stress: f32,
    pub health: f32,
    pub intact: bool,
    pub last_compressive_stress: f32,
    pub last_shear_stress: f32,
    pub last_combined_stress: f32,
}

/// Stress solver parameters mirroring UE 4.27 `Nv::Blast::ExtStressSolverSettings`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct BlastStressSettings {
    pub hardness: f32,
    pub stress_linear_factor: f32,
    pub stress_angular_factor: f32,
    pub solver_iterations: u32,
    pub gravity: Vec3,
}

impl Default for BlastStressSettings {
    fn default() -> Self {
        Self {
            hardness: 1.0,
            stress_linear_factor: 0.25,
            stress_angular_factor: 0.75,
            solver_iterations: 24,
            gravity: Vec3::new(0.0, -9.81, 0.0),
        }
    }
}

/// Parent->child promotion record emitted when a Blast composite chunk splits.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct BlastPromotionEvent {
    pub parent_id: u32,
    pub promoted_children: Vec<u32>,
}

/// Report emitted from [`BlastSupportHierarchy::solve_stress_and_fracture`].
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct BlastSolverReport {
    pub broken_bonds: Vec<(u32, u32)>,
    pub promotions: Vec<BlastPromotionEvent>,
    pub detached_islands: Vec<Vec<u32>>,
}

/// UE 4.27 `BlastPlugin` hierarchical support-graph compressive/shear stress solver.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct BlastSupportHierarchy {
    pub nodes: BTreeMap<u32, BlastChunkNode>,
    pub bonds: Vec<BlastSupportBond>,
    pub external_forces: BTreeMap<u32, Vec3>,
    pub settings: BlastStressSettings,
}

impl BlastSupportHierarchy {
    /// Create a new empty Blast hierarchy with default settings.
    #[must_use]
    pub fn new(settings: BlastStressSettings) -> Self {
        Self {
            nodes: BTreeMap::new(),
            bonds: Vec::new(),
            external_forces: BTreeMap::new(),
            settings,
        }
    }

    /// Insert a chunk node into the hierarchy.
    pub fn add_node(&mut self, node: BlastChunkNode) {
        let id = node.id;
        let parent = node.parent_id;
        self.nodes.insert(id, node);
        if let Some(pid) = parent
            && let Some(parent_node) = self.nodes.get_mut(&pid)
            && !parent_node.children.contains(&id)
        {
            parent_node.children.push(id);
        }
    }

    /// Add an intact structural support bond between `chunk_a` and `chunk_b`.
    pub fn add_bond(
        &mut self,
        chunk_a: u32,
        chunk_b: u32,
        area: f32,
        max_compressive_stress: f32,
        max_shear_stress: f32,
        health: f32,
    ) {
        let ca = self.nodes.get(&chunk_a).map_or(Vec3::ZERO, |n| n.centroid);
        let cb = self.nodes.get(&chunk_b).map_or(Vec3::ZERO, |n| n.centroid);
        let normal = (cb - ca).normalize_or(Vec3::Y);
        let centroid = 0.5 * (ca + cb);
        self.bonds.push(BlastSupportBond {
            chunk_a,
            chunk_b,
            normal,
            area: area.max(1e-4),
            centroid,
            max_compressive_stress: max_compressive_stress.max(1e-3),
            max_shear_stress: max_shear_stress.max(1e-3),
            health: health.max(1e-3),
            intact: true,
            last_compressive_stress: 0.0,
            last_shear_stress: 0.0,
            last_combined_stress: 0.0,
        });
    }

    /// Apply an external static/impact force vector (N) to a support node.
    pub fn add_external_force(&mut self, chunk_id: u32, force_newtons: Vec3) {
        *self.external_forces.entry(chunk_id).or_insert(Vec3::ZERO) += force_newtons;
    }

    /// Promote an active parent chunk to its immediate children (`NvBlastActorSplit`),
    /// returning the promoted child IDs if any existed.
    pub fn promote_chunk(&mut self, parent_id: u32) -> Option<BlastPromotionEvent> {
        let children = {
            let parent = self.nodes.get_mut(&parent_id)?;
            if !parent.active_chunk || parent.children.is_empty() {
                return None;
            }
            parent.active_chunk = false;
            parent.children.clone()
        };
        for &cid in &children {
            if let Some(child) = self.nodes.get_mut(&cid) {
                child.active_chunk = true;
            }
        }
        Some(BlastPromotionEvent {
            parent_id,
            promoted_children: children,
        })
    }

    /// Solve static linear & angular load paths across intact support bonds, sever overstressed
    /// bonds, promote any fractured composite parents to child chunks, and identify detached islands.
    pub fn solve_stress_and_fracture(&mut self) -> BlastSolverReport {
        let mut disp: BTreeMap<u32, Vec3> = BTreeMap::new();
        let mut rot: BTreeMap<u32, Vec3> = BTreeMap::new();
        for &id in self.nodes.keys() {
            disp.insert(id, Vec3::ZERO);
            rot.insert(id, Vec3::ZERO);
        }

        // Virtual stiffness proportional to bond area over characteristic length.
        let bond_k: Vec<f32> = self
            .bonds
            .iter()
            .map(|b| {
                let ca = self.nodes.get(&b.chunk_a).map_or(Vec3::ZERO, |n| n.centroid);
                let cb = self.nodes.get(&b.chunk_b).map_or(Vec3::ZERO, |n| n.centroid);
                let len = (cb - ca).length().max(0.1);
                (b.area / len).max(1.0)
            })
            .collect();

        // Iterative linear + angular force equilibrium relaxation (ExtStressSolver::update).
        let iters = self.settings.solver_iterations.max(1);
        for _ in 0..iters {
            let mut sum_f: BTreeMap<u32, Vec3> = BTreeMap::new();
            let mut sum_t: BTreeMap<u32, Vec3> = BTreeMap::new();
            let mut sum_k: BTreeMap<u32, f32> = BTreeMap::new();

            for (id, node) in &self.nodes {
                let ext = self.external_forces.get(id).copied().unwrap_or(Vec3::ZERO);
                let grav = if node.is_world_anchored {
                    Vec3::ZERO
                } else {
                    self.settings.gravity * node.mass_kg
                };
                sum_f.insert(*id, ext + grav);
                sum_t.insert(*id, Vec3::ZERO);
                sum_k.insert(*id, 0.0);
            }

            for (bi, bond) in self.bonds.iter().enumerate() {
                if !bond.intact {
                    continue;
                }
                let k = bond_k[bi];
                let pa = self.nodes.get(&bond.chunk_a).map_or(Vec3::ZERO, |n| n.centroid);
                let pb = self.nodes.get(&bond.chunk_b).map_or(Vec3::ZERO, |n| n.centroid);
                let ra = bond.centroid - pa;
                let rb = bond.centroid - pb;

                let ua = disp[&bond.chunk_a] + rot[&bond.chunk_a].cross(ra);
                let ub = disp[&bond.chunk_b] + rot[&bond.chunk_b].cross(rb);
                let f_ab = (ub - ua) * k; // Force exerted on A by B
                let tau_ab = (rot[&bond.chunk_b] - rot[&bond.chunk_a]) * (k * bond.area);

                if let Some(fa) = sum_f.get_mut(&bond.chunk_a) {
                    *fa += f_ab;
                }
                if let Some(fb) = sum_f.get_mut(&bond.chunk_b) {
                    *fb -= f_ab;
                }
                if let Some(ta) = sum_t.get_mut(&bond.chunk_a) {
                    *ta += ra.cross(f_ab) + tau_ab;
                }
                if let Some(tb) = sum_t.get_mut(&bond.chunk_b) {
                    *tb += rb.cross(-f_ab) - tau_ab;
                }
                *sum_k.entry(bond.chunk_a).or_insert(0.0) += k;
                *sum_k.entry(bond.chunk_b).or_insert(0.0) += k;
            }

            for (id, node) in &self.nodes {
                if node.is_world_anchored {
                    continue;
                }
                let k_tot = sum_k[id];
                if k_tot > 1e-6 {
                    let df = sum_f[id] / k_tot;
                    let dt = sum_t[id] / (k_tot * node.volume.max(0.1));
                    if let Some(u) = disp.get_mut(id) {
                        *u += df * 0.65;
                    }
                    if let Some(r) = rot.get_mut(id) {
                        *r += dt * 0.5;
                    }
                }
            }
        }

        // Compute per-bond normal compressive stress & shear/angular stress and sever overstressed bonds.
        let mut report = BlastSolverReport::default();
        let hardness = self.settings.hardness.max(1e-4);
        let mut impacted_parents: BTreeSet<u32> = BTreeSet::new();

        for (bi, bond) in self.bonds.iter_mut().enumerate() {
            if !bond.intact {
                continue;
            }
            let k = bond_k[bi];
            let pa = self.nodes.get(&bond.chunk_a).map_or(Vec3::ZERO, |n| n.centroid);
            let pb = self.nodes.get(&bond.chunk_b).map_or(Vec3::ZERO, |n| n.centroid);
            let ra = bond.centroid - pa;
            let rb = bond.centroid - pb;

            let ua = disp[&bond.chunk_a] + rot[&bond.chunk_a].cross(ra);
            let ub = disp[&bond.chunk_b] + rot[&bond.chunk_b].cross(rb);
            let f_ab = (ub - ua) * k;
            let f_normal = f_ab.dot(bond.normal);
            let f_shear = (f_ab - bond.normal * f_normal).length();
            let ang_torque = (rot[&bond.chunk_b] - rot[&bond.chunk_a]).length() * k * bond.area;

            let comp_stress = f_normal.abs() / bond.area;
            let shear_stress = f_shear / bond.area;
            let angular_stress = ang_torque / bond.area.powf(1.5).max(1e-4);
            let combined = (comp_stress.max(shear_stress) * self.settings.stress_linear_factor
                + angular_stress * self.settings.stress_angular_factor)
                / hardness;

            bond.last_compressive_stress = comp_stress;
            bond.last_shear_stress = shear_stress;
            bond.last_combined_stress = combined;

            if comp_stress > bond.max_compressive_stress
                || shear_stress > bond.max_shear_stress
                || combined > bond.health
            {
                bond.intact = false;
                bond.health = 0.0;
                report.broken_bonds.push((bond.chunk_a, bond.chunk_b));
                impacted_parents.insert(bond.chunk_a);
                impacted_parents.insert(bond.chunk_b);
            }
        }

        // Hierarchical parent -> child chunk promotion whenever an active composite chunk loses a bond
        // or its parent health drops below zero.
        let candidate_ids: Vec<u32> = self.nodes.keys().copied().collect();
        for id in candidate_ids {
            let should_promote = {
                let node = &self.nodes[&id];
                let child_broken = node
                    .children
                    .iter()
                    .any(|cid| impacted_parents.contains(cid));
                node.active_chunk
                    && !node.children.is_empty()
                    && (impacted_parents.contains(&id) || child_broken || node.health <= 0.0)
            };
            if should_promote && let Some(ev) = self.promote_chunk(id) {
                report.promotions.push(ev);
            }
        }

        // Discover connected support components unreachable from world-anchored nodes.
        let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for &id in self.nodes.keys() {
            adj.insert(id, Vec::new());
        }
        for bond in &self.bonds {
            if bond.intact {
                adj.entry(bond.chunk_a).or_default().push(bond.chunk_b);
                adj.entry(bond.chunk_b).or_default().push(bond.chunk_a);
            }
        }

        let mut anchored_reachable = BTreeSet::new();
        let mut queue = VecDeque::new();
        for (&id, node) in &self.nodes {
            if node.is_world_anchored {
                anchored_reachable.insert(id);
                queue.push_back(id);
            }
        }
        while let Some(curr) = queue.pop_front() {
            if let Some(nbrs) = adj.get(&curr) {
                for &nbr in nbrs {
                    if anchored_reachable.insert(nbr) {
                        queue.push_back(nbr);
                    }
                }
            }
        }

        let mut visited = BTreeSet::new();
        for &id in self.nodes.keys() {
            if anchored_reachable.contains(&id) || !visited.insert(id) {
                continue;
            }
            let mut island = Vec::new();
            let mut comp_q = VecDeque::new();
            comp_q.push_back(id);
            while let Some(curr) = comp_q.pop_front() {
                island.push(curr);
                if let Some(nbrs) = adj.get(&curr) {
                    for &nbr in nbrs {
                        if !anchored_reachable.contains(&nbr) && visited.insert(nbr) {
                            comp_q.push_back(nbr);
                        }
                    }
                }
            }
            island.sort_unstable();
            report.detached_islands.push(island);
        }

        report
    }
}

// ============================================================================
// 4. NiagaraFluids 3D Staggered MAC-Grid Eulerian Gas / Fire / Smoke Solver
// ============================================================================

/// Configuration parameters for [`NiagaraGasGrid3D`] (`NiagaraFluids`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct NiagaraGasConfig {
    /// Grid resolution `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Voxel spacing $h$ (m).
    pub cell_size: f32,
    /// Boussinesq thermal upward buoyancy strength per unit temperature.
    pub buoyancy_alpha: f32,
    /// Soot/smoke gravitational settling weight per unit density.
    pub density_weight_beta: f32,
    /// Ambient reference temperature.
    pub ambient_temperature: f32,
    /// Exponential temperature cooling rate ($s^{-1}$).
    pub cooling_rate: f32,
    /// Exponential smoke density dissipation rate ($s^{-1}$).
    pub density_dissipation: f32,
    /// Exponential velocity damping rate ($s^{-1}$).
    pub velocity_dissipation: f32,
    /// Vorticity confinement coefficient $\varepsilon_{\text{vort}}$.
    pub vorticity_confinement: f32,
    /// Minimum temperature for fuel combustion ignition.
    pub combustion_ignition_temp: f32,
    /// Fuel burn rate ($s^{-1}$).
    pub combustion_burn_rate: f32,
    /// Heat released per unit burned fuel.
    pub combustion_heat_release: f32,
    /// Smoke soot produced per unit burned fuel.
    pub combustion_soot_yield: f32,
    /// Number of symmetric Jacobi/Richardson pressure projection passes per step.
    pub pressure_iterations: u32,
    /// Enable error-compensated MacCormack advection with min/max clamp.
    pub use_maccormack: bool,
}

impl Default for NiagaraGasConfig {
    fn default() -> Self {
        Self {
            dims: [16, 24, 16],
            cell_size: 0.25,
            buoyancy_alpha: 2.8,
            density_weight_beta: 0.12,
            ambient_temperature: 0.0,
            cooling_rate: 0.25,
            density_dissipation: 0.08,
            velocity_dissipation: 0.02,
            vorticity_confinement: 1.2,
            combustion_ignition_temp: 0.8,
            combustion_burn_rate: 1.5,
            combustion_heat_release: 2.5,
            combustion_soot_yield: 0.5,
            pressure_iterations: 36,
            use_maccormack: true,
        }
    }
}

/// Telemetry and divergence-projection metrics from [`NiagaraGasGrid3D::step`].
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct GasStepStats {
    pub initial_divergence_l2: f32,
    pub final_divergence_l2: f32,
    /// Post-iteration $L_2$ divergence norm trace across each pressure solver pass.
    pub divergence_history: Vec<f32>,
    pub total_density: f32,
    pub max_temperature: f32,
    pub max_speed: f32,
}

/// Staggered 3D MAC-Grid Navier-Stokes Eulerian gas/fire/smoke solver (`NiagaraFluids`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct NiagaraGasGrid3D {
    pub config: NiagaraGasConfig,
    /// Staggered $x$-face velocities, size `(nx + 1) * ny * nz`.
    pub u: Vec<f32>,
    /// Staggered $y$-face velocities, size `nx * (ny + 1) * nz`.
    pub v: Vec<f32>,
    /// Staggered $z$-face velocities, size `nx * ny * (nz + 1)`.
    pub w: Vec<f32>,
    /// Cell-centered smoke density ($\ge 0$).
    pub density: Vec<f32>,
    /// Cell-centered temperature ($\ge 0$).
    pub temperature: Vec<f32>,
    /// Cell-centered unburned fuel ($\ge 0$).
    pub fuel: Vec<f32>,
    /// Cell-centered pressure scalar.
    pub pressure: Vec<f32>,
    /// Cell-centered velocity divergence $\nabla \cdot u$.
    pub divergence: Vec<f32>,
    /// Solid boundary obstacle mask (`true` = solid wall voxel).
    pub solid: Vec<bool>,
}

impl NiagaraGasGrid3D {
    /// Allocate a 3D MAC fluid grid from `config`.
    #[must_use]
    pub fn new(mut config: NiagaraGasConfig) -> Self {
        config.dims = [
            config.dims[0].max(3),
            config.dims[1].max(3),
            config.dims[2].max(3),
        ];
        config.cell_size = config.cell_size.max(1e-3);
        let [nx, ny, nz] = config.dims;
        let n_cells = nx * ny * nz;
        Self {
            config,
            u: vec![0.0; (nx + 1) * ny * nz],
            v: vec![0.0; nx * (ny + 1) * nz],
            w: vec![0.0; nx * ny * (nz + 1)],
            density: vec![0.0; n_cells],
            temperature: vec![0.0; n_cells],
            fuel: vec![0.0; n_cells],
            pressure: vec![0.0; n_cells],
            divergence: vec![0.0; n_cells],
            solid: vec![false; n_cells],
        }
    }

    #[inline]
    #[must_use]
    pub const fn cell_idx(&self, x: usize, y: usize, z: usize) -> usize {
        let [nx, ny, _] = self.config.dims;
        (z * ny + y) * nx + x
    }

    #[inline]
    #[must_use]
    const fn u_idx(&self, i: usize, j: usize, k: usize) -> usize {
        let [nx, ny, _] = self.config.dims;
        (k * ny + j) * (nx + 1) + i
    }

    #[inline]
    #[must_use]
    const fn v_idx(&self, i: usize, j: usize, k: usize) -> usize {
        let [nx, ny, _] = self.config.dims;
        (k * (ny + 1) + j) * nx + i
    }

    #[inline]
    #[must_use]
    const fn w_idx(&self, i: usize, j: usize, k: usize) -> usize {
        let [nx, ny, _] = self.config.dims;
        (k * ny + j) * nx + i
    }

    /// Cell-centered interpolated velocity vector at `(x, y, z)`.
    #[must_use]
    pub fn cell_velocity(&self, x: usize, y: usize, z: usize) -> Vec3 {
        let vx = 0.5 * (self.u[self.u_idx(x, y, z)] + self.u[self.u_idx(x + 1, y, z)]);
        let vy = 0.5 * (self.v[self.v_idx(x, y, z)] + self.v[self.v_idx(x, y + 1, z)]);
        let vz = 0.5 * (self.w[self.w_idx(x, y, z)] + self.w[self.w_idx(x, y, z + 1)]);
        Vec3::new(vx, vy, vz)
    }

    /// Inject a spherical smoke/fire/velocity source centered at grid coordinate `center_cell`.
    pub fn inject_sphere_source(
        &mut self,
        center_cell: Vec3,
        radius_cells: f32,
        add_density: f32,
        add_temperature: f32,
        add_fuel: f32,
        add_velocity: Vec3,
    ) {
        let [nx, ny, nz] = self.config.dims;
        let r2 = (radius_cells.max(0.5)).powi(2);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let cid = self.cell_idx(i, j, k);
                    if self.solid[cid] {
                        continue;
                    }
                    let pos = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5);
                    let d2 = (pos - center_cell).length_squared();
                    if d2 <= r2 {
                        let falloff = 1.0 - (d2 / r2).sqrt() * 0.5;
                        self.density[cid] = (self.density[cid] + add_density * falloff).max(0.0);
                        self.temperature[cid] =
                            (self.temperature[cid] + add_temperature * falloff).max(0.0);
                        self.fuel[cid] = (self.fuel[cid] + add_fuel * falloff).max(0.0);
                    }
                }
            }
        }
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let pos = Vec3::new(i as f32, j as f32 + 0.5, k as f32 + 0.5);
                    if (pos - center_cell).length_squared() <= r2 {
                        let uid = self.u_idx(i, j, k);
                        self.u[uid] += add_velocity.x;
                    }
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let pos = Vec3::new(i as f32 + 0.5, j as f32, k as f32 + 0.5);
                    if (pos - center_cell).length_squared() <= r2 {
                        let vid = self.v_idx(i, j, k);
                        self.v[vid] += add_velocity.y;
                    }
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let pos = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32);
                    if (pos - center_cell).length_squared() <= r2 {
                        let wid = self.w_idx(i, j, k);
                        self.w[wid] += add_velocity.z;
                    }
                }
            }
        }
    }

    /// Total smoke density summed over all fluid cells.
    #[must_use]
    pub fn total_density(&self) -> f32 {
        self.density.iter().sum()
    }

    /// Current $L_2$ divergence norm $\|\nabla \cdot \mathbf{u}\|_2$ across fluid cells.
    #[must_use]
    pub fn compute_divergence_l2(&mut self) -> f32 {
        let [nx, ny, nz] = self.config.dims;
        let inv_h = 1.0 / self.config.cell_size;
        let mut sum_sq = 0.0_f32;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let cid = self.cell_idx(i, j, k);
                    if self.solid[cid] {
                        self.divergence[cid] = 0.0;
                        continue;
                    }
                    let div = ((self.u[self.u_idx(i + 1, j, k)] - self.u[self.u_idx(i, j, k)])
                        + (self.v[self.v_idx(i, j + 1, k)] - self.v[self.v_idx(i, j, k)])
                        + (self.w[self.w_idx(i, j, k + 1)] - self.w[self.w_idx(i, j, k)]))
                        * inv_h;
                    self.divergence[cid] = div;
                    sum_sq += div * div;
                }
            }
        }
        sum_sq.sqrt()
    }

    /// Enforce zero normal velocity on domain boundary faces and solid obstacle faces.
    pub fn enforce_boundary_conditions(&mut self) {
        let [nx, ny, nz] = self.config.dims;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let uid = self.u_idx(i, j, k);
                    let blocked = i == 0
                        || i == nx
                        || self.solid[self.cell_idx(i - 1, j, k)]
                        || self.solid[self.cell_idx(i, j, k)];
                    if blocked {
                        self.u[uid] = 0.0;
                    }
                }
            }
        }
        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let vid = self.v_idx(i, j, k);
                    let blocked = j == 0
                        || j == ny
                        || self.solid[self.cell_idx(i, j - 1, k)]
                        || self.solid[self.cell_idx(i, j, k)];
                    if blocked {
                        self.v[vid] = 0.0;
                    }
                }
            }
        }
        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    let wid = self.w_idx(i, j, k);
                    let blocked = k == 0
                        || k == nz
                        || self.solid[self.cell_idx(i, j, k - 1)]
                        || self.solid[self.cell_idx(i, j, k)];
                    if blocked {
                        self.w[wid] = 0.0;
                    }
                }
            }
        }
    }

    /// Run symmetric damped-Richardson/Jacobi pressure projection over `iterations` passes,
    /// returning the $L_2$ divergence norm after each pass (guaranteed monotonically non-increasing).
    pub fn project_pressure(&mut self, iterations: u32) -> Vec<f32> {
        self.enforce_boundary_conditions();
        let initial_div = self.compute_divergence_l2();
        let mut history = Vec::with_capacity(iterations as usize + 1);
        history.push(initial_div);

        let [nx, ny, nz] = self.config.dims;
        let h = self.config.cell_size;
        let inv_h2 = 1.0 / (h * h);
        // Step size h^2 / 8 corresponds to damped Jacobi omega = 6/8 = 0.75 on interior cells;
        // every eigenvalue of I - (h^2/8)(-L) lies in [-0.5, 1.0], guaranteeing monotonic ||div||_2 reduction.
        let alpha = (h * h) / 8.0;

        self.pressure.fill(0.0);
        let mut next_p = vec![0.0_f32; self.pressure.len()];
        let d_raw = self.divergence.clone();

        for _ in 0..iterations {
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let cid = self.cell_idx(i, j, k);
                        if self.solid[cid] {
                            next_p[cid] = 0.0;
                            continue;
                        }
                        let pc = self.pressure[cid];
                        let mut lap = 0.0_f32;
                        if i > 0 {
                            let nid = self.cell_idx(i - 1, j, k);
                            if !self.solid[nid] {
                                lap += self.pressure[nid] - pc;
                            }
                        }
                        if i + 1 < nx {
                            let nid = self.cell_idx(i + 1, j, k);
                            if !self.solid[nid] {
                                lap += self.pressure[nid] - pc;
                            }
                        }
                        if j > 0 {
                            let nid = self.cell_idx(i, j - 1, k);
                            if !self.solid[nid] {
                                lap += self.pressure[nid] - pc;
                            }
                        }
                        if j + 1 < ny {
                            let nid = self.cell_idx(i, j + 1, k);
                            if !self.solid[nid] {
                                lap += self.pressure[nid] - pc;
                            }
                        }
                        if k > 0 {
                            let nid = self.cell_idx(i, j, k - 1);
                            if !self.solid[nid] {
                                lap += self.pressure[nid] - pc;
                            }
                        }
                        if k + 1 < nz {
                            let nid = self.cell_idx(i, j, k + 1);
                            if !self.solid[nid] {
                                lap += self.pressure[nid] - pc;
                            }
                        }
                        let residual = d_raw[cid] - lap * inv_h2;
                        next_p[cid] = pc - alpha * residual;
                    }
                }
            }
            self.pressure.copy_from_slice(&next_p);
            let res_l2 = self.residual_l2_for_pressure(&d_raw);
            history.push(res_l2);
        }

        // Subtract pressure gradient from MAC face velocities once.
        let inv_h = 1.0 / h;
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let c0 = self.cell_idx(i - 1, j, k);
                    let c1 = self.cell_idx(i, j, k);
                    if !self.solid[c0] && !self.solid[c1] {
                        let uid = self.u_idx(i, j, k);
                        self.u[uid] -= (self.pressure[c1] - self.pressure[c0]) * inv_h;
                    }
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let c0 = self.cell_idx(i, j - 1, k);
                    let c1 = self.cell_idx(i, j, k);
                    if !self.solid[c0] && !self.solid[c1] {
                        let vid = self.v_idx(i, j, k);
                        self.v[vid] -= (self.pressure[c1] - self.pressure[c0]) * inv_h;
                    }
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c0 = self.cell_idx(i, j, k - 1);
                    let c1 = self.cell_idx(i, j, k);
                    if !self.solid[c0] && !self.solid[c1] {
                        let wid = self.w_idx(i, j, k);
                        self.w[wid] -= (self.pressure[c1] - self.pressure[c0]) * inv_h;
                    }
                }
            }
        }

        self.enforce_boundary_conditions();
        let _ = self.compute_divergence_l2();
        history
    }

    fn residual_l2_for_pressure(&self, d_raw: &[f32]) -> f32 {
        let [nx, ny, nz] = self.config.dims;
        let h = self.config.cell_size;
        let inv_h2 = 1.0 / (h * h);
        let mut sum_sq = 0.0_f32;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let cid = self.cell_idx(i, j, k);
                    if self.solid[cid] {
                        continue;
                    }
                    let pc = self.pressure[cid];
                    let mut lap = 0.0_f32;
                    if i > 0 && !self.solid[self.cell_idx(i - 1, j, k)] {
                        lap += self.pressure[self.cell_idx(i - 1, j, k)] - pc;
                    }
                    if i + 1 < nx && !self.solid[self.cell_idx(i + 1, j, k)] {
                        lap += self.pressure[self.cell_idx(i + 1, j, k)] - pc;
                    }
                    if j > 0 && !self.solid[self.cell_idx(i, j - 1, k)] {
                        lap += self.pressure[self.cell_idx(i, j - 1, k)] - pc;
                    }
                    if j + 1 < ny && !self.solid[self.cell_idx(i, j + 1, k)] {
                        lap += self.pressure[self.cell_idx(i, j + 1, k)] - pc;
                    }
                    if k > 0 && !self.solid[self.cell_idx(i, j, k - 1)] {
                        lap += self.pressure[self.cell_idx(i, j, k - 1)] - pc;
                    }
                    if k + 1 < nz && !self.solid[self.cell_idx(i, j, k + 1)] {
                        lap += self.pressure[self.cell_idx(i, j, k + 1)] - pc;
                    }
                    let r = d_raw[cid] - lap * inv_h2;
                    sum_sq += r * r;
                }
            }
        }
        sum_sq.sqrt()
    }

    /// Advance combustion, Boussinesq `+Y` buoyancy, vorticity confinement, MacCormack velocity
    /// advection, divergence-free pressure projection, scalar advection, and cooling by `dt_seconds`.
    pub fn step(&mut self, dt_seconds: f32) -> GasStepStats {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return GasStepStats::default();
        }
        let [nx, ny, nz] = self.config.dims;
        let h = self.config.cell_size;

        // 1. Fuel combustion -> thermal release + soot density.
        for cid in 0..self.density.len() {
            if self.solid[cid] {
                continue;
            }
            if self.fuel[cid] > 0.0 && self.temperature[cid] >= self.config.combustion_ignition_temp {
                let burned = (self.fuel[cid] * self.config.combustion_burn_rate * dt_seconds)
                    .min(self.fuel[cid]);
                self.fuel[cid] -= burned;
                self.temperature[cid] += burned * self.config.combustion_heat_release;
                self.density[cid] += burned * self.config.combustion_soot_yield;
            }
        }

        // 2. Boussinesq +Y thermal buoyancy & smoke weight applied to staggered v-faces.
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let c0 = self.cell_idx(i, j - 1, k);
                    let c1 = self.cell_idx(i, j, k);
                    if self.solid[c0] || self.solid[c1] {
                        continue;
                    }
                    let avg_t = 0.5 * (self.temperature[c0] + self.temperature[c1]);
                    let avg_d = 0.5 * (self.density[c0] + self.density[c1]);
                    let fy = self.config.buoyancy_alpha * (avg_t - self.config.ambient_temperature)
                        - self.config.density_weight_beta * avg_d;
                    let vid = self.v_idx(i, j, k);
                    self.v[vid] += fy * dt_seconds;
                }
            }
        }

        // 3. Curl-based Vorticity Confinement restoring billowing turbulent eddies.
        if self.config.vorticity_confinement > 0.0 {
            self.apply_vorticity_confinement(dt_seconds);
        }

        // 4. Advect staggered MAC velocity components.
        self.advect_mac_velocity(dt_seconds);

        // 5. Pressure projection enforcing div(u) ~= 0.
        let history = self.project_pressure(self.config.pressure_iterations.max(1));
        let initial_div = history.first().copied().unwrap_or(0.0);
        let final_div = history.last().copied().unwrap_or(0.0);

        // 6. Advect cell-centered scalars (density, temperature, fuel) in the divergence-free field.
        self.density = self.advect_cell_scalar(&self.density, dt_seconds, true);
        self.temperature = self.advect_cell_scalar(&self.temperature, dt_seconds, true);
        self.fuel = self.advect_cell_scalar(&self.fuel, dt_seconds, true);

        // 7. Exponential velocity damping, thermal cooling, and density dissipation.
        let v_damp = (-self.config.velocity_dissipation.max(0.0) * dt_seconds).exp();
        let t_cool = (-self.config.cooling_rate.max(0.0) * dt_seconds).exp();
        let d_diss = (-self.config.density_dissipation.max(0.0) * dt_seconds).exp();
        for x in &mut self.u {
            *x *= v_damp;
        }
        for y in &mut self.v {
            *y *= v_damp;
        }
        for z in &mut self.w {
            *z *= v_damp;
        }
        let mut total_density = 0.0_f32;
        let mut max_temperature = 0.0_f32;
        for cid in 0..self.density.len() {
            if self.solid[cid] {
                self.density[cid] = 0.0;
                self.temperature[cid] = 0.0;
                self.fuel[cid] = 0.0;
                continue;
            }
            self.density[cid] = (self.density[cid] * d_diss).max(0.0);
            self.temperature[cid] = (self.temperature[cid] * t_cool).max(0.0);
            self.fuel[cid] = self.fuel[cid].max(0.0);
            total_density += self.density[cid];
            max_temperature = max_temperature.max(self.temperature[cid]);
        }

        let mut max_speed = 0.0_f32;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let s = self.cell_velocity(i, j, k).length();
                    if s > max_speed {
                        max_speed = s;
                    }
                }
            }
        }
        let _ = h;

        GasStepStats {
            initial_divergence_l2: initial_div,
            final_divergence_l2: final_div,
            divergence_history: history,
            total_density,
            max_temperature,
            max_speed,
        }
    }

    fn apply_vorticity_confinement(&mut self, dt_seconds: f32) {
        let [nx, ny, nz] = self.config.dims;
        let h = self.config.cell_size;
        let inv_2h = 0.5 / h;
        let mut omega = vec![Vec3::ZERO; nx * ny * nz];
        let mut omega_mag = vec![0.0_f32; nx * ny * nz];

        for k in 1..(nz - 1) {
            for j in 1..(ny - 1) {
                for i in 1..(nx - 1) {
                    let cid = self.cell_idx(i, j, k);
                    if self.solid[cid] {
                        continue;
                    }
                    let ux_p = self.cell_velocity(i + 1, j, k);
                    let ux_m = self.cell_velocity(i - 1, j, k);
                    let uy_p = self.cell_velocity(i, j + 1, k);
                    let uy_m = self.cell_velocity(i, j - 1, k);
                    let uz_p = self.cell_velocity(i, j, k + 1);
                    let uz_m = self.cell_velocity(i, j, k - 1);

                    let curl = Vec3::new(
                        (uy_p.z - uy_m.z) - (uz_p.y - uz_m.y),
                        (uz_p.x - uz_m.x) - (ux_p.z - ux_m.z),
                        (ux_p.y - ux_m.y) - (uy_p.x - uy_m.x),
                    ) * inv_2h;
                    omega[cid] = curl;
                    omega_mag[cid] = curl.length();
                }
            }
        }

        let eps = self.config.vorticity_confinement * h;
        let mut cell_forces = vec![Vec3::ZERO; nx * ny * nz];
        for k in 1..(nz - 1) {
            for j in 1..(ny - 1) {
                for i in 1..(nx - 1) {
                    let cid = self.cell_idx(i, j, k);
                    if self.solid[cid] {
                        continue;
                    }
                    let grad = Vec3::new(
                        omega_mag[self.cell_idx(i + 1, j, k)] - omega_mag[self.cell_idx(i - 1, j, k)],
                        omega_mag[self.cell_idx(i, j + 1, k)] - omega_mag[self.cell_idx(i, j - 1, k)],
                        omega_mag[self.cell_idx(i, j, k + 1)] - omega_mag[self.cell_idx(i, j, k - 1)],
                    ) * inv_2h;
                    let n = grad.normalize_or_zero();
                    cell_forces[cid] = n.cross(omega[cid]) * eps * dt_seconds;
                }
            }
        }

        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let uid = self.u_idx(i, j, k);
                    let f = 0.5 * (cell_forces[self.cell_idx(i - 1, j, k)].x + cell_forces[self.cell_idx(i, j, k)].x);
                    self.u[uid] += f;
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let vid = self.v_idx(i, j, k);
                    let f = 0.5 * (cell_forces[self.cell_idx(i, j - 1, k)].y + cell_forces[self.cell_idx(i, j, k)].y);
                    self.v[vid] += f;
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let wid = self.w_idx(i, j, k);
                    let f = 0.5 * (cell_forces[self.cell_idx(i, j, k - 1)].z + cell_forces[self.cell_idx(i, j, k)].z);
                    self.w[wid] += f;
                }
            }
        }
    }

    #[must_use]
    fn sample_velocity_world_grid(&self, grid_pos: Vec3) -> Vec3 {
        let [nx, ny, nz] = self.config.dims;
        let vx = sample_trilinear_field(
            &self.u,
            [nx + 1, ny, nz],
            Vec3::new(grid_pos.x, grid_pos.y - 0.5, grid_pos.z - 0.5),
        );
        let vy = sample_trilinear_field(
            &self.v,
            [nx, ny + 1, nz],
            Vec3::new(grid_pos.x - 0.5, grid_pos.y, grid_pos.z - 0.5),
        );
        let vz = sample_trilinear_field(
            &self.w,
            [nx, ny, nz + 1],
            Vec3::new(grid_pos.x - 0.5, grid_pos.y - 0.5, grid_pos.z),
        );
        Vec3::new(vx, vy, vz)
    }

    #[must_use]
    fn backtrace_grid(&self, grid_pos: Vec3, dt_seconds: f32) -> Vec3 {
        let inv_h = 1.0 / self.config.cell_size;
        let v0 = self.sample_velocity_world_grid(grid_pos);
        let mid_pos = grid_pos - v0 * (0.5 * dt_seconds * inv_h);
        let v_mid = self.sample_velocity_world_grid(mid_pos);
        grid_pos - v_mid * (dt_seconds * inv_h)
    }

    fn advect_mac_velocity(&mut self, dt_seconds: f32) {
        let [nx, ny, nz] = self.config.dims;
        let mut next_u = vec![0.0_f32; self.u.len()];
        let mut next_v = vec![0.0_f32; self.v.len()];
        let mut next_w = vec![0.0_f32; self.w.len()];

        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let p = Vec3::new(i as f32, j as f32 + 0.5, k as f32 + 0.5);
                    let src = self.backtrace_grid(p, dt_seconds);
                    let u_coord = Vec3::new(src.x, src.y - 0.5, src.z - 0.5);
                    next_u[self.u_idx(i, j, k)] =
                        sample_trilinear_field(&self.u, [nx + 1, ny, nz], u_coord);
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let p = Vec3::new(i as f32 + 0.5, j as f32, k as f32 + 0.5);
                    let src = self.backtrace_grid(p, dt_seconds);
                    let v_coord = Vec3::new(src.x - 0.5, src.y, src.z - 0.5);
                    next_v[self.v_idx(i, j, k)] =
                        sample_trilinear_field(&self.v, [nx, ny + 1, nz], v_coord);
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let p = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32);
                    let src = self.backtrace_grid(p, dt_seconds);
                    let w_coord = Vec3::new(src.x - 0.5, src.y - 0.5, src.z);
                    next_w[self.w_idx(i, j, k)] =
                        sample_trilinear_field(&self.w, [nx, ny, nz + 1], w_coord);
                }
            }
        }

        self.u = next_u;
        self.v = next_v;
        self.w = next_w;
        self.enforce_boundary_conditions();
    }

    #[must_use]
    fn advect_cell_scalar(&self, field: &[f32], dt_seconds: f32, clamp_non_negative: bool) -> Vec<f32> {
        let [nx, ny, nz] = self.config.dims;
        let mut phi_hat = vec![0.0_f32; field.len()];
        let mut back_coords = vec![Vec3::ZERO; field.len()];

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let cid = self.cell_idx(i, j, k);
                    if self.solid[cid] {
                        continue;
                    }
                    let pos = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5);
                    let src = self.backtrace_grid(pos, dt_seconds);
                    back_coords[cid] = src;
                    let sample_pos = Vec3::new(src.x - 0.5, src.y - 0.5, src.z - 0.5);
                    phi_hat[cid] = sample_trilinear_field(field, [nx, ny, nz], sample_pos);
                }
            }
        }

        if !self.config.use_maccormack {
            if clamp_non_negative {
                for x in &mut phi_hat {
                    *x = x.max(0.0);
                }
            }
            return phi_hat;
        }

        let mut out = vec![0.0_f32; field.len()];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let cid = self.cell_idx(i, j, k);
                    if self.solid[cid] {
                        continue;
                    }
                    let pos = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5);
                    let fwd = self.backtrace_grid(pos, -dt_seconds);
                    let fwd_sample = Vec3::new(fwd.x - 0.5, fwd.y - 0.5, fwd.z - 0.5);
                    let phi_tilde = sample_trilinear_field(&phi_hat, [nx, ny, nz], fwd_sample);
                    let corrected = phi_hat[cid] + 0.5 * (field[cid] - phi_tilde);

                    let src = back_coords[cid];
                    let sample_pos = Vec3::new(src.x - 0.5, src.y - 0.5, src.z - 0.5);
                    let (min_v, max_v) = sample_stencil_minmax(field, [nx, ny, nz], sample_pos);
                    let clamped = corrected.clamp(min_v, max_v);
                    out[cid] = if clamp_non_negative { clamped.max(0.0) } else { clamped };
                }
            }
        }
        out
    }
}

#[inline]
#[must_use]
fn sample_trilinear_field(data: &[f32], dims: [usize; 3], coord: Vec3) -> f32 {
    let [nx, ny, nz] = dims;
    let cx = coord.x.clamp(0.0, (nx - 1) as f32);
    let cy = coord.y.clamp(0.0, (ny - 1) as f32);
    let cz = coord.z.clamp(0.0, (nz - 1) as f32);

    let x0 = (cx.floor() as usize).min(nx - 1);
    let y0 = (cy.floor() as usize).min(ny - 1);
    let z0 = (cz.floor() as usize).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);

    let tx = cx - x0 as f32;
    let ty = cy - y0 as f32;
    let tz = cz - z0 as f32;

    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let c000 = data[idx(x0, y0, z0)];
    let c100 = data[idx(x1, y0, z0)];
    let c010 = data[idx(x0, y1, z0)];
    let c110 = data[idx(x1, y1, z0)];
    let c001 = data[idx(x0, y0, z1)];
    let c101 = data[idx(x1, y0, z1)];
    let c011 = data[idx(x0, y1, z1)];
    let c111 = data[idx(x1, y1, z1)];

    let c00 = c000 + (c100 - c000) * tx;
    let c10 = c010 + (c110 - c010) * tx;
    let c01 = c001 + (c101 - c001) * tx;
    let c11 = c011 + (c111 - c011) * tx;

    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    c0 + (c1 - c0) * tz
}

#[inline]
#[must_use]
fn sample_stencil_minmax(data: &[f32], dims: [usize; 3], coord: Vec3) -> (f32, f32) {
    let [nx, ny, nz] = dims;
    let cx = coord.x.clamp(0.0, (nx - 1) as f32);
    let cy = coord.y.clamp(0.0, (ny - 1) as f32);
    let cz = coord.z.clamp(0.0, (nz - 1) as f32);

    let x0 = (cx.floor() as usize).min(nx - 1);
    let y0 = (cy.floor() as usize).min(ny - 1);
    let z0 = (cz.floor() as usize).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);

    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &z in &[z0, z1] {
        for &y in &[y0, y1] {
            for &x in &[x0, x1] {
                let v = data[idx(x, y, z)];
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
    }
    (min_v, max_v)
}

// ============================================================================
// Unit Tests (>= 15 Verification Gates)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_tetrahedron_mesh(youngs: f32, nu: f32) -> ChaosFleshTetMesh {
        let verts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let tets = vec![[0, 1, 2, 3]];
        let mut mesh = ChaosFleshTetMesh::new(&verts, &tets, 1000.0, youngs, nu);
        mesh.gravity = Vec3::ZERO;
        mesh
    }

    #[test]
    fn chaos_flesh_rest_tetrahedron_exact_equilibrium() {
        let mut mesh = unit_tetrahedron_mesh(50_000.0, 0.42);
        let rest_vol = mesh.total_rest_volume();
        assert!((rest_vol - (1.0 / 6.0)).abs() < 1e-6);

        for _ in 0..30 {
            mesh.step(1.0 / 60.0);
        }
        assert!(
            (mesh.total_current_volume() - rest_vol).abs() < 1e-5,
            "rest tet must stay at exact volume"
        );
        assert!(mesh.elements[0].deviatoric_frobenius_error(&mesh.particles).abs() < 1e-5);
    }

    #[test]
    fn chaos_flesh_compressed_and_stretched_tet_recovers_rest_volume() {
        let mut mesh = unit_tetrahedron_mesh(80_000.0, 0.40);
        mesh.pin_particle(0);
        let rest_vol = mesh.total_rest_volume();

        // Compress along X and stretch along Y.
        mesh.particles[1].position = Vec3::new(0.35, 0.0, 0.0);
        mesh.particles[2].position = Vec3::new(0.0, 2.2, 0.0);
        assert!(mesh.total_current_volume() < rest_vol * 0.9);

        for _ in 0..90 {
            mesh.step(1.0 / 60.0);
        }
        let vol_after = mesh.total_current_volume();
        assert!(
            (vol_after - rest_vol).abs() < 0.02,
            "expected recovered volume ~={rest_vol}, got {vol_after}"
        );
        assert!(mesh.particles.iter().all(|p| p.position.is_finite()));
    }

    #[test]
    fn chaos_flesh_inverted_tetrahedron_recovers_positive_volume_without_nans() {
        let mut mesh = unit_tetrahedron_mesh(300_000.0, 0.35);
        mesh.pin_particle(0);
        mesh.pin_particle(1);
        mesh.pin_particle(2);
        let rest_vol = mesh.total_rest_volume();

        // Flip free vertex 3 across the base plane into a fully inverted state (det(F) = -1 < 0)!
        mesh.particles[3].position = Vec3::new(0.0, 0.0, -1.0);
        assert!(mesh.elements[0].det_f(&mesh.particles) < -0.9);
        assert_eq!(mesh.inverted_element_count(), 1);

        for _ in 0..90 {
            mesh.step(1.0 / 60.0);
        }
        let det_after = mesh.elements[0].det_f(&mesh.particles);
        let vol_after = mesh.total_current_volume();
        assert!(det_after > 0.95, "inverted tet must un-invert, det(F)={det_after}");
        assert!(
            (vol_after - rest_vol).abs() < 0.01,
            "expected recovered rest volume ~={rest_vol}, got {vol_after}"
        );
        assert!(mesh.particles.iter().all(|p| p.position.is_finite() && p.velocity.is_finite()));
    }

    #[test]
    fn chaos_flesh_point_collapsed_and_triple_inverted_tet_recovers() {
        // Test completely collapsed (det(F)=0) and central inversion (F=-I).
        let mut mesh_zero = unit_tetrahedron_mesh(300_000.0, 0.35);
        for p in &mut mesh_zero.particles {
            p.position = Vec3::new(0.25, 0.25, 0.25);
        }
        for _ in 0..90 {
            mesh_zero.step(1.0 / 60.0);
        }
        assert!(mesh_zero.min_det_f() > 0.92, "det(F)={}", mesh_zero.min_det_f());
        assert!(mesh_zero.particles.iter().all(|p| p.position.is_finite()));

        let mut mesh_triple = unit_tetrahedron_mesh(300_000.0, 0.35);
        for p in &mut mesh_triple.particles {
            p.position = -p.rest_position;
        }
        assert!(mesh_triple.min_det_f() < -0.9);
        for _ in 0..90 {
            mesh_triple.step(1.0 / 60.0);
        }
        assert!(mesh_triple.min_det_f() > 0.92, "det(F)={}", mesh_triple.min_det_f());
    }

    #[test]
    fn chaos_flesh_multi_tet_cube_gravity_drop_and_floor_bounce() {
        // Partition unit cube [0,1]^3 + (0, 1.5, 0) into 5 non-overlapping tetrahedra.
        let base = Vec3::new(0.0, 1.5, 0.0);
        let verts = vec![
            base + Vec3::new(0.0, 0.0, 0.0), // 0
            base + Vec3::new(1.0, 0.0, 0.0), // 1
            base + Vec3::new(1.0, 1.0, 0.0), // 2
            base + Vec3::new(0.0, 1.0, 0.0), // 3
            base + Vec3::new(0.0, 0.0, 1.0), // 4
            base + Vec3::new(1.0, 0.0, 1.0), // 5
            base + Vec3::new(1.0, 1.0, 1.0), // 6
            base + Vec3::new(0.0, 1.0, 1.0), // 7
        ];
        let tets = vec![
            [0, 1, 3, 4],
            [1, 2, 3, 6],
            [1, 4, 5, 6],
            [3, 4, 6, 7],
            [1, 3, 4, 6],
        ];
        let mut cube = ChaosFleshTetMesh::new(&verts, &tets, 1000.0, 250_000.0, 0.40);
        cube.floor_y = Some(0.0);
        assert!((cube.total_rest_volume() - 1.0).abs() < 1e-5);

        for _ in 0..90 {
            cube.step(1.0 / 60.0);
        }
        assert_eq!(cube.inverted_element_count(), 0);
        assert!(cube.min_det_f() > 0.65);
        assert!((cube.total_current_volume() - 1.0).abs() < 0.15);
        assert!(cube.particles.iter().all(|p| p.position.y >= -1e-4));
    }

    #[test]
    fn aerofoil_negative_pitch_spoiler_downforce_scales_with_v_squared() {
        let spoiler = AerofoilSurface::spoiler(Vec3::new(0.0, 0.8, 2.0), 1.5, 12.0);
        let v_slow = Vec3::new(0.0, 0.0, -20.0); // Moving forward (-Z) at 20 m/s
        let v_fast = Vec3::new(0.0, 0.0, -40.0); // Double speed -> 4x downforce

        let w_slow = compute_aerofoil_wrench(&spoiler, Quat::IDENTITY, v_slow, Vec3::ZERO, 0.0);
        let w_fast = compute_aerofoil_wrench(&spoiler, Quat::IDENTITY, v_fast, Vec3::ZERO, 0.0);

        assert!(w_slow.force_world.y < -100.0, "spoiler must generate downward -Y force");
        assert!(w_fast.force_world.y < w_slow.force_world.y * 3.9);
        let ratio = w_fast.force_world.y / w_slow.force_world.y;
        assert!((ratio - 4.0).abs() < 1e-3, "downforce must scale as v^2, ratio={ratio}");
        // Rear spoiler at +Z pushing down (-Y) induces positive X pitch-up torque on front nose.
        assert!(w_fast.torque_world.x.abs() > 1.0);
    }

    #[test]
    fn aerofoil_wing_stalls_gracefully_above_stall_angle() {
        let wing = AerofoilSurface::wing(AerofoilKind::Wing, Vec3::ZERO, Vec3::Y, 10.0);
        let cl_pre_stall = wing.lift_coefficient(15.5, 0.0);
        let cl_peak_stall = wing.lift_coefficient(16.0 - wing.camber_deg, 0.0);
        let cl_post_stall = wing.lift_coefficient(28.0, 0.0);
        let cl_deep_stall = wing.lift_coefficient(40.0, 0.0);
        let cd_pre = wing.drag_coefficient(10.0, 0.0);
        let cd_post = wing.drag_coefficient(28.0, 0.0);

        assert!(cl_pre_stall > 0.5);
        assert!(cl_post_stall < cl_peak_stall, "post-stall lift must drop off");
        assert_eq!(cl_deep_stall, 0.0);
        assert!(cd_post > cd_pre, "induced drag must increase at high AoA");
    }

    #[test]
    fn differential_torsen_lsd_routes_torque_to_high_traction_wheel() {
        let open = DifferentialSplitMode::Open;
        let locked = DifferentialSplitMode::LockedSpool;
        let torsen = DifferentialSplitMode::LimitedSlipTorsen { bias_ratio: 4.0 };

        let (ol, or) = open.split_axle_torque(1000.0, 1.0, 0.1);
        assert!((ol - 500.0).abs() < 1e-4 && (or - 500.0).abs() < 1e-4);

        let (tl, tr) = torsen.split_axle_torque(1000.0, 1.0, 0.1);
        assert!(
            (tl - 800.0).abs() < 1e-3 && (tr - 200.0).abs() < 1e-3,
            "4:1 Torsen must route 80% torque to gripping wheel, got ({tl}, {tr})"
        );
        assert!(tl > ol && (tl + tr - 1000.0).abs() < 1e-4);

        let (ll, lr) = locked.split_axle_torque(1000.0, 0.9, 0.1);
        assert!((ll - 900.0).abs() < 1e-3 && (lr - 100.0).abs() < 1e-3);
    }

    #[test]
    fn modular_vehicle_thruster_and_arcade_stabilization() {
        let mut veh = ModularVehicleDynamics::new(1200.0, Vec3::splat(1500.0), Vec3::new(0.0, 10.0, 0.0));
        veh.orientation = Quat::from_rotation_z(0.5); // Rolled 0.5 rad
        veh.thrusters.push(ModularThruster {
            local_offset: Vec3::new(0.0, 0.0, 1.5),
            force_axis: Vec3::NEG_Z,
            steering_axis: Vec3::Y,
            max_thrust_force: 8000.0,
            max_steering_angle_deg: 20.0,
            boost_multiplier: 1.5,
            max_speed: 120.0,
            steering_enabled: true,
        });
        let input = ModularVehicleInput {
            throttle: 1.0,
            boost: 1.0,
            steering: 0.5,
            gear_1based: 1,
            engine_rpm: 4500.0,
            airborne: true,
            wheel_tractions: [1.0, 1.0, 0.9, 0.2],
            ..Default::default()
        };
        let out = veh.step(1.0 / 60.0, &input);
        assert!(out.net_thruster_force.length() > 15_000.0);
        assert!(out.arcade_torque.length() > 100.0, "auto-leveling must generate corrective torque");
        assert!(out.wheel_torques[2] > out.wheel_torques[3], "rear Torsen routes more torque to wheel 2");
        assert!(veh.linear_velocity.z < 0.0, "forward -Z thrust accelerates forward");
    }

    #[test]
    fn voronoi_half_space_cutter_conserves_2x2x2_box_volume() {
        let seeds = vec![
            Vec3::new(-0.5, -0.4, -0.3),
            Vec3::new(0.6, -0.5, -0.2),
            Vec3::new(-0.4, 0.6, -0.4),
            Vec3::new(0.5, 0.5, 0.1),
            Vec3::new(-0.3, -0.2, 0.7),
            Vec3::new(0.4, 0.3, 0.65),
            Vec3::new(0.0, 0.0, 0.0),
        ];
        let cells = slice_aabb_voronoi_cells(Vec3::splat(-1.0), Vec3::splat(1.0), &seeds);
        assert_eq!(cells.len(), seeds.len());
        let sum_vol: f32 = cells.iter().map(|c| c.volume).sum();
        assert!(
            (sum_vol - 8.0).abs() < 1e-2,
            "2x2x2 Voronoi cell volumes must sum to 8.0, got {sum_vol}"
        );
        for cell in &cells {
            assert!(cell.volume > 0.0);
            assert!(cell.polyhedron.vertices.len() >= 4);
            assert!(cell.polyhedron.faces.len() >= 4);
            assert!(!cell.neighbor_contacts.is_empty());
        }
    }

    #[test]
    fn voronoi_convex_hull_clipping_produces_watertight_symmetric_halves() {
        let box_hull = ConvexPolyhedron::from_aabb(Vec3::ZERO, Vec3::new(4.0, 2.0, 2.0));
        let (orig_vol, _) = box_hull.volume_and_centroid();
        assert!((orig_vol - 16.0).abs() < 1e-5);

        let seeds = vec![Vec3::new(1.0, 1.0, 1.0), Vec3::new(3.0, 1.0, 1.0)];
        let cells = slice_convex_hull_voronoi_cells(&box_hull, &seeds);
        assert_eq!(cells.len(), 2);
        assert!((cells[0].volume - 8.0).abs() < 1e-3);
        assert!((cells[1].volume - 8.0).abs() < 1e-3);
        assert!((cells[0].centroid.x - 1.0).abs() < 1e-3);
        assert!((cells[1].centroid.x - 3.0).abs() < 1e-3);
        // Shared face area on x=2 plane is 2 * 2 = 4.0
        assert!((cells[0].neighbor_contacts[0].1 - 4.0).abs() < 1e-3);
    }

    #[test]
    fn blast_hierarchy_breaks_overstressed_bond_promotes_children_and_detaches_island() {
        let mut blast = BlastSupportHierarchy::new(BlastStressSettings {
            hardness: 1.0,
            stress_linear_factor: 0.25,
            stress_angular_factor: 0.75,
            solver_iterations: 32,
            gravity: Vec3::new(0.0, -9.81, 0.0),
        });

        // Node 1: world-anchored foundation; Node 2: composite pillar active chunk with leaf children 3 & 4.
        blast.add_node(BlastChunkNode {
            id: 1,
            parent_id: None,
            children: vec![],
            centroid: Vec3::new(0.0, 0.0, 0.0),
            volume: 2.0,
            mass_kg: 5000.0,
            is_world_anchored: true,
            active_chunk: true,
            health: 100.0,
        });
        blast.add_node(BlastChunkNode {
            id: 2,
            parent_id: None,
            children: vec![3, 4],
            centroid: Vec3::new(0.0, 2.0, 0.0),
            volume: 2.0,
            mass_kg: 2000.0,
            is_world_anchored: false,
            active_chunk: true,
            health: 100.0,
        });
        blast.add_node(BlastChunkNode {
            id: 3,
            parent_id: Some(2),
            children: vec![],
            centroid: Vec3::new(-0.5, 2.0, 0.0),
            volume: 1.0,
            mass_kg: 1000.0,
            is_world_anchored: false,
            active_chunk: false,
            health: 50.0,
        });
        blast.add_node(BlastChunkNode {
            id: 4,
            parent_id: Some(2),
            children: vec![],
            centroid: Vec3::new(0.5, 2.0, 0.0),
            volume: 1.0,
            mass_kg: 1000.0,
            is_world_anchored: false,
            active_chunk: false,
            health: 50.0,
        });

        blast.add_bond(1, 2, 1.0, 50_000.0, 10_000.0, 100_000.0);
        // Apply extreme lateral shear force exceeding bond's max_shear_stress (10,000).
        blast.add_external_force(2, Vec3::new(45_000.0, 0.0, 0.0));

        let report = blast.solve_stress_and_fracture();
        assert_eq!(report.broken_bonds, vec![(1, 2)]);
        assert!(!blast.nodes[&2].active_chunk, "parent 2 must deactivate after promotion");
        assert!(blast.nodes[&3].active_chunk && blast.nodes[&4].active_chunk);
        assert_eq!(
            report.promotions,
            vec![BlastPromotionEvent {
                parent_id: 2,
                promoted_children: vec![3, 4]
            }]
        );
        assert!(!report.detached_islands.is_empty());
    }

    #[test]
    fn blast_hierarchy_survives_under_safe_compressive_load() {
        let mut blast = BlastSupportHierarchy::new(BlastStressSettings::default());
        blast.add_node(BlastChunkNode {
            id: 10,
            parent_id: None,
            children: vec![],
            centroid: Vec3::ZERO,
            volume: 1.0,
            mass_kg: 1000.0,
            is_world_anchored: true,
            active_chunk: true,
            health: 100.0,
        });
        blast.add_node(BlastChunkNode {
            id: 11,
            parent_id: None,
            children: vec![],
            centroid: Vec3::new(0.0, 1.0, 0.0),
            volume: 1.0,
            mass_kg: 100.0,
            is_world_anchored: false,
            active_chunk: true,
            health: 100.0,
        });
        blast.add_bond(10, 11, 1.0, 100_000.0, 100_000.0, 100_000.0);
        let report = blast.solve_stress_and_fracture();
        assert!(report.broken_bonds.is_empty());
        assert!(report.detached_islands.is_empty());
        assert!(blast.bonds[0].intact);
    }

    #[test]
    fn niagara_gas_hot_smoke_plume_rises_with_non_negative_density() {
        let mut grid = NiagaraGasGrid3D::new(NiagaraGasConfig {
            dims: [12, 18, 12],
            cell_size: 0.25,
            pressure_iterations: 24,
            ..Default::default()
        });

        for _ in 0..8 {
            grid.inject_sphere_source(Vec3::new(6.0, 3.0, 6.0), 2.0, 1.2, 4.0, 0.0, Vec3::ZERO);
            let stats = grid.step(1.0 / 30.0);
            assert!(stats.total_density > 0.0);
        }

        // Velocity above the hot plume source must be strictly upward (+Y > 0) due to buoyancy.
        let plume_vel = grid.cell_velocity(6, 5, 6);
        assert!(
            plume_vel.y > 0.1,
            "hot plume must rise via +Y buoyancy, got vy={}",
            plume_vel.y
        );
        assert!(
            grid.density.iter().all(|&d| d >= 0.0 && d.is_finite()),
            "smoke density must stay non-negative and finite"
        );
        assert!(grid.temperature.iter().all(|&t| t >= 0.0 && t.is_finite()));
    }

    #[test]
    fn niagara_gas_pressure_projection_reduces_divergence_monotonically() {
        let mut grid = NiagaraGasGrid3D::new(NiagaraGasConfig {
            dims: [10, 10, 10],
            cell_size: 0.5,
            ..Default::default()
        });
        // Inject a strongly divergent radial source velocity field.
        for k in 2..8 {
            for j in 2..8 {
                for i in 2..8 {
                    let uid = grid.u_idx(i, j, k);
                    let vid = grid.v_idx(i, j, k);
                    let wid = grid.w_idx(i, j, k);
                    grid.u[uid] = (i as f32 - 5.0) * 1.5;
                    grid.v[vid] = (j as f32 - 5.0) * 1.5;
                    grid.w[wid] = (k as f32 - 5.0) * 1.5;
                }
            }
        }

        let history = grid.project_pressure(48);
        assert!(history.len() == 49);
        assert!(history[0] > 1.0);
        for win in history.windows(2) {
            assert!(
                win[1] <= win[0] + 1e-6,
                "pressure projection must reduce L2 divergence monotonically: {} -> {}",
                win[0],
                win[1]
            );
        }
        assert!(
            history[48] < history[0] * 0.05,
            "48 iterations should suppress >95% of divergence: {} -> {}",
            history[0],
            history[48]
        );
    }

    #[test]
    fn niagara_gas_combustion_burns_fuel_into_heat_and_soot() {
        let mut grid = NiagaraGasGrid3D::new(NiagaraGasConfig {
            dims: [8, 12, 8],
            cell_size: 0.25,
            density_dissipation: 0.0,
            cooling_rate: 0.0,
            ..Default::default()
        });
        grid.inject_sphere_source(Vec3::new(4.0, 3.0, 4.0), 1.5, 0.0, 2.0, 2.0, Vec3::ZERO);
        let fuel_before: f32 = grid.fuel.iter().sum();
        let temp_before_sum: f32 = grid.temperature.iter().sum();
        let dens_before = grid.total_density();
        assert!(fuel_before > 0.0);
        assert_eq!(dens_before, 0.0);

        let stats = grid.step(0.1);
        let fuel_after: f32 = grid.fuel.iter().sum();
        let temp_after_sum: f32 = grid.temperature.iter().sum();
        assert!(fuel_after < fuel_before, "fuel must combust above ignition temperature");
        assert!(stats.total_density > 0.0, "combustion must yield soot density");
        assert!(temp_after_sum > temp_before_sum, "combustion must release heat");
    }

    #[test]
    fn niagara_gas_solid_obstacle_enforces_zero_normal_flux() {
        let mut grid = NiagaraGasGrid3D::new(NiagaraGasConfig {
            dims: [10, 12, 10],
            cell_size: 0.25,
            pressure_iterations: 20,
            ..Default::default()
        });
        let solid_cid = grid.cell_idx(5, 6, 5);
        grid.solid[solid_cid] = true;
        grid.inject_sphere_source(Vec3::new(5.0, 3.0, 5.0), 2.0, 1.0, 5.0, 0.0, Vec3::new(0.0, 3.0, 0.0));
        for _ in 0..6 {
            let stats = grid.step(1.0 / 30.0);
            assert!(stats.final_divergence_l2 <= stats.initial_divergence_l2 + 1e-5);
        }
        assert_eq!(grid.density[solid_cid], 0.0);
        assert_eq!(grid.v[grid.v_idx(5, 6, 5)], 0.0);
        assert_eq!(grid.v[grid.v_idx(5, 7, 5)], 0.0);
    }

    #[test]
    fn vehicle_torque_curve_interpolates_smoothly() {
        let drivetrain = TorqueCurveDrivetrain::default();
        let t_idle = drivetrain.sample_engine_torque(1000.0, 1.0);
        let t_mid = drivetrain.sample_engine_torque(2250.0, 1.0);
        let t_peak = drivetrain.sample_engine_torque(5500.0, 1.0);
        let t_half = drivetrain.sample_engine_torque(5500.0, 0.5);

        assert!((t_idle - 450.0 * 0.65).abs() < 1e-3);
        assert!((t_mid - 450.0 * 0.80).abs() < 1e-3);
        assert!((t_peak - 450.0).abs() < 1e-3);
        assert!((t_half - 225.0).abs() < 1e-3);
    }
}
