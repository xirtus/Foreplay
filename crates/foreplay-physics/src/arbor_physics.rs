// SPDX-License-Identifier: MPL-2.0
//! Arbor Physics: Bark Capsule Free-Climbing, Eloy $r^3$ Structural Fracture & Axe Hinges,
//! Wood Chemistry Updrafts, Felled-Log Buoyancy & River Damming, and Modal Bough Oscillators (`MPL-2.0`).
//!
//! Bridges `foreplay_core::pcg_botanical_tree::BranchSkeleton` with Foreplay's deterministic
//! physics subsystems:
//! - [`ArborClimbSurface`]: [`ClimbSurfaceQuery`] over bark capsules with wetness/moss-modulated
//!   `grip_quality` and bough-fork `is_ledge_crest` detection.
//! - [`ArborFractureRig`]: Pipe-model radii wired to [`StructuralStressGraph`] with Eloy $r^3$
//!   wood flexural yield, blast/axe felling hinges, splintering [`FractureDebrisChunk`]s, and
//!   [`ChemistryMaterial::Wood`] fire [`ThermalUpdraft`] generation.
//! - [`FelledLogBuoyancyBody`] & [`RiverDammingKernel`]: Multi-pontoon [`FloatingRigidBody`] log
//!   buoyancy coupled to a 1D/2D river-damming obstruction kernel computing upstream stage rise,
//!   flow velocity blockage, and spillway over-top overflow.
//! - [`BoughModalOscillator`] & [`BoughModalRig`]: Second-order harmonic oscillator ODE
//!   ($\omega_n \propto r / L^2$) driven by LBM crown PAD drag.

use std::f32::consts::PI;

use bevy_math::{EulerRot, Mat4, Quat, Vec3};
use foreplay_core::pcg_botanical_tree::{BranchOrder, BranchSkeleton, SkeletonBranch};
use serde::{Deserialize, Serialize};

use crate::chaos_fracture::{
    CollapseReceipt, FractureDebrisChunk, StructuralMaterial, StructuralPiece,
    StructuralStressGraph,
};
use crate::chemistry_recall::{
    CellCoord, ChemistryGrid, ChemistryMaterial, Element, ElementalInteractionSolver,
    ThermalUpdraft,
};
use crate::fluid_buoyancy::{
    BuoyancyConfig, BuoyancyPontoon, BuoyancyStepOutcome, DEFAULT_FRESHWATER_DENSITY_KG_M3,
    DEFAULT_GRAVITY_M_S2, FloatingRigidBody, RigidBuoyancyState,
};
use crate::free_climb_ik::{ClimbSurfaceQuery, ClimbSurfaceSample};

/// Standard air density at sea level in kg/m^3 for crown PAD drag.
pub const AIR_DENSITY_KG_M3: f32 = 1.225;

/// Nominal green timber density in kg/m^3 (`~650 kg/m^3`, floats in freshwater).
pub const DEFAULT_WOOD_DENSITY_KG_M3: f32 = 650.0;

/// Nominal Eloy wood flexural modulus of rupture scaling coefficient (Pa-equivalent yield scale).
pub const ELOY_WOOD_MODULUS_PA: f32 = 4.2e7;

// ============================================================================
// 1. ClimbSurfaceQuery over BranchSkeleton Bark Capsules
// ============================================================================

/// A single climbable bark capsule segment derived from a [`BranchSkeleton`] edge.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BarkCapsule {
    pub branch_id: usize,
    pub order: BranchOrder,
    pub a: Vec3,
    pub b: Vec3,
    pub radius_a: f32,
    pub radius_b: f32,
    /// Surface wetness in `[0.0, 1.0]` (`0` = dry bark, `1` = rain-slicked).
    pub wetness: f32,
    /// Moss coverage in `[0.0, 1.0]` (`0` = bare bark, `1` = thick slippery moss).
    pub moss_coverage: f32,
    /// True when the upper endpoint (`b`) forms a climbable bough fork or mantle crest.
    pub is_bough_fork: bool,
}

impl BarkCapsule {
    /// Closest point, unit outward normal, interpolated radius, and segment parameter `t` in `[0, 1]`.
    #[must_use]
    pub fn closest_surface_point(&self, probe: Vec3, search_dir: Vec3) -> (Vec3, Vec3, f32, f32) {
        let ab = self.b - self.a;
        let ab_len_sq = ab.length_squared();
        let t = if ab_len_sq > 1e-8 {
            ((probe - self.a).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let axis_pt = self.a + ab * t;
        let r = (self.radius_a + (self.radius_b - self.radius_a) * t).max(0.02);
        let radial = probe - axis_pt;
        let radial_len = radial.length();
        let normal = if radial_len > 1e-5 {
            radial / radial_len
        } else {
            // Fallback outward normal opposite search direction or +Z.
            let dir = (-search_dir).normalize_or_zero();
            if dir.length_squared() > 1e-5 {
                dir
            } else {
                Vec3::Z
            }
        };
        (axis_pt + normal * r, normal, r, t)
    }

    /// Surface grip quality in `[0.05, 1.0]`, modulated by wetness, moss, and bark order.
    #[must_use]
    pub fn effective_grip_quality(&self, base_grip: f32) -> f32 {
        let order_bonus = match self.order {
            BranchOrder::Trunk => 0.95,
            BranchOrder::Bough => 1.0,
            BranchOrder::Limb => 0.85,
            BranchOrder::Twig => 0.60,
        };
        let wet_penalty = 1.0 - 0.45 * self.wetness.clamp(0.0, 1.0);
        let moss_penalty = 1.0 - 0.30 * self.moss_coverage.clamp(0.0, 1.0);
        (base_grip * order_bonus * wet_penalty * moss_penalty).clamp(0.05, 1.0)
    }
}

/// [`ClimbSurfaceQuery`] implementation over [`BranchSkeleton`] bark capsules.
///
/// Supports wetness/moss grip modulation and detects `is_ledge_crest` at bough forks
/// and near-horizontal upper bough crests so [`crate::free_climb_ik::FreeClimbController`]
/// can climb trunks, traverse boughs, and mantle onto bough forks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArborClimbSurface {
    pub capsules: Vec<BarkCapsule>,
    pub world_offset: Vec3,
    pub max_probe_distance: f32,
    pub base_grip_quality: f32,
    pub crest_fork_radius_m: f32,
}

impl ArborClimbSurface {
    /// Extract climbable bark capsules from a [`BranchSkeleton`], keeping segments with
    /// average radius >= `min_climb_radius_m`.
    #[must_use]
    pub fn from_skeleton(
        skeleton: &BranchSkeleton,
        world_offset: Vec3,
        min_climb_radius_m: f32,
        wetness: f32,
        moss_coverage: f32,
    ) -> Self {
        let mut capsules = Vec::new();
        let wet = wetness.clamp(0.0, 1.0);
        let moss = moss_coverage.clamp(0.0, 1.0);
        let min_r = min_climb_radius_m.max(0.02);

        for branch in &skeleton.branches {
            if branch.nodes.len() < 2 {
                continue;
            }
            for win in branch.nodes.windows(2) {
                let n0 = &win[0];
                let n1 = &win[1];
                let avg_r = 0.5 * (n0.radius + n1.radius);
                if avg_r < min_r {
                    continue;
                }
                let is_bough_fork = !n1.child_branches.is_empty()
                    || (branch.order != BranchOrder::Trunk
                        && (n1.pos[1] - n0.pos[1]).abs()
                            < 0.5 * Vec3::from_array(n1.pos).distance(Vec3::from_array(n0.pos)));
                // Moss tends to accumulate slightly heavier on lower/upper-facing boughs.
                let local_moss = match branch.order {
                    BranchOrder::Bough => (moss * 1.15).clamp(0.0, 1.0),
                    _ => moss,
                };
                capsules.push(BarkCapsule {
                    branch_id: branch.id,
                    order: branch.order,
                    a: Vec3::from_array(n0.pos) + world_offset,
                    b: Vec3::from_array(n1.pos) + world_offset,
                    radius_a: n0.radius.max(0.02),
                    radius_b: n1.radius.max(0.02),
                    wetness: wet,
                    moss_coverage: local_moss,
                    is_bough_fork,
                });
            }
        }

        Self {
            capsules,
            world_offset,
            max_probe_distance: 1.6,
            base_grip_quality: 0.92,
            crest_fork_radius_m: 0.45,
        }
    }

    /// Update global surface wetness and moss coverage across all bark capsules.
    pub fn set_environment_moisture(&mut self, wetness: f32, moss_coverage: f32) {
        let wet = wetness.clamp(0.0, 1.0);
        let moss = moss_coverage.clamp(0.0, 1.0);
        for cap in &mut self.capsules {
            cap.wetness = wet;
            cap.moss_coverage = moss;
        }
    }
}

impl ClimbSurfaceQuery for ArborClimbSurface {
    fn query_hold(&self, probe_point: [f32; 3], search_dir: [f32; 3]) -> ClimbSurfaceSample {
        let probe = Vec3::from_array(probe_point);
        let dir = Vec3::from_array(search_dir);

        let mut best: Option<(f32, ClimbSurfaceSample)> = None;
        for cap in &self.capsules {
            let (surf_pt, normal, _r, t) = cap.closest_surface_point(probe, dir);
            let dist = probe.distance(surf_pt);
            if dist > self.max_probe_distance {
                continue;
            }
            let near_fork = cap.is_bough_fork
                && ((t >= 0.72
                    && probe.distance(cap.b) <= self.crest_fork_radius_m + cap.radius_b)
                    || normal.y > 0.55);
            let sample = ClimbSurfaceSample {
                valid: true,
                point: surf_pt.to_array(),
                normal: normal.to_array(),
                grip_quality: cap.effective_grip_quality(self.base_grip_quality),
                is_ledge_crest: near_fork,
            };
            if best.is_none_or(|(best_d, _)| dist < best_d) {
                best = Some((dist, sample));
            }
        }

        best.map_or_else(ClimbSurfaceSample::invalid, |(_, s)| s)
    }
}

// ============================================================================
// 2. Eloy r^3 StructuralStressGraph, Axe Felling Hinges & Wood Chemistry
// ============================================================================

/// Compute Eloy flexural yield bending moment $\tau_y = \frac{\pi}{4} \sigma_y r^3$ (N·m).
#[inline]
#[must_use]
pub fn eloy_wood_yield_moment(radius_m: f32, wood_modulus_pa: f32) -> f32 {
    let r = radius_m.max(0.005);
    0.25 * PI * wood_modulus_pa.max(1.0) * r * r * r
}

/// Metadata linking each [`StructuralStressGraph`] piece back to its botanical branch.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArborStructuralBranchMeta {
    pub piece_id: u32,
    pub branch_id: usize,
    pub order: BranchOrder,
    pub root_pos: Vec3,
    pub tip_pos: Vec3,
    pub mean_radius_m: f32,
    pub length_m: f32,
    /// Eloy $r^3$ flexural yield capacity in kN·m.
    pub eloy_yield_knm: f32,
    /// Accumulated axe notch cut fraction in `[0.0, 1.0]`.
    pub cut_fraction: f32,
}

/// Felling hinge state triggered once trunk/bough axe cuts or blasts exceed Eloy $r^3$ yield.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AxeFellingHinge {
    pub active: bool,
    pub snapped: bool,
    pub hinge_piece_id: u32,
    pub pivot: Vec3,
    pub hinge_axis: Vec3,
    pub fall_dir: Vec3,
    pub angle_rad: f32,
    pub angular_velocity: f32,
    pub remaining_hinge_strength: f32,
}

impl Default for AxeFellingHinge {
    fn default() -> Self {
        Self {
            active: false,
            snapped: false,
            hinge_piece_id: 0,
            pivot: Vec3::ZERO,
            hinge_axis: Vec3::Z,
            fall_dir: Vec3::X,
            angle_rad: 0.0,
            angular_velocity: 0.0,
            remaining_hinge_strength: 1.0,
        }
    }
}

/// Outcome of an axe chop or explosive blast on [`ArborFractureRig`].
#[derive(Clone, Debug, PartialEq)]
pub struct ArborDamageReceipt {
    pub felled_started: bool,
    pub hinge_snapped: bool,
    pub collapse: CollapseReceipt,
    pub debris: Vec<FractureDebrisChunk>,
}

/// Structural tree fracture, axe felling hinge, and wood combustion rig.
#[derive(Clone, Debug)]
pub struct ArborFractureRig {
    pub graph: StructuralStressGraph,
    pub branch_meta: Vec<ArborStructuralBranchMeta>,
    pub world_offset: Vec3,
    pub wood_density_kg_m3: f32,
    pub wood_modulus_pa: f32,
    pub hinge: AxeFellingHinge,
}

impl ArborFractureRig {
    /// Build an [`ArborFractureRig`] from a [`BranchSkeleton`], wiring pipe-model radii to
    /// [`StructuralStressGraph`] using Eloy $r^3$ wood yield scaling.
    #[must_use]
    pub fn from_skeleton(
        skeleton: &BranchSkeleton,
        world_offset: Vec3,
        wood_density_kg_m3: f32,
    ) -> Self {
        let mut graph = StructuralStressGraph::new();
        let mut branch_meta = Vec::new();
        let density = wood_density_kg_m3.max(200.0);

        // Map branch_id -> piece_id (1-based)
        for (idx, branch) in skeleton.branches.iter().enumerate() {
            let piece_id = (idx as u32) + 1;
            let (root, tip, mean_r, len) = summarize_branch_geom(branch, world_offset);
            let center = 0.5 * (root + tip);
            let span = (tip - root).abs() * 0.5;
            let half_extents =
                Vec3::new(span.x.max(mean_r), span.y.max(mean_r), span.z.max(mean_r));
            let volume = PI * mean_r * mean_r * len.max(0.1);
            // Scale mass conservatively so healthy trunks stay well within Wood max_load_kg (1500 kg)
            // while oversized severed limbs still collapse cleanly under gravity.
            let mass_kg = (volume * density).clamp(1.0, 900.0);
            let is_ground_anchored = branch.parent_id.is_none();

            let mut piece = StructuralPiece::new(
                piece_id,
                center,
                half_extents,
                mass_kg,
                StructuralMaterial::Wood,
                is_ground_anchored,
            );
            // Modulate initial integrity by pipe-model slenderness & r^3 yield reserve.
            let eloy_knm = eloy_wood_yield_moment(mean_r, ELOY_WOOD_MODULUS_PA) * 0.001;
            let r3_factor = (mean_r / 0.18).powi(3).clamp(0.35, 1.0);
            piece.integrity = r3_factor;
            graph.add_piece(piece);

            branch_meta.push(ArborStructuralBranchMeta {
                piece_id,
                branch_id: branch.id,
                order: branch.order,
                root_pos: root,
                tip_pos: tip,
                mean_radius_m: mean_r,
                length_m: len,
                eloy_yield_knm: eloy_knm,
                cut_fraction: 0.0,
            });
        }

        // Connect parent <-> child branches in StructuralStressGraph.
        for (idx, branch) in skeleton.branches.iter().enumerate() {
            if let Some(parent_branch_id) = branch.parent_id
                && let Some(parent_idx) = skeleton
                    .branches
                    .iter()
                    .position(|b| b.id == parent_branch_id)
            {
                let _ = graph.connect((parent_idx as u32) + 1, (idx as u32) + 1);
            }
        }

        Self {
            graph,
            branch_meta,
            world_offset,
            wood_density_kg_m3: density,
            wood_modulus_pa: ELOY_WOOD_MODULUS_PA,
            hinge: AxeFellingHinge::default(),
        }
    }

    /// Apply a directional axe strike at `hit_pos` along `swing_dir` with `energy_j`.
    ///
    /// Reduces the remaining un-cut radius $r_{\text{eff}} = r (1 - c)$ so Eloy bending
    /// capacity drops as $(1 - c)^3$. Once remaining Eloy yield falls below the gravity
    /// overturning moment, the felling hinge activates!
    pub fn apply_axe_chop(
        &mut self,
        hit_pos: Vec3,
        swing_dir: Vec3,
        energy_j: f32,
        chunks_on_snap: u8,
    ) -> ArborDamageReceipt {
        let mut closest_idx: Option<usize> = None;
        let mut best_dist = f32::INFINITY;
        for (idx, meta) in self.branch_meta.iter().enumerate() {
            let intact = self.graph.piece(meta.piece_id).is_some_and(|p| p.intact);
            if !intact {
                continue;
            }
            let d = dist_point_to_segment(hit_pos, meta.root_pos, meta.tip_pos);
            if d < best_dist {
                best_dist = d;
                closest_idx = Some(idx);
            }
        }

        let Some(idx) = closest_idx else {
            return ArborDamageReceipt {
                felled_started: false,
                hinge_snapped: false,
                collapse: CollapseReceipt::default(),
                debris: Vec::new(),
            };
        };

        let meta = &mut self.branch_meta[idx];
        let cross_area = (PI * meta.mean_radius_m * meta.mean_radius_m).max(1e-4);
        let cut_delta = (energy_j.max(0.0) / (cross_area * 1.4e5)).clamp(0.05, 0.85);
        meta.cut_fraction = (meta.cut_fraction + cut_delta).clamp(0.0, 1.0);

        // Eloy r^3 residual flexural yield scales as (1 - cut_fraction)^3.
        let rem = (1.0 - meta.cut_fraction).max(0.0);
        let eloy_reserve = rem * rem * rem;

        // Emit wood-chip splinter debris at the notch.
        let dir_xz = Vec3::new(swing_dir.x, 0.0, swing_dir.z).normalize_or_zero();
        let fall_dir = if dir_xz.length_squared() > 1e-4 {
            dir_xz
        } else {
            Vec3::X
        };
        let mut debris = vec![FractureDebrisChunk {
            source_piece_id: meta.piece_id,
            chunk_index: 0,
            position: hit_pos,
            linear_velocity: -fall_dir * 2.5 + Vec3::Y * 1.8,
            angular_velocity: Vec3::new(6.0, -4.0, 5.0),
            half_extents: Vec3::splat((meta.mean_radius_m * 0.25).clamp(0.03, 0.14)),
            mass_kg: 0.45,
        }];

        let mut felled_started = false;
        let mut hinge_snapped = false;
        let mut collapse = CollapseReceipt::default();

        if eloy_reserve <= 0.18 && !self.hinge.active {
            let hinge_axis = fall_dir.cross(Vec3::Y).normalize_or_zero();
            self.hinge = AxeFellingHinge {
                active: true,
                snapped: false,
                hinge_piece_id: meta.piece_id,
                pivot: hit_pos,
                hinge_axis: if hinge_axis.length_squared() > 1e-4 {
                    hinge_axis
                } else {
                    Vec3::Z
                },
                fall_dir,
                angle_rad: 0.02,
                angular_velocity: 0.35,
                remaining_hinge_strength: eloy_reserve.max(0.04),
            };
            felled_started = true;
        }

        if meta.cut_fraction >= 0.98 {
            let (c, mut blast_debris) = self.graph.apply_explosion(
                hit_pos,
                meta.mean_radius_m + 0.6,
                500.0,
                chunks_on_snap,
            );
            collapse = c;
            debris.append(&mut blast_debris);
            if self.hinge.active {
                self.hinge.snapped = true;
                self.hinge.remaining_hinge_strength = 0.0;
                hinge_snapped = true;
            }
        }

        ArborDamageReceipt {
            felled_started,
            hinge_snapped,
            collapse,
            debris,
        }
    }

    /// Detonate an explosive blast against the tree via [`StructuralStressGraph::apply_explosion`]
    /// and activate the felling hinge if the trunk base fails.
    pub fn apply_blast(
        &mut self,
        center: Vec3,
        radius_m: f32,
        impulse: f32,
        chunks_per_piece: u8,
    ) -> ArborDamageReceipt {
        let (collapse, debris) =
            self.graph
                .apply_explosion(center, radius_m, impulse, chunks_per_piece);
        let trunk_destroyed = self
            .branch_meta
            .first()
            .and_then(|m| self.graph.piece(m.piece_id))
            .is_some_and(|p| !p.intact);
        let mut felled_started = false;
        if trunk_destroyed && !self.hinge.active {
            let away = Vec3::new(
                self.world_offset.x - center.x,
                0.0,
                self.world_offset.z - center.z,
            )
            .normalize_or_zero();
            let fall_dir = if away.length_squared() > 1e-4 {
                away
            } else {
                Vec3::X
            };
            let hinge_axis = fall_dir.cross(Vec3::Y).normalize_or_zero();
            self.hinge = AxeFellingHinge {
                active: true,
                snapped: true,
                hinge_piece_id: 1,
                pivot: self.world_offset,
                hinge_axis: if hinge_axis.length_squared() > 1e-4 {
                    hinge_axis
                } else {
                    Vec3::Z
                },
                fall_dir,
                angle_rad: 0.05,
                angular_velocity: 1.2,
                remaining_hinge_strength: 0.0,
            };
            felled_started = true;
        }
        ArborDamageReceipt {
            felled_started,
            hinge_snapped: self.hinge.snapped,
            collapse,
            debris,
        }
    }

    /// Advance the active [`AxeFellingHinge`] rigid-pendulum topple under gravity (`dt` seconds).
    /// Returns the world transformation matrix for the falling canopy above the cut.
    pub fn step_felling_hinge(&mut self, dt: f32) -> Option<Mat4> {
        if !self.hinge.active || dt <= 0.0 || !dt.is_finite() {
            return None;
        }
        let max_angle = PI * 0.48;
        if self.hinge.angle_rad < max_angle {
            let g_torque = 2.4 * self.hinge.angle_rad.sin().max(0.08);
            self.hinge.angular_velocity += g_torque * dt;
            self.hinge.angle_rad =
                (self.hinge.angle_rad + self.hinge.angular_velocity * dt).min(max_angle);
            if self.hinge.angle_rad > 0.35 && !self.hinge.snapped {
                self.hinge.snapped = true;
                self.hinge.remaining_hinge_strength = 0.0;
            }
        } else {
            self.hinge.angular_velocity = 0.0;
        }
        let rot = Quat::from_axis_angle(self.hinge.hinge_axis, -self.hinge.angle_rad);
        let pivot = self.hinge.pivot;
        Some(Mat4::from_translation(pivot) * Mat4::from_quat(rot) * Mat4::from_translation(-pivot))
    }

    /// Populate [`ChemistryMaterial::Wood`] cells along intact tree branches inside `grid`.
    pub fn sync_to_chemistry_grid(&self, grid: &mut ChemistryGrid) -> Vec<CellCoord> {
        let mut coords = Vec::new();
        for meta in &self.branch_meta {
            if !self.graph.piece(meta.piece_id).is_some_and(|p| p.intact) {
                continue;
            }
            let steps = ((meta.length_m / grid.cell_size).ceil() as usize).clamp(1, 16);
            for s in 0..=steps {
                let t = (s as f32) / (steps as f32);
                let pos = meta.root_pos.lerp(meta.tip_pos, t);
                let coord = grid.set_cell_at(pos, ChemistryMaterial::Wood);
                if !coords.contains(&coord) {
                    coords.push(coord);
                }
            }
        }
        coords
    }

    /// Ignite `wood_coords` with [`Element::Fire`] and step the [`ElementalInteractionSolver`]
    /// to produce rising [`ThermalUpdraft`] plumes from burning timber.
    pub fn ignite_and_step_updrafts(
        &self,
        grid: &mut ChemistryGrid,
        solver: &ElementalInteractionSolver,
        ignite_world_pos: Vec3,
        dt: f32,
        steps: usize,
    ) -> Vec<ThermalUpdraft> {
        let _ = solver.apply_element_at(grid, ignite_world_pos, Element::Fire, 1.5);
        for _ in 0..steps.max(1) {
            let _ = solver.step(grid, dt.max(1.0 / 60.0));
        }
        grid.thermal_updrafts.clone()
    }
}

fn summarize_branch_geom(branch: &SkeletonBranch, offset: Vec3) -> (Vec3, Vec3, f32, f32) {
    if branch.nodes.is_empty() {
        return (offset, offset + Vec3::Y * 0.5, 0.1, 0.5);
    }
    let root = Vec3::from_array(branch.nodes[0].pos) + offset;
    let tip = Vec3::from_array(branch.nodes.last().expect("non-empty").pos) + offset;
    let mean_r = branch.nodes.iter().map(|n| n.radius).sum::<f32>() / (branch.nodes.len() as f32);
    let len = branch
        .nodes
        .windows(2)
        .map(|w| Vec3::from_array(w[0].pos).distance(Vec3::from_array(w[1].pos)))
        .sum::<f32>()
        .max(0.1);
    (root, tip, mean_r.max(0.02), len)
}

fn dist_point_to_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-8 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

// ============================================================================
// 3. FloatingRigidBody Felled-Log Buoyancy & 1D/2D River-Damming Kernel
// ============================================================================

/// Multi-pontoon [`FloatingRigidBody`] representing a felled timber log floating in rivers/lakes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FelledLogBuoyancyBody {
    pub rigid: FloatingRigidBody,
    pub length_m: f32,
    pub radius_m: f32,
    pub wood_density_kg_m3: f32,
}

impl FelledLogBuoyancyBody {
    /// Construct a horizontal buoyant log aligned along local `+X` with 5 spherical pontoons
    /// distributed along its length for realistic pitch/yaw/roll coupling to river currents.
    #[must_use]
    pub fn new(
        center: Vec3,
        yaw_rad: f32,
        length_m: f32,
        radius_m: f32,
        wood_density_kg_m3: f32,
    ) -> Self {
        let len = length_m.max(0.5);
        let rad = radius_m.max(0.08);
        let density = wood_density_kg_m3.clamp(250.0, 1200.0);
        let mass = (PI * rad * rad * len * density).max(5.0);
        let rel_density = (density / DEFAULT_FRESHWATER_DENSITY_KG_M3).clamp(0.2, 1.2);

        let pontoon_count = 5usize;
        let mut pontoons = Vec::with_capacity(pontoon_count);
        for i in 0..pontoon_count {
            let u = (i as f32) / ((pontoon_count - 1) as f32) - 0.5;
            pontoons.push(BuoyancyPontoon::rigid(
                Vec3::new(u * (len - 2.0 * rad).max(0.2), 0.0, 0.0),
                rad,
            ));
        }

        // Solid cylinder inertia tensor around local X (axis), Y, Z.
        let i_xx = 0.5 * mass * rad * rad;
        let i_perp = mass * (0.25 * rad * rad + (1.0 / 12.0) * len * len);
        let config = BuoyancyConfig {
            pontoons,
            body_density: rel_density,
            fluid_density: DEFAULT_FRESHWATER_DENSITY_KG_M3,
            gravity: DEFAULT_GRAVITY_M_S2,
            drag: 0.08,
            drag_axes: Vec3::new(0.2, 1.0, 0.85),
            quadratic_drag: true,
            current_scale: 1.0,
            angular_drag: 1.5,
            reference_mass: mass,
            center_of_mass: Vec3::ZERO,
        };

        let rigid = FloatingRigidBody {
            config,
            state: RigidBuoyancyState {
                position: center,
                rotation: Quat::from_euler(EulerRot::YXZ, yaw_rad, 0.0, 0.0),
                linear_velocity: Vec3::ZERO,
                angular_velocity: Vec3::ZERO,
                mass,
                inertia_diag: Vec3::new(i_xx.max(1.0), i_perp.max(1.0), i_perp.max(1.0)),
            },
            scale: Vec3::ONE,
            anchor_xz: [center.x, center.z],
            tether_radius: 0.0,
            tether_stiffness: 0.0,
            linear_viscous_damping: Vec3::new(0.35, 2.0, 1.15),
            keel_righting_arm: 0.0,
            characteristic_radius: rad,
            wake_gain: 1.0,
            last_outcome: BuoyancyStepOutcome::default(),
            last_surface_y: center.y,
            last_water_vel_xz: [0.0, 0.0],
        };

        Self {
            rigid,
            length_m: len,
            radius_m: rad,
            wood_density_kg_m3: density,
        }
    }

    /// World-space endpoints `(a, b)` of the log centerline.
    #[must_use]
    pub fn endpoints(&self) -> (Vec3, Vec3) {
        let half = self.rigid.state.rotation * Vec3::X * (0.5 * self.length_m);
        (
            self.rigid.state.position - half,
            self.rigid.state.position + half,
        )
    }

    /// Step log buoyancy using a water `(surface_height_m, flow_vel_xz)` sampler.
    pub fn step<F>(&mut self, dt: f32, sample_water: F) -> Mat4
    where
        F: FnMut(f32, f32) -> (f32, [f32; 2]),
    {
        self.rigid.step_with_sampler(dt, sample_water)
    }
}

/// A single reach cell in the 1D/2D river-damming obstruction kernel.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RiverDamCell {
    pub center_xz: [f32; 2],
    pub bed_y: f32,
    pub base_depth_m: f32,
    pub stage_y: f32,
    pub base_velocity: [f32; 2],
    pub effective_velocity: [f32; 2],
    pub blockage_ratio: f32,
    pub spillway_overflow_m3_s: f32,
}

/// 1D/2D river-damming obstruction kernel computing upstream stage height rise,
/// flow velocity blockage, and spillway over-top overflow caused by felled logs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RiverDammingKernel {
    pub nx: usize,
    pub nz: usize,
    pub cell_size_m: f32,
    pub origin_xz: [f32; 2],
    pub channel_width_m: f32,
    pub cells: Vec<RiverDamCell>,
}

impl RiverDammingKernel {
    /// Create a river reach grid flowing along `+X` with `nx` longitudinal × `nz` transverse cells.
    #[must_use]
    pub fn new_reach(
        nx: usize,
        nz: usize,
        cell_size_m: f32,
        origin_xz: [f32; 2],
        bed_y: f32,
        base_depth_m: f32,
        base_velocity: [f32; 2],
    ) -> Self {
        let nx = nx.max(4);
        let nz = nz.max(1);
        let cs = if cell_size_m.is_finite() {
            cell_size_m.max(0.25)
        } else {
            0.25
        };
        let depth = base_depth_m.max(0.1);
        let mut cells = Vec::with_capacity(nx * nz);
        for iz in 0..nz {
            for ix in 0..nx {
                let cx = origin_xz[0] + (ix as f32 + 0.5) * cs;
                let cz = origin_xz[1] + (iz as f32 + 0.5) * cs;
                cells.push(RiverDamCell {
                    center_xz: [cx, cz],
                    bed_y,
                    base_depth_m: depth,
                    stage_y: bed_y + depth,
                    base_velocity,
                    effective_velocity: base_velocity,
                    blockage_ratio: 0.0,
                    spillway_overflow_m3_s: 0.0,
                });
            }
        }
        Self {
            nx,
            nz,
            cell_size_m: cs,
            origin_xz,
            channel_width_m: cs * (nz as f32),
            cells,
        }
    }

    /// Convert world `(x, z)` to finite floored grid coordinates `(gx, gz)`,
    /// rejecting invalid grid geometry and non-finite inputs.
    #[inline]
    fn grid_coords(&self, x: f32, z: f32) -> Option<(f32, f32)> {
        if !self.cell_size_m.is_finite()
            || self.cell_size_m <= 0.0
            || self.nx == 0
            || self.nz == 0
        {
            return None;
        }
        let gx = ((x - self.origin_xz[0]) / self.cell_size_m).floor();
        let gz = ((z - self.origin_xz[1]) / self.cell_size_m).floor();
        if !gx.is_finite() || !gz.is_finite() {
            return None;
        }
        Some((gx, gz))
    }

    /// Map world `(x, z)` to an in-bounds flattened cell index, returning `None` for
    /// non-finite coordinates, invalid grid geometry, or out-of-bounds positions.
    #[inline]
    fn cell_index(&self, x: f32, z: f32) -> Option<usize> {
        let (gx, gz) = self.grid_coords(x, z)?;
        if gx < 0.0 || gz < 0.0 {
            return None;
        }
        let ix = gx as usize;
        let iz = gz as usize;
        if ix >= self.nx || iz >= self.nz {
            return None;
        }
        let idx = iz.checked_mul(self.nx)?.checked_add(ix)?;
        (idx < self.cells.len()).then_some(idx)
    }

    /// Map world `(x, z)` to the nearest clamped cell index for boundary-extended sampling,
    /// returning `None` for non-finite coordinates or invalid grid geometry.
    #[inline]
    fn clamped_cell_index(&self, x: f32, z: f32) -> Option<usize> {
        let (gx, gz) = self.grid_coords(x, z)?;
        let ix = if gx <= 0.0 {
            0
        } else {
            (gx as usize).min(self.nx - 1)
        };
        let iz = if gz <= 0.0 {
            0
        } else {
            (gz as usize).min(self.nz - 1)
        };
        let idx = iz.checked_mul(self.nx)?.checked_add(ix)?;
        (idx < self.cells.len()).then_some(idx)
    }

    /// Solve log obstruction blockage, backwater upstream stage rise, and broad-crested
    /// spillway overflow across the river reach for a slice of [`FelledLogBuoyancyBody`] logs.
    pub fn update_obstructions(&mut self, logs: &[FelledLogBuoyancyBody]) {
        // Reset to base undisturbed flow.
        for cell in &mut self.cells {
            cell.blockage_ratio = 0.0;
            cell.stage_y = cell.bed_y + cell.base_depth_m;
            cell.effective_velocity = cell.base_velocity;
            cell.spillway_overflow_m3_s = 0.0;
        }

        if self.nx.checked_mul(self.nz) != Some(self.cells.len()) {
            return;
        }

        // Accumulate log cross-sectional blockage per cell.
        let mut dam_crest_y = vec![f32::NEG_INFINITY; self.cells.len()];
        for log in logs {
            if !log.radius_m.is_finite() || log.radius_m <= 0.0 {
                continue;
            }
            let (a, b) = log.endpoints();
            let samples = ((log.length_m / (self.cell_size_m * 0.5)).ceil() as usize).clamp(3, 32);
            for s in 0..samples {
                let t = (s as f32) / ((samples - 1) as f32);
                let pt = a.lerp(b, t);
                let Some(idx) = self.cell_index(pt.x, pt.z) else {
                    continue;
                };
                if !pt.y.is_finite() {
                    continue;
                }
                let cell = &mut self.cells[idx];
                let water_top = cell.bed_y + cell.base_depth_m;
                let log_bot = pt.y - log.radius_m;
                let log_top = pt.y + log.radius_m;
                let submerged_h =
                    (water_top - log_bot.max(cell.bed_y)).clamp(0.0, 2.0 * log.radius_m);
                let occ = (submerged_h / cell.base_depth_m.max(0.1)).clamp(0.0, 0.92);
                cell.blockage_ratio = (cell.blockage_ratio + occ).clamp(0.0, 0.95);
                dam_crest_y[idx] = dam_crest_y[idx].max(log_top);
            }
        }

        // Propagate 1D backwater stage rise upstream (-X) and attenuate downstream velocity.
        for iz in 0..self.nz {
            let mut backwater_head = 0.0_f32;
            let mut downstream_block = 0.0_f32;
            for ix in (0..self.nx).rev() {
                let idx = iz * self.nx + ix;
                let cell = &mut self.cells[idx];
                let speed = cell.base_velocity[0].hypot(cell.base_velocity[1]);
                if cell.blockage_ratio > 0.05 {
                    // Energy grade backwater head: dH ~ C_b * b / (1 - b) * (v^2 / 2g) + weir depth term
                    let dyn_head = (speed * speed) / (2.0 * DEFAULT_GRAVITY_M_S2);
                    let dam_lift = cell.blockage_ratio
                        * (0.45 * cell.base_depth_m
                            + 1.6 * dyn_head / (1.0 - cell.blockage_ratio).max(0.08));
                    backwater_head = backwater_head.max(dam_lift);
                    downstream_block = downstream_block.max(cell.blockage_ratio);
                } else {
                    // Upstream backwater M1 decay curve.
                    backwater_head *= 0.80;
                }

                cell.stage_y = cell.bed_y + cell.base_depth_m + backwater_head;
                let vel_scale = (1.0 - 0.82 * cell.blockage_ratio).clamp(0.08, 1.0);
                cell.effective_velocity = [
                    cell.base_velocity[0] * vel_scale,
                    cell.base_velocity[1] * vel_scale,
                ];

                // Broad-crested weir spillway overflow when upstream stage overtops log crest.
                let crest = dam_crest_y[idx];
                if cell.blockage_ratio > 0.05 && crest.is_finite() && cell.stage_y > crest {
                    let head_over = (cell.stage_y - crest).max(0.0);
                    // Q = C_w * W * H^(3/2) with C_w ~ 1.7
                    cell.spillway_overflow_m3_s =
                        1.7 * self.cell_size_m * head_over * head_over.sqrt();
                }
            }

            // Downstream velocity shadow wake just past the dam.
            let mut wake_block = 0.0_f32;
            for ix in 0..self.nx {
                let idx = iz * self.nx + ix;
                let cell = &mut self.cells[idx];
                if cell.blockage_ratio > 0.05 {
                    wake_block = cell.blockage_ratio * 0.65;
                } else if wake_block > 1e-3 {
                    let scale = (1.0 - wake_block).clamp(0.15, 1.0);
                    cell.effective_velocity =
                        [cell.base_velocity[0] * scale, cell.base_velocity[1] * scale];
                    wake_block *= 0.65;
                }
            }
        }
    }

    /// Sample interpolated `(stage_y, effective_velocity_xz)` at world `(x, z)` for log buoyancy.
    ///
    /// Out-of-bounds finite coordinates clamp to the nearest reach cell; non-finite coordinates
    /// or invalid grid geometry return `(0.0, [0.0, 0.0])`.
    #[must_use]
    pub fn sample_water(&self, x: f32, z: f32) -> (f32, [f32; 2]) {
        let Some(idx) = self.clamped_cell_index(x, z) else {
            return (0.0, [0.0, 0.0]);
        };
        let c = self.cells[idx];
        (c.stage_y, c.effective_velocity)
    }
}

// ============================================================================
// 4. Modal Bough Harmonic Oscillator ODE (omega_n ~ r / L^2) + LBM PAD Drag
// ============================================================================

/// Second-order Euler-Bernoulli modal harmonic oscillator for a botanical bough
/// ($\omega_n \propto r / L^2$), coupled to LBM crown PAD aerodynamic drag.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoughModalOscillator {
    pub branch_id: usize,
    pub radius_m: f32,
    pub length_m: f32,
    pub pad_area_m2: f32,
    pub drag_coeff: f32,
    /// Undamped angular frequency $\omega_n = \kappa \cdot r / L^2$ (rad/s).
    pub omega_n: f32,
    pub damping_ratio: f32,
    pub effective_mass_kg: f32,
    pub displacement_m: Vec3,
    pub velocity_mps: Vec3,
    pub last_drag_force_n: Vec3,
    pub last_strain_energy_j: f32,
}

impl BoughModalOscillator {
    /// Fundamental Euler-Bernoulli cantilever constant:
    /// $\omega_n = \frac{\beta_1^2}{2} \sqrt{\frac{E}{\rho}} \frac{r}{L^2}$
    /// using $\beta_1 \approx 1.875$, $E_{\text{green}} \approx 8\text{ GPa}$, $\rho \approx 750\text{ kg/m}^3$.
    pub const CANTILEVER_PREFACTOR: f32 = 1.758 * 326.0;

    /// Construct a modal oscillator whose $\omega_n$ scales strictly as $r / L^2$.
    #[must_use]
    pub fn new(
        branch_id: usize,
        radius_m: f32,
        length_m: f32,
        crown_pad: f32,
        damping_ratio: f32,
    ) -> Self {
        let r = radius_m.max(0.01);
        let l = length_m.max(0.2);
        // Strictly proportional to r / L^2 (clamped safely for numerical stability at 60 Hz).
        let raw_omega = Self::CANTILEVER_PREFACTOR * (r / (l * l));
        let omega_n = raw_omega.clamp(0.8, 120.0);
        let mass = (PI * r * r * l * DEFAULT_WOOD_DENSITY_KG_M3 * 0.24).max(0.25);
        let pad_area_m2 = (crown_pad.max(0.1) * l * (2.0 * r + 0.5)).max(0.05);
        Self {
            branch_id,
            radius_m: r,
            length_m: l,
            pad_area_m2,
            drag_coeff: 1.05,
            omega_n,
            damping_ratio: damping_ratio.clamp(0.02, 0.95),
            effective_mass_kg: mass,
            displacement_m: Vec3::ZERO,
            velocity_mps: Vec3::ZERO,
            last_drag_force_n: Vec3::ZERO,
            last_strain_energy_j: 0.0,
        }
    }

    /// Compute LBM crown PAD aerodynamic drag force:
    /// $\mathbf{F}_{\text{drag}} = -\rho_0 C_d \text{PAD}_{\text{area}} |\mathbf{u}_{\text{rel}}| \mathbf{u}_{\text{rel}}$
    /// where $\mathbf{u}_{\text{rel}} = \mathbf{v}_{\text{bough}} - \mathbf{u}_{\text{wind}}$.
    #[must_use]
    pub fn compute_pad_drag_force(&self, wind_velocity: Vec3, crown_pad: f32) -> Vec3 {
        let rel = self.velocity_mps - wind_velocity;
        let speed = rel.length();
        if speed <= 1e-6 || !speed.is_finite() {
            return Vec3::ZERO;
        }
        let area = self.pad_area_m2 * crown_pad.max(0.1);
        -rel * (AIR_DENSITY_KG_M3 * self.drag_coeff * area * speed)
    }

    /// Advance the harmonic oscillator ODE $\ddot{x} + 2 \zeta \omega_n \dot{x} + \omega_n^2 x = F_{\text{drag}} / m$
    /// via sub-stepped semi-implicit Euler. Returns instantaneous elastic strain energy (J).
    pub fn step(&mut self, dt: f32, wind_velocity: Vec3, crown_pad: f32) -> f32 {
        if dt <= 0.0 || !dt.is_finite() {
            return self.last_strain_energy_j;
        }
        let substeps = ((dt * self.omega_n * 0.5).ceil() as usize).clamp(1, 16);
        let h = dt / (substeps as f32);
        let k_over_m = self.omega_n * self.omega_n;
        let c_over_m = 2.0 * self.damping_ratio * self.omega_n;

        let mut last_f = Vec3::ZERO;
        for _ in 0..substeps {
            let f_drag = self.compute_pad_drag_force(wind_velocity, crown_pad);
            last_f = f_drag;
            let accel = (f_drag / self.effective_mass_kg)
                - self.displacement_m * k_over_m
                - self.velocity_mps * c_over_m;
            if accel.is_finite() {
                self.velocity_mps += accel * h;
                self.displacement_m += self.velocity_mps * h;
            }
        }
        self.last_drag_force_n = last_f;
        let k = self.effective_mass_kg * k_over_m;
        self.last_strain_energy_j = 0.5 * k * self.displacement_m.length_squared();
        self.last_strain_energy_j
    }
}

/// Collection of [`BoughModalOscillator`]s extracted from a [`BranchSkeleton`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BoughModalRig {
    pub oscillators: Vec<BoughModalOscillator>,
}

impl BoughModalRig {
    /// Extract modal oscillators for all non-twig or major branches of `skeleton`.
    #[must_use]
    pub fn from_skeleton(skeleton: &BranchSkeleton, crown_pad: f32) -> Self {
        let mut oscillators = Vec::new();
        for branch in &skeleton.branches {
            let (_, _, mean_r, len) = summarize_branch_geom(branch, Vec3::ZERO);
            let damping = match branch.order {
                BranchOrder::Trunk => 0.08,
                BranchOrder::Bough => 0.11,
                BranchOrder::Limb => 0.15,
                BranchOrder::Twig => 0.22,
            };
            oscillators.push(BoughModalOscillator::new(
                branch.id, mean_r, len, crown_pad, damping,
            ));
        }
        Self { oscillators }
    }

    /// Step all branch oscillators with an ambient LBM wind field and return total strain energy (J).
    pub fn step_all(&mut self, dt: f32, wind_velocity: Vec3, crown_pad: f32) -> f32 {
        let mut total_energy = 0.0;
        for osc in &mut self.oscillators {
            total_energy += osc.step(dt, wind_velocity, crown_pad);
        }
        total_energy
    }
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::free_climb_ik::{ClimbState, FreeClimbConfig, FreeClimbController, FreeClimbInput};
    use foreplay_core::pcg_botanical_tree::{BotanicalTreeConfig, BotanicalTreeGenerator};

    fn test_oak_skeleton() -> BranchSkeleton {
        let cfg = BotanicalTreeConfig::default();
        BotanicalTreeGenerator::generate(&cfg, 42).skeleton
    }

    #[test]
    fn bark_capsule_climb_surface_detects_bough_forks_and_modulates_wetness_moss() {
        let skel = test_oak_skeleton();
        let dry_surface = ArborClimbSurface::from_skeleton(&skel, Vec3::ZERO, 0.04, 0.0, 0.0);
        assert!(!dry_surface.capsules.is_empty());

        let trunk_cap = dry_surface
            .capsules
            .iter()
            .find(|c| c.order == BranchOrder::Trunk)
            .expect("trunk capsule");
        let mid = 0.5 * (trunk_cap.a + trunk_cap.b);
        let probe = mid + Vec3::new(trunk_cap.radius_a + 0.1, 0.0, 0.0);

        let dry_sample = dry_surface.query_hold(probe.to_array(), [-1.0, 0.0, 0.0]);
        assert!(dry_sample.valid);

        let mut wet_surface = dry_surface.clone();
        wet_surface.set_environment_moisture(0.9, 0.8);
        let wet_sample = wet_surface.query_hold(probe.to_array(), [-1.0, 0.0, 0.0]);
        assert!(wet_sample.valid);
        assert!(
            wet_sample.grip_quality < dry_sample.grip_quality * 0.6,
            "wet+mossy bark must sharply reduce grip_quality: dry={}, wet={}",
            dry_sample.grip_quality,
            wet_sample.grip_quality
        );

        // Verify FreeClimbController attaches cleanly to the bark capsule surface.
        let mut climber = FreeClimbController::new(
            [trunk_cap.radius_a + 0.4, mid.y, 0.0],
            FreeClimbConfig::default(),
        );
        assert!(climber.try_attach(&dry_surface, [-1.0, 0.0, 0.0]));
        assert_eq!(climber.state, ClimbState::WallAttached);
        let out = climber.step_120hz(
            &dry_surface,
            FreeClimbInput {
                move_input: [0.0, 1.0],
                ..FreeClimbInput::default()
            },
        );
        assert!(out.state == ClimbState::WallAttached || out.state == ClimbState::Reaching);
        assert!(!out.pelvis_pos[0].is_nan());

        // Verify bough fork crest detection.
        let fork_cap = dry_surface
            .capsules
            .iter()
            .find(|c| c.is_bough_fork)
            .expect("at least one bough fork");
        let fork_probe = fork_cap.b + Vec3::new(0.0, fork_cap.radius_b + 0.05, 0.0);
        let fork_sample = dry_surface.query_hold(fork_probe.to_array(), [0.0, -1.0, 0.0]);
        assert!(fork_sample.valid);
        assert!(fork_sample.is_ledge_crest);
    }

    #[test]
    fn arbor_fracture_axe_hinge_eloy_r3_and_wood_thermal_updrafts() {
        let skel = test_oak_skeleton();
        let mut rig =
            ArborFractureRig::from_skeleton(&skel, Vec3::ZERO, DEFAULT_WOOD_DENSITY_KG_M3);
        assert!(!rig.branch_meta.is_empty());

        // Verify Eloy r^3 yield scaling: doubling radius multiplies yield by 8x.
        let m1 = eloy_wood_yield_moment(0.10, ELOY_WOOD_MODULUS_PA);
        let m2 = eloy_wood_yield_moment(0.20, ELOY_WOOD_MODULUS_PA);
        assert!((m2 / m1 - 8.0).abs() < 1e-4);

        // Sync wood cells to ChemistryGrid and ignite a fire thermal updraft.
        let mut grid = ChemistryGrid::new(1.0);
        let wood_cells = rig.sync_to_chemistry_grid(&mut grid);
        assert!(!wood_cells.is_empty());
        let solver = ElementalInteractionSolver::default();
        let trunk_pt = rig.branch_meta[0].root_pos + Vec3::Y * 0.5;
        let updrafts = rig.ignite_and_step_updrafts(&mut grid, &solver, trunk_pt, 0.2, 6);
        assert!(
            !updrafts.is_empty(),
            "burning wood trunk must spawn ThermalUpdraft"
        );
        assert!(updrafts[0].lift_velocity.y > 1.0);

        // Repeated axe chops at trunk base activate felling hinge and emit chips.
        let mut felled = false;
        let mut total_chips = 0usize;
        for _ in 0..10 {
            let rec = rig.apply_axe_chop(trunk_pt, Vec3::X, 6500.0, 4);
            total_chips += rec.debris.len();
            if rec.felled_started {
                felled = true;
                break;
            }
        }
        assert!(
            felled,
            "axe chops exceeding Eloy r^3 reserve must start felling hinge"
        );
        assert!(total_chips > 0);

        let mat_t0 = rig.step_felling_hinge(0.2).expect("hinge matrix");
        let mat_t1 = rig.step_felling_hinge(0.4).expect("hinge matrix");
        assert_ne!(mat_t0, mat_t1);
    }

    #[test]
    fn felled_log_buoyancy_and_river_damming_raises_upstream_stage_and_spillway_overflow() {
        let mut river =
            RiverDammingKernel::new_reach(16, 2, 1.5, [0.0, -1.5], 0.0, 0.9, [3.2, 0.0]);
        let mut log = FelledLogBuoyancyBody::new(
            Vec3::new(12.0, 0.85, 0.0),
            std::f32::consts::FRAC_PI_2, // perpendicular across river channel
            4.5,
            0.42,
            DEFAULT_WOOD_DENSITY_KG_M3,
        );

        // Step log buoyancy in river flow, then solve river damming.
        for _ in 0..30 {
            let _ = log.step(1.0 / 60.0, |x, z| river.sample_water(x, z));
        }
        assert!(log.rigid.last_outcome.submerged_fraction > 0.1);
        assert!(log.rigid.state.position.y.is_finite());

        // Pin a heavy log across the reach to test stage rise, velocity drop, and spillway overflow.
        let dam_log = FelledLogBuoyancyBody::new(
            Vec3::new(12.75, 0.50, 0.0),
            std::f32::consts::FRAC_PI_2,
            3.5,
            0.44,
            DEFAULT_WOOD_DENSITY_KG_M3,
        );
        river.update_obstructions(&[dam_log]);

        let upstream_cell = river.cells[3]; // ix = 3 (upstream of x=12.75)
        let dam_cell = river.cells[8]; // ix = 8 (at x=12.75)
        let downstream_cell = river.cells[10]; // ix = 10 (downstream)

        assert!(
            dam_cell.blockage_ratio > 0.5,
            "perpendicular log must block river cross-section: {}",
            dam_cell.blockage_ratio
        );
        assert!(
            upstream_cell.stage_y > river.cells[8].bed_y + river.cells[8].base_depth_m,
            "upstream stage must rise due to backwater damming: {}",
            upstream_cell.stage_y
        );
        assert!(
            downstream_cell.effective_velocity[0] < downstream_cell.base_velocity[0],
            "downstream velocity must decrease in dam wake"
        );
        assert!(
            dam_cell.spillway_overflow_m3_s > 0.0,
            "overtopped log crest must produce positive spillway overflow"
        );
    }

    #[test]
    fn river_damming_ignores_non_finite_oob_and_invalid_cell_size() {
        let make_reach =
            || RiverDammingKernel::new_reach(16, 2, 1.5, [0.0, -1.5], 0.0, 0.9, [3.2, 0.0]);
        let assert_undisturbed = |river: &RiverDammingKernel, label: &str| {
            for (idx, cell) in river.cells.iter().enumerate() {
                assert_eq!(
                    cell.blockage_ratio, 0.0,
                    "{label}: cell {idx} blockage corrupted: {}",
                    cell.blockage_ratio
                );
                assert_eq!(
                    cell.spillway_overflow_m3_s, 0.0,
                    "{label}: cell {idx} spillway corrupted: {}",
                    cell.spillway_overflow_m3_s
                );
                assert!(
                    (cell.stage_y - 0.9).abs() < 1e-6,
                    "{label}: cell {idx} stage corrupted: {}",
                    cell.stage_y
                );
                assert_eq!(
                    cell.effective_velocity, [3.2, 0.0],
                    "{label}: cell {idx} velocity corrupted: {:?}",
                    cell.effective_velocity
                );
            }
        };

        let make_log = |pos: Vec3| {
            FelledLogBuoyancyBody::new(
                pos,
                std::f32::consts::FRAC_PI_2,
                3.5,
                0.44,
                DEFAULT_WOOD_DENSITY_KG_M3,
            )
        };

        // 1. Non-finite x/z (NaN, +inf, -inf) must never pass bounds check or corrupt cell (0, 0).
        let mut river = make_reach();
        let bad_coords = [
            Vec3::new(f32::NAN, 0.5, 0.0),
            Vec3::new(0.0, 0.5, f32::NAN),
            Vec3::new(f32::NAN, 0.5, f32::NAN),
            Vec3::new(f32::INFINITY, 0.5, 0.0),
            Vec3::new(f32::NEG_INFINITY, 0.5, 0.0),
            Vec3::new(0.0, 0.5, f32::INFINITY),
            Vec3::new(0.0, 0.5, f32::NEG_INFINITY),
            // Out-of-bounds finite coordinates.
            Vec3::new(-10.0, 0.5, 0.0),
            Vec3::new(100.0, 0.5, 0.0),
            Vec3::new(12.0, 0.5, -10.0),
            Vec3::new(12.0, 0.5, 10.0),
            // Valid x/z with non-finite y.
            Vec3::new(12.75, f32::NAN, 0.0),
        ];
        for pos in bad_coords {
            river.update_obstructions(&[make_log(pos)]);
            assert_undisturbed(&river, &format!("log at {pos:?}"));
        }

        // 2. Invalid cell_size_m (0, negative, NaN, inf) must not corrupt cells or sample_water.
        let valid_log = make_log(Vec3::new(12.75, 0.50, 0.0));
        for bad_cs in [0.0, -1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_river = make_reach();
            bad_river.cell_size_m = bad_cs;
            bad_river.update_obstructions(std::slice::from_ref(&valid_log));
            assert_undisturbed(&bad_river, &format!("cell_size_m={bad_cs}"));
            assert_eq!(
                bad_river.sample_water(12.75, 0.0),
                (0.0, [0.0, 0.0]),
                "sample_water must return zero for cell_size_m={bad_cs}"
            );
        }

        // 3. sample_water rejects non-finite coords instead of aliasing to cell (0, 0).
        for (x, z) in [
            (f32::NAN, 0.0),
            (0.0, f32::NAN),
            (f32::INFINITY, 0.0),
            (f32::NEG_INFINITY, 0.0),
            (0.0, f32::INFINITY),
            (0.0, f32::NEG_INFINITY),
        ] {
            assert_eq!(
                river.sample_water(x, z),
                (0.0, [0.0, 0.0]),
                "sample_water({x}, {z}) must not alias to cell (0, 0)"
            );
        }

        // 4. Finite out-of-bounds sample_water clamps to edge cells; valid interior log blocks cell.
        river.update_obstructions(&[valid_log]);
        assert!(
            river.cells[8].blockage_ratio > 0.5,
            "valid interior log must still block dam cell"
        );
        assert_eq!(
            river.sample_water(-10.0, -10.0),
            (river.cells[0].stage_y, river.cells[0].effective_velocity)
        );
        let last = river.cells[river.cells.len() - 1];
        assert_eq!(
            river.sample_water(100.0, 100.0),
            (last.stage_y, last.effective_velocity)
        );
        let dam = river.cells[8];
        assert_eq!(
            river.sample_water(12.75, -0.75),
            (dam.stage_y, dam.effective_velocity)
        );
    }

    #[test]
    fn river_damming_skips_non_positive_radius_and_guards_mismatched_grid_dims() {
        let make_reach =
            || RiverDammingKernel::new_reach(16, 2, 1.5, [0.0, -1.5], 0.0, 0.9, [3.2, 0.0]);
        let make_log = |radius_m: f32| {
            let mut log = FelledLogBuoyancyBody::new(
                Vec3::new(12.75, 0.50, 0.0),
                std::f32::consts::FRAC_PI_2,
                3.5,
                0.44,
                DEFAULT_WOOD_DENSITY_KG_M3,
            );
            log.radius_m = radius_m;
            log
        };

        // Non-positive radius must be skipped cleanly without clamp panic.
        let mut river = make_reach();
        for bad_r in [0.0, -0.01, -0.44] {
            river.update_obstructions(&[make_log(bad_r)]);
            for (idx, cell) in river.cells.iter().enumerate() {
                assert_eq!(
                    cell.blockage_ratio, 0.0,
                    "radius_m={bad_r}: cell {idx} blockage should remain 0"
                );
                assert!(
                    (cell.stage_y - 0.9).abs() < 1e-6,
                    "radius_m={bad_r}: cell {idx} stage should remain undisturbed"
                );
            }
        }

        // Mismatched pub nx/nz/cells dimensions must not overflow or panic.
        let valid_log = make_log(0.44);
        let mut trunc_river = make_reach();
        trunc_river.cells.truncate(4);
        trunc_river.update_obstructions(std::slice::from_ref(&valid_log));
        assert!(trunc_river.cells.iter().all(|c| c.blockage_ratio == 0.0));

        let mut wide_river = make_reach();
        wide_river.nx = 999;
        wide_river.update_obstructions(std::slice::from_ref(&valid_log));
        assert!(wide_river.cells.iter().all(|c| c.blockage_ratio == 0.0));

        let mut overflow_river = make_reach();
        overflow_river.nx = usize::MAX;
        overflow_river.nz = 2;
        overflow_river.update_obstructions(std::slice::from_ref(&valid_log));
        assert!(overflow_river.cells.iter().all(|c| c.blockage_ratio == 0.0));
    }

    #[test]
    fn bough_modal_oscillator_scales_with_r_over_l2_and_responds_to_lbm_pad_drag() {
        let thick_short = BoughModalOscillator::new(1, 0.16, 2.0, 1.8, 0.1);
        let thin_long = BoughModalOscillator::new(2, 0.08, 4.0, 1.8, 0.1);
        // (0.16 / 4) / (0.08 / 16) = 0.04 / 0.005 = 8.0x natural frequency ratio!
        let ratio = thick_short.omega_n / thin_long.omega_n;
        assert!(
            (ratio - 8.0).abs() < 1e-3,
            "omega_n must scale strictly as r / L^2 (expected 8x, got {ratio})"
        );

        let mut osc = thin_long;
        let wind = Vec3::new(14.0, 0.0, 3.0);
        let mut peak_energy = 0.0_f32;
        for _ in 0..60 {
            let e = osc.step(1.0 / 60.0, wind, 2.2);
            peak_energy = peak_energy.max(e);
        }
        assert!(
            osc.displacement_m.x > 0.01,
            "wind PAD drag must deflect bough downwind"
        );
        assert!(
            peak_energy > 0.1,
            "modal oscillator must accumulate elastic strain energy"
        );
    }
}
