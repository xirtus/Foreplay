//! `VeloCluster` — Foreplay's Leaner, Faster, Live-Mutable Nanite Alternative.
//!
//! Licensed under `MPL-2.0` (runtime crate `foreplay-render`).
//!
//! Built directly atop Foreplay's 12-byte quantized meshlets ([`QuantizedMeshletVertex`],
//! [`QUANTIZED_VERTEX_BYTES`]) and GPU-driven indirect culling ([`GpuDrawIndexedIndirect`]),
//! `VeloCluster` avoids the two primary bottlenecks of UE5 Nanite:
//!
//! 1. **Zero 1-pixel micro-triangle waste at distance**: Far instances collapse into a single
//!    [`VeloLodRepresentation::OctahedralImpostorQuad`] (2 triangles) batched into 1 instanced
//!    indirect draw, while mid-range instances drop to 4× sparser
//!    [`VeloLodRepresentation::CoarseMeshletMathMat`] clusters shaded with 0-texture analytic
//!    ALU math materials.
//! 2. **Live-mutable destructible worlds**: Incrementally tracks per-instance
//!    `live_mutable_generation` deltas for destructible assets so runtime fractures and edits
//!    rebuild only dirty clusters with zero steady-state heap allocations.

use std::collections::HashMap;
use std::time::Instant;

use bevy_math::Vec3;

use crate::meshlet::{GpuDrawIndexedIndirect, MAX_MESHLET_VERTICES};
use crate::pipeline::Frustum;
use crate::vram_lean::{
    bandwidth_savings_vs_standard_48b, QuantizedMeshletVertex, QUANTIZED_VERTEX_BYTES,
    STANDARD_VERTEX_BYTES,
};

/// Exact quantized vertex stride in bytes used by `VeloCluster` meshlets (`12` bytes).
pub const VELOCLUSTER_VERTEX_BYTES: usize = QUANTIZED_VERTEX_BYTES;

/// Triangle reduction divisor applied to mid-range [`VeloLodRepresentation::CoarseMeshletMathMat`].
pub const VELOCLUSTER_COARSE_TRIANGLE_DIVISOR: u32 = 4;

/// Triangle count of a single [`VeloLodRepresentation::OctahedralImpostorQuad`] (1 quad = 2 tris).
pub const VELOCLUSTER_IMPOSTOR_TRIANGLES: u32 = 2;

/// Index count of a single impostor quad (`2` triangles × `3` indices).
pub const VELOCLUSTER_IMPOSTOR_INDICES: u32 = VELOCLUSTER_IMPOSTOR_TRIANGLES * 3;

/// Maximum indirect draw calls emitted per frame by [`VeloClusterEngine`]
/// (1 compacted meshlet indirect draw + 1 instanced octahedral impostor quad draw).
pub const VELOCLUSTER_MAX_INDIRECT_DRAWS: usize = 2;

const _: () = assert!(VELOCLUSTER_VERTEX_BYTES == 12);
const _: () = assert!(std::mem::size_of::<QuantizedMeshletVertex>() == VELOCLUSTER_VERTEX_BYTES);
const _: () = assert!(STANDARD_VERTEX_BYTES == 48);

/// Screen-space LOD representation chosen per instance by [`VeloClusterEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VeloLodRepresentation {
    /// Close-up: 12-byte quantized meshlet vertices + full `.fntc` neural material.
    FullMeshlet12B,
    /// Mid-range: 12-byte quantized meshlet vertices + 0-texture analytic ALU math material
    /// (4× fewer triangles than [`Self::FullMeshlet12B`]).
    CoarseMeshletMathMat,
    /// Far-range: collapsed to 1 octahedral impostor quad (2 triangles), eliminating
    /// 1-pixel micro-triangle rasterization waste at long distances.
    OctahedralImpostorQuad,
    /// Rejected by frustum culling or sub-pixel screen-space threshold.
    Culled,
}

/// Configurable screen-space pixel diameter thresholds for [`VeloClusterEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VeloClusterConfig {
    /// Minimum projected bounding-sphere diameter in pixels for [`VeloLodRepresentation::FullMeshlet12B`].
    pub full_meshlet_min_px: f32,
    /// Minimum projected bounding-sphere diameter in pixels for [`VeloLodRepresentation::CoarseMeshletMathMat`].
    pub coarse_meshlet_min_px: f32,
    /// Minimum projected bounding-sphere diameter in pixels for [`VeloLodRepresentation::OctahedralImpostorQuad`].
    /// Instances smaller than this threshold are culled.
    pub impostor_min_px: f32,
}

impl Default for VeloClusterConfig {
    fn default() -> Self {
        Self {
            full_meshlet_min_px: 128.0,
            coarse_meshlet_min_px: 36.0,
            impostor_min_px: 1.0,
        }
    }
}

/// Per-instance spatial, geometry, and live-mutability descriptor evaluated by [`VeloClusterEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VeloClusterInstance {
    /// Stable caller-assigned instance identifier.
    pub id: u32,
    /// World-space bounding sphere center.
    pub bounds_center: Vec3,
    /// World-space bounding sphere radius.
    pub bounds_radius: f32,
    /// Full LOD0 triangle count.
    pub full_triangle_count: u32,
    /// Full LOD0 meshlet cluster count (each cluster up to 64 12-byte quantized vertices).
    pub full_meshlet_count: u16,
    /// Monotonically incremented generation counter for live-mutable / destructible geometry.
    pub live_mutable_generation: u32,
    /// Whether this instance supports live runtime meshlet mutation/destruction.
    pub is_destructible: bool,
}

/// Per-frame telemetry and reduction summary returned by [`VeloClusterEngine::select_lods`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VeloClusterFramePlan {
    /// Total number of input instances evaluated.
    pub instances_evaluated: usize,
    /// Instances assigned to [`VeloLodRepresentation::FullMeshlet12B`].
    pub full_meshlet_instances: usize,
    /// Instances assigned to [`VeloLodRepresentation::CoarseMeshletMathMat`].
    pub coarse_math_mat_instances: usize,
    /// Instances assigned to [`VeloLodRepresentation::OctahedralImpostorQuad`].
    pub impostor_quad_instances: usize,
    /// Instances rejected by frustum or sub-pixel culling.
    pub culled_instances: usize,
    /// Total triangles that would be submitted without `VeloCluster` LOD selection.
    pub naive_triangles: u64,
    /// Effective triangles submitted after frustum culling, 4× coarse reduction, and impostor collapse.
    pub effective_triangles: u64,
    /// Ratio of `naive_triangles / effective_triangles` (`>= 1.0` when geometry is present).
    pub triangle_reduction_ratio: f32,
    /// Vertex memory savings factor from 12-byte [`QuantizedMeshletVertex`] vs. 48-byte standard vertices (`4.0`).
    pub vertex_memory_savings_ratio: f32,
    /// Indirect draw calls emitted for this frame (always `<= 2`).
    pub draw_calls_issued: u32,
    /// Number of destructible instances whose `live_mutable_generation` changed since the prior frame.
    pub dirty_mutable_rebuilds: usize,
    /// CPU evaluation time in microseconds.
    pub elapsed_us: u64,
}

/// Snapshot of pre-allocated internal bucket capacities for zero-allocation steady-state verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VeloClusterBucketCapacities {
    /// Capacity of the full-meshlet instance ID bucket.
    pub full_meshlet_ids: usize,
    /// Capacity of the coarse math-material instance ID bucket.
    pub coarse_math_mat_ids: usize,
    /// Capacity of the octahedral impostor quad instance ID bucket.
    pub impostor_quad_ids: usize,
    /// Capacity of the incremental dirty-rebuild instance ID bucket.
    pub dirty_rebuild_ids: usize,
    /// Capacity of the per-instance LOD assignment vector.
    pub lod_assignments: usize,
    /// Capacity of the emitted indirect draw buffer (at most 2 draws).
    pub indirect_draws: usize,
    /// Capacity of the live-mutable generation tracking table.
    pub tracked_generations: usize,
}

/// Zero-allocation steady-state LOD selector, live-mutation tracker, and 2-draw indirect planner.
#[derive(Clone, Debug)]
pub struct VeloClusterEngine {
    config: VeloClusterConfig,
    full_meshlet_ids: Vec<u32>,
    coarse_math_mat_ids: Vec<u32>,
    impostor_quad_ids: Vec<u32>,
    dirty_rebuild_ids: Vec<u32>,
    lod_assignments: Vec<VeloLodRepresentation>,
    indirect_draws: Vec<GpuDrawIndexedIndirect>,
    tracked_generations: HashMap<u32, u32>,
}

impl Default for VeloClusterEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl VeloClusterEngine {
    /// Creates a new [`VeloClusterEngine`] with default LOD thresholds.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(VeloClusterConfig::default(), 0)
    }

    /// Creates a new [`VeloClusterEngine`] with pre-allocated reusable buckets sized for
    /// `expected_instances` so steady-state frames perform zero heap allocations.
    #[must_use]
    pub fn with_capacity(expected_instances: usize) -> Self {
        Self::with_config(VeloClusterConfig::default(), expected_instances)
    }

    /// Creates a new [`VeloClusterEngine`] with explicit thresholds and pre-allocated capacity.
    #[must_use]
    pub fn with_config(config: VeloClusterConfig, expected_instances: usize) -> Self {
        Self {
            config,
            full_meshlet_ids: Vec::with_capacity(expected_instances),
            coarse_math_mat_ids: Vec::with_capacity(expected_instances),
            impostor_quad_ids: Vec::with_capacity(expected_instances),
            dirty_rebuild_ids: Vec::with_capacity(expected_instances),
            lod_assignments: Vec::with_capacity(expected_instances),
            indirect_draws: Vec::with_capacity(VELOCLUSTER_MAX_INDIRECT_DRAWS),
            tracked_generations: HashMap::with_capacity(expected_instances),
        }
    }

    /// Returns the active [`VeloClusterConfig`] thresholds.
    #[must_use]
    pub const fn config(&self) -> VeloClusterConfig {
        self.config
    }

    /// Projects a world-space bounding sphere onto screen-space pixel diameter for a
    /// perspective camera with vertical FOV `fov_y_radians` and `viewport_height_px`.
    #[inline]
    #[must_use]
    pub fn projected_diameter_px(
        bounds_center: Vec3,
        bounds_radius: f32,
        camera_pos: Vec3,
        fov_y_radians: f32,
        viewport_height_px: f32,
    ) -> f32 {
        let radius = bounds_radius.max(0.0);
        if radius <= 0.0 {
            return 0.0;
        }
        let dist = camera_pos.distance(bounds_center);
        if dist <= radius {
            return f32::INFINITY;
        }
        let half_fov = (fov_y_radians * 0.5).clamp(1e-3, std::f32::consts::FRAC_PI_2 - 1e-3);
        let proj_scale = viewport_height_px.max(1.0) / (2.0 * half_fov.tan());
        ((2.0 * radius) / dist) * proj_scale
    }

    /// Estimates the quantized vertex buffer footprint in bytes for `meshlet_count` clusters
    /// packed with 12-byte [`QuantizedMeshletVertex`] records.
    #[inline]
    #[must_use]
    pub const fn estimate_quantized_vertex_bytes(meshlet_count: u32) -> u64 {
        (meshlet_count as u64)
            * (MAX_MESHLET_VERTICES as u64)
            * (VELOCLUSTER_VERTEX_BYTES as u64)
    }

    /// Evaluates frustum culling, screen-space LOD selection, incremental live-mutable
    /// generation tracking, and 2-draw indirect batch planning into pre-allocated buckets.
    ///
    /// Steady-state calls (once bucket capacities cover `instances.len()` and destructible IDs
    /// are registered) execute with zero heap allocations.
    pub fn select_lods(
        &mut self,
        instances: &[VeloClusterInstance],
        frustum: &Frustum,
        camera_pos: Vec3,
        fov_y_radians: f32,
        viewport_height_px: f32,
    ) -> VeloClusterFramePlan {
        let start = Instant::now();

        self.full_meshlet_ids.clear();
        self.coarse_math_mat_ids.clear();
        self.impostor_quad_ids.clear();
        self.dirty_rebuild_ids.clear();
        self.lod_assignments.clear();
        self.indirect_draws.clear();

        let half_fov = (fov_y_radians * 0.5).clamp(1e-3, std::f32::consts::FRAC_PI_2 - 1e-3);
        let proj_scale = viewport_height_px.max(1.0) / (2.0 * half_fov.tan());

        let mut culled_instances = 0usize;
        let mut naive_triangles = 0u64;
        let mut effective_triangles = 0u64;
        let mut meshlet_triangles = 0u64;
        let mut active_meshlet_clusters = 0usize;

        for inst in instances {
            naive_triangles = naive_triangles.saturating_add(u64::from(inst.full_triangle_count));

            // 1. Live-mutable generation delta tracking (only for destructible instances).
            if inst.is_destructible {
                match self.tracked_generations.get_mut(&inst.id) {
                    Some(prev_gen) => {
                        if *prev_gen != inst.live_mutable_generation {
                            *prev_gen = inst.live_mutable_generation;
                            self.dirty_rebuild_ids.push(inst.id);
                        }
                    }
                    None => {
                        self.tracked_generations
                            .insert(inst.id, inst.live_mutable_generation);
                        if inst.live_mutable_generation > 0 {
                            self.dirty_rebuild_ids.push(inst.id);
                        }
                    }
                }
            }

            // 2. Frustum sphere culling against all 6 view planes.
            let radius = inst.bounds_radius.max(0.0);
            let mut inside_frustum = true;
            for plane in &frustum.planes {
                if plane.distance_to(inst.bounds_center) < -radius {
                    inside_frustum = false;
                    break;
                }
            }
            if !inside_frustum {
                culled_instances += 1;
                self.lod_assignments.push(VeloLodRepresentation::Culled);
                continue;
            }

            // 3. Screen-space bounding-sphere pixel diameter projection.
            let diameter_px = if radius <= 0.0 {
                0.0
            } else {
                let dist = camera_pos.distance(inst.bounds_center);
                if dist <= radius {
                    f32::INFINITY
                } else {
                    ((2.0 * radius) / dist) * proj_scale
                }
            };

            // 4. Assign representation & accumulate effective triangle counts.
            if diameter_px >= self.config.full_meshlet_min_px {
                self.full_meshlet_ids.push(inst.id);
                self.lod_assignments
                    .push(VeloLodRepresentation::FullMeshlet12B);
                let tris = u64::from(inst.full_triangle_count);
                effective_triangles = effective_triangles.saturating_add(tris);
                meshlet_triangles = meshlet_triangles.saturating_add(tris);
                active_meshlet_clusters =
                    active_meshlet_clusters.saturating_add(usize::from(inst.full_meshlet_count));
            } else if diameter_px >= self.config.coarse_meshlet_min_px {
                self.coarse_math_mat_ids.push(inst.id);
                self.lod_assignments
                    .push(VeloLodRepresentation::CoarseMeshletMathMat);
                let coarse_tris = if inst.full_triangle_count == 0 {
                    0
                } else {
                    inst.full_triangle_count
                        .div_ceil(VELOCLUSTER_COARSE_TRIANGLE_DIVISOR)
                        .max(1)
                };
                let tris = u64::from(coarse_tris);
                effective_triangles = effective_triangles.saturating_add(tris);
                meshlet_triangles = meshlet_triangles.saturating_add(tris);
                let coarse_meshlets =
                    usize::from(inst.full_meshlet_count).div_ceil(VELOCLUSTER_COARSE_TRIANGLE_DIVISOR as usize);
                active_meshlet_clusters = active_meshlet_clusters.saturating_add(coarse_meshlets);
            } else if diameter_px >= self.config.impostor_min_px {
                self.impostor_quad_ids.push(inst.id);
                self.lod_assignments
                    .push(VeloLodRepresentation::OctahedralImpostorQuad);
                effective_triangles =
                    effective_triangles.saturating_add(u64::from(VELOCLUSTER_IMPOSTOR_TRIANGLES));
            } else {
                culled_instances += 1;
                self.lod_assignments.push(VeloLodRepresentation::Culled);
            }
        }

        // 5. Emit at most 2 indirect draws:
        //    - Draw 0: Compacted 12-byte meshlet indirect draw (Full + Coarse math-material).
        //    - Draw 1: Instanced octahedral impostor quad draw (2 triangles per instance).
        let meshlet_instance_count = self.full_meshlet_ids.len() + self.coarse_math_mat_ids.len();
        if meshlet_instance_count > 0 {
            let meshlet_indices = meshlet_triangles
                .saturating_mul(3)
                .min(u64::from(u32::MAX)) as u32;
            self.indirect_draws.push(GpuDrawIndexedIndirect {
                index_count: meshlet_indices,
                instance_count: meshlet_instance_count.min(u32::MAX as usize) as u32,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            });
        }

        if !self.impostor_quad_ids.is_empty() {
            self.indirect_draws.push(GpuDrawIndexedIndirect {
                index_count: VELOCLUSTER_IMPOSTOR_INDICES,
                instance_count: self.impostor_quad_ids.len().min(u32::MAX as usize) as u32,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            });
        }

        let triangle_reduction_ratio = if effective_triangles == 0 {
            if naive_triangles == 0 {
                1.0
            } else {
                naive_triangles as f32
            }
        } else {
            (naive_triangles as f64 / effective_triangles as f64) as f32
        };

        let estimated_vertices = active_meshlet_clusters.saturating_mul(MAX_MESHLET_VERTICES);
        let vertex_memory_savings_ratio = bandwidth_savings_vs_standard_48b(estimated_vertices);
        let elapsed_us = start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;

        VeloClusterFramePlan {
            instances_evaluated: instances.len(),
            full_meshlet_instances: self.full_meshlet_ids.len(),
            coarse_math_mat_instances: self.coarse_math_mat_ids.len(),
            impostor_quad_instances: self.impostor_quad_ids.len(),
            culled_instances,
            naive_triangles,
            effective_triangles,
            triangle_reduction_ratio,
            vertex_memory_savings_ratio,
            draw_calls_issued: self.indirect_draws.len() as u32,
            dirty_mutable_rebuilds: self.dirty_rebuild_ids.len(),
            elapsed_us,
        }
    }

    /// Instance IDs assigned to [`VeloLodRepresentation::FullMeshlet12B`] in the last frame.
    #[must_use]
    pub fn full_meshlet_ids(&self) -> &[u32] {
        &self.full_meshlet_ids
    }

    /// Instance IDs assigned to [`VeloLodRepresentation::CoarseMeshletMathMat`] in the last frame.
    #[must_use]
    pub fn coarse_math_mat_ids(&self) -> &[u32] {
        &self.coarse_math_mat_ids
    }

    /// Instance IDs assigned to [`VeloLodRepresentation::OctahedralImpostorQuad`] in the last frame.
    #[must_use]
    pub fn impostor_quad_ids(&self) -> &[u32] {
        &self.impostor_quad_ids
    }

    /// Destructible instance IDs whose `live_mutable_generation` changed in the last frame.
    #[must_use]
    pub fn dirty_rebuild_ids(&self) -> &[u32] {
        &self.dirty_rebuild_ids
    }

    /// Per-instance LOD assignments in input order from the last frame.
    #[must_use]
    pub fn lod_assignments(&self) -> &[VeloLodRepresentation] {
        &self.lod_assignments
    }

    /// Compacted indirect draw arguments emitted in the last frame (at most 2 draws).
    #[must_use]
    pub fn indirect_draws(&self) -> &[GpuDrawIndexedIndirect] {
        &self.indirect_draws
    }

    /// Current capacities of all internal reusable buckets.
    #[must_use]
    pub fn bucket_capacities(&self) -> VeloClusterBucketCapacities {
        VeloClusterBucketCapacities {
            full_meshlet_ids: self.full_meshlet_ids.capacity(),
            coarse_math_mat_ids: self.coarse_math_mat_ids.capacity(),
            impostor_quad_ids: self.impostor_quad_ids.capacity(),
            dirty_rebuild_ids: self.dirty_rebuild_ids.capacity(),
            lod_assignments: self.lod_assignments.capacity(),
            indirect_draws: self.indirect_draws.capacity(),
            tracked_generations: self.tracked_generations.capacity(),
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PerspectiveCamera3D;

    fn make_test_camera_and_frustum() -> (PerspectiveCamera3D, Frustum) {
        let mut cam = PerspectiveCamera3D::new(Vec3::ZERO, 60.0, 16.0 / 9.0);
        cam.near = 0.5;
        cam.far = 1000.0;
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());
        (cam, frustum)
    }

    #[test]
    fn velocluster_achieves_over_10x_triangle_reduction_and_4x_vertex_savings() {
        let (cam, frustum) = make_test_camera_and_frustum();
        let viewport_height_px = 1080.0_f32;

        // Distribute 500 instances from 5 m to 600 m along the camera's forward (-Z) view ray.
        let count = 500usize;
        let mut instances = Vec::with_capacity(count);
        for i in 0..count {
            let t = (i as f32) / ((count - 1) as f32);
            let dist_m = 5.0 + t * (600.0 - 5.0);
            instances.push(VeloClusterInstance {
                id: i as u32,
                bounds_center: Vec3::new(0.0, 0.0, -dist_m),
                bounds_radius: 1.5,
                full_triangle_count: 4_000,
                full_meshlet_count: 36,
                live_mutable_generation: 0,
                is_destructible: false,
            });
        }

        let mut engine = VeloClusterEngine::with_capacity(count);

        // Warmup frame populates buckets; capture capacities and backing buffer pointers.
        let plan_frame_1 = engine.select_lods(
            &instances,
            &frustum,
            cam.position,
            cam.fov_y_radians,
            viewport_height_px,
        );
        let caps_after_frame_1 = engine.bucket_capacities();
        let full_ptr = engine.full_meshlet_ids().as_ptr();
        let coarse_ptr = engine.coarse_math_mat_ids().as_ptr();
        let impostor_ptr = engine.impostor_quad_ids().as_ptr();
        let dirty_ptr = engine.dirty_rebuild_ids().as_ptr();
        let lod_ptr = engine.lod_assignments().as_ptr();
        let draws_ptr = engine.indirect_draws().as_ptr();

        // Steady-state frame must reuse all backing allocations without reallocating.
        let plan_frame_2 = engine.select_lods(
            &instances,
            &frustum,
            cam.position,
            cam.fov_y_radians,
            viewport_height_px,
        );
        let caps_after_frame_2 = engine.bucket_capacities();

        assert_eq!(plan_frame_1.instances_evaluated, count);
        assert_eq!(plan_frame_2.instances_evaluated, count);
        assert_eq!(
            plan_frame_2.full_meshlet_instances
                + plan_frame_2.coarse_math_mat_instances
                + plan_frame_2.impostor_quad_instances
                + plan_frame_2.culled_instances,
            count
        );
        assert!(
            plan_frame_2.full_meshlet_instances > 0,
            "expected close-up instances in FullMeshlet12B"
        );
        assert!(
            plan_frame_2.coarse_math_mat_instances > 0,
            "expected mid-range instances in CoarseMeshletMathMat"
        );
        assert!(
            plan_frame_2.impostor_quad_instances > 0,
            "expected far-range instances in OctahedralImpostorQuad"
        );
        assert!(
            plan_frame_2.triangle_reduction_ratio > 10.0,
            "expected > 10x triangle reduction, got {:.2}x (naive={}, effective={})",
            plan_frame_2.triangle_reduction_ratio,
            plan_frame_2.naive_triangles,
            plan_frame_2.effective_triangles
        );
        assert_eq!(plan_frame_2.vertex_memory_savings_ratio, 4.0);
        assert!(
            plan_frame_2.draw_calls_issued <= 2,
            "expected <= 2 indirect draws, got {}",
            plan_frame_2.draw_calls_issued
        );
        assert_eq!(plan_frame_2.draw_calls_issued, 2);
        assert_eq!(engine.indirect_draws().len(), 2);
        assert_eq!(
            engine.indirect_draws()[1].index_count,
            VELOCLUSTER_IMPOSTOR_INDICES
        );
        assert_eq!(
            engine.indirect_draws()[1].instance_count,
            plan_frame_2.impostor_quad_instances as u32
        );

        // Zero steady-state allocations: identical capacities and buffer base pointers.
        assert_eq!(caps_after_frame_1, caps_after_frame_2);
        assert_eq!(engine.full_meshlet_ids().as_ptr(), full_ptr);
        assert_eq!(engine.coarse_math_mat_ids().as_ptr(), coarse_ptr);
        assert_eq!(engine.impostor_quad_ids().as_ptr(), impostor_ptr);
        assert_eq!(engine.dirty_rebuild_ids().as_ptr(), dirty_ptr);
        assert_eq!(engine.lod_assignments().as_ptr(), lod_ptr);
        assert_eq!(engine.indirect_draws().as_ptr(), draws_ptr);
    }

    #[test]
    fn velocluster_tracks_live_mutable_destructible_generations_incrementally() {
        let (cam, frustum) = make_test_camera_and_frustum();
        let viewport_height_px = 1080.0_f32;

        let mut instances = vec![
            VeloClusterInstance {
                id: 10,
                bounds_center: Vec3::new(0.0, 0.0, -10.0),
                bounds_radius: 1.5,
                full_triangle_count: 2_000,
                full_meshlet_count: 20,
                live_mutable_generation: 0,
                is_destructible: true,
            },
            VeloClusterInstance {
                id: 20,
                bounds_center: Vec3::new(2.0, 0.0, -12.0),
                bounds_radius: 1.5,
                full_triangle_count: 2_000,
                full_meshlet_count: 20,
                live_mutable_generation: 0,
                is_destructible: true,
            },
            VeloClusterInstance {
                id: 30,
                bounds_center: Vec3::new(-2.0, 0.0, -14.0),
                bounds_radius: 1.5,
                full_triangle_count: 2_000,
                full_meshlet_count: 20,
                live_mutable_generation: 0,
                is_destructible: true,
            },
            VeloClusterInstance {
                id: 40,
                bounds_center: Vec3::new(0.0, 0.0, -20.0),
                bounds_radius: 1.5,
                full_triangle_count: 2_000,
                full_meshlet_count: 20,
                live_mutable_generation: 0,
                is_destructible: false,
            },
        ];

        let mut engine = VeloClusterEngine::with_capacity(instances.len());

        // Frame 1: initial registration at generation 0 produces 0 dirty rebuilds.
        let frame1 = engine.select_lods(
            &instances,
            &frustum,
            cam.position,
            cam.fov_y_radians,
            viewport_height_px,
        );
        assert_eq!(frame1.dirty_mutable_rebuilds, 0);
        assert!(engine.dirty_rebuild_ids().is_empty());

        let caps_steady = engine.bucket_capacities();

        // Frame 2: mutate two destructible instances (10, 30) and bump the static one (40).
        // Only the two destructible instances should be flagged for incremental rebuild.
        instances[0].live_mutable_generation = 1;
        instances[2].live_mutable_generation = 1;
        instances[3].live_mutable_generation = 5;

        let frame2 = engine.select_lods(
            &instances,
            &frustum,
            cam.position,
            cam.fov_y_radians,
            viewport_height_px,
        );
        assert_eq!(frame2.dirty_mutable_rebuilds, 2);
        assert_eq!(engine.dirty_rebuild_ids(), &[10, 30]);
        assert_eq!(engine.bucket_capacities(), caps_steady);

        // Frame 3: no generation changes -> 0 rebuilds.
        let frame3 = engine.select_lods(
            &instances,
            &frustum,
            cam.position,
            cam.fov_y_radians,
            viewport_height_px,
        );
        assert_eq!(frame3.dirty_mutable_rebuilds, 0);
        assert!(engine.dirty_rebuild_ids().is_empty());

        // Frame 4: mutate only instance 20 (0 -> 1) and instance 10 again (1 -> 2).
        instances[0].live_mutable_generation = 2;
        instances[1].live_mutable_generation = 1;

        let frame4 = engine.select_lods(
            &instances,
            &frustum,
            cam.position,
            cam.fov_y_radians,
            viewport_height_px,
        );
        assert_eq!(frame4.dirty_mutable_rebuilds, 2);
        assert_eq!(engine.dirty_rebuild_ids(), &[10, 20]);
        assert_eq!(engine.bucket_capacities(), caps_steady);
    }
}
