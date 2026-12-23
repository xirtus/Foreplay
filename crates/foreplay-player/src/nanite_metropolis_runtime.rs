// SPDX-License-Identifier: MPL-2.0
//! Playable Nanite Metropolis & Houdini Waterfront Fluid Runtime Bridge (`MPL-2.0`, zero `unsafe`).
//!
//! Wires together the Wave 1–2b procedural metropolis, photorealistic botanical trees,
//! zero-readback Nanite GPU compute frame graph, and Houdini dual-rest waterfront fluid
//! advection into one interactive, tickable runtime inside `foreplay-player`:
//! - [`foreplay_core::city_sample_benchmark`] (`MetropolisWorld`, 64-byte packed roots, road lanes)
//! - [`foreplay_core::pcg_botanical_tree`] (5 photorealistic botanical tree species prototypes)
//! - [`foreplay_render::nanite_frame_graph`] (`NaniteFrameOrchestrator`,
//!   `DirtyInstanceDeltaUploader`, `GpuPackedInstance`, CPU mirror fallback)
//! - [`foreplay_render::fluid_houdini_upgrade`] (`HoudiniFluidUpgradePipelines` / CPU fallback
//!   for live waterfront dual-rest advection with `weight_a + weight_b == 1.0`)

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_core::city_sample_benchmark::{
    INSTANCE_FLAG_VISIBLE, MetropolisConfig, MetropolisPackedInstance, MetropolisPrototype,
    MetropolisWorld, PROTO_TRAFFIC_LANE_ANCHOR, PROTO_TREE_LONDON_PLANE, PrototypeCategory,
};
use foreplay_core::pcg_botanical_tree::{
    BotanicalMeshSurface, BotanicalTreeGenerator, BotanicalTreeStats, TreeSpeciesPreset,
};
use foreplay_polyamour::qem_impostor_baker::{
    BotanicalSurfaceInput, QemIndexedMesh, QemSimplifierConfig,
};
use foreplay_render::fluid_houdini_upgrade::{
    DualRestAdvectConfig, GpuDualRestField, HoudiniFluidUpgradePipelines, cpu_dual_rest_advect,
    init_dual_rest_grid,
};
use foreplay_render::gpu_visbuf_3dgs_sr::GpuVisBufVertex;
use foreplay_render::nanite_dag_heuristics::{
    AdaptiveOcclusionConfig, AdaptiveOcclusionController, DagBuildStrategy,
};
use foreplay_render::nanite_frame_graph::{
    DirtyInstanceDeltaUploader, GpuPackedChildPart, GpuPackedInstance, GpuPackedPrototype,
    MATERIAL_OVERRIDE_NONE, NaniteFrameOrchestrator, NaniteFrameRequest, NaniteSceneGpuBuffers,
    PACKED_INSTANCE_FLAG_DISABLED, execute_nanite_frame_cpu,
};
use foreplay_render::nanite_sw_raster::{MAX_SAFE_SW_RASTER_EXTENT_PX, SwRasterConfig};
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};

/// Number of distinct material buckets classified by the 8×8 VisBuffer tile classifier.
const METROPOLIS_MATERIAL_COUNT: u32 = 10;

/// Maximum vertices per hardware-bounded botanical meshlet (`<= 64`).
const MAX_BOTANICAL_CLUSTER_VERTS: usize = 64;

/// Maximum triangles per hardware-bounded botanical meshlet (`<= 124 <= SW_RASTER_MAX_CLUSTER_TRIS`).
const MAX_BOTANICAL_CLUSTER_TRIS: usize = 124;

/// Maximum fraction of total packed instances allowed to be dynamic moving traffic vehicles,
/// ensuring static city geometry always dominates and delta upload bandwidth stays minimal.
const MAX_DYNAMIC_TRAFFIC_RATIO: f32 = 0.06;

/// Upper cap on active moving traffic vehicle instances for fast interactive ticking.
const MAX_DYNAMIC_TRAFFIC_VEHICLES: usize = 256;

// ============================================================================
// 1. Configuration & Telemetry Types
// ============================================================================

/// Configuration for booting a playable [`NaniteMetropolisRuntime`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetropolisRuntimeConfig {
    /// Square metropolis extent in meters (e.g. `1_000.0` for a 1 km² district, `4_000.0` for 16 km²).
    pub city_extent_m: f32,
    /// Deterministic world & botanical generation seed.
    pub seed: u64,
    /// VisBuffer viewport width in pixels.
    pub viewport_width: u32,
    /// VisBuffer viewport height in pixels.
    pub viewport_height: u32,
    /// Attempt to initialize the live `wgpu 30` Apple Metal / Vulkan GPU orchestrator and fluid
    /// compute pipelines; falls back cleanly to deterministic CPU execution when unavailable.
    pub enable_gpu_orchestrator: bool,
}

impl Default for MetropolisRuntimeConfig {
    fn default() -> Self {
        Self {
            city_extent_m: 1_000.0,
            seed: 0xC177_5A49_2026_0001,
            viewport_width: 320,
            viewport_height: 180,
            enable_gpu_orchestrator: true,
        }
    }
}

impl MetropolisRuntimeConfig {
    /// Compact playable 750 m × 750 m downtown district preset ideal for rapid iteration and tests.
    #[must_use]
    pub fn compact_playable(seed: u64) -> Self {
        Self {
            city_extent_m: 750.0,
            seed,
            viewport_width: 320,
            viewport_height: 180,
            enable_gpu_orchestrator: true,
        }
    }

    /// Convert runtime extent and seed into a [`MetropolisConfig`].
    #[must_use]
    pub fn to_metropolis_config(&self) -> MetropolisConfig {
        let extent = self.city_extent_m.clamp(250.0, 4_000.0);
        let blocks = ((extent / 125.0).round() as u32).clamp(4, 32);
        MetropolisConfig {
            span_x_m: extent,
            span_z_m: extent,
            blocks_x: blocks,
            blocks_z: blocks,
            arterial_stride: 4,
            seed: self.seed,
            include_freeway: true,
            include_alleys: true,
            tree_pit_spacing_m: 18.0,
        }
    }
}

/// Per-frame telemetry emitted by [`NaniteMetropolisRuntime::step_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetropolisRuntimeFrameStats {
    /// 1-based monotonic frame counter after stepping this frame.
    pub frame_index: u64,
    /// World-space camera eye position used for this frame.
    pub camera_pos: Vec3,
    /// Total procedural buildings compiled into the metropolis.
    pub total_buildings: usize,
    /// Total botanical street, median, and plaza trees populated in the metropolis.
    pub total_trees: u32,
    /// Total 64-byte packed assembly roots in the scene.
    pub packed_roots_total: usize,
    /// Number of dirty packed instances uploaded during Stage 0 delta flush.
    pub dirty_instances_uploaded: usize,
    /// Fraction of instance-buffer bandwidth saved by dirty-bit delta uploads (`0.0..=1.0`).
    pub delta_bandwidth_saved_ratio: f32,
    /// Number of packed assembly roots rejected by frustum culling on GPU/CPU.
    pub packed_roots_culled: u32,
    /// Number of VisBuffer pixels written by the hybrid SW compute rasterizer.
    pub sw_pixels_written: u32,
    /// Number of non-empty 8×8 VisBuffer material tiles classified in Stage 3.
    pub active_material_tiles: u32,
    /// Houdini dual-rest waterfront fluid blend weight A (`0.0..=1.0`).
    pub fluid_rest_weight_a: f32,
    /// Houdini dual-rest waterfront fluid blend weight B (`0.0..=1.0`, `weight_a + weight_b == 1.0`).
    pub fluid_rest_weight_b: f32,
    /// `true` when executed on live `wgpu 30` hardware GPU, `false` for deterministic CPU fallback.
    pub used_hardware_gpu: bool,
}

// ============================================================================
// 2. Botanical Species Prototypes & Moving Traffic Vehicles
// ============================================================================

/// Single hardware-bounded (`<= 64v / <= 124t`) botanical meshlet slice in the shared VisBuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BotanicalMeshletSlice {
    pub first_index: u32,
    pub tri_count: u32,
    pub base_vertex: i32,
    pub vertex_count: u32,
}

/// Compiled botanical tree species prototype built from [`BotanicalTreeGenerator`].
#[derive(Clone, Debug)]
pub struct BotanicalSpeciesPrototype {
    /// Photorealistic botanical species preset.
    pub species: TreeSpeciesPreset,
    /// Detailed botanical stats (triangle/vertex split, crown bounds, Nanite codec VRAM).
    pub stats: BotanicalTreeStats,
    /// First index in the shared index buffer for the first bark meshlet.
    pub bark_first_index: u32,
    /// Total triangles across all LOD0 bark meshlet clusters (100% silhouette retention).
    pub bark_tri_count: u32,
    /// Base vertex offset in the shared vertex buffer for the first bark meshlet.
    pub bark_base_vertex: i32,
    /// All hardware-bounded (`<= 64v / <= 124t`) LOD0 bark meshlets (`LockedGroupDag`).
    pub bark_meshlets: Vec<BotanicalMeshletSlice>,
    /// DAG strategy used for bark (`LockedGroupDag`).
    pub bark_dag_strategy: DagBuildStrategy,
    /// Number of QEM LOD levels cooked for bark.
    pub bark_lod_levels: usize,
    /// First index in the shared index buffer for the first canopy meshlet.
    pub canopy_first_index: u32,
    /// Total triangles across all LOD0 canopy meshlet clusters (100% silhouette retention).
    pub canopy_tri_count: u32,
    /// Base vertex offset in the shared vertex buffer for the first canopy meshlet.
    pub canopy_base_vertex: i32,
    /// All hardware-bounded (`<= 64v / <= 124t`) LOD0 canopy meshlets (`OpenSurfaceLodChain`).
    pub canopy_meshlets: Vec<BotanicalMeshletSlice>,
    /// DAG strategy used for canopy (`OpenSurfaceLodChain`).
    pub canopy_dag_strategy: DagBuildStrategy,
    /// Number of QEM LOD levels cooked for canopy.
    pub canopy_lod_levels: usize,
}

/// Dynamic moving traffic vehicle bound to a packed instance slot along a metropolis road lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrafficVehicleAgent {
    /// Slot index inside [`DirtyInstanceDeltaUploader`].
    pub instance_index: usize,
    /// Starting world-space anchor of this vehicle's road lane loop.
    pub lane_start: Vec3,
    /// Unit lane travel direction in the XZ plane.
    pub lane_dir: Vec3,
    /// Total travel distance (m) before looping smoothly along the corridor.
    pub lane_length_m: f32,
    /// Vehicle heading yaw (radians around +Y).
    pub yaw_rad: f32,
    /// Forward cruise speed (m/s).
    pub speed_mps: f32,
    /// Normalized lane progress in `[0.0, 1.0)`.
    pub progress: f32,
    /// Vehicle bounding box scale `(width, height, length)` in meters.
    pub scale: Vec3,
}

impl TrafficVehicleAgent {
    /// Advance vehicle progress by `dt_sec` and return its updated world transform matrix.
    #[inline]
    pub fn advance(&mut self, dt_sec: f32) -> Mat4 {
        let step = if self.lane_length_m > 1.0e-3 {
            (self.speed_mps * dt_sec.max(0.0)) / self.lane_length_m
        } else {
            0.0
        };
        self.progress = (self.progress + step).rem_euclid(1.0);
        let pos = self.lane_start + self.lane_dir * (self.progress * self.lane_length_m);
        Mat4::from_scale_rotation_translation(self.scale, Quat::from_rotation_y(self.yaw_rad), pos)
    }
}

// ============================================================================
// 3. Live Houdini Dual-Rest Waterfront Fluid State
// ============================================================================

/// Live Houdini dual-rest waterfront / plaza fountain fluid state.
///
/// Advances two 180°-staggered rest-coordinate fields with triangular blend weights
/// (`weight_a + weight_b == 1.0`) and divergence-free analytic curl-noise micro-turbulence.
#[derive(Clone, Debug)]
pub struct DualRestState {
    pub config: DualRestAdvectConfig,
    pub rest_grid: Vec<GpuDualRestField>,
    pub vel_field: Vec<[f32; 4]>,
    pub phi_field: Vec<f32>,
    pub curl_field: Vec<[f32; 4]>,
    pub sim_time_sec: f32,
    pub weight_a: f32,
    pub weight_b: f32,
    pub used_gpu: bool,
}

impl DualRestState {
    /// Initialize a waterfront harbor / plaza fountain dual-rest advection volume.
    #[must_use]
    pub fn new_waterfront(
        origin: [f32; 3],
        dims: [u32; 3],
        voxel_size: f32,
        cycle_period: f32,
    ) -> Self {
        let config = DualRestAdvectConfig {
            dims,
            grid_origin: origin,
            voxel_size: voxel_size.max(0.1),
            cycle_period: cycle_period.max(0.25),
            curl_strength: 0.42,
            curl_frequency: 1.8,
            narrow_band_width_m: voxel_size.max(0.1) * 2.5,
        };
        let rest_grid = init_dual_rest_grid(&config);
        let n_cells = rest_grid.len();
        let mut vel_field = Vec::with_capacity(n_cells);
        let mut phi_field = Vec::with_capacity(n_cells);

        let center_x = origin[0] + (dims[0] as f32) * config.voxel_size * 0.5;
        let center_z = origin[2] + (dims[2] as f32) * config.voxel_size * 0.5;
        let surface_y = origin[1] + (dims[1] as f32) * config.voxel_size * 0.55;

        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let wx = origin[0] + (x as f32 + 0.5) * config.voxel_size;
                    let wy = origin[1] + (y as f32 + 0.5) * config.voxel_size;
                    let wz = origin[2] + (z as f32 + 0.5) * config.voxel_size;

                    let rx = wx - center_x;
                    let rz = wz - center_z;
                    let r = (rx * rx + rz * rz).sqrt().max(0.25);

                    // Harbor swirl + gentle waterfront current + central fountain upwelling.
                    let swirl_speed = 0.85 / (1.0 + 0.15 * r);
                    let vx = -rz / r * swirl_speed + 0.35;
                    let vz = rx / r * swirl_speed;
                    let vy = 0.25 * (-(r * r) * 0.18).exp();

                    vel_field.push([vx, vy, vz, 0.0]);
                    phi_field.push(wy - surface_y);
                }
            }
        }

        let (weight_a, weight_b) = rest_grid
            .first()
            .map_or((0.0, 1.0), |c| (c.rest_a_weight[3], c.rest_b_weight[3]));

        Self {
            config,
            rest_grid,
            vel_field,
            phi_field,
            curl_field: vec![[0.0; 4]; n_cells],
            sim_time_sec: 0.0,
            weight_a,
            weight_b,
            used_gpu: false,
        }
    }

    /// Advance dual-rest fluid advection by `dt_sec` on GPU (when pipelines are provided) or CPU.
    pub fn step(
        &mut self,
        dt_sec: f32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue, &HoudiniFluidUpgradePipelines)>,
    ) {
        let dt = dt_sec.max(0.0);
        let prev_time = self.sim_time_sec;
        let curr_time = prev_time + dt;

        let (next_rest, next_curl, used_gpu) = match gpu {
            Some((device, queue, pipelines)) => match pipelines.run_dual_rest_advect(
                device,
                queue,
                &self.config,
                &self.rest_grid,
                &self.vel_field,
                &self.phi_field,
                dt,
                prev_time,
                curr_time,
            ) {
                Ok((r, c)) => (r, c, true),
                Err(_) => {
                    let (r, c) = cpu_dual_rest_advect(
                        &self.config,
                        &self.rest_grid,
                        &self.vel_field,
                        &self.phi_field,
                        dt,
                        prev_time,
                        curr_time,
                    );
                    (r, c, false)
                }
            },
            None => {
                let (r, c) = cpu_dual_rest_advect(
                    &self.config,
                    &self.rest_grid,
                    &self.vel_field,
                    &self.phi_field,
                    dt,
                    prev_time,
                    curr_time,
                );
                (r, c, false)
            }
        };

        self.rest_grid = next_rest;
        self.curl_field = next_curl;
        self.sim_time_sec = curr_time;
        self.used_gpu = used_gpu;

        if let Some(first) = self.rest_grid.first() {
            self.weight_a = first.rest_a_weight[3];
            self.weight_b = first.rest_b_weight[3];
        }
    }
}

// ============================================================================
// 4. Hardware GPU Backend Container
// ============================================================================

#[derive(Debug)]
struct NaniteMetropolisGpuBackend {
    render_device: WgpuRenderDevice,
    orchestrator: NaniteFrameOrchestrator,
    scene_buffers: NaniteSceneGpuBuffers,
    fluid_pipelines: HoudiniFluidUpgradePipelines,
}

// ============================================================================
// 5. Playable Nanite Metropolis & Houdini Fluid Runtime
// ============================================================================

/// Tickable, playable runtime bridge uniting the procedural metropolis, 5 photorealistic
/// botanical tree species, zero-readback Nanite GPU compute frame graph, minimal dirty-bit
/// delta traffic uploads, and Houdini dual-rest waterfront fluid advection.
pub struct NaniteMetropolisRuntime {
    config: MetropolisRuntimeConfig,
    world: MetropolisWorld,
    botanical_prototypes: Vec<BotanicalSpeciesPrototype>,
    delta_uploader: DirtyInstanceDeltaUploader,
    prototypes: Vec<GpuPackedPrototype>,
    child_parts: Vec<GpuPackedChildPart>,
    vertices: Vec<GpuVisBufVertex>,
    indices: Vec<u32>,
    max_output_parts: u32,
    traffic_vehicles: Vec<TrafficVehicleAgent>,
    fluid_state: DualRestState,
    occlusion_controller: AdaptiveOcclusionController,
    gpu_backend: Option<NaniteMetropolisGpuBackend>,
    frame_index: u64,
}

impl std::fmt::Debug for NaniteMetropolisRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NaniteMetropolisRuntime")
            .field("config", &self.config)
            .field("buildings", &self.world.buildings.len())
            .field("trees", &self.world.streetscape.total_trees())
            .field("packed_roots", &self.delta_uploader.len())
            .field("traffic_vehicles", &self.traffic_vehicles.len())
            .field("has_gpu_backend", &self.gpu_backend.is_some())
            .field("frame_index", &self.frame_index)
            .finish()
    }
}

impl NaniteMetropolisRuntime {
    /// Boot a complete playable metropolis + botanical canopy + traffic + waterfront fluid runtime.
    #[must_use]
    pub fn new(config: MetropolisRuntimeConfig) -> Self {
        let metro_cfg = config.to_metropolis_config();
        let world = MetropolisWorld::generate(metro_cfg);

        // 1. Build shared meshlet geometry: unit box + 5 photorealistic botanical tree species.
        let (mut vertices, mut indices) = build_unit_box_meshlet();
        let box_first_index = 0_u32;
        let box_tri_count = (indices.len() / 3) as u32;

        let botanical_prototypes =
            build_botanical_species_prototypes(config.seed, &mut vertices, &mut indices);

        // 2. Compile the 33-prototype metropolis kit into GPU packed prototypes & child parts.
        let (prototypes, child_parts) = build_gpu_prototype_tables(
            &world.kit.prototypes,
            &botanical_prototypes,
            box_first_index,
            box_tri_count,
        );

        // 3. Convert 64-byte MetropolisPackedInstances -> GpuPackedInstances & spawn moving traffic.
        let (gpu_instances, traffic_vehicles) = convert_instances_and_spawn_traffic(
            &world.packed_instances,
            prototypes.len() as u32,
            config.seed,
        );

        let max_proto_parts = prototypes
            .iter()
            .map(|p| p.part_count as usize)
            .max()
            .unwrap_or(2);
        let max_output_parts = ((gpu_instances.len().saturating_mul(max_proto_parts.min(64)))
            as u32)
            .clamp(256, 262_144);

        // 4. Initialize GPU orchestrator + Houdini fluid compute pipelines if requested & available.
        let gpu_backend = if config.enable_gpu_orchestrator {
            let render_device = WgpuRenderDevice::new_or_fallback();
            if let (Some(device), Some(_queue)) = (render_device.device(), render_device.queue()) {
                let orchestrator =
                    NaniteFrameOrchestrator::new(device, AdaptiveOcclusionConfig::default());
                let scene_buffers = NaniteFrameOrchestrator::upload_scene(
                    device,
                    &gpu_instances,
                    &prototypes,
                    &child_parts,
                    &vertices,
                    &indices,
                    max_output_parts,
                );
                let fluid_pipelines = HoudiniFluidUpgradePipelines::new(device);
                Some(NaniteMetropolisGpuBackend {
                    render_device,
                    orchestrator,
                    scene_buffers,
                    fluid_pipelines,
                })
            } else {
                None
            }
        } else {
            None
        };

        // Frame 1 flushes the initial full scene upload; Frames 2+ upload only moved traffic!
        let delta_uploader = DirtyInstanceDeltaUploader::new(gpu_instances);

        // 5. Initialize waterfront plaza Houdini dual-rest advection volume.
        let half_extent = metro_cfg.span_x_m * 0.5;
        let fluid_origin = [-half_extent * 0.25, 0.0, half_extent * 0.35];
        let fluid_state = DualRestState::new_waterfront(fluid_origin, [8, 4, 8], 0.5, 2.4);

        Self {
            config,
            world,
            botanical_prototypes,
            delta_uploader,
            prototypes,
            child_parts,
            vertices,
            indices,
            max_output_parts,
            traffic_vehicles,
            fluid_state,
            occlusion_controller: AdaptiveOcclusionController::new(
                AdaptiveOcclusionConfig::default(),
            ),
            gpu_backend,
            frame_index: 0,
        }
    }

    /// Borrow the runtime configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &MetropolisRuntimeConfig {
        &self.config
    }

    /// Borrow the generated procedural [`MetropolisWorld`].
    #[inline]
    #[must_use]
    pub const fn world(&self) -> &MetropolisWorld {
        &self.world
    }

    /// Borrow the 5 generated photorealistic botanical species prototypes.
    #[inline]
    #[must_use]
    pub fn botanical_prototypes(&self) -> &[BotanicalSpeciesPrototype] {
        &self.botanical_prototypes
    }

    /// Borrow the active moving traffic vehicles.
    #[inline]
    #[must_use]
    pub fn traffic_vehicles(&self) -> &[TrafficVehicleAgent] {
        &self.traffic_vehicles
    }

    /// Borrow the live Houdini dual-rest waterfront fluid state.
    #[inline]
    #[must_use]
    pub const fn fluid_state(&self) -> &DualRestState {
        &self.fluid_state
    }

    /// Returns `true` if the live `wgpu 30` hardware GPU orchestrator is active.
    #[inline]
    #[must_use]
    pub const fn has_hardware_gpu(&self) -> bool {
        self.gpu_backend.is_some()
    }

    /// Current monotonic frame index.
    #[inline]
    #[must_use]
    pub const fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// Advance one playable frame: move dynamic traffic vehicles (marking ONLY moved vehicles dirty),
    /// step the Houdini dual-rest waterfront fluid simulation, and execute the Nanite frame graph.
    pub fn step_frame(
        &mut self,
        dt_sec: f32,
        camera_pos: Vec3,
        camera_target: Vec3,
    ) -> MetropolisRuntimeFrameStats {
        let dt = dt_sec.max(0.0);

        // 1. Advance moving traffic vehicles & mark ONLY those vehicle instances dirty.
        for vehicle in &mut self.traffic_vehicles {
            let model = vehicle.advance(dt);
            let _ = self
                .delta_uploader
                .mark_transform_dirty(vehicle.instance_index, model);
        }

        // 2. Advance Houdini dual-rest waterfront fluid advection (`weight_a + weight_b == 1.0`).
        let gpu_fluid_ctx = self.gpu_backend.as_ref().and_then(|backend| {
            let device = backend.render_device.device()?;
            let queue = backend.render_device.queue()?;
            Some((device, queue, &backend.fluid_pipelines))
        });
        self.fluid_state.step(dt, gpu_fluid_ctx);

        // 3. Build camera view-projection matrix & Nanite frame request.
        let width = self.config.viewport_width.max(16);
        let height = self.config.viewport_height.max(16);
        let aspect = (width as f32) / (height as f32);
        let mut cam = PerspectiveCamera3D::new(camera_pos, 60.0, aspect);
        cam.near = 0.5;
        cam.far = (self.config.city_extent_m * 3.0).max(1_500.0);
        cam.look_at(camera_target, Vec3::Y);
        let camera_forward = (camera_target - camera_pos).normalize_or_zero();

        let request = NaniteFrameRequest {
            width,
            height,
            view_proj: cam.view_projection_matrix(),
            camera_pos,
            camera_forward,
            sw_config: SwRasterConfig {
                max_sw_raster_extent_px: MAX_SAFE_SW_RASTER_EXTENT_PX,
                ..SwRasterConfig::default()
            },
            material_count: METROPOLIS_MATERIAL_COUNT,
            readback_visbuffer: false,
        };

        // 4. Execute Nanite Frame Graph on live hardware GPU or deterministic CPU mirror.
        self.frame_index += 1;
        let next_frame_idx = self.frame_index;

        let gpu_receipt = if let Some(backend) = self.gpu_backend.as_mut() {
            if let (Some(device), Some(queue)) = (
                backend.render_device.device(),
                backend.render_device.queue(),
            ) {
                backend
                    .orchestrator
                    .execute_frame(
                        device,
                        queue,
                        &backend.scene_buffers,
                        &mut self.delta_uploader,
                        &request,
                    )
                    .ok()
            } else {
                None
            }
        } else {
            None
        };

        let receipt = match gpu_receipt {
            Some(r) => r,
            None => execute_nanite_frame_cpu(
                &mut self.delta_uploader,
                &self.prototypes,
                &self.child_parts,
                &self.vertices,
                &self.indices,
                self.max_output_parts,
                &mut self.occlusion_controller,
                next_frame_idx,
                &request,
            )
            .expect("valid non-zero viewport dimensions for CPU Nanite fallback"),
        };

        MetropolisRuntimeFrameStats {
            frame_index: next_frame_idx,
            camera_pos,
            total_buildings: self.world.buildings.len(),
            total_trees: self.world.streetscape.total_trees(),
            packed_roots_total: self.delta_uploader.len(),
            dirty_instances_uploaded: receipt.delta_upload.dirty_instances,
            delta_bandwidth_saved_ratio: receipt.delta_upload.bandwidth_saved_ratio,
            packed_roots_culled: receipt.expand_stats.roots_culled,
            sw_pixels_written: receipt.routing_counters.sw_pixels_written,
            active_material_tiles: receipt.tile_stats.non_empty_tiles,
            fluid_rest_weight_a: self.fluid_state.weight_a,
            fluid_rest_weight_b: self.fluid_state.weight_b,
            used_hardware_gpu: receipt.used_hardware_gpu,
        }
    }
}

// ============================================================================
// 6. Geometry, Prototype Table & Traffic Conversion Helpers
// ============================================================================

/// Build a watertight, outward-facing CCW unit cube meshlet (`[-0.5, 0.5]^3`, 12 triangles).
fn build_unit_box_meshlet() -> (Vec<GpuVisBufVertex>, Vec<u32>) {
    let h = 0.5_f32;
    let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
        // +Z front
        (
            [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]],
            [0.0, 0.0, 1.0],
        ),
        // -Z back
        (
            [[h, -h, -h], [-h, -h, -h], [-h, h, -h], [h, h, -h]],
            [0.0, 0.0, -1.0],
        ),
        // +X right
        (
            [[h, -h, h], [h, -h, -h], [h, h, -h], [h, h, h]],
            [1.0, 0.0, 0.0],
        ),
        // -X left
        (
            [[-h, -h, -h], [-h, -h, h], [-h, h, h], [-h, h, -h]],
            [-1.0, 0.0, 0.0],
        ),
        // +Y top
        (
            [[-h, h, h], [h, h, h], [h, h, -h], [-h, h, -h]],
            [0.0, 1.0, 0.0],
        ),
        // -Y bottom
        (
            [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]],
            [0.0, -1.0, 0.0],
        ),
    ];

    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    for (corners, normal) in faces {
        let base = vertices.len() as u32;
        for (pos, uv) in corners.into_iter().zip(uvs) {
            vertices.push(GpuVisBufVertex::new(pos, normal, uv));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    (vertices, indices)
}

struct CookedBotanicalSurfaceOutput {
    slices: Vec<BotanicalMeshletSlice>,
    total_tris: u32,
    dag_strategy: DagBuildStrategy,
    lod_levels: usize,
}

/// Converts a [`BotanicalMeshSurface`] into [`BotanicalSurfaceInput`] -> `to_lod_chain_and_meshlets()`
/// and emits all `<= 64v / <= 124t` `BakedMeshletCluster`s (`LockedGroupDag` for watertight bark,
/// `OpenSurfaceLodChain` for open canopy leaf cards) so trees retain 100% of their silhouette.
fn append_botanical_surface_cluster(
    surface: &BotanicalMeshSurface,
    material_slot: u16,
    vertices: &mut Vec<GpuVisBufVertex>,
    indices: &mut Vec<u32>,
) -> CookedBotanicalSurfaceOutput {
    let dag_strategy = if surface.is_open_surface {
        DagBuildStrategy::OpenSurfaceLodChain
    } else {
        DagBuildStrategy::LockedGroupDag
    };
    let total_tris = surface.triangle_count();
    if total_tris == 0 || surface.positions.is_empty() {
        return CookedBotanicalSurfaceOutput {
            slices: Vec::new(),
            total_tris: 0,
            dag_strategy,
            lod_levels: 0,
        };
    }

    let positions: Vec<Vec3> = surface
        .positions
        .iter()
        .copied()
        .map(Vec3::from_array)
        .collect();
    let normals: Vec<Vec3> = (0..surface.positions.len())
        .map(|i| {
            surface
                .normals
                .get(i)
                .copied()
                .map(Vec3::from_array)
                .unwrap_or(Vec3::Y)
        })
        .collect();
    let uvs: Vec<[f32; 2]> = (0..surface.positions.len())
        .map(|i| surface.uvs.get(i).copied().unwrap_or([0.0, 0.0]))
        .collect();
    let valid_indices: Vec<u32> = surface
        .indices
        .chunks_exact(3)
        .filter(|tri| {
            let len = positions.len() as u32;
            tri[0] < len
                && tri[1] < len
                && tri[2] < len
                && tri[0] != tri[1]
                && tri[1] != tri[2]
                && tri[2] != tri[0]
        })
        .flat_map(|tri| [tri[0], tri[1], tri[2]])
        .collect();
    let valid_tri_count = valid_indices.len() / 3;
    if valid_tri_count == 0 {
        return CookedBotanicalSurfaceOutput {
            slices: Vec::new(),
            total_tris: 0,
            dag_strategy,
            lod_levels: 0,
        };
    }

    let vertex_colors_rgba: Vec<[u8; 4]> = (0..positions.len())
        .map(|i| {
            let c = surface
                .colors
                .get(i)
                .copied()
                .unwrap_or([0.5, 0.6, 0.4, 1.0]);
            [
                (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                (c[3].clamp(0.0, 1.0) * 255.0).round() as u8,
            ]
        })
        .collect();
    let (rough_val, trans_val) = if surface.is_open_surface {
        (0.55, 0.45)
    } else {
        (0.84, 0.0)
    };

    let qem_mesh = QemIndexedMesh {
        positions,
        normals,
        uvs,
        indices: valid_indices,
        material_slots: vec![material_slot; valid_tri_count],
    };
    let surface_input = BotanicalSurfaceInput {
        mesh: qem_mesh,
        vertex_colors_rgba,
        vertex_roughness: vec![rough_val; surface.positions.len()],
        vertex_translucency: vec![trans_val; surface.positions.len()],
        ..BotanicalSurfaceInput::default()
    };
    let qem_cfg = match dag_strategy {
        DagBuildStrategy::LockedGroupDag => QemSimplifierConfig {
            boundary_lock_weight: 10_000.0,
            seam_lock_weight: 2_500.0,
            preserve_material_boundaries: true,
            ..QemSimplifierConfig::default()
        },
        DagBuildStrategy::OpenSurfaceLodChain => QemSimplifierConfig {
            boundary_lock_weight: 1_500.0,
            seam_lock_weight: 2_500.0,
            preserve_material_boundaries: true,
            ..QemSimplifierConfig::default()
        },
    };
    let cooked = surface_input.to_lod_chain_and_meshlets(&[1.0, 0.50, 0.25], &qem_cfg);

    let mut slices = Vec::with_capacity(cooked.lod0_meshlets.len());
    let mut total_emitted_tris = 0_u32;

    for cluster in &cooked.lod0_meshlets {
        if cluster.triangles.is_empty() || cluster.vertices.is_empty() {
            continue;
        }
        debug_assert!(cluster.vertices.len() <= MAX_BOTANICAL_CLUSTER_VERTS);
        debug_assert!(cluster.triangles.len() <= MAX_BOTANICAL_CLUSTER_TRIS);

        let base_vertex = vertices.len() as i32;
        let first_index = indices.len() as u32;
        for &src_vid in &cluster.vertices {
            let vi = src_vid as usize;
            let pos = cooked
                .indexed_mesh
                .positions
                .get(vi)
                .map_or([0.0, 0.0, 0.0], |v| v.to_array());
            let norm = cooked
                .indexed_mesh
                .normals
                .get(vi)
                .map_or([0.0, 1.0, 0.0], |v| v.to_array());
            let uv = cooked
                .indexed_mesh
                .uvs
                .get(vi)
                .copied()
                .unwrap_or([0.0, 0.0]);
            vertices.push(GpuVisBufVertex::new(pos, norm, uv));
        }

        let mut cluster_tris = 0_u32;
        for tri in &cluster.triangles {
            let i0 = u32::from(tri[0]);
            let i1 = u32::from(tri[1]);
            let i2 = u32::from(tri[2]);
            if (i0 as usize) < cluster.vertices.len()
                && (i1 as usize) < cluster.vertices.len()
                && (i2 as usize) < cluster.vertices.len()
            {
                indices.extend_from_slice(&[i0, i1, i2]);
                cluster_tris += 1;
            }
        }
        if cluster_tris > 0 {
            slices.push(BotanicalMeshletSlice {
                first_index,
                tri_count: cluster_tris,
                base_vertex,
                vertex_count: cluster.vertices.len() as u32,
            });
            total_emitted_tris = total_emitted_tris.saturating_add(cluster_tris);
        }
    }

    CookedBotanicalSurfaceOutput {
        slices,
        total_tris: total_emitted_tris,
        dag_strategy,
        lod_levels: cooked.lod_chain.levels.len(),
    }
}

/// Generate all 5 photorealistic botanical tree species prototypes via [`BotanicalTreeGenerator`]
/// and cook full hardware-bounded meshlet clusters via [`BotanicalSurfaceInput`].
fn build_botanical_species_prototypes(
    seed: u64,
    vertices: &mut Vec<GpuVisBufVertex>,
    indices: &mut Vec<u32>,
) -> Vec<BotanicalSpeciesPrototype> {
    TreeSpeciesPreset::ALL
        .into_iter()
        .enumerate()
        .map(|(idx, species)| {
            let tree = BotanicalTreeGenerator::generate_preset(
                species,
                seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9)),
            );
            let bark = append_botanical_surface_cluster(&tree.bark_mesh, 6, vertices, indices);
            let canopy = append_botanical_surface_cluster(&tree.canopy_mesh, 7, vertices, indices);
            let (bark_first_index, bark_base_vertex) = bark
                .slices
                .first()
                .map_or((0, 0), |s| (s.first_index, s.base_vertex));
            let (canopy_first_index, canopy_base_vertex) = canopy
                .slices
                .first()
                .map_or((0, 0), |s| (s.first_index, s.base_vertex));
            BotanicalSpeciesPrototype {
                species,
                stats: tree.stats,
                bark_first_index,
                bark_tri_count: bark.total_tris,
                bark_base_vertex,
                bark_meshlets: bark.slices,
                bark_dag_strategy: bark.dag_strategy,
                bark_lod_levels: bark.lod_levels,
                canopy_first_index,
                canopy_tri_count: canopy.total_tris,
                canopy_base_vertex,
                canopy_meshlets: canopy.slices,
                canopy_dag_strategy: canopy.dag_strategy,
                canopy_lod_levels: canopy.lod_levels,
            }
        })
        .collect()
}

/// Map a metropolis prototype category to its default VisBuffer material bucket (`0..=9`).
#[inline]
const fn category_material_id(category: PrototypeCategory) -> u32 {
    match category {
        PrototypeCategory::BuildingPodium => 0,
        PrototypeCategory::BuildingTowerBand => 1,
        PrototypeCategory::BuildingRooftop => 2,
        PrototypeCategory::FreewayStructure => 3,
        PrototypeCategory::RoadSurface => 4,
        PrototypeCategory::IntersectionDetail => 5,
        PrototypeCategory::StreetTree => 6,
        PrototypeCategory::StreetFurniture => 8,
        PrototypeCategory::TrafficAnchor => 9,
    }
}

/// Default local box scale for non-botanical prototypes so building blocks, roads, and vehicles
/// rasterize crisply into the VisBuffer without exceeding SW raster cluster bounds.
#[inline]
fn category_local_box_transform(proto: &MetropolisPrototype) -> Mat4 {
    let center = Vec3::from_array(proto.local_bounds_center);
    let scale = match proto.category {
        PrototypeCategory::BuildingPodium => Vec3::new(10.0, 5.2, 10.0),
        PrototypeCategory::BuildingTowerBand => Vec3::new(11.0, 18.0, 11.0),
        PrototypeCategory::BuildingRooftop => Vec3::new(6.0, 3.6, 6.0),
        PrototypeCategory::FreewayStructure => Vec3::new(12.0, 2.2, 12.0),
        PrototypeCategory::RoadSurface => Vec3::new(10.0, 0.35, 10.0),
        PrototypeCategory::IntersectionDetail => Vec3::new(6.0, 0.4, 6.0),
        PrototypeCategory::StreetTree => Vec3::new(3.0, 6.0, 3.0),
        PrototypeCategory::StreetFurniture => Vec3::new(1.4, 2.4, 1.4),
        PrototypeCategory::TrafficAnchor => Vec3::new(2.0, 1.5, 4.4),
    };
    Mat4::from_scale_rotation_translation(scale, Quat::IDENTITY, center)
}

/// Compile the metropolis prototype kit into GPU-ready [`GpuPackedPrototype`] and
/// [`GpuPackedChildPart`] tables.
fn build_gpu_prototype_tables(
    kit_protos: &[MetropolisPrototype],
    botanical_prototypes: &[BotanicalSpeciesPrototype],
    box_first_index: u32,
    box_tri_count: u32,
) -> (Vec<GpuPackedPrototype>, Vec<GpuPackedChildPart>) {
    let mut gpu_protos = Vec::with_capacity(kit_protos.len());
    let mut child_parts = Vec::with_capacity(kit_protos.len() + botanical_prototypes.len());

    for proto in kit_protos {
        let first_part = child_parts.len() as u32;
        let default_mat = category_material_id(proto.category);

        if proto.category == PrototypeCategory::StreetTree && !botanical_prototypes.is_empty() {
            let species_idx = proto.id.saturating_sub(PROTO_TREE_LONDON_PLANE) as usize
                % botanical_prototypes.len();
            let bot = &botanical_prototypes[species_idx];

            for (m_idx, slice) in bot.bark_meshlets.iter().enumerate() {
                child_parts.push(GpuPackedChildPart::from_mat4(
                    Mat4::IDENTITY,
                    proto.id * 1_000 + m_idx as u32,
                    slice.first_index,
                    slice.tri_count,
                    slice.base_vertex,
                    Some(6), // Bark material bucket (`LockedGroupDag`)
                ));
            }
            for (m_idx, slice) in bot.canopy_meshlets.iter().enumerate() {
                child_parts.push(GpuPackedChildPart::from_mat4(
                    Mat4::IDENTITY,
                    proto.id * 1_000 + 500 + m_idx as u32,
                    slice.first_index,
                    slice.tri_count,
                    slice.base_vertex,
                    Some(7), // Canopy foliage material bucket (`OpenSurfaceLodChain`)
                ));
            }
        }

        // Ensure every prototype has at least one renderable child part.
        if child_parts.len() as u32 == first_part {
            child_parts.push(GpuPackedChildPart::from_mat4(
                category_local_box_transform(proto),
                proto.id,
                box_first_index,
                box_tri_count,
                0,
                None,
            ));
        }

        let part_count = (child_parts.len() as u32) - first_part;
        gpu_protos.push(GpuPackedPrototype::new(
            [
                proto.local_bounds_center[0],
                proto.local_bounds_center[1],
                proto.local_bounds_center[2],
                proto.local_bounds_radius.max(0.5),
            ],
            first_part,
            part_count,
            0,
            default_mat,
        ));
    }

    (gpu_protos, child_parts)
}

/// Convert [`MetropolisPackedInstance`] records into [`GpuPackedInstance`] records and spawn
/// dynamic [`TrafficVehicleAgent`]s on road traffic lane anchors.
fn convert_instances_and_spawn_traffic(
    src_instances: &[MetropolisPackedInstance],
    prototype_count: u32,
    seed: u64,
) -> (Vec<GpuPackedInstance>, Vec<TrafficVehicleAgent>) {
    let max_proto = prototype_count.saturating_sub(1);
    let max_dynamic_vehicles = ((src_instances.len() as f32) * MAX_DYNAMIC_TRAFFIC_RATIO)
        .floor()
        .clamp(1.0, MAX_DYNAMIC_TRAFFIC_VEHICLES as f32) as usize;

    let mut gpu_instances = Vec::with_capacity(src_instances.len());
    let mut traffic_vehicles = Vec::with_capacity(max_dynamic_vehicles);

    for (idx, src) in src_instances.iter().enumerate() {
        let proto_id = src.meta[0].min(max_proto);
        let is_visible = (src.meta[2] & INSTANCE_FLAG_VISIBLE) != 0;
        let gpu_flags = if is_visible {
            0
        } else {
            PACKED_INSTANCE_FLAG_DISABLED
        };

        gpu_instances.push(GpuPackedInstance {
            row0: src.row0,
            row1: src.row1,
            row2: src.row2,
            meta: [proto_id, MATERIAL_OVERRIDE_NONE, gpu_flags, 0],
        });

        if proto_id == PROTO_TRAFFIC_LANE_ANCHOR && traffic_vehicles.len() < max_dynamic_vehicles {
            let anchor_pos = src.translation();
            let yaw_rad = src.row0[2].atan2(src.row0[0]);
            let (s, c) = yaw_rad.sin_cos();
            let lane_dir = Vec3::new(s, 0.0, c).normalize_or_zero();
            let lane_dir = if lane_dir.length_squared() < 0.5 {
                Vec3::Z
            } else {
                lane_dir
            };

            let h = splitmix64(seed ^ (idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            let speed_mps = 9.0 + ((h & 0xFF) as f32 / 255.0) * 11.0;
            let initial_progress = (((h >> 8) & 0xFF) as f32) / 256.0;

            traffic_vehicles.push(TrafficVehicleAgent {
                instance_index: idx,
                lane_start: Vec3::new(anchor_pos.x, anchor_pos.y + 0.75, anchor_pos.z),
                lane_dir,
                lane_length_m: 64.0,
                yaw_rad,
                speed_mps,
                progress: initial_progress,
                scale: Vec3::new(1.0, 1.0, 1.0),
            });
        }
    }

    (gpu_instances, traffic_vehicles)
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

// ============================================================================
// 7. Live Apple Metal GPU & Playable Multi-Frame Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metropolis_runtime_boots_and_ticks_multi_frame_with_minimal_delta_uploads() {
        let cfg = MetropolisRuntimeConfig {
            city_extent_m: 750.0,
            seed: 0xC177_5A49_2026_0001,
            viewport_width: 320,
            viewport_height: 180,
            enable_gpu_orchestrator: true,
        };
        let mut runtime = NaniteMetropolisRuntime::new(cfg);

        assert_eq!(runtime.botanical_prototypes().len(), 5);
        assert!(!runtime.traffic_vehicles().is_empty());
        assert!(runtime.world().buildings.len() >= 100);

        if cfg!(target_os = "macos") {
            assert!(
                runtime.has_hardware_gpu(),
                "macOS Apple Metal GPU orchestrator must be active"
            );
        }

        let mut frame_stats = Vec::with_capacity(5);
        for frame in 0..5 {
            let t = frame as f32;
            let camera_pos = Vec3::new(-40.0 + t * 8.0, 72.0, 210.0 - t * 6.0);
            let camera_target = Vec3::new(0.0, 14.0, 0.0);
            let stats = runtime.step_frame(1.0 / 30.0, camera_pos, camera_target);
            frame_stats.push(stats);
        }

        // Frame 1: initial full upload populates the GPU scene instance buffer.
        assert_eq!(frame_stats[0].frame_index, 1);
        assert_eq!(
            frame_stats[0].dirty_instances_uploaded,
            frame_stats[0].packed_roots_total
        );

        // Frames 2–5: only moving traffic vehicles are uploaded (>85% bandwidth saved).
        for (idx, stats) in frame_stats.iter().enumerate().skip(1) {
            assert_eq!(stats.frame_index, (idx + 1) as u64);
            assert_eq!(
                stats.dirty_instances_uploaded,
                runtime.traffic_vehicles().len(),
                "frame {} should only upload moved traffic vehicles",
                stats.frame_index
            );
            assert!(
                stats.delta_bandwidth_saved_ratio > 0.85,
                "frame {} delta_bandwidth_saved_ratio={} must exceed 0.85",
                stats.frame_index,
                stats.delta_bandwidth_saved_ratio
            );

            // Houdini dual-rest waterfront fluid weights must sum strictly to 1.0.
            let weight_sum = stats.fluid_rest_weight_a + stats.fluid_rest_weight_b;
            assert!(
                (weight_sum - 1.0).abs() < 1.0e-5,
                "frame {} fluid dual-rest weight sum must be 1.0, got {weight_sum}",
                stats.frame_index
            );

            // Live Apple Metal GPU VisBuffer pixels & 8×8 material tiles must be non-zero.
            assert!(
                stats.sw_pixels_written > 0,
                "frame {} must write non-zero VisBuffer pixels",
                stats.frame_index
            );
            assert!(
                stats.active_material_tiles > 0,
                "frame {} must classify non-zero 8×8 material tiles",
                stats.frame_index
            );
            if cfg!(target_os = "macos") {
                assert!(
                    stats.used_hardware_gpu,
                    "frame {} must execute on live Apple Metal GPU",
                    stats.frame_index
                );
            }
        }
    }

    #[test]
    fn metropolis_runtime_camera_flythrough_culls_offscreen_city_blocks() {
        let cfg = MetropolisRuntimeConfig {
            city_extent_m: 750.0,
            seed: 0xC177_5A49_2026_0002,
            viewport_width: 320,
            viewport_height: 180,
            enable_gpu_orchestrator: true,
        };
        let mut runtime = NaniteMetropolisRuntime::new(cfg);

        // Camera looking directly across downtown skyline.
        let cam_pos = Vec3::new(0.0, 65.0, 260.0);
        let toward_downtown = runtime.step_frame(1.0 / 60.0, cam_pos, Vec3::new(0.0, 12.0, 0.0));

        // Turn camera 180° away from downtown out over empty horizon beyond the city boundary.
        let away_pos = Vec3::new(0.0, 65.0, 600.0);
        let away_from_downtown =
            runtime.step_frame(1.0 / 60.0, away_pos, Vec3::new(0.0, 65.0, 1_200.0));

        assert!(
            away_from_downtown.packed_roots_culled > toward_downtown.packed_roots_culled,
            "turning camera away from downtown must cull more packed roots ({} <= {})",
            away_from_downtown.packed_roots_culled,
            toward_downtown.packed_roots_culled
        );
        assert!(
            toward_downtown.sw_pixels_written > 0,
            "downtown skyline view must rasterize VisBuffer pixels"
        );
    }

    #[test]
    fn botanical_prototypes_retain_full_silhouette_via_qem_meshlets() {
        let cfg = MetropolisRuntimeConfig {
            city_extent_m: 300.0,
            seed: 42,
            viewport_width: 64,
            viewport_height: 64,
            enable_gpu_orchestrator: false,
        };
        let runtime = NaniteMetropolisRuntime::new(cfg);
        assert_eq!(runtime.botanical_prototypes().len(), 5);
        for proto in runtime.botanical_prototypes() {
            assert_eq!(proto.bark_dag_strategy, DagBuildStrategy::LockedGroupDag);
            assert_eq!(
                proto.canopy_dag_strategy,
                DagBuildStrategy::OpenSurfaceLodChain
            );
            assert!(proto.bark_lod_levels >= 1);
            assert!(proto.canopy_lod_levels >= 1);
            let emitted = (proto.bark_tri_count + proto.canopy_tri_count) as usize;
            assert!(
                emitted >= proto.stats.total_triangle_count,
                "expected 100% LOD0 silhouette retention for {:?}: emitted={emitted}, total={}",
                proto.species,
                proto.stats.total_triangle_count
            );
            for slice in proto.bark_meshlets.iter().chain(&proto.canopy_meshlets) {
                assert!(slice.vertex_count as usize <= MAX_BOTANICAL_CLUSTER_VERTS);
                assert!(slice.tri_count as usize <= MAX_BOTANICAL_CLUSTER_TRIS);
            }
        }
    }
}
