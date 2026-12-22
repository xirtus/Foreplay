// SPDX-License-Identifier: MPL-2.0
//! Live Apple Silicon Metal (`wgpu 30`) 1920×1080 City Sample Visual Showcase & GPU Telemetry Benchmark.
//!
//! Pure Rust, zero `unsafe`, zero `todo!()`:
//! 1. Generates the full 4 km × 4 km (16 km²) procedural metropolis via
//!    [`foreplay_core::city_sample_benchmark::MetropolisWorld::generate`].
//! 2. Generates real photorealistic botanical street & waterfront trees via
//!    [`foreplay_core::pcg_botanical_tree::BotanicalTreeGenerator::generate_preset`]
//!    (`UrbanStreetOak` and `CoastalPalm` watertight bark + 3D canopy leaf-spray cards).
//! 3. Encodes real prototype geometry into a bit-packed
//!    [`foreplay_render::nanite_cluster_codec::PackedClusterPool`] (`Full12B` + 8-bit indices)
//!    and uploads it to Metal VRAM.
//! 4. Animates moving city traffic via
//!    [`foreplay_render::nanite_frame_graph::DirtyInstanceDeltaUploader`] (coalesced delta uploads)
//!    and drives the dusk waterfront harbor via
//!    [`foreplay_render::fluid_houdini_upgrade::DualRestAdvectConfig`] dual-rest UV advection.
//! 5. Executes a single-encoder GPU-driven Metal 1080p pipeline:
//!    - Compute Pass 1: 6-plane GPU frustum culling & indirect draw compaction over all 96,124
//!      64-byte `GpuPackedInstance` records.
//!    - Render Pass 1: Hardware depth-tested 1920×1080 instanced rasterization into linear HDR
//!      `Rgba16Float` + `R32Uint` material-ID VisBuffer + `Depth32Float`.
//!    - Compute Pass 2: 8×8 screen-space VisBuffer material tile classification (`240×135 = 32,400` tiles).
//!    - Render Pass 2: Rayleigh/Mie dusk sky + MegaLights dynamic streetlights & traffic headlights +
//!      aerial perspective haze + HDR emissive bloom + ACES filmic tonemap to `Rgba8Unorm`.
//! 6. Runs 5 warmup + 30 measured 1080p frames on live Metal hardware, verifies non-blank pixel
//!    variance, saves two 1920×1080 PNG renders, and writes the live GPU telemetry receipt.

use std::f32::consts::{PI, TAU};
use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::city_sample_benchmark::{
    MetropolisConfig, MetropolisWorld, PROTO_ALLEY_SEGMENT, PROTO_ARTERIAL_SEGMENT,
    PROTO_COLLECTOR_SEGMENT, PROTO_FREEWAY_BARRIER_RAMP, PROTO_FREEWAY_DECK_SPAN,
    PROTO_FREEWAY_PIER, PROTO_FURNITURE_BENCH, PROTO_FURNITURE_BOLLARD_CLUSTER,
    PROTO_FURNITURE_BUS_STOP, PROTO_FURNITURE_FIRE_HYDRANT, PROTO_FURNITURE_STREETLIGHT,
    PROTO_FURNITURE_TRAFFIC_SIGNAL, PROTO_INTERSECTION_CURB_KIT, PROTO_PODIUM_DOWNTOWN,
    PROTO_PODIUM_HISTORIC, PROTO_PODIUM_INDUSTRIAL, PROTO_PODIUM_MIDRISE, PROTO_PODIUM_WATERFRONT,
    PROTO_ROOF_HELIPAD_SPIRE, PROTO_ROOF_HVAC_PENTHOUSE, PROTO_ROOF_WATER_TOWER,
    PROTO_TOWER_CURTAIN_WALL, PROTO_TOWER_HISTORIC_MASONRY, PROTO_TOWER_INDUSTRIAL_LOFT,
    PROTO_TOWER_MIDRISE_BAY, PROTO_TOWER_SETBACK_CROWN, PROTO_TOWER_WATERFRONT_GLASS,
    PROTO_TRAFFIC_LANE_ANCHOR, PROTO_TREE_GINKGO, PROTO_TREE_HONEY_LOCUST, PROTO_TREE_LONDON_PLANE,
    PROTO_TREE_RED_OAK, PROTO_TREE_ZELKOVA,
};
use foreplay_core::pcg_botanical_tree::{
    BotanicalMeshSurface, BotanicalTreeGenerator, TreeSpeciesPreset,
};
use foreplay_render::WgpuRenderDevice;
use foreplay_render::fluid_houdini_upgrade::{
    DualRestAdvectConfig, cpu_dual_rest_advect, init_dual_rest_grid,
};
use foreplay_render::gpu_visbuf_3dgs_sr::GpuVisBufVertex;
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, MAX_CODEC_CLUSTER_TRIS, MAX_CODEC_CLUSTER_VERTS,
    PackedClusterPool,
};
use foreplay_render::nanite_frame_graph::{DirtyInstanceDeltaUploader, GpuPackedInstance};
use foreplay_render::pipeline::Frustum;
use wgpu::util::DeviceExt;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const TILE_SIZE: u32 = 8;
const TILES_X: u32 = WIDTH / TILE_SIZE; // 240
const TILES_Y: u32 = HEIGHT / TILE_SIZE; // 135
const WARMUP_FRAMES: usize = 5;
const MEASURED_FRAMES: usize = 30;
const MAX_MEGALIGHTS: usize = 64;

// Mesh bucket indices for GPU-driven indirect instanced rasterization.
const BUCKET_PODIUM: usize = 0;
const BUCKET_TOWER: usize = 1;
const BUCKET_CROWN: usize = 2;
const BUCKET_FREEWAY_DECK: usize = 3;
const BUCKET_FREEWAY_PIER: usize = 4;
const BUCKET_ROAD_ARTERIAL: usize = 5;
const BUCKET_ROAD_COLLECTOR: usize = 6;
const BUCKET_TREE_OAK_BARK: usize = 7;
const BUCKET_TREE_OAK_CANOPY: usize = 8;
const BUCKET_TREE_PALM_BARK: usize = 9;
const BUCKET_TREE_PALM_CANOPY: usize = 10;
const BUCKET_VEHICLE: usize = 11;
const BUCKET_STREETLIGHT: usize = 12;
const BUCKET_COUNT: usize = 13;

// Maximum compacted visible instances per bucket in the GPU indirection table.
const MAX_INSTANCES_PER_BUCKET: u32 = 32_768;

// Semantic material IDs written into the 1080p R32Uint VisBuffer.
const MAT_SKY: u32 = 0;
const MAT_BUILDING_GLASS: u32 = 1;
const MAT_BUILDING_MASONRY: u32 = 2;
const MAT_ROAD_ASPHALT: u32 = 3;
const MAT_TREE_BARK: u32 = 4;
const MAT_TREE_CANOPY: u32 = 5;
const MAT_TRAFFIC_EMISSIVE: u32 = 6;
const MAT_HOUDINI_WATER: u32 = 7;

// ============================================================================
// GPU-Aligned Data Structures
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct CityVertex {
    position: [f32; 3],
    bucket_id: u32,
    normal: [f32; 3],
    part_tag: u32,
    uv: [f32; 2],
    color_ao: [f32; 2], // x = tint/ao, y = emissive weight
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuProtoCullInfo {
    /// `[cx, cy, cz, radius]` in prototype-local space.
    bounds_sphere: [f32; 4],
    /// `[primary_bucket, secondary_bucket_or_u32_max, virtual_tris_k, max_draw_dist_bits]`.
    meta: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuCullUniforms {
    frustum_planes: [[f32; 4]; 6],
    camera_pos_count: [f32; 4], // xyz = camera pos, w = instance_count as f32
    params: [u32; 4],           // [instance_count, proto_count, max_per_bucket, flags]
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuSceneUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos_time: [f32; 4],   // xyz = camera world pos, w = anim time
    sun_dir_intensity: [f32; 4], // xyz = normalized dir to sun, w = intensity
    water_dual_rest: [f32; 4],   // x = weight_a, y = weight_b, z = flow_phase_a, w = flow_phase_b
    screen_params: [f32; 4],     // x = width, y = height, z = light_count, w = max_per_bucket
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuMegaLight {
    pos_radius: [f32; 4],      // xyz = world pos, w = radius (m)
    color_intensity: [f32; 4], // rgb = linear color, w = intensity
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuCullStats {
    visible_instances: u32,
    visible_buildings: u32,
    visible_trees: u32,
    visible_traffic: u32,
    visible_streetlights: u32,
    hw_raster_clusters: u32,
    sw_raster_clusters: u32,
    virtual_triangles_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuTileStats {
    tile_counts: [u32; 8], // indexed by MAT_SKY..=MAT_HOUDINI_WATER
}

// ============================================================================
// Procedural Mesh Builders (Watertight Architectural & Urban Prototypes)
// ============================================================================

struct MeshBuilder {
    vertices: Vec<CityVertex>,
    indices: Vec<u32>,
}

struct BucketMeshRange {
    first_index: u32,
    index_count: u32,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push_box(
        &mut self,
        min: [f32; 3],
        max: [f32; 3],
        bucket_id: u32,
        part_tag: u32,
        ao: f32,
        emissive: f32,
    ) {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            // +X
            (
                [1.0, 0.0, 0.0],
                [
                    [max[0], min[1], max[2]],
                    [max[0], min[1], min[2]],
                    [max[0], max[1], min[2]],
                    [max[0], max[1], max[2]],
                ],
            ),
            // -X
            (
                [-1.0, 0.0, 0.0],
                [
                    [min[0], min[1], min[2]],
                    [min[0], min[1], max[2]],
                    [min[0], max[1], max[2]],
                    [min[0], max[1], min[2]],
                ],
            ),
            // +Y
            (
                [0.0, 1.0, 0.0],
                [
                    [min[0], max[1], max[2]],
                    [max[0], max[1], max[2]],
                    [max[0], max[1], min[2]],
                    [min[0], max[1], min[2]],
                ],
            ),
            // -Y
            (
                [0.0, -1.0, 0.0],
                [
                    [min[0], min[1], min[2]],
                    [max[0], min[1], min[2]],
                    [max[0], min[1], max[2]],
                    [min[0], min[1], max[2]],
                ],
            ),
            // +Z
            (
                [0.0, 0.0, 1.0],
                [
                    [min[0], min[1], max[2]],
                    [max[0], min[1], max[2]],
                    [max[0], max[1], max[2]],
                    [min[0], max[1], max[2]],
                ],
            ),
            // -Z
            (
                [0.0, 0.0, -1.0],
                [
                    [max[0], min[1], min[2]],
                    [min[0], min[1], min[2]],
                    [min[0], max[1], min[2]],
                    [max[0], max[1], min[2]],
                ],
            ),
        ];

        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for (normal, corners) in faces {
            let base = self.vertices.len() as u32;
            for i in 0..4 {
                self.vertices.push(CityVertex {
                    position: corners[i],
                    bucket_id,
                    normal,
                    part_tag,
                    uv: uvs[i],
                    color_ao: [ao, emissive],
                });
            }
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    fn push_botanical_surface(
        &mut self,
        surface: &BotanicalMeshSurface,
        bucket_id: u32,
        part_tag: u32,
    ) {
        let base = self.vertices.len() as u32;
        for i in 0..surface.positions.len() {
            let color = surface
                .colors
                .get(i)
                .copied()
                .unwrap_or([0.2, 0.4, 0.15, 1.0]);
            let ao = color[3].clamp(0.35, 1.0);
            let tint = (color[0] * 0.3 + color[1] * 0.55 + color[2] * 0.15).clamp(0.05, 1.0);
            self.vertices.push(CityVertex {
                position: surface.positions[i],
                bucket_id,
                normal: surface.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                part_tag,
                uv: surface.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                color_ao: [ao, tint],
            });
        }
        for &idx in &surface.indices {
            self.indices.push(base + idx);
        }
    }

    fn finish_bucket(&self, start_idx: usize, _start_vtx: usize) -> BucketMeshRange {
        let index_count = (self.indices.len() - start_idx) as u32;
        BucketMeshRange {
            first_index: start_idx as u32,
            index_count,
        }
    }
}

fn build_all_prototype_meshes(
    oak_bark: &BotanicalMeshSurface,
    oak_canopy: &BotanicalMeshSurface,
    palm_bark: &BotanicalMeshSurface,
    palm_canopy: &BotanicalMeshSurface,
) -> (
    Vec<CityVertex>,
    Vec<u32>,
    [BucketMeshRange; BUCKET_COUNT],
    BucketMeshRange,
) {
    let mut mb = MeshBuilder::new();
    let mut ranges: Vec<BucketMeshRange> = Vec::with_capacity(BUCKET_COUNT);

    // 0: BUCKET_PODIUM (canonical 24 x 5.2 x 24 m retail podium with recessed glazing + pilasters + cornice)
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        // Recessed warm storefront glass core
        mb.push_box(
            [-11.2, 0.0, -11.2],
            [11.2, 4.7, 11.2],
            BUCKET_PODIUM as u32,
            1,
            0.9,
            0.85,
        );
        // Upper stone cornice & entablature
        mb.push_box(
            [-12.1, 4.55, -12.1],
            [12.1, 5.25, 12.1],
            BUCKET_PODIUM as u32,
            0,
            1.0,
            0.0,
        );
        // Perimeter granite pilasters (4 corners + mid-span)
        for &px in &[-11.65_f32, -4.0, 4.0, 11.65] {
            mb.push_box(
                [px - 0.55, 0.0, 11.1],
                [px + 0.55, 4.65, 12.0],
                BUCKET_PODIUM as u32,
                0,
                0.95,
                0.0,
            );
            mb.push_box(
                [px - 0.55, 0.0, -12.0],
                [px + 0.55, 4.65, -11.1],
                BUCKET_PODIUM as u32,
                0,
                0.95,
                0.0,
            );
        }
        for &pz in &[-4.0_f32, 4.0] {
            mb.push_box(
                [11.1, 0.0, pz - 0.55],
                [12.0, 4.65, pz + 0.55],
                BUCKET_PODIUM as u32,
                0,
                0.95,
                0.0,
            );
            mb.push_box(
                [-12.0, 0.0, pz - 0.55],
                [-11.1, 4.65, pz + 0.55],
                BUCKET_PODIUM as u32,
                0,
                0.95,
                0.0,
            );
        }
        // Subtle retail awning lip
        mb.push_box(
            [-12.35, 3.3, -12.35],
            [12.35, 3.55, 12.35],
            BUCKET_PODIUM as u32,
            0,
            0.85,
            0.0,
        );
        ranges.push(mb.finish_bucket(si, sv));
    }

    // 1: BUCKET_TOWER (canonical 24 x 15 x 24 m 4-floor modular curtain-wall band with corner fins & slab ledges)
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        // Main glazed tower volume
        mb.push_box(
            [-11.7, 0.0, -11.7],
            [11.7, 15.0, 11.7],
            BUCKET_TOWER as u32,
            1,
            1.0,
            1.0,
        );
        // Architectural floor slab / spandrel ledges
        for f in 0..=4 {
            let y = f as f32 * 3.75;
            mb.push_box(
                [-12.05, (y - 0.28).max(0.0), -12.05],
                [12.05, (y + 0.28).min(15.0), 12.05],
                BUCKET_TOWER as u32,
                0,
                0.92,
                0.0,
            );
        }
        // Corner vertical structural fins
        for &(cx, cz) in &[(-11.8, -11.8), (11.8, -11.8), (-11.8, 11.8), (11.8, 11.8)] {
            mb.push_box(
                [cx - 0.45, 0.0, cz - 0.45],
                [cx + 0.45, 15.0, cz + 0.45],
                BUCKET_TOWER as u32,
                0,
                0.95,
                0.0,
            );
        }
        ranges.push(mb.finish_bucket(si, sv));
    }

    // 2: BUCKET_CROWN (rooftop parapet, mechanical penthouse, HVAC chillers, spire + aviation beacon)
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        // Parapet rim
        mb.push_box(
            [-12.0, 0.0, -12.0],
            [12.0, 1.35, 12.0],
            BUCKET_CROWN as u32,
            0,
            0.9,
            0.0,
        );
        // Elevator mechanical penthouse
        mb.push_box(
            [-6.2, 1.3, -5.5],
            [6.2, 6.0, 5.5],
            BUCKET_CROWN as u32,
            0,
            0.88,
            0.0,
        );
        // Illuminated crown band
        mb.push_box(
            [-6.4, 5.4, -5.7],
            [6.4, 6.2, 5.7],
            BUCKET_CROWN as u32,
            2,
            1.0,
            1.0,
        );
        // HVAC chiller units
        mb.push_box(
            [6.8, 1.3, -4.0],
            [10.0, 3.3, 4.0],
            BUCKET_CROWN as u32,
            0,
            0.8,
            0.0,
        );
        mb.push_box(
            [-10.0, 1.3, -3.5],
            [-6.8, 3.1, 3.5],
            BUCKET_CROWN as u32,
            0,
            0.8,
            0.0,
        );
        // Tapered broadcast / architectural spire
        mb.push_box(
            [-0.55, 6.0, -0.55],
            [0.55, 14.5, 0.55],
            BUCKET_CROWN as u32,
            0,
            0.95,
            0.0,
        );
        mb.push_box(
            [-0.22, 14.5, -0.22],
            [0.22, 24.0, 0.22],
            BUCKET_CROWN as u32,
            0,
            1.0,
            0.0,
        );
        // Aviation red/warm crown beacon
        mb.push_box(
            [-0.42, 23.6, -0.42],
            [0.42, 24.6, 0.42],
            BUCKET_CROWN as u32,
            3,
            1.0,
            1.0,
        );
        ranges.push(mb.finish_bucket(si, sv));
    }

    // 3: BUCKET_FREEWAY_DECK (canonical 24 m wide x 40 m long elevated box-girder viaduct + barriers)
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        // Asphalt road deck
        mb.push_box(
            [-11.2, -0.35, -20.0],
            [11.2, 0.05, 20.0],
            BUCKET_FREEWAY_DECK as u32,
            1,
            0.95,
            0.0,
        );
        // Concrete box-girder spine underneath
        mb.push_box(
            [-9.2, -2.2, -20.0],
            [9.2, -0.35, 20.0],
            BUCKET_FREEWAY_DECK as u32,
            0,
            0.78,
            0.0,
        );
        // Outer Jersey barriers
        mb.push_box(
            [-12.0, -0.35, -20.0],
            [-11.0, 1.1, 20.0],
            BUCKET_FREEWAY_DECK as u32,
            0,
            0.95,
            0.0,
        );
        mb.push_box(
            [11.0, -0.35, -20.0],
            [12.0, 1.1, 20.0],
            BUCKET_FREEWAY_DECK as u32,
            0,
            0.95,
            0.0,
        );
        // Center divider barrier
        mb.push_box(
            [-0.45, 0.0, -20.0],
            [0.45, 0.95, 20.0],
            BUCKET_FREEWAY_DECK as u32,
            0,
            0.92,
            0.0,
        );
        // Twin highway light standards
        for &z in &[-10.0_f32, 10.0] {
            mb.push_box(
                [-0.14, 0.95, z - 0.14],
                [0.14, 7.2, z + 0.14],
                BUCKET_FREEWAY_DECK as u32,
                0,
                0.9,
                0.0,
            );
            mb.push_box(
                [-1.8, 7.0, z - 0.2],
                [1.8, 7.35, z + 0.2],
                BUCKET_FREEWAY_DECK as u32,
                2,
                1.0,
                1.0,
            );
        }
        ranges.push(mb.finish_bucket(si, sv));
    }

    // 4: BUCKET_FREEWAY_PIER (T-shaped concrete viaduct pier extending from y = -11.6 to y = -2.0)
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        // Twin concrete columns
        mb.push_box(
            [-4.8, -11.8, -1.1],
            [-2.6, -3.4, 1.1],
            BUCKET_FREEWAY_PIER as u32,
            0,
            0.85,
            0.0,
        );
        mb.push_box(
            [2.6, -11.8, -1.1],
            [4.8, -3.4, 1.1],
            BUCKET_FREEWAY_PIER as u32,
            0,
            0.85,
            0.0,
        );
        // Flared cap beam
        mb.push_box(
            [-8.8, -3.5, -1.4],
            [8.8, -2.0, 1.4],
            BUCKET_FREEWAY_PIER as u32,
            0,
            0.9,
            0.0,
        );
        ranges.push(mb.finish_bucket(si, sv));
    }

    // 5: BUCKET_ROAD_ARTERIAL (canonical 33 m wide x 130 m long: wet asphalt + sidewalks + center median)
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        // Main asphalt roadbed (24 m wide)
        mb.push_box(
            [-12.0, -0.08, -65.0],
            [12.0, 0.02, 65.0],
            BUCKET_ROAD_ARTERIAL as u32,
            1,
            1.0,
            0.0,
        );
        // Raised granite sidewalks (4.5 m each side)
        mb.push_box(
            [-16.5, -0.05, -65.0],
            [-12.0, 0.20, 65.0],
            BUCKET_ROAD_ARTERIAL as u32,
            0,
            0.92,
            0.0,
        );
        mb.push_box(
            [12.0, -0.05, -65.0],
            [16.5, 0.20, 65.0],
            BUCKET_ROAD_ARTERIAL as u32,
            0,
            0.92,
            0.0,
        );
        // Planted center median island (2.8 m wide, breaks near intersections)
        mb.push_box(
            [-1.4, 0.02, -48.0],
            [1.4, 0.24, 48.0],
            BUCKET_ROAD_ARTERIAL as u32,
            2,
            0.9,
            0.0,
        );
        ranges.push(mb.finish_bucket(si, sv));
    }

    // 6: BUCKET_ROAD_COLLECTOR (canonical 20 m wide x 130 m long: collector roadbed + sidewalks)
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        mb.push_box(
            [-6.8, -0.09, -65.0],
            [6.8, 0.01, 65.0],
            BUCKET_ROAD_COLLECTOR as u32,
            1,
            1.0,
            0.0,
        );
        mb.push_box(
            [-10.2, -0.06, -65.0],
            [-6.8, 0.18, 65.0],
            BUCKET_ROAD_COLLECTOR as u32,
            0,
            0.9,
            0.0,
        );
        mb.push_box(
            [6.8, -0.06, -65.0],
            [10.2, 0.18, 65.0],
            BUCKET_ROAD_COLLECTOR as u32,
            0,
            0.9,
            0.0,
        );
        ranges.push(mb.finish_bucket(si, sv));
    }

    // 7 & 8: Real pcg_botanical_tree UrbanStreetOak bark + canopy leaf-spray cards
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        mb.push_botanical_surface(oak_bark, BUCKET_TREE_OAK_BARK as u32, 0);
        ranges.push(mb.finish_bucket(si, sv));
    }
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        mb.push_botanical_surface(oak_canopy, BUCKET_TREE_OAK_CANOPY as u32, 1);
        ranges.push(mb.finish_bucket(si, sv));
    }

    // 9 & 10: Real pcg_botanical_tree CoastalPalm bark + arching fronds
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        mb.push_botanical_surface(palm_bark, BUCKET_TREE_PALM_BARK as u32, 0);
        ranges.push(mb.finish_bucket(si, sv));
    }
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        mb.push_botanical_surface(palm_canopy, BUCKET_TREE_PALM_CANOPY as u32, 1);
        ranges.push(mb.finish_bucket(si, sv));
    }

    // 11: BUCKET_VEHICLE (sculpted sedan/coupe with bright headlights + crimson taillight bar)
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        // Lower chassis body
        mb.push_box(
            [-0.96, 0.28, -2.30],
            [0.96, 0.92, 2.30],
            BUCKET_VEHICLE as u32,
            0,
            0.95,
            0.0,
        );
        // Cabin greenhouse (dark tinted glass)
        mb.push_box(
            [-0.82, 0.92, -1.15],
            [0.82, 1.48, 0.95],
            BUCKET_VEHICLE as u32,
            1,
            0.9,
            0.0,
        );
        // Four dark wheels
        for &(wx, wz) in &[(-0.92, 1.42), (0.92, 1.42), (-0.92, -1.42), (0.92, -1.42)] {
            mb.push_box(
                [wx - 0.14, 0.0, wz - 0.34],
                [wx + 0.14, 0.64, wz + 0.34],
                BUCKET_VEHICLE as u32,
                4,
                0.5,
                0.0,
            );
        }
        // Bright warm-white LED headlights (+Z front)
        mb.push_box(
            [-0.82, 0.56, 2.26],
            [-0.36, 0.78, 2.36],
            BUCKET_VEHICLE as u32,
            2,
            1.0,
            1.0,
        );
        mb.push_box(
            [0.36, 0.56, 2.26],
            [0.82, 0.78, 2.36],
            BUCKET_VEHICLE as u32,
            2,
            1.0,
            1.0,
        );
        // Glowing crimson LED taillight bar (-Z rear)
        mb.push_box(
            [-0.86, 0.60, -2.36],
            [0.86, 0.78, -2.26],
            BUCKET_VEHICLE as u32,
            3,
            1.0,
            1.0,
        );
        ranges.push(mb.finish_bucket(si, sv));
    }

    // 12: BUCKET_STREETLIGHT (tapered urban lamp post + cantilevered arm + warm LED luminaire)
    {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        // Pole shaft
        mb.push_box(
            [-0.14, 0.0, -0.14],
            [0.14, 8.2, 0.14],
            BUCKET_STREETLIGHT as u32,
            0,
            0.85,
            0.0,
        );
        // Cantilever arm
        mb.push_box(
            [-0.10, 7.95, -0.10],
            [2.45, 8.18, 0.10],
            BUCKET_STREETLIGHT as u32,
            0,
            0.9,
            0.0,
        );
        // Glowing warm-gold luminaire head
        mb.push_box(
            [1.85, 7.72, -0.26],
            [2.65, 8.02, 0.26],
            BUCKET_STREETLIGHT as u32,
            2,
            1.0,
            1.0,
        );
        ranges.push(mb.finish_bucket(si, sv));
    }

    // Extra non-instanced mesh: Houdini Dual-Rest Waterfront Bay + Grand Ground Apron
    let water_range = {
        let si = mb.indices.len();
        let sv = mb.vertices.len();
        // Waterfront harbor bay (south of z = 2010 m, extending to z = 3400 m)
        let nx = 64_u32;
        let nz = 48_u32;
        let x0 = -2400.0_f32;
        let x1 = 2400.0_f32;
        let z0 = 2010.0_f32;
        let z1 = 3400.0_f32;
        let base_v = mb.vertices.len() as u32;
        for iz in 0..=nz {
            let vz = iz as f32 / nz as f32;
            let z = z0 + (z1 - z0) * vz;
            for ix in 0..=nx {
                let vx = ix as f32 / nx as f32;
                let x = x0 + (x1 - x0) * vx;
                mb.vertices.push(CityVertex {
                    position: [x, -0.35, z],
                    bucket_id: 99,
                    normal: [0.0, 1.0, 0.0],
                    part_tag: 0,
                    uv: [vx * 40.0, vz * 24.0],
                    color_ao: [1.0, 0.0],
                });
            }
        }
        for iz in 0..nz {
            for ix in 0..nx {
                let i0 = base_v + iz * (nx + 1) + ix;
                let i1 = i0 + 1;
                let i2 = i0 + (nx + 1);
                let i3 = i2 + 1;
                mb.indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        // Granite seawall promenade quay along z = 2000..2012
        mb.push_box(
            [-2200.0, -1.5, 1998.0],
            [2200.0, 0.35, 2012.0],
            98,
            0,
            0.92,
            0.0,
        );
        // City ground foundation slab underneath all blocks/roads
        mb.push_box(
            [-2050.0, -0.35, -2050.0],
            [2050.0, -0.10, 2002.0],
            98,
            1,
            0.8,
            0.0,
        );
        mb.finish_bucket(si, sv)
    };

    let range_arr: [BucketMeshRange; BUCKET_COUNT] = ranges
        .try_into()
        .unwrap_or_else(|_| panic!("bucket count mismatch"));
    (mb.vertices, mb.indices, range_arr, water_range)
}

/// Pack real prototype mesh clusters into `foreplay_render::nanite_cluster_codec::PackedClusterPool`
/// (`Full12B` = 12 B/vert + 3 B/tri 8-bit indices) to measure exact real codec compression & VRAM.
fn pack_prototypes_into_nanite_pool(
    vertices: &[CityVertex],
    indices: &[u32],
) -> (PackedClusterPool, usize, usize) {
    let mut pool = PackedClusterPool::new();
    let opts = ClusterEncodeOptions {
        profile: ClusterVertexProfile::Full12B,
        global_grid_snap: None,
    };

    let mut total_uncompressed_bytes = 0usize;
    let total_tris = indices.len() / 3;
    let mut tri_cursor = 0usize;

    while tri_cursor < total_tris {
        let mut cluster_verts: Vec<GpuVisBufVertex> = Vec::with_capacity(MAX_CODEC_CLUSTER_VERTS);
        let mut cluster_tris: Vec<[u8; 3]> = Vec::with_capacity(MAX_CODEC_CLUSTER_TRIS);
        let mut local_map: Vec<(u32, u8)> = Vec::with_capacity(MAX_CODEC_CLUSTER_VERTS);

        while tri_cursor < total_tris && cluster_tris.len() < MAX_CODEC_CLUSTER_TRIS {
            let i0 = indices[tri_cursor * 3];
            let i1 = indices[tri_cursor * 3 + 1];
            let i2 = indices[tri_cursor * 3 + 2];

            // Count how many new vertices this triangle needs.
            let mut needed = 0usize;
            for &gidx in &[i0, i1, i2] {
                if !local_map.iter().any(|&(k, _)| k == gidx) {
                    needed += 1;
                }
            }
            if cluster_verts.len() + needed > MAX_CODEC_CLUSTER_VERTS {
                break;
            }

            let mut tri_local = [0u8; 3];
            for (slot, &gidx) in [i0, i1, i2].iter().enumerate() {
                if let Some(&(_, lidx)) = local_map.iter().find(|&&(k, _)| k == gidx) {
                    tri_local[slot] = lidx;
                } else {
                    let lidx = cluster_verts.len() as u8;
                    let cv = vertices[gidx as usize];
                    cluster_verts.push(GpuVisBufVertex {
                        position: cv.position,
                        _pad0: 0.0,
                        normal: cv.normal,
                        _pad1: 0.0,
                        uv: cv.uv,
                        _pad2: [0.0; 2],
                    });
                    local_map.push((gidx, lidx));
                    tri_local[slot] = lidx;
                }
            }
            cluster_tris.push(tri_local);
            tri_cursor += 1;
        }

        if !cluster_tris.is_empty() {
            total_uncompressed_bytes +=
                cluster_verts.len() * size_of::<GpuVisBufVertex>() + cluster_tris.len() * 12;
            pool.push_cluster(&cluster_verts, &cluster_tris, opts)
                .expect("cluster codec encoding failed");
        }
    }

    let compressed_bytes = pool.headers.len() * 64
        + pool.vertex_words.len() * size_of::<u32>()
        + pool.index_words.len() * size_of::<u32>();
    (pool, compressed_bytes, total_uncompressed_bytes)
}

fn build_proto_cull_table(world: &MetropolisWorld) -> Vec<GpuProtoCullInfo> {
    world
        .kit
        .prototypes
        .iter()
        .map(|proto| {
            let (b0, b1, max_dist) = match proto.id {
                PROTO_PODIUM_DOWNTOWN
                | PROTO_PODIUM_MIDRISE
                | PROTO_PODIUM_HISTORIC
                | PROTO_PODIUM_WATERFRONT
                | PROTO_PODIUM_INDUSTRIAL => (BUCKET_PODIUM as u32, u32::MAX, 2400.0_f32),

                PROTO_TOWER_CURTAIN_WALL
                | PROTO_TOWER_MIDRISE_BAY
                | PROTO_TOWER_HISTORIC_MASONRY
                | PROTO_TOWER_WATERFRONT_GLASS
                | PROTO_TOWER_INDUSTRIAL_LOFT
                | PROTO_TOWER_SETBACK_CROWN => (BUCKET_TOWER as u32, u32::MAX, 3400.0_f32),

                PROTO_ROOF_HVAC_PENTHOUSE | PROTO_ROOF_WATER_TOWER | PROTO_ROOF_HELIPAD_SPIRE => {
                    (BUCKET_CROWN as u32, u32::MAX, 3400.0_f32)
                }

                PROTO_FREEWAY_DECK_SPAN | PROTO_FREEWAY_BARRIER_RAMP => {
                    (BUCKET_FREEWAY_DECK as u32, u32::MAX, 2800.0_f32)
                }
                PROTO_FREEWAY_PIER => (BUCKET_FREEWAY_PIER as u32, u32::MAX, 2200.0_f32),

                PROTO_ARTERIAL_SEGMENT => (BUCKET_ROAD_ARTERIAL as u32, u32::MAX, 2200.0_f32),
                PROTO_INTERSECTION_CURB_KIT => (u32::MAX, u32::MAX, 1600.0_f32),
                PROTO_COLLECTOR_SEGMENT | PROTO_ALLEY_SEGMENT => {
                    (BUCKET_ROAD_COLLECTOR as u32, u32::MAX, 1600.0_f32)
                }

                PROTO_TREE_LONDON_PLANE
                | PROTO_TREE_RED_OAK
                | PROTO_TREE_HONEY_LOCUST
                | PROTO_TREE_GINKGO => (
                    BUCKET_TREE_OAK_BARK as u32,
                    BUCKET_TREE_OAK_CANOPY as u32,
                    1400.0_f32,
                ),
                PROTO_TREE_ZELKOVA => (
                    BUCKET_TREE_PALM_BARK as u32,
                    BUCKET_TREE_PALM_CANOPY as u32,
                    1600.0_f32,
                ),

                PROTO_TRAFFIC_LANE_ANCHOR => (BUCKET_VEHICLE as u32, u32::MAX, 1400.0_f32),
                PROTO_FURNITURE_STREETLIGHT | PROTO_FURNITURE_TRAFFIC_SIGNAL => {
                    (BUCKET_STREETLIGHT as u32, u32::MAX, 1200.0_f32)
                }
                PROTO_FURNITURE_FIRE_HYDRANT
                | PROTO_FURNITURE_BENCH
                | PROTO_FURNITURE_BUS_STOP
                | PROTO_FURNITURE_BOLLARD_CLUSTER => (u32::MAX, u32::MAX, 400.0_f32),
                _ => (u32::MAX, u32::MAX, 1000.0_f32),
            };
            GpuProtoCullInfo {
                bounds_sphere: [
                    proto.local_bounds_center[0],
                    proto.local_bounds_center[1],
                    proto.local_bounds_center[2],
                    proto.local_bounds_radius.max(8.0),
                ],
                meta: [
                    b0,
                    b1,
                    (proto.virtual_triangles_per_instance / 1000).max(1) as u32,
                    max_dist.to_bits(),
                ],
            }
        })
        .collect()
}

// ============================================================================
// WGSL Shaders (Compute Cull, 1080p HDR + VisBuffer Raster, 8x8 Tile Classify, Post Resolve)
// ============================================================================

const CULL_COMPUTE_WGSL: &str = r#"
struct GpuPackedInstance {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    packed_meta: vec4<u32>,
};

struct GpuProtoCullInfo {
    bounds_sphere: vec4<f32>,
    packed_meta: vec4<u32>,
};

struct GpuCullUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos_count: vec4<f32>,
    params: vec4<u32>,
};

struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct GpuCullStats {
    visible_instances: atomic<u32>,
    visible_buildings: atomic<u32>,
    visible_trees: atomic<u32>,
    visible_traffic: atomic<u32>,
    visible_streetlights: atomic<u32>,
    hw_raster_clusters: atomic<u32>,
    sw_raster_clusters: atomic<u32>,
    virtual_triangles_k: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u_cull: GpuCullUniforms;
@group(0) @binding(1) var<storage, read> instances: array<GpuPackedInstance>;
@group(0) @binding(2) var<storage, read> protos: array<GpuProtoCullInfo>;
@group(0) @binding(3) var<storage, read_write> indirect_args: array<DrawIndexedIndirectArgs>;
@group(0) @binding(4) var<storage, read_write> visible_indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> stats: GpuCullStats;

@compute @workgroup_size(64, 1, 1)
fn cs_cull_and_compact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_cull.params.x) {
        return;
    }

    let inst = instances[idx];
    let proto_id = inst.packed_meta.x;
    if (proto_id >= u_cull.params.y) {
        return;
    }

    let pinfo = protos[proto_id];
    let b0 = pinfo.packed_meta.x;
    if (b0 == 0xFFFFFFFFu) {
        return;
    }

    // Transform prototype-local bounding sphere center to world space.
    let lc = pinfo.bounds_sphere.xyz;
    let world_center = vec3<f32>(
        dot(inst.row0.xyz, lc) + inst.row0.w,
        dot(inst.row1.xyz, lc) + inst.row1.w,
        dot(inst.row2.xyz, lc) + inst.row2.w,
    );
    let sx = length(vec3<f32>(inst.row0.x, inst.row1.x, inst.row2.x));
    let sy = length(vec3<f32>(inst.row0.y, inst.row1.y, inst.row2.y));
    let sz = length(vec3<f32>(inst.row0.z, inst.row1.z, inst.row2.z));
    let world_radius = pinfo.bounds_sphere.w * max(sx, max(sy, sz));

    // Distance LOD check.
    let dist = length(world_center - u_cull.camera_pos_count.xyz);
    let max_dist = bitcast<f32>(pinfo.packed_meta.w);
    if (dist - world_radius > max_dist) {
        return;
    }

    // 6-plane camera frustum sphere test.
    for (var p = 0u; p < 6u; p = p + 1u) {
        let plane = u_cull.frustum_planes[p];
        if (dot(plane.xyz, world_center) + plane.w < -world_radius) {
            return;
        }
    }

    let max_per_bucket = u_cull.params.z;

    // Emit into primary mesh bucket.
    let slot0 = atomicAdd(&indirect_args[b0].instance_count, 1u);
    if (slot0 < max_per_bucket) {
        visible_indices[b0 * max_per_bucket + slot0] = idx;
    } else {
        atomicMin(&indirect_args[b0].instance_count, max_per_bucket);
    }

    // Emit into secondary mesh bucket (e.g., botanical tree canopy paired with bark).
    let b1 = pinfo.packed_meta.y;
    if (b1 != 0xFFFFFFFFu) {
        let slot1 = atomicAdd(&indirect_args[b1].instance_count, 1u);
        if (slot1 < max_per_bucket) {
            visible_indices[b1 * max_per_bucket + slot1] = idx;
        } else {
            atomicMin(&indirect_args[b1].instance_count, max_per_bucket);
        }
    }

    // Update GPU telemetry counters.
    atomicAdd(&stats.visible_instances, 1u);
    atomicAdd(&stats.virtual_triangles_k, pinfo.packed_meta.z);
    if (b0 <= 2u) {
        atomicAdd(&stats.visible_buildings, 1u);
    } else if (b0 >= 7u && b0 <= 10u) {
        atomicAdd(&stats.visible_trees, 1u);
    } else if (b0 == 11u) {
        atomicAdd(&stats.visible_traffic, 1u);
    } else if (b0 == 12u) {
        atomicAdd(&stats.visible_streetlights, 1u);
    }

    // Hybrid SW/HW Nanite cluster routing heuristic based on projected angular size.
    let proj_size = world_radius / max(dist, 1.0);
    if (proj_size < 0.045) {
        atomicAdd(&stats.sw_raster_clusters, 1u);
    } else {
        atomicAdd(&stats.hw_raster_clusters, 1u);
    }
}
"#;

const SCENE_RASTER_WGSL: &str = r#"
struct GpuPackedInstance {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    packed_meta: vec4<u32>,
};

struct GpuSceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    water_dual_rest: vec4<f32>,
    screen_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_scene: GpuSceneUniforms;
@group(0) @binding(1) var<storage, read> instances: array<GpuPackedInstance>;
@group(0) @binding(2) var<storage, read> visible_indices: array<u32>;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) bucket_id: u32,
    @location(2) normal: vec3<f32>,
    @location(3) part_tag: u32,
    @location(4) uv: vec2<f32>,
    @location(5) color_ao: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color_ao: vec2<f32>,
    @location(4) @interpolate(flat) bucket_id: u32,
    @location(5) @interpolate(flat) part_tag: u32,
    @location(6) @interpolate(flat) proto_id: u32,
    @location(7) @interpolate(flat) mat_variant: u32,
};

struct FsOut {
    @location(0) hdr_color: vec4<f32>,
    @location(1) mat_id: u32,
};

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn eval_dusk_sky_env(dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, 0.0, 1.0);
    let zenith = vec3<f32>(0.035, 0.055, 0.145);
    let mid_sky = vec3<f32>(0.24, 0.16, 0.30);
    let horizon = vec3<f32>(1.15, 0.48, 0.22);
    var col = mix(horizon, mid_sky, smoothstep(0.0, 0.24, up));
    col = mix(col, zenith, smoothstep(0.18, 0.78, up));
    let sun_dot = max(dot(normalize(dir), sun_dir), 0.0);
    col = col + vec3<f32>(2.4, 1.05, 0.42) * pow(sun_dot, 12.0) * 0.65;
    col = col + vec3<f32>(5.0, 2.8, 1.2) * pow(sun_dot, 96.0);
    return col;
}

@vertex
fn vs_instanced(in: VsIn, @builtin(instance_index) inst_slot: u32) -> VsOut {
    var out: VsOut;
    var world_pos = in.position;
    var world_normal = in.normal;
    var proto_id = 0u;
    var mat_variant = 0u;

    if (in.bucket_id < 32u) {
        let max_per_bucket = u32(u_scene.screen_params.w);
        let inst_idx = visible_indices[in.bucket_id * max_per_bucket + inst_slot];
        let inst = instances[inst_idx];
        proto_id = inst.packed_meta.x;
        mat_variant = inst.packed_meta.y;

        var lp = in.position;
        // Subtle GPU botanical wind sway for tree canopies (buckets 8 and 10).
        if (in.bucket_id == 8u || in.bucket_id == 10u) {
            let t = u_scene.camera_pos_time.w;
            let phase = inst.row0.w * 0.07 + inst.row2.w * 0.05;
            let sway = sin(t * 2.1 + phase + lp.y * 0.4) * 0.12 * max(lp.y - 2.0, 0.0) * 0.25;
            lp.x = lp.x + sway;
            lp.z = lp.z + cos(t * 1.7 + phase) * 0.08 * max(lp.y - 2.0, 0.0) * 0.25;
        }

        world_pos = vec3<f32>(
            dot(inst.row0.xyz, lp) + inst.row0.w,
            dot(inst.row1.xyz, lp) + inst.row1.w,
            dot(inst.row2.xyz, lp) + inst.row2.w,
        );
        let n_world = vec3<f32>(
            dot(inst.row0.xyz, in.normal),
            dot(inst.row1.xyz, in.normal),
            dot(inst.row2.xyz, in.normal),
        );
        world_normal = normalize(n_world + vec3<f32>(0.0, 1e-5, 0.0));
    }

    out.clip_pos = u_scene.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.uv = in.uv;
    out.color_ao = in.color_ao;
    out.bucket_id = in.bucket_id;
    out.part_tag = in.part_tag;
    out.proto_id = proto_id;
    out.mat_variant = mat_variant;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    var out: FsOut;
    let N = normalize(in.world_normal);
    let V = normalize(u_scene.camera_pos_time.xyz - in.world_pos);
    let L = normalize(u_scene.sun_dir_intensity.xyz);
    let H = normalize(V + L);
    let ndotl = max(dot(N, L), 0.0);
    let ndotv = max(dot(N, V), 0.02);
    let ndoth = max(dot(N, H), 0.0);
    let fresnel = pow(1.0 - ndotv, 4.0);

    let sun_col = vec3<f32>(1.95, 1.02, 0.56) * u_scene.sun_dir_intensity.w;
    let sky_amb = mix(vec3<f32>(0.11, 0.13, 0.22), vec3<f32>(0.24, 0.22, 0.36), N.y * 0.5 + 0.5);
    let ao = in.color_ao.x;

    // ------------------------------------------------------------------
    // 1. Houdini Dual-Rest Waterfront Bay (bucket_id == 99)
    // ------------------------------------------------------------------
    if (in.bucket_id == 99u) {
        let wp = in.world_pos.xz;
        let t = u_scene.camera_pos_time.w;
        let wa = u_scene.water_dual_rest.x;
        let wb = u_scene.water_dual_rest.y;
        let pa = u_scene.water_dual_rest.z;
        let pb = u_scene.water_dual_rest.w;

        // Dual-rest staggered advection wave normals (pop-free Houdini dual-rest blend).
        let uv_a = wp * 0.085 + vec2<f32>(pa * 0.85, -pa * 0.55);
        let uv_b = wp * 0.085 + vec2<f32>(pb * 0.85 + 3.1, -pb * 0.55 - 1.7);
        let ripple_ax = sin(uv_a.x * 2.3 + t * 1.4) * cos(uv_a.y * 1.9 - t * 1.1)
                      + 0.45 * sin(uv_a.x * 5.7 - uv_a.y * 4.3 + t * 2.4);
        let ripple_az = cos(uv_a.x * 2.1 - t * 1.2) * sin(uv_a.y * 2.7 + t * 1.5);
        let ripple_bx = sin(uv_b.x * 2.5 - t * 1.3) * cos(uv_b.y * 2.2 + t * 1.2)
                      + 0.45 * cos(uv_b.x * 5.1 + uv_b.y * 4.9 - t * 2.1);
        let ripple_bz = cos(uv_b.x * 2.4 + t * 1.1) * sin(uv_b.y * 2.1 - t * 1.4);

        let rx = ripple_ax * wa + ripple_bx * wb;
        let rz = ripple_az * wa + ripple_bz * wb;
        let wn = normalize(vec3<f32>(rx * 0.11, 1.0, rz * 0.11));

        let R = reflect(-V, wn);
        let sky_ref = eval_dusk_sky_env(vec3<f32>(R.x, abs(R.y), R.z), L);
        // Shimmering reflected city skyline glow across the dark twilight bay
        let city_glow_band = smoothstep(0.0, 0.32, 1.0 - abs(R.y))
            * smoothstep(1400.0, 150.0, abs(in.world_pos.x))
            * smoothstep(2550.0, 2010.0, in.world_pos.z);
        let skyline_shimmer = vec3<f32>(1.15, 0.62, 0.24) * city_glow_band
            * (0.35 + 0.65 * abs(sin(in.world_pos.x * 0.14 + rx * 2.8)));

        let water_fresnel = 0.06 + 0.72 * pow(1.0 - max(dot(wn, V), 0.0), 3.6);
        let deep_water = vec3<f32>(0.010, 0.032, 0.072);
        let spec = pow(max(dot(wn, H), 0.0), 260.0) * vec3<f32>(6.5, 3.1, 1.2);
        // Subtle shoreline foam crest near seawall z = 2010
        let shore_foam = smoothstep(2019.0, 2010.5, in.world_pos.z) * (0.35 + 0.65 * abs(rx));
        let col = mix(deep_water, sky_ref * 0.36 + skyline_shimmer * 0.55, water_fresnel)
            + spec
            + vec3<f32>(0.26, 0.30, 0.36) * shore_foam * 0.32;

        out.hdr_color = vec4<f32>(col, 1.0);
        out.mat_id = 7u;
        return out;
    }

    // ------------------------------------------------------------------
    // 2. Seawall & City Foundation Slab (bucket_id == 98)
    // ------------------------------------------------------------------
    if (in.bucket_id == 98u) {
        let base = select(vec3<f32>(0.18, 0.17, 0.16), vec3<f32>(0.07, 0.075, 0.085), in.part_tag == 1u);
        let col = base * (sky_amb * 0.8 + sun_col * ndotl * 0.55);
        out.hdr_color = vec4<f32>(col, 1.0);
        out.mat_id = 3u;
        return out;
    }

    // ------------------------------------------------------------------
    // 3. Buildings: Podiums (0), Towers (1), Rooftop Crowns (2)
    // ------------------------------------------------------------------
    if (in.bucket_id <= 2u) {
        // Architectural palette per prototype/zoning variant
        var facade_albedo = vec3<f32>(0.16, 0.19, 0.25); // Downtown steel & glass
        if (in.proto_id == 2u || in.proto_id == 7u) {
            facade_albedo = vec3<f32>(0.34, 0.22, 0.17); // Historic warm brick/limestone
        } else if (in.proto_id == 3u || in.proto_id == 8u) {
            facade_albedo = vec3<f32>(0.22, 0.28, 0.34); // Waterfront coastal glass
        } else if (in.proto_id == 4u || in.proto_id == 9u) {
            facade_albedo = vec3<f32>(0.24, 0.21, 0.19); // Industrial loft
        } else if (in.proto_id == 1u || in.proto_id == 6u) {
            facade_albedo = vec3<f32>(0.25, 0.24, 0.23); // Midrise precast limestone
        }
        let tint_var = 0.84 + 0.32 * fract(f32(in.mat_variant) * 0.371);
        facade_albedo = facade_albedo * tint_var;

        // Aviation red beacon on supertall spire
        if (in.bucket_id == 2u && in.part_tag == 3u) {
            out.hdr_color = vec4<f32>(vec3<f32>(6.5, 0.45, 0.22), 1.0);
            out.mat_id = 6u;
            return out;
        }
        // Illuminated architectural crown trim
        if (in.bucket_id == 2u && in.part_tag == 2u) {
            out.hdr_color = vec4<f32>(vec3<f32>(1.8, 1.35, 0.78), 1.0);
            out.mat_id = 1u;
            return out;
        }

        var col = facade_albedo * (sky_amb * ao + sun_col * ndotl * 0.75);
        var mat_out = 2u;

        // Glazed facade walls (side normals, part_tag == 1)
        if (in.part_tag == 1u && abs(N.y) < 0.45) {
            mat_out = 1u;
            let horiz_coord = select(in.world_pos.x, in.world_pos.z, abs(N.x) > 0.5);
            let bay_w = select(3.2, 4.2, in.bucket_id == 0u);
            let floor_h = select(3.75, 4.8, in.bucket_id == 0u);

            let cell_x = floor(horiz_coord / bay_w);
            let cell_y = floor(in.world_pos.y / floor_h);
            let fx = fract(horiz_coord / bay_w);
            let fy = fract(in.world_pos.y / floor_h);

            // Crisp architectural mullions & spandrel frames
            let in_pane = step(0.11, fx) * step(fx, 0.89) * step(0.18, fy) * step(fy, 0.88);
            let sub_mullion = 1.0 - 0.65 * (step(0.47, fx) * step(fx, 0.53));
            let glass_mask = in_pane * sub_mullion;

            // Deterministic per-office dusk occupancy lighting
            let room_seed = vec2<f32>(cell_x + f32(in.mat_variant) * 17.0, cell_y * 1.37 + f32(in.proto_id) * 11.0);
            let occ = hash21(room_seed);
            let lit_thresh = select(0.56, 0.24, in.bucket_id == 0u); // Podium retail mostly lit!
            let is_lit = step(lit_thresh, occ);

            // Warm tungsten / soft office daylight palette
            let warm_tint = mix(
                vec3<f32>(1.0, 0.70, 0.34),
                vec3<f32>(0.88, 0.92, 1.0),
                smoothstep(0.84, 0.98, occ)
            );
            // Vertical interior gradient (brighter ceiling fixtures, subtle blinds)
            let room_grad = 0.65 + 0.35 * smoothstep(0.2, 0.85, fy);
            let emissive_strength = select(1.65, 2.35, in.bucket_id == 0u);
            let window_emissive = warm_tint * is_lit * glass_mask * room_grad * emissive_strength;

            // Dusk sky Fresnel reflection on glass curtain walls
            let R = reflect(-V, N);
            let sky_ref = eval_dusk_sky_env(vec3<f32>(R.x, max(R.y, 0.04), R.z), L);
            let glass_spec = pow(ndoth, 64.0) * sun_col * 0.55;
            let glass_col = mix(facade_albedo * 0.35, sky_ref * 0.65, 0.22 + 0.72 * fresnel) + glass_spec;

            col = mix(col, glass_col, glass_mask) + window_emissive;
        }

        out.hdr_color = vec4<f32>(col, 1.0);
        out.mat_id = mat_out;
        return out;
    }

    // ------------------------------------------------------------------
    // 4. Elevated Freeway Deck (3) & Piers (4)
    // ------------------------------------------------------------------
    if (in.bucket_id == 3u || in.bucket_id == 4u) {
        if (in.part_tag == 2u) {
            out.hdr_color = vec4<f32>(vec3<f32>(4.2, 2.6, 1.1), 1.0);
            out.mat_id = 6u;
            return out;
        }
        let is_asphalt = (in.bucket_id == 3u && in.part_tag == 1u);
        let albedo = select(vec3<f32>(0.28, 0.27, 0.25), vec3<f32>(0.06, 0.065, 0.075), is_asphalt);
        let spec = select(0.08, 0.42, is_asphalt) * pow(ndoth, 36.0) * sun_col;
        let col = albedo * (sky_amb * ao + sun_col * ndotl * 0.65) + spec;
        out.hdr_color = vec4<f32>(col, 1.0);
        out.mat_id = 3u;
        return out;
    }

    // ------------------------------------------------------------------
    // 5. Arterial Boulevards (5) & Collector Streets (6) — Wet Asphalt + Crosswalks
    // ------------------------------------------------------------------
    if (in.bucket_id == 5u || in.bucket_id == 6u) {
        if (in.part_tag == 1u) {
            // Wet asphalt roadbed with lane markings & zebra crosswalks near 125 m intersections!
            let wp = in.world_pos.xz;
            var road_col = vec3<f32>(0.042, 0.046, 0.056);

            // Distance to nearest 125 m grid intersection along X and Z
            let gx = abs(fract((wp.x + 62.5) / 125.0) - 0.5) * 125.0;
            let gz = abs(fract((wp.y + 62.5) / 125.0) - 0.5) * 125.0;

            // Zebra crosswalk bands around intersections (13 m to 17.5 m from intersection center)
            let xwalk_z = step(13.0, gz) * step(gz, 17.5) * step(gx, 10.8) * step(0.45, fract(wp.x * 0.72));
            let xwalk_x = step(13.0, gx) * step(gx, 17.5) * step(gz, 10.8) * step(0.45, fract(wp.y * 0.72));
            let crosswalk = max(xwalk_z, xwalk_x);

            // Crisp dashed white lane dividers
            let lane_dash_z = step(gx, 10.0) * step(18.0, gz)
                * step(0.88, fract(abs(wp.x) / 3.6)) * step(0.45, fract(wp.y * 0.14));
            let lane_dash_x = step(gz, 10.0) * step(18.0, gx)
                * step(0.88, fract(abs(wp.y) / 3.6)) * step(0.45, fract(wp.x * 0.14));
            let paint = max(crosswalk, max(lane_dash_z, lane_dash_x) * 0.75);

            road_col = mix(road_col, vec3<f32>(0.68, 0.66, 0.60), paint);

            // Wet dusk specular sky & sun reflection on asphalt
            let puddle = 0.35 + 0.65 * smoothstep(0.25, 0.8, sin(wp.x * 0.09) * cos(wp.y * 0.11) * 0.5 + 0.5);
            let R = reflect(-V, N);
            let sky_ref = eval_dusk_sky_env(vec3<f32>(R.x, max(R.y, 0.05), R.z), L);
            let wet_spec = pow(ndoth, 52.0) * sun_col * 0.65 * puddle;
            let col = road_col * (sky_amb * 0.9 + sun_col * ndotl * 0.65)
                + sky_ref * (0.06 + 0.24 * fresnel) * puddle * (1.0 - paint * 0.6)
                + wet_spec;

            out.hdr_color = vec4<f32>(col, 1.0);
            out.mat_id = 3u;
            return out;
        }
        // Planted median (part_tag == 2) or granite sidewalk (part_tag == 0)
        let base = select(vec3<f32>(0.21, 0.20, 0.19), vec3<f32>(0.08, 0.17, 0.06), in.part_tag == 2u);
        let col = base * (sky_amb * ao + sun_col * ndotl * 0.68);
        out.hdr_color = vec4<f32>(col, 1.0);
        out.mat_id = 3u;
        return out;
    }

    // ------------------------------------------------------------------
    // 6. Real pcg_botanical_tree Bark (7, 9) & Canopy Foliage (8, 10)
    // ------------------------------------------------------------------
    if (in.bucket_id == 7u || in.bucket_id == 9u) {
        let bark = select(vec3<f32>(0.18, 0.14, 0.10), vec3<f32>(0.26, 0.21, 0.15), in.bucket_id == 9u);
        let col = bark * (sky_amb * ao + sun_col * ndotl * 0.65);
        out.hdr_color = vec4<f32>(col, 1.0);
        out.mat_id = 4u;
        return out;
    }
    if (in.bucket_id == 8u || in.bucket_id == 10u) {
        let is_palm = (in.bucket_id == 10u);
        var leaf = select(vec3<f32>(0.075, 0.21, 0.055), vec3<f32>(0.09, 0.24, 0.065), is_palm);
        // Subtle per-tree autumn/olive hue variation
        let hue_v = fract(f32(in.mat_variant) * 0.29);
        leaf = mix(leaf, vec3<f32>(0.18, 0.22, 0.05), hue_v * 0.32);
        // Wrap diffuse + golden-hour subsurface backlit rim translucency
        let wrap_ndotl = max((dot(N, L) + 0.45) / 1.45, 0.0);
        let backlit = pow(max(dot(-V, L), 0.0), 3.0) * 0.48;
        let col = leaf * (sky_amb * 0.95 * ao + sun_col * (wrap_ndotl * 0.72 + backlit));
        out.hdr_color = vec4<f32>(col, 1.0);
        out.mat_id = 5u;
        return out;
    }

    // ------------------------------------------------------------------
    // 7. Moving Traffic Vehicles (11)
    // ------------------------------------------------------------------
    if (in.bucket_id == 11u) {
        if (in.part_tag == 2u) {
            // Bright warm-white LED headlights
            out.hdr_color = vec4<f32>(vec3<f32>(9.5, 8.6, 6.4), 1.0);
            out.mat_id = 6u;
            return out;
        }
        if (in.part_tag == 3u) {
            // Blazing crimson LED taillights
            out.hdr_color = vec4<f32>(vec3<f32>(8.5, 0.42, 0.18), 1.0);
            out.mat_id = 6u;
            return out;
        }
        var car_paint = vec3<f32>(0.14, 0.16, 0.22);
        let v = in.mat_variant % 5u;
        if (v == 1u) { car_paint = vec3<f32>(0.42, 0.07, 0.07); }
        else if (v == 2u) { car_paint = vec3<f32>(0.48, 0.48, 0.50); }
        else if (v == 3u) { car_paint = vec3<f32>(0.08, 0.18, 0.32); }
        else if (v == 4u) { car_paint = vec3<f32>(0.55, 0.40, 0.08); } // Taxi yellow!
        if (in.part_tag == 1u) { car_paint = vec3<f32>(0.04, 0.05, 0.07); }
        if (in.part_tag == 4u) { car_paint = vec3<f32>(0.02, 0.02, 0.02); }
        let clearcoat = pow(ndoth, 96.0) * sun_col * 0.9;
        let col = car_paint * (sky_amb + sun_col * ndotl * 0.75) + clearcoat;
        out.hdr_color = vec4<f32>(col, 1.0);
        out.mat_id = 6u;
        return out;
    }

    // ------------------------------------------------------------------
    // 8. Urban Streetlights & Traffic Signals (12)
    // ------------------------------------------------------------------
    if (in.part_tag == 2u) {
        out.hdr_color = vec4<f32>(vec3<f32>(8.0, 5.2, 2.0), 1.0);
        out.mat_id = 6u;
        return out;
    }
    let pole_col = vec3<f32>(0.12, 0.13, 0.15) * (sky_amb + sun_col * ndotl * 0.6);
    out.hdr_color = vec4<f32>(pole_col, 1.0);
    out.mat_id = 2u;
    return out;
}
"#;

const TILE_CLASSIFY_WGSL: &str = r#"
struct GpuTileStats {
    tile_counts: array<atomic<u32>, 8>,
};

@group(0) @binding(0) var t_mat_id: texture_2d<u32>;
@group(0) @binding(1) var<storage, read_write> tile_stats: GpuTileStats;

var<workgroup> wg_mat_mask: atomic<u32>;

@compute @workgroup_size(8, 8, 1)
fn cs_classify_tiles_8x8(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    if (lidx == 0u) {
        atomicStore(&wg_mat_mask, 0u);
    }
    workgroupBarrier();

    let dims = textureDimensions(t_mat_id);
    if (gid.x < dims.x && gid.y < dims.y) {
        let mid = textureLoad(t_mat_id, vec2<i32>(i32(gid.x), i32(gid.y)), 0).r;
        let clamped = min(mid, 7u);
        atomicOr(&wg_mat_mask, 1u << clamped);
    }
    workgroupBarrier();

    if (lidx == 0u) {
        let mask = atomicLoad(&wg_mat_mask);
        for (var m = 0u; m < 8u; m = m + 1u) {
            if ((mask & (1u << m)) != 0u) {
                atomicAdd(&tile_stats.tile_counts[m], 1u);
            }
        }
    }
}
"#;

const POST_RESOLVE_WGSL: &str = r#"
struct GpuSceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    water_dual_rest: vec4<f32>,
    screen_params: vec4<f32>,
};

struct GpuMegaLight {
    pos_radius: vec4<f32>,
    color_intensity: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_scene: GpuSceneUniforms;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_mat_id: texture_2d<u32>;
@group(0) @binding(3) var t_depth: texture_depth_2d;
@group(0) @binding(4) var<storage, read> megalights: array<GpuMegaLight>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn eval_dusk_sky(dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, -0.1, 1.0);
    let zenith = vec3<f32>(0.028, 0.052, 0.145);
    let mid_sky = vec3<f32>(0.22, 0.15, 0.31);
    let horizon_warm = vec3<f32>(1.25, 0.50, 0.21);
    var col = mix(horizon_warm, mid_sky, smoothstep(-0.02, 0.22, up));
    col = mix(col, zenith, smoothstep(0.16, 0.72, up));

    // Mie forward scatter + golden-hour sun disk
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    col = col + vec3<f32>(1.9, 0.82, 0.30) * pow(sun_dot, 8.0) * 0.55;
    col = col + vec3<f32>(4.5, 2.2, 0.85) * pow(sun_dot, 64.0) * 0.85;
    let disk = smoothstep(0.9991, 0.9997, sun_dot);
    col = col + vec3<f32>(12.0, 6.5, 2.8) * disk;

    // High-altitude twilight cirrus streaks
    let cloud_uv = dir.xz / max(up + 0.18, 0.18);
    let wisp = sin(cloud_uv.x * 2.1 + cloud_uv.y * 0.9) * cos(cloud_uv.y * 3.4 - cloud_uv.x * 1.2);
    let cloud = smoothstep(0.25, 0.85, wisp) * smoothstep(0.02, 0.25, up) * smoothstep(0.65, 0.18, up);
    col = mix(col, vec3<f32>(1.15, 0.52, 0.34), cloud * 0.24);
    return col;
}

fn reconstruct_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let wp = u_scene.inv_view_proj * ndc;
    return wp.xyz / wp.w;
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_resolve(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(i32(u_scene.screen_params.x), i32(u_scene.screen_params.y));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));

    let mat_id = textureLoad(t_mat_id, px, 0).r;
    let depth = textureLoad(t_depth, px, 0);
    let sun_dir = normalize(u_scene.sun_dir_intensity.xyz);

    var hdr = vec3<f32>(0.0);
    if (mat_id == 0u || depth >= 0.99999) {
        let wp = reconstruct_world(in.uv, 0.99);
        let ray_dir = normalize(wp - u_scene.camera_pos_time.xyz);
        hdr = eval_dusk_sky(ray_dir, sun_dir);
    } else {
        hdr = textureLoad(t_hdr, px, 0).rgb;
        let wp = reconstruct_world(in.uv, depth);
        let view_vec = wp - u_scene.camera_pos_time.xyz;
        let dist = length(view_vec);
        let ray_dir = view_vec / max(dist, 0.001);

        // MegaLights dynamic illumination (streetlights + traffic headlights/taillights)
        let light_count = u32(u_scene.screen_params.z);
        var mega_accum = vec3<f32>(0.0);
        if (mat_id != 6u && dist < 1100.0) {
            for (var li = 0u; li < light_count; li = li + 1u) {
                let ml = megalights[li];
                let dvec = ml.pos_radius.xyz - wp;
                let d2 = dot(dvec, dvec);
                let r = ml.pos_radius.w;
                if (d2 < r * r) {
                    let d = sqrt(d2);
                    let atten = pow(max(1.0 - d / r, 0.0), 2.0);
                    // Boost wet asphalt road reflections of streetlights & headlights
                    let surface_boost = select(0.45, 1.45, mat_id == 3u);
                    mega_accum = mega_accum + ml.color_intensity.rgb * (ml.color_intensity.w * atten * surface_boost);
                }
            }
        }
        hdr = hdr + mega_accum;

        // Atmospheric aerial perspective haze (warm golden-violet dusk depth layering)
        let fog_density = 0.00052;
        let height_falloff = exp(-max(wp.y, 0.0) * 0.0045);
        let fog_factor = clamp(1.0 - exp(-dist * fog_density * (0.42 + 0.58 * height_falloff)), 0.0, 0.82);
        let sun_scatter = pow(max(dot(ray_dir, sun_dir), 0.0), 5.0);
        let fog_color = mix(vec3<f32>(0.24, 0.19, 0.30), vec3<f32>(0.92, 0.45, 0.25), sun_scatter * 0.72);
        hdr = mix(hdr, fog_color, fog_factor);
    }

    // Soft 9-tap HDR emissive bloom halo around lit windows, headlights, streetlights
    var bloom = vec3<f32>(0.0);
    let offsets = array<vec2<i32>, 8>(
        vec2<i32>( 3,  0), vec2<i32>(-3,  0), vec2<i32>( 0,  3), vec2<i32>( 0, -3),
        vec2<i32>( 5,  5), vec2<i32>(-5,  5), vec2<i32>( 5, -5), vec2<i32>(-5, -5)
    );
    for (var i = 0u; i < 8u; i = i + 1u) {
        let spx = clamp(px + offsets[i], vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
        let sc = textureLoad(t_hdr, spx, 0).rgb;
        bloom = bloom + max(sc - vec3<f32>(1.15), vec3<f32>(0.0));
    }
    hdr = hdr + bloom * 0.032;

    // Subtle cinematic vignette + ACES filmic tonemap + sRGB encode
    let vig_uv = in.uv * 2.0 - vec2<f32>(1.0);
    let vig = 1.0 - dot(vig_uv, vig_uv) * 0.18;
    let mapped = aces_filmic(hdr * 0.96 * vig);
    let srgb = pow(mapped, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(srgb, 1.0);
}
"#;

// ============================================================================
// Camera, MegaLights Selection & Image Verification Helpers
// ============================================================================

struct CameraSpec {
    eye: Vec3,
    target: Vec3,
    fov_y_deg: f32,
    sun_dir: Vec3,
}

impl CameraSpec {
    #[allow(deprecated)]
    fn view_proj(&self) -> Mat4 {
        let view = Mat4::look_at_rh(self.eye, self.target, Vec3::Y);
        let proj = Mat4::perspective_rh(
            self.fov_y_deg.to_radians(),
            WIDTH as f32 / HEIGHT as f32,
            0.5,
            4500.0,
        );
        proj * view
    }
}

fn select_nearest_megalights(
    instances: &[GpuPackedInstance],
    camera_eye: Vec3,
    camera_target: Vec3,
) -> Vec<GpuMegaLight> {
    let focus = camera_eye.lerp(camera_target, 0.35);
    let mut candidates: Vec<(f32, GpuMegaLight)> = Vec::with_capacity(1024);

    for inst in instances {
        let proto = inst.prototype_id();
        if proto != PROTO_FURNITURE_STREETLIGHT && proto != PROTO_TRAFFIC_LANE_ANCHOR {
            continue;
        }
        let pos = Vec3::new(inst.row0[3], inst.row1[3], inst.row2[3]);
        let d2 = (pos - focus).length_squared();
        if d2 > 650.0 * 650.0 {
            continue;
        }
        if proto == PROTO_FURNITURE_STREETLIGHT {
            candidates.push((
                d2,
                GpuMegaLight {
                    pos_radius: [pos.x, pos.y + 7.6, pos.z, 26.0],
                    color_intensity: [1.0, 0.66, 0.28, 1.55],
                },
            ));
        } else {
            // Vehicle headlight + taillight warm/red accent
            let is_red = (inst.meta[1] & 1) == 1;
            let color = if is_red {
                [1.0, 0.14, 0.08, 1.25]
            } else {
                [1.0, 0.90, 0.70, 1.35]
            };
            candidates.push((
                d2 * 0.7,
                GpuMegaLight {
                    pos_radius: [pos.x, pos.y + 1.0, pos.z, 19.0],
                    color_intensity: color,
                },
            ));
        }
    }

    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<GpuMegaLight> = candidates
        .into_iter()
        .take(MAX_MEGALIGHTS)
        .map(|(_, l)| l)
        .collect();
    if out.is_empty() {
        out.push(GpuMegaLight {
            pos_radius: [focus.x, 8.0, focus.z, 30.0],
            color_intensity: [1.0, 0.68, 0.32, 1.4],
        });
    }
    out
}

struct ImageStats {
    mean_luma: f32,
    std_luma: f32,
    non_black_pct: f32,
}

fn readback_and_save_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    out_path: &Path,
) -> Result<ImageStats, Box<dyn std::error::Error>> {
    let bytes_per_pixel = 4u32;
    let unpadded_row = WIDTH * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_row = unpadded_row.div_ceil(align) * align;
    let buf_size = u64::from(padded_row) * u64::from(HEIGHT);

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("city_sample_1080p_readback"),
        size: buf_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("city_sample_png_readback"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(HEIGHT),
            },
        },
        wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;

    let mapped = slice.get_mapped_range()?;
    let mut pixels = vec![0u8; (WIDTH * HEIGHT * 4) as usize];
    for y in 0..HEIGHT as usize {
        let src_off = y * padded_row as usize;
        let dst_off = y * unpadded_row as usize;
        pixels[dst_off..dst_off + unpadded_row as usize]
            .copy_from_slice(&mapped[src_off..src_off + unpadded_row as usize]);
    }
    drop(mapped);
    readback.unmap();

    // Verify non-blank pixel variance before saving!
    let pixel_count = (WIDTH * HEIGHT) as f64;
    let mut sum_luma = 0.0_f64;
    let mut sum_luma2 = 0.0_f64;
    let mut non_black = 0u64;
    for chunk in pixels.chunks_exact(4) {
        let r = f64::from(chunk[0]) / 255.0;
        let g = f64::from(chunk[1]) / 255.0;
        let b = f64::from(chunk[2]) / 255.0;
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum_luma += luma;
        sum_luma2 += luma * luma;
        if luma > 0.02 {
            non_black += 1;
        }
    }
    let mean = sum_luma / pixel_count;
    let var = (sum_luma2 / pixel_count - mean * mean).max(0.0);
    let stats = ImageStats {
        mean_luma: mean as f32,
        std_luma: var.sqrt() as f32,
        non_black_pct: (non_black as f64 / pixel_count * 100.0) as f32,
    };
    assert!(
        stats.std_luma > 0.05 && stats.non_black_pct > 50.0,
        "Rendered frame {} failed non-blank check: mean_luma={:.3}, std_luma={:.3}, non_black={:.1}%",
        out_path.display(),
        stats.mean_luma,
        stats.std_luma,
        stats.non_black_pct
    );

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let img = image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels)
        .ok_or("failed to build 1920x1080 RgbaImage")?;
    img.save(out_path)?;
    Ok(stats)
}

fn readback_pod<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
) -> Result<T, Box<dyn std::error::Error>> {
    let size = size_of::<T>() as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("telemetry_readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("telemetry_copy"),
    });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    queue.submit([enc.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    let bytes = slice.get_mapped_range()?;
    let val: T = *bytemuck::from_bytes(&bytes);
    drop(bytes);
    staging.unmap();
    Ok(val)
}

// ============================================================================
// Main Live Metal 1080p Showcase & Telemetry Benchmark
// ============================================================================

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("==========================================================================");
    println!("  fp-engine Live Apple Silicon Metal 1080p City Sample Showcase");
    println!("==========================================================================");

    // 1. Cook the full 4 km x 4 km metropolis
    let cook_t0 = Instant::now();
    let world = MetropolisWorld::generate(MetropolisConfig::city_sample_4km());
    let cook_ms = cook_t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[Cook] 4 km x 4 km Metropolis cooked in {:.2} ms | {} buildings | {} packed instances | digest 0x{:016x}",
        cook_ms,
        world.buildings.len(),
        world.packed_instances.len(),
        world.digest
    );

    // 2. Generate real photorealistic botanical street & coastal palm trees
    let tree_t0 = Instant::now();
    let oak = BotanicalTreeGenerator::generate_preset(TreeSpeciesPreset::UrbanStreetOak, 42);
    let palm = BotanicalTreeGenerator::generate_preset(TreeSpeciesPreset::CoastalPalm, 77);
    let tree_ms = tree_t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[Botanical PCG] UrbanStreetOak ({} bark tris, {} canopy tris) + CoastalPalm ({} bark tris, {} canopy tris) in {:.2} ms",
        oak.stats.bark_triangle_count,
        oak.stats.canopy_triangle_count,
        palm.stats.bark_triangle_count,
        palm.stats.canopy_triangle_count,
        tree_ms
    );

    // 3. Build prototype geometry & compress into Nanite PackedClusterPool (Full12B)
    let (vertices, indices, bucket_ranges, water_range) = build_all_prototype_meshes(
        &oak.bark_mesh,
        &oak.canopy_mesh,
        &palm.bark_mesh,
        &palm.canopy_mesh,
    );
    let (cluster_pool, compressed_pool_bytes, uncompressed_pool_bytes) =
        pack_prototypes_into_nanite_pool(&vertices, &indices);
    println!(
        "[Nanite Codec] {} clusters packed: {:.2} KiB compressed vs {:.2} KiB uncompressed ({:.2}x reduction)",
        cluster_pool.headers.len(),
        compressed_pool_bytes as f64 / 1024.0,
        uncompressed_pool_bytes as f64 / 1024.0,
        uncompressed_pool_bytes as f64 / compressed_pool_bytes.max(1) as f64
    );

    // 4. Convert all 96,124 MetropolisPackedInstance -> 64-byte GpuPackedInstance
    //    and index moving traffic vehicles for DirtyInstanceDeltaUploader
    let mut gpu_instances: Vec<GpuPackedInstance> =
        Vec::with_capacity(world.packed_instances.len() + 64);
    let mut traffic_slots: Vec<(usize, Vec3, f32, f32)> = Vec::new();
    for inst in &world.packed_instances {
        let idx = gpu_instances.len();
        let mut gi = GpuPackedInstance {
            row0: inst.row0,
            row1: inst.row1,
            row2: inst.row2,
            meta: inst.meta,
        };
        // Promote waterfront plaza trees (z > 1250) to CoastalPalm for scenic coastal silhouette!
        if (gi.meta[0] >= PROTO_TREE_LONDON_PLANE && gi.meta[0] <= PROTO_TREE_GINKGO)
            && gi.row2[3] > 1240.0
        {
            gi.meta[0] = PROTO_TREE_ZELKOVA;
        }
        if gi.meta[0] == PROTO_TRAFFIC_LANE_ANCHOR {
            let yaw = gi.row0[2].atan2(gi.row0[0]);
            let speed = 9.0 + ((idx % 7) as f32) * 1.8;
            traffic_slots.push((
                idx,
                Vec3::new(gi.row0[3], gi.row1[3], gi.row2[3]),
                yaw,
                speed,
            ));
        }
        gpu_instances.push(gi);
    }

    // Add coastal palm promenade row along the waterfront seawall (z = 2004 m)
    for i in 0..48 {
        let x = -580.0 + i as f32 * 24.5;
        let yaw = (i as f32 * 1.37) % TAU;
        let (s, c) = yaw.sin_cos();
        let sc = 1.05 + (i % 3) as f32 * 0.12;
        gpu_instances.push(GpuPackedInstance {
            row0: [c * sc, 0.0, s * sc, x],
            row1: [0.0, sc, 0.0, 0.35],
            row2: [-s * sc, 0.0, c * sc, 2004.0],
            meta: [PROTO_TREE_ZELKOVA, (i as u32) & 7, 1, 0],
        });
    }

    let mut delta_uploader = DirtyInstanceDeltaUploader::new(gpu_instances);

    // 5. Initialize Houdini Dual-Rest waterfront advection state
    let dual_rest_cfg = DualRestAdvectConfig {
        dims: [8, 4, 8],
        grid_origin: [-200.0, -1.0, 2010.0],
        voxel_size: 4.0,
        cycle_period: 3.0,
        curl_strength: 0.42,
        curl_frequency: 1.8,
        narrow_band_width_m: 1.0,
    };
    let mut dual_rest_grid = init_dual_rest_grid(&dual_rest_cfg);
    let cell_count =
        (dual_rest_cfg.dims[0] * dual_rest_cfg.dims[1] * dual_rest_cfg.dims[2]) as usize;
    let water_vel = vec![[1.2_f32, 0.0, -0.65, 0.0]; cell_count];
    let water_phi = vec![0.0_f32; cell_count];

    // 6. Initialize live Apple Silicon Metal wgpu 30 device
    let gpu = WgpuRenderDevice::new_or_fallback();
    let adapter_summary = gpu.adapter_summary().to_string();
    let device = gpu
        .device()
        .ok_or("No hardware GPU available; live Metal device required")?;
    let queue = gpu.queue().ok_or("No hardware GPU queue available")?;
    println!("[GPU] Live Hardware Adapter: {adapter_summary}");

    // 7. Allocate GPU buffers & track exact VRAM bytes
    let mut vram_bytes: u64 = 0;

    let packed_instances_size = (delta_uploader.len() * size_of::<GpuPackedInstance>()) as u64;
    let packed_instances_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("city_packed_instances"),
        size: packed_instances_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let initial_flush = delta_uploader.flush_to_gpu(queue, &packed_instances_buf);
    vram_bytes += packed_instances_size;

    // Upload real Nanite compressed PackedClusterPool to GPU VRAM
    let codec_headers_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nanite_codec_headers"),
        contents: bytemuck::cast_slice(&cluster_pool.headers),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let codec_verts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nanite_codec_vertices"),
        contents: bytemuck::cast_slice(&cluster_pool.vertex_words),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let codec_indices_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nanite_codec_indices"),
        contents: bytemuck::cast_slice(&cluster_pool.index_words),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let nanite_pool_vram_bytes =
        codec_headers_buf.size() + codec_verts_buf.size() + codec_indices_buf.size();
    vram_bytes += nanite_pool_vram_bytes;

    // Prototype raster vertex + index buffers
    let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("city_proto_vertices"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("city_proto_indices"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    vram_bytes += vertex_buf.size() + index_buf.size();

    let proto_cull_table = build_proto_cull_table(&world);
    let proto_cull_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("city_proto_cull_info"),
        contents: bytemuck::cast_slice(&proto_cull_table),
        usage: wgpu::BufferUsages::STORAGE,
    });
    vram_bytes += proto_cull_buf.size();

    let indirect_template: Vec<DrawIndexedIndirectArgs> = bucket_ranges
        .iter()
        .map(|r| DrawIndexedIndirectArgs {
            index_count: r.index_count,
            instance_count: 0,
            first_index: r.first_index,
            base_vertex: 0,
            first_instance: 0,
        })
        .collect();
    let indirect_template_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("city_indirect_template"),
        contents: bytemuck::cast_slice(&indirect_template),
        usage: wgpu::BufferUsages::COPY_SRC,
    });
    let indirect_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("city_indirect_args"),
        size: indirect_template_buf.size(),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let visible_indices_size =
        (BUCKET_COUNT as u64) * u64::from(MAX_INSTANCES_PER_BUCKET) * (size_of::<u32>() as u64);
    let visible_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("city_visible_indices"),
        size: visible_indices_size,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let cull_stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("city_cull_stats"),
        size: size_of::<GpuCullStats>() as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let tile_stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("city_tile_stats"),
        size: size_of::<GpuTileStats>() as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let cull_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("city_cull_uniforms"),
        size: size_of::<GpuCullUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let scene_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("city_scene_uniforms"),
        size: size_of::<GpuSceneUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let megalights_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("city_megalights"),
        size: (MAX_MEGALIGHTS * size_of::<GpuMegaLight>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    vram_bytes += indirect_template_buf.size()
        + indirect_args_buf.size()
        + visible_indices_buf.size()
        + cull_stats_buf.size()
        + tile_stats_buf.size()
        + cull_uniform_buf.size()
        + scene_uniform_buf.size()
        + megalights_buf.size();

    // 8. Allocate 1920x1080 render targets (HDR Rgba16Float + MatID R32Uint + Depth32Float + Resolve Rgba8Unorm)
    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("city_hdr_1080p"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let mat_id_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("city_visbuf_mat_id_1080p"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("city_depth_1080p"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let resolve_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("city_resolve_1080p"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });

    let rt_vram_bytes: u64 = u64::from(WIDTH) * u64::from(HEIGHT) * (8 + 4 + 4 + 4);
    vram_bytes += rt_vram_bytes;

    let hdr_view = hdr_tex.create_view(&Default::default());
    let mat_id_view = mat_id_tex.create_view(&Default::default());
    let depth_view = depth_tex.create_view(&Default::default());
    let resolve_view = resolve_tex.create_view(&Default::default());

    // 9. Compile WGSL shaders & create Metal compute + render pipelines
    let cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("city_cull_wgsl"),
        source: wgpu::ShaderSource::Wgsl(CULL_COMPUTE_WGSL.into()),
    });
    let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("city_cull_pipeline"),
        layout: None,
        module: &cull_shader,
        entry_point: Some("cs_cull_and_compact"),
        compilation_options: Default::default(),
        cache: None,
    });
    let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("city_cull_bg"),
        layout: &cull_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: cull_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: packed_instances_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: proto_cull_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: indirect_args_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: visible_indices_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: cull_stats_buf.as_entire_binding(),
            },
        ],
    });

    let scene_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("city_scene_raster_wgsl"),
        source: wgpu::ShaderSource::Wgsl(SCENE_RASTER_WGSL.into()),
    });
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<CityVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32,
                offset: 12,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 16,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32,
                offset: 28,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 32,
                shader_location: 4,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 40,
                shader_location: 5,
            },
        ],
    };
    let scene_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("city_scene_raster_pipeline"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &scene_shader,
            entry_point: Some("vs_instanced"),
            buffers: &[Some(vertex_layout)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &scene_shader,
            entry_point: Some("fs_main"),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R32Uint,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None, // Keep open-surface botanical leaf-spray cards double-sided
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("city_scene_bg"),
        layout: &scene_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: packed_instances_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: visible_indices_buf.as_entire_binding(),
            },
        ],
    });

    let tile_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("city_tile_classify_wgsl"),
        source: wgpu::ShaderSource::Wgsl(TILE_CLASSIFY_WGSL.into()),
    });
    let tile_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("city_tile_classify_pipeline"),
        layout: None,
        module: &tile_shader,
        entry_point: Some("cs_classify_tiles_8x8"),
        compilation_options: Default::default(),
        cache: None,
    });
    let tile_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("city_tile_bg"),
        layout: &tile_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&mat_id_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: tile_stats_buf.as_entire_binding(),
            },
        ],
    });

    let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("city_post_resolve_wgsl"),
        source: wgpu::ShaderSource::Wgsl(POST_RESOLVE_WGSL.into()),
    });
    let post_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("city_post_resolve_pipeline"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &post_shader,
            entry_point: Some("vs_fullscreen"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &post_shader,
            entry_point: Some("fs_resolve"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let post_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("city_post_bg"),
        layout: &post_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&mat_id_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: megalights_buf.as_entire_binding(),
            },
        ],
    });

    // Helper closure to execute a single complete 1080p Metal GPU frame
    let render_frame = |cam: &CameraSpec,
                        sim_time: f32,
                        weight_a: f32,
                        weight_b: f32,
                        uploader: &mut DirtyInstanceDeltaUploader|
     -> Result<(f64, usize, f32), Box<dyn std::error::Error>> {
        let t_frame = Instant::now();

        // Animate a moving subset of city traffic vehicles and flush ONLY dirty delta ranges!
        let mut animated = 0usize;
        for &(slot_idx, base_pos, yaw, speed) in traffic_slots.iter().take(256) {
            let dir = Vec3::new(yaw.sin(), 0.0, yaw.cos());
            let travel = ((sim_time * speed) % 90.0) - 45.0;
            let new_pos = base_pos + dir * travel;
            let model = Mat4::from_translation(new_pos) * Mat4::from_rotation_y(yaw);
            if uploader.mark_transform_dirty(slot_idx, model) {
                animated += 1;
            }
        }
        let delta_receipt = uploader.flush_to_gpu(queue, &packed_instances_buf);
        let _ = animated;

        let view_proj = cam.view_proj();
        let inv_view_proj = view_proj.inverse();
        let frustum = Frustum::from_view_projection(&view_proj);
        let mut frustum_planes = [[0.0_f32; 4]; 6];
        for (i, p) in frustum.planes.iter().enumerate() {
            frustum_planes[i] = [p.normal.x, p.normal.y, p.normal.z, p.distance];
        }

        let cull_u = GpuCullUniforms {
            frustum_planes,
            camera_pos_count: [cam.eye.x, cam.eye.y, cam.eye.z, uploader.len() as f32],
            params: [
                uploader.len() as u32,
                proto_cull_table.len() as u32,
                MAX_INSTANCES_PER_BUCKET,
                0,
            ],
        };
        queue.write_buffer(&cull_uniform_buf, 0, bytemuck::bytes_of(&cull_u));

        let lights = select_nearest_megalights(uploader.instances(), cam.eye, cam.target);
        queue.write_buffer(&megalights_buf, 0, bytemuck::cast_slice(&lights));

        let scene_u = GpuSceneUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            camera_pos_time: [cam.eye.x, cam.eye.y, cam.eye.z, sim_time],
            sun_dir_intensity: [cam.sun_dir.x, cam.sun_dir.y, cam.sun_dir.z, 1.35],
            water_dual_rest: [
                weight_a,
                weight_b,
                sim_time % dual_rest_cfg.cycle_period,
                (sim_time + dual_rest_cfg.cycle_period * 0.5) % dual_rest_cfg.cycle_period,
            ],
            screen_params: [
                WIDTH as f32,
                HEIGHT as f32,
                lights.len() as f32,
                MAX_INSTANCES_PER_BUCKET as f32,
            ],
        };
        queue.write_buffer(&scene_uniform_buf, 0, bytemuck::bytes_of(&scene_u));

        // Single-encoder GPU-driven frame execution
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("city_sample_1080p_frame"),
        });

        // Reset indirect draw instance counts & atomic telemetry on GPU
        encoder.copy_buffer_to_buffer(
            &indirect_template_buf,
            0,
            &indirect_args_buf,
            0,
            indirect_template_buf.size(),
        );
        encoder.clear_buffer(&cull_stats_buf, 0, None);
        encoder.clear_buffer(&tile_stats_buf, 0, None);

        // Compute Pass 1: GPU frustum culling & indirect instance compaction
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_cull_and_compact"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&cull_pipeline);
            cpass.set_bind_group(0, &cull_bg, &[]);
            let groups = (uploader.len() as u32).div_ceil(64);
            cpass.dispatch_workgroups(groups, 1, 1);
        }

        // Render Pass 1: 1920x1080 Hardware Depth-Tested Instanced Rasterization
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("city_1080p_hdr_visbuf"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &mat_id_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&scene_pipeline);
            rpass.set_bind_group(0, &scene_bg, &[]);
            rpass.set_vertex_buffer(0, vertex_buf.slice(..));
            rpass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint32);

            // Draw Houdini Dual-Rest Waterfront Bay + Seawall + Foundation
            rpass.draw_indexed(
                water_range.first_index..(water_range.first_index + water_range.index_count),
                0,
                0..1,
            );

            // Draw all 13 GPU-culled instanced city buckets via indirect args
            let stride = size_of::<DrawIndexedIndirectArgs>() as u64;
            for b in 0..BUCKET_COUNT {
                rpass.draw_indexed_indirect(&indirect_args_buf, (b as u64) * stride);
            }
        }

        // Compute Pass 2: 8x8 VisBuffer Material Tile Classifier (240x135 = 32,400 tiles)
        {
            let mut tpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_classify_tiles_8x8"),
                timestamp_writes: None,
            });
            tpass.set_pipeline(&tile_pipeline);
            tpass.set_bind_group(0, &tile_bg, &[]);
            tpass.dispatch_workgroups(TILES_X, TILES_Y, 1);
        }

        // Render Pass 2: Dusk Sky + MegaLights + Aerial Haze + HDR Bloom + ACES Tonemap
        {
            let mut ppass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("city_1080p_aces_resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &resolve_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            ppass.set_pipeline(&post_pipeline);
            ppass.set_bind_group(0, &post_bg, &[]);
            ppass.draw(0..3, 0..1);
        }

        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let elapsed_ms = t_frame.elapsed().as_secs_f64() * 1000.0;
        Ok((
            elapsed_ms,
            delta_receipt.bytes_uploaded,
            delta_receipt.bandwidth_saved_ratio,
        ))
    };

    // Define our two iconic 1080p showcase cameras
    let cam_dusk_waterfront = CameraSpec {
        eye: Vec3::new(-185.0, 52.0, 2240.0),
        target: Vec3::new(15.0, 58.0, 720.0),
        fov_y_deg: 44.0,
        sun_dir: Vec3::new(0.42, 0.145, -0.896).normalize(),
    };

    let cam_boulevard = CameraSpec {
        eye: Vec3::new(4.2, 8.8, 430.0),
        target: Vec3::new(-3.5, 32.0, -240.0),
        fov_y_deg: 50.0,
        sun_dir: Vec3::new(-0.34, 0.16, -0.926).normalize(),
    };

    // 10. Warmup (5 frames) + Measured Benchmark Loop (30 frames) at 1920x1080 on live Metal!
    let mut sim_time = 0.0_f32;
    let dt = 1.0_f32 / 60.0;
    let mut frame_times_ms: Vec<f64> = Vec::with_capacity(MEASURED_FRAMES);
    let mut last_delta_bytes = 0usize;
    let mut last_bw_saved = 0.0_f32;

    for i in 0..(WARMUP_FRAMES + MEASURED_FRAMES) {
        let next_time = sim_time + dt;
        let (next_grid, _next_vel) = cpu_dual_rest_advect(
            &dual_rest_cfg,
            &dual_rest_grid,
            &water_vel,
            &water_phi,
            dt,
            sim_time,
            next_time,
        );
        dual_rest_grid = next_grid;
        let wa = dual_rest_grid[0].rest_a_weight[3];
        let wb = dual_rest_grid[0].rest_b_weight[3];
        sim_time = next_time;

        let (ms, delta_b, bw_saved) =
            render_frame(&cam_dusk_waterfront, sim_time, wa, wb, &mut delta_uploader)?;
        if i >= WARMUP_FRAMES {
            frame_times_ms.push(ms);
            last_delta_bytes = delta_b;
            last_bw_saved = bw_saved;
        }
    }

    // Readback GPU telemetry & save Render 1 (Waterfront & Downtown Dusk Skyline)
    let dusk_cull_stats: GpuCullStats = readback_pod(device, queue, &cull_stats_buf)?;
    let dusk_tile_stats: GpuTileStats = readback_pod(device, queue, &tile_stats_buf)?;

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .ok_or("cannot locate workspace root")?
        .to_path_buf();
    let renders_dir = repo_root.join("docs/ports/nanite-houdini-architecture/renders");
    let dusk_png = renders_dir.join("city_sample_dusk_1080p.png");
    let dusk_img_stats = readback_and_save_png(device, queue, &resolve_tex, &dusk_png)?;

    // Render & save Render 2 (Downtown Arterial Boulevard Canyon)
    let (blvd_ms, _, _) = render_frame(
        &cam_boulevard,
        sim_time + dt,
        dual_rest_grid[0].rest_a_weight[3],
        dual_rest_grid[0].rest_b_weight[3],
        &mut delta_uploader,
    )?;
    let blvd_cull_stats: GpuCullStats = readback_pod(device, queue, &cull_stats_buf)?;
    let blvd_tile_stats: GpuTileStats = readback_pod(device, queue, &tile_stats_buf)?;
    let blvd_png = renders_dir.join("city_sample_boulevard_1080p.png");
    let blvd_img_stats = readback_and_save_png(device, queue, &resolve_tex, &blvd_png)?;

    // Compute exact frame time statistics
    frame_times_ms.sort_by(|a, b| a.total_cmp(b));
    let min_ms = frame_times_ms[0];
    let median_ms = frame_times_ms[frame_times_ms.len() / 2];
    let mean_ms = frame_times_ms.iter().sum::<f64>() / frame_times_ms.len() as f64;
    let p99_idx = ((frame_times_ms.len() as f64 * 0.99).ceil() as usize)
        .saturating_sub(1)
        .min(frame_times_ms.len() - 1);
    let p99_ms = frame_times_ms[p99_idx];
    let median_fps = 1000.0 / median_ms;
    let mean_fps = 1000.0 / mean_ms;
    let total_vram_mb = vram_bytes as f64 / (1024.0 * 1024.0);

    // Silence unused-binding warning for codec buffers kept alive for VRAM proof
    let _ = (
        initial_flush.bytes_uploaded,
        &codec_headers_buf,
        &codec_verts_buf,
        &codec_indices_buf,
        PI,
    );

    println!("--------------------------------------------------------------------------");
    println!(
        "[Metal 1080p Telemetry] Median: {:.2} ms ({:.1} FPS) | Mean: {:.2} ms ({:.1} FPS) | Min: {:.2} ms | P99: {:.2} ms",
        median_ms, median_fps, mean_ms, mean_fps, min_ms, p99_ms
    );
    println!(
        "[Metal VRAM] Total Live GPU Allocated: {:.2} MiB (Packed Instances: {:.2} MiB | Nanite Codec Pool: {:.2} KiB | 1080p Targets: {:.2} MiB)",
        total_vram_mb,
        packed_instances_size as f64 / (1024.0 * 1024.0),
        nanite_pool_vram_bytes as f64 / 1024.0,
        rt_vram_bytes as f64 / (1024.0 * 1024.0),
    );
    println!(
        "[Delta Upload] Moving Traffic Frame Delta: {} B ({:.2}% bandwidth saved vs full re-upload)",
        last_delta_bytes,
        last_bw_saved * 100.0
    );
    println!(
        "[View 1: Dusk Skyline] Visible: {} inst ({} bldgs, {} trees, {} traffic, {} lights) | SW/HW clusters: {}/{} | Virtual Tris: {:.2}B | Img mean_luma={:.3} std={:.3}",
        dusk_cull_stats.visible_instances,
        dusk_cull_stats.visible_buildings,
        dusk_cull_stats.visible_trees,
        dusk_cull_stats.visible_traffic,
        dusk_cull_stats.visible_streetlights,
        dusk_cull_stats.sw_raster_clusters,
        dusk_cull_stats.hw_raster_clusters,
        f64::from(dusk_cull_stats.virtual_triangles_k) / 1_000_000.0,
        dusk_img_stats.mean_luma,
        dusk_img_stats.std_luma
    );
    println!(
        "[View 2: Boulevard]    Visible: {} inst ({} bldgs, {} trees, {} traffic, {} lights) | Frame: {:.2} ms | Img mean_luma={:.3} std={:.3}",
        blvd_cull_stats.visible_instances,
        blvd_cull_stats.visible_buildings,
        blvd_cull_stats.visible_trees,
        blvd_cull_stats.visible_traffic,
        blvd_cull_stats.visible_streetlights,
        blvd_ms,
        blvd_img_stats.mean_luma,
        blvd_img_stats.std_luma
    );
    println!("Saved 1080p PNGs:");
    println!("  - {}", dusk_png.display());
    println!("  - {}", blvd_png.display());

    // 11. Write live GPU telemetry proof report
    let report_path =
        repo_root.join("docs/ports/nanite-houdini-architecture/04_live_metal_1080p_proof.md");
    let report = format!(
        "# Live Apple Silicon Metal 1080p City Sample Proof & GPU Telemetry Receipt\n\n\
**Executable:** [city_sample_live.rs](file://{repo}/crates/foreplay-render/examples/city_sample_live.rs) (`MPL-2.0`, zero `unsafe`, zero `todo!()`)  \n\
**Command:** `cargo run --release -p foreplay-render --example city_sample_live`  \n\
**Hardware Adapter:** `{adapter}`  \n\
**Resolution:** `1920 × 1080` (`1080p`, `2,073,600` pixels, `240 × 135 = 32,400` 8×8 VisBuffer material tiles)\n\n\
---\n\n\
## 1. Live Measured Apple Metal 1080p Benchmark (`5` Warmup + `30` Synchronized Frames)\n\n\
| Metric | Measured Live Value | Notes |\n\
| :--- | ---: | :--- |\n\
| **4 km × 4 km Metropolis Cook Time** | **`{cook_ms:.2} ms`** | `MetropolisConfig::city_sample_4km()` (`{bldgs}` buildings, `{insts}` packed roots) |\n\
| **Botanical PCG Tree Synthesis** | **`{tree_ms:.2} ms`** | Real `UrbanStreetOak` (`{oak_tris}` tris) + `CoastalPalm` (`{palm_tris}` tris) |\n\
| **Median 1080p Frame Time** | **`{median_ms:.2} ms`** (**`{median_fps:.1} FPS`**) | Full GPU cull + 1080p HDR/VisBuf raster + 8×8 tile classify + MegaLights/ACES |\n\
| **Mean 1080p Frame Time** | **`{mean_ms:.2} ms`** (**`{mean_fps:.1} FPS`**) | Synchronized per-frame wall-clock GPU completion (`PollType::wait_indefinitely`) |\n\
| **Min / P99 1080p Frame Time** | **`{min_ms:.2} ms` / `{p99_ms:.2} ms`** | Zero mid-frame CPU readback stalls |\n\
| **Total Live GPU VRAM Allocated** | **`{vram_mb:.2} MiB`** | Packed instances (`{inst_mb:.2} MiB`), 1080p targets (`{rt_mb:.2} MiB`), Nanite codec pool (`{pool_kb:.1} KiB`) |\n\
| **Nanite `PackedClusterPool` Codec** | **`{codec_ratio:.2}×` smaller** | `{clusters}` clusters (`Full12B` + 8-bit local indices: `{pool_kb:.1} KiB` vs `{uncomp_kb:.1} KiB`) |\n\
| **Moving Traffic Delta Upload** | **`{delta_b} B/frame`** | `DirtyInstanceDeltaUploader` (**`{bw_saved:.2}%`** PCIe/UMA bandwidth saved) |\n\n\
---\n\n\
## 2. Live 1080p Rendered Views & GPU Visibility / 8×8 Tile Telemetry\n\n\
| Camera View | Visible Instances | Buildings / Trees / Traffic / Lights | SW / HW Clusters | Virtual Tris | Pixel Stats (Mean / Std / Coverage) |\n\
| :--- | ---: | ---: | ---: | ---: | :--- |\n\
| **1. Dusk Waterfront Skyline** ([city_sample_dusk_1080p.png](file://{repo}/docs/ports/nanite-houdini-architecture/renders/city_sample_dusk_1080p.png)) | `{d_vis}` | `{d_b}` / `{d_t}` / `{d_tr}` / `{d_l}` | `{d_sw}` / `{d_hw}` | `{d_vtri:.2}B` | `luma={d_mean:.3}`, `std={d_std:.3}`, `non_black={d_cov:.1}%` |\n\
| **2. Downtown Boulevard Canyon** ([city_sample_boulevard_1080p.png](file://{repo}/docs/ports/nanite-houdini-architecture/renders/city_sample_boulevard_1080p.png)) | `{b_vis}` | `{b_b}` / `{b_t}` / `{b_tr}` / `{b_l}` | `{b_sw}` / `{b_hw}` | `{b_vtri:.2}B` | `luma={b_mean:.3}`, `std={b_std:.3}`, `non_black={b_cov:.1}%` |\n\n\
### 8×8 VisBuffer Material Tile Distribution (`32,400` Screen Tiles)\n\n\
| Material Bucket | Dusk Waterfront Active Tiles | Boulevard Canyon Active Tiles |\n\
| :--- | ---: | ---: |\n\
| `MAT_SKY` (Rayleigh/Mie Dusk Sky) | `{dt0}` | `{bt0}` |\n\
| `MAT_BUILDING_GLASS` (Curtain Wall + Lit Dusk Rooms) | `{dt1}` | `{bt1}` |\n\
| `MAT_BUILDING_MASONRY` (Podiums, Pilasters, Crowns) | `{dt2}` | `{bt2}` |\n\
| `MAT_ROAD_ASPHALT` (Wet Boulevards, Crosswalks, Freeway) | `{dt3}` | `{bt3}` |\n\
| `MAT_TREE_BARK` (`pcg_botanical_tree` Watertight Bark) | `{dt4}` | `{bt4}` |\n\
| `MAT_TREE_CANOPY` (`pcg_botanical_tree` Leaf-Spray Cards) | `{dt5}` | `{bt5}` |\n\
| `MAT_TRAFFIC_EMISSIVE` (Headlights, Taillights, Streetlights) | `{dt6}` | `{bt6}` |\n\
| `MAT_HOUDINI_WATER` (Dual-Rest Advected Waterfront Bay) | `{dt7}` | `{bt7}` |\n",
        repo = repo_root.display(),
        adapter = adapter_summary,
        cook_ms = cook_ms,
        bldgs = world.buildings.len(),
        insts = delta_uploader.len(),
        tree_ms = tree_ms,
        oak_tris = oak.stats.total_triangle_count,
        palm_tris = palm.stats.total_triangle_count,
        median_ms = median_ms,
        median_fps = median_fps,
        mean_ms = mean_ms,
        mean_fps = mean_fps,
        min_ms = min_ms,
        p99_ms = p99_ms,
        vram_mb = total_vram_mb,
        inst_mb = packed_instances_size as f64 / (1024.0 * 1024.0),
        rt_mb = rt_vram_bytes as f64 / (1024.0 * 1024.0),
        pool_kb = nanite_pool_vram_bytes as f64 / 1024.0,
        codec_ratio = uncompressed_pool_bytes as f64 / compressed_pool_bytes.max(1) as f64,
        clusters = cluster_pool.headers.len(),
        uncomp_kb = uncompressed_pool_bytes as f64 / 1024.0,
        delta_b = last_delta_bytes,
        bw_saved = last_bw_saved * 100.0,
        d_vis = dusk_cull_stats.visible_instances,
        d_b = dusk_cull_stats.visible_buildings,
        d_t = dusk_cull_stats.visible_trees,
        d_tr = dusk_cull_stats.visible_traffic,
        d_l = dusk_cull_stats.visible_streetlights,
        d_sw = dusk_cull_stats.sw_raster_clusters,
        d_hw = dusk_cull_stats.hw_raster_clusters,
        d_vtri = f64::from(dusk_cull_stats.virtual_triangles_k) / 1_000_000.0,
        d_mean = dusk_img_stats.mean_luma,
        d_std = dusk_img_stats.std_luma,
        d_cov = dusk_img_stats.non_black_pct,
        b_vis = blvd_cull_stats.visible_instances,
        b_b = blvd_cull_stats.visible_buildings,
        b_t = blvd_cull_stats.visible_trees,
        b_tr = blvd_cull_stats.visible_traffic,
        b_l = blvd_cull_stats.visible_streetlights,
        b_sw = blvd_cull_stats.sw_raster_clusters,
        b_hw = blvd_cull_stats.hw_raster_clusters,
        b_vtri = f64::from(blvd_cull_stats.virtual_triangles_k) / 1_000_000.0,
        b_mean = blvd_img_stats.mean_luma,
        b_std = blvd_img_stats.std_luma,
        b_cov = blvd_img_stats.non_black_pct,
        dt0 = dusk_tile_stats.tile_counts[MAT_SKY as usize],
        dt1 = dusk_tile_stats.tile_counts[MAT_BUILDING_GLASS as usize],
        dt2 = dusk_tile_stats.tile_counts[MAT_BUILDING_MASONRY as usize],
        dt3 = dusk_tile_stats.tile_counts[MAT_ROAD_ASPHALT as usize],
        dt4 = dusk_tile_stats.tile_counts[MAT_TREE_BARK as usize],
        dt5 = dusk_tile_stats.tile_counts[MAT_TREE_CANOPY as usize],
        dt6 = dusk_tile_stats.tile_counts[MAT_TRAFFIC_EMISSIVE as usize],
        dt7 = dusk_tile_stats.tile_counts[MAT_HOUDINI_WATER as usize],
        bt0 = blvd_tile_stats.tile_counts[MAT_SKY as usize],
        bt1 = blvd_tile_stats.tile_counts[MAT_BUILDING_GLASS as usize],
        bt2 = blvd_tile_stats.tile_counts[MAT_BUILDING_MASONRY as usize],
        bt3 = blvd_tile_stats.tile_counts[MAT_ROAD_ASPHALT as usize],
        bt4 = blvd_tile_stats.tile_counts[MAT_TREE_BARK as usize],
        bt5 = blvd_tile_stats.tile_counts[MAT_TREE_CANOPY as usize],
        bt6 = blvd_tile_stats.tile_counts[MAT_TRAFFIC_EMISSIVE as usize],
        bt7 = blvd_tile_stats.tile_counts[MAT_HOUDINI_WATER as usize],
    );
    fs::write(&report_path, report)?;
    println!("Saved telemetry receipt: {}", report_path.display());
    Ok(())
}
