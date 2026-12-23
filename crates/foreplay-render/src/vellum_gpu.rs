// SPDX-License-Identifier: MPL-2.0
//! Morton-Z Vellum GPU Multiphysics & Brick-Skipped `8x8x8` SurfaceField (`MPL-2.0`).
//!
//! Clean-room Rust + `wgpu 30` WGSL compute & raymarching module implementing:
//!
//! 1. **30-Bit Morton Z-Curve Spatial Hash Grid (`part1by2` + `morton_bucket_3d`):**
//!    - Both CPU (`MortonHashGridCpu`) and WGSL (`VELLUM_MORTON_GRID_WGSL`) implementations
//!      using 10-bit-per-axis `part1by2` interleaving (`MORTON_BIAS = 512`) for L1/L2
//!      cache-coherent neighbor walks on Apple Silicon / Vulkan / Metal, plus Blelloch
//!      prefix-scan counting-sort scatter into sorted slots.
//! 2. **Unified Houdini-Vellum Multi-Material Particle Solver (`VellumMaterialKind`):**
//!    - 64-byte `Pod`, 16-byte aligned [`GpuVellumParticle`] (`FluidPbf`, `ClothXpbd`,
//!      `SoftBodyOriented`, `GasSmoke`).
//!    - **PBF Liquid** (Macklin & Müller 2013) + Akinci surface tension & boundary adhesion +
//!      **Implicit Jacobi Viscosity** `(I - dt * nu * L) v = v0` for water, honey, and lava.
//!    - **Cloth XPBD + Kim LRA Tethers + Two-Way Fluid-Cloth Coupling** (fluid exerts
//!      hydrodynamic drag and wetting on cloth while cloth acts as a dynamic moving boundary).
//!    - **Implicit Oriented-Particle Shape Matching** (Müller & Chentanez 2011) with 3×3
//!      Jacobi polar decomposition `R = polar(A)` and shorter-arc quaternion update.
//!    - **Buoyant Gas / Smoke Tracers** with heat-driven Boussinesq buoyancy and vorticity.
//! 3. **Brick-Skipped `8x8x8` Zhu-Bridson 3D `SurfaceField` (`Rgba16Float` 3D Texture) +
//!    Beer-Lambert Raymarched Fluid Surface:**
//!    - Marks active `8×8×8` bricks from trilinear CIC splats, expands a 1-brick halo, performs
//!      separable 3D Gaussian blur skipping empty bricks, and evaluates `phi = |p - x_bar| - R`
//!      with **velocity motion-stretch** and **meniscus wall-climb** along wetted colliders.
//!    - Raymarched proxy-box compute & fragment shaders with Beer-Lambert absorption, Snell
//!      refraction/reflection, Schlick Fresnel, and GGX specular.
//! 4. **Live `wgpu 30` Compute Pipeline (`VellumGpuPipeline`) + CPU Reference (`VellumCpuSim`).**

#![forbid(unsafe_code)]

use std::f32::consts::PI;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu_scratch::f16_bits_to_f32;
use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};

// ============================================================================
// 1. Constants & 30-Bit Morton Z-Curve Spatial Hash Grid
// ============================================================================

/// Signed coordinate bias added before 10-bit Morton interleaving.
/// Supports signed cell coordinates in `[-512, 511]` per axis without aliasing.
pub const MORTON_BIAS: i32 = 512;

/// Minimum signed cell coordinate representable without wrapping (`-512`).
pub const MORTON_MIN_COORD: i32 = -512;

/// Maximum signed cell coordinate representable without wrapping (`511`).
pub const MORTON_MAX_COORD: i32 = 511;

/// Workgroup size for Blelloch prefix scans inside the Morton hash grid.
pub const MORTON_SCAN_WORKGROUP_SIZE: u32 = 256;

/// Maximum hash buckets supported by the two-pass single-level Blelloch scan (`256^2 = 65536`).
pub const MORTON_MAX_BUCKETS: usize =
    (MORTON_SCAN_WORKGROUP_SIZE as usize) * (MORTON_SCAN_WORKGROUP_SIZE as usize);

/// Default 1D particle compute workgroup size.
pub const VELLUM_PARTICLE_WORKGROUP_SIZE: u32 = 64;

/// Brick edge length in voxels for empty-space skipping in `SurfaceField` (`8x8x8`).
pub const SURFACE_BRICK_DIM: u32 = 8;

/// Default signed distance (in voxels) stored in empty bricks of `SurfaceField`.
pub const SURFACE_FIELD_BAND: f32 = 6.0;

/// Fixed-point quantization factor for atomic CIC splatting and GPU reaction accumulation (`2^16`).
pub const VELLUM_FIXED_SCALE: f32 = 65536.0;

/// Spread the lower 10 bits of `n` (`0..=1023`) across bit positions `0, 3, 6, ..., 27`.
#[inline]
#[must_use]
pub const fn part1by2(n: u32) -> u32 {
    let m0 = n & 0x0000_03ff;
    let m1 = (m0 | (m0 << 16)) & 0xff00_00ff;
    let m2 = (m1 | (m1 << 8)) & 0x0300_f00f;
    let m3 = (m2 | (m2 << 4)) & 0x030c_30c3;
    (m3 | (m3 << 2)) & 0x0924_9249
}

/// Inverse of [`part1by2`]: compacts every third bit from positions `0, 3, 6, ..., 27` back into `0..=1023`.
#[inline]
#[must_use]
pub const fn compact1by2(m: u32) -> u32 {
    let x0 = m & 0x0924_9249;
    let x1 = (x0 | (x0 >> 2)) & 0x030c_30c3;
    let x2 = (x1 | (x1 >> 4)) & 0x0300_f00f;
    let x3 = (x2 | (x2 >> 8)) & 0xff00_00ff;
    (x3 | (x3 >> 16)) & 0x0000_03ff
}

/// Encode signed 3D cell coordinates `(cx, cy, cz)` into a 30-bit Morton Z-curve code.
///
/// Exact bijection for coordinates in `[-512, 511]` per axis (`MORTON_BIAS = 512`).
/// Out-of-range coordinates wrap cleanly via unsigned bit masking.
#[inline]
#[must_use]
pub const fn morton_bucket_3d(cx: i32, cy: i32, cz: i32) -> u32 {
    let ux = cx.wrapping_add(MORTON_BIAS) as u32;
    let uy = cy.wrapping_add(MORTON_BIAS) as u32;
    let uz = cz.wrapping_add(MORTON_BIAS) as u32;
    part1by2(ux) | (part1by2(uy) << 1) | (part1by2(uz) << 2)
}

/// Decode a 30-bit Morton code back to signed cell coordinates in `[-512, 511]`.
#[inline]
#[must_use]
pub const fn decode_morton_3d(code: u32) -> [i32; 3] {
    let cx = compact1by2(code) as i32 - MORTON_BIAS;
    let cy = compact1by2(code >> 1) as i32 - MORTON_BIAS;
    let cz = compact1by2(code >> 2) as i32 - MORTON_BIAS;
    [cx, cy, cz]
}

/// CPU reference 30-bit Morton Z-curve spatial hash grid with counting-sort scatter.
#[derive(Clone, Debug)]
pub struct MortonHashGridCpu {
    table_size: usize,
    table_mask: u32,
    cell_size: f32,
    origin: [f32; 3],
    counts: Vec<u32>,
    cell_ranges: Vec<[u32; 2]>,
    cell_rank: Vec<[u32; 2]>,
    sorted_indices: Vec<u32>,
    slot_of: Vec<u32>,
    overflow_count: u32,
}

impl MortonHashGridCpu {
    /// Create a new Morton spatial hash grid. `table_size` is rounded up to a power of two.
    #[must_use]
    pub fn new(table_size: usize, cell_size: f32, origin: [f32; 3]) -> Self {
        let clamped = table_size
            .max(256)
            .next_power_of_two()
            .min(MORTON_MAX_BUCKETS);
        Self {
            table_size: clamped,
            table_mask: (clamped - 1) as u32,
            cell_size: cell_size.max(1e-4),
            origin,
            counts: vec![0; clamped],
            cell_ranges: vec![[0, 0]; clamped],
            cell_rank: Vec::new(),
            sorted_indices: Vec::new(),
            slot_of: Vec::new(),
            overflow_count: 0,
        }
    }

    /// Hash table bucket count (always a power of two).
    #[must_use]
    pub const fn table_size(&self) -> usize {
        self.table_size
    }

    /// Cell width in world meters.
    #[must_use]
    pub const fn cell_size(&self) -> f32 {
        self.cell_size
    }

    /// Grid world origin.
    #[must_use]
    pub const fn origin(&self) -> [f32; 3] {
        self.origin
    }

    /// Number of particles whose cell coordinates fell outside `[-512, 511]` in the last rebuild.
    #[must_use]
    pub const fn overflow_count(&self) -> u32 {
        self.overflow_count
    }

    /// Sorted particle index permutation (`slot -> original_particle_index`).
    #[must_use]
    pub fn sorted_indices(&self) -> &[u32] {
        &self.sorted_indices
    }

    /// Inverse permutation (`original_particle_index -> sorted_slot`).
    #[must_use]
    pub fn slot_of(&self) -> &[u32] {
        &self.slot_of
    }

    /// Per-bucket `[start, end)` ranges into `sorted_indices`.
    #[must_use]
    pub fn cell_ranges(&self) -> &[[u32; 2]] {
        &self.cell_ranges
    }

    /// Convert a world-space position into signed integer cell coordinates.
    #[inline]
    #[must_use]
    pub fn world_to_cell(&self, pos: [f32; 3]) -> [i32; 3] {
        let inv = 1.0 / self.cell_size;
        [
            ((pos[0] - self.origin[0]) * inv).floor() as i32,
            ((pos[1] - self.origin[1]) * inv).floor() as i32,
            ((pos[2] - self.origin[2]) * inv).floor() as i32,
        ]
    }

    /// Rebuild histogram, exclusive prefix scan, and counting-sort scatter for `positions`.
    pub fn rebuild(&mut self, positions: &[[f32; 3]]) {
        let n = positions.len();
        self.counts.fill(0);
        self.cell_rank.resize(n, [0, 0]);
        self.sorted_indices.resize(n, 0);
        self.slot_of.resize(n, 0);
        self.overflow_count = 0;

        for (i, &pos) in positions.iter().enumerate() {
            let [cx, cy, cz] = self.world_to_cell(pos);
            let in_bounds = (MORTON_MIN_COORD..=MORTON_MAX_COORD).contains(&cx)
                && (MORTON_MIN_COORD..=MORTON_MAX_COORD).contains(&cy)
                && (MORTON_MIN_COORD..=MORTON_MAX_COORD).contains(&cz);
            if !in_bounds {
                self.overflow_count += 1;
            }
            let bucket = (morton_bucket_3d(cx, cy, cz) & self.table_mask) as usize;
            let rank = self.counts[bucket];
            self.counts[bucket] = rank + 1;
            self.cell_rank[i] = [bucket as u32, rank];
        }

        let mut running = 0u32;
        for b in 0..self.table_size {
            let c = self.counts[b];
            self.cell_ranges[b] = [running, running + c];
            running += c;
        }

        for (i, &[bucket, rank]) in self.cell_rank.iter().enumerate() {
            let slot = (self.cell_ranges[bucket as usize][0] + rank) as usize;
            self.sorted_indices[slot] = i as u32;
            self.slot_of[i] = slot as u32;
        }
    }

    /// Visit every candidate particle index in the 27 neighboring cells around `pos`,
    /// deduplicating buckets that alias to the same slot.
    pub fn query_neighbors<F: FnMut(usize)>(&self, pos: [f32; 3], mut on_candidate: F) {
        let [cx, cy, cz] = self.world_to_cell(pos);
        let mut sx = [0u32; 3];
        let mut sy = [0u32; 3];
        let mut sz = [0u32; 3];
        for k in 0..3 {
            let d = k as i32 - 1;
            sx[k] = part1by2((cx + d).wrapping_add(MORTON_BIAS) as u32);
            sy[k] = part1by2((cy + d).wrapping_add(MORTON_BIAS) as u32) << 1;
            sz[k] = part1by2((cz + d).wrapping_add(MORTON_BIAS) as u32) << 2;
        }

        let mut visited = [u32::MAX; 27];
        let mut visited_len = 0usize;

        for &sz_v in &sz {
            for &sy_v in &sy {
                for &sx_v in &sx {
                    let bucket = (sx_v | sy_v | sz_v) & self.table_mask;
                    let mut dup = false;
                    for &prev in &visited[..visited_len] {
                        if prev == bucket {
                            dup = true;
                            break;
                        }
                    }
                    if dup {
                        continue;
                    }
                    visited[visited_len] = bucket;
                    visited_len += 1;

                    let [start, end] = self.cell_ranges[bucket as usize];
                    for slot in start..end {
                        on_candidate(self.sorted_indices[slot as usize] as usize);
                    }
                }
            }
        }
    }

    /// Collect all neighbor candidates in the 27 neighboring cells around `pos`.
    #[must_use]
    pub fn collect_neighbors(&self, pos: [f32; 3]) -> Vec<usize> {
        let mut out = Vec::new();
        self.query_neighbors(pos, |idx| out.push(idx));
        out
    }
}

/// WGSL compute shader for 30-bit Morton Z-curve spatial hashing and Blelloch counting sort.
pub const VELLUM_MORTON_GRID_WGSL: &str = r#"
const MORTON_BIAS: i32 = 512;
const SCAN_WG_SIZE: u32 = 256u;

struct GpuVellumParticle {
    pos_inv_mass: vec4<f32>,
    vel_phase: vec4<f32>,
    pred_quat: vec4<f32>,
    flags_color: vec4<u32>,
};

struct MortonGridUniforms {
    origin_cell_size: vec4<f32>,
    counts_params: vec4<u32>, // x = particle_count, y = table_size, z = table_mask, w = num_blocks
};

@group(0) @binding(0) var<uniform> u_grid: MortonGridUniforms;
@group(0) @binding(1) var<storage, read> particles: array<GpuVellumParticle>;
@group(0) @binding(2) var<storage, read_write> counts_and_overflow: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cell_ranges: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(5) var<storage, read_write> cell_rank: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> sorted_indices: array<u32>;
@group(0) @binding(7) var<storage, read_write> slot_of: array<u32>;
@group(0) @binding(8) var<storage, read_write> sorted_particles: array<GpuVellumParticle>;

fn part1by2(n: u32) -> u32 {
    let m0 = n & 0x000003ffu;
    let m1 = (m0 | (m0 << 16u)) & 0xff0000ffu;
    let m2 = (m1 | (m1 << 8u)) & 0x0300f00fu;
    let m3 = (m2 | (m2 << 4u)) & 0x030c30c3u;
    return (m3 | (m3 << 2u)) & 0x09249249u;
}

fn morton_bucket_3d(cx: i32, cy: i32, cz: i32) -> u32 {
    let ux = bitcast<u32>(cx + MORTON_BIAS);
    let uy = bitcast<u32>(cy + MORTON_BIAS);
    let uz = bitcast<u32>(cz + MORTON_BIAS);
    return part1by2(ux) | (part1by2(uy) << 1u) | (part1by2(uz) << 2u);
}

@compute @workgroup_size(64)
fn cs_morton_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let table_size = u_grid.counts_params.y;
    if (i <= table_size) {
        atomicStore(&counts_and_overflow[i], 0u);
    }
    if (i < SCAN_WG_SIZE) {
        block_sums[i] = 0u;
    }
}

@compute @workgroup_size(64)
fn cs_morton_histogram(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let count = u_grid.counts_params.x;
    if (p >= count) {
        return;
    }
    let table_size = u_grid.counts_params.y;
    let mask = u_grid.counts_params.z;
    let origin = u_grid.origin_cell_size.xyz;
    let inv_cell = 1.0 / max(u_grid.origin_cell_size.w, 1e-4);

    let pos = particles[p].pos_inv_mass.xyz;
    let cf = floor((pos - origin) * inv_cell);
    let cx = i32(cf.x);
    let cy = i32(cf.y);
    let cz = i32(cf.z);

    if (cx < -512 || cx > 511 || cy < -512 || cy > 511 || cz < -512 || cz > 511) {
        atomicAdd(&counts_and_overflow[table_size], 1u);
    }

    let bucket = morton_bucket_3d(cx, cy, cz) & mask;
    let rank = atomicAdd(&counts_and_overflow[bucket], 1u);
    cell_rank[p] = vec2<u32>(bucket, rank);
}

var<workgroup> scan_shared: array<u32, 256>;

@compute @workgroup_size(256)
fn cs_morton_block_scan(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let tid = lid.x;
    let wg = wid.x;
    let gi = gid.x;
    let table_size = u_grid.counts_params.y;

    if (gi < table_size) {
        scan_shared[tid] = atomicLoad(&counts_and_overflow[gi]);
    } else {
        scan_shared[tid] = 0u;
    }

    var offset: u32 = 1u;
    for (var d: u32 = 128u; d > 0u; d = d >> 1u) {
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = ai + offset;
            scan_shared[bi] = scan_shared[bi] + scan_shared[ai];
        }
        offset = offset * 2u;
    }

    workgroupBarrier();
    if (tid == 0u) {
        block_sums[wg] = scan_shared[255u];
        scan_shared[255u] = 0u;
    }

    for (var d: u32 = 1u; d < 256u; d = d * 2u) {
        offset = offset >> 1u;
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = ai + offset;
            let t = scan_shared[ai];
            scan_shared[ai] = scan_shared[bi];
            scan_shared[bi] = scan_shared[bi] + t;
        }
    }
    workgroupBarrier();

    if (gi < table_size) {
        cell_ranges[gi].x = scan_shared[tid];
    }
}

@compute @workgroup_size(256)
fn cs_morton_block_sum_scan(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let num_blocks = u_grid.counts_params.w;
    if (tid < num_blocks) {
        scan_shared[tid] = block_sums[tid];
    } else {
        scan_shared[tid] = 0u;
    }

    var offset: u32 = 1u;
    for (var d: u32 = 128u; d > 0u; d = d >> 1u) {
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = ai + offset;
            scan_shared[bi] = scan_shared[bi] + scan_shared[ai];
        }
        offset = offset * 2u;
    }

    workgroupBarrier();
    if (tid == 0u) {
        scan_shared[255u] = 0u;
    }

    for (var d: u32 = 1u; d < 256u; d = d * 2u) {
        offset = offset >> 1u;
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = ai + offset;
            let t = scan_shared[ai];
            scan_shared[ai] = scan_shared[bi];
            scan_shared[bi] = scan_shared[bi] + t;
        }
    }
    workgroupBarrier();

    if (tid < num_blocks) {
        block_sums[tid] = scan_shared[tid];
    }
}

@compute @workgroup_size(64)
fn cs_morton_finalize_ranges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let table_size = u_grid.counts_params.y;
    if (i >= table_size) {
        return;
    }
    let wg = i / SCAN_WG_SIZE;
    let start = cell_ranges[i].x + block_sums[wg];
    let c = atomicLoad(&counts_and_overflow[i]);
    cell_ranges[i] = vec2<u32>(start, start + c);
}

@compute @workgroup_size(64)
fn cs_morton_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let count = u_grid.counts_params.x;
    if (p >= count) {
        return;
    }
    let cr = cell_rank[p];
    let slot = cell_ranges[cr.x].x + cr.y;
    sorted_indices[slot] = p;
    slot_of[p] = slot;
    sorted_particles[slot] = particles[p];
}
"#;

// ============================================================================
// 2. Unified Houdini-Vellum Particle Layout, Constraints & Math
// ============================================================================

/// Material phase simulated inside the unified Houdini-Vellum particle solver.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VellumMaterialKind {
    /// Position-Based Fluid (`Macklin & Müller 2013`) with Akinci surface tension & Jacobi viscosity.
    #[default]
    FluidPbf = 0,
    /// XPBD Cloth with distance, bending, Kim LRA tethers, and two-way fluid drag/wetting.
    ClothXpbd = 1,
    /// Oriented soft-body particles (`Müller & Chentanez 2011`) with polar decomposition shape matching.
    SoftBodyOriented = 2,
    /// Buoyant smoke/gas tracer with Boussinesq heat injection, cooling, and vorticity confinement.
    GasSmoke = 3,
}

impl VellumMaterialKind {
    /// Decode a raw `u32` tag into [`VellumMaterialKind`].
    #[inline]
    #[must_use]
    pub const fn from_u32(raw: u32) -> Self {
        match raw & 0x03 {
            0 => Self::FluidPbf,
            1 => Self::ClothXpbd,
            2 => Self::SoftBodyOriented,
            _ => Self::GasSmoke,
        }
    }
}

/// Flag bit indicating a pinned / infinite-mass particle.
pub const VELLUM_FLAG_PINNED: u32 = 1 << 8;

/// Flag bit indicating a solid/cloth particle acts as a wetted dynamic boundary for fluids.
pub const VELLUM_FLAG_WETTED_BOUNDARY: u32 = 1 << 9;

/// 64-byte GPU-aligned (`16`-byte aligned) unified Vellum multiphysics particle (`bytemuck::Pod`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuVellumParticle {
    /// `xyz` = world position (m), `w` = inverse mass `1/m` (`0.0` for pinned particles).
    pub pos_inv_mass: [f32; 4],
    /// `xyz` = linear velocity (m/s), `w` = phase scalar (temperature for Gas, wetness `[0, 1]` for Cloth,
    /// boundary volume or density factor for Fluid/SoftBody).
    pub vel_phase: [f32; 4],
    /// Orientation quaternion `(x, y, z, w)` for `SoftBodyOriented` (identity `[0, 0, 0, 1]` otherwise).
    pub pred_quat: [f32; 4],
    /// `[material_and_flags, body_id, rgba8_color, aux_seed]`.
    pub flags_color: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuVellumParticle>() == 64);
const _: () = assert!(std::mem::align_of::<GpuVellumParticle>() == 16);

impl GpuVellumParticle {
    /// Construct a `FluidPbf` particle.
    #[must_use]
    pub const fn new_fluid(pos: [f32; 3], vel: [f32; 3], mass: f32, rgba8: u32) -> Self {
        let inv_mass = if mass > 0.0 { 1.0 / mass } else { 0.0 };
        Self {
            pos_inv_mass: [pos[0], pos[1], pos[2], inv_mass],
            vel_phase: [vel[0], vel[1], vel[2], 1.0],
            pred_quat: [0.0, 0.0, 0.0, 1.0],
            flags_color: [VellumMaterialKind::FluidPbf as u32, 0, rgba8, 0],
        }
    }

    /// Construct a `ClothXpbd` particle (`mass <= 0.0` marks it pinned).
    #[must_use]
    pub const fn new_cloth(
        pos: [f32; 3],
        vel: [f32; 3],
        mass: f32,
        body_id: u32,
        rgba8: u32,
    ) -> Self {
        let inv_mass = if mass > 0.0 { 1.0 / mass } else { 0.0 };
        let pinned_bit = if mass <= 0.0 { VELLUM_FLAG_PINNED } else { 0 };
        Self {
            pos_inv_mass: [pos[0], pos[1], pos[2], inv_mass],
            vel_phase: [vel[0], vel[1], vel[2], 0.0],
            pred_quat: [0.0, 0.0, 0.0, 1.0],
            flags_color: [
                (VellumMaterialKind::ClothXpbd as u32) | VELLUM_FLAG_WETTED_BOUNDARY | pinned_bit,
                body_id,
                rgba8,
                0,
            ],
        }
    }

    /// Construct a `SoftBodyOriented` particle.
    #[must_use]
    pub const fn new_softbody(
        pos: [f32; 3],
        vel: [f32; 3],
        mass: f32,
        body_id: u32,
        rgba8: u32,
    ) -> Self {
        let inv_mass = if mass > 0.0 { 1.0 / mass } else { 0.0 };
        Self {
            pos_inv_mass: [pos[0], pos[1], pos[2], inv_mass],
            vel_phase: [vel[0], vel[1], vel[2], 0.0],
            pred_quat: [0.0, 0.0, 0.0, 1.0],
            flags_color: [
                (VellumMaterialKind::SoftBodyOriented as u32) | VELLUM_FLAG_WETTED_BOUNDARY,
                body_id,
                rgba8,
                0,
            ],
        }
    }

    /// Construct a `GasSmoke` tracer particle with initial temperature `temp` (`[0.0, 1.0]`).
    #[must_use]
    pub const fn new_gas(pos: [f32; 3], vel: [f32; 3], temp: f32, rgba8: u32) -> Self {
        Self {
            pos_inv_mass: [pos[0], pos[1], pos[2], 1.0],
            vel_phase: [vel[0], vel[1], vel[2], temp],
            pred_quat: [0.0, 0.0, 0.0, 1.0],
            flags_color: [VellumMaterialKind::GasSmoke as u32, 0, rgba8, 0],
        }
    }

    /// Decode [`VellumMaterialKind`].
    #[inline]
    #[must_use]
    pub const fn material_kind(&self) -> VellumMaterialKind {
        VellumMaterialKind::from_u32(self.flags_color[0])
    }

    /// World position `[x, y, z]`.
    #[inline]
    #[must_use]
    pub const fn position(&self) -> [f32; 3] {
        [
            self.pos_inv_mass[0],
            self.pos_inv_mass[1],
            self.pos_inv_mass[2],
        ]
    }

    /// Linear velocity `[vx, vy, vz]`.
    #[inline]
    #[must_use]
    pub const fn velocity(&self) -> [f32; 3] {
        [self.vel_phase[0], self.vel_phase[1], self.vel_phase[2]]
    }

    /// Inverse mass (`0.0` if pinned).
    #[inline]
    #[must_use]
    pub const fn inv_mass(&self) -> f32 {
        self.pos_inv_mass[3]
    }

    /// Phase scalar (wetness for cloth, temperature for gas).
    #[inline]
    #[must_use]
    pub const fn phase(&self) -> f32 {
        self.vel_phase[3]
    }

    /// Orientation quaternion `[x, y, z, w]`.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> [f32; 4] {
        self.pred_quat
    }

    /// True if pinned (`inv_mass <= 0.0` or pinned flag set).
    #[inline]
    #[must_use]
    pub const fn is_pinned(&self) -> bool {
        self.pos_inv_mass[3] <= 0.0 || (self.flags_color[0] & VELLUM_FLAG_PINNED) != 0
    }
}

/// Configuration for the unified Houdini-Vellum multiphysics solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VellumSolverConfig {
    /// Outer frame time step (seconds).
    pub dt: f32,
    /// Physics substeps per frame step.
    pub substeps: u32,
    /// PBF / XPBD constraint solver iterations per substep.
    pub solver_iterations: u32,
    /// Implicit Jacobi viscosity sweeps per substep (`(I - dt * nu * L) v = v0`).
    pub viscosity_iterations: u32,
    /// World gravity acceleration (`m/s^2`).
    pub gravity: [f32; 3],
    /// SPH smoothing kernel radius `h` (meters).
    pub smoothing_radius: f32,
    /// Nominal particle radius (meters).
    pub particle_radius: f32,
    /// Target fluid rest density `rho0` (`kg/m^3`).
    pub rest_density: f32,
    /// Fluid particle mass (`kg`).
    pub fluid_mass: f32,
    /// XPBD PBF density compliance `alpha`.
    pub pbf_compliance: f32,
    /// Akinci surface tension coefficient `gamma`.
    pub surface_tension: f32,
    /// Akinci boundary adhesion coefficient `beta`.
    pub boundary_adhesion: f32,
    /// Kinematic viscosity `nu` (`m^2/s`) for implicit Jacobi solver (clear water ~0.01, honey ~20, lava ~80).
    pub kinematic_viscosity: f32,
    /// XSPH velocity smoothing blend factor `c` (used for clear low-viscosity fluids).
    pub xsph_viscosity: f32,
    /// Vorticity confinement strength `epsilon`.
    pub vorticity_confinement: f32,
    /// Hydrodynamic drag strength exerted by fluid onto cloth particles.
    pub cloth_fluid_drag: f32,
    /// Rate at which fluid contact wets cloth particles (`[0..1]` per second).
    pub cloth_wetting_rate: f32,
    /// Fractional extra effective weight gained by fully wetted cloth (`0.5` = +50% weight when wet).
    pub cloth_wet_mass_gain: f32,
    /// Boussinesq thermal buoyancy acceleration for `GasSmoke`.
    pub gas_buoyancy: f32,
    /// Exponential thermal cooling rate (`1/s`) for `GasSmoke`.
    pub gas_cooling: f32,
    /// Simulation domain box minimum `[x, y, z]`.
    pub bounds_min: [f32; 3],
    /// Simulation domain box maximum `[x, y, z]`.
    pub bounds_max: [f32; 3],
    /// Domain wall restitution `[0, 1]`.
    pub restitution: f32,
    /// Domain wall tangential friction `[0, 1]`.
    pub friction: f32,
}

impl Default for VellumSolverConfig {
    fn default() -> Self {
        Self::water()
    }
}

impl VellumSolverConfig {
    /// Preset tuned for clear water + dynamic cloth + soft bodies + smoke.
    #[must_use]
    pub const fn water() -> Self {
        Self {
            dt: 1.0 / 60.0,
            substeps: 2,
            solver_iterations: 4,
            viscosity_iterations: 8,
            gravity: [0.0, -9.81, 0.0],
            smoothing_radius: 0.1,
            particle_radius: 0.025,
            rest_density: 1000.0,
            fluid_mass: 0.125,
            pbf_compliance: 1e-6,
            surface_tension: 0.02,
            boundary_adhesion: 0.01,
            kinematic_viscosity: 0.01,
            xsph_viscosity: 0.05,
            vorticity_confinement: 0.05,
            cloth_fluid_drag: 8.0,
            cloth_wetting_rate: 4.0,
            cloth_wet_mass_gain: 0.35,
            gas_buoyancy: 6.0,
            gas_cooling: 0.5,
            bounds_min: [-4.0, 0.0, -4.0],
            bounds_max: [4.0, 8.0, 4.0],
            restitution: 0.1,
            friction: 0.05,
        }
    }

    /// Preset tuned for thick viscous honey using the implicit Jacobi viscosity solver.
    #[must_use]
    pub const fn honey() -> Self {
        let mut cfg = Self::water();
        cfg.kinematic_viscosity = 20.0;
        cfg.viscosity_iterations = 16;
        cfg.surface_tension = 0.08;
        cfg.boundary_adhesion = 0.06;
        cfg.xsph_viscosity = 0.0;
        cfg.vorticity_confinement = 0.0;
        cfg
    }

    /// Preset tuned for molten lava with extreme implicit viscosity.
    #[must_use]
    pub const fn lava() -> Self {
        let mut cfg = Self::water();
        cfg.rest_density = 2600.0;
        cfg.fluid_mass = 0.325;
        cfg.kinematic_viscosity = 80.0;
        cfg.viscosity_iterations = 24;
        cfg.surface_tension = 0.12;
        cfg.boundary_adhesion = 0.04;
        cfg.xsph_viscosity = 0.0;
        cfg.vorticity_confinement = 0.0;
        cfg
    }
}

/// XPBD cloth structural/shear distance constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClothDistanceConstraint {
    pub a: u32,
    pub b: u32,
    pub rest_length: f32,
    pub compliance: f32,
}

/// XPBD cloth isometric bending constraint across opposite vertices `(a, b)` of adjacent triangles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClothBendingConstraint {
    pub a: u32,
    pub b: u32,
    pub rest_length: f32,
    pub compliance: f32,
}

/// Kim et al. (2012) Long-Range Attachment (LRA) unilateral tether constraint `|x_i - a| <= r_i`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClothLraTether {
    pub particle: u32,
    pub anchor: u32,
    pub rest_radius: f32,
    pub compliance: f32,
}

/// Implicit oriented-particle shape-matching neighborhood group (`Müller & Chentanez 2011`).
#[derive(Clone, Debug, PartialEq)]
pub struct SoftBodyGroup {
    pub center_particle: u32,
    pub members: Vec<u32>,
    pub rest_offsets: Vec<[f32; 3]>,
    pub rest_center: [f32; 3],
    pub compliance: f32,
    pub particle_radius: f32,
}

/// Spherical heat source for `GasSmoke` Boussinesq buoyancy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasHeatSource {
    pub position: [f32; 3],
    pub radius: f32,
    pub target_temp: f32,
}

// ============================================================================
// Clean-Room Vector / SPH / Polar-Decomposition Math Helpers
// ============================================================================

#[inline]
fn v3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v3_mul(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v3_len_sq(a: [f32; 3]) -> f32 {
    v3_dot(a, a)
}

#[inline]
fn v3_len(a: [f32; 3]) -> f32 {
    v3_len_sq(a).sqrt()
}

/// Poly6 SPH kernel `W(r, h) = 315 / (64 * pi * h^9) * max(0, h^2 - r^2)^3`.
#[inline]
#[must_use]
pub fn sph_poly6(r_sq: f32, h: f32) -> f32 {
    let h_sq = h * h;
    if r_sq >= h_sq || h <= 0.0 {
        return 0.0;
    }
    let d = h_sq - r_sq;
    let coef = 315.0 / (64.0 * PI * h.powi(9));
    coef * d * d * d
}

/// Spiky SPH gradient `grad W(r_vec, h) = -(45 / (pi * h^6)) * max(0, h - |r|)^2 * r_hat`.
#[inline]
#[must_use]
pub fn sph_spiky_grad(r_vec: [f32; 3], h: f32) -> [f32; 3] {
    let r_sq = v3_len_sq(r_vec);
    if r_sq < 1e-24 || h <= 0.0 {
        return [0.0; 3];
    }
    let r = r_sq.sqrt();
    if r >= h {
        return [0.0; 3];
    }
    let t = h - r;
    let coef = 45.0 / (PI * h.powi(6));
    let scale = -coef * t * t / r;
    v3_mul(r_vec, scale)
}

/// Akinci et al. (2013) cohesion spline `C(r)` (eq. 2).
#[inline]
#[must_use]
pub fn akinci_cohesion_spline(r: f32, h: f32) -> f32 {
    if r <= 0.0 || r > h || h <= 0.0 {
        return 0.0;
    }
    let coeff = 32.0 / (PI * h.powi(9));
    let gap = (h - r).max(0.0);
    let shared = gap * gap * gap * r * r * r;
    let val = if 2.0 * r > h {
        shared
    } else {
        2.0 * shared - h.powi(6) / 64.0
    };
    coeff * val
}

/// Akinci et al. (2013) boundary adhesion spline `A(r)` (eq. 7), active on `(h/2, h]`.
#[inline]
#[must_use]
pub fn akinci_adhesion_spline(r: f32, h: f32) -> f32 {
    if 2.0 * r <= h || r > h || h <= 0.0 {
        return 0.0;
    }
    let coeff = 0.007 / h.powf(3.25);
    let inner = ((-4.0 / h) * r * r + 6.0 * r - 2.0 * h).max(0.0);
    coeff * inner.sqrt().sqrt()
}

/// Convert unit quaternion `[x, y, z, w]` to row-major 3×3 rotation matrix.
#[inline]
#[must_use]
pub fn mat3_from_quat(q: [f32; 4]) -> [[f32; 3]; 3] {
    let [x, y, z, w] = q;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

/// Compute 3×3 polar decomposition `A = R * S` via 8 sweeps of Jacobi diagonalization on `M = A^T A`.
///
/// Mirrors the Rutishauser Jacobi formulation in `polarDecomp.ts` (`S^{-1} = Q diag(1/sqrt(lambda)) Q^T`, `R = A S^{-1}`).
#[must_use]
pub fn polar_decomposition_3x3(a: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut m00 = a[0][0] * a[0][0] + a[1][0] * a[1][0] + a[2][0] * a[2][0];
    let mut m01 = a[0][0] * a[0][1] + a[1][0] * a[1][1] + a[2][0] * a[2][1];
    let mut m02 = a[0][0] * a[0][2] + a[1][0] * a[1][2] + a[2][0] * a[2][2];
    let mut m11 = a[0][1] * a[0][1] + a[1][1] * a[1][1] + a[2][1] * a[2][1];
    let mut m12 = a[0][1] * a[0][2] + a[1][1] * a[1][2] + a[2][1] * a[2][2];
    let mut m22 = a[0][2] * a[0][2] + a[1][2] * a[1][2] + a[2][2] * a[2][2];

    let mut q = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let eps = 1e-12f32;

    for _sweep in 0..8 {
        if m01.abs() > eps {
            let apq = m01;
            let tau = (m11 - m00) / (2.0 * apq);
            let t = tau.signum() / (tau.abs() + (tau * tau + 1.0).sqrt());
            let cc = 1.0 / (t * t + 1.0).sqrt();
            let ss = t * cc;

            let old_m02 = m02;
            let old_m12 = m12;
            m00 -= t * apq;
            m11 += t * apq;
            m01 = 0.0;
            m02 = cc * old_m02 - ss * old_m12;
            m12 = ss * old_m02 + cc * old_m12;

            for row in &mut q {
                let q0 = row[0];
                let q1 = row[1];
                row[0] = cc * q0 - ss * q1;
                row[1] = ss * q0 + cc * q1;
            }
        }

        if m02.abs() > eps {
            let apq = m02;
            let tau = (m22 - m00) / (2.0 * apq);
            let t = tau.signum() / (tau.abs() + (tau * tau + 1.0).sqrt());
            let cc = 1.0 / (t * t + 1.0).sqrt();
            let ss = t * cc;

            let old_m01 = m01;
            let old_m12 = m12;
            m00 -= t * apq;
            m22 += t * apq;
            m02 = 0.0;
            m01 = cc * old_m01 - ss * old_m12;
            m12 = ss * old_m01 + cc * old_m12;

            for row in &mut q {
                let q0 = row[0];
                let q2 = row[2];
                row[0] = cc * q0 - ss * q2;
                row[2] = ss * q0 + cc * q2;
            }
        }

        if m12.abs() > eps {
            let apq = m12;
            let tau = (m22 - m11) / (2.0 * apq);
            let t = tau.signum() / (tau.abs() + (tau * tau + 1.0).sqrt());
            let cc = 1.0 / (t * t + 1.0).sqrt();
            let ss = t * cc;

            let old_m01 = m01;
            let old_m02 = m02;
            m11 -= t * apq;
            m22 += t * apq;
            m12 = 0.0;
            m01 = cc * old_m01 - ss * old_m02;
            m02 = ss * old_m01 + cc * old_m02;

            for row in &mut q {
                let q1 = row[1];
                let q2 = row[2];
                row[1] = cc * q1 - ss * q2;
                row[2] = ss * q1 + cc * q2;
            }
        }
    }

    let inv_l0 = 1.0 / m00.max(1e-20).sqrt();
    let inv_l1 = 1.0 / m11.max(1e-20).sqrt();
    let inv_l2 = 1.0 / m22.max(1e-20).sqrt();

    let si00 = q[0][0] * q[0][0] * inv_l0 + q[0][1] * q[0][1] * inv_l1 + q[0][2] * q[0][2] * inv_l2;
    let si01 = q[0][0] * q[1][0] * inv_l0 + q[0][1] * q[1][1] * inv_l1 + q[0][2] * q[1][2] * inv_l2;
    let si02 = q[0][0] * q[2][0] * inv_l0 + q[0][1] * q[2][1] * inv_l1 + q[0][2] * q[2][2] * inv_l2;
    let si11 = q[1][0] * q[1][0] * inv_l0 + q[1][1] * q[1][1] * inv_l1 + q[1][2] * q[1][2] * inv_l2;
    let si12 = q[1][0] * q[2][0] * inv_l0 + q[1][1] * q[2][1] * inv_l1 + q[1][2] * q[2][2] * inv_l2;
    let si22 = q[2][0] * q[2][0] * inv_l0 + q[2][1] * q[2][1] * inv_l1 + q[2][2] * q[2][2] * inv_l2;

    let si = [[si00, si01, si02], [si01, si11, si12], [si02, si12, si22]];

    let mut r = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * si[0][j] + a[i][1] * si[1][j] + a[i][2] * si[2][j];
        }
    }
    r
}

/// Convert row-major 3×3 rotation matrix to unit quaternion `[x, y, z, w]` on the shorter arc from `q_prev`.
#[must_use]
pub fn quat_from_mat3_shorter_arc(r: [[f32; 3]; 3], q_prev: [f32; 4]) -> [f32; 4] {
    let m00 = r[0][0];
    let m01 = r[0][1];
    let m02 = r[0][2];
    let m10 = r[1][0];
    let m11 = r[1][1];
    let m12 = r[1][2];
    let m20 = r[2][0];
    let m21 = r[2][1];
    let m22 = r[2][2];

    let trace = m00 + m11 + m22;
    let (mut qx, mut qy, mut qz, mut qw);
    if trace > 0.0 {
        let s = 0.5 / (trace + 1.0).max(1e-20).sqrt();
        qw = 0.25 / s;
        qx = (m21 - m12) * s;
        qy = (m02 - m20) * s;
        qz = (m10 - m01) * s;
    } else if m00 > m11 && m00 > m22 {
        let s = 2.0 * (1.0 + m00 - m11 - m22).max(1e-20).sqrt();
        qw = (m21 - m12) / s;
        qx = 0.25 * s;
        qy = (m01 + m10) / s;
        qz = (m02 + m20) / s;
    } else if m11 > m22 {
        let s = 2.0 * (1.0 + m11 - m00 - m22).max(1e-20).sqrt();
        qw = (m02 - m20) / s;
        qx = (m01 + m10) / s;
        qy = 0.25 * s;
        qz = (m12 + m21) / s;
    } else {
        let s = 2.0 * (1.0 + m22 - m00 - m11).max(1e-20).sqrt();
        qw = (m10 - m01) / s;
        qx = (m02 + m20) / s;
        qy = (m12 + m21) / s;
        qz = 0.25 * s;
    }

    let norm = (qx * qx + qy * qy + qz * qz + qw * qw).max(1e-20).sqrt();
    qx /= norm;
    qy /= norm;
    qz /= norm;
    qw /= norm;

    let dot = qx * q_prev[0] + qy * q_prev[1] + qz * q_prev[2] + qw * q_prev[3];
    if dot < 0.0 {
        [-qx, -qy, -qz, -qw]
    } else {
        [qx, qy, qz, qw]
    }
}

// ============================================================================
// 3. CPU Reference Multi-Material Solver (`VellumCpuSim`)
// ============================================================================

/// CPU reference implementation of the unified Houdini-Vellum multiphysics particle solver.
#[derive(Clone, Debug)]
pub struct VellumCpuSim {
    pub particles: Vec<GpuVellumParticle>,
    pub config: VellumSolverConfig,
    pub grid: MortonHashGridCpu,
    pub cloth_distance: Vec<ClothDistanceConstraint>,
    pub cloth_bending: Vec<ClothBendingConstraint>,
    pub cloth_tethers: Vec<ClothLraTether>,
    pub softbody_groups: Vec<SoftBodyGroup>,
    pub heat_sources: Vec<GasHeatSource>,
    pred_pos: Vec<[f32; 3]>,
    pred_quat: Vec<[f32; 4]>,
    density: Vec<f32>,
    lambda: Vec<f32>,
    delta_x: Vec<[f32; 3]>,
    boundary_volume: Vec<f32>,
    color_normal: Vec<[f32; 3]>,
    dist_lambda: Vec<f32>,
    bend_lambda: Vec<f32>,
    tether_lambda: Vec<f32>,
    soft_pair_lambda: Vec<Vec<[f32; 3]>>,
    soft_multiplicity: Vec<u32>,
    vorticity_omega: Vec<[f32; 3]>,
    visc_rhs: Vec<[f32; 3]>,
    visc_weights: Vec<f32>,
    visc_ping: Vec<[f32; 3]>,
    visc_pong: Vec<[f32; 3]>,
    neighbor_cache: Vec<Vec<usize>>,
}

impl VellumCpuSim {
    /// Create a CPU reference Vellum simulation with `particles` and `config`.
    #[must_use]
    pub fn new(particles: Vec<GpuVellumParticle>, config: VellumSolverConfig) -> Self {
        let n = particles.len();
        let grid = MortonHashGridCpu::new(
            (n * 4).max(1024),
            config.smoothing_radius,
            config.bounds_min,
        );
        Self {
            particles,
            config,
            grid,
            cloth_distance: Vec::new(),
            cloth_bending: Vec::new(),
            cloth_tethers: Vec::new(),
            softbody_groups: Vec::new(),
            heat_sources: Vec::new(),
            pred_pos: vec![[0.0; 3]; n],
            pred_quat: vec![[0.0, 0.0, 0.0, 1.0]; n],
            density: vec![0.0; n],
            lambda: vec![0.0; n],
            delta_x: vec![[0.0; 3]; n],
            boundary_volume: vec![0.0; n],
            color_normal: vec![[0.0; 3]; n],
            dist_lambda: Vec::new(),
            bend_lambda: Vec::new(),
            tether_lambda: Vec::new(),
            soft_pair_lambda: Vec::new(),
            soft_multiplicity: vec![0; n],
            vorticity_omega: vec![[0.0; 3]; n],
            visc_rhs: vec![[0.0; 3]; n],
            visc_weights: vec![0.0; n],
            visc_ping: vec![[0.0; 3]; n],
            visc_pong: vec![[0.0; 3]; n],
            neighbor_cache: vec![Vec::new(); n],
        }
    }

    /// Last computed SPH fluid densities.
    #[must_use]
    pub fn fluid_densities(&self) -> &[f32] {
        &self.density
    }

    /// Total linear momentum across all non-pinned particles.
    #[must_use]
    pub fn total_momentum(&self) -> [f32; 3] {
        let mut sum = [0.0f32; 3];
        for p in &self.particles {
            if !p.is_pinned() && p.pos_inv_mass[3] > 0.0 {
                let m = 1.0 / p.pos_inv_mass[3];
                sum[0] += m * p.vel_phase[0];
                sum[1] += m * p.vel_phase[1];
                sum[2] += m * p.vel_phase[2];
            }
        }
        sum
    }

    /// Total kinetic energy across all non-pinned particles.
    #[must_use]
    pub fn total_kinetic_energy(&self) -> f32 {
        let mut ke = 0.0f32;
        for p in &self.particles {
            if !p.is_pinned() && p.pos_inv_mass[3] > 0.0 {
                let m = 1.0 / p.pos_inv_mass[3];
                let v = p.velocity();
                ke += 0.5 * m * v3_len_sq(v);
            }
        }
        ke
    }

    /// Advance the multiphysics simulation by one frame (`config.dt` over `config.substeps`).
    pub fn step(&mut self) {
        let substeps = self.config.substeps.max(1);
        let dt = self.config.dt / substeps as f32;
        let n = self.particles.len();
        if n == 0 {
            return;
        }
        self.ensure_scratch_len(n);

        for _ in 0..substeps {
            self.step_substep(dt);
        }
    }

    fn ensure_scratch_len(&mut self, n: usize) {
        self.pred_pos.resize(n, [0.0; 3]);
        self.pred_quat.resize(n, [0.0, 0.0, 0.0, 1.0]);
        self.density.resize(n, 0.0);
        self.lambda.resize(n, 0.0);
        self.delta_x.resize(n, [0.0; 3]);
        self.boundary_volume.resize(n, 0.0);
        self.color_normal.resize(n, [0.0; 3]);
        self.soft_multiplicity.resize(n, 0);
        self.vorticity_omega.resize(n, [0.0; 3]);
        self.visc_rhs.resize(n, [0.0; 3]);
        self.visc_weights.resize(n, 0.0);
        self.visc_ping.resize(n, [0.0; 3]);
        self.visc_pong.resize(n, [0.0; 3]);
        self.neighbor_cache.resize_with(n, Vec::new);

        self.dist_lambda.resize(self.cloth_distance.len(), 0.0);
        self.bend_lambda.resize(self.cloth_bending.len(), 0.0);
        self.tether_lambda.resize(self.cloth_tethers.len(), 0.0);

        if self.soft_pair_lambda.len() != self.softbody_groups.len() {
            self.soft_pair_lambda = self
                .softbody_groups
                .iter()
                .map(|g| vec![[0.0; 3]; g.members.len()])
                .collect();
        }
        self.soft_multiplicity.fill(0);
        for g in &self.softbody_groups {
            for &m in &g.members {
                if (m as usize) < n {
                    self.soft_multiplicity[m as usize] += 1;
                }
            }
        }
    }

    fn step_substep(&mut self, dt: f32) {
        let n = self.particles.len();
        let h = self.config.smoothing_radius;
        let h_sq = h * h;
        let rho0 = self.config.rest_density.max(1e-3);
        let fluid_vol = self.config.fluid_mass / rho0;

        // 1. Gas thermal update + mean temperature for Boussinesq buoyancy
        let mut gas_temp_sum = 0.0f32;
        let mut gas_count = 0usize;
        for p in &mut self.particles {
            if p.material_kind() == VellumMaterialKind::GasSmoke {
                let mut t = p.vel_phase[3];
                let pos = p.position();
                for hs in &self.heat_sources {
                    if v3_len_sq(v3_sub(pos, hs.position)) < hs.radius * hs.radius {
                        t = t.max(hs.target_temp);
                    }
                }
                t *= (-self.config.gas_cooling * dt).exp();
                p.vel_phase[3] = t;
                gas_temp_sum += t;
                gas_count += 1;
            }
        }
        let gas_mean_temp = if gas_count > 0 {
            gas_temp_sum / gas_count as f32
        } else {
            0.0
        };

        // 2. External forces & semi-implicit Euler prediction
        for i in 0..n {
            let p = &mut self.particles[i];
            self.pred_quat[i] = p.pred_quat;
            if p.is_pinned() {
                self.pred_pos[i] = p.position();
                continue;
            }
            match p.material_kind() {
                VellumMaterialKind::GasSmoke => {
                    let lift = self.config.gas_buoyancy * (p.vel_phase[3] - gas_mean_temp) * dt;
                    p.vel_phase[1] += lift;
                }
                VellumMaterialKind::ClothXpbd => {
                    let wetness = p.vel_phase[3].clamp(0.0, 1.0);
                    let weight_scale = 1.0 + wetness * self.config.cloth_wet_mass_gain;
                    p.vel_phase[0] += self.config.gravity[0] * weight_scale * dt;
                    p.vel_phase[1] += self.config.gravity[1] * weight_scale * dt;
                    p.vel_phase[2] += self.config.gravity[2] * weight_scale * dt;
                }
                _ => {
                    p.vel_phase[0] += self.config.gravity[0] * dt;
                    p.vel_phase[1] += self.config.gravity[1] * dt;
                    p.vel_phase[2] += self.config.gravity[2] * dt;
                }
            }
            self.pred_pos[i] = v3_add(p.position(), v3_mul(p.velocity(), dt));
            Self::clamp_to_bounds_cfg(&self.config, &mut self.pred_pos[i]);
        }

        // 3. Rebuild 30-bit Morton Z-curve spatial hash grid & gather narrow-phase neighbors
        self.grid.rebuild(&self.pred_pos);
        for i in 0..n {
            let xi = self.pred_pos[i];
            let cache = &mut self.neighbor_cache[i];
            cache.clear();
            self.grid.query_neighbors(xi, |j| {
                if v3_len_sq(v3_sub(xi, self.pred_pos[j])) < h_sq {
                    cache.push(j);
                }
            });
        }

        // 4. Akinci boundary volume V_k for solid/cloth particles
        for i in 0..n {
            let kind = self.particles[i].material_kind();
            if kind == VellumMaterialKind::ClothXpbd || kind == VellumMaterialKind::SoftBodyOriented
            {
                let xi = self.pred_pos[i];
                let mut sum_w = 0.0f32;
                for &j in &self.neighbor_cache[i] {
                    let j_kind = self.particles[j].material_kind();
                    if j_kind == kind {
                        sum_w += sph_poly6(v3_len_sq(v3_sub(xi, self.pred_pos[j])), h);
                    }
                }
                self.boundary_volume[i] = 1.0 / sum_w.max(1e-12);
            } else {
                self.boundary_volume[i] = fluid_vol;
            }
        }

        // 5. Akinci color-field normal + surface tension + boundary adhesion (applied to velocity -> pred_pos)
        if self.config.surface_tension > 0.0 || self.config.boundary_adhesion > 0.0 {
            for i in 0..n {
                if self.particles[i].material_kind() != VellumMaterialKind::FluidPbf {
                    self.color_normal[i] = [0.0; 3];
                    continue;
                }
                let xi = self.pred_pos[i];
                let mut rho = 0.0f32;
                let mut normal_sum = [0.0f32; 3];
                for &j in &self.neighbor_cache[i] {
                    let offset = v3_sub(xi, self.pred_pos[j]);
                    let vj = self.boundary_volume[j];
                    let mj = if self.particles[j].material_kind() == VellumMaterialKind::FluidPbf {
                        self.config.fluid_mass
                    } else {
                        rho0 * vj
                    };
                    rho += mj * sph_poly6(v3_len_sq(offset), h);
                    let grad = sph_spiky_grad(offset, h);
                    normal_sum = v3_add(normal_sum, v3_mul(grad, vj));
                }
                self.density[i] = rho;
                self.color_normal[i] = v3_mul(normal_sum, h);
            }

            let gamma = self.config.surface_tension;
            let beta = self.config.boundary_adhesion;
            let m = self.config.fluid_mass;
            for i in 0..n {
                if self.particles[i].material_kind() != VellumMaterialKind::FluidPbf
                    || self.particles[i].is_pinned()
                {
                    continue;
                }
                let xi = self.pred_pos[i];
                let rho_i = self.density[i];
                let ni = self.color_normal[i];
                let mut dv = [0.0f32; 3];

                for &j in &self.neighbor_cache[i] {
                    if j == i {
                        continue;
                    }
                    let offset = v3_sub(xi, self.pred_pos[j]);
                    let r = v3_len(offset);
                    if r < 1e-12 || r >= h {
                        continue;
                    }
                    let r_hat = v3_mul(offset, 1.0 / r);
                    let j_kind = self.particles[j].material_kind();
                    if j_kind == VellumMaterialKind::FluidPbf && gamma > 0.0 {
                        let k_ij = 2.0 * rho0 / (rho_i + self.density[j]).max(1.0);
                        let cohesion = v3_mul(r_hat, -gamma * m * m * akinci_cohesion_spline(r, h));
                        let curvature = v3_mul(v3_sub(ni, self.color_normal[j]), -gamma * m);
                        let f_ij = v3_mul(v3_add(cohesion, curvature), k_ij);
                        dv = v3_add(dv, v3_mul(f_ij, dt / m));
                    } else if (j_kind == VellumMaterialKind::ClothXpbd
                        || j_kind == VellumMaterialKind::SoftBodyOriented)
                        && beta > 0.0
                    {
                        let psi_k = rho0 * self.boundary_volume[j];
                        let f_adh = v3_mul(r_hat, -beta * m * psi_k * akinci_adhesion_spline(r, h));
                        dv = v3_add(dv, v3_mul(f_adh, dt / m));
                    }
                }
                self.particles[i].vel_phase[0] += dv[0];
                self.particles[i].vel_phase[1] += dv[1];
                self.particles[i].vel_phase[2] += dv[2];
                self.pred_pos[i] = v3_add(self.pred_pos[i], v3_mul(dv, dt));
            }
        }

        // Reset XPBD constraint multipliers for this substep
        self.dist_lambda.fill(0.0);
        self.bend_lambda.fill(0.0);
        self.tether_lambda.fill(0.0);
        for row in &mut self.soft_pair_lambda {
            row.fill([0.0; 3]);
        }

        // 6. Coupled iterative solver (PBF + Cloth XPBD + Kim LRA + SoftBody Oriented)
        let iters = self.config.solver_iterations.max(1);
        for _iter in 0..iters {
            self.solve_pbf_iteration(dt, h, rho0);
            self.solve_cloth_xpbd_iteration(dt);
            self.solve_softbody_oriented_iteration(dt);
            for p_pos in &mut self.pred_pos {
                Self::clamp_to_bounds_cfg(&self.config, p_pos);
            }
        }

        // 7. Derive velocities from position changes + wall friction/restitution
        let inv_dt = 1.0 / dt.max(1e-6);
        for i in 0..n {
            let p = &mut self.particles[i];
            if p.is_pinned() {
                p.vel_phase[0] = 0.0;
                p.vel_phase[1] = 0.0;
                p.vel_phase[2] = 0.0;
                continue;
            }
            let new_pos = self.pred_pos[i];
            let old_pos = p.position();
            let mut v = v3_mul(v3_sub(new_pos, old_pos), inv_dt);
            Self::apply_wall_friction_restitution_cfg(&self.config, new_pos, &mut v);
            p.pos_inv_mass[0] = new_pos[0];
            p.pos_inv_mass[1] = new_pos[1];
            p.pos_inv_mass[2] = new_pos[2];
            p.vel_phase[0] = v[0];
            p.vel_phase[1] = v[1];
            p.vel_phase[2] = v[2];
            p.pred_quat = self.pred_quat[i];
        }

        // 8. Two-way fluid-to-cloth hydrodynamic drag & wetting
        self.apply_fluid_cloth_drag_and_wetting(dt, h, fluid_vol);

        // 9. Vorticity confinement + XSPH smoothing (fluid & gas)
        self.apply_vorticity_and_xsph(dt, h, fluid_vol);

        // 10. Implicit Jacobi Viscosity `(I - dt * nu * L) v = v0`
        if self.config.kinematic_viscosity > 0.0 {
            self.solve_implicit_viscosity(dt, h, fluid_vol);
        }
    }

    fn clamp_to_bounds_cfg(config: &VellumSolverConfig, pos: &mut [f32; 3]) {
        for (p, (&b_min, &b_max)) in pos
            .iter_mut()
            .zip(config.bounds_min.iter().zip(config.bounds_max.iter()))
        {
            *p = p.clamp(b_min, b_max);
        }
    }

    fn apply_wall_friction_restitution_cfg(
        config: &VellumSolverConfig,
        pos: [f32; 3],
        vel: &mut [f32; 3],
    ) {
        let eps = 1e-4;
        for axis in 0..3 {
            let at_min = pos[axis] <= config.bounds_min[axis] + eps && vel[axis] < 0.0;
            let at_max = pos[axis] >= config.bounds_max[axis] - eps && vel[axis] > 0.0;
            if at_min || at_max {
                vel[axis] *= -config.restitution;
                let t1 = (axis + 1) % 3;
                let t2 = (axis + 2) % 3;
                let damp = (1.0 - config.friction).clamp(0.0, 1.0);
                vel[t1] *= damp;
                vel[t2] *= damp;
            }
        }
    }

    fn solve_pbf_iteration(&mut self, dt: f32, h: f32, rho0: f32) {
        let n = self.particles.len();
        let inv_rho0 = 1.0 / rho0;
        let alpha_tilde = self.config.pbf_compliance / (dt * dt);

        // Lambda pass
        for i in 0..n {
            if self.particles[i].material_kind() != VellumMaterialKind::FluidPbf {
                self.lambda[i] = 0.0;
                continue;
            }
            let xi = self.pred_pos[i];
            let mut rho = 0.0f32;
            let mut grad_sum = [0.0f32; 3];
            let mut grad_sq_sum = 0.0f32;

            for &j in &self.neighbor_cache[i] {
                let offset = v3_sub(xi, self.pred_pos[j]);
                let j_kind = self.particles[j].material_kind();
                let psi_j = match j_kind {
                    VellumMaterialKind::FluidPbf => self.config.fluid_mass,
                    VellumMaterialKind::ClothXpbd | VellumMaterialKind::SoftBodyOriented => {
                        rho0 * self.boundary_volume[j]
                    }
                    VellumMaterialKind::GasSmoke => continue,
                };
                rho += psi_j * sph_poly6(v3_len_sq(offset), h);
                let g = v3_mul(sph_spiky_grad(offset, h), psi_j);
                grad_sum = v3_add(grad_sum, g);
                grad_sq_sum += v3_len_sq(g) * self.particles[j].inv_mass();
            }

            self.density[i] = rho;
            let c = rho * inv_rho0 - 1.0;
            if c <= 0.0 {
                self.lambda[i] = 0.0;
            } else {
                let wi = self.particles[i].inv_mass();
                let denom =
                    (v3_len_sq(grad_sum) * wi + grad_sq_sum) * (inv_rho0 * inv_rho0) + alpha_tilde;
                self.lambda[i] = -c / denom.max(1e-20);
            }
        }

        // Position delta + two-way fluid-on-boundary reaction
        self.delta_x.fill([0.0; 3]);
        for i in 0..n {
            if self.particles[i].material_kind() != VellumMaterialKind::FluidPbf
                || self.particles[i].is_pinned()
            {
                continue;
            }
            let xi = self.pred_pos[i];
            let lam_i = self.lambda[i];
            let wi = self.particles[i].inv_mass();
            let mut sum = [0.0f32; 3];

            for &j in &self.neighbor_cache[i] {
                let j_kind = self.particles[j].material_kind();
                let offset = v3_sub(xi, self.pred_pos[j]);
                let grad = sph_spiky_grad(offset, h);
                match j_kind {
                    VellumMaterialKind::FluidPbf => {
                        let psi_j = self.config.fluid_mass;
                        sum = v3_add(sum, v3_mul(grad, (lam_i + self.lambda[j]) * psi_j));
                    }
                    VellumMaterialKind::ClothXpbd | VellumMaterialKind::SoftBodyOriented => {
                        let psi_j = rho0 * self.boundary_volume[j];
                        sum = v3_add(sum, v3_mul(grad, lam_i * psi_j));
                        // Equal-and-opposite reaction onto dynamic cloth/solid particle
                        let wj = self.particles[j].inv_mass();
                        if wj > 0.0 && lam_i != 0.0 {
                            let react = v3_mul(grad, (-lam_i * inv_rho0) * psi_j * wj);
                            self.delta_x[j] = v3_add(self.delta_x[j], react);
                        }
                    }
                    VellumMaterialKind::GasSmoke => {}
                }
            }

            let dx_i = v3_mul(sum, wi * inv_rho0);
            self.delta_x[i] = v3_add(self.delta_x[i], dx_i);
        }

        for i in 0..n {
            if !self.particles[i].is_pinned() {
                self.pred_pos[i] = v3_add(self.pred_pos[i], self.delta_x[i]);
            }
        }
    }

    fn solve_cloth_xpbd_iteration(&mut self, dt: f32) {
        let inv_dt2 = 1.0 / (dt * dt).max(1e-12);

        // Distance constraints
        for (idx, c) in self.cloth_distance.iter().enumerate() {
            let a = c.a as usize;
            let b = c.b as usize;
            let wa = self.particles[a].inv_mass();
            let wb = self.particles[b].inv_mass();
            let w_sum = wa + wb;
            if w_sum <= 0.0 {
                continue;
            }
            let diff = v3_sub(self.pred_pos[a], self.pred_pos[b]);
            let len = v3_len(diff);
            if len < 1e-12 {
                continue;
            }
            let n_dir = v3_mul(diff, 1.0 / len);
            let err = len - c.rest_length;
            let alpha_tilde = c.compliance * inv_dt2;
            let d_lam = (-err - alpha_tilde * self.dist_lambda[idx]) / (w_sum + alpha_tilde);
            self.dist_lambda[idx] += d_lam;
            if wa > 0.0 {
                self.pred_pos[a] = v3_add(self.pred_pos[a], v3_mul(n_dir, wa * d_lam));
            }
            if wb > 0.0 {
                self.pred_pos[b] = v3_add(self.pred_pos[b], v3_mul(n_dir, -wb * d_lam));
            }
        }

        // Isometric bending constraints
        for (idx, c) in self.cloth_bending.iter().enumerate() {
            let a = c.a as usize;
            let b = c.b as usize;
            let wa = self.particles[a].inv_mass();
            let wb = self.particles[b].inv_mass();
            let w_sum = wa + wb;
            if w_sum <= 0.0 {
                continue;
            }
            let diff = v3_sub(self.pred_pos[a], self.pred_pos[b]);
            let len = v3_len(diff);
            if len < 1e-12 {
                continue;
            }
            let n_dir = v3_mul(diff, 1.0 / len);
            let err = len - c.rest_length;
            let alpha_tilde = c.compliance * inv_dt2;
            let d_lam = (-err - alpha_tilde * self.bend_lambda[idx]) / (w_sum + alpha_tilde);
            self.bend_lambda[idx] += d_lam;
            if wa > 0.0 {
                self.pred_pos[a] = v3_add(self.pred_pos[a], v3_mul(n_dir, wa * d_lam));
            }
            if wb > 0.0 {
                self.pred_pos[b] = v3_add(self.pred_pos[b], v3_mul(n_dir, -wb * d_lam));
            }
        }

        // Kim et al. (2012) LRA unilateral tethers
        for (idx, t) in self.cloth_tethers.iter().enumerate() {
            let p = t.particle as usize;
            let a = t.anchor as usize;
            let w = self.particles[p].inv_mass();
            if w <= 0.0 {
                continue;
            }
            let diff = v3_sub(self.pred_pos[p], self.pred_pos[a]);
            let len = v3_len(diff);
            if len <= t.rest_radius {
                self.tether_lambda[idx] = 0.0;
                continue;
            }
            if len < 1e-12 {
                continue;
            }
            let n_dir = v3_mul(diff, 1.0 / len);
            let err = len - t.rest_radius;
            let alpha_tilde = t.compliance * inv_dt2;
            let d_lam = (-err - alpha_tilde * self.tether_lambda[idx]) / (w + alpha_tilde);
            self.tether_lambda[idx] += d_lam;
            self.pred_pos[p] = v3_add(self.pred_pos[p], v3_mul(n_dir, w * d_lam));
        }
    }

    fn solve_softbody_oriented_iteration(&mut self, dt: f32) {
        if self.softbody_groups.is_empty() {
            return;
        }
        let inv_dt2 = 1.0 / (dt * dt).max(1e-12);
        self.delta_x.fill([0.0; 3]);

        for (g_idx, group) in self.softbody_groups.iter().enumerate() {
            if group.members.is_empty() {
                continue;
            }
            let mut center = [0.0f32; 3];
            for &m in &group.members {
                center = v3_add(center, self.pred_pos[m as usize]);
            }
            center = v3_mul(center, 1.0 / group.members.len() as f32);

            let ai_scalar = (group.particle_radius * group.particle_radius) / 5.0;
            let mut a_mat = [[0.0f32; 3]; 3];

            for (k, &m_u32) in group.members.iter().enumerate() {
                let j = m_u32 as usize;
                let rj = mat3_from_quat(self.pred_quat[j]);
                let x_rel = v3_sub(self.pred_pos[j], center);
                let x_rest = v3_sub(group.rest_offsets[k], group.rest_center);
                for row in 0..3 {
                    for col in 0..3 {
                        a_mat[row][col] += ai_scalar * rj[row][col] + x_rel[row] * x_rest[col];
                    }
                }
            }

            let r_fit = polar_decomposition_3x3(a_mat);
            let cp = group.center_particle as usize;
            self.pred_quat[cp] = quat_from_mat3_shorter_arc(r_fit, self.particles[cp].pred_quat);

            let alpha_tilde = group.compliance * inv_dt2;
            let max_corr = 5.0 * group.particle_radius.max(1e-4);

            for (k, &m_u32) in group.members.iter().enumerate() {
                let j = m_u32 as usize;
                let wj = self.particles[j].inv_mass();
                if wj <= 0.0 {
                    continue;
                }
                let rest_rel = v3_sub(group.rest_offsets[k], group.rest_center);
                let goal = [
                    v3_dot(r_fit[0], rest_rel) + center[0],
                    v3_dot(r_fit[1], rest_rel) + center[1],
                    v3_dot(r_fit[2], rest_rel) + center[2],
                ];
                let c_vec = v3_sub(self.pred_pos[j], goal);
                let lam_old = self.soft_pair_lambda[g_idx][k];
                let denom = (wj + alpha_tilde).max(1e-20);
                let d_lam = [
                    (-c_vec[0] - alpha_tilde * lam_old[0]) / denom,
                    (-c_vec[1] - alpha_tilde * lam_old[1]) / denom,
                    (-c_vec[2] - alpha_tilde * lam_old[2]) / denom,
                ];
                self.soft_pair_lambda[g_idx][k] = v3_add(lam_old, d_lam);

                let mult = self.soft_multiplicity[j].max(1) as f32;
                let mut dx = v3_mul(d_lam, wj / mult);
                let dx_len = v3_len(dx);
                if dx_len > max_corr {
                    dx = v3_mul(dx, max_corr / dx_len);
                }
                self.delta_x[j] = v3_add(self.delta_x[j], dx);
            }
        }

        for i in 0..self.particles.len() {
            if self.particles[i].material_kind() == VellumMaterialKind::SoftBodyOriented
                && !self.particles[i].is_pinned()
            {
                self.pred_pos[i] = v3_add(self.pred_pos[i], self.delta_x[i]);
            }
        }
    }

    fn apply_fluid_cloth_drag_and_wetting(&mut self, dt: f32, h: f32, fluid_vol: f32) {
        let n = self.particles.len();
        let drag_k = self.config.cloth_fluid_drag;
        let wet_rate = self.config.cloth_wetting_rate;
        if drag_k <= 0.0 && wet_rate <= 0.0 {
            return;
        }

        for i in 0..n {
            if self.particles[i].material_kind() != VellumMaterialKind::ClothXpbd {
                continue;
            }
            let xi = self.particles[i].position();
            let vi = self.particles[i].velocity();
            let wi = self.particles[i].inv_mass();
            let mut v_fluid_avg = [0.0f32; 3];
            let mut w_sum = 0.0f32;

            for &j in &self.neighbor_cache[i] {
                if self.particles[j].material_kind() != VellumMaterialKind::FluidPbf {
                    continue;
                }
                let r_sq = v3_len_sq(v3_sub(xi, self.particles[j].position()));
                let w = sph_poly6(r_sq, h) * fluid_vol;
                if w > 0.0 {
                    v_fluid_avg = v3_add(v_fluid_avg, v3_mul(self.particles[j].velocity(), w));
                    w_sum += w;
                }
            }

            if w_sum > 1e-6 {
                let v_mean = v3_mul(v_fluid_avg, 1.0 / w_sum);
                // Wetting increases toward 1.0 in proportion to fluid contact
                let wet = (self.particles[i].vel_phase[3] + wet_rate * dt * w_sum.min(1.0))
                    .clamp(0.0, 1.0);
                self.particles[i].vel_phase[3] = wet;

                if wi > 0.0 && drag_k > 0.0 {
                    let rel = v3_sub(v_mean, vi);
                    let blend = 1.0 - (-drag_k * dt * w_sum.min(2.0)).exp();
                    let dv = v3_mul(rel, blend);
                    self.particles[i].vel_phase[0] += dv[0];
                    self.particles[i].vel_phase[1] += dv[1];
                    self.particles[i].vel_phase[2] += dv[2];
                }
            }
        }
    }

    fn apply_vorticity_and_xsph(&mut self, dt: f32, h: f32, fluid_vol: f32) {
        let n = self.particles.len();
        let vort_eps = self.config.vorticity_confinement;
        let xsph_c = self.config.xsph_viscosity;
        if vort_eps <= 0.0 && xsph_c <= 0.0 {
            return;
        }

        self.delta_x.fill([0.0; 3]);
        for i in 0..n {
            let kind = self.particles[i].material_kind();
            if kind != VellumMaterialKind::FluidPbf && kind != VellumMaterialKind::GasSmoke {
                self.vorticity_omega[i] = [0.0; 3];
                continue;
            }
            let xi = self.particles[i].position();
            let vi = self.particles[i].velocity();
            let mut curl = [0.0f32; 3];
            let mut smooth = [0.0f32; 3];

            for &j in &self.neighbor_cache[i] {
                if self.particles[j].material_kind() != kind {
                    continue;
                }
                let offset = v3_sub(xi, self.particles[j].position());
                let vj = self.particles[j].velocity();
                let vol = self.boundary_volume[j];
                if vort_eps > 0.0 {
                    curl = v3_add(
                        curl,
                        v3_mul(v3_cross(v3_sub(vi, vj), sph_spiky_grad(offset, h)), vol),
                    );
                }
                if xsph_c > 0.0 && kind == VellumMaterialKind::FluidPbf {
                    smooth = v3_add(
                        smooth,
                        v3_mul(v3_sub(vj, vi), sph_poly6(v3_len_sq(offset), h) * fluid_vol),
                    );
                }
            }
            self.vorticity_omega[i] = curl;
            self.delta_x[i] = v3_mul(smooth, xsph_c);
        }

        for i in 0..n {
            let kind = self.particles[i].material_kind();
            if (kind != VellumMaterialKind::FluidPbf && kind != VellumMaterialKind::GasSmoke)
                || self.particles[i].is_pinned()
            {
                continue;
            }
            let mut dv = self.delta_x[i];
            if vort_eps > 0.0 {
                let xi = self.particles[i].position();
                let omega_len_i = v3_len(self.vorticity_omega[i]);
                let mut eta = [0.0f32; 3];
                for &j in &self.neighbor_cache[i] {
                    if self.particles[j].material_kind() != kind {
                        continue;
                    }
                    let grad = sph_spiky_grad(v3_sub(xi, self.particles[j].position()), h);
                    let diff_w = v3_len(self.vorticity_omega[j]) - omega_len_i;
                    eta = v3_add(eta, v3_mul(grad, diff_w * fluid_vol));
                }
                let eta_len = v3_len(eta);
                if eta_len >= 1e-12 {
                    let n_dir = v3_mul(eta, 1.0 / eta_len);
                    let f = v3_cross(n_dir, self.vorticity_omega[i]);
                    dv = v3_add(dv, v3_mul(f, vort_eps * dt));
                }
            }
            self.particles[i].vel_phase[0] += dv[0];
            self.particles[i].vel_phase[1] += dv[1];
            self.particles[i].vel_phase[2] += dv[2];
        }
    }

    fn solve_implicit_viscosity(&mut self, dt: f32, h: f32, fluid_vol: f32) {
        let n = self.particles.len();
        let rate = self.config.kinematic_viscosity * dt * (10.0 / (h * h).max(1e-8));
        let iters = self.config.viscosity_iterations.clamp(1, 64);

        for i in 0..n {
            let v = self.particles[i].velocity();
            self.visc_rhs[i] = v;
            self.visc_ping[i] = v;
            self.visc_pong[i] = v;
            if self.particles[i].material_kind() != VellumMaterialKind::FluidPbf {
                self.visc_weights[i] = -1.0;
                continue;
            }
            let xi = self.particles[i].position();
            let mut w_sum = 0.0f32;
            for &j in &self.neighbor_cache[i] {
                if j == i {
                    continue;
                }
                let r_sq = v3_len_sq(v3_sub(xi, self.particles[j].position()));
                w_sum += sph_poly6(r_sq, h) * fluid_vol;
            }
            self.visc_weights[i] = w_sum;
        }

        for sweep in 0..iters {
            let forward = sweep % 2 == 0;
            for i in 0..n {
                let w_sum = self.visc_weights[i];
                if w_sum < 0.0 {
                    continue;
                }
                let xi = self.particles[i].position();
                let mut neighbor_vel_sum = [0.0f32; 3];
                for &j in &self.neighbor_cache[i] {
                    if j == i {
                        continue;
                    }
                    let r_sq = v3_len_sq(v3_sub(xi, self.particles[j].position()));
                    let w = sph_poly6(r_sq, h) * fluid_vol;
                    let vj = if self.particles[j].material_kind() == VellumMaterialKind::FluidPbf {
                        if forward {
                            self.visc_ping[j]
                        } else {
                            self.visc_pong[j]
                        }
                    } else {
                        self.particles[j].velocity()
                    };
                    neighbor_vel_sum = v3_add(neighbor_vel_sum, v3_mul(vj, w));
                }
                let rhs = self.visc_rhs[i];
                let denom = 1.0 + rate * w_sum;
                let solved = v3_mul(v3_add(rhs, v3_mul(neighbor_vel_sum, rate)), 1.0 / denom);
                if forward {
                    self.visc_pong[i] = solved;
                } else {
                    self.visc_ping[i] = solved;
                }
            }
        }

        let result = if iters % 2 == 1 {
            &self.visc_pong
        } else {
            &self.visc_ping
        };
        for (i, &res_v) in result.iter().enumerate().take(n) {
            if self.visc_weights[i] >= 0.0 && !self.particles[i].is_pinned() {
                self.particles[i].vel_phase[0] = res_v[0];
                self.particles[i].vel_phase[1] = res_v[1];
                self.particles[i].vel_phase[2] = res_v[2];
            }
        }
    }
}

// ============================================================================
// 4. WGSL Unified Multi-Material Vellum Solver (`VELLUM_SOLVER_WGSL`)
// ============================================================================

/// WGSL compute kernels for unified Vellum multiphysics (PBF, Cloth/Solid two-way coupling,
/// Jacobi polar decomposition for oriented soft bodies, Gas buoyancy, and Implicit Jacobi Viscosity).
pub const VELLUM_SOLVER_WGSL: &str = r#"
const MORTON_BIAS: i32 = 512;
const PI: f32 = 3.14159265359;
const FIXED_SCALE: f32 = 65536.0;

const MAT_FLUID: u32 = 0u;
const MAT_CLOTH: u32 = 1u;
const MAT_SOFT: u32 = 2u;
const MAT_GAS: u32 = 3u;
const FLAG_PINNED: u32 = 256u;

struct GpuVellumParticle {
    pos_inv_mass: vec4<f32>,
    vel_phase: vec4<f32>,
    pred_quat: vec4<f32>,
    flags_color: vec4<u32>,
};

struct VellumSolverUniforms {
    gravity_dt: vec4<f32>,        // xyz = gravity, w = dt
    sph_params: vec4<f32>,        // x = h, y = h^2, z = poly6_coef, w = spiky_coef
    pbf_params: vec4<f32>,        // x = rest_density, y = fluid_mass, z = compliance_over_dt2, w = visc_rate
    coupling_params: vec4<f32>,   // x = surface_tension, y = boundary_adhesion, z = cloth_drag, w = cloth_wetting_rate
    gas_params: vec4<f32>,        // x = gas_buoyancy, y = gas_cooling, z = gas_mean_temp, w = xsph_c
    bounds_min_rest: vec4<f32>,   // xyz = bounds_min, w = restitution
    bounds_max_fric: vec4<f32>,   // xyz = bounds_max, w = friction
    counts: vec4<u32>,            // x = particle_count, y = table_mask, z = visc_ping_offset, w = visc_pong_offset
    grid_origin_cell: vec4<f32>,  // xyz = grid_origin, w = cell_size
};

@group(0) @binding(0) var<uniform> u_sim: VellumSolverUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<GpuVellumParticle>;
@group(0) @binding(2) var<storage, read> sorted_particles: array<GpuVellumParticle>;
@group(0) @binding(3) var<storage, read> cell_ranges: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> sorted_indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> pred_aux: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> visc_buf: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> react_atomic: array<atomic<i32>>;

fn part1by2(n: u32) -> u32 {
    let m0 = n & 0x000003ffu;
    let m1 = (m0 | (m0 << 16u)) & 0xff0000ffu;
    let m2 = (m1 | (m1 << 8u)) & 0x0300f00fu;
    let m3 = (m2 | (m2 << 4u)) & 0x030c30c3u;
    return (m3 | (m3 << 2u)) & 0x09249249u;
}

fn mat_kind(flags: u32) -> u32 {
    return flags & 3u;
}

fn is_pinned(p: GpuVellumParticle) -> bool {
    return p.pos_inv_mass.w <= 0.0 || (p.flags_color.x & FLAG_PINNED) != 0u;
}

fn sph_poly6(r_sq: f32) -> f32 {
    let d = max(u_sim.sph_params.y - r_sq, 0.0);
    return u_sim.sph_params.z * d * d * d;
}

fn sph_spiky_grad(r_vec: vec3<f32>) -> vec3<f32> {
    let r_sq = dot(r_vec, r_vec);
    if (r_sq < 1e-24 || r_sq >= u_sim.sph_params.y) {
        return vec3<f32>(0.0);
    }
    let r = sqrt(r_sq);
    let t = max(u_sim.sph_params.x - r, 0.0);
    return r_vec * (-u_sim.sph_params.w * t * t / r);
}

fn clamp_bounds(p: vec3<f32>) -> vec3<f32> {
    return clamp(p, u_sim.bounds_min_rest.xyz, u_sim.bounds_max_fric.xyz);
}

fn polar_decomp_3x3(a: mat3x3<f32>) -> mat3x3<f32> {
    // M = A^T * A (symmetric)
    var m00 = a[0].x * a[0].x + a[0].y * a[0].y + a[0].z * a[0].z;
    var m01 = a[0].x * a[1].x + a[0].y * a[1].y + a[0].z * a[1].z;
    var m02 = a[0].x * a[2].x + a[0].y * a[2].y + a[0].z * a[2].z;
    var m11 = a[1].x * a[1].x + a[1].y * a[1].y + a[1].z * a[1].z;
    var m12 = a[1].x * a[2].x + a[1].y * a[2].y + a[1].z * a[2].z;
    var m22 = a[2].x * a[2].x + a[2].y * a[2].y + a[2].z * a[2].z;

    var q = mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
    );
    let eps = 1e-12;

    for (var sweep: u32 = 0u; sweep < 8u; sweep = sweep + 1u) {
        if (abs(m01) > eps) {
            let apq = m01;
            let tau = (m11 - m00) / (2.0 * apq);
            let sgn = select(-1.0, 1.0, tau >= 0.0);
            let t = sgn / (abs(tau) + sqrt(tau * tau + 1.0));
            let cc = 1.0 / sqrt(t * t + 1.0);
            let ss = t * cc;
            let om02 = m02;
            let om12 = m12;
            m00 = m00 - t * apq;
            m11 = m11 + t * apq;
            m01 = 0.0;
            m02 = cc * om02 - ss * om12;
            m12 = ss * om02 + cc * om12;
            let c0 = q[0];
            let c1 = q[1];
            q[0] = cc * c0 - ss * c1;
            q[1] = ss * c0 + cc * c1;
        }
        if (abs(m02) > eps) {
            let apq = m02;
            let tau = (m22 - m00) / (2.0 * apq);
            let sgn = select(-1.0, 1.0, tau >= 0.0);
            let t = sgn / (abs(tau) + sqrt(tau * tau + 1.0));
            let cc = 1.0 / sqrt(t * t + 1.0);
            let ss = t * cc;
            let om01 = m01;
            let om12 = m12;
            m00 = m00 - t * apq;
            m22 = m22 + t * apq;
            m02 = 0.0;
            m01 = cc * om01 - ss * om12;
            m12 = ss * om01 + cc * om12;
            let c0 = q[0];
            let c2 = q[2];
            q[0] = cc * c0 - ss * c2;
            q[2] = ss * c0 + cc * c2;
        }
        if (abs(m12) > eps) {
            let apq = m12;
            let tau = (m22 - m11) / (2.0 * apq);
            let sgn = select(-1.0, 1.0, tau >= 0.0);
            let t = sgn / (abs(tau) + sqrt(tau * tau + 1.0));
            let cc = 1.0 / sqrt(t * t + 1.0);
            let ss = t * cc;
            let om01 = m01;
            let om02 = m02;
            m11 = m11 - t * apq;
            m22 = m22 + t * apq;
            m12 = 0.0;
            m01 = cc * om01 - ss * om02;
            m02 = ss * om01 + cc * om02;
            let c1 = q[1];
            let c2 = q[2];
            q[1] = cc * c1 - ss * c2;
            q[2] = ss * c1 + cc * c2;
        }
    }

    let il0 = 1.0 / sqrt(max(m00, 1e-20));
    let il1 = 1.0 / sqrt(max(m11, 1e-20));
    let il2 = 1.0 / sqrt(max(m22, 1e-20));

    let si00 = q[0].x * q[0].x * il0 + q[1].x * q[1].x * il1 + q[2].x * q[2].x * il2;
    let si01 = q[0].x * q[0].y * il0 + q[1].x * q[1].y * il1 + q[2].x * q[2].y * il2;
    let si02 = q[0].x * q[0].z * il0 + q[1].x * q[1].z * il1 + q[2].x * q[2].z * il2;
    let si11 = q[0].y * q[0].y * il0 + q[1].y * q[1].y * il1 + q[2].y * q[2].y * il2;
    let si12 = q[0].y * q[0].z * il0 + q[1].y * q[1].z * il1 + q[2].y * q[2].z * il2;
    let si22 = q[0].z * q[0].z * il0 + q[1].z * q[1].z * il1 + q[2].z * q[2].z * il2;

    let si = mat3x3<f32>(
        vec3<f32>(si00, si01, si02),
        vec3<f32>(si01, si11, si12),
        vec3<f32>(si02, si12, si22),
    );
    return a * si;
}

@compute @workgroup_size(64)
fn cs_vellum_predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = u_sim.counts.x;
    if (i >= n) {
        return;
    }
    var p = particles[i];
    let dt = u_sim.gravity_dt.w;
    let kind = mat_kind(p.flags_color.x);

    // Clear fixed-point reaction accumulator for particle i
    atomicStore(&react_atomic[i * 3u + 0u], 0);
    atomicStore(&react_atomic[i * 3u + 1u], 0);
    atomicStore(&react_atomic[i * 3u + 2u], 0);

    if (is_pinned(p)) {
        pred_aux[i] = vec4<f32>(p.pos_inv_mass.xyz, 0.0);
        pred_aux[n + i] = vec4<f32>(0.0);
        return;
    }

    if (kind == MAT_GAS) {
        let t = p.vel_phase.w * exp(-u_sim.gas_params.y * dt);
        p.vel_phase.w = t;
        p.vel_phase.y = p.vel_phase.y + u_sim.gas_params.x * (t - u_sim.gas_params.z) * dt;
    } else {
        let wet_gain = select(1.0, 1.0 + clamp(p.vel_phase.w, 0.0, 1.0) * 0.35, kind == MAT_CLOTH);
        p.vel_phase = vec4<f32>(p.vel_phase.xyz + u_sim.gravity_dt.xyz * (wet_gain * dt), p.vel_phase.w);
    }

    // Store old position in pred_aux[2*n + i] and predicted position in pred_aux[i]
    pred_aux[2u * n + i] = p.pos_inv_mass;
    let next_pos = clamp_bounds(p.pos_inv_mass.xyz + p.vel_phase.xyz * dt);
    p.pos_inv_mass = vec4<f32>(next_pos, p.pos_inv_mass.w);
    particles[i] = p;
    pred_aux[i] = vec4<f32>(next_pos, 0.0);
    pred_aux[n + i] = vec4<f32>(0.0);
}

@compute @workgroup_size(64)
fn cs_vellum_boundary_volume(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = u_sim.counts.x;
    if (i >= n) {
        return;
    }
    let p = particles[i];
    let kind = mat_kind(p.flags_color.x);
    let fluid_vol = u_sim.pbf_params.y / max(u_sim.pbf_params.x, 1e-3);
    if (kind != MAT_CLOTH && kind != MAT_SOFT) {
        pred_aux[n + i].w = fluid_vol;
        return;
    }

    let xi = p.pos_inv_mass.xyz;
    let mask = u_sim.counts.y;
    let inv_cell = 1.0 / max(u_sim.grid_origin_cell.w, 1e-4);
    let cell = vec3<i32>(floor((xi - u_sim.grid_origin_cell.xyz) * inv_cell));

    var sum_w: f32 = 0.0;
    var visited: array<u32, 27>;
    var v_len: u32 = 0u;

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let code = part1by2(bitcast<u32>(cell.x + dx + MORTON_BIAS))
                    | (part1by2(bitcast<u32>(cell.y + dy + MORTON_BIAS)) << 1u)
                    | (part1by2(bitcast<u32>(cell.z + dz + MORTON_BIAS)) << 2u);
                let bucket = code & mask;
                var dup = false;
                for (var k: u32 = 0u; k < v_len; k = k + 1u) {
                    if (visited[k] == bucket) { dup = true; break; }
                }
                if (dup) { continue; }
                visited[v_len] = bucket;
                v_len = v_len + 1u;

                let cr = cell_ranges[bucket];
                for (var s: u32 = cr.x; s < cr.y; s = s + 1u) {
                    let pj = sorted_particles[s];
                    if (mat_kind(pj.flags_color.x) != kind) { continue; }
                    let off = xi - pj.pos_inv_mass.xyz;
                    sum_w = sum_w + sph_poly6(dot(off, off));
                }
            }
        }
    }
    pred_aux[n + i].w = 1.0 / max(sum_w, 1e-12);
}

@compute @workgroup_size(64)
fn cs_vellum_pbf_lambda(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = u_sim.counts.x;
    if (i >= n) {
        return;
    }
    let p = particles[i];
    if (mat_kind(p.flags_color.x) != MAT_FLUID) {
        pred_aux[i].w = 0.0;
        return;
    }

    let xi = p.pos_inv_mass.xyz;
    let rho0 = max(u_sim.pbf_params.x, 1e-3);
    let inv_rho0 = 1.0 / rho0;
    let fluid_mass = u_sim.pbf_params.y;
    let mask = u_sim.counts.y;
    let inv_cell = 1.0 / max(u_sim.grid_origin_cell.w, 1e-4);
    let cell = vec3<i32>(floor((xi - u_sim.grid_origin_cell.xyz) * inv_cell));

    var rho: f32 = 0.0;
    var grad_sum = vec3<f32>(0.0);
    var grad_sq_sum: f32 = 0.0;

    var visited: array<u32, 27>;
    var v_len: u32 = 0u;

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let code = part1by2(bitcast<u32>(cell.x + dx + MORTON_BIAS))
                    | (part1by2(bitcast<u32>(cell.y + dy + MORTON_BIAS)) << 1u)
                    | (part1by2(bitcast<u32>(cell.z + dz + MORTON_BIAS)) << 2u);
                let bucket = code & mask;
                var dup = false;
                for (var k: u32 = 0u; k < v_len; k = k + 1u) {
                    if (visited[k] == bucket) { dup = true; break; }
                }
                if (dup) { continue; }
                visited[v_len] = bucket;
                v_len = v_len + 1u;

                let cr = cell_ranges[bucket];
                for (var s: u32 = cr.x; s < cr.y; s = s + 1u) {
                    let j = sorted_indices[s];
                    let pj = sorted_particles[s];
                    let j_kind = mat_kind(pj.flags_color.x);
                    if (j_kind == MAT_GAS) { continue; }
                    let psi_j = select(rho0 * pred_aux[n + j].w, fluid_mass, j_kind == MAT_FLUID);
                    let off = xi - pj.pos_inv_mass.xyz;
                    rho = rho + psi_j * sph_poly6(dot(off, off));
                    let g = sph_spiky_grad(off) * psi_j;
                    grad_sum = grad_sum + g;
                    grad_sq_sum = grad_sq_sum + dot(g, g) * pj.pos_inv_mass.w;
                }
            }
        }
    }

    let c = rho * inv_rho0 - 1.0;
    if (c <= 0.0) {
        pred_aux[i].w = 0.0;
    } else {
        let denom = (dot(grad_sum, grad_sum) * p.pos_inv_mass.w + grad_sq_sum) * (inv_rho0 * inv_rho0)
            + u_sim.pbf_params.z;
        pred_aux[i].w = -c / max(denom, 1e-20);
    }
}

@compute @workgroup_size(64)
fn cs_vellum_pbf_delta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = u_sim.counts.x;
    if (i >= n) {
        return;
    }
    let p = particles[i];
    if (mat_kind(p.flags_color.x) != MAT_FLUID || is_pinned(p)) {
        pred_aux[n + i] = vec4<f32>(0.0, 0.0, 0.0, pred_aux[n + i].w);
        return;
    }

    let xi = p.pos_inv_mass.xyz;
    let lam_i = pred_aux[i].w;
    let rho0 = max(u_sim.pbf_params.x, 1e-3);
    let inv_rho0 = 1.0 / rho0;
    let fluid_mass = u_sim.pbf_params.y;
    let mask = u_sim.counts.y;
    let inv_cell = 1.0 / max(u_sim.grid_origin_cell.w, 1e-4);
    let cell = vec3<i32>(floor((xi - u_sim.grid_origin_cell.xyz) * inv_cell));

    var sum = vec3<f32>(0.0);
    var visited: array<u32, 27>;
    var v_len: u32 = 0u;

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let code = part1by2(bitcast<u32>(cell.x + dx + MORTON_BIAS))
                    | (part1by2(bitcast<u32>(cell.y + dy + MORTON_BIAS)) << 1u)
                    | (part1by2(bitcast<u32>(cell.z + dz + MORTON_BIAS)) << 2u);
                let bucket = code & mask;
                var dup = false;
                for (var k: u32 = 0u; k < v_len; k = k + 1u) {
                    if (visited[k] == bucket) { dup = true; break; }
                }
                if (dup) { continue; }
                visited[v_len] = bucket;
                v_len = v_len + 1u;

                let cr = cell_ranges[bucket];
                for (var s: u32 = cr.x; s < cr.y; s = s + 1u) {
                    let j = sorted_indices[s];
                    let pj = sorted_particles[s];
                    let j_kind = mat_kind(pj.flags_color.x);
                    if (j_kind == MAT_GAS) { continue; }
                    let g = sph_spiky_grad(xi - pj.pos_inv_mass.xyz);
                    if (j_kind == MAT_FLUID) {
                        sum = sum + g * ((lam_i + pred_aux[j].w) * fluid_mass);
                    } else {
                        let psi_j = rho0 * pred_aux[n + j].w;
                        sum = sum + g * (lam_i * psi_j);
                        let wj = pj.pos_inv_mass.w;
                        if (wj > 0.0 && lam_i != 0.0) {
                            let react = g * ((-lam_i * inv_rho0) * psi_j * wj);
                            atomicAdd(&react_atomic[j * 3u + 0u], i32(round(react.x * FIXED_SCALE)));
                            atomicAdd(&react_atomic[j * 3u + 1u], i32(round(react.y * FIXED_SCALE)));
                            atomicAdd(&react_atomic[j * 3u + 2u], i32(round(react.z * FIXED_SCALE)));
                        }
                    }
                }
            }
        }
    }

    let dx_i = sum * (p.pos_inv_mass.w * inv_rho0);
    pred_aux[n + i] = vec4<f32>(dx_i, pred_aux[n + i].w);
}

@compute @workgroup_size(64)
fn cs_vellum_apply_delta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = u_sim.counts.x;
    if (i >= n) {
        return;
    }
    var p = particles[i];
    if (is_pinned(p)) {
        return;
    }
    let rx = f32(atomicExchange(&react_atomic[i * 3u + 0u], 0)) / FIXED_SCALE;
    let ry = f32(atomicExchange(&react_atomic[i * 3u + 1u], 0)) / FIXED_SCALE;
    let rz = f32(atomicExchange(&react_atomic[i * 3u + 2u], 0)) / FIXED_SCALE;
    let next_pos = clamp_bounds(p.pos_inv_mass.xyz + pred_aux[n + i].xyz + vec3<f32>(rx, ry, rz));
    p.pos_inv_mass = vec4<f32>(next_pos, p.pos_inv_mass.w);
    particles[i] = p;
}

@compute @workgroup_size(64)
fn cs_vellum_velocity_and_coupling(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = u_sim.counts.x;
    if (i >= n) {
        return;
    }
    var p = particles[i];
    if (is_pinned(p)) {
        p.vel_phase = vec4<f32>(0.0, 0.0, 0.0, p.vel_phase.w);
        particles[i] = p;
        return;
    }

    let dt = max(u_sim.gravity_dt.w, 1e-6);
    let old_pos = pred_aux[2u * n + i].xyz;
    let pos = p.pos_inv_mass.xyz;
    var vel = (pos - old_pos) / dt;

    let eps = 1e-4;
    let bmin = u_sim.bounds_min_rest.xyz;
    let bmax = u_sim.bounds_max_fric.xyz;
    let rest = u_sim.bounds_min_rest.w;
    let damp = clamp(1.0 - u_sim.bounds_max_fric.w, 0.0, 1.0);
    if ((pos.x <= bmin.x + eps && vel.x < 0.0) || (pos.x >= bmax.x - eps && vel.x > 0.0)) {
        vel.x = vel.x * -rest;
        vel.y = vel.y * damp;
        vel.z = vel.z * damp;
    }
    if ((pos.y <= bmin.y + eps && vel.y < 0.0) || (pos.y >= bmax.y - eps && vel.y > 0.0)) {
        vel.y = vel.y * -rest;
        vel.x = vel.x * damp;
        vel.z = vel.z * damp;
    }
    if ((pos.z <= bmin.z + eps && vel.z < 0.0) || (pos.z >= bmax.z - eps && vel.z > 0.0)) {
        vel.z = vel.z * -rest;
        vel.x = vel.x * damp;
        vel.y = vel.y * damp;
    }

    let kind = mat_kind(p.flags_color.x);
    let fluid_vol = u_sim.pbf_params.y / max(u_sim.pbf_params.x, 1e-3);

    if (kind == MAT_CLOTH) {
        let mask = u_sim.counts.y;
        let inv_cell = 1.0 / max(u_sim.grid_origin_cell.w, 1e-4);
        let cell = vec3<i32>(floor((pos - u_sim.grid_origin_cell.xyz) * inv_cell));
        var v_fluid = vec3<f32>(0.0);
        var w_sum: f32 = 0.0;
        var visited: array<u32, 27>;
        var v_len: u32 = 0u;
        for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
            for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
                for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                    let code = part1by2(bitcast<u32>(cell.x + dx + MORTON_BIAS))
                        | (part1by2(bitcast<u32>(cell.y + dy + MORTON_BIAS)) << 1u)
                        | (part1by2(bitcast<u32>(cell.z + dz + MORTON_BIAS)) << 2u);
                    let bucket = code & mask;
                    var dup = false;
                    for (var k: u32 = 0u; k < v_len; k = k + 1u) {
                        if (visited[k] == bucket) { dup = true; break; }
                    }
                    if (dup) { continue; }
                    visited[v_len] = bucket;
                    v_len = v_len + 1u;

                    let cr = cell_ranges[bucket];
                    for (var s: u32 = cr.x; s < cr.y; s = s + 1u) {
                        let pj = sorted_particles[s];
                        if (mat_kind(pj.flags_color.x) != MAT_FLUID) { continue; }
                        let off = pos - pj.pos_inv_mass.xyz;
                        let w = sph_poly6(dot(off, off)) * fluid_vol;
                        if (w > 0.0) {
                            v_fluid = v_fluid + pj.vel_phase.xyz * w;
                            w_sum = w_sum + w;
                        }
                    }
                }
            }
        }
        if (w_sum > 1e-6) {
            let v_mean = v_fluid / w_sum;
            p.vel_phase.w = clamp(p.vel_phase.w + u_sim.coupling_params.w * dt * min(w_sum, 1.0), 0.0, 1.0);
            let blend = 1.0 - exp(-u_sim.coupling_params.z * dt * min(w_sum, 2.0));
            vel = vel + (v_mean - vel) * blend;
        }
    } else if (kind == MAT_SOFT) {
        // Oriented particle local moment regularization using polar decomposition
        let q = p.pred_quat;
        let xx = q.x * q.x; let yy = q.y * q.y; let zz = q.z * q.z;
        let xy = q.x * q.y; let xz = q.x * q.z; let yz = q.y * q.z;
        let wx = q.w * q.x; let wy = q.w * q.y; let wz = q.w * q.z;
        let r_prev = mat3x3<f32>(
            vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
            vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
            vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
        );
        let r_clean = polar_decomp_3x3(r_prev);
        let tr = r_clean[0].x + r_clean[1].y + r_clean[2].z;
        if (tr > 0.0) {
            let s = 0.5 / sqrt(max(tr + 1.0, 1e-20));
            p.pred_quat = normalize(vec4<f32>(
                (r_clean[1].z - r_clean[2].y) * s,
                (r_clean[2].x - r_clean[0].z) * s,
                (r_clean[0].y - r_clean[1].x) * s,
                0.25 / s,
            ));
        }
    }

    p.vel_phase = vec4<f32>(vel, p.vel_phase.w);
    particles[i] = p;
}

@compute @workgroup_size(64)
fn cs_vellum_visc_prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = u_sim.counts.x;
    if (i >= n) {
        return;
    }
    let p = particles[i];
    let v = p.vel_phase.xyz;
    visc_buf[n + i] = vec4<f32>(v, 0.0);
    visc_buf[2u * n + i] = vec4<f32>(v, 0.0);
    if (mat_kind(p.flags_color.x) != MAT_FLUID) {
        visc_buf[i] = vec4<f32>(v, -1.0);
        return;
    }

    let xi = p.pos_inv_mass.xyz;
    let fluid_vol = u_sim.pbf_params.y / max(u_sim.pbf_params.x, 1e-3);
    let mask = u_sim.counts.y;
    let inv_cell = 1.0 / max(u_sim.grid_origin_cell.w, 1e-4);
    let cell = vec3<i32>(floor((xi - u_sim.grid_origin_cell.xyz) * inv_cell));

    var w_sum: f32 = 0.0;
    var visited: array<u32, 27>;
    var v_len: u32 = 0u;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let code = part1by2(bitcast<u32>(cell.x + dx + MORTON_BIAS))
                    | (part1by2(bitcast<u32>(cell.y + dy + MORTON_BIAS)) << 1u)
                    | (part1by2(bitcast<u32>(cell.z + dz + MORTON_BIAS)) << 2u);
                let bucket = code & mask;
                var dup = false;
                for (var k: u32 = 0u; k < v_len; k = k + 1u) {
                    if (visited[k] == bucket) { dup = true; break; }
                }
                if (dup) { continue; }
                visited[v_len] = bucket;
                v_len = v_len + 1u;

                let cr = cell_ranges[bucket];
                for (var s: u32 = cr.x; s < cr.y; s = s + 1u) {
                    let j = sorted_indices[s];
                    if (j == i) { continue; }
                    let off = xi - sorted_particles[s].pos_inv_mass.xyz;
                    w_sum = w_sum + sph_poly6(dot(off, off)) * fluid_vol;
                }
            }
        }
    }
    visc_buf[i] = vec4<f32>(v, w_sum);
}

@compute @workgroup_size(64)
fn cs_vellum_visc_sweep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = u_sim.counts.x;
    if (i >= n) {
        return;
    }
    let rhs = visc_buf[i];
    if (rhs.w < 0.0) {
        return;
    }
    let p = particles[i];
    let xi = p.pos_inv_mass.xyz;
    let fluid_vol = u_sim.pbf_params.y / max(u_sim.pbf_params.x, 1e-3);
    let mask = u_sim.counts.y;
    let inv_cell = 1.0 / max(u_sim.grid_origin_cell.w, 1e-4);
    let cell = vec3<i32>(floor((xi - u_sim.grid_origin_cell.xyz) * inv_cell));
    let ping_off = u_sim.counts.z;
    let pong_off = u_sim.counts.w;
    let rate = u_sim.pbf_params.w;

    var sum = vec3<f32>(0.0);
    var visited: array<u32, 27>;
    var v_len: u32 = 0u;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let code = part1by2(bitcast<u32>(cell.x + dx + MORTON_BIAS))
                    | (part1by2(bitcast<u32>(cell.y + dy + MORTON_BIAS)) << 1u)
                    | (part1by2(bitcast<u32>(cell.z + dz + MORTON_BIAS)) << 2u);
                let bucket = code & mask;
                var dup = false;
                for (var k: u32 = 0u; k < v_len; k = k + 1u) {
                    if (visited[k] == bucket) { dup = true; break; }
                }
                if (dup) { continue; }
                visited[v_len] = bucket;
                v_len = v_len + 1u;

                let cr = cell_ranges[bucket];
                for (var s: u32 = cr.x; s < cr.y; s = s + 1u) {
                    let j = sorted_indices[s];
                    if (j == i) { continue; }
                    let pj = sorted_particles[s];
                    let off = xi - pj.pos_inv_mass.xyz;
                    let w = sph_poly6(dot(off, off)) * fluid_vol;
                    let vj = select(pj.vel_phase.xyz, visc_buf[ping_off + j].xyz, mat_kind(pj.flags_color.x) == MAT_FLUID);
                    sum = sum + vj * w;
                }
            }
        }
    }
    let solved = (rhs.xyz + sum * rate) / (1.0 + rhs.w * rate);
    visc_buf[pong_off + i] = vec4<f32>(solved, 0.0);
}

@compute @workgroup_size(64)
fn cs_vellum_visc_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = u_sim.counts.x;
    if (i >= n) {
        return;
    }
    if (visc_buf[i].w < 0.0) {
        return;
    }
    var p = particles[i];
    if (!is_pinned(p)) {
        let ping_off = u_sim.counts.z;
        p.vel_phase = vec4<f32>(visc_buf[ping_off + i].xyz, p.vel_phase.w);
        particles[i] = p;
    }
}
"#;

// ============================================================================
// 5. Brick-Skipped `8x8x8` Zhu-Bridson 3D `SurfaceField` + Beer-Lambert Raymarch
// ============================================================================

/// Configuration for the brick-skipped `8x8x8` Zhu-Bridson 3D `SurfaceField` (`Rgba16Float`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceFieldConfig {
    /// 3D grid resolution `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// World-space minimum corner `(x0, y0, z0)` in meters.
    pub origin: [f32; 3],
    /// Isotropic voxel spacing in meters.
    pub voxel_size: f32,
    /// Surface radius around an isolated particle (meters).
    pub surface_radius: f32,
    /// Nominal particle spacing (meters) used to scale Gaussian blur sigma & volume fraction.
    pub particle_spacing: f32,
    /// Velocity motion-stretch duration (seconds, capped at `3 * particle_spacing`; `0.0` disables).
    pub motion_stretch: f32,
    /// Height liquid climbs up wetted walls to form a meniscus (meters).
    pub meniscus_height: f32,
    /// Horizontal reach of the meniscus from wetted walls (meters).
    pub meniscus_width: f32,
    /// Maximum band value in voxels (`6.0` default).
    pub field_band: f32,
}

impl Default for SurfaceFieldConfig {
    fn default() -> Self {
        Self {
            dims: [24, 24, 24],
            origin: [-0.6, 0.0, -0.6],
            voxel_size: 0.05,
            surface_radius: 0.125,
            particle_spacing: 0.05,
            motion_stretch: 0.016,
            meniscus_height: 0.08,
            meniscus_width: 0.12,
            field_band: SURFACE_FIELD_BAND,
        }
    }
}

impl SurfaceFieldConfig {
    /// Total number of voxels in the 3D field.
    #[must_use]
    pub const fn voxel_count(&self) -> usize {
        (self.dims[0] as usize) * (self.dims[1] as usize) * (self.dims[2] as usize)
    }

    /// Number of `8x8x8` bricks `[bx, by, bz]`.
    #[must_use]
    pub const fn brick_dims(&self) -> [u32; 3] {
        [
            self.dims[0].div_ceil(SURFACE_BRICK_DIM),
            self.dims[1].div_ceil(SURFACE_BRICK_DIM),
            self.dims[2].div_ceil(SURFACE_BRICK_DIM),
        ]
    }

    /// Total number of `8x8x8` bricks.
    #[must_use]
    pub const fn brick_count(&self) -> usize {
        let b = self.brick_dims();
        (b[0] as usize) * (b[1] as usize) * (b[2] as usize)
    }

    /// World-space extent `[dx, dy, dz]`.
    #[must_use]
    pub fn extent(&self) -> [f32; 3] {
        [
            self.dims[0] as f32 * self.voxel_size,
            self.dims[1] as f32 * self.voxel_size,
            self.dims[2] as f32 * self.voxel_size,
        ]
    }

    /// Compute separable 1D Gaussian half-kernel radius `taps` and normalized weights `[-taps..=taps]`.
    #[must_use]
    pub fn gaussian_kernel(&self) -> (usize, Vec<f32>) {
        let sigma = (0.75 * self.particle_spacing / self.voxel_size.max(1e-5)).max(0.25);
        let taps = (2.5 * sigma).ceil().clamp(2.0, 6.0) as usize;
        let mut weights = Vec::with_capacity(taps * 2 + 1);
        let mut sum = 0.0f32;
        for k in 0..=(taps * 2) {
            let d = k as f32 - taps as f32;
            let w = (-(d * d) / (2.0 * sigma * sigma)).exp();
            weights.push(w);
            sum += w;
        }
        for w in &mut weights {
            *w /= sum;
        }
        (taps, weights)
    }
}

/// Axis-aligned wetted solid collider box for `SurfaceField` meniscus wall-climb and carving.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SurfaceWallBox {
    pub min_pad: [f32; 4],
    pub max_pad: [f32; 4],
}

impl SurfaceWallBox {
    /// Construct a wetted wall AABB `[min, max]`.
    #[must_use]
    pub const fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self {
            min_pad: [min[0], min[1], min[2], 0.0],
            max_pad: [max[0], max[1], max[2], 0.0],
        }
    }

    /// Signed distance from point `p` to this box (negative inside, positive outside).
    #[inline]
    #[must_use]
    pub fn signed_distance(&self, p: [f32; 3]) -> f32 {
        let cx = 0.5 * (self.min_pad[0] + self.max_pad[0]);
        let cy = 0.5 * (self.min_pad[1] + self.max_pad[1]);
        let cz = 0.5 * (self.min_pad[2] + self.max_pad[2]);
        let hx = 0.5 * (self.max_pad[0] - self.min_pad[0]);
        let hy = 0.5 * (self.max_pad[1] - self.min_pad[1]);
        let hz = 0.5 * (self.max_pad[2] - self.min_pad[2]);
        let qx = (p[0] - cx).abs() - hx;
        let qy = (p[1] - cy).abs() - hy;
        let qz = (p[2] - cz).abs() - hz;
        let ox = qx.max(0.0);
        let oy = qy.max(0.0);
        let oz = qz.max(0.0);
        (ox * ox + oy * oy + oz * oz).sqrt() + qx.max(qy).max(qz).min(0.0)
    }
}

/// CPU reference implementation of the brick-skipped `8x8x8` Zhu-Bridson `SurfaceField`.
///
/// Returns `[phi_voxels, volume_fraction, wall_proximity, 1.0]` per voxel in `z * nx * ny + y * nx + x` order.
#[must_use]
pub fn compute_surface_field_cpu(
    particles: &[GpuVellumParticle],
    walls: &[SurfaceWallBox],
    cfg: &SurfaceFieldConfig,
) -> Vec<[f32; 4]> {
    let [nx, ny, nz] = cfg.dims;
    let [bx, by, bz] = cfg.brick_dims();
    let count = cfg.voxel_count();
    let brick_count = cfg.brick_count();
    let inv_voxel = 1.0 / cfg.voxel_size.max(1e-5);
    let volume_scale = (cfg.particle_spacing / cfg.voxel_size.max(1e-5)).powi(3);

    let mut splat_sums = vec![[0.0f32; 4]; count];
    let mut splat_solid = vec![0.0f32; count];
    let mut marked = vec![0u32; brick_count];
    let mut active = vec![0u32; brick_count];

    let brick_idx = |cx: u32, cy: u32, cz: u32| -> usize {
        let ix = cx / SURFACE_BRICK_DIM;
        let iy = cy / SURFACE_BRICK_DIM;
        let iz = cz / SURFACE_BRICK_DIM;
        ((iz * by + iy) * bx + ix) as usize
    };
    let voxel_idx = |cx: u32, cy: u32, cz: u32| -> usize { ((cz * ny + cy) * nx + cx) as usize };

    // 1. Trilinear CIC splat with optional 3-tap velocity motion stretch
    let samples = if cfg.motion_stretch > 0.0 { 3 } else { 1 };
    let max_trail = 3.0 * cfg.particle_spacing;

    for p in particles {
        let kind = p.material_kind();
        if kind == VellumMaterialKind::GasSmoke {
            continue;
        }
        let is_fluid = kind == VellumMaterialKind::FluidPbf;
        let p_samples = if is_fluid { samples } else { 1 };
        let pos = p.position();
        let vel = p.velocity();
        let mut trail = v3_mul(vel, cfg.motion_stretch);
        let t_len = v3_len(trail);
        if t_len > max_trail && t_len > 1e-8 {
            trail = v3_mul(trail, max_trail / t_len);
        }

        for s in 0..p_samples {
            let frac = if p_samples > 1 {
                s as f32 / (p_samples - 1) as f32
            } else {
                0.0
            };
            let at = v3_sub(pos, v3_mul(trail, frac));
            let gx = (at[0] - cfg.origin[0]) * inv_voxel - 0.5;
            let gy = (at[1] - cfg.origin[1]) * inv_voxel - 0.5;
            let gz = (at[2] - cfg.origin[2]) * inv_voxel - 0.5;

            if gx < 0.0
                || gy < 0.0
                || gz < 0.0
                || gx >= (nx - 1) as f32
                || gy >= (ny - 1) as f32
                || gz >= (nz - 1) as f32
            {
                continue;
            }

            let base_x = gx.floor() as u32;
            let base_y = gy.floor() as u32;
            let base_z = gz.floor() as u32;
            let fx = gx - base_x as f32;
            let fy = gy - base_y as f32;
            let fz = gz - base_z as f32;

            marked[brick_idx(base_x, base_y, base_z)] = 1;

            let inv_samples = 1.0 / p_samples as f32;
            for oz in 0..2u32 {
                let wz = if oz == 1 { fz } else { 1.0 - fz };
                for oy in 0..2u32 {
                    let wy = if oy == 1 { fy } else { 1.0 - fy };
                    for ox in 0..2u32 {
                        let wx = if ox == 1 { fx } else { 1.0 - fx };
                        let w = wx * wy * wz * inv_samples;
                        let cell = voxel_idx(base_x + ox, base_y + oy, base_z + oz);
                        if is_fluid {
                            splat_sums[cell][0] += w;
                            splat_sums[cell][1] += w * (fx - ox as f32);
                            splat_sums[cell][2] += w * (fy - oy as f32);
                            splat_sums[cell][3] += w * (fz - oz as f32);
                        } else {
                            splat_solid[cell] += w;
                        }
                    }
                }
            }
        }
    }

    // 2. Expand active 8x8x8 bricks by 1-brick halo
    for iz in 0..bz {
        for iy in 0..by {
            for ix in 0..bx {
                let mut any = 0u32;
                for dz in -1..=1i32 {
                    for dy in -1..=1i32 {
                        for dx in -1..=1i32 {
                            let nx_b = ix as i32 + dx;
                            let ny_b = iy as i32 + dy;
                            let nz_b = iz as i32 + dz;
                            if nx_b >= 0
                                && ny_b >= 0
                                && nz_b >= 0
                                && nx_b < bx as i32
                                && ny_b < by as i32
                                && nz_b < bz as i32
                            {
                                let flat =
                                    ((nz_b as u32 * by + ny_b as u32) * bx + nx_b as u32) as usize;
                                any = any.max(marked[flat]);
                            }
                        }
                    }
                }
                active[((iz * by + iy) * bx + ix) as usize] = any;
            }
        }
    }

    // 3. Wall proximity & signed distance
    let mut wall_prox_dist = vec![[0.0f32, 1e3]; count];
    if !walls.is_empty() {
        let width = cfg.meniscus_width.max(1e-5);
        for cz in 0..nz {
            for cy in 0..ny {
                for cx in 0..nx {
                    let p = [
                        cfg.origin[0] + (cx as f32 + 0.5) * cfg.voxel_size,
                        cfg.origin[1] + (cy as f32 + 0.5) * cfg.voxel_size,
                        cfg.origin[2] + (cz as f32 + 0.5) * cfg.voxel_size,
                    ];
                    let mut nearest = 1e3f32;
                    for wb in walls {
                        nearest = nearest.min(wb.signed_distance(p));
                    }
                    let prox = (-nearest.max(0.0) / width).exp();
                    wall_prox_dist[voxel_idx(cx, cy, cz)] = [prox, nearest];
                }
            }
        }
    }

    // 4. Separable 3D Gaussian blur skipping inactive 8x8x8 bricks
    let (taps, weights) = cfg.gaussian_kernel();
    let taps_i = taps as i32;
    let mut buf_a = vec![[0.0f32; 4]; count];
    let mut sa = vec![0.0f32; count];
    let mut buf_b = vec![[0.0f32; 4]; count];
    let mut sb = vec![0.0f32; count];

    // Blur X
    for cz in 0..nz {
        for cy in 0..ny {
            for cx in 0..nx {
                let idx = voxel_idx(cx, cy, cz);
                if active[brick_idx(cx, cy, cz)] == 0 {
                    continue;
                }
                let mut sum = [0.0f32; 4];
                let mut s_sum = 0.0f32;
                for k in -taps_i..=taps_i {
                    let nx_i = cx as i32 + k;
                    if nx_i >= 0 && nx_i < nx as i32 {
                        let j = voxel_idx(nx_i as u32, cy, cz);
                        let s = splat_sums[j];
                        let w = weights[(k + taps_i) as usize];
                        sum[0] += s[0] * w;
                        sum[1] += (s[1] + k as f32 * s[0]) * w;
                        sum[2] += s[2] * w;
                        sum[3] += s[3] * w;
                        s_sum += splat_solid[j] * w;
                    }
                }
                buf_a[idx] = sum;
                sa[idx] = s_sum;
            }
        }
    }

    // Blur Y
    for cz in 0..nz {
        for cy in 0..ny {
            for cx in 0..nx {
                let idx = voxel_idx(cx, cy, cz);
                if active[brick_idx(cx, cy, cz)] == 0 {
                    continue;
                }
                let mut sum = [0.0f32; 4];
                let mut s_sum = 0.0f32;
                for k in -taps_i..=taps_i {
                    let ny_i = cy as i32 + k;
                    if ny_i >= 0 && ny_i < ny as i32 {
                        let j = voxel_idx(cx, ny_i as u32, cz);
                        let s = buf_a[j];
                        let w = weights[(k + taps_i) as usize];
                        sum[0] += s[0] * w;
                        sum[1] += s[1] * w;
                        sum[2] += (s[2] + k as f32 * s[0]) * w;
                        sum[3] += s[3] * w;
                        s_sum += sa[j] * w;
                    }
                }
                buf_b[idx] = sum;
                sb[idx] = s_sum;
            }
        }
    }

    // Blur Z + Zhu-Bridson phi + meniscus wall-climb
    let mut out = vec![[cfg.field_band, 0.0, 0.0, 1.0]; count];
    let radius_voxels = cfg.surface_radius * inv_voxel;
    let lift_voxels = cfg.meniscus_height * inv_voxel;

    for cz in 0..nz {
        for cy in 0..ny {
            for cx in 0..nx {
                let idx = voxel_idx(cx, cy, cz);
                if active[brick_idx(cx, cy, cz)] == 0 {
                    continue;
                }
                let mut sum = [0.0f32; 4];
                let mut s_sum = 0.0f32;
                for k in -taps_i..=taps_i {
                    let nz_i = cz as i32 + k;
                    if nz_i >= 0 && nz_i < nz as i32 {
                        let j = voxel_idx(cx, cy, nz_i as u32);
                        let s = buf_b[j];
                        let w = weights[(k + taps_i) as usize];
                        sum[0] += s[0] * w;
                        sum[1] += s[1] * w;
                        sum[2] += s[2] * w;
                        sum[3] += (s[3] + k as f32 * s[0]) * w;
                        s_sum += sb[j] * w;
                    }
                }

                let w = sum[0];
                let mut phi = if w > 1e-5 {
                    let mean = [sum[1] / w, sum[2] / w, sum[3] / w];
                    (v3_len(mean) - radius_voxels).min(cfg.field_band)
                } else {
                    cfg.field_band
                };

                let [wall_prox, wall_dist] = wall_prox_dist[idx];
                let solid_prox = (s_sum * volume_scale * 1.5).clamp(0.0, 1.0);
                let proximity = solid_prox.max(wall_prox);

                let reach = (1.0 - phi / (lift_voxels * 1.5).max(1e-5)).clamp(0.0, 1.0);
                phi -= lift_voxels * proximity * reach * reach;
                if !walls.is_empty() {
                    phi = phi.max(-wall_dist * inv_voxel);
                }

                out[idx] = [
                    phi.clamp(-cfg.field_band, cfg.field_band),
                    (w * volume_scale).min(4.0),
                    proximity,
                    1.0,
                ];
            }
        }
    }

    out
}

/// WGSL compute shader for brick-skipped `8x8x8` Zhu-Bridson `SurfaceField` generation into `Rgba16Float`.
pub const VELLUM_SURFACE_FIELD_WGSL: &str = r#"
const FIXED: f32 = 65536.0;
const BRICK: u32 = 8u;
const MAT_FLUID: u32 = 0u;
const MAT_GAS: u32 = 3u;

struct GpuVellumParticle {
    pos_inv_mass: vec4<f32>,
    vel_phase: vec4<f32>,
    pred_quat: vec4<f32>,
    flags_color: vec4<u32>,
};

struct SurfaceWallBox {
    min_pad: vec4<f32>,
    max_pad: vec4<f32>,
};

struct SurfaceFieldUniforms {
    origin_voxel: vec4<f32>,      // xyz = origin, w = voxel_size
    dims_count: vec4<u32>,        // xyz = dims, w = particle_count
    brick_dims_walls: vec4<u32>,  // xyz = brick_dims, w = wall_count
    field_params: vec4<f32>,      // x = radius_voxels, y = meniscus_lift_voxels, z = meniscus_width, w = field_band
    stretch_params: vec4<f32>,    // x = motion_stretch, y = max_stretch_len, z = volume_scale, w = taps_f32
    blur_weights_0: vec4<f32>,    // center, +1, +2, +3
    blur_weights_1: vec4<f32>,    // +4, +5, +6, unused
};

@group(0) @binding(0) var<uniform> u_sf: SurfaceFieldUniforms;
@group(0) @binding(1) var<storage, read> particles: array<GpuVellumParticle>;
@group(0) @binding(2) var<storage, read_write> splat_atomic: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> bricks: array<u32>;
@group(0) @binding(4) var<storage, read_write> blur_a: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> blur_b: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> blur_solid: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> walls_buf: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read> wall_boxes: array<SurfaceWallBox>;
@group(0) @binding(9) var output_tex: texture_storage_3d<rgba16float, write>;

fn voxel_count() -> u32 {
    return u_sf.dims_count.x * u_sf.dims_count.y * u_sf.dims_count.z;
}

fn brick_count() -> u32 {
    return u_sf.brick_dims_walls.x * u_sf.brick_dims_walls.y * u_sf.brick_dims_walls.z;
}

fn index_of(c: vec3<u32>) -> u32 {
    return (c.z * u_sf.dims_count.y + c.y) * u_sf.dims_count.x + c.x;
}

fn cell_of(i: u32) -> vec3<u32> {
    let nx = u_sf.dims_count.x;
    let ny = u_sf.dims_count.y;
    let x = i % nx;
    let y = (i / nx) % ny;
    let z = i / (nx * ny);
    return vec3<u32>(x, y, z);
}

fn brick_of(c: vec3<u32>) -> u32 {
    let bx = u_sf.brick_dims_walls.x;
    let by = u_sf.brick_dims_walls.y;
    return ((c.z / BRICK) * by + (c.y / BRICK)) * bx + (c.x / BRICK);
}

fn blur_weight(abs_k: i32) -> f32 {
    switch (abs_k) {
        case 0: { return u_sf.blur_weights_0.x; }
        case 1: { return u_sf.blur_weights_0.y; }
        case 2: { return u_sf.blur_weights_0.z; }
        case 3: { return u_sf.blur_weights_0.w; }
        case 4: { return u_sf.blur_weights_1.x; }
        case 5: { return u_sf.blur_weights_1.y; }
        case 6: { return u_sf.blur_weights_1.z; }
        default: { return 0.0; }
    }
}

fn box_sdf(p: vec3<f32>, b: SurfaceWallBox) -> f32 {
    let c = 0.5 * (b.min_pad.xyz + b.max_pad.xyz);
    let h = 0.5 * (b.max_pad.xyz - b.min_pad.xyz);
    let q = abs(p - c) - h;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

@compute @workgroup_size(64)
fn cs_surface_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let vc = voxel_count();
    if (i < vc) {
        atomicStore(&splat_atomic[i], 0);
        atomicStore(&splat_atomic[vc + i], 0);
        atomicStore(&splat_atomic[2u * vc + i], 0);
        atomicStore(&splat_atomic[3u * vc + i], 0);
        atomicStore(&splat_atomic[4u * vc + i], 0);
        blur_a[i] = vec4<f32>(0.0);
        blur_b[i] = vec4<f32>(0.0);
        blur_solid[i] = vec2<f32>(0.0);
    }
    let bc = brick_count();
    if (i < bc) {
        bricks[i] = 0u;
        bricks[bc + i] = 0u;
    }
}

@compute @workgroup_size(64)
fn cs_surface_walls(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let vc = voxel_count();
    if (i >= vc) {
        return;
    }
    let wc = u_sf.brick_dims_walls.w;
    if (wc == 0u) {
        walls_buf[i] = vec2<f32>(0.0, 1000.0);
        return;
    }
    let c = cell_of(i);
    let p = u_sf.origin_voxel.xyz + (vec3<f32>(c) + vec3<f32>(0.5)) * u_sf.origin_voxel.w;
    var nearest: f32 = 1000.0;
    for (var w: u32 = 0u; w < wc; w = w + 1u) {
        nearest = min(nearest, box_sdf(p, wall_boxes[w]));
    }
    let prox = exp(-max(nearest, 0.0) / max(u_sf.field_params.z, 1e-5));
    walls_buf[i] = vec2<f32>(prox, nearest);
}

@compute @workgroup_size(64)
fn cs_surface_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_sf.dims_count.w) {
        return;
    }
    let p = particles[idx];
    let kind = p.flags_color.x & 3u;
    if (kind == MAT_GAS) {
        return;
    }
    let is_fluid = (kind == MAT_FLUID);
    let vc = voxel_count();
    let inv_voxel = 1.0 / max(u_sf.origin_voxel.w, 1e-5);
    let dims_f = vec3<f32>(u_sf.dims_count.xyz);
    let stretch = u_sf.stretch_params.x;
    let samples = select(1u, 3u, is_fluid && stretch > 0.0);

    var trail = p.vel_phase.xyz * stretch;
    let t_len = length(trail);
    if (t_len > u_sf.stretch_params.y && t_len > 1e-8) {
        trail = trail * (u_sf.stretch_params.y / t_len);
    }

    for (var s: u32 = 0u; s < samples; s = s + 1u) {
        let frac = select(0.0, f32(s) / f32(samples - 1u), samples > 1u);
        let at = p.pos_inv_mass.xyz - trail * frac;
        let g = (at - u_sf.origin_voxel.xyz) * inv_voxel - vec3<f32>(0.5);
        if (any(g < vec3<f32>(0.0)) || any(g >= dims_f - vec3<f32>(1.0))) {
            continue;
        }
        let base_f = floor(g);
        let base = vec3<u32>(base_f);
        let f = g - base_f;

        let b_idx = brick_of(base);
        if (bricks[b_idx] == 0u) {
            bricks[b_idx] = 1u;
        }

        let inv_s = 1.0 / f32(samples);
        for (var oz: u32 = 0u; oz < 2u; oz = oz + 1u) {
            let wz = select(1.0 - f.z, f.z, oz == 1u);
            for (var oy: u32 = 0u; oy < 2u; oy = oy + 1u) {
                let wy = select(1.0 - f.y, f.y, oy == 1u);
                for (var ox: u32 = 0u; ox < 2u; ox = ox + 1u) {
                    let wx = select(1.0 - f.x, f.x, ox == 1u);
                    let w = wx * wy * wz * inv_s;
                    let cell = index_of(base + vec3<u32>(ox, oy, oz));
                    if (is_fluid) {
                        atomicAdd(&splat_atomic[cell], i32(round(w * FIXED)));
                        atomicAdd(&splat_atomic[vc + cell], i32(round(w * (f.x - f32(ox)) * FIXED)));
                        atomicAdd(&splat_atomic[2u * vc + cell], i32(round(w * (f.y - f32(oy)) * FIXED)));
                        atomicAdd(&splat_atomic[3u * vc + cell], i32(round(w * (f.z - f32(oz)) * FIXED)));
                    } else {
                        atomicAdd(&splat_atomic[4u * vc + cell], i32(round(w * FIXED)));
                    }
                }
            }
        }
    }
}

@compute @workgroup_size(64)
fn cs_surface_expand_bricks(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let bc = brick_count();
    if (b >= bc) {
        return;
    }
    let bx = u_sf.brick_dims_walls.x;
    let by = u_sf.brick_dims_walls.y;
    let bz = u_sf.brick_dims_walls.z;
    let c = vec3<i32>(i32(b % bx), i32((b / bx) % by), i32(b / (bx * by)));
    var any_active: u32 = 0u;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let n = c + vec3<i32>(dx, dy, dz);
                if (all(n >= vec3<i32>(0)) && all(n < vec3<i32>(i32(bx), i32(by), i32(bz)))) {
                    let flat = (u32(n.z) * by + u32(n.y)) * bx + u32(n.x);
                    any_active = max(any_active, bricks[flat]);
                }
            }
        }
    }
    bricks[bc + b] = any_active;
}

@compute @workgroup_size(64)
fn cs_surface_blur_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let vc = voxel_count();
    if (i >= vc) {
        return;
    }
    let cell = cell_of(i);
    let bc = brick_count();
    if (bricks[bc + brick_of(cell)] == 0u) {
        return;
    }
    let taps = i32(u_sf.stretch_params.w);
    let nx = i32(u_sf.dims_count.x);
    var sum = vec4<f32>(0.0);
    var s_sum: f32 = 0.0;
    for (var k: i32 = -taps; k <= taps; k = k + 1) {
        let n_x = i32(cell.x) + k;
        if (n_x >= 0 && n_x < nx) {
            let j = index_of(vec3<u32>(u32(n_x), cell.y, cell.z));
            let s = vec4<f32>(
                f32(atomicLoad(&splat_atomic[j])),
                f32(atomicLoad(&splat_atomic[vc + j])),
                f32(atomicLoad(&splat_atomic[2u * vc + j])),
                f32(atomicLoad(&splat_atomic[3u * vc + j])),
            ) / FIXED;
            let solid_s = f32(atomicLoad(&splat_atomic[4u * vc + j])) / FIXED;
            let w = blur_weight(abs(k));
            let rebased = vec4<f32>(s.x, s.y + f32(k) * s.x, s.z, s.w);
            sum = sum + rebased * w;
            s_sum = s_sum + solid_s * w;
        }
    }
    blur_a[i] = sum;
    blur_solid[i].x = s_sum;
}

@compute @workgroup_size(64)
fn cs_surface_blur_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let vc = voxel_count();
    if (i >= vc) {
        return;
    }
    let cell = cell_of(i);
    let bc = brick_count();
    if (bricks[bc + brick_of(cell)] == 0u) {
        return;
    }
    let taps = i32(u_sf.stretch_params.w);
    let ny = i32(u_sf.dims_count.y);
    var sum = vec4<f32>(0.0);
    var s_sum: f32 = 0.0;
    for (var k: i32 = -taps; k <= taps; k = k + 1) {
        let n_y = i32(cell.y) + k;
        if (n_y >= 0 && n_y < ny) {
            let j = index_of(vec3<u32>(cell.x, u32(n_y), cell.z));
            let s = blur_a[j];
            let w = blur_weight(abs(k));
            let rebased = vec4<f32>(s.x, s.y, s.z + f32(k) * s.x, s.w);
            sum = sum + rebased * w;
            s_sum = s_sum + blur_solid[j].x * w;
        }
    }
    blur_b[i] = sum;
    blur_solid[i].y = s_sum;
}

@compute @workgroup_size(64)
fn cs_surface_blur_z(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let vc = voxel_count();
    if (i >= vc) {
        return;
    }
    let cell = cell_of(i);
    let bc = brick_count();
    let band = u_sf.field_params.w;

    if (bricks[bc + brick_of(cell)] == 0u) {
        textureStore(output_tex, vec3<i32>(cell), vec4<f32>(band, 0.0, 0.0, 1.0));
        return;
    }

    let taps = i32(u_sf.stretch_params.w);
    let nz = i32(u_sf.dims_count.z);
    var sum = vec4<f32>(0.0);
    var s_sum: f32 = 0.0;
    for (var k: i32 = -taps; k <= taps; k = k + 1) {
        let n_z = i32(cell.z) + k;
        if (n_z >= 0 && n_z < nz) {
            let j = index_of(vec3<u32>(cell.x, cell.y, u32(n_z)));
            let s = blur_b[j];
            let w = blur_weight(abs(k));
            let rebased = vec4<f32>(s.x, s.y, s.z, s.w + f32(k) * s.x);
            sum = sum + rebased * w;
            s_sum = s_sum + blur_solid[j].y * w;
        }
    }

    let w = sum.x;
    let radius = u_sf.field_params.x;
    var phi = select(band, min(length(sum.yzw / max(w, 1e-8)) - radius, band), w > 1e-5);

    let wall_info = walls_buf[i];
    let solid_prox = clamp(s_sum * u_sf.stretch_params.z * 1.5, 0.0, 1.0);
    let proximity = max(solid_prox, wall_info.x);
    let lift = u_sf.field_params.y;
    let reach = clamp(1.0 - phi / max(lift * 1.5, 1e-5), 0.0, 1.0);
    phi = phi - lift * proximity * reach * reach;
    if (u_sf.brick_dims_walls.w > 0u) {
        phi = max(phi, -wall_info.y / max(u_sf.origin_voxel.w, 1e-5));
    }

    let vol_frac = min(w * u_sf.stretch_params.z, 4.0);
    textureStore(
        output_tex,
        vec3<i32>(cell),
        vec4<f32>(clamp(phi, -band, band), vol_frac, proximity, 1.0),
    );
}
"#;

/// Optical appearance parameters for Beer-Lambert raymarched fluid rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceAppearance {
    /// Linear RGB color white light approaches after crossing `attenuation_distance`.
    pub color: [f32; 3],
    /// Beer-Lambert attenuation distance in meters.
    pub attenuation_distance: f32,
    /// Subsurface in-scattering factor `[0, 1]`.
    pub scattering: f32,
    /// Index of refraction (`1.333` for water).
    pub ior: f32,
    /// Microfacet GGX surface roughness `[0.02, 1.0]`.
    pub roughness: f32,
    /// Sky/environment reflection multiplier.
    pub env_intensity: f32,
    /// Normalized direction toward key light.
    pub sun_direction: [f32; 3],
    /// Linear RGB sun intensity.
    pub sun_color: [f32; 3],
}

impl Default for SurfaceAppearance {
    fn default() -> Self {
        Self {
            color: [0.16, 0.56, 0.69],
            attenuation_distance: 0.6,
            scattering: 0.08,
            ior: 1.333,
            roughness: 0.04,
            env_intensity: 1.0,
            sun_direction: [0.35, 0.85, 0.39],
            sun_color: [3.0, 2.85, 2.6],
        }
    }
}

/// WGSL shader for Beer-Lambert + Snell refraction + GGX raymarching of the `Rgba16Float` 3D `SurfaceField`.
///
/// Includes both `cs_raymarch_surface` (headless compute raymarcher) and `vs_proxy_box` / `fs_proxy_box`
/// (hardware back-face proxy-box fragment shader).
pub const VELLUM_SURFACE_RAYMARCH_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const MAX_STEPS: i32 = 96;
const THICKNESS_STEPS: i32 = 24;

struct RaymarchUniforms {
    field_origin_voxel: vec4<f32>,
    field_extent_band: vec4<f32>,
    cam_pos_fov: vec4<f32>,
    cam_forward_aspect: vec4<f32>,
    cam_right_pad: vec4<f32>,
    cam_up_pad: vec4<f32>,
    color_atten: vec4<f32>,
    optics_params: vec4<f32>,
    sun_dir_pad: vec4<f32>,
    sun_color_pad: vec4<f32>,
    screen_dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_rm: RaymarchUniforms;
@group(0) @binding(1) var surface_tex: texture_3d<f32>;
@group(0) @binding(2) var surface_sampler: sampler;
@group(0) @binding(3) var<storage, read_write> out_pixels: array<vec4<f32>>;

fn sample_field(p: vec3<f32>) -> vec4<f32> {
    let uvw = (p - u_rm.field_origin_voxel.xyz) / max(u_rm.field_extent_band.xyz, vec3<f32>(1e-5));
    return textureSampleLevel(surface_tex, surface_sampler, clamp(uvw, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0);
}

fn distance_at(p: vec3<f32>) -> f32 {
    return sample_field(p).r * u_rm.field_origin_voxel.w;
}

fn box_interval(ray_origin: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
    let safe = select(dir, vec3<f32>(1e-6), abs(dir) < vec3<f32>(1e-6));
    let inv = 1.0 / safe;
    let a = (u_rm.field_origin_voxel.xyz - ray_origin) * inv;
    let b = (u_rm.field_origin_voxel.xyz + u_rm.field_extent_band.xyz - ray_origin) * inv;
    let lo = min(a, b);
    let hi = max(a, b);
    return vec2<f32>(max(max(lo.x, lo.y), max(lo.z, 0.0)), min(hi.x, min(hi.y, hi.z)));
}

fn sky_gradient(dir: vec3<f32>) -> vec3<f32> {
    return mix(vec3<f32>(0.08, 0.10, 0.13), vec3<f32>(0.55, 0.68, 0.85), clamp(dir.y * 0.5 + 0.5, 0.0, 1.0));
}

fn ggx_ndf(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn trace_surface(ray_origin: vec3<f32>, dir: vec3<f32>, interval: vec2<f32>) -> vec2<f32> {
    let voxel = u_rm.field_origin_voxel.w;
    var t = interval.x;
    var prev_t = interval.x;
    var prev_d = u_rm.field_extent_band.w * voxel;
    var hit: f32 = 0.0;

    for (var s: i32 = 0; s < MAX_STEPS; s = s + 1) {
        let d = distance_at(ray_origin + dir * t);
        if (d < 0.0) {
            hit = 1.0;
            break;
        }
        prev_t = t;
        prev_d = d;
        t = t + max(d * 0.8, voxel * 0.3);
        if (t > interval.y) {
            break;
        }
    }

    if (hit > 0.5 && t > prev_t) {
        var lo = prev_t;
        var hi = t;
        var d_lo = prev_d;
        var d_hi = distance_at(ray_origin + dir * hi);
        for (var k: i32 = 0; k < 2; k = k + 1) {
            let mid = lo + (hi - lo) * (d_lo / max(d_lo - d_hi, 1e-6));
            let d_mid = distance_at(ray_origin + dir * mid);
            if (d_mid < 0.0) {
                hi = mid;
                d_hi = d_mid;
            } else {
                lo = mid;
                d_lo = d_mid;
            }
        }
        t = lo + (hi - lo) * (d_lo / max(d_lo - d_hi, 1e-6));
    }
    return vec2<f32>(t, hit);
}

fn shade_fluid_ray(ray_origin: vec3<f32>, view_dir: vec3<f32>) -> vec4<f32> {
    let interval = box_interval(ray_origin, view_dir);
    let bg = sky_gradient(view_dir);
    if (interval.y <= interval.x) {
        return vec4<f32>(bg, 0.0);
    }

    let hit_res = trace_surface(ray_origin, view_dir, interval);
    if (hit_res.y < 0.5 || hit_res.x > interval.y) {
        return vec4<f32>(bg, 0.0);
    }

    let hit_point = ray_origin + view_dir * hit_res.x;
    let e = u_rm.field_origin_voxel.w;
    var n = normalize(vec3<f32>(
        distance_at(hit_point + vec3<f32>(e, 0.0, 0.0)) - distance_at(hit_point - vec3<f32>(e, 0.0, 0.0)),
        distance_at(hit_point + vec3<f32>(0.0, e, 0.0)) - distance_at(hit_point - vec3<f32>(0.0, e, 0.0)),
        distance_at(hit_point + vec3<f32>(0.0, 0.0, e)) - distance_at(hit_point - vec3<f32>(0.0, 0.0, e)),
    ));
    let v = -view_dir;
    n = normalize(n + v * max(-dot(n, v), 0.0) * 1.02);
    let cos_v = clamp(dot(n, v), 1e-4, 1.0);

    let ior = max(u_rm.optics_params.x, 1.01);
    let roughness = clamp(u_rm.optics_params.y, 0.02, 1.0);
    let scattering = clamp(u_rm.optics_params.z, 0.0, 1.0);
    let env_int = u_rm.optics_params.w;

    // Snell refraction & Beer-Lambert optical thickness march
    let refracted = refract(view_dir, n, 1.0 / ior);
    let exit_interval = box_interval(hit_point, refracted);
    let step_len = e * 1.5;
    var travel = e * 0.5;
    var optical: f32 = 0.0;
    for (var s: i32 = 0; s < THICKNESS_STEPS; s = s + 1) {
        let q = hit_point + refracted * travel;
        let sf = sample_field(q);
        optical = optical + clamp(sf.g, 0.0, 1.0) * step_len;
        travel = travel + step_len;
        if (sf.r > 1.5 || travel > exit_interval.y) {
            break;
        }
    }

    let tint = max(u_rm.color_atten.rgb, vec3<f32>(1e-3));
    let atten = max(u_rm.color_atten.w, 1e-4);
    let depth = optical / atten;
    let transmittance = pow(tint, vec3<f32>(depth));
    let behind = sky_gradient(refracted);
    let sun_dir = normalize(u_rm.sun_dir_pad.xyz);
    let ambient = sky_gradient(n) + u_rm.sun_color_pad.rgb * (dot(n, sun_dir) * 0.5 + 0.5) * 0.3;
    let opacity = 1.0 - dot(transmittance, vec3<f32>(1.0 / 3.0));
    let scattered = ambient * pow(tint, vec3<f32>(depth * 0.5)) * scattering * opacity;
    let body = behind * transmittance + scattered;

    // Schlick Fresnel + reflection + GGX key-light specular
    let f0_s = (ior - 1.0) / (ior + 1.0);
    let f0 = f0_s * f0_s;
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - cos_v, 5.0);
    let refl_dir = reflect(view_dir, n);
    let reflected = sky_gradient(refl_dir) * env_int;
    let h_vec = normalize(sun_dir + v);
    let ndoth = max(dot(n, h_vec), 0.0);
    let ndotl = max(dot(n, sun_dir), 0.0);
    let spec_f = f0 + (1.0 - f0) * pow(1.0 - max(dot(h_vec, v), 0.0), 5.0);
    let spec = ggx_ndf(ndoth, roughness) * spec_f * ndotl * 0.25;
    let final_rgb = mix(body, reflected, fresnel) + u_rm.sun_color_pad.rgb * spec;

    return vec4<f32>(final_rgb, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_raymarch_surface(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_rm.screen_dims.x;
    let h = u_rm.screen_dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let ndc_x = (f32(gid.x) + 0.5) / f32(w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (f32(gid.y) + 0.5) / f32(h) * 2.0;
    let tan_half = u_rm.cam_pos_fov.w;
    let aspect = u_rm.cam_forward_aspect.w;
    let dir = normalize(
        u_rm.cam_forward_aspect.xyz
            + u_rm.cam_right_pad.xyz * (ndc_x * aspect * tan_half)
            + u_rm.cam_up_pad.xyz * (ndc_y * tan_half)
    );
    out_pixels[gid.y * w + gid.x] = shade_fluid_ray(u_rm.cam_pos_fov.xyz, dir);
}

struct ProxyVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_proxy_box(@location(0) local_pos: vec3<f32>) -> ProxyVsOut {
    var out: ProxyVsOut;
    let world = u_rm.field_origin_voxel.xyz + local_pos * u_rm.field_extent_band.xyz;
    out.world_pos = world;
    let rel = world - u_rm.cam_pos_fov.xyz;
    let z = dot(rel, u_rm.cam_forward_aspect.xyz);
    let x = dot(rel, u_rm.cam_right_pad.xyz) / max(u_rm.cam_forward_aspect.w * u_rm.cam_pos_fov.w, 1e-4);
    let y = dot(rel, u_rm.cam_up_pad.xyz) / max(u_rm.cam_pos_fov.w, 1e-4);
    out.clip_pos = vec4<f32>(x, y, z * 0.01, max(z, 1e-4));
    return out;
}

@fragment
fn fs_proxy_box(in_frag: ProxyVsOut) -> @location(0) vec4<f32> {
    let dir = normalize(in_frag.world_pos - u_rm.cam_pos_fov.xyz);
    let col = shade_fluid_ray(u_rm.cam_pos_fov.xyz, dir);
    if (col.a < 0.5) {
        discard;
    }
    return col;
}
"#;

// ============================================================================
// 6. Live `wgpu 30` Compute Pipeline (`VellumGpuPipeline`)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuMortonGridUniforms {
    origin_cell_size: [f32; 4],
    counts_params: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuVellumSolverUniforms {
    gravity_dt: [f32; 4],
    sph_params: [f32; 4],
    pbf_params: [f32; 4],
    coupling_params: [f32; 4],
    gas_params: [f32; 4],
    bounds_min_rest: [f32; 4],
    bounds_max_fric: [f32; 4],
    counts: [u32; 4],
    grid_origin_cell: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuSurfaceFieldUniforms {
    origin_voxel: [f32; 4],
    dims_count: [u32; 4],
    brick_dims_walls: [u32; 4],
    field_params: [f32; 4],
    stretch_params: [f32; 4],
    blur_weights_0: [f32; 4],
    blur_weights_1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuRaymarchUniforms {
    field_origin_voxel: [f32; 4],
    field_extent_band: [f32; 4],
    cam_pos_fov: [f32; 4],
    cam_forward_aspect: [f32; 4],
    cam_right_pad: [f32; 4],
    cam_up_pad: [f32; 4],
    color_atten: [f32; 4],
    optics_params: [f32; 4],
    sun_dir_pad: [f32; 4],
    sun_color_pad: [f32; 4],
    screen_dims: [u32; 4],
}

/// GPU Morton grid readback tuple: `(sorted_indices, cell_ranges, overflow_count)`.
pub type MortonGridReadback = (Vec<u32>, Vec<[u32; 2]>, u32);

/// Live `wgpu 30` GPU pipeline for Morton-Z spatial hashing, unified Vellum multiphysics,
/// brick-skipped `8x8x8` `Rgba16Float` `SurfaceField` generation, and Beer-Lambert raymarching.
#[derive(Debug)]
pub struct VellumGpuPipeline {
    capacity: usize,
    hash_table_size: usize,
    surface_cfg: SurfaceFieldConfig,
    max_walls: usize,

    // Buffers
    morton_uniform_buf: wgpu::Buffer,
    solver_uniform_buf: wgpu::Buffer,
    surface_uniform_buf: wgpu::Buffer,
    raymarch_uniform_buf: wgpu::Buffer,

    particles_buf: wgpu::Buffer,
    #[allow(dead_code)]
    sorted_particles_buf: wgpu::Buffer,
    counts_overflow_buf: wgpu::Buffer,
    cell_ranges_buf: wgpu::Buffer,
    #[allow(dead_code)]
    block_sums_buf: wgpu::Buffer,
    #[allow(dead_code)]
    cell_rank_buf: wgpu::Buffer,
    sorted_indices_buf: wgpu::Buffer,
    #[allow(dead_code)]
    slot_of_buf: wgpu::Buffer,

    #[allow(dead_code)]
    pred_aux_buf: wgpu::Buffer,
    #[allow(dead_code)]
    visc_buf: wgpu::Buffer,
    #[allow(dead_code)]
    react_atomic_buf: wgpu::Buffer,

    #[allow(dead_code)]
    splat_atomic_buf: wgpu::Buffer,
    #[allow(dead_code)]
    bricks_buf: wgpu::Buffer,
    #[allow(dead_code)]
    blur_a_buf: wgpu::Buffer,
    #[allow(dead_code)]
    blur_b_buf: wgpu::Buffer,
    #[allow(dead_code)]
    blur_solid_buf: wgpu::Buffer,
    #[allow(dead_code)]
    walls_buf: wgpu::Buffer,
    wall_boxes_buf: wgpu::Buffer,

    surface_tex: wgpu::Texture,
    surface_tex_view: wgpu::TextureView,
    surface_sampler: wgpu::Sampler,

    // Bind groups
    morton_bg: wgpu::BindGroup,
    solver_bg: wgpu::BindGroup,
    surface_bg: wgpu::BindGroup,

    // Pipelines: Morton
    morton_clear_pl: wgpu::ComputePipeline,
    morton_hist_pl: wgpu::ComputePipeline,
    morton_block_scan_pl: wgpu::ComputePipeline,
    morton_block_sum_scan_pl: wgpu::ComputePipeline,
    morton_finalize_pl: wgpu::ComputePipeline,
    morton_scatter_pl: wgpu::ComputePipeline,

    // Pipelines: Vellum Solver
    solver_predict_pl: wgpu::ComputePipeline,
    solver_bvol_pl: wgpu::ComputePipeline,
    solver_lambda_pl: wgpu::ComputePipeline,
    solver_delta_pl: wgpu::ComputePipeline,
    solver_apply_pl: wgpu::ComputePipeline,
    solver_vel_coupling_pl: wgpu::ComputePipeline,
    solver_visc_prep_pl: wgpu::ComputePipeline,
    solver_visc_sweep_pl: wgpu::ComputePipeline,
    solver_visc_apply_pl: wgpu::ComputePipeline,

    // Pipelines: SurfaceField & Raymarch
    sf_clear_pl: wgpu::ComputePipeline,
    sf_walls_pl: wgpu::ComputePipeline,
    sf_splat_pl: wgpu::ComputePipeline,
    sf_expand_pl: wgpu::ComputePipeline,
    sf_blur_x_pl: wgpu::ComputePipeline,
    sf_blur_y_pl: wgpu::ComputePipeline,
    sf_blur_z_pl: wgpu::ComputePipeline,
    raymarch_bgl: wgpu::BindGroupLayout,
    raymarch_compute_pl: wgpu::ComputePipeline,
    raymarch_render_shader_valid: bool,
}

impl VellumGpuPipeline {
    /// Compile all WGSL compute shaders and allocate GPU buffers and the `Rgba16Float` 3D `SurfaceField` texture.
    pub fn new(
        render_device: &WgpuRenderDevice,
        capacity: usize,
        hash_table_size: usize,
        surface_cfg: SurfaceFieldConfig,
    ) -> Result<Self, RenderHardwareError> {
        let device = render_device.device().ok_or_else(|| {
            RenderHardwareError::Execution("No hardware wgpu::Device available".into())
        })?;

        let cap = capacity.max(64);
        let table_size = hash_table_size
            .max(256)
            .next_power_of_two()
            .min(MORTON_MAX_BUCKETS);
        let vc = surface_cfg.voxel_count().max(1);
        let bc = surface_cfg.brick_count().max(1);
        let max_walls = 64usize;

        let morton_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vellum_morton_uniforms"),
            contents: bytemuck::bytes_of(&GpuMortonGridUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let solver_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vellum_solver_uniforms"),
            contents: bytemuck::bytes_of(&GpuVellumSolverUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let surface_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vellum_surface_uniforms"),
            contents: bytemuck::bytes_of(&GpuSurfaceFieldUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let raymarch_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vellum_raymarch_uniforms"),
            contents: bytemuck::bytes_of(&GpuRaymarchUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let rw_storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;

        let particles_buf =
            create_zero_buffer(device, "vellum_particles", (cap * 64) as u64, rw_storage);
        let sorted_particles_buf = create_zero_buffer(
            device,
            "vellum_sorted_particles",
            (cap * 64) as u64,
            rw_storage,
        );
        let counts_overflow_buf = create_zero_buffer(
            device,
            "vellum_morton_counts",
            ((table_size + 1) * 4) as u64,
            rw_storage,
        );
        let cell_ranges_buf = create_zero_buffer(
            device,
            "vellum_morton_cell_ranges",
            (table_size * 8) as u64,
            rw_storage,
        );
        let block_sums_buf = create_zero_buffer(
            device,
            "vellum_morton_block_sums",
            (MORTON_SCAN_WORKGROUP_SIZE as usize * 4) as u64,
            rw_storage,
        );
        let cell_rank_buf = create_zero_buffer(
            device,
            "vellum_morton_cell_rank",
            (cap * 8) as u64,
            rw_storage,
        );
        let sorted_indices_buf = create_zero_buffer(
            device,
            "vellum_morton_sorted_indices",
            (cap * 4) as u64,
            rw_storage,
        );
        let slot_of_buf = create_zero_buffer(
            device,
            "vellum_morton_slot_of",
            (cap * 4) as u64,
            rw_storage,
        );

        let pred_aux_buf =
            create_zero_buffer(device, "vellum_pred_aux", (cap * 3 * 16) as u64, rw_storage);
        let visc_buf =
            create_zero_buffer(device, "vellum_visc_buf", (cap * 3 * 16) as u64, rw_storage);
        let react_atomic_buf = create_zero_buffer(
            device,
            "vellum_react_atomic",
            (cap * 3 * 4) as u64,
            rw_storage,
        );

        let splat_atomic_buf = create_zero_buffer(
            device,
            "vellum_surface_splat_atomic",
            (vc * 5 * 4) as u64,
            rw_storage,
        );
        let bricks_buf = create_zero_buffer(
            device,
            "vellum_surface_bricks",
            (bc * 2 * 4) as u64,
            rw_storage,
        );
        let blur_a_buf = create_zero_buffer(
            device,
            "vellum_surface_blur_a",
            (vc * 16) as u64,
            rw_storage,
        );
        let blur_b_buf = create_zero_buffer(
            device,
            "vellum_surface_blur_b",
            (vc * 16) as u64,
            rw_storage,
        );
        let blur_solid_buf = create_zero_buffer(
            device,
            "vellum_surface_blur_solid",
            (vc * 8) as u64,
            rw_storage,
        );
        let walls_buf =
            create_zero_buffer(device, "vellum_surface_walls", (vc * 8) as u64, rw_storage);
        let wall_boxes_buf = create_zero_buffer(
            device,
            "vellum_surface_wall_boxes",
            (max_walls * std::mem::size_of::<SurfaceWallBox>()) as u64,
            rw_storage,
        );

        let surface_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vellum_surface_field_3d"),
            size: wgpu::Extent3d {
                width: surface_cfg.dims[0].max(1),
                height: surface_cfg.dims[1].max(1),
                depth_or_array_layers: surface_cfg.dims[2].max(1),
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let surface_tex_view = surface_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        let surface_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vellum_surface_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // --- Morton BindGroup & Pipelines ---
        let morton_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vellum_morton_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
                bgl_storage(8, false),
            ],
        });
        let morton_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vellum_morton_bg"),
            layout: &morton_bgl,
            entries: &[
                bg_entry(0, &morton_uniform_buf),
                bg_entry(1, &particles_buf),
                bg_entry(2, &counts_overflow_buf),
                bg_entry(3, &cell_ranges_buf),
                bg_entry(4, &block_sums_buf),
                bg_entry(5, &cell_rank_buf),
                bg_entry(6, &sorted_indices_buf),
                bg_entry(7, &slot_of_buf),
                bg_entry(8, &sorted_particles_buf),
            ],
        });
        let morton_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vellum_morton_wgsl"),
            source: wgpu::ShaderSource::Wgsl(VELLUM_MORTON_GRID_WGSL.into()),
        });
        let morton_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vellum_morton_pl_layout"),
            bind_group_layouts: &[Some(&morton_bgl)],
            immediate_size: 0,
        });
        let morton_clear_pl =
            make_compute_pl(device, &morton_pl_layout, &morton_shader, "cs_morton_clear");
        let morton_hist_pl = make_compute_pl(
            device,
            &morton_pl_layout,
            &morton_shader,
            "cs_morton_histogram",
        );
        let morton_block_scan_pl = make_compute_pl(
            device,
            &morton_pl_layout,
            &morton_shader,
            "cs_morton_block_scan",
        );
        let morton_block_sum_scan_pl = make_compute_pl(
            device,
            &morton_pl_layout,
            &morton_shader,
            "cs_morton_block_sum_scan",
        );
        let morton_finalize_pl = make_compute_pl(
            device,
            &morton_pl_layout,
            &morton_shader,
            "cs_morton_finalize_ranges",
        );
        let morton_scatter_pl = make_compute_pl(
            device,
            &morton_pl_layout,
            &morton_shader,
            "cs_morton_scatter",
        );

        // --- Solver BindGroup & Pipelines ---
        let solver_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vellum_solver_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, false),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
            ],
        });
        let solver_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vellum_solver_bg"),
            layout: &solver_bgl,
            entries: &[
                bg_entry(0, &solver_uniform_buf),
                bg_entry(1, &particles_buf),
                bg_entry(2, &sorted_particles_buf),
                bg_entry(3, &cell_ranges_buf),
                bg_entry(4, &sorted_indices_buf),
                bg_entry(5, &pred_aux_buf),
                bg_entry(6, &visc_buf),
                bg_entry(7, &react_atomic_buf),
            ],
        });
        let solver_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vellum_solver_wgsl"),
            source: wgpu::ShaderSource::Wgsl(VELLUM_SOLVER_WGSL.into()),
        });
        let solver_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vellum_solver_pl_layout"),
            bind_group_layouts: &[Some(&solver_bgl)],
            immediate_size: 0,
        });
        let solver_predict_pl = make_compute_pl(
            device,
            &solver_pl_layout,
            &solver_shader,
            "cs_vellum_predict",
        );
        let solver_bvol_pl = make_compute_pl(
            device,
            &solver_pl_layout,
            &solver_shader,
            "cs_vellum_boundary_volume",
        );
        let solver_lambda_pl = make_compute_pl(
            device,
            &solver_pl_layout,
            &solver_shader,
            "cs_vellum_pbf_lambda",
        );
        let solver_delta_pl = make_compute_pl(
            device,
            &solver_pl_layout,
            &solver_shader,
            "cs_vellum_pbf_delta",
        );
        let solver_apply_pl = make_compute_pl(
            device,
            &solver_pl_layout,
            &solver_shader,
            "cs_vellum_apply_delta",
        );
        let solver_vel_coupling_pl = make_compute_pl(
            device,
            &solver_pl_layout,
            &solver_shader,
            "cs_vellum_velocity_and_coupling",
        );
        let solver_visc_prep_pl = make_compute_pl(
            device,
            &solver_pl_layout,
            &solver_shader,
            "cs_vellum_visc_prepare",
        );
        let solver_visc_sweep_pl = make_compute_pl(
            device,
            &solver_pl_layout,
            &solver_shader,
            "cs_vellum_visc_sweep",
        );
        let solver_visc_apply_pl = make_compute_pl(
            device,
            &solver_pl_layout,
            &solver_shader,
            "cs_vellum_visc_apply",
        );

        // --- SurfaceField BindGroup & Pipelines ---
        let surface_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vellum_surface_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
                bgl_storage(8, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
        let surface_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vellum_surface_bg"),
            layout: &surface_bgl,
            entries: &[
                bg_entry(0, &surface_uniform_buf),
                bg_entry(1, &particles_buf),
                bg_entry(2, &splat_atomic_buf),
                bg_entry(3, &bricks_buf),
                bg_entry(4, &blur_a_buf),
                bg_entry(5, &blur_b_buf),
                bg_entry(6, &blur_solid_buf),
                bg_entry(7, &walls_buf),
                bg_entry(8, &wall_boxes_buf),
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&surface_tex_view),
                },
            ],
        });
        let surface_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vellum_surface_field_wgsl"),
            source: wgpu::ShaderSource::Wgsl(VELLUM_SURFACE_FIELD_WGSL.into()),
        });
        let surface_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vellum_surface_pl_layout"),
            bind_group_layouts: &[Some(&surface_bgl)],
            immediate_size: 0,
        });
        let sf_clear_pl = make_compute_pl(
            device,
            &surface_pl_layout,
            &surface_shader,
            "cs_surface_clear",
        );
        let sf_walls_pl = make_compute_pl(
            device,
            &surface_pl_layout,
            &surface_shader,
            "cs_surface_walls",
        );
        let sf_splat_pl = make_compute_pl(
            device,
            &surface_pl_layout,
            &surface_shader,
            "cs_surface_splat",
        );
        let sf_expand_pl = make_compute_pl(
            device,
            &surface_pl_layout,
            &surface_shader,
            "cs_surface_expand_bricks",
        );
        let sf_blur_x_pl = make_compute_pl(
            device,
            &surface_pl_layout,
            &surface_shader,
            "cs_surface_blur_x",
        );
        let sf_blur_y_pl = make_compute_pl(
            device,
            &surface_pl_layout,
            &surface_shader,
            "cs_surface_blur_y",
        );
        let sf_blur_z_pl = make_compute_pl(
            device,
            &surface_pl_layout,
            &surface_shader,
            "cs_surface_blur_z",
        );

        // --- Raymarch BindGroupLayout & Pipeline ---
        let raymarch_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vellum_raymarch_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                bgl_storage(3, false),
            ],
        });
        let raymarch_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vellum_raymarch_wgsl"),
            source: wgpu::ShaderSource::Wgsl(VELLUM_SURFACE_RAYMARCH_WGSL.into()),
        });
        let raymarch_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vellum_raymarch_pl_layout"),
            bind_group_layouts: &[Some(&raymarch_bgl)],
            immediate_size: 0,
        });
        let raymarch_compute_pl = make_compute_pl(
            device,
            &raymarch_pl_layout,
            &raymarch_shader,
            "cs_raymarch_surface",
        );

        // Validate proxy-box render pipeline compilation too
        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vellum_raymarch_render_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let render_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vellum_proxy_box_pl_layout"),
            bind_group_layouts: &[Some(&render_bgl)],
            immediate_size: 0,
        });
        let _proxy_render_pl = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vellum_proxy_box_render_pl"),
            layout: Some(&render_pl_layout),
            vertex: wgpu::VertexState {
                module: &raymarch_shader,
                entry_point: Some("vs_proxy_box"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    }],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &raymarch_shader,
                entry_point: Some("fs_proxy_box"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Ok(Self {
            capacity: cap,
            hash_table_size: table_size,
            surface_cfg,
            max_walls,
            morton_uniform_buf,
            solver_uniform_buf,
            surface_uniform_buf,
            raymarch_uniform_buf,
            particles_buf,
            sorted_particles_buf,
            counts_overflow_buf,
            cell_ranges_buf,
            block_sums_buf,
            cell_rank_buf,
            sorted_indices_buf,
            slot_of_buf,
            pred_aux_buf,
            visc_buf,
            react_atomic_buf,
            splat_atomic_buf,
            bricks_buf,
            blur_a_buf,
            blur_b_buf,
            blur_solid_buf,
            walls_buf,
            wall_boxes_buf,
            surface_tex,
            surface_tex_view,
            surface_sampler,
            morton_bg,
            solver_bg,
            surface_bg,
            morton_clear_pl,
            morton_hist_pl,
            morton_block_scan_pl,
            morton_block_sum_scan_pl,
            morton_finalize_pl,
            morton_scatter_pl,
            solver_predict_pl,
            solver_bvol_pl,
            solver_lambda_pl,
            solver_delta_pl,
            solver_apply_pl,
            solver_vel_coupling_pl,
            solver_visc_prep_pl,
            solver_visc_sweep_pl,
            solver_visc_apply_pl,
            sf_clear_pl,
            sf_walls_pl,
            sf_splat_pl,
            sf_expand_pl,
            sf_blur_x_pl,
            sf_blur_y_pl,
            sf_blur_z_pl,
            raymarch_bgl,
            raymarch_compute_pl,
            raymarch_render_shader_valid: true,
        })
    }

    /// True if the back-face proxy-box graphics pipeline compiled cleanly.
    #[must_use]
    pub const fn is_raymarch_render_pipeline_valid(&self) -> bool {
        self.raymarch_render_shader_valid
    }

    /// Access the `Rgba16Float` 3D `SurfaceField` texture view.
    #[must_use]
    pub const fn surface_texture_view(&self) -> &wgpu::TextureView {
        &self.surface_tex_view
    }

    /// Upload particles to the GPU particle buffer.
    pub fn upload_particles(&self, queue: &wgpu::Queue, particles: &[GpuVellumParticle]) {
        let count = particles.len().min(self.capacity);
        if count > 0 {
            queue.write_buffer(
                &self.particles_buf,
                0,
                bytemuck::cast_slice(&particles[..count]),
            );
        }
    }

    /// Upload wetted wall boxes for `SurfaceField` meniscus and collider carving.
    pub fn upload_walls(&self, queue: &wgpu::Queue, walls: &[SurfaceWallBox]) {
        let count = walls.len().min(self.max_walls);
        if count > 0 {
            queue.write_buffer(
                &self.wall_boxes_buf,
                0,
                bytemuck::cast_slice(&walls[..count]),
            );
        }
    }

    /// Execute the 30-bit Morton Z-curve spatial hash & Blelloch counting sort on the GPU.
    pub fn rebuild_morton_grid_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particle_count: u32,
        origin: [f32; 3],
        cell_size: f32,
    ) -> Result<(), RenderHardwareError> {
        let n = (particle_count as usize).min(self.capacity) as u32;
        let num_blocks = (self.hash_table_size as u32).div_ceil(MORTON_SCAN_WORKGROUP_SIZE);
        let uniforms = GpuMortonGridUniforms {
            origin_cell_size: [origin[0], origin[1], origin[2], cell_size.max(1e-4)],
            counts_params: [
                n,
                self.hash_table_size as u32,
                (self.hash_table_size - 1) as u32,
                num_blocks,
            ],
        };
        queue.write_buffer(&self.morton_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vellum_morton_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vellum_morton_pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.morton_bg, &[]);

            let table_wg = (self.hash_table_size as u32 + 1).div_ceil(64);
            pass.set_pipeline(&self.morton_clear_pl);
            pass.dispatch_workgroups(table_wg.max(4), 1, 1);

            if n > 0 {
                let p_wg = n.div_ceil(VELLUM_PARTICLE_WORKGROUP_SIZE);
                pass.set_pipeline(&self.morton_hist_pl);
                pass.dispatch_workgroups(p_wg, 1, 1);
            }

            pass.set_pipeline(&self.morton_block_scan_pl);
            pass.dispatch_workgroups(num_blocks, 1, 1);

            pass.set_pipeline(&self.morton_block_sum_scan_pl);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.morton_finalize_pl);
            pass.dispatch_workgroups((self.hash_table_size as u32).div_ceil(64), 1, 1);

            if n > 0 {
                let p_wg = n.div_ceil(VELLUM_PARTICLE_WORKGROUP_SIZE);
                pass.set_pipeline(&self.morton_scatter_pl);
                pass.dispatch_workgroups(p_wg, 1, 1);
            }
        }
        queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        Ok(())
    }

    /// Execute one full multiphysics Vellum step on the GPU (prediction, Morton rebuild,
    /// PBF + fluid-cloth two-way coupling, and implicit Jacobi viscosity).
    pub fn step_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particle_count: u32,
        config: &VellumSolverConfig,
    ) -> Result<(), RenderHardwareError> {
        let n = (particle_count as usize).min(self.capacity) as u32;
        if n == 0 {
            return Ok(());
        }
        let substeps = config.substeps.max(1);
        let dt = config.dt / substeps as f32;
        let h = config.smoothing_radius.max(1e-4);
        let poly6_coef = 315.0 / (64.0 * PI * h.powi(9));
        let spiky_coef = 45.0 / (PI * h.powi(6));
        let visc_rate = config.kinematic_viscosity * dt * (10.0 / (h * h));
        let p_wg = n.div_ceil(VELLUM_PARTICLE_WORKGROUP_SIZE);

        for _ in 0..substeps {
            let mut u = GpuVellumSolverUniforms {
                gravity_dt: [config.gravity[0], config.gravity[1], config.gravity[2], dt],
                sph_params: [h, h * h, poly6_coef, spiky_coef],
                pbf_params: [
                    config.rest_density,
                    config.fluid_mass,
                    config.pbf_compliance / (dt * dt),
                    visc_rate,
                ],
                coupling_params: [
                    config.surface_tension,
                    config.boundary_adhesion,
                    config.cloth_fluid_drag,
                    config.cloth_wetting_rate,
                ],
                gas_params: [
                    config.gas_buoyancy,
                    config.gas_cooling,
                    0.25,
                    config.xsph_viscosity,
                ],
                bounds_min_rest: [
                    config.bounds_min[0],
                    config.bounds_min[1],
                    config.bounds_min[2],
                    config.restitution,
                ],
                bounds_max_fric: [
                    config.bounds_max[0],
                    config.bounds_max[1],
                    config.bounds_max[2],
                    config.friction,
                ],
                counts: [n, (self.hash_table_size - 1) as u32, n, 2 * n],
                grid_origin_cell: [
                    config.bounds_min[0],
                    config.bounds_min[1],
                    config.bounds_min[2],
                    h,
                ],
            };
            queue.write_buffer(&self.solver_uniform_buf, 0, bytemuck::bytes_of(&u));

            // Predict
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vellum_step_predict"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_bind_group(0, &self.solver_bg, &[]);
                pass.set_pipeline(&self.solver_predict_pl);
                pass.dispatch_workgroups(p_wg, 1, 1);
            }
            queue.submit(Some(enc.finish()));

            // Rebuild Morton grid on predicted positions
            self.rebuild_morton_grid_gpu(device, queue, n, config.bounds_min, h)?;

            // Boundary volume + PBF iterations + velocity/coupling
            let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vellum_step_solve"),
            });
            {
                let mut pass = enc2.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_bind_group(0, &self.solver_bg, &[]);
                pass.set_pipeline(&self.solver_bvol_pl);
                pass.dispatch_workgroups(p_wg, 1, 1);

                for _ in 0..config.solver_iterations.max(1) {
                    pass.set_pipeline(&self.solver_lambda_pl);
                    pass.dispatch_workgroups(p_wg, 1, 1);
                    pass.set_pipeline(&self.solver_delta_pl);
                    pass.dispatch_workgroups(p_wg, 1, 1);
                    pass.set_pipeline(&self.solver_apply_pl);
                    pass.dispatch_workgroups(p_wg, 1, 1);
                }

                pass.set_pipeline(&self.solver_vel_coupling_pl);
                pass.dispatch_workgroups(p_wg, 1, 1);
            }
            queue.submit(Some(enc2.finish()));

            // Implicit Jacobi viscosity
            if config.kinematic_viscosity > 0.0 {
                let vis_iters = config.viscosity_iterations.clamp(1, 64);
                let mut enc_prep = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("vellum_visc_prep"),
                });
                {
                    let mut pass =
                        enc_prep.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_bind_group(0, &self.solver_bg, &[]);
                    pass.set_pipeline(&self.solver_visc_prep_pl);
                    pass.dispatch_workgroups(p_wg, 1, 1);
                }
                queue.submit(Some(enc_prep.finish()));

                for sweep in 0..vis_iters {
                    if sweep % 2 == 0 {
                        u.counts[2] = n;
                        u.counts[3] = 2 * n;
                    } else {
                        u.counts[2] = 2 * n;
                        u.counts[3] = n;
                    }
                    queue.write_buffer(&self.solver_uniform_buf, 0, bytemuck::bytes_of(&u));
                    let mut enc_sw =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("vellum_visc_sweep"),
                        });
                    {
                        let mut pass =
                            enc_sw.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        pass.set_bind_group(0, &self.solver_bg, &[]);
                        pass.set_pipeline(&self.solver_visc_sweep_pl);
                        pass.dispatch_workgroups(p_wg, 1, 1);
                    }
                    queue.submit(Some(enc_sw.finish()));
                }

                u.counts[2] = if vis_iters % 2 == 1 { 2 * n } else { n };
                queue.write_buffer(&self.solver_uniform_buf, 0, bytemuck::bytes_of(&u));
                let mut enc_app = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("vellum_visc_apply"),
                });
                {
                    let mut pass =
                        enc_app.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_bind_group(0, &self.solver_bg, &[]);
                    pass.set_pipeline(&self.solver_visc_apply_pl);
                    pass.dispatch_workgroups(p_wg, 1, 1);
                }
                queue.submit(Some(enc_app.finish()));
            }
        }

        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        Ok(())
    }

    /// Execute the brick-skipped `8x8x8` Zhu-Bridson `SurfaceField` passes into the `Rgba16Float` 3D texture.
    pub fn build_surface_field_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particle_count: u32,
        wall_count: u32,
        cfg: &SurfaceFieldConfig,
    ) -> Result<(), RenderHardwareError> {
        let n = (particle_count as usize).min(self.capacity) as u32;
        let wc = (wall_count as usize).min(self.max_walls) as u32;
        let inv_voxel = 1.0 / cfg.voxel_size.max(1e-5);
        let (taps, weights) = cfg.gaussian_kernel();
        let mut half_w = [0.0f32; 7];
        let count = taps.min(6) + 1;
        half_w[..count].copy_from_slice(&weights[taps..(taps + count)]);

        let brick_dims = self.surface_cfg.brick_dims();
        let uniforms = GpuSurfaceFieldUniforms {
            origin_voxel: [cfg.origin[0], cfg.origin[1], cfg.origin[2], cfg.voxel_size],
            dims_count: [
                self.surface_cfg.dims[0],
                self.surface_cfg.dims[1],
                self.surface_cfg.dims[2],
                n,
            ],
            brick_dims_walls: [brick_dims[0], brick_dims[1], brick_dims[2], wc],
            field_params: [
                cfg.surface_radius * inv_voxel,
                cfg.meniscus_height * inv_voxel,
                cfg.meniscus_width,
                cfg.field_band,
            ],
            stretch_params: [
                cfg.motion_stretch,
                3.0 * cfg.particle_spacing,
                (cfg.particle_spacing * inv_voxel).powi(3),
                taps as f32,
            ],
            blur_weights_0: [half_w[0], half_w[1], half_w[2], half_w[3]],
            blur_weights_1: [half_w[4], half_w[5], half_w[6], 0.0],
        };
        queue.write_buffer(&self.surface_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let vc = self.surface_cfg.voxel_count() as u32;
        let bc = self.surface_cfg.brick_count() as u32;
        let voxel_wg = vc.div_ceil(64);
        let brick_wg = bc.div_ceil(64);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vellum_surface_field_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_bind_group(0, &self.surface_bg, &[]);

            pass.set_pipeline(&self.sf_clear_pl);
            pass.dispatch_workgroups(voxel_wg.max(brick_wg), 1, 1);

            pass.set_pipeline(&self.sf_walls_pl);
            pass.dispatch_workgroups(voxel_wg, 1, 1);

            if n > 0 {
                pass.set_pipeline(&self.sf_splat_pl);
                pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
            }

            pass.set_pipeline(&self.sf_expand_pl);
            pass.dispatch_workgroups(brick_wg, 1, 1);

            pass.set_pipeline(&self.sf_blur_x_pl);
            pass.dispatch_workgroups(voxel_wg, 1, 1);

            pass.set_pipeline(&self.sf_blur_y_pl);
            pass.dispatch_workgroups(voxel_wg, 1, 1);

            pass.set_pipeline(&self.sf_blur_z_pl);
            pass.dispatch_workgroups(voxel_wg, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        Ok(())
    }

    /// Raymarch the `Rgba16Float` 3D `SurfaceField` with Beer-Lambert absorption, Snell refraction, and GGX specular.
    #[allow(clippy::too_many_arguments)]
    pub fn raymarch_surface_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        cam_pos: [f32; 3],
        cam_forward: [f32; 3],
        cam_right: [f32; 3],
        cam_up: [f32; 3],
        fov_y_rad: f32,
        cfg: &SurfaceFieldConfig,
        appearance: &SurfaceAppearance,
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        let w = width.max(1);
        let h = height.max(1);
        let extent = cfg.extent();
        let uniforms = GpuRaymarchUniforms {
            field_origin_voxel: [cfg.origin[0], cfg.origin[1], cfg.origin[2], cfg.voxel_size],
            field_extent_band: [extent[0], extent[1], extent[2], cfg.field_band],
            cam_pos_fov: [cam_pos[0], cam_pos[1], cam_pos[2], (fov_y_rad * 0.5).tan()],
            cam_forward_aspect: [
                cam_forward[0],
                cam_forward[1],
                cam_forward[2],
                w as f32 / h as f32,
            ],
            cam_right_pad: [cam_right[0], cam_right[1], cam_right[2], w as f32],
            cam_up_pad: [cam_up[0], cam_up[1], cam_up[2], h as f32],
            color_atten: [
                appearance.color[0],
                appearance.color[1],
                appearance.color[2],
                appearance.attenuation_distance,
            ],
            optics_params: [
                appearance.ior,
                appearance.roughness,
                appearance.scattering,
                appearance.env_intensity,
            ],
            sun_dir_pad: [
                appearance.sun_direction[0],
                appearance.sun_direction[1],
                appearance.sun_direction[2],
                0.0,
            ],
            sun_color_pad: [
                appearance.sun_color[0],
                appearance.sun_color[1],
                appearance.sun_color[2],
                0.0,
            ],
            screen_dims: [w, h, 0, 0],
        };
        queue.write_buffer(&self.raymarch_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let byte_size = (w as u64) * (h as u64) * 16;
        let out_buf = create_zero_buffer(
            device,
            "vellum_raymarch_out",
            byte_size,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let staging = create_readback_buffer(device, "vellum_raymarch_readback", byte_size);

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vellum_raymarch_bg"),
            layout: &self.raymarch_bgl,
            entries: &[
                bg_entry(0, &self.raymarch_uniform_buf),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.surface_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.surface_sampler),
                },
                bg_entry(3, &out_buf),
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vellum_raymarch_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.raymarch_compute_pl);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, byte_size);
        queue.submit(Some(encoder.finish()));

        readback_pod_vec(device, &staging)
    }

    /// Read back `count` particles from GPU memory.
    pub fn readback_particles(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        count: usize,
    ) -> Result<Vec<GpuVellumParticle>, RenderHardwareError> {
        let c = count.min(self.capacity);
        if c == 0 {
            return Ok(Vec::new());
        }
        let bytes = (c * 64) as u64;
        let staging = create_readback_buffer(device, "vellum_particles_readback", bytes);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(&self.particles_buf, 0, &staging, 0, bytes);
        queue.submit(Some(encoder.finish()));
        readback_pod_vec(device, &staging)
    }

    /// Read back Morton spatial hash `(sorted_indices, cell_ranges, overflow_count)` from GPU.
    pub fn readback_morton_grid(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particle_count: usize,
    ) -> Result<MortonGridReadback, RenderHardwareError> {
        let n = particle_count.min(self.capacity);
        let idx_bytes = (n.max(1) * 4) as u64;
        let range_bytes = (self.hash_table_size * 8) as u64;
        let ovf_bytes = 4u64;

        let idx_stg = create_readback_buffer(device, "vellum_morton_idx_rb", idx_bytes);
        let range_stg = create_readback_buffer(device, "vellum_morton_range_rb", range_bytes);
        let ovf_stg = create_readback_buffer(device, "vellum_morton_ovf_rb", ovf_bytes);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(&self.sorted_indices_buf, 0, &idx_stg, 0, idx_bytes);
        encoder.copy_buffer_to_buffer(&self.cell_ranges_buf, 0, &range_stg, 0, range_bytes);
        encoder.copy_buffer_to_buffer(
            &self.counts_overflow_buf,
            (self.hash_table_size * 4) as u64,
            &ovf_stg,
            0,
            ovf_bytes,
        );
        queue.submit(Some(encoder.finish()));

        let mut indices: Vec<u32> = readback_pod_vec(device, &idx_stg)?;
        indices.truncate(n);
        let ranges: Vec<[u32; 2]> = readback_pod_vec(device, &range_stg)?;
        let ovf: Vec<u32> = readback_pod_vec(device, &ovf_stg)?;
        Ok((indices, ranges, ovf.first().copied().unwrap_or(0)))
    }

    /// Read back the `Rgba16Float` 3D `SurfaceField` texture and decode half-floats to `[f32; 4]` voxels.
    pub fn readback_surface_field(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        let [nx, ny, nz] = self.surface_cfg.dims;
        let unpadded_bpr = nx * 8; // Rgba16Float = 8 bytes per texel
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let total_bytes = padded_bpr as u64 * ny as u64 * nz as u64;
        let staging = create_readback_buffer(device, "vellum_surface_3d_readback", total_bytes);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vellum_surface_readback_enc"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.surface_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(ny),
                },
            },
            wgpu::Extent3d {
                width: nx,
                height: ny,
                depth_or_array_layers: nz,
            },
        );
        queue.submit(Some(encoder.finish()));

        let raw_bytes: Vec<u8> = readback_pod_vec(device, &staging)?;
        let mut voxels = Vec::with_capacity((nx * ny * nz) as usize);
        for z in 0..nz {
            for y in 0..ny {
                let row_start = ((z * ny + y) * padded_bpr) as usize;
                for x in 0..nx {
                    let off = row_start + (x as usize) * 8;
                    let r =
                        f16_bits_to_f32(u16::from_le_bytes([raw_bytes[off], raw_bytes[off + 1]]));
                    let g = f16_bits_to_f32(u16::from_le_bytes([
                        raw_bytes[off + 2],
                        raw_bytes[off + 3],
                    ]));
                    let b = f16_bits_to_f32(u16::from_le_bytes([
                        raw_bytes[off + 4],
                        raw_bytes[off + 5],
                    ]));
                    let a = f16_bits_to_f32(u16::from_le_bytes([
                        raw_bytes[off + 6],
                        raw_bytes[off + 7],
                    ]));
                    voxels.push([r, g, b, a]);
                }
            }
        }
        Ok(voxels)
    }
}

fn create_zero_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

fn create_readback_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bg_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn make_compute_pl(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn readback_pod_vec<T: Pod>(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
) -> Result<Vec<T>, RenderHardwareError> {
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|_| RenderHardwareError::Execution("GPU readback channel closed".into()))?
        .map_err(RenderHardwareError::BufferMap)?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU map range failed: {e}")))?;
    let result: Vec<T> = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    staging.unmap();
    Ok(result)
}

// ============================================================================
// 7. Unit Tests (Morton-Z Bijection, PBF, Two-Way Cloth, Viscosity, SurfaceField, Live wgpu)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    static VELLUM_GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn morton_z_curve_locality_and_bijection() {
        // Bit interleaving check for part1by2
        for bit in 0..10u32 {
            assert_eq!(part1by2(1 << bit), 1 << (3 * bit));
            assert_eq!(compact1by2(1 << (3 * bit)), 1 << bit);
        }

        // Exact bijection over [-512, 511] corners and dense grid sample
        let coords = [
            [-512, -512, -512],
            [0, 0, 0],
            [511, 511, 511],
            [-512, 511, -1],
            [17, -43, 255],
            [-1, 0, 1],
        ];
        for &c in &coords {
            let code = morton_bucket_3d(c[0], c[1], c[2]);
            assert!(code < (1 << 30));
            assert_eq!(decode_morton_3d(code), c);
        }

        for cz in -8..=8 {
            for cy in -8..=8 {
                for cx in -8..=8 {
                    let code = morton_bucket_3d(cx, cy, cz);
                    assert_eq!(decode_morton_3d(code), [cx, cy, cz]);
                }
            }
        }

        // Z-curve locality: adjacent cells are much closer in Morton space than distant corners
        let c0 = morton_bucket_3d(0, 0, 0);
        let c_adj = morton_bucket_3d(1, 0, 0);
        let c_far = morton_bucket_3d(250, 250, 250);
        assert!(c0.abs_diff(c_adj) < 8);
        assert!(c0.abs_diff(c_far) > 100_000);

        // Neighbor query completeness against brute-force
        let mut positions = Vec::new();
        for z in 0..5 {
            for y in 0..5 {
                for x in 0..5 {
                    positions.push([x as f32 * 0.08, y as f32 * 0.08, z as f32 * 0.08]);
                }
            }
        }
        let h = 0.12;
        let mut grid = MortonHashGridCpu::new(1024, h, [-1.0, -1.0, -1.0]);
        grid.rebuild(&positions);
        assert_eq!(grid.overflow_count(), 0);

        for (i, &pi) in positions.iter().enumerate() {
            let found = grid.collect_neighbors(pi);
            for (j, &pj) in positions.iter().enumerate() {
                if v3_len(v3_sub(pi, pj)) < h {
                    assert!(
                        found.contains(&j),
                        "particle {i} missed neighbor {j} within radius {h}"
                    );
                }
            }
        }
    }

    #[test]
    fn pbf_density_convergence_and_gravity_conservation() {
        // 1. Free-fall gravity check on isolated particle
        let mut cfg = VellumSolverConfig::water();
        cfg.bounds_min = [-2.0, 0.0, -2.0];
        cfg.bounds_max = [2.0, 10.0, 2.0];
        cfg.substeps = 1;
        cfg.dt = 1.0 / 60.0;

        let p0 = GpuVellumParticle::new_fluid(
            [0.0, 5.0, 0.0],
            [0.0, 0.0, 0.0],
            cfg.fluid_mass,
            0xffffffff,
        );
        let mut freefall = VellumCpuSim::new(vec![p0], cfg);
        for _ in 0..10 {
            freefall.step();
        }
        let t = 10.0 * cfg.dt;
        let expected_vy = cfg.gravity[1] * t;
        let actual_vy = freefall.particles[0].velocity()[1];
        assert!(
            (actual_vy - expected_vy).abs() < 1e-3,
            "expected freefall vy {expected_vy}, got {actual_vy}"
        );

        // 2. Dense fluid block settling on floor: PBF bounds compression near rest_density
        let mut block = Vec::new();
        let spacing = 0.05;
        for y in 0..4 {
            for z in 0..4 {
                for x in 0..4 {
                    block.push(GpuVellumParticle::new_fluid(
                        [
                            -0.1 + x as f32 * spacing,
                            0.05 + y as f32 * spacing,
                            -0.1 + z as f32 * spacing,
                        ],
                        [0.0; 3],
                        cfg.fluid_mass,
                        0xff2a8fb0,
                    ));
                }
            }
        }
        cfg.substeps = 2;
        cfg.solver_iterations = 6;
        let mut sim = VellumCpuSim::new(block, cfg);
        for _ in 0..30 {
            sim.step();
        }
        for (i, p) in sim.particles.iter().enumerate() {
            let pos = p.position();
            let vel = p.velocity();
            assert!(
                pos.iter().all(|v| v.is_finite()) && vel.iter().all(|v| v.is_finite()),
                "particle {i} became non-finite"
            );
            assert!(
                sim.fluid_densities()[i] <= cfg.rest_density * 1.35,
                "particle {i} over-compressed: rho = {}",
                sim.fluid_densities()[i]
            );
        }
    }

    #[test]
    fn two_way_fluid_on_cloth_momentum_coupling() {
        let mut cfg = VellumSolverConfig::water();
        cfg.gravity = [0.0, -9.81, 0.0];
        cfg.cloth_fluid_drag = 14.0;
        cfg.cloth_wetting_rate = 6.0;
        cfg.substeps = 2;
        cfg.solver_iterations = 5;

        let mut particles = Vec::new();
        let mut dist = Vec::new();
        let mut tethers = Vec::new();

        // Build a 3x3 cloth patch suspended at y = 1.0 (top row pinned, bottom rows free)
        let cloth_cols = 3usize;
        let cloth_rows = 3usize;
        let step = 0.06f32;
        for rz in 0..cloth_rows {
            for rx in 0..cloth_cols {
                let is_pinned = rz == 0;
                let mass = if is_pinned { 0.0 } else { 0.05 };
                particles.push(GpuVellumParticle::new_cloth(
                    [rx as f32 * step - step, 1.0, rz as f32 * step - step],
                    [0.0; 3],
                    mass,
                    1,
                    0xffdddddd,
                ));
            }
        }
        for rz in 0..cloth_rows {
            for rx in 0..cloth_cols {
                let idx = (rz * cloth_cols + rx) as u32;
                if rx + 1 < cloth_cols {
                    dist.push(ClothDistanceConstraint {
                        a: idx,
                        b: idx + 1,
                        rest_length: step,
                        compliance: 1e-6,
                    });
                }
                if rz + 1 < cloth_rows {
                    dist.push(ClothDistanceConstraint {
                        a: idx,
                        b: idx + cloth_cols as u32,
                        rest_length: step,
                        compliance: 1e-6,
                    });
                }
                if rz > 0 {
                    let anchor = rx as u32;
                    tethers.push(ClothLraTether {
                        particle: idx,
                        anchor,
                        rest_radius: rz as f32 * step * 1.05,
                        compliance: 0.0,
                    });
                }
            }
        }

        let cloth_count = particles.len();
        // Drop a cluster of fast fluid particles onto the cloth patch
        for fx in 0..3 {
            for fz in 0..3 {
                particles.push(GpuVellumParticle::new_fluid(
                    [fx as f32 * 0.04 - 0.04, 1.07, fz as f32 * 0.04 - 0.04],
                    [0.4, -3.5, 0.2],
                    cfg.fluid_mass,
                    0xff2a8fb0,
                ));
            }
        }

        let mut coupled_sim = VellumCpuSim::new(particles.clone(), cfg);
        coupled_sim.cloth_distance = dist;
        coupled_sim.cloth_tethers = tethers.clone();

        // Control run: same cloth WITHOUT fluid
        let mut dry_sim = VellumCpuSim::new(particles[..cloth_count].to_vec(), cfg);
        dry_sim.cloth_distance = coupled_sim.cloth_distance.clone();
        dry_sim.cloth_tethers = tethers.clone();

        // Control run: same fluid WITHOUT cloth
        let mut fluid_only_sim = VellumCpuSim::new(particles[cloth_count..].to_vec(), cfg);

        for _ in 0..12 {
            coupled_sim.step();
            dry_sim.step();
            fluid_only_sim.step();
        }

        // Verify fluid wetted cloth and imparted extra horizontal/downward impulse
        let max_wetness = coupled_sim.particles[..cloth_count]
            .iter()
            .map(|p| p.phase())
            .fold(0.0f32, f32::max);
        assert!(
            max_wetness > 0.05,
            "expected fluid to wet cloth, got {max_wetness}"
        );

        let coupled_cloth_vx: f32 = coupled_sim.particles[cloth_cols..cloth_count]
            .iter()
            .map(|p| p.velocity()[0].abs())
            .sum();
        let dry_cloth_vx: f32 = dry_sim.particles[cloth_cols..cloth_count]
            .iter()
            .map(|p| p.velocity()[0].abs())
            .sum();
        assert!(
            coupled_cloth_vx > dry_cloth_vx + 0.02,
            "expected fluid to push cloth laterally: coupled={coupled_cloth_vx}, dry={dry_cloth_vx}"
        );

        // Verify two-way reaction: cloth deflected/slowed the fluid jet compared to fluid-only
        let coupled_fluid_y: f32 = coupled_sim.particles[cloth_count..]
            .iter()
            .map(|p| p.position()[1])
            .sum();
        let free_fluid_y: f32 = fluid_only_sim
            .particles
            .iter()
            .map(|p| p.position()[1])
            .sum();
        assert!(
            coupled_fluid_y > free_fluid_y,
            "expected cloth boundary to impede falling fluid: coupled_y={coupled_fluid_y}, free_y={free_fluid_y}"
        );

        // Verify Kim LRA tether constraint bound
        for t in &tethers {
            let p_pos = coupled_sim.particles[t.particle as usize].position();
            let a_pos = coupled_sim.particles[t.anchor as usize].position();
            let d = v3_len(v3_sub(p_pos, a_pos));
            assert!(
                d <= t.rest_radius + 0.01,
                "LRA tether exceeded rest radius: dist={d} > {}",
                t.rest_radius
            );
        }
    }

    #[test]
    fn implicit_viscosity_damping_on_high_nu() {
        let mut particles = Vec::new();
        let spacing = 0.05;
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    // Alternating shear velocity along X
                    let vx = if y < 2 { -2.0 } else { 2.0 };
                    particles.push(GpuVellumParticle::new_fluid(
                        [
                            x as f32 * spacing,
                            0.5 + y as f32 * spacing,
                            z as f32 * spacing,
                        ],
                        [vx, 0.0, 0.0],
                        0.125,
                        0xffd48820,
                    ));
                }
            }
        }

        let mut cfg_inviscid = VellumSolverConfig::water();
        cfg_inviscid.gravity = [0.0; 3];
        cfg_inviscid.kinematic_viscosity = 0.0;
        cfg_inviscid.xsph_viscosity = 0.0;
        cfg_inviscid.surface_tension = 0.0;
        cfg_inviscid.vorticity_confinement = 0.0;

        let mut cfg_honey = cfg_inviscid;
        cfg_honey.kinematic_viscosity = 50.0;
        cfg_honey.viscosity_iterations = 16;

        let mut sim_inviscid = VellumCpuSim::new(particles.clone(), cfg_inviscid);
        let mut sim_honey = VellumCpuSim::new(particles, cfg_honey);

        for _ in 0..5 {
            sim_inviscid.step();
            sim_honey.step();
        }

        let shear_spread = |sim: &VellumCpuSim| -> f32 {
            let mut min_vx = f32::MAX;
            let mut max_vx = f32::MIN;
            for p in &sim.particles {
                let vx = p.velocity()[0];
                assert!(vx.is_finite(), "velocity exploded under implicit viscosity");
                min_vx = min_vx.min(vx);
                max_vx = max_vx.max(vx);
            }
            max_vx - min_vx
        };

        let inviscid_spread = shear_spread(&sim_inviscid);
        let honey_spread = shear_spread(&sim_honey);
        assert!(
            honey_spread < inviscid_spread * 0.35,
            "expected high nu=50 to damp velocity shear strongly: honey={honey_spread}, inviscid={inviscid_spread}"
        );
    }

    #[test]
    fn softbody_polar_decomposition_and_gas_buoyancy() {
        // 1. Exact rotation recovery from A = R * S
        let theta = 0.72f32;
        let r_true = [
            [theta.cos(), -theta.sin(), 0.0],
            [theta.sin(), theta.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ];
        // Symmetric positive definite stretch S
        let s = [[1.4f32, 0.2, 0.05], [0.2, 0.9, 0.1], [0.05, 0.1, 1.2]];
        let mut a = [[0.0f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] = r_true[i][0] * s[0][j] + r_true[i][1] * s[1][j] + r_true[i][2] * s[2][j];
            }
        }
        let r_fit = polar_decomposition_3x3(a);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (r_fit[i][j] - r_true[i][j]).abs() < 1e-4,
                    "polar decomposition mismatch at ({i},{j}): got {}, expected {}",
                    r_fit[i][j],
                    r_true[i][j]
                );
            }
        }

        // 2. GasSmoke Boussinesq buoyancy test
        let mut cfg = VellumSolverConfig::water();
        cfg.gas_buoyancy = 10.0;
        cfg.gas_cooling = 0.1;
        cfg.substeps = 1;
        let hot = GpuVellumParticle::new_gas([0.0, 1.0, 0.0], [0.0; 3], 1.0, 0xffff8844);
        let cold = GpuVellumParticle::new_gas([1.0, 1.0, 0.0], [0.0; 3], 0.0, 0xff446688);
        let mut gas_sim = VellumCpuSim::new(vec![hot, cold], cfg);
        gas_sim.heat_sources.push(GasHeatSource {
            position: [0.0, 1.0, 0.0],
            radius: 0.3,
            target_temp: 1.0,
        });
        for _ in 0..10 {
            gas_sim.step();
        }
        assert!(
            gas_sim.particles[0].position()[1] > 1.05,
            "hot smoke should rise: y={}",
            gas_sim.particles[0].position()[1]
        );
        assert!(
            gas_sim.particles[1].position()[1] < 0.95,
            "cool ambient gas should sink relative to mean: y={}",
            gas_sim.particles[1].position()[1]
        );
    }

    #[test]
    fn brick_skipped_surface_field_exact_sphere_and_meniscus() {
        // Isolated particle centered in a 24x24x24 grid
        let cfg = SurfaceFieldConfig {
            dims: [24, 24, 24],
            origin: [-0.6, 0.0, -0.6],
            voxel_size: 0.05,
            surface_radius: 0.15,
            particle_spacing: 0.05,
            motion_stretch: 0.0,
            meniscus_height: 0.08,
            meniscus_width: 0.12,
            field_band: 6.0,
        };
        let center = [0.0, 0.6, 0.0];
        let p = GpuVellumParticle::new_fluid(center, [0.0; 3], 0.125, 0xffffffff);
        let field = compute_surface_field_cpu(&[p], &[], &cfg);

        // Check isolated particle sphere radius: phi_world = |p_voxel - x_particle| - R
        let nx = cfg.dims[0];
        let ny = cfg.dims[1];
        let mut checked_voxels = 0usize;
        for cz in 10..14u32 {
            for cy in 10..14u32 {
                for cx in 10..14u32 {
                    let idx = ((cz * ny + cy) * nx + cx) as usize;
                    let vp = [
                        cfg.origin[0] + (cx as f32 + 0.5) * cfg.voxel_size,
                        cfg.origin[1] + (cy as f32 + 0.5) * cfg.voxel_size,
                        cfg.origin[2] + (cz as f32 + 0.5) * cfg.voxel_size,
                    ];
                    let dist = v3_len(v3_sub(vp, center));
                    let expected_phi_voxels = (dist - cfg.surface_radius) / cfg.voxel_size;
                    let actual_phi = field[idx][0];
                    if field[idx][1] > 2e-5 {
                        checked_voxels += 1;
                        assert!(
                            (actual_phi - expected_phi_voxels).abs() < 0.15,
                            "sphere phi mismatch at ({cx},{cy},{cz}): got {actual_phi}, expected {expected_phi_voxels}"
                        );
                    }
                }
            }
        }
        assert!(
            checked_voxels >= 16,
            "expected >= 16 non-empty sphere voxels, got {checked_voxels}"
        );

        // Far brick (0,0,0) should be skipped and hold exact field_band
        assert!((field[0][0] - cfg.field_band).abs() < 1e-5);

        // Meniscus wall-climb: wetted wall lowers phi just outside wall near fluid surface
        let wall = SurfaceWallBox::new([0.14, 0.0, -0.5], [0.3, 1.0, 0.5]);
        let field_wet = compute_surface_field_cpu(&[p], &[wall], &cfg);
        let test_idx = ((12 * ny + 13) * nx + 14) as usize; // x = -0.6 + 14.5*0.05 = 0.125 (just left of wall at 0.14)
        assert!(
            field_wet[test_idx][0] < field[test_idx][0],
            "expected meniscus wall-climb to lower phi near wetted wall: wet={}, dry={}",
            field_wet[test_idx][0],
            field[test_idx][0]
        );
    }

    #[test]
    fn live_wgpu_morton_solver_surface_field_and_raymarch_on_metal() {
        let _guard = VELLUM_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let render_device = WgpuRenderDevice::new_or_fallback();
        let Some(device) = render_device.device() else {
            return;
        };
        let Some(queue) = render_device.queue() else {
            return;
        };

        let sf_cfg = SurfaceFieldConfig {
            dims: [16, 16, 16],
            origin: [-0.4, 0.0, -0.4],
            voxel_size: 0.05,
            surface_radius: 0.15,
            particle_spacing: 0.05,
            motion_stretch: 0.016,
            meniscus_height: 0.05,
            meniscus_width: 0.10,
            field_band: 6.0,
        };

        let pipeline = VellumGpuPipeline::new(&render_device, 128, 1024, sf_cfg)
            .expect("VellumGpuPipeline should compile on hardware wgpu 30");
        assert!(pipeline.is_raymarch_render_pipeline_valid());

        // 1. Verify GPU Morton spatial hash matches CPU MortonHashGridCpu
        let mut particles = vec![
            GpuVellumParticle::new_fluid([0.0, 0.4, 0.0], [0.0, 0.0, 0.0], 0.125, 0xff2a8fb0),
            GpuVellumParticle::new_fluid([0.04, 0.41, 0.0], [0.0, 0.0, 0.0], 0.125, 0xff2a8fb0),
            GpuVellumParticle::new_fluid([0.22, 0.4, 0.15], [0.0, 0.0, 0.0], 0.125, 0xff2a8fb0),
            GpuVellumParticle::new_cloth([0.0, 0.34, 0.0], [0.0, 0.0, 0.0], 0.05, 1, 0xffffffff),
        ];
        let positions: Vec<[f32; 3]> = particles.iter().map(|p| p.position()).collect();
        let mut cpu_grid = MortonHashGridCpu::new(1024, 0.1, [-4.0, 0.0, -4.0]);
        cpu_grid.rebuild(&positions);

        pipeline.upload_particles(queue, &particles);
        pipeline
            .rebuild_morton_grid_gpu(
                device,
                queue,
                particles.len() as u32,
                [-4.0, 0.0, -4.0],
                0.1,
            )
            .expect("GPU Morton rebuild should succeed");
        let (gpu_indices, gpu_ranges, gpu_overflow) = pipeline
            .readback_morton_grid(device, queue, particles.len())
            .expect("GPU Morton readback should succeed");

        assert_eq!(gpu_overflow, 0);
        assert_eq!(gpu_ranges, cpu_grid.cell_ranges());
        let mut sorted_gpu = gpu_indices.clone();
        sorted_gpu.sort_unstable();
        assert_eq!(sorted_gpu, vec![0, 1, 2, 3]);

        // 2. Verify live GPU Vellum step (PBF + fluid-cloth coupling + implicit viscosity)
        let mut sim_cfg = VellumSolverConfig::honey();
        sim_cfg.substeps = 2;
        sim_cfg.viscosity_iterations = 8;
        pipeline.upload_particles(queue, &particles);
        pipeline
            .step_gpu(device, queue, particles.len() as u32, &sim_cfg)
            .expect("GPU Vellum step should succeed");
        let stepped = pipeline
            .readback_particles(device, queue, particles.len())
            .expect("GPU particle readback should succeed");
        for (i, p) in stepped.iter().enumerate() {
            assert!(
                p.pos_inv_mass.iter().all(|v| v.is_finite())
                    && p.vel_phase.iter().all(|v| v.is_finite()),
                "GPU particle {i} became non-finite: {p:?}"
            );
        }
        assert!(
            stepped[3].phase() > 0.0,
            "expected GPU fluid-cloth coupling to wet cloth particle, phase={}",
            stepped[3].phase()
        );

        // 3. Verify GPU Brick-Skipped 8x8x8 SurfaceField (Rgba16Float 3D texture) + Beer-Lambert Raymarch
        particles.truncate(1);
        particles[0] = GpuVellumParticle::new_fluid([0.0, 0.4, 0.0], [0.0; 3], 0.125, 0xffffffff);
        pipeline.upload_particles(queue, &particles);
        pipeline
            .build_surface_field_gpu(device, queue, 1, 0, &sf_cfg)
            .expect("GPU SurfaceField build should succeed");

        let gpu_field = pipeline
            .readback_surface_field(device, queue)
            .expect("GPU Rgba16Float 3D texture readback should succeed");
        assert_eq!(gpu_field.len(), sf_cfg.voxel_count());

        // Voxel (8, 8, 8) is at x=0.025, y=0.425, z=0.025 -> dist ~ 0.0433m < R=0.15m => phi < 0
        let center_idx = (8 * 16 + 8) * 16 + 8;
        assert!(
            gpu_field[center_idx][0] < -1.0,
            "expected negative phi inside isolated GPU sphere, got {}",
            gpu_field[center_idx][0]
        );
        // Corner voxel (0, 0, 0) in empty brick should hold field_band = 6.0
        assert!(
            (gpu_field[0][0] - sf_cfg.field_band).abs() < 0.05,
            "expected empty brick corner phi = {}, got {}",
            sf_cfg.field_band,
            gpu_field[0][0]
        );

        let pixels = pipeline
            .raymarch_surface_gpu(
                device,
                queue,
                32,
                32,
                [0.0, 0.4, 1.2],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                0.75,
                &sf_cfg,
                &SurfaceAppearance::default(),
            )
            .expect("GPU Beer-Lambert raymarch should succeed");
        assert_eq!(pixels.len(), 32 * 32);
        let hit_count = pixels.iter().filter(|px| px[3] > 0.5).count();
        assert!(
            hit_count > 10,
            "expected Beer-Lambert raymarch to hit fluid sphere, got {hit_count} hit pixels"
        );
    }
}
