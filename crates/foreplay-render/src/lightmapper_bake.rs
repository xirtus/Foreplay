// SPDX-License-Identifier: MPL-2.0
//! GPU Monte-Carlo Lightmap Baker (L1 Directional SH) & Tetrahedral SH9 Probes (`MPL-2.0`).
//!
//! `Mirrors LightmapperRD (modules/lightmapper_rd/lightmapper_rd.cpp, lm_raster.glsl, lm_compute.glsl)`
//! with a GPU-first compute pipeline keeping every pass within `<= 5` storage buffers:
//! 1. **Conservative UV2 Chart-Texel Rasterizer (`cs_rasterize_lightmap_charts`):**
//!    Rasterizes UV2 lightmap triangles onto texel centers with conservative edge-margin fallback
//!    so thin UV seams never drop coverage.
//! 2. **Multi-Bounce Monte-Carlo Path Tracer -> L1 Directional SH (`cs_bake_lightmap_sh1`):**
//!    Traces cosine-weighted hemisphere bounces (`1..=4` bounces) through a flattened BVH with
//!    next-event estimation (directional/point/spot shadow rays), sky environment, and emissive
//!    surfaces, accumulating L1 Directional Spherical Harmonics (`sh0`, `sh1_x`, `sh1_y`, `sh1_z`).
//! 3. **Seam Edge-Dilation & Cross-Bilateral Denoiser (`cs_dilate_lightmap`, `cs_denoise_lightmap`):**
//!    Extrapolates valid border texels into adjacent margin texels to eliminate UV seam bleeding,
//!    then runs a chart-locked, position/normal/luminance edge-stopping cross-bilateral filter.
//! 4. **Tetrahedral SH9 Lightprobe Volume ([`TetrahedralProbeVolume`], `cs_bake_probes_sh9`):**
//!    Space-filling parity-matched 5-tetrahedra cell decomposition with optional grid jitter
//!    and continuous C0 barycentric SH9 interpolation for dynamic meshes/characters.

use std::f32::consts::PI;
use std::time::Instant;

use crate::gpu_scratch::{
    ComputeBinding, ComputeEncoderHelper, SH9_IRRADIANCE_CONV, copy_mapped_pod_into,
    create_buffer_bind_group, create_compute_bgl, create_compute_pipelines, create_readback_buffer,
    create_storage_buffer, create_storage_init_buffer, create_uniform_buffer,
    hash_pcg_u32_unit as hash_u32_01, map_and_wait_read_buffers, sh9_basis,
};
use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};
use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};

mod relightable;
pub use relightable::{
    CookedRelightableProbes, CookedRelightableProbesError, LightmapEmitterGroup,
    RelightableBakeError, RelightableLightmap, bake_relightable_lightmap_cpu,
};

/// Triangle input with both world-space geometry and `[0, 1]^2` UV2 lightmap chart coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LightmapTriangle {
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub p2: [f32; 4],
    pub n0: [f32; 4],
    pub n1: [f32; 4],
    pub n2: [f32; 4],
    /// `[u0, v0, u1, v1]` in `[0.0, 1.0]`.
    pub uv0_uv1: [f32; 4],
    /// `[u2, v2, chart_id_f32, double_sided_f32]`.
    pub uv2_and_flags: [f32; 4],
    /// `[albedo_r, albedo_g, albedo_b, roughness]`.
    pub albedo: [f32; 4],
    /// `[emissive_r, emissive_g, emissive_b, metallic]`.
    pub emissive: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<LightmapTriangle>() == 160);

impl LightmapTriangle {
    /// Construct a single-sided diffuse/emissive triangle with explicit UV2 chart coordinates.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        p: [Vec3; 3],
        n: [Vec3; 3],
        uv2: [Vec2; 3],
        chart_id: u32,
        albedo: [f32; 3],
        emissive: [f32; 3],
        double_sided: bool,
    ) -> Self {
        let n0 = n[0].normalize_or_zero();
        let n1 = n[1].normalize_or_zero();
        let n2 = n[2].normalize_or_zero();
        Self {
            p0: [p[0].x, p[0].y, p[0].z, 1.0],
            p1: [p[1].x, p[1].y, p[1].z, 1.0],
            p2: [p[2].x, p[2].y, p[2].z, 1.0],
            n0: [n0.x, n0.y, n0.z, 0.0],
            n1: [n1.x, n1.y, n1.z, 0.0],
            n2: [n2.x, n2.y, n2.z, 0.0],
            uv0_uv1: [uv2[0].x, uv2[0].y, uv2[1].x, uv2[1].y],
            uv2_and_flags: [
                uv2[2].x,
                uv2[2].y,
                chart_id as f32,
                if double_sided { 1.0 } else { 0.0 },
            ],
            albedo: [albedo[0], albedo[1], albedo[2], 0.8],
            emissive: [emissive[0], emissive[1], emissive[2], 0.0],
        }
    }
}

/// Flattened 48-byte BVH node for lightmap raytracing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightmapBvhNode {
    pub aabb_min: [f32; 4],
    pub aabb_max: [f32; 4],
    /// `[is_leaf (1/0), tri_offset_or_left, tri_count_or_right, pad]`
    pub meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<LightmapBvhNode>() == 48);

/// Light source descriptor for baked direct + indirect lighting.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LightmapLight {
    /// `xyz` = world position, `w` = type (`0=Directional, 1=Point, 2=Spot`).
    pub position_and_type: [f32; 4],
    /// `xyz` = travel direction, `w` = range in meters.
    pub direction_and_range: [f32; 4],
    /// `rgb` = linear color, `w` = energy.
    pub color_and_energy: [f32; 4],
    /// `x` = `cos(inner)`, `y` = `cos(outer)`, `z` = source radius (soft shadow), `w` = pad.
    pub spot_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<LightmapLight>() == 64);

impl Default for LightmapLight {
    fn default() -> Self {
        Self::directional(Vec3::new(-0.4, -0.9, -0.2), [1.0, 0.98, 0.92], 2.0)
    }
}

impl LightmapLight {
    /// Construct a directional sun light traveling along `direction`.
    #[must_use]
    pub fn directional(direction: Vec3, color: [f32; 3], energy: f32) -> Self {
        let d = direction.normalize_or_zero();
        let d = if d.length_squared() > 1e-6 {
            d
        } else {
            Vec3::NEG_Y
        };
        Self {
            position_and_type: [0.0, 0.0, 0.0, 0.0],
            direction_and_range: [d.x, d.y, d.z, 10_000.0],
            color_and_energy: [color[0], color[1], color[2], energy.max(0.0)],
            spot_params: [1.0, -1.0, 0.0, 0.0],
        }
    }

    /// Construct an omnidirectional point light.
    #[must_use]
    pub fn point(position: Vec3, range: f32, color: [f32; 3], energy: f32) -> Self {
        Self {
            position_and_type: [position.x, position.y, position.z, 1.0],
            direction_and_range: [0.0, -1.0, 0.0, range.max(0.1)],
            color_and_energy: [color[0], color[1], color[2], energy.max(0.0)],
            spot_params: [1.0, -1.0, 0.0, 0.0],
        }
    }

    /// Construct a spotlight.
    #[must_use]
    pub fn spot(
        position: Vec3,
        direction: Vec3,
        range: f32,
        inner_angle_rad: f32,
        outer_angle_rad: f32,
        color: [f32; 3],
        energy: f32,
    ) -> Self {
        let d = direction.normalize_or_zero();
        let d = if d.length_squared() > 1e-6 {
            d
        } else {
            Vec3::NEG_Y
        };
        Self {
            position_and_type: [position.x, position.y, position.z, 2.0],
            direction_and_range: [d.x, d.y, d.z, range.max(0.1)],
            color_and_energy: [color[0], color[1], color[2], energy.max(0.0)],
            spot_params: [
                inner_angle_rad.clamp(0.0, PI).cos(),
                outer_angle_rad.clamp(inner_angle_rad, PI).cos(),
                0.0,
                0.0,
            ],
        }
    }
}

/// Rasterized surface texel in UV2 lightmap atlas space.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightmapTexel {
    /// `xyz` = world position, `w` = `1.0` if covered (`>= 0.5` valid), `0.0` if empty.
    pub pos_valid: [f32; 4],
    /// `xyz` = world unit normal, `w` = chart ID (`>= 0.0`).
    pub norm_chart: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<LightmapTexel>() == 32);

/// Packed L1 Directional Spherical Harmonics texel (`sh0` + `sh1_x`, `sh1_y`, `sh1_z`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightmapSh1Texel {
    /// `rgb` = omnidirectional/total diffuse irradiance (`E / PI`), `w` = validity (`1.0` or `0.0`).
    pub sh0: [f32; 4],
    /// `rgb` = first-order SH directional moment along `+X`, `w` = chart/confidence.
    pub sh1_x: [f32; 4],
    /// `rgb` = first-order SH directional moment along `+Y`.
    pub sh1_y: [f32; 4],
    /// `rgb` = first-order SH directional moment along `+Z`.
    pub sh1_z: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<LightmapSh1Texel>() == 64);

impl LightmapSh1Texel {
    /// Recover the dominant incoming light direction from luminance-weighted L1 moments.
    #[must_use]
    pub fn dominant_direction(&self) -> Vec3 {
        let luma = |c: [f32; 4]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let v = Vec3::new(luma(self.sh1_x), luma(self.sh1_y), luma(self.sh1_z));
        v.normalize_or_zero()
    }

    /// Evaluate directional irradiance against an arbitrary normal-mapped surface normal `normal`.
    #[must_use]
    pub fn evaluate_directional(&self, normal: Vec3) -> [f32; 3] {
        let n = normal.normalize_or_zero();
        let mut out = [0.0_f32; 3];
        for (ch, out_ch) in out.iter_mut().enumerate() {
            let e0 = self.sh0[ch].max(0.0);
            if e0 <= 1e-6 {
                continue;
            }
            let m = Vec3::new(self.sh1_x[ch], self.sh1_y[ch], self.sh1_z[ch]);
            let dir_len = (m.length() / e0).clamp(0.0, 1.0);
            let dom = if m.length_squared() > 1e-10 {
                m.normalize()
            } else {
                n
            };
            let half_lambert = 0.5 + 0.5 * n.dot(dom);
            let scale = (1.0 - dir_len) + dir_len * (half_lambert * 1.5).min(1.5);
            *out_ch = (e0 * scale).max(0.0);
        }
        out
    }
}

/// Configuration for [`bake_lightmap_cpu`] and [`bake_lightmap_gpu`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightmapBakeConfig {
    pub width: u32,
    pub height: u32,
    pub samples_per_texel: u32,
    /// Indirect bounce count (`1..=4`).
    pub max_bounces: u32,
    pub sky_color: [f32; 3],
    pub sky_energy: f32,
    /// Pixel dilation radius filling UV seam margins (`0..=8`).
    pub dilation_radius_px: u32,
    pub denoise_enabled: bool,
    pub denoise_sigma_pos: f32,
    pub denoise_sigma_luma: f32,
    pub seed: u32,
}

impl Default for LightmapBakeConfig {
    fn default() -> Self {
        Self {
            width: 32,
            height: 32,
            samples_per_texel: 16,
            max_bounces: 2,
            sky_color: [0.35, 0.50, 0.75],
            sky_energy: 0.4,
            dilation_radius_px: 2,
            denoise_enabled: true,
            denoise_sigma_pos: 1.0,
            denoise_sigma_luma: 0.5,
            seed: 1,
        }
    }
}

/// 9-coefficient (L0 + L1 + L2) RGB Spherical Harmonics lightprobe.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Sh9Probe {
    /// World probe position (`xyz`) and pad (`w`).
    pub position: [f32; 4],
    /// 9 SH RGB coefficients (`sh[k].xyz`), padded to `vec4` for WGSL alignment.
    pub sh: [[f32; 4]; 9],
}

const _: () = assert!(std::mem::size_of::<Sh9Probe>() == 160);

impl Sh9Probe {
    /// Evaluate real SH9 basis functions `[Y_0..Y_8]` for unit direction `d`.
    #[must_use]
    pub fn sh9_basis(d: Vec3) -> [f32; 9] {
        sh9_basis(d)
    }

    /// Evaluate diffuse irradiance for surface normal `normal` using Ramamoorthi-Hanrahan
    /// irradiance convolution factors (`A0 = PI, A1 = 2*PI/3, A2 = PI/4`, normalized by `1/PI`).
    #[must_use]
    pub fn evaluate_irradiance(&self, normal: Vec3) -> [f32; 3] {
        let b = Self::sh9_basis(normal);
        let mut out = [0.0_f32; 3];
        for (k, (&basis, &c)) in b.iter().zip(SH9_IRRADIANCE_CONV.iter()).enumerate() {
            let w = basis * c;
            for (out_ch, &sh_ch) in out.iter_mut().zip(self.sh[k][..3].iter()) {
                *out_ch += sh_ch * w;
            }
        }
        [out[0].max(0.0), out[1].max(0.0), out[2].max(0.0)]
    }
}

/// 3D grid perturbed into a space-filling 5-tetrahedra-per-cell probe volume (`TetrahedralProbes`).
///
/// `Mirrors LightmapGIData tetrahedral probe interpolation (scene/3d/lightmap_gi.cpp)`.
#[derive(Clone, Debug, PartialEq)]
pub struct TetrahedralProbeVolume {
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub grid_dims: [u32; 3],
    pub probes: Vec<Sh9Probe>,
}

impl TetrahedralProbeVolume {
    /// Generate a regular-perturbed probe grid inside `[bounds_min, bounds_max]` with `dims` vertices per axis.
    #[must_use]
    pub fn new(bounds_min: Vec3, bounds_max: Vec3, dims: [u32; 3], perturb_jitter: f32) -> Self {
        let nx = dims[0].clamp(2, 32);
        let ny = dims[1].clamp(2, 32);
        let nz = dims[2].clamp(2, 32);
        let span = (bounds_max - bounds_min).max(Vec3::splat(0.1));
        let step = Vec3::new(
            span.x / (nx - 1) as f32,
            span.y / (ny - 1) as f32,
            span.z / (nz - 1) as f32,
        );
        let jitter = perturb_jitter.clamp(0.0, 0.2);

        let mut probes = Vec::with_capacity((nx * ny * nz) as usize);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let mut p = bounds_min
                        + Vec3::new(ix as f32 * step.x, iy as f32 * step.y, iz as f32 * step.z);
                    // Interior vertices may perturb slightly without inverting tetrahedra
                    if jitter > 0.0
                        && ix > 0
                        && ix + 1 < nx
                        && iy > 0
                        && iy + 1 < ny
                        && iz > 0
                        && iz + 1 < nz
                    {
                        let seed = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791);
                        let jx = (hash_u32_01(seed) - 0.5) * 2.0 * jitter * step.x;
                        let jy = (hash_u32_01(seed.wrapping_add(11)) - 0.5) * 2.0 * jitter * step.y;
                        let jz = (hash_u32_01(seed.wrapping_add(29)) - 0.5) * 2.0 * jitter * step.z;
                        p += Vec3::new(jx, jy, jz);
                    }
                    probes.push(Sh9Probe {
                        position: [p.x, p.y, p.z, 1.0],
                        sh: [[0.0; 4]; 9],
                    });
                }
            }
        }
        Self {
            bounds_min,
            bounds_max: bounds_min + span,
            grid_dims: [nx, ny, nz],
            probes,
        }
    }

    #[inline]
    fn idx(&self, ix: u32, iy: u32, iz: u32) -> usize {
        ((iz * self.grid_dims[1] + iy) * self.grid_dims[0] + ix) as usize
    }

    /// Interpolate diffuse SH9 irradiance at arbitrary `world_pos` and `world_normal` using
    /// exact barycentric coordinates inside the enclosing 5-tetrahedra parity cell.
    #[must_use]
    pub fn sample_irradiance(&self, world_pos: Vec3, world_normal: Vec3) -> [f32; 3] {
        self.sample_coefficients(world_pos)
            .evaluate_irradiance(world_normal)
    }

    fn sample_coefficients(&self, world_pos: Vec3) -> Sh9Probe {
        let nx = self.grid_dims[0];
        let ny = self.grid_dims[1];
        let nz = self.grid_dims[2];
        let span = (self.bounds_max - self.bounds_min).max(Vec3::splat(1e-4));
        let uvw = ((world_pos - self.bounds_min) / span).clamp(Vec3::ZERO, Vec3::ONE);
        let fx = uvw.x * (nx - 1) as f32;
        let fy = uvw.y * (ny - 1) as f32;
        let fz = uvw.z * (nz - 1) as f32;

        let ix = (fx.floor() as u32).min(nx - 2);
        let iy = (fy.floor() as u32).min(ny - 2);
        let iz = (fz.floor() as u32).min(nz - 2);

        // 8 corners of cell
        let c = [
            self.idx(ix, iy, iz),             // 0: 000
            self.idx(ix + 1, iy, iz),         // 1: 100
            self.idx(ix, iy + 1, iz),         // 2: 010
            self.idx(ix + 1, iy + 1, iz),     // 3: 110
            self.idx(ix, iy, iz + 1),         // 4: 001
            self.idx(ix + 1, iy, iz + 1),     // 5: 101
            self.idx(ix, iy + 1, iz + 1),     // 6: 011
            self.idx(ix + 1, iy + 1, iz + 1), // 7: 111
        ];

        // Parity-matched 5-tetrahedra cube decomposition ensuring continuous face matching
        let parity = ((ix + iy + iz) & 1) == 0;
        let tets: [[usize; 4]; 5] = if parity {
            [
                [c[0], c[1], c[3], c[5]],
                [c[0], c[3], c[2], c[6]],
                [c[0], c[5], c[4], c[6]],
                [c[3], c[5], c[6], c[7]],
                [c[0], c[3], c[5], c[6]], // central regular tetrahedron
            ]
        } else {
            [
                [c[1], c[2], c[0], c[4]],
                [c[1], c[3], c[2], c[7]],
                [c[1], c[4], c[5], c[7]],
                [c[2], c[6], c[4], c[7]],
                [c[1], c[2], c[4], c[7]], // central regular tetrahedron
            ]
        };

        let p_clamped = self.bounds_min + uvw * span;
        let mut best_tet = tets[4];
        let mut best_bary = [0.25_f32; 4];
        let mut best_min_b = f32::NEG_INFINITY;

        for tet in tets {
            let p0 = Vec3::from_slice(&self.probes[tet[0]].position[..3]);
            let p1 = Vec3::from_slice(&self.probes[tet[1]].position[..3]);
            let p2 = Vec3::from_slice(&self.probes[tet[2]].position[..3]);
            let p3 = Vec3::from_slice(&self.probes[tet[3]].position[..3]);
            let bary = tet_barycentric(p_clamped, p0, p1, p2, p3);
            let min_b = bary[0].min(bary[1]).min(bary[2]).min(bary[3]);
            if min_b > best_min_b {
                best_min_b = min_b;
                best_tet = tet;
                best_bary = bary;
            }
            if min_b >= -1e-4 {
                break;
            }
        }

        // Normalize clamped barycentrics cleanly if point touched boundary epsilon
        let mut w_sum = 0.0_f32;
        for b in &mut best_bary {
            *b = b.max(0.0);
            w_sum += *b;
        }
        let inv = 1.0 / w_sum.max(1e-6);

        let mut blended = Sh9Probe::default();
        for (slot, &w_raw) in best_tet.iter().zip(best_bary.iter()) {
            let w = w_raw * inv;
            let pr = &self.probes[*slot];
            for k in 0..9 {
                for ch in 0..3 {
                    blended.sh[k][ch] += pr.sh[k][ch] * w;
                }
            }
        }
        blended
    }
}

fn tet_barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> [f32; 4] {
    let vap = p - a;
    let vbp = p - b;
    let vab = b - a;
    let vac = c - a;
    let vad = d - a;
    let vbc = c - b;
    let vbd = d - b;

    let det = vab.dot(vac.cross(vad));
    if det.abs() < 1e-8 {
        return [0.25; 4];
    }
    let inv = 1.0 / det;
    let w0 = vbp.dot(vbd.cross(vbc)) * inv;
    let w1 = vap.dot(vac.cross(vad)) * inv;
    let w2 = vap.dot(vad.cross(vab)) * inv;
    let w3 = vap.dot(vab.cross(vac)) * inv;
    [w0, w1, w2, w3]
}

/// Complete scene + bake configuration input for lightmap & probe baking.
#[derive(Clone, Debug)]
pub struct LightmapBakeInput {
    pub config: LightmapBakeConfig,
    pub triangles: Vec<LightmapTriangle>,
    pub lights: Vec<LightmapLight>,
    pub probe_volume: Option<TetrahedralProbeVolume>,
}

/// Complete lightmapper output: packed L1 SH textures (`sh0`, `sh1_x`, `sh1_y`, `sh1_z`)
/// plus optional baked [`TetrahedralProbeVolume`].
#[derive(Clone, Debug, PartialEq)]
pub struct LightmapBakeOutput {
    pub width: u32,
    pub height: u32,
    pub texels: Vec<LightmapTexel>,
    /// Separate 4 RGBA L1 SH textures (`[sh0, sh1_x, sh1_y, sh1_z]`).
    pub sh0_irradiance: Vec<[f32; 4]>,
    pub sh1_x: Vec<[f32; 4]>,
    pub sh1_y: Vec<[f32; 4]>,
    pub sh1_z: Vec<[f32; 4]>,
    pub probe_volume: Option<TetrahedralProbeVolume>,
    pub covered_texels: usize,
    pub dispatch_ms: f64,
    pub used_hardware_gpu: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct BakeUniforms {
    /// `[width, height, tri_count, light_count]`
    counts: [u32; 4],
    /// `[samples_per_texel, max_bounces, dilation_radius, seed]`
    bake_params: [u32; 4],
    /// `[probe_count, denoise_enabled (0/1), 0, 0]`
    misc_u32: [u32; 4],
    /// `[sky_r, sky_g, sky_b, sky_energy]`
    sky_and_energy: [f32; 4],
    /// `[denoise_sigma_pos, denoise_sigma_luma, 0, 0]`
    denoise_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<BakeUniforms>() == 80);

// ============================================================================
// BVH Builder & CPU/GPU Parity Evaluators
// ============================================================================

/// Build a flattened median-split BVH over `triangles`, returning `(nodes, ordered_triangles)`.
#[must_use]
pub fn build_lightmap_bvh(
    mut tris: Vec<LightmapTriangle>,
) -> (Vec<LightmapBvhNode>, Vec<LightmapTriangle>) {
    if tris.is_empty() {
        return (vec![LightmapBvhNode::default()], Vec::new());
    }
    let mut nodes = Vec::with_capacity(tris.len() * 2);
    let mut ordered = Vec::with_capacity(tris.len());
    let mut indices: Vec<usize> = (0..tris.len()).collect();
    build_bvh_rec(&mut tris, &mut indices, &mut nodes, &mut ordered);
    (nodes, ordered)
}

fn tri_bounds(t: &LightmapTriangle) -> (Vec3, Vec3, Vec3) {
    let p0 = Vec3::from_slice(&t.p0[..3]);
    let p1 = Vec3::from_slice(&t.p1[..3]);
    let p2 = Vec3::from_slice(&t.p2[..3]);
    let bmin = p0.min(p1).min(p2);
    let bmax = p0.max(p1).max(p2);
    (bmin, bmax, (bmin + bmax) * 0.5)
}

fn build_bvh_rec(
    tris: &mut [LightmapTriangle],
    indices: &mut [usize],
    nodes: &mut Vec<LightmapBvhNode>,
    ordered: &mut Vec<LightmapTriangle>,
) -> u32 {
    let node_idx = nodes.len() as u32;
    nodes.push(LightmapBvhNode::default());

    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &ti in indices.iter() {
        let (tmin, tmax, _) = tri_bounds(&tris[ti]);
        bmin = bmin.min(tmin);
        bmax = bmax.max(tmax);
    }
    let bmin = bmin - Vec3::splat(1e-4);
    let bmax = bmax + Vec3::splat(1e-4);

    if indices.len() <= 2 {
        let offset = ordered.len() as u32;
        for &ti in indices.iter() {
            ordered.push(tris[ti]);
        }
        nodes[node_idx as usize] = LightmapBvhNode {
            aabb_min: [bmin.x, bmin.y, bmin.z, 0.0],
            aabb_max: [bmax.x, bmax.y, bmax.z, 0.0],
            meta: [1, offset, indices.len() as u32, 0],
        };
        return node_idx;
    }

    let extent = bmax - bmin;
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };
    indices.sort_by(|&a, &b| {
        let ca = tri_bounds(&tris[a]).2[axis];
        let cb = tri_bounds(&tris[b]).2[axis];
        ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mid = indices.len() / 2;
    let (left_idx, right_idx) = indices.split_at_mut(mid);
    let left_child = build_bvh_rec(tris, left_idx, nodes, ordered);
    let right_child = build_bvh_rec(tris, right_idx, nodes, ordered);

    nodes[node_idx as usize] = LightmapBvhNode {
        aabb_min: [bmin.x, bmin.y, bmin.z, 0.0],
        aabb_max: [bmax.x, bmax.y, bmax.z, 0.0],
        meta: [0, left_child, right_child, 0],
    };
    node_idx
}

#[inline]
fn cosine_sample_hemisphere(n: Vec3, u1: f32, u2: f32) -> Vec3 {
    let r = u1.clamp(0.0, 1.0).sqrt();
    let phi = 2.0 * PI * u2;
    let x = r * phi.cos();
    let y = r * phi.sin();
    let z = (1.0 - u1).max(0.0).sqrt();

    let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
    let tangent = up.cross(n).normalize_or_zero();
    let bitangent = n.cross(tangent);
    (tangent * x + bitangent * y + n * z).normalize_or_zero()
}

#[inline]
fn intersect_aabb(orig: Vec3, inv_dir: Vec3, bmin: Vec3, bmax: Vec3, t_max: f32) -> bool {
    let t0 = (bmin - orig) * inv_dir;
    let t1 = (bmax - orig) * inv_dir;
    let tsmaller = t0.min(t1);
    let tbigger = t0.max(t1);
    let tmin = tsmaller.x.max(tsmaller.y).max(tsmaller.z).max(0.0);
    let tmax = tbigger.x.min(tbigger.y).min(tbigger.z).min(t_max);
    tmax >= tmin
}

fn intersect_tri(
    orig: Vec3,
    dir: Vec3,
    tri: &LightmapTriangle,
    t_max: f32,
) -> Option<(f32, Vec3, Vec3, Vec3)> {
    let p0 = Vec3::from_slice(&tri.p0[..3]);
    let p1 = Vec3::from_slice(&tri.p1[..3]);
    let p2 = Vec3::from_slice(&tri.p2[..3]);
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-7 {
        return None;
    }
    let f = 1.0 / a;
    let s = orig - p0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t <= 1e-4 || t >= t_max {
        return None;
    }
    let w = 1.0 - u - v;
    let n0 = Vec3::from_slice(&tri.n0[..3]);
    let n1 = Vec3::from_slice(&tri.n1[..3]);
    let n2 = Vec3::from_slice(&tri.n2[..3]);
    let mut norm = (n0 * w + n1 * u + n2 * v).normalize_or_zero();
    if tri.uv2_and_flags[3] > 0.5 && norm.dot(dir) > 0.0 {
        norm = -norm;
    }
    let alb = Vec3::from_slice(&tri.albedo[..3]);
    let emit = Vec3::from_slice(&tri.emissive[..3]);
    Some((t, norm, alb, emit))
}

fn trace_bvh_closest(
    orig: Vec3,
    dir: Vec3,
    nodes: &[LightmapBvhNode],
    tris: &[LightmapTriangle],
    max_t: f32,
) -> Option<(f32, Vec3, Vec3, Vec3)> {
    if tris.is_empty() || nodes.is_empty() {
        return None;
    }
    let inv_dir = Vec3::new(
        if dir.x.abs() > 1e-7 { 1.0 / dir.x } else { 1e7 },
        if dir.y.abs() > 1e-7 { 1.0 / dir.y } else { 1e7 },
        if dir.z.abs() > 1e-7 { 1.0 / dir.z } else { 1e7 },
    );
    let mut stack = [0_u32; 64];
    let mut sp = 1usize;
    let mut best_t = max_t;
    let mut best_hit: Option<(f32, Vec3, Vec3, Vec3)> = None;

    while sp > 0 {
        sp -= 1;
        let ni = stack[sp] as usize;
        let node = &nodes[ni];
        let bmin = Vec3::from_slice(&node.aabb_min[..3]);
        let bmax = Vec3::from_slice(&node.aabb_max[..3]);
        if !intersect_aabb(orig, inv_dir, bmin, bmax, best_t) {
            continue;
        }
        if node.meta[0] == 1 {
            let off = node.meta[1] as usize;
            let cnt = node.meta[2] as usize;
            for tri in &tris[off..off + cnt] {
                if let Some(hit) = intersect_tri(orig, dir, tri, best_t) {
                    best_t = hit.0;
                    best_hit = Some(hit);
                }
            }
        } else if sp + 2 <= 64 {
            stack[sp] = node.meta[1];
            stack[sp + 1] = node.meta[2];
            sp += 2;
        }
    }
    best_hit
}

fn eval_direct_lights_cpu(
    pos: Vec3,
    norm: Vec3,
    lights: &[LightmapLight],
    nodes: &[LightmapBvhNode],
    tris: &[LightmapTriangle],
) -> Vec<(Vec3, Vec3)> {
    let mut hits = Vec::new();
    let ray_orig = pos + norm * 2e-3;
    for l in lights {
        let ltype = l.position_and_type[3] as u32;
        let col = Vec3::from_slice(&l.color_and_energy[..3]) * l.color_and_energy[3];
        let (to_l, max_d, atten) = if ltype == 0 {
            let ldir = Vec3::from_slice(&l.direction_and_range[..3]).normalize_or_zero();
            (-ldir, 10_000.0_f32, 1.0_f32)
        } else {
            let lpos = Vec3::from_slice(&l.position_and_type[..3]);
            let delta = lpos - pos;
            let dist = delta.length();
            let rng = l.direction_and_range[3].max(0.1);
            if dist >= rng {
                (Vec3::Y, 0.0, 0.0)
            } else {
                let ratio = (dist / rng).clamp(0.0, 1.0);
                let win = (1.0 - ratio * ratio).powi(2);
                let mut a = win / (1.0 + dist * dist);
                let d_l = delta / dist.max(1e-5);
                if ltype == 2 {
                    let sdir = Vec3::from_slice(&l.direction_and_range[..3]).normalize_or_zero();
                    let cos_a = (-d_l).dot(sdir);
                    let cone = ((cos_a - l.spot_params[1])
                        / (l.spot_params[0] - l.spot_params[1]).max(1e-4))
                    .clamp(0.0, 1.0);
                    a *= cone * cone;
                }
                (d_l, (dist - 1e-3).max(0.0), a)
            }
        };
        let ndotl = norm.dot(to_l);
        if atten <= 1e-6 || ndotl <= 0.0 {
            continue;
        }
        if trace_bvh_closest(ray_orig, to_l, nodes, tris, max_d).is_none() {
            hits.push((col * (atten * ndotl), to_l));
        }
    }
    hits
}

fn barycentric_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> (f32, f32, f32) {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-10 {
        return (-1.0, -1.0, -1.0);
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    (u, v, w)
}

fn rasterize_chart_texel_cpu(
    px: u32,
    py: u32,
    w: u32,
    h: u32,
    tris: &[LightmapTriangle],
) -> LightmapTexel {
    let p = Vec2::new((px as f32 + 0.5) / w as f32, (py as f32 + 0.5) / h as f32);
    let margin_uv = 0.75 / (w.min(h) as f32);
    let mut best_prio = 0u32;
    let mut best = LightmapTexel::default();

    for tri in tris {
        let uv0 = Vec2::new(tri.uv0_uv1[0], tri.uv0_uv1[1]);
        let uv1 = Vec2::new(tri.uv0_uv1[2], tri.uv0_uv1[3]);
        let uv2 = Vec2::new(tri.uv2_and_flags[0], tri.uv2_and_flags[1]);
        let min_uv = uv0.min(uv1).min(uv2) - Vec2::splat(margin_uv);
        let max_uv = uv0.max(uv1).max(uv2) + Vec2::splat(margin_uv);
        if p.x < min_uv.x || p.x > max_uv.x || p.y < min_uv.y || p.y > max_uv.y {
            continue;
        }
        let (b0, b1, b2) = barycentric_2d(p, uv0, uv1, uv2);
        let exact = b0 >= -1e-4 && b1 >= -1e-4 && b2 >= -1e-4;
        let edge_near =
            !exact && b0 >= -margin_uv * 2.0 && b1 >= -margin_uv * 2.0 && b2 >= -margin_uv * 2.0;
        if !exact && !edge_near {
            continue;
        }
        let prio = if exact { 2 } else { 1 };
        if prio <= best_prio {
            continue;
        }
        best_prio = prio;
        let cb0 = b0.max(0.0);
        let cb1 = b1.max(0.0);
        let cb2 = b2.max(0.0);
        let sum = (cb0 + cb1 + cb2).max(1e-6);
        let w0 = cb0 / sum;
        let w1 = cb1 / sum;
        let w2 = cb2 / sum;
        let wp = Vec3::from_slice(&tri.p0[..3]) * w0
            + Vec3::from_slice(&tri.p1[..3]) * w1
            + Vec3::from_slice(&tri.p2[..3]) * w2;
        let wn = (Vec3::from_slice(&tri.n0[..3]) * w0
            + Vec3::from_slice(&tri.n1[..3]) * w1
            + Vec3::from_slice(&tri.n2[..3]) * w2)
            .normalize_or_zero();
        best = LightmapTexel {
            pos_valid: [wp.x, wp.y, wp.z, 1.0],
            norm_chart: [wn.x, wn.y, wn.z, tri.uv2_and_flags[2]],
        };
        if prio == 2 {
            break;
        }
    }
    best
}

/// Bake L1 Directional SH lightmap and optional [`TetrahedralProbeVolume`] on CPU.
#[must_use]
pub fn bake_lightmap_cpu(input: &LightmapBakeInput) -> LightmapBakeOutput {
    let t0 = Instant::now();
    let cfg = &input.config;
    let w = cfg.width.max(1);
    let h = cfg.height.max(1);
    let texel_count = (w as usize) * (h as usize);
    let (nodes, ordered_tris) = build_lightmap_bvh(input.triangles.clone());

    // Pass 1: Conservative chart-texel rasterizer
    let mut texels = vec![LightmapTexel::default(); texel_count];
    for py in 0..h {
        for px in 0..w {
            texels[(py * w + px) as usize] = rasterize_chart_texel_cpu(px, py, w, h, &ordered_tris);
        }
    }

    // Pass 2: Monte-Carlo Multi-Bounce Path Tracer -> L1 Directional SH
    let spp = cfg.samples_per_texel.clamp(1, 256);
    let max_bounces = cfg.max_bounces.clamp(1, 4);
    let sky = Vec3::from_slice(&cfg.sky_color) * cfg.sky_energy.max(0.0);

    let mut sh_raw = vec![LightmapSh1Texel::default(); texel_count];
    for py in 0..h {
        for px in 0..w {
            let idx = (py * w + px) as usize;
            let tex = texels[idx];
            if tex.pos_valid[3] < 0.5 {
                continue;
            }
            let pos = Vec3::from_slice(&tex.pos_valid[..3]);
            let norm = Vec3::from_slice(&tex.norm_chart[..3]).normalize_or_zero();

            let mut e0 = Vec3::ZERO;
            let mut m1_x = Vec3::ZERO;
            let mut m1_y = Vec3::ZERO;
            let mut m1_z = Vec3::ZERO;

            // Direct NEE at texel
            for (rad, dir) in
                eval_direct_lights_cpu(pos, norm, &input.lights, &nodes, &ordered_tris)
            {
                e0 += rad;
                m1_x += rad * dir.x;
                m1_y += rad * dir.y;
                m1_z += rad * dir.z;
            }

            // Indirect cosine hemisphere Monte-Carlo bounces
            let mut ind_e0 = Vec3::ZERO;
            let mut ind_mx = Vec3::ZERO;
            let mut ind_my = Vec3::ZERO;
            let mut ind_mz = Vec3::ZERO;
            for si in 0..spp {
                let s_base = (py * w + px)
                    .wrapping_mul(19_753)
                    .wrapping_add(si.wrapping_mul(9_277))
                    .wrapping_add(cfg.seed);
                let mut cur_orig = pos + norm * 2e-3;
                let mut cur_norm = norm;
                let mut throughput = Vec3::ONE;
                let mut path_rad = Vec3::ZERO;
                let mut first_dir = norm;

                for b in 0..max_bounces {
                    let u1 = hash_u32_01(s_base.wrapping_add(b * 37));
                    let u2 = hash_u32_01(s_base.wrapping_add(b * 97 + 13));
                    let ray_dir = cosine_sample_hemisphere(cur_norm, u1, u2);
                    if b == 0 {
                        first_dir = ray_dir;
                    }
                    if let Some((t_hit, h_norm, h_alb, h_emit)) =
                        trace_bvh_closest(cur_orig, ray_dir, &nodes, &ordered_tris, 10_000.0)
                    {
                        path_rad += throughput * h_emit;
                        throughput *= h_alb;
                        let hit_p = cur_orig + ray_dir * t_hit;
                        for (d_rad, _) in eval_direct_lights_cpu(
                            hit_p,
                            h_norm,
                            &input.lights,
                            &nodes,
                            &ordered_tris,
                        ) {
                            path_rad += throughput * d_rad;
                        }
                        cur_orig = hit_p + h_norm * 2e-3;
                        cur_norm = h_norm;
                    } else {
                        path_rad += throughput * sky;
                        break;
                    }
                }
                ind_e0 += path_rad;
                ind_mx += path_rad * first_dir.x;
                ind_my += path_rad * first_dir.y;
                ind_mz += path_rad * first_dir.z;
            }

            let inv_spp = 1.0 / spp as f32;
            e0 += ind_e0 * inv_spp;
            m1_x += ind_mx * inv_spp;
            m1_y += ind_my * inv_spp;
            m1_z += ind_mz * inv_spp;

            sh_raw[idx] = LightmapSh1Texel {
                sh0: [e0.x.max(0.0), e0.y.max(0.0), e0.z.max(0.0), 1.0],
                sh1_x: [m1_x.x, m1_x.y, m1_x.z, tex.norm_chart[3]],
                sh1_y: [m1_y.x, m1_y.y, m1_y.z, 1.0],
                sh1_z: [m1_z.x, m1_z.y, m1_z.z, 1.0],
            };
        }
    }

    // Pass 3a: Seam edge-dilation
    let mut dilated = sh_raw.clone();
    let rad = cfg.dilation_radius_px.min(8) as i32;
    if rad > 0 {
        for py in 0..h as i32 {
            for px in 0..w as i32 {
                let idx = (py as u32 * w + px as u32) as usize;
                if texels[idx].pos_valid[3] >= 0.5 {
                    continue;
                }
                let mut best_d2 = i32::MAX;
                let mut best_s = None;
                for dy in -rad..=rad {
                    let ny = py + dy;
                    if ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    for dx in -rad..=rad {
                        let nx = px + dx;
                        if nx < 0 || nx >= w as i32 {
                            continue;
                        }
                        let n_idx = (ny as u32 * w + nx as u32) as usize;
                        if texels[n_idx].pos_valid[3] >= 0.5 {
                            let d2 = dx * dx + dy * dy;
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_s = Some(sh_raw[n_idx]);
                            }
                        }
                    }
                }
                if let Some(mut s) = best_s {
                    s.sh0[3] = 0.5; // mark dilated margin texel
                    dilated[idx] = s;
                }
            }
        }
    }

    // Pass 3b: Cross-bilateral edge-preserving denoiser
    let sh_final = if cfg.denoise_enabled {
        denoise_lightmap_cpu(cfg, w, h, &texels, &dilated)
    } else {
        dilated
    };

    // Pass 4: Bake Tetrahedral Lightprobe Volume (SH9)
    let probe_volume = input.probe_volume.as_ref().map(|pv| {
        let mut baked = pv.clone();
        let p_spp = spp.max(8);
        for (pi, probe) in baked.probes.iter_mut().enumerate() {
            let p_pos = Vec3::from_slice(&probe.position[..3]);
            let mut sh_acc = [Vec3::ZERO; 9];
            for si in 0..p_spp {
                let s = (pi as u32)
                    .wrapping_mul(26_699)
                    .wrapping_add(si.wrapping_mul(1_973))
                    .wrapping_add(cfg.seed);
                let z = hash_u32_01(s) * 2.0 - 1.0;
                let phi = 2.0 * PI * hash_u32_01(s.wrapping_add(71));
                let r = (1.0 - z * z).max(0.0).sqrt();
                let dir = Vec3::new(r * phi.cos(), r * phi.sin(), z);

                let rad = if let Some((t_hit, h_norm, h_alb, h_emit)) =
                    trace_bvh_closest(p_pos, dir, &nodes, &ordered_tris, 10_000.0)
                {
                    let hp = p_pos + dir * t_hit;
                    let mut total = h_emit;
                    for (d_rad, _) in
                        eval_direct_lights_cpu(hp, h_norm, &input.lights, &nodes, &ordered_tris)
                    {
                        total += h_alb * d_rad;
                    }
                    total
                } else {
                    sky
                };
                let basis = Sh9Probe::sh9_basis(dir);
                let weight = 4.0 * PI / p_spp as f32;
                for k in 0..9 {
                    sh_acc[k] += rad * (basis[k] * weight);
                }
            }
            for (dst, src) in probe.sh.iter_mut().zip(sh_acc.iter()) {
                *dst = [src.x, src.y, src.z, 0.0];
            }
        }
        baked
    });

    unpack_output(w, h, texels, &sh_final, probe_volume, t0, false)
}

fn denoise_lightmap_cpu(
    cfg: &LightmapBakeConfig,
    w: u32,
    h: u32,
    texels: &[LightmapTexel],
    dilated: &[LightmapSh1Texel],
) -> Vec<LightmapSh1Texel> {
    let mut out = dilated.to_vec();
    let inv_2pos2 = 0.5 / cfg.denoise_sigma_pos.max(0.05).powi(2);
    let inv_luma = 1.0 / cfg.denoise_sigma_luma.max(0.05);
    for py in 0..h as i32 {
        for px in 0..w as i32 {
            let idx = (py as u32 * w + px as u32) as usize;
            if texels[idx].pos_valid[3] < 0.5 {
                continue;
            }
            let c_tex = texels[idx];
            let c_sh = dilated[idx];
            let c_pos = Vec3::from_slice(&c_tex.pos_valid[..3]);
            let c_norm = Vec3::from_slice(&c_tex.norm_chart[..3]);
            let c_lum = 0.2126 * c_sh.sh0[0] + 0.7152 * c_sh.sh0[1] + 0.0722 * c_sh.sh0[2];

            let mut acc0 = Vec3::ZERO;
            let mut accx = Vec3::ZERO;
            let mut accy = Vec3::ZERO;
            let mut accz = Vec3::ZERO;
            let mut w_sum = 0.0_f32;

            for dy in -2_i32..=2 {
                let ny = (py + dy).clamp(0, h as i32 - 1) as u32;
                for dx in -2_i32..=2 {
                    let nx = (px + dx).clamp(0, w as i32 - 1) as u32;
                    let n_idx = (ny * w + nx) as usize;
                    let n_tex = texels[n_idx];
                    if n_tex.pos_valid[3] < 0.5
                        || (n_tex.norm_chart[3] - c_tex.norm_chart[3]).abs() > 0.5
                    {
                        continue;
                    }
                    let n_sh = dilated[n_idx];
                    let n_pos = Vec3::from_slice(&n_tex.pos_valid[..3]);
                    let n_norm = Vec3::from_slice(&n_tex.norm_chart[..3]);
                    let n_lum = 0.2126 * n_sh.sh0[0] + 0.7152 * n_sh.sh0[1] + 0.0722 * n_sh.sh0[2];

                    let w_p = (-c_pos.distance_squared(n_pos) * inv_2pos2).exp();
                    let w_n = c_norm.dot(n_norm).max(0.0).powi(8);
                    let w_l = (-(c_lum - n_lum).abs() * inv_luma).exp();
                    let wt = w_p * w_n * w_l;

                    acc0 += Vec3::from_slice(&n_sh.sh0[..3]) * wt;
                    accx += Vec3::from_slice(&n_sh.sh1_x[..3]) * wt;
                    accy += Vec3::from_slice(&n_sh.sh1_y[..3]) * wt;
                    accz += Vec3::from_slice(&n_sh.sh1_z[..3]) * wt;
                    w_sum += wt;
                }
            }
            if w_sum > 1e-6 {
                let inv = 1.0 / w_sum;
                out[idx] = LightmapSh1Texel {
                    sh0: [acc0.x * inv, acc0.y * inv, acc0.z * inv, 1.0],
                    sh1_x: [accx.x * inv, accx.y * inv, accx.z * inv, c_sh.sh1_x[3]],
                    sh1_y: [accy.x * inv, accy.y * inv, accy.z * inv, 1.0],
                    sh1_z: [accz.x * inv, accz.y * inv, accz.z * inv, 1.0],
                };
            }
        }
    }
    out
}

fn unpack_output(
    width: u32,
    height: u32,
    texels: Vec<LightmapTexel>,
    sh_final: &[LightmapSh1Texel],
    probe_volume: Option<TetrahedralProbeVolume>,
    t0: Instant,
    used_hardware_gpu: bool,
) -> LightmapBakeOutput {
    let mut sh0_irradiance = Vec::with_capacity(sh_final.len());
    let mut sh1_x = Vec::with_capacity(sh_final.len());
    let mut sh1_y = Vec::with_capacity(sh_final.len());
    let mut sh1_z = Vec::with_capacity(sh_final.len());
    for s in sh_final {
        sh0_irradiance.push(s.sh0);
        sh1_x.push(s.sh1_x);
        sh1_y.push(s.sh1_y);
        sh1_z.push(s.sh1_z);
    }
    let covered_texels = texels.iter().filter(|t| t.pos_valid[3] >= 0.5).count();
    LightmapBakeOutput {
        width,
        height,
        texels,
        sh0_irradiance,
        sh1_x,
        sh1_y,
        sh1_z,
        probe_volume,
        covered_texels,
        dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
        used_hardware_gpu,
    }
}

/// Execute the 4-pass GPU Lightmap Baker & Tetrahedral Probe Baker (`LIGHTMAP_BAKE_WGSL`) on `wgpu::Device`.
///
/// Falls back cleanly to [`bake_lightmap_cpu`] if no hardware device is available.
pub fn bake_lightmap_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    input: &LightmapBakeInput,
) -> Result<LightmapBakeOutput, RenderHardwareError> {
    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        return Ok(bake_lightmap_cpu(input));
    };

    let t0 = Instant::now();
    let cfg = &input.config;
    let w = cfg.width.max(1);
    let h = cfg.height.max(1);
    let texel_count = (w as usize) * (h as usize);
    let (nodes, ordered_tris) = build_lightmap_bvh(input.triangles.clone());

    let tri_buf_data = if ordered_tris.is_empty() {
        vec![LightmapTriangle::new(
            [Vec3::ZERO; 3],
            [Vec3::Y; 3],
            [Vec2::ZERO; 3],
            0,
            [0.0; 3],
            [0.0; 3],
            false,
        )]
    } else {
        ordered_tris.clone()
    };
    let light_buf_data = if input.lights.is_empty() {
        vec![LightmapLight::directional(Vec3::NEG_Y, [0.0; 3], 0.0)]
    } else {
        input.lights.clone()
    };
    let mut probe_data = input
        .probe_volume
        .as_ref()
        .map(|pv| pv.probes.clone())
        .unwrap_or_default();
    let probe_count = probe_data.len() as u32;
    if probe_data.is_empty() {
        probe_data.push(Sh9Probe::default());
    }

    let u = BakeUniforms {
        counts: [w, h, ordered_tris.len() as u32, input.lights.len() as u32],
        bake_params: [
            cfg.samples_per_texel.clamp(1, 256),
            cfg.max_bounces.clamp(1, 4),
            cfg.dilation_radius_px.min(8),
            cfg.seed,
        ],
        misc_u32: [probe_count, u32::from(cfg.denoise_enabled), 0, 0],
        sky_and_energy: [
            cfg.sky_color[0],
            cfg.sky_color[1],
            cfg.sky_color[2],
            cfg.sky_energy.max(0.0),
        ],
        denoise_params: [
            cfg.denoise_sigma_pos.max(0.05),
            cfg.denoise_sigma_luma.max(0.05),
            0.0,
            0.0,
        ],
    };

    use ComputeBinding as B;
    let bgl = create_compute_bgl(
        device,
        "lm_unified_bgl",
        &[
            B::Uniform,
            B::StorageRo,
            B::StorageRo,
            B::StorageRo,
            B::StorageRw,
            B::StorageRw,
            B::StorageRw,
            B::StorageRw,
        ],
    );
    let pipes = create_compute_pipelines(
        device,
        "lightmap_bake_wgsl",
        LIGHTMAP_BAKE_WGSL,
        &bgl,
        &[
            "cs_rasterize_lightmap_charts",
            "cs_bake_lightmap_sh1",
            "cs_dilate_lightmap",
            "cs_denoise_lightmap",
            "cs_bake_probes_sh9",
        ],
        None,
    );

    let u_buf = create_uniform_buffer(device, "lm_u", &u);
    let tri_buf = create_storage_init_buffer(
        device,
        "lm_tris",
        &tri_buf_data,
        wgpu::BufferUsages::empty(),
    );
    let bvh_buf = create_storage_init_buffer(device, "lm_bvh", &nodes, wgpu::BufferUsages::empty());
    let light_buf = create_storage_init_buffer(
        device,
        "lm_lights",
        &light_buf_data,
        wgpu::BufferUsages::empty(),
    );
    let probe_buf = create_storage_init_buffer(
        device,
        "lm_probes",
        &probe_data,
        wgpu::BufferUsages::COPY_SRC,
    );

    let tex_len = texel_count * std::mem::size_of::<LightmapTexel>();
    let sh_len = texel_count * std::mem::size_of::<LightmapSh1Texel>();
    let probe_bytes = (probe_data.len() * std::mem::size_of::<Sh9Probe>()).max(16) as u64;

    let texel_buf = create_storage_buffer(device, "lm_texels", tex_len as u64, true);
    let sh_a_buf = create_storage_buffer(device, "lm_sh_a", sh_len as u64, true);
    let sh_b_buf = create_storage_buffer(device, "lm_sh_b", sh_len as u64, false);

    let rb_tex = create_readback_buffer(device, "lm_rb_tex", tex_len as u64);
    let rb_sh = create_readback_buffer(device, "lm_rb_sh", sh_len as u64);
    let rb_probes = create_readback_buffer(device, "lm_rb_probes", probe_bytes);

    let bg = create_buffer_bind_group(
        device,
        "lm_unified_bg",
        &bgl,
        &[
            &u_buf, &tri_buf, &bvh_buf, &light_buf, &texel_buf, &sh_a_buf, &sh_b_buf, &probe_buf,
        ],
    );

    let (wg_x, wg_y) = (w.div_ceil(8), h.div_ceil(8));
    let mut enc = ComputeEncoderHelper::new(device, "lm_enc");
    enc.dispatch("lm_rast_pass", &pipes[0], &bg, [wg_x, wg_y, 1]);
    enc.dispatch("lm_bake_pass", &pipes[1], &bg, [wg_x, wg_y, 1]);
    enc.dispatch("lm_dil_pass", &pipes[2], &bg, [wg_x, wg_y, 1]);
    enc.dispatch("lm_den_pass", &pipes[3], &bg, [wg_x, wg_y, 1]);
    if probe_count > 0 {
        enc.dispatch(
            "lm_probe_pass",
            &pipes[4],
            &bg,
            [probe_count.div_ceil(64), 1, 1],
        );
    }
    enc.copy_buf(&texel_buf, &rb_tex, tex_len as u64);
    enc.copy_buf(&sh_a_buf, &rb_sh, sh_len as u64);
    if probe_count > 0 {
        enc.copy_buf(
            &probe_buf,
            &rb_probes,
            (probe_count as usize * std::mem::size_of::<Sh9Probe>()) as u64,
        );
    }
    enc.submit(queue);

    if input.probe_volume.is_some() {
        map_and_wait_read_buffers(device, &[&rb_tex, &rb_sh, &rb_probes])?;
    } else {
        map_and_wait_read_buffers(device, &[&rb_tex, &rb_sh])?;
    }
    let mut texels = Vec::with_capacity(texel_count);
    let mut sh_final = Vec::with_capacity(texel_count);
    copy_mapped_pod_into(&rb_tex, texel_count, &mut texels)?;
    copy_mapped_pod_into(&rb_sh, texel_count, &mut sh_final)?;

    let probe_volume = if let Some(pv) = &input.probe_volume {
        let mut probes = Vec::with_capacity(probe_count as usize);
        copy_mapped_pod_into(&rb_probes, probe_count as usize, &mut probes)?;
        Some(TetrahedralProbeVolume {
            bounds_min: pv.bounds_min,
            bounds_max: pv.bounds_max,
            grid_dims: pv.grid_dims,
            probes,
        })
    } else {
        None
    };

    Ok(unpack_output(
        w,
        h,
        texels,
        &sh_final,
        probe_volume,
        t0,
        true,
    ))
}

/// WGSL compute shader suite for lightmap chart rasterization, Monte-Carlo BVH L1 SH baking,
/// seam dilation, cross-bilateral denoising, and tetrahedral SH9 probe baking.
pub const LIGHTMAP_BAKE_WGSL: &str = r#"
struct BakeUniforms {
    counts: vec4<u32>,
    bake_params: vec4<u32>,
    misc_u32: vec4<u32>,
    sky_and_energy: vec4<f32>,
    denoise_params: vec4<f32>,
};

struct LightmapTriangle {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    uv0_uv1: vec4<f32>,
    uv2_and_flags: vec4<f32>,
    albedo: vec4<f32>,
    emissive: vec4<f32>,
};

struct LightmapBvhNode {
    aabb_min: vec4<f32>,
    aabb_max: vec4<f32>,
    info: vec4<u32>,
};

struct LightmapLight {
    position_and_type: vec4<f32>,
    direction_and_range: vec4<f32>,
    color_and_energy: vec4<f32>,
    spot_params: vec4<f32>,
};

struct LightmapTexel {
    pos_valid: vec4<f32>,
    norm_chart: vec4<f32>,
};

struct LightmapSh1Texel {
    sh0: vec4<f32>,
    sh1_x: vec4<f32>,
    sh1_y: vec4<f32>,
    sh1_z: vec4<f32>,
};

struct Sh9Probe {
    position: vec4<f32>,
    sh: array<vec4<f32>, 9>,
};

@group(0) @binding(0) var<uniform> u: BakeUniforms;
@group(0) @binding(1) var<storage, read> tris: array<LightmapTriangle>;
@group(0) @binding(2) var<storage, read> bvh_nodes: array<LightmapBvhNode>;
@group(0) @binding(3) var<storage, read> bake_lights: array<LightmapLight>;
@group(0) @binding(4) var<storage, read_write> texels_rw: array<LightmapTexel>;
@group(0) @binding(5) var<storage, read_write> sh1_a: array<LightmapSh1Texel>;
@group(0) @binding(6) var<storage, read_write> sh1_b: array<LightmapSh1Texel>;
@group(0) @binding(7) var<storage, read_write> probes: array<Sh9Probe>;

const PI_F: f32 = 3.14159265359;

fn barycentric_2d(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> vec3<f32> {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let d00 = dot(v0, v0);
    let d01 = dot(v0, v1);
    let d11 = dot(v1, v1);
    let d20 = dot(v2, v0);
    let d21 = dot(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if abs(denom) < 1e-10 {
        return vec3<f32>(-1.0);
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    return vec3<f32>(1.0 - v - w, v, w);
}

@compute @workgroup_size(8, 8, 1)
fn cs_rasterize_lightmap_charts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.counts.x;
    let h = u.counts.y;
    if gid.x >= w || gid.y >= h {
        return;
    }
    let idx = gid.y * w + gid.x;
    let p = vec2<f32>((f32(gid.x) + 0.5) / f32(w), (f32(gid.y) + 0.5) / f32(h));
    let margin_uv = 0.75 / f32(min(w, h));
    let tri_count = u.counts.z;

    var best_prio = 0u;
    var best = LightmapTexel(vec4<f32>(0.0), vec4<f32>(0.0));

    for (var ti = 0u; ti < tri_count; ti = ti + 1u) {
        let tri = tris[ti];
        let uv0 = tri.uv0_uv1.xy;
        let uv1 = tri.uv0_uv1.zw;
        let uv2 = tri.uv2_and_flags.xy;
        let min_uv = min(min(uv0, uv1), uv2) - vec2<f32>(margin_uv);
        let max_uv = max(max(uv0, uv1), uv2) + vec2<f32>(margin_uv);
        if p.x < min_uv.x || p.x > max_uv.x || p.y < min_uv.y || p.y > max_uv.y {
            continue;
        }
        let b = barycentric_2d(p, uv0, uv1, uv2);
        let exact = b.x >= -1e-4 && b.y >= -1e-4 && b.z >= -1e-4;
        let edge_near = !exact && b.x >= -margin_uv * 2.0 && b.y >= -margin_uv * 2.0 && b.z >= -margin_uv * 2.0;
        if !exact && !edge_near {
            continue;
        }
        let prio = select(1u, 2u, exact);
        if prio <= best_prio {
            continue;
        }
        best_prio = prio;
        let cb = max(b, vec3<f32>(0.0));
        let wb = cb / max(cb.x + cb.y + cb.z, 1e-6);
        let wp = tri.p0.xyz * wb.x + tri.p1.xyz * wb.y + tri.p2.xyz * wb.z;
        let wn = normalize(tri.n0.xyz * wb.x + tri.n1.xyz * wb.y + tri.n2.xyz * wb.z);
        best = LightmapTexel(vec4<f32>(wp, 1.0), vec4<f32>(wn, tri.uv2_and_flags.z));
        if prio == 2u {
            break;
        }
    }
    texels_rw[idx] = best;
}

// ---- Pass 2: Multi-Bounce Monte-Carlo Path Tracer -> L1 Directional SH ----

fn hash_u32_01(seed_in: u32) -> f32 {
    var s = seed_in * 747796405u + 2891336453u;
    s = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    s = s ^ (s >> 22u);
    return f32(s >> 8u) / 16777216.0;
}

fn cosine_sample_hemi(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(clamp(u1, 0.0, 1.0));
    let phi = 2.0 * PI_F * u2;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(1.0 - u1, 0.0));
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tang = normalize(cross(up, n));
    let bitang = cross(n, tang);
    return normalize(tang * x + bitang * y + n * z);
}

fn intersect_aabb(orig: vec3<f32>, inv_dir: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_max: f32) -> bool {
    let t0 = (bmin - orig) * inv_dir;
    let t1 = (bmax - orig) * inv_dir;
    let ts = min(t0, t1);
    let tb = max(t0, t1);
    let tmin = max(max(ts.x, ts.y), max(ts.z, 0.0));
    let tmax = min(min(tb.x, tb.y), min(tb.z, t_max));
    return tmax >= tmin;
}

struct HitInfo {
    hit: bool,
    t: f32,
    norm: vec3<f32>,
    alb: vec3<f32>,
    emit: vec3<f32>,
};

fn trace_bvh(orig: vec3<f32>, dir: vec3<f32>, max_t: f32) -> HitInfo {
    var best = HitInfo(false, max_t, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    if u.counts.z == 0u {
        return best;
    }
    let inv_dir = vec3<f32>(
        select(1e7, 1.0 / dir.x, abs(dir.x) > 1e-7),
        select(1e7, 1.0 / dir.y, abs(dir.y) > 1e-7),
        select(1e7, 1.0 / dir.z, abs(dir.z) > 1e-7)
    );
    var stack: array<u32, 64>;
    var sp = 1u;
    stack[0] = 0u;

    while sp > 0u {
        sp = sp - 1u;
        let node = bvh_nodes[stack[sp]];
        if !intersect_aabb(orig, inv_dir, node.aabb_min.xyz, node.aabb_max.xyz, best.t) {
            continue;
        }
        if node.info.x == 1u {
            let off = node.info.y;
            let cnt = node.info.z;
            for (var ti = 0u; ti < cnt; ti = ti + 1u) {
                let tri = tris[off + ti];
                let e1 = tri.p1.xyz - tri.p0.xyz;
                let e2 = tri.p2.xyz - tri.p0.xyz;
                let h_v = cross(dir, e2);
                let a = dot(e1, h_v);
                if abs(a) < 1e-7 { continue; }
                let f = 1.0 / a;
                let s = orig - tri.p0.xyz;
                let u_b = f * dot(s, h_v);
                if u_b < 0.0 || u_b > 1.0 { continue; }
                let q = cross(s, e1);
                let v_b = f * dot(dir, q);
                if v_b < 0.0 || u_b + v_b > 1.0 { continue; }
                let t = f * dot(e2, q);
                if t <= 1e-4 || t >= best.t { continue; }
                let w_b = 1.0 - u_b - v_b;
                var n = normalize(tri.n0.xyz * w_b + tri.n1.xyz * u_b + tri.n2.xyz * v_b);
                if tri.uv2_and_flags.w > 0.5 && dot(n, dir) > 0.0 {
                    n = -n;
                }
                best = HitInfo(true, t, n, tri.albedo.xyz, tri.emissive.xyz);
            }
        } else if sp + 2u <= 64u {
            stack[sp] = node.info.y;
            stack[sp + 1u] = node.info.z;
            sp = sp + 2u;
        }
    }
    return best;
}

struct DirectAccum {
    e0: vec3<f32>,
    mx: vec3<f32>,
    my: vec3<f32>,
    mz: vec3<f32>,
};

fn eval_direct_lights(pos: vec3<f32>, norm: vec3<f32>) -> DirectAccum {
    var acc = DirectAccum(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    let ray_orig = pos + norm * 2e-3;
    let light_count = u.counts.w;
    for (var li = 0u; li < light_count; li = li + 1u) {
        let l = bake_lights[li];
        let ltype = u32(l.position_and_type.w);
        let col = l.color_and_energy.xyz * l.color_and_energy.w;
        var to_l = vec3<f32>(0.0, 1.0, 0.0);
        var max_d = 10000.0;
        var atten = 0.0;
        if ltype == 0u {
            to_l = -normalize(l.direction_and_range.xyz);
            atten = 1.0;
        } else {
            let delta = l.position_and_type.xyz - pos;
            let dist = length(delta);
            let rng = max(l.direction_and_range.w, 0.1);
            if dist < rng {
                let ratio = clamp(dist / rng, 0.0, 1.0);
                let win = max(1.0 - ratio * ratio, 0.0);
                atten = (win * win) / (1.0 + dist * dist);
                to_l = delta / max(dist, 1e-5);
                max_d = max(dist - 1e-3, 0.0);
                if ltype == 2u {
                    let sdir = normalize(l.direction_and_range.xyz);
                    let cos_a = dot(-to_l, sdir);
                    let cone = clamp((cos_a - l.spot_params.y) / max(l.spot_params.x - l.spot_params.y, 1e-4), 0.0, 1.0);
                    atten *= cone * cone;
                }
            }
        }
        let ndotl = dot(norm, to_l);
        if atten <= 1e-6 || ndotl <= 0.0 {
            continue;
        }
        let sh_hit = trace_bvh(ray_orig, to_l, max_d);
        if !sh_hit.hit {
            let rad = col * (atten * ndotl);
            acc.e0 += rad;
            acc.mx += rad * to_l.x;
            acc.my += rad * to_l.y;
            acc.mz += rad * to_l.z;
        }
    }
    return acc;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_lightmap_sh1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.counts.x;
    let h = u.counts.y;
    if gid.x >= w || gid.y >= h {
        return;
    }
    let idx = gid.y * w + gid.x;
    let tex = texels_rw[idx];
    if tex.pos_valid.w < 0.5 {
        sh1_a[idx] = LightmapSh1Texel(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }

    let pos = tex.pos_valid.xyz;
    let norm = normalize(tex.norm_chart.xyz);
    let direct = eval_direct_lights(pos, norm);

    var e0 = direct.e0;
    var mx = direct.mx;
    var my = direct.my;
    var mz = direct.mz;

    let spp = u.bake_params.x;
    let max_bounces = u.bake_params.y;
    let sky = u.sky_and_energy.xyz * u.sky_and_energy.w;

    var ind_e0 = vec3<f32>(0.0);
    var ind_mx = vec3<f32>(0.0);
    var ind_my = vec3<f32>(0.0);
    var ind_mz = vec3<f32>(0.0);

    for (var si = 0u; si < spp; si = si + 1u) {
        let s_base = (gid.y * w + gid.x) * 19753u + si * 9277u + u.bake_params.w;
        var cur_orig = pos + norm * 2e-3;
        var cur_norm = norm;
        var throughput = vec3<f32>(1.0);
        var path_rad = vec3<f32>(0.0);
        var first_dir = norm;

        for (var b = 0u; b < max_bounces; b = b + 1u) {
            let u1 = hash_u32_01(s_base + b * 37u);
            let u2 = hash_u32_01(s_base + b * 97u + 13u);
            let ray_dir = cosine_sample_hemi(cur_norm, u1, u2);
            if b == 0u {
                first_dir = ray_dir;
            }
            let hit = trace_bvh(cur_orig, ray_dir, 10000.0);
            if hit.hit {
                path_rad += throughput * hit.emit;
                throughput *= hit.alb;
                let hit_p = cur_orig + ray_dir * hit.t;
                let d_hit = eval_direct_lights(hit_p, hit.norm);
                path_rad += throughput * d_hit.e0;
                cur_orig = hit_p + hit.norm * 2e-3;
                cur_norm = hit.norm;
            } else {
                path_rad += throughput * sky;
                break;
            }
        }
        ind_e0 += path_rad;
        ind_mx += path_rad * first_dir.x;
        ind_my += path_rad * first_dir.y;
        ind_mz += path_rad * first_dir.z;
    }

    let inv_spp = 1.0 / f32(spp);
    e0 += ind_e0 * inv_spp;
    mx += ind_mx * inv_spp;
    my += ind_my * inv_spp;
    mz += ind_mz * inv_spp;

    sh1_a[idx] = LightmapSh1Texel(
        vec4<f32>(max(e0, vec3<f32>(0.0)), 1.0),
        vec4<f32>(mx, tex.norm_chart.w),
        vec4<f32>(my, 1.0),
        vec4<f32>(mz, 1.0)
    );
}

// ---- Pass 3: Seam Edge-Dilation & Cross-Bilateral Denoiser ----

@compute @workgroup_size(8, 8, 1)
fn cs_dilate_lightmap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.counts.x;
    let h = u.counts.y;
    if gid.x >= w || gid.y >= h {
        return;
    }
    let idx = gid.y * w + gid.x;
    let tex = texels_rw[idx];
    let rad = i32(u.bake_params.z);
    if tex.pos_valid.w >= 0.5 || rad <= 0 {
        sh1_b[idx] = sh1_a[idx];
        return;
    }

    var best_d2 = 999999;
    var best = sh1_a[idx];
    var found = false;
    for (var dy = -rad; dy <= rad; dy = dy + 1) {
        let ny = i32(gid.y) + dy;
        if ny < 0 || ny >= i32(h) { continue; }
        for (var dx = -rad; dx <= rad; dx = dx + 1) {
            let nx = i32(gid.x) + dx;
            if nx < 0 || nx >= i32(w) { continue; }
            let n_idx = u32(ny) * w + u32(nx);
            if texels_rw[n_idx].pos_valid.w >= 0.5 {
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = sh1_a[n_idx];
                    found = true;
                }
            }
        }
    }
    if found {
        best.sh0.w = 0.5;
    }
    sh1_b[idx] = best;
}

@compute @workgroup_size(8, 8, 1)
fn cs_denoise_lightmap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.counts.x;
    let h = u.counts.y;
    if gid.x >= w || gid.y >= h {
        return;
    }
    let idx = gid.y * w + gid.x;
    let c_sh = sh1_b[idx];
    let c_tex = texels_rw[idx];
    if u.misc_u32.y == 0u || c_tex.pos_valid.w < 0.5 {
        sh1_a[idx] = c_sh;
        return;
    }

    let c_pos = c_tex.pos_valid.xyz;
    let c_norm = c_tex.norm_chart.xyz;
    let c_lum = 0.2126 * c_sh.sh0.x + 0.7152 * c_sh.sh0.y + 0.0722 * c_sh.sh0.z;
    let inv_2pos2 = 0.5 / (u.denoise_params.x * u.denoise_params.x);
    let inv_luma = 1.0 / u.denoise_params.y;

    var acc0 = vec3<f32>(0.0);
    var accx = vec3<f32>(0.0);
    var accy = vec3<f32>(0.0);
    var accz = vec3<f32>(0.0);
    var w_sum = 0.0;

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let ny = u32(clamp(i32(gid.y) + dy, 0, i32(h) - 1));
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let nx = u32(clamp(i32(gid.x) + dx, 0, i32(w) - 1));
            let n_idx = ny * w + nx;
            let n_tex = texels_rw[n_idx];
            if n_tex.pos_valid.w < 0.5 || abs(n_tex.norm_chart.w - c_tex.norm_chart.w) > 0.5 {
                continue;
            }
            let n_sh = sh1_b[n_idx];
            let diff = c_pos - n_tex.pos_valid.xyz;
            let w_p = exp(-dot(diff, diff) * inv_2pos2);
            let nd = max(dot(c_norm, n_tex.norm_chart.xyz), 0.0);
            let nd2 = nd * nd;
            let nd4 = nd2 * nd2;
            let w_n = nd4 * nd4;
            let n_lum = 0.2126 * n_sh.sh0.x + 0.7152 * n_sh.sh0.y + 0.0722 * n_sh.sh0.z;
            let w_l = exp(-abs(c_lum - n_lum) * inv_luma);
            let wt = w_p * w_n * w_l;

            acc0 += n_sh.sh0.xyz * wt;
            accx += n_sh.sh1_x.xyz * wt;
            accy += n_sh.sh1_y.xyz * wt;
            accz += n_sh.sh1_z.xyz * wt;
            w_sum += wt;
        }
    }
    if w_sum > 1e-6 {
        let inv = 1.0 / w_sum;
        sh1_a[idx] = LightmapSh1Texel(
            vec4<f32>(acc0 * inv, 1.0),
            vec4<f32>(accx * inv, c_sh.sh1_x.w),
            vec4<f32>(accy * inv, 1.0),
            vec4<f32>(accz * inv, 1.0)
        );
    } else {
        sh1_a[idx] = c_sh;
    }
}

// ---- Pass 4: Tetrahedral Lightprobe SH9 Baker ----

@compute @workgroup_size(64, 1, 1)
fn cs_bake_probes_sh9(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pi = gid.x;
    if pi >= u.misc_u32.x {
        return;
    }
    let p_pos = probes[pi].position.xyz;
    let p_spp = max(u.bake_params.x, 8u);
    let sky = u.sky_and_energy.xyz * u.sky_and_energy.w;
    let weight = 4.0 * PI_F / f32(p_spp);

    var sh_acc: array<vec3<f32>, 9>;
    for (var k = 0u; k < 9u; k = k + 1u) {
        sh_acc[k] = vec3<f32>(0.0);
    }

    for (var si = 0u; si < p_spp; si = si + 1u) {
        let s = pi * 26699u + si * 1973u + u.bake_params.w;
        let z = hash_u32_01(s) * 2.0 - 1.0;
        let phi = 2.0 * PI_F * hash_u32_01(s + 71u);
        let r = sqrt(max(1.0 - z * z, 0.0));
        let dir = vec3<f32>(r * cos(phi), r * sin(phi), z);

        let hit = trace_bvh(p_pos, dir, 10000.0);
        var rad = sky;
        if hit.hit {
            let hp = p_pos + dir * hit.t;
            rad = hit.emit + hit.alb * eval_direct_lights(hp, hit.norm).e0;
        }

        let b0 = 0.2820948;
        let b1 = 0.4886025 * dir.y;
        let b2 = 0.4886025 * dir.z;
        let b3 = 0.4886025 * dir.x;
        let b4 = 1.0925484 * dir.x * dir.y;
        let b5 = 1.0925484 * dir.y * dir.z;
        let b6 = 0.31539157 * (3.0 * dir.z * dir.z - 1.0);
        let b7 = 1.0925484 * dir.x * dir.z;
        let b8 = 0.5462742 * (dir.x * dir.x - dir.y * dir.y);
        let basis = array<f32, 9>(b0, b1, b2, b3, b4, b5, b6, b7, b8);

        for (var k = 0u; k < 9u; k = k + 1u) {
            sh_acc[k] += rad * (basis[k] * weight);
        }
    }

    for (var k = 0u; k < 9u; k = k + 1u) {
        probes[pi].sh[k] = vec4<f32>(sh_acc[k], 0.0);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn add_quad_tris(
        tris: &mut Vec<LightmapTriangle>,
        p: [Vec3; 4],
        n: Vec3,
        uv_rect: [Vec2; 2],
        chart_id: u32,
        albedo: [f32; 3],
        emissive: [f32; 3],
    ) {
        let [uv_min, uv_max] = uv_rect;
        let uv00 = Vec2::new(uv_min.x, uv_min.y);
        let uv10 = Vec2::new(uv_max.x, uv_min.y);
        let uv11 = Vec2::new(uv_max.x, uv_max.y);
        let uv01 = Vec2::new(uv_min.x, uv_max.y);
        tris.push(LightmapTriangle::new(
            [p[0], p[1], p[2]],
            [n, n, n],
            [uv00, uv10, uv11],
            chart_id,
            albedo,
            emissive,
            true,
        ));
        tris.push(LightmapTriangle::new(
            [p[0], p[2], p[3]],
            [n, n, n],
            [uv00, uv11, uv01],
            chart_id,
            albedo,
            emissive,
            true,
        ));
    }

    fn build_cornell_box_scene() -> LightmapBakeInput {
        let mut tris = Vec::new();
        // Floor [-2, 2]^2 at y = 0 in UV chart [0.06, 0.44]^2
        add_quad_tris(
            &mut tris,
            [
                Vec3::new(-2.0, 0.0, -2.0),
                Vec3::new(2.0, 0.0, -2.0),
                Vec3::new(2.0, 0.0, 2.0),
                Vec3::new(-2.0, 0.0, 2.0),
            ],
            Vec3::Y,
            [Vec2::new(0.06, 0.06), Vec2::new(0.44, 0.44)],
            0,
            [0.8, 0.8, 0.8],
            [0.0; 3],
        );
        // Glowing red left wall at x = -2 in UV chart [0.56..0.94] x [0.06..0.44]
        add_quad_tris(
            &mut tris,
            [
                Vec3::new(-2.0, 0.0, -2.0),
                Vec3::new(-2.0, 0.0, 2.0),
                Vec3::new(-2.0, 3.0, 2.0),
                Vec3::new(-2.0, 3.0, -2.0),
            ],
            Vec3::X,
            [Vec2::new(0.56, 0.06), Vec2::new(0.94, 0.44)],
            1,
            [0.8, 0.15, 0.15],
            [1.6, 0.25, 0.15],
        );
        // Right dark absorber wall at x = +2 in UV chart [0.06..0.44] x [0.56..0.94]
        add_quad_tris(
            &mut tris,
            [
                Vec3::new(2.0, 0.0, 2.0),
                Vec3::new(2.0, 0.0, -2.0),
                Vec3::new(2.0, 3.0, -2.0),
                Vec3::new(2.0, 3.0, 2.0),
            ],
            Vec3::NEG_X,
            [Vec2::new(0.06, 0.56), Vec2::new(0.44, 0.94)],
            2,
            [0.2, 0.75, 0.3],
            [0.0; 3],
        );

        let lights = vec![LightmapLight::point(
            Vec3::new(0.0, 2.4, 0.0),
            12.0,
            [1.0, 0.95, 0.9],
            3.5,
        )];
        let probe_volume = Some(TetrahedralProbeVolume::new(
            Vec3::new(-1.8, 0.2, -1.8),
            Vec3::new(1.8, 2.8, 1.8),
            [3, 3, 3],
            0.05,
        ));

        LightmapBakeInput {
            config: LightmapBakeConfig {
                width: 24,
                height: 24,
                samples_per_texel: 16,
                max_bounces: 2,
                sky_color: [0.3, 0.45, 0.7],
                sky_energy: 0.35,
                dilation_radius_px: 2,
                denoise_enabled: true,
                denoise_sigma_pos: 1.0,
                denoise_sigma_luma: 0.6,
                seed: 7,
            },
            triangles: tris,
            lights,
            probe_volume,
        }
    }

    #[test]
    fn relightable_groups_match_conventional_lamp_and_emission_bakes() {
        let mut scene = build_cornell_box_scene();
        // An ungrouped lamp joins the sky and belongs to the base pass.
        scene.lights.push(LightmapLight::directional(
            Vec3::new(0.7, -1.0, 0.3),
            [0.1, 0.3, 0.7],
            0.25,
        ));
        let groups = [
            LightmapEmitterGroup {
                light_indices: &[0],
                emissive_triangle_indices: &[],
            },
            LightmapEmitterGroup {
                light_indices: &[],
                emissive_triangle_indices: &[2, 3],
            },
        ];
        let relightable = bake_relightable_lightmap_cpu(&scene, &groups).expect("relightable bake");
        assert_eq!(relightable.group_count(), 2);

        let mut max_atlas_error = 0.0_f32;
        let mut max_probe_error = 0.0_f32;
        let mut floor_red = Vec::new();
        for multipliers in [
            [[0.0; 3], [0.0; 3]],
            [[1.0; 3], [0.0; 3]],
            [[0.0; 3], [1.0; 3]],
            [[1.0; 3], [1.0; 3]],
            [[0.35, 0.15, 1.2], [1.3, 0.45, 0.05]],
        ] {
            let actual = relightable
                .compose(&multipliers)
                .expect("compose emitter groups");
            let mut conventional = scene.clone();
            for (channel, multiplier) in multipliers[0].into_iter().enumerate() {
                conventional.lights[0].color_and_energy[channel] *= multiplier;
            }
            for triangle in &mut conventional.triangles[2..4] {
                for (channel, multiplier) in multipliers[1].into_iter().enumerate() {
                    triangle.emissive[channel] *= multiplier;
                }
            }
            let expected = bake_lightmap_cpu(&conventional);
            assert_eq!(actual.texels, expected.texels);
            for (actual_coeffs, expected_coeffs) in [
                (&actual.sh0_irradiance, &expected.sh0_irradiance),
                (&actual.sh1_x, &expected.sh1_x),
                (&actual.sh1_y, &expected.sh1_y),
                (&actual.sh1_z, &expected.sh1_z),
            ] {
                for (actual_channels, expected_channels) in
                    actual_coeffs.iter().zip(expected_coeffs)
                {
                    assert_eq!(actual_channels[3], expected_channels[3]);
                    for channel in 0..3 {
                        max_atlas_error = max_atlas_error
                            .max((actual_channels[channel] - expected_channels[channel]).abs());
                    }
                }
            }
            let actual_probes = actual.probe_volume.as_ref().unwrap();
            let expected_probes = expected.probe_volume.as_ref().unwrap();
            for (actual, expected) in actual_probes.probes.iter().zip(&expected_probes.probes) {
                assert_eq!(actual.position, expected.position);
                for (&actual, &expected) in
                    actual.sh.iter().flatten().zip(expected.sh.iter().flatten())
                {
                    max_probe_error = max_probe_error.max((actual - expected).abs());
                }
            }
            floor_red.push(actual.sh0_irradiance[5 * 24 + 5][0]);
        }

        assert!(
            floor_red[0] > 0.0,
            "the base still receives ambient and sky light"
        );
        assert!(
            floor_red[1] > floor_red[0] + 0.01,
            "lamp switching must change illumination"
        );
        assert!(
            floor_red[2] > floor_red[0] + 0.01,
            "emission switching must change illumination"
        );
        assert!(max_atlas_error < 5e-6 && max_probe_error < 5e-6);
        eprintln!(
            "relightable reference: floor red {floor_red:?}; max SH1 atlas error {max_atlas_error:.9}; max SH9 probe error {max_probe_error:.9}"
        );
    }

    #[test]
    fn relightable_groups_reject_invalid_membership_and_multipliers() {
        let mut scene = build_cornell_box_scene();
        let duplicate = LightmapEmitterGroup {
            light_indices: &[0, 0],
            emissive_triangle_indices: &[],
        };
        assert_eq!(
            bake_relightable_lightmap_cpu(&scene, &[duplicate]).unwrap_err(),
            RelightableBakeError::InvalidEmitterIndex,
        );
        let out_of_range = LightmapEmitterGroup {
            light_indices: &[],
            emissive_triangle_indices: &[99],
        };
        assert_eq!(
            bake_relightable_lightmap_cpu(&scene, &[out_of_range]).unwrap_err(),
            RelightableBakeError::InvalidEmitterIndex,
        );
        let bake = bake_relightable_lightmap_cpu(&scene, &[]).expect("base-only bake");
        assert_eq!(
            bake.compose(&[[1.0; 3]]).unwrap_err(),
            RelightableBakeError::InvalidGroupMultipliers
        );
        scene.config.width = u32::MAX;
        assert_eq!(
            bake_relightable_lightmap_cpu(&scene, &[]).unwrap_err(),
            RelightableBakeError::BudgetExceeded,
        );
    }

    #[test]
    fn lightmapper_cooked_relightable_probes_roundtrip_into_raster_gi() {
        use crate::PerspectiveCamera3D;
        use crate::gi_probes::GiEnvironment;
        use crate::wgpu_backend::{HardwareDrawItem3D, HardwareSceneConfig};
        use bevy_math::Mat4;

        let scene = build_cornell_box_scene();
        let group = LightmapEmitterGroup {
            light_indices: &[0],
            emissive_triangle_indices: &[2, 3],
        };
        let baked = bake_relightable_lightmap_cpu(&scene, &[group]).unwrap();
        let cooked = baked.cook_raster_probes().unwrap();
        let bytes = cooked.to_bytes();
        let loaded = CookedRelightableProbes::from_bytes(&bytes).unwrap();
        assert_eq!(loaded, cooked);
        assert_eq!(loaded.to_bytes(), bytes);
        assert_eq!(loaded.group_count(), 1);
        let on = loaded
            .compose_raster_volume(&[[0.7, 1.2, 0.5]], 1.0)
            .unwrap();
        let off = loaded.compose_raster_volume(&[[0.0; 3]], 1.0).unwrap();
        let native_probes = baked
            .compose(&[[0.7, 1.2, 0.5]])
            .unwrap()
            .probe_volume
            .unwrap();
        let dense_cook = baked.cook_raster_probes_at([7; 3]).unwrap();
        let dense_on = dense_cook
            .compose_raster_volume(&[[0.7, 1.2, 0.5]], 1.0)
            .unwrap();

        let mut grid_sample_error = 0.0_f32;
        let mut interior_sample_error = 0.0_f32;
        let span = on.bounds_max - on.bounds_min;
        for z in 0..=4 {
            for y in 0..=4 {
                for x in 0..=4 {
                    let pos = on.bounds_min + Vec3::new(x as f32, y as f32, z as f32) * span / 4.0;
                    let raster = on.sample_irradiance(pos, Vec3::Y);
                    let direct = Vec3::from_array(native_probes.sample_irradiance(pos, Vec3::Y));
                    let error = (raster - direct).abs().max_element();
                    if (x | y | z) & 1 == 0 {
                        grid_sample_error = grid_sample_error.max(error);
                    } else {
                        interior_sample_error = interior_sample_error.max(error);
                    }
                }
            }
        }
        eprintln!(
            "probe cook: {} bytes; grid max error {grid_sample_error:.8}, interior max error {interior_sample_error:.8}",
            bytes.len()
        );
        assert!(grid_sample_error < 1e-6);

        let mut sparse_error = 0.0_f32;
        let mut dense_error = 0.0_f32;
        for z in 0..=7 {
            for y in 0..=7 {
                for x in 0..=7 {
                    let position =
                        on.bounds_min + Vec3::new(x as f32, y as f32, z as f32) * span / 7.0;
                    let reference =
                        Vec3::from_array(native_probes.sample_irradiance(position, Vec3::Y));
                    sparse_error = sparse_error.max(
                        (on.sample_irradiance(position, Vec3::Y) - reference)
                            .abs()
                            .max_element(),
                    );
                    dense_error = dense_error.max(
                        (dense_on.sample_irradiance(position, Vec3::Y) - reference)
                            .abs()
                            .max_element(),
                    );
                }
            }
        }
        eprintln!(
            "probe density sweep: 3³ {} bytes err={sparse_error:.8}; 7³ {} bytes err={dense_error:.8}",
            bytes.len(),
            dense_cook.to_bytes().len()
        );
        assert!(dense_error < sparse_error);

        let make_gi = |volume| {
            let mut gi = GiEnvironment::minimal_ambient([0.0; 3], 0.0);
            gi.lightmap_sh = Some(volume);
            gi
        };
        let on_gi = make_gi(on);
        let off_gi = make_gi(off);
        let (uniforms, _, _, probes) = on_gi.pack_gpu_buffers();
        assert_eq!(uniforms.counts[2], 1);
        assert_eq!(uniforms.lightmap_dims, [3, 3, 3, 0]);
        assert_eq!(probes.len(), 27);
        assert_ne!(probes, off_gi.pack_gpu_buffers().3);

        let mut device = WgpuRenderDevice::new_or_fallback();
        if device.is_hardware_accelerated() {
            let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.6, 3.7), 54.0, 1.0);
            cam.look_at(Vec3::new(0.0, 0.65, 0.0), Vec3::Y);
            let cube = HardwareDrawItem3D::new_cube(
                1.0,
                Mat4::from_translation(Vec3::new(0.0, 0.65, 0.0)),
                [0.85, 0.85, 0.85, 1.0],
                1.0,
                0.0,
            );
            let mut raster = |gi| {
                device
                    .render_scene_clustered_hdr(
                        64,
                        64,
                        &cam,
                        std::slice::from_ref(&cube),
                        &[],
                        &[],
                        &HardwareSceneConfig {
                            gi,
                            ..Default::default()
                        },
                    )
                    .expect("raster light probe render")
            };
            let lit = raster(on_gi);
            let dark = raster(off_gi);
            assert!(lit.lightmap_sh_enabled && dark.lightmap_sh_enabled);
            let max_change: f32 = lit
                .hdr_rgba32f
                .iter()
                .zip(dark.hdr_rgba32f)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            eprintln!("clustered raster SH9 switch max HDR channel delta {max_change:.6}");
            assert!(max_change > 0.01);
        }
    }

    #[test]
    fn lightmapper_cooked_probe_asset_rejects_corruption() {
        let cooked = bake_relightable_lightmap_cpu(&build_cornell_box_scene(), &[])
            .unwrap()
            .cook_raster_probes()
            .unwrap();
        let bytes = cooked.to_bytes();
        for length in [0, 51, bytes.len() - 1] {
            assert_eq!(
                CookedRelightableProbes::from_bytes(&bytes[..length]),
                Err(CookedRelightableProbesError::InvalidAsset)
            );
        }

        for (offset, corrupt_word) in [
            (8, 2_u32),
            (12, u32::MAX),
            (16, u32::MAX),
            (52, f32::NAN.to_bits()),
        ] {
            let mut corrupt = bytes.clone();
            corrupt[offset..offset + 4].copy_from_slice(&corrupt_word.to_le_bytes());
            assert_eq!(
                CookedRelightableProbes::from_bytes(&corrupt),
                Err(CookedRelightableProbesError::InvalidAsset)
            );
        }
        assert_eq!(
            cooked.compose_raster_volume(&[[1.0; 3]], 1.0),
            Err(CookedRelightableProbesError::InvalidSwitchState)
        );
    }

    #[test]
    fn furnace_energy_conservation_and_l1_sh_directional_lobe_recovery() {
        // Closed cube with emitting walls (Em = 1.0, albedo = 0.0) -> incoming irradiance/PI == 1.0
        let mut box_tris = Vec::new();
        let h = 2.0_f32;
        let faces = [
            (
                [
                    Vec3::new(-h, -h, -h),
                    Vec3::new(h, -h, -h),
                    Vec3::new(h, -h, h),
                    Vec3::new(-h, -h, h),
                ],
                Vec3::Y,
                Vec2::new(0.1, 0.1),
                Vec2::new(0.4, 0.4),
                0,
            ),
            (
                [
                    Vec3::new(-h, h, h),
                    Vec3::new(h, h, h),
                    Vec3::new(h, h, -h),
                    Vec3::new(-h, h, -h),
                ],
                Vec3::NEG_Y,
                Vec2::new(0.6, 0.1),
                Vec2::new(0.9, 0.4),
                1,
            ),
            (
                [
                    Vec3::new(-h, -h, -h),
                    Vec3::new(-h, -h, h),
                    Vec3::new(-h, h, h),
                    Vec3::new(-h, h, -h),
                ],
                Vec3::X,
                Vec2::new(0.0, 0.0),
                Vec2::new(0.01, 0.01),
                2,
            ),
            (
                [
                    Vec3::new(h, -h, h),
                    Vec3::new(h, -h, -h),
                    Vec3::new(h, h, -h),
                    Vec3::new(h, h, h),
                ],
                Vec3::NEG_X,
                Vec2::new(0.0, 0.0),
                Vec2::new(0.01, 0.01),
                3,
            ),
            (
                [
                    Vec3::new(-h, -h, h),
                    Vec3::new(h, -h, h),
                    Vec3::new(h, h, h),
                    Vec3::new(-h, h, h),
                ],
                Vec3::NEG_Z,
                Vec2::new(0.0, 0.0),
                Vec2::new(0.01, 0.01),
                4,
            ),
            (
                [
                    Vec3::new(h, -h, -h),
                    Vec3::new(-h, -h, -h),
                    Vec3::new(-h, h, -h),
                    Vec3::new(h, h, -h),
                ],
                Vec3::Z,
                Vec2::new(0.0, 0.0),
                Vec2::new(0.01, 0.01),
                5,
            ),
        ];
        for (quad, n, umin, umax, cid) in faces {
            add_quad_tris(
                &mut box_tris,
                quad,
                n,
                [umin, umax],
                cid,
                [0.0; 3],
                [1.0, 1.0, 1.0],
            );
        }
        let furnace = bake_lightmap_cpu(&LightmapBakeInput {
            config: LightmapBakeConfig {
                width: 16,
                height: 16,
                samples_per_texel: 16,
                max_bounces: 2,
                sky_energy: 0.0,
                dilation_radius_px: 1,
                denoise_enabled: false,
                seed: 1,
                ..LightmapBakeConfig::default()
            },
            triangles: box_tris,
            lights: Vec::new(),
            probe_volume: None,
        });
        // Floor texel at (0.25, 0.25) -> pixel (4, 4)
        let f_sh = furnace.sh0_irradiance[4 * 16 + 4];
        assert!(
            (f_sh[0] - 1.0).abs() < 1e-3
                && (f_sh[1] - 1.0).abs() < 1e-3
                && (f_sh[2] - 1.0).abs() < 1e-3,
            "white furnace irradiance/PI must equal 1.0, got {f_sh:?}"
        );

        // Directional light along (-1, -1, 0) (light coming from (+1, +1, 0)) recovers L1 SH lobe direction!
        let mut dir_tris = Vec::new();
        add_quad_tris(
            &mut dir_tris,
            [
                Vec3::new(-2.0, 0.0, -2.0),
                Vec3::new(2.0, 0.0, -2.0),
                Vec3::new(2.0, 0.0, 2.0),
                Vec3::new(-2.0, 0.0, 2.0),
            ],
            Vec3::Y,
            [Vec2::new(0.1, 0.1), Vec2::new(0.9, 0.9)],
            0,
            [0.8; 3],
            [0.0; 3],
        );
        let dir_bake = bake_lightmap_cpu(&LightmapBakeInput {
            config: LightmapBakeConfig {
                width: 16,
                height: 16,
                samples_per_texel: 4,
                max_bounces: 1,
                sky_energy: 0.0,
                dilation_radius_px: 1,
                denoise_enabled: false,
                seed: 1,
                ..LightmapBakeConfig::default()
            },
            triangles: dir_tris,
            lights: vec![LightmapLight::directional(
                Vec3::new(-1.0, -1.0, 0.0),
                [1.0, 1.0, 1.0],
                2.0,
            )],
            probe_volume: None,
        });
        let idx = 8 * 16 + 8;
        let sh1 = LightmapSh1Texel {
            sh0: dir_bake.sh0_irradiance[idx],
            sh1_x: dir_bake.sh1_x[idx],
            sh1_y: dir_bake.sh1_y[idx],
            sh1_z: dir_bake.sh1_z[idx],
        };
        let dom = sh1.dominant_direction();
        let expected_to_light = Vec3::new(1.0, 1.0, 0.0).normalize();
        assert!(
            dom.dot(expected_to_light) > 0.99,
            "L1 SH must recover dominant light direction {expected_to_light:?}, got {dom:?}"
        );
        // Normal tilted toward light receives higher directional irradiance than normal tilted away
        let lit_toward = sh1.evaluate_directional(Vec3::new(0.7, 0.7, 0.0));
        let lit_away = sh1.evaluate_directional(Vec3::new(-0.7, 0.7, 0.0));
        assert!(lit_toward[0] > lit_away[0] * 1.4);
    }

    #[test]
    fn wgsl_lightmap_bake_and_tetrahedral_probes_match_cpu_on_wgpu() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let scene = build_cornell_box_scene();

        let cpu_out = bake_lightmap_cpu(&scene);
        let gpu_out = bake_lightmap_gpu(Some(&gpu), &scene).expect("GPU lightmap bake");
        if gpu.device().is_some() {
            assert!(gpu_out.used_hardware_gpu);
        }

        assert_eq!(cpu_out.covered_texels, gpu_out.covered_texels);
        assert!(gpu_out.covered_texels > 0);

        // Verify seam dilation copied valid SH0 into margin texel adjacent to chart 0
        // Chart 0 spans UV [0.06, 0.44] -> pixels ~1..=10, so pixel (0, 5) is dilated margin!
        assert_eq!(
            gpu_out.sh0_irradiance[5 * 24][3],
            0.5,
            "seam dilation must populate margin texel"
        );

        let mut max_sh_err = 0.0_f32;
        for i in 0..cpu_out.sh0_irradiance.len() {
            for ch in 0..4 {
                max_sh_err = max_sh_err
                    .max((cpu_out.sh0_irradiance[i][ch] - gpu_out.sh0_irradiance[i][ch]).abs());
            }
            for ch in 0..3 {
                max_sh_err = max_sh_err.max((cpu_out.sh1_x[i][ch] - gpu_out.sh1_x[i][ch]).abs());
                max_sh_err = max_sh_err.max((cpu_out.sh1_y[i][ch] - gpu_out.sh1_y[i][ch]).abs());
                max_sh_err = max_sh_err.max((cpu_out.sh1_z[i][ch] - gpu_out.sh1_z[i][ch]).abs());
            }
        }
        assert!(
            max_sh_err < 1e-3,
            "lightmap L1 SH GPU/CPU parity err={max_sh_err}"
        );

        // Tetrahedral SH9 probe parity + C0 barycentric continuity across cell boundary
        let cpu_pv = cpu_out.probe_volume.as_ref().expect("cpu probes");
        let gpu_pv = gpu_out.probe_volume.as_ref().expect("gpu probes");
        let mut max_probe_err = 0.0_f32;
        for (a, b) in cpu_pv.probes.iter().zip(gpu_pv.probes.iter()) {
            for k in 0..9 {
                for ch in 0..3 {
                    max_probe_err = max_probe_err.max((a.sh[k][ch] - b.sh[k][ch]).abs());
                }
            }
        }
        assert!(
            max_probe_err < 1e-3,
            "probe SH9 GPU/CPU parity err={max_probe_err}"
        );

        // Check C0 continuity across cell seam x = 0.0
        let left_sample = gpu_pv.sample_irradiance(Vec3::new(-0.001, 1.4, 0.1), Vec3::Y);
        let right_sample = gpu_pv.sample_irradiance(Vec3::new(0.001, 1.4, 0.1), Vec3::Y);
        for ch in 0..3 {
            assert!(
                (left_sample[ch] - right_sample[ch]).abs() < 0.02,
                "tetrahedral barycentric interpolation must be C0 continuous across boundaries"
            );
            assert!(left_sample[ch].is_finite() && left_sample[ch] > 0.0);
        }
    }
}
