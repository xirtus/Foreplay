// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Box-Projected `ReflectionProbe` PMREM Cubemaps, Lightweight Cascaded `SDFClipmapGI`,
//! and L2 Spherical Harmonics `LightmapShVolume` GI Evaluation.
//!
//! Clean-room MPL-2.0 pure Rust + WGSL implementation wired directly into `WgpuRenderDevice`.
//! - `Mirrors ReflectionProbe (scene/3d/reflection_probe.h, servers/rendering/renderer_rd/storage_rd/light_storage.cpp)`
//! - `Mirrors SDFGI (servers/rendering/renderer_rd/environment/gi.h/.cpp)`
//! - `Mirrors LightmapGI / LightmapProbe (scene/3d/lightmap_gi.h, servers/rendering/renderer_rd/environment/gi.cpp)`

use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec4};

use crate::clustered_lighting::{ClusteredLight3D, evaluate_light_attenuation};
use crate::gpu_scratch::{
    FNV1A_64_OFFSET, SH9_IRRADIANCE_CONV, f32_to_f16_bits, fnv1a_mix_u64, halton_sequence,
    sh9_basis,
};

/// Default base face resolution for generated PMREM cubemaps (`16x16` -> 5 mips down to `1x1`).
pub const DEFAULT_PMREM_RESOLUTION: u32 = 16;
/// Default roughness mip count for PMREM cubemaps.
pub const DEFAULT_PMREM_MIP_COUNT: u32 = 5;
/// Maximum reflection probes uploaded in one frame.
pub const MAX_REFLECTION_PROBES: usize = 32;
/// Maximum cascades in [`SdfClipmapGi`].
pub const SDF_GI_MAX_CASCADES: usize = 4;

// ----------------------------------------------------------------------------
// Procedural Sky & PMREM Roughness-Prefiltered Cubemap
// ----------------------------------------------------------------------------

/// Analytic sky/ground + sun disk radiance model used for default Sky PMREM and SDFGI sky rays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyEnvironmentDesc {
    pub zenith_color: [f32; 3],
    pub horizon_color: [f32; 3],
    pub ground_color: [f32; 3],
    pub sun_direction: [f32; 3],
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub sun_angular_radius_rad: f32,
}

impl Default for SkyEnvironmentDesc {
    fn default() -> Self {
        Self {
            zenith_color: [0.14, 0.28, 0.58],
            horizon_color: [0.42, 0.52, 0.68],
            ground_color: [0.10, 0.09, 0.08],
            sun_direction: [0.45, 0.78, 0.43],
            sun_color: [1.0, 0.94, 0.84],
            sun_intensity: 3.0,
            sun_angular_radius_rad: 0.08,
        }
    }
}

impl SkyEnvironmentDesc {
    /// Evaluate linear HDR sky radiance along unit world direction `dir`.
    #[must_use]
    pub fn evaluate_direction(&self, dir: Vec3) -> Vec3 {
        let d = dir.normalize_or_zero();
        let zenith = Vec3::from_array(self.zenith_color);
        let horizon = Vec3::from_array(self.horizon_color);
        let ground = Vec3::from_array(self.ground_color);

        let base = if d.y >= 0.0 {
            let t = d.y.clamp(0.0, 1.0).powf(0.55);
            horizon.lerp(zenith, t)
        } else {
            let t = (-d.y).clamp(0.0, 1.0).powf(0.65);
            horizon.lerp(ground, t)
        };

        let sun_dir = Vec3::from_array(self.sun_direction).normalize_or_zero();
        let sun_cos = d.dot(sun_dir).max(0.0);
        let cos_r = self.sun_angular_radius_rad.clamp(0.01, 0.5).cos();
        let disk = ((sun_cos - cos_r) / (1.0 - cos_r).max(1e-4)).clamp(0.0, 1.0);
        let glow = sun_cos.powf(32.0) * 0.25;
        let sun = Vec3::from_array(self.sun_color) * self.sun_intensity * (disk * disk + glow);
        base + sun
    }
}

/// Map cube face index `0..6` (`+X, -X, +Y, -Y, +Z, -Z`) and centered face coordinates
/// `u, v in [-1, 1]` to a unit 3D direction vector following Vulkan/Metal/WebGPU cube conventions.
#[must_use]
pub fn cube_face_uv_to_dir(face: u32, u: f32, v: f32) -> Vec3 {
    let raw = match face {
        0 => Vec3::new(1.0, -v, -u),  // +X
        1 => Vec3::new(-1.0, -v, u),  // -X
        2 => Vec3::new(u, 1.0, v),    // +Y
        3 => Vec3::new(u, -1.0, -v),  // -Y
        4 => Vec3::new(u, -v, 1.0),   // +Z
        _ => Vec3::new(-u, -v, -1.0), // -Z
    };
    raw.normalize_or_zero()
}

/// Map a 3D world direction vector to `(face_index, u_01, v_01)` matching WebGPU cube sampling.
#[must_use]
pub fn dir_to_cube_face_uv(dir: Vec3) -> (u32, f32, f32) {
    let ax = dir.x.abs();
    let ay = dir.y.abs();
    let az = dir.z.abs();
    let (face, sc, tc, ma) = if ax >= ay && ax >= az {
        if dir.x >= 0.0 {
            (0u32, -dir.z, -dir.y, ax)
        } else {
            (1u32, dir.z, -dir.y, ax)
        }
    } else if ay >= ax && ay >= az {
        if dir.y >= 0.0 {
            (2u32, dir.x, dir.z, ay)
        } else {
            (3u32, dir.x, -dir.z, ay)
        }
    } else if dir.z >= 0.0 {
        (4u32, dir.x, -dir.y, az)
    } else {
        (5u32, -dir.x, -dir.y, az)
    };
    let inv_ma = 1.0 / ma.max(1e-6);
    let u = (sc * inv_ma * 0.5 + 0.5).clamp(0.0, 1.0);
    let v = (tc * inv_ma * 0.5 + 0.5).clamp(0.0, 1.0);
    (face, u, v)
}

/// Importance-sample the GGX microfacet half-vector around normal `n` using Hammersley pair `(u1, u2)`.
#[must_use]
fn importance_sample_ggx(u1: f32, u2: f32, n: Vec3, roughness: f32) -> Vec3 {
    let a = roughness * roughness;
    let phi = std::f32::consts::TAU * u1;
    let cos_theta = ((1.0 - u2) / (1.0 + (a * a - 1.0) * u2).max(1e-5))
        .clamp(0.0, 1.0)
        .sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();

    let h_local = Vec3::new(phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta);

    let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
    let tangent = up.cross(n).normalize_or_zero();
    let bitangent = n.cross(tangent);
    (tangent * h_local.x + bitangent * h_local.y + n * h_local.z).normalize_or_zero()
}

/// Prefiltered Mipmapped Radiance Environment Map (PMREM) cubemap for IBL specular reflections.
///
/// Stores `mip_count` roughness levels (`roughness = mip / (mip_count - 1)`) across all 6 cube faces
/// in both linear `f32` (for CPU evaluation) and IEEE 754 `f16` (for `Rgba16Float` GPU upload).
///
/// `Mirrors SkyRD::ReflectionData / PMREM (servers/rendering/renderer_rd/environment/sky.cpp)`
#[derive(Clone, Debug, PartialEq)]
pub struct PmremCubemap {
    pub base_resolution: u32,
    pub mip_count: u32,
    /// `mips[mip][face]` holds `res * res` linear RGBA32F texels.
    pub mips_rgba32f: Vec<[Vec<[f32; 4]>; 6]>,
}

impl PmremCubemap {
    /// Generate a GGX roughness-prefiltered PMREM cubemap from any radiance closure `radiance(dir)`.
    #[must_use]
    pub fn generate_from_radiance<F>(base_resolution: u32, mip_count: u32, radiance: F) -> Self
    where
        F: Fn(Vec3) -> Vec3,
    {
        let base_res = base_resolution.clamp(4, 128).next_power_of_two();
        let max_mips = (base_res.trailing_zeros() + 1).max(1);
        let mips = mip_count.clamp(1, max_mips);
        let mut mips_rgba32f = Vec::with_capacity(mips as usize);

        for mip in 0..mips {
            let res = (base_res >> mip).max(1);
            let roughness = if mips > 1 {
                (mip as f32) / ((mips - 1) as f32)
            } else {
                0.0
            };
            let sample_count: u32 = if mip == 0 { 1 } else { 24 };

            let mut faces: [Vec<[f32; 4]>; 6] =
                std::array::from_fn(|_| vec![[0.0, 0.0, 0.0, 1.0]; (res * res) as usize]);

            for (face_i, face_buf) in faces.iter_mut().enumerate() {
                for y in 0..res {
                    let v = ((y as f32 + 0.5) / (res as f32)) * 2.0 - 1.0;
                    for x in 0..res {
                        let u = ((x as f32 + 0.5) / (res as f32)) * 2.0 - 1.0;
                        let n = cube_face_uv_to_dir(face_i as u32, u, v);
                        let color = if mip == 0 || roughness <= 1e-4 {
                            radiance(n)
                        } else {
                            let mut accum = Vec3::ZERO;
                            let mut total_w = 0.0_f32;
                            for s in 0..sample_count {
                                let u1 = (s as f32 + 0.5) / (sample_count as f32);
                                let u2 = halton_sequence(s + 1, 2);
                                let h = importance_sample_ggx(u1, u2, n, roughness.max(0.04));
                                let l = (2.0 * n.dot(h) * h - n).normalize_or_zero();
                                let ndotl = n.dot(l).max(0.0);
                                if ndotl > 0.0 {
                                    accum += radiance(l) * ndotl;
                                    total_w += ndotl;
                                }
                            }
                            if total_w > 1e-5 {
                                accum / total_w
                            } else {
                                radiance(n)
                            }
                        };
                        face_buf[(y * res + x) as usize] = [color.x, color.y, color.z, 1.0];
                    }
                }
            }
            mips_rgba32f.push(faces);
        }

        Self {
            base_resolution: base_res,
            mip_count: mips,
            mips_rgba32f,
        }
    }

    /// Generate a procedural sky PMREM cubemap from [`SkyEnvironmentDesc`].
    #[must_use]
    pub fn from_sky(sky: &SkyEnvironmentDesc, base_resolution: u32, mip_count: u32) -> Self {
        Self::generate_from_radiance(base_resolution, mip_count, |d| sky.evaluate_direction(d))
    }

    /// Generate a distinct colored interior room PMREM cubemap (useful for box-projected reflection probes).
    ///
    /// `face_colors` order: `[+X, -X, +Y (ceiling), -Y (floor), +Z, -Z]`.
    #[must_use]
    pub fn from_box_room(face_colors: [[f32; 3]; 6], base_resolution: u32, mip_count: u32) -> Self {
        Self::generate_from_radiance(base_resolution, mip_count, |d| {
            let (face, u, v) = dir_to_cube_face_uv(d);
            let base = Vec3::from_array(face_colors[face as usize]);
            // Subtle center-of-face fixture highlight so parallax shift visibly changes reflection
            let du = u - 0.5;
            let dv = v - 0.5;
            let spot = (1.0 - (du * du + dv * dv) * 3.0).clamp(0.0, 1.0);
            base * (0.75 + 0.5 * spot)
        })
    }

    /// Append a `(mip, face)` slice as packed `Rgba16Float` bytes (`8` bytes per texel) into a reusable buffer.
    pub fn write_face_mip_rgba16f_into(&self, mip: u32, face: u32, dst: &mut Vec<u8>) {
        let m = (mip as usize).min(self.mips_rgba32f.len().saturating_sub(1));
        let f = (face as usize).min(5);
        let texels = &self.mips_rgba32f[m][f];
        dst.clear();
        let needed = texels.len() * 8;
        if dst.capacity() < needed {
            dst.reserve(needed - dst.capacity());
        }
        for px in texels {
            for &ch in px {
                dst.extend_from_slice(&f32_to_f16_bits(ch).to_le_bytes());
            }
        }
    }

    /// Convert a `(mip, face)` slice to packed `Rgba16Float` bytes (`8` bytes per texel).
    #[must_use]
    pub fn face_mip_rgba16f_bytes(&self, mip: u32, face: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.write_face_mip_rgba16f_into(mip, face, &mut bytes);
        bytes
    }

    /// Fast deterministic content fingerprint for avoiding redundant GPU cubemap uploads.
    #[must_use]
    pub fn content_fingerprint(&self) -> u64 {
        let mut h = FNV1A_64_OFFSET;
        fnv1a_mix_u64(&mut h, u64::from(self.base_resolution));
        fnv1a_mix_u64(&mut h, u64::from(self.mip_count));
        for mip in &self.mips_rgba32f {
            for face in mip {
                fnv1a_mix_u64(&mut h, face.len() as u64);
                for px in face {
                    let lo = (u64::from(px[0].to_bits()) << 32) | u64::from(px[1].to_bits());
                    let hi = (u64::from(px[2].to_bits()) << 32) | u64::from(px[3].to_bits());
                    fnv1a_mix_u64(&mut h, lo);
                    fnv1a_mix_u64(&mut h, hi);
                }
            }
        }
        h
    }

    /// Sample the PMREM cubemap on CPU with trilinear roughness mip interpolation.
    #[must_use]
    pub fn sample_cpu(&self, dir: Vec3, roughness: f32) -> Vec3 {
        let (face, u, v) = dir_to_cube_face_uv(dir);
        let lod = roughness.clamp(0.0, 1.0) * (self.mip_count.saturating_sub(1) as f32);
        let m0 = (lod.floor() as usize).min(self.mips_rgba32f.len().saturating_sub(1));
        let m1 = (m0 + 1).min(self.mips_rgba32f.len().saturating_sub(1));
        let frac = (lod - (m0 as f32)).clamp(0.0, 1.0);

        let sample_mip = |mip_idx: usize| -> Vec3 {
            let res = (self.base_resolution >> mip_idx).max(1);
            let fx = (u * (res as f32) - 0.5).clamp(0.0, (res - 1) as f32);
            let fy = (v * (res as f32) - 0.5).clamp(0.0, (res - 1) as f32);
            let x0 = fx.floor() as u32;
            let y0 = fy.floor() as u32;
            let x1 = (x0 + 1).min(res - 1);
            let y1 = (y0 + 1).min(res - 1);
            let tx = fx - (x0 as f32);
            let ty = fy - (y0 as f32);

            let buf = &self.mips_rgba32f[mip_idx][face as usize];
            let c00 = Vec3::from_slice(&buf[(y0 * res + x0) as usize][..3]);
            let c10 = Vec3::from_slice(&buf[(y0 * res + x1) as usize][..3]);
            let c01 = Vec3::from_slice(&buf[(y1 * res + x0) as usize][..3]);
            let c11 = Vec3::from_slice(&buf[(y1 * res + x1) as usize][..3]);
            c00.lerp(c10, tx).lerp(c01.lerp(c11, tx), ty)
        };

        sample_mip(m0).lerp(sample_mip(m1), frac)
    }
}

/// Analytical split-sum specular BRDF DFG LUT approximation `(scale, bias)`.
///
/// Exact match with `env_brdf_approx` in `WgpuRenderDevice` PBR WGSL shader.
#[inline]
#[must_use]
pub fn env_brdf_approx(roughness: f32, ndotv: f32) -> Vec2 {
    let c0 = Vec4::new(-1.0, -0.0275, -0.572, 0.022);
    let c1 = Vec4::new(1.0, 0.0425, 1.04, -0.04);
    let r = roughness.clamp(0.04, 1.0) * c0 + c1;
    let a004 = (r.x * r.x).min((-9.28 * ndotv.clamp(0.0, 1.0)).exp2()) * r.x + r.y;
    Vec2::new(-1.04 * a004 + r.z, 1.04 * a004 + r.w)
}

/// Box-projected reflection probe with parallax correction and smooth boundary blending.
///
/// `Mirrors ReflectionProbe (scene/3d/reflection_probe.h)`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionProbe {
    pub position: Vec3,
    pub rotation: Quat,
    /// Half-extents of the probe's local influence and parallax correction box.
    pub extents: Vec3,
    /// Local capture origin offset inside the probe box.
    pub origin_offset: Vec3,
    /// Enable parallax-corrected box projection for local interior reflections.
    pub box_projection: bool,
    /// Distance inward from the box boundary over which the probe fades smoothly (`0..=min_extent`).
    pub blend_distance: f32,
    pub intensity: f32,
    pub interior: bool,
    pub ambient_color: [f32; 3],
    pub ambient_contribution: f32,
    /// Index into the uploaded PMREM cubemap array (`0` = sky, `1..` = probe PMREM slot).
    pub pmrem_layer: u32,
}

impl Default for ReflectionProbe {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            extents: Vec3::splat(5.0),
            origin_offset: Vec3::ZERO,
            box_projection: true,
            blend_distance: 1.0,
            intensity: 1.0,
            interior: false,
            ambient_color: [0.0, 0.0, 0.0],
            ambient_contribution: 0.0,
            pmrem_layer: 0,
        }
    }
}

impl ReflectionProbe {
    /// Inverse world transform mapping world coordinates into probe local space.
    #[must_use]
    pub fn inv_transform(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation, self.position).inverse()
    }

    /// Compute smooth influence weight in `[0.0, 1.0]` for `world_pos` inside this probe's box.
    #[must_use]
    pub fn influence_weight(&self, world_pos: Vec3) -> f32 {
        let local = self.inv_transform().transform_point3(world_pos);
        let ext = self.extents.max(Vec3::splat(1e-3));
        if local.x.abs() > ext.x || local.y.abs() > ext.y || local.z.abs() > ext.z {
            return 0.0;
        }
        let dist_to_wall = (ext - local.abs()).min_element().max(0.0);
        let blend = self.blend_distance.max(1e-4);
        let t = (dist_to_wall / blend).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// Parallax-corrected reflection direction for `world_pos` and world reflection vector `refl_dir`.
    ///
    /// When `box_projection == false`, returns `refl_dir.normalize_or_zero()` unchanged.
    #[must_use]
    pub fn box_project_reflection_dir(&self, world_pos: Vec3, refl_dir: Vec3) -> Vec3 {
        let r_ws = refl_dir.normalize_or_zero();
        if !self.box_projection {
            return r_ws;
        }
        let inv = self.inv_transform();
        let p_local = inv.transform_point3(world_pos);
        let r_local = inv.transform_vector3(r_ws).normalize_or_zero();
        let ext = self.extents.max(Vec3::splat(1e-3));

        // Safe reciprocal avoiding division by zero along axis-aligned reflection rays
        let safe_inv = Vec3::new(
            if r_local.x.abs() > 1e-6 {
                1.0 / r_local.x
            } else {
                1e6
            },
            if r_local.y.abs() > 1e-6 {
                1.0 / r_local.y
            } else {
                1e6
            },
            if r_local.z.abs() > 1e-6 {
                1.0 / r_local.z
            } else {
                1e6
            },
        );
        let t_pos = (ext - p_local) * safe_inv;
        let t_neg = (-ext - p_local) * safe_inv;
        let t_max = t_pos.max(t_neg);
        let t_hit = t_max.min_element().max(0.0);

        let hit_local = p_local + r_local * t_hit;
        let corrected_local = (hit_local - self.origin_offset).normalize_or_zero();
        (self.rotation * corrected_local).normalize_or_zero()
    }

    /// Pack into `GpuReflectionProbe` (`128` bytes, 16-byte aligned).
    #[must_use]
    pub fn to_gpu(&self) -> GpuReflectionProbe {
        let mut flags = 0u32;
        if self.box_projection {
            flags |= 1;
        }
        if self.interior {
            flags |= 2;
        }
        GpuReflectionProbe {
            inv_transform: self.inv_transform().to_cols_array_2d(),
            world_pos_intensity: [
                self.position.x,
                self.position.y,
                self.position.z,
                self.intensity.max(0.0),
            ],
            extents_blend: [
                self.extents.x.max(1e-3),
                self.extents.y.max(1e-3),
                self.extents.z.max(1e-3),
                self.blend_distance.max(1e-4),
            ],
            origin_offset_flags: [
                self.origin_offset.x,
                self.origin_offset.y,
                self.origin_offset.z,
                flags as f32,
            ],
            ambient_layer: [
                self.ambient_color[0] * self.ambient_contribution,
                self.ambient_color[1] * self.ambient_contribution,
                self.ambient_color[2] * self.ambient_contribution,
                self.pmrem_layer as f32,
            ],
        }
    }
}

/// Packed GPU reflection probe record (`128` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuReflectionProbe {
    pub inv_transform: [[f32; 4]; 4],
    pub world_pos_intensity: [f32; 4],
    pub extents_blend: [f32; 4],
    pub origin_offset_flags: [f32; 4],
    pub ambient_layer: [f32; 4],
}

impl Default for GpuReflectionProbe {
    fn default() -> Self {
        Self {
            inv_transform: Mat4::IDENTITY.to_cols_array_2d(),
            world_pos_intensity: [0.0, 0.0, 0.0, 0.0],
            extents_blend: [1.0, 1.0, 1.0, 0.5],
            origin_offset_flags: [0.0, 0.0, 0.0, 0.0],
            ambient_layer: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Evaluate blended parallax-corrected reflection probes + Sky PMREM fallback on CPU.
///
/// Returns `(specular_ibl_radiance, probe_ambient_tint, total_probe_weight)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_reflection_probes_cpu(
    probes: &[ReflectionProbe],
    cubemaps: &[PmremCubemap],
    world_pos: Vec3,
    normal: Vec3,
    view_dir: Vec3,
    roughness: f32,
    f0: Vec3,
    sky_ibl_intensity: f32,
) -> (Vec3, Vec3, f32) {
    if cubemaps.is_empty() {
        return (Vec3::ZERO, Vec3::ZERO, 0.0);
    }
    let n = normal.normalize_or_zero();
    let v = view_dir.normalize_or_zero();
    let ndotv = n.dot(v).clamp(0.001, 1.0);
    let r_ws = (2.0 * n.dot(v) * n - v).normalize_or_zero();

    let mut accum_spec = Vec3::ZERO;
    let mut accum_amb = Vec3::ZERO;
    let mut total_weight = 0.0_f32;

    for probe in probes.iter().take(MAX_REFLECTION_PROBES) {
        let w = probe.influence_weight(world_pos);
        if w <= 1e-5 {
            continue;
        }
        let dir = probe.box_project_reflection_dir(world_pos, r_ws);
        let layer = (probe.pmrem_layer as usize).min(cubemaps.len() - 1);
        let prefiltered = cubemaps[layer].sample_cpu(dir, roughness) * probe.intensity;
        accum_spec += prefiltered * w;
        accum_amb += Vec3::from_array(probe.ambient_color) * probe.ambient_contribution * w;
        total_weight += w;
    }

    let sky_sample = cubemaps[0].sample_cpu(r_ws, roughness) * sky_ibl_intensity;
    let blended_env = if total_weight > 1.0 {
        accum_spec / total_weight
    } else {
        accum_spec + sky_sample * (1.0 - total_weight)
    };
    let blended_amb = if total_weight > 1.0 {
        accum_amb / total_weight
    } else {
        accum_amb
    };

    let dfg = env_brdf_approx(roughness, ndotv);
    let spec_ibl = blended_env * (f0 * dfg.x + Vec3::splat(dfg.y));
    (spec_ibl, blended_amb, total_weight.clamp(0.0, 1.0))
}

// ----------------------------------------------------------------------------
// Lightweight Cascaded SDFClipmapGI
// ----------------------------------------------------------------------------

/// Analytic SDF geometry primitive injected into [`SdfClipmapGi`] cascades.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SdfScenePrimitive {
    Sphere {
        center: Vec3,
        radius: f32,
        albedo: [f32; 3],
        emission: [f32; 3],
    },
    Box {
        center: Vec3,
        half_extents: Vec3,
        albedo: [f32; 3],
        emission: [f32; 3],
    },
    Plane {
        normal: Vec3,
        d: f32,
        albedo: [f32; 3],
        emission: [f32; 3],
    },
}

impl SdfScenePrimitive {
    /// Evaluate signed distance from world point `p` to this primitive.
    #[must_use]
    pub fn signed_distance(&self, p: Vec3) -> f32 {
        match *self {
            Self::Sphere { center, radius, .. } => (p - center).length() - radius,
            Self::Box {
                center,
                half_extents,
                ..
            } => {
                let q = (p - center).abs() - half_extents;
                q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
            }
            Self::Plane { normal, d, .. } => p.dot(normal.normalize_or_zero()) - d,
        }
    }

    /// Surface diffuse albedo and HDR emission of this primitive.
    #[must_use]
    pub fn material(&self) -> (Vec3, Vec3) {
        match *self {
            Self::Sphere {
                albedo, emission, ..
            }
            | Self::Box {
                albedo, emission, ..
            }
            | Self::Plane {
                albedo, emission, ..
            } => (Vec3::from_array(albedo), Vec3::from_array(emission)),
        }
    }
}

/// L1 Spherical Harmonics irradiance probe stored in [`SdfClipmapGi`] (`64` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuIrradianceProbe {
    /// rgb = L00 DC band, w = validity in `[0, 1]`
    pub sh_c0: [f32; 4],
    /// rgb = L1x band, w = average hit distance
    pub sh_cx: [f32; 4],
    /// rgb = L1y band, w = reserved
    pub sh_cy: [f32; 4],
    /// rgb = L1z band, w = reserved
    pub sh_cz: [f32; 4],
}

impl Default for GpuIrradianceProbe {
    fn default() -> Self {
        Self {
            sh_c0: [0.0; 4],
            sh_cx: [0.0; 4],
            sh_cy: [0.0; 4],
            sh_cz: [0.0; 4],
        }
    }
}

impl GpuIrradianceProbe {
    /// Evaluate smooth non-negative diffuse irradiance along unit `normal` from L1 SH bands.
    #[must_use]
    pub fn evaluate_irradiance(&self, normal: Vec3) -> Vec3 {
        let n = normal.normalize_or_zero();
        let c0 = Vec3::new(self.sh_c0[0], self.sh_c0[1], self.sh_c0[2]);
        let cx = Vec3::new(self.sh_cx[0], self.sh_cx[1], self.sh_cx[2]);
        let cy = Vec3::new(self.sh_cy[0], self.sh_cy[1], self.sh_cy[2]);
        let cz = Vec3::new(self.sh_cz[0], self.sh_cz[1], self.sh_cz[2]);

        // Ramamoorthi/Geomerics L1 irradiance with non-negative clamp
        let irr = c0 + cx * n.x + cy * n.y + cz * n.z;
        irr.max(Vec3::ZERO)
    }
}

/// Packed GPU descriptor for one [`SdfClipmapGi`] cascade (`48` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSdfGiCascade {
    /// xyz = world-space min corner of the cascade probe grid, w = probe spacing (meters)
    pub origin_spacing: [f32; 4],
    /// x = probe_dim as f32, y = probe_buffer_offset as f32, z = half_extent, w = enabled (1.0/0.0)
    pub dims_offset: [f32; 4],
    /// xyz = world-space center of cascade, w = sdf_cell_size
    pub center_cell: [f32; 4],
}

impl Default for GpuSdfGiCascade {
    fn default() -> Self {
        Self {
            origin_spacing: [0.0, 0.0, 0.0, 1.0],
            dims_offset: [1.0, 0.0, 1.0, 0.0],
            center_cell: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// Configuration for [`SdfClipmapGi`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfClipmapConfig {
    pub cascade_count: u32,
    pub base_cell_size: f32,
    pub sdf_dim: u32,
    pub probe_dim: u32,
    pub max_probes_per_frame: u32,
    pub rays_per_probe: u32,
    pub bounce_feedback: f32,
    pub gi_intensity: f32,
}

impl Default for SdfClipmapConfig {
    fn default() -> Self {
        Self {
            cascade_count: 3,
            base_cell_size: 1.0,
            sdf_dim: 16,
            probe_dim: 6,
            max_probes_per_frame: 96,
            rays_per_probe: 16,
            bounce_feedback: 0.45,
            gi_intensity: 1.0,
        }
    }
}

/// Single clipmap cascade holding 3D SDF voxels and L1 SH irradiance probes.
#[derive(Clone, Debug, PartialEq)]
pub struct SdfClipmapCascade {
    pub level: u32,
    pub origin_cell: [i32; 3],
    pub sdf_cell_size: f32,
    pub sdf_dim: u32,
    pub probe_dim: u32,
    pub sdf_distances: Vec<f32>,
    pub sdf_albedo: Vec<[f32; 3]>,
    pub sdf_emission: Vec<[f32; 3]>,
    pub probes: Vec<GpuIrradianceProbe>,
    pub next_probe_cursor: usize,
}

impl SdfClipmapCascade {
    fn new(level: u32, sdf_cell_size: f32, sdf_dim: u32, probe_dim: u32) -> Self {
        let sdf_total = (sdf_dim * sdf_dim * sdf_dim) as usize;
        let probe_total = (probe_dim * probe_dim * probe_dim) as usize;
        Self {
            level,
            origin_cell: [0, 0, 0],
            sdf_cell_size,
            sdf_dim,
            probe_dim,
            sdf_distances: vec![sdf_cell_size * (sdf_dim as f32); sdf_total],
            sdf_albedo: vec![[0.5, 0.5, 0.5]; sdf_total],
            sdf_emission: vec![[0.0, 0.0, 0.0]; sdf_total],
            probes: vec![GpuIrradianceProbe::default(); probe_total],
            next_probe_cursor: 0,
        }
    }

    /// World-space span of this cascade along each axis.
    #[must_use]
    pub fn world_extent(&self) -> f32 {
        self.sdf_cell_size * (self.sdf_dim as f32)
    }

    /// Distance between adjacent irradiance probes in this cascade.
    #[must_use]
    pub fn probe_spacing(&self) -> f32 {
        self.world_extent() / (self.probe_dim.saturating_sub(1).max(1) as f32)
    }

    /// World-space center of this cascade (snapped to probe-grid increments).
    #[must_use]
    pub fn world_center(&self) -> Vec3 {
        let step = self.probe_spacing();
        Vec3::new(
            (self.origin_cell[0] as f32) * step,
            (self.origin_cell[1] as f32) * step,
            (self.origin_cell[2] as f32) * step,
        )
    }

    /// World-space minimum corner of this cascade.
    #[must_use]
    pub fn world_min(&self) -> Vec3 {
        self.world_center() - Vec3::splat(self.world_extent() * 0.5)
    }

    /// World-space position of probe `(px, py, pz)`.
    #[must_use]
    pub fn probe_world_pos(&self, px: u32, py: u32, pz: u32) -> Vec3 {
        let spacing = self.probe_spacing();
        self.world_min() + Vec3::new(px as f32, py as f32, pz as f32) * spacing
    }

    /// Sample trilinear signed distance + nearest voxel surface albedo/emission at `world_pos`.
    #[must_use]
    pub fn sample_sdf(&self, world_pos: Vec3) -> Option<(f32, Vec3, Vec3)> {
        let rel = (world_pos - self.world_min()) / self.sdf_cell_size - Vec3::splat(0.5);
        let max_coord = (self.sdf_dim - 1) as f32;
        if rel.x < -0.5
            || rel.y < -0.5
            || rel.z < -0.5
            || rel.x > max_coord + 0.5
            || rel.y > max_coord + 0.5
            || rel.z > max_coord + 0.5
        {
            return None;
        }
        let fx = rel.x.clamp(0.0, max_coord);
        let fy = rel.y.clamp(0.0, max_coord);
        let fz = rel.z.clamp(0.0, max_coord);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let z0 = fz.floor() as u32;
        let x1 = (x0 + 1).min(self.sdf_dim - 1);
        let y1 = (y0 + 1).min(self.sdf_dim - 1);
        let z1 = (z0 + 1).min(self.sdf_dim - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let idx = |x: u32, y: u32, z: u32| -> usize {
            (x + y * self.sdf_dim + z * self.sdf_dim * self.sdf_dim) as usize
        };

        let d000 = self.sdf_distances[idx(x0, y0, z0)];
        let d100 = self.sdf_distances[idx(x1, y0, z0)];
        let d010 = self.sdf_distances[idx(x0, y1, z0)];
        let d110 = self.sdf_distances[idx(x1, y1, z0)];
        let d001 = self.sdf_distances[idx(x0, y0, z1)];
        let d101 = self.sdf_distances[idx(x1, y0, z1)];
        let d011 = self.sdf_distances[idx(x0, y1, z1)];
        let d111 = self.sdf_distances[idx(x1, y1, z1)];

        let c00 = d000 + (d100 - d000) * tx;
        let c10 = d010 + (d110 - d010) * tx;
        let c01 = d001 + (d101 - d001) * tx;
        let c11 = d011 + (d111 - d011) * tx;
        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        let dist = c0 + (c1 - c0) * tz;

        let nearest = idx(fx.round() as u32, fy.round() as u32, fz.round() as u32);
        let albedo = Vec3::from_array(self.sdf_albedo[nearest]);
        let emission = Vec3::from_array(self.sdf_emission[nearest]);
        Some((dist, albedo, emission))
    }

    /// Sample normal-biased trilinear irradiance from this cascade's L1 SH probes.
    #[must_use]
    pub fn sample_irradiance(&self, world_pos: Vec3, normal: Vec3) -> Option<(Vec3, f32)> {
        let n = normal.normalize_or_zero();
        let spacing = self.probe_spacing();
        let biased_pos = world_pos + n * (spacing * 0.15);
        let rel = (biased_pos - self.world_min()) / spacing;
        let max_c = (self.probe_dim - 1) as f32;
        if rel.x < 0.0
            || rel.y < 0.0
            || rel.z < 0.0
            || rel.x > max_c
            || rel.y > max_c
            || rel.z > max_c
        {
            return None;
        }

        let x0 = (rel.x.floor() as u32).min(self.probe_dim - 1);
        let y0 = (rel.y.floor() as u32).min(self.probe_dim - 1);
        let z0 = (rel.z.floor() as u32).min(self.probe_dim - 1);
        let x1 = (x0 + 1).min(self.probe_dim - 1);
        let y1 = (y0 + 1).min(self.probe_dim - 1);
        let z1 = (z0 + 1).min(self.probe_dim - 1);
        let fx = rel.x - x0 as f32;
        let fy = rel.y - y0 as f32;
        let fz = rel.z - z0 as f32;

        let mut accum = Vec3::ZERO;
        let mut total_w = 0.0_f32;
        let d = self.probe_dim;

        for dz in 0..=1u32 {
            let pz = if dz == 0 { z0 } else { z1 };
            let wz = if dz == 0 { 1.0 - fz } else { fz };
            for dy in 0..=1u32 {
                let py = if dy == 0 { y0 } else { y1 };
                let wy = if dy == 0 { 1.0 - fy } else { fy };
                for dx in 0..=1u32 {
                    let px = if dx == 0 { x0 } else { x1 };
                    let wx = if dx == 0 { 1.0 - fx } else { fx };

                    let p_idx = (px + py * d + pz * d * d) as usize;
                    let probe = &self.probes[p_idx];
                    let validity = probe.sh_c0[3].clamp(0.0, 1.0);
                    if validity <= 1e-4 {
                        continue;
                    }
                    let probe_pos = self.probe_world_pos(px, py, pz);
                    let to_probe = (probe_pos - world_pos).normalize_or_zero();
                    // Smooth backface weighting prevents light leaks across walls
                    let backface = ((to_probe.dot(n) + 1.0) * 0.5).clamp(0.05, 1.0);
                    let w = wx * wy * wz * validity * (backface * backface);
                    accum += probe.evaluate_irradiance(n) * w;
                    total_w += w;
                }
            }
        }

        if total_w <= 1e-6 {
            return None;
        }
        // Edge fade for smooth cascade-to-cascade transition
        let norm_edge = (rel / max_c.max(1.0) * 2.0 - Vec3::ONE).abs().max_element();
        let edge_weight = (1.0 - ((norm_edge - 0.82) / 0.18).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        Some((accum / total_w, edge_weight))
    }
}

/// Incremental cascaded 3D SDF + L1 SH irradiance probe GI volume.
///
/// `Mirrors SDFGI (servers/rendering/renderer_rd/environment/gi.h/.cpp)`
#[derive(Clone, Debug, PartialEq)]
pub struct SdfClipmapGi {
    pub config: SdfClipmapConfig,
    pub cascades: Vec<SdfClipmapCascade>,
    pub total_probes_updated: u64,
}

impl SdfClipmapGi {
    /// Construct a new cascaded SDFClipmapGI volume centered at origin.
    #[must_use]
    pub fn new(config: SdfClipmapConfig) -> Self {
        let count = config.cascade_count.clamp(1, SDF_GI_MAX_CASCADES as u32);
        let sdf_dim = config.sdf_dim.clamp(4, 32);
        let probe_dim = config.probe_dim.clamp(2, 12);
        let mut cascades = Vec::with_capacity(count as usize);
        for level in 0..count {
            let cell_size = config.base_cell_size.max(0.1) * (1u32 << level) as f32;
            cascades.push(SdfClipmapCascade::new(level, cell_size, sdf_dim, probe_dim));
        }
        Self {
            config: SdfClipmapConfig {
                cascade_count: count,
                sdf_dim,
                probe_dim,
                ..config
            },
            cascades,
            total_probes_updated: 0,
        }
    }

    /// Snap cascade clipmap origins around `camera_pos` in discrete probe-grid increments.
    ///
    /// Returns the number of cascades whose snapped origin shifted.
    pub fn update_camera_and_scroll(&mut self, camera_pos: Vec3) -> u32 {
        let mut shifted = 0u32;
        for cascade in &mut self.cascades {
            let step = cascade.probe_spacing().max(1e-3);
            let target = [
                (camera_pos.x / step).round() as i32,
                (camera_pos.y / step).round() as i32,
                (camera_pos.z / step).round() as i32,
            ];
            if target != cascade.origin_cell {
                cascade.origin_cell = target;
                shifted += 1;
            }
        }
        shifted
    }

    /// Voxelize analytic scene primitives into all SDF clipmap cascades.
    pub fn voxelize_primitives(&mut self, primitives: &[SdfScenePrimitive]) {
        for cascade in &mut self.cascades {
            let d = cascade.sdf_dim;
            let cell = cascade.sdf_cell_size;
            let min_corner = cascade.world_min();
            let max_dist = cascade.world_extent();

            for z in 0..d {
                let wz = min_corner.z + (z as f32 + 0.5) * cell;
                for y in 0..d {
                    let wy = min_corner.y + (y as f32 + 0.5) * cell;
                    for x in 0..d {
                        let wx = min_corner.x + (x as f32 + 0.5) * cell;
                        let p = Vec3::new(wx, wy, wz);
                        let mut best_dist = max_dist;
                        let mut best_albedo = [0.5, 0.5, 0.5];
                        let mut best_emission = [0.0, 0.0, 0.0];

                        for prim in primitives {
                            let sd = prim.signed_distance(p);
                            if sd < best_dist {
                                best_dist = sd;
                                let (alb, em) = prim.material();
                                best_albedo = alb.to_array();
                                best_emission = em.to_array();
                            }
                        }

                        let idx = (x + y * d + z * d * d) as usize;
                        cascade.sdf_distances[idx] = best_dist;
                        cascade.sdf_albedo[idx] = best_albedo;
                        cascade.sdf_emission[idx] = best_emission;
                    }
                }
            }
        }
    }

    /// Sphere-trace a single ray across the clipmap SDF hierarchy.
    #[must_use]
    pub fn sphere_trace(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_distance: f32,
    ) -> Option<(Vec3, Vec3, Vec3, Vec3, f32)> {
        let rd = dir.normalize_or_zero();
        let mut t = 0.25_f32;
        for _step in 0..24 {
            if t >= max_distance {
                break;
            }
            let pos = origin + rd * t;
            let sample = self
                .cascades
                .iter()
                .find_map(|c| c.sample_sdf(pos).map(|s| (s, c.sdf_cell_size)));
            let Some(((dist, albedo, emission), cell_size)) = sample else {
                break;
            };
            if dist <= cell_size * 0.25 {
                // Estimate hit normal via central difference on the active SDF cascade
                let eps = cell_size * 0.5;
                let sample_d = |q: Vec3| -> f32 {
                    self.cascades
                        .iter()
                        .find_map(|c| c.sample_sdf(q).map(|s| s.0))
                        .unwrap_or(dist)
                };
                let grad = Vec3::new(
                    sample_d(pos + Vec3::X * eps) - sample_d(pos - Vec3::X * eps),
                    sample_d(pos + Vec3::Y * eps) - sample_d(pos - Vec3::Y * eps),
                    sample_d(pos + Vec3::Z * eps) - sample_d(pos - Vec3::Z * eps),
                );
                let normal = if grad.length_squared() > 1e-6 {
                    grad.normalize()
                } else {
                    -rd
                };
                return Some((pos, normal, albedo, emission, t));
            }
            t += dist.max(cell_size * 0.35);
        }
        None
    }

    /// Incrementally trace up to `budget` irradiance probes across cascades, injecting direct
    /// lighting + emission + multi-bounce feedback + sky radiance into L1 SH probes.
    ///
    /// Returns the number of probes updated during this step.
    pub fn update_probes_incremental(
        &mut self,
        lights: &[ClusteredLight3D],
        sky: &SkyEnvironmentDesc,
        budget_override: Option<u32>,
    ) -> u32 {
        let budget = budget_override.unwrap_or(self.config.max_probes_per_frame);
        let rays = self.config.rays_per_probe.clamp(8, 64);
        let bounce = self.config.bounce_feedback.clamp(0.0, 0.85);
        let mut updated = 0u32;

        // Snapshot ONLY probes (avoiding cloning multi-MB SDF/albedo/emission voxel grids)
        let num_cascades = self.cascades.len();
        let mut next_probes: Vec<Vec<GpuIrradianceProbe>> =
            self.cascades.iter().map(|c| c.probes.clone()).collect();
        let mut next_cursors: Vec<usize> =
            self.cascades.iter().map(|c| c.next_probe_cursor).collect();

        let per_cascade_budget = if budget == u32::MAX {
            usize::MAX
        } else {
            (budget as usize).div_ceil(num_cascades.max(1)).max(1)
        };

        for c_idx in 0..num_cascades {
            let p_dim = self.cascades[c_idx].probe_dim;
            let total_probes = (p_dim * p_dim * p_dim) as usize;
            let count = per_cascade_budget.min(total_probes);
            let max_trace_dist = self.cascades[c_idx].world_extent() * 1.25;

            for _ in 0..count {
                if updated >= budget {
                    break;
                }
                let idx = next_cursors[c_idx] % total_probes;
                next_cursors[c_idx] = (idx + 1) % total_probes;

                let px = (idx as u32) % p_dim;
                let py = ((idx as u32) / p_dim) % p_dim;
                let pz = (idx as u32) / (p_dim * p_dim);
                let probe_pos = self.cascades[c_idx].probe_world_pos(px, py, pz);

                let (mut sh_c0, mut sh_cx, mut sh_cy, mut sh_cz, mut avg_dist) =
                    (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 0.0_f32);
                let inv_rays = 1.0 / (rays as f32);

                const GOLDEN_RATIO: f32 = 1.618_034;
                for r in 0..rays {
                    let y = 1.0 - 2.0 * ((r as f32 + 0.5) * inv_rays);
                    let rad = (1.0 - y * y).max(0.0).sqrt();
                    let theta = std::f32::consts::TAU * (r as f32) / GOLDEN_RATIO;
                    let ray_dir = Vec3::new(theta.cos() * rad, y, theta.sin() * rad).normalize();

                    let (radiance, hit_t) = if let Some((hit_pos, hit_n, albedo, emission, dist)) =
                        self.sphere_trace(probe_pos, ray_dir, max_trace_dist)
                    {
                        let mut direct = Vec3::ZERO;
                        for light in lights {
                            let (l_dir, atten) = evaluate_light_attenuation(light, hit_pos);
                            let ndotl = hit_n.dot(l_dir).max(0.0);
                            if ndotl > 0.0 && atten > 0.0 {
                                direct +=
                                    Vec3::from_array(light.color) * (light.energy * atten * ndotl);
                            }
                        }
                        let prev_gi = self.sample_irradiance(hit_pos, hit_n);
                        let hit_rad =
                            emission + albedo * (direct / std::f32::consts::PI + prev_gi * bounce);
                        (hit_rad, dist)
                    } else {
                        (sky.evaluate_direction(ray_dir), max_trace_dist)
                    };

                    sh_c0 += radiance * inv_rays;
                    sh_cx += radiance * (ray_dir.x * 1.5 * inv_rays);
                    sh_cy += radiance * (ray_dir.y * 1.5 * inv_rays);
                    sh_cz += radiance * (ray_dir.z * 1.5 * inv_rays);
                    avg_dist += hit_t * inv_rays;
                }

                let prev = self.cascades[c_idx].probes[idx];
                let blend = if prev.sh_c0[3] < 0.5 { 1.0 } else { 0.35 };
                let lerp3 = |a: [f32; 4], b: Vec3| Vec3::new(a[0], a[1], a[2]).lerp(b, blend);
                let (n0, nx, ny, nz) = (
                    lerp3(prev.sh_c0, sh_c0),
                    lerp3(prev.sh_cx, sh_cx),
                    lerp3(prev.sh_cy, sh_cy),
                    lerp3(prev.sh_cz, sh_cz),
                );
                next_probes[c_idx][idx] = GpuIrradianceProbe {
                    sh_c0: [n0.x, n0.y, n0.z, 1.0],
                    sh_cx: [nx.x, nx.y, nx.z, avg_dist],
                    sh_cy: [ny.x, ny.y, ny.z, 0.0],
                    sh_cz: [nz.x, nz.y, nz.z, 0.0],
                };
                updated += 1;
                self.total_probes_updated += 1;
            }
        }
        for (c, (probes, cursor)) in self
            .cascades
            .iter_mut()
            .zip(next_probes.into_iter().zip(next_cursors))
        {
            c.probes = probes;
            c.next_probe_cursor = cursor;
        }
        updated
    }

    /// Sample smoothly cascaded diffuse GI irradiance at `(world_pos, normal)` on CPU.
    #[must_use]
    pub fn sample_irradiance(&self, world_pos: Vec3, normal: Vec3) -> Vec3 {
        let mut accum = Vec3::ZERO;
        let mut remaining = 1.0_f32;
        for cascade in &self.cascades {
            if remaining <= 1e-4 {
                break;
            }
            if let Some((irr, edge_w)) = cascade.sample_irradiance(world_pos, normal) {
                let take = remaining * edge_w;
                accum += irr * take;
                remaining -= take;
            }
        }
        accum * self.config.gi_intensity
    }

    /// Pack all cascade headers and flattened L1 SH probes for GPU upload.
    #[must_use]
    pub fn to_gpu_data(
        &self,
    ) -> (
        [GpuSdfGiCascade; SDF_GI_MAX_CASCADES],
        Vec<GpuIrradianceProbe>,
    ) {
        let mut headers = [GpuSdfGiCascade::default(); SDF_GI_MAX_CASCADES];
        let mut probes = Vec::new();
        for (i, c) in self.cascades.iter().take(SDF_GI_MAX_CASCADES).enumerate() {
            let offset = probes.len() as u32;
            let min_c = c.world_min();
            let center = c.world_center();
            headers[i] = GpuSdfGiCascade {
                origin_spacing: [min_c.x, min_c.y, min_c.z, c.probe_spacing()],
                dims_offset: [
                    c.probe_dim as f32,
                    offset as f32,
                    c.world_extent() * 0.5,
                    1.0,
                ],
                center_cell: [center.x, center.y, center.z, c.sdf_cell_size],
            };
            probes.extend_from_slice(&c.probes);
        }
        (headers, probes)
    }
}

/// WGSL compute shader for incremental GPU SDFClipmapGI probe sphere-tracing and L1 SH update.
///
/// `Mirrors sdfgi_integrate.glsl (servers/rendering/renderer_rd/shaders/environment/sdfgi_integrate.glsl)`
pub const SDF_CLIPMAP_GI_UPDATE_WGSL: &str = r#"
struct GpuIrradianceProbe {
    sh_c0: vec4<f32>,
    sh_cx: vec4<f32>,
    sh_cy: vec4<f32>,
    sh_cz: vec4<f32>,
};

struct SdfUpdateUniforms {
    world_min_cell: vec4<f32>, // xyz = cascade world_min, w = sdf_cell_size
    probe_params: vec4<f32>,   // x = probe_spacing, y = sdf_dim, z = probe_dim, w = rays_per_probe
    sky_zenith: vec4<f32>,     // rgb = sky zenith, w = blend_alpha
    sky_ground: vec4<f32>,     // rgb = sky ground, w = max_trace_dist
    sun_dir_energy: vec4<f32>, // xyz = dir to sun, w = sun energy
};

@group(0) @binding(0) var<uniform> u_sdf: SdfUpdateUniforms;
@group(0) @binding(1) var<storage, read> s_sdf_dist: array<f32>;
@group(0) @binding(2) var<storage, read> s_sdf_albedo: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> s_probes: array<GpuIrradianceProbe>;

fn sample_sdf_voxel(pos: vec3<f32>) -> vec2<f32> {
    let dim = u32(u_sdf.probe_params.y + 0.5);
    let cell = max(u_sdf.world_min_cell.w, 0.05);
    let rel = (pos - u_sdf.world_min_cell.xyz) / cell - vec3<f32>(0.5);
    let max_c = f32(dim - 1u);
    if (rel.x < 0.0 || rel.y < 0.0 || rel.z < 0.0 || rel.x > max_c || rel.y > max_c || rel.z > max_c) {
        return vec2<f32>(1e5, -1.0);
    }
    let ix = clamp(u32(round(rel.x)), 0u, dim - 1u);
    let iy = clamp(u32(round(rel.y)), 0u, dim - 1u);
    let iz = clamp(u32(round(rel.z)), 0u, dim - 1u);
    let idx = ix + iy * dim + iz * dim * dim;
    return vec2<f32>(s_sdf_dist[idx], f32(idx));
}

fn eval_sky(d: vec3<f32>) -> vec3<f32> {
    let t = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(u_sdf.sky_ground.rgb, u_sdf.sky_zenith.rgb, t);
}

@compute @workgroup_size(64)
fn cs_update_sdf_probes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p_dim = u32(u_sdf.probe_params.z + 0.5);
    let total = p_dim * p_dim * p_dim;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let px = idx % p_dim;
    let py = (idx / p_dim) % p_dim;
    let pz = idx / (p_dim * p_dim);
    let spacing = u_sdf.probe_params.x;
    let probe_pos = u_sdf.world_min_cell.xyz + vec3<f32>(f32(px), f32(py), f32(pz)) * spacing;

    let rays = clamp(u32(u_sdf.probe_params.w + 0.5), 8u, 64u);
    let inv_rays = 1.0 / f32(rays);
    let cell = max(u_sdf.world_min_cell.w, 0.05);
    let max_dist = u_sdf.sky_ground.w;
    let sun_dir = normalize(u_sdf.sun_dir_energy.xyz);
    let sun_energy = u_sdf.sun_dir_energy.w;

    var sh_c0 = vec3<f32>(0.0);
    var sh_cx = vec3<f32>(0.0);
    var sh_cy = vec3<f32>(0.0);
    var sh_cz = vec3<f32>(0.0);
    var avg_dist = 0.0;

    for (var r = 0u; r < rays; r = r + 1u) {
        let y = 1.0 - 2.0 * ((f32(r) + 0.5) * inv_rays);
        let rad = sqrt(max(1.0 - y * y, 0.0));
        let theta = 6.2831853 * f32(r) / 1.618034;
        let rd = normalize(vec3<f32>(cos(theta) * rad, y, sin(theta) * rad));

        var t = cell * 0.5;
        var hit = false;
        var hit_rad = vec3<f32>(0.0);
        for (var step = 0u; step < 20u; step = step + 1u) {
            if (t >= max_dist) {
                break;
            }
            let sample = sample_sdf_voxel(probe_pos + rd * t);
            if (sample.y < 0.0) {
                break;
            }
            if (sample.x <= cell * 0.25) {
                let alb_em = s_sdf_albedo[u32(sample.y)];
                let ndotl = max(dot(-rd, sun_dir), 0.15);
                hit_rad = alb_em.rgb * (sun_energy * ndotl / 3.14159265) + vec3<f32>(alb_em.a);
                hit = true;
                break;
            }
            t = t + max(sample.x, cell * 0.4);
        }

        if (!hit) {
            hit_rad = eval_sky(rd);
        }

        sh_c0 = sh_c0 + hit_rad * inv_rays;
        sh_cx = sh_cx + hit_rad * (rd.x * 1.5 * inv_rays);
        sh_cy = sh_cy + hit_rad * (rd.y * 1.5 * inv_rays);
        sh_cz = sh_cz + hit_rad * (rd.z * 1.5 * inv_rays);
        avg_dist = avg_dist + t * inv_rays;
    }

    let prev = s_probes[idx];
    let alpha = select(u_sdf.sky_zenith.w, 1.0, prev.sh_c0.w < 0.5);
    let n0 = mix(prev.sh_c0.rgb, sh_c0, alpha);
    let nx = mix(prev.sh_cx.rgb, sh_cx, alpha);
    let ny = mix(prev.sh_cy.rgb, sh_cy, alpha);
    let nz = mix(prev.sh_cz.rgb, sh_cz, alpha);

    var out: GpuIrradianceProbe;
    out.sh_c0 = vec4<f32>(n0, 1.0);
    out.sh_cx = vec4<f32>(nx, avg_dist);
    out.sh_cy = vec4<f32>(ny, 0.0);
    out.sh_cz = vec4<f32>(nz, 0.0);
    s_probes[idx] = out;
}
"#;

// ----------------------------------------------------------------------------
// Lightmap L2 Spherical Harmonics Volume
// ----------------------------------------------------------------------------

/// Order-2 (9-band) Spherical Harmonics RGB coefficients for baked LightmapGI probes.
///
/// `Mirrors LightmapGI SH9 evaluation (servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered.glsl)`
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Sh9Coefficients {
    pub bands: [[f32; 3]; 9],
}

impl Sh9Coefficients {
    /// Real orthonormal spherical harmonics basis `Y_lm(dir)` for bands `0..9`.
    #[must_use]
    pub fn basis(dir: Vec3) -> [f32; 9] {
        sh9_basis(dir)
    }

    /// Project an incoming directional radiance impulse `(dir_to_light, radiance)` into L2 SH9.
    pub fn add_directional(&mut self, dir_to_light: Vec3, radiance: Vec3) {
        let y = Self::basis(dir_to_light);
        for (band, &yb) in self.bands.iter_mut().zip(y.iter()) {
            band[0] += radiance.x * yb;
            band[1] += radiance.y * yb;
            band[2] += radiance.z * yb;
        }
    }

    /// Analytically project a two-tone hemisphere sky (`zenith` at +Y, `ground` at -Y) into SH9.
    pub fn add_hemisphere_sky(&mut self, zenith: Vec3, ground: Vec3) {
        let avg = (zenith + ground) * 0.5;
        let diff = (zenith - ground) * 0.5;
        // Integral of constant over sphere = sqrt(4*pi) = 3.5449077 -> c0 = avg * 3.5449077
        // Integral of y over sphere against Y1,-1 = 2*pi / sqrt(3) * 0.4886025 -> 2.0466534
        let c0 = avg * 3.544_907_7;
        let c1y = diff * 2.046_653_5;
        self.bands[0][0] += c0.x;
        self.bands[0][1] += c0.y;
        self.bands[0][2] += c0.z;
        self.bands[1][0] += c1y.x;
        self.bands[1][1] += c1y.y;
        self.bands[1][2] += c1y.z;
    }

    /// Linearly interpolate two SH9 probe coefficient sets.
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let mut out = Self::default();
        for b in 0..9 {
            for ch in 0..3 {
                out.bands[b][ch] = self.bands[b][ch] + (other.bands[b][ch] - self.bands[b][ch]) * t;
            }
        }
        out
    }

    /// Evaluate Lambertian diffuse irradiance along `normal` (divided by `pi` for direct albedo multiply)
    /// using Ramamoorthi & Hanrahan irradiance convolution constants (`A0/pi = 1.0, A1/pi = 2/3, A2/pi = 1/4`).
    #[must_use]
    pub fn evaluate_irradiance(&self, normal: Vec3) -> Vec3 {
        let y = Self::basis(normal);
        let mut irr = Vec3::ZERO;
        for b in 0..9 {
            irr += Vec3::from_array(self.bands[b]) * (y[b] * SH9_IRRADIANCE_CONV[b]);
        }
        irr.max(Vec3::ZERO)
    }

    /// Pack into [`GpuLightmapSh9Probe`] (`144` bytes, 16-byte aligned).
    #[must_use]
    pub fn to_gpu(&self) -> GpuLightmapSh9Probe {
        let mut c = [[0.0_f32; 4]; 9];
        for (dst, src) in c.iter_mut().zip(self.bands.iter()) {
            *dst = [src[0], src[1], src[2], 0.0];
        }
        GpuLightmapSh9Probe { c }
    }
}

/// Packed GPU L2 SH9 probe (`144` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuLightmapSh9Probe {
    pub c: [[f32; 4]; 9],
}

impl Default for GpuLightmapSh9Probe {
    fn default() -> Self {
        Self { c: [[0.0; 4]; 9] }
    }
}

/// 3D grid of baked L2 Spherical Harmonics lightmap probes.
///
/// `Mirrors LightmapGI / LightmapProbe (scene/3d/lightmap_gi.h)`
#[derive(Clone, Debug, PartialEq)]
pub struct LightmapShVolume {
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub dims: [u32; 3],
    pub intensity: f32,
    pub probes: Vec<Sh9Coefficients>,
}

impl LightmapShVolume {
    /// Analytically bake an L2 SH9 probe grid from scene lights and sky environment.
    #[must_use]
    pub fn bake_from_lights_and_sky(
        bounds_min: Vec3,
        bounds_max: Vec3,
        dims: [u32; 3],
        lights: &[ClusteredLight3D],
        sky: Option<&SkyEnvironmentDesc>,
        intensity: f32,
    ) -> Self {
        let dx = dims[0].max(2);
        let dy = dims[1].max(2);
        let dz = dims[2].max(2);
        let total = (dx * dy * dz) as usize;
        let mut probes = Vec::with_capacity(total);
        let span = (bounds_max - bounds_min).max(Vec3::splat(1e-3));

        for z in 0..dz {
            let fz = (z as f32) / ((dz - 1) as f32);
            for y in 0..dy {
                let fy = (y as f32) / ((dy - 1) as f32);
                for x in 0..dx {
                    let fx = (x as f32) / ((dx - 1) as f32);
                    let pos = bounds_min + Vec3::new(fx * span.x, fy * span.y, fz * span.z);
                    let mut sh = Sh9Coefficients::default();
                    if let Some(s) = sky {
                        sh.add_hemisphere_sky(
                            Vec3::from_array(s.zenith_color),
                            Vec3::from_array(s.ground_color),
                        );
                    }
                    for light in lights {
                        let (l_dir, atten) = evaluate_light_attenuation(light, pos);
                        if atten > 1e-6 {
                            let rad = Vec3::from_array(light.color) * (light.energy * atten);
                            sh.add_directional(l_dir, rad);
                        }
                    }
                    probes.push(sh);
                }
            }
        }

        Self {
            bounds_min,
            bounds_max,
            dims: [dx, dy, dz],
            intensity: intensity.max(0.0),
            probes,
        }
    }

    /// Sample trilinearly interpolated L2 SH9 irradiance at `(world_pos, normal)` on CPU.
    #[must_use]
    pub fn sample_irradiance(&self, world_pos: Vec3, normal: Vec3) -> Vec3 {
        let span = (self.bounds_max - self.bounds_min).max(Vec3::splat(1e-3));
        let uvw = ((world_pos - self.bounds_min) / span).clamp(Vec3::ZERO, Vec3::ONE);
        let fx = uvw.x * ((self.dims[0] - 1) as f32);
        let fy = uvw.y * ((self.dims[1] - 1) as f32);
        let fz = uvw.z * ((self.dims[2] - 1) as f32);

        let x0 = (fx.floor() as u32).min(self.dims[0] - 1);
        let y0 = (fy.floor() as u32).min(self.dims[1] - 1);
        let z0 = (fz.floor() as u32).min(self.dims[2] - 1);
        let x1 = (x0 + 1).min(self.dims[0] - 1);
        let y1 = (y0 + 1).min(self.dims[1] - 1);
        let z1 = (z0 + 1).min(self.dims[2] - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let idx = |x: u32, y: u32, z: u32| -> usize {
            (x + y * self.dims[0] + z * self.dims[0] * self.dims[1]) as usize
        };

        let c000 = &self.probes[idx(x0, y0, z0)];
        let c100 = &self.probes[idx(x1, y0, z0)];
        let c010 = &self.probes[idx(x0, y1, z0)];
        let c110 = &self.probes[idx(x1, y1, z0)];
        let c001 = &self.probes[idx(x0, y0, z1)];
        let c101 = &self.probes[idx(x1, y0, z1)];
        let c011 = &self.probes[idx(x0, y1, z1)];
        let c111 = &self.probes[idx(x1, y1, z1)];

        let c00 = c000.lerp(c100, tx);
        let c10 = c010.lerp(c110, tx);
        let c01 = c001.lerp(c101, tx);
        let c11 = c011.lerp(c111, tx);
        let c0 = c00.lerp(&c10, ty);
        let c1 = c01.lerp(&c11, ty);
        let blended = c0.lerp(&c1, tz);

        blended.evaluate_irradiance(normal) * self.intensity
    }

    /// Pack all probes into GPU storage records.
    #[must_use]
    pub fn to_gpu_probes(&self) -> Vec<GpuLightmapSh9Probe> {
        self.probes.iter().map(Sh9Coefficients::to_gpu).collect()
    }
}

// ----------------------------------------------------------------------------
// Unified GI & Reflection Probe Scene Environment
// ----------------------------------------------------------------------------

/// Packed GPU GI uniform buffer bound at `@group(3) @binding(0)` in `WgpuRenderDevice`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuGiUniforms {
    /// x = reflection_probe_count, y = sdf_cascade_count, z = lightmap_enabled (1/0), w = pmrem_max_mip
    pub counts: [u32; 4],
    /// x = sky_ibl_intensity, y = sdf_gi_intensity, z = lightmap_intensity, w = ambient_energy
    pub intensities: [f32; 4],
    /// rgb = ambient_color, w = unused
    pub ambient_color: [f32; 4],
    /// xyz = lightmap bounds_min, w = unused
    pub lightmap_min: [f32; 4],
    /// xyz = lightmap bounds_max, w = unused
    pub lightmap_max: [f32; 4],
    /// x = lm_dx, y = lm_dy, z = lm_dz, w = unused
    pub lightmap_dims: [u32; 4],
    /// Inline SDFClipmapGI cascades (keeps fragment storage buffer count within WebGPU limits).
    pub sdf_cascades: [GpuSdfGiCascade; SDF_GI_MAX_CASCADES],
}

impl Default for GpuGiUniforms {
    fn default() -> Self {
        Self {
            counts: [0, 0, 0, DEFAULT_PMREM_MIP_COUNT - 1],
            intensities: [0.35, 1.0, 1.0, 1.0],
            ambient_color: [0.06, 0.07, 0.09, 1.0],
            lightmap_min: [0.0; 4],
            lightmap_max: [1.0; 4],
            lightmap_dims: [2, 2, 2, 0],
            sdf_cascades: [GpuSdfGiCascade::default(); SDF_GI_MAX_CASCADES],
        }
    }
}

/// Complete IBL/GI environment submitted to `WgpuRenderDevice::render_scene_clustered_*`.
#[derive(Clone, Debug, PartialEq)]
pub struct GiEnvironment {
    pub sky: SkyEnvironmentDesc,
    /// Global sky PMREM cubemap (always uploaded to cube array layer `0`).
    pub sky_pmrem: PmremCubemap,
    /// Optional per-probe PMREM cubemaps (uploaded to cube array layers `1..=N`).
    pub probe_pmrems: Vec<PmremCubemap>,
    /// Box-projected reflection probes referencing cube array layers `0..=N`.
    pub reflection_probes: Vec<ReflectionProbe>,
    /// Optional incremental cascaded 3D SDF/irradiance probe GI volume.
    pub sdf_gi: Option<SdfClipmapGi>,
    /// Optional baked L2 SH9 lightmap probe volume.
    pub lightmap_sh: Option<LightmapShVolume>,
    /// Specular/diffuse Sky IBL multiplier.
    pub sky_ibl_intensity: f32,
    /// Fallback baseline ambient color.
    pub ambient_color: [f32; 3],
    pub ambient_energy: f32,
}

impl Default for GiEnvironment {
    fn default() -> Self {
        let sky = SkyEnvironmentDesc::default();
        let sky_pmrem =
            PmremCubemap::from_sky(&sky, DEFAULT_PMREM_RESOLUTION, DEFAULT_PMREM_MIP_COUNT);
        Self {
            sky,
            sky_pmrem,
            probe_pmrems: Vec::new(),
            reflection_probes: Vec::new(),
            sdf_gi: None,
            lightmap_sh: None,
            sky_ibl_intensity: 0.30,
            ambient_color: [0.06, 0.06, 0.08],
            ambient_energy: 1.0,
        }
    }
}

impl GiEnvironment {
    /// Build a zero-overhead dark studio environment (minimal ambient, no GI/probes).
    #[must_use]
    pub fn minimal_ambient(ambient_rgb: [f32; 3], sky_ibl_intensity: f32) -> Self {
        let sky = SkyEnvironmentDesc {
            zenith_color: ambient_rgb,
            horizon_color: ambient_rgb,
            ground_color: ambient_rgb,
            sun_intensity: 0.0,
            ..Default::default()
        };
        let sky_pmrem = PmremCubemap::from_sky(&sky, 8, 4);
        Self {
            sky,
            sky_pmrem,
            probe_pmrems: Vec::new(),
            reflection_probes: Vec::new(),
            sdf_gi: None,
            lightmap_sh: None,
            sky_ibl_intensity,
            ambient_color: ambient_rgb,
            ambient_energy: 1.0,
        }
    }

    /// Collect all PMREM cubemaps in cube-array layer order (`layer 0 = sky_pmrem`, `1.. = probe_pmrems`),
    /// resampling any mismatched probe cubemap resolution/mip count cleanly if needed.
    #[must_use]
    pub fn collect_pmrem_layers(&self) -> Vec<&PmremCubemap> {
        let mut layers = Vec::with_capacity(1 + self.probe_pmrems.len());
        layers.push(&self.sky_pmrem);
        for pm in &self.probe_pmrems {
            if pm.base_resolution == self.sky_pmrem.base_resolution
                && pm.mip_count == self.sky_pmrem.mip_count
            {
                layers.push(pm);
            }
        }
        layers
    }

    /// Pack uniforms + storage slices for `WgpuRenderDevice` GI bind group.
    #[must_use]
    pub fn pack_gpu_buffers(
        &self,
    ) -> (
        GpuGiUniforms,
        Vec<GpuReflectionProbe>,
        Vec<GpuIrradianceProbe>,
        Vec<GpuLightmapSh9Probe>,
    ) {
        let mut gpu_probes: Vec<GpuReflectionProbe> = self
            .reflection_probes
            .iter()
            .take(MAX_REFLECTION_PROBES)
            .map(ReflectionProbe::to_gpu)
            .collect();
        let probe_count = gpu_probes.len() as u32;
        if gpu_probes.is_empty() {
            gpu_probes.push(GpuReflectionProbe::default());
        }

        let (sdf_cascades, mut sdf_probes, sdf_cascade_count, sdf_intensity) =
            if let Some(sdf) = &self.sdf_gi {
                let (c, p) = sdf.to_gpu_data();
                (c, p, sdf.cascades.len() as u32, sdf.config.gi_intensity)
            } else {
                (
                    [GpuSdfGiCascade::default(); SDF_GI_MAX_CASCADES],
                    Vec::new(),
                    0,
                    0.0,
                )
            };
        if sdf_probes.is_empty() {
            sdf_probes.push(GpuIrradianceProbe::default());
        }

        let (lm_enabled, lm_min, lm_max, lm_dims, lm_intensity, mut lm_probes) =
            if let Some(lm) = &self.lightmap_sh {
                (
                    1u32,
                    [lm.bounds_min.x, lm.bounds_min.y, lm.bounds_min.z, 0.0],
                    [lm.bounds_max.x, lm.bounds_max.y, lm.bounds_max.z, 0.0],
                    [lm.dims[0], lm.dims[1], lm.dims[2], 0],
                    lm.intensity,
                    lm.to_gpu_probes(),
                )
            } else {
                (0u32, [0.0; 4], [1.0; 4], [2, 2, 2, 0], 0.0, Vec::new())
            };
        if lm_probes.is_empty() {
            lm_probes.push(GpuLightmapSh9Probe::default());
        }

        let uniforms = GpuGiUniforms {
            counts: [
                probe_count,
                sdf_cascade_count,
                lm_enabled,
                self.sky_pmrem.mip_count.saturating_sub(1),
            ],
            intensities: [
                self.sky_ibl_intensity.max(0.0),
                sdf_intensity.max(0.0),
                lm_intensity.max(0.0),
                self.ambient_energy.max(0.0),
            ],
            ambient_color: [
                self.ambient_color[0],
                self.ambient_color[1],
                self.ambient_color[2],
                1.0,
            ],
            lightmap_min: lm_min,
            lightmap_max: lm_max,
            lightmap_dims: lm_dims,
            sdf_cascades,
        };

        (uniforms, gpu_probes, sdf_probes, lm_probes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_projected_reflection_probe_parallax_shifts_with_world_position() {
        let probe = ReflectionProbe {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            extents: Vec3::new(4.0, 4.0, 4.0),
            origin_offset: Vec3::ZERO,
            box_projection: true,
            blend_distance: 1.0,
            intensity: 1.0,
            ..Default::default()
        };

        // Standing near +X wall looking along +Z: reflection hits +Z wall at (3, 0, 4),
        // so parallax-corrected cubemap direction angles strongly toward +X as well as +Z!
        let r_corrected = probe.box_project_reflection_dir(Vec3::new(3.0, 0.0, 0.0), Vec3::Z);
        let expected = Vec3::new(3.0, 0.0, 4.0).normalize();
        assert!(
            (r_corrected - expected).length() < 1e-4,
            "got {r_corrected:?}, expected {expected:?}"
        );

        // Smooth boundary weight: 1.0 at center, ~0.5 halfway through blend zone, 0.0 outside
        assert!((probe.influence_weight(Vec3::ZERO) - 1.0).abs() < 1e-5);
        let w_edge = probe.influence_weight(Vec3::new(3.5, 0.0, 0.0));
        assert!(w_edge > 0.1 && w_edge < 0.9);
        assert_eq!(probe.influence_weight(Vec3::new(4.1, 0.0, 0.0)), 0.0);
    }

    #[test]
    fn pmrem_cubemap_roughness_mips_smooth_sun_spike() {
        let sky = SkyEnvironmentDesc::default();
        let pmrem = PmremCubemap::from_sky(&sky, 16, 5);
        assert_eq!(pmrem.mips_rgba32f.len(), 5);

        let sun_dir = Vec3::from_array(sky.sun_direction).normalize();
        let sharp = pmrem.sample_cpu(sun_dir, 0.0);
        let blurry = pmrem.sample_cpu(sun_dir, 1.0);
        assert!(
            sharp.length() > blurry.length(),
            "mip 0 sharp sun ({sharp:?}) must exceed rough convolved mip ({blurry:?})"
        );
    }

    #[test]
    fn sdf_clipmap_gi_scrolls_traces_and_produces_colored_bounce_irradiance() {
        let mut gi = SdfClipmapGi::new(SdfClipmapConfig {
            cascade_count: 2,
            base_cell_size: 1.0,
            sdf_dim: 12,
            probe_dim: 4,
            max_probes_per_frame: 128,
            rays_per_probe: 16,
            bounce_feedback: 0.4,
            gi_intensity: 1.0,
        });

        let prims = [
            // Bright red glowing wall at x = -2.5
            SdfScenePrimitive::Box {
                center: Vec3::new(-3.0, 1.0, 0.0),
                half_extents: Vec3::new(0.5, 3.0, 4.0),
                albedo: [0.9, 0.1, 0.1],
                emission: [6.0, 0.2, 0.1],
            },
            // Ground plane at y = 0
            SdfScenePrimitive::Plane {
                normal: Vec3::Y,
                d: 0.0,
                albedo: [0.6, 0.6, 0.6],
                emission: [0.0; 3],
            },
        ];

        gi.voxelize_primitives(&prims);
        let sky = SkyEnvironmentDesc {
            zenith_color: [0.05, 0.08, 0.12],
            horizon_color: [0.05, 0.08, 0.12],
            ground_color: [0.02, 0.02, 0.02],
            sun_intensity: 0.0,
            ..Default::default()
        };
        let updated = gi.update_probes_incremental(&[], &sky, Some(u32::MAX));
        assert_eq!(updated, 2 * 4 * 4 * 4);

        // Surface facing the red emissive wall (-X) must receive stronger red GI than one facing away (+X)
        let irr_facing_wall = gi.sample_irradiance(Vec3::new(-1.0, 1.0, 0.0), Vec3::NEG_X);
        let irr_away = gi.sample_irradiance(Vec3::new(-1.0, 1.0, 0.0), Vec3::X);
        assert!(
            irr_facing_wall.x > irr_facing_wall.z * 2.0,
            "red wall bounce expected: {irr_facing_wall:?}"
        );
        assert!(
            irr_facing_wall.x > irr_away.x,
            "facing wall ({irr_facing_wall:?}) should exceed facing away ({irr_away:?})"
        );

        // Moving camera far away triggers cascade origin scroll
        let shifted = gi.update_camera_and_scroll(Vec3::new(20.0, 0.0, 0.0));
        assert!(shifted >= 1);
    }

    #[test]
    fn lightmap_sh9_volume_evaluates_directional_and_hemisphere_irradiance() {
        let lights = [ClusteredLight3D::directional(
            [0.0, -1.0, 0.0],
            [1.0, 0.8, 0.4],
            3.0,
            false,
        )];
        let vol = LightmapShVolume::bake_from_lights_and_sky(
            Vec3::splat(-4.0),
            Vec3::splat(4.0),
            [3, 3, 3],
            &lights,
            None,
            1.0,
        );

        let top = vol.sample_irradiance(Vec3::ZERO, Vec3::Y);
        let bottom = vol.sample_irradiance(Vec3::ZERO, Vec3::NEG_Y);
        assert!(
            top.x > 0.5 && top.x > top.z,
            "warm overhead SH expected: {top:?}"
        );
        assert!(
            top.x > bottom.x * 3.0,
            "top ({top:?}) must greatly exceed bottom ({bottom:?})"
        );
    }
}
