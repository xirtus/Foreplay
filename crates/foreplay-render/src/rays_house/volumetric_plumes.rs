// SPDX-License-Identifier: MPL-2.0
//! Post-G-Buffer Depth-Aware Volumetric Plume Compositor
//! (`foreplay-render::rays_house::volumetric_plumes`, `MPL-2.0`, zero `unsafe`, `wgpu 30`).
//!
//! Replaces opaque alpha-billboard quads (which turn into solid squares inside deferred G-buffers)
//! with a single compute pass (`WGSL_VOLUMETRIC_PLUME_COMPOSITE`) that analytically ray-marches
//! compact `64 B` [`VolumetricPlume64`] ellipsoids in-place over `rh_trace_hdr` using
//! `rh_trace_surf` depth for soft shoreline/rock feathering:
//! - `PLUME_KIND_WATERFALL_MIST` (`0`): 3D animated fBM mist + Henyey–Greenstein Mie sun scatter.
//! - `PLUME_KIND_RAINBOW_MIST` (`1`): Mist + physical spectral rainbow dispersion arc.
//! - `PLUME_KIND_CAMPFIRE_FLAME` (`2`): Buoyant tapering teardrop curl-noise blackbody flames.

#![forbid(unsafe_code)]

use std::mem::size_of;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};

use crate::gpu_scratch::{ComputeBinding, GpuBufferPool, create_compute_bgl};
use crate::rays_house::backend::compute_image_dispatch_dims;

/// Plume kind constants stored in [`VolumetricPlume64::scale_kind`]`[3]`.
pub const PLUME_KIND_WATERFALL_MIST: f32 = 0.0;
pub const PLUME_KIND_RAINBOW_MIST: f32 = 1.0;
pub const PLUME_KIND_CAMPFIRE_FLAME: f32 = 2.0;

/// Maximum number of active volumetric plumes composited per frame (`64 × 64 B = 4 KiB`).
pub const MAX_VOLUMETRIC_PLUMES: usize = 64;

/// Compact `64 B` GPU-aligned volumetric plume descriptor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct VolumetricPlume64 {
    /// `xyz` = world center (meters), `w` = base ellipsoid radius (meters).
    pub center_radius: [f32; 4],
    /// `xyz` = anisotropic ellipsoid scale `(sx, sy, sz)`, `w` = kind (`0=mist, 1=rainbow, 2=flame`).
    pub scale_kind: [f32; 4],
    /// `rgb` = linear HDR scatter/emission tint, `w` = optical density / intensity.
    pub color_density: [f32; 4],
    /// `xyz` = advection velocity `(vx, vy, vz)` (m/s), `w` = deterministic phase seed.
    pub vel_seed: [f32; 4],
}

const _: () = assert!(size_of::<VolumetricPlume64>() == 64);

impl VolumetricPlume64 {
    /// Billowing waterfall mist cloud with Mie sun scattering & soft depth feathering.
    #[must_use]
    pub fn waterfall_mist(
        center: Vec3,
        radius: f32,
        scale: Vec3,
        density: f32,
        velocity: Vec3,
        seed: f32,
    ) -> Self {
        Self {
            center_radius: [center.x, center.y, center.z, radius.max(0.1)],
            scale_kind: [
                scale.x.max(0.1),
                scale.y.max(0.1),
                scale.z.max(0.1),
                PLUME_KIND_WATERFALL_MIST,
            ],
            color_density: [0.84, 0.90, 0.96, density.clamp(0.0, 4.0)],
            vel_seed: [velocity.x, velocity.y, velocity.z, seed],
        }
    }

    /// Sunlit waterfall spray plume with prismatic spectral rainbow dispersion.
    #[must_use]
    pub fn rainbow_mist(
        center: Vec3,
        radius: f32,
        scale: Vec3,
        density: f32,
        velocity: Vec3,
        seed: f32,
    ) -> Self {
        Self {
            center_radius: [center.x, center.y, center.z, radius.max(0.1)],
            scale_kind: [
                scale.x.max(0.1),
                scale.y.max(0.1),
                scale.z.max(0.1),
                PLUME_KIND_RAINBOW_MIST,
            ],
            color_density: [0.92, 0.95, 0.98, density.clamp(0.0, 4.0)],
            vel_seed: [velocity.x, velocity.y, velocity.z, seed],
        }
    }

    /// Rising turbulent 3D campfire flame + glowing smoke tip.
    #[must_use]
    pub fn campfire_flame(center: Vec3, radius: f32, height_scale: f32, intensity: f32, seed: f32) -> Self {
        Self {
            center_radius: [center.x, center.y, center.z, radius.max(0.08)],
            scale_kind: [1.0, height_scale.max(0.4), 1.0, PLUME_KIND_CAMPFIRE_FLAME],
            color_density: [1.0, 0.56, 0.18, intensity.clamp(0.0, 12.0)],
            vel_seed: [0.08, 2.4, -0.05, seed],
        }
    }
}

/// GPU uniform block (`96 B`) for [`WGSL_VOLUMETRIC_PLUME_COMPOSITE`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct VolumetricPlumeUniforms {
    pub cam_origin_time: [f32; 4],
    pub cam_forward_tan_half: [f32; 4],
    pub cam_right_aspect: [f32; 4],
    pub cam_up_pad: [f32; 4],
    pub sun_dir_g: [f32; 4],
    pub dims_count: [u32; 4],
}

const _: () = assert!(size_of::<VolumetricPlumeUniforms>() == 96);

/// Live `wgpu 30` WGSL compute shader compositing [`VolumetricPlume64`] ellipsoids in-place over
/// `rh_trace_hdr` with soft depth feathering against `rh_trace_surf`.
pub const WGSL_VOLUMETRIC_PLUME_COMPOSITE: &str = r#"
struct PlumeUniforms {
    cam_origin_time: vec4<f32>,
    cam_forward_tan_half: vec4<f32>,
    cam_right_aspect: vec4<f32>,
    cam_up_pad: vec4<f32>,
    sun_dir_g: vec4<f32>,
    dims_count: vec4<u32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

struct VolumetricPlume {
    center_radius: vec4<f32>,
    scale_kind: vec4<f32>,
    color_density: vec4<f32>,
    vel_seed: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: PlumeUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> plumes: array<VolumetricPlume>;
@group(0) @binding(3) var<storage, read_write> trace_hdr: array<vec4<f32>>;

fn hash31(p_in: vec3<f32>) -> f32 {
    var p = fract(p_in * 0.1031);
    p = p + dot(p, p.yzx + vec3<f32>(33.33));
    return fract((p.x + p.y) * p.z);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, s.x);
    let nx10 = mix(n010, n110, s.x);
    let nx01 = mix(n001, n101, s.x);
    let nx11 = mix(n011, n111, s.x);
    let nxy0 = mix(nx00, nx10, s.y);
    let nxy1 = mix(nx01, nx11, s.y);
    return mix(nxy0, nxy1, s.z);
}

fn fbm3(p: vec3<f32>) -> f32 {
    var v = 0.0;
    var a = 0.55;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        v = v + a * noise3(q);
        q = q * 2.07 + vec3<f32>(11.3, 7.1, 5.7);
        a = a * 0.48;
    }
    return v;
}

fn spectral_rainbow(u_t: f32) -> vec3<f32> {
    // Smooth natural 6-band spectral arc (violet=0 -> blue -> cyan -> green -> yellow -> red=1)
    let r = smoothstep(0.45, 0.82, u_t) + 0.35 * (1.0 - smoothstep(0.0, 0.22, u_t));
    let g = smoothstep(0.18, 0.48, u_t) * (1.0 - smoothstep(0.72, 0.98, u_t));
    let b = (1.0 - smoothstep(0.32, 0.62, u_t));
    return clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.05);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_count.x;
    let h = u.dims_count.y;
    let count = u.dims_count.z;
    if (gid.x >= w || gid.y >= h || count == 0u) {
        return;
    }
    let idx = gid.y * w + gid.x;

    let u_ndc = ((f32(gid.x) + 0.5) / f32(w)) * 2.0 - 1.0;
    let v_ndc = 1.0 - ((f32(gid.y) + 0.5) / f32(h)) * 2.0;
    let ro = u.cam_origin_time.xyz;
    let time_s = u.cam_origin_time.w;
    let rd = normalize(
        u.cam_forward_tan_half.xyz
        + u.cam_right_aspect.xyz * (u_ndc * u.cam_right_aspect.w * u.cam_forward_tan_half.w)
        + u.cam_up_pad.xyz * (v_ndc * u.cam_forward_tan_half.w)
    );

    let surf = trace_surf[idx];
    let scene_t = select(400.0, length(surf.pos_depth.xyz - ro), surf.pos_depth.w >= 0.0);
    let sun_dir = normalize(u.sun_dir_g.xyz);
    let phase_mie = clamp(hg_phase(dot(rd, sun_dir), u.sun_dir_g.w) * 3.2, 0.25, 2.4);

    // Per-pixel stratified jitter for smooth 6-step ray march (zero banding).
    let jitter = hash31(vec3<f32>(f32(gid.x), f32(gid.y), f32(u.dims_count.w & 63u)));

    var scatter_acc = vec3<f32>(0.0);
    var trans_acc = 1.0;

    for (var pi: u32 = 0u; pi < count; pi = pi + 1u) {
        let pl = plumes[pi];
        let rad = max(pl.center_radius.w, 0.05);
        let inv_scale = vec3<f32>(1.0) / max(pl.scale_kind.xyz * rad, vec3<f32>(0.05));
        let oc = (ro - pl.center_radius.xyz) * inv_scale;
        let rd_l = rd * inv_scale;
        let a = dot(rd_l, rd_l);
        let b = dot(oc, rd_l);
        let c = dot(oc, oc) - 1.0;
        let disc = b * b - a * c;
        if (disc <= 0.0) {
            continue;
        }
        let sq = sqrt(disc);
        let t0 = max((-b - sq) / a, 0.05);
        let t1 = min((-b + sq) / a, scene_t);
        if (t1 <= t0 + 1e-3) {
            continue;
        }

        let kind = u32(round(pl.scale_kind.w));
        let steps = 6u;
        let dt = (t1 - t0) / f32(steps);
        let seed_off = vec3<f32>(pl.vel_seed.w * 3.17, pl.vel_seed.w * 1.91, pl.vel_seed.w * 2.53);

        for (var s: u32 = 0u; s < steps; s = s + 1u) {
            let t = t0 + (f32(s) + jitter) * dt;
            let p_world = ro + rd * t;
            let p_local = (p_world - pl.center_radius.xyz) * inv_scale;
            let r2 = dot(p_local, p_local);
            if (r2 >= 1.0) {
                continue;
            }
            // Soft depth feather against water / rock geometry (zero hard edges).
            let depth_fade = smoothstep(0.0, 0.95, scene_t - t);

            if (kind == 2u) {
                // Campfire flame: upward-tapering teardrop + buoyant curl noise + blackbody ramp.
                let y_norm = clamp(p_local.y * 0.5 + 0.5, 0.0, 1.0);
                let taper = mix(1.0, 0.18, y_norm);
                let radial_xz = length(p_local.xz) / max(taper, 0.08);
                let n = fbm3(p_local * 2.6 - pl.vel_seed.xyz * time_s + seed_off);
                let shape = clamp(1.0 - radial_xz + (n - 0.45) * 0.72, 0.0, 1.0)
                    * smoothstep(0.0, 0.16, y_norm)
                    * (1.0 - smoothstep(0.72, 1.0, y_norm));
                let dens = shape * shape * pl.color_density.w * depth_fade;
                if (dens > 1e-4) {
                    let core = vec3<f32>(3.8, 2.6, 1.35);
                    let mid = vec3<f32>(2.5, 0.78, 0.14);
                    let tip = vec3<f32>(1.15, 0.20, 0.04);
                    let col = select(
                        mix(mid, tip, clamp((y_norm - 0.45) / 0.55, 0.0, 1.0)),
                        mix(core, mid, clamp(y_norm / 0.45, 0.0, 1.0)),
                        y_norm < 0.45
                    );
                    let step_a = 1.0 - exp(-dens * dt * 2.8);
                    scatter_acc = scatter_acc + trans_acc * col * step_a;
                    trans_acc = trans_acc * (1.0 - step_a * 0.65);
                }
            } else {
                // Waterfall mist (0) or sunlit prismatic rainbow spray (1).
                let radial = 1.0 - r2;
                let n = fbm3(p_local * 2.1 - pl.vel_seed.xyz * time_s + seed_off);
                let billow = smoothstep(0.18, 0.80, n) * radial * radial;
                let dens = billow * pl.color_density.w * depth_fade;
                if (dens > 1e-4) {
                    // Self-shadowing top-lit mist gradient + Mie sun scatter.
                    let top_lit = clamp(0.58 + 0.42 * p_local.y, 0.28, 1.0);
                    var col = pl.color_density.rgb * (0.42 + 0.54 * phase_mie * top_lit);
                    if (kind == 1u) {
                        // Subtle arched prismatic rainbow band across sunlit mist droplets.
                        let arc_r = length(vec2<f32>(p_local.x * 0.92, (p_local.y + 0.32) * 1.12));
                        let band = 1.0 - smoothstep(0.0, 0.24, abs(arc_r - 0.60));
                        let spec_u = clamp((arc_r - 0.38) / 0.44, 0.0, 1.0);
                        let rb = spectral_rainbow(spec_u);
                        col = col + rb * (1.45 * band * top_lit);
                    }
                    let step_a = 1.0 - exp(-dens * dt * 0.95);
                    scatter_acc = scatter_acc + trans_acc * col * step_a;
                    trans_acc = trans_acc * (1.0 - step_a);
                }
            }
            if (trans_acc < 0.04) {
                break;
            }
        }
    }

    if (trans_acc < 0.9999 || dot(scatter_acc, scatter_acc) > 1e-8) {
        let base_hdr = trace_hdr[idx];
        trace_hdr[idx] = vec4<f32>(base_hdr.xyz * trans_acc + scatter_acc, base_hdr.w);
    }
}
"#;

/// Lazy-compiled GPU runner for [`WGSL_VOLUMETRIC_PLUME_COMPOSITE`] attached to [`super::pipeline::RayPipeline`].
#[derive(Debug, Default)]
pub struct VolumetricPlumeCompositor {
    pipeline: Option<wgpu::ComputePipeline>,
    bgl: Option<wgpu::BindGroupLayout>,
}

impl VolumetricPlumeCompositor {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Ensure compute pipeline is compiled once, upload plumes, and encode the composite pass.
    pub fn encode_composite(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut GpuBufferPool,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &VolumetricPlumeUniforms,
        plumes: &[VolumetricPlume64],
    ) {
        if plumes.is_empty() {
            return;
        }
        if self.pipeline.is_none() {
            let bgl = create_compute_bgl(
                device,
                "rh_vol_plume_bgl",
                &[
                    ComputeBinding::Uniform,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRw,
                ],
            );
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rh_vol_plume_sm"),
                source: wgpu::ShaderSource::Wgsl(WGSL_VOLUMETRIC_PLUME_COMPOSITE.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rh_vol_plume_pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            self.pipeline = Some(device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("rh_vol_plume_pipe"),
                    layout: Some(&pl),
                    module: &sm,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                },
            ));
            self.bgl = Some(bgl);
        }

        let capped = &plumes[..plumes.len().min(MAX_VOLUMETRIC_PLUMES)];
        let mut u = *uniforms;
        u.dims_count[2] = capped.len() as u32;
        pool.write_pod(
            device,
            queue,
            "rh_vol_plume_u",
            &u,
            wgpu::BufferUsages::UNIFORM,
        );
        pool.write_slice(
            device,
            queue,
            "rh_vol_plumes",
            capped,
            wgpu::BufferUsages::STORAGE,
        );
        let bg = pool.ensure_buffer_bind_group(
            device,
            "bg_rh_vol_plumes",
            self.bgl.as_ref().expect("vol_plume_bgl"),
            &[
                "rh_vol_plume_u",
                "rh_trace_surf",
                "rh_vol_plumes",
                "rh_trace_hdr",
            ],
        );

        let (wg_x, wg_y) = compute_image_dispatch_dims(u.dims_count[0], u.dims_count[1]);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rh_vol_plume_composite_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(self.pipeline.as_ref().expect("vol_plume_pipe"));
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_volumetric_plume_composite_validates_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = wgpu::naga::front::wgsl::parse_str(WGSL_VOLUMETRIC_PLUME_COMPOSITE)
            .expect("WGSL_VOLUMETRIC_PLUME_COMPOSITE must parse");
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .expect("WGSL_VOLUMETRIC_PLUME_COMPOSITE must validate cleanly");
        assert_eq!(size_of::<VolumetricPlume64>(), 64);
        assert_eq!(size_of::<VolumetricPlumeUniforms>(), 96);
    }
}
