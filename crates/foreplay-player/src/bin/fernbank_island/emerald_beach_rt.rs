// SPDX-License-Identifier: MPL-2.0
//! **Emerald Beach (`neptune::shorebreak` v0.4.1) — RaysHouse Realistic Hardware RT Showcase.**
//!
//! Feeds the curved emerald cove beach terrain, leaning 144-palm coconut grove, 136 coastal
//! sea-grape shrubs, and 6-line 3D overhanging curling emerald-jade barrels directly into
//! `foreplay-render::rays_house::RayPipeline` (`wgpu_ray_query` HW ray tracing on Apple M5 Metal).
//!
//! Mirrors the procedural cove, bathymetry, coastal prop scatter, and shoaling wave-line math of
//! `neptune::shorebreak` (`v0.4.1`, `MPL-2.0`) — zero third-party assets, zero primitive boxes.
//!
//! Unlike the older Wave 4–9 proving ground (`light_count = 1`, primitive waterfall), this scene
//! explicitly exercises **multi-light (`light_count = 2`)** golden-hour sun + beach lantern point
//! light with intricate ray-traced palm frond shadows sweeping across curved sand and dielectric
//! curling barrels (`ior = 1.333`).

use std::f32::consts::PI;
use std::path::Path;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_render::occlusion_cull::{BoxOccluder3D, Occluder3D, OccluderInstance3D};
use foreplay_render::rays_house::pipeline::RayPipeline;
use foreplay_render::rays_house::{
    INSTANCE_FLAG_GLASS_OR_WATER, INSTANCE_FLAG_LEANS, RayBackendKind,
};
use foreplay_render::unified_pipeline::{
    UnifiedDrawExtras, UnifiedReadbackMode, UnifiedRenderFrameInput,
};
use foreplay_render::wgpu_backend::{
    HardwareDrawItem3D, HardwareLightType, HardwareVertex3D, WgpuRenderDevice,
};
use foreplay_render::{ClusteredLight3D, PerspectiveCamera3D};
use super::types::WeatherPreset;
use serde::Serialize;

use super::rt_proving_ground::{
    compute_hdr_diff_stats, percentile_ms, rasterize_ab_gbuffer_gpu, readback_ab_hdr,
    route_ray_pipeline_config, save_agx_png, save_diff_x8_png, summarize_hdr,
    trained_fprd_preset, MoonshotAbFlags,
};

const SHOREBREAK_GRAVITY: f32 = 9.81;
const ACTIVE_WAVE_LINES: usize = 6;
const WAVE_LINE_PERIOD_S: f32 = 4.6;
const TAU_PHASE_BASE_S: f32 = 2.4;
const SEA_LEVEL_Y: f32 = 0.0;

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    let t = if denom.abs() < 1e-6 {
        0.0
    } else {
        ((x - edge0) / denom).clamp(0.0, 1.0)
    };
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Mirrors `cove_shore_x_cpu` (`neptune/src/shorebreak.rs`).
#[inline]
fn cove_shore_x(z: f32) -> f32 {
    let zn = (z / 80.0).clamp(-1.6, 1.6);
    18.0 + 13.0 * zn.sin() - 28.0 * smoothstep(-20.0, -115.0, z)
}

#[inline]
fn cove_shore_dx_dz(z: f32) -> f32 {
    let e = 0.25;
    (cove_shore_x(z + e) - cove_shore_x(z - e)) / (2.0 * e)
}

#[inline]
fn cove_bar_shift(z: f32) -> f32 {
    3.8 * (z * 0.042 + 0.55).sin() + 1.9 * (z * 0.075 - 0.3).cos()
}

/// Mirrors `cove_bed_height_cpu` (`neptune/src/shorebreak.rs`).
fn cove_bed_height(x: f32, z: f32) -> f32 {
    let x_sh = cove_shore_x(z);
    let u = x_sh - x; // > 0 seaward, < 0 dry beach
    let cusp = 0.75 * (z * 0.145 + 0.4).sin() * (-u * u * 0.015).exp();
    let u_eff = u + cusp;

    if u_eff <= 0.0 {
        let inland = -u_eff;
        let beach = (inland * 0.068).min(1.65)
            + 0.02 * (inland * 0.19).sin() * smoothstep(3.0, 14.0, inland);
        let dunes = 0.55
            * smoothstep(14.0, 36.0, inland)
            * (0.65 + 0.35 * (z * 0.09).sin())
            * smoothstep(18.0, -55.0, z);
        let headland_mask = smoothstep(-58.0, -108.0, z) * smoothstep(1.0, 20.0, inland);
        let crag = 0.22 * (x * 0.21 - z * 0.17).sin() * (z * 0.27 + x * 0.14).cos()
            + 0.11 * (x * 0.43 + z * 0.37).sin();
        let ridge = 8.4
            * headland_mask
            * (0.64 + 0.30 * (x * 0.07 + z * 0.055).sin() * (z * 0.08 - x * 0.05).cos() + crag);
        let footprint_dimple = if (-26.0..38.0).contains(&z) && (3.2..16.0).contains(&inland) {
            let p = (z * 0.9 + (inland * 0.65).sin()).sin() * (inland * 1.4).cos();
            -0.018 * smoothstep(0.75, 0.98, p)
        } else {
            0.0
        };
        return (beach + dunes + ridge + footprint_dimple).min(13.5);
    }

    let bar_s = cove_bar_shift(z);
    let base_slope = -0.072 * u_eff - 0.00058 * u_eff * u_eff;
    let inner_bar = 0.48 * (-((u_eff - (14.8 + bar_s * 0.45)) / 4.8).powi(2)).exp();
    let inner_trough = -0.34 * (-((u_eff - (22.5 + bar_s * 0.45)) / 4.6).powi(2)).exp();
    let mid_bar = 0.88 * (-((u_eff - (32.5 + bar_s * 0.72)) / 6.8).powi(2)).exp();
    let outer_reef = 1.15 * (-((u_eff - (54.5 + bar_s * 0.95)) / 9.2).powi(2)).exp();
    let micro_ripple = 0.025 * (u_eff * 2.1 + z * 0.45).sin() * smoothstep(28.0, 4.0, u_eff);
    let bed = base_slope + inner_bar + inner_trough + mid_bar + outer_reef + micro_ripple;
    let toe = 1.9 * smoothstep(-82.0, -116.0, z) * smoothstep(26.0, 2.0, u_eff);
    (bed + toe).min(-0.02)
}

#[inline]
fn shoal_u_of_tau(tau_s: f32) -> f32 {
    let t = tau_s.max(0.0);
    0.118 * t * t + 1.77 * t
}

#[inline]
fn iribarren_number(slope_tan: f32, height_m: f32, period_s: f32) -> f32 {
    let l0 = SHOREBREAK_GRAVITY * period_s * period_s / (2.0 * PI);
    let steepness = (height_m.max(0.05) / l0.max(1.0)).sqrt();
    (slope_tan.max(0.015) / steepness.max(0.02)).clamp(0.15, 3.5)
}

struct CoastalProp {
    base: Vec3,
    height: f32,
    lean_x: f32,
    lean_z: f32,
    seed: f32,
    is_shrub: bool,
}

/// Mirrors `build_coastal_props` (`neptune/src/shorebreak.rs`).
fn build_coastal_props() -> Vec<CoastalProp> {
    let mut seed_state = 0xC0A5_7A1F_0123_4567_u64;
    let mut rand01 = || -> f32 {
        seed_state = seed_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed_state >> 40) as u32 as f32) / 16_777_216.0_f32
    };
    let mut out = Vec::with_capacity(280);
    // 1) Dune-line leaning coconut palm grove framing the right edge of the crescent bay.
    for i in 0..88 {
        let t = (i as f32) / 87.0;
        let z = 38.0 - t * 148.0 + (rand01() - 0.5) * 3.6;
        let x_sh = cove_shore_x(z);
        let inland = if z > -55.0 {
            10.2 + rand01() * 17.5
        } else {
            3.5 + rand01() * 26.0
        };
        let x = x_sh + inland;
        let y = cove_bed_height(x, z);
        if y < SEA_LEVEL_Y + 0.45 {
            continue;
        }
        let h = if z > -55.0 {
            6.5 + rand01() * 5.2
        } else {
            5.4 + rand01() * 5.6
        };
        out.push(CoastalProp {
            base: Vec3::new(x, y - 0.18, z),
            height: h,
            lean_x: -0.22 - rand01() * 0.42,
            lean_z: (rand01() - 0.5) * 0.36,
            seed: rand01() * 100.0,
            is_shrub: false,
        });
    }
    // 2) Headland crown palms silhouetted against the golden horizon.
    for _ in 0..56 {
        let z = -60.0 - rand01() * 54.0;
        let x_sh = cove_shore_x(z);
        let inland = 4.2 + rand01() * 34.0;
        let x = x_sh + inland;
        let y = cove_bed_height(x, z);
        if y < SEA_LEVEL_Y + 1.1 {
            continue;
        }
        out.push(CoastalProp {
            base: Vec3::new(x, y - 0.18, z),
            height: 4.8 + rand01() * 5.8,
            lean_x: -0.26 + (rand01() - 0.5) * 0.45,
            lean_z: (rand01() - 0.5) * 0.45,
            seed: rand01() * 100.0,
            is_shrub: false,
        });
    }
    // 3) Grounding tropical sea-grape / fern clusters along dune toe and headland.
    for i in 0..136 {
        let t = (i as f32) / 135.0;
        let z = 38.0 - t * 150.0 + (rand01() - 0.5) * 3.0;
        let x_sh = cove_shore_x(z);
        let inland = if z > -55.0 {
            9.6 + rand01() * 14.0
        } else {
            2.2 + rand01() * 28.0
        };
        let x = x_sh + inland;
        let y = cove_bed_height(x, z);
        if y < SEA_LEVEL_Y + 0.40 {
            continue;
        }
        out.push(CoastalProp {
            base: Vec3::new(x, y - 0.14, z),
            height: 1.25 + rand01() * 1.65,
            lean_x: (rand01() - 0.5) * 0.15,
            lean_z: (rand01() - 0.5) * 0.15,
            seed: rand01() * 100.0,
            is_shrub: true,
        });
    }
    out
}

fn push_vert(
    verts: &mut Vec<HardwareVertex3D>,
    pos: Vec3,
    nrm: Vec3,
    uv: [f32; 2],
    color: [f32; 4],
) {
    verts.push(HardwareVertex3D {
        position: pos.to_array(),
        normal: nrm.normalize_or(Vec3::Y).to_array(),
        uv,
        color,
        joints: [0; 4],
        weights: [0.0; 4],
    });
}

fn build_beach_and_headland_mesh() -> (HardwareDrawItem3D, UnifiedDrawExtras) {
    // Dry beach, wet swash apron, dune line, distant misty headland crags.
    // Separate smooth sand (matte) from wet swash zone (glossy sheen) by splitting into two meshes!
    let nx = 156usize;
    let nz = 156usize;
    let x_min = -105.0_f32;
    let x_max = 78.0_f32;
    let z_min = -120.0_f32;
    let z_max = 72.0_f32;

    let mut verts = Vec::with_capacity((nx + 1) * (nz + 1));
    let mut indices = Vec::with_capacity(nx * nz * 6);

    for j in 0..=nz {
        let tz = j as f32 / nz as f32;
        let z = lerp(z_min, z_max, tz);
        let x_sh = cove_shore_x(z);
        for i in 0..=nx {
            let tx = i as f32 / nx as f32;
            let x = lerp(x_min, x_max, tx);
            let y = cove_bed_height(x, z);
            let ex = 0.45;
            let dx = (cove_bed_height(x + ex, z) - cove_bed_height(x - ex, z)) / (2.0 * ex);
            let dz = (cove_bed_height(x, z + ex) - cove_bed_height(x, z - ex)) / (2.0 * ex);
            let nrm = Vec3::new(-dx, 1.0, -dz).normalize_or(Vec3::Y);

            let u = x_sh - x; // >0 seaward, <0 beach
            let inland = -u;
            let sand_grain = 0.045 * ((x * 1.7 + z * 2.3).sin() * (x * 3.1 - z * 1.9).cos());
            let ripple = 0.03 * (u * 2.4 + z * 0.55).sin();

    // Subtle wet sheen & scalloped shoreline lace right in the beach mesh (no flat gray ribbon!)
    let mut r = 0.80 + sand_grain;
            let mut g = 0.68 + sand_grain * 0.85;
            let mut b = 0.49 + sand_grain * 0.65;

            // Darkened wet swash sand band near shoreline (-4.2..+2.0)
            let wet = smoothstep(-5.8, -0.6, u) * smoothstep(2.5, -0.2, u);
            r = lerp(r, 0.34, wet * 0.72);
            g = lerp(g, 0.30, wet * 0.72);
            b = lerp(b, 0.24, wet * 0.68);

            // Subtle sunlit seafloor sandy ripple tint below sea level
            if y < 0.0 {
                let depth_t = smoothstep(0.0, -5.0, y);
                r = lerp(r, 0.22 + ripple, depth_t * 0.75);
                g = lerp(g, 0.42 + ripple * 0.8, depth_t * 0.65);
                b = lerp(b, 0.40 + ripple * 0.6, depth_t * 0.55);
            }

            // Lush grassy coastal dune crown and mossy headland cliffs
            let dune_grass = smoothstep(10.5, 22.0, inland) * smoothstep(0.55, 1.35, y);
            let headland_moss = smoothstep(-52.0, -96.0, z) * smoothstep(1.2, 4.5, y);
            let rock_slope = smoothstep(0.88, 0.66, nrm.y) * smoothstep(1.2, 3.0, y);
            let veg = (dune_grass * 0.65 + headland_moss * 0.90).clamp(0.0, 1.0);
            r = lerp(r, 0.22, veg);
            g = lerp(g, 0.33, veg);
            b = lerp(b, 0.14, veg);
            r = lerp(r, 0.24, rock_slope);
            g = lerp(g, 0.23, rock_slope);
            b = lerp(b, 0.20, rock_slope);

            // Subtle scalloped swash foam rim right at u in [-1.5, 0.35]
            let foam_edge = (0.5 + 0.5 * (z * 0.42 + (z * 0.13).sin() * 2.4).sin()).powi(2);
            let foam_band = smoothstep(-2.4, -0.4, u) * smoothstep(1.1, -0.1, u) * foam_edge;
            r = lerp(r, 0.88, foam_band * 0.55);
            g = lerp(g, 0.91, foam_band * 0.55);
            b = lerp(b, 0.92, foam_band * 0.55);

            push_vert(
                &mut verts,
                Vec3::new(x, y, z),
                nrm,
                [tx, tz],
                [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0],
            );
        }
    }

    let stride = (nx + 1) as u32;
    for j in 0..nz as u32 {
        for i in 0..nx as u32 {
            let a = j * stride + i;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    (
        HardwareDrawItem3D {
            vertices: verts,
            indices,
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.72,
            metallic: 0.0,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: true,
        },
        UnifiedDrawExtras {
            instance_flags: 0,
            stable_instance_id: Some(0xEB00_0001),
            ..Default::default()
        },
    )
}

/// Separate thin mirror-wet swash sheen ribbon hugging the waterline curve (`u in [-4.5, 0.6]`)
/// so the wet beach catches golden-hour sun reflections and palm silhouettes.
fn build_swash_mirror_mesh() -> (HardwareDrawItem3D, UnifiedDrawExtras) {
    let nu = 16usize;
    let nz = 128usize;
    let z_min = -95.0_f32;
    let z_max = 65.0_f32;
    let mut verts = Vec::with_capacity((nu + 1) * (nz + 1));
    let mut indices = Vec::with_capacity(nu * nz * 6);

    for j in 0..=nz {
        let tz = j as f32 / nz as f32;
        let z = lerp(z_min, z_max, tz);
        let x_sh = cove_shore_x(z);
        let lace = 0.75 * (z * 0.24).sin() + 0.35 * (z * 0.63 + 1.1).cos();
        for i in 0..=nu {
            let tu = i as f32 / nu as f32;
            let u = lerp(-3.6 + lace * 0.7, 0.9, tu);
            let x = x_sh - u;
            let y = cove_bed_height(x, z).max(SEA_LEVEL_Y + 0.012) + 0.015;
            let lip_foam = smoothstep(0.28, 0.0, tu) * (0.55 + 0.45 * (z * 1.1).sin().abs());
            let r = lerp(0.30, 0.90, lip_foam * 0.75);
            let g = lerp(0.38, 0.92, lip_foam * 0.75);
            let b = lerp(0.40, 0.93, lip_foam * 0.75);
            push_vert(
                &mut verts,
                Vec3::new(x, y, z),
                Vec3::new(0.06, 1.0, 0.0),
                [tu, tz],
                [r, g, b, 1.0],
            );
        }
    }
    let stride = (nu + 1) as u32;
    for j in 0..nz as u32 {
        for i in 0..nu as u32 {
            let a = j * stride + i;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    (
        HardwareDrawItem3D {
            vertices: verts,
            indices,
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.09,
            metallic: 0.02,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: false,
        },
        UnifiedDrawExtras {
            instance_flags: INSTANCE_FLAG_GLASS_OR_WATER,
            stable_instance_id: Some(0xEB00_0002),
            ..Default::default()
        },
    )
}

/// Builds 3 crisp meshes matching `sb_eval_palm_geom` (`neptune/src/shorebreak.rs`):
/// trunks + coconuts, arching pinnate palm fronds, and grounding dune sea-grape shrubs.
fn build_palm_grove_meshes(
    props: &[CoastalProp],
) -> Vec<(HardwareDrawItem3D, UnifiedDrawExtras)> {
    let mut trunk_v = Vec::with_capacity(144 * 12 * 8 * 4);
    let mut trunk_i = Vec::with_capacity(144 * 12 * 8 * 6);
    let mut frond_v = Vec::with_capacity(144 * 14 * 8 * 2 * 4);
    let mut frond_i = Vec::with_capacity(144 * 14 * 8 * 2 * 6);
    let mut shrub_v = Vec::with_capacity(136 * 12 * 6 * 2 * 4);
    let mut shrub_i = Vec::with_capacity(136 * 12 * 6 * 2 * 6);

    let time_s = 0.0_f32;
    let fract = |v: f32| v - v.floor();

    for p in props {
        let base = p.base;
        let h = p.height;
        let seed = p.seed;
        if !p.is_shrub {
            // 1) Curved ringed coconut palm trunk (12 segs x 8 sides)
            let segs = 12usize;
            let sides = 8usize;
            let base_idx = trunk_v.len() as u32;
            for s in 0..=segs {
                let t = s as f32 / segs as f32;
                let sway = (time_s * 0.85 + seed).sin() * 0.09 * t * t;
                let curve = 0.16 * t + 0.36 * t * t;
                let spine = base
                    + Vec3::new(
                        p.lean_x * h * curve + sway,
                        h * (t - 0.045 * t * t),
                        p.lean_z * h * curve,
                    );
                let root_flare = 1.0 + 0.42 * (-t * 9.0).exp();
                let ring_bulge = 1.0 + 0.055 * (t * 78.0 + seed).sin();
                let rad = lerp(0.24, 0.095, t.powf(0.62))
                    * root_flare
                    * ring_bulge
                    * (h / 8.5).clamp(0.72, 1.28);
                let shade = 0.78 + 0.22 * (t * 44.0 + seed).sin().abs();
                let col = [0.36 * shade, 0.26 * shade, 0.17 * shade, 1.0];
                for side in 0..=sides {
                    let ang = (side as f32) * (2.0 * PI / sides as f32);
                    let n_rad = Vec3::new(ang.cos(), 0.06, ang.sin());
                    push_vert(&mut trunk_v, spine + n_rad * rad, n_rad, [side as f32 / sides as f32, t], col);
                }
            }
            let r_stride = (sides + 1) as u32;
            for s in 0..segs as u32 {
                for side in 0..sides as u32 {
                    let a = base_idx + s * r_stride + side;
                    let b = a + 1;
                    let c = a + r_stride;
                    let d = c + 1;
                    trunk_i.extend_from_slice(&[a, b, c, b, d, c]);
                }
            }

            // 2) Crown coconuts cluster (6 octahedra tucked under crown)
            let crown = base
                + Vec3::new(
                    p.lean_x * h * 0.52 + (time_s * 0.85 + seed).sin() * 0.09,
                    h * 0.955,
                    p.lean_z * h * 0.52,
                );
            let oct_v = [
                Vec3::X,
                Vec3::NEG_X,
                Vec3::Y,
                Vec3::NEG_Y,
                Vec3::Z,
                Vec3::NEG_Z,
            ];
            let oct_f = [
                [0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0],
                [4, 3, 0], [1, 3, 4], [5, 3, 1], [0, 3, 5],
            ];
            for nut in 0..6usize {
                let nf = nut as f32;
                let az = nf * (2.0 * PI / 6.0) + seed * 1.1;
                let nut_c = crown + Vec3::new(az.cos() * 0.22, -0.20 - fract(nf * 0.37) * 0.14, az.sin() * 0.22);
                let col = [0.29, 0.21, 0.10, 1.0];
                for tri in oct_f {
                    let i0 = trunk_v.len() as u32;
                    for &vi in &tri {
                        let n = oct_v[vi];
                        push_vert(&mut trunk_v, nut_c + n * Vec3::new(0.12, 0.14, 0.12), n, [0.5, 0.5], col);
                    }
                    trunk_i.extend_from_slice(&[i0, i0 + 1, i0 + 2]);
                }
            }

            // 3) 14 arching pinnate fronds with tapered leaflet blades for authentic dappled shadows
            for f_id in 0..14usize {
                let fi = f_id as f32;
                let az = fi * (2.0 * PI / 14.0) + seed * 1.7 + (fi * 2.3 + seed).sin() * 0.24;
                let dir = Vec3::new(az.cos(), 0.0, az.sin());
                let right = Vec3::new(-dir.z, 0.0, dir.x);
                let tier = f_id % 3;
                let elev0 = match tier {
                    0 => 0.62,
                    1 => 0.28,
                    _ => -0.06,
                } + (fi * 3.1 + seed).sin() * 0.14;
                let f_len = h * lerp(0.42, 0.62, fract(fi * 0.73 + seed * 0.2));
                let wind_sway = (time_s * 1.15 + seed + fi * 0.8).sin() * 0.13;
                let frond_segs = 9usize;
                for seg in 0..frond_segs {
                    let t0 = seg as f32 / frond_segs as f32;
                    let t1 = (seg + 1) as f32 / frond_segs as f32;
                    let spine = |t: f32| {
                        crown
                            + dir * (f_len * t + wind_sway * t)
                            + Vec3::new(0.0, f_len * (elev0 * t - 0.56 * t * t), 0.0)
                    };
                    let sp0 = spine(t0);
                    let sp1 = spine(t1);
                    let env0 = (t0 * PI).sin().clamp(0.0, 1.0);
                    let env1 = (t1 * PI).sin().clamp(0.0, 1.0);
                    // Tapered leaflet gap (sawtooth silhouette creates real ray-traced pinnate shadows!)
                    let leaf_w = f_len * 0.24 * (0.28 + 0.72 * (0.5 * (env0 + env1))) * (1.0 - 0.42 * t0.powf(2.2));
                    let leaf_tip = 0.5 * (t0 + t1) + 0.06;
                    let tint = lerp(0.0, 1.0, t0);
                    let col_base = [
                        lerp(0.14, 0.24, tint),
                        lerp(0.30, 0.46, tint),
                        lerp(0.08, 0.12, tint),
                        1.0,
                    ];
                    let col_tip = [
                        lerp(0.20, 0.34, tint),
                        lerp(0.38, 0.54, tint),
                        lerp(0.09, 0.13, tint),
                        1.0,
                    ];
                    for side in [-1.0_f32, 1.0_f32] {
                        let p_tip = spine(leaf_tip.min(1.0))
                            + right * (side * leaf_w)
                            + Vec3::new(0.0, -leaf_w * 0.44, 0.0);
                        let n = (Vec3::Y * 0.85 + right * (side * 0.45) + dir * 0.22).normalize();
                        let i0 = frond_v.len() as u32;
                        push_vert(&mut frond_v, sp0, n, [t0, 0.0], col_base);
                        push_vert(&mut frond_v, sp1, n, [t1, 0.0], col_base);
                        push_vert(&mut frond_v, p_tip, n, [leaf_tip, 1.0], col_tip);
                        // Double-sided winding so backlit undersides catch sunlight & cast shadows
                        if side > 0.0 {
                            frond_i.extend_from_slice(&[i0, i0 + 1, i0 + 2, i0, i0 + 2, i0 + 1]);
                        } else {
                            frond_i.extend_from_slice(&[i0, i0 + 2, i0 + 1, i0, i0 + 1, i0 + 2]);
                        }
                    }
                }
            }
        } else {
            // Grounding coastal sea-grape / dune fern cluster (10 radiating arching leaf sprays)
            let rad = h;
            for f_id in 0..10usize {
                let fi = f_id as f32;
                let az = fi * (2.0 * PI / 10.0) + seed * 1.7;
                let dir = Vec3::new(az.cos(), 0.0, az.sin());
                let right = Vec3::new(-dir.z, 0.0, dir.x);
                let pitch = lerp(0.24, 1.08, fract(fi * 0.37 + seed * 0.11));
                let len = rad * lerp(0.85, 1.30, fract(fi * 0.61 + seed));
                let leaf_segs = 5usize;
                for seg in 0..leaf_segs {
                    let t0 = seg as f32 / leaf_segs as f32;
                    let t1 = (seg + 1) as f32 / leaf_segs as f32;
                    let pos_at = |t: f32| {
                        let droop = pitch - t * 0.78;
                        base + Vec3::new(0.0, rad * 0.25, 0.0)
                            + dir * (len * t * droop.cos())
                            + Vec3::new(0.0, len * droop.sin() * 0.72 * t.sqrt(), 0.0)
                    };
                    let p0 = pos_at(t0);
                    let p1 = pos_at(t1);
                    let w0 = rad * 0.42 * (t0.max(0.04) * 3.0).sin().max(0.05);
                    let w1 = rad * 0.42 * (t1.max(0.04) * 3.0).sin().max(0.05);
                    let col = [
                        lerp(0.11, 0.22, t0),
                        lerp(0.26, 0.41, t0),
                        lerp(0.08, 0.11, t0),
                        1.0,
                    ];
                    for side in [-1.0_f32, 1.0_f32] {
                        let n = (Vec3::Y * 0.68 + dir * 0.3 + right * (side * 0.24)).normalize();
                        let i0 = shrub_v.len() as u32;
                        push_vert(&mut shrub_v, p0, n, [t0, 0.0], col);
                        push_vert(&mut shrub_v, p1, n, [t1, 0.0], col);
                        push_vert(&mut shrub_v, p0 + right * (side * w0) + Vec3::new(0.0, -0.18 * w0, 0.0), n, [t0, 1.0], col);
                        push_vert(&mut shrub_v, p1 + right * (side * w1) + Vec3::new(0.0, -0.18 * w1, 0.0), n, [t1, 1.0], col);
                        shrub_i.extend_from_slice(&[i0, i0 + 1, i0 + 2, i0 + 1, i0 + 3, i0 + 2]);
                        shrub_i.extend_from_slice(&[i0, i0 + 2, i0 + 1, i0 + 1, i0 + 2, i0 + 3]);
                    }
                }
            }
        }
    }

    vec![
        (
            HardwareDrawItem3D {
                vertices: trunk_v,
                indices: trunk_i,
                model_matrix: Mat4::IDENTITY,
                albedo_color: [1.0, 1.0, 1.0, 1.0],
                roughness: 0.86,
                metallic: 0.0,
                emission: [0.0; 3],
                skin_palette_index: None,
                cast_shadows: true,
            },
            UnifiedDrawExtras {
                instance_flags: 0,
                stable_instance_id: Some(0xEB00_0010),
                ..Default::default()
            },
        ),
        (
            HardwareDrawItem3D {
                vertices: frond_v,
                indices: frond_i,
                model_matrix: Mat4::IDENTITY,
                albedo_color: [1.0, 1.0, 1.0, 1.0],
                roughness: 0.46,
                metallic: 0.0,
                emission: [0.0; 3],
                skin_palette_index: None,
                cast_shadows: true,
            },
            UnifiedDrawExtras {
                instance_flags: INSTANCE_FLAG_LEANS,
                stable_instance_id: Some(0xEB00_0011),
                ..Default::default()
            },
        ),
        (
            HardwareDrawItem3D {
                vertices: shrub_v,
                indices: shrub_i,
                model_matrix: Mat4::IDENTITY,
                albedo_color: [1.0, 1.0, 1.0, 1.0],
                roughness: 0.58,
                metallic: 0.0,
                emission: [0.0; 3],
                skin_palette_index: None,
                cast_shadows: true,
            },
            UnifiedDrawExtras {
                instance_flags: INSTANCE_FLAG_LEANS,
                stable_instance_id: Some(0xEB00_0012),
                ..Default::default()
            },
        ),
    ]
}

/// Ocean swell sheet + 6-line 3D overhanging curling emerald-jade shorebreak barrels
/// mirroring `eval_wave_line_cpu` (`neptune/src/shorebreak.rs`).
fn build_emerald_ocean_and_barrels() -> Vec<(HardwareDrawItem3D, UnifiedDrawExtras)> {
    let mut out = Vec::with_capacity(2);
    let time_s = 0.0_f32;

    // 1) Sparkling emerald-turquoise shallow-to-deep ocean surface mesh
    let nx = 140usize;
    let nz = 140usize;
    let z_min = -120.0_f32;
    let z_max = 70.0_f32;
    let mut ov = Vec::with_capacity((nx + 1) * (nz + 1));
    let mut oi = Vec::with_capacity(nx * nz * 6);
    for j in 0..=nz {
        let tz = j as f32 / nz as f32;
        let z = lerp(z_min, z_max, tz);
        let x_sh = cove_shore_x(z);
        for i in 0..=nx {
            let tu = i as f32 / nx as f32;
            let u = lerp(0.1, 130.0, tu); // strictly seaward
            let x = x_sh - u;
            let depth = (SEA_LEVEL_Y - cove_bed_height(x, z)).max(0.05);
            // Layered directional swell ripples
            let chop = 0.08 * (u * 0.65 + z * 0.14).sin()
                + 0.045 * (u * 1.35 - z * 0.28 + 1.2).cos()
                + 0.025 * (u * 2.9 + z * 0.85).sin();
            let d_u = 0.052 * (u * 0.65 + z * 0.14).cos()
                - 0.060 * (u * 1.35 - z * 0.28 + 1.2).sin()
                + 0.072 * (u * 2.9 + z * 0.85).cos();
            let d_z = 0.011 * (u * 0.65 + z * 0.14).cos()
                + 0.012 * (u * 1.35 - z * 0.28 + 1.2).sin()
                + 0.021 * (u * 2.9 + z * 0.85).cos();
            let y = SEA_LEVEL_Y + chop * smoothstep(0.0, 4.0, u);
            let n = Vec3::new(d_u, 1.0, -d_z).normalize();

            // Jerlov 1C jade-to-deep-cobalt gradient with sunlit swash lace near shoreline
            let deep_t = smoothstep(0.4, 5.5, depth);
            let mut r = lerp(0.24, 0.04, deep_t);
            let mut g = lerp(0.58, 0.24, deep_t);
            let mut b = lerp(0.50, 0.34, deep_t);
            // Subtle sunlit golden sandy caustic glow through shallow apron (< 1.2 m)
            let caustic_pat = ((u * 2.2 + (z * 0.9).sin()).sin() * (z * 2.1 - (u * 0.7).cos()).cos())
                .powi(2);
            let shallow = smoothstep(2.0, 0.15, depth);
            r += caustic_pat * shallow * 0.24;
            g += caustic_pat * shallow * 0.22;
            b += caustic_pat * shallow * 0.12;
            // Shorebreak whitewater lace ribbon along inner edge
            let lace = smoothstep(2.2, 0.2, u) * (0.4 + 0.6 * (z * 0.55 + u * 1.9).sin().abs());
            r = lerp(r, 0.88, lace * 0.62);
            g = lerp(g, 0.92, lace * 0.62);
            b = lerp(b, 0.92, lace * 0.62);

            push_vert(
                &mut ov,
                Vec3::new(x, y, z),
                n,
                [tu, tz],
                [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0],
            );
        }
    }
    let o_stride = (nx + 1) as u32;
    for j in 0..nz as u32 {
        for i in 0..nx as u32 {
            let a = j * o_stride + i;
            let b = a + 1;
            let c = a + o_stride;
            let d = c + 1;
            oi.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    out.push((
        HardwareDrawItem3D {
            vertices: ov,
            indices: oi,
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.06,
            metallic: 0.02,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: false,
        },
        UnifiedDrawExtras {
            instance_flags: INSTANCE_FLAG_GLASS_OR_WATER,
            stable_instance_id: Some(0xEB00_0020),
            ..Default::default()
        },
    ));

    // 2) 6-line 3D overhanging curling emerald-jade shorebreak barrel ribbons
    let n_along = 112usize;
    let n_prof = 28usize;
    let mut bv = Vec::with_capacity(ACTIVE_WAVE_LINES * (n_along + 1) * (n_prof + 1));
    let mut bi = Vec::with_capacity(ACTIVE_WAVE_LINES * n_along * n_prof * 6);
    let total_p = WAVE_LINE_PERIOD_S * ACTIVE_WAVE_LINES as f32;

    for line_idx in 0..ACTIVE_WAVE_LINES {
        let base_idx = bv.len() as u32;
        for ja in 0..=n_along {
            let tz = ja as f32 / n_along as f32;
            let z = lerp(-102.0, 68.0, tz);
            let tau_s = (TAU_PHASE_BASE_S + (line_idx as f32) * WAVE_LINE_PERIOD_S - time_s)
                .rem_euclid(total_p);
            let u_base = shoal_u_of_tau(tau_s);
            let snell_bend = (u_base - 12.0).max(0.0) * 0.0022 * (z - 10.0);
            let u_crest = (u_base + snell_bend).max(0.0);
            let x_sh = cove_shore_x(z);
            let x_crest = x_sh - u_crest;

            let dx_dz = cove_shore_dx_dz(z) - (u_base - 12.0).max(0.0) * 0.0022;
            let t_len = (dx_dz * dx_dz + 1.0).sqrt().max(1e-4);
            let n_shore = Vec3::new(1.0 / t_len, 0.0, -dx_dz / t_len);

            let bed_y = cove_bed_height(x_crest, z);
            let depth_m = (SEA_LEVEL_Y - bed_y).max(0.18);
            let along_env = 0.72
                + 0.28 * ((z - 2.0) * 0.055 + (line_idx as f32) * 1.15).cos()
                + 0.14 * ((z + 18.0) * 0.092 + (line_idx as f32) * 0.8).sin();
            let shoal_gain = (1.15 - 0.004 * u_crest).clamp(0.65, 1.32);
            let bay_taper = smoothstep(-105.0, -58.0, z) * smoothstep(82.0, 42.0, z);
            let h_m = (2.35 * shoal_gain * along_env.clamp(0.45, 1.25) * bay_taper)
                .min((depth_m * 1.45 + 0.85).max(0.45))
                .max(0.18);
            let zone_inner = smoothstep(23.0, 12.5, u_crest) * smoothstep(2.2, 6.2, u_crest);
            let zone_mid = smoothstep(46.0, 29.5, u_crest) * smoothstep(18.0, 25.0, u_crest);
            let zone_outer = smoothstep(69.0, 50.0, u_crest) * smoothstep(38.0, 46.5, u_crest);
            let active = smoothstep(5.2, 8.8, u_crest) * smoothstep(74.0, 56.0, u_crest) * bay_taper;
            let xi = iribarren_number(0.08 + zone_inner * 0.09, h_m, 11.4);
            let curl_amp = (zone_inner * 1.0 + zone_mid * 0.74 + zone_outer * 0.42)
                * smoothstep(0.6, 1.4, xi)
                * active;
            let height = h_m * active * (0.45 + 0.55 * curl_amp.max(0.15));

            // Cross-section from back slope (-back_len) over curling crest into overhanging lip
            for ip in 0..=n_prof {
                let s = ip as f32 / n_prof as f32; // 0 = back trough, 0.52 = crest, 1.0 = plunging lip tip
                let (off_s, y, foam_w) = if s < 0.52 {
                    let tb = s / 0.52;
                    let off = lerp(-height * 2.55, 0.0, tb);
                    let yy = height * (tb * tb * (3.0 - 2.0 * tb));
                    (off, yy, 0.0)
                } else {
                    let tf = (s - 0.52) / 0.48;
                    let ang = tf * PI * (0.72 + 0.52 * curl_amp);
                    let r_tube = height * (0.62 + 0.34 * curl_amp);
                    let off = r_tube * ang.sin() * (0.75 + 0.55 * curl_amp);
                    let yy = height * (0.98 - 0.88 * (1.0 - ang.cos()) * 0.58)
                        - tf * tf * height * 0.16;
                    let foam = smoothstep(0.55, 0.96, tf) * (0.45 + 0.55 * curl_amp);
                    (off, yy.max(-0.08), foam)
                };

                let chop = 0.06 * (z * 0.85 + s * 6.0 + line_idx as f32).sin() * active;
                let wp = Vec3::new(x_crest, SEA_LEVEL_Y + y + chop, z) + n_shore * off_s;
                let n_approx = if s < 0.52 {
                    (Vec3::Y * 0.88 - n_shore * 0.45).normalize()
                } else {
                    let tf = (s - 0.52) / 0.48;
                    (Vec3::Y * lerp(0.85, -0.45, tf) + n_shore * 0.72).normalize()
                };

                // Backlit emerald-jade translucency gradient + frothy white lip crest!
                let backlit = smoothstep(0.32, 0.78, s) * (0.55 + 0.45 * curl_amp);
                let mut r = lerp(0.05, 0.14, backlit);
                let mut g = lerp(0.29, 0.64, backlit);
                let mut b = lerp(0.34, 0.52, backlit);
                let crest_glow = ((s - 0.60) * 6.0).exp().min(1.0) * smoothstep(0.45, 0.65, s);
                r += crest_glow * 0.08 * curl_amp;
                g += crest_glow * 0.18 * curl_amp;
                b += crest_glow * 0.11 * curl_amp;
                let foam_noise = 0.6 + 0.4 * (z * 1.45 + (line_idx as f32) * 3.1).sin();
                let f = (foam_w * foam_noise).clamp(0.0, 1.0);
                r = lerp(r, 0.92, f);
                g = lerp(g, 0.95, f);
                b = lerp(b, 0.96, f);

                push_vert(
                    &mut bv,
                    wp,
                    n_approx,
                    [s, tz],
                    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0],
                );
            }
        }
        let p_stride = (n_prof + 1) as u32;
        for ja in 0..n_along as u32 {
            for ip in 0..n_prof as u32 {
                let a = base_idx + ja * p_stride + ip;
                let b = a + 1;
                let c = a + p_stride;
                let d = c + 1;
                bi.extend_from_slice(&[a, b, c, b, d, c]);
                bi.extend_from_slice(&[a, c, b, b, c, d]); // double-sided for hollow tube interior
            }
        }
    }

    out.push((
        HardwareDrawItem3D {
            vertices: bv,
            indices: bi,
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.05,
            metallic: 0.02,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: true,
        },
        UnifiedDrawExtras {
            instance_flags: INSTANCE_FLAG_GLASS_OR_WATER,
            stable_instance_id: Some(0xEB00_0021),
            ..Default::default()
        },
    ));
    out
}

#[derive(Serialize)]
struct EmeraldBeachScorecard {
    scene_name: String,
    adapter_name: String,
    hardware_gpu: bool,
    ray_query_supported: bool,
    width: u32,
    height: u32,
    scene_triangles: usize,
    draw_items: usize,
    light_count: usize,
    palm_count: usize,
    shrub_count: usize,
    baseline_p50_ms: f64,
    moonshot_p50_ms: f64,
    moonshot_min_ms: f64,
    moonshot_p95_ms: f64,
    speedup_p50_x: f64,
    baseline_mean_luma: f64,
    moonshot_mean_luma: f64,
    baseline_max_luma: f64,
    moonshot_max_luma: f64,
    hdr_mae: f64,
    hdr_rmse: f64,
    hdr_max_abs: f64,
    soma_ms: f64,
    turbo_pt_ms: f64,
    denoise_resolve_ms: f64,
    m1_m2_ms: f64,
    blit_ms: f64,
    ray_skip_pct: f64,
    traced_pixels: u32,
    skipped_pixels: u32,
    bvh_node_count: u32,
    tri_count: u32,
    non_finite_baseline: usize,
    non_finite_moonshot: usize,
    all_passed: bool,
}

pub fn run_rt_emerald_beach(
    out_dir: &Path,
    width: u32,
    height: u32,
    flags: MoonshotAbFlags,
) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;
    let w = width.clamp(160, 1920);
    let h = height.clamp(90, 1080);
    let n_px = (w as usize) * (h as usize);

    let dev_wrap = WgpuRenderDevice::new_or_fallback();
    let adapter_name = dev_wrap.adapter_summary();
    let hardware_gpu = dev_wrap.is_hardware_accelerated();
    let device = dev_wrap
        .device()
        .cloned()
        .ok_or_else(|| "no live wgpu device available for --rt-emerald-beach".to_string())?;
    let queue = dev_wrap
        .queue()
        .cloned()
        .ok_or_else(|| "no live wgpu queue available for --rt-emerald-beach".to_string())?;
    let ray_query_supported = device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);

    // 1. Assemble Neptune Emerald Beach Cove geometry (zero primitive boxes, zero third-party assets).
    let props = build_coastal_props();
    let palm_count = props.iter().filter(|p| !p.is_shrub).count();
    let shrub_count = props.iter().filter(|p| p.is_shrub).count();

    let mut draw_items = Vec::with_capacity(8);
    let mut draw_extras = Vec::with_capacity(8);

    let (beach_it, beach_ex) = build_beach_and_headland_mesh();
    draw_items.push(beach_it);
    draw_extras.push(beach_ex);

    for (it, ex) in build_palm_grove_meshes(&props) {
        draw_items.push(it);
        draw_extras.push(ex);
    }
    for (it, ex) in build_emerald_ocean_and_barrels() {
        draw_items.push(it);
        draw_extras.push(ex);
    }

    let scene_triangles: usize = draw_items.iter().map(|it| it.indices.len() / 3).sum();

    // 2. Real multi-light setup (`light_count = 2`! Closes G2 blind spot!).
    //    Angle low golden-hour sun FROM the palm-grove side so ALL 139 leaning coconut palms
    //    & pinnate fronds rake dramatic ray-traced striped shadows across the curved beach!
    let sun_dir_to_sun = Vec3::new(0.82, 0.27, -0.50).normalize();
    let sun_ray_travel = -sun_dir_to_sun;
    let lantern_z = 18.0_f32;
    let lantern_x = cove_shore_x(lantern_z) + 10.6;
    let lantern_y = cove_bed_height(lantern_x, lantern_z) + 1.55;
    let lights = vec![
        ClusteredLight3D {
            light_type: HardwareLightType::Directional,
            position: [0.0, 40.0, 0.0],
            direction: sun_ray_travel.to_array(),
            color: [1.0, 0.80, 0.56],
            energy: 3.4,
            range: 500.0,
            inner_cone_angle_rad: 0.0,
            outer_cone_angle_rad: 0.0,
            attenuation_exponent: 0.0,
            cast_shadows: true,
            shadow_bias: 0.002,
            shadow_normal_bias: 0.02,
            shadow_softness_texels: 1.5,
        },
        ClusteredLight3D {
            light_type: HardwareLightType::Point,
            position: [lantern_x, lantern_y, lantern_z],
            direction: [0.0, -1.0, 0.0],
            color: [1.0, 0.50, 0.16],
            energy: 32.0,
            range: 26.0,
            inner_cone_angle_rad: 0.0,
            outer_cone_angle_rad: 0.0,
            attenuation_exponent: 2.0,
            cast_shadows: true,
            shadow_bias: 0.003,
            shadow_normal_bias: 0.02,
            shadow_softness_texels: 1.5,
        },
    ];

    // Anchor Soma `.handbook` OBBs cleanly inside solid headland rock mass (never mid-air ghosts).
    let occluders = vec![
        OccluderInstance3D {
            occluder: Occluder3D::Box(BoxOccluder3D {
                size: Vec3::new(14.0, 3.0, 12.0),
            }),
            transform: Mat4::from_translation(Vec3::new(cove_shore_x(-88.0) + 18.0, 1.5, -88.0)),
            bake_mask: 0xFFFF_FFFF,
            enabled: true,
        },
        OccluderInstance3D {
            occluder: Occluder3D::Box(BoxOccluder3D {
                size: Vec3::new(10.0, 2.2, 10.0),
            }),
            transform: Mat4::from_translation(Vec3::new(cove_shore_x(-70.0) + 22.0, 1.0, -70.0)),
            bake_mask: 0xFFFF_FFFF,
            enabled: true,
        },
    ];

    let aspect = w as f32 / h as f32;
    let mut hero_cam = PerspectiveCamera3D::new(Vec3::new(29.5, 5.8, 43.0), 42.0, aspect);
    hero_cam.near = 0.2;
    hero_cam.far = 700.0;
    hero_cam.look_at(Vec3::new(-7.5, 1.5, -28.0), Vec3::Y);

    let mut swash_cam = PerspectiveCamera3D::new(Vec3::new(24.8, 1.65, 25.0), 48.0, aspect);
    swash_cam.near = 0.2;
    swash_cam.far = 700.0;
    swash_cam.look_at(Vec3::new(18.0, 2.2, -24.0), Vec3::Y);

    let decal_bytes = (n_px * 64) as u64;
    let full_decal_surf_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eb_decal_surf"),
        size: decal_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let hdr_bytes = (n_px * 16) as u64;
    let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eb_hdr_stor"),
        size: hdr_bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("eb_final_hdr_tex"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let final_hdr_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
    {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("eb_zero_init"),
        });
        enc.clear_buffer(&full_decal_surf_buf, 0, None);
        enc.clear_buffer(&full_hdr_stor_buf, 0, None);
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }

    let backend_kind = if ray_query_supported {
        RayBackendKind::WgpuRayQuery
    } else {
        RayBackendKind::ComputeCwbvh8
    };
    let mut cfg = route_ray_pipeline_config(backend_kind, 1.5, 0, false, WeatherPreset::CoastalSun);
    cfg.readback_mode = UnifiedReadbackMode::ZeroCopyGpuOnly;
    let fprd = trained_fprd_preset();

    // 3. Render Hero A/B benchmark (Baseline vs RaysHouse Moonshot)
    let hero_surf = rasterize_ab_gbuffer_gpu(
        &device,
        &queue,
        w,
        h,
        &hero_cam,
        &draw_items,
        &draw_extras,
    )?;

    let mut hero_in = UnifiedRenderFrameInput::new(w, h, hero_cam);
    hero_in.prev_camera = Some(hero_cam);
    hero_in.draw_items = draw_items.clone();
    hero_in.draw_item_extras = draw_extras.clone();
    hero_in.lights = lights.clone();
    hero_in.occluders = occluders.clone();
    hero_in.config = cfg.clone();

    const WARMUP: usize = 2;
    const STEADY: usize = 6;
    let run_arm = |use_fused: bool, use_soma: bool, use_turbo: bool, use_sasos: bool|
     -> Result<(Vec<f64>, Vec<f32>, RayPipeline), String> {
        let mut pipe = RayPipeline::new();
        pipe.set_gpu_timing_enabled(true);
        pipe.set_denoiser_weights(&fprd.weights);
        pipe.set_use_fused_denoiser(use_fused);
        pipe.set_soma_hologram_enabled(use_soma);
        pipe.set_turbo_pt_enabled(use_turbo);
        pipe.set_sasos_fault_ring_enabled(use_sasos);
        let mut inp = hero_in.clone();
        for f in 0..WARMUP {
            inp.config.frame_index = f as u32;
            pipe.execute_pre_tonemap(
                &dev_wrap,
                &device,
                &queue,
                &inp,
                &hero_cam,
                [0.0, 0.0],
                &hero_surf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_hdr_view,
                0xEB00_1001,
                0xEB00_1002,
            )
            .map_err(|e| format!("emerald_beach warmup {f}: {e}"))?;
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        let mut times = Vec::with_capacity(STEADY);
        for f in 0..STEADY {
            inp.config.frame_index = (WARMUP + f) as u32;
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let t0 = Instant::now();
            pipe.execute_pre_tonemap(
                &dev_wrap,
                &device,
                &queue,
                &inp,
                &hero_cam,
                [0.0, 0.0],
                &hero_surf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_hdr_view,
                0xEB00_1001,
                0xEB00_1002,
            )
            .map_err(|e| format!("emerald_beach steady {f}: {e}"))?;
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let hdr = readback_ab_hdr(&device, &queue, &full_hdr_stor_buf, hdr_bytes)?;
        Ok((times, hdr, pipe))
    };

    let (base_ms, base_hdr, _base_pipe) = run_arm(false, false, false, false)?;
    let (moon_ms, moon_hdr, mut moon_pipe) =
        run_arm(flags.fused_denoise, flags.soma, flags.turbo, flags.sasos)?;

    let moon_gpu = moon_pipe.readback_gpu_pass_timings(&device);
    let turbo = if flags.turbo {
        moon_pipe
            .readback_turbo_pt_stats(&device, &queue)
            .unwrap_or_default()
    } else {
        Default::default()
    };

    let base_sum = summarize_hdr(&base_hdr);
    let moon_sum = summarize_hdr(&moon_hdr);
    let (hdr_mae, hdr_rmse, hdr_max_abs) = compute_hdr_diff_stats(&base_hdr, &moon_hdr);

    save_agx_png(&out_dir.join("hero_baseline_1080p.png"), w, h, &base_hdr)?;
    save_agx_png(&out_dir.join("hero_moonshot_1080p.png"), w, h, &moon_hdr)?;
    save_diff_x8_png(&out_dir.join("hero_diff_x8_1080p.png"), w, h, &base_hdr, &moon_hdr)?;

    // 4. Secondary shadow showcase camera: low swash sand looking across palm shadows & lantern glow
    let swash_surf = rasterize_ab_gbuffer_gpu(
        &device,
        &queue,
        w,
        h,
        &swash_cam,
        &draw_items,
        &draw_extras,
    )?;
    let mut swash_in = UnifiedRenderFrameInput::new(w, h, swash_cam);
    swash_in.prev_camera = Some(swash_cam);
    swash_in.draw_items = draw_items;
    swash_in.draw_item_extras = draw_extras;
    swash_in.lights = lights;
    swash_in.occluders = occluders;
    swash_in.config = cfg;
    let mut swash_pipe = RayPipeline::new();
    swash_pipe.set_denoiser_weights(&fprd.weights);
    swash_pipe.set_use_fused_denoiser(flags.fused_denoise);
    swash_pipe.set_soma_hologram_enabled(flags.soma);
    swash_pipe.set_turbo_pt_enabled(flags.turbo);
    swash_pipe.set_sasos_fault_ring_enabled(flags.sasos);
    for f in 0..3u32 {
        swash_in.config.frame_index = f;
        swash_pipe
            .execute_pre_tonemap(
                &dev_wrap,
                &device,
                &queue,
                &swash_in,
                &swash_cam,
                [0.0, 0.0],
                &swash_surf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_hdr_view,
                0xEB00_2001,
                0xEB00_2002,
            )
            .map_err(|e| format!("emerald_beach swash frame {f}: {e}"))?;
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
    let swash_hdr = readback_ab_hdr(&device, &queue, &full_hdr_stor_buf, hdr_bytes)?;
    save_agx_png(&out_dir.join("swash_palms_1080p.png"), w, h, &swash_hdr)?;

    let b_p50 = percentile_ms(&base_ms, 0.50);
    let m_p50 = percentile_ms(&moon_ms, 0.50);
    let m_min = moon_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let m_p95 = percentile_ms(&moon_ms, 0.95);
    let speedup = b_p50 / m_p50.max(0.001);
    let total_tpx = (turbo.traced_pixels + turbo.skipped_pixels).max(1) as f64;
    let skip_pct = (turbo.skipped_pixels as f64 / total_tpx) * 100.0;
    let all_passed = base_sum.non_finite_count == 0
        && moon_sum.non_finite_count == 0
        && moon_sum.mean_luma > 0.0;

    let sc = EmeraldBeachScorecard {
        scene_name: "neptune_emerald_beach_cove_2light".to_string(),
        adapter_name: adapter_name.clone(),
        hardware_gpu,
        ray_query_supported,
        width: w,
        height: h,
        scene_triangles,
        draw_items: swash_in.draw_items.len(),
        light_count: swash_in.lights.len(),
        palm_count,
        shrub_count,
        baseline_p50_ms: b_p50,
        moonshot_p50_ms: m_p50,
        moonshot_min_ms: m_min,
        moonshot_p95_ms: m_p95,
        speedup_p50_x: speedup,
        baseline_mean_luma: base_sum.mean_luma,
        moonshot_mean_luma: moon_sum.mean_luma,
        baseline_max_luma: base_sum.max_luma,
        moonshot_max_luma: moon_sum.max_luma,
        hdr_mae,
        hdr_rmse,
        hdr_max_abs,
        soma_ms: moon_gpu.soma_ms,
        turbo_pt_ms: moon_gpu.turbo_pt_ms,
        denoise_resolve_ms: moon_gpu.denoise_resolve_ms,
        m1_m2_ms: moon_gpu.m1_m2_ms,
        blit_ms: moon_gpu.blit_ms,
        ray_skip_pct: skip_pct,
        traced_pixels: turbo.traced_pixels,
        skipped_pixels: turbo.skipped_pixels,
        bvh_node_count: moon_pipe.turbo_pt_bvh_node_count(),
        tri_count: moon_pipe.turbo_pt_tri_count(),
        non_finite_baseline: base_sum.non_finite_count,
        non_finite_moonshot: moon_sum.non_finite_count,
        all_passed,
    };
    let json = serde_json::to_string_pretty(&sc).map_err(|e| format!("json serialize: {e}"))?;
    std::fs::write(out_dir.join("ab_scorecard.json"), json)
        .map_err(|e| format!("write scorecard: {e}"))?;

    println!(
        "[EMERALD BEACH RT] {} {}x{} | tris={} palms={} shrubs={} lights={} | base={:.2}ms moon={:.2}ms (min={:.2}, p95={:.2}, {:.2}x) | gpu[m1m2={:.2} soma={:.2} turbo={:.2} denoise={:.2} blit={:.2}] | skip={:.2}% bvh={} | MAE={:.5} RMSE={:.5} max_abs={:.2} | luma={:.4} vs {:.4} max={:.2} | pass={}",
        adapter_name,
        w, h,
        scene_triangles, palm_count, shrub_count, swash_in.lights.len(),
        b_p50, m_p50, m_min, m_p95, speedup,
        moon_gpu.m1_m2_ms, moon_gpu.soma_ms, moon_gpu.turbo_pt_ms, moon_gpu.denoise_resolve_ms, moon_gpu.blit_ms,
        skip_pct, moon_pipe.turbo_pt_bvh_node_count(),
        hdr_mae, hdr_rmse, hdr_max_abs,
        moon_sum.mean_luma, base_sum.mean_luma, moon_sum.max_luma,
        all_passed,
    );
    Ok(())
}
