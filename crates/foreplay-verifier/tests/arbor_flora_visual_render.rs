// SPDX-License-Identifier: GPL-3.0-only
//! Hardware Metal visual rendering & diagnostic screenshot suite for Foreplay Arbor, Flora,
//! Nanite-2 Compressed VisBuffer + Software-OMM, LBM Wind, Light-Field KAN & Genesis Epoch.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use bevy_math::{Mat4, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use foreplay_core::arbor::{
    ArborGenerator, FloraGenome, PlanetEnvelope, StandCompetitionConfig, StandTreeInput,
    generate_gill_fungus_mesh, generate_inflorescence_or_fruit, solve_stand_crown_shyness,
};
use foreplay_core::pcg_botanical_tree::{BotanicalMeshSurface, TreeSeasonState, TreeSpeciesPreset};
use foreplay_polyamour::arbor_geometry::distill_light_field_kan_from_sheet;
use foreplay_polyamour::qem_impostor_baker::{
    BotanicalSurfaceInput, OctahedralProjectionMode, QemIndexedMesh,
    bake_botanical_octahedral_impostor_sheet,
};
use foreplay_render::arbor_nanite_gpu::{
    SoftwareOmm64, bake_software_omm_64, bary_to_microtri_index_cpu,
};
use foreplay_render::continuum_vfx::{
    ContinuumEmitterConfig, GpuContinuumParticle, LbmWindCascadeGpu, PollinatorSwarmGpu,
    step_continuum_particles_cpu,
};
use foreplay_render::gpu_visbuf_3dgs_sr::{GpuVisBufInstance, GpuVisBufVertex};
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, PackedClusterPool,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufShadeConfig, GpuCityLight, GpuCompressedClusterWorkItem,
    HardwareCompressedVisBufPipeline, MAT_BOTANICAL_BARK, MAT_BOTANICAL_FOLIAGE, MAT_WATERFRONT,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::wgpu_backend::WgpuRenderDevice;
use foreplay_terrain::field::HeightField;
use foreplay_terrain::genesis_ecology::{GenesisEpochConfig, simulate_genesis_epoch};
use foreplay_terrain::hydrology::SRiverConfig;
use wgpu::util::DeviceExt;

const OUT_DIR: &str = "/Users/xmacbookm5/.gemini/antigravity/brain/f2ef446f-9b84-421c-9c61-6e34538e30d5/visual_renders";

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ForestVertex {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 4],
    uv_kind: [f32; 4], // [u, v, kind_id, sss]
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ForestUniforms {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
}

const FOREST_SHOWCASE_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv_kind: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv_kind: vec4<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(v.position, 1.0);
    out.world_pos = v.position;
    out.normal = v.normal;
    out.color = v.color;
    out.uv_kind = v.uv_kind;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let uv = in.uv_kind.xy;
    let kind = u32(in.uv_kind.z + 0.5);
    var sss_str = in.uv_kind.w;
    var albedo = in.color.rgb;
    var rough = 0.72;
    var n = normalize(in.normal);

    // Botanical procedural micro-detail & Loop-Blinn cutouts per stratum
    if (kind == 3u) {
        // Broadleaf / Maple leaf spray: sculpted botanical leaf-cluster cutout + midrib veins
        let lx = (uv.x - 0.5) * 2.0;
        let ly = clamp(uv.y, 0.0, 1.0);
        // 3-lobe compound spray SDF in UV space
        let stem = abs(lx) < 0.04 && ly < 0.25;
        let c0 = vec2<f32>(lx, (ly - 0.58) * 1.45);
        let c1 = vec2<f32>(lx - 0.42, (ly - 0.45) * 1.75);
        let c2 = vec2<f32>(lx + 0.42, (ly - 0.45) * 1.75);
        let serrate = 0.06 * sin(ly * 34.0) * (1.0 - abs(lx));
        let d0 = length(vec2<f32>(c0.x * 1.35, c0.y)) - (0.52 + serrate);
        let d1 = length(vec2<f32>(c1.x * 1.65, c1.y)) - (0.44 + serrate);
        let d2 = length(vec2<f32>(c2.x * 1.65, c2.y)) - (0.44 + serrate);
        let leaf_sdf = min(d0, min(d1, d2));
        if (!stem && leaf_sdf > 0.0) {
            discard;
        }
        let vein = exp(-abs(lx) * 28.0) + 0.45 * exp(-abs(fract((ly - abs(lx) * 0.65) * 7.0) - 0.5) * 18.0);
        albedo = albedo * mix(0.86, 1.18, clamp(vein * 0.6, 0.0, 1.0));
        n = normalize(n + vec3<f32>(lx * 0.28, 0.12, (ly - 0.5) * 0.18));
        rough = 0.34;
    } else if (kind == 4u) {
        // Pine needle spray / Palm pinnate frond cutout
        let lx = (uv.x - 0.5) * 2.0;
        let ly = fract(uv.y * 1.0);
        let frond = abs(sin(ly * 42.0)) * 0.45 + 0.55;
        if (abs(lx) > frond * (1.05 - ly * 0.45)) {
            discard;
        }
        albedo = albedo * (0.85 + 0.30 * frond);
        rough = 0.38;
    } else if (kind == 2u) {
        // Bark furrows
        let furrow = sin(uv.x * 26.0 + sin(uv.y * 7.0) * 1.8) * 0.5 + 0.5;
        albedo = albedo * mix(0.68, 1.14, furrow);
        n = normalize(n + vec3<f32>((furrow - 0.5) * 0.35, 0.0, 0.0));
        rough = 0.88;
    } else if (kind == 5u) {
        // Vogel/Superformula flower petal + nectar bullseye center
        let r = length(uv - vec2<f32>(0.5, 0.2));
        let nectar = exp(-r * 7.5);
        albedo = mix(albedo, vec3<f32>(1.0, 0.88, 0.24), nectar * 0.7);
        rough = 0.26;
    } else if (kind == 1u) {
        // River & log-dam pond water ripples + Fresnel
        let rip = sin(in.world_pos.x * 2.4 + in.world_pos.z * 3.1) * 0.06
                + cos(in.world_pos.x * 5.2 - in.world_pos.z * 4.4) * 0.04;
        n = normalize(vec3<f32>(rip, 1.0, -rip * 0.8));
        rough = 0.08;
    } else if (kind == 0u) {
        // Terrain micro-moss & clover mottling
        let mottle = sin(in.world_pos.x * 1.9) * cos(in.world_pos.z * 2.3) * 0.5 + 0.5;
        albedo = albedo * mix(0.78, 1.22, mottle);
        rough = 0.86;
    }

    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let l = normalize(u.sun_dir.xyz);
    let h = normalize(v + l);
    if (dot(n, v) < 0.0 && (kind == 3u || kind == 4u || kind == 5u)) {
        n = -n;
    }

    let ndotl = max(dot(n, l), 0.0);
    let wrap_diff = max((dot(n, l) + 0.35) / 1.35, 0.0);

    let spec_pow = mix(110.0, 10.0, rough);
    let spec = pow(max(dot(n, h), 0.0), spec_pow) * mix(0.55, 0.04, rough);

    // Backlit Beer-Lambert chlorophyll SSS
    let back_dir = normalize(-l + n * 0.35);
    let sss = pow(clamp(dot(v, back_dir), 0.0, 1.0), 2.3) * sss_str;
    let sss_tint = albedo * vec3<f32>(1.45, 1.30, 0.42);

    let hemi = n.y * 0.5 + 0.5;
    let sky_fill = mix(vec3<f32>(0.09, 0.12, 0.08), vec3<f32>(0.26, 0.40, 0.62), hemi);

    var rgb = albedo * (u.sun_color.rgb * (ndotl * 1.20 + wrap_diff * 0.25) + sky_fill * 0.68)
            + sss_tint * u.sun_color.rgb * sss * 1.15
            + u.sun_color.rgb * spec;

    if (kind == 1u) {
        let fresnel = pow(1.0 - max(dot(n, v), 0.0), 4.0);
        let sky_refl = vec3<f32>(0.72, 0.80, 0.92);
        rgb = mix(rgb, sky_refl, fresnel * 0.68);
    }

    // Aerial perspective golden haze
    let dist = length(u.cam_pos.xyz - in.world_pos);
    let fog = 1.0 - exp(-dist * 0.0075);
    let fog_col = vec3<f32>(0.90, 0.72, 0.50);
    rgb = mix(rgb, fog_col, clamp(fog, 0.0, 0.55));

    rgb = (rgb * (2.51 * rgb + 0.03)) / (rgb * (2.43 * rgb + 0.59) + 0.14);
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

const SKY_QUAD_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> VsOut {
    var pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pts[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.9999, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_sky(in: VsOut) -> @location(0) vec4<f32> {
    let horizon = clamp(1.0 - in.uv.y, 0.0, 1.0);
    let zenith = vec3<f32>(0.09, 0.24, 0.54);
    let mid = vec3<f32>(0.50, 0.65, 0.82);
    let warm = vec3<f32>(0.98, 0.74, 0.46);
    var col = mix(warm, mid, smoothstep(0.08, 0.46, horizon));
    col = mix(col, zenith, smoothstep(0.42, 0.96, horizon));
    let sun_uv = vec2<f32>(0.73, 0.30);
    let d = length(in.uv - sun_uv);
    col = col + vec3<f32>(1.0, 0.84, 0.52) * exp(-d * 10.0) * 0.90;
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

fn perspective_reverse_z_less(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fov_y_rad * 0.5).tan();
    Mat4::from_cols(
        Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, far / (near - far), -1.0),
        Vec4::new(0.0, 0.0, (far * near) / (near - far), 0.0),
    )
}

fn look_at_rh(eye: Vec3, target: Vec3, up_ref: Vec3) -> Mat4 {
    let forward = (target - eye).normalize();
    let right = forward.cross(up_ref).normalize();
    let up = right.cross(forward);
    Mat4::from_cols(
        Vec4::new(right.x, up.x, -forward.x, 0.0),
        Vec4::new(right.y, up.y, -forward.y, 0.0),
        Vec4::new(right.z, up.z, -forward.z, 0.0),
        Vec4::new(-right.dot(eye), -up.dot(eye), forward.dot(eye), 1.0),
    )
}

fn build_watershed_for_visual() -> (HeightField, SRiverConfig) {
    let res = 64_u32;
    let cell = HeightField::cell_size_for_world_extent(res, 64.0).expect("cell size");
    let mut hf = HeightField::new(res, res, Vec2::new(-32.0, -32.0), cell).expect("heightfield");
    for z in 0..res {
        for x in 0..res {
            let p = hf.cell_world_pos(x, z);
            // Gently carved river valley centered near z=0 with dry grassy hills on both banks
            let bank = (p.y.abs() - 2.5).max(0.0);
            let valley = 1.15 + bank * 0.24 + (p.x * 0.14).sin() * 0.32 + (p.y * 0.18).cos() * 0.22;
            hf.set(x, z, valley);
        }
    }
    let river_cfg = SRiverConfig {
        guide_spline: vec![
            Vec2::new(-30.0, -0.8),
            Vec2::new(-10.0, 2.2),
            Vec2::new(10.0, -2.0),
            Vec2::new(30.0, 0.6),
        ],
        base_discharge: 9.5,
        meander_steps: 10,
        migration_rate: 1.0,
        curvature_decay_alpha: 0.025,
        cutoff_distance_mult: 1.5,
        channel_depth_scale: 1.25,
        bank_slope: 0.55,
    };
    (hf, river_cfg)
}

fn append_botanical_surface(
    verts: &mut Vec<ForestVertex>,
    indices: &mut Vec<u32>,
    surf: &BotanicalMeshSurface,
    offset: Vec3,
    scale: f32,
    yaw: f32,
    kind: f32,
    sss: f32,
    tint: [f32; 3],
) {
    let base = verts.len() as u32;
    let (sy, cy) = yaw.sin_cos();
    for i in 0..surf.positions.len() {
        let p = surf.positions[i];
        let rx = p[0] * cy - p[2] * sy;
        let rz = p[0] * sy + p[2] * cy;
        let pos = [
            rx * scale + offset.x,
            p[1] * scale + offset.y,
            rz * scale + offset.z,
        ];
        let n = surf.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
        let rnx = n[0] * cy - n[2] * sy;
        let rnz = n[0] * sy + n[2] * cy;
        let uv = surf.uvs.get(i).copied().unwrap_or([0.5, 0.5]);
        let c = surf.colors.get(i).copied().unwrap_or([0.7, 0.7, 0.7, 1.0]);
        verts.push(ForestVertex {
            position: pos,
            normal: [rnx, n[1], rnz],
            color: [
                (c[0] * tint[0]).clamp(0.0, 1.0),
                (c[1] * tint[1]).clamp(0.0, 1.0),
                (c[2] * tint[2]).clamp(0.0, 1.0),
                1.0,
            ],
            uv_kind: [uv[0], uv[1], kind, sss],
        });
    }
    for &idx in &surf.indices {
        indices.push(base + idx);
    }
}

fn append_box_particle(
    verts: &mut Vec<ForestVertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    half: Vec3,
    color: [f32; 3],
    sss: f32,
) {
    let base = verts.len() as u32;
    let corners = [
        [-half.x, -half.y, -half.z],
        [half.x, -half.y, -half.z],
        [half.x, half.y, -half.z],
        [-half.x, half.y, -half.z],
        [-half.x, -half.y, half.z],
        [half.x, -half.y, half.z],
        [half.x, half.y, half.z],
        [-half.x, half.y, half.z],
    ];
    for c in corners {
        let n = Vec3::from_array(c).normalize_or(Vec3::Y);
        verts.push(ForestVertex {
            position: [center.x + c[0], center.y + c[1], center.z + c[2]],
            normal: n.to_array(),
            color: [color[0], color[1], color[2], 1.0],
            uv_kind: [0.5, 0.5, 6.0, sss],
        });
    }
    let faces: [[u32; 3]; 12] = [
        [0, 1, 2],
        [0, 2, 3],
        [4, 6, 5],
        [4, 7, 6],
        [0, 4, 5],
        [0, 5, 1],
        [3, 2, 6],
        [3, 6, 7],
        [1, 5, 6],
        [1, 6, 2],
        [0, 3, 7],
        [0, 7, 4],
    ];
    for f in faces {
        indices.push(base + f[0]);
        indices.push(base + f[1]);
        indices.push(base + f[2]);
    }
}

fn save_png(path: &PathBuf, width: u32, height: u32, rgba: &[u8]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create visual_renders dir");
    }
    let img =
        image::RgbaImage::from_raw(width, height, rgba.to_vec()).expect("valid RgbaImage buffer");
    img.save(path).expect("save rendered PNG");
}

fn readback_texture_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let bytes_per_row = (width * 4).div_ceil(256) * 256;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("visual_readback_staging"),
        size: u64::from(bytes_per_row * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("visual_readback_enc"),
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let data = slice.get_mapped_range().expect("map staging range");
    let mut tight = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height as usize {
        let start = y * bytes_per_row as usize;
        tight.extend_from_slice(&data[start..start + (width as usize) * 4]);
    }
    drop(data);
    staging.unmap();
    tight
}

fn bake_botanical_leaf_omm64() -> SoftwareOmm64 {
    bake_software_omm_64(0.5, |bary| {
        // Serrated leaf silhouette in triangle barycentric space
        let u = bary[1] * 2.0 - 0.5;
        let v = bary[2];
        let lobe = 0.42 * (1.0 - (v - 0.5).abs() * 1.45) + 0.05 * (v * 26.0).sin();
        if (u - 0.25).abs() <= lobe.max(0.08) && v >= 0.04 && v <= 0.94 {
            1.0
        } else {
            0.0
        }
    })
}

#[test]
fn render_arbor_golden_hour_forest_and_save_png() {
    let gpu = WgpuRenderDevice::new_or_fallback();
    let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
        panic!("Metal/GPU device required for visual render test");
    };

    let (hf, river_cfg) = build_watershed_for_visual();
    let genesis = simulate_genesis_epoch(&hf, &river_cfg, &GenesisEpochConfig::default())
        .expect("simulate_genesis_epoch");

    let mut verts: Vec<ForestVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let base_terr = verts.len() as u32;
    for z in 0..64u32 {
        for x in 0..64u32 {
            let p = genesis.height.cell_world_pos(x, z);
            let h = genesis.height.get(x, z).unwrap_or(0.0);
            let wet = f32::from(genesis.river_output.wet_bank_mask.get_u8(x, z)) / 255.0;
            let armor = f32::from(genesis.root_armor_mask.get_u8(x, z)) / 255.0;
            let pond = f32::from(genesis.wetland_pond_mask.get_u8(x, z)) / 255.0;
            let gx0 = genesis.height.get(x.saturating_sub(1), z).unwrap_or(h);
            let gx1 = genesis.height.get((x + 1).min(63), z).unwrap_or(h);
            let gz0 = genesis.height.get(x, z.saturating_sub(1)).unwrap_or(h);
            let gz1 = genesis.height.get(x, (z + 1).min(63)).unwrap_or(h);
            let n = Vec3::new(gx0 - gx1, 2.0, gz0 - gz1).normalize();
            let mut col = [0.24, 0.38, 0.14];
            if armor > 0.2 {
                col = [0.16, 0.42, 0.13];
            }
            if wet > 0.3 || pond > 0.2 {
                col = [0.22, 0.20, 0.14];
            }
            verts.push(ForestVertex {
                position: [p.x, h, p.y],
                normal: n.to_array(),
                color: [col[0], col[1], col[2], 1.0],
                uv_kind: [x as f32 / 64.0, z as f32 / 64.0, 0.0, 0.05],
            });
        }
    }
    for z in 0..63u32 {
        for x in 0..63u32 {
            let i0 = base_terr + z * 64 + x;
            let i1 = i0 + 1;
            let i2 = i0 + 64;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    // River surface strictly where river channel / pond is below terrain banks
    let base_wat = verts.len() as u32;
    for z in 0..64u32 {
        for x in 0..64u32 {
            let p = genesis.height.cell_world_pos(x, z);
            let riv = f32::from(genesis.river_output.river_mask.get_u8(x, z)) / 255.0;
            let wy = genesis.water_surface_y.get(x, z).unwrap_or(0.0);
            let gh = genesis.height.get(x, z).unwrap_or(0.0);
            let in_channel = (riv > 0.15 || p.y.abs() < 3.6) && wy > gh + 0.02;
            let y = if in_channel {
                wy.min(gh + 0.45)
            } else {
                gh - 0.8
            };
            verts.push(ForestVertex {
                position: [p.x, y, p.y],
                normal: [0.0, 1.0, 0.0],
                color: [0.10, 0.34, 0.44, 1.0],
                uv_kind: [x as f32 / 64.0, z as f32 / 64.0, 1.0, 0.25],
            });
        }
    }
    for z in 0..63u32 {
        for x in 0..63u32 {
            let i0 = base_wat + z * 64 + x;
            let i1 = i0 + 1;
            let i2 = i0 + 64;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    for dam in &genesis.felled_dams {
        let mid = (dam.trunk_base_xz + dam.trunk_tip_xz) * 0.5;
        let len = (dam.trunk_tip_xz - dam.trunk_base_xz).length().max(2.5);
        append_box_particle(
            &mut verts,
            &mut indices,
            Vec3::new(mid.x, dam.dam_crest_y.min(2.2), mid.y.clamp(-3.0, 3.0)),
            Vec3::new(0.40, dam.log_radius_m.max(0.28), len * 0.45),
            [0.34, 0.21, 0.12],
            0.0,
        );
    }

    // Place multi-species trees along BOTH dry mossy riverbanks overlooking the stream
    let tree_specs = [
        (
            TreeSpeciesPreset::UrbanStreetOak,
            Vec3::new(-8.0, 0.0, -7.0),
            1.0_f32,
            TreeSeasonState::Summer,
            101u64,
        ),
        (
            TreeSpeciesPreset::JapaneseMaple,
            Vec3::new(-0.5, 0.0, -5.8),
            0.92,
            TreeSeasonState::SpringBlossom,
            202,
        ),
        (
            TreeSpeciesPreset::AlpinePine,
            Vec3::new(7.5, 0.0, -7.5),
            1.0,
            TreeSeasonState::Summer,
            303,
        ),
        (
            TreeSpeciesPreset::WeepingWillow,
            Vec3::new(-10.5, 0.0, 5.2),
            0.92,
            TreeSeasonState::Summer,
            404,
        ),
        (
            TreeSpeciesPreset::JapaneseMaple,
            Vec3::new(5.5, 0.0, 5.6),
            0.86,
            TreeSeasonState::Autumn,
            505,
        ),
        (
            TreeSpeciesPreset::CoastalPalm,
            Vec3::new(-2.2, 0.0, 7.2),
            0.92,
            TreeSeasonState::Summer,
            606,
        ),
    ];
    let stand_inputs: Vec<StandTreeInput> = tree_specs
        .iter()
        .map(|(species, pos, mat, _, _)| StandTreeInput {
            position: *pos,
            crown_radius_m: 3.8 * mat,
            height_m: 10.5 * mat,
            species: *species,
        })
        .collect();
    let envelopes = solve_stand_crown_shyness(&stand_inputs, &StandCompetitionConfig::default());
    let mut env = PlanetEnvelope::default();
    for (idx, (species, pos, mat, season, seed)) in tree_specs.iter().enumerate() {
        let genome = FloraGenome::from_species(*species);
        let gx = ((pos.x + 32.0).clamp(0.0, 63.0)) as u32;
        let gz = ((pos.z + 32.0).clamp(0.0, 63.0)) as u32;
        let ground_y = genesis.height.get(gx, gz).unwrap_or(1.5) - 0.12;
        env.season_phase = match season {
            TreeSeasonState::SpringBlossom => 0.2,
            TreeSeasonState::Summer => 0.45,
            TreeSeasonState::Autumn => 0.72,
            TreeSeasonState::WinterSnow => 0.95,
        };
        let tree = ArborGenerator::generate(&genome, &env, *mat, Some(&envelopes[idx]), *seed);
        let base_pos = Vec3::new(pos.x, ground_y, pos.z);
        append_botanical_surface(
            &mut verts,
            &mut indices,
            &tree.bark_mesh,
            base_pos,
            1.0,
            idx as f32 * 0.6,
            2.0,
            0.0,
            [1.0, 1.0, 1.0],
        );
        let (tint, sss) = match season {
            TreeSeasonState::SpringBlossom => ([1.15, 0.78, 0.95], 0.72),
            TreeSeasonState::Autumn => ([1.25, 0.60, 0.26], 0.68),
            _ => ([0.92, 1.12, 0.80], 0.70),
        };
        let canopy_kind = match species {
            TreeSpeciesPreset::AlpinePine | TreeSpeciesPreset::CoastalPalm => 4.0,
            _ => 3.0,
        };
        append_botanical_surface(
            &mut verts,
            &mut indices,
            &tree.canopy_mesh,
            base_pos,
            1.0,
            idx as f32 * 0.6,
            canopy_kind,
            sss,
            tint,
        );
    }

    // Foreground wildflower meadow along the south bank (visible and elevated above the river)
    for fi in 0..24u32 {
        let fx = -8.5 + (fi as f32 * 0.75) + ((fi * 17) % 5) as f32 * 0.20;
        let fz = 6.2 + ((fi * 23) % 7) as f32 * 0.58;
        let gx = ((fx + 32.0).clamp(0.0, 63.0)) as u32;
        let gz = ((fz + 32.0).clamp(0.0, 63.0)) as u32;
        let fy = genesis.height.get(gx, gz).unwrap_or(2.0) + 0.24;
        let hue = match fi % 3 {
            0 => [0.98, 0.40, 0.68],
            1 => [0.98, 0.86, 0.22],
            _ => [0.64, 0.48, 0.98],
        };
        let (flower, _) = generate_inflorescence_or_fruit(
            Vec3::new(fx, fy, fz),
            Vec3::Y,
            12,
            0.42,
            hue,
            fy - 0.1,
            [fx, fy - 0.2, fz],
            fi as f32 * 0.5,
        );
        append_botanical_surface(
            &mut verts,
            &mut indices,
            &flower,
            Vec3::ZERO,
            1.0,
            0.0,
            5.0,
            0.82,
            [1.0, 1.0, 1.0],
        );
    }
    let fungi = generate_gill_fungus_mesh(0.32, 0.42, 16, 18, [0.85, 0.35, 0.18], 888);
    append_botanical_surface(
        &mut verts,
        &mut indices,
        &fungi,
        Vec3::new(-1.5, genesis.height.get(30, 39).unwrap_or(2.0) + 0.02, 7.0),
        1.0,
        0.0,
        5.0,
        0.35,
        [1.0, 0.94, 0.85],
    );

    let leaves: Vec<GpuContinuumParticle> = (0..110)
        .map(|i| {
            GpuContinuumParticle::new(
                [
                    -9.0 + (i % 16) as f32 * 1.15,
                    4.0 + ((i * 7) % 9) as f32 * 0.72,
                    -6.0 + (i / 16) as f32 * 1.6,
                ],
                [0.6, -0.45, 0.2],
                5.0,
                [0.92, 0.55, 0.22],
                0.10,
            )
        })
        .collect();
    let stepped_leaves =
        step_continuum_particles_cpu(&leaves, &ContinuumEmitterConfig::default(), 0.25, 1.0);
    for p in &stepped_leaves.particles {
        append_box_particle(
            &mut verts,
            &mut indices,
            Vec3::new(p.pos_age[0], p.pos_age[1], p.pos_age[2]),
            Vec3::new(0.09, 0.015, 0.06),
            [p.color_size[0], p.color_size[1], p.color_size[2]],
            0.75,
        );
    }
    let swarm = PollinatorSwarmGpu::spawn_grid(48, [0.0, 4.0, 4.5], 6.5);
    for b in &swarm.boids {
        append_box_particle(
            &mut verts,
            &mut indices,
            Vec3::new(b.pos_age[0], b.pos_age[1], b.pos_age[2]),
            Vec3::splat(0.045),
            [1.0, 0.90, 0.30],
            0.9,
        );
    }

    let width = 1280u32;
    let height = 720u32;
    let eye = Vec3::new(-1.5, 6.2, 17.5);
    let target = Vec3::new(-0.5, 4.8, -2.5);
    let view_proj = perspective_reverse_z_less(
        50.0_f32.to_radians(),
        width as f32 / height as f32,
        0.2,
        200.0,
    ) * look_at_rh(eye, target, Vec3::Y);
    let uniforms = ForestUniforms {
        view_proj: view_proj.to_cols_array_2d(),
        cam_pos: [eye.x, eye.y, eye.z, 1.0],
        sun_dir: [0.55, 0.34, -0.76, 1.0],
        sun_color: [1.35, 1.02, 0.70, 1.0],
    };

    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("forest_showcase_color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("forest_showcase_depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("forest_uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("forest_vbuf"),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("forest_ibuf"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("forest_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("forest_bg"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ubuf.as_entire_binding(),
        }],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("forest_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let sky_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sky_quad_wgsl"),
        source: wgpu::ShaderSource::Wgsl(SKY_QUAD_WGSL.into()),
    });
    let sky_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sky_pipe"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &sky_sm,
            entry_point: Some("vs_sky"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &sky_sm,
            entry_point: Some("fs_sky"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let forest_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("forest_showcase_wgsl"),
        source: wgpu::ShaderSource::Wgsl(FOREST_SHOWCASE_WGSL.into()),
    });
    let forest_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("forest_pipe"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &forest_sm,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<ForestVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 12,
                        shader_location: 1,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 24,
                        shader_location: 2,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 40,
                        shader_location: 3,
                    },
                ],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &forest_sm,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("forest_enc"),
    });
    {
        let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("forest_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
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
        rpass.set_pipeline(&sky_pipe);
        rpass.set_bind_group(0, &bg, &[]);
        rpass.draw(0..3, 0..1);

        rpass.set_pipeline(&forest_pipe);
        rpass.set_bind_group(0, &bg, &[]);
        rpass.set_vertex_buffer(0, vbuf.slice(..));
        rpass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
        rpass.draw_indexed(0..indices.len() as u32, 0, 0..1);
    }
    queue.submit([enc.finish()]);
    let rgba = readback_texture_rgba8(device, queue, &color_tex, width, height);
    let out_path = PathBuf::from(OUT_DIR).join("01_arbor_golden_hour_forest.png");
    save_png(&out_path, width, height, &rgba);

    let green_px = rgba
        .chunks_exact(4)
        .filter(|p| p[1] > p[0] && p[1] > 45)
        .count();
    assert!(
        green_px > 40_000,
        "expected substantial foliage/terrain coverage, got {green_px}"
    );
    println!("Saved {}", out_path.display());
}

fn push_botanical_surface_to_pool(
    pool: &mut PackedClusterPool,
    surf: &BotanicalMeshSurface,
) -> Vec<usize> {
    let mut cluster_ids = Vec::new();
    let mut i = 0usize;
    while i + 2 < surf.indices.len() && cluster_ids.len() < 450 {
        let mut local_verts: Vec<GpuVisBufVertex> = Vec::new();
        let mut local_tris: Vec<[u8; 3]> = Vec::new();
        let mut remap: BTreeMap<u32, u8> = BTreeMap::new();
        while i + 2 < surf.indices.len() && local_tris.len() < 120 && local_verts.len() + 3 <= 250 {
            let tri = [surf.indices[i], surf.indices[i + 1], surf.indices[i + 2]];
            let mut ltri = [0u8; 3];
            for (k, &vi) in tri.iter().enumerate() {
                let next_idx = local_verts.len() as u8;
                let li = *remap.entry(vi).or_insert_with(|| {
                    let p = surf.positions[vi as usize];
                    let n = surf
                        .normals
                        .get(vi as usize)
                        .copied()
                        .unwrap_or([0.0, 1.0, 0.0]);
                    let uv = surf.uvs.get(vi as usize).copied().unwrap_or([0.0, 0.0]);
                    local_verts.push(GpuVisBufVertex {
                        position: p,
                        _pad0: 0.0,
                        normal: n,
                        _pad1: 0.0,
                        uv,
                        _pad2: [0.0; 2],
                    });
                    next_idx
                });
                ltri[k] = li;
            }
            local_tris.push(ltri);
            i += 3;
        }
        if !local_tris.is_empty() {
            let cid = pool
                .push_cluster(
                    &local_verts,
                    &local_tris,
                    ClusterEncodeOptions {
                        profile: ClusterVertexProfile::Full12B,
                        global_grid_snap: None,
                    },
                )
                .expect("push botanical cluster");
            cluster_ids.push(cid);
        }
    }
    cluster_ids
}

#[test]
fn render_nanite_compressed_visbuf_omm_forest_and_save_png() {
    let gpu = WgpuRenderDevice::new_or_fallback();
    let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
        panic!("Metal/GPU device required");
    };

    let mut pool = PackedClusterPool::new();
    let env = PlanetEnvelope::default();
    let oak = ArborGenerator::generate(
        &FloraGenome::from_species(TreeSpeciesPreset::UrbanStreetOak),
        &env,
        1.0,
        None,
        111,
    );
    let pine = ArborGenerator::generate(
        &FloraGenome::from_species(TreeSpeciesPreset::AlpinePine),
        &env,
        1.0,
        None,
        222,
    );
    let maple = ArborGenerator::generate(
        &FloraGenome::from_species(TreeSpeciesPreset::JapaneseMaple),
        &env,
        0.95,
        None,
        333,
    );

    let oak_bark = push_botanical_surface_to_pool(&mut pool, &oak.bark_mesh);
    let oak_leaf = push_botanical_surface_to_pool(&mut pool, &oak.canopy_mesh);
    let pine_bark = push_botanical_surface_to_pool(&mut pool, &pine.bark_mesh);
    let pine_leaf = push_botanical_surface_to_pool(&mut pool, &pine.canopy_mesh);
    let maple_bark = push_botanical_surface_to_pool(&mut pool, &maple.bark_mesh);
    let maple_leaf = push_botanical_surface_to_pool(&mut pool, &maple.canopy_mesh);

    // Finely subdivided ground slab (14x14) so triangles stay inside SW raster bounds
    let mut ground_verts = Vec::new();
    let mut ground_tris = Vec::new();
    let gn = 14u32;
    for gz in 0..=gn {
        for gx in 0..=gn {
            ground_verts.push(GpuVisBufVertex {
                position: [-28.0 + gx as f32 * 4.0, 0.0, -28.0 + gz as f32 * 4.0],
                _pad0: 0.0,
                normal: [0.0, 1.0, 0.0],
                _pad1: 0.0,
                uv: [gx as f32 / gn as f32, gz as f32 / gn as f32],
                _pad2: [0.0; 2],
            });
        }
    }
    for gz in 0..gn {
        for gx in 0..gn {
            let i0 = (gz * (gn + 1) + gx) as u8;
            let i1 = i0 + 1;
            let i2 = i0 + (gn + 1) as u8;
            let i3 = i2 + 1;
            ground_tris.push([i0, i2, i1]);
            ground_tris.push([i1, i2, i3]);
        }
    }
    let mut ground_clusters = Vec::new();
    for chunk in ground_tris.chunks(120) {
        ground_clusters.push(
            pool.push_cluster(
                &ground_verts,
                chunk,
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::Full12B,
                    global_grid_snap: None,
                },
            )
            .expect("ground cluster"),
        );
    }

    let instances = vec![
        GpuVisBufInstance {
            model: Mat4::from_translation(Vec3::new(-4.5, 0.0, -2.0)).to_cols_array_2d(),
            albedo_roughness: [0.24, 0.16, 0.10, 0.88],
            emissive_metallic: [0.0; 4],
            material_params: [0, MAT_BOTANICAL_BARK, 0, 0],
        },
        GpuVisBufInstance {
            model: Mat4::from_translation(Vec3::new(-4.5, 0.0, -2.0)).to_cols_array_2d(),
            albedo_roughness: [0.18, 0.44, 0.12, 0.42],
            emissive_metallic: [0.0; 4],
            material_params: [0, MAT_BOTANICAL_FOLIAGE, 0, 0],
        },
        GpuVisBufInstance {
            model: Mat4::from_translation(Vec3::new(4.2, 0.0, -3.5)).to_cols_array_2d(),
            albedo_roughness: [0.20, 0.14, 0.09, 0.90],
            emissive_metallic: [0.0; 4],
            material_params: [0, MAT_BOTANICAL_BARK, 0, 0],
        },
        GpuVisBufInstance {
            model: Mat4::from_translation(Vec3::new(4.2, 0.0, -3.5)).to_cols_array_2d(),
            albedo_roughness: [0.10, 0.32, 0.14, 0.48],
            emissive_metallic: [0.0; 4],
            material_params: [0, MAT_BOTANICAL_FOLIAGE, 0, 0],
        },
        GpuVisBufInstance {
            model: Mat4::from_translation(Vec3::new(0.2, 0.0, 2.5)).to_cols_array_2d(),
            albedo_roughness: [0.28, 0.20, 0.15, 0.86],
            emissive_metallic: [0.0; 4],
            material_params: [0, MAT_BOTANICAL_BARK, 0, 0],
        },
        GpuVisBufInstance {
            model: Mat4::from_translation(Vec3::new(0.2, 0.0, 2.5)).to_cols_array_2d(),
            albedo_roughness: [0.85, 0.32, 0.46, 0.38],
            emissive_metallic: [0.0; 4],
            material_params: [0, MAT_BOTANICAL_FOLIAGE, 0, 0],
        },
        GpuVisBufInstance {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            albedo_roughness: [0.13, 0.26, 0.10, 0.82],
            emissive_metallic: [0.0; 4],
            material_params: [0, MAT_WATERFRONT, 0, 0],
        },
    ];

    let leaf_omm = bake_botanical_leaf_omm64();
    let mut work_items = Vec::new();
    for cid in oak_bark {
        work_items.push(GpuCompressedClusterWorkItem::new(0, cid as u32));
    }
    for cid in oak_leaf {
        work_items
            .push(GpuCompressedClusterWorkItem::new(1, cid as u32).with_software_omm(leaf_omm));
    }
    for cid in pine_bark {
        work_items.push(GpuCompressedClusterWorkItem::new(2, cid as u32));
    }
    for cid in pine_leaf {
        work_items
            .push(GpuCompressedClusterWorkItem::new(3, cid as u32).with_software_omm(leaf_omm));
    }
    for cid in maple_bark {
        work_items.push(GpuCompressedClusterWorkItem::new(4, cid as u32));
    }
    for cid in maple_leaf {
        work_items
            .push(GpuCompressedClusterWorkItem::new(5, cid as u32).with_software_omm(leaf_omm));
    }
    work_items.truncate(2040);
    for cid in ground_clusters {
        work_items.push(GpuCompressedClusterWorkItem::new(6, cid as u32));
    }

    let width = 1280u32;
    let height = 720u32;
    let eye = Vec3::new(0.0, 5.5, 22.0);
    let target = Vec3::new(0.0, 4.2, 0.0);
    let view_proj = perspective_reverse_z_less(
        48.0_f32.to_radians(),
        width as f32 / height as f32,
        0.2,
        250.0,
    ) * look_at_rh(eye, target, Vec3::Y);

    let raster_cfg = SwRasterConfig {
        max_sw_raster_extent_px: 120.0,
        ..SwRasterConfig::default()
    };
    let shade_cfg = CompressedVisBufShadeConfig {
        camera_pos: eye,
        exposure: 1.45,
        sun_dir: Vec3::new(0.45, 0.30, -0.84).normalize(),
        sun_color: Vec3::new(1.0, 0.80, 0.56),
        sun_intensity: 5.0,
        haze_density: 0.006,
        sky_zenith: Vec3::new(0.08, 0.22, 0.55),
        sky_horizon: Vec3::new(0.84, 0.58, 0.36),
        time_sec: 2.0,
    };
    let lights = vec![
        GpuCityLight::new([-2.0, 3.5, 1.5], 9.0, [1.0, 0.68, 0.25], 24.0),
        GpuCityLight::new([2.5, 4.0, 0.5], 9.0, [0.45, 0.95, 0.55], 18.0),
    ];

    let pipeline = HardwareCompressedVisBufPipeline::new(device);
    let out = pipeline
        .execute(
            device,
            queue,
            width,
            height,
            view_proj,
            &raster_cfg,
            &shade_cfg,
            &pool,
            &work_items,
            &instances,
            &lights,
        )
        .expect("execute HardwareCompressedVisBufPipeline");

    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for &px in &out.rgba8 {
        rgba.push((px & 0xFF) as u8);
        rgba.push(((px >> 8) & 0xFF) as u8);
        rgba.push(((px >> 16) & 0xFF) as u8);
        rgba.push(255);
    }
    let out_path = PathBuf::from(OUT_DIR).join("02_nanite_compressed_visbuf_omm.png");
    save_png(&out_path, width, height, &rgba);
    assert!(
        out.covered_pixel_count() > 25_000,
        "expected substantial VisBuf coverage, got {}",
        out.covered_pixel_count()
    );
    println!(
        "Saved {} (covered={} px, ratio={:.2}x)",
        out_path.display(),
        out.covered_pixel_count(),
        out.vram_stats.compression_ratio
    );
}

#[test]
fn render_arbor_diagnostics_quad_and_save_png() {
    let gpu = WgpuRenderDevice::new_or_fallback();
    assert!(gpu.device().is_some(), "Metal/GPU device required");

    let width = 1280u32;
    let height = 720u32;
    let qw = 640u32;
    let qh = 360u32;
    let mut canvas = vec![20u8; (width * height * 4) as usize];

    let set_px = |buf: &mut [u8], x: u32, y: u32, rgb: [u8; 3]| {
        if x < width && y < height {
            let i = ((y * width + x) * 4) as usize;
            buf[i] = rgb[0];
            buf[i + 1] = rgb[1];
            buf[i + 2] = rgb[2];
            buf[i + 3] = 255;
        }
    };

    // Quadrant 1 (Top-Left): Genesis Epoch Hydrology + Log Dam + Crown Shyness Map
    let (hf, river_cfg) = build_watershed_for_visual();
    let genesis =
        simulate_genesis_epoch(&hf, &river_cfg, &GenesisEpochConfig::default()).expect("genesis");
    for py in 0..qh {
        for px in 0..qw {
            let gx = (px * 64) / qw;
            let gz = (py * 64) / qh;
            let h = genesis.height.get(gx, gz).unwrap_or(0.0);
            let pond = f32::from(genesis.wetland_pond_mask.get_u8(gx, gz)) / 255.0;
            let riv = f32::from(genesis.river_output.river_mask.get_u8(gx, gz)) / 255.0;
            let armor = f32::from(genesis.root_armor_mask.get_u8(gx, gz)) / 255.0;
            let world_p = genesis.height.cell_world_pos(gx, gz);
            let mut rgb = [
                (48.0 + h * 16.0).clamp(0.0, 215.0) as u8,
                (70.0 + h * 18.0 + armor * 90.0).clamp(0.0, 240.0) as u8,
                (38.0 + h * 10.0).clamp(0.0, 175.0) as u8,
            ];
            if riv > 0.15 || (pond > 0.25 && world_p.y.abs() < 6.0) {
                rgb = [32, 136, 218];
            }
            for t in &genesis.trees {
                let dx = world_p.x - t.position.x;
                let dz = world_p.y - t.position.z;
                let dist = (dx * dx + dz * dz).sqrt();
                if (dist - t.crown_radius_m).abs() < 0.45 {
                    rgb = [140, 245, 110];
                } else if dist < 0.55 {
                    rgb = [165, 95, 50];
                }
            }
            set_px(&mut canvas, px, py, rgb);
        }
    }

    // Quadrant 2 (Top-Right): Live Metal LbmWindCascadeGpu PAD Wake + Scent Plume
    let mut lbm = LbmWindCascadeGpu::new(1.0, [4.5, 0.0, 0.6]);
    lbm.inject_pad_sphere(0, [22.0, 10.0, 32.0], 7.5, 1.8);
    lbm.inject_pad_sphere(0, [38.0, 12.0, 24.0], 6.5, 1.5);
    lbm.inject_floral_scent(0, [20.0, 8.0, 32.0], 5.5, 1.2);
    for _ in 0..8 {
        let _ = lbm
            .step_gpu_tier(Some(&gpu), 0, 0.04, true)
            .expect("lbm step_gpu_tier");
    }
    for py in 0..qh {
        for px in 0..qw {
            let wx = (px as f32 / qw as f32) * 63.0;
            let wz = (py as f32 / qh as f32) * 63.0;
            let u = lbm.sample_wind([wx, 10.0, wz]);
            let speed = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
            let curl = lbm.sample_vorticity([wx, 10.0, wz]);
            let scent = lbm.sample_scent([wx, 8.0, wz]);
            let r = (curl * 420.0 + scent * 180.0).clamp(0.0, 255.0) as u8;
            let g = (speed * 38.0 + scent * 140.0).clamp(0.0, 255.0) as u8;
            let b = (220.0 - speed * 25.0).clamp(20.0, 235.0) as u8;
            set_px(&mut canvas, qw + px, py, [r, g, b]);
        }
    }

    // Quadrant 3 (Bottom-Left): BakedOctahedralImpostorSheet (Left) vs LightFieldKan2KiB (Right)
    let oak = ArborGenerator::generate(
        &FloraGenome::from_species(TreeSpeciesPreset::UrbanStreetOak),
        &PlanetEnvelope::default(),
        1.0,
        None,
        42,
    );
    let qem_tris: Vec<[u32; 3]> = oak
        .canopy_mesh
        .indices
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let surf_in = BotanicalSurfaceInput {
        mesh: QemIndexedMesh {
            positions: oak
                .canopy_mesh
                .positions
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect(),
            normals: oak
                .canopy_mesh
                .normals
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect(),
            uvs: oak.canopy_mesh.uvs.clone(),
            indices: oak.canopy_mesh.indices.clone(),
            material_slots: vec![0; qem_tris.len()],
        },
        vertex_colors_rgba: oak
            .canopy_mesh
            .colors
            .iter()
            .map(|c| {
                [
                    (c[0] * 255.0).clamp(0.0, 255.0) as u8,
                    (c[1] * 255.0).clamp(0.0, 255.0) as u8,
                    (c[2] * 255.0).clamp(0.0, 255.0) as u8,
                    255,
                ]
            })
            .collect(),
        vertex_roughness: vec![0.45; oak.canopy_mesh.positions.len()],
        vertex_translucency: vec![0.75; oak.canopy_mesh.positions.len()],
        leaf_card_textures: BTreeMap::new(),
        alpha_mask_cutoff: 0.35,
    };
    let sheet = bake_botanical_octahedral_impostor_sheet(
        &surf_in,
        8,
        24,
        OctahedralProjectionMode::UpperHemisphere,
    );
    let kan = distill_light_field_kan_from_sheet(&sheet, 48);
    let sun = Vec3::new(0.45, 0.72, 0.52).normalize();
    for py in 0..qh {
        for px in 0..qw {
            let u = (px % (qw / 2)) as f32 / (qw / 2) as f32;
            let v = py as f32 / qh as f32;
            let rx = (u - 0.5) * 2.0;
            let ry = (0.5 - v) * 2.0;
            let r2 = rx * rx + ry * ry;
            let rgb = if r2 > 0.92 {
                [28, 42, 68]
            } else {
                let rz = (1.0 - r2).max(0.01).sqrt();
                let view_dir = Vec3::new(rx, ry, rz).normalize();
                if px < qw / 2 {
                    let s = sheet.sample_blended_texel(view_dir, [u, v]);
                    let ndl = s.world_normal.dot(sun).max(0.0) + 0.55;
                    [
                        (f32::from(s.albedo_rgba[0]) * ndl * 1.45).clamp(0.0, 255.0) as u8,
                        (f32::from(s.albedo_rgba[1]) * ndl * 1.45).clamp(0.0, 255.0) as u8,
                        (f32::from(s.albedo_rgba[2]) * ndl * 1.45).clamp(0.0, 255.0) as u8,
                    ]
                } else {
                    let p = kan.evaluate(view_dir, sun);
                    let ndl = p.normal.dot(sun).max(0.0) + 0.55 + p.backlit_sss * 0.85;
                    [
                        (p.albedo[0] * ndl * 1.45 * 255.0).clamp(0.0, 255.0) as u8,
                        (p.albedo[1] * ndl * 1.45 * 255.0).clamp(0.0, 255.0) as u8,
                        (p.albedo[2] * ndl * 1.45 * 255.0).clamp(0.0, 255.0) as u8,
                    ]
                }
            };
            set_px(&mut canvas, px, qh + py, rgb);
        }
    }

    // Quadrant 4 (Bottom-Right): Real Loop-Blinn Leaf Software-OMM 64-Micro-Tri Bitmask
    let leaf_omm = bake_botanical_leaf_omm64();
    for py in 0..qh {
        for px in 0..qw {
            let u = px as f32 / qw as f32;
            let v = py as f32 / qh as f32;
            let rgb = if u + v <= 1.0 {
                let w = 1.0 - u - v;
                let idx = bary_to_microtri_index_cpu([w, u, v]);
                if leaf_omm.is_opaque(idx) {
                    [58, 195, 92]
                } else {
                    [195, 58, 52]
                }
            } else {
                [26, 30, 38]
            };
            set_px(&mut canvas, qw + px, qh + py, rgb);
        }
    }

    for x in 0..width {
        set_px(&mut canvas, x, qh, [255, 255, 255]);
    }
    for y in 0..height {
        set_px(&mut canvas, qw, y, [255, 255, 255]);
    }

    let out_path = PathBuf::from(OUT_DIR).join("03_arbor_diagnostics_quad.png");
    save_png(&out_path, width, height, &canvas);
    println!("Saved {}", out_path.display());
}
