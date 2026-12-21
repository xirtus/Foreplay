// SPDX-License-Identifier: MPL-2.0
//! Tessera T-A blocking-slice proof: **GPU-resident compressed-visibility output texture**.
//!
//! This binary is NOT the main editor/player view and its PNGs are NOT a live-view receipt.
//! It is the runnable proof for the blocking piece of T-A described in
//! `docs/design/continuum-tessera-next-wave-brief.md` §1:
//!
//! * one real, authored static GLB mesh (default: the shipped beech-2 tree) is chunked into
//!   attribute-bearing `PackedClusterPool` clusters (`push_cluster`);
//! * a single `HardwareCompressedVisBufRenderer` is built once (pipelines, compressed geometry,
//!   uniforms, bind groups, shareable output texture, composite pipeline);
//! * warm frames are rendered with **no resource creation, no staging buffer and no CPU
//!   readback**: only `queue.write_buffer` uniform updates, the four existing compute passes and
//!   a GPU-side `copy_buffer_to_texture` into the `Rgba8Unorm` output texture;
//! * a verification snapshot (explicitly NOT the draw path) reads that texture back and the
//!   result is saved as `visbuf_frame.png`;
//! * the same output texture is composited by a fullscreen triangle into a separate
//!   `Rgba8Unorm` view (`render_and_composite`) and that view is read back as
//!   `composite_view.png` and asserted byte-equal to the visbuf frame;
//! * the old uncompressed `UnifiedSceneRenderer` draws the same world-space mesh from the same
//!   camera as the `legacy_control.png` control, and coverage / depth agreement is recorded.
//!
//! It does NOT prove: a main-view presentation path, the 1M-triangle DAG gate, cluster DAG or
//! streaming, GPU culling, HW rasterization of `mode = 2` (near-plane / oversized) triangles, a
//! second backend, textured materials, or frame-time parity. See the receipt's `limitations`.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin tessera_gpu_first_slice -- \
//!       --out docs/design/tessera-gpu-first-slice-v1 [--mesh <glb>] [--width 1024] [--height 576]

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_assets::glb::{GlbPrimitiveMode, load_glb_or_gltf_bytes};
use foreplay_render::gpu_visbuf_3dgs_sr::{GpuVisBufInstance, GpuVisBufVertex};
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, MAX_CODEC_CLUSTER_TRIS, MAX_CODEC_CLUSTER_VERTS,
    PackedClusterPool,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufShadeConfig, GpuCityLight, GpuCompressedClusterWorkItem,
    HardwareCompressedVisBufRenderer, MAT_BOTANICAL_BARK, MAT_BOTANICAL_FOLIAGE, MAT_DEFAULT,
    MAX_COMPRESSED_WORK_ITEMS,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, HardwareDrawItem3D, HardwareVertex3D, PerspectiveCamera3D,
    PmremCubemap, UnifiedPipelineConfig, UnifiedRenderFrameInput, UnifiedSceneRenderer,
    WgpuRenderDevice,
};
use image::RgbaImage;
use serde_json::json;
use sha2::{Digest, Sha256};

const USAGE: &str = "\
tessera_gpu_first_slice — Tessera T-A blocking-slice proof (GPU-resident visbuf texture)

USAGE:
    cargo run -p foreplay-player --bin tessera_gpu_first_slice -- --out <dir> \
        [--mesh <glb>] [--width <px>] [--height <px>] [--warmup-frames <n>]

  --out <dir>            Output directory (created if missing). Required.
  --mesh <glb>           Authored static GLB to load (default: shipped rainline beech-2.glb)
  --width <px>           Frame width; must be a multiple of 64 (default 1024)
  --height <px>          Frame height (default 576)
  --warmup-frames <n>    GPU-only frames submitted before the verification snapshot (default 4)
";

const DEFAULT_MESH_REL: &str = "src/bin/rainline/data/beech-2.glb";

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    mesh: Option<PathBuf>,
    width: u32,
    height: u32,
    warmup_frames: u32,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut mesh = None;
        let mut width = 1024u32;
        let mut height = 576u32;
        let mut warmup_frames = 4u32;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    std::process::exit(0);
                }
                "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?)),
                "--mesh" => mesh = Some(PathBuf::from(args.next().ok_or("--mesh needs a path")?)),
                "--width" => {
                    width = args
                        .next()
                        .ok_or("--width needs a number")?
                        .parse()
                        .map_err(|_| "--width must be a positive integer")?;
                }
                "--height" => {
                    height = args
                        .next()
                        .ok_or("--height needs a number")?
                        .parse()
                        .map_err(|_| "--height must be a positive integer")?;
                }
                "--warmup-frames" => {
                    warmup_frames = args
                        .next()
                        .ok_or("--warmup-frames needs a number")?
                        .parse()
                        .map_err(|_| "--warmup-frames must be a positive integer")?;
                }
                other => return Err(format!("unknown argument '{other}'\n{USAGE}")),
            }
        }
        let out = out.ok_or("--out <dir> is required")?;
        if width == 0 || height == 0 {
            return Err("width and height must be positive".into());
        }
        if width % 64 != 0 {
            return Err(format!(
                "width {width} must be a multiple of 64 (width*4 must be 256-byte row aligned)"
            ));
        }
        Ok(Self {
            out,
            mesh,
            width,
            height,
            warmup_frames: warmup_frames.max(1),
        })
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn sha256_file(path: &Path) -> Result<String, Box<dyn Error>> {
    Ok(sha256_hex(&fs::read(path)?))
}

struct Prim {
    material_name: Option<String>,
    verts: Vec<GpuVisBufVertex>,
    tris: Vec<[u32; 3]>,
}

struct MeshSummary {
    file_sha256: String,
    nodes_with_mesh: usize,
    primitives_total: usize,
    primitives_non_triangle: usize,
    triangles: usize,
    vertices: usize,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    material_names: Vec<String>,
}

fn load_primitives(path: &Path) -> Result<(Vec<Prim>, MeshSummary), Box<dyn Error>> {
    let raw = fs::read(path)?;
    let file_sha256 = sha256_hex(&raw);
    let asset = load_glb_or_gltf_bytes(&raw)?;
    let world = asset.compute_node_world_matrices();
    let mut prims = Vec::new();
    let mut nodes_with_mesh = 0usize;
    let mut primitives_total = 0usize;
    let mut primitives_non_triangle = 0usize;
    let mut triangles = 0usize;
    let mut vertices = 0usize;
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let mut material_names: Vec<String> = Vec::new();

    for node in &asset.nodes {
        let Some(mesh_index) = node.mesh_index else {
            continue;
        };
        let Some(mesh) = asset.meshes.get(mesh_index) else {
            continue;
        };
        nodes_with_mesh += 1;
        let transform = world[node.index];
        let normal_matrix = transform.inverse().transpose();
        for prim in &mesh.primitives {
            primitives_total += 1;
            if prim.mode != GlbPrimitiveMode::Triangles {
                primitives_non_triangle += 1;
                continue;
            }
            if prim.positions.is_empty() {
                continue;
            }
            let n = prim.positions.len();
            let mut verts = Vec::with_capacity(n);
            for i in 0..n {
                let p = transform.transform_point3(Vec3::from(prim.positions[i]));
                if !p.is_finite() || p.x.abs() > 1.0e6 || p.y.abs() > 1.0e6 || p.z.abs() > 1.0e6 {
                    return Err("non-finite or absurdly distant GLB vertex".into());
                }
                min = min.min(p);
                max = max.max(p);
                let normal_src = prim.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let normal = normal_matrix
                    .transform_vector3(Vec3::from(normal_src))
                    .normalize_or_zero();
                let normal = if normal.length_squared() > 0.5 {
                    normal
                } else {
                    Vec3::Y
                };
                let uv = prim.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
                verts.push(GpuVisBufVertex::new(
                    p.to_array(),
                    normal.to_array(),
                    uv,
                ));
            }
            let mut tris: Vec<[u32; 3]> = Vec::new();
            match &prim.indices {
                Some(indices) => {
                    for chunk in indices.chunks_exact(3) {
                        if chunk.iter().all(|&i| (i as usize) < n) {
                            tris.push([chunk[0], chunk[1], chunk[2]]);
                        }
                    }
                }
                None => {
                    for i in (0..n).step_by(3) {
                        if i + 2 < n {
                            tris.push([i as u32, i as u32 + 1, i as u32 + 2]);
                        }
                    }
                }
            }
            if tris.is_empty() {
                continue;
            }
            let material_name = prim
                .material_index
                .and_then(|i| asset.materials.get(i))
                .and_then(|m| m.name.clone());
            if let Some(name) = &material_name {
                if !material_names.contains(name) {
                    material_names.push(name.clone());
                }
            }
            triangles += tris.len();
            vertices += verts.len();
            prims.push(Prim {
                material_name,
                verts,
                tris,
            });
        }
    }

    if prims.is_empty() {
        return Err("GLB contained no triangle primitives".into());
    }
    Ok((
        prims,
        MeshSummary {
            file_sha256,
            nodes_with_mesh,
            primitives_total,
            primitives_non_triangle,
            triangles,
            vertices,
            bounds_min: min.to_array(),
            bounds_max: max.to_array(),
            material_names,
        },
    ))
}

fn material_id_for(name: &Option<String>) -> u32 {
    let n = name.as_deref().unwrap_or("").to_ascii_lowercase();
    if n.contains("leaf") || n.contains("leaves") || n.contains("foliage") {
        MAT_BOTANICAL_FOLIAGE
    } else if n.contains("bark") || n.contains("trunk") || n.contains("branch") {
        MAT_BOTANICAL_BARK
    } else {
        MAT_DEFAULT
    }
}

/// Chunk one primitive's triangle list into `PackedClusterPool` clusters.
///
/// Each cluster holds at most `MAX_CODEC_CLUSTER_TRIS` (128) triangles and at most
/// `MAX_CODEC_CLUSTER_VERTS` (256) unique vertices; vertices are duplicated across cluster
/// boundaries. Every cluster becomes one `GpuCompressedClusterWorkItem` bound to instance 0 and
/// carrying a constant material override for the primitive's material.
fn push_primitive_clusters(
    pool: &mut PackedClusterPool,
    prim: &Prim,
    material_id: u32,
    work_items: &mut Vec<GpuCompressedClusterWorkItem>,
) -> Result<(), Box<dyn Error>> {
    let mut local_map: HashMap<u32, u8> = HashMap::new();
    let mut local_verts: Vec<GpuVisBufVertex> = Vec::new();
    let mut local_tris: Vec<[u8; 3]> = Vec::new();

    let flush = |pool: &mut PackedClusterPool,
                 local_verts: &mut Vec<GpuVisBufVertex>,
                 local_tris: &mut Vec<[u8; 3]>,
                 local_map: &mut HashMap<u32, u8>,
                 work_items: &mut Vec<GpuCompressedClusterWorkItem>|
     -> Result<(), Box<dyn Error>> {
        let cid = pool.push_cluster(
            local_verts,
            local_tris,
            ClusterEncodeOptions {
                profile: ClusterVertexProfile::Full12B,
                global_grid_snap: None,
            },
        )?;
        work_items.push(
            GpuCompressedClusterWorkItem::new(0, cid as u32).with_const_material(material_id),
        );
        local_map.clear();
        local_verts.clear();
        local_tris.clear();
        Ok(())
    };

    for tri in &prim.tris {
        let mut new_unique = 0usize;
        for &vi in tri {
            if (!local_map.contains_key(&vi)) && (vi as usize) < prim.verts.len() {
                new_unique += 1;
            }
        }
        if !local_tris.is_empty()
            && (local_tris.len() >= MAX_CODEC_CLUSTER_TRIS as usize
                || local_verts.len() + new_unique > MAX_CODEC_CLUSTER_VERTS)
        {
            flush(
                pool,
                &mut local_verts,
                &mut local_tris,
                &mut local_map,
                work_items,
            )?;
        }
        let mut lt = [0u8; 3];
        for (k, &vi) in tri.iter().enumerate() {
            let li = if let Some(&existing) = local_map.get(&vi) {
                existing
            } else {
                let idx = local_verts.len();
                if idx >= MAX_CODEC_CLUSTER_VERTS {
                    return Err("cluster vertex overflow while chunking primitive".into());
                }
                local_verts.push(prim.verts[vi as usize]);
                local_map.insert(vi, idx as u8);
                idx as u8
            };
            lt[k] = li;
        }
        local_tris.push(lt);
    }
    if !local_tris.is_empty() {
        flush(
            pool,
            &mut local_verts,
            &mut local_tris,
            &mut local_map,
            work_items,
        )?;
    }
    Ok(())
}

fn control_config() -> UnifiedPipelineConfig {
    let mut cfg = UnifiedPipelineConfig::default();
    cfg.scene.gi = GiEnvironment::minimal_ambient([0.05, 0.06, 0.075], 0.18);
    cfg.scene.gi.sky_pmrem = PmremCubemap::from_box_room([[0.0; 3]; 6], 16, 5);
    cfg.scene.clear_color = [0.0, 0.0, 0.0, 1.0];
    cfg.scene.shadow.layer_resolution = 512;
    cfg.enable_ssgi = false;
    cfg.enable_ssr = false;
    cfg.enable_sss = false;
    cfg.enable_volumetric_fog = false;
    cfg.enable_decals = false;
    cfg.enable_taa = false;
    cfg
}

fn read_texture_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let bytes_per_row = width * 4;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tessera_gpu_first_slice_composite_staging"),
        size: (bytes_per_row as u64) * (height as u64),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tessera_gpu_first_slice_composite_readback"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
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
    queue.submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    let data = slice.get_mapped_range()?.to_vec();
    staging.unmap();
    Ok(data)
}

fn main() {
    if let Err(error) = run() {
        eprintln!("tessera_gpu_first_slice: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;

    let mesh_path = args.mesh.clone().unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(DEFAULT_MESH_REL)
            .to_path_buf()
    });
    let (prims, mesh) = load_primitives(&mesh_path)?;
    let (width, height) = (args.width, args.height);

    let bmin = Vec3::from(mesh.bounds_min);
    let bmax = Vec3::from(mesh.bounds_max);
    let center = (bmin + bmax) * 0.5;
    let radius = ((bmax - bmin).length() * 0.5).max(1e-3);
    let fov_deg = 40.0_f32;
    let aspect = width as f32 / height as f32;
    let dir = Vec3::new(0.72, 0.16, 1.0).normalize();
    let distance = radius / (fov_deg.to_radians() * 0.5).sin() * 1.12;
    let eye = center + dir * distance;
    let mut cam = PerspectiveCamera3D::new(eye, fov_deg, aspect);
    cam.near = (distance - radius * 1.3).max(0.05);
    cam.far = distance + radius * 2.5;
    cam.look_at(center, Vec3::Y);
    let view_proj = cam.view_projection_matrix();

    // --- Build attribute-bearing compressed clusters + work items. ---
    let mut pool = PackedClusterPool::new();
    let mut work_items: Vec<GpuCompressedClusterWorkItem> = Vec::new();
    for prim in &prims {
        let material_id = material_id_for(&prim.material_name);
        push_primitive_clusters(&mut pool, prim, material_id, &mut work_items)?;
    }
    if work_items.len() > MAX_COMPRESSED_WORK_ITEMS {
        return Err(format!(
            "{} clusters exceeds MAX_COMPRESSED_WORK_ITEMS={MAX_COMPRESSED_WORK_ITEMS}",
            work_items.len()
        )
        .into());
    }
    let max_tris_per_cluster = pool
        .headers
        .iter()
        .map(|h| h.triangle_count() as usize)
        .max()
        .unwrap_or(0);
    let instances = vec![GpuVisBufInstance {
        model: Mat4::IDENTITY.to_cols_array_2d(),
        albedo_roughness: [0.42, 0.36, 0.30, 0.78],
        emissive_metallic: [0.0; 4],
        material_params: [0, MAT_DEFAULT, 0, 0],
    }];

    let raster_cfg = SwRasterConfig {
        max_sw_raster_extent_px: 120.0,
        ..SwRasterConfig::default()
    };
    let shade_cfg = CompressedVisBufShadeConfig {
        camera_pos: eye,
        exposure: 1.35,
        sun_dir: Vec3::new(0.42, 0.34, -0.84).normalize(),
        sun_color: Vec3::new(1.0, 0.84, 0.62),
        sun_intensity: 4.2,
        haze_density: 0.003,
        sky_zenith: Vec3::new(0.08, 0.21, 0.55),
        sky_horizon: Vec3::new(0.78, 0.55, 0.38),
        time_sec: 1.0,
    };
    let lights = vec![
        GpuCityLight::new(
            [center.x - radius * 0.6, center.y + radius * 0.35, center.z + radius * 0.8],
            radius * 1.2,
            [1.0, 0.72, 0.36],
            18.0,
        ),
    ];

    // --- Adapter truth. ---
    let device = WgpuRenderDevice::new_or_fallback();
    let adapter_info = device
        .adapter()
        .map(|a| a.get_info())
        .ok_or("no wgpu adapter available")?;
    let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
        return Err("no live wgpu device/queue available".into());
    };
    if adapter_info.device_type == wgpu::DeviceType::Cpu {
        return Err(
            "adapter is DeviceType::Cpu (software fallback); the proof requires a hardware adapter"
                .into(),
        );
    }
    let adapter_json = json!({
        "name": adapter_info.name,
        "backend": format!("{:?}", adapter_info.backend),
        "device_type": format!("{:?}", adapter_info.device_type),
        "driver": adapter_info.driver,
        "driver_info": adapter_info.driver_info,
        "device": adapter_info.device,
        "vendor": adapter_info.vendor,
        "is_hardware_accelerated_report": device.is_hardware_accelerated(),
        "adapter_summary": device.adapter_summary(),
    });

    // --- One persistent renderer. ---
    let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let renderer = HardwareCompressedVisBufRenderer::new(
        wgpu_device,
        width,
        height,
        &pool,
        &work_items,
        &instances,
    )?;
    let create_err = pollster::block_on(scope.pop());
    if let Some(e) = &create_err {
        return Err(format!("wgpu validation error creating GPU renderer: {e}").into());
    }

    let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut submit_ms: Vec<f64> = Vec::with_capacity(args.warmup_frames as usize);
    for _ in 0..args.warmup_frames {
        let t0 = Instant::now();
        renderer.render(
            wgpu_device,
            queue,
            view_proj,
            &raster_cfg,
            &shade_cfg,
            &lights,
        );
        submit_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let render_err = pollster::block_on(scope.pop());
    if let Some(e) = &render_err {
        return Err(format!("wgpu validation error during GPU-only render: {e}").into());
    }

    // --- Verification-only snapshot of the GPU-resident output texture. ---
    let snapshot = renderer.read_back_frame(wgpu_device, queue)?;
    let vis_covered = snapshot.covered_pixel_count();
    if vis_covered == 0 {
        return Err("visibility output texture has zero covered pixels".into());
    }
    let vis_rgba = snapshot.to_rgba8_bytes();

    // --- GPU-only composite into a separate non-sRGB view, then read that view back. ---
    let composite_target = wgpu_device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tessera_gpu_first_slice_composite_view"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let composite_view = composite_target.create_view(&wgpu::TextureViewDescriptor::default());
    renderer.render_and_composite(
        wgpu_device,
        queue,
        &composite_view,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        &lights,
    );
    let composite_rgba = read_texture_rgba8(wgpu_device, queue, &composite_target, width, height)?;
    if composite_rgba != vis_rgba {
        return Err("composited view differs from the visbuf output texture".into());
    }

    // --- Save the visbuf frame, the composited view, and the depth visualisation. ---
    let visbuf_png = args.out.join("visbuf_frame.png");
    let composite_png = args.out.join("composite_view.png");
    RgbaImage::from_raw(width, height, vis_rgba.clone())
        .ok_or("unexpected visbuf RGBA byte count")?
        .save(&visbuf_png)?;
    RgbaImage::from_raw(width, height, composite_rgba)
        .ok_or("unexpected composite RGBA byte count")?
        .save(&composite_png)?;

    let mut depth_png_bytes = vec![0u8; (width * height * 4) as usize];
    for (i, &bits) in snapshot.depth_bits.iter().enumerate() {
        let (r, g, b) = if bits == 0 {
            (0u8, 0u8, 0u8)
        } else {
            let ndc = 1.0 - f32::from_bits(bits);
            let t = ndc.clamp(0.0, 1.0);
            let v = (30.0 + 225.0 * (1.0 - t)).round() as u8;
            (v, v, v)
        };
        depth_png_bytes[i * 4] = r;
        depth_png_bytes[i * 4 + 1] = g;
        depth_png_bytes[i * 4 + 2] = b;
        depth_png_bytes[i * 4 + 3] = 255;
    }
    let depth_png = args.out.join("visbuf_depth.png");
    RgbaImage::from_raw(width, height, depth_png_bytes)
        .ok_or("unexpected depth byte count")?
        .save(&depth_png)?;

    // --- Legacy control: existing uncompressed UnifiedSceneRenderer mesh path. ---
    let mut all_vertices: Vec<HardwareVertex3D> = Vec::with_capacity(mesh.vertices);
    let mut all_indices: Vec<u32> = Vec::with_capacity(mesh.triangles * 3);
    for prim in &prims {
        let base = all_vertices.len() as u32;
        for v in &prim.verts {
            all_vertices.push(HardwareVertex3D {
                position: v.position,
                normal: v.normal,
                uv: v.uv,
                color: [1.0, 1.0, 1.0, 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        for t in &prim.tris {
            all_indices.extend_from_slice(&[base + t[0], base + t[1], base + t[2]]);
        }
    }
    let mut unified = UnifiedSceneRenderer::new(Some(&device));
    let mut input = UnifiedRenderFrameInput::new(width, height, cam);
    input.config = control_config();
    input.draw_items.push(HardwareDrawItem3D {
        vertices: all_vertices,
        indices: all_indices,
        model_matrix: Mat4::IDENTITY,
        albedo_color: [0.52, 0.46, 0.36, 1.0],
        roughness: 0.82,
        metallic: 0.0,
        emission: [0.0; 3],
        skin_palette_index: None,
        cast_shadows: false,
    });
    input.lights.push(ClusteredLight3D::directional(
        [0.42, -0.34, -0.84],
        [1.0, 0.93, 0.82],
        3.2,
        false,
    ));
    let legacy = unified.render_frame(Some(&device), &input)?;
    if !legacy.used_hardware_gpu {
        return Err("legacy unified control did not report hardware GPU use".into());
    }
    let legacy_png = args.out.join("legacy_control.png");
    RgbaImage::from_raw(width, height, legacy.rgba8.clone())
        .ok_or("unexpected legacy RGBA byte count")?
        .save(&legacy_png)?;

    // --- Coverage / depth agreement against the legacy control. ---
    let pixel_count = (width as usize) * (height as usize);
    let legacy_covered = legacy
        .depth_ndc
        .iter()
        .filter(|d| d.is_finite() && **d < 0.99999)
        .count();
    let mut both = 0usize;
    let mut only_vis = 0usize;
    let mut only_legacy = 0usize;
    let mut diffs: Vec<f32> = Vec::new();
    let mut sum_diff = 0f64;
    let mut sum_vis_ndc = 0f64;
    let mut sum_legacy_ndc = 0f64;
    let mut sum_vis_sq = 0f64;
    let mut sum_legacy_sq = 0f64;
    let mut sum_prod = 0f64;
    for i in 0..pixel_count {
        let vis = snapshot.depth_bits[i] != 0;
        let leg = legacy.depth_ndc[i].is_finite() && legacy.depth_ndc[i] < 0.99999;
        match (vis, leg) {
            (true, true) => {
                both += 1;
                let ours = 1.0 - f32::from_bits(snapshot.depth_bits[i]);
                let theirs = legacy.depth_ndc[i] as f64;
                let d = (ours as f64 - theirs).abs();
                diffs.push(d as f32);
                sum_diff += d;
                sum_vis_ndc += ours as f64;
                sum_legacy_ndc += theirs;
                sum_vis_sq += (ours as f64) * (ours as f64);
                sum_legacy_sq += theirs * theirs;
                sum_prod += (ours as f64) * theirs;
            }
            (true, false) => only_vis += 1,
            (false, true) => only_legacy += 1,
            (false, false) => {}
        }
    }
    if both == 0 {
        return Err("no pixels covered by both visbuf and legacy control".into());
    }
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean_abs = sum_diff / both as f64;
    let p95 = diffs[((both as f64 * 0.95).floor() as usize).min(both - 1)];
    let max_abs = *diffs.last().unwrap();
    let union = both + only_vis + only_legacy;
    let iou = both as f64 / union as f64;
    let n = both as f64;
    let mean_v = sum_vis_ndc / n;
    let mean_l = sum_legacy_ndc / n;
    let cov = sum_prod / n - mean_v * mean_l;
    let var_v = (sum_vis_sq / n - mean_v * mean_v).max(0.0);
    let var_l = (sum_legacy_sq / n - mean_l * mean_l).max(0.0);
    let pearson = if var_v > 0.0 && var_l > 0.0 {
        cov / (var_v.sqrt() * var_l.sqrt())
    } else {
        0.0
    };

    if iou < 0.50 {
        return Err(format!("legacy coverage agreement too low: iou={iou:.4}").into());
    }
    if vis_covered < pixel_count / 50 {
        return Err(format!(
            "visibility coverage too low for a meaningful proof: {vis_covered}/{pixel_count}"
        )
        .into());
    }

    let dispatch = renderer.dispatch_counts();
    let counters = snapshot.routing_counters;
    let vram = renderer.vram_stats();
    let camera_json = json!({
        "eye": eye.to_array(),
        "look_at": center.to_array(),
        "up": [0.0, 1.0, 0.0],
        "fov_y_degrees": fov_deg,
        "aspect": aspect,
        "near": cam.near,
        "far": cam.far,
        "view_proj_cols": view_proj.to_cols_array(),
    });
    let notes = [
        "GPU-resident output texture path only: this proof has no in-app main-view presentation and no visible-frame receipt. The PNGs come from explicit verification readbacks.",
        "T-A is NOT closed. T-01 is NOT closed. No 1M-triangle DAG gate, no GPU culling, no cluster DAG, no streaming, no skinning, no textured materials, no second backend.",
        "mode=2 (near-plane crossing / >max_sw_raster_extent_px) triangles are appended to hw_cluster_queue and are NOT rasterized by any pass; hw_clusters_count records that gap.",
        "The fixed procedural 7-material shade shader is used; no external material/texture binding is part of this slice.",
        "The legacy control is the existing uncompressed UnifiedSceneRenderer mesh path with the same camera; depth was compared after decoding the visbuf reverse-Z float-bit payload as ndc_z = 1 - f32::from_bits(depth_bits).",
        "Steady-state render calls contain only queue.write_buffer, create_command_encoder, compute passes, copy_buffer_to_texture and submit. They create no buffer, texture, bind group, shader or pipeline. Per-frame command encoder creation remains.",
        "verify snapshot readbacks are explicitly separate: read_back_frame() allocates staging buffers, maps and polls; it is NOT part of render()/render_and_composite().",
    ];
    let receipt = json!({
        "schema": "foreplay.tessera_gpu_first_slice.v1",
        "date": "2026-12-21",
        "mode": "ENGINE R&D / Track X / Tessera Lane L1 (T-A blocking slice)",
        "visible_frame_receipt": false,
        "ta_closed": false,
        "t01_closed": false,
        "adapter": adapter_json,
        "render": {
            "width": width,
            "height": height,
            "pixels": pixel_count,
            "warmup_frames": args.warmup_frames,
            "frame_count_total_before_snapshot": args.warmup_frames,
            "cpu_submit_ms_per_frame": submit_ms,
        },
        "mesh": {
            "path": mesh_path.display().to_string(),
            "sha256": mesh.file_sha256,
            "nodes_with_mesh": mesh.nodes_with_mesh,
            "primitives_total": mesh.primitives_total,
            "primitives_non_triangle": mesh.primitives_non_triangle,
            "triangles": mesh.triangles,
            "vertices": mesh.vertices,
            "bounds_min": mesh.bounds_min,
            "bounds_max": mesh.bounds_max,
            "material_names": mesh.material_names,
            "material_id_mapping": "leaf/foliage -> MAT_BOTANICAL_FOLIAGE; bark/trunk/branch -> MAT_BOTANICAL_BARK; else MAT_DEFAULT",
        },
        "clusters": {
            "work_items": work_items.len(),
            "max_compressed_work_items": MAX_COMPRESSED_WORK_ITEMS,
            "max_tris_per_cluster": max_tris_per_cluster,
            "max_tris_per_cluster_cap": MAX_CODEC_CLUSTER_TRIS,
            "max_verts_per_cluster_cap": MAX_CODEC_CLUSTER_VERTS,
            "profile": "ClusterVertexProfile::Full12B",
            "pool_headers": pool.headers.len(),
            "compressed_geometry_bytes": vram.compressed_geometry_bytes,
            "equivalent_uncompressed_bytes": vram.equivalent_uncompressed_bytes,
            "compression_ratio": vram.compression_ratio,
            "uncompressed_vertex_buffer_bytes": vram.uncompressed_vertex_buffer_bytes,
        },
        "dispatch_counts": {
            "clear_workgroups": dispatch.clear_workgroups,
            "raster_workgroups": dispatch.raster_workgroups,
            "finalize_workgroups": dispatch.finalize_workgroups,
            "shade_workgroups": dispatch.shade_workgroups,
            "composite_vertices": dispatch.composite_vertices,
            "composite_instances": dispatch.composite_instances,
        },
        "routing_counters": {
            "sw_clusters_count": counters.sw_clusters_count,
            "hw_clusters_count": counters.hw_clusters_count,
            "sw_triangles_count": counters.sw_triangles_count,
            "hw_triangles_count": counters.hw_triangles_count,
            "sw_pixels_written": counters.sw_pixels_written,
            "culled_triangles_count": counters.culled_triangles_count,
            "contested_pixels_count": counters.contested_pixels_count,
            "hw_queue_overflow_count": counters.hw_queue_overflow_count,
            "hw_cluster_queue_len": snapshot.hw_cluster_queue.len(),
            "hw_indirect_args": {
                "vertex_count": snapshot.hw_indirect_args.vertex_count,
                "instance_count": snapshot.hw_indirect_args.instance_count,
                "first_vertex": snapshot.hw_indirect_args.first_vertex,
                "first_instance": snapshot.hw_indirect_args.first_instance,
            },
            "hw_queue_consumed_by_any_pass": false,
        },
        "coverage": {
            "visbuf_covered_pixels": vis_covered,
            "visbuf_coverage_fraction": vis_covered as f64 / pixel_count as f64,
            "legacy_covered_pixels": legacy_covered,
            "legacy_coverage_fraction": legacy_covered as f64 / pixel_count as f64,
            "both": both,
            "only_visbuf": only_vis,
            "only_legacy": only_legacy,
            "mask_iou": iou,
        },
        "depth_agreement": {
            "compared_pixels": both,
            "mean_abs_depth_ndc": mean_abs,
            "p95_abs_depth_ndc": p95,
            "max_abs_depth_ndc": max_abs,
            "pearson_r": pearson,
            "decode": "ndc_z = 1.0 - f32::from_bits(depth_bits); background depth_bits == 0; legacy background depth_ndc >= 0.99999",
            "gate_status": "measured only; T-A gate is NOT claimed",
        },
        "readback": {
            "draw_path_staging_buffers": 0,
            "draw_path_map_async_calls": 0,
            "draw_path_geometry_readbacks": 0,
            "verification_snapshots": 2,
            "verification_readback_scope": "HardwareCompressedVisBufRenderer::read_back_frame + composite view readback, explicitly after the render loop; not part of render()/render_and_composite()",
        },
        "steady_state": {
            "pipeline_creations_after_warmup": 0,
            "buffer_or_texture_creations_after_warmup": 0,
            "bind_group_creations_after_warmup": 0,
            "basis": "code path of HardwareCompressedVisBufRenderer::render/render_and_composite: queue.write_buffer x3 (raster/shade/lights uniforms) + queue.write_buffer routing header reset (counters + hw args are per-frame) + create_command_encoder + compute passes + copy_buffer_to_texture + submit",
            "routing_header_reset_per_frame": true,
            "new_command_encoder_per_frame": true,
        },
        "camera": camera_json,
        "files": {
            "visbuf_frame_png": {"path": "visbuf_frame.png", "sha256": sha256_file(&visbuf_png)?},
            "composite_view_png": {"path": "composite_view.png", "sha256": sha256_file(&composite_png)?},
            "legacy_control_png": {"path": "legacy_control.png", "sha256": sha256_file(&legacy_png)?},
            "visbuf_depth_png": {"path": "visbuf_depth.png", "sha256": sha256_file(&depth_png)?},
            "visbuf_frame_rgba8_sha256": sha256_hex(&vis_rgba),
        },
        "limitations": notes,
    });
    fs::write(
        args.out.join("receipt.json"),
        serde_json::to_string_pretty(&receipt)? + "\n",
    )?;

    println!("tessera_gpu_first_slice OK");
    println!("  adapter: {} ({:?})", adapter_info.name, adapter_info.device_type);
    println!("  mesh: {} tris, {}", mesh.triangles, work_items.len());
    println!("  coverage: visbuf={vis_covered} legacy={legacy_covered} both={both} iou={iou:.4}");
    println!(
        "  depth: mean_abs={mean_abs:.6} p95={p95:.6} max={max_abs:.6} pearson={pearson:.5}"
    );
    println!(
        "  routing: sw={} hw={} sw_tris={} hw_tris={} overflow={}",
        counters.sw_clusters_count,
        counters.hw_clusters_count,
        counters.sw_triangles_count,
        counters.hw_triangles_count,
        counters.hw_queue_overflow_count
    );
    println!(
        "  compressed {} B vs {} B ({:.2}x) out={}",
        vram.compressed_geometry_bytes,
        vram.equivalent_uncompressed_bytes,
        vram.compression_ratio,
        args.out.display()
    );
    Ok(())
}
