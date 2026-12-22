// SPDX-License-Identifier: MPL-2.0
//! Tessera G3t — conservative Hi-Z occlusion in the GPU hierarchical cluster-DAG culler.
//!
//! Standalone proof for the hierarchy culler's first Hi-Z path. For a set of synthetic
//! occluders (known-depth screen rectangles, rasterized into a `Depth32Float` buffer and reduced
//! into a `NaniteHiZPyramid`) and camera/error settings it measures and validates:
//!
//!  * the plain (no-Hi-Z) GPU traversal is unchanged and equals the CPU and flat GPU oracles;
//!  * the Hi-Z GPU selection is a subset of the same view's no-Hi-Z selection;
//!  * an independent CPU mirror of the conservative projected-AABB predicate reproduces the
//!    GPU Hi-Z selection exactly (keys, visited nodes, per-level Hi-Z counts);
//!  * every no-Hi-Z cut cluster omitted by Hi-Z is proven fully behind the occluder using its
//!    actual triangle vertices (single-rectangle occluders only);
//!  * deterministic repeat and ancestor-overlap invariants still hold;
//!  * rejected clusters / visited nodes / dispatched workgroups drop, plus Hi-Z tested/culled/
//!    skipped counters.
//!
//! The depth input is a known same-camera occluder plane raster (not a previous-frame history),
//! all timings are CPU wall time including readbacks (not GPU frame time), and no VisBuf,
//! editor or main-view code is touched.
//!
//! Usage:
//!   CARGO_TARGET_DIR=/tmp/foreplay-tessera-hiz-target cargo run --release -p foreplay-render \
//!     --example tessera_gpu_hierarchy_hiz -- --out docs/design/tessera-gpu-hierarchy-hiz-v1

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use bevy_math::{Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;
use foreplay_render::nanite_cluster_gpu::{
    CULL_FLAG_HIZ_OCCLUSION, ClusterBuildConfig, ClusterDagBuilder, CpuHiZPyramid,
    DEFAULT_HIZ_DEPTH_BIAS, GpuHierarchyCullReadback, HierarchicalClusterCut,
    NaniteClusterCullerGpu, NaniteClusterHierarchyCullerGpu,
    NaniteCullParams, NaniteHiZPyramid, hierarchical_cull_clusters_top_down,
    hierarchical_cull_clusters_top_down_hiz,
};
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};

const USAGE: &str = "\
tessera_gpu_hierarchy_hiz — Tessera G3t conservative Hi-Z hierarchy-cull proof

USAGE:
    cargo run --release -p foreplay-render --example tessera_gpu_hierarchy_hiz -- --out <dir>
        [--stacks <n>] [--slices <n>] [--width <px>] [--height <px>]

  --out <dir>       Output directory (created if missing). Required.
  --stacks <n>      Displaced-sphere latitude segments (default 700)
  --slices <n>      Displaced-sphere longitude segments (default 720)
  --width <px>      Cull / depth viewport width (default 1024)
  --height <px>     Cull / depth viewport height (default 576)
";

struct Args {
    out: PathBuf,
    stacks: usize,
    slices: usize,
    width: u32,
    height: u32,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut stacks = 700usize;
        let mut slices = 720usize;
        let mut width = 1024u32;
        let mut height = 576u32;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    std::process::exit(0);
                }
                "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?)),
                "--stacks" => {
                    stacks = args
                        .next()
                        .ok_or("--stacks needs a number")?
                        .parse()
                        .map_err(|_| "--stacks must be a positive integer")?;
                }
                "--slices" => {
                    slices = args
                        .next()
                        .ok_or("--slices needs a number")?
                        .parse()
                        .map_err(|_| "--slices must be a positive integer")?;
                }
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
                other => return Err(format!("unknown argument: {other}\n{USAGE}")),
            }
        }
        let out = out.ok_or("--out is required")?;
        if stacks < 2 || slices < 3 {
            return Err("mesh needs stacks >= 2 and slices >= 3".into());
        }
        Ok(Self {
            out,
            stacks,
            slices,
            width,
            height,
        })
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tessera_gpu_hierarchy_hiz: {e}");
        std::process::exit(1);
    }
}

/// Deterministic displaced UV-sphere, identical to the other Tessera hierarchy examples.
fn displaced_sphere(
    stacks: usize,
    slices: usize,
    radius: f32,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
    let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut normals = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut uvs = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut indices = Vec::with_capacity(stacks * slices * 6);
    let rock_radius = |dir: Vec3| -> f32 {
        let n1 = (dir.x * 3.1 + dir.y * 2.3).sin() * (dir.z * 2.7).cos();
        let n2 = (dir.y * 6.7 - dir.z * 5.3).sin() * 0.35;
        radius * (1.0 + 0.14 * n1 + 0.05 * n2)
    };
    for iy in 0..=stacks {
        let v = iy as f32 / stacks as f32;
        let theta = v * std::f32::consts::PI;
        let (sin_t, cos_t) = (theta.sin(), theta.cos());
        for ix in 0..=slices {
            let u = ix as f32 / slices as f32;
            let phi = if ix == slices {
                0.0
            } else {
                u * std::f32::consts::TAU
            };
            let dir = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin()).normalize();
            let p = dir * rock_radius(dir);
            positions.push(p.to_array());
            normals.push(dir.to_array());
            uvs.push([u, v]);
        }
    }
    let stride = slices + 1;
    for iy in 0..stacks {
        for ix in 0..slices {
            let a = (iy * stride + ix) as u32;
            let b = (iy * stride + ix + 1) as u32;
            let c = ((iy + 1) * stride + ix) as u32;
            let d = ((iy + 1) * stride + ix + 1) as u32;
            if iy != 0 {
                indices.extend_from_slice(&[a, b, c]);
            }
            if iy != stacks - 1 {
                indices.extend_from_slice(&[b, d, c]);
            }
        }
    }
    (positions, normals, uvs, indices)
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

fn u32_array(v: &[u32]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{x}");
    }
    s.push(']');
    s
}

fn fnv1a64_words(words: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

fn selection_hash(keys: &[(u32, u32)]) -> u64 {
    let mut words = Vec::with_capacity(keys.len() * 2);
    for &(instance, cluster) in keys {
        words.push(instance);
        words.push(cluster);
    }
    fnv1a64_words(&words)
}

fn sorted_cpu_keys(cpu: &HierarchicalClusterCut) -> Vec<(u32, u32)> {
    let mut keys: Vec<(u32, u32)> = cpu
        .selected
        .iter()
        .map(|v| (v.instance_index, v.cluster_index))
        .collect();
    keys.sort_unstable();
    keys
}

fn ancestor_overlap_violations(
    mesh: &foreplay_render::nanite_cluster_gpu::ClusteredMesh,
    keys: &[(u32, u32)],
) -> usize {
    let set: HashSet<u32> = keys.iter().map(|&(_, c)| c).collect();
    let mut violations = 0usize;
    for &(_, cid) in keys {
        let mut cur = mesh.clusters[cid as usize].parent_cluster;
        while let Some(parent) = cur {
            if set.contains(&parent) {
                violations += 1;
                break;
            }
            cur = mesh.clusters[parent as usize].parent_cluster;
        }
    }
    violations
}

/// Occluder rectangle in normalised device UV (`u` right, `v` down), inclusive pixel centres.
#[derive(Clone, Copy, Debug)]
struct Rect {
    u0: f32,
    v0: f32,
    u1: f32,
    v1: f32,
}

const fn rect(u0: f32, v0: f32, u1: f32, v1: f32) -> Rect {
    Rect { u0, v0, u1, v1 }
}

struct CaseSpec {
    label: &'static str,
    dist: f32,
    fov: f32,
    err_px: f32,
    rects: Vec<Rect>,
}

fn case_specs() -> Vec<CaseSpec> {
    let left = vec![rect(0.0, 0.0, 0.6, 1.0)];
    vec![
        CaseSpec {
            label: "control-no-occluder",
            dist: 22.0,
            fov: 40.0,
            err_px: 1.0,
            rects: Vec::new(),
        },
        CaseSpec {
            label: "full-screen-wall",
            dist: 22.0,
            fov: 40.0,
            err_px: 1.0,
            rects: vec![rect(0.0, 0.0, 1.0, 1.0)],
        },
        CaseSpec {
            label: "left-60pct",
            dist: 22.0,
            fov: 40.0,
            err_px: 1.0,
            rects: left.clone(),
        },
        CaseSpec {
            label: "right-60pct",
            dist: 22.0,
            fov: 40.0,
            err_px: 1.0,
            rects: vec![rect(0.4, 0.0, 1.0, 1.0)],
        },
        CaseSpec {
            label: "top-60pct",
            dist: 22.0,
            fov: 40.0,
            err_px: 1.0,
            rects: vec![rect(0.0, 0.0, 1.0, 0.6)],
        },
        CaseSpec {
            label: "bottom-60pct",
            dist: 22.0,
            fov: 40.0,
            err_px: 1.0,
            rects: vec![rect(0.0, 0.4, 1.0, 1.0)],
        },
        CaseSpec {
            label: "center-window",
            dist: 22.0,
            fov: 40.0,
            err_px: 1.0,
            rects: vec![rect(0.2, 0.15, 0.8, 0.85)],
        },
        CaseSpec {
            label: "frame-center-hole",
            dist: 22.0,
            fov: 40.0,
            err_px: 1.0,
            rects: vec![
                rect(0.0, 0.0, 0.22, 1.0),
                rect(0.78, 0.0, 1.0, 1.0),
                rect(0.22, 0.0, 0.78, 0.18),
                rect(0.22, 0.82, 0.78, 1.0),
            ],
        },
        CaseSpec {
            label: "lower-left-quarter",
            dist: 22.0,
            fov: 40.0,
            err_px: 1.0,
            rects: vec![rect(0.0, 0.5, 0.5, 1.0)],
        },
        CaseSpec {
            label: "mid-horizontal-band",
            dist: 22.0,
            fov: 40.0,
            err_px: 1.0,
            rects: vec![rect(0.0, 0.35, 1.0, 0.65)],
        },
        CaseSpec {
            label: "left60-dist16-fov60",
            dist: 16.0,
            fov: 60.0,
            err_px: 1.0,
            rects: left.clone(),
        },
        CaseSpec {
            label: "left60-dist34-fov30",
            dist: 34.0,
            fov: 30.0,
            err_px: 1.0,
            rects: left.clone(),
        },
        CaseSpec {
            label: "left60-err4px",
            dist: 22.0,
            fov: 40.0,
            err_px: 4.0,
            rects: left,
        },
    ]
}

const DEPTH_OCCLUDER_WGSL: &str = r#"
@vertex
fn vs_depth(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(p, 1.0);
}
"#;

fn create_depth_occluder_pipeline(device: &wgpu::Device) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("tessera_hiz_depth_occluder_wgsl"),
        source: wgpu::ShaderSource::Wgsl(DEPTH_OCCLUDER_WGSL.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tessera_hiz_depth_occluder_pl"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tessera_hiz_depth_occluder_pipe"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_depth"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                }],
            })],
            compilation_options: Default::default(),
        },
        fragment: None,
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Clip-space (w = 1) triangle list for screen rectangles at constant NDC depth `z`.
fn occluder_vertices(rects: &[Rect], z: f32) -> Vec<[f32; 3]> {
    let mut verts = Vec::with_capacity(rects.len() * 6);
    for r in rects {
        let x0 = r.u0 * 2.0 - 1.0;
        let x1 = r.u1 * 2.0 - 1.0;
        let y0 = 1.0 - r.v0 * 2.0;
        let y1 = 1.0 - r.v1 * 2.0;
        verts.extend_from_slice(&[
            [x0, y1, z],
            [x1, y1, z],
            [x1, y0, z],
            [x0, y1, z],
            [x1, y0, z],
            [x0, y0, z],
        ]);
    }
    verts
}

fn camera_params(
    dist: f32,
    fov: f32,
    err_px: f32,
    width: u32,
    height: u32,
    radius: f32,
) -> (NaniteCullParams, f32) {
    let near = (dist - radius * 2.2).max(0.2);
    let far = dist + radius * 2.5;
    let d_wall = dist - radius * 1.6; // in front of the rock's world bounding sphere
    let z_occ = far * (d_wall - near) / ((far - near) * d_wall);
    let eye = Vec3::new(0.0, 0.0, dist);
    let aspect = width as f32 / height.max(1) as f32;
    let mut cam = PerspectiveCamera3D::new(eye, fov, aspect);
    cam.near = near;
    cam.far = far;
    cam.look_at(Vec3::ZERO, Vec3::Y);
    let mut params = NaniteCullParams::new(
        cam.view_projection_matrix(),
        cam.projection_matrix(),
        eye,
        near,
        width,
        height,
    );
    params.pixel_error_threshold = err_px;
    (params, z_occ)
}

fn run_no_hiz(
    hier: &NaniteClusterHierarchyCullerGpu,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    params: &NaniteCullParams,
) -> Result<GpuHierarchyCullReadback, Box<dyn Error>> {
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tessera_hiz_base_enc"),
    });
    hier.encode_cull(queue, &mut enc, params)?;
    queue.submit(Some(enc.finish()));
    Ok(hier.readback(device, queue)?)
}

fn run_with_hiz(
    hier: &NaniteClusterHierarchyCullerGpu,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    params: &NaniteCullParams,
    hiz: &NaniteHiZPyramid,
) -> Result<GpuHierarchyCullReadback, Box<dyn Error>> {
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tessera_hiz_cull_enc"),
    });
    hier.encode_cull_with_hiz(
        device,
        queue,
        &mut enc,
        params,
        hiz,
        params.view_proj,
        DEFAULT_HIZ_DEPTH_BIAS,
    )?;
    queue.submit(Some(enc.finish()));
    Ok(hier.readback(device, queue)?)
}

/// True when every triangle of the cut cluster projects inside `rect` and behind `z_occ`.
fn cluster_occluded_by_rect(
    mesh: &foreplay_render::nanite_cluster_gpu::ClusteredMesh,
    cluster_idx: usize,
    params: &NaniteCullParams,
    rect: Rect,
    z_occ: f32,
) -> bool {
    let c = &mesh.clusters[cluster_idx];
    let start = c.first_index as usize;
    let end = start + c.index_count as usize;
    if end > mesh.indices.len() {
        return false;
    }
    for tri in mesh.indices[start..end].chunks_exact(3) {
        for &vi in tri {
            let p = Vec3::from_array(mesh.vertices[vi as usize].pos);
            let clip = params.view_proj * Vec4::new(p.x, p.y, p.z, 1.0);
            if clip.w <= 1.0e-4 {
                return false;
            }
            let ndc = clip.truncate() / clip.w;
            let u = ndc.x * 0.5 + 0.5;
            let v = 0.5 - ndc.y * 0.5;
            if u < rect.u0 || u > rect.u1 || v < rect.v0 || v > rect.v1 {
                return false;
            }
            if ndc.z <= z_occ + 1.0e-6 {
                return false;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn level_stats_all_match(
    gpu: &GpuHierarchyCullReadback,
    cpu: &HierarchicalClusterCut,
    include_hiz: bool,
) -> bool {
    gpu.level_stats.len() == cpu.level_stats.len()
        && gpu.level_stats.iter().zip(&cpu.level_stats).all(|(g, c)| {
            g.visited == c.visited
                && g.frustum_culled == c.frustum_culled
                && g.backface_culled == c.backface_culled
                && g.selected == c.selected
                && g.descended == c.descended
                && g.children_enqueued == c.children_enqueued
                && g.dead_end == 0
                && (!include_hiz || g.hiz_culled == c.hiz_culled)
        })
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;

    // --- 1. Dense mesh + validated complete multi-LOD DAG. ---
    let (positions, normals, uvs, indices) = displaced_sphere(args.stacks, args.slices, 5.0);
    let vertex_count = positions.len();
    let triangle_count = indices.len() / 3;
    let t_build = Instant::now();
    let (mesh, dag_diag) = ClusterDagBuilder::try_build_with_diagnostics(
        &ClusterBuildConfig::default(),
        &positions,
        &normals,
        &uvs,
        &indices,
    )?;
    let builder_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    let dag_stats = mesh
        .validate_cluster_dag()
        .map_err(|e| format!("ClusterDagBuilder produced an invalid hierarchy: {e}"))?;
    println!(
        "mesh: {triangle_count} tris, {vertex_count} verts -> DAG {} clusters, lod_clusters={:?}, lod_triangles={:?}, builder {builder_ms:.1} ms",
        mesh.total_clusters(),
        mesh.lod_cluster_counts,
        mesh.lod_triangle_counts,
    );
    println!(
        "DAG valid: nodes_by_lod={:?} roots_by_lod={:?} leaves_by_lod={:?} diag={dag_diag:?}",
        dag_stats.nodes_by_lod, dag_stats.roots_by_lod, dag_stats.leaves_by_lod,
    );

    // --- 2. Hardware adapter + cullers. ---
    let device_wrapper = WgpuRenderDevice::new_or_fallback();
    let adapter_info = device_wrapper
        .adapter()
        .map(|a| a.get_info())
        .ok_or("no wgpu adapter available")?;
    if adapter_info.device_type == wgpu::DeviceType::Cpu {
        return Err(
            "adapter is DeviceType::Cpu (software fallback); proof requires a hardware adapter"
                .into(),
        );
    }
    let (device, queue) = (
        device_wrapper.device().ok_or("no wgpu device")?,
        device_wrapper.queue().ok_or("no wgpu queue")?,
    );
    let adapter_name = adapter_info.name.clone();
    let backend = format!("{:?}", adapter_info.backend);
    let device_type = format!("{:?}", adapter_info.device_type);
    println!("adapter: {adapter_name} backend={backend} type={device_type}");

    let placements = [(0usize, Mat4::IDENTITY, [1.0; 4], 0u32)];
    let (flat_culler, scene) =
        NaniteClusterCullerGpu::from_clustered_meshes(device, &[&mesh], &placements)?;
    let hier = NaniteClusterHierarchyCullerGpu::new(device, &mesh, &scene.instances)?;
    let buffer_usage = hier.buffer_usage();
    println!(
        "hierarchy culler: lod_levels={} buffers={} bytes={} (state {} B, hiz_uniform {} B)",
        hier.lod_count(),
        hier.buffer_count(),
        buffer_usage.total_bytes(),
        buffer_usage.state_bytes,
        buffer_usage.hiz_uniform_bytes,
    );

    // --- 3. Depth occluder pipeline and reusable depth texture + Hi-Z pyramid. ---
    let depth_pipe = create_depth_occluder_pipeline(device);
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tessera_hiz_depth_texture"),
        size: wgpu::Extent3d {
            width: args.width,
            height: args.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&Default::default());
    let mut hiz = NaniteHiZPyramid::new(device, args.width, args.height);
    let hiz_dims = (hiz.width(), hiz.height(), hiz.mip_count());
    println!(
        "depth viewport {}x{} -> Hi-Z {}x{} with {} mips",
        args.width, args.height, hiz_dims.0, hiz_dims.1, hiz_dims.2
    );

    let radius = mesh.mesh_radius.max(1.0);
    let cases = case_specs();
    let sweep_start = Instant::now();

    let mut case_rows: Vec<String> = Vec::new();
    let mut base_selected_total = 0u64;
    let mut hiz_selected_total = 0u64;
    let mut base_tris_total = 0u64;
    let mut hiz_tris_total = 0u64;
    let mut base_visited_total = 0u64;
    let mut hiz_visited_total = 0u64;
    let mut base_workgroups_total = 0u64;
    let mut hiz_workgroups_total = 0u64;
    let mut hiz_tested_total = 0u64;
    let mut hiz_culled_total = 0u64;
    let mut hiz_skipped_total = 0u64;
    let mut cases_subset = 0usize;
    let mut cases_cpu_hiz_match = 0usize;
    let mut cases_baseline_cpu_match = 0usize;
    let mut cases_baseline_flat_match = 0usize;
    let mut cases_deterministic = 0usize;
    let mut cases_zero_overlap = 0usize;
    let mut cases_analytic_ok = 0usize;
    let mut cases_analytic_applicable = 0usize;
    let mut analytic_clusters_checked_total = 0u64;
    let mut analytic_missing_clusters = 0u64;
    let mut analytic_false_culls = 0u64;
    let mut conservative_misses_total = 0u64;
    let mut control_case_ok = false;
    let mut full_screen_case_empty = false;

    for (ci, case) in cases.iter().enumerate() {
        let (params, z_occ) = camera_params(
            case.dist,
            case.fov,
            case.err_px,
            args.width,
            args.height,
            radius,
        );
        let mut params_hiz = params;
        params_hiz.cull_flags |= CULL_FLAG_HIZ_OCCLUSION;

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let case_start = Instant::now();

        // 3a. Rasterize the known occluder depth rectangles and build the max-depth pyramid.
        let verts = occluder_vertices(&case.rects, z_occ);
        let vb = if verts.is_empty() {
            None
        } else {
            Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tessera_hiz_occluder_vb"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            }))
        };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_hiz_depth_enc"),
        });
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tessera_hiz_depth_pass"),
                color_attachments: &[],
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
            if let Some(vb) = &vb {
                rp.set_pipeline(&depth_pipe);
                rp.set_vertex_buffer(0, vb.slice(..));
                rp.draw(0..verts.len() as u32, 0..1);
            }
        }
        hiz.encode_build(device, &mut enc, &depth_view);
        queue.submit(Some(enc.finish()));
        let cpu_hiz: CpuHiZPyramid = hiz.readback_cpu_pyramid(device, queue)?;

        // 3b. No-Hi-Z GPU baseline + CPU and flat GPU oracles.
        let base = run_no_hiz(&hier, device, queue, &params)?;
        let cpu_base = hierarchical_cull_clusters_top_down(&mesh, &scene.instances, &params)?;
        let base_keys = base.sorted_selection_keys();
        let base_cpu_match = base_keys == sorted_cpu_keys(&cpu_base);

        let mut enc_flat = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_hiz_flat_enc"),
        });
        flat_culler.encode_cull(queue, &mut enc_flat, &params);
        queue.submit(Some(enc_flat.finish()));
        let (flat_stats, _flat_draws, flat_vis) = flat_culler.readback_indirect_draws(device, queue)?;
        let mut flat_clusters: Vec<u32> = flat_vis.iter().map(|v| v.cluster_index).collect();
        flat_clusters.sort_unstable();
        let mut base_clusters: Vec<u32> = base_keys.iter().map(|&(_, c)| c).collect();
        base_clusters.sort_unstable();
        let base_flat_match =
            flat_clusters == base_clusters && flat_stats.visible_draws == base.selected_count;

        // 3c. Hi-Z GPU cull + CPU conservative-mirror oracle.
        let hi = run_with_hiz(&hier, device, queue, &params_hiz, &hiz)?;
        let cpu_hi = hierarchical_cull_clusters_top_down_hiz(
            &mesh,
            &scene.instances,
            &params_hiz,
            &cpu_hiz,
            &params.view_proj,
            DEFAULT_HIZ_DEPTH_BIAS,
        )?;
        let hi_keys = hi.sorted_selection_keys();
        let cpu_hi_match = hi_keys == sorted_cpu_keys(&cpu_hi)
            && hi.nodes_visited() == cpu_hi.nodes_visited
            && hi.selected_count == cpu_hi.selected_clusters
            && level_stats_all_match(&hi, &cpu_hi, true);

        // 3d. Deterministic repeat.
        let hi2 = run_with_hiz(&hier, device, queue, &params_hiz, &hiz)?;
        let deterministic = hi2.sorted_selection_keys() == hi_keys
            && hi2.hiz_culled == hi.hiz_culled
            && hi2.hiz_tested == hi.hiz_tested
            && hi2.hiz_skipped == hi.hiz_skipped
            && hi2.level_stats == hi.level_stats;

        let validation_error = pollster::block_on(scope.pop());
        if let Some(err) = validation_error {
            return Err(format!("wgpu validation error on case {ci} ({}): {err}", case.label).into());
        }
        if base.overflow != 0 || hi.overflow != 0 {
            return Err(format!("cull overflow on case {ci} ({})", case.label).into());
        }

        let base_set: HashSet<(u32, u32)> = base_keys.iter().copied().collect();
        let subset = hi_keys.iter().all(|k| base_set.contains(k));
        let zero_overlap = ancestor_overlap_violations(&mesh, &hi_keys) == 0;

        // 3e. Independent no-false-cull check: every no-Hi-Z cut cluster the Hi-Z cut omits must
        // be fully occluded by the single analytic occluder rectangle (triangle-vertex proof).
        let analytic_applicable = case.rects.len() == 1;
        let mut analytic_ok = true;
        let mut analytic_checked = 0u32;
        let mut analytic_missing = 0u32;
        let mut conservative_misses = 0u32;
        if analytic_applicable {
            let r = case.rects[0];
            let hi_set: HashSet<(u32, u32)> = hi_keys.iter().copied().collect();
            for &(inst, cid) in &base_keys {
                if hi_set.contains(&(inst, cid)) {
                    continue;
                }
                if inst != 0 {
                    analytic_ok = false;
                    analytic_missing += 1;
                    continue;
                }
                analytic_checked += 1;
                if !cluster_occluded_by_rect(&mesh, cid as usize, &params, r, z_occ) {
                    analytic_ok = false;
                    analytic_missing += 1;
                }
            }
            // A conservative culler may keep a cluster that an exact per-triangle test would
            // also have dropped (loose sphere bounds / coarse mip coverage): count those misses.
            for &(inst, cid) in &hi_keys {
                if inst == 0 && cluster_occluded_by_rect(&mesh, cid as usize, &params, r, z_occ) {
                    conservative_misses += 1;
                }
            }
        }
        let zero_cull_control = case.rects.is_empty()
            && hi.hiz_culled == 0
            && hi_keys == base_keys
            && hi.nodes_visited() == base.nodes_visited();
        if case.rects.is_empty() {
            control_case_ok = zero_cull_control;
        }
        if case.label == "full-screen-wall" {
            full_screen_case_empty = hi.selected_count == 0 && hi.hiz_culled == hier.root_count();
        }

        let case_ms = case_start.elapsed().as_secs_f64() * 1000.0;
        let hi_hash = selection_hash(&hi_keys);
        let base_hash = selection_hash(&base_keys);
        let base_wg = base.total_dispatched_workgroups();
        let hi_wg = hi.total_dispatched_workgroups();
        println!(
            "case[{ci}] {:24} base(sel={} tris={} vis={} wg={}) hi(sel={} tris={} vis={} wg={}) tested={} culled={} skipped={} subset={} cpu_hiz={} analytic_ok={} ({:.1} ms)",
            case.label,
            base.selected_count,
            base.selected_triangles(),
            base.nodes_visited(),
            base_wg,
            hi.selected_count,
            hi.selected_triangles(),
            hi.nodes_visited(),
            hi_wg,
            hi.hiz_tested,
            hi.hiz_culled,
            hi.hiz_skipped,
            subset,
            cpu_hi_match,
            analytic_ok,
            case_ms,
        );

        if subset {
            cases_subset += 1;
        }
        if cpu_hi_match {
            cases_cpu_hiz_match += 1;
        }
        if base_cpu_match {
            cases_baseline_cpu_match += 1;
        }
        if base_flat_match {
            cases_baseline_flat_match += 1;
        }
        if deterministic {
            cases_deterministic += 1;
        }
        if zero_overlap {
            cases_zero_overlap += 1;
        }
        if analytic_applicable {
            cases_analytic_applicable += 1;
            if analytic_ok {
                cases_analytic_ok += 1;
            }
        }
        analytic_clusters_checked_total += u64::from(analytic_checked);
        analytic_missing_clusters += u64::from(analytic_missing);
        if analytic_missing > 0 {
            analytic_false_culls += u64::from(analytic_missing);
        }
        conservative_misses_total += u64::from(conservative_misses);
        base_selected_total += u64::from(base.selected_count);
        hiz_selected_total += u64::from(hi.selected_count);
        base_tris_total += base.selected_triangles();
        hiz_tris_total += hi.selected_triangles();
        base_visited_total += base.nodes_visited();
        hiz_visited_total += hi.nodes_visited();
        base_workgroups_total += u64::from(base_wg);
        hiz_workgroups_total += u64::from(hi_wg);
        hiz_tested_total += u64::from(hi.hiz_tested);
        hiz_culled_total += u64::from(hi.hiz_culled);
        hiz_skipped_total += u64::from(hi.hiz_skipped);

        let culled_by_lod: Vec<u32> = hi.level_stats.iter().map(|s| s.hiz_culled).collect();
        let visited_by_lod: Vec<u32> = hi.level_stats.iter().map(|s| s.visited).collect();
        let row = format!(
            "    {{\n      \"label\": \"{}\",\n      \"dist\": {:.3}, \"fov\": {:.1}, \"err_px\": {:.1}, \"occluder_depth\": {:.7}, \"occluder_rects\": {},\n      \"base_selected\": {}, \"base_triangles\": {}, \"base_visited\": {}, \"base_workgroups\": {},\n      \"hiz_selected\": {}, \"hiz_triangles\": {}, \"hiz_visited\": {}, \"hiz_workgroups\": {},\n      \"hiz_tested\": {}, \"hiz_culled\": {}, \"hiz_culled_by_lod\": {}, \"hiz_visited_by_lod\": {}, \"hiz_skipped\": {},\n      \"subset\": {}, \"cpu_hiz_oracle_match\": {}, \"baseline_matches_cpu\": {}, \"baseline_matches_flat\": {},\n      \"deterministic\": {}, \"zero_ancestor_overlap\": {}, \"analytic_applicable\": {}, \"analytic_ok\": {},\n      \"analytic_clusters_checked\": {}, \"analytic_false_culls\": {}, \"conservative_occluded_but_kept\": {},\n      \"base_hash\": {}, \"hiz_hash\": {}\n    }}",
            json_escape(case.label),
            case.dist,
            case.fov,
            case.err_px,
            z_occ,
            case.rects.len(),
            base.selected_count,
            base.selected_triangles(),
            base.nodes_visited(),
            base_wg,
            hi.selected_count,
            hi.selected_triangles(),
            hi.nodes_visited(),
            hi_wg,
            hi.hiz_tested,
            hi.hiz_culled,
            u32_array(&culled_by_lod),
            u32_array(&visited_by_lod),
            hi.hiz_skipped,
            subset,
            cpu_hi_match,
            base_cpu_match,
            base_flat_match,
            deterministic,
            zero_overlap,
            analytic_applicable,
            analytic_ok,
            analytic_checked,
            analytic_missing,
            conservative_misses,
            base_hash,
            hi_hash,
        );
        case_rows.push(row);
    }

    let sweep_wall_ms = sweep_start.elapsed().as_secs_f64() * 1000.0;
    let n = cases.len();
    let all_subset = cases_subset == n;
    let all_cpu_hiz = cases_cpu_hiz_match == n;
    let all_baseline_cpu = cases_baseline_cpu_match == n;
    let all_baseline_flat = cases_baseline_flat_match == n;
    let all_deterministic = cases_deterministic == n;
    let all_zero_overlap = cases_zero_overlap == n;
    let all_analytic = cases_analytic_ok == cases_analytic_applicable;
    let all_ok = all_subset
        && all_cpu_hiz
        && all_baseline_cpu
        && all_baseline_flat
        && all_deterministic
        && all_zero_overlap
        && all_analytic
        && analytic_false_culls == 0
        && control_case_ok
        && full_screen_case_empty
        && hiz_culled_total > 0;

    let selected_reduction = 1.0 - hiz_selected_total as f64 / base_selected_total.max(1) as f64;
    let triangle_reduction = 1.0 - hiz_tris_total as f64 / base_tris_total.max(1) as f64;
    let visited_reduction = 1.0 - hiz_visited_total as f64 / base_visited_total.max(1) as f64;
    let workgroup_reduction =
        1.0 - hiz_workgroups_total as f64 / base_workgroups_total.max(1) as f64;

    println!(
        "summary: cases={n} subset={cases_subset}/{n} cpu_hiz_oracle={cases_cpu_hiz_match}/{n} base_cpu={cases_baseline_cpu_match}/{n} base_flat={cases_baseline_flat_match}/{n} deterministic={cases_deterministic}/{n} zero_overlap={cases_zero_overlap}/{n} analytic={cases_analytic_ok}/{cases_analytic_applicable} analytic_false_culls={analytic_false_culls}"
    );
    println!(
        "work: selected {base_selected_total}->{hiz_selected_total} (-{:.2}%), tris {base_tris_total}->{hiz_tris_total} (-{:.2}%), visited {base_visited_total}->{hiz_visited_total} (-{:.2}%), workgroups {base_workgroups_total}->{hiz_workgroups_total} (-{:.2}%), tested={hiz_tested_total} culled={hiz_culled_total} skipped={hiz_skipped_total}, sweep wall {sweep_wall_ms:.1} ms (CPU incl. readback, not GPU time)",
        selected_reduction * 100.0,
        triangle_reduction * 100.0,
        visited_reduction * 100.0,
        workgroup_reduction * 100.0,
    );

    // --- 4. Receipt JSON. ---
    let mut r = String::new();
    r.push_str("{\n");
    let _ = writeln!(r, "  \"proof\": \"tessera-gpu-hierarchy-hiz-v1\",");
    let _ = writeln!(r, "  \"board_item\": \"Wave K G3t\",");
    let _ = writeln!(r, "  \"all_checks_pass\": {all_ok},");
    let _ = writeln!(r, "  \"adapter\": {{\"name\": \"{}\", \"backend\": \"{}\", \"device_type\": \"{}\"}},",
        json_escape(&adapter_name), json_escape(&backend), json_escape(&device_type));
    let _ = writeln!(r, "  \"viewport\": {{\"width\": {}, \"height\": {}}},", args.width, args.height);
    let _ = writeln!(r, "  \"mesh\": {{\"stacks\": {}, \"slices\": {}, \"vertices\": {}, \"triangles\": {}, \"clusters\": {}, \"lod_clusters\": {}, \"lod_triangles\": {}, \"roots\": {}, \"builder_ms\": {builder_ms:.3}}},",
        args.stacks, args.slices, vertex_count, triangle_count, mesh.total_clusters(),
        u32_array(&mesh.lod_cluster_counts), u32_array(&mesh.lod_triangle_counts),
        hier.root_count());
    let _ = writeln!(r, "  \"hierarchy\": {{\"lod_levels\": {}, \"buffer_count\": {}, \"buffer_bytes\": {}, \"state_bytes\": {}, \"hiz_uniform_bytes\": {}, \"hiz_width\": {}, \"hiz_height\": {}, \"hiz_mips\": {}, \"cull_dispatches_per_cull\": {}, \"prepare_dispatches_per_cull\": {}}},",
        hier.lod_count(), hier.buffer_count(), buffer_usage.total_bytes(),
        buffer_usage.state_bytes, buffer_usage.hiz_uniform_bytes,
        hiz_dims.0, hiz_dims.1, hiz_dims.2, hier.dispatch_count(), hier.prepare_dispatch_count());
    let _ = writeln!(r, "  \"summary\": {{");
    let _ = writeln!(r, "    \"cases\": {n},");
    let _ = writeln!(r, "    \"cases_subset\": {cases_subset}, \"cases_cpu_hiz_oracle_match\": {cases_cpu_hiz_match},");
    let _ = writeln!(r, "    \"cases_baseline_matches_cpu\": {cases_baseline_cpu_match}, \"cases_baseline_matches_flat\": {cases_baseline_flat_match},");
    let _ = writeln!(r, "    \"cases_deterministic\": {cases_deterministic}, \"cases_zero_ancestor_overlap\": {cases_zero_overlap},");
    let _ = writeln!(r, "    \"cases_analytic_applicable\": {cases_analytic_applicable}, \"cases_analytic_ok\": {cases_analytic_ok},");
    let _ = writeln!(r, "    \"analytic_clusters_checked\": {analytic_clusters_checked_total}, \"analytic_false_culls\": {analytic_false_culls},");
    let _ = writeln!(r, "    \"conservative_occluded_but_kept\": {conservative_misses_total},");
    let _ = writeln!(r, "    \"control_no_occluder_ok\": {control_case_ok}, \"full_screen_case_selection_empty\": {full_screen_case_empty},");
    let _ = writeln!(r, "    \"base_selected\": {base_selected_total}, \"hiz_selected\": {hiz_selected_total},");
    let _ = writeln!(r, "    \"base_triangles\": {base_tris_total}, \"hiz_triangles\": {hiz_tris_total},");
    let _ = writeln!(r, "    \"base_visited\": {base_visited_total}, \"hiz_visited\": {hiz_visited_total},");
    let _ = writeln!(r, "    \"base_workgroups\": {base_workgroups_total}, \"hiz_workgroups\": {hiz_workgroups_total},");
    let _ = writeln!(r, "    \"hiz_tested\": {hiz_tested_total}, \"hiz_culled\": {hiz_culled_total}, \"hiz_skipped\": {hiz_skipped_total},");
    let _ = writeln!(r, "    \"selected_reduction_fraction\": {selected_reduction:.6},");
    let _ = writeln!(r, "    \"triangle_reduction_fraction\": {triangle_reduction:.6},");
    let _ = writeln!(r, "    \"visited_reduction_fraction\": {visited_reduction:.6},");
    let _ = writeln!(r, "    \"workgroup_reduction_fraction\": {workgroup_reduction:.6},");
    let _ = writeln!(r, "    \"sweep_wall_ms_cpu_incl_readback\": {sweep_wall_ms:.3}");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"cases\": [");
    for (i, row) in case_rows.iter().enumerate() {
        let _ = writeln!(r, "{row}{}", if i + 1 < case_rows.len() { "," } else { "" });
    }
    let _ = writeln!(r, "  ],");
    let _ = writeln!(r, "  \"depth_input\": \"known same-camera occluder plane raster: constant NDC depth screen rectangles rasterized into Depth32Float, reduced by NaniteHiZPyramid (max-depth), not previous-frame history\",");
    let _ = writeln!(r, "  \"limits\": [\"standalone hierarchy culler proof; not wired into VisBuf/editor/main view\", \"synthetic constant-depth screen occluder (no previous-frame temporal history)\", \"one hardware adapter; no GPU frame timing (wall CPU incl. readback only)\", \"single mesh / one instance; conservative sphere-AABB test can keep occluded fine clusters (conservative_occluded_but_kept)\"]");
    r.push_str("}\n");
    let receipt_path = args.out.join("receipt.json");
    fs::write(&receipt_path, &r)?;

    let readme = format!(
        "# Tessera G3t — conservative Hi-Z occlusion in the GPU hierarchy culler (v1)\n\n\
**Status:** {status}\n\n\
Run: `CARGO_TARGET_DIR=/tmp/foreplay-tessera-hiz-target cargo run --release -p foreplay-render --example tessera_gpu_hierarchy_hiz -- --out {}`\n\n\
See `receipt.json` for authoritative metrics. Mesh: {triangles} tris / {vertices} verts / {clusters} clusters (LOD counts {lod}).\n\n\
## Summary\n\n\
| metric | no Hi-Z | Hi-Z |\n|---|---:|---:|\n\
| selected clusters | {base_selected_total} | {hiz_selected_total} |\n\
| selected triangles | {base_tris_total} | {hiz_tris_total} |\n\
| visited hierarchy nodes | {base_visited_total} | {hiz_visited_total} |\n\
| dispatched workgroups | {base_workgroups_total} | {hiz_workgroups_total} |\n\n\
Reductions: selected {selected_pct:.2}%, triangles {triangle_pct:.2}%, visited {visited_pct:.2}%, workgroups {workgroup_pct:.2}%. Hi-Z tested {hiz_tested_total} / culled {hiz_culled_total} / skipped {hiz_skipped_total}. {n} synthetic cases.\n\n\
Checks: Hi-Z subset of no-Hi-Z {cases_subset}/{n}; CPU Hi-Z mirror matches GPU {cases_cpu_hiz_match}/{n}; no-Hi-Z CPU {cases_baseline_cpu_match}/{n} and flat {cases_baseline_flat_match}/{n}; deterministic {cases_deterministic}/{n}; zero ancestor overlap {cases_zero_overlap}/{n}; analytic no-false-cull {cases_analytic_ok}/{cases_analytic_applicable} ({analytic_clusters_checked_total} omitted cut clusters checked, {analytic_false_culls} false culls); conservative occluded-but-kept {conservative_misses_total}.\n\n\
The Hi-Z test is conservative: frustum-surviving nodes project their world AABB, read all depth-pyramid texels intersecting that box at a mip where it spans <= ~2 texels (max over covered blocks), and reject only when the nearest NDC depth exceeds the max depth plus bias. Skipped on near-plane crossing, off-screen/out-of-[0,1] depth. See the source for the exact predicate.\n\n\
Limits: standalone proof; synthetic constant-depth occluder raster; no previous-frame temporal history; single mesh/one instance; one hardware adapter; wall timing includes readback, not GPU timing; no VisBuf/editor/main-view changes.\n",
        args.out.display(),
        status = if all_ok { "all checks passed" } else { "CHECKS FAILED — see receipt" },
        triangles = triangle_count,
        vertices = vertex_count,
        clusters = mesh.total_clusters(),
        lod = format!("{:?}", mesh.lod_cluster_counts),
        selected_pct = selected_reduction * 100.0,
        triangle_pct = triangle_reduction * 100.0,
        visited_pct = visited_reduction * 100.0,
        workgroup_pct = workgroup_reduction * 100.0,
    );
    fs::write(args.out.join("README.md"), readme)?;

    println!("wrote {}", receipt_path.display());
    if !all_ok {
        return Err("one or more Hi-Z proof checks failed (see receipt.json)".into());
    }
    Ok(())
}

