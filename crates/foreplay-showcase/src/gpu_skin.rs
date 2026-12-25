//! GPU linear-blend skinning for imported characters in live play.
//!
//! Each skinned part's bind-pose vertices and weights go to the GPU once; per
//! frame only the joint matrices are written, and one compute dispatch per
//! drawn part writes the posed vertices into a shared per-frame vertex buffer
//! that the dynamic draws read (indices come from the bind mesh's own buffer).
//! Before this the CPU skinned every visible person into new meshes and
//! streamed 300-400k vertices a frame to the GPU.
//!
//! `FP_GPU_SKIN=0` keeps the CPU path.

use crate::mesh::Vertex;
use bevy_math::Mat4;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Whether characters should hand their joint matrices to the renderer
/// instead of skinning on the CPU (set by the renderer when it can).
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Turn GPU skinning on for the whole process unless `FP_GPU_SKIN=0` (live
/// hosts and play scripts call this; tests keep the CPU path).
pub fn enable_from_env() {
    let on = std::env::var("FP_GPU_SKIN").map_or(true, |v| v != "0");
    ENABLED.store(on, Ordering::Relaxed);
}

/// A skinned mesh's bind pose: uploaded once per `Arc` (its pointer is the key).
pub trait SkinSource: Send + Sync {
    /// Bind-pose vertices.
    fn vertices(&self) -> &[Vertex];
    /// Per vertex: four joint indices and four weights (joints at or past
    /// `joints` must carry zero weight).
    fn influences(&self) -> Vec<([u32; 4], [f32; 4])>;
}

/// A draw whose `mesh` is the bind pose of `source`, skinned on the GPU.
#[derive(Clone)]
pub struct SkinRef {
    pub source: Arc<dyn SkinSource>,
    /// Joint skinning matrices (`global * inverse_bind`) for this frame.
    pub mats: Arc<Vec<Mat4>>,
}

const WORDS: u32 = (std::mem::size_of::<Vertex>() / 4) as u32;
const JOB_STRIDE: u64 = 256;

const SHADER: &str = r#"
struct Job { count: u32, mat_base: u32, dst_base: u32, words: u32 }
@group(0) @binding(0) var<uniform> job: Job;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> wts: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> mats: array<mat4x4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= job.count) { return; }
    let s = i * job.words;
    let d = (job.dst_base + i) * job.words;
    for (var k = 6u; k < job.words; k = k + 1u) {
        dst[d + k] = src[s + k];
    }
    let jn = wts[i * 2u];
    let w = bitcast<vec4<f32>>(wts[i * 2u + 1u]);
    var m = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var k = 0u; k < 4u; k = k + 1u) {
        if (w[k] > 0.0) {
            m = m + mats[job.mat_base + jn[k]] * w[k];
        }
    }
    let p = vec3<f32>(bitcast<f32>(src[s]), bitcast<f32>(src[s + 1u]), bitcast<f32>(src[s + 2u]));
    let n = vec3<f32>(bitcast<f32>(src[s + 3u]), bitcast<f32>(src[s + 4u]), bitcast<f32>(src[s + 5u]));
    let op = (m * vec4<f32>(p, 1.0)).xyz;
    var on = (m * vec4<f32>(n, 0.0)).xyz;
    let l = length(on);
    on = select(vec3<f32>(0.0), on / l, l > 1e-12);
    dst[d] = bitcast<u32>(op.x);
    dst[d + 1u] = bitcast<u32>(op.y);
    dst[d + 2u] = bitcast<u32>(op.z);
    dst[d + 3u] = bitcast<u32>(on.x);
    dst[d + 4u] = bitcast<u32>(on.y);
    dst[d + 5u] = bitcast<u32>(on.z);
}
"#;

struct Source {
    _source: Weak<dyn SkinSource>,
    verts: wgpu::Buffer,
    wts: wgpu::Buffer,
    count: u32,
    /// Bind group for the current generation of the shared buffers.
    bg: Option<(u64, wgpu::BindGroup)>,
    last: u64,
}

struct Job {
    source: usize,
    count: u32,
    mat_base: u32,
    dst_base: u32,
}

/// Renderer side: bind-pose sources, this frame's jobs and the shared buffers.
pub struct GpuSkinner {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    sources: HashMap<usize, Source>,
    jobs: Vec<Job>,
    mats: Vec<Mat4>,
    mats_buf: Option<(wgpu::Buffer, u64)>,
    params_buf: Option<(wgpu::Buffer, u64)>,
    out: Option<(wgpu::Buffer, u64)>,
    generation: u64,
    frame: u64,
    vertices: u32,
    logged: bool,
}

impl GpuSkinner {
    pub fn new(device: &wgpu::Device) -> Self {
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu skin"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(16) },
                    count: None,
                },
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gpu skin"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("gpu skin"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu skin"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { pipeline, bgl, sources: HashMap::new(), jobs: Vec::new(), mats: Vec::new(), mats_buf: None, params_buf: None, out: None, generation: 0, frame: 0, vertices: 0, logged: false }
    }

    /// Start a frame: forget last frame's jobs, drop sources unseen for ~4 s.
    pub fn begin(&mut self) {
        self.frame += 1;
        self.jobs.clear();
        self.mats.clear();
        self.vertices = 0;
        let f = self.frame;
        self.sources.retain(|_, s| s.last + 480 > f);
    }

    /// Queue one skinned part; returns the base vertex of its posed copy in
    /// [`Self::out_buffer`].
    pub fn add(&mut self, device: &wgpu::Device, skin: &SkinRef) -> u32 {
        let key = Arc::as_ptr(&skin.source) as *const () as usize;
        let frame = self.frame;
        let nj = skin.mats.len() as u32;
        let src = self.sources.entry(key).or_insert_with(|| {
            use wgpu::util::DeviceExt;
            let v = skin.source.vertices();
            let verts = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("skin bind verts"), contents: bytemuck::cast_slice(v), usage: wgpu::BufferUsages::STORAGE });
            let infl = skin.source.influences();
            let w: Vec<[u32; 4]> = infl
                .iter()
                .flat_map(|(j, w)| {
                    // joints past the matrix list get no weight (the CPU paths skip them too)
                    let ok = |k: usize| j[k] < nj && w[k] > 0.0;
                    [std::array::from_fn(|k| if ok(k) { j[k] } else { 0 }), std::array::from_fn(|k| if ok(k) { w[k].to_bits() } else { 0 })]
                })
                .collect();
            let w = if w.is_empty() { vec![[0u32; 4]; 2] } else { w };
            let wts = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("skin weights"), contents: bytemuck::cast_slice(&w), usage: wgpu::BufferUsages::STORAGE });
            Source { _source: Arc::downgrade(&skin.source), verts, wts, count: v.len().min(infl.len()) as u32, bg: None, last: frame }
        });
        src.last = frame;
        let base = self.vertices;
        self.jobs.push(Job { source: key, count: src.count, mat_base: self.mats.len() as u32, dst_base: base });
        self.mats.extend_from_slice(&skin.mats);
        self.vertices += src.count;
        base
    }

    /// Posed vertices of this frame's parts (valid after [`Self::encode`]).
    pub fn out_buffer(&self) -> Option<&wgpu::Buffer> {
        self.out.as_ref().map(|(b, _)| b)
    }

    pub fn vertices(&self) -> u32 {
        self.vertices
    }

    /// Upload this frame's matrices and job parameters and record the dispatches.
    pub fn encode(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder) {
        if self.jobs.is_empty() {
            return;
        }
        if !self.logged {
            self.logged = true;
            eprintln!("[gpu skin] {} parts, {} vertices skinned on the GPU", self.jobs.len(), self.vertices);
        }
        let mut grown = false;
        let mut grow = |slot: &mut Option<(wgpu::Buffer, u64)>, need: u64, usage: wgpu::BufferUsages, label: &str| {
            if slot.as_ref().is_none_or(|(_, cap)| *cap < need) {
                let cap = need.next_power_of_two().max(65536);
                *slot = Some((device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: cap, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap));
                grown = true;
            }
        };
        grow(&mut self.mats_buf, (self.mats.len() * 64) as u64, wgpu::BufferUsages::STORAGE, "skin mats");
        grow(&mut self.params_buf, self.jobs.len() as u64 * JOB_STRIDE, wgpu::BufferUsages::UNIFORM, "skin jobs");
        grow(&mut self.out, self.vertices.max(1) as u64 * WORDS as u64 * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX, "skinned verts");
        if grown {
            self.generation += 1;
        }
        let (Some((mats_buf, _)), Some((params, _)), Some((out, _))) = (&self.mats_buf, &self.params_buf, &self.out) else { return };
        let m: Vec<[[f32; 4]; 4]> = self.mats.iter().map(|m| m.to_cols_array_2d()).collect();
        queue.write_buffer(mats_buf, 0, bytemuck::cast_slice(&m));
        let mut p = vec![0u8; self.jobs.len() * JOB_STRIDE as usize];
        for (k, j) in self.jobs.iter().enumerate() {
            let w = [j.count, j.mat_base, j.dst_base, WORDS];
            p[k * JOB_STRIDE as usize..k * JOB_STRIDE as usize + 16].copy_from_slice(bytemuck::cast_slice(&w));
        }
        queue.write_buffer(params, 0, &p);
        let generation = self.generation;
        for j in &self.jobs {
            let Some(s) = self.sources.get_mut(&j.source) else { continue };
            if s.bg.as_ref().is_none_or(|(g, _)| *g != generation) {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gpu skin"),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: params, offset: 0, size: wgpu::BufferSize::new(16) }) },
                        wgpu::BindGroupEntry { binding: 1, resource: s.verts.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: s.wts.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: mats_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: out.as_entire_binding() },
                    ],
                });
                s.bg = Some((generation, bg));
            }
        }
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gpu skin"), timestamp_writes: None });
        cp.set_pipeline(&self.pipeline);
        for (k, j) in self.jobs.iter().enumerate() {
            let Some((_, bg)) = self.sources.get(&j.source).and_then(|s| s.bg.as_ref()) else { continue };
            cp.set_bind_group(0, bg, &[(k as u64 * JOB_STRIDE) as u32]);
            cp.dispatch_workgroups(j.count.div_ceil(64), 1, 1);
        }
    }
}
