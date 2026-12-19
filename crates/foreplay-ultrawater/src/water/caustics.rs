//! Port of `src/water/Caustics.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! wave-driven caustics by area-ratio splatting (after Evan Wallace). A grid
//! aligned with the 12 m cascade's slope mip is refracted to three receiver
//! depths and splatted additively (4x MSAA, resolved, then mipmapped): near
//! 512² (1.5 m, R), deep 256² (4 m in R, 10 m in G). Receivers (terrain,
//! shoal, underwater pass) sample `near_view` / `deep_view`; they are drawn
//! by their own systems. WGSL: `shaders/caustics.wgsl` (exact upstream text).

use crate::engine::bind;
use crate::gpu::mipgen::{MipGenerator, MipPlan};
use crate::water::ocean_sim::{OceanSim, CASCADE_LENGTHS, N};

/// `CAUSTICS_WGSL`.
pub const CAUSTICS_WGSL: &str = include_str!("../../shaders/caustics.wgsl");

const L: f64 = CASCADE_LENGTHS[2] as f64;
const ETA: f64 = 1.0 / 1.33;
const TARGETS: [u32; 2] = [512, 256];

/// `SHALLOW`, `DEEP`, `BOTH` (`src/scene/waterVisibility.js`): target bit mask.
pub const SHALLOW: u32 = 1;
pub const DEEP: u32 = 2;
pub const BOTH: u32 = SHALLOW | DEEP;

/// One `CAUSTIC_SLICES` entry.
#[derive(Clone, Copy, Debug)]
pub struct CausticSlice {
    pub depth: f64,
    pub target: usize,
    pub channel: usize,
    pub cells: u32,
    pub margin: u32,
}

/// `CAUSTIC_SLICES`.
pub const CAUSTIC_SLICES: [CausticSlice; 3] = [
    CausticSlice { depth: 1.5, target: 0, channel: 0, cells: 128, margin: 6 },
    CausticSlice { depth: 4.0, target: 1, channel: 0, cells: 64, margin: 7 },
    CausticSlice { depth: 10.0, target: 1, channel: 1, cells: 32, margin: 8 },
];

/// `buildCausticGrid({ cells, margin })` output.
#[derive(Clone, Debug)]
pub struct CausticGrid {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    pub lod: u32,
}

/// `buildCausticGrid({ cells, margin })`: (cells + 2 margin)² quads, indexed in 8x8 tiles.
pub fn build_caustic_grid(cells: u32, margin: u32) -> CausticGrid {
    assert!(cells.is_power_of_two() && cells <= N, "Caustic grid must align with an ocean slope mip");
    let lod = (N / cells).trailing_zeros();
    let span = cells + 2 * margin;
    let cols = span + 1;
    let mut verts = Vec::with_capacity((cols * cols * 2) as usize);
    for y in 0..=span {
        for x in 0..=span {
            verts.push((x as f64 - span as f64 * 0.5) as f32);
            verts.push((y as f64 - span as f64 * 0.5) as f32);
        }
    }
    let mut indices = Vec::with_capacity((span * span * 6) as usize);
    let tile = 8;
    for row in (0..span).step_by(tile) {
        for col in (0..span).step_by(tile) {
            let (y_end, x_end) = ((row + tile as u32).min(span), (col + tile as u32).min(span));
            for y in row..y_end {
                for x in col..x_end {
                    let a = y * cols + x;
                    let (b, c) = (a + 1, a + cols);
                    let d = c + 1;
                    indices.extend([c, a, d, a, b, d]);
                }
            }
        }
    }
    CausticGrid { verts, indices, lod }
}

struct Target {
    msaa_view: wgpu::TextureView,
    mip0_view: wgpu::TextureView,
    view: wgpu::TextureView,
    mip_plan: MipPlan,
    tex: wgpu::Texture,
}

struct GpuSlice {
    s: CausticSlice,
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    u_buf: wgpu::Buffer,
    u_f32: [f32; 16],
    bg: wgpu::BindGroup,
}

/// `WaveCaustics`.
pub struct WaveCaustics {
    queue: wgpu::Queue,
    pub flat: bool,
    pipeline: wgpu::RenderPipeline,
    targets: Vec<Target>,
    slices: Vec<GpuSlice>,
    last: Option<[f32; 3]>,
    /// Targets whose mips must be rebuilt (`_needsMipgen`).
    pub needs_mipgen: u32,
}

impl WaveCaustics {
    /// `new WaveCaustics(device, ocean, mipgen, samplers)`: seeds both targets flat (1.0).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, ocean: &OceanSim, mipgen: &mut MipGenerator, lin_rep: &wgpu::Sampler) -> Self {
        use wgpu::ShaderStages as S;
        let bgl = bind::layout(device, "uw-caustics", &[
            bind::uniform(0, S::VERTEX | S::FRAGMENT),
            bind::tex(1, S::VERTEX, wgpu::TextureViewDimension::D2Array),
            bind::sampler(2, S::VERTEX, wgpu::SamplerBindingType::Filtering),
        ]);
        let module = bind::module(device, "uw-caustics", CAUSTICS_WGSL);
        let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("uw-caustics"),
            layout: Some(&bind::pipeline_layout(device, &bgl)),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_caustics"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 }],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_caustics"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState { color: add, alpha: add }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: 4, ..Default::default() },
            multiview_mask: None,
            cache: None,
        });
        let targets = TARGETS
            .iter()
            .enumerate()
            .map(|(idx, &res)| {
                let mip_count = res.ilog2() + 1;
                let mk = |label: &str, mips: u32, samples: u32, usage| {
                    device.create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
                        mip_level_count: mips,
                        sample_count: samples,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage,
                        view_formats: &[],
                    })
                };
                use wgpu::TextureUsages as T;
                let name = if idx == 0 { "uw-caustics-near" } else { "uw-caustics-deep" };
                let tex = mk(name, mip_count, 1, T::RENDER_ATTACHMENT | T::TEXTURE_BINDING | T::STORAGE_BINDING | T::COPY_SRC);
                let msaa = mk(&format!("{name}-msaa"), 1, 4, T::RENDER_ATTACHMENT);
                let mip_plan = mipgen.prepare_pow2(&tex, res, res, mip_count, 1, wgpu::TextureFormat::Rgba16Float);
                Target {
                    msaa_view: msaa.create_view(&Default::default()),
                    mip0_view: tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_mip_level: 0, mip_level_count: Some(1), ..Default::default() }),
                    view: tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_mip_level: 0, mip_level_count: Some(mip_count), ..Default::default() }),
                    mip_plan,
                    tex,
                }
            })
            .collect();
        use wgpu::util::DeviceExt;
        let slices = CAUSTIC_SLICES
            .iter()
            .map(|&s| {
                let g = build_caustic_grid(s.cells, s.margin);
                let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("uw-caustics-vb"), contents: bytemuck::cast_slice(&g.verts), usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST });
                let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("uw-caustics-ib"), contents: bytemuck::cast_slice(&g.indices), usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST });
                let u_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-caustics-u"), size: 64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                let mut u_f32 = [0f32; 16];
                u_f32[4] = s.cells as f32;
                u_f32[5] = g.lod as f32;
                u_f32[6] = ((s.margin as f64 - 1.0) / s.cells as f64) as f32;
                u_f32[7] = TARGETS[s.target] as f32;
                u_f32[8 + s.channel] = 1.0;
                let bg = bind::group(device, "uw-caustics", &bgl, &[u_buf.as_entire_binding(), bind::view(ocean.slope_view()), bind::samp(lin_rep)]);
                GpuSlice { s, vb, ib, index_count: g.indices.len() as u32, u_buf, u_f32, bg }
            })
            .collect();
        let mut me = Self { queue: queue.clone(), flat: false, pipeline, targets, slices, last: None, needs_mipgen: 0 };
        let mut enc = device.create_command_encoder(&Default::default());
        me.encode_render(&mut enc, [0.0, -1.0, 0.0], BOTH);
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            me.encode_mips(&mut cp);
        }
        queue.submit([enc.finish()]);
        me
    }

    /// `nearView`: 512² near target (R = 1.5 m), full mip chain.
    pub fn near_view(&self) -> &wgpu::TextureView {
        &self.targets[0].view
    }

    /// The near (0) or deep (1) target texture, e.g. for readback.
    pub fn target_texture(&self, i: usize) -> &wgpu::Texture {
        &self.targets[i].tex
    }

    /// `deepView`: 256² deep target (R = 4 m, G = 10 m), full mip chain.
    pub fn deep_view(&self) -> &wgpu::TextureView {
        &self.targets[1].view
    }

    /// `encodeRender(encoder, sunDir, mask)`: draw only the depth bands with
    /// visible receivers (`mask` of [`SHALLOW`] / [`DEEP`]). With the sun below
    /// the horizon both targets are cleared to a neutral 1.0 once.
    pub fn encode_render(&mut self, encoder: &mut wgpu::CommandEncoder, sun_dir: [f32; 3], mask: u32) {
        let up = sun_dir[1] > 0.0;
        let mask = if up { mask } else if self.flat { 0 } else { BOTH };
        self.needs_mipgen = mask;
        if mask == 0 {
            return;
        }
        self.flat = !up;
        if up && self.last != Some(sun_dir) {
            self.last = Some(sun_dir);
            let [x, y, z] = sun_dir.map(f64::from);
            let mut len = crate::scene::js_math::hypot3(x, y, z);
            if len == 0.0 {
                len = 1.0;
            }
            let (sx, sy, sz) = (x / len, y / len, z / len);
            let k = 1.0 - ETA * ETA * 0f64.max(1.0 - sy * sy);
            let rfy = k.max(0.0).sqrt().max(0.05);
            let flat_x = (-ETA * sx) / rfy;
            let flat_z = (-ETA * sz) / rfy;
            for s in &mut self.slices {
                s.u_f32[0] = sx as f32;
                s.u_f32[1] = sy as f32;
                s.u_f32[2] = sz as f32;
                s.u_f32[3] = (s.s.depth / L) as f32;
                s.u_f32[12] = flat_x as f32;
                s.u_f32[13] = flat_z as f32;
                self.queue.write_buffer(&s.u_buf, 0, bytemuck::cast_slice(&s.u_f32));
            }
        }
        let clear = if up { wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 } } else { wgpu::Color::WHITE };
        for (ti, t) in self.targets.iter().enumerate() {
            if mask & (1 << ti) == 0 {
                continue;
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("uw-caustics"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.msaa_view,
                    depth_slice: None,
                    resolve_target: Some(&t.mip0_view),
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Discard },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if up {
                pass.set_pipeline(&self.pipeline);
                for s in self.slices.iter().filter(|s| s.s.target == ti) {
                    pass.set_bind_group(0, &s.bg, &[]);
                    pass.set_vertex_buffer(0, s.vb.slice(..));
                    pass.set_index_buffer(s.ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..s.index_count, 0, 0..1);
                }
            }
        }
    }

    /// `encodeMips(computePass)`: rebuild the pyramids of the targets drawn this frame.
    pub fn encode_mips(&mut self, pass: &mut wgpu::ComputePass<'_>) {
        if self.needs_mipgen == 0 {
            return;
        }
        for (i, t) in self.targets.iter().enumerate() {
            if self.needs_mipgen & (1 << i) != 0 {
                MipGenerator::encode(pass, &t.mip_plan);
            }
        }
        self.needs_mipgen = 0;
    }
}
