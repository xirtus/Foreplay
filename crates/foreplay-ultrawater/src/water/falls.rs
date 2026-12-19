//! Port of `src/water/Falls.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! the 16 m waterfall. Three translucent free-falling sheets (89 columns x
//! 46 rows each, ordered far-to-near about eye level), 15 detached round
//! spouts (5-sided tubes), and 4096 ballistic spray / mist sprites (wall
//! wisps, falling feathers and drops, impact plume and vapour, and the splash
//! arcs of the two upper shelves). All geometry is procedural in the vertex
//! shader; it reads the river's current field and shares its group 1
//! (refracted scene + resolved depth). Premultiplied blending, no depth write.
//! WGSL: `shaders/falls.wgsl` (exact upstream `FALLS_WGSL`).

use crate::engine::bind;
use crate::engine::samplers::Samplers;
use crate::water::river_surface::RiverSurface;
use wgpu::ShaderStages as S;
use wgpu::TextureViewDimension as D;

/// `FALLS_WGSL`.
pub const FALLS_WGSL: &str = include_str!("../../shaders/falls.wgsl");

const ROWS: u32 = 45;
const COLUMNS: u32 = 88;
const LAYERS: u32 = 3;
const SPRAY: u32 = 4096;
const BACK_MIST: u32 = 24;
const SIDES: u32 = 5;
/// `SPOUTS.length`.
const SPOUTS: u32 = 15;

/// What `new Falls(device, sharedBuf, foamView, samplers, sky, shadows, river)` reads.
pub struct FallsInputs<'a> {
    pub shared_buf: &'a wgpu::Buffer,
    pub foam: &'a wgpu::TextureView,
    pub samplers: &'a Samplers,
    pub sky_cube: &'a wgpu::TextureView,
    pub sun_depth: &'a wgpu::TextureView,
}

/// `Falls`.
pub struct Falls {
    group: wgpu::BindGroup,
    /// `curtain` pipeline (triangle strips).
    pub curtain: wgpu::RenderPipeline,
    plume: wgpu::RenderPipeline,
}

impl Falls {
    /// `new Falls(device, sharedBuf, foamView, samplers, sky, shadows, river)`.
    pub fn new(device: &wgpu::Device, inp: &FallsInputs<'_>, river: &RiverSurface) -> Self {
        let (v, f, both) = (S::VERTEX, S::FRAGMENT, S::VERTEX_FRAGMENT);
        let bgl = bind::layout(device, "uw-falls-g0", &[
            bind::uniform(0, both),
            bind::tex(1, f, D::D2),
            bind::sampler(2, f, wgpu::SamplerBindingType::Filtering),
            bind::tex(3, both, D::Cube),
            bind::sampler(4, both, wgpu::SamplerBindingType::Filtering),
            bind::depth(5, v),
            bind::sampler(6, v, wgpu::SamplerBindingType::Comparison),
            bind::tex(7, f, D::D2),
        ]);
        let s = inp.samplers;
        let group = bind::group(device, "uw-falls", &bgl, &[
            inp.shared_buf.as_entire_binding(),
            bind::view(inp.foam),
            bind::samp(&s.lin_rep),
            bind::view(inp.sky_cube),
            bind::samp(&s.lin_clamp),
            bind::view(inp.sun_depth),
            bind::samp(&s.cmp),
            bind::view(&river.field_view),
        ]);
        // The river updates its group 1 when the opaque targets resize; reuse it.
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("Falls"), bind_group_layouts: &[Some(&bgl), Some(&river.layouts[1])], immediate_size: 0 });
        let module = bind::module(device, "Falls", crate::uw_wgsl!("falls.wgsl")); // uw5-surf: live text (only `jetWater` added to WaterShared)
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let pipeline = |name: &str, topology| {
            let (vs, fs) = (format!("vs_{name}"), format!("fs_{name}"));
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&format!("Falls {name}")),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some(&vs), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(&fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState { topology, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        };
        let curtain = pipeline("curtain", wgpu::PrimitiveTopology::TriangleStrip);
        let plume = pipeline("plume", wgpu::PrimitiveTopology::TriangleList);
        Self { group, curtain, plume }
    }

    /// `draw(pass)`: wall mist, then the sheets and spouts, then the spray.
    /// `river_frame` = `this.river.frame` (call after `river.draw`).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, river_frame: &wgpu::BindGroup) {
        pass.set_pipeline(&self.plume);
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_bind_group(1, river_frame, &[]);
        pass.draw(0..3, 0..BACK_MIST);
        pass.set_pipeline(&self.curtain);
        pass.draw(0..2 * (COLUMNS + 1), 0..(ROWS + 1) * LAYERS + SPOUTS * SIDES);
        pass.set_pipeline(&self.plume);
        pass.draw(0..3, BACK_MIST..SPRAY);
    }
}
