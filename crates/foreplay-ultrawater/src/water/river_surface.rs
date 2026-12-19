//! Port of `src/water/RiverSurface.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! the lower river and plunge pool (a 144 x 512 cell grid with no vertex
//! buffer, displaced by `poolWave` over the baked current field) and the
//! elevated headwater channel (the terrain's `valley.headwaters` bed profile,
//! advected by travel time up to the brink of the falls). Both shade with
//! refraction of the opaque scene, the planar reflection at y = 0 (pool
//! only), the sky cube, sun/floater shadows and the foam texture.
//! WGSL: `shaders/river.wgsl` (exact upstream `RIVER_WGSL`).
#![allow(clippy::too_many_arguments)]

use crate::engine::bind;
use crate::engine::frustum::aabb_in_frustum;
use crate::engine::samplers::Samplers;
use crate::scene::terrain::headwaters::Headwaters;
use crate::scene::terrain::rocks::ShoreRock;
use crate::scene::terrain::valley::{river_center, river_half_width};
use crate::water::river_field::{bake_river_field, H, W};
use crate::water::shore_map::f32_to_f16_array;
use wgpu::ShaderStages as S;
use wgpu::TextureViewDimension as D;

/// `RIVER_WGSL`.
pub const RIVER_WGSL: &str = include_str!("../../shaders/river.wgsl");

/// `POOL_COLUMNS` (Falls.js): the pool grid's columns.
pub const POOL_COLUMNS: u32 = 144;
const COLS: u32 = POOL_COLUMNS;
const ROWS: u32 = 512;

/// `gridIndices()`: two triangles per cell, rows of `COLS + 1` implicit vertices.
pub fn grid_indices() -> Vec<u32> {
    let mut out = Vec::with_capacity((COLS * ROWS * 6) as usize);
    for j in 0..ROWS {
        for i in 0..COLS {
            let a = j * (COLS + 1) + i;
            let b = a + COLS + 1;
            out.extend_from_slice(&[a, b, a + 1, b, b + 1, a + 1]);
        }
    }
    out
}

/// What `new RiverSurface(device, shared, ocean, sky, foam, shadows, samplers, valley)` reads.
pub struct RiverInputs<'a> {
    /// `shared` (`WaterShared`, 2128 B).
    pub shared_buf: &'a wgpu::Buffer,
    /// `ocean.currentSlopeView` (2d-array).
    pub ocean_slope: &'a wgpu::TextureView,
    /// `sky.cube`.
    pub sky_cube: &'a wgpu::TextureView,
    /// `foam` (`tex.foam`).
    pub foam: &'a wgpu::TextureView,
    /// `shadows.sunDepthView` / `shadows.floatDepthView`.
    pub sun_depth: &'a wgpu::TextureView,
    pub float_depth: &'a wgpu::TextureView,
    pub samplers: &'a Samplers,
    /// `valley.heightAt`.
    pub height_at: &'a dyn Fn(f64, f64) -> f64,
    /// `valley.rocks`.
    pub rocks: &'a [ShoreRock],
    /// `valley.headwaters`.
    pub headwaters: &'a Headwaters,
}

/// `RiverSurface`.
pub struct RiverSurface {
    device: wgpu::Device,
    _field: wgpu::Texture,
    /// `fieldView` (Falls samples it too).
    pub field_view: wgpu::TextureView,
    index: wgpu::Buffer,
    count: u32,
    /// `layouts` (group 1 is shared with Falls).
    pub layouts: [wgpu::BindGroupLayout; 2],
    pipe: wgpu::RenderPipeline,
    upper_pipe: wgpu::RenderPipeline,
    upper_vb: wgpu::Buffer,
    upper_ib: wgpu::Buffer,
    upper_count: u32,
    fixed: wgpu::BindGroup,
    /// `frame`: group 1 with the frame's colour / depth / reflection and their key.
    frame: Option<(wgpu::BindGroup, [wgpu::TextureView; 3])>,
}

impl RiverSurface {
    /// `new RiverSurface(device, shared, ocean, sky, foam, shadows, samplers, valley)`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, inp: &RiverInputs<'_>) -> Self {
        use wgpu::util::DeviceExt;
        let currents = bake_river_field(inp.height_at, river_center, river_half_width, inp.rocks);
        let field = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("River currents"),
            size: wgpu::Extent3d { width: W as u32, height: H as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            field.as_image_copy(),
            bytemuck::cast_slice(&f32_to_f16_array(&currents)),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W as u32 * 8), rows_per_image: None },
            wgpu::Extent3d { width: W as u32, height: H as u32, depth_or_array_layers: 1 },
        );
        let grid = grid_indices();
        let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("River grid"), contents: bytemuck::cast_slice(&grid), usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST });
        let module = bind::module(device, "Current and pool optics", RIVER_WGSL);
        let (f, vf) = (S::FRAGMENT, S::VERTEX_FRAGMENT);
        let filtering = wgpu::SamplerBindingType::Filtering;
        let layouts = [
            bind::layout(device, "uw-river-g0", &[
                bind::uniform(0, vf),
                bind::sampler(1, f, filtering),
                bind::sampler(2, vf, filtering),
                bind::sampler(3, f, wgpu::SamplerBindingType::Comparison),
                bind::tex(4, vf, D::D2),
                bind::tex(5, f, D::D2Array),
                bind::tex(6, f, D::D2),
                bind::tex(7, f, D::Cube),
                bind::depth(8, f),
                bind::depth(9, f),
            ]),
            bind::layout(device, "uw-river-g1", &[bind::tex(0, f, D::D2), bind::depth(1, f), bind::tex(2, f, D::D2)]),
        ];
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("River"), bind_group_layouts: &[Some(&layouts[0]), Some(&layouts[1])], immediate_size: 0 });
        let attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 20, shader_location: 2 },
        ];
        let upper_buffers = [Some(wgpu::VertexBufferLayout { array_stride: 32, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })];
        let pipeline = |label: &str, vs: &str, fs: &str, buffers: &[Option<wgpu::VertexBufferLayout>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        };
        let pipe = pipeline("River", "vs", "fs", &[]);
        let upper_pipe = pipeline("Headwaters", "vs_upper", "fs_upper", &upper_buffers);
        let hw = inp.headwaters;
        let upper_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("Headwater bed profile"), contents: bytemuck::cast_slice(&hw.vertices), usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST });
        // WebGPU writeBuffer pads to 4 bytes; keep the u16 index data the same length.
        let mut ib_bytes: Vec<u8> = bytemuck::cast_slice(&hw.indices).to_vec();
        ib_bytes.resize(ib_bytes.len().next_multiple_of(4), 0);
        let upper_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("Headwater indices"), contents: &ib_bytes, usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST });
        let field_view = field.create_view(&Default::default());
        let s = inp.samplers;
        let fixed = bind::group(device, "uw-river-fixed", &layouts[0], &[
            inp.shared_buf.as_entire_binding(),
            bind::samp(&s.lin_rep),
            bind::samp(&s.lin_clamp),
            bind::samp(&s.cmp),
            bind::view(&field_view),
            bind::view(inp.ocean_slope),
            bind::view(inp.foam),
            bind::view(inp.sky_cube),
            bind::view(inp.sun_depth),
            bind::view(inp.float_depth),
        ]);
        Self {
            device: device.clone(),
            _field: field,
            field_view,
            index,
            count: grid.len() as u32,
            layouts,
            pipe,
            upper_pipe,
            upper_vb,
            upper_ib,
            upper_count: hw.indices.len() as u32,
            fixed,
            frame: None,
        }
    }

    /// `group(1, [color, depth, reflection])`, rebuilt when a view changes.
    pub fn sync_frame(&mut self, color: &wgpu::TextureView, depth: &wgpu::TextureView, reflection: &wgpu::TextureView) {
        let key = [color.clone(), depth.clone(), reflection.clone()];
        if self.frame.as_ref().is_none_or(|(_, k)| *k != key) {
            let g = bind::group(&self.device, "uw-river-frame", &self.layouts[1], &[bind::view(color), bind::view(depth), bind::view(reflection)]);
            self.frame = Some((g, key));
        }
    }

    /// `river.frame` (Falls binds it as its group 1).
    pub fn frame_group(&self) -> Option<&wgpu::BindGroup> {
        self.frame.as_ref().map(|(g, _)| g)
    }

    /// `draw(pass, color, depth, reflection, planes)`. Returns whether the
    /// headwater channel was drawn (its AABB intersects `planes`).
    pub fn draw(&mut self, pass: &mut wgpu::RenderPass<'_>, color: &wgpu::TextureView, depth: &wgpu::TextureView, reflection: &wgpu::TextureView, planes: Option<&[f32; 24]>) -> bool {
        self.sync_frame(color, depth, reflection);
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &self.fixed, &[]);
        pass.set_bind_group(1, self.frame_group(), &[]);
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.count, 0, 0..1);
        if planes.is_none_or(|p| aabb_in_frustum(p, -25.0, 16.0, -224.0, 25.0, 80.0, 0.0)) {
            pass.set_pipeline(&self.upper_pipe);
            pass.set_vertex_buffer(0, self.upper_vb.slice(..));
            pass.set_index_buffer(self.upper_ib.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..self.upper_count, 0, 0..1);
            return true;
        }
        false
    }
}
