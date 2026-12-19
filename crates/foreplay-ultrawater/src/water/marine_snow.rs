//! Port of `src/water/MarineSnow.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! 6000 camera-wrapping specks of underwater particulate in a 24 m box, drawn
//! as 1..4 px discs inside screen-space triangles. Alpha encodes the speck's
//! distance (0.0001..0.5 = metres / 100) so the underwater pass fogs each one
//! at its own range. WGSL: `shaders/marine_snow.wgsl` (exact upstream text).

use crate::engine::bind;
use crate::scene::js_math::lcg;

/// `MARINE_SNOW_WGSL`.
pub const MARINE_SNOW_WGSL: &str = include_str!("../../shaders/marine_snow.wgsl");

/// The seed table (`count` vec4s: xyz in [0, 1), w = 0), LCG from seed 3.
pub fn marine_snow_seeds(count: usize) -> Vec<f32> {
    let mut data = vec![0f32; count * 4];
    let mut s = 3u32;
    let mut next = || {
        s = lcg(s, 1664525, 1013904223);
        (s as f64 / 4294967296.0) as f32
    };
    for i in 0..count {
        data[i * 4] = next();
        data[i * 4 + 1] = next();
        data[i * 4 + 2] = next();
    }
    data
}

/// `MarineSnow`.
pub struct MarineSnow {
    pub count: u32,
    /// Drawn only when the camera is near or below the surface (`frameNearSurface`).
    pub visible: bool,
    _seed_buf: wgpu::Buffer,
    pipeline: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
}

impl MarineSnow {
    /// `new MarineSnow(device, sharedBuf, count = 6000)`.
    pub fn new(device: &wgpu::Device, shared: &wgpu::Buffer, count: u32) -> Self {
        use wgpu::util::DeviceExt;
        let seed_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uw-marine-snow-seeds"),
            contents: bytemuck::cast_slice(&marine_snow_seeds(count as usize)),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let v = wgpu::ShaderStages::VERTEX;
        let bgl = bind::layout(device, "uw-marine-snow", &[bind::uniform(0, v), bind::storage(1, v, true)]);
        let module = bind::module(device, "uw-marine-snow", crate::uw_wgsl!("marine_snow.wgsl")) /* uw4-live */;
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("uw-marine-snow"),
            layout: Some(&bind::pipeline_layout(device, &bgl)),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_snow"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_snow"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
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
        });
        let bg = bind::group(device, "uw-marine-snow", &bgl, &[shared.as_entire_binding(), seed_buf.as_entire_binding()]);
        Self { count, visible: false, _seed_buf: seed_buf, pipeline, bg }
    }

    /// `draw(renderPass)`: inside the 1x transparent pass (rgba16float + depth32float).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if !self.visible {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bg, &[]);
        pass.draw(0..3, 0..self.count);
    }
}
