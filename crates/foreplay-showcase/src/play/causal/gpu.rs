//! GPU side of the causal fields: sorted Gaussian instances drawn into the
//! HDR target with premultiplied "over" blending.
//!
//! Depth: the showcase uses reverse-Z infinite projection (clear 0, near = 1).
//! When the scene depth texture can be copied we copy it and do a soft
//! (scene-distance) test in the fragment shader; otherwise we attach the
//! depth read-only with `GreaterEqual`, which is the reverse-Z "in front of
//! the scene" test.

use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SplatInstance {
    pub center_opacity: [f32; 4],
    pub cov_a: [f32; 4],
    pub cov_b: [f32; 4],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SplatUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub viewport: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_rad: [f32; 4],
    pub ambient: [f32; 4],
}

pub const SHADER: &str = include_str!("splat.wgsl");

#[derive(Debug)]
pub struct SplatGpu {
    bgl: wgpu::BindGroupLayout,
    soft: wgpu::RenderPipeline,
    hard: wgpu::RenderPipeline,
    hard_format: wgpu::TextureFormat,
    ubuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    icap: usize,
    dummy_bg: wgpu::BindGroup,
    depth_copy: Option<(wgpu::Texture, wgpu::TextureView, wgpu::Extent3d, wgpu::BindGroup)>,
}

impl SplatGpu {
    pub fn new(device: &wgpu::Device, hdr_format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("causal splats"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("causal splats bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("causal splats layout"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let attrs = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4];
        let hard_format = crate::render::DEPTH;
        let make = |depth: Option<wgpu::DepthStencilState>, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<SplatInstance>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &attrs })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::COLOR,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, cull_mode: None, ..Default::default() },
                depth_stencil: depth,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let soft = make(None, "causal splats soft");
        let hard = make(
            Some(wgpu::DepthStencilState {
                format: hard_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            "causal splats hard",
        );
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("causal splats u"), size: std::mem::size_of::<SplatUniforms>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let icap = 1024;
        let ibuf = Self::make_ibuf(device, icap);
        let dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("causal dummy depth"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_depth = dummy.create_view(&Default::default());
        let dummy_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("causal splats dummy bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&dummy_depth) },
            ],
        });
        Self { bgl, soft, hard, hard_format, ubuf, ibuf, icap, dummy_bg, depth_copy: None }
    }

    fn make_ibuf(device: &wgpu::Device, cap: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor { label: Some("causal splat instances"), size: (cap * std::mem::size_of::<SplatInstance>()) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        view_proj: Mat4,
        cam_pos: Vec3,
        time: f32,
        sun_dir: Vec3,
        instances: &[SplatInstance],
    ) {
        if instances.is_empty() {
            return;
        }
        let size = hdr.texture().size();
        let (w, h) = (size.width.max(1), size.height.max(1));
        let dtex = depth.texture();
        let soft = dtex.usage().contains(wgpu::TextureUsages::COPY_SRC) && dtex.format() == wgpu::TextureFormat::Depth32Float && dtex.size().width == w && dtex.size().height == h && dtex.sample_count() == 1;
        if soft {
            let need = self.depth_copy.as_ref().is_none_or(|(_, _, e, _)| *e != dtex.size());
            if need {
                let t = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("causal depth copy"),
                    size: dtex.size(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let v = t.create_view(&Default::default());
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("causal splats bg"),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.ubuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&v) },
                    ],
                });
                self.depth_copy = Some((t, v, dtex.size(), bg));
            }
            let (t, _, e, _) = self.depth_copy.as_ref().expect("depth copy");
            encoder.copy_texture_to_texture(dtex.as_image_copy(), t.as_image_copy(), *e);
        }
        let sun_h = sun_dir.y.max(0.0);
        let uni = SplatUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, time],
            viewport: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, if soft { 1.0 } else { 0.0 }],
            // matches the scene shader's sun radiance (sun_color * 5.2)
            sun_rad: (Vec4::new(1.0, 0.93, 0.83, 1.0) * 5.2).to_array(),
            ambient: [0.42 + 0.2 * sun_h, 0.52 + 0.2 * sun_h, 0.68 + 0.2 * sun_h, 0.2],
        };
        queue.write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&uni));
        if instances.len() > self.icap {
            self.icap = instances.len().next_power_of_two();
            self.ibuf = Self::make_ibuf(device, self.icap);
        }
        queue.write_buffer(&self.ibuf, 0, bytemuck::cast_slice(instances));
        let bg = if soft { &self.depth_copy.as_ref().expect("depth copy").3 } else { &self.dummy_bg };
        let hard_ok = !soft && dtex.format() == self.hard_format;
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("causal splats"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: hdr, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: hard_ok.then_some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: None, stencil_ops: None }),
            ..Default::default()
        });
        rp.set_pipeline(if hard_ok { &self.hard } else { &self.soft });
        rp.set_bind_group(0, bg, &[]);
        rp.set_vertex_buffer(0, self.ibuf.slice(..));
        rp.draw(0..4, 0..instances.len() as u32);
    }
}
