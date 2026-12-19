//! uw4-beyond: supersampling. The frame renders at `k` x the output size into
//! [`Supersample::target_view`]; [`Supersample::resolve`] averages each k x k
//! block in linear light into the real swap target.

pub struct Supersample {
    pub k: u32,
    /// Output (display) size.
    pub width: u32,
    pub height: u32,
    format: wgpu::TextureFormat,
    target: wgpu::Texture,
    target_view: wgpu::TextureView,
    uniform: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    bg: wgpu::BindGroup,
    pipe: wgpu::RenderPipeline,
}

impl Supersample {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat, width: u32, height: u32, k: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("uw4-supersample"), source: wgpu::ShaderSource::Wgsl(include_str!("shaders/supersample.wgsl").into()) });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uw4-supersample"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("uw4-supersample"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 })),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_down"), compilation_options: Default::default(), targets: &[Some(format.into())] }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw4-supersample"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&[k, 0, 0, 0]));
        let (target, target_view, bg) = Self::alloc(device, &bgl, &uniform, format, width, height, k);
        Self { k, width, height, format, target, target_view, uniform, bgl, bg, pipe }
    }

    fn alloc(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout, uniform: &wgpu::Buffer, format: wgpu::TextureFormat, w: u32, h: u32, k: u32) -> (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup) {
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uw4-supersample-target"),
            size: wgpu::Extent3d { width: w * k, height: h * k, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("uw4-supersample"),
            layout: bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }, wgpu::BindGroupEntry { binding: 1, resource: uniform.as_entire_binding() }],
        });
        (target, view, bg)
    }

    /// Resize the output; the internal target is `k` x larger.
    pub fn set_size(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if (w, h) == (self.width, self.height) {
            return;
        }
        (self.width, self.height) = (w, h);
        (self.target, self.target_view, self.bg) = Self::alloc(device, &self.bgl, &self.uniform, self.format, w, h, self.k);
    }

    /// The supersampled composite target.
    pub fn target(&self) -> &wgpu::Texture {
        &self.target
    }

    /// Where the frame composites (k x the output size).
    pub fn target_view(&self) -> &wgpu::TextureView {
        &self.target_view
    }

    /// Average the supersampled composite into `dst` (output size).
    pub fn resolve(&self, enc: &mut wgpu::CommandEncoder, dst: &wgpu::TextureView) {
        self.resolve_with_timestamp(enc, dst, None);
    }

    pub(crate) fn resolve_with_timestamp(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dst: &wgpu::TextureView,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("uw4-supersample"),
            timestamp_writes,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: dst, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
            ..Default::default()
        });
        p.set_pipeline(&self.pipe);
        p.set_bind_group(0, &self.bg, &[]);
        p.draw(0..3, 0..1);
    }
}
