//! Depth bridge for Neptune passes in the reversed-Z Triton renderer.

/// Remap clip Z while preserving X/Y and W, so the rays retain the same framing.
pub(crate) fn forward_view_proj(reversed: &[f32; 16]) -> [[f32; 4]; 4] {
    std::array::from_fn(|i| {
        let column = &reversed[i * 4..][..4];
        [column[0], column[1], column[3] - column[2], column[3]]
    })
}

const WGSL: &str = r#"
@group(0) @binding(0) var depth_in: texture_depth_2d;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let vertices = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(vertices[index], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @builtin(frag_depth) f32 {
    return 1.0 - textureLoad(depth_in, vec2i(position.xy), 0);
}
"#;

struct Buffers {
    opaque: wgpu::Texture,
    opaque_view: wgpu::TextureView,
    attachment: wgpu::Texture,
    attachment_view: wgpu::TextureView,
}

pub(crate) struct ForwardDepth {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    input: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    buffers: Option<Buffers>,
}

impl ForwardDepth {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Neptune forward depth"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Neptune forward depth"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_compare: Some(wgpu::CompareFunction::Always),
                depth_write_enabled: Some(true),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            primitive: Default::default(),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        Self {
            pipeline,
            layout,
            input: None,
            buffers: None,
        }
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        self.buffers.as_ref().map_or(0, |targets| {
            targets.opaque.width() as usize * targets.opaque.height() as usize * 8
        })
    }

    /// Return the immutable opaque snapshot and a separate depth attachment initialized from it.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        reverse_source: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) -> (&wgpu::TextureView, &wgpu::TextureView) {
        let dimensions = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        if self
            .buffers
            .as_ref()
            .is_none_or(|buffers| buffers.opaque.size() != dimensions)
        {
            let texture = |label, usage| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: dimensions,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage,
                    view_formats: &[],
                })
            };
            let opaque = texture(
                "Neptune opaque depth snapshot",
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            );
            let attachment = texture(
                "Neptune forward depth attachment",
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
            );
            self.buffers = Some(Buffers {
                opaque_view: opaque.create_view(&Default::default()),
                attachment_view: attachment.create_view(&Default::default()),
                opaque,
                attachment,
            });
        }
        if self
            .input
            .as_ref()
            .is_none_or(|(view, _)| view != reverse_source)
        {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Triton resolved depth"),
                layout: &self.layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(reverse_source),
                }],
            });
            self.input = Some((reverse_source.clone(), group));
        }
        let buffers = self.buffers.as_ref().expect("forward depth allocated");
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("prepare Neptune forward depth"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &buffers.opaque_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.input.as_ref().expect("forward depth input").1, &[]);
            pass.draw(0..3, 0..1);
        }
        enc.copy_texture_to_texture(
            buffers.opaque.as_image_copy(),
            buffers.attachment.as_image_copy(),
            dimensions,
        );
        (&buffers.opaque_view, &buffers.attachment_view)
    }
}
