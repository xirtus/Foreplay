//! Port of `src/engine/mipgen.js`: single-dispatch 4-level mip chains for
//! power-of-two 2D arrays, plus a sampled path for odd sizes.

use std::sync::Arc;

const POW2_F16: &str = include_str!("../../shaders/mip_pow2_f16.wgsl");
const POW2_U8: &str = include_str!("../../shaders/mip_pow2_u8.wgsl");
const NPOT_F16: &str = include_str!("../../shaders/mip_npot_f16.wgsl");

/// One prepared dispatch of a mip plan.
pub struct MipStep {
    pipeline: Arc<wgpu::ComputePipeline>,
    bind_group: wgpu::BindGroup,
    groups: [u32; 3],
}

/// A prepared chain of dispatches for one texture.
pub type MipPlan = Vec<MipStep>;

struct Kind {
    layout: wgpu::BindGroupLayout,
    pipeline: Arc<wgpu::ComputePipeline>,
}

pub struct MipGenerator {
    device: wgpu::Device,
    queue: wgpu::Queue,
    sampler: wgpu::Sampler,
    pow2: Vec<(wgpu::TextureFormat, Kind)>,
    npot: Vec<(wgpu::TextureFormat, Kind)>,
    dummies: Vec<((wgpu::TextureFormat, u32, u32), wgpu::TextureView)>,
}

fn storage_entry(binding: u32, format: wgpu::TextureFormat, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: dim },
        count: None,
    }
}

impl MipGenerator {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mipgen-linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { device: device.clone(), queue: queue.clone(), sampler, pow2: Vec::new(), npot: Vec::new(), dummies: Vec::new() }
    }

    fn pow2_kind(&mut self, format: wgpu::TextureFormat) -> &Kind {
        if let Some(i) = self.pow2.iter().position(|(f, _)| *f == format) {
            return &self.pow2[i].1;
        }
        let code = if format == wgpu::TextureFormat::Rgba8Unorm { POW2_U8 } else { POW2_F16 };
        let d = &self.device;
        let arr = wgpu::TextureViewDimension::D2Array;
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mip-pow2"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: arr, multisampled: false }, count: None },
                storage_entry(2, format, arr),
                storage_entry(3, format, arr),
                storage_entry(4, format, arr),
                storage_entry(5, format, arr),
            ],
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("mip-pow2"), source: wgpu::ShaderSource::Wgsl(code.into()) });
        let pipeline = Arc::new(d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mip-pow2"),
            layout: Some(&d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 })),
            module: &module,
            entry_point: Some("cs_mip_pow2"),
            compilation_options: Default::default(),
            cache: None,
        }));
        self.pow2.push((format, Kind { layout, pipeline }));
        &self.pow2.last().unwrap().1
    }

    fn dummy(&mut self, format: wgpu::TextureFormat, layers: u32, slot: u32) -> wgpu::TextureView {
        let key = (format, layers, slot);
        if let Some((_, v)) = self.dummies.iter().find(|(k, _)| *k == key) {
            return v.clone();
        }
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mip-dummy"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        self.dummies.push((key, view.clone()));
        view
    }

    /// `preparePow2`: bind groups for every 4-level step of a power-of-two array texture.
    pub fn prepare_pow2(&mut self, texture: &wgpu::Texture, width: u32, height: u32, mip_count: u32, layers: u32, format: wgpu::TextureFormat) -> MipPlan {
        if mip_count <= 1 {
            return Vec::new();
        }
        let dummies = [self.dummy(format, layers, 1), self.dummy(format, layers, 2), self.dummy(format, layers, 3)];
        let (layout, pipeline) = {
            let k = self.pow2_kind(format);
            (k.layout.clone(), k.pipeline.clone())
        };
        let view_of = |mip: u32| texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(layers),
            base_mip_level: mip,
            mip_level_count: Some(1),
            ..Default::default()
        });
        let mut steps = Vec::new();
        let mut base = 0;
        while base < mip_count - 1 {
            let count = 4.min(mip_count - 1 - base);
            let (src_w, src_h) = ((width >> base).max(1), (height >> base).max(1));
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("mip-info"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            self.queue.write_buffer(&buf, 0, bytemuck::cast_slice(&[src_w, src_h, count, layers]));
            let views = [view_of(base), view_of(base + 1)];
            let extra: Vec<wgpu::TextureView> = (2..5).map(|i| if count >= i { view_of(base + i) } else { dummies[(i - 2) as usize].clone() }).collect();
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mip-pow2"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[0]) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[1]) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&extra[0]) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&extra[1]) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&extra[2]) },
                ],
            });
            let (w1, h1) = ((src_w >> 1).max(1), (src_h >> 1).max(1));
            steps.push(MipStep { pipeline: pipeline.clone(), bind_group, groups: [w1.div_ceil(16), h1.div_ceil(16), layers] });
            base += 4;
        }
        steps
    }

    /// `prepareNpot2D`: one sampled dispatch per level for odd-sized 2D textures.
    pub fn prepare_npot_2d(&mut self, texture: &wgpu::Texture, width: u32, height: u32, mip_count: u32, format: wgpu::TextureFormat) -> MipPlan {
        if mip_count <= 1 {
            return Vec::new();
        }
        let (layout, pipeline) = {
            if !self.npot.iter().any(|(f, _)| *f == format) {
                let code = NPOT_F16.replace("rgba16float", format_wgsl(format));
                let d = &self.device;
                let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("mip-npot"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                        wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                        storage_entry(2, format, wgpu::TextureViewDimension::D2),
                    ],
                });
                let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("mip-npot"), source: wgpu::ShaderSource::Wgsl(code.into()) });
                let pipeline = Arc::new(d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("mip-npot"),
                    layout: Some(&d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 })),
                    module: &module,
                    entry_point: Some("cs_mip_npot"),
                    compilation_options: Default::default(),
                    cache: None,
                }));
                self.npot.push((format, Kind { layout, pipeline }));
            }
            let k = &self.npot.iter().find(|(f, _)| *f == format).unwrap().1;
            (k.layout.clone(), k.pipeline.clone())
        };
        (1..mip_count)
            .map(|m| {
                let (dw, dh) = ((width >> m).max(1), (height >> m).max(1));
                let v = |mip: u32| texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_mip_level: mip, mip_level_count: Some(1), ..Default::default() });
                let (src, dst) = (v(m - 1), v(m));
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mip-npot"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&dst) },
                    ],
                });
                MipStep { pipeline: pipeline.clone(), bind_group, groups: [dw.div_ceil(8), dh.div_ceil(8), 1] }
            })
            .collect()
    }

    /// `encode`: record a prepared plan into an open compute pass.
    pub fn encode(pass: &mut wgpu::ComputePass<'_>, plan: &MipPlan) {
        let mut active: Option<*const wgpu::ComputePipeline> = None;
        for s in plan {
            let p = Arc::as_ptr(&s.pipeline);
            if active != Some(p) {
                pass.set_pipeline(&s.pipeline);
                active = Some(p);
            }
            pass.set_bind_group(0, &s.bind_group, &[]);
            pass.dispatch_workgroups(s.groups[0], s.groups[1], s.groups[2]);
        }
    }
}

fn format_wgsl(f: wgpu::TextureFormat) -> &'static str {
    match f {
        wgpu::TextureFormat::Rgba8Unorm => "rgba8unorm",
        wgpu::TextureFormat::Rgba32Float => "rgba32float",
        _ => "rgba16float",
    }
}
