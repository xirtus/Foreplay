//! Small builders for the WebGPU-style bind group layouts the JS spells out inline.

use wgpu::{BindGroupLayoutEntry as E, BindingType as B, ShaderStages as S};

pub(crate) fn uniform(binding: u32, vis: S) -> E {
    E { binding, visibility: vis, ty: B::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }
}
pub(crate) fn storage(binding: u32, vis: S, read_only: bool) -> E {
    E { binding, visibility: vis, ty: B::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }, count: None }
}
pub(crate) fn sampler(binding: u32, vis: S, ty: wgpu::SamplerBindingType) -> E {
    E { binding, visibility: vis, ty: B::Sampler(ty), count: None }
}
/// `texture: { sampleType: 'float' }` (filterable).
pub(crate) fn tex(binding: u32, vis: S, dim: wgpu::TextureViewDimension) -> E {
    E { binding, visibility: vis, ty: B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: dim, multisampled: false }, count: None }
}
/// `texture: { sampleType: 'depth' }`.
pub(crate) fn depth(binding: u32, vis: S) -> E {
    E { binding, visibility: vis, ty: B::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None }
}
/// `storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' }`.
pub(crate) fn store_rgba16f(binding: u32) -> E {
    E { binding, visibility: S::COMPUTE, ty: B::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 }, count: None }
}

pub(crate) fn layout(device: &wgpu::Device, label: &str, entries: &[E]) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
}
pub(crate) fn pipeline_layout(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(bgl)], immediate_size: 0 })
}
pub(crate) fn module(device: &wgpu::Device, label: &str, code: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(code.into()) })
}
pub(crate) fn compute(device: &wgpu::Device, label: &str, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, entry: &str) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}
/// Bind group whose entries are numbered 0..n in order (every JS layout here is dense).
pub(crate) fn group(device: &wgpu::Device, label: &str, layout: &wgpu::BindGroupLayout, res: &[wgpu::BindingResource<'_>]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = res.iter().enumerate().map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() }).collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
}
pub(crate) fn view(v: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(v)
}
pub(crate) fn samp(s: &wgpu::Sampler) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Sampler(s)
}
