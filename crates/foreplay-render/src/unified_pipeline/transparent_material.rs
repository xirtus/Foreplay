// SPDX-License-Identifier: MPL-2.0

use super::{UNIFIED_DIRECT_PBR_WGSL, UnifiedGpuLayouts, UnifiedModelUniforms};
use crate::gpu_scratch::{GpuBufferPool, bgl_buffer, bgl_uniform_dynamic};
use crate::wgpu_backend::HardwareVertex3D;

#[derive(Debug)]
pub(super) struct TransparentMaterialPass {
    vertex_layout: wgpu::BindGroupLayout,
    single_sided: wgpu::RenderPipeline,
    double_sided: wgpu::RenderPipeline,
}

impl TransparentMaterialPass {
    pub(super) fn new(device: &wgpu::Device, layouts: &UnifiedGpuLayouts) -> Self {
        let vertex_stage = wgpu::ShaderStages::VERTEX;
        let vertex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unified_alpha_geometry"),
            entries: &[
                bgl_buffer(0, vertex_stage, wgpu::BufferBindingType::Uniform),
                bgl_buffer(
                    1,
                    vertex_stage,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                bgl_uniform_dynamic(
                    2,
                    vertex_stage,
                    std::mem::size_of::<UnifiedModelUniforms>() as u64,
                ),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("unified_alpha_pipeline_layout"),
            bind_group_layouts: &[
                Some(&layouts.direct_global_bgl),
                Some(&vertex_layout),
                Some(&layouts.imported_material.layout),
            ],
            immediate_size: 0,
        });
        let vertex = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("unified_alpha_geometry"),
            source: wgpu::ShaderSource::Wgsl(include_str!("transparent_vertex.wgsl").into()),
        });
        let fragment = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("unified_alpha_material"),
            source: wgpu::ShaderSource::Wgsl(
                [
                    UNIFIED_DIRECT_PBR_WGSL,
                    include_str!("transparent_fragment.wgsl"),
                ]
                .concat()
                .into(),
            ),
        });
        const ATTRIBUTES: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
            0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4,
            4 => Uint32x4, 5 => Float32x4,
        ];
        let make_pipeline = |label, cull_mode| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &vertex,
                    entry_point: Some("transparent_vertex"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<HardwareVertex3D>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &ATTRIBUTES,
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &fragment,
                    entry_point: Some("transparent_fragment"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            single_sided: make_pipeline("unified_alpha_front", Some(wgpu::Face::Back)),
            double_sided: make_pipeline("unified_alpha_two_sided", None),
            vertex_layout,
        }
    }

    pub(super) fn bind_geometry(&self, device: &wgpu::Device, pool: &mut GpuBufferPool) {
        let generation =
            pool.generation_hash(&["u_cam", "u_palettes", "u_items_model_u"], &[], &[]);
        pool.ensure_bind_group_with("bg_alpha_geometry", generation, |view| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("unified_alpha_geometry"),
                layout: &self.vertex_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: view.buf("u_cam").as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: view.buf("u_palettes").as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: view.buf("u_items_model_u"),
                            offset: 0,
                            size: wgpu::BufferSize::new(
                                std::mem::size_of::<UnifiedModelUniforms>() as u64,
                            ),
                        }),
                    },
                ],
            })
        });
    }

    pub(super) fn pipeline(&self, double_sided: bool) -> &wgpu::RenderPipeline {
        if double_sided {
            &self.double_sided
        } else {
            &self.single_sided
        }
    }
}
