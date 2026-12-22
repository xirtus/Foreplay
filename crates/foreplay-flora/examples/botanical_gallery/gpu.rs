// SPDX-License-Identifier: MPL-2.0

use bevy_math::{Mat4, Vec3, proj};
use foreplay_flora::{RelightableFloraSplat48, plant_lod::PlantSurfaceVertex};
use image::RgbaImage;
use std::error::Error;
use wgpu::util::DeviceExt;

const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADOW_SIZE: u32 = 1536;
const SAMPLES: u32 = 4;
const SPLAT_ATTRIBUTES: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Float32x4, 3 => Float32x4];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SplatVertex {
    position: [f32; 3],
    coord: [f32; 2],
    pigment_opacity: [f32; 4],
    normal_transmission: [f32; 4],
}

/// Project each world-space covariance onto the view plane. Cholesky axes
/// preserve the full 2x2 screen-aligned covariance, including its shear.
fn splat_vertices(splats: &[RelightableFloraSplat48], eye: Vec3) -> Vec<SplatVertex> {
    let mut sorted: Vec<_> = splats.iter().collect();
    sorted.sort_unstable_by(|a, b| {
        eye.distance_squared(b.position())
            .total_cmp(&eye.distance_squared(a.position()))
    });
    let mut out = Vec::with_capacity(splats.len() * 6);
    for s in sorted {
        let origin = s.position();
        let look = (eye - origin).normalize_or(Vec3::Z);
        let right = Vec3::Y.cross(look).normalize_or(Vec3::X);
        let up = look.cross(right);
        let (sigma, opacity) = s.scale_and_opacity();
        let rotation = s.quat();
        let x = (rotation.conjugate() * right) * sigma;
        let y = (rotation.conjugate() * up) * sigma;
        let l0 = x.length().max(0.001);
        let shear = x.dot(y) / l0;
        let l1 = (y.length_squared() - shear * shear).max(1e-6).sqrt();
        let axis_x = right * l0 + up * shear;
        let axis_y = up * l1;
        for [x, y] in [
            [-2.85, -2.85],
            [2.85, -2.85],
            [-2.85, 2.85],
            [-2.85, 2.85],
            [2.85, -2.85],
            [2.85, 2.85],
        ] {
            out.push(SplatVertex {
                position: (origin + axis_x * x + axis_y * y).to_array(),
                coord: [x, y],
                pigment_opacity: Vec3::from(s.albedo()).extend(opacity).to_array(),
                normal_transmission: s.normal().extend(s.pbr()[1]).to_array(),
            });
        }
    }
    out
}
const ATTRIBUTES: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Camera {
    view_projection: [[f32; 4]; 4],
    sun_projection: [[f32; 4]; 4],
    eye: [f32; 4],
    target: [f32; 4],
    sun: [f32; 4],
}

#[derive(Clone, Copy)]
pub struct View {
    pub target: Vec3,
    pub radius: f32,
    pub direction: Vec3,
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub adapter: String,
    camera: wgpu::Buffer,
    view_group: wgpu::BindGroup,
    shadow_group: wgpu::BindGroup,
    shadow: wgpu::TextureView,
    shadow_pipeline: wgpu::RenderPipeline,
    plant_pipeline: wgpu::RenderPipeline,
    splat_pipeline: wgpu::RenderPipeline,
}

fn layout_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn texture(
    device: &wgpu::Device,
    name: &str,
    size: wgpu::Extent3d,
    format: wgpu::TextureFormat,
    sample_count: u32,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(name),
        size,
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn extent(width: u32, height: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

fn depth_attachment(view: &wgpu::TextureView) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations {
            load: wgpu::LoadOp::Clear(1.0),
            store: wgpu::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}

fn look_at(eye: Vec3, target: Vec3) -> Mat4 {
    let back = (eye - target).normalize();
    let right = Vec3::Y.cross(back).normalize();
    let up = back.cross(right);
    Mat4::from_cols(
        right.extend(-right.dot(eye)),
        up.extend(-up.dot(eye)),
        back.extend(-back.dot(eye)),
        Vec3::ZERO.extend(1.0),
    )
    .transpose()
}

impl Gpu {
    pub fn new() -> Result<Self, Box<dyn Error>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        let info = adapter.get_info();
        let adapter = {
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("Flora botanical gallery"),
                    ..Default::default()
                }))?;
            (device, queue)
        };
        let (device, queue) = adapter;
        let view_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("botanical camera"),
            entries: &[layout_entry(
                0,
                wgpu::ShaderStages::VERTEX_FRAGMENT,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )],
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("botanical directional shadow"),
            entries: &[
                layout_entry(
                    0,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                layout_entry(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                ),
            ],
        });
        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("botanical camera"),
            size: std::mem::size_of::<Camera>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow = texture(
            &device,
            "botanical sun depth",
            extent(SHADOW_SIZE, SHADOW_SIZE),
            DEPTH,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("botanical PCF"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let view_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("botanical camera"),
            layout: &view_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });
        let shadow_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("botanical directional shadow"),
            layout: &shadow_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&shadow),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("botanical studio"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let layouts = [Some(&view_layout), Some(&shadow_layout)];
        let pipeline = |shadow: bool| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("botanical pass"),
                bind_group_layouts: if shadow { &layouts[..1] } else { &layouts },
                immediate_size: 0,
            });
            let buffers = [Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<PlantSurfaceVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &ATTRIBUTES,
            })];
            let targets = [Some(COLOR.into())];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if shadow {
                    "botanical shadow"
                } else {
                    "botanical surface"
                }),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(if shadow {
                        "shadow_vertex"
                    } else {
                        "plant_vertex"
                    }),
                    buffers: &buffers,
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: if shadow { 1 } else { SAMPLES },
                    ..Default::default()
                },
                fragment: if shadow {
                    None
                } else {
                    Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("plant_fragment"),
                        targets: &targets,
                        compilation_options: Default::default(),
                    })
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let (shadow_pipeline, plant_pipeline) = (pipeline(true), pipeline(false));
        let splat_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("botanical Gaussian layout"),
            bind_group_layouts: &layouts[..1],
            immediate_size: 0,
        });
        let splat_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("botanical Gaussian pass"),
            layout: Some(&splat_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("splat_vertex"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SplatVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &SPLAT_ATTRIBUTES,
                })],
                compilation_options: Default::default(),
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: SAMPLES,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("splat_fragment"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        Ok(Self {
            device,
            queue,
            adapter: format!("{} / {:?}", info.name, info.backend),
            camera,
            view_group,
            shadow_group,
            shadow,
            shadow_pipeline,
            plant_pipeline,
            splat_pipeline,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        &self,
        vertices: &[PlantSurfaceVertex],
        indices: &[u32],
        plant_indices: u32,
        splats: &[RelightableFloraSplat48],
        view: View,
        width: u32,
        height: u32,
    ) -> Result<RgbaImage, Box<dyn Error>> {
        let eye = view.target + view.direction.normalize() * (view.radius * 3.74);
        let sun = Vec3::new(-0.58, 0.78, 0.29).normalize();
        let spread = view.radius * 2.50;
        let shadow_view = look_at(view.target + sun * (spread * 2.0), view.target);
        let shadow_projection =
            proj::orthographic(-spread, spread, -spread, spread, 0.001, spread * 6.0);
        let projection = proj::perspective(
            0.68,
            width as f32 / height as f32,
            view.radius * 0.04,
            view.radius * 70.0,
        );
        let frame = Camera {
            view_projection: (projection * look_at(eye, view.target)).to_cols_array_2d(),
            sun_projection: (shadow_projection * shadow_view).to_cols_array_2d(),
            eye: eye.extend(1.0).to_array(),
            target: view.target.extend(view.radius).to_array(),
            sun: sun.extend(0.0).to_array(),
        };
        let device = &self.device;
        let gaussians = (!splats.is_empty()).then(|| {
            let vertices = splat_vertices(splats, eye);
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("botanical Gaussian vertices"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            (buffer, vertices.len() as u32)
        });
        self.queue
            .write_buffer(&self.camera, 0, bytemuck::bytes_of(&frame));
        let vertex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("botanical surface vertices"),
            contents: bytemuck::cast_slice(vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("botanical surface indices"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let size = extent(width, height);
        let target = texture(
            device,
            "botanical screenshot",
            size,
            COLOR,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let color = texture(
            device,
            "botanical multisampling",
            size,
            COLOR,
            SAMPLES,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
        .create_view(&Default::default());
        let depth = texture(
            device,
            "botanical view depth",
            size,
            DEPTH,
            SAMPLES,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
        .create_view(&Default::default());
        let resolved = target.create_view(&Default::default());
        let stride = (width * 4).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("botanical capture bytes"),
            size: u64::from(stride) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("botanical shadow map"),
                depth_stencil_attachment: Some(depth_attachment(&self.shadow)),
                ..Default::default()
            });
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.view_group, &[]);
            pass.set_vertex_buffer(0, vertex.slice(..));
            pass.set_index_buffer(index.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..plant_indices, 0, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("botanical beauty pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color,
                    resolve_target: Some(&resolved),
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.019,
                            g: 0.028,
                            b: 0.018,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(depth_attachment(&depth)),
                ..Default::default()
            });
            pass.set_pipeline(&self.plant_pipeline);
            pass.set_bind_group(0, &self.view_group, &[]);
            pass.set_bind_group(1, &self.shadow_group, &[]);
            pass.set_vertex_buffer(0, vertex.slice(..));
            pass.set_index_buffer(index.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
            if let Some((buffer, count)) = &gaussians {
                pass.set_pipeline(&self.splat_pipeline);
                pass.set_bind_group(0, &self.view_group, &[]);
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(0..*count, 0..1);
            }
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(height),
                },
            },
            size,
        );
        self.queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;
        receiver.recv()??;
        let mapped = slice.get_mapped_range()?;
        let raw = mapped
            .chunks_exact(stride as usize)
            .flat_map(|row| row[..(width * 4) as usize].iter().copied())
            .collect();
        RgbaImage::from_raw(width, height, raw)
            .ok_or_else(|| "botanical render size mismatch".into())
    }
}
