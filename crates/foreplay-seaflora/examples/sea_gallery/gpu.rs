// SPDX-License-Identifier: MPL-2.0
//! Draws a [`Scene`] to a picture.
use crate::scene::Scene;
use bevy_math::{Mat4, Vec3, proj};
use foreplay_seaflora::{SKIN_WGSL, SWAY_WGSL, SeaVertex};
use image::RgbaImage;
use std::error::Error;
use wgpu::util::DeviceExt;

const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADE: u32 = 3072;
const PLANT: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4];
const STAND: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![6 => Float32x4, 7 => Float32x4, 8 => Float32x4];
const GROUND: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x4];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Frame {
    view: Mat,
    sun_view: Mat,
    back: Mat,
    rest: [[f32; 4]; 5],
}
type Mat = [[f32; 4]; 4];

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    frame: wgpu::Buffer,
    groups: [wgpu::BindGroup; 2],
    shade: wgpu::TextureView,
    /// Plant, ground, back; then plant and ground as shadows.
    pipes: [wgpu::RenderPipeline; 5],
}

struct Draw {
    buffers: Vec<wgpu::Buffer>,
    index: wgpu::Buffer,
    count: u32,
    stands: u32,
}

pub struct Ready {
    plants: Vec<Draw>,
    ground: Draw,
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
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
        println!("drawn on {}", adapter.get_info().name);
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))?;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let layouts = [
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[entry(
                    0,
                    wgpu::ShaderStages::VERTEX_FRAGMENT,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                )],
            }),
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[
                    entry(
                        0,
                        wgpu::ShaderStages::FRAGMENT,
                        wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                    ),
                    entry(
                        1,
                        wgpu::ShaderStages::FRAGMENT,
                        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    ),
                ],
            }),
        ];
        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: size_of::<Frame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shade = Self::texture(
            &device,
            [SHADE; 2],
            DEPTH,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let groups = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layouts[0],
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame.as_entire_binding(),
                }],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layouts[1],
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&shade),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            }),
        ];
        let source = [
            SWAY_WGSL,
            SKIN_WGSL,
            foreplay_quarry::ROCK_LOOK_WGSL,
            include_str!("scene.wgsl"),
        ]
        .join("\n");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sea gallery"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let plant = [
            Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<SeaVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &PLANT,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: 48,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &STAND,
            }),
        ];
        let ground = [Some(wgpu::VertexBufferLayout {
            array_stride: 56,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &GROUND,
        })];
        let pipe = |vertex: &str,
                    fragment: Option<&str>,
                    buffers: &[Option<wgpu::VertexBufferLayout<'_>>]| {
            let all = [Some(&layouts[0]), Some(&layouts[1])];
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &all[..if fragment.is_some() { 2 } else { 1 }],
                immediate_size: 0,
            });
            let targets = [Some(COLOR.into())];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vertex),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vertex),
                    buffers,
                    compilation_options: Default::default(),
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(vertex != "back"),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: if fragment.is_some() { 4 } else { 1 },
                    ..Default::default()
                },
                fragment: fragment.map(|f| wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(f),
                    targets: &targets,
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipes = [
            pipe("plant", Some("plant_look"), &plant),
            pipe("ground", Some("ground_look"), &ground),
            pipe("back", Some("back_look"), &[]),
            pipe("plant_shade", None, &plant),
            pipe("ground_shade", None, &ground),
        ];
        Ok(Self {
            device,
            queue,
            frame,
            groups,
            shade,
            pipes,
        })
    }

    fn texture(
        device: &wgpu::Device,
        [width, height]: [u32; 2],
        format: wgpu::TextureFormat,
        sample_count: u32,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    pub fn load(&self, scene: &Scene) -> Ready {
        let buffer = |contents: &[u8], usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage,
                })
        };
        let (v, i) = (wgpu::BufferUsages::VERTEX, wgpu::BufferUsages::INDEX);
        Ready {
            plants: scene
                .batches
                .iter()
                .map(|b| Draw {
                    buffers: vec![
                        buffer(bytemuck::cast_slice(&b.mesh.vertices), v),
                        buffer(bytemuck::cast_slice(&b.stands), v),
                    ],
                    index: buffer(bytemuck::cast_slice(&b.mesh.indices), i),
                    count: b.mesh.indices.len() as u32,
                    stands: b.stands.len() as u32,
                })
                .collect(),
            ground: Draw {
                buffers: vec![buffer(bytemuck::cast_slice(scene.ground.as_flattened()), v)],
                index: buffer(bytemuck::cast_slice(&scene.ground_indices), i),
                count: scene.ground_indices.len() as u32,
                stands: 1,
            },
        }
    }

    pub fn picture(
        &self,
        scene: &Scene,
        ready: &Ready,
        size: [u32; 2],
        time: f32,
    ) -> Result<RgbaImage, Box<dyn Error>> {
        let [width, height] = size;
        let view = proj::perspective(scene.lens, width as f32 / height as f32, 0.02, 120.0)
            * look_at(scene.eye, scene.target);
        let r = scene.reach;
        let sun_view = proj::orthographic(-r, r, -r, r, 0.1, 40.0)
            * look_at(scene.target + scene.sun * 20.0, scene.target);
        let frame = Frame {
            view: view.to_cols_array_2d(),
            sun_view: sun_view.to_cols_array_2d(),
            back: view.inverse().to_cols_array_2d(),
            rest: [
                scene.eye.extend(time).to_array(),
                scene.sun.extend(scene.depth).to_array(),
                scene.stream,
                scene.fog,
                scene.tint,
            ],
        };
        self.queue
            .write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
        let used = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let flat = Self::texture(
            &self.device,
            size,
            COLOR,
            1,
            used | wgpu::TextureUsages::COPY_SRC,
        );
        let color =
            Self::texture(&self.device, size, COLOR, 4, used).create_view(&Default::default());
        let depth =
            Self::texture(&self.device, size, DEPTH, 4, used).create_view(&Default::default());
        let resolved = flat.create_view(&Default::default());
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for beauty in [false, true] {
            let colors = [Some(wgpu::RenderPassColorAttachment {
                view: &color,
                resolve_target: Some(&resolved),
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Discard,
                },
            })];
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: if beauty { &colors } else { &[] },
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: if beauty { &depth } else { &self.shade },
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.groups[0], &[]);
            let [plant, ground] = if beauty {
                pass.set_bind_group(1, &self.groups[1], &[]);
                [&self.pipes[0], &self.pipes[1]]
            } else {
                [&self.pipes[3], &self.pipes[4]]
            };
            pass.set_pipeline(plant);
            for d in &ready.plants {
                draw(&mut pass, d);
            }
            pass.set_pipeline(ground);
            draw(&mut pass, &ready.ground);
            if beauty {
                pass.set_pipeline(&self.pipes[2]);
                pass.draw(0..3, 0..1);
            }
        }
        let stride = (width * 4).div_ceil(256) * 256;
        let back = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(stride) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            flat.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &back,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(height),
                },
            },
            flat.size(),
        );
        self.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        let slice = back.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;
        receive.recv()??;
        let mapped = slice.get_mapped_range()?;
        let raw = mapped
            .chunks_exact(stride as usize)
            .flat_map(|row| row[..(width * 4) as usize].iter().copied())
            .collect();
        RgbaImage::from_raw(width, height, raw)
            .ok_or_else(|| "the picture has the wrong size".into())
    }
}

fn draw(pass: &mut wgpu::RenderPass<'_>, d: &Draw) {
    for (k, b) in d.buffers.iter().enumerate() {
        pass.set_vertex_buffer(k as u32, b.slice(..));
    }
    pass.set_index_buffer(d.index.slice(..), wgpu::IndexFormat::Uint32);
    pass.draw_indexed(0..d.count, 0, 0..d.stands);
}
