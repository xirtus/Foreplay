// SPDX-License-Identifier: MPL-2.0
//! Native GPU renderer for the Boughward route.

use bevy_math::{Mat4, Vec3, proj, vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_render::pipeline::Frustum;
use wgpu::{self as w, util::DeviceExt};

use super::{Game, Vertex, gameflow, mesh::Visibility};

const DEPTH: w::TextureFormat = w::TextureFormat::Depth32Float;
const SHADOW: u32 = 1536;
const DYNAMIC_VERTICES: usize = 4096;
const LAYOUT: [w::VertexAttribute; 4] =
    w::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Uint32];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Frame {
    camera: [[f32; 4]; 4],
    light: [[f32; 4]; 4],
    eye_fog: [f32; 4],
    forward_time: [f32; 4],
    right_tan: [f32; 4],
    up_aspect: [f32; 4],
    sun_day: [f32; 4],
    canopy: [f32; 4],
    lamps: [[f32; 4]; 4],
}

struct ActorDraw {
    vertices: w::Buffer,
    indices: w::Buffer,
    count: u32,
    staging: Vec<Vertex>,
}

pub(super) struct Scene {
    sky: w::RenderPipeline,
    solids: w::RenderPipeline,
    sunlight: w::RenderPipeline,
    frame: w::Buffer,
    frame_group: w::BindGroup,
    shadow_group: w::BindGroup,
    shadow_depth: w::TextureView,
    depth: Option<([u32; 2], w::TextureView)>,
    scenery: w::Buffer,
    scenery_indices: w::Buffer,
    visibility: Visibility,
    foreground: w::Buffer,
    actor: Option<ActorDraw>,
    shadow_hour: Option<f32>,
}

fn depth(d: &w::Device, width: u32, height: u32, shadow: bool) -> w::TextureView {
    d.create_texture(&w::TextureDescriptor {
        label: Some(if shadow {
            "Canopy sunlight"
        } else {
            "Boughward depth"
        }),
        size: w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: DEPTH,
        usage: w::TextureUsages::RENDER_ATTACHMENT
            | if shadow {
                w::TextureUsages::TEXTURE_BINDING
            } else {
                w::TextureUsages::empty()
            },
        view_formats: &[],
    })
    .create_view(&Default::default())
}

impl Scene {
    pub(super) fn new(d: &w::Device, q: &w::Queue, format: w::TextureFormat, game: &Game) -> Self {
        let shader = d.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Fantasia sky and sunlight"),
            source: w::ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let frame_layout = d.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("Fantasia frame"),
            entries: &[w::BindGroupLayoutEntry {
                binding: 0,
                visibility: w::ShaderStages::VERTEX_FRAGMENT,
                ty: w::BindingType::Buffer {
                    ty: w::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let shadow_layout = d.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("Fantasia shadow"),
            entries: &[
                w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Depth,
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Sampler(w::SamplerBindingType::Comparison),
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: true },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Sampler(w::SamplerBindingType::Filtering),
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: true },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = |groups: &[Option<&w::BindGroupLayout>]| {
            d.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("Fantasia pipeline layout"),
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let frame_only = layout(&[Some(&frame_layout)]);
        let shaded = layout(&[Some(&frame_layout), Some(&shadow_layout)]);
        let frame = d.create_buffer(&w::BufferDescriptor {
            label: Some("Fantasia frame"),
            size: size_of::<Frame>() as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_group = d.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Fantasia frame uniforms"),
            layout: &frame_layout,
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: frame.as_entire_binding(),
            }],
        });
        let shadow_depth = depth(d, SHADOW, SHADOW, true);
        let sampler = d.create_sampler(&w::SamplerDescriptor {
            label: Some("Canopy PCF"),
            compare: Some(w::CompareFunction::LessEqual),
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            ..Default::default()
        });
        let bark = game
            .bark
            .as_ref()
            .expect("prepare bark before constructing the scene renderer");
        let bark_color = bark_texture(d, q, &bark.color_rough, w::TextureFormat::Rgba8UnormSrgb);
        let bark_surface = bark_texture(d, q, &bark.normal_ao, w::TextureFormat::Rgba8Unorm);
        let bark_sampler = d.create_sampler(&w::SamplerDescriptor {
            label: Some("Boughward wood grain"),
            address_mode_u: w::AddressMode::Repeat,
            address_mode_v: w::AddressMode::Repeat,
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            mipmap_filter: w::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let shadow_group = d.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Canopy sunlight depth"),
            layout: &shadow_layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(&shadow_depth),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::Sampler(&sampler),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::TextureView(&bark_color),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: w::BindingResource::Sampler(&bark_sampler),
                },
                w::BindGroupEntry {
                    binding: 4,
                    resource: w::BindingResource::TextureView(&bark_surface),
                },
            ],
        });
        let vertices_layout = [Some(w::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: w::VertexStepMode::Vertex,
            attributes: &LAYOUT,
        })];
        let targets = [Some(format.into())];
        let pipeline = |name,
                        layout: &w::PipelineLayout,
                        vertex,
                        fragment: Option<&str>,
                        buffers,
                        write_depth,
                        bias| {
            d.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(name),
                layout: Some(layout),
                vertex: w::VertexState {
                    module: &shader,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers,
                },
                fragment: fragment.map(|entry| w::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                primitive: w::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(w::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(write_depth),
                    depth_compare: Some(if write_depth {
                        w::CompareFunction::Less
                    } else {
                        w::CompareFunction::Always
                    }),
                    stencil: Default::default(),
                    bias,
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let sky = pipeline(
            "Canopy sky",
            &frame_only,
            "sky_vertex",
            Some("sky_fragment"),
            &[],
            false,
            Default::default(),
        );
        let solids = pipeline(
            "Boughward solids",
            &shaded,
            "eye",
            Some("shade"),
            &vertices_layout,
            true,
            Default::default(),
        );
        let sunlight = pipeline(
            "Boughward shadow",
            &frame_only,
            "sunlight",
            None,
            &vertices_layout,
            true,
            w::DepthBiasState {
                constant: 2,
                slope_scale: 1.6,
                clamp: 0.0,
            },
        );
        let scenery = d.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("Cooked canopy geometry"),
            contents: bytemuck::cast_slice(&game.geometry.vertices),
            usage: w::BufferUsages::VERTEX,
        });
        let scenery_indices = d.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("Cooked canopy pages"),
            contents: bytemuck::cast_slice(&game.geometry.indices),
            usage: w::BufferUsages::INDEX,
        });
        let actor = game.traveler.as_ref().map(|traveler| ActorDraw {
            vertices: d.create_buffer(&w::BufferDescriptor {
                label: Some("Posed Fantasia fairy"),
                size: (traveler.vertex_count() * size_of::<Vertex>()) as u64,
                usage: w::BufferUsages::VERTEX | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            indices: d.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("Authored fairy topology"),
                contents: bytemuck::cast_slice(traveler.indices()),
                usage: w::BufferUsages::INDEX,
            }),
            count: traveler.indices().len() as u32,
            staging: Vec::with_capacity(traveler.vertex_count()),
        });
        let foreground = d.create_buffer(&w::BufferDescriptor {
            label: Some("Traveler and astrolabe"),
            size: (DYNAMIC_VERTICES * size_of::<Vertex>()) as u64,
            usage: w::BufferUsages::VERTEX | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            sky,
            solids,
            sunlight,
            frame,
            frame_group,
            shadow_group,
            shadow_depth,
            depth: None,
            scenery,
            scenery_indices,
            visibility: game.geometry.visibility(),
            foreground,
            actor,
            shadow_hour: None,
        }
    }

    pub(super) fn draw(&mut self, d: &w::Device, q: &w::Queue, target: &w::Texture, game: &Game) {
        let pixels = [target.width(), target.height()];
        if self
            .depth
            .as_ref()
            .is_none_or(|(cached, _)| *cached != pixels)
        {
            self.depth = Some((pixels, depth(d, pixels[0], pixels[1], false)));
        }
        let (eye, forward, camera_up) = game.camera();
        let right = camera_up.cross(forward).normalize();
        let up = forward.cross(right).normalize();
        let aspect = pixels[0] as f32 / pixels[1] as f32;
        let camera = proj::perspective(game.settings.fov, aspect, 0.045, 290.0)
            * view_from(eye, forward, up);
        let hour = game.flow.solar_hour();
        let pitch = (hour - 6.0) * std::f32::consts::PI / 12.0;
        let day = smoothstep(-0.24, 0.33, pitch.sin());
        let sun = vec3(-0.62 * pitch.cos(), pitch.sin().max(0.15), -0.48).normalize();
        let house_a = game.course.houses[0].center;
        let house_b = game.course.houses[1].center;
        let center = house_a.midpoint(house_b) - Vec3::Y * 3.0;
        let light = proj::orthographic(-67.0, 67.0, -55.0, 55.0, 1.0, 198.0)
            * view_from(center + sun * 105.0, -sun, Vec3::Y);
        let frame = Frame {
            camera: camera.to_cols_array_2d(),
            light: light.to_cols_array_2d(),
            eye_fog: eye.extend(game.settings.fog).to_array(),
            forward_time: forward.extend(game.elapsed).to_array(),
            right_tan: right.extend((game.settings.fov * 0.5).tan()).to_array(),
            up_aspect: up.extend(aspect).to_array(),
            sun_day: sun.extend(day).to_array(),
            canopy: [center.y, 1.0 / super::material::WIDTH_METRES, 0.0, 0.0],
            lamps: [
                (house_a + vec3(0.85, 2.8, -2.45)).extend(6.4),
                (house_b + vec3(-0.80, 2.8, 2.45)).extend(6.4),
                (house_a + vec3(1.33, 2.45, 5.32)).extend(3.6),
                (house_b + vec3(-1.33, 2.45, -5.32)).extend(3.6),
            ]
            .map(|x| x.to_array()),
        };
        q.write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
        let actor = self
            .actor
            .as_mut()
            .zip(game.traveler.as_ref())
            .filter(|_| game.third_person);
        let actor = actor.map(|(draw, traveler)| {
            draw.staging.clear();
            traveler.build(game, &mut draw.staging);
            q.write_buffer(&draw.vertices, 0, bytemuck::cast_slice(&draw.staging));
            draw
        });
        let mut moving = Vec::new();
        if game.flow.is_open() || !game.third_person {
            let origin = if game.flow.is_open() {
                eye + forward * 0.91 - right * 0.31 - up * 0.12
            } else {
                eye + forward * 0.78 - right * 0.43 - up * 0.43
            };
            moving.extend(gameflow::astrolabe(
                origin,
                right,
                up,
                forward,
                game.flow.is_open(),
            ));
        }
        assert!(
            moving.len() <= DYNAMIC_VERTICES,
            "Fantasia foreground exceeds its GPU budget"
        );
        if !moving.is_empty() {
            q.write_buffer(&self.foreground, 0, bytemuck::cast_slice(&moving));
        }

        let mut cmd = d.create_command_encoder(&w::CommandEncoderDescriptor {
            label: Some("Boughward frame"),
        });
        if self.shadow_hour != Some(hour) {
            let mut pass = cmd.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("Cook canopy shadows"),
                color_attachments: &[],
                depth_stencil_attachment: Some(depth_attachment(&self.shadow_depth)),
                ..Default::default()
            });
            pass.set_pipeline(&self.sunlight);
            pass.set_bind_group(0, &self.frame_group, &[]);
            pass.set_vertex_buffer(0, self.scenery.slice(..));
            pass.set_index_buffer(self.scenery_indices.slice(..), w::IndexFormat::Uint32);
            for range in self
                .visibility
                .visible(&Frustum::from_view_projection(&light))
            {
                pass.draw_indexed(range.clone(), 0, 0..1);
            }
            self.shadow_hour = Some(hour);
        }
        let view = target.create_view(&Default::default());
        {
            let mut pass = cmd.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("Draw the Boughward"),
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Clear(w::Color::BLACK),
                        store: w::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(depth_attachment(&self.depth.as_ref().unwrap().1)),
                ..Default::default()
            });
            pass.set_pipeline(&self.sky);
            pass.set_bind_group(0, &self.frame_group, &[]);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&self.solids);
            pass.set_bind_group(0, &self.frame_group, &[]);
            pass.set_bind_group(1, &self.shadow_group, &[]);
            pass.set_vertex_buffer(0, self.scenery.slice(..));
            pass.set_index_buffer(self.scenery_indices.slice(..), w::IndexFormat::Uint32);
            for range in self
                .visibility
                .visible(&Frustum::from_view_projection(&camera))
            {
                pass.draw_indexed(range.clone(), 0, 0..1);
            }
            if let Some(actor) = actor {
                pass.set_vertex_buffer(0, actor.vertices.slice(..));
                pass.set_index_buffer(actor.indices.slice(..), w::IndexFormat::Uint32);
                pass.draw_indexed(0..actor.count, 0, 0..1);
            }
            if !moving.is_empty() {
                pass.set_vertex_buffer(0, self.foreground.slice(..));
                pass.draw(0..moving.len() as u32, 0..1);
            }
        }
        q.submit([cmd.finish()]);
    }
}

fn view_from(eye: Vec3, forward: Vec3, up: Vec3) -> Mat4 {
    let right = up.cross(forward).normalize();
    let up = forward.cross(right);
    Mat4::from_cols(
        right.extend(0.0),
        up.extend(0.0),
        (-forward).extend(0.0),
        eye.extend(1.0),
    )
    .inverse()
}

fn smoothstep(start: f32, end: f32, x: f32) -> f32 {
    let t = ((x - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn depth_attachment(view: &w::TextureView) -> w::RenderPassDepthStencilAttachment<'_> {
    w::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(w::Operations {
            load: w::LoadOp::Clear(1.0),
            store: w::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}

fn bark_texture(
    d: &w::Device,
    q: &w::Queue,
    image: &image::RgbaImage,
    format: w::TextureFormat,
) -> w::TextureView {
    let dimensions = w::Extent3d {
        width: image.width(),
        height: image.height(),
        depth_or_array_layers: 1,
    };
    let mip_count = dimensions.width.ilog2() + 1;
    let texture = d.create_texture(&w::TextureDescriptor {
        label: Some("Fantasia metasequoia bark"),
        size: dimensions,
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut mip = image.clone();
    for level in 0..mip_count {
        let (width, height) = mip.dimensions();
        q.write_texture(
            w::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level,
                origin: w::Origin3d::ZERO,
                aspect: w::TextureAspect::All,
            },
            mip.as_raw(),
            w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        if level + 1 < mip_count {
            mip = image::imageops::resize(
                &mip,
                width / 2,
                height / 2,
                image::imageops::FilterType::Triangle,
            );
        }
    }
    texture.create_view(&Default::default())
}
