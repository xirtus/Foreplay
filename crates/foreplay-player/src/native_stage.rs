// SPDX-License-Identifier: MPL-2.0
//! Static base, optional detail layer and streamed actors share the sunlight
//! and color passes. The host owns camera, simulation and material choices.
use crate::{
    land::{SHADER, camera, models},
    native,
};
use bevy_math::{Mat4, Vec3, proj, vec3};
use models::Vertex;
use wgpu::{self as w, util::DeviceExt};
pub fn look(eye: Vec3, focus: Vec3) -> Mat4 {
    let z = (eye - focus).normalize();
    let x = Vec3::Y.cross(z).normalize();
    Mat4::from_cols(
        x.extend(0.),
        z.cross(x).extend(0.),
        z.extend(0.),
        eye.extend(1.),
    )
    .inverse()
}
fn view(
    d: &w::Device,
    width: u32,
    height: u32,
    format: w::TextureFormat,
    count: u32,
) -> w::TextureView {
    d.create_texture(&w::TextureDescriptor {
        label: Some("Stage"),
        size: w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: count,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT
            | if count == 1 {
                w::TextureUsages::TEXTURE_BINDING
            } else {
                w::TextureUsages::empty()
            },
        view_formats: &[],
    })
    .create_view(&Default::default())
}
fn buffer(d: &w::Device, v: &[Vertex]) -> (w::Buffer, u32) {
    (
        d.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("Village"),
            contents: bytemuck::cast_slice(v),
            usage: w::BufferUsages::VERTEX,
        }),
        v.len() as u32,
    )
}
const DEPTH: w::TextureFormat = w::TextureFormat::Depth32Float;
pub fn scene(d: &w::Device, f: w::TextureFormat) -> native::Draw {
    let shader = d.create_shader_module(w::ShaderModuleDescriptor {
        label: Some("Dappled light"),
        source: w::ShaderSource::Wgsl(SHADER.into()),
    });
    let params = d.create_buffer(&w::BufferDescriptor {
        label: None,
        size: 176,
        usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let sun = vec3(-0.65, 1., -0.58).normalize();
    let light = proj::orthographic(-24., 24., -24., 24., 1., 88.) * look(sun * 45., Vec3::ZERO);
    let shadow = view(d, 2048, 2048, DEPTH, 1);
    let sampler = d.create_sampler(&w::SamplerDescriptor {
        compare: Some(w::CompareFunction::LessEqual),
        min_filter: w::FilterMode::Linear,
        mag_filter: w::FilterMode::Linear,
        ..Default::default()
    });
    let pipe = |depth: bool| {
        let outputs = [Some(f.into())];
        let p = d.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("Village"),
            layout: None,
            vertex: w::VertexState {
                module: &shader,
                entry_point: Some(if depth { "sun" } else { "eye" }),
                buffers: &[Some(w::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: w::VertexStepMode::Vertex,
                    attributes: &w::vertex_attr_array![0=>Float32x3,1=>Snorm8x4,2=>Uint32],
                })],
                compilation_options: Default::default(),
            },
            fragment: (!depth).then_some(w::FragmentState {
                module: &shader,
                entry_point: Some("color"),
                targets: &outputs,
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(w::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(w::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: if depth {
                    w::DepthBiasState {
                        constant: 2,
                        slope_scale: 1.5,
                        clamp: 0.,
                    }
                } else {
                    Default::default()
                },
            }),
            multisample: w::MultisampleState {
                count: if depth { 1 } else { 4 },
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        });
        let bindings = [
            w::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: w::BindingResource::TextureView(&shadow),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: w::BindingResource::Sampler(&sampler),
            },
        ];
        let b = d.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &p.get_bind_group_layout(0),
            entries: &bindings[..if depth { 1 } else { 3 }],
        });
        (p, b)
    };
    let passes = [pipe(true), pipe(false)];
    let mut permanent = None;
    let mut golden = None;
    let mut animated = Vec::new();
    let mut attachments = None;
    let mut stream: Option<w::Buffer> = None;
    Box::new(move |d, q, t, g| {
        let size = (t.width(), t.height());
        if attachments.as_ref().is_none_or(|(s, _, _)| *s != size) {
            attachments = Some((
                size,
                view(d, size.0, size.1, DEPTH, 4),
                view(d, size.0, size.1, f, 4),
            ))
        }
        let (_, depth, msaa) = attachments.as_ref().unwrap();
        let output = t.create_view(&Default::default());
        let (clip, eye) = camera(g, size.0 as f32 / size.1 as f32);
        let mut uniforms = [[0.; 4]; 11];
        uniforms[..4].copy_from_slice(&clip.to_cols_array_2d());
        uniforms[4..8].copy_from_slice(&light.to_cols_array_2d());
        uniforms[8] = eye.extend(g.ticks as f32 / 60.).to_array();
        uniforms[9] = sun.extend(if f.is_srgb() { 1. } else { 0. }).to_array();
        uniforms[10] = [f32::from(g.k.golden), g.pos.x, g.pos.y, 0.];
        q.write_buffer(&params, 0, bytemuck::cast_slice(&uniforms));
        let base = permanent.get_or_insert_with(|| buffer(d, &models::base(&g.k)));
        if g.k.golden {
            golden.get_or_insert_with(|| buffer(d, &models::details(&g.k)));
        }
        animated.clear();
        models::animate(g, &mut animated);
        let bytes = bytemuck::cast_slice(&animated);
        if stream
            .as_ref()
            .is_none_or(|buf| buf.size() < bytes.len() as u64)
        {
            stream = Some(d.create_buffer(&w::BufferDescriptor {
                label: Some("Animated geometry"),
                size: bytes.len().next_power_of_two() as u64,
                usage: w::BufferUsages::VERTEX | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let actors = stream.as_ref().unwrap();
        q.write_buffer(actors, 0, bytes);
        let mut cmd = d.create_command_encoder(&Default::default());
        let colors = [Some(w::RenderPassColorAttachment {
            view: msaa,
            resolve_target: Some(&output),
            depth_slice: None,
            ops: w::Operations {
                load: w::LoadOp::Clear(w::Color {
                    r: 0.79,
                    g: 0.88,
                    b: 0.91,
                    a: 1.,
                }),
                store: w::StoreOp::Discard,
            },
        })];
        for (i, (pipeline, bg)) in passes.iter().enumerate() {
            let mut pass = cmd.begin_render_pass(&w::RenderPassDescriptor {
                label: Some(crate::TITLE),
                color_attachments: if i == 0 { &[] } else { &colors },
                depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                    view: if i == 0 { &shadow } else { depth },
                    depth_ops: Some(w::Operations {
                        load: w::LoadOp::Clear(1.),
                        store: w::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            for (buf, count) in std::iter::once(&*base).chain(golden.iter().filter(|_| g.k.golden))
            {
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..*count, 0..1);
            }
            pass.set_vertex_buffer(0, actors.slice(..));
            pass.draw(0..animated.len() as u32, 0..1);
        }
        q.submit([cmd.finish()]);
    })
}
