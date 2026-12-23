// SPDX-License-Identifier: MPL-2.0
//! Draws a lattice too fine to be simulated bar by bar: its mesh hangs in the cells of a coarse
//! frame and is carried along as the frame bends, glows and comes apart. Around it stand trees and
//! rows of houses.

use crate::show::HDR;
use bevy_math::{Quat, Vec3};
use foreplay_veil::{SURFACE_WGSL, Veil};

/// Room for the levels of a frame, four joints each.
const MOST_LEVELS: u64 = 64;

/// What stands around: one mesh in many places.
struct Crowd {
    corners: wgpu::Buffer,
    indices: wgpu::Buffer,
    many: u32,
    places: wgpu::Buffer,
    count: u32,
    group: wgpu::BindGroup,
}

/// One mesh of a baked file: box, corners and indices as they go to the card.
struct Baked<'a> {
    place: [f32; 6],
    corners: &'a [u8],
    indices: &'a [u8],
}

/// Takes one mesh off the front of `file`.
fn bite<'a>(file: &mut &'a [u8]) -> Option<Baked<'a>> {
    let word = |i: usize| file.get(i * 4..i * 4 + 4).map(|b| [b[0], b[1], b[2], b[3]]);
    let (corners, indices) = (u32::from_le_bytes(word(0)?) as usize, u32::from_le_bytes(word(1)?) as usize);
    let mut place = [0.0f32; 6];
    for (i, p) in place.iter_mut().enumerate() {
        *p = f32::from_le_bytes(word(2 + i)?);
    }
    let split = 32 + corners * 8;
    let end = split + indices * 4;
    let mesh = Baked { place, corners: file.get(32..split)?, indices: file.get(split..end)? };
    *file = &file[end..];
    Some(mesh)
}

/// A clipped plane tree as they line the Champ de Mars, 13 m high, in the format of a baked mesh:
/// marks 5 for bark and 6 for leaves.
fn tree() -> ([f32; 6], Vec<u8>, Vec<u8>) {
    let mut dice = 7u32;
    let mut next = || {
        dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (dice >> 8) as f32 / 16_777_215.0
    };
    let mut corners: Vec<(Vec3, u16)> = Vec::new();
    let ring = |y: f32, r: f32, k: usize| Vec3::new((k as f32 * 1.2566).cos() * r, y, (k as f32 * 1.2566).sin() * r);
    for k in 0..5 {
        let q = [ring(0.0, 0.30, k), ring(0.0, 0.30, k + 1), ring(5.5, 0.20, k), ring(5.5, 0.20, k + 1)];
        corners.extend([0, 1, 2, 2, 1, 3].map(|i| (q[i], 5)));
    }
    for i in 0..1100u16 {
        // most leaves are near the skin of a box with round corners
        let d = Vec3::new(next() - 0.5, next() - 0.5, next() - 0.5) * 2.0;
        let d = d / (d.abs().max_element() * 0.55 + d.length() * 0.45).max(1e-3) * (0.55 + 0.45 * next().sqrt());
        let at = Vec3::new(0.0, 8.6, 0.0) + d * Vec3::new(4.0, 4.4, 4.0);
        let turn = Quat::from_euler(bevy_math::EulerRot::XYZ, next() * 6.3, next() * 6.3, next() * 6.3);
        let s = 0.26 + 0.34 * next();
        let q = [Vec3::new(-s, 0.0, 0.0), Vec3::new(0.0, 0.5 * s, 0.0), Vec3::new(s, 0.1 * s, 0.0), Vec3::new(0.1 * s, -0.6 * s, 0.0)].map(|q| at + turn * q);
        corners.extend([0, 1, 2, 0, 2, 3].map(|k| (q[k], i * 8 + 6)));
    }
    let low = corners.iter().fold(Vec3::MAX, |a, c| a.min(c.0));
    let size = corners.iter().fold(Vec3::MIN, |a, c| a.max(c.0)) - low;
    let bytes = corners
        .iter()
        .flat_map(|(q, mark)| {
            let k = ((*q - low) / size * 65535.0).round();
            [k.x as u16, k.y as u16, k.z as u16, *mark]
        })
        .flat_map(u16::to_le_bytes)
        .collect();
    let indices = (0..corners.len() as u32).flat_map(u32::to_le_bytes).collect();
    ([low.x, low.y, low.z, size.x, size.y, size.z], bytes, indices)
}

/// Where the trees and the rows of houses stand: x, z, turn, and a number of their own.
fn places() -> [Vec<[f32; 4]>; 2] {
    let mut trees = Vec::new();
    for side in [-1.0f32, 1.0] {
        for row in 0..3 {
            for k in 0..46 {
                let n = (k * 3 + row) as f32 + side;
                trees.push([side * (64.0 + 9.0 * row as f32) + (n * 1.7).sin() * 0.5, 82.0 + 9.2 * k as f32, n * 2.4, n]);
            }
        }
        // the gardens at the feet, and the quay behind
        for k in 0..40 {
            let n = 400.0 + k as f32 * side;
            trees.push([side * (88.0 + 60.0 * (n * 7.13).sin().abs()), -75.0 + 3.6 * k as f32, n, n]);
            trees.push([side * (6.0 + 9.0 * k as f32), -128.0 - 5.0 * (n * 3.3).sin(), n, n]);
        }
    }
    let mut rows = Vec::new();
    let half = std::f32::consts::FRAC_PI_2;
    for k in 0..6 {
        let z = 95.0 + 71.0 * k as f32;
        // their fronts look at the park
        rows.push([-124.0, z, half, k as f32]);
        rows.push([124.0, z - 6.0, -half, 10.0 + k as f32]);
        rows.push([-196.0, z + 20.0, half, 20.0 + k as f32]);
        rows.push([196.0, z + 14.0, -half, 30.0 + k as f32]);
    }
    for k in 0..16 {
        let x = -560.0 + 72.0 * k as f32;
        rows.push([x, -330.0 - 26.0 * (x * 0.01).cos(), 0.0, 40.0 + k as f32]);
        rows.push([x + 31.0, -470.0, 0.0, 60.0 + k as f32]);
    }
    [trees, rows]
}

/// A mesh on the graphics card and what is needed to draw it.
#[allow(missing_debug_implementations)]
pub struct Iron {
    corners: wgpu::Buffer,
    indices: wgpu::Buffer,
    many: u32,
    joints: wgpu::Buffer,
    levels: wgpu::Buffer,
    group: wgpu::BindGroup,
    draw: wgpu::RenderPipeline,
    crowds: Vec<Crowd>,
    stand: wgpu::RenderPipeline,
    lay: [wgpu::RenderPipeline; 2],
    lay_group: wgpu::BindGroup,
    colour: wgpu::TextureView,
    even: wgpu::TextureView,
    depth: wgpu::TextureView,
}

impl Iron {
    /// `file` is what the example `eiffel_bake` of `foreplay-polyamour` writes; `numbers` the
    /// stage's uniforms. `None` if the file is not complete.
    #[must_use]
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue, veil: &Veil, numbers: &wgpu::Buffer, size: (u32, u32), file: &[u8]) -> Option<Self> {
        let mut rest = file;
        let (tower, row) = (bite(&mut rest)?, bite(&mut rest)?);
        let many = tower.indices.len() as u32 / 4;
        let buffer = |size: u64, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some("iron"), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let filled = |bytes: &[u8], usage| {
            let b = buffer(bytes.len() as u64, usage);
            queue.write_buffer(&b, 0, bytes);
            b
        };
        let corners = filled(tower.corners, wgpu::BufferUsages::VERTEX);
        let indices = filled(tower.indices, wgpu::BufferUsages::INDEX);
        let shape = |[a, b, c, d, e, f]: [f32; 6]| filled(bytemuck::cast_slice(&[a, b, c, 0.0, d, e, f, 0.0]), wgpu::BufferUsages::UNIFORM);
        let joints = buffer(64 * MOST_LEVELS, wgpu::BufferUsages::STORAGE);
        let levels = buffer(16 * MOST_LEVELS, wgpu::BufferUsages::STORAGE);

        let (v, f) = (wgpu::ShaderStages::VERTEX, wgpu::ShaderStages::FRAGMENT);
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let buf = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let (uniform, read) = (buf(wgpu::BufferBindingType::Uniform), buf(wgpu::BufferBindingType::Storage { read_only: true }));
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("iron"), entries: &[entry(0, v | f, uniform), entry(1, v, uniform), entry(2, v, read), entry(3, v, read)] });
        let bind = |shape: &wgpu::Buffer| {
            let entries = [numbers, shape, &joints, &levels].map(|b| b.as_entire_binding());
            let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("iron"), layout: &layout, entries: &entries })
        };
        let group = bind(&shape(tower.place));
        let leaves = tree();
        let [trees, rows] = places();
        let crowds = [(leaves.0, &leaves.1[..], &leaves.2[..], trees), (row.place, row.corners, row.indices, rows)]
            .into_iter()
            .map(|(place, corners, indices, places)| Crowd {
                corners: filled(corners, wgpu::BufferUsages::VERTEX),
                indices: filled(indices, wgpu::BufferUsages::INDEX),
                many: indices.len() as u32 / 4,
                places: filled(bytemuck::cast_slice(&places), wgpu::BufferUsages::VERTEX),
                count: places.len() as u32,
                group: bind(&shape(place)),
            })
            .collect();
        let code = format!("{}\n{}", SURFACE_WGSL.replace("VEIL_GROUP", "1"), include_str!("../shaders/iron.wgsl"));
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("iron"), source: wgpu::ShaderSource::Wgsl(code.into()) });
        let line = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("iron"), bind_group_layouts: &[Some(&layout), Some(veil.surface_layout())], immediate_size: 0 });
        let deep = |write, compare| wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(write), depth_compare: Some(compare), stencil: Default::default(), bias: Default::default() };
        let corner = wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Uint16x4] };
        let stand = wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![1 => Float32x4] };
        let solid = |vertex, fragment, buffers: &[Option<wgpu::VertexBufferLayout<'_>>]| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vertex),
                layout: Some(&line),
                vertex: wgpu::VertexState { module: &module, entry_point: Some(vertex), compilation_options: Default::default(), buffers },
                primitive: Default::default(),
                depth_stencil: Some(deep(true, wgpu::CompareFunction::Greater)),
                multisample: wgpu::MultisampleState { count: 4, ..Default::default() },
                fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(fragment), compilation_options: Default::default(), targets: &[Some(HDR.into())] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let draw = solid("vs", "fs", &[Some(corner.clone())]);
        let stand = solid("stands", "town", &[Some(corner), Some(stand)]);
        let lay_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iron over"),
            entries: &[
                entry(4, f, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(5, f, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: true }),
            ],
        });
        let lay_line = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("iron over"), bind_group_layouts: &[Some(&lay_layout)], immediate_size: 0 });
        // first the colour everywhere, then the depth where the iron fills most of a pixel
        let lay = [("over", wgpu::ColorWrites::ALL), ("deep", wgpu::ColorWrites::empty())].map(|(entry_point, write_mask)| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&lay_line),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("whole"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: Some(if entry_point == "deep" { deep(true, wgpu::CompareFunction::GreaterEqual) } else { deep(false, wgpu::CompareFunction::Always) }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: HDR, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        let texture = |format, samples| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("iron"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let (colour, even, depth) = (texture(HDR, 4), texture(HDR, 1), texture(wgpu::TextureFormat::Depth32Float, 4));
        let lay_group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iron over"),
            layout: &lay_layout,
            entries: &[wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&even) }, wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&depth) }],
        });
        Some(Self { corners, indices, many, joints, levels, group, draw, crowds, stand, lay, lay_group, colour, even, depth })
    }

    /// Lays the mesh over the picture `hdr` and its `depth`. See `Eiffel::skeleton` for the rest.
    #[allow(clippy::too_many_arguments)]
    pub fn paint(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, surface: &wgpu::BindGroup, joints: &[[f32; 4]], levels: &[[f32; 4]], hdr: &wgpu::TextureView, depth: &wgpu::TextureView) {
        assert!(levels.len() as u64 <= MOST_LEVELS && joints.len() == levels.len() * 4, "four joints a level");
        let mut all = levels.to_vec();
        // marks the end
        all.resize(MOST_LEVELS as usize, [f32::MAX, 0.0, 0.0, 0.0]);
        queue.write_buffer(&self.joints, 0, bytemuck::cast_slice(joints));
        queue.write_buffer(&self.levels, 0, bytemuck::cast_slice(&all));
        let onto = |view, resolve_target, load, store| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target, ops: wgpu::Operations { load, store } });
        let deep = |view, load| Some(wgpu::RenderPassDepthStencilAttachment { view, depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }), stencil_ops: None });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("iron"),
                color_attachments: &[onto(&self.colour, Some(&self.even), wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), wgpu::StoreOp::Discard)],
                depth_stencil_attachment: deep(&self.depth, wgpu::LoadOp::Clear(0.0)),
                ..Default::default()
            });
            pass.set_pipeline(&self.draw);
            pass.set_bind_group(0, &self.group, &[]);
            pass.set_bind_group(1, surface, &[]);
            pass.set_vertex_buffer(0, self.corners.slice(..));
            pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.many, 0, 0..1);
            pass.set_pipeline(&self.stand);
            for c in &self.crowds {
                pass.set_bind_group(0, &c.group, &[]);
                pass.set_vertex_buffer(0, c.corners.slice(..));
                pass.set_vertex_buffer(1, c.places.slice(..));
                pass.set_index_buffer(c.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..c.many, 0, 0..c.count);
            }
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iron over"),
            color_attachments: &[onto(hdr, None, wgpu::LoadOp::Load, wgpu::StoreOp::Store)],
            depth_stencil_attachment: deep(depth, wgpu::LoadOp::Load),
            ..Default::default()
        });
        for line in &self.lay {
            pass.set_pipeline(line);
            pass.set_bind_group(0, &self.lay_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
