// SPDX-License-Identifier: MPL-2.0
//! Draws a creature made of [`Bone`]s into the same surface targets as the buildings.

use super::{DEPTH, HDR, IDS, bind, up};
use crate::creature::Bone;
use bevy_math::{Mat4, Vec3};

const WGSL: &str = include_str!("../../shaders/creature.wgsl");
const MOST: usize = 128;

#[derive(Debug)]
pub(super) struct Giant {
    lines: [wgpu::RenderPipeline; 2],
    /// One for the picture, one for the sun.
    views: [(wgpu::Buffer, wgpu::BindGroup); 2],
    bones: wgpu::Buffer,
    count: usize,
    ball: (Vec3, f32),
}

impl Giant {
    pub fn new(dev: &wgpu::Device) -> Self {
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hometown creature"), source: wgpu::ShaderSource::Wgsl(WGSL.into()) });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hometown creature"),
            entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, wgpu::BufferBindingType::Storage { read_only: true })],
        });
        let whole = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hometown creature"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let line = |fs: &str, targets: &[Option<wgpu::ColorTargetState>]| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("hometown creature"),
                layout: Some(&whole),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(fs), compilation_options: Default::default(), targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        let lines = [line("fs", &[Some(IDS.into()), Some(HDR.into())]), line("fs_depth", &[])];
        let buffer = |size, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some("hometown creature"), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bones = buffer(MOST as u64 * 32, wgpu::BufferUsages::STORAGE);
        let views = [0, 1].map(|_| {
            let b = buffer(160, wgpu::BufferUsages::UNIFORM);
            let g = bind(dev, &layout, &[b.as_entire_binding(), bones.as_entire_binding()]);
            (b, g)
        });
        Self { lines, views, bones, count: 0, ball: (Vec3::ZERO, 0.0) }
    }

    pub fn set(&mut self, queue: &wgpu::Queue, bones: &[Bone]) {
        let bones = &bones[..bones.len().min(MOST)];
        self.count = bones.len();
        if bones.is_empty() {
            return;
        }
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        let data: Vec<[f32; 8]> = bones
            .iter()
            .map(|b| {
                let (p, q) = (up(b.a), up(b.b));
                let r = Vec3::splat(b.ra.max(b.rb));
                lo = lo.min(p - r).min(q - r);
                hi = hi.max(p + r).max(q + r);
                [p.x, p.y, p.z, b.ra, q.x, q.y, q.z, b.rb + 10.0 * b.hide as u32 as f32]
            })
            .collect();
        self.ball = ((lo + hi) * 0.5, (hi - lo).length() * 0.5);
        queue.write_buffer(&self.bones, 0, bytemuck::cast_slice(&data));
    }

    /// Call before the pass; `sun` picks the sun's view instead of the eye's.
    pub fn prepare(&self, queue: &wgpu::Queue, sun: bool, view_proj: &[[f32; 4]; 4], size: (u32, u32)) {
        let inv = Mat4::from_cols_array_2d(view_proj).inverse();
        let mut data = [0f32; 40];
        data[..16].copy_from_slice(&inv.to_cols_array());
        data[16..32].copy_from_slice(bytemuck::cast_slice(view_proj));
        data[32..36].copy_from_slice(&self.ball.0.extend(self.ball.1).to_array());
        data[36..].copy_from_slice(&[self.count as f32, size.0 as f32, size.1 as f32, 0.0]);
        queue.write_buffer(&self.views[usize::from(sun)].0, 0, bytemuck::cast_slice(&data));
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, sun: bool) {
        if self.count == 0 {
            return;
        }
        let k = usize::from(sun);
        pass.set_pipeline(&self.lines[k]);
        pass.set_bind_group(0, &self.views[k].1, &[]);
        pass.draw(0..3, 0..1);
    }
}
