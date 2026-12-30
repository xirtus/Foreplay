// SPDX-License-Identifier: MPL-2.0
//! Burnt flakes: scraps of charred paint, paper and cloth that a fire carries off.
//!
//! They are part of the gas rather than an effect beside it. Each one drifts in the solver's own
//! wind on the graphics card, slides and tumbles as flat things do, glows at the edge while it
//! still burns, and ends as grey ash. (`foreplay-iguazu` throws grains that hit the ground and come
//! to rest; it knows nothing of the gas.) Smoke in front of a flake hides it.

use crate::gas::Gas;
use bevy_math::{Mat4, Vec3};
use foreplay_veil::Look;

/// Flakes one fire can have in the air.
pub const MOST_FLAKES: usize = 16384;

/// One scrap at the moment it comes loose.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Flake {
    pub at: [f32; 3],
    age: f32,
    pub velocity: [f32; 3],
    /// Seconds until it is gone.
    pub life: f32,
    /// Half its length, metres.
    pub size: f32,
    /// 0 to 1: its shape and how it tumbles.
    pub seed: f32,
    /// 1000 K.
    heat: f32,
    /// Share that is ash.
    pub ash: f32,
    /// Speed at which it sinks in still air, m/s: 1 or 2 for a flake, 10 and more for a splinter,
    /// which flies on where a flake is stopped at once.
    pub sinks: f32,
    unused: [f32; 3],
}

impl Flake {
    /// `temperature` in K.
    #[must_use]
    pub fn new(at: Vec3, velocity: Vec3, size: f32, temperature: f32, life: f32, seed: f32) -> Self {
        Self { at: at.to_array(), age: 0.0, velocity: velocity.to_array(), life, size, seed, heat: temperature * 0.001, ash: 0.0, sinks: 0.7 + 1.5 * (seed * 7.3).fract(), unused: [0.0; 3] }
    }
}

/// How the flakes are lit and seen.
#[derive(Clone, Copy, Debug)]
pub struct Sight {
    pub view_proj: Mat4,
    pub eye: Vec3,
    /// Size of a pixel a metre away.
    pub pixel: f32,
    pub sun: Vec3,
    pub sun_colour: Vec3,
    pub sky: Vec3,
    pub ground: Vec3,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Numbers {
    view_proj: [[f32; 4]; 4],
    rows: [[f32; 4]; 8],
}

#[derive(Debug)]
struct CachedGroups {
    gas_id: u64,
    step: [wgpu::BindGroup; 2],
    draw: [wgpu::BindGroup; 2],
}

/// The flakes of one box of gas.
#[derive(Debug)]
pub struct Flakes {
    flakes: wgpu::Buffer,
    step_numbers: wgpu::Buffer,
    draw_numbers: wgpu::Buffer,
    layout: [wgpu::BindGroupLayout; 2],
    drift: wgpu::ComputePipeline,
    picture: wgpu::RenderPipeline,
    lin: wgpu::Sampler,
    cache: Option<CachedGroups>,
    next: usize,
    /// How many places were ever filled, and when the last flake is gone.
    used: usize,
    until: f32,
}

impl Flakes {
    /// Draws into an HDR picture of format `target` with a reversed depth buffer beside it.
    #[must_use]
    pub fn new(dev: &wgpu::Device, target: wgpu::TextureFormat) -> Self {
        let buffer = |size, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some("flakes"), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let numbers = || buffer(size_of::<Numbers>() as u64, wgpu::BufferUsages::UNIFORM);
        let buf = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let map = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false };
        let layout = [
            {
                let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
                let entries = [
                    entry(0, buf(wgpu::BufferBindingType::Uniform)),
                    entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                    entry(2, map),
                    entry(3, map),
                    entry(4, buf(wgpu::BufferBindingType::Storage { read_only: false })),
                ];
                dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("flakes"), entries: &entries })
            },
            {
                let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty, count: None };
                let entries = [
                    entry(0, buf(wgpu::BufferBindingType::Uniform)),
                    entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                    entry(2, map),
                    entry(5, buf(wgpu::BufferBindingType::Storage { read_only: true })),
                ];
                dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("flakes"), entries: &entries })
            },
        ];
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("flakes"), source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/flakes.wgsl").into()) });
        let lay = |l| dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("flakes"), bind_group_layouts: &[Some(l)], immediate_size: 0 });
        let drift = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("flakes drift"), layout: Some(&lay(&layout[0])), module: &module, entry_point: Some("drift"), compilation_options: Default::default(), cache: None });
        let over = wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
        let picture = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("flakes"),
            layout: Some(&lay(&layout[1])),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::Greater), stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: target, blend: Some(over), write_mask: wgpu::ColorWrites::ALL })] }),
            multiview_mask: None,
            cache: None,
        });
        let lin = dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        Self { flakes: buffer((MOST_FLAKES * size_of::<Flake>()) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC), step_numbers: numbers(), draw_numbers: numbers(), layout, drift, picture, lin, cache: None, next: 0, used: 0, until: 0.0 }
    }

    /// The flakes on the card, as [`Flake`]s, for checks.
    #[must_use]
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.flakes
    }

    fn make_step_group(&self, dev: &wgpu::Device, g: &wgpu::TextureView, u: &wgpu::TextureView) -> wgpu::BindGroup {
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let entries = [
            entry(0, self.step_numbers.as_entire_binding()),
            entry(1, wgpu::BindingResource::Sampler(&self.lin)),
            entry(2, wgpu::BindingResource::TextureView(g)),
            entry(3, wgpu::BindingResource::TextureView(u)),
            entry(4, self.flakes.as_entire_binding()),
        ];
        dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("flakes"), layout: &self.layout[0], entries: &entries })
    }

    fn make_draw_group(&self, dev: &wgpu::Device, g: &wgpu::TextureView) -> wgpu::BindGroup {
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let entries = [
            entry(0, self.draw_numbers.as_entire_binding()),
            entry(1, wgpu::BindingResource::Sampler(&self.lin)),
            entry(2, wgpu::BindingResource::TextureView(g)),
            entry(5, self.flakes.as_entire_binding()),
        ];
        dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("flakes"), layout: &self.layout[1], entries: &entries })
    }

    fn ensure_cache(&mut self, dev: &wgpu::Device, gas: &Gas) {
        let id = gas.id();
        let stale = self.cache.as_ref().is_none_or(|c| c.gas_id != id);
        if stale {
            let (g0, u0) = gas.texture_pair(0);
            let (g1, u1) = gas.texture_pair(1);
            let (gv0, uv0) = (g0.create_view(&Default::default()), u0.create_view(&Default::default()));
            let (gv1, uv1) = (g1.create_view(&Default::default()), u1.create_view(&Default::default()));
            self.cache = Some(CachedGroups {
                gas_id: id,
                step: [self.make_step_group(dev, &gv0, &uv0), self.make_step_group(dev, &gv1, &uv1)],
                draw: [self.make_draw_group(dev, &gv0), self.make_draw_group(dev, &gv1)],
            });
        }
    }

    fn rows(gas: &Gas, dt: f32) -> [[f32; 4]; 8] {
        let v = gas.volume();
        let mut rows = [[0.0; 4]; 8];
        rows[1] = v.origin.extend(v.cell).to_array();
        rows[2] = v.cells.as_vec3().extend(v.time).to_array();
        rows[3] = [v.wind.x, v.wind_height, v.wind.z, dt];
        rows
    }

    /// Lets `new` ones loose and moves all of them on by `dt`. Call it after [`Gas::step`]. When
    /// there are too many the oldest go.
    pub fn step(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, gas: &Gas, dt: f32, new: &[Flake]) {
        if !new.is_empty() {
            // Keep the newest MOST_FLAKES when more are passed than fit in the ring.
            let kept = &new[new.len().saturating_sub(MOST_FLAKES)..];
            let mut left = kept;
            while !left.is_empty() {
                let (now, later) = left.split_at(left.len().min(MOST_FLAKES - self.next));
                queue.write_buffer(&self.flakes, (self.next * size_of::<Flake>()) as u64, bytemuck::cast_slice(now));
                self.used = self.used.max(self.next + now.len());
                self.next = (self.next + now.len()) % MOST_FLAKES;
                left = later;
            }
            let now = gas.time();
            self.until = kept.iter().fold(self.until, |u, f| {
                let life = if f.life.is_finite() { f.life.max(0.0) } else { 0.0 };
                u.max(now + life)
            });
        }
        if self.used == 0 || gas.time() > self.until {
            self.used = 0;
            self.next = 0;
            return;
        }
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        if dt == 0.0 {
            return;
        }
        queue.write_buffer(&self.step_numbers, 0, bytemuck::bytes_of(&Numbers { view_proj: [[0.0; 4]; 4], rows: Self::rows(gas, dt) }));
        let idx = gas.newest_index();
        self.ensure_cache(dev, gas);
        let group = &self.cache.as_ref().expect("cache populated").step[idx];
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("flakes"), timestamp_writes: None });
            pass.set_pipeline(&self.drift);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups((self.used as u32).div_ceil(64), 1, 1);
        }
        queue.submit([enc.finish()]);
    }

    /// Lays them over `hdr`, after the smoke.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&self, dev: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, gas: &Gas, look: &Look, sight: &Sight, depth: &wgpu::TextureView, hdr: &wgpu::TextureView) {
        if self.used == 0 || !sight.pixel.is_finite() {
            return;
        }
        let mut rows = Self::rows(gas, 0.0);
        rows[0] = sight.eye.extend(sight.pixel).to_array();
        rows[4] = sight.sky.extend(look.fire).to_array();
        rows[5] = sight.sun.extend(look.soot_stops).to_array();
        rows[6] = sight.sun_colour.extend(look.fire_contrast).to_array();
        rows[7] = sight.ground.extend(look.dust_stops).to_array();
        queue.write_buffer(&self.draw_numbers, 0, bytemuck::bytes_of(&Numbers { view_proj: sight.view_proj.to_cols_array_2d(), rows }));
        let fallback;
        let group = if let Some(cached) = self.cache.as_ref().filter(|c| c.gas_id == gas.id()) {
            &cached.draw[gas.newest_index()]
        } else {
            let g_view = gas.volume().gas.create_view(&Default::default());
            fallback = self.make_draw_group(dev, &g_view);
            &fallback
        };
        let keep = wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store };
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("flakes"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: hdr, depth_slice: None, resolve_target: None, ops: keep })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
            ..Default::default()
        });
        pass.set_pipeline(&self.picture);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..6, 0..self.used as u32);
    }
}
