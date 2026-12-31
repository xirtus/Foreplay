// SPDX-License-Identifier: MPL-2.0
//! Drops of fat and oil in a [`Cloud`]: hundreds of them, each a body with a skin of its own.

use crate::cloud::Cloud;
use crate::fat::{Oil, beads};
use bevy_math::Vec3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Bead {
    pub at: [f32; 3],
    /// Metres; 0 is no drop.
    pub radius: f32,
    pub velocity: [f32; 3],
    goal: u32,
    axis: [f32; 3],
    /// How much longer than round along its axis.
    pub long: f32,
    swing: f32,
    luck: f32,
    rest: f32,
    age: f32,
}

/// The drops of one oil in one cloud.
#[derive(Debug)]
pub struct Beads {
    pub oil: Oil,
    /// Light it swallows, 1/m in red, green and blue.
    pub tint: Vec3,
    /// How far behind the drops the scene is that they show upside down, m.
    pub behind: f32,
    /// How fast a drop that has come up to the surface goes over into the film there, radii a second; 0: it stays a drop.
    pub spreads: f32,
    /// 0, or up to 1 for drops that are not seen any more.
    pub fades: f32,
    most: u32,
    table_size: u32,
    slot: u32,
    dice: u32,
    left: f32,
    fresh: Vec<Bead>,
    pub(crate) all: wgpu::Buffer,
    scratch: wgpu::Buffer,
    numbers: wgpu::Buffer,
    pub(crate) look: wgpu::Buffer,
    group: wgpu::BindGroup,
    lines: [wgpu::ComputePipeline; 5],
}

impl Beads {
    /// Room for `most` drops; uses a 3D spatial hash so thousands of drops step cleanly in linear time.
    #[must_use]
    pub fn new(dev: &wgpu::Device, cloud: &Cloud, oil: Oil, most: u32) -> Self {
        let cap = most.max(1);
        let table_size = cap.saturating_mul(2).max(1024).next_power_of_two();
        let store = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let buffer = |label, size: u64, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let beads_bytes = u64::from(cap) * size_of::<Bead>() as u64;
        let all = buffer("ombre beads", beads_bytes, store);
        let scratch = buffer("ombre beads scratch", beads_bytes, store);
        let numbers = buffer("ombre oil", 48, uniform);
        let look = buffer("ombre oil's look", 32, uniform);
        let atomics = buffer("ombre bead atomics", u64::from(2 + table_size + cap) * 4, store);
        let links = buffer("ombre bead links", u64::from(cap) * 8, store);
        let kinds = [
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: false },
        ];
        let entries: Vec<_> = kinds
            .iter()
            .enumerate()
            .map(|(i, &ty)| wgpu::BindGroupLayoutEntry { binding: i as u32, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None })
            .collect();
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ombre beads"), entries: &entries });
        let entries: Vec<_> = [&all, &numbers, &scratch, &atomics, &links].iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let group = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("ombre beads"), layout: &layout, entries: &entries });
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ombre beads"),
            source: wgpu::ShaderSource::Wgsl(concat!(include_str!("../shaders/flow.wgsl"), include_str!("../shaders/beads.wgsl")).into()),
        });
        let lay = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ombre beads"), bind_group_layouts: &[Some(cloud.flow_layout()), Some(&layout)], immediate_size: 0 });
        let lines = ["clear", "float_", "bin", "meet", "join"]
            .map(|entry| dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(&lay), module: &module, entry_point: Some(entry), compilation_options: Default::default(), cache: None }));
        Self { oil, tint: Vec3::new(18.0, 85.0, 450.0), behind: 0.2, spreads: 0.0, fades: 0.0, most, table_size, slot: most, dice: 0x2545_F491, left: 0.0, fresh: Vec::new(), all, scratch, numbers, look, group, lines }
    }

    fn luck(&mut self) -> f32 {
        crate::cloud::roll(&mut self.dice)
    }

    /// No drops any more.
    pub fn forget(&mut self, queue: &wgpu::Queue) {
        (self.left, self.slot) = (0.0, self.most);
        self.fresh.clear();
        let zeros = vec![0u8; self.all.size() as usize];
        queue.write_buffer(&self.all, 0, &zeros);
        queue.write_buffer(&self.scratch, 0, &zeros);
    }

    /// One drop.
    pub fn add(&mut self, at: Vec3, radius: f32, velocity: Vec3) {
        if !at.is_finite() || !radius.is_finite() || radius <= 0.0 || !velocity.is_finite() {
            return;
        }
        let luck = self.luck();
        self.fresh.push(Bead { at: at.to_array(), radius, velocity: velocity.to_array(), goal: u32::MAX, axis: [0.0, 1.0, 0.0], long: 0.3 * luck, luck, ..Bead::default() });
    }

    /// Oil leaks out of a hole of `radius` metres at `flow` m³/s for `dt` seconds. The thread it makes
    /// breaks into drops at once.
    pub fn leak(&mut self, at: Vec3, velocity: Vec3, radius: f32, flow: f32, dt: f32) {
        if !at.is_finite() || !velocity.is_finite() || !radius.is_finite() || radius <= 0.0 || !flow.is_finite() || flow <= 0.0 || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.left += flow * dt;
        for _ in 0..64 {
            // drops of many sizes, as many small ones as there is room for between the big
            let r = beads(radius) * (0.35 + 0.9 * self.luck().powf(1.7));
            let v = 4.18879 * r * r * r;
            if v > self.left {
                break;
            }
            self.left -= v;
            let off = Vec3::new(self.luck(), self.luck(), self.luck()) - 0.5;
            self.add(at + off * radius, r, velocity + off * velocity.length() * 0.4);
        }
    }

    /// Moves the drops on; call it after [`Cloud::step`] with the same `dt`. `surface` is the height
    /// at which they stop.
    pub fn step(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, cloud: &Cloud, dt: f32, surface: f32) {
        if self.most == 0 || !dt.is_finite() || dt < 0.0 || !surface.is_finite() {
            return;
        }
        if !self.fresh.is_empty() {
            // Upload newly added beads in at most 2 contiguous ring writes while reusing `self.fresh` capacity.
            let n = self.fresh.len();
            let keep = n.min(self.most as usize);
            let skip = ((n - keep) % self.most as usize) as u32;
            let start_slot = (self.slot % self.most + self.most - skip) % self.most;
            let hi = if start_slot == 0 { self.most } else { start_slot };
            let stride = size_of::<Bead>() as u64;
            let tail = &mut self.fresh[n - keep..];
            let first = keep.min(hi as usize);
            tail[..first].reverse();
            let first_offset = u64::from(hi - first as u32) * stride;
            queue.write_buffer(&self.all, first_offset, bytemuck::cast_slice(&tail[..first]));
            let rest = keep - first;
            if rest > 0 {
                tail[first..].reverse();
                let second_slot = self.most - rest as u32;
                queue.write_buffer(&self.all, u64::from(second_slot) * stride, bytemuck::cast_slice(&tail[first..]));
                self.slot = second_slot;
            } else {
                self.slot = hi - first as u32;
            }
            self.fresh.clear();
        }
        let w = cloud.water();
        let o = self.oil;
        let w_density = if w.density.is_finite() && w.density > 0.0 { w.density } else { 1025.0 };
        let o_density = if o.density.is_finite() && o.density > 0.0 { o.density } else { w_density };
        let tension = if o.tension.is_finite() && o.tension > 0.0 { o.tension } else { 0.0 };
        let viscosity = if o.viscosity.is_finite() && o.viscosity > 0.0 { o.viscosity } else { 0.0 };
        let spreads = if self.spreads.is_finite() && self.spreads > 0.0 { self.spreads } else { 0.0 };
        let n: [[f32; 4]; 2] = [[0.0, tension / w_density, 0.0, (1.0 - o_density / w_density).max(0.0)], [surface, viscosity / o_density, dt, spreads]];
        queue.write_buffer(&self.numbers, 0, bytemuck::cast_slice(&n));
        queue.write_buffer(&self.numbers, 32, bytemuck::cast_slice(&[self.most, self.table_size, 0, 0]));
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ombre beads"), timestamp_writes: None });
            pass.set_bind_group(0, cloud.flow_group(), &[]);
            pass.set_bind_group(1, &self.group, &[]);
            let clear_groups = self.table_size.max(self.most).div_ceil(64);
            let bead_groups = self.most.div_ceil(64);
            pass.set_pipeline(&self.lines[0]);
            pass.dispatch_workgroups(clear_groups, 1, 1);
            for l in &self.lines[1..] {
                pass.set_pipeline(l);
                pass.dispatch_workgroups(bead_groups, 1, 1);
            }
        }
        queue.submit([enc.finish()]);
    }

    pub(crate) fn tell(&self, queue: &wgpu::Queue, behind: bool) {
        let tint = if self.tint.is_finite() { self.tint.max(Vec3::ZERO) } else { Vec3::ZERO };
        let index = if self.oil.index.is_finite() && self.oil.index > 0.0 { self.oil.index } else { 1.48 };
        let behind_dist = if self.behind.is_finite() && self.behind > 0.0 { self.behind } else { 0.2 };
        let fades = if self.fades.is_finite() { self.fades.clamp(0.0, 1.0) } else { 0.0 };
        let n = [tint.extend(index / 1.339).to_array(), [behind_dist, f32::from(u8::from(behind)), fades, 0.0]];
        queue.write_buffer(&self.look, 0, bytemuck::cast_slice(&n));
    }

    #[must_use]
    pub fn most(&self) -> u32 {
        self.most
    }

    /// Waits for the card and reads the drops there are. Slow: for tests.
    #[must_use]
    pub fn read(&self, dev: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Bead> {
        let mut all: Vec<Bead> = crate::cloud::read(dev, queue, &self.all, u64::from(self.most) * size_of::<Bead>() as u64);
        all.retain(|b| b.radius > 0.0);
        all
    }
}
