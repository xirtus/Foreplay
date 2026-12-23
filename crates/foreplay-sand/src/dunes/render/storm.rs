// SPDX-License-Identifier: MPL-2.0
//! The dust storm on the graphics card: see `storm.wgsl` for what each step does.

use bytemuck::{Pod, Zeroable};

/// What kind of storm, and where.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StormSpec {
    /// Cells along the wind, up and across it.
    pub cells: [u32; 3],
    /// Side of a cell, metres.
    pub cell: f32,
    /// Where the box begins, metres downwind of the origin (so below 0), and at what height.
    pub begins: f32,
    /// Its middle across the wind, metres from the origin.
    pub aside: f32,
    pub floor: f32,
    /// Where it blows to, radians from +X towards +Z.
    pub toward: f32,
    /// Wind behind the front, m/s.
    pub wind: f32,
    /// Height of the wall as it enters, metres.
    pub tall: f32,
    /// How much light one metre of full dust takes: 0.03 is a storm you can see 100 m in.
    pub thick: f32,
}

impl Default for StormSpec {
    fn default() -> Self {
        Self { cells: [176, 44, 112], cell: 8.0, begins: -760.0, aside: 0.0, floor: -4.0, toward: 0.0, wind: 17.0, tall: 175.0, thick: 0.05 }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Numbers {
    size: [f32; 4],
    step: [f32; 4],
    front: [f32; 4],
    land: [f32; 4],
    toward: [f32; 4],
    sun: [f32; 4],
    corner: [f32; 4],
}

pub struct Storm {
    pub spec: StormSpec,
    /// Seconds since it began.
    pub clock: f32,
    numbers: wgpu::Buffer,
    /// Velocity and dust; light that gets through.
    pub air: [wgpu::TextureView; 2],
    pub shine: wgpu::TextureView,
    begin: [wgpu::BindGroup; 2],
    binds: [wgpu::BindGroup; 4],
    pipes: [wgpu::ComputePipeline; 5],
    fresh: bool,
}

impl std::fmt::Debug for Storm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storm").field("spec", &self.spec).field("clock", &self.clock).finish()
    }
}

/// Rounds of the pressure in each step; an even number.
const ROUNDS: usize = 28;

impl Storm {
    pub fn new(device: &wgpu::Device, spec: StormSpec, land: &wgpu::TextureView) -> Self {
        let size = wgpu::Extent3d { width: spec.cells[0], height: spec.cells[1], depth_or_array_layers: spec.cells[2] };
        let volume = |label, format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let air = ["storm air a", "storm air b"].map(|l| volume(l, wgpu::TextureFormat::Rgba16Float));
        let press = ["storm pressure a", "storm pressure b"].map(|l| volume(l, wgpu::TextureFormat::R32Float));
        let shine = volume("storm light", wgpu::TextureFormat::Rgba16Float);
        let numbers = device.create_buffer(&wgpu::BufferDescriptor { label: Some("storm"), size: 112, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let tex = |filterable, d| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: d, multisampled: false };
        let out = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D3 };
        let (d2, d3) = (wgpu::TextureViewDimension::D2, wgpu::TextureViewDimension::D3);
        // three sets may write at once at most: each pass gets what it needs and stand-ins for the rest
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("storm"),
            entries: &[
                entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
                entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(2, tex(true, d3)),
                entry(3, tex(false, d3)),
                entry(4, tex(false, d2)),
                entry(5, out(wgpu::TextureFormat::Rgba16Float)),
                entry(6, out(wgpu::TextureFormat::R32Float)),
                entry(7, out(wgpu::TextureFormat::Rgba16Float)),
            ],
        });
        let bind = |a: usize, p: usize| {
            let entries: Vec<_> = [&air[a], &press[p], land, &air[1 - a], &press[1 - p], &shine]
                .into_iter()
                .zip(2..)
                .map(|(v, binding)| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) })
                .chain([wgpu::BindGroupEntry { binding: 0, resource: numbers.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) }])
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("storm"), layout: &layout, entries: &entries })
        };
        let begin = [bind(0, 0), bind(1, 1)];
        // air, pressure: (0,0) (1,0) (1,1) (0,1)
        let binds = [bind(0, 0), bind(1, 0), bind(1, 1), bind(0, 1)];
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("storm"), source: wgpu::ShaderSource::Wgsl(include_str!("storm.wgsl").into()) });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("storm"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipes = ["begin", "move_", "even", "settle", "shine"].map(|e| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&pl), module: &module, entry_point: Some(e), compilation_options: Default::default(), cache: None })
        });
        Self { spec, clock: 0.0, numbers, air, shine, begin, binds, pipes, fresh: true }
    }

    /// Lets the storm go on by `dt` seconds (0.6 at most is wise) in a submit of its own. `corner`
    /// and `period` say where the dunes lie, `sun` points to the sun.
    pub fn step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32, corner: [f32; 2], period: f32, sun: [f32; 3]) {
        let s = &self.spec;
        self.clock += dt;
        let (sn, cs) = (s.toward.sin(), s.toward.cos());
        let size = s.cells.map(|n| n as f32 * s.cell);
        let numbers = Numbers {
            size: [size[0], size[1], size[2], s.cell],
            step: [dt, self.clock, s.wind, 1.15],
            front: [s.tall, 0.085, 0.4, 0.55],
            land: [s.begins, s.floor, s.aside - 0.5 * size[2], period],
            toward: [cs, sn, 1.0, 0.0],
            sun: [sun[0] * cs + sun[2] * sn, sun[1], sun[2] * cs - sun[0] * sn, s.thick],
            corner: [corner[0], corner[1], 0.0, 0.0],
        };
        queue.write_buffer(&self.numbers, 0, bytemuck::bytes_of(&numbers));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("storm") });
        let groups = s.cells.map(|n| n.div_ceil(4));
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("storm"), timestamp_writes: None });
            let mut run = |pipe: usize, bind: &wgpu::BindGroup| {
                p.set_pipeline(&self.pipes[pipe]);
                p.set_bind_group(0, bind, &[]);
                p.dispatch_workgroups(groups[0], groups[1], groups[2]);
            };
            if std::mem::take(&mut self.fresh) {
                run(0, &self.begin[0]);
                run(0, &self.begin[1]);
            }
            run(1, &self.binds[0]); // air 0 -> 1
            for k in 0..ROUNDS {
                run(2, &self.binds[1 + k % 2]); // pressure 0 -> 1 -> 0
            }
            run(3, &self.binds[1]); // air 1 -> 0
            run(4, &self.binds[0]);
        }
        queue.submit([enc.finish()]);
    }

    /// For the drawing: corner and flag, size and thickness, wind and clock.
    pub(super) fn place(&self) -> [[f32; 4]; 3] {
        let s = &self.spec;
        let size = s.cells.map(|n| n as f32 * s.cell);
        [[s.begins, s.floor, s.aside - 0.5 * size[2], 1.0], [size[0], size[1], size[2], s.thick], [s.toward.cos(), s.toward.sin(), self.clock, s.cell]]
    }
}
