// SPDX-License-Identifier: MPL-2.0
//! Flames and smoke as moving gas. Burning parts of a [`Fire`] give off fuel; a flow of air on the
//! graphics card, stopped by the walls that still stand, burns it, lifts it and carries it out of
//! windows, along ceilings and round the eaves. The same gas lights the smoke, walls and lawn.

use super::{HDR, Lit, up};
use crate::fire::{Fire, is_sheet};
use crate::wreck::Wreck;
use bevy_math::{Quat, UVec3, Vec3};

/// Rounds of pressure in one step, red and black cells each.
const ROUNDS: u32 = 14;
const BLOCK: u32 = 8;
/// Bytes between two sets of numbers for the relaxation.
const STRIDE: u64 = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Grid {
    lo: [f32; 4],
    n: [u32; 4],
    wind: [f32; 4],
    sun: [f32; 4],
    coarse: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Shot {
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    lo: [f32; 4],
    size: [f32; 4],
    sun: [f32; 4],
    sun_colour: [f32; 4],
    sky: [f32; 4],
}

/// The air in and around one building.
#[derive(Debug)]
pub struct Gas {
    lo: Vec3,
    n: UVec3,
    cell: f32,
    /// Mean wind, m/s.
    pub wind: Vec3,
    /// How much more gas there is than the wood would give in real time. A fire that is played
    /// fast has to look as big as it burns.
    pub vigour: f32,
    /// Towards the sun, Z up.
    pub sun: Vec3,
    solid: Vec<u32>,
    held: Vec<Vec<u32>>,
    stale: bool,
    fuel: Vec<f32>,
    fed: Vec<u32>,
    steps: u32,
    time: f32,
    grid_buf: wgpu::Buffer,
    solid_buf: wgpu::Buffer,
    fuel_buf: wgpu::Buffer,
    shot_buf: wgpu::Buffer,
    common: wgpu::BindGroup,
    vel: [wgpu::BindGroup; 2],
    gas: [wgpu::BindGroup; 2],
    views: Views,
    lines: Lines,
    draw: wgpu::RenderPipeline,
    draw_layout: wgpu::BindGroupLayout,
    lin: wgpu::Sampler,
}

#[derive(Debug)]
struct Views {
    vel: wgpu::TextureView,
    gas: [wgpu::TextureView; 2],
    glow: wgpu::TextureView,
    sunny: wgpu::TextureView,
}

#[derive(Debug)]
struct Lines {
    curls: wgpu::ComputePipeline,
    advect: wgpu::ComputePipeline,
    diverge: wgpu::ComputePipeline,
    relax: wgpu::ComputePipeline,
    project: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    lights: wgpu::ComputePipeline,
}

impl Gas {
    /// Air around a building, in cells of `cell` metres (0.2 to 0.25 suits a house).
    #[must_use]
    pub fn new(dev: &wgpu::Device, w: &Wreck, cell: f32) -> Self {
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for p in w.parts.iter().filter(|p| is_sheet(p.kind)) {
            lo = lo.min(p.center - p.reach());
            hi = hi.max(p.center + p.reach());
        }
        lo -= Vec3::new(3.0, 4.4, 0.0);
        hi += Vec3::new(5.0, 4.4, 11.0);
        lo.z = -0.1;
        let n = ((hi - lo) / cell).ceil().as_uvec3();
        let size = (n.x * n.y * n.z) as usize;
        let coarse = UVec3::new(n.x.div_ceil(BLOCK), n.y.div_ceil(BLOCK), n.z.div_ceil(BLOCK));

        let store = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let buffer = |label, bytes: u64, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: bytes, usage, mapped_at_creation: false });
        let cells = size as u64 * 4;
        let grid_buf = buffer("gas grid", STRIDE * 2, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let shot_buf = buffer("gas shot", size_of::<Shot>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let solid_buf = buffer("gas walls", cells, store);
        let fuel_buf = buffer("gas fuel", cells, store);
        let p = buffer("gas pressure", cells, store);
        let div = buffer("gas divergence", cells, store);
        let curl = buffer("gas curl", cells * 4, store);
        let blocks = buffer("gas light blocks", u64::from(coarse.x * coarse.y * coarse.z) * 16, store);
        let texture = |label, s: UVec3| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: s.x, height: s.y, depth_or_array_layers: s.z },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: HDR,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let vel = [texture("gas velocity", n), texture("gas velocity 2", n)];
        let gas = [texture("gas", n), texture("gas 2", n)];
        let fourth = UVec3::new(n.x.div_ceil(4), n.y.div_ceil(4), n.z.div_ceil(4));
        let (glow, sunny) = (texture("gas glow", fourth), texture("gas sun", fourth));
        let lin = dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });

        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let c = wgpu::ShaderStages::COMPUTE;
        let buf = |ty, moving| wgpu::BindingType::Buffer { ty, has_dynamic_offset: moving, min_binding_size: None };
        let read = buf(wgpu::BufferBindingType::Storage { read_only: true }, false);
        let write = buf(wgpu::BufferBindingType::Storage { read_only: false }, false);
        let seen = |d, ty| wgpu::BindingType::Texture { sample_type: ty, view_dimension: d, multisampled: false };
        let soft = wgpu::TextureSampleType::Float { filterable: true };
        let d3 = wgpu::TextureViewDimension::D3;
        let made = wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: HDR, view_dimension: d3 };
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
        let common_layout = layout(
            "gas common",
            &[
                entry(0, c, buf(wgpu::BufferBindingType::Uniform, true)),
                entry(1, c, read),
                entry(2, c, read),
                entry(3, c, write),
                entry(4, c, write),
                entry(5, c, write),
                entry(6, c, write),
                entry(7, c, sampler),
                entry(8, c, made),
                entry(9, c, made),
            ],
        );
        let pair_layout = layout("gas pair", &[entry(0, c, seen(d3, soft)), entry(1, c, made)]);
        let tex = wgpu::BindingResource::TextureView;
        let bind = |layout: &wgpu::BindGroupLayout, all: &[wgpu::BindingResource<'_>]| super::bind(dev, layout, all);
        let common = bind(
            &common_layout,
            &[
                wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &grid_buf, offset: 0, size: std::num::NonZeroU64::new(size_of::<Grid>() as u64) }),
                solid_buf.as_entire_binding(),
                fuel_buf.as_entire_binding(),
                p.as_entire_binding(),
                div.as_entire_binding(),
                curl.as_entire_binding(),
                blocks.as_entire_binding(),
                wgpu::BindingResource::Sampler(&lin),
                tex(&glow),
                tex(&sunny),
            ],
        );
        fn view(t: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
            wgpu::BindingResource::TextureView(t)
        }
        let pair = |t: &[wgpu::TextureView; 2]| [bind(&pair_layout, &[view(&t[0]), view(&t[1])]), bind(&pair_layout, &[view(&t[1]), view(&t[0])])];
        let (vel_groups, gas_groups) = (pair(&vel), pair(&gas));

        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gas"), source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/gas.wgsl").into()) });
        let lay = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gas"),
            bind_group_layouts: &[Some(&common_layout), Some(&pair_layout), Some(&pair_layout)],
            immediate_size: 0,
        });
        let line = |entry| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&lay),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let lines = Lines {
            curls: line("curls"),
            advect: line("advect"),
            diverge: line("diverge"),
            relax: line("relax"),
            project: line("project"),
            gather: line("gather"),
            lights: line("lights"),
        };

        let f = wgpu::ShaderStages::FRAGMENT;
        let d2 = wgpu::TextureViewDimension::D2;
        let hard = wgpu::TextureSampleType::Float { filterable: false };
        let draw_layout = layout(
            "gas draw",
            &[
                entry(0, f, buf(wgpu::BufferBindingType::Uniform, false)),
                entry(1, f, seen(d2, wgpu::TextureSampleType::Depth)),
                entry(2, f, seen(d2, hard)),
                entry(3, f, seen(d2, hard)),
                entry(4, f, sampler),
                entry(5, f, seen(d3, soft)),
                entry(6, f, seen(d3, soft)),
                entry(7, f, seen(d3, soft)),
                entry(8, f, seen(d3, soft)),
            ],
        );
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gas draw"), source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/gas_draw.wgsl").into()) });
        let lay = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("gas draw"), bind_group_layouts: &[Some(&draw_layout)], immediate_size: 0 });
        let draw = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gas draw"),
            layout: Some(&lay),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: HDR, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::COLOR })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let [vel0, _] = vel;
        let mut me = Self {
            lo,
            n,
            cell,
            wind: Vec3::new(0.9, 0.25, 0.0),
            vigour: 1.8,
            sun: Vec3::Z,
            solid: vec![0; size],
            held: vec![Vec::new(); w.parts.len()],
            stale: true,
            fuel: vec![0.0; size],
            fed: Vec::new(),
            steps: 0,
            time: 0.0,
            grid_buf,
            solid_buf,
            fuel_buf,
            shot_buf,
            common,
            vel: vel_groups,
            gas: gas_groups,
            views: Views { vel: vel0, gas, glow, sunny },
            lines,
            draw,
            draw_layout,
            lin,
        };
        for i in 0..w.parts.len() {
            me.raise(w, i);
        }
        me
    }

    /// Fills the cells that a sheet passes through, one cell thick at least, so walls are tight.
    fn raise(&mut self, w: &Wreck, i: usize) {
        let p = &w.parts[i];
        if !is_sheet(p.kind) || w.gone[i] || !w.stands(i as u32) {
            return;
        }
        let h = p.half;
        let thin = (0..3).fold(0, |a, k| if h[k] < h[a] { k } else { a });
        let mut across = Vec3::ZERO;
        across[thin] = 1.0;
        let across = (p.rotation * across).abs();
        let mut half = h + Vec3::splat(0.02);
        half[thin] = h[thin].max(self.cell * 0.5 * across.element_sum() + 1.0e-3);
        let r = p.reach() + Vec3::splat(self.cell);
        let a = ((p.center - r - self.lo) / self.cell).floor().max(Vec3::ZERO).as_uvec3();
        let b = ((p.center + r - self.lo) / self.cell).ceil().max(Vec3::ZERO).as_uvec3().min(self.n);
        let inv: Quat = p.rotation.inverse();
        for z in a.z..b.z {
            for y in a.y..b.y {
                for x in a.x..b.x {
                    let mid = self.lo + (UVec3::new(x, y, z).as_vec3() + Vec3::splat(0.5)) * self.cell;
                    if (inv * (mid - p.center)).abs().cmple(half).all() {
                        let k = x + self.n.x * (y + self.n.y * z);
                        self.solid[k as usize] += 1;
                        self.held[i].push(k);
                    }
                }
            }
        }
    }

    fn open_cell(&self, at: Vec3) -> Option<usize> {
        let c = ((at - self.lo) / self.cell).floor();
        // nothing burns under the lowest floor
        if c.cmplt(Vec3::ZERO).any() || at.z < 0.0 {
            return None;
        }
        let c = c.as_uvec3();
        if c.cmpge(self.n).any() {
            return None;
        }
        let k = (c.x + self.n.x * (c.y + self.n.y * c.z)) as usize;
        (self.solid[k] == 0).then_some(k)
    }

    /// Takes in what burns now, and lets air through walls that have moved or gone.
    pub fn feed(&mut self, fire: &Fire, w: &Wreck, changed: &[u32]) {
        for &i in changed {
            let i = i as usize;
            if !self.held[i].is_empty() && (w.gone[i] || !w.stands(i as u32)) {
                for k in std::mem::take(&mut self.held[i]) {
                    self.solid[k as usize] -= 1;
                }
                self.stale = true;
            }
        }
        for k in self.fed.drain(..) {
            self.fuel[k as usize] = 0.0;
        }
        let volume = self.cell.powi(3) * 1000.0;
        for f in &fire.flames {
            let p = &w.parts[f.part as usize];
            let h = p.half;
            let thin = (0..3).fold(0, |a, k| if h[k] < h[a] { k } else { a });
            let mut off = Vec3::ZERO;
            off[thin] = h[thin] + self.cell * 0.75;
            let off = p.rotation * off;
            let mut spots = [f.at + off, f.at - off].map(|q| self.open_cell(q));
            // floors and table tops burn upwards
            if off.z.abs() > 0.7 * off.length() && spots[0].is_some() && spots[1].is_some() {
                spots[usize::from(off.z > 0.0)] = None;
            }
            let n = spots.iter().flatten().count() as f32;
            for k in spots.into_iter().flatten() {
                if self.fuel[k] == 0.0 {
                    self.fed.push(k as u32);
                }
                self.fuel[k] = (self.fuel[k] + f.power * self.vigour / n / volume).min(6.0);
            }
        }
    }

    /// Lets the gas flow for `dt` seconds.
    pub fn step(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        self.steps += 1;
        self.time += dt;
        if std::mem::take(&mut self.stale) {
            queue.write_buffer(&self.solid_buf, 0, bytemuck::cast_slice(&self.solid));
        }
        queue.write_buffer(&self.fuel_buf, 0, bytemuck::cast_slice(&self.fuel));
        // gusts
        let t = self.time;
        let gust = 1.0 + 0.35 * (t * 0.9).sin() + 0.2 * (t * 2.3 + 1.0).sin();
        let coarse = [self.n.x.div_ceil(BLOCK), self.n.y.div_ceil(BLOCK), self.n.z.div_ceil(BLOCK)];
        for colour in 0..2u32 {
            let g = Grid {
                lo: self.lo.extend(self.cell).into(),
                n: [self.n.x, self.n.y, self.n.z, self.steps],
                wind: (self.wind * gust).extend(dt).into(),
                sun: self.sun.normalize().extend(1.75).into(),
                coarse: [coarse[0], coarse[1], coarse[2], colour],
            };
            queue.write_buffer(&self.grid_buf, STRIDE * u64::from(colour), bytemuck::bytes_of(&g));
        }
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gas") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gas"), timestamp_writes: None });
            let old = (self.steps as usize + 1) % 2;
            let n = self.n;
            let cells = |x: u32| [x.div_ceil(8), n.y.div_ceil(8), n.z.div_ceil(4)];
            let mut go = |line: &wgpu::ComputePipeline, vel: usize, gas: usize, colour: u32, s: [u32; 3]| {
                pass.set_pipeline(line);
                pass.set_bind_group(0, &self.common, &[colour * STRIDE as u32]);
                pass.set_bind_group(1, &self.vel[vel], &[]);
                pass.set_bind_group(2, &self.gas[gas], &[]);
                pass.dispatch_workgroups(s[0], s[1], s[2]);
            };
            // the velocity goes out and comes back in every step, the gas takes turns
            go(&self.lines.curls, 0, old, 0, cells(n.x));
            go(&self.lines.advect, 0, old, 0, cells(n.x));
            go(&self.lines.diverge, 1, 1 - old, 0, cells(n.x));
            for _ in 0..ROUNDS {
                go(&self.lines.relax, 1, old, 0, cells(n.x.div_ceil(2)));
                go(&self.lines.relax, 1, old, 1, cells(n.x.div_ceil(2)));
            }
            go(&self.lines.project, 1, old, 0, cells(n.x));
            go(&self.lines.gather, 0, 1 - old, 0, coarse.map(|c| c.div_ceil(4)));
            go(&self.lines.lights, 0, 1 - old, 0, [n.x.div_ceil(16), n.y.div_ceil(16), n.z.div_ceil(16)]);
        }
        queue.submit([enc.finish()]);
    }

    /// Middle of a cell of [`Self::read`].
    #[must_use]
    pub fn place(&self, k: usize) -> Vec3 {
        let k = k as u32;
        let c = UVec3::new(k % self.n.x, k / self.n.x % self.n.y, k / (self.n.x * self.n.y));
        self.lo + (c.as_vec3() + Vec3::splat(0.5)) * self.cell
    }

    /// Reads the gas back, cell by cell along x, then y, then z: heat in 1000 K above the air,
    /// soot, unburnt fuel, used-up oxygen. Slow; for tests and measuring.
    ///
    /// # Panics
    /// When the graphics card is lost.
    #[must_use]
    pub fn read(&self, dev: &wgpu::Device, queue: &wgpu::Queue) -> Vec<[f32; 4]> {
        let row = (self.n.x * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(row * self.n.y * self.n.z);
        let buf = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("gas out"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = dev.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self.views.gas[self.steps as usize % 2].texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(self.n.y) } },
            wgpu::Extent3d { width: self.n.x, height: self.n.y, depth_or_array_layers: self.n.z },
        );
        queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("gas can be read"));
        dev.poll(wgpu::PollType::wait_indefinitely()).expect("graphics card");
        let data = buf.slice(..).get_mapped_range().expect("gas is mapped");
        let half = |b: &[u8]| {
            let h = u16::from_le_bytes([b[0], b[1]]);
            let (e, m) = (i32::from(h >> 10 & 31), f32::from(h & 1023) / 1024.0);
            let v = if e == 0 { m * 2f32.powi(-14) } else { (1.0 + m) * 2f32.powi(e - 15) };
            if h >> 15 == 1 { -v } else { v }
        };
        data.chunks(row as usize).flat_map(|r| r[..self.n.x as usize * 8].chunks(8)).map(|c| [half(c), half(&c[2..]), half(&c[4..]), half(&c[6..])]).collect()
    }

    /// Draws over the lit picture; made for the last argument of [`Painter::draw`](super::Painter::draw).
    pub fn draw(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, lit: &Lit) {
        let day = lit.day;
        let s = Shot {
            inv_view_proj: bevy_math::Mat4::from_cols_array_2d(&lit.camera.view_proj).inverse().to_cols_array_2d(),
            eye: Vec3::from(lit.camera.position).extend(self.time).into(),
            lo: self.lo.extend(self.cell).into(),
            size: (self.n.as_vec3() * self.cell).extend(0.0).into(),
            sun: up(day.sun).normalize().extend(0.0).into(),
            sun_colour: day.sun_colour.extend(0.0).into(),
            sky: (day.sky * 0.6 + day.horizon * 0.4).extend(0.0).into(),
        };
        queue.write_buffer(&self.shot_buf, 0, bytemuck::bytes_of(&s));
        let new = (self.steps as usize) % 2;
        let tex = wgpu::BindingResource::TextureView;
        let group = super::bind(
            dev,
            &self.draw_layout,
            &[
                self.shot_buf.as_entire_binding(),
                tex(lit.depth),
                tex(lit.albedo),
                tex(lit.normal),
                wgpu::BindingResource::Sampler(&self.lin),
                tex(&self.views.gas[new]),
                tex(&self.views.vel),
                tex(&self.views.glow),
                tex(&self.views.sunny),
            ],
        );
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gas draw"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: lit.colour,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.draw);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}
