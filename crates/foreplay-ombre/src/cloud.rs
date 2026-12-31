// SPDX-License-Identifier: MPL-2.0
//! A stretch of moving water and what is mixed into it.
//!
//! The water is worked out on a grid. What is mixed in is not: it is hundreds of thousands of
//! parcels, each a small cloud of Gauss's shape that the flow stretches, turns and thins and that
//! diffusion widens. Blood and paint spread by themselves ten thousand times slower than water loses
//! its speed, so their skins are far thinner than anything a grid that knows the flow could hold.
//! (The idea of parcels that carry their own stretching is Meunier and Villermaux's "diffuselets",
//! J. Fluid Mech. 2022.)

use crate::stuff::{Stuff, Water};
use bevy_math::{Mat3, UVec3, Vec3};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Different stuffs in one cloud.
pub const STUFFS: usize = 4;
/// Movers and jets one step can feel.
pub const MOST_MOVERS: usize = 32;
/// Parcels one step can take in.
pub const MOST_BIRTHS: usize = 65_536;
const STRIDE: u64 = 256;
/// A tally with nothing in it yet: the lowest corner starts high.
const EMPTY: [u32; 24] = {
    let mut t = [0; 24];
    t[8] = u32::MAX;
    t[9] = u32::MAX;
    t[10] = u32::MAX;
    t
};

/// Where the water is and how finely it is worked out. Y up, metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tank {
    /// Lowest corner.
    pub origin: Vec3,
    /// Edge of a cell.
    pub cell: f32,
    /// Cells each way, rounded up to 16.
    pub cells: UVec3,
    /// Glass walls; otherwise the sea goes on outside and the water comes to rest towards the rim.
    pub walls: bool,
}

impl Tank {
    #[must_use]
    pub fn around(centre: Vec3, size: Vec3, cells: u32, walls: bool) -> Self {
        let centre = if centre.is_finite() { centre } else { Vec3::ZERO };
        let size = if size.is_finite() { size.max(Vec3::splat(1e-4)) } else { Vec3::ONE };
        let cells = cells.max(1);
        let cell = (size.max_element() / cells as f32).max(1e-6);
        let n = (size / cell).round().as_uvec3();
        let n = UVec3::new(up(n.x), up(n.y), up(n.z));
        Self { origin: centre - n.as_vec3() * cell * 0.5, cell, cells: n, walls }
    }
    #[must_use]
    pub fn size(&self) -> Vec3 {
        self.cells.as_vec3() * self.cell
    }
    #[must_use]
    pub fn centre(&self) -> Vec3 {
        self.origin + self.size() * 0.5
    }
}

fn up(n: u32) -> u32 {
    n.max(16).div_ceil(16) * 16
}

/// Something that lets stuff into the water for as long as it is handed to [`Cloud::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spring {
    pub at: Vec3,
    /// Where it squirts and how fast, m/s.
    pub velocity: Vec3,
    /// Radius of the hole, m.
    pub radius: f32,
    /// m³/s. A litre a minute is 1.7e-5.
    pub flow: f32,
    /// Which of the cloud's stuffs.
    pub stuff: usize,
    /// How fast the hole itself goes through the water, m/s: the speed of the animal.
    pub going: Vec3,
}

/// A drop that is there all at once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drop {
    pub at: Vec3,
    pub radius: f32,
    /// What it still has of its fall, m/s.
    pub velocity: Vec3,
    pub stuff: usize,
    /// How far from round it is, as a share of its radius. No real drop is round, and where a ring
    /// of dye breaks is decided by this alone: 0.03 is a careful hand.
    pub ragged: f32,
}

/// A body that moves through the water, a rounded cone between two points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mover {
    pub from: Vec3,
    pub to: Vec3,
    pub radius: [f32; 2],
    pub velocity: Vec3,
    /// How firmly the water inside goes with it, 1/s: 60 for a body, 5 for a waving hand.
    pub grip: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Grid {
    n: [u32; 4],
    level: [u32; 4],
    more: [u32; 4],
    cell: [f32; 4],
    nature: [f32; 4],
    origin: [f32; 4],
    shift: [i32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Raw {
    a: [f32; 4],
    b: [f32; 4],
    vel: [f32; 4],
    more: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Dye {
    n: [u32; 4],
    origin: [f32; 4],
    step: [f32; 4],
    births: [u32; 4],
    drift: [f32; 4],
    nature: [f32; 4],
    stuff: [[f32; 4]; STUFFS],
    show: [f32; 4],
    turn: [[f32; 4]; 3],
    waves: [[f32; 4]; 36],
    more: [u32; 4],
    jets: [[f32; 4]; 16],
}

/// One small cloud of Gauss's shape.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Parcel {
    pub at: [f32; 3],
    /// m³ of the undiluted stuff.
    pub amount: f32,
    /// Spread squared along x, y, z, and xy, xz, yz, m².
    pub wide: [f32; 3],
    /// Which stuff, and above the lowest two bits some luck.
    pub kind: u32,
    pub lean: [f32; 3],
    pub stir: f32,
}

/// What the card said about the cloud a picture or two ago.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Seen {
    pub parcels: u32,
    /// Fastest water in the box, m/s.
    pub fastest: f32,
    /// Lowest and highest corner of all of it.
    pub low: Vec3,
    pub high: Vec3,
}

#[derive(Debug)]
struct Lines {
    wipe: wgpu::ComputePipeline,
    weigh: wgpu::ComputePipeline,
    advance: wgpu::ComputePipeline,
    diverge: wgpu::ComputePipeline,
    relax: wgpu::ComputePipeline,
    hand_down: wgpu::ComputePipeline,
    refine: wgpu::ComputePipeline,
    project: wgpu::ComputePipeline,
    slide: wgpu::ComputePipeline,
    settle: wgpu::ComputePipeline,
    lay: wgpu::ComputePipeline,
    carry: wgpu::ComputePipeline,
    tidy: wgpu::ComputePipeline,
    bear: wgpu::ComputePipeline,
    tell: wgpu::ComputePipeline,
}

/// Moving water with up to four stuffs mixed into it.
#[derive(Debug)]
pub struct Cloud {
    tank: Tank,
    water: Water,
    stuffs: [Option<Stuff>; STUFFS],
    room: u32,
    /// The whole water's own speed (current, swell) at the middle of the box; the box goes with it.
    pub drift: Vec3,
    /// How that speed changes from place to place, 1/s: column j is the change along axis j.
    pub turn: Mat3,
    /// Small eddies that the sea always has, m/s.
    pub restless: f32,
    /// Eddies too small for the grid, 0 or 1.
    pub small_eddies: f32,
    /// Longest a parcel may get, in cells.
    pub longest: f32,
    /// Parcels that darken the water by less than this are thinned out.
    pub faintest: f32,
    /// Parcels that are enough for one cell: 40 for play, 200 for films.
    pub crowd: u32,
    /// Rounds of the pressure solver.
    pub cycles: u32,
    /// Parcels across a drop.
    pub fineness: f32,
    pub gravity: f32,
    /// The bottom, below which nothing sinks.
    pub floor: f32,
    levels: Vec<(UVec3, u32)>,
    time: f32,
    last: f32,
    steps: u32,
    births: Vec<Parcel>,
    drops: Vec<Mover>,
    leaks: [f32; STUFFS],
    waves: [[f32; 4]; 36],
    jets: [[f32; 4]; 16],
    jets_on: u32,
    dice: u32,
    seen: Seen,
    grid_b: wgpu::Buffer,
    grid_scratch: Vec<u8>,
    movers_b: wgpu::Buffer,
    dye_b: wgpu::Buffer,
    vel: wgpu::Buffer,
    given: wgpu::Buffer,
    births_b: wgpu::Buffer,
    pub(crate) parcels: [wgpu::Buffer; 2],
    pub(crate) turnabout: usize,
    pub(crate) tally: wgpu::Buffer,
    calls: wgpu::Buffer,
    back: wgpu::Buffer,
    waiting: Arc<AtomicU8>,
    grid: wgpu::BindGroup,
    dye: [wgpu::BindGroup; 2],
    /// The water alone, for what else swims in it.
    flow_layout: wgpu::BindGroupLayout,
    flow: wgpu::BindGroup,
    lines: Lines,
}

impl Cloud {
    /// Still, clear water. `room` is the most parcels it can hold, 48 bytes each and twice over.
    #[must_use]
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue, tank: Tank, water: Water, stuffs: &[Stuff], room: u32) -> Self {
        assert!(!stuffs.is_empty() && stuffs.len() <= STUFFS, "one to four stuffs");
        let n = tank.cells;
        let n = UVec3::new(up(n.x), up(n.y), up(n.z));
        let tank = Tank { cells: n, ..tank };
        let count = n.x * n.y * n.z;
        let mut levels = vec![(n, 0)];
        let mut cells = count;
        while let (m, _) = levels[levels.len() - 1]
            && m.min_element() >= 4
            && (m % 2) == UVec3::ZERO
        {
            levels.push((m / 2, cells));
            cells += (m / 2).element_product();
        }
        let store = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let buffer = |label, size: u64, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let each = u64::from(count);
        // the passes of a step differ only in level and colour
        let grid_b = buffer("ombre numbers", STRIDE * 2 * levels.len() as u64, uniform);
        let movers_b = buffer("ombre movers", (MOST_MOVERS * size_of::<Raw>()) as u64, uniform);
        let dye_b = buffer("ombre dye numbers", size_of::<Dye>() as u64, uniform);
        let vel = buffer("ombre water", each * 16, store);
        let next = buffer("ombre water 2", each * 16, store);
        let old = buffer("ombre push", each * 16, store);
        let load = buffer("ombre load", each * 8, store);
        let p = buffer("ombre pressure", u64::from(cells) * 4, store);
        let rhs = buffer("ombre divergence", u64::from(cells) * 4, store);
        let given = buffer("ombre given", each * 8 + 16, store);
        let births_b = buffer("ombre births", (MOST_BIRTHS * size_of::<Parcel>()) as u64, store);
        let parcels = [0, 1].map(|_| buffer("ombre parcels", u64::from(room) * size_of::<Parcel>() as u64, store));
        let tally = buffer("ombre tally", 96, store);
        queue.write_buffer(&tally, 0, bytemuck::cast_slice(&EMPTY));
        let calls = buffer("ombre calls", 16, wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST);
        let back = buffer("ombre seen", 128, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);

        let c = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty, moving, size| wgpu::BindGroupLayoutEntry { binding, visibility: c, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: moving, min_binding_size: size }, count: None };
        let u = wgpu::BufferBindingType::Uniform;
        let r = wgpu::BufferBindingType::Storage { read_only: true };
        let w = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = |kinds: &[wgpu::BufferBindingType], moving: bool| {
            let entries: Vec<_> = kinds.iter().enumerate().map(|(i, &k)| entry(i as u32, k, moving && i == 0, None)).collect();
            dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ombre"), entries: &entries })
        };
        let bind = |layout: &wgpu::BindGroupLayout, all: &[&wgpu::Buffer], first: u64| {
            let entries: Vec<_> = all
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset: 0, size: if i == 0 { std::num::NonZeroU64::new(first) } else { None } }),
                })
                .collect();
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("ombre"), layout, entries: &entries })
        };
        let grid_layout = layout(&[u, w, w, w, w, w, w, w, u], true);
        let grid = bind(&grid_layout, &[&grid_b, &vel, &next, &old, &load, &p, &rhs, &given, &movers_b], size_of::<Grid>() as u64);
        let dye_layout = layout(&[u, r, r, w, w, w, w, r, u], false);
        let dye = [0, 1].map(|i| bind(&dye_layout, &[&dye_b, &vel, &load, &parcels[i], &parcels[1 - i], &given, &tally, &births_b, &movers_b], size_of::<Dye>() as u64));
        let flow_layout = layout(&[u, r, r], false);
        let flow = bind(&flow_layout, &[&dye_b, &vel, &load], size_of::<Dye>() as u64);
        let module = |label, code: &str| dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(code.into()) });
        let (water_m, dye_m) = (module("ombre water", include_str!("../shaders/water.wgsl")), module("ombre dye", concat!(include_str!("../shaders/flow.wgsl"), include_str!("../shaders/dye.wgsl"))));
        let made = |entry: &str| {
            let of_water = !["lay", "carry", "tidy", "bear", "tell"].contains(&entry);
            let lay = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ombre"), bind_group_layouts: &[Some(if of_water { &grid_layout } else { &dye_layout })], immediate_size: 0 });
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(&lay), module: if of_water { &water_m } else { &dye_m }, entry_point: Some(entry), compilation_options: Default::default(), cache: None })
        };
        let lines = Lines {
            wipe: made("wipe"),
            weigh: made("weigh"),
            advance: made("advance"),
            diverge: made("diverge"),
            relax: made("relax"),
            hand_down: made("hand_down"),
            refine: made("refine"),
            project: made("project"),
            slide: made("slide"),
            settle: made("settle"),
            lay: made("lay"),
            carry: made("carry"),
            tidy: made("tidy"),
            bear: made("bear"),
            tell: made("tell"),
        };
        let mut all = [None; STUFFS];
        for (to, s) in all.iter_mut().zip(stuffs) {
            *to = Some(*s);
        }
        let mut dice = 0x9E37_79B9;
        let waves = waves(tank.cell, &mut dice);
        let grid_scratch = vec![0u8; STRIDE as usize * 2 * levels.len()];
        Self {
            tank,
            water,
            stuffs: all,
            room,
            drift: Vec3::ZERO,
            turn: Mat3::ZERO,
            restless: 0.0,
            small_eddies: if tank.walls { 0.0 } else { 1.0 },
            longest: 0.6,
            faintest: 2e-4,
            crowd: 100,
            cycles: 2,
            fineness: 24.0,
            gravity: 9.81,
            floor: tank.origin.y,
            levels,
            time: 0.0,
            last: 0.0,
            steps: 0,
            births: Vec::new(),
            drops: Vec::new(),
            leaks: [0.0; STUFFS],
            waves,
            jets: [[0.0; 4]; 16],
            jets_on: 0,
            dice,
            seen: Seen::default(),
            grid_b,
            grid_scratch,
            movers_b,
            dye_b,
            vel,
            given,
            births_b,
            parcels,
            turnabout: 0,
            tally,
            calls,
            back,
            waiting: Arc::new(AtomicU8::new(0)),
            grid,
            dye,
            flow_layout,
            flow,
            lines,
        }
    }

    #[must_use]
    pub fn tank(&self) -> Tank {
        self.tank
    }
    #[must_use]
    pub fn stuffs(&self) -> &[Option<Stuff>; STUFFS] {
        &self.stuffs
    }
    #[must_use]
    pub fn time(&self) -> f32 {
        self.time
    }
    #[must_use]
    pub fn room(&self) -> u32 {
        self.room
    }
    /// Newest news from the card.
    #[must_use]
    pub fn seen(&self) -> Seen {
        self.seen
    }

    #[must_use]
    pub fn water(&self) -> Water {
        self.water
    }
    pub(crate) fn flow_layout(&self) -> &wgpu::BindGroupLayout {
        &self.flow_layout
    }
    pub(crate) fn flow_group(&self) -> &wgpu::BindGroup {
        &self.flow
    }
    pub(crate) fn calls(&self) -> &wgpu::Buffer {
        &self.calls
    }

    fn luck(&mut self) -> f32 {
        roll(&mut self.dice)
    }

    /// Lets a whole drop into the water at the next step.
    pub fn drop(&mut self, d: &Drop) {
        if !d.radius.is_finite()
            || d.radius <= 0.0
            || !d.at.is_finite()
            || !d.velocity.is_finite()
            || !d.ragged.is_finite()
            || !self.fineness.is_finite()
            || self.fineness <= 0.0
        {
            return;
        }
        let gap = 2.0 * d.radius / self.fineness;
        if !gap.is_finite() || gap <= 0.0 {
            return;
        }
        let s = d.radius / gap;
        let ragged = d.ragged.clamp(0.0, 2.0);
        let r = (s * (1.0 + 2.0 * ragged)).ceil() as i32 + 1;
        // a grid that is turned some odd way, and shaken, so that it has no say in where the drop breaks
        let turn = Mat3::from_axis_angle(Vec3::new(self.luck() - 0.5, self.luck() - 0.5, self.luck() + 0.1).normalize_or(Vec3::Z), self.luck() * 6.0);
        let from = self.births.len();
        let stuff_idx = d.stuff.min(STUFFS - 1) as u32;
        let lumps: [(Vec3, f32, f32); 9] = std::array::from_fn(|i| {
            let way = Vec3::new(self.luck() - 0.5, self.luck() - 0.5, self.luck() - 0.5).normalize_or(Vec3::X);
            (way * (2.0 + i as f32 * 0.7), self.luck() * 6.3, ragged * 0.6)
        });
        for z in -r..=r {
            for y in -r..=r {
                for x in -r..=r {
                    let shake = Vec3::new(self.luck(), self.luck(), self.luck()) - 0.5;
                    let q = Vec3::new(x as f32, y as f32, z as f32) + shake * 0.3;
                    let n = q.normalize_or(Vec3::X);
                    let bump: f32 = lumps.iter().map(|(k, f, a)| (k.dot(n) + f).sin() * a).sum();
                    if q.length() > s * (1.0 + bump) - 0.3 {
                        continue;
                    }
                    self.births.push(Parcel { at: (d.at + turn * q * gap).to_array(), amount: 1.0, wide: [(0.55 * gap).powi(2); 3], kind: stuff_idx, lean: [0.0; 3], stir: 0.0 });
                }
            }
        }
        let added = self.births.len() - from;
        if added == 0 {
            return;
        }
        let one = 4.0 / 3.0 * std::f32::consts::PI * d.radius.powi(3) / added as f32;
        for i in from..self.births.len() {
            let luck = (self.luck() * 1e6) as u32;
            self.births[i].amount = one;
            self.births[i].kind |= luck << 2;
        }
        if d.velocity != Vec3::ZERO {
            self.drops.push(Mover { from: d.at, to: d.at, radius: [d.radius; 2], velocity: d.velocity, grip: 1e5 });
        }
    }

    /// Puts parcels of your own into the water at the next step.
    pub fn put(&mut self, parcels: &[Parcel]) {
        self.births.extend(parcels.iter().copied().filter(|p| {
            p.at.iter().all(|v| v.is_finite())
                && p.amount.is_finite()
                && p.amount > 0.0
                && p.wide.iter().all(|v| v.is_finite() && *v >= 0.0)
                && p.lean.iter().all(|v| v.is_finite())
                && p.stir.is_finite()
        }));
    }

    fn squirt(&mut self, s: &Spring, dt: f32) {
        if !dt.is_finite()
            || dt <= 0.0
            || !s.at.is_finite()
            || !s.velocity.is_finite()
            || !s.going.is_finite()
            || !s.radius.is_finite()
            || s.radius < 0.0
            || !s.flow.is_finite()
            || s.flow < 0.0
        {
            return;
        }
        let k = s.stuff.min(STUFFS - 1);
        let much = s.flow * dt + self.leaks[k];
        // about six across the hole, fewer when the grid is too coarse to tell
        let size = (s.radius * 0.35).max(self.tank.cell * 0.04);
        let wanted = (much / (size * size * size * 4.0)).clamp(0.0, 4096.0);
        let n = wanted as u32;
        if n == 0 {
            self.leaks[k] = much;
            return;
        }
        self.leaks[k] = 0.0;
        let way = s.velocity.normalize_or(Vec3::Y);
        let (a, b) = way.any_orthonormal_pair();
        // a fast hole lays them far apart: each is drawn out until it meets the next, or the trail is a row of dots
        let gap = (s.velocity + s.going) * (dt / n as f32) * 0.6;
        let wide = (Vec3::splat(size * size) + gap * gap).to_array();
        let lean = [gap.x * gap.y, gap.x * gap.z, gap.y * gap.z];
        for i in 0..n {
            let (r, t) = (self.luck().sqrt() * s.radius, self.luck() * std::f32::consts::TAU);
            let along = (i as f32 + self.luck()) / n as f32 * dt;
            let at = s.at + (a * t.cos() + b * t.sin()) * r + s.velocity * along - s.going * (dt - along);
            let luck = (self.luck() * 1e6) as u32;
            self.births.push(Parcel { at: at.to_array(), amount: much / n as f32, wide, kind: k as u32 | luck << 2, lean, stir: 0.0 });
        }
    }

    /// Moves everything on by `dt` seconds, in as many small steps as the speed asks for, and hands
    /// the work to the card.
    pub fn step(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, dt: f32, springs: &[Spring], movers: &[Mover]) {
        if !dt.is_finite() || dt <= 0.0 || !self.tank.cell.is_finite() || self.tank.cell <= 0.0 {
            return;
        }
        self.listen(dev);
        for s in springs {
            self.squirt(s, dt);
        }
        let body = |m: &Mover, solid: f32| Raw { a: m.from.extend(m.radius[0]).to_array(), b: m.to.extend(m.radius[1]).to_array(), vel: m.velocity.extend(m.grip).to_array(), more: [0.0, solid, 0.0, 0.0] };
        let mover_valid = |m: &Mover| m.from.is_finite() && m.to.is_finite() && m.velocity.is_finite() && m.radius[0].is_finite() && m.radius[1].is_finite() && m.grip.is_finite();
        let spring_valid = |s: &Spring| s.at.is_finite() && s.velocity.is_finite() && s.going.is_finite() && s.radius.is_finite() && s.radius >= 0.0 && s.flow.is_finite() && s.flow >= 0.0;
        let mut raw = [Raw { a: [0.0; 4], b: [0.0; 4], vel: [0.0; 4], more: [0.0; 4] }; MOST_MOVERS];
        let mut raw_len = 0usize;
        self.jets_on = 0;
        for s in springs {
            if !spring_valid(s) {
                continue;
            }
            let speed = s.velocity.length();
            let mut at = s.at;
            let cell = self.tank.cell;
            if s.radius < 1.5 * cell && speed > 0.0 && self.jets_on < 8 {
                // too narrow for the grid: the jet is reckoned by itself, and the grid takes it over
                let k = 2 * self.jets_on as usize;
                let push = (self.water_share(s.stuff) * s.flow * speed).max(0.0).sqrt();
                // a hole that lets out more than it could at that speed counts as wider
                let hole = s.radius.max(push / (1.772 * speed));
                self.jets[k] = s.at.extend(push).to_array();
                self.jets[k + 1] = (s.velocity / speed * hole).extend(10.0 * cell).to_array();
                self.jets_on += 1;
                at += s.velocity / speed * (4.0 * cell);
            }
            if raw_len < MOST_MOVERS {
                let v = s.velocity * (self.water_share(s.stuff) * s.flow);
                raw[raw_len] = Raw { a: at.extend(s.radius).to_array(), b: at.extend(s.radius).to_array(), vel: v.extend(1.0).to_array(), more: [1.0, 0.0, 0.0, 0.0] };
                raw_len += 1;
            }
        }
        for m in movers {
            if raw_len >= MOST_MOVERS {
                break;
            }
            if mover_valid(m) {
                raw[raw_len] = body(m, 1.0);
                raw_len += 1;
            }
        }
        let mut first_all = [Raw { a: [0.0; 4], b: [0.0; 4], vel: [0.0; 4], more: [0.0; 4] }; MOST_MOVERS];
        let mut first_len = 0usize;
        let mut fast = if self.seen.fastest.is_finite() { self.seen.fastest } else { 0.0 };
        for m in movers {
            if mover_valid(m) {
                fast = fast.max(m.velocity.length());
            }
        }
        for m in &self.drops {
            if mover_valid(m) {
                fast = fast.max(m.velocity.length());
                if first_len < MOST_MOVERS {
                    first_all[first_len] = body(m, 0.0);
                    first_len += 1;
                }
            }
        }
        self.drops.clear();
        let copy_n = raw_len.min(MOST_MOVERS - first_len);
        first_all[first_len..first_len + copy_n].copy_from_slice(&raw[..copy_n]);
        first_len += copy_n;
        // the gravity of what was just let in shows only next time: leave it some room
        let small = (fast + 0.5 * dt * self.pull()) * dt / self.tank.cell;
        let parts = if small.is_finite() { ((small / 0.45).ceil() as u32).clamp(1, 16) } else { 1 };
        let part = dt / parts as f32;
        // parcels need the last positions in their buffer before the first step
        let births = self.births.len().min(MOST_BIRTHS);
        if births > 0 {
            queue.write_buffer(&self.births_b, 0, bytemuck::cast_slice(&self.births[..births]));
            self.births.drain(..births);
        }
        for i in 0..parts {
            let slice = if i == 0 { &first_all[..first_len] } else { &raw[..raw_len] };
            self.one(dev, queue, part, slice, if i == 0 { births as u32 } else { 0 });
        }
    }

    fn water_density(&self) -> f32 {
        if self.water.density.is_finite() && self.water.density > 0.0 { self.water.density } else { Water::SEA.density }
    }

    fn water_share(&self, stuff: usize) -> f32 {
        let rho = self.water_density();
        self.stuffs[stuff.min(STUFFS - 1)].map_or(1.0, |s| if s.density.is_finite() && s.density > 0.0 { s.density / rho } else { 1.0 })
    }

    fn pull(&self) -> f32 {
        let g = if self.gravity.is_finite() { self.gravity.abs() } else { 9.81 };
        g * self.heaviest()
    }

    fn heaviest(&self) -> f32 {
        let rho = self.water_density();
        self.stuffs
            .iter()
            .flatten()
            .map(|s| if s.density.is_finite() { (s.density / rho - 1.0).abs() } else { 0.0 })
            .fold(1e-6, f32::max)
    }

    fn one(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, dt: f32, movers: &[Raw], births: u32) {
        let _ = dev;
        self.steps += 1;
        self.time += dt;
        // the box goes with the water
        self.tank.origin += self.drift * dt;
        self.floor += if self.tank.walls { 0.0 } else { self.drift.y * dt };
        let t = self.tank;
        let heavy = self.heaviest();
        // Adams and Bashforth, for steps that differ
        let r = if self.last > 0.0 { 0.5 * dt / self.last } else { 0.0 };
        self.last = dt;
        self.numbers(queue, dt, r, movers.len() as u32, 0, [0; 4]);
        if !movers.is_empty() {
            queue.write_buffer(&self.movers_b, 0, bytemuck::cast_slice(movers));
        }
        // little room left: parcels split later, and faint ones go sooner
        let full = self.seen.parcels as f32 / self.room.max(1) as f32;
        let tight = ((full - 0.45) / 0.45).clamp(0.0, 1.0);
        let faintest = if self.faintest.is_finite() { self.faintest.max(0.0) } else { 2e-4 };
        let rho = self.water_density();
        let mut dye = Dye {
            n: t.cells.extend(self.room).to_array(),
            origin: t.origin.extend(t.cell).to_array(),
            step: [dt, self.time, self.longest * t.cell * (1.0 + 1.5 * tight), faintest * (1.0 + 30.0 * tight * tight)],
            births: [births, self.steps.wrapping_mul(9_781), self.jets_on, ((self.crowd as f32 / (1.0 + 2.0 * tight)) as u32).max(1)],
            drift: self.drift.extend(self.restless).to_array(),
            nature: [self.water.viscosity.max(1e-12), heavy, self.floor, (1e-3 * t.cell).powi(2)],
            stuff: [[0.0; 4]; STUFFS],
            show: [1.0; 4],
            turn: [self.turn.x_axis, self.turn.y_axis, self.turn.z_axis].map(|c| c.extend(0.0).to_array()),
            waves: self.waves,
            more: [movers.len() as u32, 0, 0, 0],
            jets: self.jets,
        };
        for (i, s) in self.stuffs.iter().enumerate() {
            if let Some(s) = s {
                let d_rel = if s.density.is_finite() { (s.density / rho - 1.0) / heavy } else { 0.0 };
                let thick_ln = if s.thickness.is_finite() { s.thickness.max(1e-6).ln() } else { 0.0 };
                let diff = if s.diffusion.is_finite() { s.diffusion.max(0.0) } else { 0.0 };
                let rises = if s.rises.is_finite() { s.rises } else { 0.0 };
                dye.stuff[i] = [d_rel, thick_ln, diff, rises];
                dye.show[i] = s.shows();
            }
        }
        queue.write_buffer(&self.dye_b, 0, bytemuck::bytes_of(&dye));
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ombre step") });
        // new ones in, long ones split, faint ones out
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ombre tidy"), timestamp_writes: None });
            pass.set_bind_group(0, &self.dye[self.turnabout], &[]);
            pass.set_pipeline(&self.lines.tidy);
            pass.dispatch_workgroups_indirect(&self.calls, 0);
            if births > 0 {
                pass.set_pipeline(&self.lines.bear);
                pass.dispatch_workgroups(births.div_ceil(64), 1, 1);
            }
            pass.set_pipeline(&self.lines.tell);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.turnabout = 1 - self.turnabout;
        enc.copy_buffer_to_buffer(&self.tally, 16, &self.calls, 0, 12);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ombre step"), timestamp_writes: None });
            let n = t.cells;
            let all = [n.x.div_ceil(8), n.y.div_ceil(8), n.z.div_ceil(4)];
            let at = |i: usize, odd: u32| ((2 * i as u32 + odd) * STRIDE as u32,);
            let run = |pass: &mut wgpu::ComputePass<'_>, line: &wgpu::ComputePipeline, off: (u32,), g: [u32; 3]| {
                pass.set_pipeline(line);
                pass.set_bind_group(0, &self.grid, &[off.0]);
                pass.dispatch_workgroups(g[0], g[1], g[2]);
            };
            let l = &self.lines;
            let groups = (n.element_product() * 2 + 4).div_ceil(64);
            run(&mut pass, &l.wipe, at(0, 0), [groups.min(1024), groups.div_ceil(1024), 1]);
            pass.set_pipeline(&l.lay);
            pass.set_bind_group(0, &self.dye[self.turnabout], &[]);
            pass.dispatch_workgroups_indirect(&self.calls, 0);
            run(&mut pass, &l.weigh, at(0, 0), all);
            run(&mut pass, &l.advance, at(0, 0), all);
            run(&mut pass, &l.diverge, at(0, 0), all);
            let relax = |pass: &mut wgpu::ComputePass<'_>, i: usize, times: u32, first: u32| {
                let m = self.levels[i].0;
                for k in 0..times {
                    run(pass, &l.relax, at(i, (k + first) % 2), [m.x.div_ceil(8), m.y.div_ceil(8), m.z.div_ceil(4)]);
                }
            };
            let last = self.levels.len() - 1;
            for _ in 0..self.cycles {
                for i in 0..last {
                    relax(&mut pass, i, 4, 0);
                    let m = self.levels[i + 1].0;
                    run(&mut pass, &l.hand_down, at(i, 0), [m.x.div_ceil(4), m.y.div_ceil(4), m.z.div_ceil(4)]);
                }
                relax(&mut pass, last, 24, 0);
                for i in (0..last).rev() {
                    let m = self.levels[i].0;
                    run(&mut pass, &l.refine, at(i, 0), [m.x.div_ceil(8), m.y.div_ceil(8), m.z.div_ceil(4)]);
                    relax(&mut pass, i, 4, 1);
                }
            }
            run(&mut pass, &l.project, at(0, 0), all);
            pass.set_pipeline(&l.carry);
            pass.set_bind_group(0, &self.dye[self.turnabout], &[]);
            pass.dispatch_workgroups_indirect(&self.calls, 0);
        }
        let ask = self.waiting.load(Ordering::Acquire) == 0;
        if ask {
            enc.copy_buffer_to_buffer(&self.tally, 0, &self.back, 0, 96);
            enc.copy_buffer_to_buffer(&self.given, u64::from(t.cells.element_product()) * 8, &self.back, 96, 4);
        }
        queue.submit([enc.finish()]);
        if ask {
            self.waiting.store(1, Ordering::Release);
            let done = self.waiting.clone();
            self.back.slice(..).map_async(wgpu::MapMode::Read, move |r| done.store(if r.is_ok() { 2 } else { 0 }, Ordering::Release));
        }
    }

    /// Where the cloud is, with room for what it did since the card last told.
    #[must_use]
    pub fn edges(&self) -> (Vec3, Vec3) {
        let c = self.tank.cell;
        let (mut low, mut high) = (self.seen.low, self.seen.high);
        if self.seen.parcels == 0 {
            (low, high) = (self.tank.origin, self.tank.origin + self.tank.size());
        }
        let more = Vec3::splat(3.0 * c) + (high - low) * 0.04;
        (low - more, high + more)
    }

    fn numbers(&mut self, queue: &wgpu::Queue, dt: f32, r: f32, movers: u32, forget: u32, shift: [i32; 4]) {
        let t = self.tank;
        let heavy = self.heaviest();
        let needed = STRIDE as usize * 2 * self.levels.len();
        if self.grid_scratch.len() != needed {
            self.grid_scratch.resize(needed, 0);
        }
        for (i, &(m, start)) in self.levels.iter().enumerate() {
            for odd in 0..2u32 {
                let one = Grid {
                    n: t.cells.extend(t.cells.element_product()).to_array(),
                    level: m.extend(start).to_array(),
                    more: [self.levels.get(i + 1).map_or(0, |l| l.1), odd, movers, forget],
                    cell: [t.cell, dt, r, self.gravity],
                    nature: [self.water.viscosity, self.small_eddies, 0.05, if t.walls { 0.0 } else { 6.0 }],
                    origin: t.origin.extend(heavy).to_array(),
                    shift,
                };
                let to = (2 * i + odd as usize) * STRIDE as usize;
                self.grid_scratch[to..to + size_of::<Grid>()].copy_from_slice(bytemuck::bytes_of(&one));
            }
        }
        queue.write_buffer(&self.grid_b, 0, &self.grid_scratch);
    }

    fn listen(&mut self, dev: &wgpu::Device) {
        let _ = dev.poll(wgpu::PollType::Poll);
        if self.waiting.load(Ordering::Acquire) != 2 {
            return;
        }
        if let Ok(d) = self.back.slice(..).get_mapped_range() {
            let w: &[u32] = bytemuck::cast_slice(&d);
            let corner = |i: usize| self.tank.origin + Vec3::from_array(std::array::from_fn(|a| (w[16 + i + a] ^ 0x8000_0000) as i32 as f32)) / 64.0 * self.tank.cell;
            let (low, high) = if w[0] > 0 { (corner(0), corner(3)) } else { (self.tank.origin, self.tank.origin) };
            self.seen = Seen { parcels: w[0], fastest: w[24] as f32 * 1e-6, low, high };
        }
        self.back.unmap();
        self.waiting.store(0, Ordering::Release);
    }

    /// Moves the box, not the water, so that `centre` is in its middle: by whole cells, with what it
    /// leaves behind carried on by its small eddies alone.
    pub fn follow(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, centre: Vec3) {
        if !centre.is_finite() || !self.tank.cell.is_finite() || self.tank.cell <= 0.0 {
            return;
        }
        let by = ((centre - self.tank.centre()) / self.tank.cell).round().as_ivec3();
        if by == bevy_math::IVec3::ZERO {
            return;
        }
        self.numbers(queue, 0.0, 0.0, 0, 0, by.extend(0).to_array());
        self.tank.origin += by.as_vec3() * self.tank.cell;
        self.last = 0.0;
        self.shift(dev, queue);
    }

    /// Still, clear water again.
    pub fn forget(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue) {
        self.numbers(queue, 0.0, 0.0, 0, 1, [0; 4]);
        self.last = 0.0;
        self.shift(dev, queue);
        queue.write_buffer(&self.tally, 0, bytemuck::cast_slice(&EMPTY));
        queue.write_buffer(&self.calls, 0, &[0; 16]);
        self.births.clear();
        self.drops.clear();
    }

    fn shift(&self, dev: &wgpu::Device, queue: &wgpu::Queue) {
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let n = self.tank.cells;
            pass.set_bind_group(0, &self.grid, &[0]);
            for line in [&self.lines.slide, &self.lines.settle] {
                pass.set_pipeline(line);
                pass.dispatch_workgroups(n.x.div_ceil(8), n.y.div_ceil(8), n.z.div_ceil(4));
            }
        }
        queue.submit([enc.finish()]);
    }

    /// Waits for the card and reads the water's speed on the faces of all cells. Slow: for tests.
    #[must_use]
    pub fn read_water(&self, dev: &wgpu::Device, queue: &wgpu::Queue) -> Vec<[f32; 4]> {
        read(dev, queue, &self.vel, u64::from(self.tank.cells.element_product()) * 16)
    }
    /// Sets the water's speed on the faces of all cells: for tests.
    pub fn set_water(&mut self, queue: &wgpu::Queue, speeds: &[[f32; 4]]) {
        assert_eq!(speeds.len() as u32, self.tank.cells.element_product());
        queue.write_buffer(&self.vel, 0, bytemuck::cast_slice(speeds));
        self.last = 0.0;
    }
    /// Waits for the card and reads all parcels. Slow: for tests.
    #[must_use]
    pub fn read_parcels(&self, dev: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Parcel> {
        let n = read::<u32>(dev, queue, &self.tally, 4)[0];
        if n == 0 { Vec::new() } else { read(dev, queue, &self.parcels[self.turnabout], u64::from(n) * size_of::<Parcel>() as u64) }
    }
}

pub(crate) fn read<T: bytemuck::Pod>(dev: &wgpu::Device, queue: &wgpu::Queue, from: &wgpu::Buffer, size: u64) -> Vec<T> {
    let to = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = dev.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(from, 0, &to, 0, size);
    queue.submit([enc.finish()]);
    to.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    dev.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let d = to.slice(..).get_mapped_range().expect("mapped");
    bytemuck::cast_slice(&d).to_vec()
}

pub(crate) fn roll(dice: &mut u32) -> f32 {
    *dice ^= *dice << 13;
    *dice ^= *dice >> 17;
    *dice ^= *dice << 5;
    (*dice >> 8) as f32 / 16_777_216.0
}

/// Twelve waves from two cells long to a quarter of one, with the energies of a turbulent sea
/// (k to the minus 5/3) and 1 m/s all together. Speeds stand across the way each wave runs, so
/// that no water is made or lost.
fn waves(cell: f32, dice: &mut u32) -> [[f32; 4]; 36] {
    let mut all = [[0.0; 4]; 36];
    let mut sum = 0.0;
    for i in 0..12 {
        let long = cell * 2.0 * 8f32.powf(-(i as f32) / 11.0);
        let z = 2.0 * roll(dice) - 1.0;
        let t = roll(dice) * std::f32::consts::TAU;
        let way = Vec3::new((1.0 - z * z).sqrt() * t.cos(), (1.0 - z * z).sqrt() * t.sin(), z);
        let (a, b) = way.any_orthonormal_pair();
        let much = (long / cell).powf(1.0 / 3.0);
        let t = roll(dice) * std::f32::consts::TAU;
        let k = std::f32::consts::TAU / long;
        // it changes about as fast as a tenth of a metre a second turns it over
        all[3 * i] = (way * k).extend(0.05 * k * much).to_array();
        all[3 * i + 1] = ((a * t.cos() + b * t.sin()) * much).extend(0.0).to_array();
        all[3 * i + 2] = ((b * t.cos() - a * t.sin()) * much).extend(0.0).to_array();
        sum += much * much;
    }
    let k = (1.0f32 / sum).sqrt();
    for i in 0..12 {
        for v in &mut all[3 * i + 1..3 * i + 3] {
            *v = v.map(|x| x * k);
        }
    }
    all
}
