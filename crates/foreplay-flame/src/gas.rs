// SPDX-License-Identifier: MPL-2.0
//! A box of moving air on the graphics card: fire, smoke, dust and what blows them about.
//!
//! The air is worked out on a staggered grid in 8 x 8 x 8 bricks, and only where there is something
//! to see, so an empty box costs almost nothing. Heat makes gas swell by the gas law and rise; fuel
//! burns where it meets air, so a big cloud of it burns on the outside and leaves soot; dust is
//! heavy and runs along the ground. Pressure is solved with a multigrid cycle.

use bevy_math::{Quat, UVec3, Vec3};
use foreplay_ground::{Air, BLOW_WGSL};
use foreplay_veil::Volume;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_GAS_ID: AtomicU64 = AtomicU64::new(1);

/// Sources one step can take.
pub const MOST_SOURCES: usize = 64;
/// Blobs of the engine's wind one box can feel, the strongest first.
pub const MOST_BLOBS: usize = 64;
/// Puffs one step can take.
pub const MOST_PUFFS: usize = 16384;
const BRICK: u32 = 8;
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Bytes between two sets of numbers in the uniform buffer.
const STRIDE: u64 = 256;
/// Upper bound on a single gas step (allows 20 Hz demo steps while blocking huge/non-finite steps).
const MAX_DT: f32 = 0.1;

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn finite_nonneg(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

#[inline]
fn finite_vec3(v: Vec3) -> Vec3 {
    Vec3::new(finite_or(v.x, 0.0), finite_or(v.y, 0.0), finite_or(v.z, 0.0))
}

#[inline]
fn set_bits_range(bits: &mut [u32], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let first_word = start >> 5;
    let last_word = (end - 1) >> 5;
    let start_bit = start & 31;
    let end_bit = ((end - 1) & 31) + 1;
    let head_mask = u32::MAX << start_bit;
    let tail_mask = u32::MAX >> (32 - end_bit);
    if first_word == last_word {
        bits[first_word] |= head_mask & tail_mask;
    } else {
        bits[first_word] |= head_mask;
        bits[first_word + 1..last_word].fill(u32::MAX);
        bits[last_word] |= tail_mask;
    }
}

/// Rasterizes oriented solid boxes into a packed bitset matching the cell-centre containment rule.
pub(crate) fn rasterize_solids(room: Room, solids: &[Solid], bits: &mut [u32]) {
    bits.fill(0);
    if !room.cell.is_finite() || room.cell <= 0.0 || !room.origin.is_finite() {
        return;
    }
    let nx = room.cells.x as usize;
    let ny = room.cells.y as usize;
    let top = room.cells.as_vec3();
    let inv_cell = 1.0 / room.cell;
    let half_cell = Vec3::splat(room.cell * 0.5);
    let min_half = half_cell;

    for s in solids {
        if !s.centre.is_finite() || !s.half.is_finite() {
            continue;
        }
        let turn = if s.turn.is_finite() {
            let len_sq = s.turn.length_squared();
            if len_sq <= 1e-12 {
                Quat::IDENTITY
            } else if (len_sq - 1.0).abs() > 1e-5 {
                s.turn.normalize()
            } else {
                s.turn
            }
        } else {
            Quat::IDENTITY
        };
        let m = bevy_math::Mat3::from_quat(turn);
        // a wall thinner than a cell still has to stop the gas
        let half = s.half.max(min_half);
        let reach = m.x_axis.abs() * half.x + m.y_axis.abs() * half.y + m.z_axis.abs() * half.z;
        let lo = ((s.centre - reach - room.origin) * inv_cell).floor().clamp(Vec3::ZERO, top).as_uvec3();
        let hi = ((s.centre + reach - room.origin) * inv_cell).ceil().clamp(Vec3::ZERO, top).as_uvec3();
        if lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z {
            continue;
        }

        let axis_aligned = m.x_axis.y == 0.0
            && m.x_axis.z == 0.0
            && m.y_axis.x == 0.0
            && m.y_axis.z == 0.0
            && m.z_axis.x == 0.0
            && m.z_axis.y == 0.0
            && m.x_axis.x.abs() == 1.0
            && m.y_axis.y.abs() == 1.0
            && m.z_axis.z.abs() == 1.0;
        if axis_aligned {
            // Compute inclusive voxel range per axis once (padded by 1 for exact boundary rounding),
            // then fill packed u32 spans.
            let c_lo = room.origin + half_cell - s.centre;
            let lo_x = lo.x as isize;
            let hi_x = hi.x as isize - 1;
            let lo_y = lo.y as isize;
            let hi_y = hi.y as isize - 1;
            let lo_z = lo.z as isize;
            let hi_z = hi.z as isize - 1;
            let back = m.transpose();
            let exact_axis = |axis: usize, i: isize| -> bool {
                let mut v = Vec3::ZERO;
                v[axis] = room.origin[axis] + (i as f32 + 0.5) * room.cell - s.centre[axis];
                let q = back * v;
                q[axis].abs() <= half[axis]
            };
            let span_axis = |axis: usize, lo_a: isize, hi_a: isize| -> Option<(usize, usize)> {
                let lo_f = lo_a as f32;
                let hi_f = hi_a as f32;
                let mut a0 = ((-half[axis] - c_lo[axis]) * inv_cell).floor().clamp(lo_f, hi_f) as isize;
                let mut a1 = ((half[axis] - c_lo[axis]) * inv_cell).ceil().clamp(lo_f, hi_f) as isize;
                a0 = a0.saturating_sub(1).max(lo_a);
                a1 = a1.saturating_add(1).min(hi_a);
                while a0 <= a1 && !exact_axis(axis, a0) {
                    a0 += 1;
                }
                while a1 >= a0 && !exact_axis(axis, a1) {
                    a1 -= 1;
                }
                (a0 <= a1).then_some((a0 as usize, a1 as usize))
            };
            let (Some((x0, x1)), Some((y0, y1)), Some((z0, z1))) =
                (span_axis(0, lo_x, hi_x), span_axis(1, lo_y, hi_y), span_axis(2, lo_z, hi_z))
            else {
                continue;
            };
            let x_end = x1 + 1;
            for z in z0..=z1 {
                let z_base = nx * ny * z;
                for y in y0..=y1 {
                    let row = z_base + nx * y;
                    set_bits_range(bits, row + x0, row + x_end);
                }
            }
            continue;
        }

        // Rotated OBB: solve the 1D slab intersection along each X row in O(1), tighten endpoints
        // against the exact containment test (only ~2 checks per row), then fill the packed span.
        let back = m.transpose();
        let dx = back.x_axis * room.cell;
        let dy = back.y_axis * room.cell;
        let dz = back.z_axis * room.cell;
        let q_origin = back * (room.origin + (lo.as_vec3() + 0.5) * room.cell - s.centre);
        let count_x = (hi.x - lo.x) as i32;
        let lo_x = lo.x as usize;

        for z in lo.z..hi.z {
            let q_z = q_origin + dz * (z - lo.z) as f32;
            let z_base = nx * ny * z as usize;
            for y in lo.y..hi.y {
                let q_row = q_z + dy * (y - lo.y) as f32;
                let mut t_lo = 0.0f32;
                let mut t_hi = (count_x - 1) as f32;
                let mut empty = false;
                let max_t = t_hi;
                for a in 0..3 {
                    let d = dx[a];
                    let q = q_row[a];
                    let h = half[a];
                    if d.abs() <= 1e-5 * room.cell {
                        // Near-parallel axis: avoid dividing by tiny d, which amplifies ULP error.
                        if q.abs() > h + d.abs() * max_t + 1e-4 {
                            empty = true;
                            break;
                        }
                    } else {
                        let inv = 1.0 / d;
                        let s0 = (-h - q) * inv;
                        let s1 = (h - q) * inv;
                        t_lo = t_lo.max(s0.min(s1));
                        t_hi = t_hi.min(s0.max(s1));
                    }
                }
                if empty || t_lo > t_hi + 0.5 {
                    continue;
                }
                let exact = |tx: i32| -> bool {
                    let q = back * (room.origin + (UVec3::new(lo.x + tx as u32, y, z).as_vec3() + 0.5) * room.cell - s.centre);
                    q.abs().cmple(half).all()
                };
                let mut x0 = (t_lo - 0.5).floor().max(0.0) as i32;
                let mut x1 = (t_hi + 0.5).ceil().min(max_t) as i32;
                while x0 <= x1 && !exact(x0) {
                    x0 += 1;
                }
                while x1 >= x0 && !exact(x1) {
                    x1 -= 1;
                }
                if x0 <= x1 {
                    let row = z_base + nx * y as usize;
                    set_bits_range(bits, row + lo_x + x0 as usize, row + lo_x + x1 as usize + 1);
                }
            }
        }
    }
}

pub(crate) fn pack_sources(sources: &[Source], out: &mut Vec<RawSource>) {
    out.clear();
    for s in sources.iter().take(MOST_SOURCES) {
        if !s.from.is_finite() || !s.to.is_finite() {
            continue;
        }
        let r0 = finite_nonneg(s.radius[0]);
        let r1 = finite_nonneg(s.radius[1]);
        if r0 <= 0.0 && r1 <= 0.0 {
            continue;
        }
        let vel = finite_vec3(s.velocity);
        out.push(RawSource {
            a: s.from.extend(r0).to_array(),
            b: s.to.extend(r1).to_array(),
            vel: vel.extend(finite_nonneg(s.grip)).to_array(),
            gas: [
                finite_or(s.heat, 0.0) * 1e-3,
                finite_nonneg(s.soot),
                finite_nonneg(s.fuel),
                finite_nonneg(s.dust),
            ],
            more: [
                finite_nonneg(s.rate),
                finite_or(s.swell, 0.0),
                finite_nonneg(s.ragged),
                finite_nonneg(s.rag_size),
            ],
            also: [
                finite_or(s.outward, 0.0),
                finite_or(s.soft, 0.5).clamp(0.02, 1.0),
                finite_or(s.spent, 0.0).clamp(0.0, 1.0),
                0.0,
            ],
        });
    }
}

pub(crate) fn pack_puffs(puffs: &[Puff], out: &mut Vec<RawPuff>) {
    out.clear();
    for s in puffs.iter().take(MOST_PUFFS) {
        if !s.at.is_finite() {
            continue;
        }
        let r = finite_nonneg(s.radius);
        if r <= 0.0 {
            continue;
        }
        let vel = finite_vec3(s.velocity);
        out.push(RawPuff {
            at: s.at.extend(r).to_array(),
            vel: vel.extend(finite_nonneg(s.dust)).to_array(),
            more: [
                finite_or(s.heat, 0.0) * 1e-3,
                finite_nonneg(s.soot),
                finite_nonneg(s.fuel),
                finite_nonneg(s.drags),
            ],
        });
    }
}

/// How the gas behaves. The defaults suit burning petrol, wood and gas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nature {
    /// How fast fuel and air that have met burn, 1/s. Big, coarse fires mix slower.
    pub burn: f32,
    /// Soot left by burning, g per kg of gas. 0.2 is a clean gas flame, 3 is petrol.
    pub soot: f32,
    /// How fast soot burns away in clean hot air, 1/s.
    pub soot_burns: f32,
    /// Heat of a full burn, 1000 K.
    pub heat: f32,
    /// Heat lost by glowing, scaled for the size of the fire: a small one loses more.
    pub glow_loss: f32,
    /// Heat lost by mixing finer than the grid, 1/s.
    pub mixing_loss: f32,
    pub gravity: f32,
    /// Drag on the air, 1/s.
    pub drag: f32,
    /// Keeps small eddies that the grid would smear out, 0 to about 1.
    pub swirl: f32,
    /// Stirring by eddies too small to see, m/s².
    pub stir: f32,
    /// Size of the stirring in cells.
    pub stir_cells: f32,
}

impl Default for Nature {
    fn default() -> Self {
        Self { burn: 9.0, soot: 2.6, soot_burns: 2.0, heat: 1.6, glow_loss: 0.12, mixing_loss: 0.12, gravity: 9.81, drag: 0.02, swirl: 0.6, stir: 14.0, stir_cells: 3.0 }
    }
}

impl Nature {
    /// For a fire or fireball about `size` metres across. Eddies of a big one take longer to mix
    /// fuel and air, and it keeps its heat longer, because it only shines from its skin.
    #[must_use]
    pub fn sized(size: f32) -> Self {
        let k = size.max(0.2);
        Self { burn: 9.0 / k.powf(0.35), glow_loss: 0.16 / k.powf(0.45), mixing_loss: 0.25 / k.sqrt(), stir: 16.0 * k.powf(0.35), ..Self::default() }
    }
}

/// Something that puts gas into the box for as long as it is handed to [`Gas::step`]: a ball, or a
/// rounded cone between two points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Source {
    pub from: Vec3,
    pub to: Vec3,
    /// Radius at either end, metres.
    pub radius: [f32; 2],
    pub velocity: Vec3,
    /// Speed away from the axis at the rim, m/s.
    pub outward: f32,
    /// How firmly the air takes on that velocity, 1/s; 0 leaves it alone.
    pub grip: f32,
    /// Kelvin above the outside air.
    pub heat: f32,
    /// Soot, g per kg of gas.
    pub soot: f32,
    /// Fuel vapour; 1 burns all the oxygen in the same mass of air. More than that has to mix first.
    pub fuel: f32,
    /// Dust, kg per kg of gas. 0.02 already hides what is behind a few metres of it.
    pub dust: f32,
    /// Share of the oxygen already used up, 0..1.
    pub spent: f32,
    /// How fast the air there turns into this, 1/s.
    pub rate: f32,
    /// New volume, 1/s: an explosion is gas that suddenly wants more room.
    pub swell: f32,
    /// Raggedness of the shape, 0..1, and the size of the rags in metres.
    pub ragged: f32,
    pub rag_size: f32,
    /// Softness of the rim, 0..1.
    pub soft: f32,
}

impl Source {
    /// A ball that so far adds nothing.
    #[must_use]
    pub fn ball(at: Vec3, radius: f32) -> Self {
        Self { from: at, to: at, radius: [radius; 2], velocity: Vec3::ZERO, outward: 0.0, grip: 0.0, heat: 0.0, soot: 0.0, fuel: 0.0, dust: 0.0, spent: 0.0, rate: 20.0, swell: 0.0, ragged: 0.6, rag_size: radius * 0.5, soft: 0.5 }
    }

    /// Something burning: a pool, a car, a heap of rubble. `strength` 1 is a lively fire.
    #[must_use]
    pub fn fire(at: Vec3, radius: f32, strength: f32) -> Self {
        Self { heat: 900.0, fuel: 0.9 * strength, rate: 8.0, velocity: Vec3::Y * 1.0, grip: 1.0, ragged: 0.9, rag_size: radius * 0.35, ..Self::ball(at, radius) }
    }

    /// Dust thrown up or shaken loose.
    #[must_use]
    pub fn dust(at: Vec3, radius: f32, dust: f32, velocity: Vec3) -> Self {
        Self { dust, velocity, grip: 6.0, rate: 10.0, ragged: 0.8, ..Self::ball(at, radius) }
    }
}

/// One of thousands of small sources, such as a falling piece: what it leaves in the air during one
/// step, as weight.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Puff {
    pub at: Vec3,
    /// Metres; between two and six cells after rounding.
    pub radius: f32,
    /// How fast it goes, and how much air it drags along, kg. That is a good deal: a falling wall
    /// takes many times the weight of its dust with it, and a floor squeezes out all the air below.
    pub velocity: Vec3,
    pub drags: f32,
    /// Dust, kg.
    pub dust: f32,
    /// Hot air, K times kg of air.
    pub heat: f32,
    /// Soot, g.
    pub soot: f32,
    /// Fuel vapour, as kg of air it can use up.
    pub fuel: f32,
}

/// A solid box that stops the gas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solid {
    pub centre: Vec3,
    pub half: Vec3,
    pub turn: Quat,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    origin: [f32; 4],
    n: [u32; 4],
    wind: [f32; 4],
    burn: [f32; 4],
    cool: [f32; 4],
    stir: [f32; 4],
    level: [u32; 4],
    more: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct RawSource {
    a: [f32; 4],
    b: [f32; 4],
    vel: [f32; 4],
    gas: [f32; 4],
    more: [f32; 4],
    also: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct RawPuff {
    at: [f32; 4],
    vel: [f32; 4],
    more: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Put {
    origin: [f32; 4],
    n: [u32; 4],
}

/// How big a box of gas is and where it stands. Y up, metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Room {
    /// Lowest corner.
    pub origin: Vec3,
    /// Edge of a cell. About a fifteenth of the smallest source's width or less.
    pub cell: f32,
    /// Cells each way, rounded up to 16.
    pub cells: UVec3,
    /// The bottom is ground and lets nothing through.
    pub floor: bool,
}

impl Room {
    /// A box around `centre` standing on the ground at `centre.y`, `size` metres big, with about
    /// `cells` cells along its longest side.
    #[must_use]
    pub fn on_ground(centre: Vec3, size: Vec3, cells: u32) -> Self {
        let max_side = finite_nonneg(size.max_element()).max(1e-3);
        let cell = max_side / cells.max(1) as f32;
        let safe_size = Vec3::new(finite_nonneg(size.x), finite_nonneg(size.y), finite_nonneg(size.z));
        let n = round_up((safe_size / cell).ceil().as_uvec3());
        let real = n.as_vec3() * cell;
        Self { origin: finite_vec3(centre) - Vec3::new(real.x * 0.5, 0.0, real.z * 0.5), cell, cells: n, floor: true }
    }
}

fn round_up(n: UVec3) -> UVec3 {
    n.map_each(|v| v.max(16).div_ceil(16) * 16)
}

trait MapEach {
    fn map_each(self, f: impl Fn(u32) -> u32) -> Self;
}
impl MapEach for UVec3 {
    fn map_each(self, f: impl Fn(u32) -> u32) -> Self {
        UVec3::new(f(self.x), f(self.y), f(self.z))
    }
}

#[derive(Clone, Copy, Debug)]
struct Level {
    n: UVec3,
    start: u32,
}

#[derive(Debug)]
struct Lines {
    put: wgpu::ComputePipeline,
    plan: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    wipe: wgpu::ComputePipeline,
    kinds0: wgpu::ComputePipeline,
    carry: wgpu::ComputePipeline,
    sharpen: wgpu::ComputePipeline,
    spin: wgpu::ComputePipeline,
    push: wgpu::ComputePipeline,
    diverge: wgpu::ComputePipeline,
    relax0: wgpu::ComputePipeline,
    relax: wgpu::ComputePipeline,
    hand_down: wgpu::ComputePipeline,
    refine: wgpu::ComputePipeline,
    refine0: wgpu::ComputePipeline,
    project: wgpu::ComputePipeline,
}

/// The textures as each kind of pass sees them; one set for even and one for odd steps.
#[derive(Debug)]
struct Turns {
    wipe: wgpu::BindGroup,
    carry: wgpu::BindGroup,
    sharpen: wgpu::BindGroup,
    spin: wgpu::BindGroup,
    push: wgpu::BindGroup,
    /// Reads the pushed velocity, writes the new one.
    project: wgpu::BindGroup,
}

/// The moving air in one [`Room`].
#[derive(Debug)]
pub struct Gas {
    id: u64,
    room: Room,
    pub nature: Nature,
    /// Wind in m/s at `wind_height` metres; slower below, stronger above.
    pub wind: Vec3,
    pub wind_height: f32,
    blobs: Vec<foreplay_ground::Puff>,
    blobs_dirty: bool,
    /// Rounds of the pressure solver; 1 is enough for fire, 2 for hard blasts between walls.
    pub cycles: u32,
    levels: Vec<Level>,
    steps: u32,
    time: f32,
    forget: bool,
    clean: bool,
    lists_dirty: bool,
    solid_bits: Vec<u32>,
    raw_sources: Vec<RawSource>,
    raw_puffs: Vec<RawPuff>,
    params_staging: Vec<u8>,
    params: wgpu::Buffer,
    sources: wgpu::Buffer,
    solid: wgpu::Buffer,
    put: wgpu::Buffer,
    puffs: wgpu::Buffer,
    sums: wgpu::Buffer,
    lists: wgpu::Buffer,
    bricks: wgpu::Buffer,
    args: wgpu::Buffer,
    pressure: wgpu::Buffer,
    rhs: wgpu::Buffer,
    kind: wgpu::Buffer,
    common: wgpu::BindGroup,
    put_group: wgpu::BindGroup,
    args_group: wgpu::BindGroup,
    turns: [Turns; 2],
    lines: Lines,
    vel: [wgpu::Texture; 2],
    gas: [wgpu::Texture; 2],
    pushed: wgpu::Texture,
}

impl Gas {
    /// Still, clean air.
    #[must_use]
    pub fn new(dev: &wgpu::Device, room: Room) -> Self {
        let room = Room { cells: round_up(room.cells), ..room };
        let n = room.cells;
        let mut levels = vec![Level { n, start: 0 }];
        let mut cells = n.x * n.y * n.z;
        while levels.len() < 5 {
            let m = levels[levels.len() - 1].n / 2;
            levels.push(Level { n: m, start: cells });
            cells += m.x * m.y * m.z;
        }
        let bricks_n = n / BRICK;
        let many = u64::from(bricks_n.x * bricks_n.y * bricks_n.z);

        let store = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let buffer = |label, size, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let sets = levels.len() as u64 * 2;
        let params = buffer("flame numbers", STRIDE * sets, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let sources = buffer("flame sources", ((MOST_SOURCES + MOST_BLOBS) * size_of::<RawSource>()) as u64, store);
        let solid = buffer("flame walls", u64::from((n.x * n.y * n.z).div_ceil(32)) * 4, store);
        let bricks = buffer("flame bricks", many * 16, store);
        let lists = buffer("flame lists", (2 + many * 2) * 4, store);
        let args = buffer("flame calls", 32, store | wgpu::BufferUsages::INDIRECT);
        let pressure = buffer("flame pressure", u64::from(cells) * 4, store);
        let rhs = buffer("flame divergence", u64::from(cells) * 4, store);
        let kind = buffer("flame kinds", u64::from(cells) * 4, store);
        let put = buffer("flame puff numbers", size_of::<Put>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let puffs = buffer("flame puffs", (MOST_PUFFS * size_of::<RawPuff>()) as u64, store);
        let sums = buffer("flame puff sums", u64::from(n.x * n.y * n.z) / 8 * 32, store);
        let texture = |label, n: UVec3| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: n.x, height: n.y, depth_or_array_layers: n.z },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: HDR,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let vel = [texture("flame velocity", n), texture("flame velocity 2", n)];
        let gas = [texture("flame gas", n), texture("flame gas 2", n)];
        let (pushed, spare) = (texture("flame velocity 3", n), texture("flame gas 3", n));
        let nothing = [texture("flame nothing", UVec3::ONE), texture("flame nothing 2", UVec3::ONE), texture("flame nothing 3", UVec3::ONE)];
        let lin = dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });

        let c = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: c, ty, count: None };
        let buf = |ty, moving| wgpu::BindingType::Buffer { ty, has_dynamic_offset: moving, min_binding_size: None };
        let read = buf(wgpu::BufferBindingType::Storage { read_only: true }, false);
        let write = buf(wgpu::BufferBindingType::Storage { read_only: false }, false);
        let d3 = wgpu::TextureViewDimension::D3;
        let seen = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: d3, multisampled: false };
        let made = wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: HDR, view_dimension: d3 };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
        let common_layout = layout(
            "flame common",
            &[
                entry(0, buf(wgpu::BufferBindingType::Uniform, true)),
                entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(2, write),
                entry(3, write),
                entry(4, read),
                entry(5, read),
                entry(6, write),
                entry(7, write),
                entry(8, write),
                entry(9, read),
            ],
        );
        let maps_layout = layout("flame maps", &[entry(0, seen), entry(1, seen), entry(2, seen), entry(3, seen), entry(4, made), entry(5, made)]);
        let put_layout = layout("flame puffs", &[entry(0, buf(wgpu::BufferBindingType::Uniform, false)), entry(1, read), entry(2, write), entry(3, write)]);
        let args_layout = layout("flame calls", &[entry(0, read), entry(1, write)]);
        let bind = |layout: &wgpu::BindGroupLayout, all: &[wgpu::BindingResource<'_>]| {
            let entries: Vec<_> = all.iter().enumerate().map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() }).collect();
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
        };
        let common = bind(
            &common_layout,
            &[
                wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &params, offset: 0, size: std::num::NonZeroU64::new(size_of::<Params>() as u64) }),
                wgpu::BindingResource::Sampler(&lin),
                bricks.as_entire_binding(),
                lists.as_entire_binding(),
                sources.as_entire_binding(),
                solid.as_entire_binding(),
                kind.as_entire_binding(),
                pressure.as_entire_binding(),
                rhs.as_entire_binding(),
                sums.as_entire_binding(),
            ],
        );
        let args_group = bind(&args_layout, &[lists.as_entire_binding(), args.as_entire_binding()]);
        let put_group = bind(&put_layout, &[put.as_entire_binding(), puffs.as_entire_binding(), sums.as_entire_binding(), bricks.as_entire_binding()]);
        let maps = |t: [&wgpu::Texture; 6]| {
            let views = t.map(|t| t.create_view(&Default::default()));
            bind(&maps_layout, &views.each_ref().map(wgpu::BindingResource::TextureView))
        };
        let [none, out, out2] = nothing.each_ref();
        let turns = [0, 1].map(|i| {
            let (v, g, v2, g2) = (&vel[i], &gas[i], &vel[1 - i], &gas[1 - i]);
            Turns {
                wipe: maps([none, none, none, none, v, g]),
                carry: maps([v, g, none, none, &pushed, &spare]),
                sharpen: maps([v, g, &pushed, &spare, v2, g2]),
                spin: maps([v2, none, none, none, out, &spare]),
                push: maps([v2, g2, none, &spare, &pushed, out2]),
                project: maps([&pushed, none, none, none, v2, out2]),
            }
        });

        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("flame"), source: wgpu::ShaderSource::Wgsl(format!("{}\n{BLOW_WGSL}", include_str!("../shaders/gas.wgsl")).into()) });
        let lay = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flame"),
            bind_group_layouts: &[Some(&common_layout), Some(&maps_layout)],
            immediate_size: 0,
        });
        let small = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("flame puffs"), source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/puffs.wgsl").into()) });
        let lay_small = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flame calls"),
            bind_group_layouts: &[Some(&put_layout), Some(&args_layout)],
            immediate_size: 0,
        });
        let made = |entry, lay, module| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(lay), module, entry_point: Some(entry), compilation_options: Default::default(), cache: None })
        };
        let line = |entry| made(entry, &lay, &module);
        let lines = Lines {
            plan: line("plan"),
            put: made("put", &lay_small, &small),
            count: made("count", &lay_small, &small),
            wipe: line("wipe"),
            kinds0: line("kinds0"),
            carry: line("carry"),
            sharpen: line("sharpen"),
            spin: line("spin"),
            push: line("push"),
            diverge: line("diverge"),
            relax0: line("relax0"),
            relax: line("relax"),
            hand_down: line("hand_down"),
            refine: line("refine"),
            refine0: line("refine0"),
            project: line("project"),
        };
        let solid_words = (n.x * n.y * n.z).div_ceil(32) as usize;
        let solid_bits = vec![0u32; solid_words];
        let params_staging = vec![0u8; (STRIDE * sets) as usize];
        let id = NEXT_GAS_ID.fetch_add(1, Ordering::Relaxed);
        Self { id, room, nature: Nature::default(), wind: Vec3::ZERO, wind_height: 10.0, blobs: Vec::new(), blobs_dirty: false, cycles: 1, levels, steps: 0, time: 0.0, forget: false, clean: true, lists_dirty: false, solid_bits, raw_sources: Vec::with_capacity(MOST_SOURCES), raw_puffs: Vec::new(), params_staging, params, sources, solid, put, puffs, sums, lists, bricks, args, pressure, rhs, kind, common, put_group, args_group, turns, lines, vel, gas, pushed }
    }

    #[inline]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub(crate) fn newest_index(&self) -> usize {
        self.newest()
    }

    #[inline]
    pub(crate) fn texture_pair(&self, i: usize) -> (&wgpu::Texture, &wgpu::Texture) {
        (&self.gas[i], &self.vel[i])
    }

    #[must_use]
    pub fn room(&self) -> Room {
        self.room
    }

    #[must_use]
    pub fn time(&self) -> f32 {
        self.time
    }

    /// Puts the box somewhere else, its lowest corner at `origin`, with clean, still air. The next
    /// step does the clearing and takes no sources. Solids stay where they were in the box.
    pub fn move_to(&mut self, origin: Vec3) {
        self.room.origin = origin;
        self.forget = true;
    }

    /// What stands in the way. Replaces what stood there before; call it when a wall has gone.
    pub fn set_solids(&mut self, queue: &wgpu::Queue, solids: &[Solid]) {
        rasterize_solids(self.room, solids, &mut self.solid_bits);
        queue.write_buffer(&self.solid, 0, bytemuck::cast_slice(&self.solid_bits));
    }

    /// Takes over the engine's wind, with its gusts, whirls and blast fronts, until it is called
    /// again. Wind made by a fire inside this box ([`crate::draft`]) is left out: that fire is already
    /// in the gas. [`Air::blocks`] are not looked at, because the gas goes round its own walls.
    pub fn feel(&mut self, air: &Air) {
        let r = self.room;
        let high = r.origin + r.cells.as_vec3() * r.cell;
        let mid = (r.origin + high) * 0.5;
        let [x, z] = air.wind.velocity;
        // the push goes with the square of the speed
        let gust_sq = foreplay_ground::gust([mid.x, mid.z], air.wind.drift, air.wind.gusts, 0.0);
        let gust = if gust_sq.is_finite() { gust_sq.max(0.0).sqrt() } else { 0.0 };
        self.wind = Vec3::new(finite_or(x, 0.0) * gust, 0.0, finite_or(z, 0.0) * gust);
        let mut next = air.near(r.origin.to_array(), high.to_array(), usize::MAX);
        next.retain(|b| {
            let at = Vec3::from(b.at);
            b.front < crate::draft::OWN || at.cmplt(r.origin).any() || at.cmpgt(high).any()
        });
        next.truncate(MOST_BLOBS);
        if next != self.blobs {
            self.blobs = next;
            self.blobs_dirty = true;
        }
    }

    /// Moves the air on by `dt` seconds (at most about 1/30) and hands the work to the card.
    pub fn step(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, dt: f32, sources: &[Source], puffs: &[Puff]) {
        let dt = if dt.is_finite() { dt.clamp(0.0, MAX_DT) } else { 0.0 };
        let forget = std::mem::take(&mut self.forget);
        let (sources, puffs) = if forget { (&[][..], &[][..]) } else { (sources, puffs) };
        self.steps = self.steps.wrapping_add(1);
        self.time += dt;

        pack_sources(sources, &mut self.raw_sources);
        pack_puffs(puffs, &mut self.raw_puffs);
        let has_sources = !self.raw_sources.is_empty();
        let has_puffs = !self.raw_puffs.is_empty();

        // Fast path: a completely clean box with no incoming sources or puffs stays zero without
        // dispatching any compute passes or staging uniform buffers.
        if !forget && self.clean && !has_sources && !has_puffs {
            if self.lists_dirty {
                queue.write_buffer(&self.lists, 0, &[0; 8]);
                self.lists_dirty = false;
            }
            return;
        }
        if forget && self.clean {
            if self.lists_dirty {
                queue.write_buffer(&self.lists, 0, &[0; 8]);
                self.lists_dirty = false;
            }
            return;
        }
        if has_sources || has_puffs {
            self.clean = false;
            self.lists_dirty = false;
        }

        if has_sources {
            queue.write_buffer(&self.sources, 0, bytemuck::cast_slice(&self.raw_sources));
        }
        if self.blobs_dirty && !self.blobs.is_empty() {
            queue.write_buffer(&self.sources, (MOST_SOURCES * size_of::<RawSource>()) as u64, bytemuck::cast_slice(&self.blobs));
            self.blobs_dirty = false;
        }
        if has_puffs {
            queue.write_buffer(&self.puffs, 0, bytemuck::cast_slice(&self.raw_puffs));
            let one = Put { origin: self.room.origin.extend(self.room.cell * 2.0).to_array(), n: (self.room.cells / 2).extend(self.raw_puffs.len() as u32).to_array() };
            queue.write_buffer(&self.put, 0, bytemuck::bytes_of(&one));
        }

        let (r, a) = (self.room, self.nature);
        let w = finite_vec3(self.wind);
        let wind_height = finite_or(self.wind_height, 10.0).max(0.1);
        let flags = u32::from(r.floor) | u32::from(has_puffs) << 1 | u32::from(forget) << 2;
        let burn = [finite_nonneg(a.burn), finite_nonneg(a.soot), finite_nonneg(a.soot_burns), finite_or(a.heat, 0.0)];
        let cool = [finite_nonneg(a.glow_loss), finite_nonneg(a.mixing_loss), finite_or(a.gravity, 9.81), finite_nonneg(a.drag)];
        let stir = [finite_nonneg(a.swirl), finite_nonneg(a.stir), finite_or(a.stir_cells, 3.0).max(1.0), self.blobs.len() as f32];
        let origin = finite_vec3(r.origin).extend(finite_or(r.cell, 0.2).max(1e-4)).to_array();
        let n_step = r.cells.extend(self.steps).to_array();
        let param_size = size_of::<Params>();
        for (i, l) in self.levels.iter().enumerate() {
            let next_start = self.levels.get(i + 1).map_or(0, |l| l.start);
            for colour in 0..2u32 {
                let one = Params {
                    origin,
                    n: n_step,
                    wind: [w.x, wind_height, w.z, dt],
                    burn,
                    cool,
                    stir,
                    level: l.n.extend(l.start).to_array(),
                    more: [next_start, colour, self.raw_sources.len() as u32, flags],
                };
                let off = (i * 2 + colour as usize) * STRIDE as usize;
                self.params_staging[off..off + param_size].copy_from_slice(bytemuck::bytes_of(&one));
            }
        }
        queue.write_buffer(&self.params, 0, &self.params_staging);

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flame") });
        enc.clear_buffer(&self.lists, 0, Some(8));
        let turn = &self.turns[(self.steps as usize + 1) % 2];
        let other = &self.turns[self.steps as usize % 2];
        if has_puffs {
            enc.clear_buffer(&self.sums, 0, None);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("flame plan"), timestamp_writes: None });
            pass.set_bind_group(0, &self.put_group, &[]);
            if has_puffs {
                pass.set_pipeline(&self.lines.put);
                pass.set_bind_group(1, &self.args_group, &[]);
                pass.dispatch_workgroups((self.raw_puffs.len() as u32).div_ceil(64), 1, 1);
            }
            pass.set_bind_group(0, &self.common, &[0]);
            pass.set_bind_group(1, &turn.carry, &[]);
            pass.set_pipeline(&self.lines.plan);
            let b = (r.cells / BRICK).map_each(|v| v.div_ceil(4));
            pass.dispatch_workgroups(b.x, b.y, b.z);
            pass.set_pipeline(&self.lines.count);
            pass.set_bind_group(0, &self.put_group, &[]);
            pass.set_bind_group(1, &self.args_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("flame"), timestamp_writes: None });
        let bricks = |pass: &mut wgpu::ComputePass<'_>, line: &wgpu::ComputePipeline, maps: &wgpu::BindGroup, colour: u32, list: u64| {
            pass.set_pipeline(line);
            pass.set_bind_group(0, &self.common, &[colour * STRIDE as u32]);
            pass.set_bind_group(1, maps, &[]);
            pass.dispatch_workgroups_indirect(&self.args, list * 16);
        };
        let l = &self.lines;
        bricks(&mut pass, &l.wipe, &turn.wipe, 0, 1);
        bricks(&mut pass, &l.wipe, &other.wipe, 0, 1);
        if forget {
            // `plan` sets want=false and has=0 for every brick on a forget step, so lists[0] is
            // guaranteed zero: skip all advection, force, and dense multigrid passes.
            self.clean = true;
            self.lists_dirty = true;
        } else {
            bricks(&mut pass, &l.kinds0, &turn.carry, 0, 0);
            bricks(&mut pass, &l.carry, &turn.carry, 0, 0);
            bricks(&mut pass, &l.sharpen, &turn.sharpen, 0, 0);
            bricks(&mut pass, &l.spin, &turn.spin, 0, 0);
            bricks(&mut pass, &l.push, &turn.push, 0, 0);
            bricks(&mut pass, &l.diverge, &turn.project, 0, 0);
            for _ in 0..self.cycles.max(1) {
                for k in 0..4 {
                    bricks(&mut pass, &l.relax0, &turn.project, k % 2, 0);
                }
                self.coarse_levels(&mut |line, level, colour, n| {
                    pass_dense(&mut pass, line, &self.common, &turn.project, level, colour, n);
                });
                bricks(&mut pass, &l.refine0, &turn.project, 0, 0);
                for k in 0..4 {
                    bricks(&mut pass, &l.relax0, &turn.project, k % 2, 0);
                }
            }
            bricks(&mut pass, &l.project, &turn.project, 0, 0);
        }
        drop(pass);
        queue.submit([enc.finish()]);
    }

    /// Down to the coarsest level and back up to the second finest.
    fn coarse_levels(&self, run: &mut dyn FnMut(&wgpu::ComputePipeline, u32, u32, UVec3)) {
        let l = &self.lines;
        let last = self.levels.len() - 1;
        for i in 0..last {
            run(&l.hand_down, i as u32, 0, self.levels[i + 1].n);
            let rounds = if i + 1 == last { 16 } else { 4 };
            for k in 0..rounds {
                run(&l.relax, i as u32 + 1, k % 2, self.levels[i + 1].n);
            }
        }
        for i in (1..last).rev() {
            run(&l.refine, i as u32, 0, self.levels[i].n);
            for k in 0..4 {
                run(&l.relax, i as u32, k % 2, self.levels[i].n);
            }
        }
    }

    /// Which of the two textures holds the newest state.
    fn newest(&self) -> usize {
        self.steps as usize % 2
    }

    /// The gas as [`foreplay_veil::Veil`] draws it. Ask again after every step.
    #[must_use]
    pub fn volume(&self) -> Volume<'_> {
        let i = self.newest();
        Volume { origin: self.room.origin, cell: self.room.cell, cells: self.room.cells, gas: &self.gas[i], velocity: &self.vel[i], wind: self.wind, wind_height: self.wind_height, time: self.time }
    }

    /// Bricks of 512 cells at work, and pressure and divergence buffers, for checks and tuning.
    #[must_use]
    pub fn buffers(&self) -> Inside<'_> {
        Inside { lists: &self.lists, bricks: &self.bricks, pressure: &self.pressure, divergence: &self.rhs, kind: &self.kind, before: &self.pushed }
    }
}

/// The solver's own buffers, for tests.
#[derive(Clone, Copy, Debug)]
pub struct Inside<'a> {
    /// First number: bricks at work in the last step.
    pub lists: &'a wgpu::Buffer,
    pub bricks: &'a wgpu::Buffer,
    pub pressure: &'a wgpu::Buffer,
    /// What had to be taken out of the velocity, times the cell size.
    pub divergence: &'a wgpu::Buffer,
    pub kind: &'a wgpu::Buffer,
    /// Velocity before the pressure was applied.
    pub before: &'a wgpu::Texture,
}

fn pass_dense(pass: &mut wgpu::ComputePass<'_>, line: &wgpu::ComputePipeline, common: &wgpu::BindGroup, maps: &wgpu::BindGroup, level: u32, colour: u32, n: UVec3) {
    pass.set_pipeline(line);
    pass.set_bind_group(0, common, &[(level * 2 + colour) * STRIDE as u32]);
    pass.set_bind_group(1, maps, &[]);
    let w = n.map_each(|v| v.div_ceil(4));
    pass.dispatch_workgroups(w.x, w.y, w.z);
}
