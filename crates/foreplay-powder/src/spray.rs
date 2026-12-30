// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Snow in the air. What the skis throw up breaks into lumps, crumbs and dust. Lumps fly like thrown
//! snowballs. Dust would stop within a hand's breadth in still air, but there is so much of it that it
//! takes the air along: [`Air`] is that wind, which goes on, spreads and dies down, and carries the cloud.
//!
//! How much is lump and how much is dust follows from the snow: [`Stuff::snow`] has the measured size law
//! and strength for its density and cold. The big pieces are [`Lump`]s, which bounce off each other, roll
//! down the hill and stay lying ([`Pile`]).

use crate::ski::Skier;
use foreplay_lattice::pile::{Habit, Pile, Plane, Stone};
use foreplay_lattice::shatter::Stuff;
use foreplay_lattice::util::{V3, v3};
use foreplay_motion::tumble::Hit;
use foreplay_snow::cover::Fall;
use bevy_math::{IVec3, Quat, Vec3};

/// Density of a lump of fresh snow that has been thrown, and of the bits that dust is made of, kg/m3.
pub const LUMP: f32 = 120.0;
/// Smaller than this it is dust: seen as a cloud, not one by one.
pub const DUST: f32 = 0.0025;

/// From this size on, in metres, a piece is a [`Lump`].
pub const ROLLS: f32 = 0.012;
/// Crystals of fallen snow and bits of them, metres: finer than the smallest it does not break.
const GRAIN: (f32, f32) = (0.0003, 0.0012);

/// A big piece, with a shape and a place of its own for as long as it exists.
#[derive(Clone, Copy, Debug)]
pub struct Lump {
    /// Always the same number: its shape comes from it.
    pub id: u32,
    pub at: Vec3,
    pub velocity: Vec3,
    pub turn: Quat,
    /// Metres across, and kg/m3.
    pub size: f32,
    pub rho: f32,
    spin: Vec3,
    still: f32,
}

impl Lump {
    #[must_use]
    pub fn mass(&self) -> f32 {
        self.rho * std::f32::consts::FRAC_PI_6 * self.size.powi(3)
    }

    /// Snow that has been packed comes apart in slabs, fresh snow in balls: how thick it is for its width.
    #[must_use]
    pub fn thick(&self) -> f32 {
        1.0 - 0.45 * ((self.rho - 180.0) / 150.0).clamp(0.0, 1.0)
    }
}

/// What a blow makes of snow.
struct Break {
    stuff: Stuff,
    rho: f32,
    hard: f32,
    /// kg that break off at once.
    kg: f32,
}

impl Break {
    /// Snow of a density, hit at a speed, in blocks of about `wide` metres. It needs as much pressure as it is
    /// strong; the snow's own inertia gives rho v2.
    fn new(rho: f32, celsius: f32, fast: f32, wide: f32) -> Self {
        let stuff = Stuff::snow(rho, celsius, 0.0);
        Self { stuff, rho, hard: fast * (rho / stuff.strength.max(1.0)).sqrt(), kg: rho * wide.powi(3) }
    }

    /// Metres across, of a piece picked by weight, and what it weighs.
    fn piece(&self, u: f32, other: f32) -> (f32, f32) {
        let kg = self.kg * self.stuff.pick(self.hard, u);
        let size = (kg / (self.rho * std::f32::consts::FRAC_PI_6)).cbrt();
        if size < GRAIN.1 {
            let size = GRAIN.0 * (GRAIN.1 / GRAIN.0).powf(other);
            return (size, LUMP * std::f32::consts::FRAC_PI_6 * size.powi(3));
        }
        (size, kg)
    }
}

/// A crumb, or a puff of many smaller bits of one size.
#[derive(Clone, Copy, Debug)]
pub struct Clump {
    pub at: Vec3,
    pub velocity: Vec3,
    /// Metres across, each bit of it.
    pub size: f32,
    /// kg, all together.
    pub mass: f32,
}

impl Clump {
    /// How much light it stops, as the shadow of all its bits, m2.
    #[must_use]
    pub fn shadow(&self) -> f32 {
        if !self.size.is_finite() || self.size <= 0.0 || !self.mass.is_finite() || self.mass <= 0.0 {
            return 0.0;
        }
        let s = 1.5 * self.mass / (LUMP * self.size);
        if s.is_finite() { s } else { 0.0 }
    }
}

const EMPTY_IDX: u32 = u32::MAX;
const BRICK_VOL: usize = 64;
const NOT_X0: u64 = 0xEEEE_EEEE_EEEE_EEEE;
const NOT_X3: u64 = 0x7777_7777_7777_7777;
const NOT_Y0: u64 = 0xFFF0_FFF0_FFF0_FFF0;
const NOT_Y3: u64 = 0x0FFF_0FFF_0FFF_0FFF;
const FACE_NX: u64 = 0x1111_1111_1111_1111;
const FACE_PX: u64 = 0x8888_8888_8888_8888;
const FACE_NY: u64 = 0x000F_000F_000F_000F;
const FACE_PY: u64 = 0xF000_F000_F000_F000;
const FACE_NZ: u64 = 0x0000_0000_0000_FFFF;
const FACE_PZ: u64 = 0xFFFF_0000_0000_0000;
/// Maximum brick coordinate magnitude allowed in the local padded-slab fast path.
const SLAB_COORD_LIMIT: i32 = 1 << 20;

#[inline]
fn hash_brick(c: [i32; 3]) -> usize {
    let h = (c[0] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (c[1] as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (c[2] as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    (h ^ (h >> 30)) as usize
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    key: [i32; 3],
    idx: u32,
}

impl Slot {
    const EMPTY: Self = Self { key: [0; 3], idx: EMPTY_IDX };
}

/// Reusable power-of-two open-addressed brick directory (zero per-step allocations in steady state).
#[derive(Clone, Debug, Default)]
struct BrickMap {
    slots: Vec<Slot>,
    mask: usize,
    len: usize,
}

impl BrickMap {
    #[inline]
    fn clear(&mut self) {
        if self.len != 0 {
            self.slots.fill(Slot::EMPTY);
            self.len = 0;
        }
    }

    fn grow(&mut self, min_cap: usize) {
        let cap = min_cap.max(16).next_power_of_two();
        let new_cap = if self.slots.is_empty() { cap } else { (self.slots.len() * 2).max(cap) };
        let mut slots = vec![Slot::EMPTY; new_cap];
        let mask = new_cap - 1;
        for s in &self.slots {
            if s.idx != EMPTY_IDX {
                let mut p = hash_brick(s.key) & mask;
                while slots[p].idx != EMPTY_IDX {
                    p = (p + 1) & mask;
                }
                slots[p] = *s;
            }
        }
        self.slots = slots;
        self.mask = mask;
    }

    #[inline]
    fn get(&self, key: [i32; 3]) -> u32 {
        if self.len == 0 {
            return EMPTY_IDX;
        }
        let mut p = hash_brick(key) & self.mask;
        loop {
            let s = self.slots[p];
            if s.idx == EMPTY_IDX {
                return EMPTY_IDX;
            }
            if s.key == key {
                return s.idx;
            }
            p = (p + 1) & self.mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: [i32; 3], idx: u32) {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow((self.len + 1) * 2);
        }
        let mut p = hash_brick(key) & self.mask;
        loop {
            let s = self.slots[p];
            if s.idx == EMPTY_IDX {
                self.slots[p] = Slot { key, idx };
                self.len += 1;
                return;
            }
            if s.key == key {
                self.slots[p].idx = idx;
                return;
            }
            p = (p + 1) & self.mask;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct AirBrick {
    mask: u64,
    v: [Vec3; BRICK_VOL],
}

impl Default for AirBrick {
    fn default() -> Self {
        Self { mask: 0, v: [Vec3::ZERO; BRICK_VOL] }
    }
}

#[derive(Clone, Copy, Debug)]
struct SnowBrick {
    mask: u64,
    kg: [f32; BRICK_VOL],
    mom: [Vec3; BRICK_VOL],
}

impl Default for SnowBrick {
    fn default() -> Self {
        Self { mask: 0, kg: [0.0; BRICK_VOL], mom: [Vec3::ZERO; BRICK_VOL] }
    }
}

/// Maximum brick bounding-box volume backed by the flat 3D `DenseIndex` fast path (32 KiB).
const MAX_DENSE_BRICKS: usize = 8192;

#[derive(Clone, Debug, Default)]
struct DenseIndex {
    origin: [i32; 3],
    dims: [i32; 3],
    sx: usize,
    sy: usize,
    sxy: usize,
    slots: Vec<u32>,
}

impl DenseIndex {
    #[inline]
    fn clear(&mut self) {
        self.dims = [0; 3];
    }

    #[inline]
    fn get(&self, bc: [i32; 3]) -> Option<u32> {
        let rx = bc[0].wrapping_sub(self.origin[0]);
        let ry = bc[1].wrapping_sub(self.origin[1]);
        let rz = bc[2].wrapping_sub(self.origin[2]);
        if (rx as u32) < (self.dims[0] as u32) && (ry as u32) < (self.dims[1] as u32) && (rz as u32) < (self.dims[2] as u32) {
            Some(self.slots[rz as usize * self.sxy + ry as usize * self.sx + rx as usize])
        } else {
            None
        }
    }

    #[inline]
    fn set_if_in_bounds(&mut self, bc: [i32; 3], idx: u32) -> bool {
        let rx = bc[0].wrapping_sub(self.origin[0]);
        let ry = bc[1].wrapping_sub(self.origin[1]);
        let rz = bc[2].wrapping_sub(self.origin[2]);
        if (rx as u32) < (self.dims[0] as u32) && (ry as u32) < (self.dims[1] as u32) && (rz as u32) < (self.dims[2] as u32) {
            self.slots[rz as usize * self.sxy + ry as usize * self.sx + rx as usize] = idx;
            true
        } else {
            false
        }
    }

    fn rebuild(&mut self, coords: &[[i32; 3]]) {
        if coords.is_empty() {
            self.dims = [0; 3];
            return;
        }
        let mut lo = coords[0];
        let mut hi = coords[0];
        for &c in &coords[1..] {
            lo = [lo[0].min(c[0]), lo[1].min(c[1]), lo[2].min(c[2])];
            hi = [hi[0].max(c[0]), hi[1].max(c[1]), hi[2].max(c[2])];
        }
        let dx = (i64::from(hi[0]) - i64::from(lo[0]) + 1) as usize;
        let dy = (i64::from(hi[1]) - i64::from(lo[1]) + 1) as usize;
        let dz = (i64::from(hi[2]) - i64::from(lo[2]) + 1) as usize;
        let vol = dx.saturating_mul(dy).saturating_mul(dz);
        if vol == 0 || vol > MAX_DENSE_BRICKS {
            self.dims = [0; 3];
            return;
        }
        if self.slots.len() < vol {
            self.slots.resize(vol, EMPTY_IDX);
        }
        self.slots[..vol].fill(EMPTY_IDX);
        self.origin = lo;
        self.dims = [dx as i32, dy as i32, dz as i32];
        self.sx = dx;
        self.sy = dy;
        self.sxy = dx * dy;
        for (i, &c) in coords.iter().enumerate() {
            let off = (c[2] - lo[2]) as usize * self.sxy + (c[1] - lo[1]) as usize * self.sx + (c[0] - lo[0]) as usize;
            self.slots[off] = i as u32;
        }
    }
}

/// Reusable sparse 4x4x4-brick accumulator for per-step snow mass and momentum transfer.
#[derive(Clone, Debug, Default)]
struct SnowGrid {
    bricks: Vec<SnowBrick>,
    coords: Vec<[i32; 3]>,
    map: BrickMap,
    dense: DenseIndex,
}

impl SnowGrid {
    #[inline]
    fn is_empty(&self) -> bool {
        self.coords.is_empty()
    }

    #[inline]
    fn brick_idx(&self, bc: [i32; 3]) -> u32 {
        match self.dense.get(bc) {
            Some(idx) => idx,
            None => self.map.get(bc),
        }
    }

    fn clear(&mut self) {
        for b in self.bricks.iter_mut().take(self.coords.len()) {
            let mut m = b.mask;
            if m.count_ones() > 24 {
                b.kg = [0.0; BRICK_VOL];
                b.mom = [Vec3::ZERO; BRICK_VOL];
            } else {
                while m != 0 {
                    let li = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b.kg[li] = 0.0;
                    b.mom[li] = Vec3::ZERO;
                }
            }
            b.mask = 0;
        }
        self.coords.clear();
        self.map.clear();
        self.dense.clear();
    }

    #[inline]
    fn get_or_alloc(&mut self, bc: [i32; 3]) -> usize {
        let idx = self.map.get(bc);
        if idx != EMPTY_IDX {
            return idx as usize;
        }
        let next = self.coords.len();
        if next == self.bricks.len() {
            self.bricks.push(SnowBrick::default());
        }
        self.coords.push(bc);
        self.map.insert(bc, next as u32);
        if self.dense.dims[0] != 0 && !self.dense.set_if_in_bounds(bc, next as u32) {
            self.dense.clear();
        }
        next
    }

    #[inline]
    fn add(&mut self, c: [i32; 3], kg: f32, mom: Vec3) {
        let bc = [c[0] >> 2, c[1] >> 2, c[2] >> 2];
        let li = ((c[0] & 3) | ((c[1] & 3) << 2) | ((c[2] & 3) << 4)) as usize;
        let bi = self.get_or_alloc(bc);
        let b = &mut self.bricks[bi];
        b.kg[li] += kg;
        b.mom[li] += mom;
        b.mask |= 1u64 << li;
    }
}

#[derive(Debug, Default)]
struct StepWork {
    eval_coords: Vec<[i32; 3]>,
    eval_masks: Vec<u64>,
    eval_map: BrickMap,
    eval_dense: DenseIndex,
}

impl StepWork {
    fn clear(&mut self) {
        self.eval_coords.clear();
        self.eval_masks.clear();
        self.eval_map.clear();
        self.eval_dense.clear();
    }

    fn init_dense(&mut self, origin: [i32; 3], dims: [i32; 3]) {
        let (dx, dy, dz) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
        let vol = dx * dy * dz;
        if self.eval_dense.slots.len() < vol {
            self.eval_dense.slots.resize(vol, EMPTY_IDX);
        }
        self.eval_dense.slots[..vol].fill(EMPTY_IDX);
        self.eval_dense.origin = origin;
        self.eval_dense.dims = dims;
        self.eval_dense.sx = dx;
        self.eval_dense.sy = dy;
        self.eval_dense.sxy = dx * dy;
    }

    #[inline]
    fn add_spill(&mut self, bc: [i32; 3], mask: u64) {
        if mask == 0 {
            return;
        }
        if self.eval_dense.dims[0] != 0 {
            let rx = (bc[0] - self.eval_dense.origin[0]) as usize;
            let ry = (bc[1] - self.eval_dense.origin[1]) as usize;
            let rz = (bc[2] - self.eval_dense.origin[2]) as usize;
            let off = rz * self.eval_dense.sxy + ry * self.eval_dense.sx + rx;
            let idx = self.eval_dense.slots[off];
            if idx != EMPTY_IDX {
                self.eval_masks[idx as usize] |= mask;
            } else {
                let next = self.eval_coords.len();
                self.eval_coords.push(bc);
                self.eval_masks.push(mask);
                self.eval_dense.slots[off] = next as u32;
            }
            return;
        }
        let idx = self.eval_map.get(bc);
        if idx != EMPTY_IDX {
            self.eval_masks[idx as usize] |= mask;
        } else {
            let next = self.eval_coords.len();
            self.eval_coords.push(bc);
            self.eval_masks.push(mask);
            self.eval_map.insert(bc, next as u32);
        }
    }
}

/// The air that the snow moves, in cells stored as sparse 4x4x4 bricks.
#[derive(Clone, Debug, Default)]
pub struct Air {
    bricks: Vec<AirBrick>,
    coords: Vec<[i32; 3]>,
    map: BrickMap,
    dense: DenseIndex,
}

impl Air {
    pub const CELL: f32 = 0.25;
    const RHO: f32 = 1.1;

    fn cell(p: Vec3) -> [i32; 3] {
        (p / Self::CELL).floor().as_ivec3().to_array()
    }

    #[inline]
    fn brick_idx(&self, bc: [i32; 3]) -> u32 {
        match self.dense.get(bc) {
            Some(idx) => idx,
            None => self.map.get(bc),
        }
    }

    #[inline]
    fn get(&self, c: [i32; 3]) -> Vec3 {
        let bc = [c[0] >> 2, c[1] >> 2, c[2] >> 2];
        let bi = self.brick_idx(bc);
        if bi == EMPTY_IDX {
            return Vec3::ZERO;
        }
        let li = ((c[0] & 3) | ((c[1] & 3) << 2) | ((c[2] & 3) << 4)) as usize;
        self.bricks[bi as usize].v[li]
    }

    #[inline]
    fn get_or_alloc(&mut self, bc: [i32; 3]) -> usize {
        let idx = self.brick_idx(bc);
        if idx != EMPTY_IDX {
            return idx as usize;
        }
        let next = self.coords.len();
        if next == self.bricks.len() {
            self.bricks.push(AirBrick::default());
        }
        self.coords.push(bc);
        self.map.insert(bc, next as u32);
        if self.dense.dims[0] != 0 && !self.dense.set_if_in_bounds(bc, next as u32) {
            self.dense.clear();
        }
        next
    }

    #[inline]
    fn set_cell(&mut self, c: [i32; 3], v: Vec3) {
        if !v.is_finite() {
            return;
        }
        let bc = [c[0] >> 2, c[1] >> 2, c[2] >> 2];
        let li = ((c[0] & 3) | ((c[1] & 3) << 2) | ((c[2] & 3) << 4)) as usize;
        let bi = self.get_or_alloc(bc);
        let b = &mut self.bricks[bi];
        b.v[li] = v;
        b.mask |= 1u64 << li;
    }

    fn clear(&mut self) {
        for b in self.bricks.iter_mut().take(self.coords.len()) {
            let mut m = b.mask;
            if m.count_ones() > 24 {
                b.v = [Vec3::ZERO; BRICK_VOL];
            } else {
                while m != 0 {
                    let li = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b.v[li] = Vec3::ZERO;
                }
            }
            b.mask = 0;
        }
        self.coords.clear();
        self.map.clear();
        self.dense.clear();
    }

    #[cfg(test)]
    fn cell_count(&self) -> usize {
        self.bricks.iter().take(self.coords.len()).map(|b| b.mask.count_ones() as usize).sum()
    }

    #[cfg(test)]
    fn sum_all(&self) -> Vec3 {
        let mut s = Vec3::ZERO;
        for b in self.bricks.iter().take(self.coords.len()) {
            let mut m = b.mask;
            while m != 0 {
                let li = m.trailing_zeros() as usize;
                m &= m - 1;
                s += b.v[li];
            }
        }
        s
    }

    #[must_use]
    pub fn at(&self, p: Vec3) -> Vec3 {
        if self.coords.is_empty() || !p.is_finite() {
            return Vec3::ZERO;
        }
        let q = p / Self::CELL - 0.5;
        let f = q.floor();
        let (i, w) = (f.as_ivec3(), q - f);
        if i.x < i32::MAX && i.y < i32::MAX && i.z < i32::MAX {
            let b0 = [i.x >> 2, i.y >> 2, i.z >> 2];
            let b1 = [(i.x + 1) >> 2, (i.y + 1) >> 2, (i.z + 1) >> 2];
            if b0 == b1 {
                let bi = self.brick_idx(b0);
                if bi == EMPTY_IDX {
                    return Vec3::ZERO;
                }
                let v = &self.bricks[bi as usize].v;
                let base = ((i.x & 3) | ((i.y & 3) << 2) | ((i.z & 3) << 4)) as usize;
                let (wx0, wx1) = (1.0 - w.x, w.x);
                let (wy0, wy1) = (1.0 - w.y, w.y);
                let (wz0, wz1) = (1.0 - w.z, w.z);
                return v[base] * (wx0 * wy0 * wz0)
                    + v[base + 1] * (wx1 * wy0 * wz0)
                    + v[base + 4] * (wx0 * wy1 * wz0)
                    + v[base + 5] * (wx1 * wy1 * wz0)
                    + v[base + 16] * (wx0 * wy0 * wz1)
                    + v[base + 17] * (wx1 * wy0 * wz1)
                    + v[base + 20] * (wx0 * wy1 * wz1)
                    + v[base + 21] * (wx1 * wy1 * wz1);
            }
        }
        self.at_slow(i, w)
    }

    fn at_slow(&self, i: IVec3, w: Vec3) -> Vec3 {
        let bx = [i.x >> 2, i.x.saturating_add(1) >> 2];
        let by = [i.y >> 2, i.y.saturating_add(1) >> 2];
        let bz = [i.z >> 2, i.z.saturating_add(1) >> 2];
        let lx = [(i.x & 3) as usize, (i.x.saturating_add(1) & 3) as usize];
        let ly = [((i.y & 3) as usize) << 2, ((i.y.saturating_add(1) & 3) as usize) << 2];
        let lz = [((i.z & 3) as usize) << 4, ((i.z.saturating_add(1) & 3) as usize) << 4];
        let (wx0, wx1) = (1.0 - w.x, w.x);
        let (wy0, wy1) = (1.0 - w.y, w.y);
        let (wz0, wz1) = (1.0 - w.z, w.z);
        let wx = [wx0, wx1];
        let wy = [wy0, wy1];
        let wz = [wz0, wz1];
        let mut sum = Vec3::ZERO;
        let dz_cnt = 1 + usize::from(bz[0] != bz[1]);
        let dy_cnt = 1 + usize::from(by[0] != by[1]);
        let dx_cnt = 1 + usize::from(bx[0] != bx[1]);
        for cz in 0..dz_cnt {
            for cy in 0..dy_cnt {
                for cx in 0..dx_cnt {
                    let bi = self.brick_idx([bx[cx], by[cy], bz[cz]]);
                    if bi == EMPTY_IDX {
                        continue;
                    }
                    let v = &self.bricks[bi as usize].v;
                    let sz_end = if dz_cnt == 1 { 2 } else { cz + 1 };
                    let sy_end = if dy_cnt == 1 { 2 } else { cy + 1 };
                    let sx_end = if dx_cnt == 1 { 2 } else { cx + 1 };
                    for oz in cz..sz_end {
                        for oy in cy..sy_end {
                            for ox in cx..sx_end {
                                sum += v[lx[ox] | ly[oy] | lz[oz]] * (wx[ox] * wy[oy] * wz[oz]);
                            }
                        }
                    }
                }
            }
        }
        sum
    }

    /// Between the cells around a place, each weighted by `own + snow_kg`: dust in a jet goes with the jet,
    /// not with the still air beside it.
    fn around_snow(&self, p: Vec3, snow: &SnowGrid, own: f32) -> Vec3 {
        if self.coords.is_empty() || !p.is_finite() {
            return Vec3::ZERO;
        }
        let q = p / Self::CELL - 0.5;
        let f = q.floor();
        let (i, w) = (f.as_ivec3(), q - f);
        if i.x < i32::MAX && i.y < i32::MAX && i.z < i32::MAX {
            let b0 = [i.x >> 2, i.y >> 2, i.z >> 2];
            let b1 = [(i.x + 1) >> 2, (i.y + 1) >> 2, (i.z + 1) >> 2];
            if b0 == b1 {
                let ai = self.brick_idx(b0);
                if ai == EMPTY_IDX {
                    return Vec3::ZERO;
                }
                let v = &self.bricks[ai as usize].v;
                let base = ((i.x & 3) | ((i.y & 3) << 2) | ((i.z & 3) << 4)) as usize;
                let (wx0, wx1) = (1.0 - w.x, w.x);
                let (wy0, wy1) = (1.0 - w.y, w.y);
                let (wz0, wz1) = (1.0 - w.z, w.z);
                let si = if snow.is_empty() { EMPTY_IDX } else { snow.brick_idx(b0) };
                if si == EMPTY_IDX {
                    return v[base] * (wx0 * wy0 * wz0)
                        + v[base + 1] * (wx1 * wy0 * wz0)
                        + v[base + 4] * (wx0 * wy1 * wz0)
                        + v[base + 5] * (wx1 * wy1 * wz0)
                        + v[base + 16] * (wx0 * wy0 * wz1)
                        + v[base + 17] * (wx1 * wy0 * wz1)
                        + v[base + 20] * (wx0 * wy1 * wz1)
                        + v[base + 21] * (wx1 * wy1 * wz1);
                }
                let kg = &snow.bricks[si as usize].kg;
                let s0 = (wx0 * wy0 * wz0) * (own + kg[base]);
                let s1 = (wx1 * wy0 * wz0) * (own + kg[base + 1]);
                let s2 = (wx0 * wy1 * wz0) * (own + kg[base + 4]);
                let s3 = (wx1 * wy1 * wz0) * (own + kg[base + 5]);
                let s4 = (wx0 * wy0 * wz1) * (own + kg[base + 16]);
                let s5 = (wx1 * wy0 * wz1) * (own + kg[base + 17]);
                let s6 = (wx0 * wy1 * wz1) * (own + kg[base + 20]);
                let s7 = (wx1 * wy1 * wz1) * (own + kg[base + 21]);
                let all = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
                let sum = v[base] * s0
                    + v[base + 1] * s1
                    + v[base + 4] * s2
                    + v[base + 5] * s3
                    + v[base + 16] * s4
                    + v[base + 17] * s5
                    + v[base + 20] * s6
                    + v[base + 21] * s7;
                return sum / all.max(1e-9);
            }
        }
        let bx = [i.x >> 2, i.x.saturating_add(1) >> 2];
        let by = [i.y >> 2, i.y.saturating_add(1) >> 2];
        let bz = [i.z >> 2, i.z.saturating_add(1) >> 2];
        let lx = [(i.x & 3) as usize, (i.x.saturating_add(1) & 3) as usize];
        let ly = [((i.y & 3) as usize) << 2, ((i.y.saturating_add(1) & 3) as usize) << 2];
        let lz = [((i.z & 3) as usize) << 4, ((i.z.saturating_add(1) & 3) as usize) << 4];
        let wx = [1.0 - w.x, w.x];
        let wy = [1.0 - w.y, w.y];
        let wz = [1.0 - w.z, w.z];
        let has_snow = !snow.is_empty();
        let (mut sum, mut all) = (Vec3::ZERO, 0.0);
        let dz_cnt = 1 + usize::from(bz[0] != bz[1]);
        let dy_cnt = 1 + usize::from(by[0] != by[1]);
        let dx_cnt = 1 + usize::from(bx[0] != bx[1]);
        for cz in 0..dz_cnt {
            for cy in 0..dy_cnt {
                for cx in 0..dx_cnt {
                    let bc = [bx[cx], by[cy], bz[cz]];
                    let ai = self.brick_idx(bc);
                    let si = if has_snow { snow.brick_idx(bc) } else { EMPTY_IDX };
                    let sz_end = if dz_cnt == 1 { 2 } else { cz + 1 };
                    let sy_end = if dy_cnt == 1 { 2 } else { cy + 1 };
                    let sx_end = if dx_cnt == 1 { 2 } else { cx + 1 };
                    for oz in cz..sz_end {
                        for oy in cy..sy_end {
                            for ox in cx..sx_end {
                                let li = lx[ox] | ly[oy] | lz[oz];
                                let w_snow = if si != EMPTY_IDX { snow.bricks[si as usize].kg[li] } else { 0.0 };
                                let share = (wx[ox] * wy[oy] * wz[oz]) * (own + w_snow);
                                all += share;
                                if ai != EMPTY_IDX {
                                    sum += self.bricks[ai as usize].v[li] * share;
                                }
                            }
                        }
                    }
                }
            }
        }
        sum / all.max(1e-9)
    }

    /// What the snow in each cell weighs (kg) and carries (kg m/s) becomes one with the air there. A cell
    /// of air weighs 17 g; full of dust it is ten times as heavy, goes on as far and falls as fast.
    fn load(&mut self, dt: f32, snow: &SnowGrid) {
        if !dt.is_finite() || dt <= 0.0 || snow.is_empty() {
            return;
        }
        let own = Self::RHO * Self::CELL.powi(3);
        for bi in 0..snow.coords.len() {
            let bc = snow.coords[bi];
            let sb = &snow.bricks[bi];
            let mut m = sb.mask;
            if m == 0 {
                continue;
            }
            let ab_idx = self.get_or_alloc(bc);
            let ab = &mut self.bricks[ab_idx];
            while m != 0 {
                let li = m.trailing_zeros() as usize;
                m &= m - 1;
                let kg = sb.kg[li];
                let p = sb.mom[li];
                if !kg.is_finite() || kg <= 0.0 || !p.is_finite() {
                    continue;
                }
                let total = own + kg;
                if !total.is_finite() || total <= 0.0 {
                    continue;
                }
                let v = (ab.v[li] * own + p) / total - Vec3::Y * (9.81 * dt * kg / total);
                if v.is_finite() {
                    ab.v[li] = v;
                    ab.mask |= 1u64 << li;
                }
            }
        }
    }

    /// Populate the 1-cell-padded 6x6x6 slab around brick `bc` from active neighbor bricks.
    #[inline]
    fn fill_slab(&self, bc: [i32; 3], core_idx: usize, slab: &mut [Vec3; 216]) {
        slab.fill(Vec3::ZERO);
        let core = &self.bricks[core_idx].v;
        for z in 0..4usize {
            for y in 0..4usize {
                let dst = (z + 1) * 36 + (y + 1) * 6 + 1;
                let src = z * 16 + y * 4;
                slab[dst..dst + 4].copy_from_slice(&core[src..src + 4]);
            }
        }
        // Populate 26 neighbor borders; empty neighbors are skipped in one branch.
        for oz in -1i32..=1 {
            let (sz_start, sz_len, lz_base) = match oz {
                -1 => (0usize, 1usize, 3usize),
                0 => (1, 4, 0),
                _ => (5, 1, 0),
            };
            for oy in -1i32..=1 {
                let (sy_start, sy_len, ly_base) = match oy {
                    -1 => (0usize, 1usize, 3usize),
                    0 => (1, 4, 0),
                    _ => (5, 1, 0),
                };
                for ox in -1i32..=1 {
                    if ox == 0 && oy == 0 && oz == 0 {
                        continue;
                    }
                    let nb = self.brick_idx([bc[0] + ox, bc[1] + oy, bc[2] + oz]);
                    if nb == EMPTY_IDX {
                        continue;
                    }
                    let (sx_start, sx_len, lx_base) = match ox {
                        -1 => (0usize, 1usize, 3usize),
                        0 => (1, 4, 0),
                        _ => (5, 1, 0),
                    };
                    let nv = &self.bricks[nb as usize].v;
                    for dz in 0..sz_len {
                        let dst_z = (sz_start + dz) * 36;
                        let src_z = (lz_base + dz) * 16;
                        for dy in 0..sy_len {
                            let dst = dst_z + (sy_start + dy) * 6 + sx_start;
                            let src = src_z + (ly_base + dy) * 4 + lx_base;
                            slab[dst..dst + sx_len].copy_from_slice(&nv[src..src + sx_len]);
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn sample_slab(slab: &[Vec3; 216], rx: i32, ry: i32, rz: i32, w: Vec3) -> Vec3 {
        let o = (rz + 1) as usize * 36 + (ry + 1) as usize * 6 + (rx + 1) as usize;
        let (wx0, wx1) = (1.0 - w.x, w.x);
        let (wy0, wy1) = (1.0 - w.y, w.y);
        let (wz0, wz1) = (1.0 - w.z, w.z);
        slab[o] * (wx0 * wy0 * wz0)
            + slab[o + 1] * (wx1 * wy0 * wz0)
            + slab[o + 6] * (wx0 * wy1 * wz0)
            + slab[o + 7] * (wx1 * wy1 * wz0)
            + slab[o + 36] * (wx0 * wy0 * wz1)
            + slab[o + 37] * (wx1 * wy0 * wz1)
            + slab[o + 42] * (wx0 * wy1 * wz1)
            + slab[o + 43] * (wx1 * wy1 * wz1)
    }

    /// The air goes on where it was going, drags its neighbours along and tires.
    #[cfg(test)]
    fn step(&mut self, dt: f32, snow: &SnowGrid) {
        let mut next = Air::default();
        let mut work = StepWork::default();
        self.step_into(dt, snow, &mut next, &mut work);
    }

    /// Double-buffered sparse-brick step reusing `next` and `work` with zero steady-state allocations.
    fn step_into(&mut self, dt: f32, snow: &SnowGrid, next: &mut Air, work: &mut StepWork) {
        if !dt.is_finite() || !(dt > 0.0) {
            return;
        }
        next.clear();
        let core_count = self.coords.len();
        if core_count == 0 {
            return;
        }
        work.clear();
        let est = core_count * 3;
        if work.eval_coords.capacity() < est {
            work.eval_coords.reserve(est - work.eval_coords.capacity());
            work.eval_masks.reserve(est - work.eval_masks.capacity());
        }

        // Compute brick bounding box; when compact, use a flat 3D eval table instead of hashing.
        let mut lo = self.coords[0];
        let mut hi = self.coords[0];
        for &c in &self.coords[1..] {
            lo = [lo[0].min(c[0]), lo[1].min(c[1]), lo[2].min(c[2])];
            hi = [hi[0].max(c[0]), hi[1].max(c[1]), hi[2].max(c[2])];
        }
        let exp_lo = [lo[0].saturating_sub(1), lo[1].saturating_sub(1), lo[2].saturating_sub(1)];
        let exp_hi = [hi[0].saturating_add(1), hi[1].saturating_add(1), hi[2].saturating_add(1)];
        let dx = (i64::from(exp_hi[0]) - i64::from(exp_lo[0]) + 1) as u64;
        let dy = (i64::from(exp_hi[1]) - i64::from(exp_lo[1]) + 1) as u64;
        let dz = (i64::from(exp_hi[2]) - i64::from(exp_lo[2]) + 1) as u64;
        let vol = dx.saturating_mul(dy).saturating_mul(dz);
        let use_dense = vol > 0 && vol <= MAX_DENSE_BRICKS as u64;
        if use_dense {
            work.init_dense(exp_lo, [dx as i32, dy as i32, dz as i32]);
            if self.dense.dims[0] == 0 {
                self.dense.rebuild(&self.coords);
            }
        } else if work.eval_map.slots.len() < est * 2 {
            work.eval_map.grow(est * 2);
        }

        // First push every occupied brick in deterministic order with its intra-brick dilation.
        for bi in 0..core_count {
            let bc = self.coords[bi];
            let m = self.bricks[bi].mask;
            let intra = m
                | ((m & NOT_X0) >> 1)
                | ((m & NOT_X3) << 1)
                | ((m & NOT_Y0) >> 4)
                | ((m & NOT_Y3) << 4)
                | (m >> 16)
                | (m << 16);
            work.eval_coords.push(bc);
            work.eval_masks.push(intra);
            if use_dense {
                let off = (bc[2] - exp_lo[2]) as usize * work.eval_dense.sxy
                    + (bc[1] - exp_lo[1]) as usize * work.eval_dense.sx
                    + (bc[0] - exp_lo[0]) as usize;
                work.eval_dense.slots[off] = bi as u32;
            } else {
                work.eval_map.insert(bc, bi as u32);
            }
        }

        // Next dilate the 6 boundary faces into neighbor bricks using single-cycle bit shifts.
        for bi in 0..core_count {
            let bc = self.coords[bi];
            let m = self.bricks[bi].mask;
            let sp_nx = (m & FACE_NX) << 3;
            let sp_px = (m & FACE_PX) >> 3;
            let sp_ny = (m & FACE_NY) << 12;
            let sp_py = (m & FACE_PY) >> 12;
            let sp_nz = (m & FACE_NZ) << 48;
            let sp_pz = (m & FACE_PZ) >> 48;
            if sp_nx != 0 && bc[0] > i32::MIN {
                work.add_spill([bc[0] - 1, bc[1], bc[2]], sp_nx);
            }
            if sp_px != 0 && bc[0] < i32::MAX {
                work.add_spill([bc[0] + 1, bc[1], bc[2]], sp_px);
            }
            if sp_ny != 0 && bc[1] > i32::MIN {
                work.add_spill([bc[0], bc[1] - 1, bc[2]], sp_ny);
            }
            if sp_py != 0 && bc[1] < i32::MAX {
                work.add_spill([bc[0], bc[1] + 1, bc[2]], sp_py);
            }
            if sp_nz != 0 && bc[2] > i32::MIN {
                work.add_spill([bc[0], bc[1], bc[2] - 1], sp_nz);
            }
            if sp_pz != 0 && bc[2] < i32::MAX {
                work.add_spill([bc[0], bc[1], bc[2] + 1], sp_pz);
            }
        }

        let own = Self::RHO * Self::CELL.powi(3);
        let mix_scale = 0.6 * dt / Self::CELL;
        let drag_dt = 0.7 * dt;
        let has_snow = !snow.is_empty();
        let mut slab = [Vec3::ZERO; 216];

        for ei in 0..work.eval_coords.len() {
            let bc = work.eval_coords[ei];
            let eval_mask = work.eval_masks[ei];
            if eval_mask == 0 {
                continue;
            }
            let snow_idx = if has_snow { snow.brick_idx(bc) } else { EMPTY_IDX };
            let snow_kg = (snow_idx != EMPTY_IDX).then(|| &snow.bricks[snow_idx as usize].kg);

            let out_idx = next.coords.len();
            if out_idx == next.bricks.len() {
                next.bricks.push(AirBrick::default());
            }
            let out_v = &mut next.bricks[out_idx].v;
            let mut out_mask = 0u64;

            if ei >= core_count {
                // Halo-only brick: `here == 0` for every cell, so skip the 6x6x6 slab and backtrace.
                let nx = if bc[0] > i32::MIN { self.brick_idx([bc[0] - 1, bc[1], bc[2]]) } else { EMPTY_IDX };
                let px = if bc[0] < i32::MAX { self.brick_idx([bc[0] + 1, bc[1], bc[2]]) } else { EMPTY_IDX };
                let ny = if bc[1] > i32::MIN { self.brick_idx([bc[0], bc[1] - 1, bc[2]]) } else { EMPTY_IDX };
                let py = if bc[1] < i32::MAX { self.brick_idx([bc[0], bc[1] + 1, bc[2]]) } else { EMPTY_IDX };
                let nz = if bc[2] > i32::MIN { self.brick_idx([bc[0], bc[1], bc[2] - 1]) } else { EMPTY_IDX };
                let pz = if bc[2] < i32::MAX { self.brick_idx([bc[0], bc[1], bc[2] + 1]) } else { EMPTY_IDX };

                let mut m = eval_mask;
                while m != 0 {
                    let li = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let lx = li & 3;
                    let ly = (li >> 2) & 3;
                    let lz = li >> 4;
                    let mut sum = Vec3::ZERO;
                    if lx == 0 && nx != EMPTY_IDX {
                        sum += self.bricks[nx as usize].v[li + 3];
                    }
                    if lx == 3 && px != EMPTY_IDX {
                        sum += self.bricks[px as usize].v[li - 3];
                    }
                    if ly == 0 && ny != EMPTY_IDX {
                        sum += self.bricks[ny as usize].v[li + 12];
                    }
                    if ly == 3 && py != EMPTY_IDX {
                        sum += self.bricks[py as usize].v[li - 12];
                    }
                    if lz == 0 && nz != EMPTY_IDX {
                        sum += self.bricks[nz as usize].v[li + 48];
                    }
                    if lz == 3 && pz != EMPTY_IDX {
                        sum += self.bricks[pz as usize].v[li - 48];
                    }
                    let round = sum / 6.0;
                    let light = match snow_kg {
                        Some(kg) => {
                            let k = kg[li];
                            if k.is_finite() && k > 0.0 { own / (own + k) } else { 1.0 }
                        }
                        None => 1.0,
                    };
                    let mix = (mix_scale * round.length()).min(0.5) * light;
                    let v = (round * mix) * (1.0 - drag_dt * light);
                    if v.is_finite() && v.length_squared() > 0.0025 {
                        out_v[li] = v;
                        out_mask |= 1u64 << li;
                    }
                }
            } else {
                // Core occupied brick: fill 6x6x6 padded L1 slab once per brick.
                let was_mask = self.bricks[ei].mask;
                let in_slab_bounds = bc[0].unsigned_abs() < SLAB_COORD_LIMIT as u32
                    && bc[1].unsigned_abs() < SLAB_COORD_LIMIT as u32
                    && bc[2].unsigned_abs() < SLAB_COORD_LIMIT as u32;
                if in_slab_bounds {
                    self.fill_slab(bc, ei, &mut slab);
                    let (base_x, base_y, base_z) = (bc[0] << 2, bc[1] << 2, bc[2] << 2);

                    if was_mask == u64::MAX {
                        // Full interior brick: flat (z, y, x) loop avoids bit-scan dependency chains.
                        for lz in 0..4usize {
                            for ly in 0..4usize {
                                for lx in 0..4usize {
                                    let li = lx | (ly << 2) | (lz << 4);
                                    let so = (lz + 1) * 36 + (ly + 1) * 6 + (lx + 1);
                                    let here = slab[so];
                                    let round = (slab[so - 1] + slab[so + 1] + slab[so - 6] + slab[so + 6] + slab[so - 36] + slab[so + 36]) / 6.0;
                                    let v_adv = if here == Vec3::ZERO {
                                        Vec3::ZERO
                                    } else {
                                        let p = (Vec3::new((base_x + lx as i32) as f32, (base_y + ly as i32) as f32, (base_z + lz as i32) as f32) + 0.5) * Self::CELL;
                                        let back = p - here * dt;
                                        if back.is_finite() {
                                            let q = back / Self::CELL - 0.5;
                                            let f = q.floor();
                                            let i = f.as_ivec3();
                                            let rx = i.x.wrapping_sub(base_x);
                                            let ry = i.y.wrapping_sub(base_y);
                                            let rz = i.z.wrapping_sub(base_z);
                                            if (-1..=3).contains(&rx) && (-1..=3).contains(&ry) && (-1..=3).contains(&rz) {
                                                Self::sample_slab(&slab, rx, ry, rz, q - f)
                                            } else {
                                                self.at(back)
                                            }
                                        } else {
                                            Vec3::ZERO
                                        }
                                    };
                                    let light = match snow_kg {
                                        Some(kg) => {
                                            let k = kg[li];
                                            if k.is_finite() && k > 0.0 { own / (own + k) } else { 1.0 }
                                        }
                                        None => 1.0,
                                    };
                                    let mix = (mix_scale * (here.length() + round.length())).min(0.5) * light;
                                    let v = v_adv.lerp(round, mix) * (1.0 - drag_dt * light);
                                    if v.is_finite() && v.length_squared() > 0.0025 {
                                        out_v[li] = v;
                                        out_mask |= 1u64 << li;
                                    }
                                }
                            }
                        }
                    } else {
                        let mut m = was_mask;
                        while m != 0 {
                            let li = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let lx = li & 3;
                            let ly = (li >> 2) & 3;
                            let lz = li >> 4;
                            let so = (lz + 1) * 36 + (ly + 1) * 6 + (lx + 1);
                            let here = slab[so];
                            let round = (slab[so - 1] + slab[so + 1] + slab[so - 6] + slab[so + 6] + slab[so - 36] + slab[so + 36]) / 6.0;
                            let v_adv = if here == Vec3::ZERO {
                                Vec3::ZERO
                            } else {
                                let p = (Vec3::new((base_x + lx as i32) as f32, (base_y + ly as i32) as f32, (base_z + lz as i32) as f32) + 0.5) * Self::CELL;
                                let back = p - here * dt;
                                if back.is_finite() {
                                    let q = back / Self::CELL - 0.5;
                                    let f = q.floor();
                                    let i = f.as_ivec3();
                                    let rx = i.x.wrapping_sub(base_x);
                                    let ry = i.y.wrapping_sub(base_y);
                                    let rz = i.z.wrapping_sub(base_z);
                                    if (-1..=3).contains(&rx) && (-1..=3).contains(&ry) && (-1..=3).contains(&rz) {
                                        Self::sample_slab(&slab, rx, ry, rz, q - f)
                                    } else {
                                        self.at(back)
                                    }
                                } else {
                                    Vec3::ZERO
                                }
                            };
                            let light = match snow_kg {
                                Some(kg) => {
                                    let k = kg[li];
                                    if k.is_finite() && k > 0.0 { own / (own + k) } else { 1.0 }
                                }
                                None => 1.0,
                            };
                            let mix = (mix_scale * (here.length() + round.length())).min(0.5) * light;
                            let v = v_adv.lerp(round, mix) * (1.0 - drag_dt * light);
                            if v.is_finite() && v.length_squared() > 0.0025 {
                                out_v[li] = v;
                                out_mask |= 1u64 << li;
                            }
                        }
                    }

                    // Halo cells inside this core brick have `here == 0`.
                    let mut m = eval_mask & !was_mask;
                    while m != 0 {
                        let li = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let lx = li & 3;
                        let ly = (li >> 2) & 3;
                        let lz = li >> 4;
                        let so = (lz + 1) * 36 + (ly + 1) * 6 + (lx + 1);
                        let round = (slab[so - 1] + slab[so + 1] + slab[so - 6] + slab[so + 6] + slab[so - 36] + slab[so + 36]) / 6.0;
                        let light = match snow_kg {
                            Some(kg) => {
                                let k = kg[li];
                                if k.is_finite() && k > 0.0 { own / (own + k) } else { 1.0 }
                            }
                            None => 1.0,
                        };
                        let mix = (mix_scale * round.length()).min(0.5) * light;
                        let v = (round * mix) * (1.0 - drag_dt * light);
                        if v.is_finite() && v.length_squared() > 0.0025 {
                            out_v[li] = v;
                            out_mask |= 1u64 << li;
                        }
                    }
                } else {
                    // Fallback for extreme brick coordinates outside the slab range.
                    let mut m = eval_mask;
                    while m != 0 {
                        let li = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let c = [bc[0].saturating_mul(4) + (li & 3) as i32, bc[1].saturating_mul(4) + ((li >> 2) & 3) as i32, bc[2].saturating_mul(4) + (li >> 4) as i32];
                        let p = (Vec3::from(c.map(|i| i as f32)) + 0.5) * Self::CELL;
                        let here = self.at(p);
                        let v_adv = self.at(p - here * dt);
                        let round = [
                            [c[0].saturating_sub(1), c[1], c[2]],
                            [c[0].saturating_add(1), c[1], c[2]],
                            [c[0], c[1].saturating_sub(1), c[2]],
                            [c[0], c[1].saturating_add(1), c[2]],
                            [c[0], c[1], c[2].saturating_sub(1)],
                            [c[0], c[1], c[2].saturating_add(1)],
                        ]
                        .into_iter()
                        .map(|n| self.get(n))
                        .sum::<Vec3>()
                            / 6.0;
                        let light = match snow_kg {
                            Some(kg) => {
                                let k = kg[li];
                                if k.is_finite() && k > 0.0 { own / (own + k) } else { 1.0 }
                            }
                            None => 1.0,
                        };
                        let mix = (mix_scale * (here.length() + round.length())).min(0.5) * light;
                        let v = v_adv.lerp(round, mix) * (1.0 - drag_dt * light);
                        if v.is_finite() && v.length_squared() > 0.0025 {
                            out_v[li] = v;
                            out_mask |= 1u64 << li;
                        }
                    }
                }
            }

            if out_mask != 0 {
                next.bricks[out_idx].mask = out_mask;
                next.coords.push(bc);
                next.map.insert(bc, out_idx as u32);
            }
        }

        next.dense.rebuild(&next.coords);
        std::mem::swap(self, next);
    }
}

/// A part of somebody that flying snow goes round: a round bar between two places.
#[derive(Clone, Copy, Debug)]
pub struct Limb {
    pub ends: [Vec3; 2],
    pub thick: f32,
    pub velocity: Vec3,
}

impl Limb {
    /// Where on its middle line it is nearest to a place.
    fn near(&self, p: Vec3) -> Vec3 {
        let way = self.ends[1] - self.ends[0];
        self.ends[0] + way * ((p - self.ends[0]).dot(way) / way.length_squared().max(1e-9)).clamp(0.0, 1.0)
    }
}

/// Snow that a part of the body has just cut out of its way.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    pub at: Vec3,
    pub velocity: Vec3,
    pub kg: f32,
    pub rho: f32,
    pub wide: f32,
}

#[derive(Debug)]
pub struct Spray {
    /// Whom the snow goes round. Set it before each step.
    pub limbs: Vec<Limb>,
    pub clumps: Vec<Clump>,
    /// Those that fly, roll or lie there, and how many at most; the longest lying go back into the snow.
    pub lumps: Vec<Lump>,
    pub heap: usize,
    pile: Pile,
    made: u32,
    /// How cold the snow is, degrees: the colder, the more of it is powder.
    pub celsius: f32,
    pub air: Air,
    /// No more than this many at once.
    pub most: usize,
    /// Moves the air, m/s.
    pub wind: Vec3,
    dice: u32,
    next_air: Air,
    air_work: StepWork,
    snow: SnowGrid,
    stones: Vec<Stone>,
}

impl Spray {
    #[must_use]
    pub fn new(most: usize) -> Self {
        // Rough lumps lie on slopes on which balls would roll on, 24 degrees: by eye from film.
        let pile = Pile::new(Habit { roll: 0.45, dull: 0.9, ..Habit::default() });
        Self {
            limbs: vec![],
            clumps: vec![],
            lumps: vec![],
            heap: 1200,
            pile,
            made: 0,
            celsius: -8.0,
            air: Air::default(),
            most,
            wind: Vec3::ZERO,
            dice: 1,
            next_air: Air::default(),
            air_work: StepWork::default(),
            snow: SnowGrid::default(),
            stones: vec![],
        }
    }

    fn roll(&mut self) -> f32 {
        self.dice = self.dice.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        f32::from(((self.dice >> 12) ^ self.dice) as u16) / 65535.0
    }

    /// One piece, or a puff of `per` kg of pieces so small.
    fn add(&mut self, snow: &Break, per: f32, at: Vec3, velocity: Vec3) {
        let r: [f32; 6] = std::array::from_fn(|_| self.roll());
        let (size, own) = snow.piece(r[0], r[1]);
        // One piece may weigh more than a puff; then there are as many fewer of them.
        if own > per && r[2] > per / own {
            return;
        }
        if size < ROLLS || self.lumps.len() >= self.heap + self.heap / 4 {
            self.clumps.push(Clump { at, velocity, size, mass: own.max(per) });
            return;
        }
        // The rest of its puff are pieces as big, which fly along.
        let rest = per - own;
        if rest >= own || rest > 0.0 && self.roll() < rest / own {
            self.clumps.push(Clump { at, velocity, size, mass: rest.max(own) });
        }
        self.made += 1;
        let spin = (Vec3::new(r[3], r[4], r[5]) - 0.5) * (velocity.length() / size).min(30.0);
        let turn = Quat::from_scaled_axis((Vec3::new(r[4], r[5], r[3]) - 0.5) * 6.0);
        self.lumps.push(Lump { id: self.made, at, velocity, turn, size, rho: snow.rho, spin, still: 0.0 });
    }

    /// What a skier has just thrown up, in puffs of about `per` kg.
    pub fn throw(&mut self, s: &Skier, per: f32) {
        let (kg, way) = s.spray;
        let n = (kg / per).ceil().min((self.most - self.clumps.len().min(self.most)) as f32) as usize;
        let (ahead, left) = s.axes();
        let foot = s.feet() + Vec3::Y * (0.8 * s.sunk);
        let per = kg / n.max(1) as f32;
        // No block is thicker than what the skis go through; on hard snow the edges chip it off.
        let snow = Break::new(s.snow, self.celsius, s.speed(), 0.02 + 0.8 * s.sunk);
        for _ in 0..n {
            let r: [f32; 8] = std::array::from_fn(|_| self.roll());
            // Where legs and skis go through the snow: by the boots, less toward the tips.
            let along = (0.55 * (r[0] + r[1]) - 0.25) * 0.5 * s.skis.length;
            let at = foot + ahead * along + left * (0.55 * (r[2] - 0.5)) + Vec3::Y * (0.10 * r[3]);
            let out = left * (at - foot).dot(left) * 5.0;
            let loose = Vec3::new(r[5] - 0.5, r[6] - 0.4, r[7] - 0.5) * (0.4 * way.length());
            self.add(&snow, per, at, way * (0.55 + 0.6 * r[6]) + out + loose);
        }
    }

    /// What bursts out all round when a skier comes down into deep snow, in puffs of about `per` kg.
    pub fn splash(&mut self, s: &Skier, per: f32, ground: impl Fn(f32, f32) -> f32) {
        let (kg, fast) = s.burst;
        let n = (kg / per).ceil().min((self.most - self.clumps.len().min(self.most)) as f32) as usize;
        let (ahead, left) = s.axes();
        let feet = s.feet();
        let per = kg / n.max(1) as f32;
        // The rim breaks off in blocks about as wide as the hole.
        let snow = Break::new(s.snow, self.celsius, fast, 0.45);
        for _ in 0..n {
            let r: [f32; 5] = std::array::from_fn(|_| self.roll());
            let (sin, cos) = (std::f32::consts::TAU * r[0]).sin_cos();
            // Round the outline of the skis, up over the rim, steeper near them.
            let out = (ahead * (0.45 * cos) + left * sin).normalize_or(left);
            let from = feet + ahead * (0.42 * s.skis.length * cos) + left * (0.26 * sin) + out * (0.10 * r[1]);
            let at = from.with_y(ground(from.x, from.z).max(feet.y) + 0.05 * r[2]);
            let steep = 0.5 + 0.75 * r[3];
            let way = (out * steep.cos() + Vec3::Y * steep.sin()) * (fast * (0.35 + 0.75 * r[4] * r[4]));
            self.add(&snow, per, at, way + s.velocity.with_y(0.0) * 0.4);
        }
    }

    /// What a tumbling body throws up out of snow of a density, in puffs of about `per` kg.
    pub fn plough(&mut self, dt: f32, hits: &[Hit], rho: f32, per: f32) {
        for h in hits {
            // By eye: a fifth of what it shoves aside flies, the rest is packed.
            let kg = 0.2 * h.shoves * dt;
            let fast = h.velocity.length();
            if fast < 0.8 {
                continue;
            }
            let n = (kg / per + self.roll()) as usize;
            let snow = Break::new(rho, self.celsius, fast, 2.0 * h.wide);
            for _ in 0..n.min(self.most - self.clumps.len().min(self.most)) {
                let r: [f32; 5] = std::array::from_fn(|_| self.roll());
                let any = Vec3::new(r[0] - 0.5, r[1], r[2] - 0.5);
                let at = h.at + Vec3::new(r[0] - 0.5, 0.0, r[2] - 0.5) * (3.0 * h.wide) + Vec3::Y * (2.0 * h.wide + 0.05 * r[3]);
                self.add(&snow, per, at, h.velocity.with_y(0.0) * (0.35 + 0.5 * r[4]) + any * (0.7 * fast));
            }
        }
    }

    /// What legs and hips throw up as they go through snow that lay there, in puffs of about `per` kg.
    pub fn wade(&mut self, cuts: &[Cut], per: f32) {
        for c in cuts {
            let fast = c.velocity.length();
            let n = (c.kg / per + self.roll()) as usize;
            // It goes up along with them, so it is not hit at their full speed; how much less is by eye off film,
            // where many pieces are as big as a thumb.
            let snow = Break::new(c.rho, self.celsius, 0.4 * fast, 1.5 * c.wide);
            let left = Vec3::Y.cross(c.velocity).normalize_or(Vec3::X);
            for _ in 0..n.min(self.most - self.clumps.len().min(self.most)) {
                let r: [f32; 6] = std::array::from_fn(|_| self.roll());
                let aside = r[0] + r[1] - 1.0;
                let at = c.at + left * (aside * 1.4 * c.wide) + Vec3::Y * (0.06 * r[2]) + c.velocity * (r[3] / 60.0);
                // It cannot go down nor through them, so it goes along with them, up, and out to the sides: 4 m/s up
                // at about 9 m/s, by eye off film.
                let way = c.velocity * (0.55 + 0.45 * r[4]) + left * (aside * 0.35 * fast) + Vec3::Y * ((0.20 + 0.40 * r[5]) * fast);
                self.add(&snow, per, at, way);
            }
        }
    }

    /// Snow that has lost its hold, as [`foreplay_snow::cover::Cover`] tells it, begins to fall, in puffs of about `per` kg.
    pub fn pour(&mut self, falls: &[Fall], per: f32) {
        for f in falls {
            // It is weak, or it would not have come down: hit as hard as snow that falls on snow from a metre.
            let snow = Break::new(f.rho, self.celsius, 4.4, 0.35);
            let n = (f.kg / per + self.roll()) as usize;
            for _ in 0..n.min(self.most - self.clumps.len().min(self.most)) {
                let r: [f32; 4] = std::array::from_fn(|_| self.roll());
                let at = Vec3::new(f.x + 0.06 * (r[0] - 0.5), f.from.max(f.to - 2.5) + (f.to - f.from).min(2.5) * r[1], f.z + 0.06 * (r[2] - 0.5));
                let way = Vec3::new(r[2] - 0.5, -r[3], r[0] - 0.5) * 0.5;
                self.add(&snow, f.kg / n.max(1) as f32, at, way);
            }
        }
    }

    /// Snow that would be inside somebody slides along them instead.
    fn round(limbs: &[Limb], at: &mut Vec3, velocity: &mut Vec3, dt: f32, big: f32) {
        for l in limbs {
            // Where it went past them in this step.
            let off = (*velocity - l.velocity) * dt;
            for part in [0.5, 0.0] {
                let p = *at - off * part;
                let d = p - l.near(p);
                let reach = l.thick + big;
                if d.length_squared() >= reach * reach {
                    continue;
                }
                let n = d.normalize_or(-off.normalize_or(Vec3::Y));
                *at = p + n * (reach - d.length());
                let v = *velocity - l.velocity;
                let into = v.dot(n).min(0.0);
                // It hardly bounces, and cloth holds on to it a little.
                *velocity = l.velocity + (v - n * (1.1 * into)) * 0.92;
                break;
            }
        }
    }

    /// `dt` seconds on; `ground` is how high the snow lies. Gives back what has landed.
    pub fn step(&mut self, dt: f32, ground: impl Fn(f32, f32) -> f32) -> Vec<Clump> {
        self.step_among(dt, |p| ground(p.x, p.z), false)
    }

    /// The same where there are rock walls and hollows: `ground` is the height of what lies under a place. Something that
    /// flies into a step higher than half a metre hits a wall there, and falls on; and nothing comes to rest beside such a step.
    pub fn step_among(&mut self, dt: f32, ground: impl Fn(Vec3) -> f32, walls: bool) -> Vec<Clump> {
        const WALL: f32 = 0.5;
        let mut down = vec![];
        if !dt.is_finite() || dt <= 0.0 {
            self.limbs.clear();
            return down;
        }
        let mut clumps = std::mem::take(&mut self.clumps);
        let mut snow = std::mem::take(&mut self.snow);
        snow.clear();
        let wind = if self.wind.is_finite() { self.wind } else { Vec3::ZERO };
        // The drag of a rough ball, and Stokes' for the finest: how much of its own way a bit loses in this step.
        let drag = |c: &Clump, off: Vec3| -> f32 {
            if !c.size.is_finite() || c.size <= 0.0 || !off.is_finite() {
                return 0.0;
            }
            let d = 0.75 * 1.29 / (LUMP * c.size) * off.length() + 18.0 * 1.7e-5 / (LUMP * c.size * c.size);
            if d.is_finite() && d >= 0.0 { d } else { 1e20 }
        };
        for c in &clumps {
            if !c.size.is_finite() || c.size <= 0.0 || !c.mass.is_finite() || c.mass <= 0.0 || !c.at.is_finite() || !c.velocity.is_finite() {
                continue;
            }
            let off = c.velocity - wind - self.air.at(c.at);
            if !off.is_finite() {
                continue;
            }
            let k = drag(c, off) * dt;
            if !k.is_finite() || k < 0.0 {
                continue;
            }
            let kg = c.mass * (k / (1.0 + k));
            let mom = (c.velocity - wind) * kg;
            if kg.is_finite() && kg > 0.0 && mom.is_finite() {
                snow.add(Air::cell(c.at), kg, mom);
            }
        }
        snow.dense.rebuild(&snow.coords);
        self.air.load(dt, &snow);
        // Whoever goes through the air takes some of it along.
        for l in &self.limbs {
            if !l.ends[0].is_finite() || !l.ends[1].is_finite() || !l.velocity.is_finite() || !l.thick.is_finite() || l.thick < 0.0 {
                continue;
            }
            let n = ((l.ends[1] - l.ends[0]).length() / (0.6 * Air::CELL)).ceil().max(1.0) as usize;
            let share = (2.0 * l.thick / Air::CELL).min(1.0) * (1.0 - (-30.0 * dt).exp());
            for k in 0..=n {
                let p = l.ends[0].lerp(l.ends[1], k as f32 / n as f32);
                if !p.is_finite() {
                    continue;
                }
                let c = Air::cell(p);
                let prev = self.air.get(c);
                let v = prev.lerp(l.velocity, share);
                self.air.set_cell(c, v);
            }
        }
        if self.air.dense.dims[0] == 0 && !self.air.coords.is_empty() {
            self.air.dense.rebuild(&self.air.coords);
        }
        // Only what is near somebody can meet them.
        let mut limbs = std::mem::take(&mut self.limbs);
        limbs.retain(|l| l.ends[0].is_finite() && l.ends[1].is_finite() && l.velocity.is_finite() && l.thick.is_finite() && l.thick >= 0.0);
        let (lo, hi) = limbs.iter().flat_map(|l| l.ends).fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p - 0.4), b.max(p + 0.4)));
        let own = Air::RHO * Air::CELL.powi(3);
        clumps.retain_mut(|c| {
            if !c.at.is_finite() || !c.velocity.is_finite() {
                return false;
            }
            let air = wind + self.air.around_snow(c.at, &snow, own);
            // Eddies smaller than a cell.
            let stir = Vec3::new(self.roll() - 0.5, self.roll() - 0.5, self.roll() - 0.5) * (1.2 * (air - wind).length());
            let off = c.velocity - air - stir;
            let d = drag(c, off);
            let next_v = air + stir + (off - Vec3::Y * (9.81 * dt)) / (1.0 + d * dt);
            if !next_v.is_finite() {
                return false;
            }
            c.velocity = next_v;
            c.at += c.velocity * dt;
            if !c.at.is_finite() {
                return false;
            }
            if !limbs.is_empty() && c.at.cmpge(lo).all() && c.at.cmple(hi).all() {
                Self::round(&limbs, &mut c.at, &mut c.velocity, dt, 0.0);
            }
            let high = ground(c.at);
            let mut up = c.at.y > high;
            if walls && high - c.at.y > WALL {
                let flat = c.velocity.with_y(0.0);
                c.at -= flat * dt;
                c.velocity -= flat * 1.15;
                up = c.at.y > ground(c.at);
            }
            if walls && !up {
                // Nothing lies on a wall: it goes over the edge and on down.
                let (way, low) = [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z].map(|w| (w, ground(c.at + w * 0.12))).into_iter().min_by(|a, b| a.1.total_cmp(&b.1)).expect("four");
                if low < c.at.y - WALL {
                    c.at += way * 0.12;
                    c.velocity = Vec3::new(0.0, 0.3 * c.velocity.y, 0.0) + way * 0.4;
                    up = true;
                }
            }
            if !up {
                down.push(*c);
            }
            up
        });
        self.clumps = clumps;
        self.air.step_into(dt, &snow, &mut self.next_air, &mut self.air_work);
        self.snow = snow;
        self.roll_on(dt, ground, &mut down);
        if !limbs.is_empty() {
            for l in &mut self.lumps {
                if l.at.cmpge(lo).all() && l.at.cmple(hi).all() {
                    Self::round(&limbs, &mut l.at, &mut l.velocity, dt, 0.4 * l.size);
                }
            }
        }
        self.limbs = limbs;
        self.limbs.clear();
        down
    }

    /// The lumps fly, meet the snow and each other, roll and come to rest.
    fn roll_on(&mut self, dt: f32, ground: impl Fn(Vec3) -> f32, down: &mut Vec<Clump>) {
        let (to, back) = (|p: Vec3| v3(p.x, p.y, p.z), |p: V3| Vec3::new(p.x, p.y, p.z));
        // The oldest are first. Those that lie go back into the snow when there are too many.
        let mut over = self.lumps.len().saturating_sub(self.heap);
        let doze = self.pile.habit.doze;
        self.lumps.retain(|l| {
            if !l.at.is_finite() || !l.velocity.is_finite() || !l.spin.is_finite() || !l.size.is_finite() || l.size <= 0.0 || !l.rho.is_finite() || l.rho <= 0.0 || !l.still.is_finite() {
                return false;
            }
            let gone = over > 0 && l.still >= doze;
            if gone {
                over -= 1;
                down.push(Clump { at: l.at, velocity: Vec3::ZERO, size: l.size, mass: l.mass() });
            }
            !gone
        });
        let wind = if self.wind.is_finite() { self.wind } else { Vec3::ZERO };
        let mut stones = std::mem::take(&mut self.stones);
        stones.clear();
        stones.extend(self.lumps.iter().map(|l| {
            let off = l.velocity - wind - self.air.at(l.at);
            let denom = l.rho * l.size;
            let slow = if denom.is_finite() && denom > 0.0 && off.is_finite() {
                let k = 0.75 * 1.29 / denom * off.length() * dt;
                if k.is_finite() && k >= 0.0 { 1.0 / (1.0 + k) } else { 0.0 }
            } else {
                1.0
            };
            let v = if l.still >= doze { l.velocity } else { l.velocity - off * (1.0 - slow) };
            Stone { id: l.id, x: to(l.at), v: to(v), w: to(l.spin), r: 0.5 * l.size * l.thick().sqrt(), kg: l.mass(), still: l.still, ..Stone::default() }
        }));
        self.pile.step(&mut stones, dt, |s, reach, out| {
            // It lies a little way in the snow.
            let high = |x: f32, z: f32| ground(Vec3::new(x, s.x.y, z)) - 0.3 * s.r;
            let here = high(s.x.x, s.x.z);
            if s.x.y - here > 3.0 * reach {
                return;
            }
            const D: f32 = 0.04;
            let n = Vec3::new(high(s.x.x - D, s.x.z) - high(s.x.x + D, s.x.z), 2.0 * D, high(s.x.x, s.x.z - D) - high(s.x.x, s.x.z + D)).normalize();
            let at = v3(s.x.x, here, s.x.z);
            if (s.x - at).dot(to(n)) < reach {
                out.push(Plane { key: 0, n: to(n), at, v: V3::default() });
            }
        });
        for (l, s) in self.lumps.iter_mut().zip(&stones) {
            (l.at, l.velocity, l.spin, l.still) = (back(s.x), back(s.v), back(s.w), s.still);
            l.turn = (Quat::from_scaled_axis(l.spin * dt) * l.turn).normalize();
        }
        self.stones = stones;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fist of snow falls like a stone at first, dust floats down at walking pace or less.
    #[test]
    fn dust_hangs_and_lumps_fall() {
        let fall = |size: f32| {
            let mut s = Spray::new(4);
            s.clumps.push(Clump { at: Vec3::Y * 2.0, velocity: Vec3::ZERO, size, mass: 0.0 });
            let mut t = 0.0;
            while !s.clumps.is_empty() && t < 60.0 {
                s.step(1.0 / 60.0, |_, _| 0.0);
                t += 1.0 / 60.0;
            }
            t
        };
        let (lump, dust) = (fall(0.05), fall(0.0005));
        println!("{lump:.2} s, {dust:.2} s");
        assert!((0.6..0.8).contains(&lump) && dust > 1.5);
    }

    /// The same turn throws up powder with a few crumbs in cold fresh snow, and chunks on a packed piste.
    /// Nothing is lost on the way.
    #[test]
    fn snow_breaks_by_its_density() {
        let lumps = |rho: f32, wide: f32| {
            let snow = Break::new(rho, -8.0, 9.0, wide);
            let mut s = Spray::new(1_000_000);
            s.heap = 100_000;
            for _ in 0..200_000 {
                s.add(&snow, 0.0003, Vec3::ZERO, Vec3::ZERO);
            }
            let small: f32 = s.clumps.iter().map(|c| c.mass).sum();
            let big: f32 = s.lumps.iter().map(Lump::mass).sum();
            let most = s.lumps.iter().map(|l| l.size).fold(0.0, f32::max);
            println!("{rho} kg/m3: {:.2} of it in lumps, up to {:.3} m; {:.1} of 60 kg", big / (big + small), most, big + small);
            assert!((big + small - 60.0).abs() < 6.0);
            (big / (big + small), most)
        };
        let (powder, piste) = (lumps(90.0, 0.25), lumps(350.0, 0.05));
        assert!(powder.0 < 0.3 && piste.0 > 0.5, "{powder:?} {piste:?}");
        assert!(piste.1 < 0.07);
    }

    /// Lumps roll down a steep hill, and lie still on a gentle one.
    #[test]
    fn lumps_roll_and_come_to_rest() {
        let far = |slope: f32| {
            let mut s = Spray::new(10);
            let snow = Break::new(330.0, -8.0, 3.0, 0.08);
            for i in 0..4000 {
                s.add(&snow, 0.0003, Vec3::new(0.02 * (i % 40) as f32, 0.3, 0.0), Vec3::Z);
            }
            let n = s.lumps.len();
            for _ in 0..240 {
                s.step(1.0 / 60.0, |_, z| -slope * z);
            }
            let still = s.lumps.iter().filter(|l| l.velocity.length() < 0.03).count();
            let z = s.lumps.iter().map(|l| l.at.z).sum::<f32>() / n as f32;
            println!("slope {slope}: {n} lumps went {z:.2} m, {still} lie still");
            assert!(s.lumps.iter().all(|l| l.at.y > -slope * l.at.z - 0.05));
            (z, still as f32 / n as f32)
        };
        let (gentle, steep) = (far(0.2), far(0.7));
        assert!(gentle.1 > 0.95 && steep.0 > 3.0 * gentle.0, "{gentle:?} {steep:?}");
    }

    /// One puff of dust stops at once; a whole shovel of it goes metres, for it takes the air along.
    #[test]
    fn much_snow_takes_the_air_along() {
        let far = |kg: f32| {
            let mut s = Spray::new(4000);
            for i in 0..2000 {
                let r = |k: i32| ((i * k) % 101) as f32 / 101.0 - 0.5;
                let at = Vec3::new(r(37), 3.0 + r(53), r(71)) * Vec3::new(0.4, 1.0, 0.4);
                s.clumps.push(Clump { at, velocity: Vec3::X * 8.0, size: 0.0005, mass: kg / 2000.0 });
            }
            for _ in 0..30 {
                s.step(1.0 / 60.0, |_, _| 0.0);
            }
            s.clumps.iter().map(|c| c.at.x).sum::<f32>() / s.clumps.len() as f32
        };
        let (puff, shovel) = (far(0.0005), far(0.5));
        println!("{puff:.2} m, {shovel:.2} m");
        assert!(puff < 0.6 && shovel > 2.0 * puff);
    }

    #[test]
    fn bench_spray_workload() {
        use std::time::Instant;
        let dt = 1.0 / 60.0;

        // 1. Air::step dense (>= 8000 cells: 22x22x22 = 10,648 cells)
        let mut dense_air = Air::default();
        let mut dense_snow = SnowGrid::default();
        for z in -11..11 {
            for y in 0..22 {
                for x in -11..11 {
                    let v = Vec3::new(3.0 + (x as f32) * 0.05, 0.5 - (y as f32) * 0.03, (z as f32) * 0.04);
                    dense_air.set_cell([x, y, z], v);
                    if (x + y + z) & 3 == 0 {
                        dense_snow.add([x, y, z], 0.015, v * 0.015);
                    }
                }
            }
        }
        let steps_dense = 20;
        let mut air_d = dense_air.clone();
        let mut next_d = Air::default();
        let mut work_d = StepWork::default();
        let t0 = Instant::now();
        for _ in 0..steps_dense {
            air_d.step_into(dt, &dense_snow, &mut next_d, &mut work_d);
        }
        let dense_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let dense_sum = air_d.sum_all();
        let dense_count = air_d.cell_count();

        // 2. Air::step typical plume (12x10x12 = 1,440 cells)
        let mut plume_air = Air::default();
        let mut plume_snow = SnowGrid::default();
        for z in -6..6 {
            for y in 0..10 {
                for x in -6..6 {
                    let v = Vec3::new(4.0 + (x as f32) * 0.08, 0.4, (z as f32) * 0.05);
                    plume_air.set_cell([x, y, z], v);
                    if (x + y + z) & 1 == 0 {
                        plume_snow.add([x, y, z], 0.02, v * 0.02);
                    }
                }
            }
        }
        let steps_plume = 100;
        let mut air_p = plume_air.clone();
        let mut next_p = Air::default();
        let mut work_p = StepWork::default();
        let t0 = Instant::now();
        for _ in 0..steps_plume {
            air_p.step_into(dt, &plume_snow, &mut next_p, &mut work_p);
        }
        let plume_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let plume_sum = air_p.sum_all();
        let plume_count = air_p.cell_count();

        // 3. Spray::step_among (4000 clumps + 400 lumps + 4 limbs, 30 steps)
        let mut spray = Spray::new(8000);
        let snow_break = Break::new(320.0, -8.0, 3.0, 0.08);
        for i in 0..4000 {
            let r = |k: i32| ((i * k) % 101) as f32 / 101.0 - 0.5;
            let at = Vec3::new(r(37) * 2.5, 2.0 + r(53) * 1.5, r(71) * 2.5);
            spray.clumps.push(Clump { at, velocity: Vec3::new(6.0, 1.0, r(17) * 2.0), size: 0.0005, mass: 0.0005 });
        }
        for i in 0..400 {
            spray.add(&snow_break, 0.0003, Vec3::new(0.05 * (i % 20) as f32, 0.4, 0.05 * (i / 20) as f32), Vec3::Z);
        }
        let steps_spray = 30;
        let mut landed = 0usize;
        let t0 = Instant::now();
        for _ in 0..steps_spray {
            spray.limbs.push(Limb { ends: [Vec3::new(0.5, 0.0, 0.0), Vec3::new(0.5, 1.7, 0.0)], thick: 0.12, velocity: Vec3::X * 5.0 });
            spray.limbs.push(Limb { ends: [Vec3::new(0.2, 0.8, -0.3), Vec3::new(0.2, 1.5, -0.3)], thick: 0.08, velocity: Vec3::X * 5.0 });
            spray.limbs.push(Limb { ends: [Vec3::new(0.2, 0.8, 0.3), Vec3::new(0.2, 1.5, 0.3)], thick: 0.08, velocity: Vec3::X * 5.0 });
            spray.limbs.push(Limb { ends: [Vec3::new(0.5, 0.0, 0.2), Vec3::new(0.5, 0.9, 0.2)], thick: 0.09, velocity: Vec3::X * 5.0 });
            landed += spray.step_among(dt, |p| -0.25 * p.z, false).len();
        }
        let spray_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // 4. Spray::roll_on (600 lumps, 60 steps)
        let mut roll_s = Spray::new(100);
        for i in 0..1200 {
            roll_s.add(&snow_break, 0.0003, Vec3::new(0.03 * (i % 40) as f32, 0.3, 0.03 * (i / 40) as f32), Vec3::Z);
        }
        let mut roll_down = vec![];
        let steps_roll = 60;
        let t0 = Instant::now();
        for _ in 0..steps_roll {
            roll_s.roll_on(dt, |p| -0.2 * p.z, &mut roll_down);
        }
        let roll_ms = t0.elapsed().as_secs_f64() * 1000.0;

        println!("AFTER air_dense ({steps_dense}x): {dense_ms:.3} ms ({:.3} ms/step) cells={dense_count} sum={dense_sum:?}", dense_ms / steps_dense as f64);
        println!("AFTER air_plume ({steps_plume}x): {plume_ms:.3} ms ({:.3} ms/step) cells={plume_count} sum={plume_sum:?}", plume_ms / steps_plume as f64);
        println!("AFTER step_among ({steps_spray}x): {spray_ms:.3} ms ({:.3} ms/step) clumps={} lumps={} landed={landed} air_cells={} air_bricks={}", spray_ms / steps_spray as f64, spray.clumps.len(), spray.lumps.len(), spray.air.cell_count(), spray.air.coords.len());
        println!("AFTER roll_on ({steps_roll}x): {roll_ms:.3} ms ({:.3} ms/step) lumps={} down={}", roll_ms / steps_roll as f64, roll_s.lumps.len(), roll_down.len());

        // 5. Standalone Air::step (without Spray scratch reuse)
        let mut air_ds = dense_air.clone();
        let t0 = Instant::now();
        for _ in 0..steps_dense {
            air_ds.step(dt, &dense_snow);
        }
        let dense_solo_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("AFTER air_dense_standalone ({steps_dense}x): {dense_solo_ms:.3} ms ({:.3} ms/step) cells={} sum={:?}", dense_solo_ms / steps_dense as f64, air_ds.cell_count(), air_ds.sum_all());

        assert_eq!(dense_count, 10_648);
        assert_eq!(plume_count, 1_440);
        assert_eq!(air_ds.cell_count(), dense_count);
        assert!((dense_sum - Vec3::new(20726.617, 1339.5714, -139.09367)).length() < 0.05, "dense sum drift: {dense_sum:?}");
        assert!((plume_sum - Vec3::new(680.96826, 75.33809, -4.305224)).length() < 0.01, "plume sum drift: {plume_sum:?}");
        assert_eq!(spray.clumps.len(), 4021);
        assert_eq!(spray.lumps.len(), 52);
        assert_eq!(landed, 86);
    }

    #[test]
    fn air_step_matches_reference_and_is_deterministic() {
        use crate::cells::{Cells, Marks};

        fn ref_at(cells: &Cells<[i32; 3], Vec3>, p: Vec3) -> Vec3 {
            let q = p / Air::CELL - 0.5;
            let f = q.floor();
            let (i, w) = (f.as_ivec3(), q - f);
            let (mut sum, mut all) = (Vec3::ZERO, 0.0);
            for k in 0..8 {
                let o = IVec3::new(k & 1, (k >> 1) & 1, k >> 2);
                let share = Vec3::select(o.cmpeq(IVec3::ONE), w, 1.0 - w).element_product();
                all += share;
                if let Some(v) = cells.get(&(i + o).to_array()) {
                    sum += *v * share;
                }
            }
            sum / all.max(1e-9)
        }

        fn ref_step(was: &Cells<[i32; 3], Vec3>, snow: &Cells<[i32; 3], (f32, Vec3)>, dt: f32) -> Cells<[i32; 3], Vec3> {
            let own = Air::RHO * Air::CELL.powi(3);
            let near = |c: [i32; 3]| (0..3).flat_map(move |a| [-1, 1].map(|d| { let mut n = c; n[a] += d; n }));
            let all: Marks<[i32; 3]> = was.keys().flat_map(|c| near(*c).chain([*c])).collect();
            let mut to = Cells::default();
            for c in all {
                let p = (Vec3::from(c.map(|i| i as f32)) + 0.5) * Air::CELL;
                let here = ref_at(was, p);
                let v = ref_at(was, p - here * dt);
                let round = near(c).map(|n| was.get(&n).copied().unwrap_or_default()).sum::<Vec3>() / 6.0;
                let light = own / (own + snow.get(&c).map_or(0.0, |s| s.0));
                let mix = (0.6 * (here.length() + round.length()) * dt / Air::CELL).min(0.5) * light;
                let v = v.lerp(round, mix) * (1.0 - 0.7 * light * dt);
                if v.length_squared() > 0.0025 {
                    to.insert(c, v);
                }
            }
            to
        }

        let dt = 1.0 / 60.0;
        let mut ref_air = Cells::default();
        let mut ref_snow = Cells::default();
        let mut air_a = Air::default();
        let mut air_b = Air::default();
        let mut snow = SnowGrid::default();

        // Mix negative coords, brick boundaries, a fast jet (triggers fallback > 1 cell backtrace),
        // and a disconnected cluster far away (verifies sparse bricks don't blow up memory).
        let seeds: &[(i32, i32, i32, Vec3, f32)] = &[
            (-5, -4, -3, Vec3::new(3.0, 0.5, -1.0), 0.02),
            (-4, -4, -3, Vec3::new(2.0, 1.0, 0.5), 0.0),
            (-1, 0, -1, Vec3::new(20.0, -3.0, 2.0), 0.05), // > 15 m/s: crosses > 1 cell/step
            (0, 0, 0, Vec3::new(1.5, 0.8, 0.2), 0.01),
            (3, 3, 3, Vec3::new(-4.0, 2.0, -1.5), 0.03),
            (4, 3, 3, Vec3::new(0.5, 0.5, 0.5), 0.0),
            (200, -150, 300, Vec3::new(5.0, -1.0, 2.0), 0.04), // far disconnected cluster
            (201, -150, 300, Vec3::new(-2.0, 1.5, 0.0), 0.02),
        ];
        for &(x, y, z, v, kg) in seeds {
            let c = [x, y, z];
            ref_air.insert(c, v);
            air_a.set_cell(c, v);
            air_b.set_cell(c, v);
            if kg > 0.0 {
                ref_snow.insert(c, (kg, v * kg));
                snow.add(c, kg, v * kg);
            }
        }
        // Also populate a dense 5x5x5 block straddling brick boundaries.
        for z in -2..3 {
            for y in -2..3 {
                for x in -2..3 {
                    let c = [x, y, z];
                    let v = Vec3::new(2.5 + x as f32 * 0.4, 0.3 - y as f32 * 0.2, z as f32 * 0.3);
                    ref_air.insert(c, v);
                    air_a.set_cell(c, v);
                    air_b.set_cell(c, v);
                    if (x ^ y ^ z) & 1 == 0 && !ref_snow.contains_key(&c) {
                        ref_snow.insert(c, (0.01, v * 0.01));
                        snow.add(c, 0.01, v * 0.01);
                    }
                }
            }
        }

        let mut next_a = Air::default();
        let mut next_b = Air::default();
        let mut work_a = StepWork::default();
        let mut work_b = StepWork::default();

        for step in 0..8 {
            ref_air = ref_step(&ref_air, &ref_snow, dt);
            air_a.step_into(dt, &snow, &mut next_a, &mut work_a);
            air_b.step_into(dt, &snow, &mut next_b, &mut work_b);

            assert_eq!(air_a.cell_count(), ref_air.len(), "step {step}: cell count mismatch");
            assert_eq!(air_a.coords, air_b.coords, "step {step}: brick order must be deterministic");
            for (c, expected) in &ref_air {
                let got = air_a.get(*c);
                let got_b = air_b.get(*c);
                assert_eq!(got.to_array(), got_b.to_array(), "step {step} cell {c:?}: nondeterministic");
                let err = (got - *expected).length();
                assert!(err < 1e-5, "step {step} cell {c:?}: expected {expected:?}, got {got:?} (err {err})");
            }
        }
    }

    #[test]
    fn non_finite_and_zero_size_clumps_never_poison_air() {
        let mut s = Spray::new(100);
        // Healthy neighbor clump that must remain completely finite and undisturbed by poisoned siblings.
        s.clumps.push(Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::new(3.0, 0.0, 0.0), size: 0.0005, mass: 0.01 });
        let bad_cases = [
            Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::X * 5.0, size: 0.0, mass: 0.05 },
            Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::X * 5.0, size: -0.01, mass: 0.05 },
            Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::X * 5.0, size: f32::NAN, mass: 0.05 },
            Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::X * 5.0, size: f32::INFINITY, mass: 0.05 },
            Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::X * 5.0, size: f32::NEG_INFINITY, mass: 0.05 },
            Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::X * 5.0, size: 1e-30, mass: 0.05 },
            Clump { at: Vec3::new(f32::NAN, 2.0, 0.0), velocity: Vec3::X, size: 0.001, mass: 0.05 },
            Clump { at: Vec3::new(0.0, f32::INFINITY, 0.0), velocity: Vec3::X, size: 0.001, mass: 0.05 },
            Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::new(f32::NAN, 0.0, 0.0), size: 0.001, mass: 0.05 },
            Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::new(f32::NEG_INFINITY, 0.0, 0.0), size: 0.001, mass: 0.05 },
            Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::X * 5.0, size: 0.001, mass: f32::NAN },
            Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::X * 5.0, size: 0.001, mass: f32::INFINITY },
            Clump { at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::X * 5.0, size: 0.001, mass: -1.0 },
        ];
        for c in bad_cases {
            assert!(c.shadow().is_finite() && c.shadow() >= 0.0, "shadow poisoned for {c:?}");
            s.clumps.push(c);
        }
        // Also test non-finite limb and lump inputs.
        s.limbs.push(Limb { ends: [Vec3::NAN, Vec3::ZERO], thick: 0.1, velocity: Vec3::X });
        s.limbs.push(Limb { ends: [Vec3::ZERO, Vec3::Y], thick: f32::NAN, velocity: Vec3::X });
        s.lumps.push(Lump { id: 1, at: Vec3::new(0.0, 2.0, 0.0), velocity: Vec3::X, turn: Quat::IDENTITY, size: 0.0, rho: 120.0, spin: Vec3::ZERO, still: 0.0 });
        s.lumps.push(Lump { id: 2, at: Vec3::new(0.2, 2.0, 0.0), velocity: Vec3::X, turn: Quat::IDENTITY, size: f32::NAN, rho: 120.0, spin: Vec3::ZERO, still: 0.0 });

        for _ in 0..10 {
            let down = s.step_among(1.0 / 60.0, |_| 0.0, true);
            assert!(down.iter().all(|c| c.at.is_finite() && c.velocity.is_finite()));
            assert!(s.clumps.iter().all(|c| c.at.is_finite() && c.velocity.is_finite()));
            assert!(s.air.sum_all().is_finite());
            assert!(s.air.at(Vec3::new(0.0, 2.0, 0.0)).is_finite());
            assert!(s.air.at(Vec3::new(f32::NAN, 0.0, 0.0)) == Vec3::ZERO);
            assert!(s.air.at(Vec3::new(f32::INFINITY, 0.0, 0.0)) == Vec3::ZERO);
        }
        assert!(s.air.cell_count() > 0, "healthy clump should still move air");
        assert!(s.air.sum_all().is_finite());

        // Empty-grid and non-finite dt edge cases.
        let mut empty = Spray::new(10);
        assert!(empty.step_among(1.0 / 60.0, |_| 0.0, false).is_empty());
        assert!(empty.step_among(0.0, |_| 0.0, false).is_empty());
        assert!(empty.step_among(f32::NAN, |_| 0.0, false).is_empty());
        assert!(empty.step_among(-1.0, |_| 0.0, false).is_empty());
        assert_eq!(empty.air.cell_count(), 0);
        assert_eq!(empty.air.at(Vec3::ZERO), Vec3::ZERO);

        // Standalone Clump::shadow edge cases.
        assert_eq!(Clump { at: Vec3::ZERO, velocity: Vec3::ZERO, size: 0.0, mass: 1.0 }.shadow(), 0.0);
        assert_eq!(Clump { at: Vec3::ZERO, velocity: Vec3::ZERO, size: -1.0, mass: 1.0 }.shadow(), 0.0);
        assert_eq!(Clump { at: Vec3::ZERO, velocity: Vec3::ZERO, size: f32::NAN, mass: 1.0 }.shadow(), 0.0);
        assert_eq!(Clump { at: Vec3::ZERO, velocity: Vec3::ZERO, size: f32::INFINITY, mass: 1.0 }.shadow(), 0.0);
        assert_eq!(Clump { at: Vec3::ZERO, velocity: Vec3::ZERO, size: 0.001, mass: f32::NAN }.shadow(), 0.0);
        assert_eq!(Clump { at: Vec3::ZERO, velocity: Vec3::ZERO, size: 0.001, mass: f32::INFINITY }.shadow(), 0.0);
        assert!((Clump { at: Vec3::ZERO, velocity: Vec3::ZERO, size: 0.001, mass: 0.01 }.shadow() - 0.125).abs() < 1e-6);
    }

    #[test]
    fn scratch_buffers_and_limb_semantics() {
        let mut s = Spray::new(100);
        for _ in 0..5 {
            s.clumps.push(Clump { at: Vec3::new(0.0, 1.0, 0.0), velocity: Vec3::X * 4.0, size: 0.0005, mass: 0.02 });
            s.limbs.push(Limb { ends: [Vec3::ZERO, Vec3::Y * 1.6], thick: 0.1, velocity: Vec3::X * 3.0 });
            s.step_among(1.0 / 60.0, |_| 0.0, false);
            assert!(s.limbs.is_empty(), "limbs must be cleared after step");
            assert!(s.limbs.capacity() >= 1, "limbs allocation should be reused");
        }
        let snow_cap = s.snow.bricks.capacity();
        assert!(snow_cap >= 1);
        for _ in 0..5 {
            s.clumps.clear();
            s.clumps.push(Clump { at: Vec3::new(0.0, 1.0, 0.0), velocity: Vec3::X * 4.0, size: 0.0005, mass: 0.02 });
            s.step_among(1.0 / 60.0, |_| 0.0, false);
        }
        assert_eq!(s.snow.bricks.capacity(), snow_cap, "steady-state snow grid must not reallocate");
    }
}
