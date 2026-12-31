//! Finding a way on foot, and walking it with the whole body.
//!
//! [`Route::find`] looks for the quickest way over any [`WorldQuery`]: round
//! walls, over low ones, up high ones, down ledges, across gaps and through
//! water. Every leg knows its [`Move`], its time and the stamina it takes, so a
//! tired body goes round what a fresh one climbs.
//!
//! [`Pilot`] then works the hero's own controls ([`AvatarInput`]). Whoever it
//! steers runs, vaults, climbs, leaps, rolls and swims by the rules the player
//! has. Who wants to go where, and why, is somebody else's business.

use crate::avatar::{Avatar, AvatarInput};
use crate::math::xz;
use crate::{AvatarMode, WorldQuery};
use bevy_math::{Vec2, Vec3};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// How a leg of the way is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    Run,
    /// Over something up to the chest.
    Vault,
    Climb,
    Drop,
    /// Across a gap.
    Leap,
    Swim,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leg {
    pub from: Vec3,
    pub to: Vec3,
    pub by: Move,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Route {
    pub legs: Vec<Leg>,
    /// Seconds at a jog.
    pub time: f32,
    /// Stamina the moves take, from 0 to 1.
    pub effort: f32,
    /// False when it only gets closer.
    pub whole: bool,
}

/// Grid the search walks on, metres.
const CELL: f32 = 1.0;
/// What a foot steps up without a move.
const STEP: f32 = 0.45;
const VAULT: f32 = 1.3;
const CLIMB: f32 = 7.0;
const DROP: f32 = 7.0;
const JOG: f32 = 4.2;
/// Water deeper than this is swum.
const DEEP: f32 = 1.35;
/// Feet under the surface when swimming.
const FLOAT: f32 = 1.42;
/// Places a search looks at before it settles for the nearest it has come.
const SEARCH: usize = 3500;
/// Places a [`Pilot`] looks at in one tick. A long search goes on in the next ones, so that
/// nobody's thinking holds up a frame.
const PER_TICK: usize = 60;
/// Hard step cap for straight-line `walk` / `swims` probes.
const MAX_LINE_STEPS: usize = 4096;

/// Sentinel for "no parent" in the arena.
const NO_NODE: u32 = u32::MAX;

/// Stamina for climbing `rise` metres.
#[must_use]
pub fn climb_effort(rise: f32) -> f32 {
    0.1 + rise / 2.2 * 0.15
}

type Key = (i32, i32, i32);

#[inline]
fn key(p: Vec3) -> Key {
    ((p.x / CELL).round() as i32, (p.z / CELL).round() as i32, (p.y * 2.0).round() as i32)
}

#[inline]
fn hash_key(k: Key) -> usize {
    let h = (k.0 as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (k.1 as u32 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (k.2 as u32 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 32) as usize
}

/// What is found at a spot when coming from height `y`.
#[derive(Clone, Copy, Debug)]
enum Spot {
    /// Feet here.
    Land(f32),
    /// Floating, feet here.
    Water(f32),
    /// Unwalkable because the ground rises above step height.
    ShutHigh,
    /// Unwalkable because a solid blocks standing at `g + STEP` (or non-finite).
    ShutBlocked,
}

const GRID_SIDE: usize = 256;
const GRID_LEN: usize = GRID_SIDE * GRID_SIDE;
const EPOCH_MASK: u16 = 0x1FFF;
const KIND_SHIFT: u16 = 13;
const KIND_LAND: u16 = 1 << KIND_SHIFT;
const KIND_WATER: u16 = 2 << KIND_SHIFT;
const KIND_SHUT_HIGH: u16 = 3 << KIND_SHIFT;
const KIND_SHUT_BLOCKED: u16 = 4 << KIND_SHIFT;

/// 8-byte packed cache entry for a queried 0.5 m lattice `(x, z, y)` spot.
/// Covers a 128 m × 128 m window around the search origin without wrap collisions.
#[derive(Clone, Copy, Debug, Default)]
struct SpotSlot {
    /// Low 13 bits = epoch; top 3 bits = `Spot` discriminant.
    epoch_kind: u16,
    /// Quantized input `y` in 1/64 m units (range ±511 m).
    y_q: i16,
    /// Cached ground or water height.
    val: f32,
}

impl SpotSlot {
    #[inline]
    fn quantize_y(y: f32) -> Option<i16> {
        let q = (y * 64.0).round();
        (q >= f32::from(i16::MIN) && q <= f32::from(i16::MAX)).then_some(q as i16)
    }

    #[inline]
    fn pack(epoch: u16, y_q: i16, spot: Spot) -> Self {
        let (kind, val) = match spot {
            Spot::Land(g) => (KIND_LAND, g),
            Spot::Water(w) => (KIND_WATER, w),
            Spot::ShutHigh => (KIND_SHUT_HIGH, 0.0),
            Spot::ShutBlocked => (KIND_SHUT_BLOCKED, 0.0),
        };
        Self { epoch_kind: (epoch & EPOCH_MASK) | kind, y_q, val }
    }

    #[inline]
    fn match_spot(self, epoch: u16, y_q: i16, y: f32) -> Option<Spot> {
        if (self.epoch_kind & EPOCH_MASK) != epoch {
            return None;
        }
        let spot = match self.epoch_kind & !EPOCH_MASK {
            KIND_LAND => Spot::Land(self.val),
            KIND_WATER => Spot::Water(self.val),
            KIND_SHUT_HIGH => Spot::ShutHigh,
            KIND_SHUT_BLOCKED => Spot::ShutBlocked,
            _ => return None,
        };
        if self.y_q == y_q {
            return Some(spot);
        }
        let y_in = f32::from(self.y_q) * (1.0 / 64.0);
        if let Spot::Land(g) = spot
            && y <= y_in
            && g <= y + STEP
            && g >= y_in - 1.0
            && g >= y - 1.0
        {
            return Some(spot);
        }
        None
    }
}

/// Generation-stamped packed 0.5 m grid cache covering 128 m × 128 m (1 m vertices + 0.5 m midpoints).
#[derive(Clone, Debug, Default)]
struct SpotCache {
    epoch: u16,
    origin2: (i32, i32),
    grid: Vec<SpotSlot>,
}

/// Maximum absolute coordinate (m) eligible for integer half-cell lattice indexing.
const MAX_HALF_COORD: f32 = 5.0e8;

impl SpotCache {
    fn reset(&mut self, center_cell: (i32, i32)) {
        self.origin2 = (
            center_cell.0.wrapping_mul(2).wrapping_sub(GRID_SIDE as i32 / 2),
            center_cell.1.wrapping_mul(2).wrapping_sub(GRID_SIDE as i32 / 2),
        );
        if self.grid.len() != GRID_LEN {
            self.grid = vec![SpotSlot::default(); GRID_LEN];
            self.epoch = 1;
            return;
        }
        self.epoch = self.epoch.wrapping_add(1) & EPOCH_MASK;
        if self.epoch == 0 {
            self.grid.fill(SpotSlot::default());
            self.epoch = 1;
        }
    }

    #[inline]
    fn spot_half(&mut self, world: &dyn WorldQuery, t: f32, ix2: i32, iz2: i32, y: f32) -> Spot {
        if !y.is_finite() {
            return Spot::ShutBlocked;
        }
        let q = Vec2::new(ix2 as f32 * 0.5, iz2 as f32 * 0.5);
        if self.grid.len() == GRID_LEN
            && let Some(y_q) = SpotSlot::quantize_y(y)
        {
            let dx2 = ix2.wrapping_sub(self.origin2.0);
            let dz2 = iz2.wrapping_sub(self.origin2.1);
            if (dx2 as u32) < GRID_SIDE as u32 && (dz2 as u32) < GRID_SIDE as u32 {
                let idx = (dx2 as usize) | ((dz2 as usize) << 8);
                if let Some(hit) = self.grid[idx].match_spot(self.epoch, y_q, y) {
                    return hit;
                }
                let s = query_spot_uncached(world, t, q, y);
                self.grid[idx] = SpotSlot::pack(self.epoch, y_q, s);
                return s;
            }
        }
        query_spot_uncached(world, t, q, y)
    }

    #[inline]
    fn spot(&mut self, world: &dyn WorldQuery, t: f32, q: Vec2, y: f32) -> Spot {
        if !q.is_finite() || !y.is_finite() {
            return Spot::ShutBlocked;
        }
        if q.x.abs() <= MAX_HALF_COORD && q.y.abs() <= MAX_HALF_COORD {
            let sx = q.x * 2.0;
            let sz = q.y * 2.0;
            let rx = sx.round();
            let rz = sz.round();
            if (sx - rx).abs() < 1e-4 && (sz - rz).abs() < 1e-4 {
                return self.spot_half(world, t, rx as i32, rz as i32, y);
            }
        }
        query_spot_uncached(world, t, q, y)
    }
}

#[inline]
fn query_spot_uncached(world: &dyn WorldQuery, t: f32, q: Vec2, y: f32) -> Spot {
    if !q.is_finite() || !y.is_finite() {
        return Spot::ShutBlocked;
    }
    let g = world.ground_below(Vec3::new(q.x, y + STEP, q.y));
    if !g.is_finite() {
        return Spot::ShutBlocked;
    }
    if g > y + STEP + 0.05 {
        return Spot::ShutHigh;
    }
    if let Some(level) = world.calm_water(Vec3::new(q.x, g.max(y - 1.0) + 0.9, q.y), t)
        && level.is_finite()
        && level - g >= DEEP
        && (level - FLOAT).is_finite()
    {
        return Spot::Water(level - FLOAT);
    }
    if world.blocked(Vec3::new(q.x, g + STEP, q.y), 0.36) {
        return Spot::ShutBlocked;
    }
    Spot::Land(g)
}

/// Generation-stamped open-addressed table mapping `Key -> arena index`.
#[derive(Clone, Copy, Debug, Default)]
struct KeySlot {
    epoch: u32,
    key: Key,
    idx: u32,
}

#[derive(Clone, Debug, Default)]
struct KeyMap {
    epoch: u32,
    len: usize,
    slots: Vec<KeySlot>,
}

impl KeyMap {
    fn reset(&mut self) {
        self.len = 0;
        if self.slots.is_empty() {
            self.slots = vec![KeySlot::default(); 8192];
            self.epoch = 1;
            return;
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.slots.fill(KeySlot::default());
            self.epoch = 1;
        }
    }

    #[inline]
    fn get(&self, key: Key) -> Option<u32> {
        let mask = self.slots.len() - 1;
        let mut pos = hash_key(key) & mask;
        loop {
            let slot = self.slots[pos];
            if slot.epoch != self.epoch {
                return None;
            }
            if slot.key == key {
                return Some(slot.idx);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(8192);
        let mut fresh = vec![KeySlot::default(); new_cap];
        let mask = new_cap - 1;
        let epoch = self.epoch;
        for slot in &self.slots {
            if slot.epoch == epoch {
                let mut pos = hash_key(slot.key) & mask;
                while fresh[pos].epoch == epoch {
                    pos = (pos + 1) & mask;
                }
                fresh[pos] = *slot;
            }
        }
        self.slots = fresh;
    }

    #[inline]
    fn insert(&mut self, key: Key, idx: u32) {
        if (self.len + 1) * 2 >= self.slots.len() {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut pos = hash_key(key) & mask;
        loop {
            let slot = &mut self.slots[pos];
            if slot.epoch != self.epoch {
                *slot = KeySlot { epoch: self.epoch, key, idx };
                self.len += 1;
                return;
            }
            if slot.key == key {
                slot.idx = idx;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }
}

#[inline]
fn line_steps(len: f32, spacing: f32) -> Option<usize> {
    if !len.is_finite() || len < 0.0 || !spacing.is_finite() || spacing <= 0.0 {
        return None;
    }
    let steps = (len / spacing).ceil();
    if !steps.is_finite() || steps > MAX_LINE_STEPS as f32 {
        return None;
    }
    Some(steps.max(1.0) as usize)
}

struct Eye<'a> {
    world: &'a dyn WorldQuery,
    t: f32,
    cache: Option<&'a mut SpotCache>,
}

impl Eye<'_> {
    #[inline]
    fn spot(&mut self, q: Vec2, y: f32) -> Spot {
        if let Some(cache) = self.cache.as_deref_mut() {
            cache.spot(self.world, self.t, q, y)
        } else {
            query_spot_uncached(self.world, self.t, q, y)
        }
    }

    #[inline]
    fn spot_half(&mut self, ix2: i32, iz2: i32, y: f32) -> Spot {
        if let Some(cache) = self.cache.as_deref_mut() {
            cache.spot_half(self.world, self.t, ix2, iz2, y)
        } else {
            query_spot_uncached(self.world, self.t, Vec2::new(ix2 as f32 * 0.5, iz2 as f32 * 0.5), y)
        }
    }

    /// Too steep to walk up.
    #[inline]
    fn steep(&self, q: Vec2, y: f32) -> bool {
        if !q.is_finite() || !y.is_finite() {
            return true;
        }
        let h = self.world.height(q.x, q.y);
        if !h.is_finite() {
            return true;
        }
        if (h - y).abs() >= 0.1 {
            return false;
        }
        let ny = self.world.normal(q.x, q.y).y;
        !ny.is_finite() || ny < 0.68
    }

    /// Feet at the end when `a` to `b` can simply be walked.
    fn walk(&mut self, a: Vec3, b: Vec2) -> Option<f32> {
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        let d = b - xz(a);
        let n = line_steps(d.length(), 0.4)?;
        let mut y = a.y;
        let inv_n = 1.0 / n as f32;
        for k in 1..=n {
            let q = xz(a) + d * (k as f32 * inv_n);
            match self.spot(q, y) {
                Spot::Land(g) if g.is_finite() && g > y - STEP - 0.05 && !(g > y + 0.05 && self.steep(q, g)) => y = g,
                _ => return None,
            }
        }
        Some(y)
    }

    fn swims(&mut self, a: Vec3, b: Vec2) -> bool {
        if !a.is_finite() || !b.is_finite() {
            return false;
        }
        let d = b - xz(a);
        let Some(n) = line_steps(d.length(), 0.5) else {
            return false;
        };
        let inv_n = 1.0 / n as f32;
        for k in 1..=n {
            if !matches!(self.spot(xz(a) + d * (k as f32 * inv_n), a.y), Spot::Water(_)) {
                return false;
            }
        }
        true
    }

    /// Everything one move from `p` reaches: where, how, seconds and effort.
    #[allow(clippy::too_many_arguments)]
    fn moves(
        &mut self,
        p: Vec3,
        wet: bool,
        cur_cost: f32,
        seen: &[Seen],
        index: &KeyMap,
        out: &mut Vec<(Vec3, bool, Move, f32, f32)>,
    ) {
        let in_half_range = p.x.abs() <= MAX_HALF_COORD && p.z.abs() <= MAX_HALF_COORD;
        let home = Vec2::new((p.x / CELL).round(), (p.z / CELL).round());
        let (hx, hz, hx2, hz2) = if in_half_range {
            let hx = home.x as i32;
            let hz = home.y as i32;
            (hx, hz, hx.wrapping_mul(2), hz.wrapping_mul(2))
        } else {
            (0, 0, 0, 0)
        };
        let p_on_grid = in_half_range && (p.x - home.x * CELL).abs() < 1e-3 && (p.z - home.y * CELL).abs() < 1e-3;
        const DIRS: [(i32, i32); 8] = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)];
        for (k, &(dx, dz)) in DIRS.iter().enumerate() {
            let step = Vec2::new(dx as f32, dz as f32);
            let q = if in_half_range {
                Vec2::new(hx.wrapping_add(dx) as f32 * CELL, hz.wrapping_add(dz) as f32 * CELL)
            } else {
                (home + step) * CELL
            };
            let q_half = in_half_range
                .then(|| hx2.checked_add(dx.checked_mul(2)?).zip(hz2.checked_add(dz.checked_mul(2)?)))
                .flatten();
            let gap = if p_on_grid {
                if k < 4 { CELL } else { CELL * std::f32::consts::SQRT_2 }
            } else {
                q.distance(xz(p))
            };
            if !gap.is_finite() {
                continue;
            }
            let at = |y: f32| Vec3::new(q.x, y, q.y);
            // Water carries the feet a little higher.
            let y_query = p.y + if wet { 0.15 } else { 0.0 };
            let spot = if let Some((qx2, qz2)) = q_half {
                self.spot_half(qx2, qz2, y_query)
            } else {
                self.spot(q, y_query)
            };
            if wet {
                match spot {
                    Spot::Water(y) => out.push((at(y), true, Move::Swim, gap / 1.5, 0.0)),
                    Spot::Land(g) => out.push((at(g), false, Move::Swim, gap / 1.5, 0.0)),
                    // Out over the edge of a pool or a pier.
                    Spot::ShutHigh | Spot::ShutBlocked if k < 4 => {
                        let top = self.world.ground_below(Vec3::new(q.x, p.y + FLOAT + 1.2, q.y));
                        if top.is_finite()
                            && top > p.y + FLOAT - 0.25
                            && !self.world.blocked(Vec3::new(q.x, top + STEP, q.y), 0.36)
                        {
                            out.push((at(top), false, Move::Vault, 1.2, 0.0));
                        }
                    }
                    Spot::ShutHigh | Spot::ShutBlocked => {}
                }
                continue;
            }
            // Prune any neighbor already reached at least as cheaply as the fastest possible Run.
            if let Spot::Land(g) = spot
                && (g - p.y).abs() <= STEP + 0.05
                && let Some(idx) = index.get(key(at(g)))
                && seen[idx as usize].cost <= cur_cost + gap / JOG
            {
                continue;
            }
            if k >= 4 && matches!(spot, Spot::ShutBlocked) {
                continue;
            }
            // In from a bank.
            if let Spot::Water(y) = spot {
                let bank = xz(p).lerp(q, 0.4);
                if self.walk(p, bank).is_some() {
                    out.push((at(y), true, Move::Swim, gap / 1.5, 0.0));
                }
            } else if let Spot::Land(g_end) = spot {
                if p_on_grid && g_end > p.y - STEP - 0.05
                    && let Some((mx2, mz2)) = hx2.checked_add(dx).zip(hz2.checked_add(dz))
                {
                    // Single cached 0.5 m midpoint check: 0.36 m capsules at p, mid, and q
                    // overlap continuously across both cardinal (0.50 m) and diagonal (0.707 m) steps.
                    let mid = Vec2::new(mx2 as f32 * 0.5, mz2 as f32 * 0.5);
                    if let Spot::Land(g_mid) = self.spot_half(mx2, mz2, p.y)
                        && g_mid.is_finite()
                        && g_mid > p.y - STEP - 0.05
                        && g_mid <= p.y + STEP + 0.05
                        && !(g_mid > p.y + 0.05 && self.steep(mid, g_mid))
                        && g_end > g_mid - STEP - 0.05
                        && g_end <= g_mid + STEP + 0.05
                        && !(g_end > g_mid + 0.05 && self.steep(q, g_end))
                    {
                        out.push((at(g_end), false, Move::Run, gap / JOG, 0.0));
                        continue;
                    }
                } else if let Some(y) = self.walk(p, q) {
                    out.push((at(y), false, Move::Run, gap / JOG, 0.0));
                    continue;
                }
            } else if matches!(spot, Spot::ShutHigh)
                && let Some(y) = self.walk(p, q)
            {
                out.push((at(y), false, Move::Run, gap / JOG, 0.0));
                continue;
            }
            if k >= 4 {
                // Moves go straight at things.
                continue;
            }
            let dir = step;
            // What stands in the way, and how high it is.
            let wall = (1..=5)
                .map(|i| xz(p).lerp(q, i as f32 / 5.0))
                .find(|&b| self.world.solid(Vec3::new(b.x, p.y + STEP + 0.06, b.y)));
            if let Some(b) = wall {
                // Far enough in to be past the edge.
                let b = b + dir * 0.06;
                let top = |reach: f32| {
                    let h = self.world.ground_below(Vec3::new(b.x, p.y + reach, b.y));
                    (h.is_finite() && h > p.y + STEP).then_some(h)
                };
                let Some(t) = top(VAULT).or_else(|| top(CLIMB)) else { continue };
                let rise = t - p.y;
                if self.world.blocked(Vec3::new(b.x, t + 0.1, b.y), 0.3)
                    || self.world.solid(Vec3::new(p.x, t + 1.0, p.z))
                {
                    continue;
                }
                let (by, time, effort) = if rise <= VAULT {
                    (Move::Vault, 0.7, 0.0)
                } else {
                    (Move::Climb, rise / 2.2 + 0.9, climb_effort(rise))
                };
                // On top, or straight down the other side of something thin.
                let over = if let Some((qx2, qz2)) = q_half {
                    self.spot_half(qx2, qz2, t)
                } else {
                    self.spot(q, t)
                };
                match over {
                    Spot::Land(y) if t - y <= DROP => {
                        out.push((at(y), false, by, time + (t - y).max(0.0) * 0.2, effort));
                    }
                    Spot::Water(y) => out.push((at(y), true, by, time + 0.5, effort)),
                    _ => {}
                }
                continue;
            }
            if let Spot::Land(y) = spot
                && y < p.y - STEP
            {
                let fall = p.y - y;
                if fall <= DROP {
                    // Nobody likes a long fall.
                    out.push((at(y), false, Move::Drop, 0.4 + fall * 0.15 + (fall - 3.0).max(0.0) * 3.0, 0.0));
                }
            }
            if matches!(spot, Spot::Water(_)) || matches!(spot, Spot::Land(y) if y < p.y - 1.0) {
                for far in [2, 3] {
                    let q_far = if in_half_range
                        && let Some((fx, fz)) = dx.checked_mul(far).and_then(|ox| hx.checked_add(ox))
                            .zip(dz.checked_mul(far).and_then(|oz| hz.checked_add(oz)))
                    {
                        Vec2::new(fx as f32 * CELL, fz as f32 * CELL)
                    } else {
                        (home + dir * far as f32) * CELL
                    };
                    if !q_far.is_finite() {
                        continue;
                    }
                    let clear = (1..=6).all(|i| {
                        let m = xz(p).lerp(q_far, i as f32 / 6.0);
                        !self.world.blocked(Vec3::new(m.x, p.y + 0.6, m.y), 0.36)
                    });
                    let land_spot = if in_half_range
                        && let Some((qx2_far, qz2_far)) = dx
                            .checked_mul(2 * far)
                            .and_then(|ox| hx2.checked_add(ox))
                            .zip(dz.checked_mul(2 * far).and_then(|oz| hz2.checked_add(oz)))
                    {
                        self.spot_half(qx2_far, qz2_far, p.y)
                    } else {
                        self.spot(q_far, p.y)
                    };
                    if let Spot::Land(y) = land_spot
                        && clear
                        && y > p.y - 1.5
                    {
                        out.push((Vec3::new(q_far.x, y, q_far.y), false, Move::Leap, 0.35 + far as f32 / 7.0, 0.12));
                        break;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Seen {
    at: Vec3,
    cost: f32,
    time: f32,
    effort: f32,
    from: u32,
    wet: bool,
    by: Move,
    done: bool,
}

/// Reusable arena, open-set, hash index, and spot grid cache across searches.
#[derive(Clone, Debug, Default)]
struct SearchScratch {
    seen: Vec<Seen>,
    index: KeyMap,
    open: BinaryHeap<(Reverse<u32>, u32)>,
    spots: SpotCache,
    next: Vec<(Vec3, bool, Move, f32, f32)>,
}

impl SearchScratch {
    fn reset(&mut self, origin: (i32, i32)) {
        self.seen.clear();
        self.index.reset();
        self.open.clear();
        self.spots.reset(origin);
        self.next.clear();
    }
}

thread_local! {
    static ROUTE_SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::default());
}

/// A search for a [`Route`] that can stop and go on later.
#[derive(Clone, Debug)]
struct Search {
    to: Vec3,
    stamina: f32,
    shun: Vec<Vec3>,
    t: f32,
    scratch: Box<SearchScratch>,
    /// The nearest place so far: (heuristic, arena index).
    best: (f32, u32),
    looked: usize,
    whole: bool,
}

#[inline]
fn guess(p: Vec3, to: Vec3) -> f32 {
    p.distance(to) / JOG * 1.1
}

#[inline]
fn order(f: f32) -> Reverse<u32> {
    Reverse((f.max(0.0) * 1000.0) as u32)
}

impl Search {
    fn new(
        world: &dyn WorldQuery,
        from: Vec3,
        to: Vec3,
        stamina: f32,
        shun: &[Vec3],
        t: f32,
        scratch: Option<Box<SearchScratch>>,
    ) -> Result<Self, (Route, Option<Box<SearchScratch>>)> {
        if !from.is_finite()
            || !to.is_finite()
            || !stamina.is_finite()
            || !t.is_finite()
            || !world.ground_below(Vec3::new(from.x, from.y + STEP, from.z)).is_finite()
        {
            return Err((Route::default(), scratch));
        }
        let first = guess(from, to);
        if !first.is_finite() {
            return Err((Route::default(), scratch));
        }
        let mut scratch = scratch.unwrap_or_else(|| Box::new(SearchScratch::default()));
        let start = key(from);
        let mid_x = if from.x.abs() <= MAX_HALF_COORD {
            (from.x + (to.x - from.x).clamp(-64.0, 64.0) * 0.5).round() as i32
        } else {
            0
        };
        let mid_z = if from.z.abs() <= MAX_HALF_COORD {
            (from.z + (to.z - from.z).clamp(-64.0, 64.0) * 0.5).round() as i32
        } else {
            0
        };
        scratch.reset((mid_x, mid_z));
        let mut eye = Eye { world, t, cache: Some(&mut scratch.spots) };
        let wet = matches!(eye.spot(xz(from), from.y), Spot::Water(_));
        let straight = if wet {
            None
        } else {
            eye.walk(from, xz(to)).filter(|y| y.is_finite() && (y - to.y).abs() < 1.5)
        };
        let clean_shun: Vec<Vec3> = shun.iter().copied().filter(|p| p.is_finite()).collect();
        if let (Some(y), true) = (straight, clean_shun.is_empty()) {
            let to = to.with_y(y);
            let time = from.distance(to) / JOG;
            if time.is_finite() {
                return Err((
                    Route { legs: vec![Leg { from, to, by: Move::Run }], time, effort: 0.0, whole: true },
                    Some(scratch),
                ));
            }
        }
        scratch.seen.push(Seen {
            at: from,
            cost: 0.0,
            time: 0.0,
            effort: 0.0,
            from: NO_NODE,
            wet,
            by: Move::Run,
            done: false,
        });
        scratch.index.insert(start, 0);
        scratch.open.push((order(first), 0));
        Ok(Self {
            to,
            stamina: stamina.clamp(0.0, 1.0),
            shun: clean_shun,
            t,
            scratch,
            best: (first, 0),
            looked: 0,
            whole: false,
        })
    }

    /// Looks at up to `places` more of them. True when it is over.
    fn go_on(&mut self, world: &dyn WorldQuery, places: usize) -> bool {
        let to = self.to;
        if !to.is_finite() || !self.stamina.is_finite() || !self.t.is_finite() {
            return true;
        }
        // Being tired makes every effort dearer.
        let price = 2.0 + 14.0 * (1.0 - self.stamina.clamp(0.0, 1.0)).powi(2);
        let until = self.looked.saturating_add(places);
        let scratch = &mut *self.scratch;
        let has_shun = !self.shun.is_empty();
        while self.looked < until {
            let Some((_, cur_idx)) = scratch.open.pop() else { return true };
            let s = &mut scratch.seen[cur_idx as usize];
            if std::mem::replace(&mut s.done, true) {
                continue;
            }
            let (at, wet, cost, time, effort) = (s.at, s.wet, s.cost, s.time, s.effort);
            let left = guess(at, to);
            if left.is_finite() && left < self.best.0 {
                self.best = (left, cur_idx);
            }
            if xz(at).distance(xz(to)) < CELL * 0.8 && (at.y - to.y).abs() < 1.6 {
                (self.best, self.whole) = ((0.0, cur_idx), true);
                return true;
            }
            self.looked += 1;
            if self.looked > SEARCH {
                return true;
            }
            scratch.next.clear();
            {
                let mut eye = Eye { world, t: self.t, cache: Some(&mut scratch.spots) };
                eye.moves(at, wet, cost, &scratch.seen, &scratch.index, &mut scratch.next);
            }
            for &(q, wet, by, sec, eff) in &scratch.next {
                if !q.is_finite() || !sec.is_finite() || !eff.is_finite() || sec < 0.0 || eff < 0.0 {
                    continue;
                }
                if eff > 0.0 && eff > self.stamina - 0.03 {
                    continue;
                }
                let bad = has_shun && self.shun.iter().any(|s| s.distance_squared(q) < 0.6);
                let c = cost + sec + eff * price + if bad { 25.0 } else { 0.0 };
                let h = guess(q, to);
                let total_time = time + sec;
                let total_effort = effort + eff;
                if !c.is_finite()
                    || !h.is_finite()
                    || !(c + h).is_finite()
                    || !total_time.is_finite()
                    || !total_effort.is_finite()
                {
                    continue;
                }
                let kq = key(q);
                let node = Seen {
                    at: q,
                    cost: c,
                    time: total_time,
                    effort: total_effort,
                    from: cur_idx,
                    wet,
                    by,
                    done: false,
                };
                if let Some(existing) = scratch.index.get(kq) {
                    if existing == cur_idx || scratch.seen[existing as usize].cost <= c {
                        continue;
                    }
                    scratch.seen[existing as usize] = node;
                    scratch.open.push((order(c + h), existing));
                } else {
                    let next_idx = scratch.seen.len() as u32;
                    scratch.seen.push(node);
                    scratch.index.insert(kq, next_idx);
                    scratch.open.push((order(c + h), next_idx));
                }
            }
        }
        false
    }

    fn route(&mut self, world: &dyn WorldQuery) -> Route {
        let scratch = &mut *self.scratch;
        let seen = &scratch.seen;
        let Some(end) = seen.get(self.best.1 as usize).copied() else {
            return Route::default();
        };
        let mut legs = Vec::new();
        let mut idx = self.best.1;
        let limit = seen.len();
        let mut steps = 0usize;
        while let Some(cur) = seen.get(idx as usize) {
            if cur.from == NO_NODE || steps >= limit {
                break;
            }
            let Some(prev) = seen.get(cur.from as usize) else {
                break;
            };
            legs.push(Leg { from: prev.at, to: cur.at, by: cur.by });
            idx = cur.from;
            steps += 1;
        }
        legs.reverse();
        if self.whole
            && let Some(l) = legs.last_mut()
            && l.by == Move::Run
        {
            (l.to.x, l.to.z) = (self.to.x, self.to.z);
        }
        let mut eye = Eye { world, t: self.t, cache: Some(&mut scratch.spots) };
        Route {
            legs: pull(&mut eye, legs),
            time: if end.time.is_finite() { end.time } else { 0.0 },
            effort: if end.effort.is_finite() { end.effort } else { 0.0 },
            whole: self.whole,
        }
    }

    fn finish(mut self, world: &dyn WorldQuery) -> (Route, Box<SearchScratch>) {
        let route = self.route(world);
        (route, self.scratch)
    }
}

impl Route {
    /// The best way from `from` to `to` for a body with this much `stamina`
    /// (0 to 1). `shun` holds spots where it got stuck before.
    #[must_use]
    pub fn find(world: &dyn WorldQuery, from: Vec3, to: Vec3, stamina: f32, shun: &[Vec3], t: f32) -> Self {
        if !from.is_finite()
            || !to.is_finite()
            || !stamina.is_finite()
            || !t.is_finite()
            || !world.ground_below(Vec3::new(from.x, from.y + STEP, from.z)).is_finite()
        {
            return Self::default();
        }
        let pooled = ROUTE_SCRATCH.with(|cell| {
            cell.try_borrow_mut().ok().map(|mut guard| Box::new(std::mem::take(&mut *guard)))
        });
        let (route, returned) = match Search::new(world, from, to, stamina, shun, t, pooled) {
            Ok(mut s) => {
                while !s.go_on(world, SEARCH) {}
                let (route, scratch) = s.finish(world);
                (route, Some(scratch))
            }
            Err((straight, scratch)) => (straight, scratch),
        };
        if let Some(scratch) = returned {
            let _ = ROUTE_SCRATCH.try_with(|cell| {
                if let Ok(mut guard) = cell.try_borrow_mut() {
                    *guard = *scratch;
                }
            });
        }
        route
    }

    pub fn has(&self, by: Move) -> bool {
        self.legs.iter().any(|l| l.by == by)
    }
}

/// Cuts the corners the grid made.
fn pull(eye: &mut Eye, legs: Vec<Leg>) -> Vec<Leg> {
    let mut out: Vec<Leg> = Vec::with_capacity(legs.len());
    for l in legs {
        if let Some(p) = out.last_mut()
            && p.by == l.by
            && match l.by {
                Move::Run => eye.walk(p.from, xz(l.to)).is_some_and(|y| (y - l.to.y).abs() < 0.5),
                Move::Swim => eye.swims(p.from, xz(l.to)),
                _ => false,
            }
        {
            p.to = l.to;
            continue;
        }
        out.push(l);
    }
    out
}

/// What the mind asks of the body.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Want {
    pub go: Option<Vec3>,
    /// Metres a second on foot. Above a jog it sprints, while breath lasts.
    pub speed: f32,
    /// Which way to walk to get past others, instead of straight at the next
    /// corner. Only counts while running freely.
    pub around: Option<Vec2>,
    pub crouch: bool,
    /// Roll this way now.
    pub roll: Option<Vec2>,
    /// Stamina it means to keep for later, from 0 to 1.
    pub spare: f32,
    pub aim_pitch: f32,
}

/// Steers one [`Avatar`] along a [`Route`].
#[derive(Clone, Debug, Default)]
pub struct Pilot {
    route: Route,
    /// The way it is still looking for; until then it keeps to the old one.
    search: Option<Search>,
    /// Reusable buffers kept between replans so steady-state steering does not churn.
    scratch: Option<Box<SearchScratch>>,
    /// Searches in a row that found no way all the way.
    failed: u32,
    at: usize,
    goal: Option<Vec3>,
    planned: f32,
    /// Closest it came to the end of this leg, and when.
    near: (f32, f32),
    shun: Vec<Vec3>,
    winded: bool,
    jump: bool,
    roll: bool,
}

impl Pilot {
    /// The leg it is on.
    #[must_use]
    pub fn leg(&self) -> Option<&Leg> {
        self.route.legs.get(self.at)
    }

    #[must_use]
    pub fn route(&self) -> &Route {
        &self.route
    }

    /// Forgets the way, after being put somewhere else.
    pub fn reset(&mut self) {
        let scratch = self.scratch.take().or_else(|| self.search.take().map(|s| s.scratch));
        *self = Self::default();
        self.scratch = scratch;
    }

    /// The controls for this tick.
    pub fn drive(&mut self, a: &Avatar, world: &dyn WorldQuery, want: &Want, t: f32) -> AvatarInput {
        let mut out = AvatarInput { aim_pitch: want.aim_pitch, crouch: want.crouch, ..AvatarInput::default() };
        if !a.pos.is_finite() || !a.stamina.is_finite() || !t.is_finite() {
            return out;
        }
        let (was_jump, was_roll) = (std::mem::take(&mut self.jump), std::mem::take(&mut self.roll));
        if let Some(dir) = want.roll
            && !was_roll
            && a.grounded
            && a.mode != AvatarMode::Roll
        {
            (out.mv, out.dodge, self.roll) = (dir, true, true);
            return out;
        }
        self.winded = a.stamina < want.spare + if self.winded { 0.15 } else { 0.0 };
        let Some(go) = want.go.filter(|g| g.is_finite()) else {
            if let Some(s) = self.search.take() {
                self.scratch = Some(s.scratch);
            }
            (self.goal, self.at) = (None, self.route.legs.len());
            self.shun.clear();
            // Nobody stays hanging on a wall.
            out.crouch |= a.mode == AvatarMode::Climb && !was_jump;
            self.jump = out.crouch && a.mode == AvatarMode::Climb;
            return out;
        };
        let feet = a.grounded || matches!(a.mode, AvatarMode::Swim | AvatarMode::Dive);
        if feet && a.mode != AvatarMode::Roll {
            self.keep_planned(a, world, go, t);
        }
        let Some(leg) = self.leg().copied() else { return out };
        let to = xz(leg.to) - xz(a.pos);
        let ahead = to.try_normalize().unwrap_or(a.fwd2());
        let line = (xz(leg.to) - xz(leg.from)).try_normalize().unwrap_or(ahead);
        let jog = a.tuning.walk;
        let sprint = want.speed > jog + 0.1 && !self.winded;
        let pace = (want.speed / jog).clamp(0.0, 1.0);
        match leg.by {
            Move::Run | Move::Swim | Move::Drop => {
                let last = self.at + 1 == self.route.legs.len();
                let ease = if last { (to.length() / 0.6).min(1.0) } else { 1.0 };
                let free = leg.by == Move::Run && a.mode != AvatarMode::Swim;
                let dir = want.around.filter(|_| free).and_then(Vec2::try_normalize).unwrap_or(if leg.by == Move::Drop { line } else { ahead });
                out.mv = dir * ease * if free { pace } else { pace.max(0.6) };
                out.sprint = sprint;
            }
            Move::Vault | Move::Climb => {
                out.crouch = false;
                // Square to it, at the place chosen.
                let off = xz(leg.from) - xz(a.pos);
                let side = off - line * off.dot(line);
                let up = a.mode == AvatarMode::Climb;
                out.mv = if up || !a.grounded { line } else { (line + side * 2.0).normalize_or(line) };
                out.sprint = sprint && leg.by == Move::Vault;
                let edge = a.mode == AvatarMode::Swim && {
                    let p = xz(a.pos) + line * (a.tuning.radius + 0.5);
                    world.ground_below(Vec3::new(p.x, a.pos.y + FLOAT + 1.2, p.y)) > a.pos.y + FLOAT - 0.28
                };
                let ready = edge || a.grounded && (a.ledge_ahead(world, line, 0.4).is_some() || a.wall_ahead(world, line));
                if (ready || a.hanging()) && !was_jump {
                    (out.jump, self.jump) = (true, true);
                } else if a.mode == AvatarMode::Air {
                    // Holding on is what catches the wall.
                    out.jump = true;
                }
            }
            Move::Leap => {
                (out.mv, out.sprint, out.crouch) = (ahead, true, false);
                let edge = xz(a.pos) + ahead * 0.45;
                let open = world.ground_below(Vec3::new(edge.x, a.pos.y + 0.1, edge.y)) < a.pos.y - 0.5;
                if a.grounded && open && !was_jump {
                    (out.jump, self.jump) = (true, true);
                } else if !a.grounded {
                    out.jump = a.vel.y > 0.0;
                }
            }
        }
        // Rolls a hard landing off.
        if !a.grounded && a.mode == AvatarMode::Air && a.vel.y < -8.0 {
            out.crouch = a.pos.y - world.ground_below(a.pos) < -a.vel.y * 0.15;
        }
        out
    }

    fn keep_planned(&mut self, a: &Avatar, world: &dyn WorldQuery, go: Vec3, t: f32) {
        // Past the legs that are done.
        while let Some(leg) = self.leg() {
            let gap = xz(leg.to).distance(xz(a.pos));
            let level = (a.pos.y - leg.to.y).abs() < 0.8;
            let last = self.at + 1 == self.route.legs.len();
            let done = match leg.by {
                Move::Run => gap < if last { 0.15 } else { 0.5 },
                Move::Swim => gap < 0.7,
                _ => level && (gap < 0.7 || (xz(a.pos) - xz(leg.to)).dot(xz(leg.to) - xz(leg.from)) > 0.0),
            };
            if !done {
                break;
            }
            self.at += 1;
            self.near = (f32::MAX, t);
        }
        let far = a.pos.distance(go);
        let moved = self.goal.is_none_or(|g| g.distance(go) > 0.6 + far * 0.08);
        if let Some(leg) = self.leg() {
            let gap = leg.to.distance(a.pos);
            if gap < self.near.0 - 0.15 {
                self.near = (gap, t);
            }
        }
        let looking = self.search.is_some();
        let stuck = !looking && self.leg().is_some() && t - self.near.1 > 1.5;
        if stuck && let Some(leg) = self.leg().copied() {
            if self.shun.len() > 7 {
                self.shun.remove(0);
            }
            // The cell it could not get through: one step on from here.
            let on = (xz(leg.to) - xz(a.pos)).clamp_length_max(CELL);
            let c = if leg.by == Move::Run { a.pos + Vec3::new(on.x, 0.0, on.y) } else { leg.to };
            self.shun.push(Vec3::new((c.x / CELL).round() * CELL, c.y, (c.z / CELL).round() * CELL));
        }
        let ended = self.leg().is_none() && far > 0.6 && t - self.planned > 1.0;
        let old = t - self.planned > 4.0 && self.leg().is_some_and(|l| l.by == Move::Run);
        // Where there is no way it does not try again and again.
        let rest = if self.failed == 0 { 0.25 } else { (0.5 * self.failed as f32).min(3.0) };
        let rested = t - self.planned > rest;
        if !looking && (stuck || self.goal.is_none() || rested && (moved || ended || old)) {
            if self.goal.is_none_or(|g| g.distance(go) > 6.0) {
                self.shun.clear();
            }
            (self.goal, self.planned) = (Some(go), t);
            let scratch = self.scratch.take();
            match Search::new(world, a.pos, go, a.stamina, &self.shun, t, scratch) {
                Ok(s) => self.search = Some(s),
                Err((straight, returned)) => {
                    self.scratch = returned;
                    self.take(straight, t);
                }
            }
        }
        if let Some(s) = &mut self.search
            && s.go_on(world, PER_TICK)
            && let Some(finished) = self.search.take()
        {
            let (route, scratch) = finished.finish(world);
            self.scratch = Some(scratch);
            self.take(route, t);
        }
    }

    fn take(&mut self, route: Route, t: f32) {
        self.failed = if route.whole { 0 } else { self.failed + 1 };
        (self.route, self.at, self.near) = (route, 0, (f32::MAX, t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testworld::{SolidBox, TestWorld};
    use crate::{Surface, WaterSample};
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    struct NanWorld;

    impl WorldQuery for NanWorld {
        fn height(&self, _x: f32, _z: f32) -> f32 {
            f32::NAN
        }
        fn normal(&self, _x: f32, _z: f32) -> Vec3 {
            Vec3::splat(f32::NAN)
        }
        fn blocked(&self, _p: Vec3, _r: f32) -> bool {
            false
        }
        fn push_out(&self, _p: Vec3, _r: f32) -> Vec2 {
            Vec2::ZERO
        }
        fn surface(&self, _x: f32, _z: f32) -> Surface {
            Surface::Asphalt
        }
        fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
            Some(WaterSample {
                height: f32::NAN,
                normal: Vec3::Y,
                flow: Vec2::ZERO,
                breaking: 0.0,
            })
        }
        fn ground_below(&self, _p: Vec3) -> f32 {
            f32::NAN
        }
    }

    #[test]
    fn non_finite_inputs_and_nan_world_return_finite_route_fast() {
        let w = TestWorld::flat();
        let t0 = Instant::now();
        let r_nan_stamina = Route::find(&w, Vec3::ZERO, Vec3::new(0.0, 0.0, 12.0), f32::NAN, &[], 0.0);
        let r_inf_to = Route::find(&w, Vec3::ZERO, Vec3::splat(f32::INFINITY), 1.0, &[], 0.0);
        let r_nan_from = Route::find(&w, Vec3::splat(f32::NAN), Vec3::new(4.0, 0.0, 4.0), 1.0, &[], 0.0);
        let r_nan_world = Route::find(&NanWorld, Vec3::ZERO, Vec3::new(0.0, 0.0, 12.0), 1.0, &[], 0.0);
        let elapsed = t0.elapsed();

        assert!(elapsed < Duration::from_millis(1), "non-finite route took {elapsed:?}");
        for r in [&r_nan_stamina, &r_inf_to, &r_nan_from, &r_nan_world] {
            assert!(r.time.is_finite() && r.effort.is_finite());
            assert!(r.legs.iter().all(|l| l.from.is_finite() && l.to.is_finite()));
        }
        assert!(!r_nan_stamina.whole && !r_inf_to.whole && !r_nan_from.whole && !r_nan_world.whole);
    }

    #[test]
    fn huge_world_coordinates_never_overflow_in_moves_or_leap() {
        let flat = TestWorld::flat();
        let r = Route::find(&flat, Vec3::new(1e15, 5.0, 0.0), Vec3::new(1e15, 5.0, 20.0), 1.0, &[], 0.0);
        assert!(r.time.is_finite() && r.effort.is_finite());
        assert!(r.legs.iter().all(|l| l.from.is_finite() && l.to.is_finite()));
    }

    #[test]
    fn trench_to_curb_0_80m_rise_cannot_be_run_across() {
        // Trench at z = 1.5 (-0.40 m) immediately followed by a +0.40 m curb at z >= 1.75:
        // total rise from midpoint to curb is 0.80 m (> STEP = 0.45 m), so Move::Run must reject it.
        let w = TestWorld::with_ground(|_, z| {
            if (1.25..1.75).contains(&z) {
                -0.40
            } else if z >= 1.75 {
                0.40
            } else {
                0.0
            }
        });
        let mut cache = SpotCache::default();
        cache.reset((0, 0));
        let seen = [Seen {
            at: Vec3::new(0.0, 0.0, 1.0),
            cost: 0.0,
            time: 0.0,
            effort: 0.0,
            from: NO_NODE,
            wet: false,
            by: Move::Run,
            done: false,
        }];
        let mut index = KeyMap::default();
        index.reset();
        index.insert(key(seen[0].at), 0);
        let mut out = Vec::new();
        let mut eye = Eye { world: &w, t: 0.0, cache: Some(&mut cache) };
        eye.moves(seen[0].at, false, 0.0, &seen, &index, &mut out);
        assert!(
            !out.iter().any(|&(q, _, by, _, _)| by == Move::Run && (q.z - 2.0).abs() < 0.1),
            "0.80 m rise from -0.40 m trench to +0.40 m curb must not be accepted as Move::Run: {out:?}"
        );
    }

    #[test]
    fn over_budget_walk_and_swim_probes_reject_instead_of_widening_spacing() {
        let mut walled = TestWorld::flat();
        walled.boxes.push(SolidBox {
            min: Vec3::new(-50.0, -1.0, 6.0),
            max: Vec3::new(50.0, 12.0, 6.2),
        });
        let flat = TestWorld::flat();
        let mut eye_walled = Eye { world: &walled, t: 0.0, cache: None };
        assert_eq!(
            eye_walled.walk(Vec3::ZERO, Vec2::new(0.0, 10_000.0)),
            None,
            "10 km walk probe must reject over-budget segment instead of skipping thin wall at z=6..6.2"
        );

        let mut eye_flat = Eye { world: &flat, t: 0.0, cache: None };
        assert_eq!(
            eye_flat.walk(Vec3::ZERO, Vec2::new(0.0, 10_000.0)),
            None,
            "over-budget walk probe must be rejected even on flat terrain"
        );
        assert_eq!(
            eye_flat.walk(Vec3::ZERO, Vec2::new(0.0, 1_638.0)),
            Some(0.0),
            "within-budget walk probe must still succeed"
        );
        assert_eq!(
            eye_flat.walk(Vec3::ZERO, Vec2::new(0.0, 1_639.0)),
            None,
            "walk probe exceeding MAX_LINE_STEPS * 0.4 m must be rejected"
        );

        struct DeepWaterWorld;
        impl WorldQuery for DeepWaterWorld {
            fn height(&self, _x: f32, _z: f32) -> f32 {
                -5.0
            }
            fn normal(&self, _x: f32, _z: f32) -> Vec3 {
                Vec3::Y
            }
            fn blocked(&self, _p: Vec3, _r: f32) -> bool {
                false
            }
            fn push_out(&self, _p: Vec3, _r: f32) -> Vec2 {
                Vec2::ZERO
            }
            fn surface(&self, _x: f32, _z: f32) -> Surface {
                Surface::Asphalt
            }
            fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
                Some(WaterSample { height: 0.0, normal: Vec3::Y, flow: Vec2::ZERO, breaking: 0.0 })
            }
            fn ground_below(&self, _p: Vec3) -> f32 {
                -5.0
            }
        }
        let mut eye_water = Eye { world: &DeepWaterWorld, t: 0.0, cache: None };
        assert!(eye_water.swims(Vec3::new(0.0, -FLOAT, 0.0), Vec2::new(0.0, 2_047.5)));
        assert!(
            !eye_water.swims(Vec3::new(0.0, -FLOAT, 0.0), Vec2::new(0.0, 2_049.0)),
            "swim probe exceeding MAX_LINE_STEPS * 0.5 m must be rejected"
        );

        let r = Route::find(&walled, Vec3::ZERO, Vec3::new(0.0, 0.0, 10_000.0), 1.0, &[], 0.0);
        assert!(
            !r.whole,
            "10 km route with thin wall at z=6..6.2 must not succeed as a straight-line walk"
        );
    }

    #[test]
    fn corrupted_parent_cycle_backtrack_terminates() {
        let w = TestWorld::flat();
        let mut s = Search::new(&w, Vec3::ZERO, Vec3::new(10.0, 0.0, 10.0), 1.0, &[Vec3::new(5.0, 0.0, 5.0)], 0.0, None)
            .expect("shunned search starts");
        // Deliberately inject a 2-cycle in the arena parent pointers.
        s.scratch.seen.push(Seen {
            at: Vec3::new(1.0, 0.0, 0.0),
            cost: 1.0,
            time: 0.25,
            effort: 0.0,
            from: 0,
            wet: false,
            by: Move::Run,
            done: true,
        });
        s.scratch.seen[0].from = 1;
        s.best = (0.0, 1);
        let route = s.route(&w);
        assert!(route.legs.len() <= 2);
        assert!(route.time.is_finite() && route.effort.is_finite());
    }

    #[test]
    fn bench_route_find_release() {
        let mut w = TestWorld::flat();
        w.boxes.push(SolidBox {
            min: Vec3::new(-14.0, -1.0, 5.0),
            max: Vec3::new(14.0, 12.0, 9.0),
        });
        let from = Vec3::ZERO;
        let to = Vec3::new(0.0, 0.0, 16.0);
        let r0 = Route::find(&w, from, to, 0.25, &[], 0.0);
        assert!(r0.whole);

        let iters = if cfg!(debug_assertions) { 3 } else { 40 };
        let t0 = Instant::now();
        let mut legs_sum = 0usize;
        for _ in 0..iters {
            let r = Route::find(
                black_box(&w),
                black_box(from),
                black_box(to),
                black_box(0.25),
                black_box(&[]),
                black_box(0.0),
            );
            legs_sum += black_box(r.legs.len());
        }
        let us_detour = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let mut enclosed = TestWorld::flat();
        for (x, z) in [
            ([14.0, 26.0], [-6.0, -4.0]),
            ([14.0, 26.0], [4.0, 6.0]),
            ([14.0, 16.0], [-6.0, 6.0]),
            ([24.0, 26.0], [-6.0, 6.0]),
        ] {
            enclosed.boxes.push(SolidBox {
                min: Vec3::new(x[0], -1.0, z[0]),
                max: Vec3::new(x[1], 12.0, z[1]),
            });
        }
        let inside = Vec3::new(20.0, 0.0, 0.0);
        let full_iters = if cfg!(debug_assertions) { 1 } else { 10 };
        let t1 = Instant::now();
        for _ in 0..full_iters {
            let r = Route::find(
                black_box(&enclosed),
                black_box(from),
                black_box(inside),
                black_box(1.0),
                black_box(&[]),
                black_box(0.0),
            );
            legs_sum += black_box(r.legs.len());
        }
        let us_full = t1.elapsed().as_secs_f64() * 1e6 / full_iters as f64;
        eprintln!(
            "[BENCH pilot::Route::find] detour={us_detour:.1} us/call, full_3500={us_full:.1} us/call, legs_sum={legs_sum}"
        );
    }
}
