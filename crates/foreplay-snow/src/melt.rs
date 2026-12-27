//! Water in the snow. Above freezing the pack melts from the top: what its pores can hold stays and makes
//! it pack well, the rest runs downhill along the ground and gathers in hollows as slush. Below freezing
//! the water turns back to ice and leaves a crust that carries a careful step.
//!
//! Off until [`Field::thaw`] is set. Until the first drop melts nothing here changes a single bit elsewhere.
use crate::field::{Cells, Field, Grid, Props, TILE, props};
use crate::util::*;
use crate::volume::{B, VOX, World};

/// Ice melted per degree above freezing, kg/m2 a second at `thaw` 1: a knee-deep cover lasts minutes at +4,
/// not the days it takes outside.
const MELT: f32 = 0.06;
/// Water frozen per degree below freezing, kg/m2 a second.
const FREEZE: f32 = 0.10;
/// Refrozen water, kg/m2, that makes a full crust.
const GLAZE: f32 = 4.0;
/// Water held against its weight: this share of the pores, and no more than this share of the ice.
const HOLD: f32 = 0.07;
const DAMP: f32 = 0.08;
/// Seconds for free water to run on downhill, and to seep into the ground.
const RUN: f32 = 8.0;
const SEEP: f32 = 90.0;
/// Metres water runs in one go.
const REACH: f32 = 0.15;
/// Tiles looked at per frame.
const SHARE: usize = 64;
const ICE: f32 = 917.0;
/// Slush lies this flat.
const SLUSH_TAN: f32 = 0.30;

/// What melting keeps between frames.
#[derive(Debug, Default)]
pub(crate) struct Sweep {
    next: usize,
    /// seconds since this sweep of the field began, and how long the last one took
    clock: f32,
    period: f32,
    /// this sweep met water
    met: bool,
    /// this sweep runs from the last tile to the first
    back: bool,
    /// reusable per-tile brick and shade bins
    bins: TileBins,
}

/// How far snow with this share of water has gone towards slush, 0..1.
pub fn slush(liq: f32) -> f32 {
    smooth(0.10, 0.26, liq)
}

impl Field {
    /// Share of the snow's mass at (x, z) that is water.
    pub fn liquid(&self, x: f32, z: f32) -> f32 {
        if self.liq.is_empty() {
            0.0
        } else {
            self.bil(&self.liq, x, z)
        }
    }
    /// Crust of refrozen water at (x, z), 0..1.
    pub fn glaze(&self, x: f32, z: f32) -> f32 {
        if self.ice.is_empty() {
            0.0
        } else {
            self.bil(&self.ice, x, z)
        }
    }
    /// The air temperature at which snow would behave as it does here: damp snow packs as it does
    /// near freezing, however cold the air has turned.
    pub fn temp_at(&self, x: f32, z: f32) -> f32 {
        let l = self.liquid(x, z);
        if l <= 1e-4 {
            self.temp
        } else {
            let wet = self.temp.max(lerp(-2.0, 2.0, clamp(l / 0.25, 0.0, 1.0)));
            lerp(self.temp, wet, clamp(l / 0.02, 0.0, 1.0))
        }
    }
    /// The snow's properties at (x, z), its water included.
    pub fn props_at(&self, x: f32, z: f32) -> Props {
        let l = self.liquid(x, z);
        let mut p = props(self.temp_at(x, z));
        if l > 1e-4 {
            let s = slush(l);
            p.cohesion *= 1.0 - 0.75 * s; // grains float apart
            p.repose_tan = lerp(p.repose_tan, SLUSH_TAN, s);
        }
        p
    }
    /// Repose limit of loose snow in tile `t`.
    pub(crate) fn tile_tan(&self, t: usize, dry: f32) -> f32 {
        if self.liq.is_empty() {
            return dry;
        }
        let k0 = (t / self.g.nt) * TILE * self.g.gn + (t % self.g.nt) * TILE;
        let mut s = 0.0;
        for j in (4..TILE).step_by(8) {
            for i in (4..TILE).step_by(8) {
                s += slush(self.liq[k0 + j * self.g.gn + i]);
            }
        }
        lerp(dry, SLUSH_TAN, s / 16.0)
    }

    /// Melt, drain and refreeze for `dt` seconds. A share of the tiles each frame; every tile is
    /// given the length of the last sweep, which is the time between its turns on average.
    /// Snow under `built` snow or in the [`Field::shade`] keeps: a wall must not hang over a trench.
    pub fn melt(&mut self, dt: f32, built: &World) {
        let warm = self.temp > 0.0;
        if self.thaw <= 0.0 || (!warm && self.liq.is_empty()) || (!warm && self.dried) {
            self.sweep = Sweep::default();
            return;
        }
        let n = self.g.nt * self.g.nt;
        if self.liq.is_empty() {
            self.liq = vec![0.0; self.h.len()];
            self.ice = vec![0.0; self.h.len()];
        }
        self.runoff.resize(self.h.len(), 0.0);
        self.dried = false;
        if self.sweep.period <= 0.0 {
            self.sweep.period = dt * n.div_ceil(SHARE) as f32;
        }
        self.sweep.clock += dt;
        let up = self.temp.max(0.0) * MELT * (self.sweep.period * self.thaw).min(20.0);
        let mut bins = std::mem::take(&mut self.sweep.bins);
        bins.build(self.g, up, built, &self.shade);
        let now = Sky {
            g: self.g,
            up,
            down: -self.temp.min(0.0) * FREEZE * (self.sweep.period * self.thaw).min(20.0),
            dt: (self.sweep.period * self.thaw).min(20.0),
            back: self.sweep.back,
            bins,
        };
        let (nt, first) = (self.g.nt, self.sweep.next);
        let last = (first + SHARE).min(n);
        let c = Cells::of(self);
        // A tile reaches less than half a tile past its border. Tiles of one colour of a 2 x 2 pattern lie a
        // whole tile apart, so each colour can run at once, and who runs what does not change the answer.
        let mut colours: [Vec<usize>; 4] = Default::default();
        for q in first..last {
            let t = if now.back { n - 1 - q } else { q };
            colours[((t / nt) & 1) * 2 + ((t % nt) & 1)].push(t);
        }
        for l in &colours {
            let done = gather(self.parallel, l, |&t| {
                #[allow(clippy::redundant_locals)]
                let c = c; // the whole struct may cross threads, its bare pointers may not
                // SAFETY: see above; tiles running together never touch the same cell.
                unsafe { melt_tile(&now, c, t, built) }
            });
            for (&t, (lost, changed, soft)) in l.iter().zip(done) {
                self.drained += lost * self.g.area as f64;
                if changed {
                    self.sweep.met = true;
                    self.dirty[t] = 1;
                    self.active[t] |= soft as u8;
                }
            }
        }
        self.sweep.bins = now.bins;
        self.sweep.next = last;
        if last == n {
            self.dried = !warm && !self.sweep.met;
            self.sweep = Sweep {
                period: self.sweep.clock,
                back: !self.sweep.back,
                ..Default::default()
            };
        }
    }

    /// `kg` of water that came down at (x, z) from snow standing there.
    pub(crate) fn trickle(&mut self, x: f32, z: f32, kg: f32) {
        let Grid { gn, cell, half, area, .. } = self.g;
        let near = |p: f32| (((p + half) / cell + 0.5).max(0.0) as usize).min(gn - 1);
        if let Some(cell) = self.runoff.get_mut(near(z) * gn + near(x)) {
            *cell += kg / area;
        }
    }

    /// Hands the melt water that left the snow since the last call to the ground: `to` gets a place (x, z)
    /// and the kilograms that came down there. A ground of soil takes them as they are
    /// (`foreplay_soil::Soil::pour`). What drips from a hand or a rolling ball has no place and is only in
    /// [`Field::drained`].
    pub fn take_meltwater(&mut self, mut to: impl FnMut(f32, f32, f32)) {
        let Grid { gn, cell, half, area, .. } = self.g;
        for (k, water) in self.runoff.iter_mut().enumerate() {
            // rounding may leave a hair less than nothing: it waits for the next drop
            if *water > 0.0 {
                let (x, z) = ((k % gn) as f32 * cell - half, (k / gn) as f32 * cell - half);
                to(x, z, std::mem::take(water) * area);
            }
        }
    }

    /// Metres of snow of density `rho` that melt off an open face in `dt` seconds.
    pub fn melt_depth(&self, dt: f32, rho: f32) -> f32 {
        self.temp.max(0.0) * MELT * self.thaw * dt / rho
    }
}

/// Pre-binned brick presence and shade discs per tile so [`melt_tile`] does O(1) slice lookups
/// with zero per-tile heap allocations.
#[derive(Debug, Default)]
struct TileBins {
    walled: Vec<u8>,
    counts: Vec<usize>,
    offsets: Vec<usize>,
    cursor: Vec<usize>,
    shades: Vec<(f32, f32, f32)>,
}

impl TileBins {
    #[inline]
    fn is_walled(&self, t: usize) -> bool {
        self.walled.get(t).copied().unwrap_or(0) != 0
    }

    #[inline]
    fn shade_at(&self, t: usize) -> &[(f32, f32, f32)] {
        if self.shades.is_empty() {
            &[]
        } else {
            &self.shades[self.offsets[t]..self.offsets[t + 1]]
        }
    }

    fn build(&mut self, g: Grid, up: f32, built: &World, shade: &[(f32, f32, f32)]) {
        self.walled.clear();
        self.shades.clear();
        let n = g.nt * g.nt;
        if up <= 0.0 || n == 0 {
            return;
        }
        let (cell, half, nt) = (g.cell, g.half, g.nt);
        let side = TILE as f32 * cell;
        if !built.bricks.is_empty() {
            let size = B as f32 * VOX;
            let over = |lo: f32, x: i32| (x + 1) as f32 * size > lo && (x as f32) * size < lo + side;
            self.walled.resize(n, 0);
            for b in &built.bricks {
                let (bx, bz) = (b.key.0, b.key.2);
                let xs = tile_range(
                    bx as f32 * size,
                    (bx + 1) as f32 * size,
                    half,
                    side,
                    nt,
                    cell,
                    |lo| over(lo, bx),
                );
                if xs.is_empty() {
                    continue;
                }
                let zs = tile_range(
                    bz as f32 * size,
                    (bz + 1) as f32 * size,
                    half,
                    side,
                    nt,
                    cell,
                    |lo| over(lo, bz),
                );
                for tz in zs {
                    let row = tz * nt;
                    for tx in xs.clone() {
                        self.walled[row + tx] = 1;
                    }
                }
            }
        }
        if !shade.is_empty() {
            let near = |lo: f32, c: f32, r: f32| c + r > lo && c - r < lo + side;
            self.counts.clear();
            self.counts.resize(n, 0);
            let mut total = 0usize;
            for &s in shade {
                if !(s.2 > 0.0 && s.0.is_finite() && s.1.is_finite() && s.2.is_finite()) {
                    continue;
                }
                let xs = tile_range(s.0 - s.2, s.0 + s.2, half, side, nt, cell, |lo| {
                    near(lo, s.0, s.2)
                });
                if xs.is_empty() {
                    continue;
                }
                let zs = tile_range(s.1 - s.2, s.1 + s.2, half, side, nt, cell, |lo| {
                    near(lo, s.1, s.2)
                });
                if zs.is_empty() {
                    continue;
                }
                let span = xs.len();
                for tz in zs {
                    let row = tz * nt;
                    for tx in xs.clone() {
                        self.counts[row + tx] += 1;
                    }
                    total += span;
                }
            }
            if total > 0 {
                self.offsets.clear();
                self.offsets.reserve(n + 1);
                let mut acc = 0usize;
                self.offsets.push(0);
                for &cnt in &self.counts {
                    acc += cnt;
                    self.offsets.push(acc);
                }
                self.cursor.clear();
                self.cursor.extend_from_slice(&self.offsets[..n]);
                self.shades.resize(total, (0.0, 0.0, 0.0));
                for &s in shade {
                    if !(s.2 > 0.0 && s.0.is_finite() && s.1.is_finite() && s.2.is_finite()) {
                        continue;
                    }
                    let xs = tile_range(s.0 - s.2, s.0 + s.2, half, side, nt, cell, |lo| {
                        near(lo, s.0, s.2)
                    });
                    if xs.is_empty() {
                        continue;
                    }
                    let zs = tile_range(s.1 - s.2, s.1 + s.2, half, side, nt, cell, |lo| {
                        near(lo, s.1, s.2)
                    });
                    for tz in zs {
                        let row = tz * nt;
                        for tx in xs.clone() {
                            let t = row + tx;
                            let slot = self.cursor[t];
                            self.cursor[t] = slot + 1;
                            self.shades[slot] = s;
                        }
                    }
                }
            }
        }
    }
}

/// Exact tile index interval matching `exact(tile_lo)` for a contiguous `[lo, hi]` interval.
fn tile_range(
    lo: f32,
    hi: f32,
    half: f32,
    side: f32,
    nt: usize,
    cell: f32,
    exact: impl Fn(f32) -> bool,
) -> std::ops::Range<usize> {
    if nt == 0 || side <= 0.0 || !lo.is_finite() || !hi.is_finite() {
        return 0..0;
    }
    let inv = 1.0 / side as f64;
    let raw_lo = ((lo as f64 + half as f64) * inv).floor() - 1.0;
    let raw_hi = ((hi as f64 + half as f64) * inv).ceil() + 1.0;
    if raw_hi <= 0.0 || raw_lo >= nt as f64 {
        return 0..0;
    }
    let mut a = raw_lo.max(0.0) as usize;
    let mut b = (raw_hi.min(nt as f64) as usize).min(nt);
    while a < b && !exact((a * TILE) as f32 * cell - half) {
        a += 1;
    }
    while b > a && !exact(((b - 1) * TILE) as f32 * cell - half) {
        b -= 1;
    }
    a..b
}

/// The weather over one share of the field.
struct Sky {
    g: Grid,
    /// kg/m2 of ice that melt, and of water that may freeze
    up: f32,
    down: f32,
    dt: f32,
    back: bool,
    bins: TileBins,
}

/// One turn of tile `t`: kilograms per m2 of cell that left the snow, whether anything changed, and
/// whether there is slush.
///
/// # Safety
/// Reads and writes cells up to half a tile outside `t`: nobody else may touch those meanwhile.
#[inline(never)]
unsafe fn melt_tile(w: &Sky, c: Cells, t: usize, built: &World) -> (f64, bool, bool) {
    let (g, dt) = (w.g, w.dt);
    let (gn, nt, cell) = (g.gn, g.nt, g.cell);
    let (ti, tj) = ((t % nt) * TILE, (t / nt) * TILE);
    let hop = ((REACH / cell) as usize).clamp(1, TILE / 2 - 1);
    let (up, down) = (w.up, w.down);
    let (run, seep) = ((dt / RUN).min(0.5), (dt / SEEP).min(0.5));
    // SAFETY: the caller keeps others away; every index is inside the field.
    unsafe {
        let (mut lost, mut changed, mut soft) = (0.0f64, false, false);
        let walled = w.bins.is_walled(t);
        let shade = w.bins.shade_at(t);
        let half = g.half;
        for q in 0..TILE * TILE {
            // the other way round every second sweep, so that water has no favourite direction
            let q = if w.back { TILE * TILE - 1 - q } else { q };
            let (i, j) = (ti + q % TILE, tj + q / TILE);
            if i < 1 || j < 1 || i + 1 >= gn || j + 1 >= gn {
                continue;
            }
            let k = j * gn + i;
            let (h, was) = (*c.h.add(k), *c.liq.add(k));
            let sheltered = up > 0.0 && (walled || !shade.is_empty()) && {
                let (x, z) = (i as f32 * cell - half, j as f32 * cell - half);
                shade.iter().any(|s| (x - s.0).hypot(z - s.1) < s.2)
                    || (walled && built.sample(v3(x, *c.ground.add(k) + h + 0.02, z)) < 0.0)
            };
            let up = if sheltered { 0.0 } else { up };
            if h < 1e-5 || (up == 0.0 && was == 0.0) {
                continue;
            }
            changed = true;
            let m = h * *c.rho.add(k);
            let before = lost;
            let (mut water, mut solid) = (m * was, m * (1.0 - was));
            let mut dry = solid / h; // density of the ice frame alone
            // patches melt unevenly: hollows and cups, as under a spring sun
            let cup = if up > 0.0 {
                let (x, z) = (i as f32 * cell, j as f32 * cell);
                1.0 + 0.45 * vn2(x * 7.0, z * 7.0)
            } else {
                1.0
            };
            let melt = (up * cup).min(solid);
            let set = down.min(water);
            water += melt - set;
            solid += set - melt;
            *c.ice.add(k) = clamp(*c.ice.add(k) + (set - melt) / GLAZE, 0.0, 1.0);
            if set > 0.0 {
                dry = solid / h; // the ice fills pores, the snow stays its height
                *c.loose.add(k) *= 1.0 - (set / GLAZE).min(1.0);
            } else if dry < 450.0 {
                dry += (450.0 - dry) * (0.0012 * dt * clamp(water / (m * 0.05), 0.0, 1.0)).min(0.3); // wet grains round off and settle
            }
            let h1 = solid / dry.max(30.0);
            if h1 < 2e-4 {
                // the last of it runs off
                lost += (h * *c.rho.add(k)) as f64;
                *c.runoff.add(k) += h * *c.rho.add(k);
                (*c.h.add(k), *c.liq.add(k), *c.ice.add(k)) = (0.0, 0.0, 0.0);
                continue;
            }
            let pores = (h1 * (1.0 - dry / ICE)).max(0.0) * 1000.0; // kg/m2 of water they take
            water = water.min(pores); // more than full: it runs off
            let free = water - (HOLD * pores).min(DAMP * solid);
            if free > 0.0 {
                let head = *c.ground.add(k) + h1 * free / pores.max(1e-3);
                let mut fall = [(0.0f32, 0usize); 4];
                for (o, n) in fall.iter_mut().zip([
                    (i > hop).then(|| k - hop),
                    (i + hop < gn - 1).then(|| k + hop),
                    (j > hop).then(|| k - hop * gn),
                    (j + hop < gn - 1).then(|| k + hop * gn),
                ]) {
                    let Some(n) = n else { continue };
                    let m = *c.h.add(n) * *c.rho.add(n);
                    let room = (*c.h.add(n) * 1000.0)
                        * (1.0 - m * (1.0 - *c.liq.add(n)) / (*c.h.add(n) * ICE).max(1e-6));
                    let held = (HOLD * room).min(DAMP * m * (1.0 - *c.liq.add(n)));
                    let wet = ((m * *c.liq.add(n) - held) / room.max(1e-3)).clamp(0.0, 1.0);
                    let l = *c.ground.add(n) + *c.h.add(n) * wet;
                    *o = ((head - 0.002 - l).max(0.0), n);
                }
                water -= free * seep;
                // to every lower side by how much lower it is, but never past level, or two cells
                // would throw it back and forth
                let sum: f32 = fall.iter().map(|f| f.0).sum();
                if sum > 0.0 {
                    let go = (free * run).min(0.25 * sum * pores / h1);
                    water -= go;
                    for (d, n) in fall {
                        if d <= 0.0 || *c.h.add(n) <= 0.01 {
                            continue; // onto bare ground: it runs off
                        }
                        let m0 = *c.h.add(n) * *c.rho.add(n);
                        let m1 = m0 + go * d / sum;
                        *c.liq.add(n) = (m0 * *c.liq.add(n) + go * d / sum) / m1;
                        *c.rho.add(n) = m1 / *c.h.add(n);
                        lost += m0 as f64 - (*c.h.add(n) * *c.rho.add(n)) as f64;
                    }
                }
            }
            let m1 = solid + water;
            *c.h.add(k) = h1;
            *c.rho.add(k) = m1 / h1;
            *c.liq.add(k) = if water > m1 * 1e-5 { water / m1 } else { 0.0 };
            // booked by what the cells really hold, so that rounding is not lost either
            lost += m as f64 - (*c.h.add(k) * *c.rho.add(k)) as f64;
            *c.runoff.add(k) += (lost - before) as f32;
            let s = slush(*c.liq.add(k));
            if s > 0.0 {
                *c.loose.add(k) = (*c.loose.add(k)).max(0.7 * s);
                soft = true;
            }
        }
        (lost, changed, soft)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::Blob;

    /// Brute-force reference matching the pre-binning `melt_tile` overlap scan.
    unsafe fn melt_tile_reference(
        g: Grid,
        up: f32,
        down: f32,
        dt: f32,
        back: bool,
        all_shade: &[(f32, f32, f32)],
        c: Cells,
        t: usize,
        built: &World,
    ) -> (f64, bool, bool) {
        let (gn, nt, cell) = (g.gn, g.nt, g.cell);
        let (ti, tj) = ((t % nt) * TILE, (t / nt) * TILE);
        let hop = ((REACH / cell) as usize).clamp(1, TILE / 2 - 1);
        let (run, seep) = ((dt / RUN).min(0.5), (dt / SEEP).min(0.5));
        // SAFETY: test calls this sequentially on disjoint tiles within `g`.
        unsafe {
            let (mut lost, mut changed, mut soft) = (0.0f64, false, false);
            let at = |i: usize| i as f32 * cell - g.half;
            let (x0, z0, side, size) = (at(ti), at(tj), TILE as f32 * cell, B as f32 * VOX);
            let over =
                |lo: f32, x: i32| (x + 1) as f32 * size > lo && (x as f32) * size < lo + side;
            let walled = built
                .bricks
                .iter()
                .any(|b| over(x0, b.key.0) && over(z0, b.key.2));
            let shade: Vec<_> = all_shade
                .iter()
                .copied()
                .filter(|s| {
                    let near = |lo: f32, c: f32| c + s.2 > lo && c - s.2 < lo + side;
                    near(x0, s.0) && near(z0, s.1)
                })
                .collect();
            let half = g.half;
            for q in 0..TILE * TILE {
                let q = if back { TILE * TILE - 1 - q } else { q };
                let (i, j) = (ti + q % TILE, tj + q / TILE);
                if i < 1 || j < 1 || i + 1 >= gn || j + 1 >= gn {
                    continue;
                }
                let k = j * gn + i;
                let (h, was) = (*c.h.add(k), *c.liq.add(k));
                let sheltered = up > 0.0 && (walled || !shade.is_empty()) && {
                    let (x, z) = (i as f32 * cell - half, j as f32 * cell - half);
                    shade.iter().any(|s| (x - s.0).hypot(z - s.1) < s.2)
                        || (walled && built.sample(v3(x, *c.ground.add(k) + h + 0.02, z)) < 0.0)
                };
                let up = if sheltered { 0.0 } else { up };
                if h < 1e-5 || (up == 0.0 && was == 0.0) {
                    continue;
                }
                changed = true;
                let m = h * *c.rho.add(k);
                let before = lost;
                let (mut water, mut solid) = (m * was, m * (1.0 - was));
                let mut dry = solid / h;
                let cup = if up > 0.0 {
                    let (x, z) = (i as f32 * cell, j as f32 * cell);
                    1.0 + 0.45 * vn2(x * 7.0, z * 7.0)
                } else {
                    1.0
                };
                let melt = (up * cup).min(solid);
                let set = down.min(water);
                water += melt - set;
                solid += set - melt;
                *c.ice.add(k) = clamp(*c.ice.add(k) + (set - melt) / GLAZE, 0.0, 1.0);
                if set > 0.0 {
                    dry = solid / h;
                    *c.loose.add(k) *= 1.0 - (set / GLAZE).min(1.0);
                } else if dry < 450.0 {
                    dry +=
                        (450.0 - dry) * (0.0012 * dt * clamp(water / (m * 0.05), 0.0, 1.0)).min(0.3);
                }
                let h1 = solid / dry.max(30.0);
                if h1 < 2e-4 {
                    lost += (h * *c.rho.add(k)) as f64;
                    *c.runoff.add(k) += h * *c.rho.add(k);
                    (*c.h.add(k), *c.liq.add(k), *c.ice.add(k)) = (0.0, 0.0, 0.0);
                    continue;
                }
                let pores = (h1 * (1.0 - dry / ICE)).max(0.0) * 1000.0;
                water = water.min(pores);
                let free = water - (HOLD * pores).min(DAMP * solid);
                if free > 0.0 {
                    let head = *c.ground.add(k) + h1 * free / pores.max(1e-3);
                    let mut fall = [(0.0f32, 0usize); 4];
                    for (o, n) in fall.iter_mut().zip([
                        (i > hop).then(|| k - hop),
                        (i + hop < gn - 1).then(|| k + hop),
                        (j > hop).then(|| k - hop * gn),
                        (j + hop < gn - 1).then(|| k + hop * gn),
                    ]) {
                        let Some(n) = n else { continue };
                        let m = *c.h.add(n) * *c.rho.add(n);
                        let room = (*c.h.add(n) * 1000.0)
                            * (1.0 - m * (1.0 - *c.liq.add(n)) / (*c.h.add(n) * ICE).max(1e-6));
                        let held = (HOLD * room).min(DAMP * m * (1.0 - *c.liq.add(n)));
                        let wet = ((m * *c.liq.add(n) - held) / room.max(1e-3)).clamp(0.0, 1.0);
                        let l = *c.ground.add(n) + *c.h.add(n) * wet;
                        *o = ((head - 0.002 - l).max(0.0), n);
                    }
                    water -= free * seep;
                    let sum: f32 = fall.iter().map(|f| f.0).sum();
                    if sum > 0.0 {
                        let go = (free * run).min(0.25 * sum * pores / h1);
                        water -= go;
                        for (d, n) in fall {
                            if d <= 0.0 || *c.h.add(n) <= 0.01 {
                                continue;
                            }
                            let m0 = *c.h.add(n) * *c.rho.add(n);
                            let m1 = m0 + go * d / sum;
                            *c.liq.add(n) = (m0 * *c.liq.add(n) + go * d / sum) / m1;
                            *c.rho.add(n) = m1 / *c.h.add(n);
                            lost += m0 as f64 - (*c.h.add(n) * *c.rho.add(n)) as f64;
                        }
                    }
                }
                let m1 = solid + water;
                *c.h.add(k) = h1;
                *c.rho.add(k) = m1 / h1;
                *c.liq.add(k) = if water > m1 * 1e-5 { water / m1 } else { 0.0 };
                lost += m as f64 - (*c.h.add(k) * *c.rho.add(k)) as f64;
                *c.runoff.add(k) += (lost - before) as f32;
                let s = slush(*c.liq.add(k));
                if s > 0.0 {
                    *c.loose.add(k) = (*c.loose.add(k)).max(0.7 * s);
                    soft = true;
                }
            }
            (lost, changed, soft)
        }
    }

    fn make_world_and_shade() -> (World, Vec<(f32, f32, f32)>) {
        let mut world = World::new();
        for (x, z) in [(-1.8, -1.2), (-0.48, 0.0), (0.0, 0.48), (1.1, 0.9), (9.0, 9.0)] {
            world.add(
                &Blob {
                    c: v3(x, 0.25, z),
                    r: v3(0.32, 0.28, 0.30),
                    q: [0.0, 0.0, 0.0, 1.0],
                    rough: 0.2,
                    facets: 0.0,
                    seed: x + z,
                },
                0.08,
            );
        }
        let shade = vec![
            (-1.2, -0.6, 0.95),
            (0.0, 0.0, 0.64),
            (0.5, -0.4, 0.35),
            (2.0, 2.0, 0.0),
            (0.2, 0.2, -0.5),
            (0.1, 0.1, f32::NAN),
            (50.0, 50.0, 1.0),
        ];
        (world, shade)
    }

    #[test]
    fn tile_bins_match_brute_force_overlap_predicates() {
        let g = Grid::new(256, 0.02); // 8 x 8 tiles, half = 2.56, side = 0.64
        let (world, shade) = make_world_and_shade();
        let mut bins = TileBins::default();
        bins.build(g, 0.1, &world, &shade);
        let side = TILE as f32 * g.cell;
        let size = B as f32 * VOX;
        let over = |lo: f32, x: i32| (x + 1) as f32 * size > lo && (x as f32) * size < lo + side;
        let near = |lo: f32, c: f32, r: f32| c + r > lo && c - r < lo + side;
        for t in 0..g.nt * g.nt {
            let x0 = ((t % g.nt) * TILE) as f32 * g.cell - g.half;
            let z0 = ((t / g.nt) * TILE) as f32 * g.cell - g.half;
            let exp_walled = world
                .bricks
                .iter()
                .any(|b| over(x0, b.key.0) && over(z0, b.key.2));
            let exp_shade: Vec<_> = shade
                .iter()
                .copied()
                .filter(|s| s.2 > 0.0 && s.2.is_finite() && near(x0, s.0, s.2) && near(z0, s.1, s.2))
                .collect();
            assert_eq!(bins.is_walled(t), exp_walled, "walled mismatch at tile {t}");
            assert_eq!(bins.shade_at(t), exp_shade.as_slice(), "shade mismatch at tile {t}");
        }
        // Cold sweep (up == 0.0) skips binning entirely.
        bins.build(g, 0.0, &world, &shade);
        assert!(bins.walled.is_empty() && bins.shades.is_empty());
        assert!(!bins.is_walled(0) && bins.shade_at(0).is_empty());
    }

    #[test]
    fn binned_melt_is_bit_identical_to_reference() {
        let g = Grid::new(256, 0.02); // 64 tiles: one full sweep per melt()
        let (world, shade) = make_world_and_shade();
        let seed_field = || {
            let mut f = Field::new(g);
            f.temp = 4.0;
            f.thaw = 1.0;
            f.shade = shade.clone();
            for j in 0..g.gn {
                for i in 0..g.gn {
                    let k = j * g.gn + i;
                    f.ground[k] = 0.05 * ((i as f32 * 0.07).sin() + (j as f32 * 0.09).cos());
                    f.h[k] = 0.18 + 0.06 * ((i + j) as f32 * 0.03).sin();
                    f.rho[k] = 260.0;
                    f.loose[k] = 0.2;
                }
            }
            f
        };
        for parallel in [false, true] {
            let mut fast = seed_field();
            fast.parallel = parallel;
            let mut slow = seed_field();
            slow.liq = vec![0.0; slow.h.len()];
            slow.ice = vec![0.0; slow.h.len()];
            slow.runoff.resize(slow.h.len(), 0.0);
            for step in 0..4 {
                fast.melt(0.5, &world);
                let back = step % 2 == 1;
                let dt = 0.5f32;
                let up = slow.temp.max(0.0) * MELT * (dt * slow.thaw).min(20.0);
                let down = -slow.temp.min(0.0) * FREEZE * (dt * slow.thaw).min(20.0);
                let n = g.nt * g.nt;
                let c = Cells::of(&mut slow);
                let mut colours: [Vec<usize>; 4] = Default::default();
                for q in 0..n {
                    let t = if back { n - 1 - q } else { q };
                    colours[((t / g.nt) & 1) * 2 + ((t % g.nt) & 1)].push(t);
                }
                for l in &colours {
                    for &t in l {
                        // SAFETY: single-threaded reference sweep; tiles in one colour never overlap.
                        let (lost, changed, soft) = unsafe {
                            melt_tile_reference(
                                g,
                                up,
                                down,
                                (dt * slow.thaw).min(20.0),
                                back,
                                &slow.shade,
                                c,
                                t,
                                &world,
                            )
                        };
                        slow.drained += lost * g.area as f64;
                        if changed {
                            slow.dirty[t] = 1;
                            slow.active[t] |= soft as u8;
                        }
                    }
                }
                assert_eq!(fast.drained.to_bits(), slow.drained.to_bits(), "step={step} par={parallel}");
                assert_eq!(fast.dirty, slow.dirty, "dirty step={step} par={parallel}");
                assert_eq!(fast.active, slow.active, "active step={step} par={parallel}");
                assert!(fast.h.iter().zip(&slow.h).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(fast.rho.iter().zip(&slow.rho).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(fast.liq.iter().zip(&slow.liq).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(fast.ice.iter().zip(&slow.ice).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(fast.runoff.iter().zip(&slow.runoff).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
}
