// SPDX-License-Identifier: MPL-2.0
//! Scatter points on a surface so that objects of a given size fit, and turn them
//! (`foreplay-polyamour::scatter`).
//!
//! *Coverage* measures how full a surface is against perfect hexagonal packing, which fits
//! `1 / (2 sqrt 3 r^2)` discs of radius `r` per unit area. Radii drawn as
//! `r = ab / (b - u (b - a))` have a mean square of `a b`, so
//! `count = area * 0.288675 * coverage / (a b)`.
//!
//! Points are relaxed on the surface (each pushes its neighbours to the spacing its size and
//! the local density ask for), then discs that still overlap are shrunk or removed. The output
//! order is progressive: any prefix is spread over the whole surface, so a level of detail is
//! just a count. *Stable* mode places every point from its number and the earlier points only;
//! raising the density then adds points and never moves one.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_carry::carry_detail;
use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, GeoDetail, GroupDomain, PagedColumn,
};
use crate::sop_kit::{
    OpError, Surface, bad_param, finite, hash2, mask, number, numbers, point_refs, positions, unit,
};
use bevy_math::{DQuat, DVec3, Quat, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// `1 / (2 sqrt 3)`: discs of radius 1 per unit area in hexagonal packing.
pub const HEX: f64 = 0.288_675_134_594_812_9;

/// Hard limit on the number of points of one node.
pub const MAX_SCATTER_POINTS: usize = 1_000_000;

/// New places tried for a point that overlapped its neighbours.
const REPLACE_TRIES: u64 = 64;

/// How many points, and how large their discs are.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ScatterAmount {
    /// Radius range; the count follows from the coverage.
    Size { min: f32, max: f32 },
    /// Points per unit area; the radius follows from the coverage.
    Density(f32),
    /// Mean gap between centres; `min` is the smallest gap shrinking may leave.
    Spacing { mean: f32, min: f32 },
    /// Number of points; the radius follows from the coverage.
    Count(usize),
}

/// What happens to discs that overlap after relaxing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum OverlapRule {
    Keep,
    /// Later points give way.
    #[default]
    Remove,
    /// Shrink both, not below the smallest size, then remove what still overlaps.
    Shrink,
}

/// How a scattered object is turned. Its Y axis goes to the surface, its Z axis forward.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScatterOrient {
    /// Z axis points along this direction as far as the surface allows.
    pub forward: Option<[f32; 3]>,
    /// Random turn about the up axis, degrees.
    pub spin_deg: [f32; 2],
    /// Rounds the turn to multiples of this many degrees (0 = off).
    pub spin_step_deg: f32,
    /// Random lean away from the up axis, at most this many degrees.
    pub tilt_deg: f32,
    /// 0 stands on the surface normal, 1 along `world_up`.
    pub up_blend: f32,
    pub world_up: [f32; 3],
    /// Point attribute that multiplies `up_blend`.
    pub up_blend_attr: Option<String>,
}

impl Default for ScatterOrient {
    fn default() -> Self {
        Self {
            forward: None,
            spin_deg: [0.0, 360.0],
            spin_step_deg: 0.0,
            tilt_deg: 0.0,
            up_blend: 0.0,
            world_up: [0.0, 1.0, 0.0],
            up_blend_attr: None,
        }
    }
}

/// Parameters of [`scatter_align`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScatterAlignParams {
    pub amount: ScatterAmount,
    /// 0..1: disc area compared with perfect hexagonal packing.
    pub coverage: f32,
    pub seed: u64,
    /// Only on this primitive group.
    pub group: Option<String>,
    /// Point attribute that multiplies the density; 0 keeps an area empty.
    pub density_attr: Option<String>,
    /// Point attribute that multiplies the radius.
    pub size_attr: Option<String>,
    pub relax_iterations: u32,
    pub overlap: OverlapRule,
    /// Overlap depth that is let through.
    pub overlap_tolerance: f32,
    /// Place each point from its number only, without relaxing.
    pub stable: bool,
    /// Multiplies the `pscale` (or 1) of the points of the second input into a clearance
    /// radius. Negative values pull points closer instead.
    pub obstacle_scale: f32,
    pub orient: ScatterOrient,
    /// Copy surface attributes and groups of every class onto the points.
    pub sample_attributes: bool,
}

impl Default for ScatterAlignParams {
    fn default() -> Self {
        Self {
            amount: ScatterAmount::Size { min: 1.0, max: 1.0 },
            coverage: 0.5,
            seed: 1,
            group: None,
            density_attr: None,
            size_attr: None,
            relax_iterations: 10,
            overlap: OverlapRule::Remove,
            overlap_tolerance: 1e-4,
            stable: false,
            obstacle_scale: 1.0,
            orient: ScatterOrient::default(),
            sample_attributes: true,
        }
    }
}

/// What [`scatter_align`] did.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScatterReport {
    /// Points the settings ask for, and points delivered.
    pub requested: usize,
    pub points: usize,
    pub removed_overlap: usize,
    pub removed_obstacle: usize,
    pub shrunk: usize,
    pub area: f64,
    /// Disc area over the area hexagonal packing would fill.
    pub coverage: f64,
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------------------------
// Neighbour grid
// ---------------------------------------------------------------------------------------------

/// Hashed uniform grid: points of one cell are found in one bucket.
struct Grid {
    cell: f64,
    mask: u64,
    start: Vec<u32>,
    items: Vec<([i32; 3], u32)>,
}

fn cell_of(p: Vec3, cell: f64) -> [i32; 3] {
    (p.as_dvec3() / cell).floor().as_ivec3().to_array()
}

fn bucket(c: [i32; 3], mask: u64) -> usize {
    let h = (c[0] as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (c[1] as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (c[2] as i64 as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    ((h ^ (h >> 29)) & mask) as usize
}

/// The 27 cells round `c`.
fn around(c: [i32; 3]) -> impl Iterator<Item = [i32; 3]> {
    (0..27).map(move |o| {
        [
            c[0].wrapping_add(o / 9 - 1),
            c[1].wrapping_add(o / 3 % 3 - 1),
            c[2].wrapping_add(o % 3 - 1),
        ]
    })
}

impl Grid {
    fn new(pos: &[Vec3], cell: f64) -> Self {
        let mask = (pos.len().max(1) * 2).next_power_of_two() as u64 - 1;
        let cells: Vec<[i32; 3]> = pos
            .par_iter()
            .with_min_len(8192)
            .map(|p| cell_of(*p, cell))
            .collect();
        let mut start = vec![0u32; mask as usize + 2];
        for c in &cells {
            start[bucket(*c, mask) + 1] += 1;
        }
        for i in 1..start.len() {
            start[i] += start[i - 1];
        }
        let mut fill = start.clone();
        let mut items = vec![([0; 3], 0); pos.len()];
        for (i, c) in cells.iter().enumerate() {
            let b = bucket(*c, mask);
            items[fill[b] as usize] = (*c, i as u32);
            fill[b] += 1;
        }
        Self {
            cell,
            mask,
            start,
            items,
        }
    }

    /// Calls `f` for every point in the 27 cells round `p`, in a fixed order.
    fn near(&self, p: Vec3, mut f: impl FnMut(u32)) {
        for c in around(cell_of(p, self.cell)) {
            let b = bucket(c, self.mask);
            for (k, i) in &self.items[self.start[b] as usize..self.start[b + 1] as usize] {
                if *k == c {
                    f(*i);
                }
            }
        }
    }
}

/// Points sorted by cell, so that three neighbouring cells of a column are one run and whole
/// neighbourhoods are found by moving along the array. For queries from the points themselves.
struct CellRuns {
    /// Points in the order of their cells, by number within a cell.
    ids: Vec<u32>,
    /// First item of every occupied cell, and the end.
    cells: Vec<u32>,
    keys: CellKeys,
}

/// `x, y, z` of every occupied cell in one number, most significant first. Each part leaves
/// room for a neighbour on both sides.
enum CellKeys {
    /// Widths of `y` and `z` in bits.
    Short(Vec<u64>, [u32; 2]),
    /// For clouds that are very large next to their cells.
    Long(Vec<u128>),
}

impl CellRuns {
    fn new(pos: &[Vec3], cell: f64) -> Self {
        let at: Vec<[i32; 3]> = pos
            .par_iter()
            .with_min_len(4096)
            .map(|p| cell_of(*p, cell))
            .collect();
        let none = ([i32::MAX; 3], [i32::MIN; 3]);
        let join = |a: ([i32; 3], [i32; 3]), b: ([i32; 3], [i32; 3])| {
            (
                std::array::from_fn(|k| a.0[k].min(b.0[k])),
                std::array::from_fn(|k| a.1[k].max(b.1[k])),
            )
        };
        let (lo, hi) = at
            .par_chunks(8192)
            .map(|c| c.iter().fold(none, |b, c| join(b, (*c, *c))))
            .reduce(|| none, join);
        let width = |k: usize| {
            let span = i64::from(hi[k]) - i64::from(lo[k]) + 3;
            64 - span.max(1).leading_zeros()
        };
        let (y, z) = (width(1), width(2));
        let low = 32 - (pos.len() as u32).leading_zeros();
        let part = |c: &[i32; 3], k: usize| (i64::from(c[k]) - i64::from(lo[k]) + 1) as u64;
        if width(0) + y + z + low <= 64 {
            let mut items: Vec<u64> = at
                .par_iter()
                .with_min_len(4096)
                .enumerate()
                .map(|(i, c)| {
                    let key = part(c, 0) << (y + z) | part(c, 1) << z | part(c, 2);
                    key << low | i as u64
                })
                .collect();
            items.par_sort_unstable();
            let (cells, keys) = Self::occupied(items.iter().map(|i| i >> low));
            let mask = (1u64 << low) - 1;
            return Self {
                ids: items.iter().map(|i| (i & mask) as u32).collect(),
                cells,
                keys: CellKeys::Short(keys, [y, z]),
            };
        }
        let mut items: Vec<(u128, u32)> = at
            .par_iter()
            .with_min_len(4096)
            .enumerate()
            .map(|(i, c)| {
                let [x, y, z] = [0, 1, 2].map(|k| u128::from(part(c, k)));
                (x << 80 | y << 40 | z, i as u32)
            })
            .collect();
        items.par_sort_unstable();
        let (cells, keys) = Self::occupied(items.iter().map(|i| i.0));
        Self {
            ids: items.iter().map(|i| i.1).collect(),
            cells,
            keys: CellKeys::Long(keys),
        }
    }

    /// Starts and keys of the runs of equal keys.
    fn occupied<K: Copy + PartialEq>(keys: impl ExactSizeIterator<Item = K>) -> (Vec<u32>, Vec<K>) {
        let n = keys.len();
        let (mut cells, mut own) = (Vec::with_capacity(n + 1), Vec::<K>::with_capacity(n));
        for (k, key) in keys.enumerate() {
            if own.last() != Some(&key) {
                cells.push(k as u32);
                own.push(key);
            }
        }
        cells.push(n as u32);
        (cells, own)
    }

    /// Calls `f(own, near)` for every occupied cell: `own` are its items and `near` nine runs
    /// that hold the 27 cells round it, in the order of [`Grid::near`]. Returns the results in
    /// item order.
    fn map<T: Send>(
        &self,
        f: impl Fn(std::ops::Range<usize>, &[std::ops::Range<usize>; 9], &mut Vec<T>) + Sync,
    ) -> Vec<T> {
        let side = |k: usize| (k as i64 / 3 - 1, k as i64 % 3 - 1);
        match &self.keys {
            CellKeys::Short(keys, [y, z]) => self.walk(
                keys,
                |key, k| {
                    let (dx, dy) = side(k);
                    let step = (dx << (y + z)) + (dy << z);
                    key.wrapping_add_signed(step - 1)
                },
                |from| from + 2,
                f,
            ),
            CellKeys::Long(keys) => self.walk(
                keys,
                |key, k| {
                    let (dx, dy) = side(k);
                    let step = (i128::from(dx) << 80) + (i128::from(dy) << 40);
                    key.wrapping_add_signed(step - 1)
                },
                |from| from + 2,
                f,
            ),
        }
    }

    /// [`Self::map`] over keys of one width. `first(key, k)` is the first cell of run `k` round
    /// a cell and `last` the last cell of a run.
    fn walk<K: Copy + Ord + Sync, T: Send>(
        &self,
        keys: &[K],
        first: impl Fn(K, usize) -> K + Sync,
        last: impl Fn(K) -> K + Sync,
        f: impl Fn(std::ops::Range<usize>, &[std::ops::Range<usize>; 9], &mut Vec<T>) + Sync,
    ) -> Vec<T> {
        let cells = keys.len();
        let step = 1024;
        let parts: Vec<Vec<T>> = (0..cells.div_ceil(step))
            .into_par_iter()
            .map(|part| {
                let own = part * step..((part + 1) * step).min(cells);
                let mut out =
                    Vec::with_capacity((self.cells[own.end] - self.cells[own.start]) as usize);
                // Both ends of the nine runs only move forward from cell to cell.
                let mut ends = [None::<[usize; 2]>; 9];
                for c in own {
                    let items = self.cells[c] as usize..self.cells[c + 1] as usize;
                    let near = std::array::from_fn(|k| {
                        let from = first(keys[c], k);
                        let to = last(from);
                        let [a, b] =
                            ends[k].get_or_insert_with(|| [keys.partition_point(|i| *i < from); 2]);
                        while *a < cells && keys[*a] < from {
                            *a += 1;
                        }
                        *b = (*b).max(*a);
                        while *b < cells && keys[*b] <= to {
                            *b += 1;
                        }
                        self.cells[*a] as usize..self.cells[*b] as usize
                    });
                    f(items, &near, &mut out);
                }
                out
            })
            .collect();
        let mut all = Vec::with_capacity(self.ids.len());
        for part in parts {
            all.extend(part);
        }
        all
    }
}

/// Grid that accepts points one at a time.
struct LiveGrid {
    cell: f64,
    mask: u64,
    head: Vec<u32>,
    next: Vec<([i32; 3], u32, u32)>,
}

impl LiveGrid {
    fn new(cell: f64, capacity: usize) -> Self {
        let n = (capacity.max(8) * 2).next_power_of_two();
        Self {
            cell,
            mask: n as u64 - 1,
            head: vec![u32::MAX; n],
            next: Vec::with_capacity(capacity),
        }
    }
    fn insert(&mut self, p: Vec3, id: u32) {
        let c = cell_of(p, self.cell);
        let b = bucket(c, self.mask);
        self.next.push((c, id, self.head[b]));
        self.head[b] = self.next.len() as u32 - 1;
    }
    /// True as soon as `f` accepts a point of the 27 cells round `p`.
    fn any(&self, p: Vec3, mut f: impl FnMut(u32) -> bool) -> bool {
        around(cell_of(p, self.cell)).any(|c| {
            let mut k = self.head[bucket(c, self.mask)];
            while k != u32::MAX {
                let (cell, id, next) = self.next[k as usize];
                if cell == c && f(id) {
                    return true;
                }
                k = next;
            }
            false
        })
    }
}

/// Points placed so far, asked for one closer than a fixed distance.
pub(crate) struct ReachGrid {
    grid: LiveGrid,
    pos: Vec<Vec3>,
    reach2: f32,
}

impl ReachGrid {
    /// `count` points are expected on `area`; both only set the size of the tables.
    pub(crate) fn new(reach2: f32, count: usize, area: f32) -> Self {
        let mean = (f64::from(area) / count.max(1) as f64).sqrt();
        // Never below the reach, so the 27 cells round a point hold all that can matter.
        let cell = (f64::from(reach2).sqrt() * 1.0001).max(mean * 0.5);
        Self {
            grid: LiveGrid::new(cell, count.min(1 << 20)),
            pos: Vec::new(),
            reach2,
        }
    }

    pub(crate) fn push(&mut self, p: Vec3) {
        self.grid.insert(p, self.pos.len() as u32);
        self.pos.push(p);
    }

    pub(crate) fn any_within(&self, p: Vec3) -> bool {
        self.grid.any(p, |i| {
            self.pos[i as usize].distance_squared(p) < self.reach2
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Spot {
    /// Triangle of the surface, or the point itself when the input has no polygons.
    tri: u32,
    bary: [f32; 3],
    pos: Vec3,
}

/// Triangles with weighted area, ready to be drawn from.
struct Sampler<'a> {
    surface: &'a Surface,
    /// Density weight at the corners of every triangle.
    weight: Vec<[f32; 3]>,
    sum: Vec<f64>,
    area: f64,
}

impl Sampler<'_> {
    fn total(&self) -> f64 {
        self.sum.last().copied().unwrap_or(0.0)
    }

    /// Point for one random stream, distributed by area times weight.
    fn draw(&self, stream: u64) -> Spot {
        let u = |k: u64| unit(hash2(stream, k));
        let x = u(0) * self.total();
        let t = self
            .sum
            .partition_point(|s| *s <= x)
            .min(self.sum.len() - 1);
        let w = self.weight[t];
        let top = w[0].max(w[1]).max(w[2]);
        let mut bary = [1.0 / 3.0; 3];
        // Inside a triangle the weight is linear: accept in proportion. The mean is at least a
        // third of the top, so 32 tries miss with probability 2e-6.
        for k in 0..32 {
            let (r1, r2) = (u(3 * k + 1).sqrt(), u(3 * k + 2));
            bary = [1.0 - r1, r1 * (1.0 - r2), r1 * r2].map(|b| b as f32);
            let here: f32 = (0..3).map(|j| bary[j] * w[j]).sum();
            if w[0] == w[1] && w[1] == w[2] || u(3 * k + 3) * f64::from(top) <= f64::from(here) {
                break;
            }
        }
        let c = self.surface.corners[t];
        Spot {
            tri: t as u32,
            bary,
            pos: c[0] * bary[0] + c[1] * bary[1] + c[2] * bary[2],
        }
    }
}

/// Weights of `p` in triangle `c`, when it lies inside.
fn inside(c: &[Vec3; 3], p: Vec3) -> Option<[f32; 3]> {
    let (u, v, q) = (c[1] - c[0], c[2] - c[0], p - c[0]);
    let (a, b, d) = (u.dot(u), u.dot(v), v.dot(v));
    let (e, f) = (q.dot(u), q.dot(v));
    let den = a * d - b * b;
    if den <= 0.0 {
        return None;
    }
    let w1 = (d * e - b * f) / den;
    let w2 = (a * f - b * e) / den;
    (w1 >= 0.0 && w2 >= 0.0 && w1 + w2 <= 1.0).then_some([1.0 - w1 - w2, w1, w2])
}

/// Up to this much stretch of the spacing where the density runs to zero.
const LOWEST_DENSITY: f32 = 1.0 / 16.0;

/// Grid of [`progressive`]: distances to the closest point placed so far.
struct NearGrid {
    cell: f64,
    /// Queries without a point this close return it.
    far: f32,
    mask: u64,
    head: Vec<u32>,
    nodes: Vec<([i32; 3], u32, Vec3)>,
}

impl NearGrid {
    fn new(cell: f64, capacity: usize) -> Self {
        let n = (capacity.max(8) * 2).next_power_of_two();
        Self {
            cell,
            far: (cell * cell) as f32,
            mask: n as u64 - 1,
            head: vec![u32::MAX; n],
            nodes: Vec::with_capacity(capacity),
        }
    }

    fn insert(&mut self, p: Vec3) {
        let c = cell_of(p, self.cell);
        let b = bucket(c, self.mask);
        self.nodes.push((c, self.head[b], p));
        self.head[b] = self.nodes.len() as u32 - 1;
    }

    /// Smallest squared distance from `p` to a point, at most `d2`.
    fn closest(&self, p: Vec3, mut d2: f32) -> f32 {
        let c = cell_of(p, self.cell);
        // Squared distance to the slab before, of and after the own cell, per axis. The slack
        // is far above the rounding of the distances it is compared with.
        let gap: [[f64; 3]; 3] = std::array::from_fn(|k| {
            let low = f64::from(c[k]) * self.cell;
            let x = f64::from(p[k]);
            let (a, b) = (x - low, low + self.cell - x);
            [a * a * 0.9999, 0.0, b * b * 0.9999]
        });
        // The own cell first: it usually rules out most of the others.
        const ORDER: [usize; 27] = [
            13, 4, 10, 12, 14, 16, 22, 1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25, 0, 2, 6, 8, 18,
            20, 24, 26,
        ];
        for o in ORDER {
            let (x, y, z) = (o / 9, o / 3 % 3, o % 3);
            if gap[0][x] + gap[1][y] + gap[2][z] > f64::from(d2) {
                continue;
            }
            let n = [
                c[0].wrapping_add(x as i32 - 1),
                c[1].wrapping_add(y as i32 - 1),
                c[2].wrapping_add(z as i32 - 1),
            ];
            let mut k = self.head[bucket(n, self.mask)];
            while k != u32::MAX {
                let (cell, next, q) = self.nodes[k as usize];
                if cell == n {
                    d2 = d2.min(p.distance_squared(q));
                }
                k = next;
            }
        }
        d2
    }
}

/// Best-candidate placement: point `k` is the one of a few draws that lies furthest from all
/// earlier points, so it depends on nothing that comes later.
///
/// Draws and their distances are worked out for a batch of points at once against the points
/// before the batch; only draws next to a point placed within the batch are looked at again.
fn progressive(
    s: &Sampler,
    count: usize,
    seed: u64,
    weight: impl Fn(&Spot) -> f32 + Sync,
) -> Vec<Spot> {
    const TRIES: usize = 8;
    /// Bits that mark the cells round the points of the batch.
    const MARKS: u64 = 1 << 16;
    let mut out: Vec<Spot> = Vec::with_capacity(count);
    let spread = |k: usize| (s.total() / k.max(1) as f64).sqrt();
    let mut level = 1usize;
    let mut grid = NearGrid::new(spread(1), 8);
    let mut marks = vec![0u64; (MARKS / 64) as usize];
    let mut k = 0;
    while k < count {
        if k >= level * 2 {
            // Finer cells at fixed counts, so the total never changes a choice.
            level = k;
            grid = NearGrid::new(spread(k), k * 2);
            for p in &out {
                grid.insert(p.pos);
            }
        }
        let batch = (k / 32).clamp(1, 1024).min(count - k).min(level * 2 - k);
        let draw = |k: usize| -> [(Spot, f32, f32); TRIES] {
            std::array::from_fn(|t| {
                let p = s.draw(hash2(seed, (k * TRIES + t) as u64));
                let w = weight(&p).max(LOWEST_DENSITY);
                (p, w, grid.closest(p.pos, grid.far))
            })
        };
        let draws: Vec<[(Spot, f32, f32); TRIES]> = if batch < 64 {
            (k..k + batch).map(draw).collect()
        } else {
            (k..k + batch)
                .into_par_iter()
                .with_min_len(32)
                .map(draw)
                .collect()
        };
        marks.fill(0);
        let mut placed = NearGrid::new(grid.cell, batch);
        for tries in &draws {
            let mut best: Option<(f32, Spot)> = None;
            for &(p, w, mut d2) in tries {
                let m = bucket(cell_of(p.pos, grid.cell), MARKS - 1);
                if marks[m / 64] >> (m % 64) & 1 == 1 {
                    d2 = placed.closest(p.pos, d2);
                }
                let score = d2 * w;
                if best.is_none_or(|b| score > b.0) {
                    best = Some((score, p));
                }
            }
            if let Some((_, p)) = best {
                if batch > 1 {
                    for c in around(cell_of(p.pos, grid.cell)) {
                        let m = bucket(c, MARKS - 1);
                        marks[m / 64] |= 1 << (m % 64);
                    }
                    placed.insert(p.pos);
                }
                out.push(p);
            }
        }
        for p in &out[k..] {
            grid.insert(p.pos);
        }
        k += batch;
    }
    out
}

/// Order in which any prefix covers the surface: per level, one point for every cell that has
/// none yet, with cells halving from level to level.
fn spread_order(pos: &[Vec3], area: f64, seed: u64) -> Vec<u32> {
    // A random turn for every point; the first in a cell takes it.
    let mut turns: Vec<(u64, u32)> = (0..pos.len() as u32)
        .into_par_iter()
        .with_min_len(4096)
        .map(|i| (hash2(seed ^ 0x5bd1, u64::from(i)), i))
        .collect();
    turns.par_sort_unstable();
    let finest = (area / pos.len().max(1) as f64).sqrt() * 0.5;
    let mut levels = 0u32;
    let mut cell = area.sqrt();
    let mut last = cell;
    while cell > finest && cell.is_finite() {
        last = cell;
        cell *= 0.5;
        levels += 1;
    }
    if levels == 0 {
        return turns.into_iter().map(|t| t.1).collect();
    }
    // Cells halve, so a cell of any level holds whole cells of the next. A point takes its cell
    // at the first level where no other point in the cell has an earlier turn: had a point of
    // the cell been taken before, that one would have the earlier turn. Sorting along a Z-order
    // curve makes every cell of every level one run.
    let mut items: Vec<u128> = turns
        .par_iter()
        .with_min_len(4096)
        .enumerate()
        .map(|(turn, (_, i))| {
            let c = cell_of(pos[*i as usize], last).map(|v| v as u32 ^ 1 << 31);
            zip_bits(c) << 32 | turn as u128
        })
        .collect();
    items.par_sort_unstable();
    let mut level = vec![levels; pos.len()];
    for l in (0..levels).rev() {
        let cell = |i: &u128| i.checked_shr(32 + 3 * (levels - 1 - l)).unwrap_or(0);
        for run in items.chunk_by(|a, b| cell(a) == cell(b)) {
            if let Some(first) = run.iter().map(|i| *i as u32).min() {
                level[first as usize] = l;
            }
        }
    }
    let mut start = vec![0usize; levels as usize + 2];
    for l in &level {
        start[*l as usize + 1] += 1;
    }
    for l in 0..=levels as usize {
        start[l + 1] += start[l];
    }
    let mut out = vec![0u32; pos.len()];
    for ((_, i), l) in turns.iter().zip(&level) {
        out[start[*l as usize]] = *i;
        start[*l as usize] += 1;
    }
    out
}

/// Bits of three numbers in turn, the highest first.
fn zip_bits(c: [u32; 3]) -> u128 {
    let spread = |v: u32| crate::nearest_tree::spread(v & 0xffff);
    let zip = |c: [u32; 3]| spread(c[0]) << 2 | spread(c[1]) << 1 | spread(c[2]);
    u128::from(zip(c.map(|v| v >> 16))) << 48 | u128::from(zip(c))
}

struct Obstacles {
    pos: Vec<Vec3>,
    radius: Vec<f32>,
    grid: Grid,
}

impl Obstacles {
    fn new(geo: &GeoDetail, scale: f32, reach: f32) -> Option<Self> {
        let all = positions(geo);
        let size = geo.point_attrs.get("pscale");
        let (pos, radius): (Vec<Vec3>, Vec<f32>) = all
            .into_iter()
            .enumerate()
            .filter(|(_, p)| p.is_finite())
            .map(|(i, p)| {
                let s = size.and_then(|c| number(c, i)).unwrap_or(1.0) as f32;
                (p, s * scale)
            })
            .filter(|(_, r)| r.is_finite() && *r != 0.0)
            .unzip();
        let top = radius.iter().fold(0.0f32, |a, r| a.max(r.abs()));
        (!pos.is_empty()).then(|| Self {
            grid: Grid::new(&pos, f64::from(top + reach)),
            pos,
            radius,
        })
    }
}

/// Pushes points apart on the surface until neighbours keep `half[i] + half[j]`.
fn relax(
    surface: &Surface,
    spots: &mut [Spot],
    half: impl Fn(&Spot, usize) -> f32 + Sync,
    obstacles: Option<&Obstacles>,
    radius: &[f32],
    iterations: u32,
    seed: u64,
) {
    for it in 0..iterations {
        let want: Vec<f32> = spots
            .par_iter()
            .enumerate()
            .map(|(i, s)| half(s, i))
            .collect();
        let top = want.iter().fold(0.0f32, |a, b| a.max(*b));
        if top <= 0.0 {
            return;
        }
        let pos: Vec<Vec3> = spots.iter().map(|s| s.pos).collect();
        let grid = CellRuns::new(&pos, f64::from(top) * 2.0);
        // Position and half spacing in the order of the grid.
        let sorted: Vec<(Vec3, f32)> = grid
            .ids
            .par_iter()
            .with_min_len(4096)
            .map(|i| (pos[*i as usize], want[*i as usize]))
            .collect();
        let frame = |s: &Spot| {
            let corners = &surface.corners[s.tri as usize];
            (corners[1] - corners[0])
                .cross(corners[2] - corners[0])
                .normalize_or_zero()
        };
        let step = |k: usize, near: &[std::ops::Range<usize>; 9]| -> Option<Spot> {
            let i = grid.ids[k] as usize;
            let s = &spots[i];
            let p = s.pos;
            let n = frame(s);
            let mut push = Vec3::ZERO;
            for other in near.iter().cloned().flatten() {
                let (q, half) = sorted[other];
                let reach = want[i] + half;
                let away = p - q;
                let d2 = away.length_squared();
                if d2 < reach * reach && other != k {
                    let d = d2.sqrt();
                    let dir = if d > reach * 1e-6 {
                        away / d
                    } else {
                        // Coincident points part in a direction both agree on.
                        let j = grid.ids[other] as usize;
                        let (a, b) = (i.min(j) as u64, i.max(j) as u64);
                        let h = hash2(seed ^ u64::from(it), a << 32 | b);
                        let x = unit(h) * TAU;
                        let t = n.any_orthonormal_vector();
                        let v = t * x.cos() as f32 + n.cross(t) * x.sin() as f32;
                        if i < j { v } else { -v }
                    };
                    push += dir * (reach - d);
                }
            }
            push *= 0.45;
            if let Some(o) = obstacles {
                o.grid.near(p, |j| {
                    let (q, r) = (o.pos[j as usize], o.radius[j as usize]);
                    let away = p - q;
                    let d = away.length();
                    if r > 0.0 && d < r + radius[i] {
                        push += away.normalize_or(n) * (r + radius[i] - d);
                    } else if r < 0.0 && d < -r {
                        push -= away.normalize_or_zero() * (want[i].min(d) * 0.5 * (1.0 + d / r));
                    }
                });
            }
            push -= n * n.dot(push);
            let push = push.clamp_length_max(want[i].max(radius[i]));
            if !push.is_finite() || push == Vec3::ZERO {
                return None;
            }
            let q = p + push;
            if let Some(bary) = inside(&surface.corners[s.tri as usize], q) {
                return Some(Spot {
                    tri: s.tri,
                    bary,
                    pos: q,
                });
            }
            // The triangle it leaves bounds the search.
            surface.closest_from(q, s.tri).map(|h| Spot {
                tri: h.tri,
                bary: h.bary,
                pos: h.pos,
            })
        };
        let moved: Vec<Option<Spot>> = grid.map(|own, near, out| {
            out.extend(own.map(|k| step(k, near)));
        });
        for (i, spot) in grid.ids.iter().zip(moved) {
            if let Some(spot) = spot {
                spots[*i as usize] = spot;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Orientation
// ---------------------------------------------------------------------------------------------

/// Rotation of one object: up axis, forward direction, spin and lean.
fn orientation(o: &ScatterOrient, normal: DVec3, blend: f64, stream: u64) -> DQuat {
    let world = Vec3::from_array(o.world_up)
        .as_dvec3()
        .normalize_or(DVec3::Y);
    let up = if blend >= 1.0 {
        world
    } else if blend <= 0.0 {
        normal
    } else {
        // Along the arc, so half way is half the angle.
        (DQuat::IDENTITY.slerp(DQuat::from_rotation_arc(normal, world), blend) * normal).normalize()
    };
    let base = crate::instance_attrs::InstanceReader::frame(
        up,
        o.forward.map(|f| Vec3::from_array(f).as_dvec3()),
    );
    let [lo, hi] = o.spin_deg.map(f64::from);
    let step = f64::from(o.spin_step_deg);
    let mut spin = lo + (hi - lo) * unit(hash2(stream, 101));
    if step > 0.0 {
        // Equal share for every multiple inside the range.
        let (a, b) = ((lo / step).ceil(), (hi / step).floor());
        let full = hi - lo >= 360.0 && (hi - lo) % 360.0 == 0.0;
        let n = (b - a + if full { 0.0 } else { 1.0 }).max(1.0);
        spin = (a + (unit(hash2(stream, 101)) * n).floor()) * step;
    }
    let mut q = DQuat::from_axis_angle(up, spin.to_radians()) * base;
    if o.tilt_deg > 0.0 {
        let side = up.any_orthonormal_vector();
        let a = unit(hash2(stream, 102)) * TAU;
        let axis = side * a.cos() + up.cross(side) * a.sin();
        // Square root: leans fill the cone evenly.
        let lean = f64::from(o.tilt_deg).to_radians() * unit(hash2(stream, 103)).sqrt();
        q = DQuat::from_axis_angle(axis, lean) * q;
    }
    q.normalize()
}

// ---------------------------------------------------------------------------------------------
// The operator
// ---------------------------------------------------------------------------------------------

fn check(p: &ScatterAlignParams) -> Result<(), OpError> {
    let positive = |name: &str, v: f32| {
        if v > 0.0 && v.is_finite() {
            Ok(())
        } else {
            Err(bad_param(
                name,
                format!("{v} is not > 0"),
                "use a positive size in metres",
            ))
        }
    };
    match p.amount {
        ScatterAmount::Size { min, max } => {
            positive("amount.min", min)?;
            positive("amount.max", max)?;
            if min > max {
                return Err(bad_param("amount.min", "it is above max", "swap the two"));
            }
        }
        ScatterAmount::Density(d) => positive("amount.density", d)?,
        ScatterAmount::Spacing { mean, min } => {
            positive("amount.mean", mean)?;
            if !(0.0..=mean).contains(&min) {
                return Err(bad_param(
                    "amount.min",
                    format!("{min} is outside 0..{mean}"),
                    "use a smaller gap than the mean",
                ));
            }
        }
        ScatterAmount::Count(_) => {}
    }
    if !(p.coverage > 0.0 && p.coverage <= 1.0) {
        return Err(bad_param(
            "coverage",
            format!("{} is outside 0..1", p.coverage),
            "0.5 is loose, 0.8 is tight",
        ));
    }
    let o = &p.orient;
    finite(
        "orient",
        &[
            o.spin_deg[0],
            o.spin_deg[1],
            o.spin_step_deg,
            o.tilt_deg,
            o.up_blend,
        ],
    )?;
    finite("orient.world_up", &o.world_up)?;
    finite("orient.forward", &o.forward.unwrap_or_default())?;
    finite("obstacle_scale", &[p.obstacle_scale])?;
    finite("overlap_tolerance", &[p.overlap_tolerance])?;
    if o.spin_deg[0] > o.spin_deg[1] {
        return Err(bad_param(
            "orient.spin_deg",
            "the range runs backwards",
            "swap the two ends",
        ));
    }
    Ok(())
}

fn too_many(n: f64) -> OpError {
    bad_param(
        "amount",
        format!("it asks for {n:.0} points, above the limit of {MAX_SCATTER_POINTS}"),
        "use larger sizes, less density, or scatter in tiles",
    )
}

/// Scatters points on the polygons of `src`; a cloud without polygons keeps its points and is
/// only thinned and turned. `obstacles` are points to keep clear of.
pub fn scatter_align(
    src: &GeoDetail,
    obstacles: Option<&GeoDetail>,
    params: &ScatterAlignParams,
) -> Result<(GeoDetail, ScatterReport), OpError> {
    check(params)?;
    let mut report = ScatterReport::default();
    let keep = mask(
        src,
        GroupDomain::Prim,
        params.group.as_deref(),
        src.prim_count,
    )?;
    let attr_values = |name: &Option<String>, what: &str| -> Result<Option<Vec<f32>>, OpError> {
        name.as_ref()
            .map(|n| {
                let v = numbers(src, AttrDomain::Point, n, what)?;
                Ok(v.into_iter()
                    .map(|x| if x.is_finite() { x.max(0.0) } else { 0.0 })
                    .collect())
            })
            .transpose()
    };
    let density = attr_values(&params.density_attr, "a density")?;
    let size = attr_values(&params.size_attr, "a size")?;
    let blend_by = attr_values(&params.orient.up_blend_attr, "a blend")?;
    let mut clock = crate::phase_clock::Phases::start("scatter");
    let mut surface = Surface::new(src, |p| keep[p]);
    let relaxed = !surface.is_empty() && !params.stable && params.relax_iterations > 0;
    if relaxed {
        surface.index();
    }
    clock.lap("surface");
    let refs = point_refs(src);
    let cloud = !src
        .primitives
        .iter()
        .any(|k| matches!(k, crate::geo_detail::GeoPrimKind::Polygon { .. }));

    // ---- areas and weights ----
    let corner = |t: usize, k: usize| refs[surface.verts[t][k] as usize] as usize;
    let coverage = f64::from(params.coverage);
    let sized = matches!(
        params.amount,
        ScatterAmount::Size { .. } | ScatterAmount::Spacing { .. }
    );
    let mut sampler = Sampler {
        surface: &surface,
        weight: Vec::with_capacity(surface.corners.len()),
        sum: Vec::with_capacity(surface.corners.len()),
        area: 0.0,
    };
    let mut total = 0.0;
    for (t, c) in surface.corners.iter().enumerate() {
        let c = c.map(|p| p.as_dvec3());
        let area = (c[1] - c[0]).cross(c[2] - c[0]).length() * 0.5;
        let w: [f32; 3] = std::array::from_fn(|k| {
            let d = density.as_ref().map_or(1.0, |d| d[corner(t, k)]);
            // Objects twice as large come four times as rarely.
            let s = size.as_ref().map_or(1.0, |s| s[corner(t, k)]);
            if sized && s > 0.0 {
                d / (s * s)
            } else if s > 0.0 {
                d
            } else {
                0.0
            }
        });
        sampler.area += area;
        total += area * f64::from(w[0] + w[1] + w[2]) / 3.0;
        sampler.weight.push(w);
        sampler.sum.push(total);
    }
    report.area = sampler.area;

    // ---- how many, how large ----
    let (count, base_r, floor_r): (f64, [f64; 2], f64) = match params.amount {
        ScatterAmount::Size { min, max } => {
            let (a, b) = (f64::from(min), f64::from(max));
            (total * HEX * coverage / (a * b), [a, b], a)
        }
        ScatterAmount::Spacing { mean, min } => {
            let r = f64::from(mean) * 0.5;
            (
                total * HEX * coverage / (r * r),
                [r, r],
                f64::from(min) * 0.5,
            )
        }
        ScatterAmount::Density(d) => {
            let r = (HEX * coverage / f64::from(d)).sqrt();
            (total * f64::from(d), [r, r], 0.0)
        }
        ScatterAmount::Count(n) => {
            let r = (HEX * coverage * total / n.max(1) as f64).sqrt();
            (n as f64, [r, r], 0.0)
        }
    };
    let mut count = if cloud {
        src.point_count as f64
    } else {
        count.round()
    };
    if count > MAX_SCATTER_POINTS as f64 {
        return Err(too_many(count));
    }
    if cloud && src.point_count == 0 {
        report.warnings.push("the input is empty".into());
    }
    if !cloud && (total <= 0.0 || !total.is_finite()) {
        if count > 0.0 || src.point_count == 0 || total <= 0.0 {
            report
                .warnings
                .push("the surface has no area to scatter on".into());
        }
        count = 0.0;
    }
    let count = count as usize;
    report.requested = count;

    // ---- place ----
    let mix = |s: &Spot, v: &Option<Vec<f32>>| -> f32 {
        v.as_ref().map_or(1.0, |v| {
            if cloud {
                v[s.tri as usize]
            } else {
                (0..3)
                    .map(|k| v[corner(s.tri as usize, k)] * s.bary[k])
                    .sum()
            }
        })
    };
    let local = |s: &Spot| mix(s, &density).max(LOWEST_DENSITY);
    // Radius of the disc of point `i` at a spot.
    let [a, b] = base_r;
    let disc = |s: &Spot, i: usize| -> f32 {
        // Golden-ratio steps: any run of points holds an even mix of sizes.
        let u = (unit(hash2(params.seed, 0x51ce)) + i as f64 * 0.618_033_988_749_894_9).fract();
        let r = if a == b { a } else { a * b / (b - u * (b - a)) } as f32 * mix(s, &size);
        // Without a given size the discs follow the local density.
        if sized || cloud {
            r
        } else {
            r / local(s).sqrt()
        }
    };
    let own_size = src.point_attrs.get("pscale").filter(|_| cloud);
    let mut spots: Vec<Spot> = if cloud {
        positions(src)
            .into_iter()
            .enumerate()
            .filter(|(_, p)| p.is_finite())
            .map(|(i, pos)| Spot {
                tri: i as u32,
                bary: [1.0, 0.0, 0.0],
                pos,
            })
            .collect()
    } else if params.stable {
        progressive(&sampler, count, params.seed, |s| mix(s, &density))
    } else {
        (0..count)
            .into_par_iter()
            .with_min_len(1024)
            .map(|i| sampler.draw(hash2(params.seed, i as u64)))
            .collect()
    };
    clock.lap("draw");
    let radii = |spots: &[Spot]| -> Vec<f32> {
        spots
            .par_iter()
            .enumerate()
            .map(
                |(i, s)| match own_size.and_then(|c| number(c, s.tri as usize)) {
                    Some(v) => (v as f32).max(0.0),
                    None => disc(s, i),
                },
            )
            .collect()
    };
    let first = radii(&spots);
    let reach = first.iter().fold(0.0f32, |a, r| a.max(*r));
    let obstacles = obstacles.and_then(|g| Obstacles::new(g, params.obstacle_scale, reach * 2.0));
    if relaxed && !spots.is_empty() {
        // Ideal hexagonal spacing for this coverage, wider where the density is lower.
        let half = |s: &Spot, i: usize| {
            let r = disc(s, i) / params.coverage.sqrt();
            if sized { r / local(s).sqrt() } else { r }
        };
        relax(
            &surface,
            &mut spots,
            half,
            obstacles.as_ref(),
            &first,
            params.relax_iterations.min(200),
            params.seed,
        );
    }
    clock.lap("relax");
    let mut radius = radii(&spots);

    // ---- thin out ----
    let mut alive = vec![true; spots.len()];
    if let Some(o) = &obstacles {
        for (i, s) in spots.iter().enumerate() {
            o.grid.near(s.pos, |j| {
                let r = o.radius[j as usize];
                let d = s.pos.distance(o.pos[j as usize]);
                if r > 0.0 && d < r + radius[i] - params.overlap_tolerance {
                    alive[i] = false;
                }
            });
        }
        report.removed_obstacle = alive.iter().filter(|a| !**a).count();
    }
    let mut pos: Vec<Vec3> = spots.iter().map(|s| s.pos).collect();
    let mut dropped = Vec::new();
    let top = radius.iter().fold(0.0f32, |a, r| a.max(*r));
    if params.overlap != OverlapRule::Keep && top > 0.0 {
        let tol = params.overlap_tolerance.max(0.0);
        // Half the tolerance absorbs rounding in the distances.
        let clash = |ri: f32, rj: f32, d: f32| ri + rj - d > tol * 0.5;
        if params.overlap == OverlapRule::Shrink {
            let grid = Grid::new(&pos, f64::from(top) * 2.0);
            let small: Vec<f32> = (0..pos.len())
                .into_par_iter()
                .with_min_len(512)
                .map(|i| {
                    let mut r = radius[i];
                    if alive[i] {
                        grid.near(pos[i], |j| {
                            let j = j as usize;
                            let d = pos[i].distance(pos[j]);
                            if j != i && alive[j] && clash(radius[i], radius[j], d) {
                                // Both give in proportion, so the pair just touches.
                                r = r.min(d * radius[i] / (radius[i] + radius[j]));
                            }
                        });
                    }
                    r.max((floor_r as f32).min(radius[i]))
                })
                .collect();
            report.shrunk = small.iter().zip(&radius).filter(|(a, b)| a < b).count();
            radius = small;
        }
        // Points that clash with nobody, whoever survives, are settled at once.
        let grid = CellRuns::new(&pos, f64::from(top) * 2.0);
        let sorted: Vec<(Vec3, f32)> = grid
            .ids
            .par_iter()
            .with_min_len(4096)
            .map(|i| (pos[*i as usize], radius[*i as usize]))
            .collect();
        let crowded: Vec<bool> = grid.map(|own, near, out| {
            for k in own {
                let (p, r) = sorted[k];
                out.push(near.iter().cloned().flatten().any(|other| {
                    let (q, s) = sorted[other];
                    clash(r, s, p.distance(q)) && other != k
                }));
            }
        });
        let mut check = vec![false; pos.len()];
        for (i, c) in grid.ids.iter().zip(crowded) {
            check[*i as usize] = c;
        }
        let mut grid = LiveGrid::new(f64::from(top) * 2.0, pos.len());
        // Large discs first, because small ones find a new place more easily.
        let mut turn: Vec<usize> = (0..pos.len()).filter(|i| alive[*i] && check[*i]).collect();
        if !params.stable {
            turn.par_sort_unstable_by(|a, b| radius[*b].total_cmp(&radius[*a]).then(a.cmp(b)));
        }
        for i in turn {
            let hit = grid.any(pos[i], |j| {
                let j = j as usize;
                clash(radius[i], radius[j], pos[i].distance(pos[j]))
            });
            if hit {
                alive[i] = false;
                report.removed_overlap += 1;
                dropped.push(i);
            } else {
                grid.insert(pos[i], i as u32);
            }
        }
    }

    clock.lap("thin");
    // Loose points get a few new places, so the asked coverage is met. The order of
    // `stable` must not depend on the count, so there the gaps stay.
    if !cloud && !params.stable && !dropped.is_empty() {
        let mut grid = LiveGrid::new(f64::from(top) * 2.0, pos.len());
        for i in (0..pos.len()).filter(|i| alive[*i]) {
            grid.insert(pos[i], i as u32);
        }
        let tol = params.overlap_tolerance.max(0.0) * 0.5;
        // Places next to the points that stay are taken for good, so those are ruled out for
        // all points at once. What is left is tried in turn.
        let open: Vec<Vec<(Spot, f32)>> = dropped
            .par_iter()
            .with_min_len(16)
            .map(|&i| {
                let mut open = Vec::new();
                for turn in 0..REPLACE_TRIES {
                    let stream = hash2(hash2(params.seed ^ 0x7e91, i as u64), turn);
                    let s = sampler.draw(stream);
                    let r = disc(&s, i);
                    let taken =
                        |j: u32| r + radius[j as usize] - s.pos.distance(pos[j as usize]) > tol;
                    let mut blocked = r > top || grid.any(s.pos, taken);
                    if let Some(o) = obstacles.as_ref().filter(|_| !blocked) {
                        o.grid.near(s.pos, |j| {
                            let far = o.pos[j as usize].distance(s.pos);
                            let size = o.radius[j as usize];
                            blocked |= size > 0.0 && far < size + r - tol;
                        });
                    }
                    if !blocked {
                        open.push((s, r));
                    }
                }
                open
            })
            .collect();
        for (i, open) in dropped.into_iter().zip(open) {
            for (s, r) in open {
                let taken = |j: u32| r + radius[j as usize] - s.pos.distance(pos[j as usize]) > tol;
                if !grid.any(s.pos, taken) {
                    grid.insert(s.pos, i as u32);
                    (spots[i], pos[i], radius[i], alive[i]) = (s, s.pos, r, true);
                    report.removed_overlap -= 1;
                    break;
                }
            }
        }
    }

    clock.lap("replace");
    // ---- order ----
    let survivors: Vec<u32> = (0..pos.len() as u32)
        .filter(|i| alive[*i as usize])
        .collect();
    let order: Vec<u32> = if cloud || params.stable {
        survivors
    } else {
        let p: Vec<Vec3> = survivors.iter().map(|i| pos[*i as usize]).collect();
        spread_order(&p, report.area, params.seed)
            .into_iter()
            .map(|k| survivors[k as usize])
            .collect()
    };
    let n = order.len();
    report.points = n;
    let discs: f64 = order
        .iter()
        .map(|i| f64::from(radius[*i as usize]).powi(2))
        .sum();
    if report.area > 0.0 {
        // Disc area over the area that hexagonal packing fills.
        report.coverage = discs / (HEX * report.area);
    }

    clock.lap("order");
    // ---- frames ----
    let input_n = match src.point_attrs.get("N") {
        Some(AttrColumn::Vec3(c)) if cloud => Some(c),
        _ => None,
    };
    if cloud && n > 0 && input_n.is_none() {
        report
            .warnings
            .push("the input points have no N; Y is used as their normal".into());
    }
    let input_orient = match src.point_attrs.get("orient") {
        Some(AttrColumn::Quat(c) | AttrColumn::Vec4(c)) if cloud => Some(c),
        _ => None,
    };
    let frames: Vec<([f32; 3], [f32; 4])> = order
        .par_iter()
        .with_min_len(1024)
        .map(|&i| {
            let s = &spots[i as usize];
            let normal = if cloud {
                input_n
                    .and_then(|c| c.get(s.tri as usize))
                    .map_or(DVec3::Y, |v| Vec3::from_array(v).as_dvec3())
            } else {
                let c = surface.corners[s.tri as usize].map(|p| p.as_dvec3());
                (c[1] - c[0]).cross(c[2] - c[0])
            }
            .normalize_or(DVec3::Y);
            let blend = f64::from(params.orient.up_blend * mix(s, &blend_by));
            let stream = hash2(params.seed ^ 0x0123_4567, u64::from(i));
            let mut q = orientation(&params.orient, normal, blend, stream);
            if let Some(o) = input_orient.and_then(|c| c.get(s.tri as usize)) {
                q *= Quat::from_array(o).as_dquat().normalize();
            }
            (
                normal.as_vec3().to_array(),
                q.as_quat().normalize().to_array(),
            )
        })
        .collect();

    clock.lap("frames");
    // ---- output ----
    let mut out = GeoDetail::new();
    out.point_count = n;
    out.interner = src.interner.clone();
    let mut put = |name: &str, col: AttrColumn, rule: AttrInterpRule| {
        out.point_attrs.insert(name.into(), col);
        out.set_attr_interp_rule(AttrDomain::Point, name, rule);
    };
    let at = |k: usize| &spots[order[k] as usize];
    let vec3s = |v: Vec<[f32; 3]>| AttrColumn::Vec3(PagedColumn::from_vec(v, [0.0; 3]));
    let ints = |v: Vec<i32>| AttrColumn::I32(PagedColumn::from_vec(v, 0));
    use AttrInterpRule::{CopyParent, Lerp, RecomputeNormal};
    put(
        "P",
        vec3s((0..n).map(|k| at(k).pos.to_array()).collect()),
        Lerp,
    );
    put(
        "N",
        vec3s(frames.iter().map(|f| f.0).collect()),
        RecomputeNormal,
    );
    put(
        "orient",
        AttrColumn::Quat(PagedColumn::from_vec(
            frames.iter().map(|f| f.1).collect(),
            [0.0, 0.0, 0.0, 1.0],
        )),
        Lerp,
    );
    put(
        "pscale",
        AttrColumn::F32(PagedColumn::from_vec(
            order.iter().map(|i| radius[*i as usize]).collect(),
            1.0,
        )),
        Lerp,
    );
    // A cloud keeps the ids it came with.
    if !(cloud && src.point_attrs.contains_key("id")) {
        put(
            "id",
            ints(order.iter().map(|i| *i as i32).collect()),
            CopyParent,
        );
    }
    if !cloud {
        let prim = |k: usize| surface.prim[at(k).tri as usize] as i32;
        put("source_prim", ints((0..n).map(prim).collect()), CopyParent);
        put(
            "source_uvw",
            vec3s((0..n).map(|k| at(k).bary).collect()),
            CopyParent,
        );
    }
    if params.sample_attributes {
        sample_surface(
            &mut out,
            src,
            (!cloud).then_some(&surface),
            &refs,
            n,
            &|k| *at(k),
        );
    }
    carry_detail(&mut out, src);
    Ok((out, report))
}

/// Copies attributes and groups of the source onto the points: point values first, then
/// corners, then faces, each only under names that are still free.
fn sample_surface(
    out: &mut GeoDetail,
    src: &GeoDetail,
    surface: Option<&Surface>,
    refs: &[u32],
    n: usize,
    at: &(dyn Fn(usize) -> Spot + Sync),
) {
    use AttrDomain::{Point, Primitive, Vertex};
    let index = |d: AttrDomain, s: &Spot| -> ([usize; 3], [f32; 3]) {
        let Some(f) = surface else {
            return ([s.tri as usize; 3], [1.0, 0.0, 0.0]);
        };
        let v = f.verts[s.tri as usize];
        match d {
            Vertex => (v.map(|v| v as usize), s.bary),
            Point => (v.map(|v| refs[v as usize] as usize), s.bary),
            _ => ([f.prim[s.tri as usize] as usize; 3], [1.0, 0.0, 0.0]),
        }
    };
    let classes: &[AttrDomain] = if surface.is_some() {
        &[Point, Vertex, Primitive]
    } else {
        &[Point]
    };
    for &d in classes {
        for (name, col) in src.domain_attrs(d) {
            // Topology and per-corner frames mean nothing on a loose point.
            let internal = matches!(
                (d, name.as_str()),
                (Vertex, "point_ref" | "N" | "tangent") | (Primitive, "hole_flag" | "smooth")
            );
            if internal || out.point_attrs.contains_key(name) {
                continue;
            }
            let rule = src.get_attr_interp_rule(d, name);
            let mut new = AttrColumn::new_default(col.kind(), n);
            new.fill_values(n, |k| {
                let (i, w) = index(d, &at(k));
                if w[0] == 1.0 {
                    col.get_value(i[0], &src.interner)
                } else {
                    col.interpolate_barycentric(i, w, rule, &src.interner)
                }
            });
            out.point_attrs.insert(name.clone(), new);
            out.set_attr_interp_rule(Point, name, rule);
        }
    }
    for (d, groups) in [(Point, &src.point_groups), (Primitive, &src.prim_groups)] {
        if surface.is_none() && d == Primitive {
            continue;
        }
        for (name, g) in groups {
            for k in 0..n {
                let (i, w) = index(d, &at(k));
                let share: f32 = (0..3).filter(|&j| g.contains(i[j])).map(|j| w[j]).sum();
                let old = out.point_groups.get(name).is_some_and(|o| o.contains(k));
                out.set_group_member(GroupDomain::Point, name, k, old || share >= 0.5);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo_detail::AttrValue;
    use crate::geo_detail::AttrType;
    use crate::primitives::*;

    fn plane(size: f32, cells: u32) -> GeoDetail {
        GeoDetail::from_polymesh(&primitive_grid(size, size, cells, cells))
    }

    fn sizes(g: &GeoDetail) -> Vec<f32> {
        (0..g.point_count)
            .map(|i| number(&g.point_attrs["pscale"], i).unwrap() as f32)
            .collect()
    }

    fn ids(g: &GeoDetail) -> Vec<i32> {
        (0..g.point_count)
            .map(|i| number(&g.point_attrs["id"], i).unwrap() as i32)
            .collect()
    }

    fn quat(g: &GeoDetail, i: usize) -> Quat {
        match &g.point_attrs["orient"] {
            AttrColumn::Quat(c) => Quat::from_array(c.get(i).unwrap()),
            _ => panic!(),
        }
    }

    /// Overlapping pairs deeper than `tol`, by checking all pairs.
    fn overlaps(g: &GeoDetail, tol: f32) -> usize {
        let (p, r) = (positions(g), sizes(g));
        (0..p.len())
            .map(|i| {
                (0..i)
                    .filter(|&j| r[i] + r[j] - p[i].distance(p[j]) > tol)
                    .count()
            })
            .sum()
    }

    /// Nearest-neighbour distances of the points at least `rim` inside the plane.
    fn nearest(p: &[Vec3], half: f32) -> Vec<f32> {
        (0..p.len())
            .filter(|&i| p[i].x.abs() < half && p[i].z.abs() < half)
            .map(|i| {
                (0..p.len())
                    .filter(|&j| j != i)
                    .map(|j| p[i].distance_squared(p[j]))
                    .fold(f32::INFINITY, f32::min)
                    .sqrt()
            })
            .collect()
    }

    fn relative_deviation(v: &[f32]) -> f32 {
        let n = v.len() as f32;
        let mean = v.iter().sum::<f32>() / n;
        (v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n).sqrt() / mean
    }

    #[test]
    fn coverage_is_met_without_overlaps() {
        let src = plane(20.0, 4);
        for (min, max) in [(0.15, 0.15), (0.08, 0.3)] {
            for overlap in [OverlapRule::Remove, OverlapRule::Shrink] {
                let p = ScatterAlignParams {
                    amount: ScatterAmount::Size { min, max },
                    overlap,
                    ..Default::default()
                };
                let (g, r) = scatter_align(&src, None, &p).unwrap();
                assert_eq!(overlaps(&g, 1e-4), 0);
                println!("{min}..{max} {overlap:?}: {r:?}");
                assert!((r.coverage - 0.5).abs() <= 0.02, "{r:?}");
                let q = scatter_align(&src, None, &p).unwrap().0;
                assert_eq!(q, g);
                assert!(
                    sizes(&g)
                        .iter()
                        .all(|r| (min * 0.999..=max * 1.001).contains(r))
                );
            }
        }
        // Relaxed points of one size are evenly spaced.
        let p = ScatterAlignParams {
            amount: ScatterAmount::Count(3000),
            ..Default::default()
        };
        let (g, r) = scatter_align(&src, None, &p).unwrap();
        let dev = relative_deviation(&nearest(&positions(&g), 9.0));
        println!("relative spacing deviation {dev}, {r:?}");
        assert!(dev < 0.15, "{dev}");
        assert!(
            positions(&g)
                .iter()
                .all(|p| p.y == 0.0 && p.x.abs() <= 10.0 && p.z.abs() <= 10.0)
        );
    }

    #[test]
    fn linear_density_gives_linear_strips() {
        let mut src = plane(10.0, 20);
        let d = positions(&src).iter().map(|p| (p.x + 5.0) / 10.0).collect();
        src.point_attrs
            .insert("d".into(), AttrColumn::F32(PagedColumn::from_vec(d, 0.0)));
        for stable in [false, true] {
            let p = ScatterAlignParams {
                amount: ScatterAmount::Density(200.0),
                density_attr: Some("d".into()),
                stable,
                ..Default::default()
            };
            let (g, r) = scatter_align(&src, None, &p).unwrap();
            assert_eq!(r.requested, 10_000);
            let mut n = [0.0f64; 10];
            for p in positions(&g) {
                n[((p.x + 5.0) as usize).min(9)] += 1.0;
            }
            // Least squares line through the ten counts.
            let mx = 4.5;
            let my = n.iter().sum::<f64>() / 10.0;
            let sxy: f64 = (0..10).map(|i| (i as f64 - mx) * (n[i] - my)).sum();
            let sxx: f64 = (0..10).map(|i| (i as f64 - mx).powi(2)).sum();
            let syy: f64 = n.iter().map(|y| (y - my).powi(2)).sum();
            let r2 = sxy * sxy / (sxx * syy);
            println!("stable {stable}: strips {n:?} R2 {r2}, {r:?}");
            assert!(r2 >= 0.99, "{r2}");
        }
    }

    #[test]
    fn stable_mode_keeps_points_and_prefixes_spread() {
        let src = plane(10.0, 3);
        let make = |density| {
            let p = ScatterAlignParams {
                amount: ScatterAmount::Density(density),
                stable: true,
                overlap: OverlapRule::Keep,
                ..Default::default()
            };
            scatter_align(&src, None, &p).unwrap().0
        };
        let (few, many) = (make(5.0), make(40.0));
        assert_eq!((few.point_count, many.point_count), (500, 4000));
        assert_eq!(positions(&few), positions(&many)[..500]);
        assert_eq!(ids(&few), (0..500).collect::<Vec<_>>());

        // Largest hole of a prefix, in units of its mean spacing.
        let hole = |p: &[Vec3]| {
            let mut worst = 0.0f32;
            for x in 0..60 {
                for z in 0..60 {
                    let q = Vec3::new(x as f32 / 6.0 - 4.92, 0.0, z as f32 / 6.0 - 4.92);
                    let d = p
                        .iter()
                        .map(|p| p.distance(q))
                        .fold(f32::INFINITY, f32::min);
                    worst = worst.max(d);
                }
            }
            worst / (100.0 / p.len() as f32).sqrt()
        };
        let p = ScatterAlignParams {
            amount: ScatterAmount::Count(4000),
            ..Default::default()
        };
        let relaxed = scatter_align(&src, None, &p).unwrap().0;
        for g in [&many, &relaxed] {
            for n in [16, 64, 250, 1000] {
                let h = hole(&positions(g)[..n]);
                println!("prefix {n}: hole {h}");
                assert!(h < 1.6, "prefix {n}: {h}");
            }
        }
    }

    #[test]
    fn slope_blend_spin_and_tilt() {
        // Plane turned 45 degrees about X; the grid's faces look along +Y.
        let mut m = primitive_grid(10.0, 10.0, 2, 2);
        let turn = Quat::from_rotation_x(std::f32::consts::FRAC_PI_4);
        m.positions.iter_mut().for_each(|p| *p = turn * *p);
        let src = GeoDetail::from_polymesh(&m);
        let normal = turn * Vec3::Y;
        let make = |orient: ScatterOrient| {
            let p = ScatterAlignParams {
                amount: ScatterAmount::Count(400),
                orient,
                ..Default::default()
            };
            scatter_align(&src, None, &p).unwrap().0
        };
        let off = |q: Quat, up: Vec3| {
            (q * Vec3::Y)
                .as_dvec3()
                .angle_between(up.as_dvec3())
                .to_degrees()
        };
        let g = make(ScatterOrient {
            up_blend: 1.0,
            ..Default::default()
        });
        for i in 0..g.point_count {
            let up = quat(&g, i) * Vec3::Y;
            assert!(up.cross(Vec3::Y).length().asin().to_degrees() < 0.01);
        }
        let g = make(ScatterOrient {
            up_blend: 0.5,
            ..Default::default()
        });
        let half = off(quat(&g, 3), Vec3::Y);
        assert!((half - 22.5).abs() < 0.05, "{half}");

        // Forward toward +X; steps of 90 degrees hit all four sides about equally.
        let g = make(ScatterOrient {
            forward: Some([1.0, 0.0, 0.0]),
            spin_step_deg: 90.0,
            ..Default::default()
        });
        let mut sides = [0; 4];
        for i in 0..g.point_count {
            let q = quat(&g, i);
            assert!((q * Vec3::Y).dot(normal) > 0.999_999);
            let z = q * Vec3::Z;
            let a = z
                .dot(normal.cross(Vec3::X))
                .atan2(z.dot(Vec3::X))
                .to_degrees()
                / 90.0;
            assert!((a - a.round()).abs() < 1e-3, "{a}");
            sides[(a.round() as i32).rem_euclid(4) as usize] += 1;
        }
        assert!(sides.iter().all(|s| *s > 60), "{sides:?}");
        let g = make(ScatterOrient {
            spin_deg: [0.0; 2],
            forward: Some([1.0, 0.0, 0.0]),
            ..Default::default()
        });
        assert!((quat(&g, 7) * Vec3::Z).distance(Vec3::X) < 1e-5);

        let g = make(ScatterOrient {
            tilt_deg: 10.0,
            ..Default::default()
        });
        let lean: Vec<f64> = (0..g.point_count)
            .map(|i| off(quat(&g, i), normal))
            .collect();
        assert!(lean.iter().all(|l| *l < 10.05) && lean.iter().any(|l| *l > 9.0));
    }

    #[test]
    fn surface_data_groups_and_obstacles_reach_the_points() {
        let mut src = plane(10.0, 10);
        for p in 0..src.prim_count {
            src.set_group_member(GroupDomain::Prim, "moss", p, p % 2 == 0);
        }
        src.ensure_attr(
            AttrDomain::Primitive,
            "tag",
            AttrType::I32,
            AttrInterpRule::CopyParent,
        );
        for p in 0..src.prim_count {
            src.prim_attrs
                .get_mut("tag")
                .unwrap()
                .set_value(p, AttrValue::I32(p as i32));
        }
        let mut rocks = GeoDetail::new();
        rocks.add_point(Vec3::ZERO);
        rocks.add_point(Vec3::new(3.0, 0.0, 3.0));
        rocks.point_attrs.insert(
            "pscale".into(),
            AttrColumn::F32(PagedColumn::from_vec(vec![2.0, 1.0], 1.0)),
        );
        let p = ScatterAlignParams {
            amount: ScatterAmount::Size { min: 0.1, max: 0.1 },
            ..Default::default()
        };
        let (g, _) = scatter_align(&src, Some(&rocks), &p).unwrap();
        let (pos, r) = (positions(&g), sizes(&g));
        assert!(g.point_count > 1000);
        for i in 0..g.point_count {
            for (k, need) in [(0, 2.0), (1, 1.0)] {
                assert!(pos[i].distance(rocks.point_position(k)) >= need + r[i] - 2e-4);
            }
            let face = number(&g.point_attrs["source_prim"], i).unwrap() as usize;
            assert_eq!(number(&g.point_attrs["tag"], i), Some(face as f64));
            assert_eq!(g.point_groups["moss"].contains(i), face % 2 == 0);
            // The recorded face and weights give back the position.
            let range = crate::sop_kit::prim_range(&src.primitives[face]);
            let inside = range
                .map(|v| src.point_position(src.vertex_point_ref(v) as usize))
                .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |b, p| {
                    (b.0.min(p), b.1.max(p))
                });
            assert!(pos[i].cmpge(inside.0 - 1e-4).all() && pos[i].cmple(inside.1 + 1e-4).all());
        }
        // Attraction gathers points round the rocks.
        let pull = ScatterAlignParams {
            obstacle_scale: -1.0,
            overlap: OverlapRule::Keep,
            ..p.clone()
        };
        let close = |g: &GeoDetail| {
            positions(g)
                .iter()
                .filter(|p| p.distance(Vec3::ZERO) < 1.0)
                .count()
        };
        let free = scatter_align(
            &src,
            None,
            &ScatterAlignParams {
                overlap: OverlapRule::Keep,
                ..p.clone()
            },
        )
        .unwrap()
        .0;
        let near = scatter_align(&src, Some(&rocks), &pull).unwrap().0;
        assert!(
            close(&near) > close(&free),
            "{} {}",
            close(&near),
            close(&free)
        );
        // Only on a group.
        let p = ScatterAlignParams {
            group: Some("moss".into()),
            ..p
        };
        let (g, _) = scatter_align(&src, None, &p).unwrap();
        assert_eq!(g.point_groups["moss"].count_ones(), g.point_count);
    }

    #[test]
    fn existing_points_are_thinned_and_turned() {
        let mut src = GeoDetail::new();
        for x in [0.0, 0.5, 3.0] {
            src.add_point(Vec3::X * x);
        }
        src.ensure_attr(
            AttrDomain::Point,
            "id",
            AttrType::I32,
            AttrInterpRule::CopyParent,
        );
        for i in 0..3 {
            src.point_attrs
                .get_mut("id")
                .unwrap()
                .set_value(i, AttrValue::I32(40 + i as i32));
        }
        let p = ScatterAlignParams {
            amount: ScatterAmount::Size { min: 0.5, max: 0.5 },
            ..Default::default()
        };
        let (g, r) = scatter_align(&src, None, &p).unwrap();
        assert_eq!((r.points, r.removed_overlap), (2, 1));
        assert_eq!(ids(&g), [40, 42]);
        assert!(r.warnings[0].contains("no N"));
    }

    #[test]
    fn bad_input_is_an_error_or_a_warning() {
        let src = plane(10.0, 2);
        let p = |amount| ScatterAlignParams {
            amount,
            ..Default::default()
        };
        for amount in [
            ScatterAmount::Size { min: 0.0, max: 1.0 },
            ScatterAmount::Size { min: 2.0, max: 1.0 },
            ScatterAmount::Size {
                min: f32::NAN,
                max: 1.0,
            },
            ScatterAmount::Density(-1.0),
            ScatterAmount::Spacing {
                mean: 1.0,
                min: 2.0,
            },
            ScatterAmount::Count(MAX_SCATTER_POINTS + 1),
            ScatterAmount::Size {
                min: 1e-4,
                max: 1e-4,
            },
        ] {
            assert!(scatter_align(&src, None, &p(amount)).is_err(), "{amount:?}");
        }
        let none = p(ScatterAmount::Count(0));
        assert_eq!(scatter_align(&src, None, &none).unwrap().0.point_count, 0);
        let mut flat = src.clone();
        crate::sop_kit::set_positions(&mut flat, &vec![Vec3::ONE; src.point_count]);
        for g in [&GeoDetail::new(), &flat] {
            let (out, r) = scatter_align(g, None, &p(ScatterAmount::Count(10))).unwrap();
            assert_eq!(out.point_count, 0);
            assert!(!r.warnings.is_empty(), "{r:?}");
        }
        let missing = ScatterAlignParams {
            density_attr: Some("x".into()),
            ..Default::default()
        };
        assert!(scatter_align(&src, None, &missing).is_err());
    }

    #[test]
    #[ignore = "timing"]
    fn timing_scatter_100k() {
        for (name, src) in [
            ("plane", plane(100.0, 10)),
            (
                "dense sphere",
                GeoDetail::from_polymesh(&primitive_uv_sphere(30.0, 400, 200)),
            ),
        ] {
            for stable in [false, true, true] {
                let p = ScatterAlignParams {
                    amount: ScatterAmount::Count(100_000),
                    stable,
                    ..Default::default()
                };
                let t = std::time::Instant::now();
                let (_, r) = scatter_align(&src, None, &p).unwrap();
                println!(
                    "scatter 100k on {name}, stable {stable}: {:?}, kept {}, coverage {:.3}",
                    t.elapsed(),
                    r.points,
                    r.coverage
                );
            }
        }
    }
}
