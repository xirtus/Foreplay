// SPDX-License-Identifier: MPL-2.0
//! Valleys cut by streams, with walls shaped by the beds they cross.
//!
//! 1. A drainage network grows on a working grid whose cell follows the size of
//!    the smallest channel, not the output resolution. Streams cut back from
//!    the map edge with the implicit stream-power step (Braun and Willett 2013).
//! 2. The network becomes smooth centre lines that are drawn at full resolution.
//! 3. Walls climb away from the channels by solving `|grad h| = tan(angle)`,
//!    where the angle is what the bed at that height can hold. The solve is an
//!    upwind march from low ground to high, so nothing is iterated to taste.
//! 4. Cliffs shed scree, stored as its own layer in metres.

use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
};

use bevy_math::Vec2;
use serde::{Deserialize, Serialize};

use super::{Bedrock, BedrockConfig, fill_rows, fractal, smoothstep};
use crate::{
    HeightField, MaskField, Result, TerrainError,
    noise::{fold_seed_u64, hash2_u32, hash2_unit},
};

/// Settings of [`carve_bedrock`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CarveConfig {
    pub bedrock: BedrockConfig,
    /// Ground needed to feed a channel. Small values cut badlands, large ones
    /// leave plateaus between a few canyons.
    pub channel_area_m2: f32,
    /// How far a stream that drains one square kilometre has cut back.
    pub headward_reach_m: f32,
    /// How far the largest stream leaving the map lies below the old ground.
    pub outlet_drop_m: f32,
    /// Half width of the bed of a stream draining one square kilometre.
    pub channel_half_width_m: f32,
    /// `0` gives even walls, `1` strong buttresses and alcoves.
    pub wall_variation: f32,
    /// Share of each cliff that is buried by its own scree, `0..=1`.
    pub scree: f32,
    pub repose_deg: f32,
    pub rounds: u32,
    /// Deepest soil on the slopes. It gathers on ledges, buries some of them and
    /// leaves others bare. Zero keeps bare rock.
    pub soil_m: f32,
}

impl Default for CarveConfig {
    fn default() -> Self {
        Self {
            bedrock: BedrockConfig::default(),
            channel_area_m2: 16_000.0,
            headward_reach_m: 2_600.0,
            outlet_drop_m: 140.0,
            channel_half_width_m: 9.0,
            wall_variation: 0.6,
            scree: 0.3,
            repose_deg: 34.0,
            rounds: 4,
            soil_m: 0.0,
        }
    }
}

/// Carved ground and the layers that explain it.
#[derive(Clone, Debug, PartialEq)]
pub struct CarveOutput {
    /// Visible ground: rock plus scree.
    pub height: HeightField,
    /// Firm ground: rock and the soil held on it.
    pub rock: HeightField,
    /// Soil in metres; part of `rock`.
    pub soil_m: MaskField,
    /// Loose rock at the foot of cliffs, metres.
    pub scree_m: MaskField,
    /// Strength of the bed at the surface, `0..=1`.
    pub hardness: MaskField,
    /// Palette position of the bed at the surface, `0..=1`.
    pub bed_tone: MaskField,
    /// Stream beds, `0..=1`, stronger for larger streams.
    pub channel: MaskField,
    /// Metres of rock removed.
    pub cut_m: MaskField,
}

/// One straight piece of a channel centre line.
#[derive(Clone, Copy, Debug)]
pub(super) struct Reach {
    pub from: Vec2,
    pub to: Vec2,
    pub height: [f32; 2],
    pub half_width: f32,
    pub strength: f32,
}

#[derive(PartialEq)]
pub(super) struct Front {
    pub key: f64,
    pub index: usize,
}
impl Eq for Front {}
impl Ord for Front {
    // Lowest key first; the index settles ties so the order is always the same.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .key
            .total_cmp(&self.key)
            .then_with(|| other.index.cmp(&self.index))
    }
}
impl PartialOrd for Front {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Carve `ground` down to its beds.
pub fn carve_bedrock(ground: &HeightField, config: &CarveConfig) -> Result<CarveOutput> {
    Ok(carve_bedrock_while(ground, config, &|| true)?.expect("always wanted"))
}

pub(super) fn carve_bedrock_while<F: Fn() -> bool + Sync + ?Sized>(
    ground: &HeightField,
    config: &CarveConfig,
    wanted: &F,
) -> Result<Option<CarveOutput>> {
    if !wanted() {
        return Ok(None);
    }
    let positive = [
        config.channel_area_m2,
        config.headward_reach_m + 1.0,
        config.outlet_drop_m + 1.0,
        config.repose_deg,
    ];
    if positive.iter().any(|v| !v.is_finite() || *v <= 0.0)
        || ground.data.iter().any(|h| !h.is_finite())
        || ground.width < 4
        || ground.height < 4
    {
        return Err(TerrainError::InvalidParameter(
            "carving needs finite ground of at least 4x4 cells and positive settings".into(),
        ));
    }
    let bedrock = Bedrock::new(config.bedrock);
    let Some(reaches) = grow_network(ground, config, &bedrock, wanted)? else {
        return Ok(None);
    };

    if !wanted() {
        return Ok(None);
    }
    let mut rock = ground.clone();
    let mut channel = vec![0.0_f32; rock.data.len()];
    draw_channels(&mut rock, &mut channel, &reaches);
    if !lay_back_walls_while(&mut rock, &bedrock, config, 1.0, wanted) {
        return Ok(None);
    }
    let layers = beds_at_surface(&rock, &bedrock);
    if !wanted() {
        return Ok(None);
    }
    let soil = settle_soil(&mut rock, &channel, config);
    if !wanted() {
        return Ok(None);
    }
    let scree = shed_scree(&rock, &channel, config);
    if !wanted() {
        return Ok(None);
    }

    let (w, h) = (ground.width, ground.height);
    let mut height = rock.clone();
    height
        .data
        .iter_mut()
        .zip(&scree)
        .for_each(|(h, s)| *h += s);
    let hardness = layers
        .iter()
        .zip(&soil)
        .map(|(bed, &soil)| soften(bed.0, soil))
        .collect();
    let cut = ground
        .data
        .iter()
        .zip(&rock.data)
        .map(|(a, b)| (a - b).max(0.0))
        .collect();
    Ok(Some(CarveOutput {
        height,
        scree_m: MaskField::from_f32("scree_m", w, h, scree)?,
        hardness: MaskField::from_f32("hardness", w, h, hardness)?,
        bed_tone: MaskField::from_f32("bed_tone", w, h, layers.iter().map(|l| l.1).collect())?,
        channel: MaskField::from_f32("channel", w, h, channel)?,
        cut_m: MaskField::from_f32("cut_m", w, h, cut)?,
        soil_m: MaskField::from_f32("soil_m", w, h, soil)?,
        rock,
    }))
}

/// Strength of a bed under this much soil.
pub(super) fn soften(hardness: f32, soil_m: f32) -> f32 {
    hardness + (0.08 - hardness) * smoothstep(0.1, 0.8, soil_m)
}

/// Lay soil on the slopes and return its depth. A ledge catches it on the tread
/// and loses it from the lip, so ledges show in broken, uneven stretches.
fn settle_soil(rock: &mut HeightField, channel: &[f32], config: &CarveConfig) -> Vec<f32> {
    let deepest = config.soil_m.max(0.0);
    let n = rock.data.len();
    let mut soil = vec![0.0_f32; n];
    if deepest <= 0.0 {
        return soil;
    }
    let (w, h) = (rock.width as usize, rock.height as usize);
    let cell = rock.cell_size;
    let radius = (config.bedrock.formation_m * 0.45 / cell).clamp(1.0, 200.0) as usize;
    let mut even = rock.data.clone();
    for _ in 0..3 {
        even = box_blur(&even, w, radius);
        even = box_blur(&even, h, radius);
    }
    let seed = fold_seed_u64(config.bedrock.seed) ^ 0x5011_AB1E;
    {
        let rock = &*rock;
        let even = &even;
        fill_rows(w, &mut soil, |z, row| {
            for (x, out) in row.iter_mut().enumerate() {
                let i = z * w + x;
                let at = rock.cell_world_pos(x as u32, z as u32);
                let gx = even[z * w + (x + 1).min(w - 1)] - even[z * w + x.saturating_sub(1)];
                let gz = even[(z + 1).min(h - 1) * w + x] - even[z.saturating_sub(1) * w + x];
                let slope = libm::hypotf(gx, gz) / (2.0 * cell);
                let holds = 1.0 - smoothstep(0.75, 1.35, slope);
                let patch = fractal(at.x, at.y, config.bedrock.formation_m * 6.0, 4, seed);
                let cover = smoothstep(-0.42, 0.22, patch);
                let thin = deepest * 0.22 * (1.0 + fractal(at.x, at.y, 5.0, 3, seed ^ 9));
                let hollow = 1.25 * (even[i] - rock.data[i]) + thin;
                *out = hollow.clamp(0.0, deepest)
                    * cover
                    * holds
                    * (1.0 - smoothstep(0.0, 0.3, channel[i]));
            }
        });
    }
    rock.data.iter_mut().zip(&soil).for_each(|(r, s)| *r += s);
    soil
}

/// Mean over `2 radius + 1` cells of each row, written transposed, so two calls
/// blur both directions and restore the layout.
fn box_blur(data: &[f32], w: usize, radius: usize) -> Vec<f32> {
    let h = data.len() / w;
    let mut turned = vec![0.0_f32; data.len()];
    let mut rows = vec![0.0_f32; data.len()];
    fill_rows(w, &mut rows, |z, out| {
        let row = &data[z * w..(z + 1) * w];
        let at = |i: isize| f64::from(row[i.clamp(0, w as isize - 1) as usize]);
        let r = radius as isize;
        let mut sum: f64 = (-r..=r).map(at).sum();
        for (x, out) in out.iter_mut().enumerate() {
            *out = (sum / (2 * r + 1) as f64) as f32;
            sum += at(x as isize + r + 1) - at(x as isize - r);
        }
    });
    for z in 0..h {
        for x in 0..w {
            turned[x * h + z] = rows[z * w + x];
        }
    }
    turned
}

/// Hardness and tone of the bed at every cell.
pub(super) fn beds_at_surface(rock: &HeightField, bedrock: &Bedrock) -> Vec<(f32, f32)> {
    let w = rock.width as usize;
    let mut layers = vec![(0.0_f32, 0.0_f32); rock.data.len()];
    fill_rows(w, &mut layers, |z, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let at = rock.cell_world_pos(x as u32, z as u32);
            let bed = bedrock.bed_at(rock.data[z * w + x] - bedrock.shift(at));
            *out = (bed.hardness, bed.tone);
        }
    });
    layers
}

const NEIGHBOURS: [(i32, i32); 8] = [
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
    (1, 1),
    (-1, 1),
    (-1, -1),
    (1, -1),
];

fn neighbours(index: usize, w: usize, h: usize) -> impl Iterator<Item = (usize, f64)> {
    let (x, z) = ((index % w) as i32, (index / w) as i32);
    NEIGHBOURS.into_iter().filter_map(move |(dx, dz)| {
        let (nx, nz) = (x + dx, z + dz);
        (nx >= 0 && nz >= 0 && nx < w as i32 && nz < h as i32).then(|| {
            let far = if dx != 0 && dz != 0 {
                std::f64::consts::SQRT_2
            } else {
                1.0
            };
            (nz as usize * w + nx as usize, far)
        })
    })
}

/// Drainage tree: receiver of every cell (itself at the map edge) and the cells
/// ordered from outlets upstream. Hollows drain over their lowest rim.
pub(super) fn drainage(
    height: &[f32],
    w: usize,
    h: usize,
    cell: f64,
    seed: u32,
) -> (Vec<usize>, Vec<usize>) {
    let n = w * h;
    let mut filled = vec![f64::INFINITY; n];
    let mut receiver: Vec<usize> = (0..n).collect();
    let mut order = Vec::with_capacity(n);
    let mut heap = BinaryHeap::with_capacity(n / 4);
    for index in 0..n {
        let (x, z) = (index % w, index / w);
        if x == 0 || z == 0 || x == w - 1 || z == h - 1 {
            filled[index] = f64::from(height[index]);
            heap.push(Front {
                key: filled[index],
                index,
            });
        }
    }
    while let Some(Front { index, .. }) = heap.pop() {
        order.push(index);
        for (near, far) in neighbours(index, w, h) {
            if filled[near].is_infinite() {
                filled[near] = f64::from(height[near]).max(filled[index] + 1e-4 * cell * far);
                receiver[near] = index;
                heap.push(Front {
                    key: filled[near],
                    index: near,
                });
            }
        }
    }
    for index in 0..n {
        if receiver[index] == index {
            continue;
        }
        // A little chance in the steepest path keeps streams off the grid axes.
        let mut best = 0.0;
        for (near, far) in neighbours(index, w, h) {
            let drop = (filled[index] - filled[near]) / far;
            if drop > 0.0 {
                let chance = hash2_unit(index as i32, near as i32, seed);
                let score = drop * (0.55 + 0.9 * f64::from(chance));
                if score > best {
                    best = score;
                    receiver[index] = near;
                }
            }
        }
    }
    (receiver, order)
}

fn grow_network<F: Fn() -> bool + Sync + ?Sized>(
    ground: &HeightField,
    config: &CarveConfig,
    bedrock: &Bedrock,
    wanted: &F,
) -> Result<Option<Vec<Reach>>> {
    // The working cell follows the channel spacing so every output resolution
    // sees the same network.
    let extent = ground.world_extent();
    let widest = extent.x.max(extent.y);
    let cell = (config.channel_area_m2.sqrt() / 12.0).clamp(widest / 1024.0, widest / 48.0);
    let w = (extent.x / cell).round().max(4.0) as u32 + 1;
    let h = (extent.y / cell).round().max(4.0) as u32 + 1;
    let mut work = HeightField::new(w, h, ground.bounds_min, extent.x / (w - 1) as f32)?;
    for z in 0..h {
        if z.is_multiple_of(32) && !wanted() {
            return Ok(None);
        }
        for x in 0..w {
            // Average the footprint of the working cell.
            let at = ground.bounds_min
                + Vec2::new(
                    extent.x * x as f32 / (w - 1) as f32,
                    extent.y * z as f32 / (h - 1) as f32,
                );
            let mut sum = 0.0;
            for k in 0..9 {
                let o = Vec2::new((k % 3) as f32 - 1.0, (k / 3) as f32 - 1.0) * cell / 3.0;
                sum += ground.sample_bilinear(at + o);
            }
            work.set(x, z, sum / 9.0);
        }
    }
    let cell = work.cell_size;
    let (wu, hu) = (w as usize, h as usize);
    let cell_area = f64::from(cell) * f64::from(cell);
    let threshold = f64::from(config.channel_area_m2);
    let seed = fold_seed_u64(config.bedrock.seed) ^ 0xD3A1_4A6E;
    let rounds = config.rounds.clamp(1, 32);
    let start = work.data.clone();
    let shift: Vec<f32> = (0..w * h)
        .map(|i| bedrock.shift(work.cell_world_pos(i % w, i / w)))
        .collect();
    let mut tree = (Vec::new(), Vec::new());
    let mut area = Vec::new();
    for round in 0..rounds {
        if !wanted() {
            return Ok(None);
        }
        tree = drainage(&work.data, wu, hu, f64::from(cell), seed);
        let (receiver, order) = &tree;
        area = vec![cell_area; receiver.len()];
        for &i in order.iter().rev() {
            if receiver[i] != i {
                area[receiver[i]] += area[i];
            }
        }
        let largest = order
            .iter()
            .filter(|&&i| receiver[i] == i)
            .fold(threshold, |m, &i| m.max(area[i]));
        let progress = (round + 1) as f32 / rounds as f32;
        for &i in order {
            let next = receiver[i];
            if next == i {
                if area[i] >= threshold {
                    let size = libm::pow(area[i] / largest, 0.35) as f32;
                    let base = start[i] - config.outlet_drop_m * size * progress;
                    work.data[i] = work.data[i].min(base);
                }
                continue;
            }
            if area[i] < threshold {
                continue;
            }
            let hardness = bedrock.bed_at(work.data[i] - shift[i]).hardness;
            let distance = if next.abs_diff(i) == 1 || next.abs_diff(i) == wu {
                1.0
            } else {
                std::f64::consts::SQRT_2
            } * f64::from(cell);
            let reach = f64::from(config.headward_reach_m) / f64::from(rounds)
                * libm::pow(area[i] / 1.0e6, 0.45)
                * f64::from(1.5 - hardness);
            let pull = reach / distance;
            let (own, below) = (f64::from(work.data[i]), f64::from(work.data[next]));
            // Lakes drain: a channel never lies below its receiver.
            let cut = (own.max(below) + pull * below) / (1.0 + pull);
            // A channel starts at the surface and deepens, it does not start in a pit.
            let grown = f64::from(smoothstep(0.9, 2.2, (area[i] / threshold) as f32));
            work.data[i] = (own + (cut - own) * (0.15 + 0.85 * grown)) as f32;
        }
        if round + 1 < rounds && !lay_back_walls_while(&mut work, bedrock, config, 1.0, wanted) {
            return Ok(None);
        }
    }

    // Centre lines: relax each channel point toward its neighbours along the stream.
    let (receiver, order) = tree;
    let is_channel = |i: usize| area[i] >= threshold;
    let mut donor = vec![usize::MAX; receiver.len()];
    for &i in &order {
        let next = receiver[i];
        if next != i && is_channel(i) && (donor[next] == usize::MAX || area[i] > area[donor[next]])
        {
            donor[next] = i;
        }
    }
    let mut points: Vec<Vec2> = (0..w * h)
        .map(|i| {
            let jitter = hash2_u32(i as i32, 77, seed);
            work.cell_world_pos(i % w, i / w)
                + Vec2::new((jitter & 0xFFFF) as f32, (jitter >> 16) as f32) * (cell / 65_536.0)
                - Vec2::splat(cell * 0.5)
        })
        .collect();
    for _ in 0..4 {
        let before = points.clone();
        for &i in order.iter().filter(|&&i| is_channel(i) && receiver[i] != i) {
            let up = if donor[i] == usize::MAX { i } else { donor[i] };
            points[i] = before[i] * 0.5 + (before[up] + before[receiver[i]]) * 0.25;
        }
    }
    let strongest = area.iter().copied().fold(threshold, f64::max);
    Ok(Some(
        order
            .iter()
            .filter(|&&i| is_channel(i) && receiver[i] != i)
            .map(|&i| Reach {
                from: points[i],
                to: points[receiver[i]],
                height: [work.data[i], work.data[receiver[i]]],
                half_width: config.channel_half_width_m.max(0.0)
                    * libm::pow(area[i] / 1.0e6, 0.4) as f32,
                strength: (libm::log(area[i] / threshold)
                    / libm::log(strongest / threshold).max(1.0)) as f32,
            })
            .collect(),
    ))
}

fn draw_channels(rock: &mut HeightField, channel: &mut [f32], reaches: &[Reach]) {
    let cell = rock.cell_size;
    let (w, h) = (rock.width as i32, rock.height as i32);
    for reach in reaches {
        // A stream narrower than the grid still needs one unbroken line of cells.
        let radius = reach.half_width.max(cell * 0.75);
        let low = rock.world_to_grid(reach.from.min(reach.to) - Vec2::splat(radius));
        let high = rock.world_to_grid(reach.from.max(reach.to) + Vec2::splat(radius));
        let along = reach.to - reach.from;
        let length = along.length_squared().max(1e-6);
        for z in (low.y.ceil() as i32).max(0)..=(high.y.floor() as i32).min(h - 1) {
            for x in (low.x.ceil() as i32).max(0)..=(high.x.floor() as i32).min(w - 1) {
                let at = rock.cell_world_pos(x as u32, z as u32);
                let t = ((at - reach.from).dot(along) / length).clamp(0.0, 1.0);
                let distance = at.distance(reach.from + along * t);
                if distance > radius {
                    continue;
                }
                let i = (z * w + x) as usize;
                let edge = distance / radius;
                let bed = reach.height[0]
                    + (reach.height[1] - reach.height[0]) * t
                    + 0.06 * reach.half_width * edge * edge;
                rock.data[i] = rock.data[i].min(bed);
                let wet = (0.25 + 0.75 * reach.strength) * (1.0 - edge * edge);
                channel[i] = channel[i].max(wet);
            }
        }
    }
}

/// Every wall priority comes from an f32 height, including the rounded
/// result of each solve. Order its bits like total_cmp, then by cell as
/// in Front. In particular, -0 sorts before +0. No height is quantized.
fn wall_key(index: usize, height: f32) -> u64 {
    let bits = height.to_bits();
    let ordered = if height.is_sign_negative() {
        !bits
    } else {
        bits ^ (1 << 31)
    };
    (u64::from(ordered) << 32) | index as u64
}

/// Sort the original cells once. Only decreases need a heap. Both sources
/// stay ordered even when a fresh cut drops below the current elevation.
/// The original full heap also supports fields with wider indices.
enum WallOrder {
    Sorted {
        initial: std::iter::Peekable<std::vec::IntoIter<u64>>,
        lowered: BinaryHeap<Reverse<u64>>,
    },
    Full(BinaryHeap<Front>),
}

impl WallOrder {
    fn new(height: &[f32]) -> Self {
        if height.len() > u32::MAX as usize || height.iter().any(|h| !h.is_finite()) {
            return Self::full(height);
        }
        let mut initial: Vec<_> = height
            .iter()
            .enumerate()
            .map(|(i, &h)| wall_key(i, h))
            .collect();
        initial.sort_unstable();
        Self::Sorted {
            initial: initial.into_iter().peekable(),
            lowered: BinaryHeap::new(),
        }
    }

    fn full(height: &[f32]) -> Self {
        Self::Full(
            height
                .iter()
                .enumerate()
                .map(|(index, &h)| Front {
                    key: f64::from(h),
                    index,
                })
                .collect(),
        )
    }

    fn next(&mut self, height: &[f32]) -> Option<usize> {
        match self {
            Self::Sorted { initial, lowered } => {
                let head = match (initial.peek(), lowered.peek()) {
                    (Some(a), Some(Reverse(b))) if b < a => lowered.pop()?.0,
                    (Some(_), _) => initial.next()?,
                    (None, _) => lowered.pop()?.0,
                };
                // A cell is only requeued at a strictly lower height, so an
                // obsolete entry always follows a cell already marked done.
                Some(head as u32 as usize)
            }
            Self::Full(heap) => loop {
                let Front { key, index } = heap.pop()?;
                if key > f64::from(height[index]) {
                    continue;
                }
                return Some(index);
            },
        }
    }

    fn lower(&mut self, index: usize, h: f32) {
        match self {
            Self::Sorted { lowered, .. } => lowered.push(Reverse(wall_key(index, h))),
            Self::Full(heap) => heap.push(Front {
                key: f64::from(h),
                index,
            }),
        }
    }
}

#[cfg(test)]
pub(super) fn lay_back_walls(
    rock: &mut HeightField,
    bedrock: &Bedrock,
    config: &CarveConfig,
    steepen: f32,
) {
    lay_back_walls_while(rock, bedrock, config, steepen, &|| true);
}

/// Lower every cell to the highest surface that its bed can hold above its
/// lower neighbours. Cells that are already gentle enough stay bit for bit.
/// `steepen` above 1 lets a fresh cut stand steeper than a weathered wall.
/// A cancelled pass may have changed the local working copy. The caller
/// discards that copy instead of publishing a partial terrain.
pub(super) fn lay_back_walls_while<F: Fn() -> bool + Sync + ?Sized>(
    rock: &mut HeightField,
    bedrock: &Bedrock,
    config: &CarveConfig,
    steepen: f32,
    wanted: &F,
) -> bool {
    if !wanted() {
        return false;
    }
    let order = WallOrder::new(&rock.data);
    march_walls(rock, bedrock, config, steepen, order, wanted)
}

fn march_walls<F: Fn() -> bool + Sync + ?Sized>(
    rock: &mut HeightField,
    bedrock: &Bedrock,
    config: &CarveConfig,
    steepen: f32,
    mut order: WallOrder,
    wanted: &F,
) -> bool {
    if !wanted() {
        return false;
    }
    let (w, h) = (rock.width as usize, rock.height as usize);
    let cell = f64::from(rock.cell_size);
    let seed = fold_seed_u64(config.bedrock.seed) ^ 0x0A1C_07E5;
    let variation = config.wall_variation.clamp(0.0, 1.0);
    let mut place = vec![(0.0_f32, 0.0_f32); w * h];
    {
        let rock = &*rock;
        fill_rows(w, &mut place, |z, row| {
            for (x, out) in row.iter_mut().enumerate() {
                let at = rock.cell_world_pos(x as u32, z as u32);
                // Joints let some stretches of wall retreat faster than others.
                let broad = fractal(at.x, at.y, 110.0, 5, seed);
                let sharp = 1.0 - 2.4 * fractal(at.x, at.y, 46.0, 3, seed ^ 0x77).abs();
                let speed = libm::exp2f(variation * (2.6 * broad + 0.7 * sharp));
                *out = (bedrock.shift(at), speed * steepen * rock.cell_size);
            }
        });
    }
    let mut done = vec![false; w * h];
    let height = &mut rock.data;
    let mut seen = 0usize;
    while let Some(index) = order.next(height) {
        if seen.is_multiple_of(16_384) && !wanted() {
            return false;
        }
        seen += 1;
        if done[index] {
            continue;
        }
        done[index] = true;
        let (x, z) = (index % w, index / w);
        for side in 0..4 {
            let near = match side {
                0 if x > 0 => index - 1,
                1 if x + 1 < w => index + 1,
                2 if z > 0 => index - w,
                3 if z + 1 < h => index + w,
                _ => continue,
            };
            if done[near] {
                continue;
            }
            // Even a flat-lying bed cannot fall faster than its steepest angle,
            // so most gentle ground needs no solve at all.
            let (shift, step) = place[near];
            let lowest = |a: Option<usize>, b: Option<usize>| {
                [a, b]
                    .into_iter()
                    .flatten()
                    .filter(|&i| done[i])
                    .map(|i| height[i])
                    .fold(f32::INFINITY, f32::min)
            };
            let (nx, nz) = (near % w, near / w);
            let a = lowest((nx > 0).then(|| near - 1), (nx + 1 < w).then(|| near + 1));
            let b = lowest((nz > 0).then(|| near - w), (nz + 1 < h).then(|| near + w));
            let run = |height: f32| {
                if height.is_finite() {
                    bedrock.run_at(f64::from(height) - f64::from(shift))
                } else {
                    f64::INFINITY
                }
            };
            let (ra, rb) = (run(a), run(b));
            let step = f64::from(step).min(cell * 16.0);
            let (low, high) = if ra < rb { (ra, rb) } else { (rb, ra) };
            let reached = if high - low >= step {
                low + step
            } else {
                let gap = high - low;
                0.5 * (low + high + (2.0 * step * step - gap * gap).sqrt())
            };
            // Most ground is far gentler than its bed allows; test that in run
            // space first because it needs no inverse.
            if run(height[near]) <= reached {
                continue;
            }
            let allowed = (bedrock.height_after(reached) + f64::from(shift)) as f32;
            if allowed < height[near] {
                height[near] = allowed;
                order.lower(near, allowed);
            }
        }
    }
    wanted()
}

/// Scree in metres. Broken rock starts on the lower part of each cliff and
/// spreads down at the angle of repose.
pub(super) fn shed_scree(rock: &HeightField, channel: &[f32], config: &CarveConfig) -> Vec<f32> {
    let n = rock.data.len();
    let share = config.scree.clamp(0.0, 1.0);
    let mut depth = vec![0.0_f32; n];
    if share <= 0.0 {
        return depth;
    }
    let (w, h) = (rock.width as usize, rock.height as usize);
    let cell = rock.cell_size;
    let repose = libm::tanf(config.repose_deg.clamp(5.0, 60.0).to_radians());
    let cliff = repose * 1.7;
    let height = &rock.data;
    let mut below = vec![(0_usize, 0.0_f32); n];
    fill_rows(w, &mut below, |z, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let i = z * w + x;
            *out = (i, 0.0);
            for (near, far) in neighbours(i, w, h) {
                let slope = (height[i] - height[near]) / (cell * far as f32);
                if slope > out.1 {
                    *out = (near, slope);
                }
            }
        }
    });
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| height[a].total_cmp(&height[b]).then(a.cmp(&b)));
    // Foot and top of the cliff that each steep cell belongs to.
    let mut foot = height.clone();
    let mut top = height.clone();
    for &i in &order {
        if below[i].1 > cliff {
            foot[i] = foot[below[i].0];
        }
    }
    for &i in order.iter().rev() {
        let (next, slope) = below[i];
        if slope > cliff {
            top[next] = top[next].max(top[i]);
        }
    }
    let seed = fold_seed_u64(config.bedrock.seed) ^ 0x5C2E_E000;
    let mut surface = vec![f32::NEG_INFINITY; n];
    let mut heap = BinaryHeap::new();
    for i in 0..n {
        if below[i].1 <= cliff || top[i] - foot[i] < 2.0 {
            continue;
        }
        let at = rock.cell_world_pos((i % w) as u32, (i / w) as u32);
        // Chutes feed separate cones instead of one even ramp.
        let chute = fractal(at.x, at.y, 38.0, 3, seed);
        let buried = share * smoothstep(-0.45, 0.6, chute) * 1.5;
        if height[i] - foot[i] <= buried * (top[i] - foot[i]) {
            surface[i] = height[i];
            heap.push(Front {
                key: -f64::from(height[i]),
                index: i,
            });
        }
    }
    let step = repose * cell;
    spread_down(height, w, &mut surface, heap, step);
    // Streams carry their scree away, so a cone that reaches one is undercut and
    // lies back from the water at the same angle.
    let mut cap = vec![f32::INFINITY; n];
    let mut heap = BinaryHeap::new();
    for i in 0..n {
        if channel[i] > 0.05 {
            cap[i] = height[i];
            heap.push(Front {
                key: f64::from(height[i]),
                index: i,
            });
        }
    }
    let step = step * 0.96;
    while let Some(Front { key, index }) = heap.pop() {
        if key > f64::from(cap[index]) {
            continue;
        }
        for (near, far) in neighbours(index, w, h) {
            if surface[near] <= height[near] {
                continue;
            }
            let reached = cap[index].max(height[index]) + step * far as f32;
            if reached < cap[near] && reached < surface[near] {
                cap[near] = reached;
                heap.push(Front {
                    key: f64::from(reached),
                    index: near,
                });
            }
        }
    }
    for i in 0..n {
        depth[i] = (surface[i].min(cap[i]) - height[i]).max(0.0);
    }
    depth
}

/// Let loose ground run down from the cells in `heap` until it meets `height`.
/// `surface` holds the top of the loose ground, `step` its fall per cell.
pub(super) fn spread_down(
    height: &[f32],
    w: usize,
    surface: &mut [f32],
    mut heap: BinaryHeap<Front>,
    step: f32,
) {
    let h = height.len() / w;
    while let Some(Front { key, index }) = heap.pop() {
        if -key < f64::from(surface[index]) {
            continue;
        }
        let (x, z) = (index % w, index / w);
        for side in 0..4 {
            let near = match side {
                0 if x > 0 => index - 1,
                1 if x + 1 < w => index + 1,
                2 if z > 0 => index - w,
                3 if z + 1 < h => index + w,
                _ => continue,
            };
            let (nx, nz) = (near % w, near / w);
            let side = |ok: bool, i: usize| if ok { surface[i] } else { f32::NEG_INFINITY };
            let a = side(nx > 0, near.wrapping_sub(1)).max(side(nx + 1 < w, near + 1));
            let b = side(nz > 0, near.wrapping_sub(w)).max(side(nz + 1 < h, near + w));
            let (high, low) = if a > b { (a, b) } else { (b, a) };
            let reached = if high - low >= step {
                high - step
            } else {
                let gap = high - low;
                0.5 * (low + high - libm::sqrtf(2.0 * step * step - gap * gap))
            };
            if reached > height[near] && reached > surface[near] + 1e-4 {
                surface[near] = reached;
                heap.push(Front {
                    key: -f64::from(reached),
                    index: near,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(beds: BedrockConfig) -> CarveConfig {
        CarveConfig {
            bedrock: BedrockConfig {
                dip_deg: 0.0,
                fold_amplitude_m: 0.0,
                ..beds
            },
            wall_variation: 0.0,
            ..Default::default()
        }
    }

    /// Plateau 100 m high with one slot down to zero.
    fn slot(res: u32, cell: f32) -> HeightField {
        let mut f = HeightField::new(res, res, Vec2::ZERO, cell).unwrap();
        for z in 0..res {
            for x in 0..res {
                f.set(x, z, if x == res / 2 { 0.0 } else { 100.0 });
            }
        }
        f
    }

    #[test]
    fn compact_wall_order_keeps_height_bits_and_cell_ties() {
        let heights = [0.0, -0.0, 1.0, -1.0, f32::MIN, -0.0, 0.0, f32::MAX, 1.0];
        let mut merged = WallOrder::new(&heights);
        let mut full = WallOrder::full(&heights);
        while let Some(index) = full.next(&heights) {
            assert_eq!(merged.next(&heights), Some(index));
        }
        assert_eq!(merged.next(&heights), None);
    }

    #[test]
    fn wall_march_matches_the_original_heap_bit_for_bit() {
        let mut rough = HeightField::new(133, 79, Vec2::new(-430.5, 130.25), 0.65).unwrap();
        for (i, v) in rough.data.iter_mut().enumerate() {
            // Repeated cuts and whole rows at the same level below sea level.
            *v = if i % 17 == 0 {
                -82.0
            } else {
                130.0 * hash2_unit(i as i32, 7, 99) - 61.0
            };
        }
        let fields = [rough, slot(94, 1.0), hills(73)];
        for config in [CarveConfig::default(), plain(BedrockConfig::default())] {
            let beds = Bedrock::new(config.bedrock);
            for ground in &fields {
                for steepen in [1.0, 2.0] {
                    let mut expected = ground.clone();
                    let mut actual = ground.clone();
                    let full = WallOrder::full(&ground.data);
                    assert!(march_walls(
                        &mut expected,
                        &beds,
                        &config,
                        steepen,
                        full,
                        &|| true
                    ));
                    lay_back_walls(&mut actual, &beds, &config, steepen);
                    for (i, (a, b)) in actual.data.iter().zip(&expected.data).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "cell {i}, steepen {steepen}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_cancelled_wall_stops_during_the_march_and_discards_the_carve() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut field = slot(192, 1.0);
        let config = CarveConfig::default();
        let bedrock = Bedrock::new(config.bedrock);
        let polls = AtomicUsize::new(0);
        let active = || polls.fetch_add(1, Ordering::Relaxed) < 3;
        assert!(!lay_back_walls_while(
            &mut field, &bedrock, &config, 1.0, &active
        ));
        assert_eq!(polls.load(Ordering::Relaxed), 4);
        assert!(
            carve_bedrock_while(&field, &config, &|| false)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            carve_bedrock_while(&field, &config, &|| true).unwrap(),
            Some(carve_bedrock(&field, &config).unwrap())
        );
    }

    #[test]
    fn soil_buries_parts_of_the_ledges_and_stays_within_its_depth() {
        let ground = slot(200, 1.0);
        let bare = carve_bedrock(&ground, &CarveConfig::default()).unwrap();
        let config = CarveConfig {
            soil_m: 1.5,
            ..Default::default()
        };
        let covered = carve_bedrock(&ground, &config).unwrap();
        let depth: Vec<f32> = (0..200 * 200)
            .map(|i| covered.soil_m.get_f32(i % 200, i / 200))
            .collect();
        assert!(depth.iter().all(|d| (0.0..=1.5).contains(d)));
        assert!(depth.iter().any(|&d| d > 0.5) && depth.iter().any(|&d| d < 0.05));
        for ((a, b), d) in bare.rock.data.iter().zip(&covered.rock.data).zip(&depth) {
            assert!((b - a - d).abs() < 1e-3);
        }
    }

    #[test]
    fn a_wall_holds_exactly_the_angle_of_its_bed() {
        let config = plain(BedrockConfig {
            hard_angle_deg: 40.0,
            soft_angle_deg: 40.0,
            ..Default::default()
        });
        let mut f = slot(257, 1.0);
        lay_back_walls(&mut f, &Bedrock::new(config.bedrock), &config, 1.0);
        let climb = f.get(128 + 80, 128).unwrap() - f.get(128 + 10, 128).unwrap();
        let angle = libm::atan2f(climb, 70.0).to_degrees();
        assert!((angle - 40.0).abs() < 0.2, "{angle}");
    }

    #[test]
    fn strong_beds_make_cliffs_and_weak_beds_make_aprons() {
        let config = plain(BedrockConfig::default());
        let rock = Bedrock::new(config.bedrock);
        let mut f = slot(513, 0.5);
        lay_back_walls(&mut f, &rock, &config, 1.0);
        let (mut hard, mut soft) = (Vec::new(), Vec::new());
        for x in 262..500 {
            let (h, next) = (f.get(x, 256).unwrap(), f.get(x + 1, 256).unwrap());
            if h > 99.0 {
                break;
            }
            let bed = rock.bed_at((h + next) * 0.5);
            let slope = libm::atan2f(next - h, 0.5).to_degrees();
            if bed.thickness_m > 6.0 {
                if bed.hardness > 0.85 {
                    hard.push(slope);
                } else if bed.hardness < 0.1 {
                    soft.push(slope);
                }
            }
        }
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        assert!(!hard.is_empty() && !soft.is_empty());
        assert!(mean(&hard) > 65.0, "{hard:?}");
        assert!(mean(&soft) < 42.0, "{soft:?}");
    }

    fn hills(res: u32) -> HeightField {
        let extent = 1600.0;
        let mut f = HeightField::new(res, res, Vec2::ZERO, extent / (res - 1) as f32).unwrap();
        for z in 0..res {
            for x in 0..res {
                let p = f.cell_world_pos(x, z);
                let v = 320.0 - p.x * 0.05 + 45.0 * fractal(p.x, p.y, 700.0, 4, 9);
                f.set(x, z, v);
            }
        }
        f
    }

    #[test]
    fn the_same_recipe_cuts_the_same_land_at_any_resolution() {
        let config = CarveConfig::default();
        let depth = |res| {
            let out = carve_bedrock(&hills(res), &config).unwrap();
            let cut = (0..res * res)
                .map(|i| out.cut_m.get_f32(i % res, i / res))
                .sum::<f32>();
            cut / (res * res) as f32
        };
        let (a, b, c) = (depth(129), depth(257), depth(513));
        assert!(a > 5.0, "{a}");
        for d in [a, b] {
            assert!((d / c - 1.0).abs() < 0.15, "{a} {b} {c}");
        }
    }

    #[test]
    fn carving_never_raises_rock_and_repeats_exactly() {
        let ground = hills(200);
        let config = CarveConfig::default();
        let out = carve_bedrock(&ground, &config).unwrap();
        assert!(out.rock.data.iter().zip(&ground.data).all(|(r, g)| r <= g));
        assert!(out.height.data.iter().all(|h| h.is_finite()));
        assert_eq!(out, carve_bedrock(&ground, &config).unwrap());
        assert!(
            carve_bedrock(
                &ground,
                &CarveConfig {
                    channel_area_m2: 0.0,
                    ..config
                }
            )
            .is_err()
        );
    }

    #[test]
    fn scree_rests_at_its_angle_of_repose() {
        let config = CarveConfig {
            scree: 0.8,
            ..plain(BedrockConfig::default())
        };
        let mut f = HeightField::new(200, 200, Vec2::ZERO, 1.0).unwrap();
        for z in 0..200 {
            for x in 0..200 {
                f.set(x, z, ((x as f32 - 100.0) * 5.0).clamp(0.0, 80.0));
            }
        }
        let scree = shed_scree(&f, &vec![0.0; 200 * 200], &config);
        let mut slopes = Vec::new();
        for z in 1..199_usize {
            for x in 40..96_usize {
                let i = z * 200 + x;
                if [i, i - 1, i + 1, i - 200, i + 200]
                    .iter()
                    .all(|&k| scree[k] > 0.5)
                {
                    let g = Vec2::new(scree[i + 1] - scree[i - 1], scree[i + 200] - scree[i - 200]);
                    slopes.push(libm::atanf(g.length() * 0.5).to_degrees());
                }
            }
        }
        slopes.sort_by(f32::total_cmp);
        assert!(slopes.len() > 200);
        let median = slopes[slopes.len() / 2];
        assert!((median - 34.0).abs() < 2.0, "{median}");
    }
}
