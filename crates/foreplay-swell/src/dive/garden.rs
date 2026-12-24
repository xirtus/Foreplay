// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What stands on the sea floor: RockForge's reef rocks and the plants of
//! `foreplay-seaflora`, each where it would grow.

use super::shape::kind;
use super::site::Site;
use crate::look::{Corner, Grove, Look};
use crate::wave::ease;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_seaflora::kelp::{self, KelpSpec};
use foreplay_seaflora::{SeaLod, SeaPlant, bed};
use std::collections::BTreeMap;

/// Distances to a rock's skin on a coarse grid, from RockForge.
#[derive(Clone, Debug)]
pub struct Solid {
    n: [usize; 3],
    from: Vec3,
    h: f32,
    v: Vec<i8>,
    pub reach: f32,
}

impl Solid {
    /// Metres to the skin, negative inside. Away from the grid it is at least so far.
    #[must_use]
    pub fn far(&self, p: Vec3) -> f32 {
        let top = Vec3::new(self.n[0] as f32, self.n[1] as f32, self.n[2] as f32) - 1.001;
        let q = (p - self.from) / self.h;
        let c = q.clamp(Vec3::ZERO, top);
        let (i, t) = (c.floor(), c.fract());
        let g = |x: usize, y: usize, z: usize| f32::from(self.v[(z * self.n[1] + y) * self.n[0] + x]) / 50.0;
        let [x, y, z] = [i.x as usize, i.y as usize, i.z as usize];
        let row = |y, z| g(x, y, z) * (1.0 - t.x) + g(x + 1, y, z) * t.x;
        let d = (row(y, z) * (1.0 - t.y) + row(y + 1, z) * t.y) * (1.0 - t.z) + (row(y, z + 1) * (1.0 - t.y) + row(y + 1, z + 1) * t.y) * t.z;
        d.max(0.0) + (q - c).length() * self.h + d.min(0.0)
    }
}

/// A rock in its place.
#[derive(Clone, Copy, Debug)]
pub struct Stone {
    pub which: usize,
    pub at: Vec3,
    pub turn: Quat,
    pub size: f32,
    pub tint: Vec3,
}

struct Cut {
    corners: Vec<Corner>,
    index: Vec<u32>,
}

struct Rock {
    lods: Vec<Cut>,
    solid: Solid,
}

fn rocks() -> Option<Vec<Rock>> {
    let mut all = read(include_bytes!("../../assets/stones.swell"), kind::ROCK)?;
    all.extend(read(include_bytes!("../../assets/corals.swell"), kind::CORAL)?);
    all.extend(read(include_bytes!("../../assets/cold.swell"), kind::ROCK)?);
    Some(all)
}

fn read(b: &'static [u8], base: f32) -> Option<Vec<Rock>> {
    let mut b = b.strip_prefix(b"STONES1\0")?;
    let mut take = |n: usize| -> Option<&'static [u8]> {
        let (a, rest) = b.split_at_checked(n)?;
        b = rest;
        Some(a)
    };
    let word = |a: Option<&[u8]>| -> Option<u32> { Some(u32::from_le_bytes(a?.try_into().ok()?)) };
    let count = word(take(4))?;
    let mut out = Vec::new();
    for _ in 0..count {
        let k = word(take(4))? as f32 + base;
        let reach = f32::from_bits(word(take(4))?);
        let lods = word(take(4))?;
        let mut cuts = Vec::new();
        for _ in 0..lods {
            let (corners, index) = (word(take(4))? as usize, word(take(4))? as usize);
            let corners = take(corners * 12)?
                .chunks_exact(12)
                .map(|c| Corner {
                    at: std::array::from_fn(|k| f32::from(i16::from_le_bytes([c[k * 2], c[k * 2 + 1]])) / 32767.0 * reach),
                    normal: std::array::from_fn(|k| f32::from(c[6 + k] as i8) / 127.0),
                    colour: std::array::from_fn(|k| f32::from(c[9 + k]) / 255.0),
                    kind: k,
                })
                .collect();
            cuts.push(Cut { corners, index: take(index * 2)?.chunks_exact(2).map(|i| u32::from(u16::from_le_bytes([i[0], i[1]]))).collect() });
        }
        let mut n = [0usize; 3];
        for n in &mut n {
            *n = word(take(4))? as usize;
        }
        let mut f = [0.0f32; 4];
        for f in &mut f {
            *f = f32::from_bits(word(take(4))?);
        }
        let v = take(n[0] * n[1] * n[2])?.iter().map(|v| *v as i8).collect();
        out.push(Rock { lods: cuts, solid: Solid { n, from: Vec3::new(f[0], f[1], f[2]), h: f[3], v, reach } });
    }
    Some(out)
}

/// Luck between 0 and 1, the same every time.
#[must_use]
pub fn luck(k: usize, s: u32) -> f32 {
    let mut h = (k as u32).wrapping_mul(0x9E37_79B1) ^ s.wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    ((h ^ (h >> 15)) >> 8) as f32 / 16_777_216.0
}

/// Which of the rocks in the file are what.
const BLOCKS: [usize; 2] = [0, 1];
const LEDGES: [usize; 2] = [2, 3];
const ARCH: usize = 4;
const RUBBLE: [usize; 2] = [5, 6];
/// Arches one can swim through: where, and the way through.
pub const ARCHES: [(Vec2, f32); 3] = [(Vec2::new(-34.0, -6.0), 1.45), (Vec2::new(25.5, 8.0), 0.35), (Vec2::new(66.0, -30.0), 0.9)];

/// Puts RockForge's rocks where the reef has room for them. The site knows them from then on.
pub fn set_stones(site: &mut Site) {
    let Some(rocks) = rocks() else { return };
    site.solids = rocks.into_iter().map(|r| r.solid).collect();
    let mut all: Vec<Stone> = Vec::new();
    for (p, yaw) in ARCHES {
        all.push(Stone { which: ARCH, at: Vec3::new(p.x, site.floor(p.x, p.y) - 0.25, p.y), turn: Quat::from_rotation_y(yaw), size: 1.35, tint: Vec3::ONE });
    }
    for k in 0..5200 {
        let (x, z) = (luck(k, 1) * 264.0 - 132.0, luck(k, 2) * 210.0 - 100.0);
        let n = site.normal(x, z);
        let (rock, steep) = (site.rock(x, z), 1.0 - n.y);
        let y = site.floor(x, z);
        // the wreck lies here, and the cove has rocks of its own
        if Vec2::new((x + 56.0) / 17.0, (z - 2.0) / 30.0).length() < 1.0 || Site::cold(x, z) > 0.1 {
            continue;
        }
        let spin = luck(k, 3) * std::f32::consts::TAU;
        let s = if rock > 0.45 && steep > 0.16 && y > -26.0 {
            // a ledge hangs out of a flank: its back into the slope
            let out = Vec2::new(n.x, n.z).normalize_or(Vec2::Y);
            let which = LEDGES[k % 2];
            let size = 0.55 + 0.75 * luck(k, 4);
            Stone { which, at: Vec3::new(x, y - 1.15 * size, z) - Vec3::new(out.x, 0.0, out.y) * 0.5 * size, turn: Quat::from_rotation_y(out.x.atan2(out.y) + (luck(k, 5) - 0.5) * 0.7), size, tint: Vec3::ONE }
        } else if rock > 0.30 && steep < 0.12 && luck(k, 6) < 0.55 {
            // heads on top of the reef
            let size = 0.35 + 0.75 * luck(k, 4).powi(2);
            Stone { which: BLOCKS[k % 2], at: Vec3::new(x, y - 0.22 * size, z), turn: Quat::from_rotation_arc(Vec3::Y, Vec3::Y.lerp(n, 0.6).normalize()) * Quat::from_rotation_y(spin), size, tint: Vec3::ONE }
        } else if (0.05..0.4).contains(&rock) && steep < 0.2 {
            // broken pieces lie along the foot of the reef
            let size = 0.6 + 0.9 * luck(k, 4);
            Stone { which: RUBBLE[k % 2], at: Vec3::new(x, y - 0.05, z), turn: Quat::from_rotation_arc(Vec3::Y, n) * Quat::from_rotation_y(spin), size, tint: Vec3::ONE }
        } else if rock < 0.02 && luck(k, 6) < 0.012 {
            // and here and there a lonely one on the sand
            let size = 0.5 + 0.8 * luck(k, 4);
            Stone { which: BLOCKS[k % 2], at: Vec3::new(x, y - 0.35 * size, z), turn: Quat::from_rotation_y(spin), size, tint: Vec3::ONE }
        } else {
            continue;
        };
        let own = site.solids[s.which].reach * s.size;
        let gap = |o: &Stone| if o.which == ARCH { 5.0 } else if RUBBLE.contains(&s.which) || RUBBLE.contains(&o.which) { 0.8 } else { (own + site.solids[o.which].reach * o.size) * 0.50 };
        if all.iter().all(|o| o.at.distance(s.at) > gap(o)) {
            all.push(s);
        }
    }
    // granite in the cove: towers first, then blocks and piles, boulders between them
    for k in 0..900 {
        let (a, r) = (luck(k, 61) * std::f32::consts::TAU, luck(k, 62).sqrt());
        let (x, z) = (Site::COVE.x + a.cos() * r * 30.0, Site::COVE.y + a.sin() * r * 31.0);
        if Site::cold(x, z) < 0.35 {
            continue;
        }
        let kind = if k < 40 { 0 } else if k < 160 { 1 + k % 2 } else { 3 };
        let size = [0.85, 0.7, 0.7, 0.35][kind] + [0.45, 0.6, 0.6, 0.85][kind] * luck(k, 63);
        let which = COLD + kind;
        // as deep as the lowest sand round its foot, so that no edge hangs free
        let foot = site.solids[which].reach * 0.6 * size;
        let y = [(foot, 0.0), (-foot, 0.0), (0.0, foot), (0.0, -foot)].iter().map(|o| site.floor(x + o.0, z + o.1)).fold(site.floor(x, z), f32::min);
        // no tower breaks the surface
        let size = if kind == 0 { size.min((-y - 1.6) / 5.4) } else { size };
        let s = Stone { which, at: Vec3::new(x, y - [0.9, 0.35, 0.25, 0.18][kind] * size, z), turn: Quat::from_rotation_arc(Vec3::Y, Vec3::Y.lerp(site.normal(x, z), 0.5).normalize()) * Quat::from_rotation_y(luck(k, 64) * std::f32::consts::TAU), size, tint: Vec3::ONE };
        let own = site.solids[which].reach * size;
        if all.iter().all(|o| o.at.distance(s.at) > (own + site.solids[o.which].reach * o.size) * if o.which == which { 0.72 } else { 0.52 }) {
            all.push(s);
        }
    }
    set_corals(site, &mut all);
    site.set_stones(all);
}

/// Where the corals start in the file, two of each: staghorn, table, brain, sea fan, boulder, plate, pillar, plume, tubes, barrel.
const CORALS: usize = 7;
/// And the granite of the cove: tower, block, pile, boulder.
const COLD: usize = 27;
const LIFE: [[Vec3; 3]; 10] = [
    [Vec3::new(1.25, 0.80, 0.16), Vec3::new(0.35, 0.62, 1.40), Vec3::new(0.95, 0.45, 1.25)],
    [Vec3::new(0.40, 1.05, 0.70), Vec3::new(1.05, 0.42, 0.95), Vec3::new(1.15, 0.90, 0.25)],
    [Vec3::new(0.55, 1.15, 0.18), Vec3::new(0.16, 0.95, 0.80), Vec3::new(1.20, 0.62, 0.18)],
    [Vec3::new(1.25, 0.18, 0.95), Vec3::new(1.40, 0.50, 0.08), Vec3::new(0.62, 0.20, 1.35)],
    [Vec3::new(1.05, 0.85, 0.22), Vec3::new(0.45, 0.95, 0.35), Vec3::new(0.90, 0.40, 0.80)],
    [Vec3::new(1.20, 0.35, 0.42), Vec3::new(0.35, 0.75, 1.10), Vec3::new(0.80, 0.95, 0.20)],
    [Vec3::new(1.25, 0.75, 0.12), Vec3::new(0.25, 0.95, 0.90), Vec3::new(1.15, 0.38, 0.60)],
    [Vec3::new(0.85, 0.32, 1.30), Vec3::new(1.30, 0.80, 0.18), Vec3::new(1.20, 0.30, 0.70)],
    [Vec3::new(1.35, 0.85, 0.06), Vec3::new(1.05, 0.22, 1.10), Vec3::new(0.20, 0.75, 1.25)],
    [Vec3::new(1.30, 0.32, 0.18), Vec3::new(0.90, 0.36, 0.95), Vec3::new(1.15, 0.65, 0.20)],
];

/// Sets corals where each kind would settle: branches and tables in the light on top, plates and
/// sponges down the wall, fans on edges where the water runs. They grow in gardens of a few kinds.
fn set_corals(site: &mut Site, all: &mut Vec<Stone>) {
    site.set_stones(all.clone());
    let rocks = all.len();
    let mut near: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
    let tile = |p: Vec3| ((p.x / 2.5).floor() as i32, (p.z / 2.5).floor() as i32);
    for k in 0..90_000 {
        let (x, z) = (luck(k, 41) * 250.0 - 125.0, luck(k, 42) * 176.0 - 96.0);
        let wreck = Vec2::new((x + 56.0) / 15.0, (z - 2.0) / 28.0).length() < 1.0;
        if site.rock(x, z) < 0.10 && !wreck || Site::cold(x, z) > 0.25 + 0.3 * luck(k, 51) {
            continue;
        }
        // the first hard thing from above: a rock or the reef itself
        let top = site.floor(x, z) + 4.5;
        let from = Vec3::new(x, top.min(-0.6), z);
        let Some(far) = site.hit(from, Vec3::NEG_Y, 8.0) else { continue };
        let at = from - Vec3::Y * far;
        let (_, n) = site.room(at + Vec3::Y * 0.02);
        // on the ship only what found a timber
        if n.y < 0.10 || at.y > -1.4 || wreck && at.y < site.floor(x, z) + 0.35 {
            continue;
        }
        // which garden this is, and who lives in it
        let cell = ((x / 9.0 + 1.7 * (z * 0.12).sin()).floor() as i32, (z / 9.0 + 1.7 * (x * 0.10).sin()).floor() as i32);
        let garden = (cell.0 * 73 + cell.1 * 179 + 9000) as usize;
        if luck(garden, 43) < 0.07 {
            continue;
        }
        let deep = -at.y;
        let flat = n.y > 0.72;
        let weights: [f32; 10] = [
            if flat && deep < 14.0 { 1.3 } else { 0.0 },
            if n.y > 0.55 && deep < 16.0 { 0.9 } else { 0.0 },
            if flat { 0.8 } else { 0.1 },
            if deep > 5.0 { 0.9 + 0.8 * (1.0 - n.y) } else { 0.0 },
            if flat { 0.9 } else { 0.2 },
            0.3 + if deep > 11.0 { 1.4 } else { 0.0 },
            if flat && deep < 20.0 { 0.7 } else { 0.0 },
            if deep > 4.0 { 0.8 } else { 0.0 },
            if deep > 6.0 { 0.55 } else { 0.0 },
            if flat && deep > 9.0 { 0.5 } else { 0.0 },
        ];
        let weights: [f32; 10] = std::array::from_fn(|i| weights[i] * (0.12 + 2.2 * luck(garden * 10 + i, 44).powi(4)));
        let mut pick = luck(k, 45) * weights.iter().sum::<f32>();
        let Some(who) = weights.iter().position(|w| { pick -= w; pick < 0.0 }) else { continue };
        let which = CORALS + who * 2 + usize::from(luck(k, 46) < 0.5);
        let size = (0.50 + 0.95 * luck(k, 47).powf(1.6)) * if who == 4 || who == 9 { 1.35 } else { 1.0 };
        // thickets of staghorn close up; tables hang over the rest
        let own = site.solids[which].reach * size * [0.34, 0.50, 0.50, 0.32, 0.55, 0.50, 0.42, 0.32, 0.38, 0.60][who];
        let t = tile(at);
        let free = (-1..=1).flat_map(|i| (-1..=1).map(move |j| (t.0 + i, t.1 + j))).flat_map(|c| near.get(&c).into_iter().flatten()).all(|o| all[*o].at.distance(at) > 0.85 * own + 0.28 * site.solids[all[*o].which].reach * all[*o].size);
        if !free {
            continue;
        }
        // stems grow up, plates and mounds lie on the slope
        let lean = [0.35, 0.25, 0.85, 0.55, 0.9, 0.35, 0.3, 0.5, 0.45, 0.35][who];
        let up = Vec3::Y.lerp(n, lean).normalize_or(Vec3::Y);
        // a fan stands across the swell, which runs along z
        let yaw = if who == 3 { (luck(k, 48) - 0.5) * 2.0 } else { luck(k, 48) * std::f32::consts::TAU };
        let c = LIFE[who];
        let tint = c[(luck(garden * 10 + who, 49) * 3.0) as usize % 3] * (0.85 + 0.3 * luck(k, 50));
        near.entry(t).or_default().push(all.len());
        all.push(Stone { which, at: at - up * 0.05 * size, turn: Quat::from_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(yaw), size, tint });
    }
    debug_assert!(all.len() > rocks);
}

/// Hands rocks and plants to the picture.
pub fn plant(look: &mut Look, site: &Site) {
    let mut groves: BTreeMap<(bool, usize, i32, i32), Grove> = BTreeMap::new();
    let mut put = |plant: bool, model: usize, at: Vec3, tile: f32, one: [f32; 12]| {
        let g = groves.entry((plant, model, (at.x / tile).floor() as i32, (at.z / tile).floor() as i32)).or_insert_with(|| Grove { model, plant, all: Vec::new() });
        g.all.push(one);
    };
    if let Some(rocks) = rocks() {
        let models: Vec<usize> = rocks
            .iter()
            .map(|r| {
                let far = if r.lods[0].corners.first().is_some_and(|c| c.kind > 40.0) { [2.6, 8.0, 24.0, 1e9] } else { [5.0, 16.0, 70.0, 1e9] };
                let lods: Vec<(&[Corner], &[u32], f32)> = r.lods.iter().zip(far).map(|(c, f)| (&c.corners[..], &c.index[..], f)).collect();
                look.add_piece(&lods)
            })
            .collect();
        for (k, s) in site.stones.iter().enumerate() {
            let light = 0.85 + 0.35 * luck(k, 9);
            put(false, models[s.which], s.at, 9.0, Grove::piece(s.at, s.size, s.turn, s.tint * light));
        }
    }
    let mut grow = |plant: SeaPlant, kinds: u64, far: [f32; 3]| -> Vec<usize> {
        (0..kinds)
            .map(|k| {
                let m = [SeaLod::Near, SeaLod::Middle, SeaLod::Far].map(|l| foreplay_seaflora::grow(plant, 100 + k, l));
                look.add_plant(&[(&m[0], far[0]), (&m[1], far[1]), (&m[2], far[2])])
            })
            .collect()
    };
    let grass = grow(SeaPlant::TurtleGrass, 6, [4.0, 11.0, 38.0]);
    let thin = grow(SeaPlant::ManateeGrass, 3, [4.0, 11.0, 38.0]);
    let weed = grow(SeaPlant::Sargassum, 5, [4.0, 12.0, 60.0]);
    let discs = grow(SeaPlant::Halimeda, 4, [3.0, 9.0, 30.0]);
    let turf = grow(SeaPlant::Turf, 5, [3.0, 8.0, 26.0]);
    let sheets = grow(SeaPlant::SeaLettuce, 4, [3.0, 9.0, 30.0]);
    let fans = grow(SeaPlant::PeacocksTail, 4, [3.0, 9.0, 30.0]);

    // meadows on the sand between the reef and the beach
    for s in bed::meadow(11, [-110.0, 20.0], [220.0, 82.0], 0.16, 0.50) {
        let y = site.floor(s.x, s.z);
        let start = ease(22.0, 34.0, s.z + 7.0 * (s.x * 0.11).sin());
        if site.rock(s.x, s.z) > 0.04 || Site::cold(s.x, s.z) > 0.3 || luck(s.variant as usize, 3) > start {
            continue;
        }
        let v = s.variant as usize;
        let model = if v % 7 == 0 { thin[v % thin.len()] } else { grass[v % grass.len()] };
        let at = Vec3::new(s.x, y - 0.015, s.z);
        put(true, model, at, 5.0, Grove::plant(at, s.yaw, s.scale * 1.45, luck(v, 4), 0.85 + 0.3 * luck(v, 5), Vec3::Y));
    }
    // the reef: fuzz on every bare rock in the light, fans and discs among it, sheets where it is shallow
    for k in 0..150_000 {
        let (x, z) = (luck(k, 11) * 250.0 - 125.0, luck(k, 12) * 160.0 - 88.0);
        let rock = site.rock(x, z);
        if rock < 0.12 || Site::cold(x, z) > 0.4 {
            continue;
        }
        let n = site.normal(x, z);
        let patch = (x * 0.31 + 2.0 * (z * 0.17).sin()).sin() * (z * 0.27 + 1.5 * (x * 0.13).cos()).sin();
        let pick = luck(k, 13);
        let (kinds, size) = if pick < 0.72 {
            if n.y < 0.45 || patch < -0.55 { continue }
            (&turf, 1.0 + 1.1 * luck(k, 14))
        } else if pick < 0.84 {
            (&discs, 0.9 + 0.9 * luck(k, 14))
        } else if pick < 0.95 {
            if patch < 0.0 { continue }
            (&fans, 1.0 + 1.0 * luck(k, 14))
        } else {
            if site.floor(x, z) < -11.0 { continue }
            (&sheets, 0.9 + 0.8 * luck(k, 14))
        };
        // the picture pushes the reef out by its lumps: sit a little over the middle of them
        let at = Vec3::new(x, site.floor(x, z), z) + n * (0.04 + site.lump(x, z));
        put(true, kinds[k % kinds.len()], at, 5.0, Grove::plant(at, luck(k, 15) * std::f32::consts::TAU, size, luck(k, 16), 0.8 + 0.4 * luck(k, 17), n));
    }
    // ---- the kelp forest
    // grown for whole metres of water; the last bit is a matter of size
    let kelp: Vec<(f32, usize)> = (6..=10)
        .flat_map(|d| [(d as f32, 3u64), (d as f32, 8)])
        .map(|(depth, seed)| {
            let spec = KelpSpec { depth_m: depth, fronds: 9 + (seed as u32 % 5), canopy_m: 3.6, canopy_heading: 0.0 };
            let m = [SeaLod::Near, SeaLod::Middle, SeaLod::Far].map(|l| kelp::grow(&spec, seed, l));
            (depth, look.add_plant(&[(&m[0], 6.0), (&m[1], 24.0), (&m[2], 75.0)]))
        })
        .collect();
    let mut grow = |plant: SeaPlant, kinds: u64, far: [f32; 3]| -> Vec<usize> {
        (0..kinds)
            .map(|k| {
                let m = [SeaLod::Near, SeaLod::Middle, SeaLod::Far].map(|l| foreplay_seaflora::grow(plant, 100 + k, l));
                look.add_plant(&[(&m[0], far[0]), (&m[1], far[1]), (&m[2], far[2])])
            })
            .collect()
    };
    let low = [
        (grow(SeaPlant::Oarweed, 3, [4.0, 12.0, 45.0]), 0.9, 0.9),
        (grow(SeaPlant::WalkingKelp, 3, [4.0, 12.0, 45.0]), 0.7, 0.9),
        (grow(SeaPlant::RedSheet, 4, [3.0, 9.0, 32.0]), 0.35, 1.0),
        (grow(SeaPlant::SeaComb, 4, [3.0, 9.0, 32.0]), 0.30, 1.0),
        (grow(SeaPlant::CoralWeed, 4, [2.5, 8.0, 26.0]), 0.16, 1.1),
    ];
    let hard = |x: f32, z: f32| {
        let from = Vec3::new(x, -0.7, z);
        site.hit(from, Vec3::NEG_Y, 14.0).map(|far| from - Vec3::Y * far).map(|at| (at, site.room(at + Vec3::Y * 0.03).1))
    };
    let mut stood: Vec<Vec3> = Vec::new();
    for k in 0..2600 {
        let (a, r) = (luck(k, 65) * std::f32::consts::TAU, luck(k, 66).sqrt());
        let (x, z) = (Site::COVE.x + a.cos() * r * 30.0, Site::COVE.y + a.sin() * r * 31.0);
        // lanes and rooms stay open to swim through
        let lane = (x * 0.23 + 1.3 * (z * 0.11).sin()).sin();
        if Site::cold(x, z) < 0.5 || lane.abs() < 0.22 {
            continue;
        }
        let Some((at, n)) = hard(x, z) else { continue };
        let deep = -at.y;
        if !(5.6..=10.6).contains(&deep) || n.y < 0.5 || stood.iter().any(|o| o.distance(at) < 2.3) {
            continue;
        }
        let Some((d, model)) = kelp.iter().filter(|m| (m.0 - deep).abs() < 1.01).nth(k % 2) else { continue };
        stood.push(at);
        put(true, *model, at, 1.5, Grove::plant(at, (luck(k, 67) - 0.5) * 0.9, deep / d, luck(k, 68), 0.9 + 0.25 * luck(k, 69), Vec3::Y));
    }
    for k in 0..15_000 {
        let (a, r) = (luck(k, 81) * std::f32::consts::TAU, luck(k, 82).sqrt());
        let (x, z) = (Site::COVE.x + a.cos() * r * 30.0, Site::COVE.y + a.sin() * r * 31.0);
        if Site::cold(x, z) < 0.45 {
            continue;
        }
        let Some((at, n)) = hard(x, z) else { continue };
        // only on stone
        if at.y < site.floor(x, z) + 0.12 && site.rock(x, z) < 0.3 || n.y < 0.15 {
            continue;
        }
        let pick = luck(k, 83);
        let which = if pick < 0.09 && n.y > 0.5 { 0 } else if pick < 0.17 && n.y > 0.5 { 1 } else if pick < 0.42 { 2 } else if pick < 0.62 { 3 } else { 4 };
        let (kinds, lean, size) = &low[which];
        let up = Vec3::Y.lerp(n, *lean).normalize_or(Vec3::Y);
        put(true, kinds[k % kinds.len()], at - n * 0.01, 5.0, Grove::plant(at, luck(k, 84) * std::f32::consts::TAU, size * (0.7 + 0.6 * luck(k, 85)), luck(k, 86), 0.85 + 0.3 * luck(k, 87), up));
    }
    // golden rafts on the surface
    for raft in 0..26 {
        let (x, z) = (luck(raft, 21) * 220.0 - 110.0, luck(raft, 22) * 170.0 - 100.0);
        for k in 0..60 {
            let id = raft * 64 + k + 7000;
            let (a, r) = (luck(id, 23) * std::f32::consts::TAU, (0.4 + 2.2 * luck(raft, 25)) * luck(id, 24).sqrt());
            let at = Vec3::new(x + r * a.cos() * 1.8, 0.0, z + r * a.sin());
            put(true, weed[k % weed.len()], at, 9.0, Grove::plant(at, a * 3.0, 0.8 + 0.7 * luck(id, 26), luck(id, 27), 1.0, Vec3::Y));
        }
    }
    let groves: Vec<Grove> = groves
        .into_values()
        .map(|mut g| {
            // far away only the first ones are drawn
            let mut mixed: Vec<(u32, [f32; 12])> = g.all.iter().enumerate().map(|(k, a)| ((luck(k, 31) * 1e6) as u32, *a)).collect();
            mixed.sort_unstable_by_key(|m| m.0);
            g.all = mixed.into_iter().map(|m| m.1).collect();
            g
        })
        .collect();
    look.set_groves(&groves);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocks_stop_a_swimmer_and_arches_let_one_through() {
        let mut s = Site::reef().expect("the reef");
        set_stones(&mut s);
        assert!(s.stones.len() > 300, "{} rocks", s.stones.len());
        for (p, yaw) in ARCHES {
            let way = Quat::from_rotation_y(yaw) * Vec3::Z;
            let mid = Vec3::new(p.x, s.floor(p.x, p.y) + 1.25, p.y);
            for k in -20..=20 {
                let q = mid + way * k as f32 * 0.2;
                assert!(s.stone(q).0 > 0.25, "blocked at {q}: {}", s.stone(q).0);
            }
            let side = Quat::from_rotation_y(yaw) * Vec3::X;
            assert!((5..30).any(|k| s.stone(mid + side * k as f32 * 0.1).0 < 0.0), "the arch has a leg");
        }
        let blocks = s.stones.iter().filter(|b| b.which < 2);
        for b in blocks.take(20) {
            assert!(s.stone(b.at + Vec3::Y * 0.8 * b.size).0 < 0.0);
        }
    }
}
