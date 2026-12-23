// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A stretch of road as it was built and as traffic, cold and rain have left it.
//!
//! x runs across (0 is the centre line), z along, y up. Wheels wander about their lane, so their
//! load falls in soft bands ([`Road::load`]); the bands polish the stones, press ruts and tire
//! the asphalt. [`crate::fracture`] then cracks the tired layer, and where the pieces are small
//! and loose enough they are gone: a pothole has the outline its cracks gave it.
use crate::fracture::{Broken, Crack, Layer, Net};
use foreplay_lattice::util::{Rng, clamp, fbm2, lerp, smooth};
use std::collections::BinaryHeap;

/// What kind of road.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Class {
    /// Two asphalt lanes with gravel shoulders.
    Country = 0,
    /// Asphalt, a kerb and gutter, and a concrete pavement for walking.
    Street = 1,
    /// Two worn tracks of earth and gravel.
    Dirt = 2,
}

/// How a road is built and what it has been through.
#[derive(Clone, Copy, Debug)]
pub struct Build {
    pub class: Class,
    /// Half the width of the driven part (m).
    pub half: f32,
    /// How far each wheel runs from the middle of its lane (m); 0 is a trail with one worn line.
    pub track: f32,
    /// The land under it already has its crown, ruts and ditches, so only what is finer is added.
    pub formed: bool,
    /// Largest stone in the top layer (m).
    pub stone: f32,
    /// Mean texture depth of the top layer (m): about 0.0006 dense asphalt, 0.0015 surface
    /// dressing.
    pub texture: f32,
    /// 0 laid yesterday, black .. 1 fifteen summers, grey.
    pub age: f32,
    /// Fatigue: 0 none .. 1 the wheel tracks have broken up.
    pub tired: f32,
    /// Share of the longest cracks that were sealed with bitumen.
    pub sealed: f32,
    /// Fall along the road (m per m); decides where water stands.
    pub grade: f32,
    pub seed: u32,
}

impl Build {
    #[must_use]
    pub fn country(seed: u32) -> Build {
        Build { class: Class::Country, half: 3.3, track: 0.82, formed: false, stone: 0.011, texture: 0.0011, age: 0.75, tired: 0.8, sealed: 0.45, grade: 0.004, seed }
    }
    #[must_use]
    pub fn street(seed: u32) -> Build {
        Build { class: Class::Street, half: 3.4, track: 0.82, formed: false, stone: 0.009, texture: 0.0008, age: 0.5, tired: 0.35, sealed: 0.3, grade: 0.003, seed }
    }
    #[must_use]
    pub fn dirt(seed: u32) -> Build {
        Build { class: Class::Dirt, half: 1.75, track: 0.78, formed: false, stone: 0.022, texture: 0.003, age: 1.0, tired: 0.8, sealed: 0.0, grade: 0.006, seed }
    }
    /// A gravel road on land that was shaped for it, `half` wide each side.
    #[must_use]
    pub fn gravel_on_land(half: f32, seed: u32) -> Build {
        Build { half, track: 0.45 * half, formed: true, ..Build::dirt(seed) }
    }
    /// A foot and bicycle trail on land that was shaped for it: packed earth, few stones.
    #[must_use]
    pub fn trail_on_land(half: f32, seed: u32) -> Build {
        Build { half, track: 0.0, formed: true, stone: 0.014, tired: 0.4, ..Build::dirt(seed) }
    }
}

/// One point of the field, 1 cm apart. All bilinear.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Cell {
    /// Height of the top layer, small stones apart (m).
    pub h: f32,
    /// How far inside the top layer's edge (m); below 0 it is broken away or never was there.
    pub inside: f32,
    /// Height of what lies under the top layer (m).
    pub base: f32,
    /// Wheel load, 0..1.
    pub load: f32,
    /// Share of the surface stones that have been plucked out.
    pub ravel: f32,
    /// Fine dust lying about, 0..1.
    pub dust: f32,
    /// Height of standing water above `h` (m), below 0 where there is none.
    pub water: f32,
    /// Water in the pores, 0..1.
    pub sat: f32,
    /// Oil and rubber, 0..1.
    pub stain: f32,
    /// Moss, grass roots and leaf mould, 0..1.
    pub green: f32,
    /// How stony the earth is, 0..1.
    pub gravel: f32,
    /// How fresh the tyre prints are, 0..1.
    pub print: f32,
}

/// A stone lying loose.
#[derive(Clone, Copy, Debug)]
pub struct Loose {
    pub at: [f32; 2],
    /// Half its width (m).
    pub r: f32,
}

pub const CELL: f32 = 0.01;
/// How far each side of the centre the field reaches (m).
pub const REACH: f32 = 6.0;
/// Length of the worked-out stretch (m); beyond it the road is mirrored.
pub const LENGTH: f32 = 32.0;

/// How a tyre finds the road at one place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    pub height: f32,
    /// Sideways and lengthways slope.
    pub slope: [f32; 2],
    /// Peak friction of a road tyre here.
    pub grip: f32,
    /// Depth of the water film above the stone tops (m).
    pub water: f32,
    /// 0 bound .. 1 loose.
    pub loose: f32,
}

/// A stretch of road.
#[derive(Clone, Debug)]
pub struct Road {
    pub build: Build,
    pub nx: usize,
    pub nz: usize,
    pub cells: Vec<Cell>,
    /// Open cracks, and sealed ones (`true`).
    pub cracks: Vec<(Crack, bool)>,
    pub loose: Vec<Loose>,
}

pub(crate) fn rough(x: f32, z: f32, size: f32, oct: u32, salt: u32) -> f32 {
    let s = salt as f32;
    fbm2(x / size + s * 17.31, z / size - s * 9.73, oct)
}

impl Road {
    /// Build it, drive on it for years, and see what is left.
    #[must_use]
    pub fn new(build: Build) -> Road {
        let nx = (2.0 * REACH / CELL) as usize;
        let nz = (LENGTH / CELL) as usize;
        let mut r = Road { build, nx, nz, cells: vec![Cell::default(); nx * nz], cracks: vec![], loose: vec![] };
        match build.class {
            Class::Dirt => r.lay_dirt(),
            _ => r.lay_asphalt(),
        }
        r
    }

    #[must_use]
    pub fn centre(&self, i: usize, j: usize) -> (f32, f32) {
        ((i as f32 + 0.5) * CELL - REACH, (j as f32 + 0.5) * CELL)
    }
    fn each(&mut self, f: impl Fn(f32, f32, &mut Cell) + Sync) {
        let nx = self.nx;
        let part = self.nz.div_ceil(8);
        std::thread::scope(|t| {
            for (q, rows) in self.cells.chunks_mut(part * nx).enumerate() {
                let f = &f;
                t.spawn(move || {
                    for (k, c) in rows.iter_mut().enumerate() {
                        let x = ((k % nx) as f32 + 0.5) * CELL - REACH;
                        let z = ((q * part + k / nx) as f32 + 0.5) * CELL;
                        f(x, z, c);
                    }
                });
            }
        });
    }

    /// Bilinear look at the field; mirrored beyond its ends.
    #[must_use]
    pub fn at(&self, x: f32, z: f32) -> Cell {
        let m = z.rem_euclid(2.0 * LENGTH);
        let z = if m > LENGTH { 2.0 * LENGTH - m } else { m };
        let fx = clamp((x + REACH) / CELL - 0.5, 0.0, self.nx as f32 - 1.001);
        let fz = clamp(z / CELL - 0.5, 0.0, self.nz as f32 - 1.001);
        let (i, j) = (fx as usize, fz as usize);
        let (u, v) = (fx - i as f32, fz - j as f32);
        let g = |i: usize, j: usize| &self.cells[j * self.nx + i];
        let (a, b, c, d) = (g(i, j), g(i + 1, j), g(i, j + 1), g(i + 1, j + 1));
        let l = |f: fn(&Cell) -> f32| lerp(lerp(f(a), f(b), u), lerp(f(c), f(d), u), v);
        Cell {
            h: l(|c| c.h),
            inside: l(|c| c.inside),
            base: l(|c| c.base),
            load: l(|c| c.load),
            ravel: l(|c| c.ravel),
            dust: l(|c| c.dust),
            water: l(|c| c.water),
            sat: l(|c| c.sat),
            stain: l(|c| c.stain),
            green: l(|c| c.green),
            gravel: l(|c| c.gravel),
            print: l(|c| c.print),
        }
    }
    /// Height of the ground a wheel rolls on, small stones apart.
    #[must_use]
    pub fn height(&self, x: f32, z: f32) -> f32 {
        let c = self.at(x, z);
        if self.build.class == Class::Dirt {
            c.h
        } else {
            lerp(c.base, c.h, smooth(-0.012, 0.004, c.inside))
        }
    }

    /// What a tyre meets here at `speed` (m/s).
    ///
    /// The friction is a plain fit, not a measurement: dry grip falls where traffic has polished
    /// the stones or where grit rolls under the tyre; in the wet it also falls with speed, the
    /// faster the shallower the texture the water can escape into.
    #[must_use]
    pub fn contact(&self, x: f32, z: f32, speed: f32) -> Contact {
        let c = self.at(x, z);
        let e = 0.03;
        let slope = [
            (self.height(x + e, z) - self.height(x - e, z)) / (2.0 * e),
            (self.height(x, z + e) - self.height(x, z - e)) / (2.0 * e),
        ];
        let bound = if self.build.class == Class::Dirt { 0.0 } else { smooth(-0.01, 0.01, c.inside) };
        let loose = lerp(clamp(0.35 + 0.65 * c.gravel, 0.0, 1.0), 0.35 * c.dust, bound);
        let water = c.water.max(0.0);
        let dry = lerp(lerp(0.80, 0.55, loose), 0.98 - 0.14 * c.load * self.build.age - 0.25 * loose, bound);
        let film = smooth(0.0, 0.0008, water);
        let escape = (-speed / (12.0 + 26_000.0 * self.build.texture)).exp();
        let mut grip = dry * lerp(1.0, 0.45 + 0.40 * escape, film.max(0.5 * smooth(0.3, 0.9, c.sat)));
        // deep water lifts a fast tyre right off
        grip *= 1.0 - 0.85 * smooth(0.002, 0.008, water) * smooth(16.0, 28.0, speed);
        Contact { height: self.height(x, z), slope, grip, water, loose }
    }

    /// Where wheels run: soft bands about each wheel's line, 0..1.
    #[must_use]
    pub fn load(b: &Build, x: f32, z: f32) -> f32 {
        let (lanes, track, wander): (&[f32], f32, f32) = match b.class {
            Class::Dirt if b.track < 0.3 => (&[0.0], b.track, 0.32),
            Class::Dirt => (&[0.0], b.track, 0.13),
            _ => (&[-0.5, 0.5], b.track, 0.19),
        };
        let sway = if b.class == Class::Dirt { 0.14 * rough(0.0, z, 9.0, 2, b.seed + 5) } else { 0.06 * rough(0.0, z, 14.0, 2, b.seed + 5) };
        lanes
            .iter()
            .flat_map(|l| [l * b.half + sway - track, l * b.half + sway + track])
            .map(|w| {
                // half a tyre's width each side is pressed evenly
                let d = ((x - w).abs() - 0.07).max(0.0);
                (-0.5 * (d / wander).powi(2)).exp()
            })
            .fold(0.0, f32::max)
    }

    /// The ground beside the road: a shoulder that falls away, then the verge.
    fn verge(b: &Build, x: f32, z: f32) -> f32 {
        let o = x.abs() - b.half;
        let side = if x < 0.0 { 3 } else { 8 };
        let fall = -0.045 * smooth(0.0, 0.7, o) - 0.16 * smooth(0.7, 2.4, o);
        fall + 0.030 * rough(x, z, 0.8, 4, b.seed + side) * smooth(0.0, 0.8, o) + 0.006 * rough(x, z, 0.14, 3, b.seed + side)
    }

    fn lay_asphalt(&mut self) {
        let b = self.build;
        let street = b.class == Class::Street;
        let thick = 0.045;
        let camber = |x: f32| -0.022 * (x * x + 0.04).sqrt();
        let soft = |x: f32, z: f32| {
            // how poor the ground under the road is
            let edge = if street { 0.0 } else { 0.30 * smooth(1.0, 0.0, b.half - x.abs()) };
            clamp(0.5 + 1.1 * rough(x, z, 3.6, 3, b.seed + 11) + edge, 0.0, 1.0)
        };
        let tired = |x: f32, z: f32| clamp(Self::load(&b, x, z) * (0.25 + 1.15 * soft(x, z)) * b.tired * 1.25, 0.0, 1.0);

        // the cold pulls the whole mat together along its length
        let cold = || Net {
            from: [-b.half, 0.0],
            size: [2.0 * b.half, LENGTH],
            pitch: 0.07,
            reach: 1.1,
            seed: b.seed + 1,
            steps: 8,
            shortest: 6,
        }
        .fracture(|x, z| {
            let seam = 1.0 - 0.45 * smooth(0.10, 0.03, (x - 0.06).abs());
            Layer {
                shrink: [0.45 * b.age, 1.15 * b.age],
                strength: (0.62 + 0.25 * rough(x, z, 0.5, 3, b.seed + 21) + 0.35 * rough(x, z, 2.5, 2, b.seed + 22)).max(0.2) * seam,
            }
        });
        // and wheels tire it until it breaks like a dried pan
        let alligator = || Net {
            from: [-b.half, 0.0],
            size: [2.0 * b.half, LENGTH],
            pitch: 0.026,
            reach: 0.085,
            seed: b.seed + 2,
            steps: 6,
            shortest: 7,
        }
        .fracture(|x, z| {
            let d = (tired(x, z) - 0.42).max(0.0) * 1.5;
            Layer {
                shrink: [2.2 * d, 2.0 * d],
                strength: 0.56 * (1.0 + 0.35 * rough(x, z, 0.12, 2, b.seed + 23)),
            }
        });

        let (cold, alligator) = std::thread::scope(|t| {
            let a = t.spawn(cold);
            let b = alligator();
            (a.join().expect("a net breaks to the end"), b)
        });

        // seal the longest cold cracks
        let mut length = std::collections::BTreeMap::<u32, f32>::new();
        for c in &cold.cracks {
            *length.entry(c.line).or_default() += (c.a[0] - c.b[0]).hypot(c.a[1] - c.b[1]);
        }
        let mut order: Vec<(u32, f32)> = length.into_iter().collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let sealed: Vec<u32> = order
            .iter()
            .enumerate()
            .filter(|(k, (_, l))| *l > 1.0 && ((*k as f32 * 0.618 + 0.3).fract() < b.sealed))
            .map(|(_, (n, _))| *n)
            .collect();
        // widths: the solver's openings, scaled so that a wide open one is as the manuals say
        let scale = |cs: &[Crack], to: f32| {
            let mut w: Vec<f32> = cs.iter().map(|c| c.open[0]).collect();
            w.sort_by(f32::total_cmp);
            to / w.get(w.len() * 9 / 10).copied().unwrap_or(1.0).max(1e-6)
        };
        let ks = scale(&cold.cracks, 0.0075);
        let ka = scale(&alligator.cracks, 0.0042);
        let sized = |c: &Crack, k: f32| Crack { open: c.open.map(|w| (w * k).min(0.012)), ..*c };

        // pieces the wheels have plucked out
        let gone = Self::potholes(&b, &alligator, &tired);
        self.cracks = cold
            .cracks
            .iter()
            .map(|c| (sized(c, ks), sealed.binary_search(&c.line).is_ok() || sealed.contains(&c.line)))
            .chain(alligator.cracks.iter().map(|c| (sized(c, ka), false)))
            .collect();
        let rim = Self::rim(&alligator, &gone);
        let rim = Buckets::new(&rim, 0.25);

        let sink: Vec<[f32; 3]> = {
            let mut g = Rng(b.seed * 31 + 7);
            alligator
                .pieces
                .iter()
                .map(|p| {
                    // small loose pieces rock and settle
                    let k = smooth(0.12, 0.01, p[2]);
                    [-0.0035 * k * g.f(), 0.030 * k * g.s(), 0.030 * k * g.s()]
                })
                .collect()
        };
        self.each(|x, z, c| {
            let load = Self::load(&b, x, z);
            let d = tired(x, z);
            c.load = load;
            let rut = 0.013 * b.tired * load * (0.4 + 1.2 * soft(x, z));
            let mut h = camber(x) - rut + 0.0028 * rough(x, z, 1.7, 3, b.seed + 31);
            let piece = alligator.piece_at(x, z);
            if let Some(p) = piece {
                let (m, s) = (alligator.pieces[p as usize], sink[p as usize]);
                if m[2] < 0.2 {
                    h += s[0] + s[1] * (x - m[0]) + s[2] * (z - m[1]);
                }
            }
            let lost = piece.is_some_and(|p| gone[p as usize]);
            let away = rim.nearest(x, z).min(0.25);
            let mut inside = if lost { -away } else { away };
            if !street {
                // the edge has no kerb to lean on and crumbles
                let bite = 0.05 * rough(0.0, z + x.signum() * 40.0, 0.35, 4, b.seed + 41)
                    + 0.13 * (rough(0.0, z + x.signum() * 70.0, 1.9, 2, b.seed + 42) - 0.18).max(0.0) * 2.0;
                inside = inside.min(b.half - 0.05 - x.abs() - bite);
            } else {
                inside = inside.min(b.half + 0.02 - x.abs());
            }
            c.inside = inside;
            c.h = h;
            let bowl = smooth(0.0, 0.13, -inside);
            let stony = 0.010 * rough(x, z, 0.09, 3, b.seed + 51);
            c.base = if x.abs() < b.half - 0.3 || street {
                h - thick * (0.62 + 0.55 * bowl) + stony
            } else {
                let o = smooth(-0.3, 0.12, x.abs() - b.half);
                lerp(h - thick, camber(b.half) - 0.018 + Self::verge(&b, x, z), o)
            };
            c.ravel = clamp(0.03 + 0.55 * d * smooth(0.45, 0.9, d) + 0.5 * smooth(0.06, 0.0, inside) + 0.25 * b.age * (rough(x, z, 0.9, 4, b.seed + 61) - 0.05).max(0.0), 0.0, 0.85);
            let centre = 1.0 - load;
            c.dust = clamp(0.16 + 0.35 * centre * smooth(-0.25, 0.5, rough(x, z, 1.4, 4, b.seed + 62)) + 0.55 * smooth(0.9, 0.0, b.half - x.abs()) - 0.25 * load, 0.0, 1.0);
            // oil drips where engines pass, between the wheel tracks
            let lane = (x.abs() - 0.5 * b.half).abs();
            c.stain = clamp(0.55 * smooth(0.5, 0.05, lane) * smooth(-0.30, 0.45, rough(x, z, 0.8, 4, b.seed + 63)) + 0.35 * load, 0.0, 1.0);
            c.green = smooth(b.half + 0.25, b.half + 1.1, x.abs() + 0.35 * rough(x, z, 0.5, 3, b.seed + 64));
            c.gravel = clamp(1.0 - c.green * 0.8, 0.0, 1.0);
            c.water = -1.0;
        });
        let mut g = Rng(b.seed * 977 + 3);
        // what broke off lies near where it came from, mostly at the edges and round the holes
        for _ in 0..90_000 {
            let (x, z) = ((g.f() * 2.0 - 1.0) * (b.half + 1.3), g.f() * LENGTH);
            let c = self.at(x, z);
            let near = smooth(0.35, 0.0, c.inside.abs()) * smooth(0.0, 0.45, d_hole(x, &c, &b));
            let edge = if street { 0.25 * smooth(0.5, 0.0, b.half - x.abs()) } else { smooth(0.5, -0.15, b.half - x.abs()) };
            let p = (0.75 * near + 0.45 * edge + 0.012) * (1.0 - 0.85 * c.load) * (1.0 - 0.9 * c.green);
            if (street && x.abs() > b.half) || g.f() > p {
                continue;
            }
            let r = 0.0022 + 0.0085 * g.f().powi(4);
            self.loose.push(Loose { at: [x, z], r });
        }
    }

    /// Which pieces are missing: every small one near the worst places.
    fn potholes(b: &Build, net: &Broken, tired: &dyn Fn(f32, f32) -> f32) -> Vec<bool> {
        let mut gone = vec![false; net.pieces.len()];
        let mut spots: Vec<(f32, [f32; 2])> = net
            .pieces
            .iter()
            .filter(|p| p[2] < 0.05 && p[0].abs() < b.half - 0.35)
            .map(|p| (tired(p[0], p[1]) + 0.25 * rough(p[0], p[1], 0.6, 2, b.seed + 71), [p[0], p[1]]))
            .collect();
        spots.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1[1].total_cmp(&b.1[1])));
        let mut holes: Vec<([f32; 2], f32)> = Vec::new();
        for (d, at) in spots {
            if holes.len() as f32 >= 9.0 * b.tired * b.tired || d < 0.80 {
                break;
            }
            if holes.iter().all(|(h, _)| (h[0] - at[0]).hypot(h[1] - at[1]) > 1.7) {
                let k = holes.len() as f32;
                holes.push((at, 0.11 + 0.17 * (k * 0.618 + 0.55).fract()));
            }
        }
        for (g, p) in gone.iter_mut().zip(&net.pieces) {
            *g = p[2] < 0.09
                && holes.iter().any(|(h, r)| {
                    let (dx, dz) = (p[0] - h[0], (p[1] - h[1]) * 0.72);
                    dx.hypot(dz) < r * (1.0 + 0.5 * rough(p[0], p[1], 0.2, 2, b.seed + 72))
                });
        }
        gone
    }
    /// The cracks with a missing piece on one side only.
    fn rim(net: &Broken, gone: &[bool]) -> Vec<Crack> {
        let lost = |p: Option<u32>| p.is_some_and(|p| gone[p as usize]);
        net.cracks
            .iter()
            .filter(|c| {
                let m = [0, 1].map(|k| 0.5 * (c.a[k] + c.b[k]));
                let (dx, dz) = (c.b[0] - c.a[0], c.b[1] - c.a[1]);
                let l = dx.hypot(dz).max(1e-6);
                let (ox, oz) = (-dz / l * 0.012, dx / l * 0.012);
                lost(net.piece_at(m[0] + ox, m[1] + oz)) != lost(net.piece_at(m[0] - ox, m[1] - oz))
            })
            .copied()
            .collect()
    }

    fn lay_dirt(&mut self) {
        let b = self.build;
        let trail = b.track < 0.3;
        // what the land has already
        let bare = if b.formed { 0.0 } else { 1.0 };
        let holes: Vec<[f32; 3]> = {
            let mut g = Rng(b.seed * 7 + 1);
            let n = if trail { 4 } else { 13 };
            (0..n)
                .map(|k| {
                    let z = (k as f32 + 0.2 + 0.6 * g.f()) * LENGTH / n as f32;
                    let side = if g.f() < 0.5 { -b.track } else { b.track };
                    [side + 0.12 * g.s(), z, 0.14 + 0.20 * g.f() * g.f()]
                })
                .collect()
        };
        self.each(|x, z, c| {
            let load = Self::load(&b, x, z);
            c.load = load;
            let deep = 0.040 * (0.7 + 0.9 * rough(x * 0.2, z, 3.5, 2, b.seed + 81));
            let mut h = 0.03 * bare * rough(x, z, 2.2, 3, b.seed + 82) + 0.010 * rough(x, z, 0.35, 4, b.seed + 83) * (1.0 - 0.75 * load);
            h -= deep * load * lerp(0.35, 1.0, bare);
            // soil squeezed up beside the wheels
            h += 0.016 * bare * smooth(0.06, 0.45, load) * smooth(0.95, 0.5, load);
            // washboard: wheels hop at one beat, so ripples about 55 cm apart march down the road
            let where_ = smooth(0.05, 0.35, rough(3.0, z, 5.0, 2, b.seed + 84));
            let beat = z / 0.55 + 0.35 * rough(x, z, 1.4, 2, b.seed + 85);
            h += if trail { 0.0 } else { 0.011 } * where_ * load * (beat * std::f32::consts::TAU).sin();
            for q in &holes {
                let e = 1.0 + 0.45 * rough(x, z, 0.22, 3, b.seed + 86);
                let d = (x - q[0]).hypot((z - q[1]) * 0.8) / (q[2] * e);
                if d < 1.6 {
                    h -= q[2] * 0.20 * smooth(1.0, 0.25, d);
                    h += 0.007 * smooth(0.75, 1.0, d) * smooth(1.5, 1.05, d);
                }
            }
            let o = x.abs() - b.half;
            h += 0.05 * bare * smooth(-0.35, 0.15, o) * smooth(1.0, 0.25, o) + lerp(0.015, 0.05, bare) * rough(x, z, 0.7, 4, b.seed + 87) * smooth(-0.2, 0.6, o);
            h -= 0.22 * bare * smooth(0.7, 2.2, o);
            c.h = h;
            c.base = h - 0.2;
            c.inside = -1.0;
            c.dust = clamp(lerp(0.10, 0.45, bare) + 0.9 * rough(x, z, 1.1, 3, b.seed + 88) + 0.3 * load, 0.0, 1.0);
            let strip = if trail { 0.0 } else { 1.0 } * smooth(0.42, 0.10, x.abs() + 0.25 * rough(x, z, 0.6, 3, b.seed + 89));
            c.green = clamp(smooth(b.half - 0.15, b.half + 0.65, x.abs() + 0.5 * rough(x, z, 0.6, 3, b.seed + 90)) + 0.75 * strip * smooth(-0.35, 0.25, rough(x, z, 1.5, 2, b.seed + 91)), 0.0, 1.0);
            c.water = -1.0;
        });
        // stones start everywhere; each passing wheel flicks those under it to the side
        let mut g = Rng(b.seed * 131 + 9);
        let mut stones: Vec<Loose> = (0..if trail { 45_000 } else { 170_000 })
            .map(|_| {
                let x = (g.f() * 2.0 - 1.0) * (b.half + 0.35);
                Loose { at: [x, g.f() * LENGTH], r: 0.0022 + 0.017 * g.f().powi(6) }
            })
            .collect();
        for _ in 0..70 {
            let (sway, spin) = (0.13 * (g.f() + g.f() + g.f() - 1.5) * 1.6, g.u());
            let mut k = Rng(spin | 1);
            for s in &mut stones {
                let line = 0.14 * rough(0.0, s.at[1], 9.0, 2, b.seed + 5) + sway;
                for w in [line - b.track, line + b.track] {
                    let d = s.at[0] - w;
                    // big stones are flicked, grit is more often pressed in
                    if d.abs() < 0.10 && k.f() < 0.25 + 30.0 * s.r {
                        s.at[0] += d.signum() * (0.03 - 0.10 * k.f().max(1e-3).ln()).min(0.7);
                        s.at[1] = (s.at[1] + 0.12 * k.s()).clamp(0.0, LENGTH - 0.001);
                    }
                }
            }
        }
        stones.retain(|s| s.at[0].abs() < b.half + 0.9);
        // the finer stones that stayed make the ground itself stony there
        let (gx, gz, cell) = ((2.0 * REACH / 0.1) as usize, (LENGTH / 0.1) as usize, 0.1);
        let mut many = vec![0.0f32; gx * gz];
        for s in &stones {
            let i = (((s.at[0] + REACH) / cell) as usize).min(gx - 1);
            let j = ((s.at[1] / cell) as usize).min(gz - 1);
            many[j * gx + i] += (s.r / 0.004).powi(2).min(6.0);
        }
        self.each(|x, z, c| {
            let mut m = 0.0;
            for dj in -1i32..=1 {
                for di in -1i32..=1 {
                    let i = (((x + REACH) / cell) as i32 + di).clamp(0, gx as i32 - 1) as usize;
                    let j = ((z / cell) as i32 + dj).clamp(0, gz as i32 - 1) as usize;
                    let (qx, qz) = ((i as f32 + 0.5) * cell - REACH, (j as f32 + 0.5) * cell);
                    let w = (1.0 - (x - qx).abs() / 0.15).max(0.0) * (1.0 - (z - qz).abs() / 0.15).max(0.0);
                    m += w * many[j * gx + i];
                }
            }
            c.gravel = clamp(m / 40.0, 0.0, 1.0) * (1.0 - 0.8 * c.green);
        });
        self.loose = stones;

        // the low places held water, and their clay cracked as it dried
        let (pond, _) = self.ponds(0.03);
        let nx = self.nx;
        let mut damp = vec![0.0f32; self.cells.len()];
        for (k, d) in damp.iter_mut().enumerate() {
            // the shore of a drying puddle is ragged: roots, crumbs and old prints
            let (x, z) = (((k % nx) as f32 + 0.5) * CELL - REACH, ((k / nx) as f32 + 0.5) * CELL);
            let shore = 0.0045 + 0.0085 * rough(x, z, 0.16, 3, b.seed + 97);
            *d = smooth(0.0, 0.016, pond[k] - self.cells[k].h - shore.max(0.0));
        }
        let mud = Net { from: [-1.3, 0.0], size: [2.6, LENGTH], pitch: 0.017, reach: 0.034, seed: b.seed + 4, steps: 7, shortest: 6 }
            .fracture(|x, z| {
                let i = (((x + REACH) / CELL) as usize).min(nx - 1);
                let j = ((z / CELL) as usize).min(self.nz - 1);
                let d = damp[j * nx + i] * clamp(0.75 + 0.7 * rough(x, z, 0.7, 2, b.seed + 95), 0.0, 1.0);
                Layer { shrink: [2.6 * d, 2.6 * d], strength: 0.60 * (1.0 + 0.5 * rough(x, z, 0.06, 2, b.seed + 96)) }
            });
        let mut w: Vec<f32> = mud.cracks.iter().map(|c| c.open[0]).collect();
        w.sort_by(f32::total_cmp);
        let k = 0.0036 / w.get(w.len() * 9 / 10).copied().unwrap_or(1.0).max(1e-6);
        // they fade out where the mud thins
        let nz = self.nz;
        let wet = |p: [f32; 2]| {
            let i = (((p[0] + REACH) / CELL).max(0.0) as usize).min(nx - 1);
            let j = ((p[1] / CELL).max(0.0) as usize).min(nz - 1);
            smooth(0.05, 0.75, damp[j * nx + i])
        };
        self.cracks = mud
            .cracks
            .iter()
            .map(|c| (Crack { open: [(c.open[0] * k).min(0.008) * wet(c.a), (c.open[1] * k).min(0.008) * wet(c.b)], ..*c }, false))
            .collect();
        for (c, d) in self.cells.iter_mut().zip(&damp) {
            // fine silt settles there: smooth, pale, no stones
            c.gravel *= 1.0 - 0.8 * d;
            c.dust = c.dust.max(0.9 * d);
            c.print = if trail { 0.0 } else { clamp(c.load * 1.25 - 0.35 - 0.8 * d, 0.0, 1.0) };
        }
    }

    /// Fill every hollow to its lip. Returns the water level at each cell and how much stands
    /// (m3). `shallow` is the most it may hold (m).
    #[must_use]
    pub fn ponds(&self, shallow: f32) -> (Vec<f32>, f64) {
        const K: usize = 3;
        let (nx, nz) = (self.nx / K, self.nz / K);
        let tilt = |j: usize| j as f32 * K as f32 * CELL * self.build.grade;
        let ground: Vec<f32> = (0..nx * nz)
            .map(|k| {
                let (i, j) = (k % nx, k / nx);
                let (x, z) = self.centre(i * K + 1, j * K + 1);
                self.height(x, z) + tilt(j)
            })
            .collect();
        // priority flood: water finds the lowest way out
        #[derive(PartialEq)]
        struct Way(f32, usize);
        impl Eq for Way {}
        impl PartialOrd for Way {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Way {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
            }
        }
        let mut level = vec![f32::INFINITY; nx * nz];
        let mut open = BinaryHeap::new();
        for (k, l) in level.iter_mut().enumerate() {
            let (i, j) = (k % nx, k / nx);
            if i == 0 || j == 0 || i + 1 == nx || j + 1 == nz {
                *l = ground[k];
                open.push(Way(ground[k], k));
            }
        }
        while let Some(Way(l, k)) = open.pop() {
            let (i, j) = (k % nx, k / nx);
            let mut go = |q: usize| {
                if level[q].is_infinite() {
                    level[q] = ground[q].max(l);
                    open.push(Way(level[q], q));
                }
            };
            if i > 0 { go(k - 1) }
            if i + 1 < nx { go(k + 1) }
            if j > 0 { go(k - nx) }
            if j + 1 < nz { go(k + nx) }
        }
        let mut stands = 0.0f64;
        for (k, l) in level.iter_mut().enumerate() {
            let d = *l - ground[k];
            if d > shallow { *l = ground[k] + shallow }
            stands += f64::from((*l - ground[k]).max(0.0)) * f64::from((K as f32 * CELL).powi(2));
        }
        let fine = (0..self.nx * self.nz)
            .map(|k| {
                let (i, j) = (k % self.nx, k / self.nx);
                let fx = clamp((i as f32 - 1.0) / K as f32, 0.0, nx as f32 - 1.001);
                let fz = clamp((j as f32 - 1.0) / K as f32, 0.0, nz as f32 - 1.001);
                let (a, c) = (fx as usize, fz as usize);
                let g = |i: usize, j: usize| {
                    // dry neighbours say nothing about the level
                    let q = j * nx + i;
                    let wet = level[q] - ground[q] > 0.0004;
                    (if wet { level[q] } else { 0.0 }, f32::from(u8::from(wet)))
                };
                let (mut s, mut w) = (0.0, 0.0);
                for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (l, on) = g(a + di, c + dj);
                    let u = (if di == 1 { fx - a as f32 } else { 1.0 - fx + a as f32 }) * (if dj == 1 { fz - c as f32 } else { 1.0 - fz + c as f32 }) + 1e-4;
                    s += l * on * u;
                    w += on * u;
                }
                if w > 0.0 { s / w - j as f32 * CELL * self.build.grade } else { f32::NEG_INFINITY }
            })
            .collect();
        (fine, stands)
    }

    /// After a shower: hollows hold water up to `deep` metres, everything else is damp.
    pub fn rain(&mut self, deep: f32) {
        let (level, _) = self.ponds(deep);
        let b = self.build;
        for (k, l) in level.iter().enumerate() {
            let (x, z) = self.centre(k % self.nx, k / self.nx);
            let c = &mut self.cells[k];
            c.water = if l.is_finite() { l - c.h } else { -1.0 }.max(-1.0);
            // wheel tracks dry first
            let dry = 0.55 * c.load * smooth(-0.1, 0.4, rough(x, z, 2.2, 3, b.seed + 101));
            c.sat = clamp(0.92 - dry, 0.0, 1.0);
            c.dust *= 0.5;
        }
    }
}

fn d_hole(x: f32, c: &Cell, b: &Build) -> f32 {
    // away from the road's own edge, a nearby edge must be a hole's
    b.half - x.abs() - c.inside.max(0.0) * 0.5
}

/// Cracks sorted into squares, to find near ones quickly.
#[derive(Clone, Debug)]
pub struct Buckets {
    pub cell: f32,
    pub nx: usize,
    pub nz: usize,
    /// Where each square's list starts; one more at the end.
    pub start: Vec<u32>,
    pub list: Vec<u32>,
    lines: Vec<[[f32; 2]; 2]>,
}
impl Buckets {
    /// Each crack is listed in every square within `margin` of it (one square at most).
    #[must_use]
    pub fn new(cracks: &[Crack], cell: f32) -> Buckets {
        Self::with_margin(cracks, cell, cell)
    }
    #[must_use]
    pub fn with_margin(cracks: &[Crack], cell: f32, margin: f32) -> Buckets {
        let nx = (2.0 * REACH / cell).ceil() as usize;
        let nz = (LENGTH / cell).ceil() as usize;
        let mut lists = vec![Vec::new(); nx * nz];
        for (k, c) in cracks.iter().enumerate() {
            let lo = [c.a[0].min(c.b[0]) - margin + REACH, c.a[1].min(c.b[1]) - margin];
            let hi = [c.a[0].max(c.b[0]) + margin + REACH, c.a[1].max(c.b[1]) + margin];
            let i = |v: f32, n: usize| ((v / cell).max(0.0) as usize).min(n - 1);
            for j in i(lo[1], nz)..=i(hi[1], nz) {
                for q in i(lo[0], nx)..=i(hi[0], nx) {
                    lists[j * nx + q].push(k as u32);
                }
            }
        }
        let mut start = vec![0u32];
        let mut list = Vec::new();
        for l in lists {
            list.extend(l);
            start.push(list.len() as u32);
        }
        Buckets { cell, nx, nz, start, list, lines: cracks.iter().map(|c| [c.a, c.b]).collect() }
    }
    /// Distance to the nearest crack, at least the margin if none is listed.
    #[must_use]
    pub fn nearest(&self, x: f32, z: f32) -> f32 {
        let i = (((x + REACH) / self.cell).max(0.0) as usize).min(self.nx - 1);
        let j = ((z / self.cell).max(0.0) as usize).min(self.nz - 1);
        let k = j * self.nx + i;
        self.list[self.start[k] as usize..self.start[k + 1] as usize]
            .iter()
            .map(|&c| {
                let [a, b] = self.lines[c as usize];
                let (ex, ez) = (b[0] - a[0], b[1] - a[1]);
                let t = clamp(((x - a[0]) * ex + (z - a[1]) * ez) / (ex * ex + ez * ez).max(1e-12), 0.0, 1.0);
                (x - a[0] - t * ex).hypot(z - a[1] - t * ez)
            })
            .fold(self.cell, f32::min)
    }
}
