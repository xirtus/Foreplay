// SPDX-License-Identifier: MPL-2.0
//! The land of the dune sea: a rough floor, sand on it, and years of wind. Kept in a file, since
//! the years take a minute.

use bevy_math::{Vec2, Vec3};
use foreplay_sand::dunes::render::Sky;
use foreplay_sand::dunes::{Blow, Dunes, Sea};
use foreplay_terrain::HeightField;
use foreplay_terrain::landform::{CarveConfig, JumpLine, PathKind, PathNetwork, RouteCarveConfig, carve_with_routes};

use crate::camp::Res;
use crate::film::DAY;

pub struct Land {
    pub dunes: Dunes,
    /// Where the field's corner lies when the camp stands at the origin.
    pub corner: [f32; 2],
    pub lowest: f32,
    /// The top of the great dune.
    pub top: Vec3,
    /// The paths, most jumps first, the camp at the origin.
    pub ways: Vec<Way>,
}

/// A path over the sand: its points (x, z) a metre or so apart, and at which of them its jumps are.
#[derive(Clone)]
pub struct Way {
    pub kind: PathKind,
    pub points: Vec<[f32; 2]>,
    pub jumps: Vec<usize>,
}

/// The wind of the place.
pub fn season(k: usize) -> Blow {
    Sea::default().season(k)
}

/// Low ground among the dunes, not too steep to pitch a tent on, with a tall dune upwind.
fn camp_site(d: &Dunes) -> Vec2 {
    let n = d.side() as f32 * d.cell();
    let mut best = (f32::MIN, Vec2::ZERO);
    for k in 0..16384 {
        let (x, z) = ((k % 128) as f32 / 128.0 * n, (k / 128) as f32 / 128.0 * n);
        let h = |a: f32, b: f32| d.height(x + a, z + b);
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for i in 0..49 {
            let v = h((i % 7) as f32 * 6.0 - 18.0, (i / 7) as f32 * 6.0 - 18.0);
            (lo, hi) = (lo.min(v), hi.max(v));
        }
        let behind = (3..12).map(|k| h(-10.0 * k as f32, 0.0)).fold(f32::MIN, f32::max) - lo;
        // away from the seam, where the paths end
        let edge = x.min(z).min(n - x).min(n - z);
        // afternoon sun on the tents
        let sun = Vec2::from_angle(DAY.around);
        let dark = (2..24).any(|k| h(sun.x * 7.0 * k as f32, sun.y * 7.0 * k as f32) > lo + 2.0 + 7.0 * k as f32 * DAY.up.tan());
        let score = if dark { -30.0 } else { 0.0 } + behind.min(20.0) - 2.6 * (hi - lo) - (120.0 - edge).max(0.0);
        if score > best.0 {
            best = (score, Vec2::new(x, z));
        }
    }
    println!("camp: score {:.1}", best.0);
    best.1
}

/// Camel paths, bike trails with jumps and a few tracks: `TerrainForge` finds the ways over the dunes
/// and wears them in. Returns the lines.
fn wear_ways(d: &mut Dunes, camp: Vec2) -> Res<Vec<Way>> {
    let (n, cell) = (d.side(), d.cell());
    let size = n as f32 * cell;
    let mut ground = HeightField::new(n as u32, n as u32, Vec2::splat(cell * 0.5), cell)?;
    for i in 0..n * n {
        ground.set((i % n) as u32, (i / n) as u32, d.ground(i));
    }
    let around = |r: f32, k: usize| camp + Vec2::from_angle(k as f32 * 1.256 + 0.5) * r;
    let config = RouteCarveConfig {
        // the dunes stay as the wind made them: no streams, no cliffs, no scree
        carve: CarveConfig { channel_area_m2: 1e12, headward_reach_m: 0.0, outlet_drop_m: 0.0, wall_variation: 0.0, scree: 0.0, repose_deg: 60.0, rounds: 0, ..Default::default() },
        paths: Some(PathNetwork {
            spacing_m: 170.0,
            tracks: 0.35,
            bikes: 0.25,
            animals: 0.7,
            climbs: 0.0,
            shelves: 0.0,
            width: 1.5,
            jumps: Some(JumpLine { count: 2, lip_height_m: 1.1, takeoff_deg: 34.0, speed_mps: 7.0, ..Default::default() }),
            obstacles: vec![[camp.x, camp.y, 21.0]],
            places: (0..5).map(|k| around(29.0, k).to_array()).collect(),
            sea_m: None,
            seed: 29,
        }),
        ..Default::default()
    };
    let t = std::time::Instant::now();
    let out = carve_with_routes(&ground, &config)?;
    for i in 0..n * n {
        let (x, z) = (i % n, i / n);
        let edge = |k: usize| (k.min(n - 1 - k) as f32 * cell / 14.0).min(1.0);
        let trod = out.trodden.get_f32(x as u32, z as u32).max(out.footprint.get_f32(x as u32, z as u32)) * edge(x) * edge(z);
        // sand on a steep flank slides back over any path
        let at = |x: usize, z: usize| ground.data[z.min(n - 1) * n + x.min(n - 1)];
        const FAR: usize = 7;
        let steep = (at(x + FAR, z) - at(x.saturating_sub(FAR), z)).hypot(at(x, z + FAR) - at(x, z.saturating_sub(FAR))) / (2.0 * FAR as f32 * cell);
        let trod = trod * (1.0 - ((steep - 0.20) / 0.14).clamp(0.0, 1.0));
        let much = (trod / 0.06).min(1.0);
        d.sand[i] = (d.sand[i] + (out.land.height.data[i] - ground.data[i]) * much).max(0.0);
        d.slid[i] = if trod > 0.05 { -trod } else { d.slid[i] };
    }
    let count = |k: PathKind| out.paths.iter().filter(|p| p.kind == k).count();
    println!("{} camel paths, {} bike trails with {} jumps, {} tracks in {:.1} s over {size:.0} m", count(PathKind::Animal), count(PathKind::Bike), out.paths.iter().map(|p| p.jumps.len()).sum::<usize>(), count(PathKind::Track), t.elapsed().as_secs_f32());
    let mut paths = out.paths;
    paths.sort_by_key(|p| std::cmp::Reverse((p.jumps.len(), p.length_m as u32)));
    let ways = paths.iter().map(|p| Way {
        kind: p.kind,
        points: p.stations.iter().map(|s| [s.center.x, s.center.z]).collect(),
        jumps: p.jumps.iter().map(|j| p.stations.partition_point(|s| s.along_m < j.start_m)).collect(),
    });
    let ways = ways.collect();
    Ok(ways)
}

impl Land {
    pub fn grow() -> Res<Self> {
        let file = std::env::temp_dir().join("foreplay-dune-sea-8.bin");
        let n = 1024;
        let sea = Sea::default();
        let mut d = Dunes::new(n, sea.size / n as f32);
        if let Some(b) = std::fs::read(&file).ok().filter(|b| b.len() == n * n * 4) {
            d.sand = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        } else {
            let t = std::time::Instant::now();
            d = sea.grow(2);
            println!("{:.0} years of wind in {:.1} s", d.seconds() / 3.15e7, t.elapsed().as_secs_f32());
            std::fs::write(&file, d.sand.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        // half a metre a cell for the paths, and one more breath of wind, so that the air and the
        // still pockets are known
        d = d.finer();
        let w = Blow { toward: 0.0, speed: 0.45 };
        d.blow(w, d.longest_step(w));
        let camp = camp_site(&d);
        let mut ways = wear_ways(&mut d, camp)?;
        ways.iter_mut().flat_map(|w| &mut w.points).for_each(|p| *p = [p[0] - camp.x, p[1] - camp.y]);
        let n = d.side();
        let lowest = (0..n * n).map(|i| d.ground(i)).fold(f32::MAX, f32::min);
        let top = (0..n * n).max_by(|&a, &b| d.ground(a).total_cmp(&d.ground(b))).unwrap_or(0);
        let top = Vec3::new((top % n) as f32 * d.cell() - camp.x, d.ground(top), (top / n) as f32 * d.cell() - camp.y);
        println!("dunes {:.0} m high, the camp at {camp}, the great dune at {top}", top.y - lowest);
        Ok(Self { corner: [-camp.x, -camp.y], lowest, top, ways, dunes: d })
    }

    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.dunes.smooth_height(x - self.corner[0], z - self.corner[1])
    }

    /// The sharpest high brink within `reach` of a point: sand that drops steeply on its lee side.
    pub fn brink(&self, x: f32, z: f32, reach: f32) -> Vec3 {
        let (mut best, mut at) = (f32::MIN, Vec3::ZERO);
        let m = (reach / 2.0) as i32;
        for i in -m..=m {
            for j in -m..=m {
                let (x, z) = (x + i as f32 * 2.0, z + j as f32 * 2.0);
                let h = self.height(x, z);
                let score = (h - self.height(x + 14.0, z)).min(9.0) * 2.0 + (h - self.height(x - 5.0, z)).min(0.4) * 4.0 + h * 0.3;
                if score > best {
                    (best, at) = (score, Vec3::new(x, h, z));
                }
            }
        }
        at
    }

    /// Whether the sun reaches a point.
    pub fn lit(&self, x: f32, z: f32, sky: &Sky) -> bool {
        let h = self.height(x, z);
        !(1..60).any(|k| self.height(x + sky.around.cos() * 4.0 * k as f32, z + sky.around.sin() * 4.0 * k as f32) > h + 4.0 * k as f32 * sky.up.tan())
    }

    /// A stretch of path that passes the camp, for a caravan `long` metres in all, from back to front.
    pub fn passing(&self, long: f32) -> Vec<[f32; 2]> {
        let mut best = (0.0, Vec::new());
        for w in &self.ways {
            for back in [false, true] {
                let pts: Vec<_> = if back { w.points.iter().rev().copied().collect() } else { w.points.clone() };
                for from in 0..pts.len() {
                    let (mut run, mut to, mut score) = (0.0, from, 0.0);
                    while run < long && to + 1 < pts.len() {
                        let (a, b) = (pts[to], pts[to + 1]);
                        let far = b[0].hypot(b[1]);
                        if !(23.0..44.0).contains(&far) {
                            break;
                        }
                        run += (b[0] - a[0]).hypot(b[1] - a[1]);
                        score += if self.lit(b[0], b[1], &DAY) { 1.0 } else { 0.2 } * if b[0] > 0.0 { 1.0 } else { 0.6 };
                        to += 1;
                    }
                    if run >= long && score > best.0 {
                        best = (score, pts[from..=to].to_vec());
                    }
                }
            }
        }
        best.1
    }

    /// A long, high and nearly level brink to walk on towards -Z.
    pub fn ridge(&self, far: f32) -> Vec3 {
        let size = self.dunes.side() as f32 * self.dunes.cell();
        let mut best = (f32::MIN, Vec3::ZERO);
        for k in 0..256 {
            let (x, z) = (self.corner[0] + ((k % 16) as f32 + 0.5) / 16.0 * size, self.corner[1] + ((k / 16) as f32 + 0.5) / 16.0 * size);
            let c = self.brink(x, z, 32.0);
            let line = self.line(c, -far);
            let up = |p: &[f32; 2], d: f32| self.height(p[0] + d, p[1]);
            let (mut lee, mut lo, mut hi) = (0.0, f32::MAX, f32::MIN);
            for p in line.iter().step_by(4) {
                let h = up(p, 0.0);
                // it must drop on the far side and rise gently on the near one, all the way
                lee += ((h - up(p, 9.0)) / 5.0).min(1.0) + ((h - up(p, -9.0)) / 1.8).clamp(-2.0, 1.0);
                (lo, hi) = (lo.min(h), hi.max(h));
            }
            let lee = lee / (far / 4.0);
            let sideways = (line[line.len() - 1][0] - c.x).abs();
            let score = lee * 10.0 - 0.8 * (hi - lo - 3.0).max(0.0) + 0.10 * (c.y - self.lowest) - 0.05 * sideways;
            if score > best.0 {
                best = (score, c);
            }
        }
        println!("ridge: score {:.1} at {}", best.0, best.1);
        best.1
    }

    /// The brink through `from`, a point every metre for `far` metres towards +Z (or -Z).
    pub fn line(&self, from: Vec3, far: f32) -> Vec<[f32; 2]> {
        let (mut x, mut z) = (from.x, from.z);
        let mut line = vec![[x, z]];
        for _ in 0..far.abs() as usize {
            z += far.signum();
            // where the ground turns from rising to falling hard
            let f = |x: f32| self.height(x, z) - self.height(x + 5.0, z) * 0.5;
            x = (-8..=8).map(|k| x + k as f32 * 0.2).max_by(|a, b| f(*a).total_cmp(&f(*b))).unwrap_or(x);
            line.push([x, z]);
        }
        for _ in 0..4 {
            for k in 1..line.len() - 1 {
                line[k][0] = (line[k - 1][0] + 2.0 * line[k][0] + line[k + 1][0]) * 0.25;
            }
        }
        line
    }

    /// Follows a brink for `far` metres towards +Z (or -Z).
    pub fn along(&self, from: Vec3, far: f32) -> Vec3 {
        let [x, z] = self.line(from, far).pop().unwrap_or([from.x, from.z]);
        Vec3::new(x, self.height(x, z), z)
    }
}
