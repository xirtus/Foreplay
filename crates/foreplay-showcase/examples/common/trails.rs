// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A bike trail in winter: TerrainForge cuts it into a steep mountain, with bends, banked turns, rollers and jumps, snow
//! lies on it that others have ridden down, and firs crowd in from both sides.
//!
//! Measured in a reference clip of such a trail, against a skier 1.78 m tall: 2.0 to 3.7 m from bough to bough, trunks 1.5
//! to 3 m apart beside it, slopes of 25 to 32 degrees.

use crate::{num, smooth};
use bevy_math::{Vec2, Vec3};
use foreplay_ir::road::{BmxTrailProfile, RoadMaterial, RoadSpec};
use foreplay_powder::mountain::{Mountain, Tree, Winter};
use foreplay_terrain::landform::{JumpLine, LandRoute, MapConfig, MapPlace};

pub struct Trail {
    pub land: Mountain,
    /// Its middle, a point every metre, and how it turns there.
    pub line: Vec<Vec3>,
    pub trees: Vec<Tree>,
}

/// Bough to bough, metres.
const WIDE: f32 = 2.7;
/// Width of a crown at its foot for its height, and how high a tree of size 1 is (`foreplay_flora::species`).
const CROWN: f32 = 0.19;
const HIGH: f32 = 30.0;

fn dice(k: f32, s: f32) -> f32 {
    ((k * 127.1 + s * 311.7).sin() * 43_758.547).rem_euclid(1.0)
}

impl Trail {
    pub fn grow() -> Self {
        let (n, size) = (1024u32, num("SIZE", 230.0));
        let cell = size / (n - 1) as f32;
        let config = MapConfig { seed: num("SEED", 5.0) as u64, size_m: size, cells: n, roads: 0, ..MapConfig::new(MapPlace::Alpine) };
        let winter = Winter { depth: num("DEPTH", 0.95), rho: 90.0, evens: 0.35, gaps: 0.0, weak: None, ..Winter::default() };
        // The side of a mountain, down along Z: pitches and benches, hollows and backs. TerrainForge cuts its rock out of it.
        let mut side = foreplay_terrain::HeightField::new(n, n, Vec2::ZERO, cell).expect("a grid");
        let seed = num("SEED", 5.0);
        let wave = |x: f32, z: f32, s: f32| crate::noise(Vec3::new(x, s + 3.7 * seed, z)) - 0.5;
        for i in 0..n {
            let x = i as f32 * cell;
            let mut h = 200.0 + 14.0 * wave(x / 40.0, 0.0, 1.0);
            for j in 0..n {
                let z = j as f32 * cell;
                let degrees = num("DEGREES", 28.0) + 22.0 * wave(x / 50.0, z / 24.0, 5.0) + 14.0 * wave(x / 21.0, z / 9.0, 9.0);
                h -= degrees.to_radians().tan() * cell;
                side.data[(j * n + i) as usize] = h + 7.0 * wave(x / 17.0, z / 30.0, 13.0);
            }
        }
        let laid = |config: &MapConfig| {
            let map = config.grow_on(&side).expect("a mountain");
            (Mountain::new(map.height_field().data.clone(), n as usize, cell, Vec2::ZERO, winter), map)
        };
        // First the mountain alone, to see where it is steep enough; then again with a trail down there.
        let (bare, _) = laid(&config);
        let way = bare.best(num("LONG", 130.0), num("STEEP", 0.50));
        assert!(way.len() > 10, "nowhere to go down");
        let bend = num("BEND", 3.2);
        let pins: Vec<[f32; 3]> = (0..way.len()).step_by(5).enumerate().map(|(k, i)| {
            let on = (way[(i + 2).min(way.len() - 1)] - way[i.saturating_sub(2)]).with_y(0.0).normalize_or(Vec3::Z);
            let side = if k % 2 == 0 { 1.0 } else { -1.0 } * bend * (0.45 + 0.75 * dice(k as f32, 1.0));
            let p = way[i] + Vec3::Y.cross(on) * side;
            [p.x, 0.0, p.z]
        }).collect();
        let trail = LandRoute {
            spec: RoadSpec { points_m: pins, material: RoadMaterial::Dirt, half_width_m: 1.1, shoulder_m: 0.4, apron_m: 2.0, bmx: Some(BmxTrailProfile::default()), ..RoadSpec::default() },
            follow_land: false,
            max_grade: 0.75,
            jumps: Some(JumpLine { count: num("JUMPS", 3.0) as u32, lip_height_m: num("LIP", 0.8), takeoff_deg: 24.0, speed_mps: 7.5, gaps: false, run_in_m: 6.0 }),
            ..LandRoute::default()
        };
        let (mut land, map) = laid(&MapConfig { routes: vec![trail], ..config });
        let made = &map.land.routes[0];
        eprintln!("a trail of {:.0} m, jumps {:?}", made.length_m, made.jumps.iter().map(|j| (j.lip_m, j.end_m, j.lip_height_m)).collect::<Vec<_>>());
        let mut line: Vec<Vec3> = made.stations.iter().map(|s| s.center).collect();
        land.tread(&line, 0.5 * WIDE - 0.25, num("PACKED", 330.0));
        let start = line[0];
        land.shift(-start);
        for p in &mut line {
            *p -= start;
            p.y = foreplay_snow::cover::Land::column(&land, p.x, p.z).top();
        }
        let falls: Vec<f32> = line.windows(11).step_by(10).map(|w| (w[0].y - w[10].y) / 10.0).collect();
        eprintln!("falls {falls:.2?}");
        let middle = line[line.len() / 2];
        let mut trees = land.forest(&line, 0.5 * WIDE + 0.25, Vec2::new(middle.x, middle.z), 95.0, num("GAP_M", 1.75));
        let off = |p: Vec3| line.iter().map(|q| (*q - p).with_y(0.0).length()).fold(f32::INFINITY, f32::min);
        for t in &mut trees {
            // A tree there is as big as the room others and the riders leave it: small ones at the edge, whose
            // boughs reach in, and tall trunks behind them.
            let room = off(t.at) - 0.5 * WIDE;
            let most = (room + 0.45) / (CROWN * HIGH);
            let own = 0.09 + 0.10 * dice(t.at.x, t.at.z);
            let tall = smooth(2.5, 5.0, room) * f32::from(u8::from(dice(t.at.z, t.at.x) > 0.55));
            t.size = (own + (t.size * 0.62 - own).max(0.0) * tall).min(most.max(0.075));
        }
        Self { land, line, trees }
    }
}
