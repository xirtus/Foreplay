// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A bike trail in winter: TerrainForge cuts it into a steep mountain, with bends, banked turns, rollers and jumps, snow
//! lies on it that others have ridden down, and firs crowd in from both sides.
//!
//! Measured in a reference clip of such a trail, against a skier 1.78 m tall: 2.0 to 3.7 m from bough to bough, trunks 1.5
//! to 3 m apart beside it, slopes of 25 to 32 degrees.

use crate::num;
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
        let trees = crowd(&land, &line, Vec2::new(middle.x, middle.z));
        Self { land, line, trees }
    }
}

/// Trees as close to a trail as they stand there: at its very edge small stunted firs, whose boughs reach in, tall trunks
/// right behind them, and then the forest.
fn crowd(land: &Mountain, line: &[Vec3], middle: Vec2) -> Vec<Tree> {
    let off = |p: Vec3| line.iter().map(|q| (*q - p).with_y(0.0).length()).fold(f32::INFINITY, f32::min);
    let mut trees: Vec<Tree> = vec![];
    // How far from the bough's edge, how far apart along it, and how big, each from and to.
    let rows = [([0.15, 0.6], 1.5, [0.07, 0.15]), ([1.1, 2.4], 1.9, [0.22, 0.62]), ([2.6, 4.6], 2.0, [0.15, 0.75])];
    for (k, (beyond, apart, size)) in rows.into_iter().enumerate() {
        for side in [-1.0f32, 1.0] {
            let mut along = 0.0;
            for i in 1..line.len() - 1 {
                along += (line[i] - line[i - 1]).with_y(0.0).length();
                if along < apart {
                    continue;
                }
                let d = |s: f32| dice(i as f32 * 1.7 + 31.0 * k as f32, s + 5.0 * side);
                along = -0.7 * apart * d(1.0);
                let on = (line[i + 1] - line[i - 1]).with_y(0.0).normalize_or(Vec3::Z);
                let p = line[i] + Vec3::Y.cross(on) * side * (0.5 * WIDE + beyond[0] + (beyond[1] - beyond[0]) * d(2.0));
                // On the inside of a bend the other row may be there already, or the trail itself.
                if off(p) < 0.5 * WIDE + 0.8 * beyond[0] || trees.iter().any(|t| (t.at - p).with_y(0.0).length() < 0.9) {
                    continue;
                }
                let size = size[0] + (size[1] - size[0]) * d(3.0).powf(1.4);
                trees.push(Tree { at: p.with_y(foreplay_snow::cover::Land::column(land, p.x, p.z).bed), size, kind: (d(4.0) * 1000.0) as u32 });
            }
        }
    }
    let near = trees.len();
    trees.extend(land.forest(line, 0.5 * WIDE + 5.0, middle, 95.0, num("GAP_M", 2.4)));
    eprintln!("{near} trees along the trail, {} behind", trees.len() - near);
    trees
}
