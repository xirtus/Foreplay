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
    pub logs: Vec<Log>,
}

/// A dead trunk that has come down over the trail and hangs in the trees there: from its foot to its broken top, and
/// where it crosses the middle of the trail.
#[derive(Clone)]
pub struct Log {
    ends: [Vec3; 2],
    thick: [f32; 2],
    pub over: Vec3,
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
        let winter = Winter { depth: num("DEPTH", 1.4), rho: 90.0, evens: 0.35, gaps: 0.0, weak: None, ..Winter::default() };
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
        let bend = num("BEND", 2.6);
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
        land.tread(&line, 0.5 * WIDE - 0.25, num("PACKED", 420.0));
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
        let logs = fallen(&land, &line);
        Self { land, line, trees, logs }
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

/// How high the underside of a trunk hangs over the middle of a trail. Their crowns pass at 1.32 m at most, as measured on
/// our own skiers.
const HANGS: f32 = 1.52;

fn fallen(land: &Mountain, line: &[Vec3]) -> Vec<Log> {
    let mut long = 0.0;
    let mut wants = vec![num("LOG", 24.0), 47.0, 78.0];
    let mut logs = vec![];
    for i in 1..line.len() - 1 {
        long += (line[i] - line[i - 1]).with_y(0.0).length();
        if wants.first().is_none_or(|w| long < *w) {
            continue;
        }
        wants.remove(0);
        // Where the trail goes straight for a while: nobody ducks in the middle of a bend.
        let bends = |i: usize| {
            let way = |i: usize| (line[(i + 1).min(line.len() - 1)] - line[i - 1]).with_y(0.0).normalize_or(Vec3::Z);
            (i.saturating_sub(5).max(1)..(i + 4).min(line.len() - 1)).map(|j| way(j).angle_between(way(i))).fold(0.0, f32::max)
        };
        let i = (i..(i + 12).min(line.len() - 6)).min_by(|a, b| bends(*a).total_cmp(&bends(*b))).unwrap_or(i);
        let k = logs.len() as f32;
        let on = (line[i + 1] - line[i - 1]).with_y(0.0).normalize_or(Vec3::Z);
        let across = (Vec3::Y.cross(on) + on * (0.7 * dice(k, 1.0) - 0.35)).normalize() * if logs.len() % 2 == 0 { 1.0 } else { -1.0 };
        let top = |p: Vec3| foreplay_snow::cover::Land::column(land, p.x, p.z).top();
        let thick = [0.17 + 0.05 * dice(k, 2.0), 0.07];
        // Leaning 14 to 22 degrees; its foot is where that line meets the snow.
        let rise = 0.25 + 0.15 * dice(k, 3.0);
        let mid = line[i].with_y(top(line[i]) + HANGS + 0.15);
        let mut foot = 1.5;
        while foot < 9.0 && mid.y - rise * foot > top(mid - across * foot) - 0.25 {
            foot += 0.1;
        }
        eprintln!("a trunk over the trail {:.0} m down, {:.0} degrees of bend there", long, bends(i).to_degrees());
        logs.push(Log { ends: [mid - across * foot - Vec3::Y * rise * foot, mid + across * 6.5 + Vec3::Y * rise * 6.5], thick, over: line[i] });
    }
    logs
}

/// The trunk with what is left of its boughs, and the snow that lies along it.
pub fn log(s: &mut crate::set::Set, l: &Log) {
    use crate::photo::Stuff;
    let noise = |p: Vec3| crate::noise(p);
    let way = l.ends[1] - l.ends[0];
    let long = way.length();
    let on = way / long;
    let side = on.cross(Vec3::Y).normalize_or(Vec3::X);
    let up = side.cross(on);
    // It is not quite straight.
    let at = |u: f32| l.ends[0] + way * u + (side * (noise(Vec3::new(u * 2.3, 1.0, l.ends[0].x)) - 0.5) + up * (noise(Vec3::new(u * 2.0, 4.0, l.ends[0].z)) - 0.5)) * 0.22 * (u * std::f32::consts::PI).sin();
    let thick = |u: f32| l.thick[0] + (l.thick[1] - l.thick[0]) * u;
    let mut tube = |from: Vec3, to: Vec3, r: [f32; 2], bend: Option<&dyn Fn(f32) -> Vec3>, rings: usize, round: usize, bark: f32| {
        let axis = (to - from).normalize();
        let a = axis.any_orthonormal_vector();
        let b = axis.cross(a);
        let (mut p, mut deep) = (vec![], vec![]);
        for i in 0..=rings {
            let u = i as f32 / rings as f32;
            let mid = bend.map_or(from.lerp(to, u), |f| f(u));
            // Its end is broken off, not cut.
            for k in 0..round {
                let (sin, cos) = (k as f32 / round as f32 * std::f32::consts::TAU).sin_cos();
                let out = a * cos + b * sin;
                let q = mid + out * r[0];
                // Bark lies in long plates with cracks between, bare wood has fine cracks along the grain.
                let long = (q - from).dot(axis);
                let grain = |fine: f32, along: f32| noise(out * fine + axis * long * along + from);
                let holds = crate::sheets::smooth(0.44, 0.50, noise(q * 2.7));
                let crack = |v: f32, wide: f32| 1.0 - crate::sheets::smooth(0.0, wide, (v - 0.5).abs());
                let plates = -0.10 * crack(grain(4.2, 3.2), 0.05) - 0.05 * crack(grain(9.0, 7.0), 0.05) + 0.05 * (grain(16.0, 22.0) - 0.5);
                let bare = -0.09 * crack(grain(5.0, 0.9), 0.022) - 0.03 * crack(grain(13.0, 1.6), 0.04) + 0.03 * (grain(30.0, 2.5) - 0.5);
                let skin = if bark > 0.13 { bare + (0.075 + plates - bare) * holds } else { 0.0 };
                let rough = skin + bark * ((noise(q * 9.0) - 0.5) * 0.5 + (noise(q * 31.0) - 0.5) * 0.45 + (noise(q * 90.0) - 0.5) * 0.2);
                let end = if i == rings { axis * (noise(out * 6.0 + from) * 2.5 * r[1]) } else { Vec3::ZERO };
                deep.push(if bark > 0.13 { (skin - 0.075 * holds).min(0.0) } else { 0.0 });
                p.push(mid + out * ((r[0] + (r[1] - r[0]) * u) * (1.0 + rough)) + end);
            }
        }
        let last = p.len() as u32;
        p.push(bend.map_or(to, |f| f(1.0)));
        deep.push(0.0);
        let mut tris = vec![];
        let n = round as u32;
        for i in 0..rings as u32 {
            for k in 0..n {
                let (q, w) = (i * n + k, i * n + (k + 1) % n);
                tris.extend([[q, w, q + n], [w, w + n, q + n]]);
            }
        }
        tris.extend((0..n).map(|k| [rings as u32 * n + k, rings as u32 * n + (k + 1) % n, last]));
        let normals = foreplay_drape::trim::normals(&p, &tris);
        let c: Vec<Vec3> = p.iter().zip(&normals).zip(&deep).map(|((q, n), deep)| {
            // Grey dead wood, brown where bark still holds; rime on what looks up.
            let holds = crate::sheets::smooth(0.44, 0.50, noise(*q * 2.7));
            let wood = Vec3::new(0.27, 0.245, 0.215).lerp(Vec3::new(0.135, 0.090, 0.062), holds) * (0.6 + 0.8 * noise(*q * 24.0)) * (1.0 + deep * 8.0).clamp(0.25, 1.0);
            wood.lerp(Vec3::new(0.80, 0.84, 0.90), (0.5 * (n.y - 0.2) * noise(*q * 14.0) * 2.0).clamp(0.0, 0.75))
        }).collect();
        s.scene.add(&p, &normals, &c, tris.into_iter(), |_| Stuff::Solid { rough: 0.95, coat: 0.05 });
    };
    tube(l.ends[0], l.ends[1], l.thick, Some(&at), 1000, 150, 0.16);
    // Broken stubs stand off it all round, none where heads go by.
    for k in 0..26 {
        let d = |q: f32| dice(k as f32 * 1.3 + l.ends[0].z, q);
        let u = 0.06 + 0.92 * d(1.0);
        let from = at(u);
        let turn = d(2.0) * std::f32::consts::TAU;
        let out = (up * turn.cos() + side * turn.sin() + on * 0.45).normalize();
        if out.y < 0.1 && (from - l.over).with_y(0.0).length() < 1.6 {
            continue;
        }
        let long = 0.10 + 0.75 * d(3.0) * d(4.0);
        tube(from + out * thick(u) * 0.6, from + out * (thick(u) + long) - Vec3::Y * 0.12 * long, [0.012 + 0.014 * d(5.0), 0.005], None, 8, 9, 0.12);
    }
    // Snow lies along the top in one long pillow, broken where it has slid off.
    let (rings, across) = (420usize, 15usize);
    let (mut p, mut c) = (vec![], vec![]);
    for i in 0..=rings {
        let u = 0.03 + 0.95 * i as f32 / rings as f32;
        let (mid, r) = (at(u), thick(u));
        let q = mid * 1.6;
        let lies = crate::sheets::smooth(0.30, 0.46, noise(q + 5.0));
        let high = lies * (0.09 + 0.13 * noise(mid * 2.9 + 2.0)) * (r / 0.15).sqrt();
        let wide = r * (0.80 + 0.35 * noise(mid * 3.7));
        for k in 0..=across {
            let w = k as f32 / across as f32 * 2.0 - 1.0;
            let bulge = (1.0 - w.abs().powf(2.6)).max(0.0).sqrt();
            let lie = (r * r - (w * wide * 0.92).powi(2)).max(0.0).sqrt() * 0.96;
            let bump = 0.012 * (noise(mid * 13.0 + side * w) - 0.5);
            p.push(mid + side * (w * wide * (1.0 + 0.12 * bulge)) + Vec3::Y * (lie + (high + bump) * bulge - 0.02 * (1.0 - lies)));
            c.push(Vec3::new(0.13, 0.25, 1.0));
        }
    }
    let n = across as u32 + 1;
    let tris: Vec<[u32; 3]> = (0..rings as u32).flat_map(|i| (0..across as u32).flat_map(move |k| { let q = i * n + k; [[q, q + 1, q + n], [q + 1, q + n + 1, q + n]] })).collect();
    let mut normals = foreplay_drape::trim::normals(&p, &tris);
    let flip = normals.iter().map(|n| n.y).sum::<f32>() < 0.0;
    normals.iter_mut().for_each(|n| if flip { *n = -*n });
    s.scene.add(&p, &normals, &c, tris.into_iter(), |_| Stuff::Snow { groomed: 0.0 });
}
