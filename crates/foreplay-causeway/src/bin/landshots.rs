// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pictures of a gravel road and a BMX trail on hills that TerrainForge formed together with
//! them: `landshots DIR [--only NAME] [--size 1920x1080] [--samples 2] [--ground 2048]
//! [--at ROUTE:METRES,...] [--path NUMBER:METRES[:EYE HEIGHT],...] [--list]`.
use bevy_math::Vec2;
use foreplay_causeway::pieces::{Litter, Things, scatter, scatter_land};
use foreplay_causeway::render::{Renderer, View};
use foreplay_causeway::land::{Trail, Tread};
use foreplay_causeway::{Way, Build, Land, Lie, Road};
use foreplay_ir::road::{BmxTrailProfile, RoadMaterial, RoadSpec};
use foreplay_terrain::HeightField;
use foreplay_terrain::landform::{BedrockConfig, CarveConfig, LandRoute, RouteCarveConfig, RouteCarveOutput, PathNetwork, carve_with_routes};
use foreplay_terrain::noise::{NoiseConfig, fbm_2d};
use std::error::Error;
use std::sync::Arc;
use std::time::Instant;

/// 160 m of hills with a gravel road (route 0) and a trail with rollers and berms (route 1).
fn hills() -> Result<RouteCarveOutput, Box<dyn Error>> {
    let (n, size) = (2048u32, 160.0f32);
    let mut g = HeightField::new(n, n, Vec2::splat(-size / 2.0), size / (n - 1) as f32)?;
    let f = |p: Vec2, seed, period: f32, octaves, amplitude| fbm_2d(p, &NoiseConfig { seed, frequency: 1.0 / period, octaves, amplitude, ..Default::default() });
    for z in 0..n {
        for x in 0..n {
            let p = g.cell_world_pos(x, z);
            g.set(x, z, 60.0 + 0.10 * p.y + f(p, 5, 75.0, 5, 24.0) + f(p, 9, 14.0, 4, 1.2) + f(p, 11, 2.6, 3, 0.12));
        }
    }
    let pins = |v: &[[f32; 2]]| v.iter().map(|p| [p[0], 0.0, p[1]]).collect::<Vec<_>>();
    let carve = CarveConfig {
        bedrock: BedrockConfig { seed: 77, formation_m: 7.0, dip_deg: 6.0, hard_angle_deg: 68.0, soft_angle_deg: 34.0, ..Default::default() },
        channel_area_m2: 5_000.0,
        headward_reach_m: 500.0,
        outlet_drop_m: 5.0,
        ..Default::default()
    };
    let road = LandRoute { spec: RoadSpec { points_m: pins(&[[-79.9, -30.0], [-58.0, -8.0], [-36.0, -22.0], [-14.0, 8.0], [10.0, -8.0], [34.0, 10.0], [56.0, -12.0], [79.9, -14.0]]), half_width_m: 2.2, ..Default::default() }, follow_land: true, max_grade: 0.18, rough: 0.9, ..Default::default() };
    let bmx = BmxTrailProfile { spacing_m: 9.0, roller_height_m: 0.65, dip_depth_m: 0.25, berm_height_m: 0.6 };
    let trail = LandRoute {
        spec: RoadSpec { points_m: pins(&[[-79.9, 60.0], [-10.0, 34.0], [40.0, 48.0], [79.9, 22.0]]), half_width_m: 1.2, material: RoadMaterial::Dirt, bmx: Some(bmx), ..Default::default() },
        follow_land: true,
        max_grade: 0.2,
        ..Default::default()
    };
    Ok(carve_with_routes(&g, &RouteCarveConfig { carve, routes: vec![road, trail], paths: Some(PathNetwork { spacing_m: 55.0, ..Default::default() }), ..Default::default() })?)
}

/// From `s` m along small path `k`, `up` m above the ground, looking on along it.
fn along(formed: &RouteCarveOutput, k: usize, s: f32, up: f32, like: View) -> View {
    let way = formed.paths[k].stations.iter().map(|s| Way { x: s.center.x, z: s.center.z, half: s.half_width_m }).collect();
    let trail = Trail { tread: Tread::Bike, way, rides: Vec::new() };
    let (eye, to) = (trail.spot(s), trail.spot(s + 3.0 + 3.0 * up));
    View { eye: [eye[0], up, eye[1]], target: [to[0], 0.2, to[1]], fov: 50.0, abroad: true, ..like }
}

struct Shot {
    name: String,
    route: usize,
    /// Deepest puddle (m); 0 is a dry day.
    rain: f32,
    view: View,
}

fn shots(formed: &RouteCarveOutput) -> Vec<Shot> {
    let path = |name: &str, k, s, up, like| Shot { name: name.into(), route: 0, rain: 0.0, view: along(formed, k, s, up, like) };
    let v = View { texel: 0.000_6, blur: 0.0015, exposure: 0.44, haze: 0.0022, sun: [0.55, 0.50, -0.45], ..View::default() };
    let wet = View { wet: true, clouds: 0.55, sun_strength: 3.4, sky_colour: [0.50, 0.56, 0.64], exposure: 0.54, haze: 0.004, ..v };
    let at = |eye: [f32; 3], target: [f32; 3], fov: f32, v: View| View { eye, target, fov, ..v };
    vec![
        Shot { name: "land-gravel".into(), route: 0, rain: 0.0, view: at([-0.4, 1.45, 34.0], [0.3, 0.3, 44.0], 48.0, v) },
        Shot { name: "land-cut".into(), route: 0, rain: 0.0, view: at([-1.2, 1.3, 64.0], [1.6, 0.7, 72.0], 48.0, v) },
        Shot { name: "trail-ridge".into(), route: 1, rain: 0.0, view: at([-0.2, 1.4, 84.0], [0.1, 0.3, 93.0], 50.0, v) },
        Shot { name: "land-wet".into(), route: 0, rain: 0.09, view: at([-0.6, 1.2, 28.0], [0.2, 0.0, 36.0], 48.0, wet) },
        Shot { name: "trail-climb".into(), route: 1, rain: 0.0, view: at([-0.2, 1.4, 122.0], [0.1, 0.3, 131.0], 50.0, v) },
        Shot { name: "trail-berm".into(), route: 1, rain: 0.0, view: at([0.2, 1.3, 144.0], [0.0, 0.3, 152.0], 50.0, v) },
        path("bike-trail", 28, 20.0, 1.5, v),
        path("bike-ledge", 49, 20.0, 1.4, v),
        path("animal-path", 148, 6.0, 1.6, v),
        path("trails-above", 49, 40.0, 7.0, v),
    ]
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let after = |key: &str| args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).cloned();
    let dir = args.first().filter(|a| !a.starts_with("--")).cloned().unwrap_or_else(|| "landshots".into());
    std::fs::create_dir_all(&dir)?;
    let only = after("--only");
    let t = Instant::now();
    let formed = hills()?;
    println!("hills with two routes after {:.1?}", t.elapsed());
    let mut things = Things::grow(7);
    if args.iter().any(|a| a == "--list") {
        for (k, p) in formed.paths.iter().enumerate() {
            let s = p.stations[p.stations.len() / 2];
            println!("{k}: {:?} {:.0} m, {} jumps, wear {:.2}, grade {:.2}, middle {:.0} {:.0}", p.kind, p.length_m, p.jumps.len(), s.wear, s.grade, s.center.x, s.center.z);
        }
        return Ok(());
    }
    let mut kept: Option<(usize, Road, Land)> = None;
    let mut all = shots(&formed);
    // any other place: `--at 1:84,1:100` looks along route 1 from 84 m and from 100 m
    if let Some(places) = after("--at") {
        let like = all.remove(0).view;
        all.clear();
        for p in places.split(',') {
            let (r, s) = p.split_once(':').ok_or("--at ROUTE:METRES")?;
            let (route, s): (usize, f32) = (r.parse()?, s.parse()?);
            all.push(Shot { name: format!("at-{route}-{s}"), route, rain: 0.0, view: View { eye: [-0.2, 1.4, s], target: [0.1, 0.3, s + 9.0], fov: 50.0, ..like } });
        }
    }
    // along a small path, from its own middle
    if let Some(places) = after("--path") {
        let like = shots(&formed).remove(0).view;
        all.clear();
        for p in places.split(',') {
            let v: Vec<f32> = p.split(':').map(str::parse).collect::<Result<_, _>>()?;
            let (&[k, s], up) = (v.get(..2).and_then(|v| v.try_into().ok()).ok_or("--path NUMBER:METRES")?, v.get(2).copied().unwrap_or(1.4));
            all.push(Shot { name: format!("path-{k}-{s}"), route: 0, rain: 0.0, view: along(&formed, k as usize, s, up, like) });
        }
    }
    if args.iter().any(|a| a == "--rides") {
        for (k, p) in formed.paths.iter().enumerate().filter(|(_, p)| p.kind == foreplay_terrain::landform::PathKind::Bike) {
            use foreplay_terrain::landform::tyres::{EVERY_M, Rider, ride};
            let r = ride(p, Rider::number(0, 1));
            let most = |of: fn(&foreplay_terrain::landform::Tyres) -> f32| (0..r.len()).max_by(|&a, &b| of(&r[a]).total_cmp(&of(&r[b]))).unwrap_or(0) as f32 * EVERY_M;
            println!("path {k}: {:.0} m, hardest braking at {:.0}, longest skid at {:.0}, lips at {:.0?}, landings at {:.0?}", p.length_m, most(|t| t.brake), most(|t| t.skid), p.jumps.iter().map(|j| j.lip_m).collect::<Vec<_>>(), p.jumps.iter().map(|j| j.knuckle_m).collect::<Vec<_>>());
        }
        return Ok(());
    }
    for mut s in all {
        if only.as_ref().is_some_and(|o| !o.split(',').any(|o| o == s.name)) {
            continue;
        }
        let t = Instant::now();
        let (route, road, dry) = match kept.take() {
            Some(k) if k.0 == s.route => k,
            _ => {
                let half = formed.routes[s.route].stations[0].half_width_m * if s.route == 0 { 1.0 } else { 0.5 };
                let land = Land::formed(&formed, s.route, half + 0.1);
                let build = if s.route == 0 { Build::gravel_on_land(half, 4) } else { Build::trail_on_land(half, 4) };
                (s.route, Road::new(build), land)
            }
        };
        if let Some((w, h)) = after("--size").as_deref().and_then(|a| a.split_once('x')) {
            (s.view.width, s.view.height) = (w.parse()?, h.parse()?);
        }
        if let Some(n) = after("--samples") {
            s.view.samples = n.parse()?;
        }
        if let Some(n) = after("--ground") {
            let n: u32 = n.parse()?;
            s.view.texel *= s.view.ground as f32 / n as f32;
            s.view.ground = n;
        }
        let mut land = dry.clone();
        let mut laid = road.clone();
        if s.rain > 0.0 {
            land.rain(s.rain);
            laid.rain(0.012);
        }
        // far from the road this is where the road comes closest
        let from = if s.view.abroad { land.plot(s.view.eye[0], s.view.eye[2]).s } else { s.view.eye[2] };
        let half = road.build.half;
        // stones on the road, in its own frame
        let (mut stones, _) = scatter(&laid, &things, &Litter { span: [from - 1.0, from + 26.0], leaves: 0.0, grass: 0.0, tall: 0.0, seed: 3 });
        stones.retain(|i| {
            let [x, z] = land.spot(i.m[0][3], i.m[2][3]);
            i.m[0][3].abs() < half + 0.2 && land.plot(x, z).wheel.abs() > 0.12
        });
        let on = |p: [f32; 3]| if s.view.abroad { [p[0], p[2]] } else { land.spot(p[0], p[2]) };
        let (eye, to) = (on(s.view.eye), on(s.view.target));
        let look = [to[0] - eye[0], to[1] - eye[1]];
        let cook = Instant::now();
        // `--no-rocks` for a quick look: bare rock is most of the wait
        if !args.iter().any(|a| a == "--no-rocks") {
            things.lay_open(&land, eye, look);
        }
        let faces: usize = things.banks.clone().map(|i| things.all[i as usize].lods[0].indices.len() / 3).sum();
        println!("{} pieces of bare rock, {faces} triangles, in {:.1?}", things.banks.len(), cook.elapsed());
        let mut card = Renderer::new(&things)?;
        let (mut solid, mut thin) = scatter_land(&land, &things, eye, look, &Litter { span: [0.0, half + 0.1], leaves: 0.5, grass: 1.0, tall: 0.38, seed: 5 });
        let land = Arc::new(land);
        let loaded = card.load_on(&laid, Some(land.clone()));
        solid.extend(loaded.settle(&Lie::FLAT, &stones));
        if s.rain > 0.0 {
            solid.iter_mut().for_each(|i| i.sat = 0.85);
            thin.iter_mut().for_each(|i| i.sat = 0.45);
        }
        let built = t.elapsed();
        let t = Instant::now();
        let rgba = card.draw_placed(&loaded, &solid, &thin, &[], &s.view)?;
        let file = format!("{dir}/{}.png", s.name);
        let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        image::save_buffer(&file, &rgb, s.view.width, s.view.height, image::ColorType::Rgb8)?;
        println!("{file}: laid {built:.1?}, picture {:.1?}, {} stones, {} thin", t.elapsed(), solid.len(), thin.len());
        kept = Some((route, road, dry));
    }
    Ok(())
}
