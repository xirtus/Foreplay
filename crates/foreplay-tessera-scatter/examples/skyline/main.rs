// SPDX-License-Identifier: MPL-2.0
//! Draws the skyline set: the Chrysler Building in its Manhattan blocks and the Guggenheim on
//! Fifth Avenue, built piece by piece.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example skyline -- [--view chrysler|chrysler_crown|chrysler_street|empire|empire_top|empire_street|seagram|seagram_plaza|transamerica|transamerica_street|sfmoma|sfmoma_drum|sfmoma_screen|rockefeller|rockefeller_side|rockefeller_roofs|rockefeller_entrance|rockefeller_frame|rockefeller_frame_close|rockefeller_fall|rockefeller_rubble|rockefeller_rubble_close|rockefeller_steel|guggenheim|guggenheim_inside|all]
//!  [--size WxH] [--samples S] [--out DIR]`
//!
//! `rockefeller_fall` draws the demolition that `foreplay-hometown`'s example `demolition --id
//! 30_rockefeller_plaza --out DIR` wrote into the same DIR, one picture a frame; `rockefeller_rubble`
//! draws its last frame from close by.

mod city;
mod ruin;
#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[allow(dead_code)]
#[path = "../townhouse/render.rs"]
mod render;

use std::time::Instant;

use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_model::BuildingModel;
use foreplay_polyamour::skyline_chrysler::{ChryslerSpec, chrysler};
use foreplay_polyamour::skyline_empire::{EmpireSpec, empire};
use foreplay_polyamour::skyline_guggenheim::{GuggenheimSpec, guggenheim};
use foreplay_polyamour::skyline_rockefeller::{RockefellerSpec, rockefeller};
use foreplay_polyamour::skyline_seagram::{SeagramSpec, seagram};
use foreplay_polyamour::skyline_sfmoma::{SfmomaSpec, sfmoma};
use foreplay_polyamour::skyline_transamerica::{TransamericaSpec, transamerica};
use foreplay_tessera_scatter::{ScatterInstance, ScatterPrototype};
use house::Scene;
use render::{Options, Quality, Renderer, Res, Sun, View, look};

fn load(s: &mut Scene, m: &BuildingModel, name: &str, t: Instant) {
    println!("{name}: {} pieces, {} shapes, {} triangles at full detail, built in {:.2} s", m.pieces.len(), m.shapes.len(), m.triangles(0), t.elapsed().as_secs_f32());
    s.model(m, city::material);
}

fn paint(s: &Scene, views: &[(View, [f32; 3])], opt: &Options) -> Res<()> {
    let mut r = Renderer::new(&s.protos, &s.instances, &[], include_str!("material.wgsl"), Quality::still(opt.size, opt.samples))?;
    r.day = 1.0;
    for (v, dir) in views {
        let n = dir.iter().map(|x| x * x).sum::<f32>().sqrt();
        let sun = Sun { dir: dir.map(|x| x / n), color: [6.2, 5.15, 3.95], ..Default::default() };
        // clear air over the city: far views fade slowly, street views a little more
        r.distance_haze(if v.reach >= 400.0 { 0.00032 } else { 0.0009 });
        let (img, [shadow, ms]) = r.frame(v, &sun, &[[0.0, 0.00022, 0.0, 0.0]], &s.instances, |_| true)?;
        img.save(opt.out.join(format!("{}.png", v.name)))?;
        println!("{}: {} pieces in the scene; shadow maps {shadow:.0} ms, picture {ms:.0} ms", v.name, s.instances.len());
    }
    Ok(())
}

/// Draws a recorded fall of the first `pieces` instances: `poses.bin` as described in
/// `foreplay_hometown::record`. Pictures that are there already are skipped.
/// With `last` only the final frame is drawn, from every view.
fn fall(s: &mut Scene, pieces: usize, views: &[View], last: bool, dir: [f32; 3], opt: &Options) -> Res<()> {
    use std::io::Read;
    let start = |s: &Scene, shader: &str| -> Res<Renderer> {
        let mut r = Renderer::new(&s.protos, &s.instances, &[], shader, Quality::still(opt.size, opt.samples))?;
        r.day = 1.0;
        r.distance_haze(0.00032);
        Ok(r)
    };
    let mut r = if last { None } else { Some(start(s, include_str!("material.wgsl"))?) };
    let n = dir.iter().map(|x| x * x).sum::<f32>().sqrt();
    let sun = Sun { dir: dir.map(|x| x / n), color: [6.2, 5.15, 3.95], ..Default::default() };
    let stood: Vec<_> = s.instances[..pieces].iter().map(|i| i.m).collect();
    let mut file = std::io::BufReader::new(std::fs::File::open(opt.out.join("poses.bin"))?);
    let mut bytes = vec![0u8; pieces * 48];
    let mut k = 0;
    let frames = file.get_ref().metadata()?.len() as usize / bytes.len().max(1);
    while file.read_exact(&mut bytes).is_ok() {
        let named = |v: &View| opt.out.join(if last { format!("{}.png", v.name) } else { format!("fall-{k:04}.png") });
        let to: Vec<_> = views.iter().map(named).collect();
        k += 1;
        if if last { k < frames } else { to.iter().all(|t| t.exists()) } {
            continue;
        }
        for (i, b) in bytes.chunks_exact(48).enumerate() {
            let a: Vec<f32> = b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
            let m = &stood[i];
            for row in 0..3 {
                for c in 0..4 {
                    s.instances[i].m[row][c] = (0..3).map(|j| a[row * 4 + j] * m[j][c]).sum::<f32>() + if c == 3 { a[row * 4 + 3] } else { 0.0 };
                }
            }
        }
        if last {
            // drawn once and from close by: every fallen piece gets the marks of the fire
            let kept = std::mem::take(&mut s.instances);
            s.instances = ruin::wreck(s, &kept, pieces, &stood);
            if views.iter().all(|v| v.name == "rockefeller_steel") {
                // the diggers have lifted the loose blocks off a bowl round the steel
                let Scene { protos, instances, .. } = s;
                instances.retain(|p| {
                    let d = (p.m[0][3] - 30.0).hypot(p.m[2][3]);
                    let loose = matches!(protos[p.proto as usize].material, city::mat::CONCRETE | city::mat::LIMESTONE | city::mat::GRANITE | city::mat::BRICK);
                    !(loose && d < 26.0 && p.m[1][3] > 7.0 + 0.016 * d * d)
                });
            }
            let ash = include_str!("material.wgsl").replace("const RUIN: f32 = 0.0;", "const RUIN: f32 = 1.0;");
            r = Some(start(s, &ash)?);
        }
        let Some(r) = &mut r else { continue };
        if !last {
            r.instances(0, &s.instances[..pieces])?;
        }
        for (v, to) in views.iter().zip(&to) {
            let (img, ms) = r.frame(v, &sun, &[[0.0, 0.00022, 0.0, 0.0]], &s.instances, |_| true)?;
            img.save(to)?;
            println!("{}: {ms:.0?} ms", to.display());
        }
    }
    Ok(())
}

/// Midtown round 42nd Street and Lexington Avenue, with the Chrysler lot at the origin.
fn midtown() -> city::Grid {
    let av = |mid: f64, half: f64| city::Road { along_x: false, mid, half };
    let st = |mid: f64, half: f64| city::Road { along_x: true, mid, half };
    city::Grid {
        avenues: vec![av(-328.0, 9.0), av(-170.8, 15.0), av(42.84, 7.0), av(193.0, 9.0), av(349.0, 9.0), av(505.0, 11.0)],
        streets: vec![st(-365.5, 5.5), st(-284.3, 5.5), st(-203.1, 5.5), st(-121.9, 5.5), st(-40.7, 5.5), st(46.2, 11.0), st(132.9, 5.5), st(214.1, 5.5), st(295.3, 5.5), st(376.5, 5.5), st(457.7, 5.5)],
        area: [-760.0, 760.0, -760.0, 760.0],
        west: -760.0,
    }
}

fn main() -> Res<()> {
    let opt = Options::from_args("skyline")?;
    let wants = |v: &str| opt.view == "all" || opt.view.split(',').any(|w| w == v);
    let cam = |eye, target, fov, rise, near, far| look(opt.size, eye, target, fov, rise, near, far);

    if ["chrysler", "chrysler_crown", "chrysler_street"].iter().any(|v| wants(v)) {
        let t = Instant::now();
        let (m, f) = chrysler(&ChryslerSpec::default())?;
        println!("chrysler: tip {:.1} m, crown top {:.1} m, top floor {:.1} m, {} floors, {} windows + {} in the crown", f.tip, f.roof, f.tower.top_floor, f.tower.floors, f.tower.windows, f.crown_windows);
        let mut s = Scene::default();
        load(&mut s, &m, "chrysler", t);
        let g = midtown();
        let near = DVec2::new(60.0, 60.0);
        city::streets(&mut s, &g, near, 260.0, &[]);
        let t = Instant::now();
        // keep the line of sight from the eyes to the foot of the tower open
        let eyes = [DVec3::new(215.0, 120.0, 330.0), DVec3::new(120.0, 238.0, 150.0)];
        let foot = DVec3::new(1.6, 40.0, 0.0);
        let limit = move |x: f64, z: f64| {
            eyes.iter().fold(f64::MAX, |lim, e| {
                let d = DVec2::new(e.x - foot.x, e.z - foot.z);
                let p = DVec2::new(x - foot.x, z - foot.z);
                let t = (p.dot(d) / d.length_squared()).clamp(0.0, 1.2);
                let side = (p - d * t).length();
                if side > 55.0 || t <= 0.0 { lim } else { lim.min(foot.y + (e.y - foot.y) * t - 8.0) }
            })
        };
        let (towns, _) = city::towers(&g, &city::Town { keep_out: &[[-36.0, 36.0, -36.0, 36.0]], whole: (near, 120.0), eyes: &[near], tallest: 40, seed: 11, limit: &limit });
        load(&mut s, &towns, "midtown", t);
        let _ = DVec3::ZERO;
        let mut views = Vec::new();
        if wants("chrysler") {
            views.push((View { name: "chrysler", cam: cam([215.0, 120.0, 330.0], [1.6, 150.0, 0.0], 48.0, 0.0, 1.0, 3000.0), sun: ([1.6, 120.0, 0.0], 300.0), reach: 500.0, exposure: 0.48 }, [0.40, 0.60, 0.69]));
        }
        if wants("chrysler_crown") {
            views.push((View { name: "chrysler_crown", cam: cam([30.0, 232.0, 205.0], [1.6, 258.0, 0.0], 25.0, 0.0, 1.0, 3000.0), sun: ([1.6, 250.0, 0.0], 60.0), reach: 400.0, exposure: 0.48 }, [0.40, 0.60, 0.69]));
        }
        if wants("chrysler_street") {
            views.push((View { name: "chrysler_street", cam: cam([56.0, 1.7, 50.0], [10.0, 1.7, 14.0], 72.0, 0.78, 0.3, 3000.0), sun: ([20.0, 60.0, 20.0], 140.0), reach: 400.0, exposure: 0.48 }, [0.40, 0.60, 0.69]));
        }
        paint(&s, &views, &opt)?;
    }
    if ["empire", "empire_top", "empire_street"].iter().any(|v| wants(v)) {
        let t = Instant::now();
        let (m, f) = empire(&EmpireSpec::default())?;
        println!("empire: tip {:.1} m, roof {:.1} m, 86th floor {:.1} m, {} floors, {} windows", f.tip, f.roof, f.observatory, f.tower.floors, f.windows);
        let mut s = Scene::default();
        load(&mut s, &m, "empire state", t);
        let g = herald_square();
        let near = DVec2::new(60.0, 40.0);
        city::streets(&mut s, &g, near, 260.0, &[]);
        let t = Instant::now();
        let eyes = [DVec3::new(380.0, 150.0, -420.0), DVec3::new(110.0, 330.0, -150.0)];
        let foot = DVec3::new(0.0, 30.0, 0.0);
        let limit = move |x: f64, z: f64| {
            eyes.iter().fold(f64::MAX, |lim, e| {
                let d = DVec2::new(e.x - foot.x, e.z - foot.z);
                let p = DVec2::new(x - foot.x, z - foot.z);
                let t = (p.dot(d) / d.length_squared()).clamp(0.0, 1.2);
                let side = (p - d * t).length();
                if side > 90.0 || t <= 0.0 { lim } else { lim.min(foot.y + (e.y - foot.y) * t - 25.0) }
            })
        };
        let (towns, _) = city::towers(&g, &city::Town { keep_out: &[[-66.0, 66.0, -32.0, 32.0]], whole: (near, 120.0), eyes: &[near], tallest: 36, seed: 23, limit: &limit });
        load(&mut s, &towns, "herald square", t);
        let mut views = Vec::new();
        if wants("empire") {
            views.push((View { name: "empire", cam: cam([420.0, 215.0, 470.0], [0.0, 175.0, 0.0], 50.0, 0.0, 1.0, 3000.0), sun: ([0.0, 150.0, 0.0], 330.0), reach: 600.0, exposure: 0.48 }, [0.40, 0.60, 0.69]));
        }
        if wants("empire_top") {
            views.push((View { name: "empire_top", cam: cam([110.0, 330.0, 150.0], [0.0, 360.0, 0.0], 30.0, 0.0, 1.0, 3000.0), sun: ([0.0, 360.0, 0.0], 90.0), reach: 400.0, exposure: 0.48 }, [0.40, 0.60, 0.69]));
        }
        if wants("empire_street") {
            views.push((View { name: "empire_street", cam: cam([94.0, 1.7, 76.0], [60.0, 40.0, 10.0], 74.0, 0.78, 0.3, 3000.0), sun: ([40.0, 60.0, 20.0], 160.0), reach: 400.0, exposure: 0.48 }, [0.40, 0.60, 0.69]));
        }
        paint(&s, &views, &opt)?;
    }
    if ["seagram", "seagram_plaza"].iter().any(|v| wants(v)) {
        let t = Instant::now();
        let (m, f) = seagram(&SeagramSpec::default())?;
        println!("seagram: {:.1} m tall, {} floors, {} panes, {} mullions, {:.1} m back from Park Avenue", f.height, f.floors, f.panes, f.mullions, f.setback);
        let mut s = Scene::default();
        load(&mut s, &m, "seagram", t);
        let g = park_avenue();
        let near = DVec2::new(10.0, 30.0);
        city::streets(&mut s, &g, near, 240.0, &[[0.0, 57.0, -24.0, 24.0]]);
        let t = Instant::now();
        let (towns, _) = city::towers(&g, &city::Town { keep_out: &[[-1.0, 92.0, -32.0, 32.0]], whole: (near, 110.0), eyes: &[near], tallest: 34, seed: 31, limit: &|_, _| f64::MAX });
        load(&mut s, &towns, "park avenue", t);
        // ginkgos in the beds east of the pools
        let mut at = Vec::new();
        for side in [-1.0, 1.0] {
            let zc = side * (22.86 - 1.6 - 7.01);
            for k in 0..3 {
                at.push((1.6 + 21.34 + 3.8, zc + (k as f64 - 1.0) * 4.5, 0.62));
            }
        }
        city::trees(&mut s, &at)?;
        let mut views = Vec::new();
        if wants("seagram") {
            views.push((View { name: "seagram", cam: cam([-30.0, 1.7, 78.0], [34.0, 66.0, 0.0], 70.0, 0.62, 0.3, 3000.0), sun: ([30.0, 60.0, 0.0], 160.0), reach: 400.0, exposure: 0.48 }, [-0.35, 0.62, 0.70]));
        }
        if wants("seagram_plaza") {
            views.push((View { name: "seagram_plaza", cam: cam([-6.0, 1.9, 26.0], [32.0, 10.0, -4.0], 70.0, 0.15, 0.2, 3000.0), sun: ([20.0, 10.0, 0.0], 70.0), reach: 200.0, exposure: 0.48 }, [-0.35, 0.62, 0.70]));
        }
        paint(&s, &views, &opt)?;
    }
    if ["guggenheim", "guggenheim_inside"].iter().any(|v| wants(v)) {
        let t = Instant::now();
        let (m, f) = guggenheim(&GuggenheimSpec::default())?;
        println!("guggenheim: ramp {:.1} m over {:.2} turns rising {:.2} m, {} sections, {} ribs, skylight top {:.1} m, {:.1} m across at the bottom, {:.1} m at the top", f.ramp_length, f.turns, f.rise, f.sections, f.ribs, f.dome_top, f.radius_bottom * 2.0, f.radius_top * 2.0);
        let mut s = Scene::default();
        load(&mut s, &m, "guggenheim", t);
        let g = upper_east_side();
        let near = DVec2::new(-30.0, 20.0);
        city::streets(&mut s, &g, near, 220.0, &[]);
        let (towns, _) = city::towers(&g, &city::Town { keep_out: &[[-24.0, 48.0, -52.0, 24.0]], whole: (near, 110.0), eyes: &[near], tallest: 22, seed: 5, limit: &|_, _| f64::MAX });
        load(&mut s, &towns, "upper east side", Instant::now());
        city::park(&mut s, -700.0, -43.8, -700.0, 700.0, -43.8);
        let mut at = Vec::new();
        for i in 0..90 {
            let z = -300.0 + 7.5 * f64::from(i) + 2.0 * (f64::from(i) * 2.3).sin();
            at.push((-48.5 + 0.8 * (f64::from(i) * 1.7).cos(), z, 0.95 + 0.2 * (f64::from(i) * 0.7).sin().abs()));
            if i % 2 == 0 {
                at.push((-60.0 - 6.0 * (f64::from(i) * 0.9).sin().abs(), z + 3.0, 1.1));
            }
        }
        // street trees on the museum's own side of Fifth Avenue
        for i in 0..14 {
            let z = -180.0 + 26.0 * f64::from(i);
            if !(-52.0..24.0).contains(&z) {
                at.push((-19.4, z, 0.7));
            }
        }
        city::trees(&mut s, &at)?;
        let mut views = Vec::new();
        if wants("guggenheim") {
            views.push((View { name: "guggenheim", cam: cam([-41.0, 1.7, 44.0], [0.0, 8.0, -9.0], 56.0, 0.30, 0.3, 3000.0), sun: ([-5.0, 10.0, -10.0], 70.0), reach: 200.0, exposure: 0.48 }, [-0.62, 0.52, 0.58]));
        }
        if wants("guggenheim_inside") {
            views.push((View { name: "guggenheim_inside", cam: cam([-6.2, 1.6, 4.4], [4.0, 15.0, -3.0], 84.0, 0.0, 0.1, 500.0), sun: ([0.0, 15.0, 0.0], 30.0), reach: 80.0, exposure: 1.5 }, [-0.35, 0.82, 0.45]));
        }
        paint(&s, &views, &opt)?;
    }
    if ["transamerica", "transamerica_street"].iter().any(|v| wants(v)) {
        let t = Instant::now();
        let (m, f) = transamerica(&TransamericaSpec::default())?;
        println!("transamerica: tip {:.1} m, top floor {:.1} m, {} floors, {} windows", f.tip, f.top_floor, f.floors, f.windows);
        let mut s = Scene::default();
        load(&mut s, &m, "transamerica", t);
        let g = financial_district();
        let near = DVec2::new(0.0, 0.0);
        // the plaza round the base and Redwood Park east of it stay open
        city::streets(&mut s, &g, near, 260.0, &[[-28.0, 70.0, -40.0, 40.0]]);
        let t = Instant::now();
        let eyes = [DVec3::new(-250.0, 60.0, -330.0), DVec3::new(-30.0, 1.7, 75.0)];
        let foot = DVec3::new(0.0, 10.0, 0.0);
        let limit = move |x: f64, z: f64| {
            eyes.iter().fold(f64::MAX, |lim, e| {
                let d = DVec2::new(e.x - foot.x, e.z - foot.z);
                let p = DVec2::new(x - foot.x, z - foot.z);
                let t = (p.dot(d) / d.length_squared()).clamp(0.0, 1.2);
                let side = (p - d * t).length();
                if side > 60.0 || t <= 0.0 { lim } else { lim.min(foot.y + (e.y - foot.y) * t - 10.0) }
            })
        };
        let (towns, _) = city::towers(&g, &city::Town { keep_out: &[[-28.0, 70.0, -40.0, 40.0]], whole: (near, 110.0), eyes: &[near], tallest: 30, seed: 41, limit: &limit });
        load(&mut s, &towns, "financial district", t);
        let mut views = Vec::new();
        if wants("transamerica") {
            views.push((View { name: "transamerica", cam: cam([-250.0, 60.0, -330.0], [0.0, 125.0, 0.0], 46.0, 0.0, 1.0, 3000.0), sun: ([0.0, 120.0, 0.0], 300.0), reach: 500.0, exposure: 0.48 }, [0.45, 0.62, 0.64]));
        }
        if wants("transamerica_street") {
            views.push((View { name: "transamerica_street", cam: cam([-30.0, 1.7, 75.0], [0.0, 90.0, 0.0], 74.0, 0.78, 0.3, 3000.0), sun: ([0.0, 60.0, 20.0], 160.0), reach: 400.0, exposure: 0.48 }, [0.45, 0.62, 0.64]));
        }
        paint(&s, &views, &opt)?;
    }
    if ["sfmoma", "sfmoma_drum", "sfmoma_screen"].iter().any(|v| wants(v)) {
        let t = Instant::now();
        let (m, f) = sfmoma(&SfmomaSpec::default())?;
        println!("sfmoma: skylight {:.1} m, addition {:.1} m, {} panels, {} stripes", f.skylight, f.addition, f.panels, f.stripes);
        let mut s = Scene::default();
        load(&mut s, &m, "sfmoma", t);
        let g = south_of_market();
        let near = DVec2::new(40.0, 0.0);
        city::streets(&mut s, &g, near, 260.0, &[[-2.0, 112.0, -62.0, 82.0]]);
        let t = Instant::now();
        let eyes = [DVec3::new(-110.0, 1.7, -20.0), DVec3::new(-60.0, 15.0, -30.0), DVec3::new(200.0, 22.0, 120.0)];
        let foot = DVec3::new(40.0, 10.0, 0.0);
        let limit = move |x: f64, z: f64| {
            eyes.iter().fold(f64::MAX, |lim, e| {
                let d = DVec2::new(e.x - foot.x, e.z - foot.z);
                let p = DVec2::new(x - foot.x, z - foot.z);
                let t = (p.dot(d) / d.length_squared()).clamp(0.0, 1.2);
                let side = (p - d * t).length();
                if side > 70.0 || t <= 0.0 { lim } else { lim.min(foot.y + (e.y - foot.y) * t - 4.0) }
            })
        };
        let (towns, _) = city::towers(&g, &city::Town { keep_out: &[[-2.0, 112.0, -62.0, 82.0]], whole: (near, 110.0), eyes: &[near], tallest: 30, seed: 53, limit: &limit });
        load(&mut s, &towns, "south of market", t);
        // Yerba Buena Gardens across Third Street: a lawn on gentle mounds
        let t = Instant::now();
        let mut lawn = foreplay_polyamour::building_model::BuildingModel::default();
        let mut mm = foreplay_polyamour::skyline_kit::Mesher::default();
        let (nx, nz) = (60, 120);
        let at = |i: usize, j: usize| {
            let (x, z) = (-200.0 + 174.0 * i as f64 / nx as f64, -150.0 + 300.0 * j as f64 / nz as f64);
            let rim = ((x + 27.0).abs().min(12.0) / 12.0).min(1.0);
            DVec3::new(x, -0.05 + rim * (0.35 + 0.3 * (x * 0.071).sin() * (z * 0.053).cos() + 0.15 * (z * 0.19 + x * 0.11).sin()), z)
        };
        let mut ids = Vec::new();
        for j in 0..=nz {
            for i in 0..=nx {
                let p = at(i, j);
                let n = (at((i + 1).min(nx), j) - at(i.saturating_sub(1), j)).cross(at(i, j.saturating_sub(1)) - at(i, (j + 1).min(nz))).normalize();
                ids.push(mm.v(p, if n.y < 0.0 { -n } else { n }, bevy_math::DVec2::new(p.x, p.z), 0.0));
            }
        }
        for j in 0..nz {
            for i in 0..nx {
                let a = (j * (nx + 1) + i) as u32;
                mm.quad([a, a + 1, a + nx as u32 + 2, a + nx as u32 + 1]);
            }
        }
        lawn.once(mm.done(), foreplay_polyamour::building_model::Stuff::Earth);
        load(&mut s, &lawn, "yerba buena lawn", t);
        let mut views = Vec::new();
        if wants("sfmoma") {
            views.push((View { name: "sfmoma", cam: cam([-110.0, 1.7, -20.0], [20.0, 26.0, 0.0], 58.0, 0.2, 0.3, 3000.0), sun: ([30.0, 20.0, 0.0], 160.0), reach: 400.0, exposure: 0.48 }, [-0.55, 0.62, 0.55]));
        }
        if wants("sfmoma_drum") {
            views.push((View { name: "sfmoma_drum", cam: cam([-60.0, 15.0, -30.0], [16.0, 34.0, 0.0], 40.0, 0.0, 0.3, 3000.0), sun: ([16.0, 30.0, 0.0], 60.0), reach: 300.0, exposure: 0.48 }, [-0.55, 0.62, 0.55]));
        }
        if wants("sfmoma_screen") {
            views.push((View { name: "sfmoma_screen", cam: cam([200.0, 22.0, 120.0], [96.0, 34.0, 10.0], 52.0, 0.0, 0.3, 3000.0), sun: ([90.0, 30.0, 20.0], 140.0), reach: 400.0, exposure: 0.48 }, [0.55, 0.62, 0.35]));
        }
        paint(&s, &views, &opt)?;
    }
    if ["rockefeller", "rockefeller_side", "rockefeller_roofs", "rockefeller_entrance", "rockefeller_fall", "rockefeller_rubble", "rockefeller_rubble_close", "rockefeller_steel"].iter().any(|v| wants(v)) {
        let t = Instant::now();
        let (m, f) = rockefeller(&RockefellerSpec::default())?;
        println!("rockefeller: roof {:.1} m, {} floors, {} windows", f.roof, f.tower.floors, f.tower.windows);
        let mut s = Scene::default();
        let rubble = opt.view.split(',').any(|v| v.starts_with("rockefeller_rubble") || v == "rockefeller_steel");
        if rubble {
            // as designed, not yet crooked: the fall and the fire bend each piece, and pieces of one
            // shape can share what is left of it
            s.protos = m.shapes.iter().map(|x| ScatterPrototype { lods: x.lods.iter().map(|l| house::lod(&l.mesh, l.min_px)).collect(), material: city::material(x.stuff), two_sided: false }).collect();
            s.instances = m.pieces.iter().map(|p| ScatterInstance { m: p.m, proto: p.shape, seed: p.seed, a: p.tint, sat: 0.0 }).collect();
        } else {
            load(&mut s, &m, "30 rockefeller plaza", t);
        }
        let g = rockefeller_center();
        let near = DVec2::new(60.0, 0.0);
        let open = [[58.0, 190.0, -14.0, 14.0]];
        city::streets(&mut s, &g, near, 260.0, &open);
        let t = Instant::now();
        let eyes = [DVec3::new(203.0, 1.7, 2.0), DVec3::new(-330.0, 190.0, -480.0), if rubble { DVec3::new(-120.0, 62.0, -120.0) } else { DVec3::new(203.0, 1.7, 2.0) }];
        let foot = DVec3::new(30.0, 20.0, 0.0);
        let limit = move |x: f64, z: f64| {
            // nothing taller than the eye right in front of the high view
            let first = if DVec2::new(x + 330.0, z + 480.0).length() < 190.0 { 85.0 } else { f64::MAX };
            eyes.iter().fold(first, |lim, e| {
                let d = DVec2::new(e.x - foot.x, e.z - foot.z);
                let p = DVec2::new(x - foot.x, z - foot.z);
                let t = (p.dot(d) / d.length_squared()).clamp(0.0, 1.2);
                let side = (p - d * t).length();
                if side > 70.0 || t <= 0.0 { lim } else { lim.min((foot.y + (e.y - foot.y) * t - 6.0).max(if side > 20.0 { 24.0 } else { 0.0 })) }
            })
        };
        let (towns, _) = city::towers(
            &g,
            &city::Town {
                keep_out: &[[-118.0, 56.0, -31.0, 31.0], open[0], [634.0, 712.0, 534.0, 603.0]],
                whole: (near, 0.0),
                eyes: &[DVec2::new(-330.0, -480.0), DVec2::new(-120.0, -120.0), near],
                tallest: 40,
                seed: 61,
                limit: &limit,
            },
        );
        // two neighbours where they really stand: seven blocks and sixteen blocks downtown
        let mut others = BuildingModel::default();
        others.append(&chrysler(&ChryslerSpec::default())?.0, DVec3::new(675.0, city::ground(675.0, 568.0), 568.0), 0.0);
        others.append(&empire(&EmpireSpec::default())?.0, DVec3::new(116.0, 0.0, 1250.0), 0.0);
        load(&mut s, &others, "chrysler and empire state", t);
        load(&mut s, &towns, "rockefeller center", t);
        let mut views = Vec::new();
        if wants("rockefeller") {
            views.push((View { name: "rockefeller", cam: cam([203.0, 1.7, 2.0], [40.0, 95.0, 0.0], 72.0, 0.5, 0.3, 3000.0), sun: ([40.0, 120.0, 0.0], 300.0), reach: 500.0, exposure: 0.48 }, [0.35, 0.62, 0.70]));
        }
        if wants("rockefeller_side") {
            views.push((View { name: "rockefeller_side", cam: cam([-330.0, 190.0, -480.0], [0.0, 140.0, 0.0], 44.0, 0.0, 1.0, 3000.0), sun: ([0.0, 130.0, 0.0], 320.0), reach: 600.0, exposure: 0.50 }, [-0.80, 0.50, -0.30]));
        }
        if wants("rockefeller_roofs") {
            views.push((View { name: "rockefeller_roofs", cam: cam([-300.0, 62.0, -330.0], [-60.0, 60.0, -60.0], 40.0, 0.0, 1.0, 3000.0), sun: ([-150.0, 60.0, -160.0], 200.0), reach: 600.0, exposure: 0.50 }, [-0.80, 0.50, -0.30]));
        }
        if wants("rockefeller_entrance") {
            views.push((View { name: "rockefeller_entrance", cam: cam([80.0, 1.7, 10.0], [50.0, 14.0, 0.0], 62.0, 0.3, 0.3, 3000.0), sun: ([50.0, 20.0, 0.0], 80.0), reach: 300.0, exposure: 0.48 }, [0.55, 0.60, 0.58]));
        }
        if !views.is_empty() {
            paint(&s, &views, &opt)?;
        }
        // not part of "all": they need a recording
        if rubble {
            let v = |name, eye, to, fov| View { name, cam: cam(eye, to, fov, 0.0, 0.5, 3000.0), sun: ([-20.0, 20.0, 0.0], 130.0), reach: 400.0, exposure: 0.5 };
            let views = [
                v("rockefeller_rubble", [-120.0, 62.0, -120.0], [-20.0, 14.0, 5.0], 46.0),
                v("rockefeller_rubble_close", [2.0, 25.0, -24.0], [28.0, 16.5, 0.0], 55.0),
                v("rockefeller_steel", [8.0, 25.5, -18.0], [30.0, 13.5, 1.0], 52.0),
            ];
            let views: Vec<View> = views.into_iter().filter(|v| (opt.view == "rockefeller_rubble" && v.name != "rockefeller_steel") || wants(v.name)).collect();
            fall(&mut s, m.pieces.len(), &views, true, [-0.80, 0.52, -0.05], &opt)?;
        }
        if opt.view.split(',').any(|v| v == "rockefeller_fall") {
            let v = View { name: "rockefeller_fall", cam: cam([-330.0, 190.0, -480.0], [0.0, 110.0, 0.0], 40.0, 0.0, 1.0, 3000.0), sun: ([0.0, 130.0, 0.0], 320.0), reach: 600.0, exposure: 0.48 };
            fall(&mut s, m.pieces.len(), &[v], false, [0.35, 0.62, -0.70], &opt)?;
        }
    }
    if wants("rockefeller_frame") || wants("rockefeller_frame_close") {
        // cut-away: the skin taken off the 50th Street side above the base, to show the frame
        let t = Instant::now();
        let (m, _) = rockefeller(&RockefellerSpec::default())?;
        let boxes = m.boxes();
        let mut cut = BuildingModel { shapes: m.shapes.clone(), storeys: m.storeys.clone(), ..Default::default() };
        cut.pieces = m.pieces.iter().zip(&boxes).filter(|(p, b)| p.bears || b.stuff == foreplay_polyamour::building_model::Stuff::Terracotta || b.center.z > 0.0 || b.center.y < 40.0).map(|(p, _)| *p).collect();
        let bearing = m.pieces.iter().filter(|p| p.bears).count();
        println!("rockefeller frame: {} pieces, {bearing} bearing, {} storeys", m.pieces.len(), m.storeys.len());
        let mut s = Scene::default();
        load(&mut s, &cut, "30 rockefeller plaza, cut away", t);
        let g = rockefeller_center();
        city::streets(&mut s, &g, DVec2::new(0.0, -40.0), 260.0, &[[58.0, 190.0, -14.0, 14.0]]);
        let mut views = Vec::new();
        if wants("rockefeller_frame") {
            views.push((View { name: "rockefeller_frame", cam: cam([-110.0, 150.0, -150.0], [-10.0, 165.0, 0.0], 50.0, 0.0, 0.5, 3000.0), sun: ([0.0, 150.0, 0.0], 200.0), reach: 400.0, exposure: 0.5 }, [0.45, 0.6, -0.66]));
        }
        if wants("rockefeller_frame_close") {
            views.push((View { name: "rockefeller_frame_close", cam: cam([-35.0, 200.0, -38.0], [-5.0, 196.0, -5.0], 55.0, 0.0, 0.3, 3000.0), sun: ([-10.0, 200.0, -5.0], 60.0), reach: 300.0, exposure: 0.5 }, [0.45, 0.6, -0.66]));
        }
        paint(&s, &views, &opt)?;
    }
    Ok(())
}

/// Rockefeller Center round the slab at the origin: Rockefeller Plaza east (+x), Sixth Avenue
/// west, 50th Street north (-z), 49th Street south, Fifth Avenue past the Channel Gardens.
fn rockefeller_center() -> city::Grid {
    let av = |mid: f64, half: f64| city::Road { along_x: false, mid, half };
    let st = |mid: f64, half: f64| city::Road { along_x: true, mid, half };
    city::Grid {
        avenues: vec![av(-445.0, 15.0), av(-290.0, 15.0), av(-128.0, 15.0), av(57.5, 6.5), av(196.0, 15.0), av(350.0, 12.0), av(505.0, 12.0), av(719.0, 7.0), av(869.0, 9.0)],
        streets: vec![st(-363.0, 9.0), st(-282.0, 9.0), st(-200.0, 9.0), st(-120.0, 9.0), st(-40.0, 9.0), st(40.0, 9.0), st(120.0, 9.0), st(200.0, 9.0), st(282.0, 9.0), st(363.0, 9.0), st(444.0, 9.0), st(525.0, 9.0), st(612.0, 11.0), st(699.0, 9.0), st(780.0, 9.0), st(861.0, 9.0)],
        area: [-1000.0, 1000.0, -1000.0, 1000.0],
        west: -1000.0,
    }
}

/// South of Market round the museum: Third Street west (-x) with Yerba Buena Gardens beyond it,
/// Howard Street south (+z), Mission Street north.
fn south_of_market() -> city::Grid {
    let av = |mid: f64, half: f64| city::Road { along_x: false, mid, half };
    let st = |mid: f64, half: f64| city::Road { along_x: true, mid, half };
    city::Grid {
        avenues: vec![av(-14.0, 12.0), av(150.0, 10.0), av(290.0, 12.0), av(440.0, 12.0)],
        streets: vec![st(-330.0, 12.0), st(-170.0, 12.0), st(94.0, 12.0), st(260.0, 12.0), st(420.0, 12.0)],
        area: [-700.0, 700.0, -700.0, 700.0],
        west: -26.0,
    }
}

/// San Francisco's Financial District round the pyramid at the origin: Montgomery Street west
/// (-x), Sansome east, Washington Street north (-z), Clay Street south.
fn financial_district() -> city::Grid {
    let av = |mid: f64, half: f64| city::Road { along_x: false, mid, half };
    let st = |mid: f64, half: f64| city::Road { along_x: true, mid, half };
    city::Grid {
        avenues: vec![av(-375.0, 10.0), av(-250.0, 10.0), av(-125.0, 10.0), av(-40.0, 12.0), av(86.0, 10.0), av(212.0, 10.0), av(338.0, 10.0)],
        streets: vec![st(-330.0, 10.0), st(-215.0, 10.0), st(-131.0, 8.0), st(-52.0, 10.0), st(52.0, 10.0), st(136.0, 10.0), st(220.0, 10.0), st(304.0, 10.0)],
        area: [-700.0, 700.0, -700.0, 700.0],
        west: -700.0,
    }
}

/// Fifth Avenue and 34th Street, with the Empire State lot at the origin: Fifth Avenue east
/// (+x), 34th Street north (-z), 33rd Street south.
fn herald_square() -> city::Grid {
    let av = |mid: f64, half: f64| city::Road { along_x: false, mid, half };
    let st = |mid: f64, half: f64| city::Road { along_x: true, mid, half };
    city::Grid {
        avenues: vec![av(-526.0, 15.0), av(-230.8, 15.0), av(79.6, 15.0), av(234.0, 12.0), av(390.0, 12.0), av(545.0, 12.0)],
        streets: vec![st(-381.2, 9.0), st(-297.3, 9.0), st(-213.4, 9.0), st(-129.5, 9.0), st(-45.15, 15.0), st(39.15, 9.0), st(117.5, 9.0), st(195.8, 9.0), st(274.1, 15.0), st(352.4, 9.0), st(430.7, 9.0)],
        area: [-760.0, 760.0, -760.0, 760.0],
        west: -760.0,
    }
}

/// Park Avenue between 52nd and 53rd Streets, with the Seagram plaza's Park Avenue edge at x = 0:
/// 52nd Street south (+z), 53rd north.
fn park_avenue() -> city::Grid {
    let av = |mid: f64, half: f64| city::Road { along_x: false, mid, half };
    let st = |mid: f64, half: f64| city::Road { along_x: true, mid, half };
    city::Grid {
        avenues: vec![av(-445.0, 12.0), av(-290.0, 12.0), av(-142.0, 12.0), av(-21.5, 17.5), av(131.0, 12.0), av(282.0, 12.0), av(433.0, 12.0)],
        streets: vec![st(-282.8, 9.0), st(-201.7, 9.0), st(-120.6, 9.0), st(-39.5, 9.0), st(39.5, 9.0), st(120.6, 9.0), st(201.7, 9.0), st(282.8, 9.0)],
        area: [-760.0, 760.0, -760.0, 760.0],
        west: -760.0,
    }
}

/// The Upper East Side round Fifth Avenue and 88th Street, with the museum at the origin and
/// Central Park west of Fifth.
fn upper_east_side() -> city::Grid {
    let av = |mid: f64, half: f64| city::Road { along_x: false, mid, half };
    let st = |mid: f64, half: f64| city::Road { along_x: true, mid, half };
    city::Grid {
        avenues: vec![av(-30.7, 8.5), av(112.8, 7.0), av(266.0, 12.0), av(408.0, 9.0)],
        streets: vec![st(-379.0, 5.5), st(-298.0, 5.5), st(-217.3, 5.5), st(-136.1, 5.5), st(-54.9, 5.5), st(26.3, 5.5), st(107.5, 5.5), st(192.2, 9.0), st(276.0, 5.5), st(357.0, 5.5)],
        area: [-700.0, 700.0, -700.0, 700.0],
        west: -39.2,
    }
}
