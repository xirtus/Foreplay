// SPDX-License-Identifier: MPL-2.0
//! The shared island (`foreplay-isla`) with its city, drawn by Tessera.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example isla -- [--view island|valley|midtown|beach|all]
//!  [--size WxH] [--samples S] [--out DIR]`
//!
//! `--view lots` writes the list of buildings and streets, `crates/foreplay-isla/data/town.json`;
//! run it after every change to the layout.
//!
//! `--view faces` lines up the islanders, each with another look; `ONLY=none` leaves out the city,
//! and `FACE=3` draws the fourth alone, where memory is short.
//!
//! `--view life` shows people and cars in a street of the first district in `ONLY`.
//! It takes 11 GB on a software GPU; on Linux `MALLOC_MMAP_THRESHOLD_=262144` keeps it from more.
//!
//! `--view window` opens it instead, to fly over and walk in; see `window.rs` for the keys. The
//! names of districts in the environment variable `ONLY` leave the others out.

#[allow(dead_code)]
mod action;
mod car;
mod cars;
#[path = "../skyline/city.rs"]
mod city;
#[allow(dead_code)]
mod fine;
mod faces;
mod folk;
#[path = "../townhouse/gait.rs"]
mod gait;
#[path = "../townhouse/house.rs"]
mod house;
mod keep;
mod kit;
mod land;
mod life;
mod lots;
#[allow(dead_code)]
#[path = "../townhouse/render.rs"]
mod render;
mod town;
mod walls;
mod window;
mod yard;

use std::cell::RefCell;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use bevy_math::{DVec2, DVec3, Vec2, Vec3Swizzles as _};
use foreplay_flame::gas::Nature;
use foreplay_gameplay::vehicle::VehicleInput;
use foreplay_isla::town::{Draft, Site, Street, Use};
use foreplay_isla::streets::streets;
use foreplay_isla::{DISTRICTS, Isla, IslaSpec, Quarter, smooth};
use foreplay_polyamour::building_model::BuildingModel;
use foreplay_polyamour::skyline_chrysler::{ChryslerSpec, chrysler};
use foreplay_polyamour::skyline_empire::{EmpireSpec, empire};
use foreplay_polyamour::skyline_rockefeller::{RockefellerSpec, rockefeller};
use house::Scene;
use render::{Options, Quality, Renderer, Res, Sun, View, look};

/// Midtown: avenues north and south, streets across, the towers of New York.
fn midtown(s: &mut Scene, book: &RefCell<Draft>, eyes: &[DVec2]) -> Res<()> {
    let av = |mid: f64, half: f64| city::Road { along_x: false, mid, half };
    let st = |mid: f64, half: f64| city::Road { along_x: true, mid, half };
    let g = city::Grid {
        avenues: vec![av(-255.0, 9.0), av(-75.0, 11.0), av(95.0, 7.0), av(275.0, 9.0)],
        streets: vec![st(-450.0, 5.5), st(-369.0, 5.5), st(-288.0, 5.5), st(-207.0, 5.5), st(-126.0, 5.5), st(-45.0, 5.5), st(41.0, 9.0), st(127.0, 5.5), st(208.0, 5.5), st(289.0, 5.5)],
        area: [-400.0, 468.0, -520.0, 326.0],
        west: -400.0,
    };
    let marks: [(BuildingModel, DVec2, [f64; 4]); 3] = [
        (rockefeller(&RockefellerSpec::default())?.0, DVec2::new(15.0, -85.0), [-66.0, 88.0, -121.0, -50.0]),
        (chrysler(&ChryslerSpec::default())?.0, DVec2::new(185.0, 84.0), [150.0, 222.0, 50.0, 122.0]),
        (empire(&EmpireSpec::default())?.0, DVec2::new(-165.0, 168.0), [-246.0, -86.0, 133.0, 203.0]),
    ];
    let keep: Vec<[f64; 4]> = marks.iter().map(|m| m.2).collect();
    city::streets(s, &g, DVec2::new(0.0, 0.0), 200.0, &[]);
    let limit = |x: f64, z: f64| if eyes.iter().any(|e| e.distance(DVec2::new(x, z)) < 130.0) { 70.0 } else { f64::MAX };
    let (towers, list) = city::towers(&g, &city::Town { keep_out: &keep, whole: (DVec2::ZERO, 0.0), eyes, tallest: 38, seed: 61, limit: &limit });
    s.model(&towers, city::material);
    book.borrow_mut().sites.extend(list.iter().map(lots::tower));
    let [west, east, north, south] = g.area;
    for (roads, along_x) in [(&g.streets, true), (&g.avenues, false)] {
        for (k, r) in roads.iter().enumerate() {
            let at = |t: f64| if along_x { DVec2::new(t, r.mid) } else { DVec2::new(r.mid, t) };
            let (a, b) = if along_x { (at(west), at(east)) } else { (at(north), at(south)) };
            let name = lots::street_name(Quarter::NewYork, along_x, k);
            book.borrow_mut().streets.push(Street { name, line: lots::narrow(&[a - (b - a).normalize() * 13.0, b + (b - a).normalize() * 13.0]), width: (r.half * 2.0) as f32, limit_kmh: 50, walk: true });
        }
    }
    for (m, at, _) in &marks {
        let mut one = BuildingModel::default();
        one.append(m, DVec3::new(at.x, city::ground(at.x, at.y), at.y), 0.0);
        s.model(&one, city::material);
    }
    for ((m, at, _), (id, floors)) in marks.iter().zip([("rockefeller", 66), ("chrysler", 77), ("empire", 102)]) {
        let (lo, hi) = m.bounds().unwrap_or_default();
        book.borrow_mut().sites.push(Site { district: 0, what: Use::Office, model: id.to_owned(), at: (*at + (lo.xz() + hi.xz()) * 0.5).as_vec2(), size: (hi - lo).xz().as_vec2(), yaw: None, floors });
    }
    Ok(())
}

/// The islanders in a row, each with another look from Eris.
fn faces(r: &mut Renderer, s: &Scene, isla: &Isla, mut life: life::Life, opt: &Options) -> Res<()> {
    let sun = Sun { dir: bevy_math::Vec3::new(-0.55, 0.45, 0.70).normalize().to_array(), color: [6.2, 5.15, 3.95], ..Default::default() };
    let views = life.line_up(DISTRICTS[0].middle(), sun.dir.into(), isla, &["Everyday", "Smoky", "Classic red", "Sixties", "Goth"]);
    let mut shown = s.instances.clone();
    shown[life.first..].copy_from_slice(life.instances());
    r.instances(life.first, life.instances())?;
    let one: Option<usize> = std::env::var("FACE").ok().and_then(|k| k.parse().ok());
    for (k, (eye, to)) in views.into_iter().enumerate().filter(|(k, _)| one.is_none_or(|o| o == *k)) {
        let v = View { name: "faces", cam: look(opt.size, eye.to_array(), to.to_array(), 20.0, 0.0, 0.1, 30_000.0), sun: (to.to_array(), 20.0), reach: 1500.0, exposure: 0.50 };
        let (img, _) = r.frame(&v, &sun, &[], &shown, |_| true)?;
        img.save(opt.out.join(format!("face-{k}.png")))?;
    }
    Ok(())
}

/// A few moments of a morning in the busiest street of a district, the first of those in `ONLY`.
fn street(r: &mut Renderer, s: &Scene, isla: &Isla, mut life: life::Life, yard: Option<&mut yard::Yard>, opt: &Options, only: Option<&str>) -> Res<()> {
    let d = DISTRICTS.iter().find(|d| only.is_some_and(|o| o.split(',').next() == Some(d.name))).unwrap_or(&DISTRICTS[0]);
    let mut city = life::morning();
    city.watch(Some((d.middle(), 420.0)));
    // a minute for the cars to get going
    for _ in 0..600 {
        city.frame(2.4);
    }
    let seen = city.seen(d.middle(), 350.0);
    let (eye, to) = life::busiest(&seen, isla).ok_or("nobody is out")?;
    println!("{} are out of doors in {}; the eyes are at {eye:.0}", seen.len(), d.name);
    let mut walls = walls::Walls::new(&s.protos, &s.instances[..yard.as_ref().map_or(life.first, |y| y.first)], &[land::SEA, land::CROWN]);
    walls.come(eye.xz(), 60.0);
    let mut shown = s.instances.clone();
    if let Some(y) = yard {
        y.step(eye, &walls, |_| false, r, &mut shown)?;
    }
    let v = View { name: "life", cam: look(opt.size, eye.to_array(), to.to_array(), 58.0, 0.0, 0.25, 30_000.0), sun: (to.to_array(), 90.0), reach: 1500.0, exposure: 0.50 };
    let sun = Sun { dir: bevy_math::Vec3::new(-0.75, 0.50, 0.25).normalize().to_array(), color: [6.2, 5.15, 3.95], ..Default::default() };
    r.distance_haze(0.00013);
    for k in 0..3 {
        // two seconds apart, after a while to settle
        for _ in 0..if k == 0 { 150 } else { 60 } {
            city.frame(24.0 / 30.0);
            life.follow(1.0 / 30.0, eye, &city.seen(eye.xz(), 280.0), isla, &mut walls);
        }
        shown[life.first..].copy_from_slice(life.instances());
        r.instances(life.first, life.instances())?;
        let (img, _) = r.frame(&v, &sun, &[], &shown, |_| k == 0)?;
        img.save(opt.out.join(format!("life-{k}.png")))?;
    }
    // and from close by
    for (name, drives) in [("near", false), ("car", true)] {
        let Some((eye, to)) = life.face(eye, drives, bevy_math::Vec3::from(sun.dir), &walls) else { continue };
        let v = View { name: "life", cam: look(opt.size, eye.to_array(), to.to_array(), 40.0, 0.0, 0.1, 30_000.0), sun: (to.to_array(), 30.0), ..v };
        let (img, _) = r.frame(&v, &sun, &[], &shown, |_| true)?;
        img.save(opt.out.join(format!("life-{name}.png")))?;
    }
    for (k, (eye, to)) in life.feeling(bevy_math::Vec3::from(sun.dir), &walls).into_iter().take(6).enumerate() {
        let v = View { name: "life", cam: look(opt.size, eye.to_array(), to.to_array(), 24.0, 0.0, 0.1, 30_000.0), sun: (to.to_array(), 30.0), ..v };
        r.frame(&v, &sun, &[], &shown, |_| true)?.0.save(opt.out.join(format!("life-face-{k}.png")))?;
    }
    Ok(())
}

/// Millions of vertices in all shapes; a graphics card takes about 107 million at once.
fn points(s: &Scene) -> usize {
    s.protos.iter().flat_map(|p| &p.lods).map(|l| l.vertices.len()).sum::<usize>() / 1_000_000
}

/// Puts everything up: land, sea, roads, forest and the districts, or only the ones named.
fn lay_out(isla: &Isla, book: &RefCell<Draft>, eyes: &[DVec2], only: Option<&str>) -> Res<Scene> {
    let t = Instant::now();
    let mut s = Scene::default();
    land::ground(&mut s, isla, &|p: Vec2| smooth(7.0, 20.0, streets().depth(p)));
    land::sea(&mut s, isla);
    land::roads(&mut s, isla);
    println!("{} million points in the land", points(&s));
    let here = |name: &str| only.is_none_or(|o| o.split(',').any(|x| x == name));
    lots::island_roads(&mut book.borrow_mut(), isla);
    if here("Midtown") {
        midtown(&mut s, book, eyes)?;
    }
    let (houses, joined) = town::all(&mut s, isla, book, &|d| here(d.name))?;
    println!("{houses} houses; {:.1?}", t.elapsed());
    println!("{} trees; {:.1?}", land::forest(&mut s, isla, &joined), t.elapsed());
    Ok(s)
}

fn main() -> Res<()> {
    let opt = Options::from_args("isla")?;
    // the window needs no picture
    let live = opt.view == "window";
    let wants = |v: &str| opt.view == "all" || opt.view.split(',').any(|w| w == v);
    let t = Instant::now();
    let isla = Arc::new(Isla::grow(&IslaSpec { cells: 1024, ..Default::default() })?);
    println!("land grown in {:.1?}", t.elapsed());
    let on = isla.clone();
    let set = city::LAND.set(Box::new(move |x, z| f64::from(on.height(x as f32, z as f32))));
    assert!(set.is_ok(), "the land is set once");

    let shot = |name, eye: [f32; 3], to: [f32; 3], fov, rise, radius: f32, dir: [f32; 3]| {
        let high = isla.height(eye[0], eye[2]).max(0.0) + eye[1];
        (View { name, cam: look(opt.size, [eye[0], high, eye[2]], to, fov, rise, 1.0, 60_000.0), sun: ([to[0], 60.0, to[2]], radius), reach: 2400.0, exposure: 0.50 }, dir)
    };
    // a lane of the Medina, wherever the street plan has put it: forty metres of the longest one
    let (from, to) = streets()
        .ways
        .iter()
        .filter(|w| w.along && w.name.is_none() && DISTRICTS[w.district].name == "Medina" && w.line.len() > 2)
        .max_by(|a, b| a.line[0].distance(a.line[a.line.len() - 1]).total_cmp(&b.line[0].distance(b.line[b.line.len() - 1])))
        .map_or_else(Default::default, |w| {
            let i = w.line.len() / 3;
            let far = w.line[i..].iter().find(|p| p.distance(w.line[i]) > 40.0).unwrap_or(&w.line[w.line.len() - 1]);
            (w.line[i], *far)
        });
    let mut views = vec![
        shot("island", [-5200.0, 2300.0, 3300.0], [0.0, 0.0, 100.0], 42.0, 0.0, 5400.0, [-0.75, 0.50, -0.25]),
        shot("valley", [-1500.0, 330.0, 1350.0], [350.0, 170.0, -150.0], 52.0, 0.0, 1900.0, [-0.80, 0.42, 0.25]),
        shot("midtown", [-640.0, 150.0, 640.0], [60.0, 110.0, -80.0], 50.0, 0.1, 800.0, [-0.80, 0.42, 0.25]),
        shot("beach", [-3420.0, 14.0, -420.0], [-2200.0, 60.0, -100.0], 55.0, 0.1, 1500.0, [-0.75, 0.50, -0.25]),
        shot("colinas", [-1010.0, 60.0, 250.0], [-700.0, 75.0, -60.0], 55.0, 0.1, 520.0, [-0.80, 0.50, 0.25]),
        shot("viejo", [-330.0, 75.0, 1190.0], [90.0, 60.0, 820.0], 55.0, 0.1, 650.0, [-0.80, 0.50, 0.25]),
        shot("medina", [-900.0, 45.0, 1290.0], [-640.0, 60.0, 1040.0], 55.0, 0.1, 450.0, [-0.80, 0.50, 0.25]),
        shot("derb", [from.x as f32, 1.7, from.y as f32], [to.x as f32, isla.height(to.x as f32, to.y as f32) + 4.0, to.y as f32], 66.0, 0.0, 130.0, [-0.62, 0.70, 0.36]),
        shot("cupulas", [-880.0, 70.0, 1690.0], [-580.0, 70.0, 1490.0], 55.0, 0.1, 480.0, [-0.80, 0.50, 0.25]),
        shot("main_street", [-240.0, 30.0, -945.0], [0.0, 55.0, -1130.0], 55.0, 0.1, 420.0, [-0.60, 0.50, 0.45]),
        shot("jardines", [640.0, 45.0, 700.0], [900.0, 60.0, 380.0], 55.0, 0.1, 520.0, [-0.80, 0.50, 0.25]),
        shot("playa", [-3260.0, 40.0, 580.0], [-3000.0, 10.0, 250.0], 55.0, 0.1, 480.0, [-0.75, 0.50, 0.30]),
    ];
    let eyes: Vec<DVec2> = views.iter().map(|v| DVec2::new(f64::from(v.0.cam.position[0]), f64::from(v.0.cam.position[2]))).collect();
    views.retain(|v| wants(v.0.name));

    // laying it all out takes minutes, so it is kept on disk for the same program and districts
    let only = std::env::var("ONLY").ok();
    let mut own = DefaultHasher::new();
    std::env::current_exe()?.metadata()?.modified()?.hash(&mut own);
    only.hash(&mut own);
    let own = if std::env::var_os("KEEP").is_some() { 0 } else { own.finish() };
    let kept = std::env::temp_dir().join("foreplay-isla.kept");
    let book = RefCell::new(Draft::default());
    if opt.view == "lots" {
        lay_out(&isla, &book, &eyes, None)?;
        let mut t = book.into_inner().finish();
        t.wilds = foreplay_isla::town::wilds(&isla, |p| streets().depth(p));
        println!("{} buildings, {} junctions, {} roads, {} wild places", t.lots.len(), t.junctions.len(), t.roads.len(), t.wilds.len());
        // one building or road a line, so that a change shows as one
        let text = serde_json::to_string(&t)?.replace("},{", "},\n{");
        return Ok(std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/../foreplay-isla/data/town.json"), text + "\n")?);
    }
    let mut s = match keep::load(&kept, own) {
        Ok(Some(s)) => s,
        _ => {
            let s = lay_out(&isla, &book, &eyes, only.as_deref())?;
            if let Err(e) = keep::save(&s, &kept, own) {
                println!("could not keep the island at {}: {e}", kept.display());
                // half a file is of no use and may have filled the disk
                let _ = std::fs::remove_file(&kept);
            }
            s
        }
    };
    // what moves comes last, so that it can be replaced in one go
    let low = live || ["block", "giant", "fire", "life"].contains(&&*opt.view);
    let mut yard = low.then(|| yard::Yard::new(&mut s));
    let action = if live || ["block", "giant", "fire"].contains(&&*opt.view) { action::Action::new(&mut s, &isla) } else { None };
    let life = if live || ["life", "faces"].contains(&&*opt.view) { Some(life::Life::new(&mut s)?) } else { None };
    println!("{} pieces, {} shapes, {} million points, {} million triangles; {:.1?}", s.instances.len(), s.protos.len(), points(&s), s.protos.iter().flat_map(|p| &p.lods).map(|l| l.indices.len() / 3).sum::<usize>() / 1_000_000, t.elapsed());

    // one sample is a draft: fewer, smaller maps of the sky light
    let still = Quality::still(opt.size, opt.samples);
    let quality = if opt.samples > 1 { still } else { Quality { sky_views: 8, sky_size: 1024, sun_size: 4096, ..still } };
    let mut room = life.as_ref().map_or_else(Vec::new, |l| l.room.clone());
    if let Some(y) = &yard {
        y.claim(&mut room);
    }
    let mut r = Renderer::new(&s.protos, &s.instances, &room, &yard::material(include_str!("../skyline/material.wgsl")), quality)?;
    if let Some(l) = &life {
        l.sent(&mut s);
    }
    r.day = 1.0;
    if let Some(a) = &action {
        // a house burns with thick, dark smoke
        r.breathe(a.air(), Nature { soot: 7.0, ..Nature::sized(4.0) });
    }
    let life = match life {
        Some(life) if live => {
            r.distance_haze(0.00009);
            let yard = yard.ok_or("the window has a yard")?;
            return window::open(r, &s, &isla, action, life, yard, opt.size);
        }
        life => life,
    };
    if let Some(life) = life {
        if opt.view == "faces" {
            return faces(&mut r, &s, &isla, life, &opt);
        }
        street(&mut r, &s, &isla, life, yard.as_mut(), &opt, only.as_deref())?;
    }
    if let Some(mut a) = action {
        // the car drives into the house, the giant comes to it or it burns, seen from close by
        let (giant, fire) = (opt.view == "giant", opt.view == "fire");
        let mut shown = s.instances.clone();
        let (from, _) = a.seat();
        let house = a.house();
        let side = (house - from).with_y(0.0).normalize_or(bevy_math::Vec3::X);
        let across = side.cross(bevy_math::Vec3::Y);
        let (eye, to) = if fire {
            (house - side * 17.0 + across * 13.0 + bevy_math::Vec3::Y * 2.4, house + bevy_math::Vec3::Y * 3.6)
        } else if giant { (from + side * 1.0 - across * 1.0 + bevy_math::Vec3::Y * 2.2, house - across * 5.0 + bevy_math::Vec3::Y * 4.8) } else { (from + side * 7.0 + across * 6.5 + bevy_math::Vec3::Y * 1.75, from + side * 14.5 - across * 0.5 + bevy_math::Vec3::Y * 1.15) };
        let v = View { name: "block", cam: look(opt.size, eye.to_array(), to.to_array(), 58.0, 0.0, 0.25, 30_000.0), sun: (house.to_array(), if giant { 90.0 } else { 60.0 }), reach: 1500.0, exposure: 0.50 };
        let sun = Sun { dir: (across * 0.7 - side * 0.5 + bevy_math::Vec3::Y * 0.6).normalize().to_array(), color: [6.2, 5.15, 3.95], ..Default::default() };
        r.distance_haze(0.00013);
        if let Some(y) = &mut yard {
            let mut walls = walls::Walls::new(&s.protos, &s.instances[..y.first], &[land::SEA, land::CROWN]);
            walls.come(eye.xz(), 34.0);
            y.step(eye, &walls, |p| a.covers(p), &r, &mut shown)?;
        }
        if giant {
            a.call();
        } else if fire {
            a.torch(house - side * 20.0 + across * 4.0);
        } else {
            a.aim(22.0);
        }
        let idle = VehicleInput { handbrake: fire, ..Default::default() };
        for (k, t) in if fire { vec![12.0, 30.0] } else if giant { vec![3.3, 3.8, 5.5] } else { vec![0.0, 0.7, 2.0] }.into_iter().enumerate() {
            let clock = Instant::now();
            let steps = ((t - a.block.time) * 60.0).max(1.0);
            while a.block.time < t {
                // the smoke on a picture is at most four seconds old
                a.calm = fire && a.block.time < t - 4.0;
                a.step(1.0 / 60.0, &idle, &mut r, &mut shown)?;
            }
            println!("{:.1} s: {} pieces broken off, car at {:.1} m/s, {:.0} ms a step (fire {:.0}, walls {:.0}, loose pieces {:.0})", a.block.time, a.block.smashed, a.block.car.vel.length(), clock.elapsed().as_secs_f32() * 1000.0 / steps, a.block.fire.ms, a.block.wreck.tally.structure_ms, a.block.wreck.tally.pieces_ms);
            let (img, _) = r.frame(&v, &sun, &[], &shown, |_| true)?;
            img.save(opt.out.join(format!("{}-{k}.png", opt.view)))?;
        }
    }
    for (v, dir) in &views {
        let n = dir.iter().map(|x| x * x).sum::<f32>().sqrt();
        let sun = Sun { dir: dir.map(|x| x / n), color: [6.2, 5.15, 3.95], ..Default::default() };
        r.distance_haze(if v.name == "island" { 0.00004 } else { 0.00013 });
        let (img, [shadow, ms]) = r.frame(v, &sun, &[], &s.instances, |_| true)?;
        img.save(opt.out.join(format!("{}.png", v.name)))?;
        println!("{}: shadow maps {shadow:.0} ms, picture {ms:.0} ms", v.name);
    }
    Ok(())
}
