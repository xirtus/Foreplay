// SPDX-License-Identifier: MPL-2.0
//! Build a car, look at it, wreck it, film it.
//!
//! ```text
//! crumple still SKY.hdr OUT.png [--car NAME] [--without PART,PART] [--open 1] [--gear 0..1] [--expose TIMES] [--eye x,y,z --at x,y,z --fov DEG]
//! crumple parts [--car NAME]
//! crumple book [--car NAME]                             the parts book, in the order the car comes apart
//! crumple crash [--speed M/S] [--deck FILE.key --weigh KG]      numbers only
//! crumple live [SKY.hdr OUT.png] [--car NAME] [--velocity x,y,z --normal x,y,z]    the light version, for playing
//! crumple live SKY.hdr OUT.png --open all|NAME,NAME [--far 0..1] [--until 0]        with its doors open
//! crumple film SKY.hdr OUTDIR [--shots assembly,wall,rear,side,roll,apart] [--every N]
//! crumple ride FILE SKY.hdr OUTDIR [--view side|hood|low]       a drive worked out by foreplay-physics's champagne example
//! ```

mod desk;
mod film;
mod paint;
mod ride;

use bevy_math::{Quat, Vec3};
use desk::{Args, car, picture, size, sky, stage};
use foreplay_crumple::live::{Face, Pattern, STEP, Whose, Wreck};
use foreplay_crumple::rig::Rig;
use foreplay_crumple::strip::Strip;
use foreplay_crumple::tailor::opened;
use foreplay_crumple::trace::{Camera, Scene};
use foreplay_crumple::{deck, lab};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

fn still(a: &Args) -> Result<(), Box<dyn Error>> {
    let mut scene = Scene::default();
    let car = car(a)?;
    // gear that moves: 0 stowed, 1 at work
    let gear = a.number("--gear", 0.0)?;
    let parts = foreplay_crumple::GEAR.iter().find(|g| g.0 == car.name).map_or_else(car.make, |g| (g.1)(gear)).0;
    // doors stand open when asked
    let turn = if a.text("--open").is_some() { opened(car.name, &parts) } else { vec![None; parts.len()] };
    // any other thing that moves, by name, one after the other
    let moves = a.text("--swing").map(|names| {
        let p = Pattern::new(&car);
        names.split(',').map(|n| {
            let d = p.doors.iter().find(|d| d.name == n).unwrap_or_else(|| panic!("no {n} among {:?}", p.doors.iter().map(|d| d.name.as_str()).collect::<Vec<_>>()));
            let with: Vec<String> = p.parts.iter().filter(|x| d.bodies.contains(&x.body)).map(|x| x.name.clone()).collect();
            (with, d.pose(1.0))
        }).collect::<Vec<_>>()
    }).unwrap_or_default();
    for (mut p, turn) in parts.into_iter().zip(turn) {
        let made = p.mesh.points.clone();
        for (_, (q, m)) in moves.iter().filter(|x| x.0.contains(&p.name)) {
            p.mesh = p.mesh.map(|v| *q * v + *m);
        }
        if let Some((o, q)) = turn {
            p.mesh = p.mesh.map(|v| o + q * (v - o));
        }
        if a.text("--without").is_some_and(|w| w.split(',').any(|w| p.name.contains(w))) {
            continue;
        }
        paint::part(&mut scene, &p.name, &p.mesh.points, &made, &p.mesh.tris, &[], p.finish, &car.trim);
    }
    let cam = Camera { eye: a.place("--eye", Vec3::new(3.3, 1.5, 4.2))?, look_at: a.place("--at", Vec3::new(0.0, 0.45, -0.7))?, fov: a.number("--fov", 32.0)?, lens: 0.0 };
    picture(&scene, &sky(a.word(0)?, a.number("--turn", 0.0)?, a.number("--expose", 1.0)?)?, &cam, size(a)?, a.number("--samples", 24.0)? as u32, Path::new(a.word(1)?))
}

fn crash(a: &Args) -> Result<(), Box<dyn Error>> {
    let (mut items, fixes) = match a.text("--deck") {
        Some(d) => lab::ready(&deck::read_deck(std::fs::File::open(d)?)?),
        None => {
            let (p, f) = (car(a)?.make)();
            (p.into_iter().map(Into::into).collect(), f)
        }
    };
    if a.text("--weigh").is_some() {
        // people, instruments and fluids the drawing leaves out ride on the floor
        let short = a.number("--weigh", 0.0)? - items.iter().map(|p| p.mass).sum::<f32>();
        let n = items.iter().filter(|p| p.name.contains("Floor")).count() as f32;
        for p in items.iter_mut().filter(|p| p.name.contains("Floor")) {
            p.mass += short / n;
        }
    }
    let walls = stage(&items);
    let mut r = Rig::new(items, &fixes, walls, Vec3::Z * a.number("--speed", 15.65)?, a.number("--cell", 0.035)?, a.number("--dt", 5.0e-6)?);
    let e0 = r.crash.energy().moving;
    println!("{:.0} kg, {} joints, {} triangles", r.crash.mass(), r.joints.len(), r.crash.state().count());
    let (every, until) = (f64::from(a.number("--every", 0.005)?), f64::from(a.number("--until", 0.1)?));
    let mut was = r.crash.drift().z;
    // how far the middle of the car has gone on since it first touched
    let (mut cabin, mut gone) = (was, 0.0);
    while r.crash.time < until {
        r.run(every);
        let (e, v) = (r.crash.energy(), r.crash.drift().z);
        let c = r.crash.drift_behind(-1.2).z;
        gone += 0.5 * (cabin + c) * every;
        println!("{:5.1} ms  {v:6.2} m/s  {:6.0} kN  cabin {c:6.2} m/s {:5.1} g {gone:.2} m  energy {:.3} (crushed {:.0} kJ)  joints broken {}  torn {}", r.crash.time * 1e3, (was - v) / every * r.crash.mass() * 1e-3, (cabin - c) / every / 9.81, (e.moving + e.crushed + e.rubbed) / e0, e.crushed * 1e-3, r.crash.broken_ties(), r.crash.state().filter(|s| !s.0).count());
        (was, cabin) = (v, c);
    }
    Ok(())
}

/// The light version of a car, run into the same wall, and a picture of what is left.
fn live(a: &Args) -> Result<(), Box<dyn Error>> {
    let car = car(a)?;
    let from = std::time::Instant::now();
    let p = Arc::new(Pattern::new(&car));
    let (lo, hi) = p.bounds;
    println!("{}: {:.0} kg, {:?} nodes, struts, joints, near pairs, {} triangles, {:.1?} to work out", p.name, p.mass, p.size(), p.skin.tris.len(), from.elapsed());
    let turning: Vec<&str> = p.parts.iter().filter(|p| p.wheel == Some(0)).map(|p| p.name.as_str()).collect();
    println!("tyre {:.3?}, wheels at {:.2?}, turning: {}", p.tyre, p.hubs, turning.join(", "));
    let mut w = Wreck::new(p.clone());
    if let Some(names) = a.text("--open") {
        for (k, d) in p.doors.iter().enumerate() {
            if names == "all" || names.split(',').any(|n| n == d.name) {
                w.swing(k, a.number("--far", 1.0)?);
                let with: Vec<&str> = p.parts.iter().filter(|x| d.bodies.contains(&x.body)).map(|x| x.name.as_str()).collect();
                println!("{} opens, with it: {}", d.name, with.join(", "));
            }
        }
    }
    w.place(Vec3::ZERO, Quat::IDENTITY, a.place("--velocity", Vec3::Z * 15.65)?, Vec3::ZERO);
    let normal = a.place("--normal", Vec3::NEG_Z)?.normalize();
    let far = w.at.iter().map(|x| x.dot(normal)).fold(f32::MAX, f32::min);
    let road = Face { whose: Whose::World, at: Vec3::Y * (lo.y - 0.002), normal: Vec3::Y, velocity: Vec3::ZERO, friction: 0.7 };
    let wall = Face { whose: Whose::World, at: normal * (far - 0.005), normal, velocity: Vec3::ZERO, friction: 0.4 };
    let faces: Vec<_> = (0..w.at.len() as u32).flat_map(|i| [(i, road), (i, wall)]).collect();
    let e0 = w.moving();
    let (mut was, mut spent) = (w.cabin(), std::time::Duration::ZERO);
    let start = w.pose().0;
    let every = 10;
    while w.time < a.number("--until", 0.14)? {
        let t = std::time::Instant::now();
        for _ in 0..every {
            w.step(&faces);
        }
        w.sort_out();
        spent += t.elapsed();
        let c = w.cabin();
        let g = (was - c).length() / (every as f32 * STEP) / 9.81;
        println!("{:5.1} ms  cabin {:6.2} m/s {g:5.1} g  gone {:.2} m  moving {:.2} eaten {:.2}  joints broken {}", w.time * 1e3, c.length(), (w.pose().0 - start).length(), w.moving() / e0, w.eaten / e0, w.broken);
        was = c;
    }
    let steps = w.time / STEP;
    println!("{:.0} us a step, {:.1} ms in all; shorter by {:.2} m", spent.as_secs_f32() * 1e6 / steps, spent.as_secs_f32() * 1e3, (hi.z - lo.z) - { let z = w.at.iter().map(|p| p.z); z.clone().fold(f32::MIN, f32::max) - z.fold(f32::MAX, f32::min) });
    let t = std::time::Instant::now();
    let (points, _) = w.skin();
    println!("{:.1?} to draw", t.elapsed());
    if a.text("--heavy").is_some() {
        let mut l: Vec<_> = p.parts.iter().map(|p| (p.tris.len(), &p.name)).collect();
        l.sort();
        l.iter().rev().take(30).for_each(|(n, name)| println!("{n:7} {name}"));
    }
    let off: Vec<&str> = p.parts.iter().enumerate().filter(|(i, _)| !w.holds(*i)).map(|(_, p)| p.name.as_str()).collect();
    println!("come off: {}", off.join(", "));
    let Ok(sky_file) = a.word(0).map(str::to_owned) else { return Ok(()) };
    if sky_file.starts_with("--") {
        return Ok(());
    }
    let mut scene = Scene::default();
    for (i, part) in p.parts.iter().enumerate() {
        if w.shattered(i) {
            continue;
        }
        let r = part.points.start as usize..part.points.end as usize;
        let tris: Vec<[u32; 3]> = p.skin.tris[part.tris.start as usize..part.tris.end as usize].iter().map(|t| t.map(|i| i - part.points.start)).collect();
        paint::part(&mut scene, &part.name, &points[r.clone()], &p.skin.points[r], &tris, &[], part.finish, &p.trim);
    }
    let cam = Camera { eye: a.place("--eye", Vec3::new(3.3, 1.5, 4.2))?, look_at: a.place("--at", Vec3::new(0.0, 0.45, -0.7))?, fov: a.number("--fov", 32.0)?, lens: 0.0 };
    picture(&scene, &sky(&sky_file, a.number("--turn", 0.0)?, a.number("--expose", 1.0)?)?, &cam, size(a)?, a.number("--samples", 24.0)? as u32, Path::new(a.word(1)?))
}

/// Every part in the order it comes off: number, name, what holds it and what it takes.
fn book(a: &Args) -> Result<(), Box<dyn Error>> {
    let s = Strip::of(&car(a)?);
    for (n, &i) in s.order.iter().enumerate() {
        let c = &s.cards[i as usize];
        let held: Vec<String> = s.undo(i).into_iter().map(|(h, k)| format!("{k} x {}", h.tool())).collect();
        println!("{:4}  {:10} {:42} {:6.1} kg  {:20} {}", n + 1, c.number, c.label, c.kg, Strip::page(c.page), held.join(", "));
    }
    println!("{} parts, {} bolts, clips and welds", s.cards.len(), s.fasteners.len());
    Ok(())
}

/// What the car is made of, one line a part.
fn parts(a: &Args) -> Result<(), Box<dyn Error>> {
    let (mut kg, mut n) = (0.0, 0);
    for p in (car(a)?.make)().0 {
        let (lo, hi) = p.mesh.points.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
        let d = hi - lo;
        println!("{:32} {:6.1} kg {:4.1} mm  {:6} triangles  {:.2} x {:.2} x {:.2} m  middle {:.2}", p.name, p.mass, p.sheet * 1e3, p.mesh.tris.len(), d.x, d.y, d.z, (lo + hi) * 0.5);
        kg += p.mass;
        n += 1;
    }
    println!("{n} parts, {kg:.0} kg");
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    if a.is_empty() {
        return Err("say still, parts, book, crash, live, film or ride".into());
    }
    let what = a.remove(0);
    let a = Args(a);
    match what.as_str() {
        "still" => still(&a),
        "parts" => parts(&a),
        "book" => book(&a),
        "crash" => crash(&a),
        "live" => live(&a),
        "film" => film::film(&a),
        "ride" => ride::ride(&a),
        w => Err(format!("{w}? say still, parts, book, crash, live, film or ride").into()),
    }
}
