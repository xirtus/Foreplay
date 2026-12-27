// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A cast member in tailored clothes with real folds and real threads.
//!
//! `cargo run --release -p foreplay-persona --example dressed -- OUT.png key=value ...`
//!
//! * who: `who=Luca`; clothes: `wear=OUTFIT`, or `wear=jeans+t-shirt` by name, inner first
//!   (see `foreplay_people::closet`); `list=1` names them all; `under=NAME+NAME` what sits
//!   on the skin (swimwear, leggings); with that alone, `wear=none`; `pick=SEED dressy=0..1`
//!   chooses for you; `neon=SEED` dyes it all in bright colours
//! * pose: `raise` (arms out, degrees), `elbow`, `turn`, `step`
//! * camera: `yaw`, `pitch`, `at=HEIGHT`, `tall=METRES`, `size=W`, `ratio`
//! * `fine=1` cuts the cloth finer once it hangs, `live=1` wrinkles it by moving first
//! * `early=1` cuts it finer before moving: more and smaller folds, but slow
//! * `crumple=METRES` how high the creases of washing are
//! * `walk=SECONDS` lets the quick clothes of a game walk that long first (`motion=run`);
//!   `exact=1` lets the slow ones do the same and says how far apart they are
//! * `keep=FILE` keeps the worn clothes, so that the next picture is quick

#[path = "common/dressing_room.rs"]
mod room;
#[path = "common/living_studio.rs"]
mod studio;

use bevy_math::{Vec2, Vec3};
use foreplay_anatomy::pose::Side;
use foreplay_people::choices::{Choices, Occasion, Piece as Pick};
use foreplay_people::closet::{CLOSE, CLOSET, Garment, OUTFITS, close_fit, dress_up, footwear, garment, neon};
use foreplay_people::fitted::fit;
use foreplay_people::{Dressed, LivingSkin, Motion, Ready};
use foreplay_persona::face_cast::{cast_member, cast_person};
use room::{Clothed, Stand};
use studio::{Camera, Paint, Shot, Subject, write_png};

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

fn clothes(set: &str) -> Vec<&'static Garment> {
    if set == "none" {
        return vec![];
    }
    let names: Vec<&str> = OUTFITS.iter().find(|o| o.0 == set.replace('_', " ")).map_or_else(|| set.split('+').collect(), |o| o.1.to_vec());
    names.into_iter().map(|n| garment(&n.replace('_', " ")).unwrap_or_else(|| panic!("no garment called {n}"))).collect()
}

fn main() {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    // to=night: what they would pick for it themselves, or somebody called id= with their taste
    if let Some(to) = a.iter().find_map(|s| s.strip_prefix("to=")) {
        let of = |k: &str| a.iter().find_map(|s| s.strip_prefix(k));
        let who = cast_member(of("who=").unwrap_or("Luca")).expect("cast member");
        let to = Occasion::ALL.iter().find(|o| o.1 == to).expect("home, day, work, sport, beach, cold or night").0;
        let mut names = [vec![], vec![], vec![]];
        for p in Choices::default().wears(of("id=").unwrap_or(who.name), who.man, to).layers(who.man) {
            match p {
                Pick::Sewn(g) => names[0].push(g.name),
                Pick::Close(c) => names[1].push(c.name),
                Pick::Shoes(f) => names[2].push(f.name),
            }
        }
        let args = ["wear", "under", "shoes"].iter().zip(names).filter(|(k, n)| **k == "wear" || !n.is_empty()).map(|(k, n)| format!("{k}={}", if n.is_empty() { "none".into() } else { n.join("+").replace(' ', "_") }));
        a.extend(args.collect::<Vec<_>>());
    }
    let text = |k: &str| a.iter().filter_map(|s| s.split_once('=')).find(|p| p.0 == k).map(|p| p.1);
    let num = |k: &str, or: f32| text(k).map_or(or, |v| v.parse::<f32>().expect("number"));
    let member = cast_member(text("who").unwrap_or("Luca")).expect("cast member");
    let mut person = cast_person(member).expect("person");
    // The clothes are real, so nothing is painted on the skin.
    person.set_outfit(person.outfit.base_body());
    if text("list").is_some() {
        CLOSET.iter().for_each(|g| println!("{}", g.name));
        CLOSE.iter().for_each(|g| println!("{}", g.name));
        OUTFITS.iter().for_each(|o| println!("{}: {}", o.0, o.1.join(", ")));
    }
    let picked = text("pick").map(|n| dress_up(num("dressy", 0.5), n.parse().expect("number")));
    let set: Vec<&Garment> = picked.as_ref().map_or_else(|| clothes(text("wear").unwrap_or("everyday")), |p| p.0.iter().collect());
    let loud = text("neon").map(|n| neon(&set.iter().map(|g| **g).collect::<Vec<_>>(), n.parse().expect("number")));
    let set: Vec<&Garment> = loud.as_ref().map_or(set, |l| l.iter().collect());
    eprintln!("{}", set.iter().map(|g| g.name).collect::<Vec<_>>().join(", "));

    let mut pose = Motion::Idle.pose(&person.anatomy, 0.0);
    pose.rotate_sym("humerus", Z, num("raise", 0.0));
    for b in ["ulna", "radius"] {
        pose.rotate_side(b, Side::Left, Y, -num("elbow", 0.0));
    }
    for (side, k) in [(Side::Left, 1.0), (Side::Right, -0.7)] {
        pose.rotate_side("femur", side, X, -k * num("step", 0.0));
    }
    let mut body = person.pose(&pose).expect("pose");

    let stood = (pose.clone(), body.clone());
    let mut d = Dressed::new(&person).expect("measures");
    let outfit = OUTFITS.iter().find(|o| text("wear").is_some_and(|w| w.replace('_', " ") == o.0)).map_or("", |o| o.2);
    let pair = footwear(&text("shoes").unwrap_or(outfit).replace('_', " ")).or(picked.as_ref().and_then(|p| p.1));
    if let Some(f) = pair {
        d.leave_room_for_shoes(f.shoe.collar[0]);
    }
    let kept = text("keep").and_then(|f| std::fs::read(f).ok());
    let t = std::time::Instant::now();
    for g in &set {
        // a coarser cut for a quick look
        let g = Garment { design: foreplay_drape::Design { edge: num("edge", g.design.edge), ..g.design }, ..**g };
        if kept.is_some() {
            d.wear_loose(&g.design, &g.fabric);
        } else {
            d.wear(&g.design, &g.fabric);
            eprintln!("{} on, {:.1} s, {} crossings, stretch {:.3?}", g.name, t.elapsed().as_secs_f32(), d.cloth.crossings(), d.cloth.stretch());
        }
    }
    // nets and knits with holes show what is under them
    let under = if set.iter().any(|g| g.fabric == foreplay_drape::Fabric::NET || g.fabric == foreplay_drape::Fabric::ASSUIT) { vec![] } else { d.hidden_skin() };
    let fine = num("fine", 0.0) as usize;
    if let Some(b) = kept {
        (0..fine).for_each(|_| d.finer());
        for (p, c) in d.cloth.at.iter_mut().zip(b.chunks_exact(12)) {
            *p = Vec3::from_array([0, 4, 8].map(|k| f32::from_le_bytes([c[k], c[k + 1], c[k + 2], c[k + 3]])));
        }
    } else {
        let ease = |s: f32| { let s = s.clamp(0.0, 1.0); s * s * (3.0 - 2.0 * s) };
        for k in 0..50 {
            d.step(&person.pose(&Dressed::towards(&pose, ease((k + 1) as f32 / 50.0))).expect("pose"), 1.0 / 60.0);
        }
        let early = num("early", 0.0) as usize;
        (0..early).for_each(|_| d.finer());
        if num("crumple", 0.0) > 0.0 {
            d.crumple(num("crumple", 0.0), 3);
        }
        // Clothes that have been lived in: bend the arms, sit half down, twist, stand up again.
        let live = num("live", 0.0);
        let long = (90.0 * live) as usize;
        for k in 0..long {
            let s = ease((1.0 - (2.0 * (k + 1) as f32 / long as f32 - 1.0).abs()) * 1.3);
            let mut p = pose.clone();
            for (side, m) in [(Side::Left, 1.0), (Side::Right, 0.85)] {
                for b in ["ulna", "radius"] {
                    p.rotate_side(b, side, Y, -80.0 * s * m);
                }
                p.rotate_side("femur", side, X, -62.0 * s * m);
                p.rotate_side("tibia", side, X, 75.0 * s * m);
            }
            p.rotate("lumbar_3", Y, 14.0 * s);
            p.rotate("thoracic_8", Y, 12.0 * s);
            d.step(&person.pose(&p).expect("pose"), 1.0 / 60.0);
        }
        eprintln!("moved, {:.1} s, {} crossings", t.elapsed().as_secs_f32(), d.cloth.crossings());
        for k in 0..num("frames", 40.0) as usize {
            if k > 0 {
                d.step(&body, 1.0 / 60.0);
            }
        }
        for _ in early..fine {
            d.finer();
            for _ in 0..num("settle", 16.0) as usize {
                d.step(&body, 1.0 / 60.0);
            }
        }
        eprintln!("worn, {:.1} s, {} points, {} crossings, stretch {:.3?}", t.elapsed().as_secs_f32(), d.cloth.at.len(), d.cloth.crossings(), d.cloth.stretch());
        for w in d.worn.iter().filter(|w| matches!(w.cut, foreplay_people::Cut::Made(foreplay_drape::Top::Waist { .. }))) {
            // how level the waist is: its height in the middle in front, at the side, and behind
            let at = |x: [f32; 2], back: bool| {
                let on = w.sewn.tris.iter().zip(&w.sewn.flat).zip(&w.sewn.back).filter(|(_, b)| **b == back).flat_map(|((t, q), _)| t.iter().zip(q));
                on.filter(|(_, q)| (x[0]..x[1]).contains(&q.x.abs())).map(|(i, _)| d.cloth.at[*i as usize + w.point].y).fold(f32::MIN, f32::max) * 100.0
            };
            eprintln!("waist: front {:.1} {:.1} {:.1}, back {:.1} {:.1} {:.1} cm", at([0.0, 0.01], false), at([0.05, 0.08], false), at([0.12, 0.15], false), at([0.12, 0.15], true), at([0.05, 0.08], true), at([0.0, 0.01], true));
        }
        if text("where").is_some() {
            for w in &d.worn {
                let mut worst: Vec<(f32, Vec2, Vec3)> = w.sewn.tris.iter().zip(&w.sewn.flat).map(|(t, q)| {
                    let p = t.map(|i| d.cloth.at[i as usize + w.point]);
                    let s = (0..3).map(|k| p[k].distance(p[(k + 1) % 3]) / q[k].distance(q[(k + 1) % 3])).fold(0.0, f32::max);
                    (s, q[0], p[0])
                }).collect();
                worst.sort_by(|a, b| b.0.total_cmp(&a.0));
                worst.iter().step_by(6).take(10).for_each(|w| eprintln!("  {:.2} at {:.3} worn {:.3}", w.0, w.1, w.2));
            }
        }
        if let Some(f) = text("keep") {
            let b: Vec<u8> = d.cloth.at.iter().flat_map(|p| p.to_array()).flat_map(f32::to_le_bytes).collect();
            std::fs::write(f, b).expect("keep");
        }
    }

    let mut covered = under;
    // the same clothes as a game wears them, `walk` seconds after starting to walk
    if let Some(long) = text("walk").map(|v| v.parse::<f32>().expect("seconds")) {
        let motion = match text("motion") { Some("run") => Motion::Run, Some("idle") => Motion::Idle, _ => Motion::Walk };
        let t = std::time::Instant::now();
        let mut quick = Ready::new(&person, &pose, &d).expect("ready");
        let b = quick.to_bytes();
        eprintln!("fitted in {:.1} s, {} knots, {:.1} MB", t.elapsed().as_secs_f32(), quick.cloths.iter().map(|c| c.knots()).sum::<usize>(), b.len() as f32 / 1e6);
        quick = Ready::from_bytes(&b).expect("kept");
        let start = pose.clone();
        d.show(&body, &quick);
        let (mut spent, mut drawn, frames) = (0.0, 0.0, (long * 60.0) as usize);
        let exact = text("exact").is_some();
        for k in 0..=frames {
            // half a second to get going
            let go = motion.pose(&person.anatomy, k as f32 / 60.0);
            let s = (k as f32 / 30.0).min(1.0);
            pose = if s < 1.0 { let mut p = start.scaled(1.0 - s); let g = go.scaled(s); p.joints.extend(g.joints); (0..3).for_each(|i| p.root_translation[i] += g.root_translation[i]); p } else { go };
            let mats = person.bone_matrices(&pose).expect("pose");
            body = person.skin(&mats);
            let t = std::time::Instant::now();
            quick.step(&mats, &body, 1.0 / 60.0);
            spent += t.elapsed().as_secs_f32();
            let t = std::time::Instant::now();
            std::hint::black_box(quick.cloths.iter().map(|c| c.mesh()).collect::<Vec<_>>());
            drawn += t.elapsed().as_secs_f32();
            if exact {
                d.step(&body, 1.0 / 60.0);
            }
        }
        eprintln!("quick cloth {:.2} ms a frame, drawn points {:.2} ms", spent / (frames + 1) as f32 * 1e3, drawn / (frames + 1) as f32 * 1e3);
        if exact {
            for (w, c) in d.worn.iter().zip(&quick.cloths) {
                let mut far: Vec<f32> = c.mesh().0.iter().zip(&d.cloth.at[w.point..]).map(|(a, b)| a.distance(*b)).collect();
                far.sort_by(f32::total_cmp);
                eprintln!("  from the exact cloth: half within {:.1} mm, nine of ten within {:.1} mm", far[far.len() / 2] * 1e3, far[far.len() * 9 / 10] * 1e3);
            }
        } else {
            d.show(&body, &quick);
            covered = quick.covers(&person, &stood.1);
        }
    }

    if set.is_empty() {
        assert!(text("under").is_some(), "wear something: under=... or wear=...");
    }
    let closest: Vec<_> = text("under").map_or(vec![], |t| t.split('+').map(|n| close_fit(&n.replace('_', " ")).unwrap_or_else(|| panic!("nothing called {n}"))).map(|c| (*c, fit(c.fit).expect("fit"))).collect());
    let mut living = LivingSkin::new(&person);
    for _ in 0..8 {
        living.settle(&body);
    }
    let skin = living.settle(&body).iter().map(|p| Vec3::from(*p)).collect();
    let stood = Stand { pose: &stood.0, skin: &stood.1 };
    let mut clothed = Clothed::new(&person, d, set.iter().map(|g| **g).collect(), &closest, pair, stood, text("walk").map(|_| &pose), skin, &covered).expect("clothes");
    clothed.clay = text("paint") == Some("clay");

    let (yaw, pitch) = (num("yaw", 20.0).to_radians(), num("pitch", 3.0).to_radians());
    let dir = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
    let tall = num("tall", 1.95);
    let target = Vec3::new(num("side", 0.0), num("at", 0.90), 0.0);
    let width = num("size", 600.0) as usize;
    let shot = Shot {
        width,
        height: (width as f32 * num("ratio", 1.6)) as usize,
        camera: Camera::look(target + dir * (tall * 3.0).max(0.8), target, tall),
        samples: num("samples", 2.0) as usize,
        split: num("split", 2.0) as u32,
        exposure: num("exposure", 0.9),
        light_yaw: num("light", 0.0).to_radians(),
    };
    let subject = Subject {
        person: &person,
        living: &living,
        skin: clothed.skin.clone(),
        folded: true,
        paint: Paint::Skin,
        cloth: &vec![0.0; person.vertex_colors().len()],
        cloth_colour: Vec3::ZERO,
        hair_strands: num("hair", 60_000.0) as usize,
        look_at: None,
        look: Some(member.params()),
    };
    write_png(std::path::Path::new(&a[0]), shot.width, shot.height, &clothed.shoot(&subject, &shot));
    eprintln!("{} in {:.1} s", a[0], t.elapsed().as_secs_f32());
}
