//! Somebody of the cast breakdances (`foreplay_motion::breaking`). Photographed on the processor.
//!
//!   cargo run --release -p foreplay-showcase --example breaking_stills -- DIR Luca WIDTH HEIGHT RAYS DEGREES ROUND FROM TO STEP
//!
//! ROUND is a number, as in `Round::ALL`, FROM and TO are seconds in it. Every STEP-th picture
//! (60 a second) goes to DIR/ROUND-0000.ppm. The clothes are worn from a second before, so they
//! hang as the movement leaves them.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::using::{Now, Using};
use foreplay_motion::skeleton;
#[path = "/home/user/fp-break/crates/foreplay-motion/src/breaking.rs"]
mod breaking;
mod joints {
    pub use foreplay_motion::joints::*;
}
mod own {
    pub use foreplay_motion::own::skeleton;
    pub fn smooth(x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    }
}
use breaking::{Breaker, Breaking, Round};
use foreplay_motion::skeleton::Globals;
use foreplay_people::User;
use foreplay_showcase::play::people::GamePerson;
use foreplay_showcase::play::things::{OAK, WALNUT};

#[path = "common/photo.rs"]
mod photo;
#[path = "common/set.rs"]
mod set;
#[path = "common/wear.rs"]
mod wear;
use set::*;
use wear::Clothes;
use photo::{Camera, Lamp, Scene, Stuff, noise};

fn room(s: &mut Set) {
    let coat = Stuff::Wood;
    // The floor in boards, the wall behind panelled.
    for i in -26..=26 {
        for k in 0..6 {
            let own = noise(v(i as f32 * 3.7, k as f32 * 8.1, 1.0));
            let (z, x) = (i as f32 * 0.14, (k as f32 - 3.0 + noise(v(i as f32 * 3.7, 5.3, 1.0))) * 1.9);
            s.block(
                v(x, -0.03, z + 0.0015),
                v(x + 1.897, -0.0015 * own, z + 0.1385),
                0.003,
                OAK * (0.5 + 0.55 * own),
                Stuff::Wood,
            );
        }
    }
    s.block(
        v(-6.0, 0.0, -3.4),
        v(6.0, 3.2, -3.2),
        0.01,
        v(0.055, 0.115, 0.10),
        Stuff::Solid {
            rough: 0.55,
            coat: 0.8,
        },
    );
    for i in -8..=8 {
        let x = i as f32 * 0.62;
        s.block(
            v(x + 0.05, 0.22, -3.24),
            v(x + 0.57, 1.02, -3.17),
            0.016,
            WALNUT * 1.3,
            coat,
        );
    }
    s.block(
        v(-6.0, 1.08, -3.24),
        v(6.0, 1.15, -3.13),
        0.012,
        WALNUT * 1.5,
        coat,
    );
    s.block(
        v(-6.0, 0.0, -3.24),
        v(6.0, 0.17, -3.15),
        0.012,
        WALNUT * 1.5,
        coat,
    );
    s.scene.lamps.push(Lamp {
        at: v(-2.8, 2.2, 3.0),
        u: v(0.6, 0.0, 0.5),
        v: Vec3::Y * 0.6,
        light: v(3.6, 3.5, 3.3),
    });
    s.scene.lamps.push(Lamp {
        at: v(0.6, 3.1, 1.2),
        u: Vec3::X * 0.8,
        v: Vec3::Z * 0.5,
        light: v(5.0, 4.3, 3.4),
    });
    s.scene.lamps.push(Lamp {
        at: v(3.4, 1.9, 1.6),
        u: v(0.35, 0.0, -0.75),
        v: Vec3::Y * 0.85,
        light: v(2.3, 2.9, 3.7),
    });
    s.scene.lamps.push(Lamp {
        at: v(-1.0, 2.9, -1.9),
        u: Vec3::X * 0.9,
        v: Vec3::Z * 0.25,
        light: v(6.0, 4.0, 2.3),
    });
    s.scene.sky = [v(0.05, 0.042, 0.036), v(0.07, 0.055, 0.045)];
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    std::fs::create_dir_all(&args[1]).expect("a folder for the pictures");
    let num = |i: usize| args[i].parse::<f32>().unwrap();
    let (w, h, rays) = (num(3) as usize, num(4) as usize, num(5) as u32);
    let round = Round::ALL[num(7) as usize];
    let (from, to, step) = (num(8), num(9), num(10) as usize);
    let mut one = GamePerson::named_in(&args[2], 60_000, |o| *o = o.base_body()).expect("nobody of that name");
    let mut user = User::new(&one.person).unwrap();
    let sk = user.able.build.sk.clone();
    let using = Using::new(&foreplay_motion::knacks::chat(1.0, true), user.able.clone(), 5);
    let mut now = Now::default();
    let mut lands = foreplay_people::lands::Lands::new(&one.person);
    using.at(0.0, &mut now);
    now.held = [None; 2];
    now.meets = 0.0;
    now.items.clear();
    let stands = now.body.clone();
    let breaking = Breaking::new(&sk).unwrap();
    let calm = |c: [f32; 3]| Some(c);
    let man = one.person.recipe.sex > 0.5;
    let (below, above) = (args.get(11).map_or("sweatpants", |s| s), args.get(12).map_or("boxy t-shirt", |s| s));
    let set = vec![(below, calm([0.035, 0.038, 0.045])), (above, calm(if man { [0.02, 0.25, 0.22] } else { [0.40, 0.05, 0.16] }))];
    // Every picture of the dance, 60 a second: one round as it is, or, with another round to get into
    // (argument 13), from the one into the other.
    let dt = 1.0 / 60.0;
    let mut dance: Vec<(Globals, [bool; 5])> = vec![];
    if let Some(next) = args.get(13) {
        let mut one = Breaker::new(&breaking, round, Vec3::ZERO, 1);
        for i in 0..=(to * 60.0) as usize {
            let mut g = Globals::default();
            // He is shown at least the first two seconds of the move before he goes for the next.
            one.wants = Some(if i < 60 * args.get(14).map_or(2, |s| s.parse().unwrap()) { round } else { Round::ALL[next.parse::<usize>().unwrap()] });
            let before = (one.round(), one.changes);
            let on = one.step(&breaking, dt, &mut g);
            if one.changes != before.1 { println!("{:.2} s: {:?} becomes {:?}", i as f32 * dt, before.0, one.round()); }
            dance.push((g, on));
        }
    } else {
        for i in 0..=(to * 60.0) as usize {
            let mut g = Globals::default();
            let on = breaking.pose(round, i as f32 * dt, &mut g);
            dance.push((g, on));
        }
    }
    if std::env::var("SKIN").is_ok() {
        for (i, (g, on)) in dance.iter().enumerate().skip((from * 60.0) as usize).step_by(step) {
            now.body = g.clone();
            for (k, f) in now.fingers.iter_mut().enumerate() { f.curl = if on[2 + k] { 0.05 } else { 0.35 }; }
            let skin = one.person.pose(&lands.pose(&one.person, &mut user, &mut now, *on, dt * step as f32).unwrap()).unwrap();
            let mut low = std::collections::BTreeMap::new();
            for p in &skin {
                let p = Vec3::from(*p);
                let j = (0..sk.len()).min_by(|a, b| g.pos[*a].distance_squared(p).total_cmp(&g.pos[*b].distance_squared(p))).unwrap();
                let e = low.entry(sk.names[j].clone()).or_insert(9.0f32);
                *e = e.min(p.y);
            }
            println!("HEAD {:.2} joint {:.0} skin {:.0}", i as f32 * dt, g.pos[sk.find(&["HeadEnd"]).unwrap()].y * 1e3, low.get("HeadEnd").map_or(9.0, |y| *y) * 1e3);
            let line: Vec<String> = low.iter().filter(|(_, y)| **y < 0.06).map(|(n, y)| format!("{n} {:.0}({:.0})", y * 1e3, g.pos[sk.find(&[n]).unwrap()].y * 1e3)).collect();
            println!("SK {:.2} {:?} {}", i as f32 * dt, on.map(u8::from), line.join(", "));
        }
        return;
    }
    if w == 0 {
        let mut last: Option<Globals> = None;
        for (i, (g, _)) in dance.iter().enumerate().skip((from * 60.0) as usize) {
            let mut line = format!("{:.2}", i as f32 * dt);
            for side in ["Left", "Right"] {
                let at = |n: &str| sk.find(&[&format!("{side}{n}")]).unwrap();
                let hip = g.rot[0].inverse() * g.rot[at("Leg")];
                let way = hip * Vec3::NEG_Y;
                let spun = Quat::from_rotation_arc(Vec3::NEG_Y, way).inverse() * hip;
                let knee = (g.rot[at("Leg")].inverse() * g.rot[at("Shin")]) * Vec3::NEG_Y;
                let fast = last.as_ref().map_or(0.0, |l| l.rot[at("Leg")].angle_between(g.rot[at("Leg")]) / dt);
                line += &format!(" | fold {:.0} side {:.0} spin {:.0} knee {:.0} turns {fast:.0} rad/s", way.z.atan2(-way.y).to_degrees(), way.x.asin().to_degrees(), (2.0 * spun.y.atan2(spun.w)).to_degrees(), knee.y.clamp(-1.0, 1.0).acos().to_degrees().mul_add(-1.0, 180.0));
            }
            if i % 3 == 0 { println!("{line}"); }
            last = Some(g.clone());
        }
        return;
    }
    // The middle of what is shown stands in the middle of the room.
    let (first, last) = ((from * 60.0) as usize, dance.len() - 1);
    let mid = dance[first..=last].iter().map(|(g, _)| g.pos[0]).sum::<Vec3>().with_y(0.0) / (last + 1 - first) as f32;
    // He gets dressed standing: from the last time before that he is on his feet.
    let start = (0..first.saturating_sub(36)).rev().find(|i| { let (g, on) = &dance[*i]; (on[0] || on[1]) && !on[2] && !on[3] && g.pos[0].y > 0.8 }).unwrap_or(0);
    println!("starts at {:.2} s", start as f32 * dt);
    let into = 50;
    let count = into + last - start;
    let mut clothes = Clothes::new(&one.person, &set, "court sneakers", &user.pose(&now), 0.02);
    let body = one.person.pose(&user.pose(&now)).unwrap();
    for _ in 0..60 { clothes.step(&body, dt); }
    let way = num(6).to_radians();
    let look = v(0.0, 0.80, 0.0);
    let (sin, cos) = 0.35f32.sin_cos();
    let eye = look + v(sin * 4.6, 0.25, cos * 4.6);
    let clock = std::time::Instant::now();
    for f in 0..=count {
        let at = start + f.saturating_sub(into);
        let t = at as f32 * dt;
        let (mut g, on) = dance[at].clone();
        let turn = Quat::from_rotation_y(0.35 - way);
        g.pos.iter_mut().for_each(|p| *p = turn * (*p - mid));
        g.rot.iter_mut().for_each(|r| *r = turn * *r);
        // Out of standing into the first picture, only to dress.
        let share = { let x = (f as f32 / into as f32).min(1.0); x * x * (3.0 - 2.0 * x) };
        for j in 0..sk.len() {
            g.rot[j] = stands.rot[j].slerp(g.rot[j], share);
            g.pos[j] = match sk.parents[j] {
                Some(p) => g.pos[p] + g.rot[p] * sk.offsets[j],
                None => stands.pos[j].lerp(g.pos[j], share),
            };
        }
        now.body = g;
        for (k, f) in now.fingers.iter_mut().enumerate() {
            let want = if on[2 + k] { 0.05 } else { 0.35 };
            f.curl += (want - f.curl) * 0.2;
        }
        let spec = lands.pose(&one.person, &mut user, &mut now, if f < into { [true, true, false, false, false] } else { on }, dt).unwrap();
        clothes.step(&one.person.pose(&spec).unwrap(), dt);
        if std::env::var("KNEES").is_ok() && f % 5 == 0 {
            // Does the cloth go all the way round each leg? How far its middle is off the bone (cm).
            let mut line = format!("{t:.2} s:");
            for side in ["Left", "Right"] {
                let at = |n: &str| now.body.pos[sk.find(&[&format!("{side}{n}")]).unwrap()];
                for (name, p) in [("thigh", at("Leg").lerp(at("Shin"), 0.6)), ("knee", at("Shin")), ("shin", at("Shin").lerp(at("Foot"), 0.4))] {
                    let way = (at("Foot") - at("Shin")).normalize();
                    let near: Vec<Vec3> = clothes.points().iter().map(|c| *c - p).filter(|c| c.length() < 0.17 && c.dot(way).abs() < 0.05).collect();
                    let mid = near.iter().sum::<Vec3>() / near.len().max(1) as f32;
                    line += &format!(" {name} {:.0}/{}", mid.length() * 100.0, near.len());
                }
            }
            println!("{line}");
        }
        one.live(&user.face(&now), f as f32 * dt);
        let (skull, turn) = user.skull();
        one.let_hair_fall(turn);
        let shown = at as isize - first as isize;
        if f < into || shown < 0 || shown as usize % step != 0 { continue; }
        let mut skin = one.person.pose(&spec).unwrap();
        let low = skin.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let worn = clothes.draw(&one.person, &spec, &mut skin);
        let mut s = Set { scene: Scene::default() };
        s.person(&one.draws(&skin, skull, turn, Mat4::IDENTITY));
        for c in &worn {
            let n = foreplay_drape::trim::normals(&c.at, &c.tris);
            let look = Stuff::Solid { rough: c.rough, coat: c.coat };
            let dye: Vec<Vec3> = c.at.iter().map(|p| c.colour * (0.93 + 0.14 * noise(*p * 90.0))).collect();
            s.scene.add(&c.at, &n, &dye, c.tris.iter().copied(), |_| look);
        }
        room(&mut s);
        s.scene.ready();
        let bytes = s.scene.photograph(&Camera { eye, target: look, fov: 0.56, lens: 0.0 }, w, h, rays, 1.6);
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        out.extend(bytes);
        std::fs::write(format!("{}/{}-{shown:04}.ppm", args[1], args[7]), out).unwrap();
        println!("{shown}: {t:.2} s, lowest skin {low:.3}, after {:.0} s", clock.elapsed().as_secs_f32());
    }
}
