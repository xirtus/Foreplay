//! Lionesses run down a zebra: who does what is worked out by their own walkers
//! (`foreplay_fauna::Walker`), and the line passes over all of them.
//!
//! `FRAMES` has for each picture: file, seconds, eye and target from the middle
//! of the chase, height seen, and from where to where along the way coat, skin,
//! flesh and organs are off.

use crate::beast::{self, Beast};
use crate::slide::{Living, between, matter, number};
use crate::trace::{Corner, Lens, Rng, Scene, Tri};
use crate::{save, scene, smooth, stride};
use bevy_math::{Vec2, Vec3, vec3};
use foreplay_fauna::{Head, Intent, Part, Plan, Pose, Walker, bone};
use std::f32::consts::PI;

const DT: f32 = 1.0 / 240.0;
/// Steps between two poses that are kept.
const EACH: usize = 2;
/// Metres a second, of the zebra and of the lionesses at their fastest.
const FLEES: f32 = 10.5;
const CHASES: f32 = 12.5;

/// All poses of the zebra, the one that leaps and the one that comes after.
fn act(plans: [&Plan; 3], long: f32) -> Vec<[Pose; 3]> {
    let [prey, one, two] = plans;
    let ground = beast::ground;
    let mut b = Walker::new(prey, Vec3::ZERO, 0.0);
    let run_up = 4.0;
    for _ in 0..(run_up / DT) as usize {
        b.step(DT, &Intent::go(FLEES), ground);
    }
    // They have been running too, from behind and aside.
    let from = |plan: &Plan, off: Vec3| {
        let mut w = Walker::new(plan, Vec3::ZERO, 0.0);
        for _ in 0..(run_up / DT) as usize {
            w.step(DT, &Intent::go(CHASES), ground);
        }
        w.bring(vec3(b.at.x, 0.0, b.at.z) + off, 0.0);
        w
    };
    let side = 1.0;
    let mut a = from(one, vec3(1.15 * side, 0.0, number("BEHIND", -6.0)));
    let mut c = from(two, vec3(-1.6 * side, 0.0, number("BEHIND", -6.0) - 2.6));
    let hit = one.mass / (one.mass + prey.mass);
    let mut struck = None::<f32>;
    let (mut all, mut pulls, mut goes) = (Vec::new(), 0.0f32, false);
    for i in 0..=(long / DT) as usize {
        let t = i as f32 * DT;
        let (paws, bite) = match b.upper().filter(|_| b.fallen() > 0.6) {
            Some(up) => ([b.on(Part::Neck, up), b.on(Part::Shoulder, up)], b.on(Part::Throat, up)),
            None => ([b.on(Part::Shoulder, side), b.on(Part::Withers, -side)], b.on(Part::Neck, side)),
        };
        // Towards where the zebra will be, never into it.
        let turn = |w: &Walker, to: Vec3, most: f32| {
            let v = (to - w.at).with_y(0.0);
            let ahead = v.x.atan2(v.z) - w.yaw;
            let ahead = (ahead + PI).rem_euclid(2.0 * PI) - PI;
            (ahead * 3.0).clamp(-most, most)
        };
        let aim = b.on(Part::Shoulder, side) + vec3(0.55 * side, 0.0, 0.0);
        let near = (b.at.z - a.at.z - 1.2).max(0.0);
        let mut want = Intent::go(if struck.is_some() { 0.0 } else { FLEES + (CHASES - FLEES) * smooth(0.0, 1.2, near).max(0.25) }).head(Head::Look(b.on(Part::Neck, side)));
        want.turn = turn(&a, aim, 0.9);
        if a.leaping().is_none() && !a.holds() && struck.is_none() && t > number("LEAPS", 1.8) {
            // Its paws come down where the shoulders will be by then.
            let mut then = Some(paws.map(|p| p + Vec3::Z * b.speed * 0.5));
            for _ in 0..4 {
                then = then.and_then(|p| a.reaches_in(p)).map(|s| paws.map(|p| p + Vec3::Z * b.speed * s));
            }
            if then.is_some_and(|p| a.leap_on(p)) {
                println!("leaps at {t:.2} s, {:.2} m behind", b.at.z - a.at.z);
            }
        }
        if a.leaping().is_some() || a.holds() {
            a.hold(paws, bite);
            a.beside(b.trunk_of());
        }
        a.step(DT, &want, ground);
        if a.holds() && struck.is_none() {
            struck = Some(t);
            println!("hits at {t:.2} s");
        }
        // It hangs on and hauls until the legs of the other one give.
        if let Some(s) = struck
            && !goes
            && t - s > 0.45 * pulls
        {
            pulls += 1.0;
            let hard = (0.5 * hit + 0.10 * pulls) * (9.81 * prey.hip).sqrt();
            goes = b.grabbed(a.at, hard);
            if goes {
                println!("it falls at {t:.2} s");
            }
        }
        let since = struck.map_or(0.0, |s| t - s);
        b.fights(1.0 - (since - 3.0) / 3.5);
        let mut flees = Intent::go(if struck.is_some() { FLEES * (1.0 - since / 1.2).max(0.0) } else { FLEES });
        flees.alarm = 1.0;
        b.step(DT, &flees, ground);
        // The other one comes round to the rump and slows down.
        let up = b.upper().unwrap_or(-side);
        let to = b.on(Part::Rump, up) + vec3(-1.0 * side, 0.0, -0.5);
        let far = (to - c.at).with_y(0.0).length();
        let speed = if struck.is_none() { FLEES + 0.6 } else { (1.2 * (far - 0.5)).clamp(0.0, FLEES) };
        let mut comes = Intent::go(speed).head(Head::Look(b.on(Part::Rump, -side)));
        comes.turn = turn(&c, to, 1.1 + 1.6 * smooth(6.0, 1.0, speed)) * smooth(0.2, 0.8, far);
        c.step(DT, &comes, ground);
        if i % EACH == 0 {
            all.push([b.pose(), a.pose(), c.pose()]);
        }
    }
    all
}

pub fn draw(size: (usize, usize), rays: usize) {
    let t0 = std::time::Instant::now();
    let said = |s: &str| println!("{s} {:.1} s", t0.elapsed().as_secs_f32());
    let script = std::fs::read_to_string(std::env::var("FRAMES").expect("FRAMES names a file")).expect("the frames");
    let shots: Vec<(&str, Vec<f32>)> = script
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut w = l.split_whitespace();
            (w.next().expect("a file"), w.map(|v| v.parse().expect("a number")).collect())
        })
        .collect();
    let plans = [Plan::zebra(5), Plan::lioness(7).with_jaws(), Plan::lioness(8).with_jaws()];
    let names = ["zebra", "lioness-7", "lioness-8"];
    let poses = act([&plans[0], &plans[1], &plans[2]], number("LONG", 8.0));
    // The middle of the chase, evened over half a second, so that the camera glides.
    let mid: Vec<Vec3> = poses.iter().map(|p| p[0].joints[bone::LOIN].1.lerp(p[1].joints[bone::LOIN].1, 0.35)).collect();
    let glide = |i: usize| {
        let (mut sum, mut all) = (Vec3::ZERO, 0.0);
        for j in i.saturating_sub(120)..(i + 121).min(mid.len()) {
            let k = 1.0 - (j as f32 - i as f32).abs() / 121.0;
            sum += mid[j] * k;
            all += k;
        }
        (sum / all).with_y(0.0)
    };
    for (i, p) in poses.iter().enumerate().step_by(120) {
        println!("{:.1} s: zebra {:.2}, one {:.2}, two {:.2}", i as f32 * EACH as f32 * DT, p[0].joints[bone::LOIN].1, p[1].joints[bone::LOIN].1, p[2].joints[bone::LOIN].1);
    }
    if std::env::var_os("TRY").is_some() {
        return;
    }
    said("run");
    let mut rng = Rng(7);
    let hairs = number("HAIRS", 500_000.0) as usize;
    let mut all: Vec<Living> = (0..3).map(|k| Living::new(&plans[k], names[k], &poses.iter().step_by(60).map(|p| &p[k]).collect::<Vec<_>>(), hairs, &mut rng)).collect();
    all.iter_mut().for_each(|it| it.lean = true);
    said("grown");
    let mut world = Vec::new();
    stride::strip(&mut world, mid[0].z - 12.0, mid[mid.len() - 1].z + 12.0, &mut rng);
    let shells = [Beast::shell(&plans[0]), Beast::shell(&plans[1])];
    // Coats of the lionesses have kinds of their own.
    let m = |k: u16, c: &Corner, _: bool, fine: f32| match k {
        LION.. => shells[1].matter(k - LION, c, fine),
        40.. => matter(k, c, fine),
        _ => shells[0].matter(k, c, fine),
    };
    let sun = (vec3(0.75, 0.62, 0.55), vec3(3.6, 3.1, 2.4) * PI * 0.6, 0.02);
    let veld = |d: Vec3| stride::savanna(d, sun.0);
    let mut scene = Scene::new(world, &m, &scene::blue, &veld, sun);
    said("sorted");
    for (i, (out, n)) in shots.iter().enumerate() {
        if std::path::Path::new(out).exists() {
            continue;
        }
        let x = (n[0] / (EACH as f32 * DT)).min(poses.len() as f32 - 1.001);
        let k = x as usize;
        let base = glide(k).lerp(glide(k + 1), x.fract());
        let (eye, to) = (base + Vec3::from_slice(&n[1..]), base + Vec3::from_slice(&n[4..]));
        let far = eye.distance(to);
        let lens = Lens { eye, to, view: n[7] / far, open: 0.0, focus: far };
        let gone = [0, 1, 2, 3].map(|k| [n[8 + 2 * k] + base.z, n[9 + 2 * k] + base.z]);
        let (mut peels, mut eyes) = (Vec::new(), Vec::new());
        for (who, it) in all.iter().enumerate() {
            let pose = &between(&[poses[k][who].clone(), poses[k + 1][who].clone()], x.fract());
            let (mut own, sight) = it.layers(pose, (n[0] + 0.37 * who as f32, 1.0, 0.0), gone);
            if who > 0 {
                own[0].tris.iter_mut().for_each(|t| t.kind += LION);
            }
            peels.extend(own);
            let face = pose.joints[bone::HEAD].1.z + 0.15;
            if !(face > gone[3][0] && face < gone[3][1]) {
                eyes.extend(sight);
            }
        }
        scene.peels = peels;
        let off = Vec3::Y * -50.0;
        let nothing = Corner { p: off, n: Vec3::Y, colour: Vec3::ZERO, uv: Vec2::ZERO };
        scene.change(vec![eyes, vec![Tri { c: [nothing; 3], kind: beast::EARTH }]]);
        let glow = vec3(1.0, 0.93, 0.80) * number("LINE", 0.9);
        scene.lines = gone.iter().flatten().map(|z| (*z, glow)).collect();
        scene.shot = i as u64;
        save(out, &scene.clean(&lens, size, rays), size.0, number("LIGHT", 0.50));
        said(out);
    }
}

/// Added to the kinds of what a lioness wears.
const LION: u16 = 1000;
