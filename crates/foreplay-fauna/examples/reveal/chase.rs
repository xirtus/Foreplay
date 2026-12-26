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
use foreplay_fauna::{Head, Intent, Plan, Pose, Walker, bone};
use std::f32::consts::PI;

const DT: f32 = 1.0 / 240.0;
/// Steps between two poses that are kept.
const EACH: usize = 2;
/// Metres a second, of the second lioness at her fastest.
const CHASES: f32 = 12.5;

/// All poses of the zebra, the one that leaps and the one that comes after.
fn act(plans: [&Plan; 3]) -> Vec<[Pose; 3]> {
    let [prey, one, two] = plans;
    let shots = crate::hunt::act_every(one, prey, EACH, number("NEAR", 9.0), number("WARY", 20.0));
    let ground = beast::ground;
    let mut c = Walker::new(two, Vec3::ZERO, 0.0);
    for _ in 0..(4.0 / DT) as usize {
        c.step(DT, &Intent::go(CHASES), ground);
    }
    let start = shots[0].at[0];
    c.bring(vec3(shots[0].at[1].x - 1.7, 0.0, start.z - number("SECOND", 3.4)), 0.0);
    let mut all = Vec::new();
    for (i, s) in shots.iter().enumerate() {
        let [cat, zebra] = [&s.poses[0], &s.poses[1]];
        // The other one comes round to the rump, on the side where nobody is, and slows down.
        let [hips, chest] = [bone::PELVIS, bone::CHEST].map(|b| zebra.joints[b].1);
        let along = (chest - hips).with_y(0.0).normalize_or(Vec3::Z);
        let aside = vec3(along.z, 0.0, -along.x);
        let free = -(cat.joints[bone::LOIN].1 - hips).dot(aside).signum();
        let to = hips + aside * free * 1.5 - along * 1.0;
        let v = (to - c.at).with_y(0.0);
        let far = v.length();
        let moves = shots.get(i + 1).map_or(0.0, |n| n.at[1].distance(s.at[1]) / (EACH as f32 * DT));
        let speed = (moves + 1.6 * (far - 0.4)).clamp(0.0, CHASES - 0.5);
        let ahead = (v.x.atan2(v.z) - c.yaw + PI).rem_euclid(2.0 * PI) - PI;
        let mut comes = Intent::go(speed).head(Head::Look(hips));
        comes.turn = (ahead * 3.0).clamp(-1.8, 1.8) * smooth(0.2, 0.8, far);
        for _ in 0..EACH {
            c.step(DT, &comes, ground);
        }
        all.push([zebra.clone(), cat.clone(), c.pose()]);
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
    let plans = [Plan::zebra(5), Plan::lioness(7).with_jaws().with_toes(), Plan::lioness(8).with_jaws().with_toes()];
    let names = ["zebra", "lioness-7b", "lioness-8b"];
    let poses = act([&plans[0], &plans[1], &plans[2]]);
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
    let veld = stride::veld(sun.0);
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
        // The shutter is open for a 70th of a second of the film, less of it while time runs slow.
        let slow = shots.get(i + 1).map_or(1.0, |s| (s.1[0] - n[0]) * 24.0);
        let ahead = glide((k + 24).min(poses.len() - 1)) - glide(k.saturating_sub(24));
        scene.passes = -ahead / (((k + 24).min(poses.len() - 1) - k.saturating_sub(24)) as f32 * EACH as f32 * DT) * slow / 70.0;
        scene.shot = i as u64;
        save(out, &scene.clean(&lens, size, rays), size.0, number("LIGHT", 0.50));
        said(out);
    }
}

/// Added to the kinds of what a lioness wears.
const LION: u16 = 1000;
