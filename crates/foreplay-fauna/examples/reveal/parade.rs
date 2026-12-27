//! Many animals on their way across the savanna, each at its own walk
//! (`foreplay_fauna::Walker`), and one line that passes over all of them.
//!
//! `FRAMES` has for each picture: file, seconds, eye and target from where the
//! herd is, height seen, and from where to where coat, skin, flesh and organs
//! are off.

use crate::beast::{self, Beast};
use crate::slide::{Living, between, matter, number};
use crate::trace::{Corner, Lens, Rng, Scene, Tri};
use crate::{save, scene, stride};
use bevy_math::{Vec2, Vec3, vec3};
use foreplay_fauna::{Intent, Plan, Pose, Walker, bone};
use std::f32::consts::PI;

/// Who comes, how far aside it goes (nearer to the camera is more), and how far ahead.
const HERD: [(&str, fn(u64) -> Plan, f32, f32); 14] = [
    ("elephant", Plan::elephant, -4.2, 0.0),
    ("giraffe", Plan::giraffe, -5.4, 5.6),
    ("hippo", Plan::hippo, -1.6, 4.4),
    ("zebra", Plan::zebra, 0.6, 1.9),
    ("wildebeest", Plan::wildebeest, 0.2, -2.3),
    ("lion", Plan::lion, 1.6, 4.9),
    ("hyena", Plan::hyena, 1.9, -0.6),
    ("bear", Plan::bear, -0.6, 8.0),
    ("wolf", Plan::wolf, 1.8, 7.2),
    ("buffalo", Plan::buffalo, -1.8, -5.0),
    ("camel", Plan::camel, -4.6, -5.8),
    ("tiger", Plan::tiger, 1.5, -4.6),
    ("elk", Plan::elk, -3.4, 9.6),
    ("horse", Plan::horse, -3.6, -9.4),
];
/// All of them keep this pace, metres a second.
const PACE: f32 = 1.35;
const DT: f32 = 1.0 / 240.0;
const EACH: usize = 10;
/// Added to the kinds of what each wears.
const WEARS: u16 = 1000;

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
    let last = shots.iter().map(|s| s.1[0]).fold(0.0, f32::max);
    let only = std::env::var("WHO").ok();
    let herd: Vec<_> = HERD.iter().filter(|h| only.as_ref().is_none_or(|o| o.split(',').any(|n| n == h.0))).collect();
    let mut rng = Rng(7);
    let mut all = Vec::new();
    for (i, (name, plan, aside, ahead)) in herd.iter().enumerate() {
        let plan = plan(5);
        // It is on its way already, and passes its own place at nought.
        let mut w = Walker::new(&plan, vec3(*aside, 0.0, 0.0), 0.0);
        for _ in 0..(4.0 / DT) as usize + 97 * i {
            w.step(DT, &Intent::go(PACE), beast::ground);
        }
        let from = w.pose().joints[bone::LOIN].1.z;
        let mut poses = Vec::new();
        for k in 0..=(last / DT).ceil() as usize {
            // Those that lag or hurry keep their place.
            let lag = PACE * k as f32 * DT + from - w.pose().joints[bone::LOIN].1.z;
            if k % EACH == 0 {
                poses.push(w.pose());
            }
            w.step(DT, &Intent::go((PACE + 0.6 * lag).clamp(0.6, 2.2)), beast::ground);
        }
        // Small ones have finer faces.
        let cell = (0.0065 * (plan.hip / 0.9)).clamp(0.004, 0.018);
        let hairs = number("HAIRS", 160_000.0) as usize;
        let mut it = Living::grown(&plan, name, &poses.iter().step_by(24).collect::<Vec<&Pose>>(), hairs, cell, &mut rng);
        it.lean = true;
        all.push((it, poses, Beast::shell(&plan), *ahead - from));
        said(name);
    }
    let mut world = Vec::new();
    stride::strip(&mut world, -22.0, 24.0 + PACE * last, &mut rng);
    let m = |k: u16, c: &Corner, _: bool, fine: f32| match k {
        WEARS.. => all[(k / WEARS) as usize - 1].2.matter(k % WEARS, c, fine),
        40.. => matter(k, c, fine),
        _ => all[0].2.matter(k, c, fine),
    };
    let sun = (vec3(0.75, 0.62, 0.55), vec3(3.6, 3.1, 2.4) * PI * 0.6, 0.02);
    let veld = stride::veld(sun.0);
    let mut scene = Scene::new(world, &m, &scene::blue, &veld, sun);
    said("sorted");
    for (i, (out, n)) in shots.iter().enumerate() {
        if std::path::Path::new(out).exists() {
            continue;
        }
        let base = Vec3::Z * PACE * n[0];
        let (eye, to) = (base + Vec3::from_slice(&n[1..]), base + Vec3::from_slice(&n[4..]));
        let far = eye.distance(to);
        let lens = Lens { eye, to, view: n[7] / far, open: 0.0, focus: far };
        let gone = [0, 1, 2, 3].map(|k| [n[8 + 2 * k] + base.z, n[9 + 2 * k] + base.z]);
        let x = n[0] / (EACH as f32 * DT);
        // A herd is big: the last picture's makes room for the next.
        scene.peels = Vec::new();
        let (mut peels, mut eyes) = (Vec::new(), Vec::new());
        for (who, (it, poses, _, off)) in all.iter().enumerate() {
            let mut pose = between(poses, x);
            pose.joints.iter_mut().for_each(|j| j.1.z += off);
            // Out of the picture, its shadow too.
            if (pose.joints[bone::LOIN].1.z - to.z).abs() > 0.95 * n[7] + 3.5 {
                continue;
            }
            let (mut own, sight) = it.layers(&pose, (n[0] + 0.37 * who as f32, 0.2, 0.0), gone);
            own[0].tris.iter_mut().for_each(|t| t.kind += WEARS * (who as u16 + 1));
            peels.extend(own);
            let face = pose.joints[bone::HEAD].1.z + 0.15;
            if !(face > gone[3][0] && face < gone[3][1]) {
                eyes.extend(sight);
            }
        }
        scene.peels = peels;
        let nothing = Corner { p: Vec3::Y * -50.0, n: Vec3::Y, colour: Vec3::ZERO, uv: Vec2::ZERO };
        scene.change(vec![eyes, vec![Tri { c: [nothing; 3], kind: beast::EARTH }]]);
        scene.lines = gone.iter().flatten().map(|z| (*z, vec3(1.0, 0.93, 0.80) * number("LINE", 0.9))).collect();
        scene.shot = i as u64;
        save(out, &scene.clean(&lens, size, rays), size.0, number("LIGHT", 0.50));
        said(out);
    }
}
