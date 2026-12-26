//! The usual model of a game, a painted shell of few faces with nothing in it,
//! and beside it one of ours, both cut through at the same place.
//!
//! `FRAMES` has for each picture: file, seconds, eye, target, height seen, and
//! where the cut is; all before it is taken away.

use crate::beast::{self, Beast};
use crate::slide::{Living, between, matter, number};
use crate::trace::{Corner, Gone, Lens, Matter, Peel, Rng, Scene, Tri};
use crate::{slide, save, scene, stride};
use bevy_math::{Vec2, Vec3, vec3};
use foreplay_fauna::{Intent, Plan, Walker, bone};
use std::f32::consts::PI;

/// The painted shell.
const PAINT: u16 = 900;
/// How far either stands from the middle.
const ASIDE: f32 = 0.62;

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
    let plan = Plan::zebra(5);
    let last = shots.iter().map(|s| s.1[0]).fold(0.0, f32::max);
    let stands = |x: f32| {
        let mut w = Walker::new(&plan, vec3(x, 0.0, 0.0), 0.0);
        for _ in 0..480 {
            w.step(1.0 / 240.0, &Intent::STAND, beast::ground);
        }
        w
    };
    let mut w = stands(-ASIDE);
    let mut poses = vec![w.pose()];
    for i in 1..=(last * 240.0).ceil() as usize {
        w.step(1.0 / 240.0, &Intent::STAND, beast::ground);
        if i % 10 == 0 {
            poses.push(w.pose());
        }
    }
    let mut rng = Rng(7);
    let mut it = Living::new(&plan, "zebra", &poses.iter().step_by(24).collect::<Vec<_>>(), number("HAIRS", 700_000.0) as usize, &mut rng);
    // Here the bones are drawn under a whole skin too: none may stand out of it.
    slide::tuck(&mut it.inside.bones, &it.worn.body, 0.015);
    said("grown");
    let few = plan.grow(number("COARSE", 0.034));
    let still = few.posed(&stands(ASIDE).pose());
    let shell: Vec<Tri> = few
        .indices
        .chunks(3)
        .map(|t| {
            let p = [t[0], t[1], t[2]].map(|i| still[i as usize].0);
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or(Vec3::Y);
            let n = if n.dot(still[t[0] as usize].1) < 0.0 { -n } else { n };
            let of = |k: usize| Corner { p: p[k], n, colour: few.vertices[t[k] as usize].colour, uv: Vec2::ZERO };
            Tri { c: [of(0), of(1), of(2)], kind: PAINT }
        })
        .collect();
    println!("the shell has {} faces", shell.len());
    let mut world = Vec::new();
    stride::strip(&mut world, -8.0, 8.0, &mut rng);
    let borrowed = Beast::shell(&plan);
    let m = |k: u16, c: &Corner, front: bool, fine: f32| match k {
        // Seen from within it is bare grey.
        PAINT => Some(Matter { colour: if front { c.colour } else { Vec3::splat(0.16) }, through: Vec3::ZERO, rough: 0.55, gloss: 0.04, n: c.n, film: Vec2::ZERO }),
        40.. => matter(k, c, fine),
        _ => borrowed.matter(k, c, fine),
    };
    let sun = (vec3(0.45, 0.62, 0.95), vec3(3.6, 3.1, 2.4) * PI * 0.6, 0.02);
    let round = stride::veld(vec3(sun.0.z, sun.0.y, -sun.0.x));
    let veld = |d: Vec3| round(vec3(d.z, d.y, -d.x));
    let mut scene = Scene::new(world, &m, &scene::blue, &veld, sun);
    said("sorted");
    for (i, (out, n)) in shots.iter().enumerate() {
        if std::path::Path::new(out).exists() {
            continue;
        }
        let pose = &between(&poses, n[0] * 24.0);
        let (eye, to) = (Vec3::from_slice(&n[1..]), Vec3::from_slice(&n[4..]));
        let far = eye.distance(to);
        let lens = Lens { eye, to, view: n[7] / far, open: 0.0, focus: far };
        let cut = [n[8], 9.0];
        let (mut peels, eyes) = it.layers(pose, (n[0], 0.0, 0.0), [cut; 4]);
        // Here all of it is seen where it is cut, and nothing before that.
        let gone = Gone::Slab { way: Vec3::Z, from: cut[0], to: cut[1] };
        for p in &mut peels {
            (p.gone, p.only) = (gone, Gone::Nothing);
        }
        peels[4].solid_all = true;
        // Where the cut goes through all, the skin is only what the rest leaves over.
        let hide = peels.remove(1);
        peels.push(hide);
        let mut empty = Peel::new(shell.clone(), Vec::new(), None);
        empty.gone = gone;
        peels.push(empty);
        scene.peels = peels;
        let nothing = Corner { p: Vec3::Y * -50.0, n: Vec3::Y, colour: Vec3::ZERO, uv: Vec2::ZERO };
        scene.change(vec![eyes, vec![Tri { c: [nothing; 3], kind: beast::EARTH }]]);
        scene.blind = pose.joints[bone::HEAD].1.z + 0.2 > cut[0];
        scene.lines = vec![(cut[0], vec3(1.0, 0.93, 0.80) * number("LINE", 0.9))];
        scene.shot = i as u64;
        save(out, &scene.clean(&lens, size, rays), size.0, number("LIGHT", 0.50));
        said(out);
    }
}
