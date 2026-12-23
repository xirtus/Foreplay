// SPDX-License-Identifier: MPL-2.0
//! Words built from bricks that hold together until something hits them. Physics by rapier.
//! The building-up is a real collapse played backwards; the smash is one played forwards.
use crate::math::*;
use crate::rt::*;
use rapier3d::prelude::*;
use std::collections::HashMap;

struct Pen { polys: Vec<Vec<(f32, f32)>>, s: f32, dx: f32, last: (f32, f32) }
impl ttf_parser::OutlineBuilder for Pen {
    fn move_to(&mut self, x: f32, y: f32) { self.polys.push(vec![]); self.line_to(x, y); }
    fn line_to(&mut self, x: f32, y: f32) { self.last = (x, y); let p = (x * self.s + self.dx, y * self.s); self.polys.last_mut().unwrap().push(p); }
    fn quad_to(&mut self, a: f32, b: f32, x: f32, y: f32) {
        let l = self.last;
        for i in 1..=8 { let t = i as f32 / 8.0; let m = 1.0 - t; let q = (m * m * l.0 + 2.0 * m * t * a + t * t * x, m * m * l.1 + 2.0 * m * t * b + t * t * y); self.polys.last_mut().unwrap().push((q.0 * self.s + self.dx, q.1 * self.s)); }
        self.last = (x, y);
    }
    fn curve_to(&mut self, a: f32, b: f32, c: f32, d: f32, x: f32, y: f32) {
        let l = self.last;
        for i in 1..=10 { let t = i as f32 / 10.0; let m = 1.0 - t; let f = |p: f32, q: f32, r: f32, s: f32| m * m * m * p + 3.0 * m * m * t * q + 3.0 * m * t * t * r + t * t * t * s; let q = (f(l.0, a, c, x), f(l.1, b, d, y)); self.polys.last_mut().unwrap().push((q.0 * self.s + self.dx, q.1 * self.s)); }
        self.last = (x, y);
    }
    fn close(&mut self) {}
}

fn inside(polys: &[Vec<(f32, f32)>], x: f32, y: f32) -> bool {
    let mut w = 0;
    for p in polys {
        for i in 0..p.len() {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            if (a.1 <= y) != (b.1 <= y) {
                let t = (y - a.1) / (b.1 - a.1);
                if a.0 + t * (b.0 - a.0) > x { w += if b.1 > a.1 { 1 } else { -1 }; }
            }
        }
    }
    w != 0
}

/// Outline of a word with capitals `cap` metres high, or `wide` metres wide, and its true width and height.
fn word(font: &[u8], text: &str, cap: Option<f32>, wide: Option<f32>) -> (Vec<Vec<(f32, f32)>>, f32, f32) {
    let f = ttf_parser::Face::parse(font, 0).expect("a font");
    let caph = f.capital_height().map_or(700.0, f32::from);
    let mut x = 0.0;
    let mut pen = Pen { polys: vec![], s: 1.0, dx: 0.0, last: (0.0, 0.0) };
    for c in text.chars() {
        let Some(g) = f.glyph_index(c) else { continue };
        pen.dx = x;
        f.outline_glyph(g, &mut pen);
        x += f32::from(f.glyph_hor_advance(g).unwrap_or(500)) + caph * 0.03;
    }
    let (mut lo, mut hi) = (1e9f32, -1e9f32);
    for p in pen.polys.iter().flatten() { lo = lo.min(p.0); hi = hi.max(p.0); }
    let s = cap.map_or_else(|| wide.unwrap() / (hi - lo), |c| c / caph);
    for p in pen.polys.iter_mut().flatten() { p.0 = (p.0 - lo) * s; p.1 *= s; }
    (pen.polys, (hi - lo) * s, caph * s)
}

#[derive(Clone)]
struct Brick { at: V, half: V, col: V, stuff: Stuff }

const BRICK: (f32, f32) = (0.215, 0.072);

fn lay(polys: &[Vec<(f32, f32)>], w: f32, h: f32, x0: f32, z0: f32, deep: usize, out: &mut Vec<Brick>, tint: V) {
    let rows = (h / BRICK.1).round() as i32;
    let bh = h / rows as f32;
    for r in 0..rows {
        let z = (r as f32 + 0.5) * bh;
        // runs of letter along this course
        let step = 0.01;
        let mut run: Option<f32> = None;
        let n = (w / step) as i32 + 2;
        for i in -1..=n {
            let x = i as f32 * step;
            let on = i < n && inside(polys, x, z);
            match (on, run) {
                (true, None) => run = Some(x),
                (false, Some(a)) => {
                    run = None;
                    let len = x - a;
                    if len < 0.05 { continue; }
                    for d in 0..deep {
                        let off = if (r + d as i32) % 2 == 0 { 0.0 } else { BRICK.0 * 0.5 };
                        // cuts on a shared running bond, dropping slivers
                        let mut cuts = vec![a];
                        let mut c = ((a + off) / BRICK.0).ceil() * BRICK.0 - off;
                        while c < x { if c - cuts.last().unwrap() > 0.055 && x - c > 0.055 { cuts.push(c); } c += BRICK.0; }
                        cuts.push(x);
                        for k in cuts.windows(2) {
                            let s = out.len() as u32 * 31 + 5;
                            let y = (d as f32 - (deep as f32 - 1.0) * 0.5) * 0.108;
                            let t = rnd(s);
                            let col = tint.lerp(tint * V(0.45, 0.42, 0.5), t * t * 0.9).lerp(tint * V(1.25, 1.3, 1.2), rnd(s + 1) * 0.4);
                            out.push(Brick {
                                at: V(x0 + (k[0] + k[1]) * 0.5, y + (rnd(s + 2) - 0.5) * 0.008, z0 + z),
                                half: V((k[1] - k[0]) * 0.5 - 0.003, 0.0515, bh * 0.5 - 0.003),
                                col, stuff: Stuff::Brick,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

type Pose = (V, [V; 3]);

struct Ball { from: f32, y: f32, z: f32, r: f32, speed: f32, start: f32 }
impl Ball {
    /// Swings along the word from the left: lowest in the middle of it, a little slower as it ploughs on.
    fn at(&self, t: f32) -> V {
        let s = t - self.start;
        let x = self.from + self.speed * s * if s > 0.0 { 1.0 - 0.10 * s } else { 1.0 };
        V(x, self.y - 0.05 * x, self.z + 0.020 * x * x)
    }
}

/// Runs the fall. `kick` throws pieces from below instead of using the ball.
fn fall(bricks: &[Brick], ball: Option<&Ball>, kick: bool, secs: f32, fps: u32, sub: u32) -> (Vec<Vec<Pose>>, Vec<Vec<V>>) {
    let mut world = PhysicsWorld::new();
    let dt = 1.0 / (fps * sub) as f32;
    // small steps for small pieces
    let inner = 1;
    world.integration_parameters.dt = dt / inner as f32;
    world.gravity = Vector::new(0.0, 0.0, -9.81);
    world.insert_collider(ColliderBuilder::cuboid(60.0, 60.0, 0.5).translation(Vector::new(0.0, 0.0, -0.5)).friction(0.8).restitution(0.15), None);
    let hs: Vec<RigidBodyHandle> = bricks.iter().map(|b| {
        let (h, _) = world.insert(
            RigidBodyBuilder::fixed().translation(Vector::new(b.at.0, b.at.1, b.at.2)).angular_damping(0.4),
            ColliderBuilder::cuboid(b.half.0, b.half.1, b.half.2).density(1900.0).friction(0.65).restitution(0.12),
        );
        h
    }).collect();
    // who touches whom: the mortar
    let mut near: Vec<Vec<usize>> = vec![vec![]; bricks.len()];
    let mut cells: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    let cell = |v: V| ((v.0 / 0.3).floor() as i32, (v.1 / 0.3).floor() as i32, (v.2 / 0.3).floor() as i32);
    for (i, b) in bricks.iter().enumerate() { cells.entry(cell(b.at)).or_default().push(i); }
    for (i, b) in bricks.iter().enumerate() {
        if b.half.0 > 0.5 { // the long beam: ask everybody
            for (j, c) in bricks.iter().enumerate() { if i != j && touch(b, c) { near[i].push(j); near[j].push(i); } }
            continue;
        }
        let c = cell(b.at);
        for x in -1..=1 { for y in -1..=1 { for z in -1..=1 {
            for &j in cells.get(&(c.0 + x, c.1 + y, c.2 + z)).into_iter().flatten() {
                if j != i && bricks[j].half.0 <= 0.5 && touch(b, &bricks[j]) { near[i].push(j); }
            }
        }}}
    }
    let ballh = ball.map(|b| {
        let (h, _) = world.insert(
            RigidBodyBuilder::kinematic_position_based().translation({ let p = b.at(0.0); Vector::new(p.0, p.1, p.2) }),
            ColliderBuilder::ball(b.r).friction(0.4),
        );
        h
    });
    let mut free = vec![false; bricks.len()];
    let mut frames = vec![];
    let mut tracks = vec![];
    let total = (secs * (fps * sub) as f32) as u32;
    let mut dice = Dice(4242);
    let mut loose = |world: &mut PhysicsWorld, i: usize, v: V, free: &mut Vec<bool>| {
        free[i] = true;
        let b = &mut world.bodies[hs[i]];
        b.set_body_type(RigidBodyType::Dynamic, true);
        b.set_linvel(Vector::new(v.0, v.1, v.2), true);
        let mut s = || (dice.f() - 0.5) * (1.0 + v.len()) * 1.6;
        b.set_angvel(Vector::new(s(), s(), s()), true);
    };
    for step in 0..total {
        let t = step as f32 * dt;
        if let (Some(b), Some(h)) = (ball, ballh) {
            let at = b.at(t);
            world.bodies[h].set_next_kinematic_translation(Vector::new(at.0, at.1, at.2));
            for i in 0..bricks.len() {
                if free[i] { continue; }
                let d = bricks[i].at - at;
                let r = b.r + 0.10 + 0.12 * rnd(i as u32 + 900);
                let near = V((d.0.abs() - bricks[i].half.0.min(9.0)).max(0.0), d.1, d.2).len();
                if near < r { loose(&mut world, i, d.norm() * 2.2 + V(b.speed * (0.20 + 0.35 * rnd(i as u32)), -0.9 * rnd(i as u32 + 5), 0.9), &mut free); }
            }
        }
        if kick {
            for i in 0..bricks.len() {
                let b = &bricks[i];
                // comes apart in a wave from the left, bottom last
                let when = 0.10 + 0.075 * (b.at.0 + 6.0) + 0.10 * rnd(i as u32 * 3) + 0.05 * (3.0 - b.at.2);
                if !free[i] && t >= when {
                    let s = i as u32 * 17;
                    let v = V((rnd(s) - 0.5) * 4.2 + 0.8, (rnd(s + 1) - 0.60) * 6.5, 1.4 + 3.4 * rnd(s + 2));
                    loose(&mut world, i, if b.half.0 > 0.5 { V(0.2, 1.6, 0.8) } else { v }, &mut free);
                }
            }
        } else if step % 2 == 0 && free.iter().any(|f| *f) {
            // what no longer hangs on anything down to the floor lets go; a hard knock also breaks the mortar
            let mut held = vec![false; bricks.len()];
            let mut todo: Vec<usize> = (0..bricks.len()).filter(|&i| !free[i] && bricks[i].at.2 - bricks[i].half.2 < 0.02).collect();
            for &i in &todo { held[i] = true; }
            while let Some(i) = todo.pop() { for &j in &near[i] { if !free[j] && !held[j] { held[j] = true; todo.push(j); } } }
            for i in 0..bricks.len() {
                if free[i] { continue; }
                let gone = near[i].iter().filter(|&&j| free[j]).count();
                let weak = near[i].len() - gone;
                let knock = near[i].iter().filter(|&&j| free[j]).map(|&j| world.bodies[hs[j]].linvel().length()).fold(0.0, f32::max);
                let over = bricks[i].half.0 > 0.5 && gone * 3 > near[i].len();
                if !held[i] || over || (gone > 0 && weak <= 2) || (knock > 3.2 && rnd(i as u32 ^ step) < 0.16) {
                    let v = if over { V(0.3, -0.25, 0.0) } else { V(0.15 + knock * 0.10, -0.1, 0.0) };
                    loose(&mut world, i, v, &mut free);
                }
            }
        }
        let pose = |h: RigidBodyHandle, w: &PhysicsWorld| {
            let b = &w.bodies[h];
            let (p, q) = (b.translation(), *b.rotation());
            let a = |x: f32, y: f32, z: f32| { let v = q * Vector::new(x, y, z); V(v.x, v.y, v.z) };
            (V(p.x, p.y, p.z), [a(1.0, 0.0, 0.0), a(0.0, 1.0, 0.0), a(0.0, 0.0, 1.0)])
        };
        let mut f: Vec<Pose> = hs.iter().map(|h| pose(*h, &world)).collect();
        if let Some(h) = ballh { f.push(pose(h, &world)); }
        // where dust comes from: pieces set loose lately and hard landings
        let mut d = vec![];
        for i in 0..bricks.len() {
            if free[i] && (i + step as usize) % 151 == 0 {
                let v = world.bodies[hs[i]].linvel();
                if v.length() > 1.8 { d.push(f[i].0); }
            }
        }
        tracks.push(d);
        frames.push(f);
        for _ in 0..inner { world.step(); }
    }
    (frames, tracks)
}

fn touch(a: &Brick, b: &Brick) -> bool {
    let d = a.at - b.at;
    let g = |i: usize| d.at(i).abs() - a.half.at(i) - b.half.at(i);
    let (x, y, z) = (g(0), g(1), g(2));
    x < 0.012 && y < 0.02 && z < 0.012 && (x < -0.02) as u8 + (y < -0.02) as u8 + (z < -0.02) as u8 >= 2
}

pub struct Job { pub font: Vec<u8>, pub top: String, pub main: String, pub w: usize, pub h: usize, pub fps: u32, pub spp: u32, pub only: Vec<u32>, pub hold: f32, pub tint: V }

pub fn film(j: &Job, mut out: impl FnMut(u32, Vec<u8>)) {
    let sub = 8u32;
    let mut bricks = vec![];
    let wide = 9.4;
    let (p, w, h) = word(&j.font, &j.main, None, Some(wide));
    let h1 = h;
    lay(&p, w, h, -w / 2.0, 0.0, 2, &mut bricks, j.tint);
    if !j.top.is_empty() {
        let b = 0.10;
        bricks.push(Brick { at: V(0.0, 0.0, h1 + b), half: V(w / 2.0 + 0.10, 0.16, b - 0.002), col: V(0.46, 0.43, 0.39), stuff: Stuff::Stone });
        let (p, w2, h2) = word(&j.font, &j.top, None, Some(wide * 0.985));
        lay(&p, w2, h2, -w2 / 2.0, h1 + 2.0 * b, 2, &mut bricks, V(0.46, 0.35, 0.24));
    }
    let tall = bricks.iter().map(|b| b.at.2).fold(0.0, f32::max);
    eprintln!("{} pieces, {tall:.1} m tall", bricks.len());
    let ball = Ball { from: -w / 2.0 - 0.5, y: 0.0, z: h1 * 0.52, r: 0.70, speed: 12.5, start: 0.34 };
    let build = 2.3;
    let smash = 3.0;
    let (mut up, mut upd) = fall(&bricks, None, true, build, j.fps, sub);
    up.reverse(); upd.reverse();
    let (dn, dnd) = fall(&bricks, Some(&ball), false, smash, j.fps, sub);
    eprintln!("falls worked out");
    let hold = (j.hold * j.fps as f32) as usize;
    let (a, b) = (up.len() / sub as usize, dn.len() / sub as usize);
    let total = a + hold + b;
    let ls = V(-0.62, -0.62, 0.34).norm();
    let light = Light { sun: ls, sunc: V(3.9, 2.55, 1.45), low: V(0.20, 0.150, 0.150), high: V(0.022, 0.042, 0.095), floor: Some(V(0.085, 0.082, 0.085)), shine: 0.09, expose: 0.80 };
    for f in 0..total {
        if !j.only.is_empty() && !j.only.contains(&(f as u32)) { continue; }
        let mut trees = vec![];
        let mut eyes = vec![];
        for s in 0..sub as usize {
            let pose: &Vec<Pose> = if f < a { &up[f * sub as usize + s] } else if f < a + hold { &dn[0] } else { &dn[(f - a - hold) * sub as usize + s] };
            let mut things: Vec<Thing> = bricks.iter().enumerate().map(|(i, b)| Thing {
                at: pose[i].0, ax: pose[i].1, half: b.half, ball: false, col: b.col, stuff: b.stuff, seed: i as u32 * 7 + 1, front: None, back: None, glow: 0.0,
            }).collect();
            if f >= a + hold {
                let c = pose[bricks.len()].0;
                things.push(Thing { at: c, ax: pose[bricks.len()].1, half: V(ball.r, ball.r, ball.r), ball: true, col: V(0.10, 0.10, 0.11), stuff: Stuff::Steel, seed: 5, front: None, back: None, glow: 0.0 });
                // its cable, up to a point far overhead
                let topp = V(0.0, 0.0, 25.0);
                let d = (topp - c).norm();
                let r = d.cross(V(1.0, 0.0, 0.0)).norm();
                things.push(Thing { at: (topp + c) * 0.5, ax: [d.cross(r).norm(), r, d], half: V(0.022, 0.022, (topp - c).len() * 0.5), ball: false, col: V(0.05, 0.05, 0.05), stuff: Stuff::Steel, seed: 11, front: None, back: None, glow: 0.0 });
            }
            trees.push(Tree::new(things));
            let t = (f as f32 + s as f32 / sub as f32) / total as f32;
            let k = ease(t);
            // one long slow move from the left, low, towards the middle
            let ang = mix(-0.40, 0.17, k);
            let r = mix(12.4, 13.6, k);
            let mut at = V(r * ang.sin(), -r * ang.cos(), mix(0.75, 1.5, k));
            let th = f as f32 + s as f32 / sub as f32 - (a + hold) as f32 - (ball.start + 0.04) * j.fps as f32;
            if th > 0.0 { let q = (-th * 0.16).exp() * 0.06; at += V((th * 1.9).sin() * q, 0.0, (th * 2.7).sin() * q); }
            eyes.push(Eye { at, to: V(0.0, 0.0, tall * 0.485), fov: 46.0, lens: 0.02, focus: r });
        }
        // dust that spreads and thins
        let mut puffs = vec![];
        let now = if f < a { f * sub as usize } else if f < a + hold { a * sub as usize } else { (f - a - hold) * sub as usize };
        let (tr, back) = if f < a + hold { (&upd, true) } else { (&dnd, false) };
        for (s, list) in tr.iter().enumerate() {
            let age = if back { s as f32 - now as f32 } else { now as f32 - s as f32 } / (j.fps * sub) as f32;
            if age < 0.0 || age > 2.6 { continue; }
            for (i, p) in list.iter().enumerate() {
                let sd = (s * 131 + i * 17) as u32;
                let r = 0.22 + 1.05 * age.powf(0.6) * (0.6 + 0.8 * rnd(sd));
                let drift = V((rnd(sd + 1) - 0.4) * 0.9, (rnd(sd + 2) - 0.3) * 0.9, 0.22) * age;
                let mut c = *p + drift;
                c.2 = c.2.max(r * 0.35);
                puffs.push(Puff { at: c, r, thick: 0.105 * (1.0 - age / 2.6) * ramp(0.0, 0.12, age) / (0.6 + age), seed: sd });
            }
        }
        out(f as u32, draw(&Shot { trees, eyes, light, pics: &[], puffs, spp: j.spp }, j.w, j.h, f as u32));
    }
}
