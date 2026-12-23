// SPDX-License-Identifier: MPL-2.0
//! The showcase: a car lies on the ground in parts, puts itself together, and is wrecked.

use crate::desk::{Args, car, picture, size, sky, stage};
use crate::paint;
use bevy_math::{EulerRot, Quat, Vec3};
use foreplay_crumple::rig::{Item, Moment, Rig};
use foreplay_crumple::kit::{Finish, Piece, Trim};
use foreplay_crumple::shape::{Mesh, ease};
use foreplay_crumple::solver::Wall;
use foreplay_crumple::strip::Strip;
use foreplay_crumple::trace::{Camera, Look, Scene};
use std::error::Error;
use std::path::Path;

const FPS: f32 = 24.0;

/// Where a part lies before it is picked up.
struct Bed {
    /// Turn that lays it on its broadest side.
    turn: Quat,
    /// Middle of the part on the car, and on the ground.
    home: Vec3,
    lies: Vec3,
    /// Seconds into the film at which it starts to move.
    start: f32,
}

fn boxed(points: impl Iterator<Item = Vec3>) -> (Vec3, Vec3) {
    points.fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(p), h.max(p)))
}

/// Lay every part out in rows on both sides of the place where the car will stand.
fn lay_out(pieces: &[Piece]) -> Vec<Bed> {
    use std::f32::consts::FRAC_PI_2;
    let mut beds: Vec<(usize, Bed, Vec3)> = pieces.iter().enumerate().map(|(i, p)| {
        let (lo, hi) = boxed(p.mesh.points.iter().copied());
        let d = hi - lo;
        // thin side down; the shell and the bonnet stay the right way up
        let turn = if d.y <= d.x.min(d.z) * 1.4 || d.x.min(d.z) > 0.8 {
            Quat::IDENTITY
        } else if d.x <= d.z {
            Quat::from_rotation_z(if lo.x + hi.x > 0.0 { FRAC_PI_2 } else { -FRAC_PI_2 })
        } else {
            Quat::from_rotation_x(-FRAC_PI_2)
        };
        let home = (lo + hi) * 0.5;
        let (a, b) = boxed(p.mesh.points.iter().map(|p| turn * (*p - home)));
        (i, Bed { turn, home, lies: Vec3::new(0.0, -a.y + 0.002, 0.0), start: 0.0 }, b - a)
    }).collect();
    beds.sort_by(|a, b| (b.2.x * b.2.z).total_cmp(&(a.2.x * a.2.z)).then(a.0.cmp(&b.0)));
    // rows run along the car; each side has its own
    const GAP: f32 = 0.09;
    // longer rows for a car with more to lay out, until the whole is about square
    let mut run = 6.6;
    loop {
        let mut rows: Vec<(f32, f32, f32, f32)> = vec![]; // side, inner edge, depth, how far filled
        let mut edge = [1.25f32, 1.25];
        for (_, bed, d) in &mut beds {
            let row = rows.iter_mut().find(|r| r.2 >= d.x && r.2 < d.x * 2.6 + 0.12 && r.3 + d.z < run);
            let row = if let Some(r) = row { r } else {
                let s = usize::from(edge[1] < edge[0]);
                rows.push((if s == 0 { 1.0 } else { -1.0 }, edge[s], d.x, 0.0));
                edge[s] += d.x + GAP;
                let n = rows.len() - 1;
                &mut rows[n]
            };
            bed.lies.x = row.0 * (row.1 + row.2 * 0.5);
            bed.lies.z = 1.9 + 0.5 * (run - 6.6) - row.3 - d.z * 0.5;
            row.3 += d.z + GAP;
        }
        if edge[0].max(edge[1]) < 1.15 * run {
            break;
        }
        run += 0.7;
    }
    beds.sort_by_key(|b| b.0);
    let mut beds: Vec<Bed> = beds.into_iter().map(|b| b.1).collect();
    // one stage after the other, the parts of a stage in quick succession
    let mut t = 1.6;
    for s in 0..=9 {
        let of: Vec<usize> = (0..pieces.len()).filter(|i| pieces[*i].stage == s).collect();
        if of.is_empty() {
            continue;
        }
        let long = 0.55 + 0.012 * of.len() as f32;
        for (k, i) in of.iter().enumerate() {
            beds[*i].start = t + long * k as f32 / of.len() as f32;
        }
        t += long;
    }
    beds
}

const FLIGHT: f32 = 1.0;

fn assembly(pieces: &[Piece], trim: &Trim, beds: &[Bed], t: f32) -> Scene {
    let mut scene = Scene::default();
    for (p, b) in pieces.iter().zip(beds) {
        let k = ease(0.0, 1.0, (t - b.start) / FLIGHT);
        let up = (k * std::f32::consts::PI).sin() * (0.5 + 0.25 * b.lies.distance(b.home));
        let turn = b.turn.slerp(Quat::IDENTITY, k);
        let at = b.lies.lerp(b.home, k) + Vec3::Y * up;
        let points: Vec<Vec3> = if k >= 1.0 { p.mesh.points.clone() } else { p.mesh.points.iter().map(|q| at + turn * (*q - b.home)).collect() };
        paint::part(&mut scene, &p.name, &points, &p.mesh.points, &p.mesh.tris, &[], p.finish, trim);
    }
    scene
}

/// The car on its way apart: when each part starts to move, and where to.
struct Apart<'a> {
    strip: &'a Strip,
    beds: &'a [Bed],
    start: Vec<f32>,
}

impl<'a> Apart<'a> {
    fn new(strip: &'a Strip, beds: &'a [Bed], long: f32) -> Self {
        let mut start = vec![0.0; beds.len()];
        // a slow first few, so that one can follow, then quicker
        let n = strip.order.len() as f32;
        for (k, &i) in strip.order.iter().enumerate() {
            start[i as usize] = 1.0 + long * (k as f32 / n).powf(0.72);
        }
        Self { strip, beds, start }
    }

    /// Turn and shift of a part, from its place on the car.
    fn pose(&self, i: usize, t: f32) -> (Quat, Vec3) {
        let (c, b) = (&self.strip.cards[i], &self.beds[i]);
        // what is welded to another part goes where that goes, and leaves it there
        let from = |t: f32| c.bench.map_or((Quat::IDENTITY, Vec3::ZERO), |h| self.pose(h as usize, t));
        let s = (t - self.start[i]) / FLIGHT;
        if s <= 0.0 {
            return from(t);
        }
        let (q, v) = from(self.start[i] + FLIGHT);
        let k = ease(0.25, 1.0, s);
        // straight out first, then over to its bed
        let pull = q * c.out * 0.35 * ease(0.0, 0.35, s) * (1.0 - k);
        let middle = q * b.home + v;
        let up = (k * std::f32::consts::PI).sin() * (0.35 + 0.20 * b.lies.distance(middle));
        let at = middle.lerp(b.lies, k) + pull + Vec3::Y * up;
        let turn = q.slerp(b.turn, k);
        (turn, at - turn * b.home)
    }

    fn scene(&self, pieces: &[Piece], trim: &Trim, t: f32) -> Scene {
        let mut scene = Scene::default();
        for (i, p) in pieces.iter().enumerate() {
            let (q, v) = self.pose(i, t);
            let points: Vec<Vec3> = p.mesh.points.iter().map(|p| q * *p + v).collect();
            paint::part(&mut scene, &p.name, &points, &p.mesh.points, &p.mesh.tris, &[], p.finish, trim);
        }
        scene
    }
}

/// A crash barrier on a sled: what hits the car from behind and from the side.
fn sled(at: Vec3, normal: Vec3) -> Mesh {
    let face = Mesh::block(Vec3::new(0.84, 0.34, 0.12), 0.02).moved(Vec3::new(0.0, 0.0, -0.12));
    let body = Mesh::block(Vec3::new(0.70, 0.16, 1.1), 0.03).moved(Vec3::new(0.0, -0.10, -1.36));
    face.with(&body).turned(Quat::from_rotation_arc(Vec3::Z, normal)).moved(at)
}

struct Shot {
    name: &'static str,
    /// Seconds of crash, and of film.
    real: f32,
    film: f32,
    from: Camera,
    to: Camera,
}

fn cam(eye: [f32; 3], at: [f32; 3], fov: f32) -> Camera {
    Camera { eye: Vec3::from(eye), look_at: Vec3::from(at), fov, lens: 0.0 }
}

fn shots() -> Vec<Shot> {
    vec![
        Shot { name: "wall", real: 0.130, film: 3.75, from: cam([4.2, 1.25, 0.6], [0.0, 0.55, -0.4], 38.0), to: cam([3.4, 1.55, -0.6], [0.0, 0.50, -0.1], 38.0) },
        Shot { name: "rear", real: 0.130, film: 3.25, from: cam([3.9, 1.5, -4.4], [0.0, 0.5, -2.0], 38.0), to: cam([3.2, 1.7, -3.9], [0.0, 0.5, -1.2], 38.0) },
        Shot { name: "side", real: 0.200, film: 3.25, from: cam([2.4, 2.4, 3.2], [-0.1, 0.45, -0.7], 42.0), to: cam([3.4, 2.1, 2.7], [0.6, 0.45, -0.7], 42.0) },
        Shot { name: "roll", real: 1.500, film: 6.5, from: cam([6.4, 1.7, 6.4], [0.0, 0.7, -0.8], 34.0), to: cam([4.4, 1.8, 6.0], [0.0, 0.5, -0.8], 34.0) },
    ]
}

/// Set the next hit up; the car stays as the last one left it.
fn arrange(r: &mut Rig, shot: &str) {
    let points = r.crash.points();
    let (lo, hi) = boxed(points.iter().copied().filter(|p| p.y > 0.25 && p.y < 0.9));
    // whatever stood by the car is wheeled away
    let gone = |r: &mut Rig| {
        for w in &mut r.crash.walls[1..] {
            (w.at, w.velocity, w.mass, w.half) = (w.normal * -900.0, Vec3::ZERO, f32::INFINITY, Some((0.1, 0.1)));
        }
    };
    let cart = |at: Vec3, normal: Vec3, speed: f32| Wall { at, normal, half: Some((0.84, 0.34)), velocity: normal * speed, mass: 1400.0, friction: 0.3 };
    match shot {
        "rear" => r.crash.add_wall(cart(Vec3::new(0.0, 0.52, lo.z - 0.02), Vec3::Z, 15.6)),
        "side" => {
            gone(r);
            r.crash.throw(Vec3::ZERO, Vec3::ZERO);
            r.crash.add_wall(cart(Vec3::new(lo.x - 0.02, 0.52, (lo.z + hi.z) * 0.5 + 0.2), Vec3::X, 14.0));
        }
        "roll" => {
            gone(r);
            r.crash.throw(Vec3::new(7.5, 2.6, 0.4), Vec3::new(0.25, 0.2, -5.2));
        }
        _ => {}
    }
}

pub fn film(a: &Args) -> Result<(), Box<dyn Error>> {
    let (sky, out) = (sky(a.word(0)?, a.number("--turn", 0.0)?, a.number("--expose", 1.0)?)?, Path::new(a.word(1)?));
    std::fs::create_dir_all(out)?;
    let want = a.text("--shots").unwrap_or("assembly,wall,rear,side,roll");
    let want = |n: &str| want.split(',').any(|w| w == n);
    let (size, samples, every) = (size(a)?, a.number("--samples", 6.0)? as u32, a.number("--every", 1.0)? as usize);
    let clock = std::time::Instant::now();
    let car = car(a)?;
    let (pieces, fixes) = (car.make)();
    // the cameras are set for a low car; they stand further off from a tall one
    let top = pieces.iter().flat_map(|p| &p.mesh.points).map(|p| p.y).fold(0.0, f32::max);
    let tall = (top / 1.45).max(1.0);
    if want("assembly") {
        let beds = lay_out(&pieces);
        let wide = beds.iter().map(|b| b.lies.x.abs()).fold(0.0, f32::max);
        eprintln!("parts lie out to {wide:.1} m, tall {tall:.2}");
        let back = (wide / 6.8).max(1.0);
        let long = beds.iter().map(|b| b.start).fold(0.0, f32::max) + FLIGHT + 1.2;
        for n in (0..(long * FPS) as usize).step_by(every) {
            let to = out.join(format!("0-assembly-{n:04}.png"));
            if to.exists() {
                continue;
            }
            let t = n as f32 / FPS;
            let k = ease(0.0, 1.0, t / long);
            let turn = Quat::from_euler(EulerRot::YXZ, 0.30 + 0.80 * k, 0.0, 0.0);
            let c = Camera { eye: turn * Vec3::new(0.0, 5.6 - 3.6 * k, 7.9 - 1.9 * k) * (back + (tall - back) * k) + Vec3::new(0.0, 0.0, -0.9), look_at: Vec3::new(0.0, 0.1 + 0.35 * k, -1.0 - 0.2 * k), fov: 50.0 - 14.0 * k, lens: 0.0 };
            picture(&assembly(&pieces, &car.trim, &beds, t), &sky, &c, size, samples, &to)?;
        }
        eprintln!("assembly {:.1} s of film, {:?}", long, clock.elapsed());
    }
    if want("apart") {
        let (beds, strip) = (lay_out(&pieces), Strip::new(car.name, &pieces, &fixes));
        let long = a.number("--long", 10.0)?;
        let apart = Apart::new(&strip, &beds, long);
        let wide = beds.iter().map(|b| b.lies.x.abs()).fold(0.0, f32::max);
        let back = (wide / 6.8).max(1.0);
        let all = long + FLIGHT + 2.0;
        for n in (0..(all * FPS) as usize).step_by(every) {
            let to = out.join(format!("5-apart-{n:04}.png"));
            if to.exists() {
                continue;
            }
            let t = n as f32 / FPS;
            let k = ease(0.0, 0.9, t / all);
            let turn = Quat::from_euler(EulerRot::YXZ, 0.75 - 0.45 * k, 0.0, 0.0);
            let c = Camera { eye: turn * Vec3::new(0.0, 2.2 + 3.6 * k, 6.4 + 1.5 * k) * (tall + (back - tall) * k) + Vec3::new(0.0, 0.0, -0.9), look_at: Vec3::new(0.0, 0.45 - 0.35 * k, -1.2 + 0.2 * k), fov: 38.0 + 12.0 * k, lens: 0.0 };
            picture(&apart.scene(&pieces, &car.trim, t), &sky, &c, size, samples, &to)?;
        }
        eprintln!("apart {all:.1} s of film, {:?}", clock.elapsed());
    }
    let last = shots().iter().rposition(|s| want(s.name));
    let Some(last) = last else { return Ok(()) };
    let items: Vec<Item> = pieces.iter().cloned().map(Item::from).collect();
    let walls = stage(&items);
    let wall_at = walls[1].at;
    let mut r = Rig::new(items, &fixes, walls, Vec3::Z * 15.65, 0.035, 5.0e-6);
    for (i, s) in shots().iter().enumerate().take(last + 1) {
        arrange(&mut r, s.name);
        let frames = (s.film * FPS) as usize;
        let mut kept: Vec<Moment> = vec![];
        for _ in 0..frames {
            kept.push(r.moment());
            r.run(f64::from(s.real) / frames as f64);
            if kept.len().is_multiple_of(10) {
                let fast = r.crash.v.iter().map(|v| v.length()).fold(0.0, f32::max);
                eprintln!("  {} {} of {frames}, {:.0?}, looked for neighbours {} times, fastest {fast:.0} m/s", s.name, kept.len(), clock.elapsed(), r.crash.looks);
            }
        }
        eprintln!("{} worked out, {:?}; {} joints broken", s.name, clock.elapsed(), r.crash.broken_ties());
        if !want(s.name) {
            continue;
        }
        // the camera goes along with a rolling car, smoothly
        let middle: Vec<f32> = kept.iter().map(|m| m.middle().x).collect();
        let along = |n: usize| {
            let near = &middle[n.saturating_sub(14)..(n + 15).min(middle.len())];
            Vec3::X * if s.name == "roll" { near.iter().sum::<f32>() / near.len() as f32 } else { 0.0 }
        };
        for (n, m) in kept.iter().enumerate().step_by(every) {
            // a film that was broken off goes on where it stopped
            let to = out.join(format!("{}-{}-{n:04}.png", i + 1, s.name));
            if to.exists() {
                continue;
            }
            let mut scene = Scene::default();
            for (p, q) in pieces.iter().zip(r.pose_at(m)) {
                paint::part(&mut scene, &p.name, &q.points, &p.mesh.points, &q.tris, &q.worn, p.finish, &car.trim);
            }
            paint::solid(&mut scene, &m.crumb_mesh(), paint::look(Finish::Glass, &car.trim));
            if matches!(s.name, "wall" | "rear") {
                paint::solid(&mut scene, &Mesh::block(Vec3::new(2.4, 0.9, 0.5), 0.02).moved(wall_at.with_y(0.9) + Vec3::Z * 0.5), paint::concrete());
            }
            if let (true, Some(w), Some(at)) = (matches!(s.name, "rear" | "side"), r.crash.walls.get(m.walls.len() - 1), m.walls.last()) {
                paint::solid(&mut scene, &sled(*at, w.normal), Look { base: Vec3::new(0.62, 0.36, 0.02), rough: 0.5, dust: 0.2, ..Look::default() });
            }
            let k = ease(0.0, 1.0, n as f32 / frames as f32);
            let look_at = s.from.look_at.lerp(s.to.look_at, k) + Vec3::Y * 0.5 * (tall - 1.0) + along(n);
            let c = Camera { eye: look_at + (s.from.eye.lerp(s.to.eye, k) - s.from.look_at.lerp(s.to.look_at, k)) * tall, look_at, fov: s.from.fov + (s.to.fov - s.from.fov) * k, lens: 0.0 };
            picture(&scene, &sky, &c, size, samples, &to)?;
        }
        eprintln!("{} drawn, {:?}", s.name, clock.elapsed());
    }
    Ok(())
}
