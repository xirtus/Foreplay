// SPDX-License-Identifier: MPL-2.0
//! Draws a drive that was worked out elsewhere: `foreplay-physics`'s `champagne` example writes
//! down where the car, its wheels, the glasses and the wine are in every frame.

use crate::desk::{Args, picture, size, sky};
use crate::paint;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_crumple::CARS;
use foreplay_crumple::kit::{blob, boxed, turned};
use foreplay_crumple::live::Pattern;
use foreplay_crumple::shape::Mesh;
use foreplay_crumple::trace::{Camera, Look, Scene};
use std::error::Error;
use std::f32::consts::TAU;
use std::path::Path;

/// The coupe, as in the example that moved it.
const TALL: f32 = 0.118;
const RIM: f32 = 0.046;
const BOWL: f32 = 0.076;

struct Frame<'a> {
    lines: Vec<(&'a str, Vec<f32>)>,
}

impl Frame<'_> {
    fn all<'b>(&'b self, what: &'b str) -> impl Iterator<Item = &'b [f32]> {
        self.lines.iter().filter(move |l| l.0 == what).map(|l| &l.1[..])
    }
}

fn place(n: &[f32]) -> (Vec3, Quat) {
    (Vec3::from_slice(n), Quat::from_xyzw(n[3], n[4], n[5], n[6]).normalize())
}

fn coupe() -> Mesh {
    let mut p = vec![[0.0, 0.0], [0.0, 0.034], [0.002, 0.034], [0.005, 0.012], [0.012, 0.005], [0.045, 0.0036], [0.070, 0.0042]];
    p.extend((1..=12).map(|i| { let s = i as f32 / 12.0; [BOWL + (TALL - BOWL) * s, RIM * s.sqrt()] }));
    turned(Vec3::ZERO, Vec3::Y, &p, 32)
}

/// The wine in a glass: its slanted surface out to the wall, and the wall below that.
fn wine(tilt: Vec2, depth: f32) -> Mesh {
    let deep = TALL - BOWL;
    let wall = |a: f32| {
        let d = Vec2::new(a.cos(), a.sin());
        // out along the surface until it meets the bowl
        let mut r = 0.0f32;
        for _ in 0..60 {
            let s = ((depth + tilt.dot(d) * r) / deep).clamp(0.0, 1.0);
            if r + 0.0008 > RIM * 0.985 * s.sqrt() {
                break;
            }
            r += 0.0008;
        }
        (d * r, depth + tilt.dot(d) * r)
    };
    let n = 28;
    Mesh::grid(6, n, |s, t| {
        let (q, y) = wall((t * n as f32).round() / n as f32 * TAU);
        if s < 0.5 {
            let k = s * 2.0;
            Vec3::new(q.x * k, BOWL + depth + (y - depth) * k, q.y * k)
        } else {
            let y = (y * (2.0 - 2.0 * s)).max(0.0);
            let r = (RIM * 0.985 * (y / deep).clamp(0.0, 1.0).sqrt()).min(q.length());
            let d = q.normalize_or_zero() * r;
            Vec3::new(d.x, BOWL + y, d.y)
        }
    })
}

/// A rubber ramp in black and yellow bands.
fn ramp(scene: &mut Scene, r: &[f32]) {
    let [x, z, wide, high, long] = r[..] else { return };
    let bands = 6;
    for k in 0..bands {
        let m = Mesh::grid(10, 20, |s, t| {
            let v = ((k as f32 + s) / bands as f32) * 2.0 - 1.0;
            let u = t * 2.0 - 1.0;
            let y = if u.abs() > 0.999 { 0.0 } else { high * (1.0 - v.abs().powf(1.6)).max(0.0) + 0.006 };
            // studs moulded into the top
            let stud = 0.0025 * ((t * 20.0) as i32 % 2) as f32;
            Vec3::new(x + 0.5 * wide * u, y + stud, z + 0.5 * long * v)
        });
        let base = if k % 2 == 0 { Vec3::new(0.62, 0.36, 0.015) } else { Vec3::splat(0.018) };
        paint::solid(scene, &m, Look { base, rough: 0.7, bump: 0.15, bump_size: 0.004, dust: 0.25, ..Look::default() });
    }
}

/// Concrete barriers along the far side, so that one sees how fast it goes.
fn barriers(scene: &mut Scene, x: f32, z: f32) {
    let shape = [[-0.30, 0.0], [0.30, 0.0], [0.30, 0.075], [0.125, 0.33], [0.080, 0.81], [-0.080, 0.81], [-0.125, 0.33], [-0.30, 0.075]].map(Vec2::from);
    let first = (z / 3.0).floor() as i32;
    for i in first - 6..first + 7 {
        let z = i as f32 * 3.0;
        let m = Mesh::sweep(&[Vec3::new(x, 0.0, z + 0.03), Vec3::new(x, 0.0, z + 2.97)], &shape, true, false, |_| Vec3::Y, |_| 1.0);
        paint::solid(scene, &m, Look { base: Vec3::splat(0.36 + 0.05 * ((i * 7).rem_euclid(5) as f32 / 5.0)), ..paint::concrete() });
    }
}

/// `crumple ride FILE SKY.hdr OUTDIR [--every N] [--from N] [--only N] [--view side|hood|low]`
pub fn ride(a: &Args) -> Result<(), Box<dyn Error>> {
    let text = std::fs::read_to_string(a.word(0)?)?;
    let sky = sky(a.word(1)?, a.number("--turn", 0.0)?, a.number("--expose", 1.0)?)?;
    let out = Path::new(a.word(2)?);
    std::fs::create_dir_all(out)?;
    let mut frames: Vec<Frame> = vec![Frame { lines: vec![] }];
    for l in text.lines() {
        let mut w = l.split(' ');
        let what = w.next().unwrap_or_default();
        if what == "frame" {
            frames.push(Frame { lines: vec![] });
        }
        let n = w.filter_map(|w| w.parse().ok()).collect();
        frames.last_mut().ok_or("no frame")?.lines.push((what, n));
    }
    let name = text.split(' ').nth(1).ok_or("no car")?;
    let car = CARS.iter().find(|c| c.name == name).ok_or("no such car")?;
    let p = Pattern::new(car);
    let set = frames.remove(0);
    let (glass, chip) = (coupe(), Look { base: Vec3::splat(0.96), rough: 0.02, clear: 0.94, ..Look::default() });
    let fizz = Look { base: Vec3::new(0.96, 0.79, 0.38), rough: 0.03, clear: 0.92, ..Look::default() };
    let b = set.all("board").next().ok_or("no board")?;
    let board = boxed(Vec3::from_slice(b), [b[3] + 0.02, b[4], b[5] + 0.02], 0.004);
    let (every, from, only) = (a.number("--every", 1.0)? as usize, a.number("--from", 0.0)? as usize, a.number("--only", 1e9)? as usize);
    let speed = frames.first().map_or(0.0, |f| f.all("body").next().map_or(0.0, |b| b[2]));
    let far = frames.last().and_then(|f| f.all("body").next().map(|b| b[2])).unwrap_or(speed);
    let last = (frames.len().max(2) - 1) as f32;
    for (n, f) in frames.iter().enumerate().skip(from).step_by(every).take(only) {
        let to = out.join(format!("{n:04}.png"));
        if to.exists() {
            continue;
        }
        let mut scene = Scene::default();
        let (at, q) = place(f.all("body").next().ok_or("no body")?);
        let wheels: Vec<(Vec3, Quat)> = f.all("wheel").map(place).collect();
        for part in &p.parts {
            let made = &p.skin.points[part.points.start as usize..part.points.end as usize];
            let points = made.iter().map(|x| match part.wheel {
                Some(w) => wheels[w as usize].0 + wheels[w as usize].1 * (*x - p.hubs[w as usize]),
                None => at + q * *x,
            }).collect::<Vec<_>>();
            let tris: Vec<[u32; 3]> = p.skin.tris[part.tris.start as usize..part.tris.end as usize].iter().map(|t| t.map(|i| i - part.points.start)).collect();
            paint::part(&mut scene, &part.name, &points, made, &tris, &[], part.finish, &p.trim);
        }
        let put = |scene: &mut Scene, m: &Mesh, at: Vec3, q: Quat, k: Look| paint::solid(scene, &m.clone().map(|x| at + q * x), k);
        put(&mut scene, &board, at, q, Look { base: Vec3::splat(0.72), rough: 0.6, ..Look::default() });
        set.all("ramp").filter(|r| (r[1] - at.z).abs() < 14.0).for_each(|r| ramp(&mut scene, r));
        // the camera car keeps its own even pace
        let z = speed + (far - speed) * n as f32 / last;
        for g in f.all("glass") {
            let (at, q) = place(g);
            put(&mut scene, &glass, at, q, chip);
            if g[9] > 0.002 {
                put(&mut scene, &wine(Vec2::new(g[7], g[8]), g[9]), at, q, fizz);
            }
        }
        for d in f.all("drop") {
            let flat = if d[1] < 0.006 { 0.35 } else { 1.0 };
            paint::solid(&mut scene, &blob(Vec3::new(d[3] / flat, d[3] * flat, d[3] / flat)).moved(Vec3::from_slice(d)), fizz);
        }
        for (i, d) in f.all("chip").enumerate() {
            let (s, t) = (d[3], i as f32 * 2.4);
            let lean = if d[1] < 0.006 { 0.15 } else { 1.0 };
            let corner = |k: f32| Vec3::from_slice(d) + Vec3::new((t + k).cos() * s, lean * s * (t * 3.0 + k * 2.0).sin().abs(), (t + k).sin() * s * 0.6);
            let chipped = [corner(0.0), corner(1.9), corner(4.1)];
            paint::put(&mut scene, &chipped, &chipped, &[[0, 1, 2]], chip);
        }
        let view = a.text("--view").unwrap_or("side");
        let (eye, look_at, fov) = match view {
            "hood" => (Vec3::new(-2.7, 1.75, z + 2.5), Vec3::new(-0.05, 1.28, z + 0.05), 21.0),
            "low" => (Vec3::new(-3.4, 0.55, z + 4.2), Vec3::new(-0.1, 0.72, z - 0.6), 36.0),
            _ => (Vec3::new(-10.5, 1.45, z - 1.62), Vec3::new(0.0, 0.86, z - 1.62), 16.5),
        };
        barriers(&mut scene, 4.6, z);
        let cam = Camera { eye, look_at, fov, lens: 0.0 };
        picture(&scene, &sky, &cam, size(a)?, a.number("--samples", 12.0)? as u32, &to)?;
    }
    Ok(())
}
