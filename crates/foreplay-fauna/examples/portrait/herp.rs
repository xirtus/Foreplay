//! Lizards, frogs and tortoises for the path tracer, on the ground they live
//! on. What they look like is in `foreplay_fauna::herp`.

use crate::eye;
use crate::trace::{Corner, Lens, Matter, Rng, Scene, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::herp::{self, Kind};
use foreplay_fauna::shape::{flow, noise};
use foreplay_fauna::{Body, Intent, Plan, Walker};
use std::f32::consts::{PI, TAU};

const HIDE: u16 = 2;
const EARTH: u16 = 4;
const STONE: u16 = 5;
const HAIR: u16 = 6;

pub fn kind(what: &str) -> Option<(&'static str, &'static Kind)> {
    [
        ("komodo", "Komodo dragon"),
        ("axolotl", "axolotl"),
        ("bullfrog", "American bullfrog"),
        ("toad", "American toad"),
        ("tortoise", "desert tortoise"),
        ("platypus", "platypus"),
        ("pangolin", "ground pangolin"),
        ("bat", "big brown bat"),
    ]
    .into_iter()
    .find(|(short, _)| what.starts_with(short))
    .map(|(short, name)| (short, herp::called(name).expect("a kind")))
}

/// Where each corner of the net is on the animal at rest, for its marks.
struct Hide {
    rest: Vec<[Vec3; 3]>,
    turned: Vec<[Quat; 3]>,
}

fn lay(tris: &mut Vec<Tri>, kind: &'static Kind, plan: &Plan, body: &Body, walks: f32, hairs: usize) -> Hide {
    let pose = if walks > 0.0 {
        let mut one = Walker::new(plan, Vec3::ZERO, 0.0);
        let want = Intent::go(walks);
        for _ in 0..1240 {
            one.step(0.005, &want, |_| 0.0);
        }
        let back = one.at;
        let mut pose = one.pose();
        for j in &mut pose.joints {
            j.1 -= vec3(back.x, 0.0, back.z);
        }
        pose
    } else if kind.name == "big brown bat" {
        herp::furred::stroke(plan, 0.06)
    } else {
        herp::at_ease(plan)
    };
    let mut hide = Hide { rest: Vec::new(), turned: Vec::new() };
    let placed: Vec<(Vec3, Quat)> = body
        .vertices
        .iter()
        .map(|v| {
            let mut p = Vec3::ZERO;
            let mut n = Vec3::ZERO;
            for (b, w) in v.bones.iter().zip(v.weights) {
                if w > 0.0 {
                    let (turn, at) = pose.joints[*b as usize];
                    p += (at + turn * (v.pos - body.rest[*b as usize])) * w;
                    n += turn * v.normal * w;
                }
            }
            (p, Quat::from_rotation_arc(v.normal.normalize(), n.normalize_or(v.normal)))
        })
        .collect();
    let eyes: Vec<_> = body.eyes.iter().map(|e| e.indices.clone()).collect();
    for (t, face) in body.indices.chunks_exact(3).enumerate() {
        if eyes.iter().any(|e| e.contains(&(3 * t))) {
            continue;
        }
        let ids = [face[0], face[1], face[2]].map(|i| i as usize);
        let number = hide.rest.len() as f32;
        hide.rest.push(ids.map(|i| body.vertices[i].pos));
        hide.turned.push(ids.map(|i| placed[i].1));
        let mut k = 0.0;
        tris.push(Tri {
            c: ids.map(|i| {
                let v = &body.vertices[i];
                k += 1.0;
                // The number of the triangle and the corner travel along.
                Corner {
                    p: placed[i].0,
                    n: placed[i].1 * v.normal,
                    colour: vec3((number / 4096.0).floor(), number % 4096.0, v.rough),
                    uv: vec2(f32::from(k == 2.0), f32::from(k == 3.0)),
                }
            }),
            kind: HIDE,
        });
    }
    // Every hair: a thin ribbon that leaves the skin and lies down along it.
    let area = |f: &[u32]| {
        let [a, b, c] = [f[0], f[1], f[2]].map(|i| placed[i as usize].0);
        (b - a).cross(c - a).length() * f32::from(body.vertices[f[0] as usize].hair > 0.0003)
    };
    let all: f32 = body.indices.chunks_exact(3).map(area).sum();
    let mut rng = Rng(11);
    let mut owed = 0.0;
    for f in body.indices.chunks_exact(3) {
        owed += area(f) / all.max(1e-12) * hairs as f32;
        while owed > 1.0 {
            owed -= 1.0;
            let (u, v) = (rng.next(), rng.next());
            let (u, v) = if u + v > 1.0 { (1.0 - u, 1.0 - v) } else { (u, v) };
            let share = [1.0 - u - v, u, v];
            let mix = |g: &dyn Fn(usize) -> Vec3| (0..3).map(|k| g(f[k] as usize) * share[k]).sum::<Vec3>();
            let root = mix(&|i| placed[i].0);
            let n = mix(&|i| placed[i].1 * body.vertices[i].normal).normalize();
            let lie = mix(&|i| placed[i].1 * body.vertices[i].grain).normalize_or(Vec3::NEG_Z);
            let long = mix(&|i| Vec3::splat(body.vertices[i].hair)).x * (0.6 + 0.6 * rng.next());
            let across = n.cross(lie).normalize_or(Vec3::X);
            let clump = 0.45 * noise(root / long * 0.6) + 0.35 * (rng.next() - 0.5);
            let way = (lie + across * clump).normalize();
            let rise = 0.30 + 0.35 * rng.next();
            let colour = mix(&|i| body.vertices[i].colour) * (0.70 + 0.60 * rng.next());
            let at = |t: f32| root + way * long * t + n * long * (rise * t - 0.55 * rise * t * t) - n * 0.03 * long;
            let wide = long * 0.011 + 0.000_012;
            for k in 0..3 {
                let (a, b) = (k as f32 / 3.0, (k + 1) as f32 / 3.0);
                let side = |t: f32| across * wide * (1.0 - 0.85 * t);
                let (p, q) = (at(a), at(b));
                let c = |p: Vec3, t: f32| Corner { p, n: (n + 0.4 * way).normalize(), colour: colour * (0.55 + 0.65 * t), uv: vec2(0.0, t) };
                let (p0, p1, q0, q1) = (c(p - side(a), a), c(p + side(a), a), c(q - side(b), b), c(q + side(b), b));
                tris.push(Tri { c: [p0, p1, q1], kind: HAIR });
                tris.push(Tri { c: [p0, q1, q0], kind: HAIR });
            }
        }
    }
    for (i, at) in plan.eyes.into_iter().enumerate() {
        let side = if i == 0 { 1.0 } else { -1.0 };
        let (turn, from) = pose.joints[foreplay_fauna::bone::HEAD];
        let rest = body.rest[foreplay_fauna::bone::HEAD];
        eye::set(
            tris,
            kind.who,
            at,
            [plan.gaze * vec3(side, 1.0, 1.0), Vec3::Z],
            [plan.eye_radius, plan.eye_radius * if kind.open.x > 0.9 { 0.90 } else { 0.80 }],
            |p| from + turn * (p - rest),
        );
    }
    hide
}

fn earth(p: Vec2, size: f32) -> f32 {
    let q = vec3(p.x, 0.0, p.y) / size;
    size * (0.030 * noise(q * 1.7 + 3.0) + 0.010 * noise(q * 7.0) + 0.0042 * noise(q * 25.0) + 0.0020 * noise(q * 70.0))
}

/// Dust and stones, or the white sand of a tank.
fn ground(tris: &mut Vec<Tri>, short: &str, size: f32, flat: f32, rng: &mut Rng) {
    let (a, b) = match short {
        "komodo" | "pangolin" => (vec3(0.330, 0.250, 0.180), vec3(0.200, 0.145, 0.100)),
        "tortoise" => (vec3(0.420, 0.330, 0.245), vec3(0.280, 0.205, 0.145)),
        "axolotl" => (vec3(0.520, 0.440, 0.320), vec3(0.380, 0.310, 0.215)),
        _ => (vec3(0.105, 0.078, 0.052), vec3(0.045, 0.034, 0.024)),
    };
    let wide = 14.0 * size;
    sheet(tris, EARTH, 1500, 1500, |u, v| {
        // Finer in the middle.
        let bend = |t: f32| (t - 0.5) * (0.12 + 3.5 * (t - 0.5) * (t - 0.5)) * 2.0;
        let p = vec2(bend(u), bend(v)) * wide;
        let y = |p: Vec2| earth(p, size) * flat;
        let e = 0.002 * size;
        let n = vec3(y(p - Vec2::X * e) - y(p + Vec2::X * e), 2.0 * e, y(p - Vec2::Y * e) - y(p + Vec2::Y * e));
        let own = 0.5 + 0.5 * noise(vec3(p.x, 1.0, p.y) / size * 4.0) + 0.3 * noise(vec3(p.x, 5.0, p.y) / size * 40.0);
        corner(vec3(p.x, y(p) - 0.004 * size, p.y), n.normalize(), b.lerp(a, own.clamp(0.0, 1.0)))
    });
    let many = if short == "axolotl" { 5200 } else { 3800 };
    for k in 0..many {
        let r = size * if short == "axolotl" { 0.003 + 0.006 * rng.next() } else { 0.004 + 0.045 * rng.next().powi(5) };
        let (a, f) = (rng.next() * TAU, 0.45 + 0.4 * rng.next());
        let far = 2.0 * size * rng.next().sqrt() * if k % 3 == 0 { 2.0 } else { 1.0 };
        let b = rng.next() * TAU;
        let p = vec2(b.cos(), b.sin()) * far;
        if r > 0.012 * size && p.length() < 0.75 * size {
            continue;
        }
        let root = vec3(p.x, earth(p, size) * flat - 0.004 * size, p.y);
        let tint = b_tint(short, rng.next(), rng.next());
        let turn = Quat::from_rotation_y(a);
        let fine = if r > 0.012 * size { (28, 16) } else { (10, 6) };
        sheet(tris, STONE, fine.0, fine.1, |u, v| {
            let (s, c) = (u * TAU).sin_cos();
            let (t, y) = (v * PI).sin_cos();
            let n = vec3(c * t, y, s * t);
            let bump = 1.0 + 0.24 * noise(n * 1.6 + k as f32) + 0.06 * noise(n * 6.0 + k as f32);
            let q = turn * (vec3(n.x * 1.3, n.y * f, n.z) * r * bump);
            corner(root + q + Vec3::Y * r * f * 0.3, turn * vec3(n.x, n.y / f, n.z).normalize(), tint)
        });
    }
}

fn b_tint(short: &str, a: f32, b: f32) -> Vec3 {
    let (one, two) = match short {
        "axolotl" => (vec3(0.56, 0.46, 0.32), vec3(0.36, 0.27, 0.18)),
        "tortoise" => (vec3(0.46, 0.36, 0.28), vec3(0.25, 0.21, 0.18)),
        "komodo" | "pangolin" => (vec3(0.34, 0.26, 0.19), vec3(0.17, 0.14, 0.11)),
        _ => (vec3(0.17, 0.13, 0.095), vec3(0.06, 0.05, 0.042)),
    };
    one.lerp(two, a) * (0.7 + 0.6 * b)
}

/// One of them, on its ground: `NAME`, `-side`, `-head`, `-front`, `-top`.
pub fn picture(what: &str, (w, h): (usize, usize), rays: usize) -> Vec<Vec3> {
    let begun = std::time::Instant::now();
    let (short, kind) = kind(what).expect("one of them");
    let plan = kind.plan(4);
    let [low, high] = kind.room();
    let long = high.z - low.z;
    let near = what.contains("-head") || what.contains("-front");
    let body = plan.grow(long / if near { 1500.0 } else { 900.0 });
    println!("{:.1} s, {} triangles", begun.elapsed().as_secs_f32(), body.indices.len() / 3);
    let mut tris = Vec::new();
    let walks = if short == "komodo" { 0.9 } else if short == "tortoise" { 0.12 } else if short == "pangolin" { 0.35 } else { 0.0 };
    let still = what.contains("-side");
    let hide = lay(&mut tris, kind, &plan, &body, if still { 0.0 } else { walks }, if matches!(short, "platypus" | "bat") { 900_000 } else if short == "pangolin" { 40_000 } else { 0 });
    if short != "bat" {
        ground(&mut tris, short, long * if short == "komodo" { 0.5 } else { 1.0 }, 1.0, &mut Rng(5));
    }
    let water = short == "axolotl";
    let matter = |kind_of: u16, c: &Corner, _: bool, fine: f32| {
        let near = |size: f32| smooth(1.2 * size, 0.3 * size, fine);
        Some(match kind_of {
            HIDE => {
                // Blended numbers are whole again: each corner has the same.
                let t = (c.colour.x.round() * 4096.0 + c.colour.y.round()) as usize;
                let share = [1.0 - c.uv.x - c.uv.y, c.uv.x, c.uv.y];
                let q: Vec3 = (0..3).map(|i| hide.rest[t][i] * share[i]).sum();
                let turn = hide.turned[t][0];
                let claw = (c.colour.z - 0.30).abs() < 0.0004;
                let size = long * 0.0022;
                let e = (0.35 * fine).max(long * 0.000_04);
                let k = near(size);
                let bump = if k > 0.0 && !claw { turn * kind.slant(q, e) } else { Vec3::ZERO };
                let bump = bump - c.n * bump.dot(c.n);
                let dye = kind.dye(q);
                let (colour, wet, thin) = if claw { (vec3(0.045, 0.038, 0.030), 0.6, 0.0) } else { (dye.colour, dye.wet, dye.thin) };
                Matter {
                    colour: colour * (1.0 - 0.6 * thin),
                    through: colour * 0.75 * thin,
                    rough: 0.62 - 0.40 * wet,
                    gloss: 0.030,
                    n: (c.n - bump * k).normalize(),
                    film: Vec2::ZERO,
                }
            }
            HAIR => Matter {
                colour: c.colour * 0.85,
                through: c.colour * 0.35,
                rough: 0.32,
                gloss: 0.045,
                n: c.n,
                film: Vec2::ZERO,
            },
            EARTH | STONE => {
                let q = c.p / long;
                Matter {
                    colour: c.colour * (1.0 + 0.30 * noise(q * 420.0) + 0.18 * noise(q * 90.0)),
                    through: Vec3::ZERO,
                    rough: 0.9,
                    gloss: 0.025,
                    n: (c.n + flow(q * 330.0) * 0.25).normalize(),
                    film: Vec2::ZERO,
                }
            }
            _ => return None,
        })
    };
    let sky = |d: Vec3| {
        let up = d.y.max(0.0);
        if water {
            return vec3(0.16, 0.30, 0.26).lerp(vec3(0.95, 1.10, 1.02), smooth(-0.1, 0.9, d.y));
        }
        vec3(0.95, 0.90, 0.82).lerp(vec3(0.30, 0.46, 0.72), 1.0 - (-3.2 * up).exp())
            * if d.y < 0.0 { vec3(0.38, 0.32, 0.24) } else { Vec3::ONE }
    };
    let backdrop = |d: Vec3| {
        let a = d.x.atan2(d.z);
        let soft = 0.5 + 0.5 * noise(vec3(a * 3.0, d.y * 6.0, 2.0)) + 0.3 * noise(vec3(a * 9.0, d.y * 15.0, 8.0));
        match short {
            "axolotl" => vec3(0.045, 0.110, 0.085).lerp(vec3(0.110, 0.200, 0.150), soft),
            "komodo" | "pangolin" => vec3(0.250, 0.205, 0.130).lerp(vec3(0.330, 0.290, 0.190), soft),
            "bat" => vec3(0.115, 0.215, 0.420).lerp(vec3(0.200, 0.330, 0.540), 0.5 * soft),
            "tortoise" => vec3(0.420, 0.340, 0.250).lerp(vec3(0.330, 0.290, 0.190), soft),
            _ => vec3(0.030, 0.042, 0.018).lerp(vec3(0.105, 0.120, 0.045), soft),
        }
    };
    let sun = match short {
        "axolotl" => (vec3(0.25, 1.0, 0.35).normalize(), vec3(1.5, 1.6, 1.5) * PI, 0.12),
        _ => (vec3(0.62, 0.95, 0.42).normalize(), vec3(3.4, 3.05, 2.5) * PI, 0.012),
    };
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let head = plan.eyes[0] * vec3(0.0, 1.0, 1.0);
    let mid = 0.5 * (low + high) * vec3(0.0, 1.0, 1.0);
    let tall = high.y;
    let (from, to, view) = match what {
        _ if what.contains("-side") => (vec3(4.0 * long, 1.1 * tall, mid.z), vec3(0.0, 0.35 * tall, mid.z), 0.145),
        _ if what.contains("-top") && short != "bat" => (mid + vec3(0.02, 4.0 * long, 0.0), mid, 0.32),
        _ if what.contains("-front") => {
            let far = 14.0 * plan.eyes[0].x.max(0.10 * long);
            (head + vec3(0.12 * far, 0.10 * far, far), head - Vec3::Z * 0.02 * long, 0.42)
        }
        _ if what.contains("-head") => {
            let far = 9.0 * plan.eyes[0].x.max(0.055 * long);
            (head + vec3(0.88 * far, 0.24 * far, 0.62 * far), head - Vec3::Z * 0.030 * long, 0.42)
        }
        "bat" => (mid + vec3(0.55, -1.15, 0.75) * 0.42, mid, 0.42),
        "bat-top" => (mid + vec3(0.02, 0.75, 0.30), mid, 0.24),
        _ => {
            let far = 2.1 * long;
            (mid + vec3(0.86 * far, 0.30 * far, 0.62 * far), mid - Vec3::Y * 0.1 * tall, if short == "komodo" { 0.27 } else { 0.30 })
        }
    };
    let away = (to - from).length();
    let lens = Lens { eye: from, to, view, open: 0.004 * away, focus: away - if near { plan.eyes[0].x * 0.8 } else { 0.0 } };
    scene.picture(&lens, (w, h), rays)
}
