//! Spiders where they live: on the ground, on a leaf, in their webs. Every
//! hair is the library's own.

use crate::hummingbird_inside::{Clay, look};
use crate::snake::{floor, high, net};
use crate::spider_inside;
use crate::trace::{Corner, Lens, Matter, Rng, Scene, Tri};
use crate::{corner, eye, save, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::bony::soft_noise;
use foreplay_fauna::decapod::{Near, cloud, dots};
use foreplay_fauna::spider::{self, Bit, Hold, Part, Plan, Strand};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

pub const SHELL: u16 = 1300;
pub const HAIR: u16 = 1301;
const METAL: u16 = 1302;
pub const LEAF: u16 = 1303;
const SILK: u16 = 1304;
const GROUND: u16 = 1201;
const STONE: u16 = 1202;
const STRAW: u16 = 1203;

pub fn called(what: &str) -> Option<&'static Plan> {
    spider::ALL.iter().copied().find(|p| {
        what == p.name
            || what
                .strip_prefix(p.name)
                .is_some_and(|v| v.starts_with('-'))
    })
}

/// Where each kind is seen.
#[derive(Clone, Copy, PartialEq)]
enum Home {
    Desert,
    Leaf,
    Orb,
    Tangle,
}

/// A hair: three sides, bent along its way.
pub fn hair(tris: &mut Vec<Tri>, way: [Vec3; 4], wide: f32, colour: Vec3) {
    let run = (way[3] - way[0]).normalize_or(Vec3::Y);
    let x = run.any_orthonormal_vector();
    let y = run.cross(x);
    let ring = [0.0f32, TAU / 3.0, 2.0 * TAU / 3.0].map(|a| x * a.cos() + y * a.sin());
    let size = [1.0, 0.88, 0.55, 0.05];
    let at = |k: usize, i: usize| {
        let mut c = corner(way[k] + ring[i % 3] * wide * size[k], ring[i % 3], colour);
        c.uv = vec2(0.35, 0.0);
        c
    };
    for k in 0..3 {
        for i in 0..3 {
            let [a, b, c, d] = [at(k, i), at(k, i + 1), at(k + 1, i), at(k + 1, i + 1)];
            tris.push(Tri {
                c: [a, b, c],
                kind: HAIR,
            });
            if k < 2 {
                tris.push(Tri {
                    c: [b, d, c],
                    kind: HAIR,
                });
            }
        }
    }
}

/// A thread from place to place.
fn thread(tris: &mut Vec<Tri>, way: &[Vec3], wide: f32) {
    for w in way.windows(2) {
        let run = (w[1] - w[0]).normalize_or(Vec3::Y);
        let x = run.any_orthonormal_vector();
        let y = run.cross(x);
        let at = |p: Vec3, i: usize| {
            let a = i as f32 / 5.0 * TAU;
            let n = x * a.cos() + y * a.sin();
            corner(p + n * wide, n, vec3(0.80, 0.82, 0.86))
        };
        for i in 0..5 {
            let [a, b, c, d] = [at(w[0], i), at(w[0], i + 1), at(w[1], i), at(w[1], i + 1)];
            tris.push(Tri {
                c: [a, b, c],
                kind: SILK,
            });
            tris.push(Tri {
                c: [b, d, c],
                kind: SILK,
            });
        }
    }
}

/// Its pieces, hairs and eyes; `put` lays a place of a bone into the scene.
pub fn build(
    tris: &mut Vec<Tri>,
    plan: &Plan,
    bits: &[Bit],
    put: &(dyn Fn(usize, Vec3) -> Vec3 + Sync),
    fine: f32,
    share: f32,
    gone: &dyn Fn(&Bit, f32, f32) -> bool,
) {
    let big = plan.shell[plan.shell.len() / 2][1];
    for b in bits {
        let (long, round) = b.body.span();
        let step =
            big * if matches!(b.part, Part::Shell | Part::Belly | Part::Hump) {
                0.012
            } else {
                0.022
            } / fine;
        let nu = (round / step).clamp(16.0, 640.0) as usize;
        let nv = (long / step).clamp(16.0, 520.0) as usize;
        let kind = if b.part == Part::Jaw && plan.name == "jumping-spider" {
            METAL
        } else {
            SHELL
        };
        let bone = b.body.bone;
        let from = tris.len();
        let place = |i: usize, j: usize| {
            // Closer together at both ends, where it turns in.
            let t = j as f32 / nv as f32;
            let t = t + 0.6 * (t - 0.5) * t * (1.0 - t) * 4.0 * -0.4;
            (i as f32 / nu as f32, t)
        };
        net(
            tris,
            kind,
            (nu, nv),
            |i, j| {
                let (u, t) = place(i, j);
                let (p, look) = b.skin(plan, u, t);
                (put(bone, p), look)
            },
            |i, j, _| {
                let (u, t) = place(i, j);
                let (p, n) = b.body.form(u, t.clamp(0.002, 0.998));
                put(bone, p + n) - put(bone, p)
            },
        );
        let mut i = 0;
        let kept: Vec<Tri> = tris
            .drain(from..)
            .filter(|_| {
                let k = i / 2;
                i += 1;
                !gone(b, (k % nu) as f32 / nu as f32, (k / nu) as f32 / nv as f32)
            })
            .collect();
        tris.extend(kept);
    }
    if share > 0.0 {
        let eyes = plan.eyes(bits);
        for h in plan.hairs(bits, share) {
            let Strand {
                bone,
                way,
                wide,
                colour,
            } = h;
            // None grows on an eye.
            if bone == 0
                && eyes
                    .iter()
                    .any(|(_, at, _, [ball, _])| at.distance(way[0]) < ball * 1.12)
            {
                continue;
            }
            let k = put(bone, Vec3::X).distance(put(bone, Vec3::ZERO));
            hair(tris, way.map(|p| put(bone, p)), wide * k, colour);
        }
    }
    let o = put(0, Vec3::ZERO);
    for (e, at, gaze, [ball, seen]) in plan.eyes(bits) {
        let k = put(0, Vec3::X).distance(o);
        eye::set(
            tris,
            e.who,
            put(0, at),
            [put(0, gaze) - o, put(0, Vec3::Z) - o],
            [ball * k, seen * k],
            |p| p,
        );
    }
}

/// A leaf that a jumping spider stands on: its height.
pub fn blade(x: f32, z: f32) -> f32 {
    // The mid rib runs aslant below it.
    let (a, b) = (0.80 * x + 0.60 * z + 5.0, -0.60 * x + 0.80 * z);
    let side = a.abs();
    let vein = |s: f32| {
        let d = (b - 0.75 * s + 300.0).rem_euclid(9.0) - 4.5;
        (-(d / 0.55).powi(2)).exp()
    };
    let rib = (-(a / 0.8).powi(2)).exp();
    -0.004 * a * a - 0.0012 * b * b - 0.55 * rib - 0.28 * vein(side) * smooth(0.6, 2.0, side)
        + 0.30 * soft_noise(vec2(x, z) / 7.0)
        + 0.05 * soft_noise(vec2(x, z) / 1.1)
}

pub fn leaf(tris: &mut Vec<Tri>, k: f32) {
    let n = 1100;
    sheet(tris, LEAF, n, n, |u, v| {
        let far = |t: f32| (t * 2.0 - 1.0) * (16.0 + 26.0 * (t * 2.0 - 1.0).powi(2));
        let (x, z) = (far(u), far(v));
        let e = 0.04;
        let cell = |x: f32, z: f32| {
            let (d, _) = dots(vec3(x * 2.4, 0.0, z * 2.4));
            blade(x, z) + 0.050 * smooth(0.55, 0.1, d)
        };
        let n = vec3(
            cell(x - e, z) - cell(x + e, z),
            2.0 * e,
            cell(x, z - e) - cell(x, z + e),
        );
        let (a, b) = (0.80 * x + 0.60 * z + 5.0, -0.60 * x + 0.80 * z);
        let d = (b - 0.75 * a.abs() + 300.0).rem_euclid(9.0) - 4.5;
        let pale = (-(a / 0.7).powi(2))
            .exp()
            .max(0.75 * (-(d / 0.30).powi(2)).exp());
        let (net, own) = dots(vec3(x * 0.9, 0.0, z * 0.9));
        let small = smooth(0.42, 0.62, net) * 0.25;
        let c = vec3(0.075, 0.190, 0.022)
            .lerp(
                vec3(0.120, 0.250, 0.030),
                0.5 + 0.5 * soft_noise(vec2(x, z) / 9.0),
            )
            .lerp(vec3(0.270, 0.380, 0.110), (pale + small).min(1.0))
            * (0.92 + 0.16 * own);
        let mut c = corner(vec3(x, cell(x, z), z) * k, n.normalize(), c);
        c.uv = vec2(0.38, 0.0);
        c
    });
}

pub fn picture(out: &str, what: &str, plan: &'static Plan, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let view = what[plan.name.len()..].trim_start_matches('-');
    let home = match plan.name {
        _ if view == "inside" => Home::Desert,
        "tarantula" => Home::Desert,
        "jumping-spider" => Home::Leaf,
        "orb-weaver" => Home::Orb,
        _ if matches!(
            view,
            "ground" | "inside" | "above" | "side" | "face" | "game" | "far"
        ) =>
        {
            Home::Desert
        }
        _ => Home::Tangle,
    };
    let big = plan.shell.iter().map(|r| r[1]).fold(0.0, f32::max);
    let k = 0.32 / big;
    let ground = |x: f32, z: f32| match home {
        Home::Desert => high(x, z) + 0.6 - high(0.0, 0.0),
        Home::Leaf => blade(x, z),
        _ => 0.0,
    };
    let mut hold = Hold::at_ease(plan, &ground);
    // No two legs stand alike.
    for (i, f) in hold.feet.iter_mut().enumerate() {
        let s = plan.legs[i % 4].foot;
        let r = 0.07 * vec2(s[0], s[1]).length();
        let a = i as f32 * 2.4;
        let (x, z) = (f.x + r * a.sin(), f.z + r * (a * 1.7).cos());
        *f = vec3(x, ground(x, z), z);
    }
    if view == "threat" {
        hold.fangs = 1.0;
    }
    let bones = plan.stand(&hold);
    // Webs hang upright, and the widow below hers.
    let world = match home {
        Home::Orb => Quat::from_rotation_y(0.0) * Quat::from_rotation_x(FRAC_PI_2),
        Home::Tangle => Quat::from_rotation_z(PI),
        _ => Quat::IDENTITY,
    };
    let put = |bone: usize, p: Vec3| {
        let (q, at) = bones[bone];
        world * (at + q * p) * k
    };
    let mut tris = Vec::new();
    let bits = plan.bits();
    if matches!(view, "game" | "far") {
        let near = if view == "far" {
            Near::Far
        } else {
            Near::Close
        };
        let body = plan.grow(near);
        println!("{} faces in a game", body.indices.len() / 3);
        let posed = body.posed(&plan.pose(&hold));
        for t in body.indices.chunks_exact(3) {
            let c = [0, 1, 2].map(|i| {
                let j = t[i] as usize;
                let mut c = corner(
                    world * posed[j].0 * 1000.0 * k,
                    world * posed[j].1,
                    body.vertices[j].colour,
                );
                c.uv = vec2(body.vertices[j].rough, 0.0);
                c
            });
            tris.push(Tri { c, kind: SHELL });
        }
    } else {
        let fine = (w as f32 / 1400.0).clamp(0.5, 1.0);
        let share = if matches!(view, "bare" | "inside") {
            0.0
        } else {
            1.0
        };
        let front = plan.shell[plan.shell.len() - 1][0];
        let open = |b: &Bit, u: f32, t: f32| {
            let low = 1.0 - 2.0 * (u - 0.5).abs();
            view == "inside"
                && match b.part {
                    Part::Shell => low < 0.47 && b.body.form(u, t).0.z < 0.66 * front,
                    Part::Belly => low < 0.48 && (0.02..0.93).contains(&t),
                    Part::Leg => b.body.side > 0.0 && low < 0.46 && (0.03..0.97).contains(&t),
                    Part::Jaw => low < 0.40 && t < 0.80 && plan.name == "tarantula",
                    _ => false,
                }
        };
        build(&mut tris, plan, &bits, &put, fine, share, &open);
        if view == "inside" {
            let mut c = Clay {
                tris: &mut tris,
                mm: k,
            };
            spider_inside::build(&mut c, plan, &|b, p| put(b, p) / k);
        }
    }
    println!(
        "{} triangles of spider, {:.1} s",
        tris.len(),
        start.elapsed().as_secs_f32()
    );
    let mut rng = Rng(5);
    match home {
        Home::Desert => {
            let mut ground = Vec::new();
            let free = |p: Vec2| (p / vec2(1.0, 1.4)).length() - 1.6 * big;
            let clear = |p: Vec2| {
                hold.feet
                    .iter()
                    .map(|f| vec2(f.x, f.z).distance(p) - 0.5)
                    .fold(free(p), f32::min)
            };
            floor(
                &mut ground,
                k,
                &mut rng,
                (w as f32 / 1400.0).clamp(0.4, 1.0),
                &clear,
            );
            let down = Vec3::NEG_Y * high(0.0, 0.0) * k;
            for t in &mut ground {
                for c in &mut t.c {
                    c.p += down;
                }
            }
            tris.extend(ground);
        }
        Home::Leaf => leaf(&mut tris, k),
        Home::Orb => {
            // Spokes from a hub, and a spiral over them.
            let at = |r: f32, a: f32| world * vec3(r * a.sin(), -0.02, r * a.cos()) * k;
            let spokes = 26;
            let turn: Vec<f32> = (0..spokes)
                .map(|i| (i as f32 + 0.5 * (rng.next() - 0.5)) / spokes as f32 * TAU)
                .collect();
            for a in &turn {
                thread(&mut tris, &[at(0.0, *a), at(120.0, *a)], 0.022 * k);
            }
            let ring = |tris: &mut Vec<Tri>, from: f32, to: f32, step: f32, wide: f32| {
                let mut r = from;
                let mut last = None;
                while r < to {
                    for i in 0..spokes {
                        let p = at(r + step * i as f32 / spokes as f32, turn[i]);
                        if let Some(l) = last {
                            // It sags a little towards the hub.
                            let mid = (l + p) * 0.5 * 0.992;
                            thread(tris, &[l, mid, p], wide * k);
                        }
                        last = Some(p);
                    }
                    r += step;
                }
            };
            ring(&mut tris, 1.0, 6.0, 1.1, 0.018);
            ring(&mut tris, 15.0, 70.0, 1.9, 0.020);
        }
        Home::Tangle => {
            // Untidy threads through its feet.
            for f in &hold.feet {
                for _ in 0..2 {
                    let a = rng.next() * TAU;
                    let way = vec3(a.sin(), 0.30 * (rng.next() - 0.5), a.cos()) * 90.0;
                    let p = *f;
                    thread(
                        &mut tris,
                        &[world * (p - way) * k, world * p * k, world * (p + way) * k],
                        0.010 * k,
                    );
                }
            }
        }
    }
    let body = world * hold.body.1 * k;
    let ahead = world * Vec3::Z;
    let up = world * Vec3::Y;
    let left = world * Vec3::X;
    let front = body + ahead * 0.92 * plan.shell[plan.shell.len() - 1][0] * k;
    let whole = body - ahead * 0.55 * big * k;
    let ends =
        plan.shell[plan.shell.len() - 1][0] + plan.waist[2] + plan.belly[plan.belly.len() - 1][0];
    let middle = body + ahead * 0.5 * ends * k;
    let (from, to, wide) = match view {
        "face" => (
            ahead * 2.4 + left * 0.25 + up * 0.42,
            front - up * 0.04,
            0.50,
        ),
        "eye" => (ahead * 2.2 + left * 0.55 + up * 0.75, front, 0.20),
        "side" => (left * 3.4 + ahead * 0.3 + up * 0.5, whole, 1.30),
        "inside" => (up * 4.0 - ahead * 0.5, middle, 1.40),
        "above" => (up * 4.0 + ahead * 0.05, whole, 1.75),
        "hair" => (left * 1.0 + up * 1.4 + ahead * 0.4, whole, 0.25),
        "belly" => (
            up * 2.4 - ahead * 1.0 + left * 0.8,
            body - ahead * 1.4 * big * k,
            0.75,
        ),
        _ if home == Home::Orb => (up * 3.4 - ahead * 0.2 + left * 1.2, whole, 1.75),
        _ if home == Home::Tangle => (-up * 2.6 + left * 2.2 + ahead * 1.4, whole, 1.5),
        _ if home == Home::Leaf => (ahead * 2.7 + left * 1.5 + up * 1.0, body - up * 0.05, 1.05),
        _ => (ahead * 2.9 + left * 1.9 + up * 2.1, whole, 1.55),
    };
    let wood = home != Home::Desert;
    let sky = |d: Vec3| {
        let blue =
            vec3(0.66, 0.72, 0.80).lerp(vec3(0.14, 0.27, 0.54), 1.0 - (-3.0 * d.y.max(0.0)).exp());
        let low = if wood {
            vec3(0.060, 0.090, 0.035)
        } else {
            vec3(0.30, 0.20, 0.13)
        };
        let sky = if wood {
            blue.lerp(vec3(0.20, 0.27, 0.12), smooth(0.7, 0.1, d.y))
        } else {
            blue
        };
        sky.lerp(low, smooth(0.0, -0.10, d.y)) * 1.1
    };
    // Far bushes in the shade, out of focus.
    let backdrop = |d: Vec3| {
        if !wood {
            let a = d.x.atan2(d.z);
            let bush = 0.05 + 0.05 * soft_noise(vec2(a * 9.0, 2.0));
            return sky(d)
                .lerp(
                    vec3(0.175, 0.160, 0.100),
                    smooth(bush + 0.04, bush - 0.04, d.y),
                )
                .lerp(vec3(0.31, 0.22, 0.145), smooth(0.0, -0.05, d.y));
        }
        let q = d * 3.1;
        let n = 0.5 + 0.5 * cloud(q + 4.0);
        let m = 0.5 + 0.5 * cloud(q * 2.3 + 9.0);
        let c = vec3(0.030, 0.052, 0.018)
            .lerp(vec3(0.105, 0.170, 0.040), n * n)
            .lerp(vec3(0.26, 0.32, 0.12), 0.45 * (m * n).powi(3));
        if home == Home::Tangle {
            c * 0.8 + vec3(0.075, 0.055, 0.035)
        } else {
            c
        }
    };
    let matter = |kind: u16, c: &Corner, front: bool, _: f32| {
        let mut m = Matter {
            colour: c.colour,
            through: Vec3::ZERO,
            rough: c.uv.x,
            gloss: 0.042,
            n: c.n,
            film: Vec2::ZERO,
        };
        match kind {
            // The pale skin that lines an opened shell.
            SHELL | METAL if view == "inside" && front => {
                m.colour = vec3(0.42, 0.33, 0.26);
                m.rough = 0.5;
            }
            _ if spider_inside::is(kind) => {
                let near = Corner {
                    p: c.p / k * (9.0 / big),
                    uv: vec2(c.uv.x, c.uv.y / k * (9.0 / big)),
                    ..*c
                };
                let (colour, rough, gloss, n) = look(kind, &near);
                (m.colour, m.rough, m.gloss, m.n) = (colour * 0.75, rough, gloss, n);
            }
            SHELL => {
                m.through = c.colour * c.uv.y;
                m.colour *= 1.0 - 0.5 * c.uv.y;
            }
            METAL => {
                // The colour picks the thickness of its layers.
                let c = c.colour;
                let sum = (c.x + c.y + c.z).max(1e-4);
                let blue = c.z / sum;
                let strong = smooth(0.06, 0.35, sum);
                m.colour = Vec3::splat(0.012);
                m.film = vec2(560.0 - 90.0 * smooth(0.25, 0.75, blue), 0.75 * strong);
                m.rough = 0.24;
            }
            HAIR => {
                m.through = c.colour * 0.45;
                m.colour *= 0.65;
                m.gloss = 0.05;
            }
            LEAF => {
                m.through = c.colour * vec3(0.9, 1.0, 0.4) * 0.6;
                m.colour *= 0.8;
            }
            SILK => {
                m.rough = 0.22;
                m.through = c.colour * 0.5;
                m.colour *= 0.4;
                m.gloss = 0.08;
            }
            STRAW => m.through = c.colour * 0.3,
            GROUND | STONE => m.gloss = 0.020,
            _ => {}
        }
        Some(m)
    };
    let lamp = matches!(home, Home::Orb) && matches!(view, "face" | "eye");
    let sun = match home {
        _ if view == "inside" => vec3(0.30, 1.0, 0.25),
        // A face that hangs upside down has the sun behind the camera.
        Home::Orb if lamp => from.normalize() + from.any_orthonormal_vector() * 0.9,
        Home::Desert => vec3(0.75, 0.80, 0.55),
        Home::Leaf => vec3(0.55, 0.85, 0.60),
        Home::Orb => vec3(0.55, 0.70, 0.75),
        Home::Tangle => vec3(-0.25, 0.75, 0.75),
    };
    let scene = Scene::new(
        tris,
        &matter,
        &sky,
        &backdrop,
        (
            sun,
            vec3(3.5, 3.15, 2.65) * PI * if lamp { 0.42 } else { 0.70 },
            if view == "inside" { 0.12 } else { 0.02 },
        ),
    );
    let eye_at = to + from;
    let far = from.length();
    let near = (front + up * 0.02 - eye_at).dot(-from / far);
    let lens = Lens {
        eye: eye_at,
        to,
        view: wide / far * 1.9,
        open: if matches!(view, "face" | "eye") {
            0.016
        } else {
            0.018
        },
        focus: match view {
            "above" | "side" | "belly" | "hair" => far - 0.15,
            _ if home == Home::Tangle => far - 0.2,
            _ => near + 0.02,
        },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.60);
}
