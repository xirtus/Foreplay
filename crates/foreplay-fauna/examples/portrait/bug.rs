//! The small ones of [`foreplay_fauna::bug`] where they live: on bare ground,
//! a leaf or the water.

use crate::snake::{floor, high, net};
use crate::spider::{HAIR, LEAF, SHELL, blade, hair, leaf};
use crate::trace::{Corner, Lens, Matter, Rng, Scene, Tri};
use crate::{corner, save, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::bony::soft_noise;
use foreplay_fauna::bug::{self, Hold, Part, Plan, Way};
use foreplay_fauna::decapod::{Near, cloud};
use std::f32::consts::PI;

const WATER: u16 = 1401;
const GROUND: u16 = 1201;
const STONE: u16 = 1202;
const STRAW: u16 = 1203;

pub fn called(what: &str) -> Option<&'static Plan> {
    bug::ALL.iter().copied().find(|p| what == p.name || what.strip_prefix(p.name).is_some_and(|v| v.starts_with('-')))
}

pub fn picture(out: &str, what: &str, plan: &'static Plan, (w, h): (usize, usize), rays: usize) {
    let view = what[plan.name.len()..].trim_start_matches('-');
    let water = plan.name == "water-strider";
    let leafy = matches!(plan.name, "firefly" | "luna-moth");
    // How far it reaches, wings and legs and all.
    let reach = plan.hulls.iter().flat_map(|h| h.rows).map(|r| vec2(r[0].abs() + if r[3] > 0.0 { 0.0 } else { 0.1 }, r[2]).length()).fold(0.0, f32::max);
    let k = 0.5 / reach;
    let grow = if plan.name == "luna-moth" { 3.2 } else { 1.0 };
    let ground = |x: f32, z: f32| if leafy { grow * blade(x / grow, z / grow) } else if water { 0.0 } else { high(x, z) - high(0.0, 0.0) };
    // A walker is caught in the middle of a step.
    let mut hold = if view == "go" || matches!(plan.way, Way::Steps(..)) { plan.goes(0.31) } else { Hold::default() };
    for (i, l) in plan.legs.iter().enumerate() {
        for side in 0..2 {
            let f = &mut hold.feet[i + 4 * side];
            let x = l.at[4][0] * (1.0 - 2.0 * side as f32) + f.x;
            f.y += ground(x, l.at[4][2] + f.z);
        }
    }
    let bones = plan.stand(&hold);
    let still = plan.stand(&Hold::default());
    let put = |bone: usize, p: Vec3| {
        let (q, at) = bones[bone];
        (at + q * (p - still[bone].1)) * k
    };
    let mut tris = Vec::new();
    let bits = plan.bits();
    if view == "game" {
        let body = plan.grow(Near::Close);
        println!("{} faces in a game", body.indices.len() / 3);
        let posed = body.posed(&plan.pose(&hold));
        for t in body.indices.chunks_exact(3) {
            let c = [0, 1, 2].map(|i| {
                let j = t[i] as usize;
                let mut c = corner(posed[j].0 * 1000.0 * k, posed[j].1, body.vertices[j].colour);
                c.uv = vec2(body.vertices[j].rough, 0.0);
                c
            });
            tris.push(Tri { c, kind: SHELL });
        }
    } else {
        for b in &bits {
            let (long, round) = b.body.span();
            let step = reach * if b.part == Part::Wing { 0.0022 } else { 0.0016 };
            let nu = (round / step).clamp(14.0, 700.0) as usize;
            let nv = (long / step).clamp(16.0, 600.0) as usize;
            let bone = b.body.bone;
            net(
                &mut tris,
                SHELL,
                (nu, nv),
                |i, j| {
                    let (p, look) = b.skin(plan, i as f32 / nu as f32, j as f32 / nv as f32);
                    (put(bone, p), look)
                },
                |i, j, _| {
                    let (p, n) = b.body.form(i as f32 / nu as f32, (j as f32 / nv as f32).clamp(0.002, 0.998));
                    put(bone, p + n) - put(bone, p)
                },
            );
        }
        for h in plan.hairs(&bits, 1.0) {
            hair(&mut tris, h.way.map(|p| put(h.bone, p)), h.wide * k, h.colour);
        }
    }
    println!("{} triangles", tris.len());
    let feet: Vec<Vec3> = plan.legs.iter().enumerate().flat_map(|(i, l)| [0, 1].map(|s| Vec3::from(l.at[4]) * vec3(1.0 - 2.0 * s as f32, 0.0, 1.0) + hold.feet[i + 4 * s])).collect();
    if leafy {
        leaf(&mut tris, k * grow);
    } else if water {
        let deep = |p: Vec2| {
            let dents: f32 = feet.iter().map(|f| -0.55 * (-(vec2(f.x, f.z).distance_squared(p)) / 3.2).exp()).sum();
            dents + 0.05 * soft_noise(p / 9.0) + 0.018 * soft_noise(p / 2.7)
        };
        sheet(&mut tris, WATER, 900, 900, |u, v| {
            let far = |t: f32| (t * 2.0 - 1.0) * (30.0 + 900.0 * (t * 2.0 - 1.0).powi(4));
            let p = vec2(far(u), far(v));
            let e = 0.05;
            let n = vec3(deep(p - Vec2::X * e) - deep(p + Vec2::X * e), 2.0 * e, deep(p - Vec2::Y * e) - deep(p + Vec2::Y * e)).normalize();
            let bed = vec3(0.105, 0.088, 0.052) * (0.8 + 0.35 * soft_noise(p / 12.0) + 0.2 * soft_noise(p / 3.0));
            corner(vec3(p.x, deep(p), p.y) * k, n, bed)
        });
    } else {
        let mut earth = Vec::new();
        let big = plan.big();
        let clear = |p: Vec2| feet.iter().map(|f| vec2(f.x, f.z).distance(p) - 0.4 * big).fold((p / vec2(1.0, 1.0)).length() - 0.75 * reach, f32::min);
        floor(&mut earth, k, &mut Rng(5), (w as f32 / 1400.0).clamp(0.4, 1.0), &clear);
        for c in earth.iter_mut().flat_map(|t| &mut t.c) {
            c.p.y -= (high(0.0, 0.0) + 0.5) * k;
        }
        tris.extend(earth);
    }
    let (lo, hi) = plan.hulls.iter().flat_map(|h| h.rows).fold((f32::MAX, f32::MIN), |a, r| (a.0.min(r[2]), a.1.max(r[2])));
    let mid = vec3(0.0, Vec3::from(plan.bones[0].2).y * k, 0.5 * (lo + hi) * k);
    let front = vec3(0.0, mid.y, hi.min(plan.hulls.iter().filter(|h| h.part == Part::Head).flat_map(|h| h.rows).map(|r| r[2]).fold(f32::MIN, f32::max)) * k);
    let (from, to, wide) = match view {
        "top" => (vec3(0.02, 4.0, -0.06), mid, 1.55),
        "side" => (vec3(4.0, 0.45, 0.1), mid, 1.35),
        "face" => (vec3(0.9, 0.9, 3.2), front, 0.42),
        "below" => (vec3(0.6, -3.0, 0.2), mid, 1.3),
        _ => (vec3(2.0, 1.9, 2.7), mid, 1.35),
    };
    let wood = leafy || water;
    let sky = |d: Vec3| {
        let blue = vec3(0.66, 0.72, 0.80).lerp(vec3(0.14, 0.27, 0.54), 1.0 - (-3.0 * d.y.max(0.0)).exp());
        let low = if wood { vec3(0.060, 0.090, 0.035) } else { vec3(0.30, 0.20, 0.13) };
        let sky = if wood { blue.lerp(vec3(0.20, 0.27, 0.12), smooth(0.6, 0.1, d.y)) } else { blue };
        sky.lerp(low, smooth(0.0, -0.10, d.y)) * 1.1
    };
    let backdrop = |d: Vec3| {
        if !wood {
            return sky(d).lerp(vec3(0.31, 0.22, 0.145), smooth(0.05, -0.05, d.y));
        }
        let n = 0.5 + 0.5 * cloud(d * 3.1 + 4.0);
        vec3(0.030, 0.052, 0.018).lerp(vec3(0.105, 0.170, 0.040), n * n)
    };
    let matter = |kind: u16, c: &Corner, _: bool, _: f32| {
        let mut m = Matter { colour: c.colour, through: Vec3::ZERO, rough: c.uv.x, gloss: 0.044, n: c.n, film: Vec2::ZERO };
        match kind {
            SHELL => {
                m.through = c.colour * c.uv.y;
                m.colour *= 1.0 - 0.5 * c.uv.y;
            }
            HAIR => {
                m.through = c.colour * 0.45;
                m.colour *= 0.65;
            }
            LEAF => {
                m.through = c.colour * vec3(0.9, 1.0, 0.4) * 0.6;
                m.colour *= 0.8;
            }
            WATER => {
                m.rough = 0.02;
                m.gloss = 0.022;
            }
            STRAW => m.through = c.colour * 0.3,
            GROUND | STONE => m.gloss = 0.020,
            _ => {}
        }
        Some(m)
    };
    let scene = Scene::new(tris, &matter, &sky, &backdrop, (vec3(0.65, 0.95, 0.45), vec3(3.5, 3.15, 2.65) * PI * 0.62, 0.03));
    let far = from.length();
    let lens = Lens { eye: to + from, to, view: wide / far * 0.72, open: 0.006, focus: far - 0.05 };
    let pic = scene.picture(&lens, (w, h), rays);
    save(out, &pic, w, 0.60);
}
