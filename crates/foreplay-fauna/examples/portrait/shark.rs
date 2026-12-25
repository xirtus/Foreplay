//! Great sharks in the open sea. What they look like is in
//! `foreplay_fauna::shark`. One unit is the length from snout to tail tip.

use crate::dolphin::web;
use crate::eye;
use crate::garibaldi::noise;
use crate::hummingbird_inside::{BONE, SOFT, look};
use crate::leopard_inside::Kin;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::whale::motes_beyond;
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::goblin_shark::GOBLIN;
use foreplay_fauna::hammerhead::GREAT_HAMMERHEAD;
use foreplay_fauna::megalodon::MEGALODON;
use foreplay_fauna::reef_shark::GREY_REEF;
use foreplay_fauna::shark::{GREAT_WHITE, IVORY, Shark, tooth};
use foreplay_fauna::skin::{Cover, Spot, touch};
use foreplay_fauna::whale_shark::WHALE_SHARK;

pub const SKIN: u16 = 1;
pub const FIN: u16 = 2;
const TOOTH: u16 = 43;

/// The kind a view shows.
pub fn kind(what: &str) -> Option<&'static Shark> {
    match what.split('-').next() {
        Some("megalodon") => Some(&MEGALODON),
        Some("white") => Some(&GREAT_WHITE),
        Some("goblin") => Some(&GOBLIN),
        Some("whaleshark") => Some(&WHALE_SHARK),
        Some("reef") => Some(&GREY_REEF),
        Some("hammer") => Some(&GREAT_HAMMERHEAD),
        _ => None,
    }
}

/// The front goes straight, the tail swings from side to side.
pub fn swim(p: Vec3) -> Vec3 {
    let wide = |x: f32| 0.085 * smooth(0.25, 1.05, x).powf(1.2) * ((x * 4.6) + 2.55).sin();
    let turn = (wide(p.x + 0.002) - wide(p.x - 0.002)) / 0.004;
    let side = vec2(-turn, 1.0).normalize();
    vec3(p.x + side.x * p.z, p.y, wide(p.x) + side.y * p.z)
}

/// `open` shows it without its skin: 1 to the muscles, 2 with its left side
/// opened to the organs.
pub fn build(plan: &'static Shark, open: u8, fine: usize, rng: &mut Rng) -> Vec<Tri> {
    let mut tris = Vec::new();
    if open > 0 {
        crate::leopard_inside::build(&mut tris, &Kin::of(plan), open == 2);
    }
    let end = plan.end();
    for side in [1.0f32, -1.0] {
        if open == 0 {
            sheet(&mut tris, SKIN, 3 * fine, fine, |u, a| {
                let x = end * u.powf(1.7);
                let at = |x: f32, a: f32| swim(plan.flank(x, a, side).0);
                let (e, g) = (0.00012, 0.0008);
                let dx = at((x + e).min(end), a) - at((x - e).max(0.0), a);
                let da = at(x, (a + g).min(1.0)) - at(x, (a - g).max(0.0));
                let n = (dx.cross(da) * side).normalize_or(Vec3::Y);
                let (p, colour) = plan.flank(x, a, side);
                let mut c = corner(swim(p), n, colour);
                c.uv = vec2(x, a);
                c
            });
        }
        for (root, tip, flat) in plan.teeth() {
            let turn = vec3(1.0, 1.0, side);
            let thin = (tip - root).cross(flat).normalize_or(Vec3::Y) * flat.length() * 0.30;
            for face in [1.0f32, -1.0] {
                let at = |u: f32, v: f32| swim(tooth((root, tip, flat, thin * face), u, v) * turn);
                sheet(&mut tris, TOOTH, 48, 60, |u, v| {
                    let e = 0.01;
                    let du = at((u + e).min(1.0), v) - at((u - e).max(0.0), v);
                    let dv = at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0));
                    let out = thin * face * turn;
                    let n = du.cross(dv).normalize_or(out);
                    let n = if n.dot(out) < 0.0 { -n } else { n };
                    // Gum at its foot.
                    let gum = smooth(0.16, 0.04, v + 0.03 * noise(vec2(u * 9.0, tip.z * 900.0)));
                    let colour = IVORY.lerp(vec3(0.40, 0.17, 0.15), 0.8 * gum);
                    let mut c = corner(at(u, v), n, colour);
                    c.uv = vec2(u, v);
                    c
                });
            }
        }
    }
    plan.each_fin(|pair, f| {
        if open > 0 {
            return;
        }
        for face in [1.0f32, -1.0] {
            let at = |u: f32, v: f32| swim(f.at(face, u, v));
            sheet(&mut tris, FIN, 140, 260, |u, v| {
                let u = u * u;
                let e = 0.003;
                let du = at((u + e).min(1.0), v) - at((u - e).max(0.0), v);
                let dv = at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0));
                let n = du.cross(dv).normalize_or(f.out * face);
                let n = if n.dot(f.out * face) < 0.0 { -n } else { n };
                let q = f.drawn(u, v);
                let colour = if pair.is_some() && face < 0.0 {
                    plan.under(q, v)
                } else {
                    (f.tint)(q, u)
                };
                let mut c = corner(at(u, v), n, colour);
                c.uv = q;
                c
            });
        }
    });
    for at in plan.eyes() {
        eye::set(
            &mut tris,
            plan.hide.eye(),
            at,
            [vec3(-0.12, 0.20, at.z.signum()), Vec3::NEG_X],
            [plan.ball, 0.90 * plan.ball],
            swim,
        );
    }
    motes_beyond(&mut tris, 0.40, rng);
    tris
}

/// Lays the pile of tiny teeth of a shark's skin over what it is made of:
/// a unit is `long` metres, `eye` sees it, and light comes from `sun`.
pub fn pelt(m: Matter, c: &Corner, fine: f32, long: f32, [eye, sun]: [Vec3; 2]) -> Matter {
    let t = touch(
        Cover::Denticles,
        &Spot {
            p: c.p * long,
            n: m.n,
            grain: vec3(1.0, 0.0, 0.0),
            // Only what the eye sees itself has to be this sharp.
            px: if fine > 0.0 { fine * long } else { 0.02 },
        },
    );
    let plain = t.light(sun.normalize(), (eye - c.p).normalize()).x;
    Matter {
        colour: (m.colour * t.shade * plain).lerp(vec3(0.42, 0.41, 0.39), 0.5 * t.scar),
        rough: 0.5 * (t.rough.x + t.rough.y),
        gloss: t.gloss,
        n: t.n,
        ..m
    }
}

/// `waves`: how much of the web of light under the waves plays on its back.
pub fn matter(kind: u16, c: &Corner, waves: f32) -> Option<Matter> {
    let make = |colour: Vec3, through: Vec3, rough: f32, gloss: f32, n: Vec3| {
        Some(Matter {
            colour,
            through,
            rough,
            gloss,
            n,
            film: Vec2::ZERO,
        })
    };
    let lit = 1.0 + waves * (1.15 * web(c.p) * smooth(0.0, 0.9, c.n.y) - 0.28);
    match kind {
        BONE..=SOFT => {
            let mm = Corner {
                p: c.p * 900.0,
                uv: vec2(c.uv.x, c.uv.y * 1000.0),
                ..*c
            };
            let (colour, rough, gloss, n) = look(kind, &mm);
            make(colour, Vec3::ZERO, rough, gloss, n)
        }
        TOOTH => {
            let lines = 1.0 + 0.05 * noise(vec2(c.uv.x * 30.0, c.uv.y * 3.0));
            make(c.colour * lines, c.colour * 0.15, 0.16, 0.045, c.n)
        }
        SKIN | FIN => make(c.colour * lit, Vec3::ZERO, 0.40, 0.026, c.n),
        _ => None,
    }
}
