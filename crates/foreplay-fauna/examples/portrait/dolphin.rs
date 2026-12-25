//! Orcas, bottlenose dolphins, belugas and sperm whales in the open sea. What they look like is in
//! `foreplay_fauna::dolphin`. One unit is the length of the first of them
//! from snout to the notch of its flukes.

use crate::eye;
use crate::garibaldi::noise;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::whale::{Swim, motes_beyond};
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::dolphin::{
    BELUGA, BOTTLENOSE, Coat, Fin, ORCA_BULL, ORCA_COW, PEGS, Plan, SPERM_BULL,
};
use std::f32::consts::TAU;

const SKIN: u16 = 1;
const FIN: u16 = 2;
const TOOTH: u16 = 43;

/// Light drawn together by the waves close above: a net of bright threads
/// round darker cells.
pub fn web(p: Vec3) -> f32 {
    let q = vec2(p.x + 0.3 * p.y, p.z - 0.25 * p.y);
    let q = q + 0.030 * vec2(noise(q * 9.0), noise(q * 9.0 + 31.0));
    let q = q + 0.007 * vec2(noise(q * 38.0 + 3.0), noise(q * 38.0 + 57.0));
    let cells = |q: Vec2| {
        let base = q.floor();
        let (mut near, mut next) = (9.0f32, 9.0f32);
        for i in -1..=1 {
            for j in -1..=1 {
                let c = base + vec2(i as f32, j as f32);
                let luck = vec2(noise(c * 7.3 + 0.5), noise(c * 5.1 + 40.5));
                let d = (c + 0.5 + 0.48 * luck).distance(q);
                (near, next) = if d < near {
                    (d, near)
                } else {
                    (near, next.min(d))
                };
            }
        }
        next - near
    };
    let thread = |d: f32, wide: f32| (-d / wide).exp();
    let big = thread(cells(q * vec2(15.0, 21.0)), 0.055);
    let small = thread(cells(q * vec2(34.0, 45.0) + 7.7), 0.075);
    // They fade and gather, as the waves over them do.
    let gather = 0.75 + 0.75 * noise(q * 4.0 + 60.0);
    ((big + 0.55 * small) * gather).clamp(0.0, 2.0)
}

fn one(tris: &mut Vec<Tri>, plan: &Plan, swim: Swim, fine: usize) {
    for side in [1.0f32, -1.0] {
        sheet(tris, SKIN, 3 * fine, fine, |u, a| {
            let x = u.powf(1.55);
            let at = |x: f32, a: f32| swim.at(plan.flank(x, a, side).0);
            let (e, g) = (0.00012, 0.0010);
            let dx = at((x + e).min(1.0), a) - at((x - e).max(0.0), a);
            let da = at(x, (a + g).min(1.0)) - at(x, (a - g).max(0.0));
            let n = (dx.cross(da) * side).normalize_or(swim.way(Vec3::Y));
            let (p, colour) = plan.flank(x, a, side);
            let mut c = corner(swim.at(p), n, colour);
            c.uv = vec2(x, a);
            c
        });
    }
    for &f in plan.blades() {
        for face in [1.0f32, -1.0] {
            let at = |u: f32, v: f32| swim.at(plan.fin(f, face, u, v));
            sheet(tris, FIN, 140, 260, |u, v| {
                let u = u * u * (1.6 - 0.6 * u);
                let e = 0.003;
                let du = at((u + e).min(1.0), v) - at((u - e).max(0.0), v);
                let dv = at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0));
                let out = swim.way(Plan::side(f, face, v));
                let n = du.cross(dv).normalize_or(out);
                let n = if n.dot(out) < 0.0 { -n } else { n };
                let mut c = corner(at(u, v), n, plan.tint(f, face, u, v));
                c.uv = vec2(u, v * if f == Fin::Back { 0.6 } else { 1.0 });
                c
            });
        }
    }
    if plan.coat == Coat::Sperm {
        let gape = 0.07;
        let at = |u: f32, v: f32| swim.at(Plan::jaw(u, v, gape).0);
        sheet(tris, SKIN, fine, 160, |u, v| {
            let u = u * u * (1.5 - 0.5 * u);
            let (s, c) = (v * TAU).sin_cos();
            let out = swim.way(vec3(-smooth(0.05, 0.0, u), c, s));
            let n = bent(at, u.clamp(0.002, 0.998), v);
            let n = if n.dot(out) < 0.0 { -n } else { n };
            let mut c = corner(at(u, v), n, Plan::jaw(u, v, gape).1);
            c.uv = vec2(u * 0.2, v * 0.25);
            c
        });
        for side in [1.0f32, -1.0] {
            for i in 0..PEGS {
                let (a, b, thick) = Plan::peg(i, side, gape);
                sheet(tris, TOOTH, 24, 24, |u, v| {
                    let (s, c) = (u * TAU).sin_cos();
                    let r = thick * (1.0 - v.powf(2.4)).max(0.0).sqrt();
                    let p = a.lerp(b, v) + vec3(c * r, 0.0, s * r);
                    let n = vec3(c, 0.1 + v.powi(5) * 2.0, s).normalize();
                    let worn = noise(vec2(v * 9.0 + i as f32, u * 3.0));
                    let colour = vec3(0.70, 0.62, 0.45) * (1.0 + 0.12 * worn);
                    corner(swim.at(p), swim.way(n), colour)
                });
            }
        }
    }
    for at in plan.eyes() {
        eye::set(
            tris,
            plan.sight(),
            at,
            [vec3(-0.12, 0.0, at.z.signum()), Vec3::NEG_X],
            [plan.ball, 0.74 * plan.ball],
            |p| swim.at(p),
        );
    }
}

/// How the first of them swims.
pub fn first(coat: Coat) -> Swim {
    Swim {
        beat: 0.50,
        phase: if coat == Coat::Dolphin { 2.2 } else { 2.45 },
        aside: 0.10,
        size: 1.0,
        turn: Quat::from_rotation_z(0.03) * Quat::from_rotation_x(0.12),
        put: Vec3::ZERO,
    }
}

pub fn pod(coat: Coat, alone: bool, open: u8, fine: usize, rng: &mut Rng) -> Vec<Tri> {
    let mut tris = Vec::new();
    let swim = |phase: f32, yaw: f32, pitch: f32, roll: f32, size: f32, put: Vec3| Swim {
        beat: 0.62,
        phase,
        aside: 0.12,
        size,
        turn: Quat::from_rotation_y(yaw)
            * Quat::from_rotation_z(pitch)
            * Quat::from_rotation_x(roll),
        put,
    };
    let (plan, others) = match coat {
        Coat::Orca => (
            &ORCA_BULL,
            vec![
                (
                    &ORCA_COW,
                    swim(0.6, 0.10, -0.06, -0.10, 0.83, vec3(0.62, -0.20, -0.85)),
                ),
                (
                    &ORCA_COW,
                    swim(4.0, -0.12, 0.05, 0.15, 0.80, vec3(0.35, 0.13, -1.9)),
                ),
            ],
        ),
        Coat::Sperm => (
            &SPERM_BULL,
            vec![
                (
                    &SPERM_BULL,
                    swim(0.6, 0.12, -0.10, -0.10, 0.70, vec3(0.70, -0.24, -0.95)),
                ),
                (
                    &SPERM_BULL,
                    swim(4.0, -0.15, 0.12, 0.15, 0.68, vec3(0.45, 0.16, -1.9)),
                ),
            ],
        ),
        Coat::Beluga => (
            &BELUGA,
            vec![
                (
                    &BELUGA,
                    swim(0.5, 0.10, 0.08, -0.20, 0.90, vec3(0.62, 0.20, -0.75)),
                ),
                (
                    &BELUGA,
                    swim(3.8, -0.14, -0.06, 0.25, 0.86, vec3(0.30, -0.26, -1.4)),
                ),
            ],
        ),
        Coat::Dolphin => (
            &BOTTLENOSE,
            vec![
                (
                    &BOTTLENOSE,
                    swim(0.4, 0.08, 0.10, -0.25, 0.96, vec3(0.55, 0.17, -0.55)),
                ),
                (
                    &BOTTLENOSE,
                    swim(3.9, -0.15, -0.08, 0.30, 0.93, vec3(0.30, -0.33, -1.0)),
                ),
            ],
        ),
    };
    if open > 0 {
        crate::dolphin_inside::build(&mut tris, plan, first(coat), open == 2);
    } else {
        one(&mut tris, plan, first(coat), fine);
    }
    if !alone {
        for (plan, swim) in others {
            one(&mut tris, plan, swim, fine / 2);
        }
    }
    motes_beyond(&mut tris, if coat == Coat::Orca { 0.45 } else { 9.0 }, rng);
    tris
}

pub fn matter(kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
    let make = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| {
        Some(Matter {
            colour,
            through: Vec3::ZERO,
            rough,
            gloss,
            n,
            film: Vec2::ZERO,
        })
    };
    // White hide would be burnt out by the threads of light.
    let threads = 1.9 - 1.0 * smooth(0.35, 0.60, c.colour.x);
    let lit = 0.55 + threads * web(c.p) * smooth(0.0, 0.9, c.n.y);
    match kind {
        TOOTH => make(c.colour * (0.7 + 0.5 * lit), 0.25, 0.045, c.n),
        SKIN | FIN => {
            // Smooth as rubber, with the finest scratches.
            let q = vec2(c.uv.x, c.uv.y * 0.25);
            let near = smooth(0.0011, 0.0002, fine);
            let bumps = |f: f32| vec3(noise(q * f), noise(q * f + 9.0), noise(q * f + 23.0));
            let g = bumps(260.0) * 0.012 + bumps(2100.0) * 0.022 * near;
            make(c.colour * lit, 0.30, 0.016, (c.n + g).normalize())
        }
        _ => None,
    }
}
