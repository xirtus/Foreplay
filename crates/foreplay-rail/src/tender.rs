// SPDX-License-Identifier: MPL-2.0
//! The tender: twenty cubic metres of water round a hopper with five tonnes of coal, on two
//! bogies. The origin is the top of the rail under its front edge; `z` runs back as in
//! [`crate::engine`].

use crate::bogie::{BogieSpec, Centre, WheelSpec};
use crate::engine::{BROWN, LINE, RED, at, beam, block, lamp, o, stripe};
use crate::letters::{on_side, write};
use crate::look::{Kind, finish, of};
use crate::model::*;
use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use foreplay_crumple::shape::{Mesh, ease};
use std::f32::consts::PI;

pub const LENGTH: f32 = 7.30;
/// Middles of the bogies.
pub const BOGIES: [f32; 2] = [1.62, 5.62];
const SIDE: f32 = 1.46;
const TOP: f32 = 2.72;

/// The bogie under it.
#[must_use]
pub const fn bogie() -> BogieSpec {
    let wheel = WheelSpec { radius: 0.52, width: 0.135, flange: 0.028, tyre: 0.060, hub: 0.120, centre: Centre::Spokes { count: 10, wide: 0.060 }, axle: 0.075, journal: 0.255, paint: BROWN };
    BogieSpec { wheelbase: 1.90, wheel, frame_x: 0.895, frame_top: 0.88, seat: 1.02, overhang: 0.42, paint: of::FRAME, brakes: true }
}

/// The tender at rest; bones as in [`pose`].
#[must_use]
pub fn build(text: &str) -> Model {
    let mut m = Model::default();
    let m_ = &mut m;
    // underframe
    m_.pair("sole bar", block([1.10, 1.135], [1.06, 1.36], [0.0, LENGTH - 0.03], 0.004).with(&block([1.10, 1.22], [1.34, 1.36], [0.0, LENGTH - 0.03], 0.003)).with(&block([1.10, 1.20], [1.06, 1.078], [0.0, LENGTH - 0.03], 0.003)), of::FRAME);
    for u in [0.02f32, 1.62, 3.62, 5.62] {
        m_.put("cross bar", block([-1.10, 1.10], [1.06, 1.34], [u - 0.0, u + 0.02], 0.003), of::FRAME);
    }
    for u in BOGIES {
        m_.put("tender bolster", block([-1.0, 1.0], [1.02, 1.34], [u - 0.18, u + 0.18], 0.02), of::FRAME);
    }
    m_.put("tender deck", block([-SIDE, SIDE], [1.36, 1.385], [0.0, LENGTH - 0.03], 0.004), of::FRAME);
    // tank: sides and back in riveted sheets, coping flared out at the top
    let (a, b) = (0.62f32, LENGTH - 0.16);
    m_.pair("tank side", block([SIDE - 0.012, SIDE], [1.385, TOP], [a, b], 0.004), BROWN);
    m_.put("tank back", block([-SIDE, SIDE], [1.385, TOP], [b - 0.012, b], 0.004), BROWN);
    let flare = |t: f32| Vec2::new(0.115 * (1.0 - (t * PI * 0.5).cos()), 0.24 * (t * PI * 0.5).sin());
    let round = 0.10;
    let mut plan: Vec<Vec2> = vec![Vec2::new(SIDE, -a)];
    plan.extend(filleted(&[Vec2::new(SIDE, -a), Vec2::new(SIDE, -b), Vec2::new(-SIDE, -b), Vec2::new(-SIDE, -a)], round)[6..18].iter().copied());
    plan.push(Vec2::new(-SIDE, -a));
    let norms: Vec<Vec2> = (0..plan.len()).map(|i| { let d = (plan[(i + 1).min(plan.len() - 1)] - plan[i.saturating_sub(1)]).normalize(); -d.perp() }).collect();
    let n = plan.len() - 1;
    let out_ = |i: usize| { let q = norms[i]; if plan[i].dot(q) < 0.0 && q.x.abs() > 0.5 { -q } else { q } };
    let cope = Mesh::grid(n, 8, |s, t| { let i = (s * n as f32).round() as usize; let f = flare(t); let p = plan[i] + out_(i) * f.x; v(p.x, TOP - 0.004 + f.y, p.y) });
    m_.put("tank coping", cope.thick(0.006), BROWN);
    let bead: Vec<Vec3> = (0..=n).map(|i| { let f = flare(1.0); let p = plan[i] + out_(i) * f.x; v(p.x, TOP + f.y - 0.004, p.y) }).collect();
    m_.put("coping bead", Mesh::sweep(&bead, &oval(Vec2::ZERO, 0.014, 0.014, 10), true, false, |_| Vec3::Y, |_| 1.0), of::BRASS);
    // seams: a cover strip and two rows of rivets at each
    let mut dots = vec![];
    for u in [2.22f32, 3.82, 5.42] {
        m_.pair("seam strip", block([SIDE, SIDE + 0.007], [1.40, TOP - 0.01], [u - 0.055, u + 0.055], 0.002), BROWN);
        for e in [-0.032f32, 0.032] {
            dots.extend(along(at(SIDE + 0.007, 1.44, u + e), at(SIDE + 0.007, TOP - 0.05, u + e), 0.062));
        }
    }
    for y in [1.415f32, TOP - 0.02] {
        dots.extend(along(at(SIDE, y, a + 0.03), at(SIDE, y, b - 0.05), 0.075));
    }
    for u in [a + 0.022, b - 0.030] {
        dots.extend(along(at(SIDE, 1.46, u), at(SIDE, TOP - 0.06, u), 0.075));
    }
    m_.many("rivet", rivet(0.0105), BROWN, dots.iter().flat_map(|p| [onto(*p, Vec3::X), onto(v(-p.x, p.y, p.z), Vec3::NEG_X)]));
    m_.many("rivet", rivet(0.0105), BROWN, along(v(-1.42, 1.43, -b), v(1.42, 1.43, -b), 0.075).chain(along(v(-1.42, TOP - 0.03, -b), v(1.42, TOP - 0.03, -b), 0.075)).map(|p| onto(p, -Vec3::Z)));
    m_.pair("tender line", stripe(&rect(o(b - 0.11, 1.49), o(a + 0.10, TOP - 0.09), 0.07), SIDE + 0.0078, 0.014, true), LINE);
    for left in [true, false] {
        write(m_, text, 0.30, 0.055, 0.016, of::BRASS, on_side(left, SIDE + 0.007, 2.10, -(a + b) * 0.5));
    }
    // tank top, hopper walls and the heap
    m_.put("tank top", block([-SIDE + 0.01, SIDE - 0.01], [TOP - 0.05, TOP - 0.035], [4.3, b - 0.01], 0.003), of::FRAME);
    m_.pair("tank wing top", block([0.86, SIDE - 0.01], [TOP - 0.05, TOP - 0.035], [a, 4.3], 0.003), of::FRAME);
    m_.pair("hopper wall", block([0.85, 0.865], [1.385, TOP + 0.34], [a, 4.35], 0.004), of::FRAME);
    m_.put("hopper back", block([-0.865, 0.865], [TOP - 0.04, TOP + 0.34], [4.33, 4.345], 0.004), of::FRAME);
    m_.pair("tank front", block([0.85, SIDE], [1.385, TOP - 0.035], [a, a + 0.012], 0.004), BROWN);
    m_.put("shovel plate", block([-0.86, 0.86], [1.44, 1.452], [a - 0.35, a + 0.9], 0.003), of::STEEL);
    m_.put("hopper gate", block([-0.86, 0.86], [2.02, 2.52], [a + 0.02, a + 0.06], 0.008), of::OAK);
    heap(m_);
    // filler, tool chests, ladder and lamps behind
    m_.put("filler", turned(at(0.0, TOP - 0.04, 6.25), Vec3::Y, &[[0.0, 0.0], [0.0, 0.30], [0.16, 0.30], [0.17, 0.32], [0.20, 0.32], [0.23, 0.26], [0.25, 0.0]], 48).with(&pipe(&[at(-0.1, TOP + 0.19, 6.25), at(-0.1, TOP + 0.26, 6.25), at(0.1, TOP + 0.26, 6.25), at(0.1, TOP + 0.19, 6.25)], 0.03, 0.012)), BROWN);
    m_.pair("tool chest", block([0.62, 1.34], [TOP - 0.035, TOP + 0.27], [4.9, 5.85], 0.015).with(&block([0.60, 1.36], [TOP + 0.27, TOP + 0.295], [4.88, 5.87], 0.006)), BROWN);
    m_.pair("chest hasp", block([0.94, 1.02], [TOP + 0.16, TOP + 0.28], [4.885, 4.90], 0.004), of::BRASS);
    let mut rungs = rod(at(-1.05, 1.36, b + 0.06), at(-1.05, TOP + 0.45, b + 0.06), 0.014).with(&rod(at(-0.72, 1.36, b + 0.06), at(-0.72, TOP + 0.45, b + 0.06), 0.014));
    for k in 0..5 {
        rungs.add(&rod(at(-1.05, 1.52 + k as f32 * 0.27, b + 0.06), at(-0.72, 1.52 + k as f32 * 0.27, b + 0.06), 0.011));
    }
    m_.put("tender ladder", rungs, of::STEEL);
    m_.within(at_frame(0.95, 1.62, b + 0.14), |m| lamp(m, Vec3::ZERO, 0.095));
    // fire irons along the hopper, handrails by the footplate, brake pillar
    for (k, y) in [0.0f32, 0.05].into_iter().enumerate() {
        m_.put("fire iron", rod(at(-1.05 - 0.08 * k as f32, TOP + 0.02 + y, a + 0.3), at(-1.02 - 0.08 * k as f32, TOP + 0.03 + y, 4.6), 0.013), of::IRON);
    }
    m_.pair("tender grab", pipe(&[at(SIDE - 0.05, 1.45, a - 0.01), at(SIDE - 0.05, 1.45, a - 0.09), at(SIDE - 0.05, 2.62, a - 0.09), at(SIDE - 0.05, 2.62, a - 0.01)], 0.03, 0.016), of::STEEL);
    m_.put("hand brake", rod(at(-1.12, 1.38, 0.42), at(-1.12, 2.28, 0.42), 0.022).with(&rod(at(-1.27, 2.28, 0.42), at(-0.97, 2.28, 0.42), 0.012)).with(&rod(at(-0.97, 2.28, 0.42), at(-0.97, 2.40, 0.42), 0.014)), of::STEEL);
    // steps, buffers behind
    let s = plate_x(&filleted(&[o(0.55, 1.08), o(0.50, 0.48), o(0.16, 0.48), o(0.11, 1.08)], 0.03), &[], 1.225, 1.235, 0.001).with(&block([1.10, 1.42], [0.50, 0.512], [0.15, 0.51], 0.003)).with(&block([1.10, 1.42], [0.88, 0.892], [0.15, 0.51], 0.003));
    m_.pair("steps", s, of::FRAME);
    beam(m_, at(0.0, 0.0, LENGTH), false, RED);
    for k in 0..2 {
        m_.new_bone(&format!("bogie {k}"));
        m_.append(&bogie().build(), &format!("bogie {k} "), Affine3A::IDENTITY);
    }
    m_.bone = 0;
    m
}

fn at_frame(x: f32, y: f32, u: f32) -> Affine3A {
    Affine3A::from_rotation_translation(Quat::from_rotation_y(PI), at(x, y, u))
}

/// Coal in the hopper: lumps over a dark mound, lower where the fireman has dug.
fn heap(m: &mut Model) {
    let high = |x: f32, u: f32| {
        let dig = ease(0.7, 2.2, u);
        1.75 + 1.18 * dig + 0.36 * dig * (1.0 - (x / 0.86).powi(2)) - 0.30 * ease(3.6, 4.3, u) + 0.10 * (chance(77, ((x * 3.1).floor() as i32 * 31 + (u * 2.7).floor() as i32) as u32) - 0.5)
    };
    m.put("coal mound", Mesh::grid(24, 50, |a, b| { let (x, u) = (-0.85 + 1.70 * a, 0.70 + 3.62 * b); at(x, high(x, u) - 0.06, u) }).flipped(), of::COAL);
    let kinds: Vec<Mesh> = (0..5).map(|k| crate::track::broken_stone(900 + k).map(|p| p * v(1.0, 0.85, 1.1))).collect();
    for (k, mesh) in kinds.into_iter().enumerate() {
        let places: Vec<Affine3A> = (0..620u32).map(|i| {
            let s = i * 5 + k as u32;
            let (x, u) = (-0.80 + 1.60 * chance(s, 1), 0.74 + 3.54 * chance(s, 2));
            let size = 0.055 + 0.13 * chance(s, 3).powi(2);
            let q = Quat::from_euler(bevy_math::EulerRot::XYZ, chance(s, 4) * 6.3, chance(s, 5) * 6.3, chance(s, 6) * 6.3);
            Affine3A::from_scale_rotation_translation(Vec3::splat(size), q, at(x, high(x, u) - 0.02 + 0.04 * chance(s, 7), u))
        }).collect();
        m.many("coal", mesh, finish(Kind::Coal, 0.014, 0.014, 0.015), places);
    }
}

/// Bones when the tender has rolled this far, its bogies turned by `swivel`.
#[must_use]
pub fn pose(rolled: f32, swivel: [f32; 2]) -> Vec<Affine3A> {
    let mut out = vec![Affine3A::IDENTITY];
    for (u, s) in BOGIES.into_iter().zip(swivel) {
        let b = stand(at(0.0, 0.0, u), s);
        out.push(b);
        out.extend(bogie().pose(rolled)[1..].iter().map(|w| b * *w));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tender_is_sound() {
        let m = build("DAMASK");
        assert_eq!(m.bones.len(), pose(0.0, [0.0; 2]).len());
        assert_eq!(m.faults(), Vec::<String>::new());
        let (lo, hi) = m.bounds("");
        assert!(hi.x < 1.60 && lo.x > -1.60 && hi.y < 3.5, "{lo} {hi}");
    }
}
