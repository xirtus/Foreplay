//! The manatee for games: one skin over the plan of [`crate::manatee`], and
//! how it goes, by Instinct's way for it ([`water::MANATEE`]): long slow waves
//! that run down the whole body to the paddle, up and down.

use crate::sight::{FAR, Lids, Opening, RING};
use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::lids::Eyeball;
use crate::manatee::{ARM, LONG, SIGHT, arm, far, head, hide, hole, trunk, unhead};
use crate::shape::{Skin, nets};
use crate::swim::{Stroke, Swimmer, spine_held};
use crate::wing::{Clay, Held};
use bevy_math::{Vec3, vec3};
use foreplay_motion::animal::water;
use std::f32::consts::{PI, TAU};

/// Where the spine bends, back from the snout: a stiff chest, then all the way
/// to the paddle.
pub const JOINTS: [f32; 8] = [0.34, 0.45, 0.55, 0.64, 0.72, 0.79, 0.86, 0.93];

/// Metres from the snout to the end of the paddle.
const METRES: f32 = LONG * 0.001;

/// From the plan into the space of a game: ahead is +z, left +x.
fn set(p: Vec3) -> Vec3 {
    vec3(p.z, p.y - trunk(JOINTS[0])[2], JOINTS[0] - p.x) * METRES
}

fn turned(d: Vec3) -> Vec3 {
    vec3(d.z, d.y, -d.x)
}

fn bones() -> Vec<Vec3> {
    let mut all: Vec<Vec3> = JOINTS
        .iter()
        .map(|&x| set(vec3(x, trunk(x)[2], 0.0)))
        .collect();
    all.extend([1.0f32, -1.0].map(|s| set(arm(s).root)));
    all
}

/// What a place on its skin hangs on: the spine, and the flippers from the
/// shoulder out.
fn held(p: Vec3) -> Held {
    let (mut bones, mut weights) = spine_held(&JOINTS, p.x);
    let side = if p.z < 0.0 { -1.0 } else { 1.0 };
    let e = arm(side).local(p);
    let near = smooth(0.046, 0.026, e.y.hypot(e.z));
    let on = near * smooth(0.004, 0.044, e.x) * smooth(ARM + 0.03, ARM, e.x);
    if on > 0.0 {
        weights = weights.map(|w| w * (1.0 - on));
        bones[2] = (JOINTS.len() + usize::from(side < 0.0)) as u8;
        weights[2] = on;
    }
    (bones, weights)
}

/// Its body, in metres, some 90,000 triangles.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let inside =
        |p: Vec3, a: Vec3, b: Vec3, less: f32| (p - a - less).min(b - less - p).min_element() > 0.0;
    // Boxes of finer skin: round each eye, the muzzle, the flippers, the tail.
    let eye = unhead(SIGHT.at + vec3(2.0, 0.0, 4.0));
    let eye = [1.0f32, -1.0].map(|s| eye * vec3(1.0, 1.0, s));
    let eye_half = Vec3::splat(26.0 / LONG);
    let face = [vec3(-0.012, -0.090, -0.056), vec3(0.100, 0.052, 0.056)];
    let tail = [vec3(0.77, -0.036, -0.140), vec3(1.010, 0.050, 0.140)];
    let arms = [1.0f32, -1.0].map(arm);
    let half = vec3(0.5 * ARM - 0.010, 0.038, 0.026);
    let mid = Vec3::X * (0.5 * ARM + 0.020);
    let on_arm = |p: Vec3, less: f32| {
        arms.iter()
            .any(|a| ((a.local(p) - mid).abs() - half).max_element() < -less)
    };
    let near_eye = |p: Vec3, less: f32| {
        eye.iter()
            .any(|e| inside(p, *e - eye_half, *e + eye_half, less))
    };
    let mut lay = |skin: &Skin, gone: &dyn Fn(Vec3) -> bool| {
        let first = c.body.vertices.len() as u32;
        for (&p, &n) in skin.p.iter().zip(&skin.n) {
            let (bones, weights) = held(p);
            let q = head(p);
            let shut = if q.length() < 300.0 { hole(q) } else { 0.0 };
            // Hair lies back along it.
            let back = (Vec3::X - n * n.x).normalize_or(Vec3::Y);
            c.body.vertices.push(Vertex {
                pos: set(p),
                normal: turned(n),
                colour: hide(p),
                rough: 0.52 + 0.3 * shut,
                hair: 0.0,
                grain: turned(back),
                loose: 0.0,
                bones,
                weights,
            });
        }
        for t in &skin.tris {
            if !t.iter().all(|&i| gone(skin.p[i])) {
                c.body.indices.extend(t.map(|i| first + i as u32));
            }
        }
    };
    let (fine, wide) = (0.0019, 0.0068);
    lay(
        &nets(
            vec3(-0.02, -0.150, -0.160),
            vec3(0.82, 0.140, 0.160),
            wide,
            &far,
        ),
        &|p| {
            inside(p, face[0], face[1], 0.6 * wide)
                || inside(p, tail[0], tail[1], 0.6 * wide)
                || on_arm(p, 0.6 * wide)
        },
    );
    lay(&nets(face[0], face[1], fine, &far), &|p| {
        near_eye(p, 0.6 * fine)
    });
    lay(&nets(tail[0], tail[1], 0.0036, &far), &|_| false);
    for e in eye {
        lay(&nets(e - eye_half, e + eye_half, 0.00062, &far), &|_| false);
    }
    for a in arms {
        let mut skin = nets(mid - half, mid + half, 0.0036, &|e| far(a.place(e)));
        for (p, n) in skin.p.iter_mut().zip(&mut skin.n) {
            *n = a.square(*p, *n);
            *p = a.place(*p);
        }
        lay(&skin, &|_| false);
    }
    let [_, _, gaze] = SIGHT.axes();
    for s in [1.0f32, -1.0] {
        let side = vec3(1.0, 1.0, s);
        let at = set(unhead(SIGHT.at * side));
        let ball = SIGHT.ball * 0.001;
        let from = c.body.indices.len();
        let grid: Vec<(Vec3, Vec3)> = (0..21 * 13)
            .map(|k| {
                let (a, b) = ((k % 21) as f32 * TAU / 20.0, (k / 21) as f32 * PI / 12.0);
                let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
                (at + n * ball, vec3(0.010, 0.007, 0.005))
            })
            .collect();
        let out = |k: usize| (grid[k].0 - at).normalize_or(Vec3::Y);
        c.sheet(20, 12, &grid, out, [0.05, 0.0], |_| {
            ([0; 4], [1.0, 0.0, 0.0, 0.0])
        });
        let gaze = turned(unhead(gaze * side) - unhead(Vec3::ZERO)).normalize();
        c.body.eyes.push(Eyeball {
            who: SIGHT.who,
            bone: 0,
            at,
            gaze,
            up: (Vec3::Y - gaze * gaze.y).normalize(),
            radius: ball,
            indices: from..c.body.indices.len(),
        });
    }
    c.body.rest = bones();
    c.body
}

/// The same with eyes that look about and shut.
#[must_use]
pub fn grow_seeing() -> (Body, Lids) {
    let mut body = grow();
    let way = |a: Vec3| turned(unhead(a) - unhead(Vec3::ZERO)).normalize();
    let eye = Opening {
        head: 0,
        at: set(unhead(SIGHT.at)),
        axes: SIGHT.axes().map(way),
        radius: SIGHT.ball * 0.001,
        // They are thick, and the skin turns in over their edge further out: measured on the
        // grown body, below more than above.
        edge: &|a| SIGHT.rim(a) * (1.24 + 0.10 * (-a.sin()).max(0.0)),
        lie: 1.18,
        gives: FAR[1],
        parts: RING,
        carried: 0.0,
        third: true,
    };
    let lids = Lids::put_on(&mut body, &eye);
    (body, lids)
}

/// How it goes: slowly, the whole of it in one long wave up and down.
#[must_use]
pub fn swimmer(at: Vec3, yaw: f32, time: f32) -> Swimmer {
    let stroke = Stroke {
        fast: 5.0,
        slow: 0.7,
        rate: 0.48,
        sweep: 0.9,
        lag: 0.75,
        row: 0.35,
        turn: 0.6,
        rises: true,
    };
    Swimmer::new(stroke, bones(), at, yaw, time).by(&water::MANATEE, METRES, &JOINTS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_whole() {
        crate::swim::look_over(&grow(), &swimmer(Vec3::ZERO, 0.0, 0.0).pose(), METRES);
    }

    #[test]
    fn it_swims_to_its_places() {
        crate::swim::try_out(swimmer(vec3(2.0, 0.0, 1.0), 2.0, 0.3), 15.0);
    }

    #[test]
    fn a_flipper_moves_alone() {
        for s in [1.0f32, -1.0] {
            let tip = arm(s).place(Vec3::X * 0.8 * ARM);
            let (bones, weights) = held(tip);
            assert!(weights[2] > 0.95 && bones[2] as usize == JOINTS.len() + usize::from(s < 0.0));
            // The chest beside it does not.
            let chest = vec3(0.30, trunk(0.30)[2], s * trunk(0.30)[1]);
            assert!(held(chest).1[2] < 0.05);
        }
    }
}
