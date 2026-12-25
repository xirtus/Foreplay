//! Sea slugs: the Spanish shawl and the sea clown.

use super::{Frame, Heap, Kind, cloud, grain, through};
use crate::coat::smooth;
use crate::garibaldi::hash;
use bevy_math::{Vec3, vec2, vec3};
use std::f32::consts::TAU;

pub static SHAWL: Kind = Kind {
    name: "spanishshawl",
    frame: Frame::Row(46.0),
    reach: 29.0,
    high: 14.0,
    pace: 0.0022,
    sway: 0.0,
    grow: shawl,
};
pub static CLOWN: Kind = Kind {
    name: "seaclown",
    frame: Frame::Row(64.0),
    reach: 35.0,
    high: 20.0,
    pace: 0.0016,
    sway: 0.0,
    grow: clown,
};

/// Along the body from nose to tail: half its width, how high its back is, and
/// how wide its foot.
type Line = [[f32; 3]];

fn body(line: &Line, long: f32, u: f32, t: f32) -> Vec3 {
    let way: Vec<Vec3> = line.iter().map(|w| Vec3::from(*w)).collect();
    // The nose is as round as a thumb.
    let nose = 0.1;
    let w = through(&way, t.max(nose)).max(Vec3::ZERO);
    let k = (1.0 - (1.0 - (t / nose).min(1.0)).powi(2)).sqrt();
    let (s, c) = (u * TAU).sin_cos();
    // Round above; below it draws in and spreads again to its foot.
    let y = w.y * (0.5 + 0.5 * c);
    let foot = smooth(0.30, 0.0, y / w.y.max(0.01));
    let x = s.abs().powf(0.85).copysign(s) * (w.x + (w.z - w.x) * foot);
    let mid = 0.42 * w.y;
    vec3(x * k, mid + (y - mid) * k, (0.5 - t) * long)
}

/// Rows of a net crowded together at the nose, where it is most bent.
fn blunt(t: f32) -> f32 {
    if t < 0.2 {
        2.5 * t * t
    } else {
        0.1 + (t - 0.2) * 1.125
    }
}

const SLIM: &Line = &[
    [0.0, 2.6, 0.0],
    [2.1, 4.4, 2.2],
    [2.5, 5.0, 2.8],
    [2.5, 5.2, 2.8],
    [2.5, 5.2, 2.8],
    [2.4, 4.9, 2.6],
    [2.1, 4.3, 2.3],
    [1.7, 3.4, 1.9],
    [1.1, 2.3, 1.3],
    [0.6, 1.3, 0.7],
    [0.0, 0.5, 0.0],
];

#[allow(clippy::too_many_lines)]
fn shawl(h: &mut Heap) {
    let violet = vec3(0.200, 0.040, 0.520);
    h.hide(
        [56.0, 150.0],
        [0.20, 0.22],
        |u, t| {
            let t = blunt(t);
            let p = body(SLIM, 46.0, u, t);
            let own = cloud(p * 0.55);
            let c = violet.lerp(vec3(0.33, 0.095, 0.66), smooth(0.55, 0.0, p.y / 7.0));
            let c = c.lerp(vec3(0.20, 0.12, 0.74), smooth(0.80, 1.0, t));
            (
                p + vec3(0.0, 0.18 * own * smooth(0.0, 0.1, t), 0.0),
                c * (1.0 + 0.16 * own),
            )
        },
        |p| vec3(p.x, p.y - 3.0, 0.0),
    );
    // The shawl: tufts of flames in rows down both sides of its back, each
    // with a branch of its gut inside, armed with stings from its food.
    let step = if h.fine < 0.4 { 2 } else { 1 };
    for side in [1.0f32, -1.0] {
        for i in (0..96).step_by(step) {
            let k = vec2(i as f32, side);
            let own = [1.0, 2.0, 3.0, 4.0].map(|j| hash(k * 1.7 + j) - 0.5);
            // In clusters, with gaps between them.
            let group = (i / 12) as f32;
            let t = 0.215 + 0.086 * group + 0.046 * ((i % 4) as f32 / 3.0) + 0.012 * own[0];
            let u = side * (0.105 + 0.035 * ((i / 4) % 3) as f32 + 0.012 * own[1]);
            let root = body(SLIM, 46.0, u, t);
            let out = vec3(
                side * (0.85 + 0.30 * ((i / 4) % 3) as f32 + 0.4 * own[2]),
                0.80 + 0.35 * own[3],
                -0.55 + 0.5 * own[0],
            )
            .normalize();
            let long = (7.4 + 2.6 * own[1])
                * (1.0 - 0.45 * smooth(0.60, 0.92, t))
                * (0.75 + 0.25 * smooth(0.22, 0.34, t));
            let bend = vec3(0.35 * own[2], -0.12, -0.30 + 0.5 * own[3]) * long;
            let p = |t: f32| root - out * 0.5 + out * long * t + bend * t * t;
            let fat = 0.60 * if step > 1 { 1.4 } else { 1.0 };
            h.limb(
                &[p(0.0), p(0.35), p(0.7), p(1.0)],
                [8.0, 9.0],
                [0.18, 0.45],
                |t, _| {
                    fat * (0.62 + 0.75 * smooth(0.0, 0.35, t))
                        * (1.0 - smooth(0.40, 1.0, t) * 0.62)
                        * (1.0 - t.powi(8)).max(0.0).sqrt()
                },
                |t, u| {
                    let c = vec3(0.45, 0.075, 0.30)
                        .lerp(vec3(0.80, 0.130, 0.012), smooth(0.02, 0.16, t));
                    let c = c.lerp(vec3(0.92, 0.420, 0.080), smooth(0.35, 1.0, t));
                    let core = 0.5 + 0.5 * (u * TAU * 2.0).cos();
                    c * (0.86 + 0.20 * core)
                },
            );
        }
        // Its feelers: a long smooth pair at the mouth, and a pair with leaves
        // on its head that smells the water.
        let root = vec3(side * 1.4, 2.2, 21.2);
        let p = |x: f32, y: f32, z: f32| root + vec3(side * x, y, z);
        h.limb(
            &[
                p(-0.5, 0.0, -1.0),
                p(3.0, 0.6, 4.4),
                p(8.0, 0.8, 7.4),
                p(14.0, 2.6, 6.2),
            ],
            [14.0, 18.0],
            [0.18, 0.35],
            |t, _| (1.15 - 0.80 * t) * (1.0 - t.powi(14)).max(0.0).sqrt(),
            |t, _| violet.lerp(vec3(0.50, 0.46, 0.88), smooth(0.2, 0.9, t)),
        );
        let root = vec3(side * 1.15, 4.4, 17.4);
        let p = |x: f32, y: f32, z: f32| root + vec3(side * x, y, z);
        h.limb(
            &[
                p(-0.2, -0.6, 0.0),
                p(0.8, 2.3, 0.3),
                p(1.8, 5.2, 0.0),
                p(2.7, 7.8, -0.5),
            ],
            [14.0, 44.0],
            [0.22, 0.25],
            |t, _| {
                let club = smooth(0.24, 0.40, t);
                let leaf = 0.18 * club * (t * TAU * 15.0).sin().abs();
                (0.54 + 0.32 * club + leaf)
                    * (1.0 - 0.45 * smooth(0.55, 1.0, t))
                    * (1.0 - t.powi(12)).max(0.0).sqrt()
            },
            |t, _| {
                violet.lerp(vec3(0.74, 0.070, 0.012), smooth(0.18, 0.34, t))
                    * (0.75 + 0.4 * (t * TAU * 15.0).sin().abs())
            },
        );
    }
}

const STOUT: &Line = &[
    [0.0, 3.0, 0.0],
    [8.6, 7.6, 6.6],
    [6.0, 10.2, 6.0],
    [6.2, 11.6, 6.4],
    [6.7, 12.6, 6.8],
    [7.0, 13.0, 7.0],
    [6.8, 12.4, 6.8],
    [6.0, 10.6, 6.2],
    [5.0, 8.0, 5.4],
    [3.6, 5.0, 4.2],
    [0.0, 1.0, 0.0],
];

fn clown(h: &mut Heap) {
    let white = vec3(0.60, 0.63, 0.68);
    let orange = vec3(0.84, 0.105, 0.008);
    h.hide(
        [90.0, 180.0],
        [0.22, 0.30],
        |u, t| {
            let t = blunt(t);
            let p = body(STOUT, 64.0, u, t);
            let (d, own) = grain(p * 0.36);
            let mark = smooth(0.17 + 0.18 * own, 0.12 + 0.16 * own, d)
                * smooth(0.10, 0.22, p.y / 15.0)
                * smooth(0.86, 0.74, t);
            let (e, _) = grain(p * 1.1);
            let mote = smooth(0.24, 0.10, e);
            let rim = smooth(0.955, 0.985, t);
            let c = white.lerp(vec3(0.44, 0.47, 0.60), 0.45 * smooth(0.55, 0.0, p.y / 15.0));
            let c = c
                .lerp(vec3(0.84, 0.84, 0.82), 0.6 * mote)
                .lerp(orange, mark.max(rim));
            let up = vec3(p.x * 0.10, 0.9, 0.0).normalize();
            (
                p + up * (1.1 * mark + 0.22 * mote + 0.25 * cloud(p * 0.3)) * smooth(0.0, 0.08, t),
                c,
            )
        },
        |p| vec3(p.x, p.y - 6.0, 0.0),
    );
    let finger = |h: &mut Heap, root: Vec3, way: Vec3, long: f32, fat: f32, from: f32| {
        let tip = root + way.normalize_or(Vec3::Y) * long;
        h.limb(
            &[
                root - way.normalize_or(Vec3::Y) * 0.6,
                root.lerp(tip, 0.5),
                tip,
            ],
            [10.0, 9.0],
            [0.22, 0.30],
            |t, u| {
                fat * (1.0 - 0.42 * t + 0.05 * smooth(0.55, 0.8, t) * (1.0 + (u * TAU * 5.0).cos()))
                    * (1.0 - t.powi(9)).max(0.0).sqrt()
            },
            |t, _| white.lerp(orange, smooth(from, from + 0.25, t)),
        );
    };
    let step = if h.fine < 0.4 { 2 } else { 1 };
    // Fingers along the edge of its back, and branched ones round its brow.
    for side in [1.0f32, -1.0] {
        for i in (0..9).step_by(step) {
            let own = hash(vec2(i as f32, side));
            let t = 0.20 + 0.52 * i as f32 / 8.0;
            let root = body(
                STOUT,
                64.0,
                side * (0.055 + 0.13 * own),
                t + 0.03 * (own - 0.5),
            );
            finger(
                h,
                root,
                vec3(0.7 * side, 1.0, 0.3 * (own - 0.5)),
                1.5 + 1.6 * own,
                1.15,
                -0.05,
            );
        }
        for i in 0..9 {
            let own = hash(vec2(i as f32 + 40.0, side));
            let a = 0.10 + 0.20 * i as f32;
            let way = vec3(side * a.sin(), 0.12 + 0.2 * own, a.cos());
            let root = vec3(way.x * 8.6, 4.0 + 0.6 * own, 26.0 + 5.0 * a.cos());
            finger(h, root, way, 3.4 + 1.2 * own, 0.72, 0.30);
            for b in [-0.7f32, 0.7] {
                let fork = vec3(
                    way.x * b.cos() + way.z * b.sin(),
                    0.35,
                    way.z * b.cos() - way.x * b.sin(),
                );
                finger(h, root + way.normalize() * 2.0, fork, 2.0 + own, 0.50, 0.05);
            }
        }
        // The pair that smells, leaved, in a sheath.
        let root = body(STOUT, 64.0, side * 0.085, 0.14);
        h.limb(
            &[
                root - Vec3::Y * 0.8,
                root + vec3(side * 0.6, 3.2, 0.2),
                root + vec3(side * 1.3, 7.2, 0.0),
            ],
            [16.0, 44.0],
            [0.22, 0.25],
            |t, _| {
                let club = smooth(0.30, 0.42, t);
                let leaf = 0.30 * club * (t * TAU * 13.0).sin().abs();
                (1.05 + 0.35 * club + leaf)
                    * (1.0 - 0.60 * smooth(0.60, 1.0, t))
                    * (1.0 - t.powi(12)).max(0.0).sqrt()
            },
            |t, _| {
                white.lerp(orange, smooth(0.22, 0.36, t))
                    * (0.78 + 0.3 * (t * TAU * 13.0).sin().abs())
            },
        );
    }
    // Its gills stand in a plume of five on its back.
    let hub = body(STOUT, 64.0, 0.0, 0.60);
    for i in 0..5 {
        let a = i as f32 / 5.0 * TAU + 0.3;
        let out = vec3(a.sin(), 0.0, a.cos());
        let side = vec3(a.cos(), 0.0, -a.sin());
        let at = |t: f32| hub + out * (1.2 + 5.6 * t) + Vec3::Y * (6.4 * t - 1.6 * t * t - 0.6);
        let dye = |t: f32| white.lerp(orange, smooth(0.25, 0.60, t));
        h.limb(
            &[at(0.0), at(0.5), at(1.0)],
            [10.0, 9.0],
            [0.22, 0.35],
            |t, _| 0.80 * (1.0 - 0.6 * t),
            |t, _| dye(t),
        );
        for j in 1..9 {
            let t = j as f32 / 9.0;
            for s in [1.0f32, -1.0] {
                let long = 3.0 * (1.0 - 0.55 * t);
                let from = at(t);
                let way = side * s + Vec3::Y * 0.55 + out * 0.45;
                let to = from + way.normalize() * long;
                h.limb(
                    &[from, from.lerp(to, 0.5) + Vec3::Y * 0.2, to],
                    [6.0, 5.0],
                    [0.22, 0.4],
                    |t, _| 0.40 * (1.0 - 0.5 * t) * (1.0 - t.powi(9)).max(0.0).sqrt(),
                    |k, _| dye(t + 0.35 * k),
                );
            }
        }
    }
}
