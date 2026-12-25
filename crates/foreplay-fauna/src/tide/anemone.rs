//! The giant green anemone.

use super::{Frame, Heap, Kind, cloud, grain};
use crate::coat::smooth;
use crate::garibaldi::hash;
use bevy_math::{Vec3, vec2, vec3};
use std::f32::consts::TAU;

pub static GREEN: Kind = Kind {
    name: "anemone",
    frame: Frame::Ring(46.0, 44.0),
    reach: 88.0,
    high: 74.0,
    pace: 0.0,
    sway: 0.075,
    grow,
};

/// Its wall from the foot up over the rim and in over the disc to the mouth:
/// radius and height.
const WALL: [[f32; 2]; 12] = [
    [47.0, -3.0],
    [45.0, 3.0],
    [41.0, 14.0],
    [42.0, 27.0],
    [48.0, 38.0],
    [56.0, 45.5],
    [58.5, 48.5],
    [55.0, 50.5],
    [42.0, 48.0],
    [24.0, 44.5],
    [10.0, 46.0],
    [3.0, 43.0],
];

fn wall(v: f32) -> [f32; 2] {
    let way: Vec<Vec3> = WALL.iter().map(|w| vec3(w[0], w[1], 0.0)).collect();
    let p = super::through(&way, v);
    [p.x, p.y]
}

fn grow(h: &mut Heap) {
    let line: Vec<[f32; 2]> = (0..=400).map(|i| wall(i as f32 / 400.0)).collect();
    let at = |v: f32| {
        let x = (v * 400.0).min(399.99);
        let (i, f) = (x as usize, x.fract());
        [0, 1].map(|k| line[i][k] + (line[i + 1][k] - line[i][k]) * f)
    };
    h.hide(
        [150.0, 110.0],
        [0.24, 0.12],
        |u, v| {
            let a = u * TAU;
            let [r, y] = at(v);
            let (sin, cos) = a.sin_cos();
            let p = vec3(sin * r, y, cos * r);
            let low = smooth(0.52, 0.40, v);
            let disc = smooth(0.62, 0.72, v);
            // Warts in rows on its side, that hold sand and shell.
            let row = a / TAU * 72.0;
            let lie = vec2(row - row.round(), (v * 21.0).fract() - 0.5) * vec2(1.0, 0.9);
            let wart = smooth(0.42, 0.10, lie.length()) * low;
            let (d, own) = grain(p * 0.20);
            let grit = smooth(0.30, 0.22, d) * smooth(0.72, 0.78, own) * low;
            // Folds that run in to the mouth, and its two lips.
            let fold = (a * 48.0).cos();
            let lips = smooth(0.90, 0.96, v);
            let r = r * (1.0 + 0.04 * (a * 2.0).cos() * lips)
                + 2.0 * wart
                + 1.2 * grit
                + 1.1 * cloud(p * 0.07) * low;
            let y = y + 0.42 * fold * disc + 1.3 * (a * 12.0).cos().abs() * lips;
            let flat = 1.0 - 0.65 * lips * a.sin().abs();
            let p = vec3(sin * r * flat, y, cos * r);
            let olive = vec3(0.105, 0.130, 0.038).lerp(vec3(0.150, 0.215, 0.080), wart);
            let shell = vec3(0.52, 0.44, 0.36) * (0.4 + own);
            let green = vec3(0.110, 0.330, 0.130) * (0.88 + 0.16 * fold);
            let green = green.lerp(vec3(0.255, 0.300, 0.105), smooth(0.80, 0.95, v));
            let c = green.lerp(olive.lerp(shell, 0.85 * grit), low);
            (p, c * (1.0 + 0.18 * cloud(p * 0.16)))
        },
        |p| vec3(p.x, if p.y > 44.0 { 60.0 } else { 0.0 }, p.z),
    );
    let step = if h.fine < 0.4 { 2 } else { 1 };
    // Rows from the rim inwards; six at the first, and twice as many outside.
    let rows = [
        (57.0, 48.5, 72, 31.0, 0.05),
        (53.0, 50.0, 60, 32.0, 0.38),
        (47.5, 49.2, 48, 30.0, 0.78),
        (41.0, 48.0, 36, 27.0, 1.20),
        (34.5, 46.6, 24, 23.0, 1.75),
    ];
    for (n, (r, y, count, long, rise)) in rows.into_iter().enumerate() {
        for i in (0..count).step_by(step) {
            let k = i as f32 + 100.0 * n as f32;
            let own = [1.0, 2.0, 3.0, 4.0].map(|j| hash(vec2(k, j)) - 0.5);
            let a = (i as f32 + 0.5 * (n % 2) as f32 + 0.35 * own[0]) / count as f32 * TAU;
            let out = vec3(a.sin(), 0.0, a.cos());
            let side = vec3(a.cos(), 0.0, -a.sin());
            let root = out * (r + 2.0 * own[1]) + Vec3::Y * (y - 1.0);
            let long = long * (1.0 + 0.30 * own[2]);
            let rise = rise + 0.35 * own[3];
            let way = (out + Vec3::Y * rise).normalize();
            let bend = 0.30 * cloud(root * 0.05 + 3.0) + 0.30 * own[1];
            let lift = 0.30 + 0.25 * own[0];
            let p = |t: f32| {
                root + way * long * t
                    + (Vec3::Y * lift * (1.0 - 0.4 * rise) + side * bend) * long * t * t
            };
            let fat = 4.0 * if step > 1 { 1.6 } else { 1.0 } * (0.92 + 0.3 * own[2]);
            h.limb(
                &[p(0.0), p(0.33), p(0.66), p(1.0)],
                [9.0, 11.0],
                [0.22, 0.42],
                |t, u| {
                    let soft = 1.0 + 0.05 * (t * 34.0 + 4.0 * u).sin();
                    fat * soft * (1.0 - 0.60 * t.powf(1.4)) * (1.0 - t.powi(9)).max(0.0).sqrt()
                },
                |t, u| {
                    let c = vec3(0.075, 0.270, 0.085)
                        .lerp(vec3(0.240, 0.440, 0.215), smooth(0.05, 0.60, t));
                    let c = c.lerp(vec3(0.36, 0.30, 0.52), 0.80 * smooth(0.70, 1.0, t));
                    c * (0.94 + 0.12 * (u * TAU).sin())
                },
            );
        }
    }
}
