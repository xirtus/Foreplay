//! The purple urchin of the kelp and the tide pools.

use super::{Frame, Heap, Kind, cloud, grain};
use crate::coat::smooth;
use crate::garibaldi::hash;
use bevy_math::{Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

pub static PURPLE: Kind = Kind {
    name: "urchin",
    frame: Frame::Ring(20.0, 12.0),
    reach: 66.0,
    high: 58.0,
    pace: 0.0007,
    sway: 0.035,
    grow,
};

/// On its shell, by the angle round it and down from the top.
fn shell(a: f32, down: f32) -> Vec3 {
    let (s, c) = down.sin_cos();
    let high = if c > 0.0 { 17.0 } else { 9.0 };
    vec3(a.sin() * s * 30.0, 12.0 + high * c, a.cos() * s * 30.0)
}

fn grow(h: &mut Heap) {
    h.hide(
        [90.0, 34.0],
        [0.5, 0.0],
        |u, v| {
            let p = shell(u * TAU, v * PI);
            let (d, own) = grain(p * 0.42);
            let out = (p - Vec3::Y * 12.0).normalize_or(Vec3::Y);
            let colour = vec3(0.060, 0.012, 0.050) * (0.7 + 0.6 * own);
            (p + out * 0.9 * smooth(0.45, 0.10, d), colour)
        },
        |p| p - Vec3::Y * 12.0,
    );
    let step = if h.fine < 0.4 { 3 } else { 1 };
    let count = 520;
    for i in (0..count).step_by(step) {
        let k = i as f32;
        let (own, other) = (hash(vec2(k, 1.0)), hash(vec2(k, 2.0)));
        let down = (1.0 - 1.62 * (k + 0.5) / count as f32).acos();
        let a = k * 2.399_963;
        let root = shell(a, down);
        let up = shell(a, (down - 0.02).max(0.0)) - shell(a, down + 0.02);
        let round = vec3(a.cos(), 0.0, -a.sin());
        let out = round.cross(up).normalize_or(Vec3::Y);
        let out = if out.dot(root - Vec3::Y * 12.0) < 0.0 {
            -out
        } else {
            out
        };
        // Long ones and, between them, short ones.
        let big = own > 0.36;
        let long = if big {
            24.0 + 11.0 * other
        } else {
            8.0 + 8.0 * other
        };
        let long = long * (1.0 - 0.45 * smooth(1.75, 2.3, down));
        let lean = vec3(
            hash(vec2(k, 3.0)) - 0.5,
            hash(vec2(k, 4.0)) - 0.35,
            hash(vec2(k, 5.0)) - 0.5,
        );
        let way = (out + lean * 0.30).normalize();
        // Those below bend up from the rock they stand on.
        let tip = root + way * long;
        let tip = tip.with_y(tip.y.max(1.0 + 1.5 * own));
        let thick = if big { 1.28 } else { 0.80 } * if step > 1 { 1.8 } else { 1.0 };
        let tint = vec3(0.105, 0.022, 0.255).lerp(vec3(0.195, 0.030, 0.200), hash(vec2(k, 6.0)));
        h.limb(
            &[root, root.lerp(tip, 0.5), tip],
            [6.0, 4.0],
            [0.30, 0.10],
            |t, u| {
                // Fluted, with a collar where the muscle grips it.
                let flute = 1.0 + 0.075 * (u * TAU * 9.0).cos();
                let collar = 0.35 * smooth(0.07, 0.03, t);
                thick * flute * (1.0 - 0.40 * t + collar) * (1.0 - t.powi(16)).max(0.0).sqrt()
            },
            |t, u| {
                let groove = 0.80 + 0.28 * (u * TAU * 9.0).cos();
                let c = (tint * 0.35).lerp(tint, smooth(0.02, 0.35, t));
                let c = c.lerp(vec3(0.32, 0.17, 0.50), 0.55 * smooth(0.55, 1.0, t));
                c * groove * (0.75 + 0.5 * own)
            },
        );
    }
    // Feet of water reach out between the spines, each with a sucker.
    if h.fine < 0.8 {
        return;
    }
    for i in 0..230 {
        let k = i as f32;
        let own = hash(vec2(k, 11.0));
        let a = ((i % 10) as f32 + 0.32 * (own - 0.5)) / 10.0 * TAU;
        let down = 0.75 + 1.25 * hash(vec2(k, 12.0));
        let root = shell(a, down);
        let out = (root - Vec3::Y * 9.0).normalize();
        let drift = vec3(
            cloud(root * 0.09),
            0.5 * cloud(root * 0.11 + 4.0),
            cloud(root * 0.10 + 9.0),
        );
        let long = 16.0 + 18.0 * hash(vec2(k, 13.0));
        let tip = root + (out + drift * 0.9).normalize() * long;
        let tip = tip.with_y(tip.y.max(0.8));
        let mid = root.lerp(tip, 0.55) + drift * 5.0;
        h.limb(
            &[root, mid, tip],
            [5.0, 7.0],
            [0.25, 0.35],
            |t, _| (0.26 + 0.42 * smooth(0.93, 0.965, t)) * (1.0 - t.powi(60)).max(0.0).sqrt(),
            |t, _| vec3(0.26, 0.030, 0.055).lerp(vec3(0.50, 0.16, 0.20), smooth(0.85, 1.0, t)),
        );
    }
}
