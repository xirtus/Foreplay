// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The veins that show through a person's skin: arms, backs of the hands,
//! lower legs and neck.
//!
//! Paths follow the usual textbook layout (cephalic, basilic, median cubital,
//! great saphenous, external jugular), written by hand as angles around each
//! limb and laid on the person's own rest skin. No two people's veins run
//! alike, so the seed bends them.

use crate::basis::Basis;
use crate::person::Person;
use foreplay_skin::Vein;

type V3 = [f32; 3];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V3, s: f32) -> V3 {
    a.map(|x| x * s)
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn mix(a: V3, b: V3, t: f32) -> V3 {
    add(mul(a, 1.0 - t), mul(b, t))
}

/// One vein as (place along the limb, degrees around it, radius in mm).
type Path = &'static [(f32, f32, f32)];

/// Left arm, T-pose: 0 shoulder, 1 elbow, 2 wrist. Degrees: 0 faces front,
/// 90 up, -90 down. The palm faces down, so the inner forearm turns from the
/// front at the elbow to underneath at the wrist.
const ARM: [Path; 9] = [
    // Cephalic: thumb side of the wrist, outer edge of the biceps, shoulder.
    &[(1.98, 40.0, 1.5), (1.80, 22.0, 1.6), (1.5, 24.0, 1.7), (1.2, 36.0, 1.8), (1.0, 38.0, 1.8), (0.7, 36.0, 1.7), (0.4, 42.0, 1.6), (0.12, 30.0, 1.3)],
    // Basilic: little finger side, then the inner upper arm, where it dives.
    &[(1.95, 165.0, 1.2), (1.75, 215.0, 1.4), (1.45, 258.0, 1.5), (1.15, 292.0, 1.7), (0.95, 300.0, 1.7), (0.70, 296.0, 1.3), (0.55, 292.0, 0.7)],
    // Median cubital: the one blood is taken from.
    &[(1.22, 35.0, 1.6), (1.08, 6.0, 1.8), (0.96, -30.0, 1.8), (0.88, -61.0, 1.6)],
    // Median vein of the forearm, and side branches.
    &[(1.92, -78.0, 0.9), (1.7, -58.0, 1.1), (1.45, -40.0, 1.2), (1.2, -14.0, 1.3), (1.09, 8.0, 1.4)],
    &[(1.62, 23.0, 1.0), (1.5, 2.0, 1.0), (1.36, -14.0, 1.0), (1.28, -23.0, 1.0)],
    &[(1.86, 95.0, 1.0), (1.66, 78.0, 1.1), (1.5, 52.0, 1.1), (1.36, 30.0, 1.2)],
    &[(1.78, 208.0, 0.9), (1.62, 160.0, 1.0), (1.42, 128.0, 0.9), (1.3, 118.0, 0.5)],
    &[(1.45, -40.0, 0.8), (1.34, -62.0, 0.9), (1.24, -76.0, 1.0)],
    &[(0.62, 36.0, 1.0), (0.5, 12.0, 0.9), (0.36, 4.0, 0.5)],
];

/// Left leg: 0 hip, 1 knee, 2 ankle. Degrees: 0 faces front, 90 the inside,
/// 180 the back.
const LEG: [Path; 4] = [
    // Great saphenous, from the front of the inner ankle to the inner thigh.
    &[(2.0, 48.0, 1.5), (1.8, 74.0, 1.5), (1.5, 88.0, 1.6), (1.2, 104.0, 1.6), (1.0, 118.0, 1.6), (0.8, 100.0, 1.5), (0.55, 80.0, 1.0)],
    // Small saphenous, up the back of the calf, and links between them.
    &[(1.98, 215.0, 1.2), (1.75, 192.0, 1.3), (1.45, 184.0, 1.3), (1.2, 182.0, 0.9)],
    &[(1.72, 78.0, 1.0), (1.58, 116.0, 1.1), (1.42, 150.0, 1.0), (1.32, 178.0, 0.8)],
    &[(1.5, 88.0, 1.0), (1.36, 58.0, 0.9), (1.24, 46.0, 0.5)],
];

/// The first skin hit from inside the body along `d` (unit), within `reach`.
fn surface(p: &[V3], tris: &[[u32; 3]], o: V3, d: V3, reach: f32) -> Option<V3> {
    let mut best = reach;
    for t in tris {
        let a = sub(p[t[0] as usize], o);
        if a.iter().any(|x| x.abs() > reach + 0.04) {
            continue;
        }
        let (e1, e2) = (sub(p[t[1] as usize], p[t[0] as usize]), sub(p[t[2] as usize], p[t[0] as usize]));
        let h = cross(d, e2);
        let det = dot(e1, h);
        if det.abs() < 1e-14 {
            continue;
        }
        let u = -dot(a, h) / det;
        let q = cross(mul(a, -1.0), e1);
        let (v, l) = (dot(d, q) / det, dot(e2, q) / det);
        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && l > 0.004 && l < best {
            best = l;
        }
    }
    (best < reach).then(|| add(o, mul(d, best)))
}

/// Surface veins on this person's rest skin (see [`Person::rest_skin`]).
#[must_use]
pub fn skin_veins(person: &Person) -> Vec<Vein> {
    let b = Basis::builtin();
    let skin = person.rest_skin();
    let tris = &b.triangles;
    // Joints of the mean body, moved with this person's skin around them.
    let at = |name: &str| -> Option<V3> {
        let j = b.joints.iter().position(|j| j.name == name)?;
        let c = b.joint_rest[j];
        let (mut sum, mut w) = ([0.0; 3], 0.0);
        for (r, q) in b.base.iter().zip(&skin) {
            let d = sub(*r, c);
            let k = (-dot(d, d) / 0.0025).exp();
            sum = add(sum, mul(sub(*q, *r), k));
            w += k;
        }
        Some(add(c, mul(sum, 1.0 / w.max(1e-9))))
    };
    let mut out = Vec::new();
    let mut lay = |spots: &[(V3, V3, f32)], tris: &[[u32; 3]], reach: f32| {
        let mut v = Vein::default();
        let far: Vec<Option<f32>> = spots
            .iter()
            .map(|&(o, d, _)| surface(&skin, tris, o, d, reach).map(|p| dot(sub(p, o), d)))
            .collect();
        for (k, &(o, d, r)) in spots.iter().enumerate() {
            // The middle one of five, so a ray that slips through a crease or
            // hits the far side of a fold does not pull the vein away.
            let mut near: Vec<f32> = far[k.saturating_sub(2)..(k + 3).min(far.len())].iter().flatten().copied().collect();
            near.sort_by(f32::total_cmp);
            if near.len() > 1 {
                v.points.push(add(o, mul(d, near[near.len() / 2])));
                v.radius.push(r * 0.001);
            }
        }
        let hits = v.points.clone();
        // Skin is lumpy at the scale of the mesh; veins are not.
        for _ in 0..3 {
            let p = v.points.clone();
            for i in 1..p.len().saturating_sub(1) {
                v.points[i] = mix(p[i], mix(p[i - 1], p[i + 1], 0.5), 0.5);
            }
        }
        // Where flesh hangs over a joint the vein still follows it.
        for (p, h) in v.points.iter_mut().zip(&hits) {
            let d = sub(*p, *h);
            *p = add(*h, mul(d, (0.012 / dot(d, d).sqrt().max(1e-9)).min(1.0)));
        }
        // Ends sink out of sight instead of stopping.
        let n = v.radius.len();
        for (i, r) in v.radius.iter_mut().enumerate() {
            *r *= (0.2 + 0.2 * i.min(n - 1 - i) as f32).min(1.0);
        }
        if n > 1 {
            out.push(v);
        }
    };
    let seed = (person.recipe.seed % 997) as f32;
    for (side, s) in [("l", 1.0f32), ("r", -1.0)] {
        let j = |n: &str| at(&format!("{side}_{n}"));
        let limb = |[a, m, z]: [V3; 3], path: Path, id: f32, turn: &dyn Fn(f32) -> V3| -> Vec<(V3, V3, f32)> {
            let n = 44;
            (0..=n)
                .map(|k| {
                    let f = k as f32 / n as f32 * (path.len() - 1) as f32;
                    let i = (f as usize).min(path.len() - 2);
                    let t = f - i as f32;
                    // A smooth curve through the listed spots.
                    let spot = |k: usize| path[k.min(path.len() - 1)];
                    let (p0, p1, p2, p3) = (spot(i.saturating_sub(1)), spot(i), spot(i + 1), spot(i + 2));
                    let curve = |a: f32, b: f32, c: f32, d: f32| {
                        0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t + (3.0 * b - a - 3.0 * c + d) * t * t * t)
                    };
                    let (x, deg, r) = (
                        curve(p0.0, p1.0, p2.0, p3.0),
                        curve(p0.1, p1.1, p2.1, p3.1),
                        curve(p0.2, p1.2, p2.2, p3.2),
                    );
                    // The winding every person has to themselves.
                    let own = seed * 1.7 + id * 2.3 + s;
                    let deg = deg + 5.0 * (x * 9.0 + own).sin() + 3.5 * (x * 23.0 + 1.9 * own).sin();
                    let o = if x < 1.0 { mix(a, m, x) } else { mix(m, z, x - 1.0) };
                    (o, turn(deg.to_radians()), r)
                })
                .collect()
        };
        if let (Some(a), Some(m), Some(z)) = (j("uparm"), j("lowarm"), j("wrist")) {
            for (i, path) in ARM.iter().enumerate() {
                lay(&limb([a, m, z], path, i as f32, &|t| [0.0, t.sin(), t.cos()]), tris, 0.12);
            }
            // Back of the hand: between the knuckles, up to the wrist.
            let knuckles: Vec<V3> = ["index1", "middle1", "ring1", "pinky1"].iter().filter_map(|n| j(n)).collect();
            for (i, k) in knuckles.windows(2).enumerate() {
                let from = mix(k[0], k[1], 0.5);
                let to = add(mix(z, from, 0.12), [0.0, 0.0, 0.010 - 0.010 * i as f32]);
                let line: Vec<_> = (0..=18)
                    .map(|n| {
                        let t = n as f32 / 18.0;
                        let sway = 0.0035 * (t * 6.0 + seed + 2.1 * i as f32).sin() * (t * std::f32::consts::PI).sin();
                        (add(mix(from, to, t), [0.0, -0.004, sway]), [0.0, 1.0, 0.0], 0.8 + 0.5 * t)
                    })
                    .collect();
                lay(&line, tris, 0.05);
            }
        }
        if let (Some(a), Some(m), Some(z)) = (j("upleg"), j("lowleg"), j("foot")) {
            // Heavy thighs and calves touch: look at one leg at a time.
            let own: Vec<[u32; 3]> =
                tris.iter().filter(|t| t.iter().all(|&i| s * b.base[i as usize][0] > -0.02)).copied().collect();
            for (i, path) in LEG.iter().enumerate() {
                let mut rays = limb([a, m, z], path, 20.0 + i as f32, &|t| [-s * t.sin(), 0.0, t.cos()]);
                for (o, ..) in &mut rays {
                    // A heavy calf hangs behind the bones: look out from
                    // well inside the leg, not from its shin.
                    let hit = |z: f32| surface(&skin, &own, *o, [0.0, 0.0, z], 0.14).map(|p| p[2]);
                    if let Some(back) = hit(-1.0) {
                        let front = hit(1.0).unwrap_or(o[2]);
                        let edge = 0.35 * (front - back);
                        o[2] = o[2].clamp(back + edge, front - edge);
                    }
                }
                lay(&rays, &own, 0.14);
            }
        }
        // External jugular: from behind the jaw to the middle of the collarbone.
        if let (Some(head), Some(neck)) = (at("c_head"), at("c_neck")) {
            let line: Vec<_> = (0..=20)
                .map(|n| {
                    let t = n as f32 / 20.0;
                    let turn = (8.0 + 34.0 * t + 4.0 * (t * 7.0 + seed).sin()).to_radians();
                    (mix(head, neck, 0.05 + 0.95 * t), [s * turn.cos(), 0.0, turn.sin()], 1.2 + 0.7 * t)
                })
                .collect();
            lay(&line, tris, 0.10);
        }
    }
    out
}
