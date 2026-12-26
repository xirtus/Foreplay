// SPDX-License-Identifier: MPL-2.0
//! What stands under the roof of a small country station: the cast iron frames that carry the
//! canopy, the lanterns that hang in them and the benches back to back. Height 0 is the platform.

use crate::church::PALE;
use crate::house::face_marked;
use crate::sculpt::{v2, v3};
use crate::street::{IRON, fluted, lantern, ring, scroll, slat};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, plate, tube};
use foreplay_polyamour::handmade_kit::Rng;
use foreplay_polyamour::roman_arch::outward;
use std::f64::consts::{FRAC_PI_2, PI};

/// Where the roof's boards lie: their two eaves (`x`, height) and the ridge over the column.
pub const EAVES: [DVec2; 2] = [DVec2::new(-2.65, 3.35), DVec2::new(2.85, 3.35)];
pub const RIDGE: f64 = 4.15;

/// A flat bar with broken edges bent along `path`: `wide` along `side`, `deep` across the bend.
fn bar(path: &[DVec3], side: DVec3, wide: f64, deep: impl Fn(f64) -> f64) -> PieceMesh {
    let n = path.len();
    let rows: Vec<[DVec3; 8]> = (0..n)
        .map(|i| {
            let on = (path[(i + 1).min(n - 1)] - path[i.max(1) - 1]).normalize();
            let up = on.cross(side).normalize();
            let (w, d) = (wide * 0.5, deep(i as f64 / (n - 1) as f64) * 0.5);
            let e = w.min(d) * 0.4;
            [v2(-w + e, -d), v2(w - e, -d), v2(w, -d + e), v2(w, d - e), v2(w - e, d), v2(-w + e, d), v2(-w, d - e), v2(-w, -d + e)].map(|q| path[i] + side * q.x + up * q.y)
        })
        .collect();
    let mut m = PieceMesh::default();
    for r in rows.windows(2) {
        for i in 0..8 {
            let j = (i + 1) % 8;
            face_marked(&mut m, &[r[0][i], r[0][j], r[1][j], r[1][i]], 0.3);
        }
    }
    face_marked(&mut m, &rows[0].iter().rev().copied().collect::<Vec<_>>(), 0.3);
    face_marked(&mut m, &rows[n - 1], 0.3);
    outward(m)
}

/// A round bar that bends smoothly through `p`.
pub(crate) fn bent(p: &[DVec3], thick: f64, sides: usize) -> PieceMesh {
    let at = |i: usize| p[i.min(p.len() - 1)];
    let mut way = vec![p[0]];
    for i in 0..p.len() - 1 {
        let (a, b, c, d) = (at(i.max(1) - 1), at(i), at(i + 1), at(i + 2));
        way.extend((1..=3).map(|k| {
            let t = f64::from(k) / 3.0;
            (b * 2.0 + (c - a) * t + (a * 2.0 - b * 5.0 + c * 4.0 - d) * t * t + (b * 3.0 - a - c * 3.0 + d) * t * t * t) * 0.5
        }));
    }
    tube(&way, thick, sides)
}

/// A flat hoop round `mid` in the plane of `x` and `y`.
fn hoop(mid: DVec3, x: DVec3, y: DVec3, r: f64, thick: f64) -> PieceMesh {
    let (n, sides) = if r > 0.09 { (18, 6) } else { (12, 5) };
    tube(&(0..=n).map(|i| { let a = 2.0 * PI * f64::from(i) / f64::from(n); mid + (x * a.cos() + y * a.sin()) * r }).collect::<Vec<_>>(), thick, sides)
}

fn bolt(m: &mut BuildingModel, at: DVec3, out: DVec3, r: f64) {
    let id = m.shape(lathe(&[v2(r, -0.004), v2(r, r * 0.5), v2(r * 0.6, r * 0.95), v2(0.0, r)], DVec3::ZERO, 6), IRON);
    m.place(id, at, DMat3::from_quat(bevy_math::DQuat::from_rotation_arc(DVec3::Y, out)), DVec3::ONE);
}

/// One frame of the canopy: a fluted column on a stone, four pierced brackets, two rafters with
/// their ties. The roof falls to both sides along `x`, the platform runs along `z`.
pub fn column(m: &mut BuildingModel) {
    // a stone with weathered shoulders
    m.once(lathe(&[v2(0.0, -0.25), v2(0.29, -0.25), v2(0.29, 0.10), v2(0.27, 0.135), v2(0.20, 0.17), v2(0.0, 0.17)], DVec3::ZERO, 8), PALE);
    // a foot of eight sides bolted down, a bulb of leaves, a shaft with flutes
    m.once(lathe(&[v2(0.0, 0.165), v2(0.185, 0.165), v2(0.185, 0.19), v2(0.14, 0.205), v2(0.13, 0.23), v2(0.125, 0.52), v2(0.14, 0.535), v2(0.145, 0.555), v2(0.13, 0.575), v2(0.10, 0.59)], DVec3::ZERO, 8), IRON);
    for p in ring(0.158, 0.19, 8, 0.0) {
        bolt(m, p, DVec3::Y, 0.012);
    }
    m.once(fluted(&[v2(0.092, 0.58), v2(0.122, 0.63), v2(0.128, 0.70), v2(0.108, 0.80), v2(0.080, 0.90), v2(0.072, 0.95)], 8, 0.20, 32), IRON);
    m.once(lathe(&[v2(0.06, 0.94), v2(0.092, 0.95), v2(0.102, 0.972), v2(0.092, 0.995), v2(0.06, 1.01)], DVec3::ZERO, 18), IRON);
    m.once(fluted(&[0.0, 0.05, 0.3, 0.6, 0.95, 1.0].map(|t| v2(0.072 - 0.013 * t, 1.0 + 1.40 * t)), 12, 0.13, 48), IRON);
    // the ring the brackets spring from, a neck, a bell of leaves and its plate
    m.once(lathe(&[v2(0.05, 2.38), v2(0.082, 2.39), v2(0.098, 2.415), v2(0.098, 2.445), v2(0.082, 2.47), v2(0.055, 2.48)], DVec3::ZERO, 18), IRON);
    m.once(lathe(&[v2(0.056, 2.47), v2(0.054, 2.80), v2(0.053, 3.06)], DVec3::ZERO, 16), IRON);
    m.once(fluted(&[v2(0.054, 3.04), v2(0.060, 3.10), v2(0.085, 3.18), v2(0.118, 3.235), v2(0.112, 3.25)], 8, 0.24, 32), IRON);
    m.once(lathe(&[v2(0.0, 3.235), v2(0.135, 3.235), v2(0.145, 3.25), v2(0.145, 3.275), v2(0.0, 3.275)], DVec3::ZERO, 8), IRON);
    for k in 0..4 {
        let x = DMat3::from_rotation_y(FRAC_PI_2 * f64::from(k)) * DVec3::X;
        let across = x.cross(DVec3::Y);
        // the wide ones carry the rafters, the others stiffen the roof along the platform
        let (long, head) = if k % 2 == 0 { (1.25, 3.235) } else { (0.92, 3.235) };
        let low = 2.44;
        let p = |a: f64, y: f64| x * a + DVec3::Y * y;
        // a quarter bend, thicker at the column, and the straight bar under the roof
        let arc: Vec<DVec3> = (0..=14).map(|i| { let w = FRAC_PI_2 * f64::from(i) / 14.0; p(0.075 + (long - 0.075) * (1.0 - w.cos()), low + (head - 0.02 - low) * w.sin()) }).collect();
        m.once(bar(&arc, across, 0.034, |t| 0.052 - 0.020 * t), IRON);
        m.once(bar(&[p(0.05, head), p(long * 0.5, head), p(long + 0.05, head)], across, 0.050, |_| 0.032), IRON);
        // the corner between them: a hoop with a four-leaved flower, two scrolls and a small hoop
        let r = (long * 0.155).min(0.17);
        let mid = p(0.075 + r + 0.030, head - r - 0.030);
        m.once(hoop(mid, x, DVec3::Y, r, 0.0105), IRON);
        m.once(hoop(mid, x, DVec3::Y, r * 0.80, 0.0055), IRON);
        for q in 0..4 {
            let a = FRAC_PI_2 * f64::from(q) + PI * 0.25;
            let d = x * a.cos() + DVec3::Y * a.sin();
            m.once(hoop(mid + d * r * 0.40, x, DVec3::Y, r * 0.37, 0.0065), IRON);
        }
        m.once(lathe(&[v2(0.0, -0.014), v2(0.018, -0.008), v2(0.018, 0.008), v2(0.0, 0.014)], mid, 8), IRON);
        let s = long * 0.095;
        m.once(scroll(p(0.075 + 2.0 * r + 0.045 + s, head - 0.027 - s), x, DVec3::Y, [s * 0.18, s], [PI * 3.0, PI * 0.5], 0.0085), IRON);
        m.once(scroll(p(0.085 + s * 0.70, head - 2.0 * r - 0.055 - s * 0.70), x, DVec3::Y, [s * 0.14, s * 0.70], [-PI * 1.6, PI], 0.0075), IRON);
        let far = 0.075 + 2.0 * r + 0.060 + 2.0 * s;
        m.once(hoop(p(far + 0.040, head - 0.060), x, DVec3::Y, 0.040, 0.0075), IRON);
        for (a, y) in [(0.02, head + 0.016), (long * 0.93, head + 0.016)] {
            for e in [-1.0, 1.0] {
                bolt(m, p(a + 0.05, y) + across * 0.012 * e, DVec3::Y, 0.008);
            }
        }
    }
    // rafters with a turned-up foot, a tie of round iron with its tightener, and a post to the ridge
    for (k, eave) in EAVES.iter().enumerate() {
        let e = if k == 0 { -1.0 } else { 1.0 };
        let (from, to) = (v3(eave.x - e * 0.03, eave.y - 0.062, 0.0), v3(0.0, RIDGE - 0.062, 0.0));
        let at = |t: f64| from.lerp(to, t);
        m.tint = 0.4;
        m.once(bar(&[at(0.0), at(0.35), at(0.7), at(1.0)], DVec3::Z, 0.072, |t| 0.085 + 0.035 * t), Stuff::Timber);
        m.tint = 0.0;
        let shoe = at(0.10);
        m.once(bar(&[at(0.055) - DVec3::Y * 0.058, at(0.145) - DVec3::Y * 0.058], DVec3::Z, 0.095, |_| 0.014), IRON);
        let tie = v3(shoe.x, 3.285, 0.0);
        m.once(tube(&[tie, v3(shoe.x * 0.55, 3.285, 0.0), v3(e * 0.14, 3.262, 0.0)], 0.011, 8), IRON);
        let mid = v3(shoe.x * 0.55, 3.285, 0.0);
        m.once(bar(&[mid - DVec3::X * 0.075, mid - DVec3::X * 0.03, mid + DVec3::X * 0.03, mid + DVec3::X * 0.075], DVec3::Z, 0.034, |_| 0.034), IRON);
        // a strut from the tie to the middle of the rafter
        let foot = v3(e * 1.22, 3.255, 0.0);
        m.once(tube(&[foot, at(0.52) - DVec3::Y * 0.05], 0.015, 8), IRON);
        m.once(tube(&[v3(e * 0.10, 3.285, 0.0), at(0.66) - DVec3::Y * 0.05], 0.012, 8), IRON);
    }
    m.once(lathe(&[v2(0.036, 3.27), v2(0.030, 3.36), v2(0.026, 3.80), v2(0.048, 3.98), v2(0.062, 4.02)], DVec3::ZERO, 12), IRON);
}

/// A lantern on a short chain; height 0 is what it hangs on.
pub fn hanging_lamp(m: &mut BuildingModel) {
    // a hook over the tie, two rings, a stirrup
    m.once(tube(&(0..=9).map(|i| { let a = PI * (1.15 - 1.30 * f64::from(i) / 9.0); v3(0.024 * a.cos(), 0.0 + 0.024 * a.sin(), 0.0) }).chain([v3(0.018, -0.05, 0.0), v3(0.0, -0.075, 0.0)]).collect::<Vec<_>>(), 0.006, 6), IRON);
    for (k, y) in [-0.095, -0.135, -0.175].into_iter().enumerate() {
        let x = if k % 2 == 0 { DVec3::Z } else { DVec3::X };
        m.once(tube(&(0..=12).map(|i| { let a = PI * f64::from(i) / 6.0; v3(0.0, y + 0.027 * a.sin(), 0.0) + x * 0.015 * a.cos() }).collect::<Vec<_>>(), 0.0045, 5), IRON);
    }
    lantern(m, v3(0.0, -0.20 - 0.94 * 0.78, 0.0), 0.78);
}

/// Two benches back to back on three cast standards, 1.9 m long along `x`.
pub fn settle(m: &mut BuildingModel, r: &mut Rng) {
    // the line a sitter follows, from the front edge back and up
    let line = [v2(0.535, 0.412), v2(0.455, 0.442), v2(0.350, 0.440), v2(0.245, 0.428), v2(0.140, 0.425), v2(0.098, 0.520), v2(0.086, 0.620), v2(0.072, 0.720), v2(0.056, 0.820)];
    let half = 0.95;
    for side in [-1.0, 1.0] {
        for (i, q) in line.iter().enumerate() {
            let d = (line[(i + 1).min(line.len() - 1)] - line[i.max(1) - 1]).normalize();
            let long = half + r.pm(0.005);
            let c = v3(0.0, q.y, q.x * side);
            m.tint = 0.35 + 0.4 * r.next() as f32;
            m.once(slat(c - DVec3::X * long, c + DVec3::X * long, v3(0.0, d.y, d.x * side), if i < 5 { 0.096 } else { 0.082 }, 0.026), Stuff::Timber);
        }
    }
    // a rounded rail on top of both backs
    m.tint = 0.5;
    let c = v3(0.0, 0.895, 0.0);
    m.once(slat(c - DVec3::X * (half + 0.02), c + DVec3::X * (half + 0.02), DVec3::Z, 0.135, 0.034), Stuff::Timber);
    m.tint = 0.0;
    for x in [-0.80, 0.0, 0.80] {
        let p = |z: f64, y: f64| v3(x, y, z);
        m.once(bar(&[p(0.0, 0.03), p(0.0, 0.3), p(0.0, 0.6), p(0.0, 0.874)], DVec3::X, 0.036, |t| 0.060 - 0.022 * t), IRON);
        for e in [-1.0, 1.0] {
            // what carries the seat and the back, a leg that curls at its foot, a brace with a scroll
            m.once(bent(&[p(e * 0.540, 0.392), p(e * 0.455, 0.418), p(e * 0.350, 0.416), p(e * 0.245, 0.404), p(e * 0.130, 0.402), p(e * 0.076, 0.510), p(e * 0.062, 0.620), p(e * 0.046, 0.740), p(e * 0.030, 0.860)], 0.014, 7), IRON);
            m.once(bent(&[p(e * 0.500, 0.395), p(e * 0.440, 0.290), p(e * 0.425, 0.160), p(e * 0.465, 0.055), p(e * 0.515, 0.018), p(e * 0.555, 0.032), p(e * 0.550, 0.066)], 0.018, 7), IRON);
            m.once(bent(&[p(e * 0.425, 0.175), p(e * 0.300, 0.235), p(e * 0.150, 0.225), p(e * 0.020, 0.120)], 0.012, 6), IRON);
            m.once(scroll(p(e * 0.255, 0.322), DVec3::Z * e, DVec3::Y, [0.012, 0.066], [0.0, PI * 2.5], 0.0085), IRON);
            m.once(hoop(p(e * 0.105, 0.325), DVec3::Z, DVec3::Y, 0.052, 0.0075), IRON);
            // an arm rest at each end, not in the middle
            if x != 0.0 {
                m.once(bent(&[p(e * 0.455, 0.425), p(e * 0.490, 0.520), p(e * 0.500, 0.605), p(e * 0.430, 0.655), p(e * 0.270, 0.650), p(e * 0.065, 0.635)], 0.016, 7), IRON);
                m.once(scroll(p(e * 0.440, 0.590), DVec3::Z * e, DVec3::Y, [0.012, 0.050], [PI * 2.6, PI * 0.5], 0.008), IRON);
            }
        }
        // a foot on the flags
        let mut foot = PieceMesh::default();
        join(&mut foot, &plate(&[v2(-0.05, 0.0), v2(0.05, 0.0), v2(0.042, 0.022), v2(-0.042, 0.022)], -0.045, 0.045, 0.004));
        for v in &mut foot.vertices {
            v.pos[0] += x as f32;
        }
        m.once(outward(foot), IRON);
    }
}
