//! The floor of a northern wood in summer: old leaves, needles, twigs and moss
//! on dark earth, with a little green coming through. In metres.

use crate::macaw::{noise, tube};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::TAU;

const EARTH: u16 = 20;
const LITTER: u16 = 21;
const GREEN: u16 = 22;
const TWIG: u16 = 23;

/// How deep the litter lies over the ground the animal stands on.
const UP: f32 = 0.002;

/// Moss grows in cushions, and nothing lies on it.
fn mossy(p: Vec2) -> f32 {
    smooth(0.10, 0.45, noise(p * 2.3 + 5.0) + 0.45 * noise(p * 7.1))
}

/// The floor round `body`; `ground` is what the animal stands on. No tall
/// green within reach of its body.
pub fn lay(tris: &mut Vec<Tri>, body: Vec3, ground: impl Fn(Vec2) -> f32, rng: &mut Rng) {
    let mid = vec2(body.x, body.z);
    // The ground bulges under the moss, except under the animal.
    let free = |p: Vec2| smooth(0.16, 0.34, p.distance(mid));
    let top = |p: Vec2| {
        ground(p)
            + free(p) * (0.016 * mossy(p) + 0.006 * noise(p * 11.0))
            + 0.0010 * noise(p * 70.0)
    };
    let far = |t: f32| (2.0 * t - 1.0).signum() * (2.0 * t - 1.0).abs().powf(2.4) * 26.0;
    sheet(tris, EARTH, 900, 900, |u, v| {
        let p = mid + vec2(far(u), far(v));
        let e = 0.002 + 0.004 * (p - mid).length();
        let lean = vec2(
            top(p + Vec2::X * e) - top(p - Vec2::X * e),
            top(p + Vec2::Y * e) - top(p - Vec2::Y * e),
        ) / (2.0 * e);
        let earth = vec3(0.050, 0.034, 0.022).lerp(vec3(0.060, 0.072, 0.020), mossy(p));
        corner(
            vec3(p.x, top(p) - 0.002, p.y),
            vec3(-lean.x, 1.0, -lean.y).normalize(),
            earth * (1.0 + 0.4 * noise(p * 40.0)),
        )
    });
    // Close by they lie thick; far off fewer and larger ones do the same.
    let mut spot = |reach: f32| {
        let (r, a) = (reach * rng.next().powf(0.95), rng.next() * TAU);
        let own = [0; 6].map(|_| rng.next());
        (
            mid + vec2(a.cos(), a.sin()) * r,
            own,
            1.0 + 0.5 * (r - 0.9).max(0.0),
        )
    };
    for _ in 0..22_000 {
        let (p, own, big) = spot(5.0);
        if mossy(p) > 0.25 + 0.6 * own[0] {
            continue;
        }
        let long = (0.016 + 0.026 * own[1]) * big;
        let spin = Quat::from_rotation_y(own[2] * TAU)
            * Quat::from_rotation_x((own[3] - 0.5) * 0.7 * free(p))
            * Quat::from_rotation_z((own[4] - 0.5) * 0.7 * free(p));
        let curl = (0.4 + 2.2 * own[5]) * (0.3 + 0.7 * free(p));
        // Birch and aspen: brown, grey where they rot, a few still yellow.
        let hue = match (own[0] * 7.31).fract() {
            x if x < 0.45 => vec3(0.112, 0.068, 0.040),
            x if x < 0.75 => vec3(0.165, 0.115, 0.072),
            x if x < 0.985 => vec3(0.128, 0.110, 0.090),
            _ => vec3(0.260, 0.180, 0.065),
        } * (0.65 + 0.6 * own[1]);
        let root = vec3(
            p.x,
            top(p) + UP * (0.4 + 1.6 * own[3]) * (0.3 + 0.7 * free(p)),
            p.y,
        );
        let at = |u: f32, v: f32| {
            let x = 2.0 * u - 1.0;
            let wide = 0.40
                * long
                * (v * std::f32::consts::PI).sin().max(0.0).powf(0.7)
                * (1.15 - 0.5 * v);
            let rise = curl * 0.10 * long * (x * x + 1.6 * (2.0 * v - 1.0).powi(2) * own[4]);
            root + spin
                * vec3(
                    x * wide,
                    rise + 0.03 * long * noise(vec2(9.0 * v + 40.0 * own[2], 3.0 * x)),
                    (v - 0.5) * long,
                )
        };
        sheet(tris, LITTER, 4, 8, |u, v| {
            let n = bent(at, u.clamp(0.02, 0.98), v.clamp(0.05, 0.95));
            let rib = 1.0 + 0.5 * smooth(0.10, 0.0, (u - 0.5).abs());
            let mut c = corner(at(u, v), if n.y < 0.0 { -n } else { n }, hue * rib);
            c.uv = vec2(u, v * 6.0);
            c
        });
    }
    for _ in 0..130_000 {
        let (p, own, big) = spot(3.5);
        let way = Quat::from_rotation_y(own[2] * TAU) * vec3(1.0, 0.0, 0.0);
        let long = (0.008 + 0.012 * own[1]) * big;
        let from = vec3(p.x, top(p) + UP * 1.6 * own[3], p.y);
        let side = way.cross(Vec3::Y) * 0.0005 * big;
        let to = from + way * long + Vec3::Y * (own[4] - 0.4) * 0.15 * long;
        let hue = vec3(0.175, 0.090, 0.038).lerp(vec3(0.10, 0.055, 0.030), own[5]);
        let c = [from - side, from + side, to].map(|q| corner(q, vec3(0.0, 1.0, 0.0), hue));
        tris.push(Tri { c, kind: LITTER });
        // Moss: short, dense and pointed.
        {
            for k in 0..5 {
                let q = p + vec2(
                    noise(p * 900.0 + k as f32),
                    noise(p * 900.0 - 7.0 * k as f32),
                ) * 0.018
                    * big;
                let m = mossy(q) * free(q);
                if m < 0.3 {
                    continue;
                }
                let lean = vec3(own[(k + 1) % 6] - 0.5, 0.9, own[(k + 3) % 6] - 0.5);
                let from = vec3(q.x, top(q) - 0.002, q.y);
                let to = from + lean * (0.006 + 0.008 * own[k]) * m * big;
                let side = way * 0.0007 * big;
                let hue = vec3(0.085, 0.110, 0.022).lerp(vec3(0.210, 0.250, 0.060), own[k]);
                let n = (lean + side * 200.0).normalize();
                let c = [(from - side, 0.4), (from + side, 0.4), (to, 1.2)]
                    .map(|(q, k)| corner(q, n, hue * k));
                tris.push(Tri { c, kind: GREEN });
            }
        }
    }
    for _ in 0..260 {
        let (p, own, big) = spot(3.0);
        if p.distance(mid) < 0.22 {
            continue;
        }
        let way = Quat::from_rotation_y(own[2] * TAU) * vec3(1.0, 0.0, 0.0);
        let long = (0.05 + 0.16 * own[1]) * big;
        let line: Vec<Vec3> = (0..5)
            .map(|i| {
                let t = i as f32 / 4.0;
                let q = p + vec2(way.x, way.z) * long * t;
                vec3(q.x, top(q) + 0.004, q.y)
                    + way.cross(Vec3::Y) * 0.05 * long * noise(vec2(t * 3.0, own[3] * 50.0))
            })
            .collect();
        tube(
            tris,
            TWIG,
            &line,
            |t| (0.0011 + 0.0022 * own[4]) * (1.2 - 0.7 * t) * big,
            7,
            10,
        );
    }
    // Grass and sedge in thin tufts, out of the way of the picture.
    for _ in 0..150 {
        let (p, own, _) = spot(3.2);
        if p.distance(mid) < 0.42 || p.x > mid.x + 0.12 {
            continue;
        }
        for k in 0..14 {
            let a = own[k % 6] * 31.0 + k as f32 * 2.4;
            let tall = 0.05 + 0.13 * (own[(k + 2) % 6] * 5.7 + 0.37 * k as f32).fract();
            let out = vec3(a.cos(), 0.0, a.sin());
            let from = vec3(p.x, top(p) - 0.004, p.y) + out * 0.008;
            let across = out.cross(Vec3::Y) * 0.0011;
            let at =
                |t: f32| from + Vec3::Y * tall * (t - 0.35 * t * t) + out * tall * 0.65 * t * t;
            for i in 0..6 {
                let [t, e] = [i as f32 / 6.0, (i + 1) as f32 / 6.0];
                let hue = vec3(0.060, 0.105, 0.022).lerp(vec3(0.17, 0.19, 0.06), own[k % 6] * t);
                let n = (out * 0.6 + Vec3::Y * 0.5).normalize();
                let c = |t: f32, x: f32| corner(at(t) + across * x * (1.0 - t * t), n, hue);
                tris.push(Tri {
                    c: [c(t, -1.0), c(t, 1.0), c(e, -1.0)],
                    kind: GREEN,
                });
                tris.push(Tri {
                    c: [c(t, 1.0), c(e, 1.0), c(e, -1.0)],
                    kind: GREEN,
                });
            }
        }
    }
}

pub fn matter(kind: u16, c: &Corner) -> Option<Matter> {
    let (through, rough, gloss) = match kind {
        EARTH => (Vec3::ZERO, 0.95, 0.01),
        LITTER => (c.colour * 0.30, 0.60, 0.03),
        GREEN => (c.colour * 0.55, 0.50, 0.03),
        TWIG => (Vec3::ZERO, 0.8, 0.02),
        _ => return None,
    };
    let colour = if kind == TWIG {
        vec3(0.110, 0.078, 0.055)
    } else {
        c.colour
    };
    Some(Matter {
        colour,
        through,
        rough,
        gloss,
        n: c.n,
        film: Vec2::ZERO,
    })
}
