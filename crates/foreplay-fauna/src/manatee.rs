//! The Florida manatee: a barrel of a body, a paddle for a tail, and a square
//! muzzle of two lips that hang over a small mouth. Its head is laid out by
//! points marked on photographs, its body by outlines from the side and from
//! above (iNaturalist, view only).
//!
//! One unit is its length: x runs back from its snout, y up, its left is +z.
//! The head has millimetres of its own, from between the eyes: ahead, up, out.

use crate::coat::smooth;
use crate::seal::{Oar, Sight, bell};
use crate::shape::{both, cut, egg, flow, hash, join, limb, noise};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

/// Millimetres in one unit, of one three metres long.
pub const LONG: f32 = 3000.0;

/// Between its eyes, and how far its head hangs, radians.
pub const EYES: Vec3 = vec3(0.079, 0.004, 0.0);
const NOD: f32 = 0.20;

pub const SIGHT: Sight = Sight {
    who: AnimalEye::Manatee,
    at: vec3(0.0, 0.0, 113.0),
    gaze: vec3(0.34, 0.10, 1.0),
    ball: 10.0,
    open: vec3(8.2, 6.0, 5.6),
    lid: 1.8,
    tilt: -0.10,
};

/// Back along it: half its height, half its width, and its middle.
const TRUNK: [[f32; 4]; 13] = [
    [0.100, 0.041, 0.037, -0.023],
    [0.122, 0.055, 0.053, -0.021],
    [0.150, 0.066, 0.066, -0.018],
    [0.210, 0.083, 0.088, -0.011],
    [0.300, 0.097, 0.107, -0.004],
    [0.400, 0.103, 0.115, 0.000],
    [0.500, 0.099, 0.112, 0.001],
    [0.590, 0.085, 0.098, 0.003],
    [0.670, 0.065, 0.078, 0.006],
    [0.740, 0.045, 0.058, 0.008],
    [0.800, 0.029, 0.045, 0.008],
    [0.860, 0.017, 0.032, 0.007],
    [0.930, 0.007, 0.018, 0.006],
];

/// The middle of its tail paddle, how far it runs on behind, and half its
/// width: 0.86 m in one of 3.34 m (Kojeszewski and Fish 2007).
const PADDLE: Vec3 = vec3(0.888, 0.112, 0.1287);

/// From the plan to the millimetres of its head.
#[must_use]
pub fn head(p: Vec3) -> Vec3 {
    let (s, c) = NOD.sin_cos();
    let d = (p - EYES) * LONG;
    vec3(-d.x * c - d.y * s, -d.x * s + d.y * c, d.z)
}

/// And back.
#[must_use]
pub fn unhead(q: Vec3) -> Vec3 {
    let (s, c) = NOD.sin_cos();
    EYES + vec3(-q.x * c - q.y * s, -q.x * s + q.y * c, q.z) / LONG
}

/// Half its height, half its width, and its middle, `x` back.
#[must_use]
pub fn trunk(x: f32) -> [f32; 3] {
    let t = &TRUNK;
    let x = x.clamp(t[0][0], t[t.len() - 1][0]);
    let i = t[1..t.len() - 1].iter().take_while(|r| r[0] < x).count() as isize;
    let row = |k: isize| t[k.clamp(0, t.len() as isize - 1) as usize];
    let [a, b, c, d] = [row(i - 1), row(i), row(i + 1), row(i + 2)];
    let long = c[0] - b[0];
    let u = (x - b[0]) / long;
    [1, 2, 3].map(|k| {
        let m = |p: [f32; 4], n: [f32; 4]| (n[k] - p[k]) / (n[0] - p[0]).max(1e-6) * long;
        let (u2, u3) = (u * u, u * u * u);
        b[k] * (2.0 * u3 - 3.0 * u2 + 1.0)
            + m(a, c) * (u3 - 2.0 * u2 + u)
            + c[k] * (3.0 * u2 - 2.0 * u3)
            + m(b, d) * (u3 - u2)
    })
}

/// A box with round edges.
fn chest(p: Vec3, half: Vec3, round: f32) -> f32 {
    let q = p.abs() - (half - round);
    q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - round
}

/// How far from the middle of the nearest pebble, and from the edge between
/// two of them, in pebbles.
#[must_use]
pub fn pebbles(p: Vec3) -> Vec2 {
    let base = p.floor();
    let (mut a, mut b) = (9.0f32, 9.0f32);
    for k in 0..27 {
        let o = vec3((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
        let i = base + o;
        let at =
            i + 0.5 + 0.38 * vec3(hash(i) - 0.5, hash(i + 17.0) - 0.5, hash(i + 41.0) - 0.5) * 2.0;
        let d = at.distance(p);
        if d < a {
            (a, b) = (d, a);
        } else {
            b = b.min(d);
        }
    }
    vec2(a, b - a)
}

/// Where the pebbled skin of its muzzle is.
#[must_use]
pub fn pebbled(q: Vec3) -> f32 {
    let lip = smooth(-20.0, -80.0, q.y) * smooth(20.0, 80.0, q.x);
    smooth(95.0, 135.0, q.x + 0.25 * (-q.y - 20.0).max(0.0)).max(lip)
}

/// A nostril of the +z side: out from its middle over the skin, and towards
/// the lips.
fn nostril(m: Vec3) -> (Vec2, f32) {
    let at = m - vec3(158.0, 54.0, 31.0);
    let up = vec3(0.42, 0.88, 0.20).normalize();
    let fore = (Vec3::X - up * up.x).normalize();
    (vec2(at.dot(up.cross(fore)), at.dot(fore)), at.dot(up))
}

/// 1 in the fold of a closed nostril.
#[must_use]
pub fn hole(q: Vec3) -> f32 {
    let (e, high) = nostril(both(q));
    let r = (e * vec2(1.0, 0.92)).length();
    let round = smooth(12.5, 6.0, e.y);
    bell(r - 14.5, 1.9) * round * smooth(26.0, 14.0, high.abs())
}

/// A line drawn over the side of its head, how near it is, in millimetres.
fn drawn(q: Vec3, a: Vec2, b: Vec2, bow: f32) -> (f32, f32) {
    let p = q.truncate();
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_squared()).clamp(-0.1, 1.1);
    let side = d.perp().normalize();
    let off = (p - a - d * t).dot(side) - bow * 4.0 * t * (1.0 - t);
    let ends = smooth(-0.05, 0.12, t) * smooth(1.05, 0.88, t);
    (off + 2.2 * noise(q * 0.05), ends)
}

/// Distance to its head without its eyelids, in millimetres.
#[must_use]
pub fn face(q: Vec3) -> f32 {
    let m = both(q);
    let mut d = egg(q - vec3(-78.0, -44.0, 0.0), vec3(200.0, 122.0, 128.0));
    // The snout is narrower than the lips before it.
    d = join(
        d,
        egg(q - vec3(70.0, -26.0, 0.0), vec3(120.0, 80.0, 74.0)),
        34.0,
    );
    // The cheek under the eye runs on into the lips.
    d = join(
        d,
        limb(
            m,
            vec3(-20.0, -62.0, 56.0),
            vec3(78.0, -76.0, 48.0),
            46.0,
            38.0,
        ),
        40.0,
    );
    // A square muzzle, broader below.
    let wide = 86.0 + 22.0 * smooth(50.0, -80.0, q.y);
    let b = vec3(
        q.x - 146.0 + 0.03 * (q.y + 30.0),
        q.y + 28.0,
        q.z * 100.0 / wide,
    );
    let muzzle = chest(b, vec3(69.0, 88.0, 100.0), 52.0) * 0.92;
    d = join(d, muzzle, 34.0);
    // The halves of the upper lip hang down on both sides.
    d = join(
        d,
        egg(m - vec3(132.0, -92.0, 65.0), vec3(70.0, 44.0, 46.0)),
        26.0,
    );
    // Behind, each ends in a lobe that sags over the corner of the mouth.
    d = join(
        d,
        egg(m - vec3(80.0, -100.0, 62.0), vec3(52.0, 42.0, 45.0)),
        18.0,
    );
    d = cut(
        d,
        egg(q - vec3(206.0, -139.0, 0.0), vec3(60.0, 40.0, 56.0)),
        18.0,
    );
    d += 3.0 * bell(q.z, 5.0) * smooth(-10.0, -90.0, q.y) * smooth(150.0, 190.0, q.x);
    // Below them the small lower lip, and the chin.
    let mut low = egg(q - vec3(100.0, -140.0, 0.0), vec3(80.0, 46.0, 72.0));
    low = join(
        low,
        egg(q - vec3(26.0, -136.0, 0.0), vec3(96.0, 46.0, 78.0)),
        30.0,
    );
    // The lips part from below the eye on; behind that it is one cheek.
    let sharp = smooth(36.0, 60.0, q.x);
    let gap = (d - low).abs();
    d = join(d, low, 70.0 - 67.0 * sharp);
    d += 7.0 * bell(gap, 6.0) * sharp;
    // Nostrils: a flap closes each from below.
    let (e, high) = nostril(m);
    let r = e.length();
    if r < 40.0 && high.abs() < 30.0 {
        d -= 3.0 * bell(r - 21.0, 7.0) * smooth(10.0, -4.0, e.y);
        d += 5.0 * hole(q);
        d -= 1.6 * bell(r, 9.0);
    }
    // Folds across the snout, and from behind the eye down under the jaw.
    let side = m.z;
    let across = |x: f32, slant: f32| {
        q.x - x - slant * (q.y - 30.0) - 0.05 * side + 4.0 * noise(vec3(q.y, q.z, x) * 0.03)
    };
    for (x, slant, deep, lowest) in [
        (96.0, 0.22, 4.4, -70.0),
        (74.0, 0.12, 3.0, -30.0),
        (58.0, 0.20, 1.5, 0.0),
        (34.0, 0.10, 1.2, 30.0),
    ] {
        d += deep * bell(across(x, slant), 3.4) * smooth(lowest, lowest + 40.0, q.y);
    }
    for (a, b, bow, deep) in [
        (vec2(-46.0, -34.0), vec2(36.0, -160.0), 10.0, 3.4),
        (vec2(-104.0, -30.0), vec2(-30.0, -178.0), 16.0, 3.8),
        (vec2(-60.0, -62.0), vec2(-6.0, -150.0), 9.0, 1.4),
        (vec2(-34.0, 26.0), vec2(-46.0, -30.0), 6.0, 1.4),
    ] {
        let (off, ends) = drawn(q, a, b, bow);
        d += deep * bell(off, 3.6) * ends * smooth(20.0, 60.0, side);
    }
    // Skin gathers round the eye in rays.
    let e = m - SIGHT.at;
    let far = e.truncate().length();
    if far < 60.0 && m.z > 40.0 {
        let a = e.y.atan2(e.x);
        let ray = (a * 11.0 + 2.0 * noise(vec3(a.cos(), a.sin(), far * 0.02) * 3.0)).sin();
        d += 0.55 * ray * smooth(11.0, 17.0, far) * smooth(44.0, 22.0, far);
        d += 6.0 * bell(far, 24.0);
    }
    d
}

/// Its flipper on the side `s`: it hangs from the shoulder, bent at the elbow.
#[must_use]
pub fn arm(s: f32) -> Oar {
    Oar::new(
        vec3(0.232, -0.048, 0.072 * s),
        vec3(0.10, -0.80, 0.62 * s),
        vec3(-1.0, -0.10, 0.10 * s),
        0.0,
    )
    .bent([-0.62 * s, 0.040, 0.040], 1.4)
}

/// How long it is from the shoulder, and how wide and thick (halves) there.
pub const ARM: f32 = 0.170;

#[must_use]
pub fn blade(t: f32) -> Vec2 {
    let wide = 0.0215 + 0.0065 * smooth(0.15, 0.60, t) - 0.003 * smooth(0.65, 1.0, t);
    let thick = 0.0195 - 0.0090 * smooth(0.10, 0.50, t) - 0.0062 * smooth(0.45, 1.0, t);
    vec2(wide, thick)
}

/// Distance to a flipper, in its own space.
fn oar(e: Vec3) -> f32 {
    let t = e.x / ARM;
    let size = blade(t.clamp(0.0, 1.0));
    // Round at the end, and thinner behind than in front.
    let past = ((e.x - (ARM - size.x)) / size.x).max(0.0);
    let u = (e.y / size.x).hypot(past);
    let thick = size.y * (1.0 - 0.25 * smooth(0.2, -1.0, e.y / size.x) * smooth(0.2, 0.6, t));
    let v = e.z / thick;
    let r = u.powf(2.3) + v.abs().powf(2.3);
    let r = r.powf(1.0 / 2.3);
    let near = (r - 1.0) * if v.abs() > 0.4 { thick } else { size.y };
    // Folds where it bends.
    let folds = 0.0009 * bell(e.x - 0.016, 0.0022)
        + 0.0011 * bell(e.x - 0.030 - 0.10 * e.y, 0.0018)
        + 0.0008 * bell(e.x - 0.041, 0.0018)
        + 0.0010 * bell(e.x - 0.054 + 0.12 * e.y, 0.0018)
        + 0.0006 * bell(e.x - 0.066, 0.0018);
    (0.85 * near + folds).max(-e.x - 0.05)
}

/// How far out over the tail paddle: 1 is its rim.
#[must_use]
pub fn rim(p: Vec3) -> f32 {
    let x = p.x;
    let grow = smooth(0.735, PADDLE.x + 0.016, x).powf(0.85);
    let wide = 0.047 + (PADDLE.z - 0.047) * grow;
    let back = ((x - PADDLE.x) / PADDLE.y).max(0.0);
    let own = 1.0 + 0.010 * noise(vec3(p.z * 40.0, 3.0, 0.0)) * smooth(0.0, 0.6, back);
    let out = p.z.abs() / wide;
    (back.powf(2.35) + out.powf(2.35)).powf(1.0 / 2.35) * own
}

fn tail(p: Vec3) -> f32 {
    if p.x < 0.70 {
        return (p - vec3(0.74, 0.008, 0.0)).length() - 0.03;
    }
    let r = rim(p);
    let deep = 0.026 - 0.017 * smooth(0.74, 0.90, p.x) - 0.0035 * smooth(0.88, 1.0, p.x);
    let lens = (1.0 - r * r).max(0.0);
    let thick = deep * lens.powf(0.60) + 0.0012;
    let y = (p.y - 0.007).abs();
    let out = (r - 1.0).max(0.0) * 0.105;
    let up = (y - thick).max(0.0);
    let ahead = (0.735 - p.x).max(0.0);
    0.75 * if out + up + ahead > 0.0 {
        out.hypot(up).hypot(ahead)
    } else {
        y - thick
    }
}

/// Distance to its skin.
#[must_use]
pub fn far(p: Vec3) -> f32 {
    let [high, wide, mid] = trunk(p.x);
    let ends = (TRUNK[0][0] - p.x).max(0.0) + (p.x - TRUNK[12][0]).max(0.0);
    let off = vec3(ends, p.y - mid, p.z);
    let mut d = egg(off, vec3(high.min(wide), high, wide)) * 0.92;
    d = join(d, tail(p), 0.030);
    let q = head(p);
    if q.length() < 420.0 {
        d = join(d, face(q) / LONG, 0.034);
    }
    for s in [1.0f32, -1.0] {
        let e = arm(s).local(p);
        if e.length() < 0.26 {
            d = join(d, oar(e), 0.020);
        }
    }
    d -= relief(p);
    if q.length() < 190.0 {
        d = SIGHT.lids(both(q), d * LONG, |m| far_bare(m)) / LONG;
    }
    d
}

/// Its head in the skin of the body, for the lids to lie in.
fn far_bare(q: Vec3) -> f32 {
    let p = unhead(q);
    let [high, wide, mid] = trunk(p.x);
    let ends = (TRUNK[0][0] - p.x).max(0.0);
    let off = vec3(ends, p.y - mid, p.z);
    let d = egg(off, vec3(high.min(wide), high, wide)) * 0.92;
    (join(d, face(q) / LONG, 0.034) - relief(p)) * LONG
}

/// What its hide does: broad creases across, where it bends.
fn relief(p: Vec3) -> f32 {
    let q = p + 0.010 * flow(p * 14.0);
    let on = smooth(0.10, 0.20, p.x) * smooth(0.90, 0.76, p.x);
    let mut h = 0.0011 * noise(q * vec3(16.0, 9.0, 9.0)) * on;
    // Behind the head and at the root of the tail it gathers in rings.
    let nape = bell(p.x - 0.185, 0.045);
    let root = bell(p.x - 0.735, 0.040);
    h += 0.0009 * noise(q * vec3(130.0, 14.0, 14.0)) * (nape + root);
    for (x, deep, lean) in [
        (0.153, 0.0014, 0.30),
        (0.176, 0.0010, 0.36),
        (0.762, 0.0016, 0.0),
        (0.742, 0.0008, 0.0),
    ] {
        let at = q.x - x + lean * p.y * smooth(0.02, -0.06, p.y);
        h -= deep * bell(at, 0.0020) * (0.6 + 0.4 * noise(p * 20.0));
    }
    h
}

/// Its colour, with the brown and green that grows on its back.
#[must_use]
pub fn hide(p: Vec3) -> Vec3 {
    let grain = noise(p * 60.0) + 0.5 * noise(p * 170.0) + 0.3 * noise(p * 500.0);
    let mut c = vec3(0.168, 0.156, 0.143) * (1.0 + 0.10 * grain);
    let q = head(p);
    // Paler on the snout and beneath.
    let snout = smooth(40.0, 130.0, q.x);
    c = c.lerp(vec3(0.225, 0.205, 0.186), 0.65 * snout);
    let [high, _, mid] = trunk(p.x);
    let up = (p.y - mid) / high;
    c *= 1.0 + 0.16 * smooth(0.0, -0.8, up);
    // Algae and dirt, worn off in patches.
    let patch = noise(p * vec3(9.0, 11.0, 11.0) + 4.0)
        + 0.7 * noise(p * 27.0 + 9.0)
        + 0.5 * noise(p * 80.0)
        + 0.35 * noise(p * 260.0);
    let on = smooth(-0.35, 0.75, patch + 1.1 * (up - 0.35)) * smooth(0.10, 0.17, p.x);
    let dirt = vec3(0.150, 0.098, 0.034).lerp(
        vec3(0.072, 0.078, 0.026),
        smooth(-0.3, 0.6, noise(p * 13.0)),
    );
    c = c.lerp(dirt * (1.0 + 0.25 * grain), 0.72 * on);
    // Old scratches.
    let scratch = noise(p * vec3(14.0, 210.0, 210.0) + 60.0) + 0.3 * noise(p * 40.0);
    c = c.lerp(vec3(0.30, 0.285, 0.26), 0.35 * smooth(0.66, 0.82, scratch));
    // Dark round the eyes and in the folds of the nostrils.
    let e = both(q) - SIGHT.at;
    // The dark runs on up and forward, along the fold over the eye.
    let along = e.truncate().dot(vec2(0.45, 0.89)).clamp(0.0, 26.0);
    let fold = (e.truncate() - vec2(0.45, 0.89) * along).length();
    c *= 1.0 - 0.72 * bell(fold.hypot(e.z), 15.0) - 0.22 * bell(e.length(), 40.0);
    if q.length() < 260.0 {
        c = c.lerp(vec3(0.030, 0.026, 0.024), 0.9 * hole(q).powi(2));
    }
    // The ends of flippers and tail are darker.
    let tip = smooth(0.45, 1.0, arm(p.z.signum()).local(p).x / ARM)
        * smooth(0.02, 0.0, oar(arm(p.z.signum()).local(p)));
    let edge = smooth(0.70, 1.0, rim(p)) * smooth(0.76, 0.85, p.x);
    c * (1.0 - 0.42 * tip - 0.35 * edge)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn its_eyes_show_and_its_head_is_whole() {
        // Each ball reaches the skin, and most of it lies inside.
        for s in [1.0, -1.0] {
            let at = SIGHT.at * vec3(1.0, 1.0, s);
            let deep = -far(unhead(at)) * LONG;
            assert!(deep < 1.2 * SIGHT.ball, "an eye lies {deep} mm deep");
        }
        // Inside from the neck to the muzzle, outside before it.
        for x in [-200.0, -100.0, 0.0, 100.0] {
            assert!(far(unhead(vec3(x, -20.0, 0.0))) < 0.0, "a hole at {x} mm");
        }
        assert!(far(unhead(vec3(260.0, -20.0, 0.0))) > 0.0);
    }
}
