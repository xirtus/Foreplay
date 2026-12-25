//! The ostrich, a cock in his breeding colours: bare neck and legs in their
//! own skin, two toes, and loose plumes that hold no wind. Grown as one skin
//! from round forms and measured on photographs of living ones (iNaturalist,
//! CC0). Millimetres in the plan: ahead is +z, up +y, its left +x, and it
//! stands on 0.

use crate::coat::smooth;
use crate::garibaldi::along;
use crate::shape::{cut, egg, join, limb, luck, noise, spots};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::PI;

mod body;
mod life;

pub use body::{grow, grow_far, held, held_plume, joints};
pub use life::{FASTEST, Strider, WALK, Wish};

type Table = &'static [[f32; 2]];

/// The middle between its eyes.
pub const BROW: Vec3 = vec3(0.0, 1961.0, 531.0);
/// The middle of its left ball, from [`BROW`].
pub const EYE_AT: Vec3 = vec3(30.5, 0.0, -9.5);
pub const BALL: f32 = 24.0;
/// Half the opening of its lids, along and across.
const ALMOND: Vec2 = vec2(17.6, 12.6);

#[must_use]
pub fn look() -> Vec3 {
    vec3(0.90, -0.03, 0.43).normalize()
}

fn both(p: Vec3) -> Vec3 {
    vec3(p.x.abs(), p.y, p.z)
}

// The bill from the side and from above, ahead of the eyes.
const TOP: Table = &[
    [-40.0, 33.0],
    [-20.0, 33.0],
    [8.0, 30.0],
    [32.0, 20.0],
    [54.0, 8.5],
    [70.0, 2.5],
    [87.0, -3.5],
    [105.0, -8.5],
    [119.0, -11.6],
    [125.0, -14.6],
    [128.5, -20.0],
];
const LOW: Table = &[
    [-40.0, -26.0],
    [-20.0, -26.0],
    [8.0, -22.0],
    [32.0, -17.0],
    [54.0, -17.4],
    [70.0, -19.2],
    [87.0, -21.2],
    [105.0, -22.8],
    [119.0, -24.0],
    [128.5, -24.0],
];
const WIDE: Table = &[
    [-40.0, 34.0],
    [-20.0, 36.0],
    [8.0, 36.0],
    [32.0, 31.0],
    [54.0, 26.0],
    [70.0, 23.0],
    [87.0, 20.0],
    [105.0, 16.5],
    [119.0, 12.6],
    [125.0, 9.4],
    [128.5, 4.5],
];
/// Under side of the lower half.
const CHIN: Table = &[
    [-30.0, -62.0],
    [0.0, -55.0],
    [20.0, -47.0],
    [45.0, -39.0],
    [70.0, -34.5],
    [95.0, -32.0],
    [112.0, -30.5],
    [120.0, -28.6],
    [125.5, -25.5],
];
/// The line of the mouth.
const LIPS: Table = &[
    [-6.0, -36.0],
    [2.0, -29.5],
    [12.0, -23.0],
    [32.0, -17.8],
    [54.0, -17.6],
    [85.0, -21.2],
    [125.0, -24.2],
];

#[must_use]
pub fn lips(z: f32) -> f32 {
    along(LIPS, z)
}

/// Where it breathes, on its left.
pub const NOSTRIL: Vec3 = vec3(17.0, -8.5, 71.0);

/// Off the middle of the eye on the skin: ahead, up and out.
#[must_use]
pub fn off(m: Vec3) -> Vec3 {
    let e = m - EYE_AT;
    let look = look();
    let side = Vec3::Y.cross(look).normalize() * -1.0;
    let up = look.cross(side).normalize();
    let up = if up.y < 0.0 { -up } else { up };
    vec3(e.dot(side), e.dot(up), e.dot(look))
}

/// How far outside the opening of the lids, in millimetres or nearly.
#[must_use]
pub fn slit(o: Vec3) -> f32 {
    // Long corners; the upper lid is the flatter one.
    let s = o.x / ALMOND.x;
    let lift = 0.6 - 1.8 * s * s;
    let v = (o.y - lift) / (ALMOND.y * if o.y > lift { 0.90 } else { 1.05 });
    (vec2(s, v).length() - 1.0) * ALMOND.y
}

/// Distance to its head, from [`BROW`].
#[must_use]
pub fn head(q: Vec3) -> f32 {
    let m = both(q);
    // Skull, brows and cheeks.
    let mut d = egg(q - vec3(0.0, 6.0, -26.0), vec3(41.0, 31.0, 47.0));
    d = join(
        d,
        egg(m - vec3(27.0, 22.0, -9.0), vec3(18.0, 10.5, 27.0)),
        12.0,
    );
    d = join(
        d,
        egg(m - vec3(20.0, -30.0, -20.0), vec3(21.0, 26.0, 36.0)),
        16.0,
    );
    d = join(
        d,
        egg(q - vec3(0.0, -36.0, -24.0), vec3(31.0, 30.0, 40.0)),
        14.0,
    );
    // The upper half of the bill, broad and flat.
    let z = q.z.clamp(-30.0, 124.0);
    let (top, low, wide) = (along(TOP, z), along(LOW, z), along(WIDE, z));
    let half = 0.5 * (top - low);
    let c = vec3(0.0, low + half, z);
    let r = vec3(wide, half, half.min(9.0));
    // A little squarer than an egg.
    let k = (q - c) / r;
    let four = (k.x.abs().powf(2.5) + k.y.abs().powf(2.5) + k.z.abs().powf(2.5)).powf(0.4);
    let upper = (four - 1.0) * half.min(wide) * 0.92;
    d = join(d, upper, 15.0);
    // The lower half: two rods of bone with skin between them.
    let z = q.z.clamp(-24.0, 121.0);
    let (up, chin) = (lips(z), along(CHIN, z));
    let half = 0.5 * (up + 3.0 - chin);
    let k = (q - vec3(0.0, chin + half, z)) / vec3(0.94 * along(WIDE, z), half, half.min(8.0));
    let four = (k.x.abs().powf(2.5) + k.y.abs().powf(2.5) + k.z.abs().powf(2.5)).powf(0.4);
    let mut lower = (four - 1.0) * half * 0.92;
    let floor = limb(q, vec3(0.0, -52.0, 30.0), vec3(0.0, -38.0, 96.0), 11.0, 4.0);
    lower = cut(lower, floor, 6.0);
    d = join(d, lower, 9.0);
    if d > 12.0 {
        return d;
    }
    // Rounded rims along the mouth.
    let z = q.z.clamp(-2.0, 122.0);
    let w = along(WIDE, z);
    let rim = |y: f32, r: f32| vec2(m.x - (w - r * 0.62), q.y - y).length().hypot(q.z - z) - r;
    let fade = 1.0 + 0.45 * smooth(30.0, 6.0, z);
    d = join(d, rim(lips(z) + 3.3, 3.1 * fade), 4.5);
    d = join(d, rim(lips(z) - 3.3, 2.9 * fade), 4.0);
    // The shield over the ridge, and the nail at its tip.
    let edge = 12.6 * smooth(133.0, 112.0, q.z) + 1.0 - 2.5 * smooth(85.0, 58.0, q.z);
    let above = smooth(-17.0, -12.0, q.y - 8.0 * smooth(90.0, 60.0, q.z));
    let shield = smooth(0.8, -1.6, m.x - edge) * smooth(56.0, 62.0, q.z) * above;
    d -= 0.9 * shield;
    d += 0.9 * (-((m.x - edge - 0.8) / 1.1).powi(2)).exp() * above * smooth(56.0, 64.0, q.z);
    let front = q.z + 0.05 * m.x * m.x - 102.5;
    d -= 0.9 * smooth(0.0, 2.0, front) * smooth(-1.0, 1.0, q.y - lips(q.z));
    d += 0.5 * (-((front + 0.4) / 0.8).powi(2)).exp() * above;
    // The mouth is cut, never drawn.
    let gap = ((q.y - lips(q.z)).abs() - 0.40).max(-1.0 - q.z);
    d = cut(d, gap.max(-d - 13.0), 1.5);
    // Open nostrils, one looking through to the other.
    let n = m - NOSTRIL;
    let turn = Quat::from_rotation_x(0.12);
    let hole = egg(turn * vec3(n.x * 0.45, n.y, n.z), vec3(9.0, 4.6, 11.2));
    let rim = egg(turn * n, vec3(9.0, 7.6, 15.0));
    d = join(d, rim, 5.0);
    d = cut(d, hole, 2.4);
    let flap = egg(n - vec3(-3.4, -3.9, 0.0), vec3(5.0, 3.0, 11.0));
    d = join(d, flap, 1.2);
    // Lids round the ball, their folds in rings.
    let o = off(m);
    let ball = (m - EYE_AT).length();
    d = join(d, ball - (BALL + 3.4), 11.0);
    let s = slit(o);
    if o.z > 0.0 && s < 16.0 {
        let ring = |at: f32, w: f32| (-((s - at) / w).powi(2)).exp();
        let above = smooth(-6.0, 6.0, o.y);
        d += -0.75 * ring(1.6, 1.1) + (0.9 + 0.5 * above) * ring(4.6 + 1.2 * above, 0.8)
            - 0.5 * ring(7.4, 1.4)
            + 0.45 * ring(9.6 + above, 0.9);
        d += 0.18 * (o.x * 1.9 + 2.0 * noise(o * 0.2)).sin() * ring(3.2, 2.0);
    }
    d = cut(d, s.max(-o.z), 1.7);
    d = d.max(BALL + 0.35 - ball);
    // The ear, a small open hole behind the eye.
    let e = m - vec3(38.0, -14.0, -47.0);
    d = join(d, (e * vec3(0.9, 0.8, 1.0)).length() - 7.6, 8.0);
    d = cut(d, (e * vec3(0.35, 0.75, 1.0)).length() - 4.6, 3.0);
    // Fine wrinkles of the cheek, from the corner of the mouth back.
    if d.abs() < 4.0 {
        let c = vec2(q.z + 2.0, q.y + 32.0);
        let a = c.y.atan2(-c.x);
        let on = smooth(40.0, 10.0, c.length()) * smooth(-1.0, 6.0, -c.x);
        d += 0.45 * on * (a * 13.0 + 1.5 * noise(q * 0.12)).sin();
        d += 0.22 * noise(q * 0.45) + 0.10 * noise(q * 1.1);
    }
    d
}

/// The middle of its neck from the skull down, and half its depth there.
const NECK: [[f32; 3]; 13] = [
    // Up, ahead, radius.
    [1936.0, 497.0, 27.0],
    [1896.0, 478.0, 31.0],
    [1853.0, 469.0, 32.0],
    [1782.0, 468.0, 32.5],
    [1697.0, 479.0, 31.5],
    [1598.0, 503.0, 31.5],
    [1498.0, 535.0, 32.5],
    [1413.0, 569.0, 35.0],
    [1328.0, 590.0, 39.0],
    [1255.0, 588.0, 44.0],
    [1190.0, 556.0, 52.0],
    [1135.0, 490.0, 64.0],
    [1105.0, 400.0, 84.0],
];

/// A smooth line through all of [`NECK`]: its middle and radius at `t`, 0 at
/// the skull and 1 in the chest.
#[must_use]
pub fn neck(t: f32) -> (Vec3, f32) {
    let x = t.clamp(0.0, 1.0) * (NECK.len() - 1) as f32;
    let i = (x as usize).min(NECK.len() - 2);
    let u = x - i as f32;
    let at = |k: isize| {
        let [y, z, r] = NECK[(i as isize + k).clamp(0, NECK.len() as isize - 1) as usize];
        vec3(y, z, r)
    };
    let (a, b, c, d) = (at(-1), at(0), at(1), at(2));
    let p = b + 0.5
        * u
        * ((c - a) + u * ((2.0 * a - 5.0 * b + 4.0 * c - d) + u * (3.0 * (b - c) + d - a)));
    (vec3(0.0, p.x, p.y), p.z)
}

/// Distance to the neck, and how far down it that is.
#[must_use]
pub fn gullet(p: Vec3) -> (f32, f32) {
    // It is a little narrower than deep.
    let q = p * vec3(1.13, 1.0, 1.0);
    const N: usize = 48;
    let (mut best, mut at) = (f32::MAX, 0.0);
    let mut last = neck(0.0);
    for k in 1..=N {
        let next = neck(k as f32 / N as f32);
        let way = next.0 - last.0;
        let u = ((q - last.0).dot(way) / way.length_squared()).clamp(0.0, 1.0);
        let d = q.distance(last.0 + way * u) - (last.1 + (next.1 - last.1) * u);
        if d < best {
            (best, at) = (d, (k as f32 - 1.0 + u) / N as f32);
        }
        last = next;
    }
    (0.92 * best, at)
}

// The bare trunk under its plumes: back, belly and half its width.
const BACK: Table = &[
    [-560.0, 1225.0],
    [-520.0, 1255.0],
    [-420.0, 1290.0],
    [-300.0, 1325.0],
    [-150.0, 1352.0],
    [0.0, 1365.0],
    [150.0, 1343.0],
    [280.0, 1285.0],
    [380.0, 1220.0],
    [440.0, 1170.0],
];
const BELLY: Table = &[
    [-560.0, 1150.0],
    [-520.0, 1100.0],
    [-420.0, 1015.0],
    [-300.0, 950.0],
    [-150.0, 905.0],
    [0.0, 882.0],
    [150.0, 885.0],
    [280.0, 912.0],
    [380.0, 965.0],
    [440.0, 1030.0],
];
const FLANK: Table = &[
    [-560.0, 34.0],
    [-520.0, 70.0],
    [-420.0, 130.0],
    [-300.0, 176.0],
    [-150.0, 200.0],
    [0.0, 204.0],
    [150.0, 190.0],
    [280.0, 160.0],
    [380.0, 118.0],
    [440.0, 72.0],
];

/// Back, belly and half width of the trunk.
#[must_use]
pub fn barrel(z: f32) -> [f32; 3] {
    [along(BACK, z), along(BELLY, z), along(FLANK, z)]
}

/// Root and end of the short tail, held up.
pub const TAIL: [Vec3; 2] = [vec3(0.0, 1205.0, -500.0), vec3(0.0, 1290.0, -640.0)];
/// The folded wing on its left: shoulder, elbow, wrist and tip.
pub const WING: [Vec3; 4] = [
    vec3(140.0, 1215.0, 225.0),
    vec3(204.0, 1130.0, -130.0),
    vec3(214.0, 1165.0, 70.0),
    vec3(214.0, 1085.0, -10.0),
];

/// Its left arm by itself, under the plumes.
fn arm(p: Vec3) -> f32 {
    let d = join(
        limb(p, WING[0], WING[1], 24.0, 20.0),
        limb(p, WING[1], WING[2], 20.0, 14.0),
        10.0,
    );
    join(d, limb(p, WING[2], WING[3], 14.0, 7.0), 8.0)
}

#[must_use]
pub fn trunk(p: Vec3) -> f32 {
    let z = p.z.clamp(-545.0, 425.0);
    let [top, low, wide] = barrel(z);
    let half = 0.5 * (top - low);
    let c = vec3(0.0, low + half, z);
    let mut d = egg(p - c, vec3(wide, half, half.min(wide)));
    d = join(d, limb(p, TAIL[0], TAIL[1], 52.0, 24.0), 40.0);
    let m = both(p);
    d = join(d, limb(m, WING[0], WING[1], 26.0, 20.0), 34.0);
    d = join(d, limb(m, WING[1], WING[2], 22.0, 15.0), 12.0);
    join(d, limb(m, WING[2], WING[3], 15.0, 8.0), 8.0)
}

/// Its left leg at rest: hip, knee, hock, the joint over the toes, and the
/// tip of the big toe. The knee is hidden; what bends backwards is the hock.
pub const LEG: [Vec3; 5] = [
    vec3(105.0, 1165.0, -120.0),
    vec3(150.0, 1045.0, 130.0),
    vec3(112.0, 580.0, -46.0),
    vec3(104.0, 82.0, -34.0),
    vec3(98.0, 0.0, 178.0),
];
/// Where the small outer toe ends.
const FOURTH: Vec3 = vec3(176.0, 0.0, 96.0);

/// A place on the big toe or the outer one: along it, across it to its left,
/// and up.
fn toe(p: Vec3, tip: Vec3) -> Vec3 {
    let root = LEG[3].with_y(0.0);
    let way = (tip.with_y(0.0) - root).normalize();
    let d = p - root;
    vec3(d.dot(way), d.x * way.z - d.z * way.x, p.y)
}

/// Distance to the skin of its left leg with its foot.
#[must_use]
pub fn leg(p: Vec3) -> f32 {
    let [hip, knee, hock, ankle, tip] = LEG;
    let _ = hip;
    // Drumstick: the great muscle high up, then sinews to the hock.
    let way = hock - knee;
    let t = ((p - knee).dot(way) / way.length_squared()).clamp(0.0, 1.0);
    let c = knee + way * t;
    let r = 118.0 - 40.0 * smooth(0.10, 0.45, t) - 34.0 * smooth(0.35, 0.80, t);
    let q = p - c;
    let back = smooth(0.15, 0.55, t) * smooth(1.0, 0.7, t);
    let mut d = (q * vec3(1.18, 1.0, 1.0) + Vec3::Z * 14.0 * back).length() - r;
    // The hock: two heads of bone and the great heel sinew behind.
    let h = p - hock;
    let side = vec3((h.x).abs(), h.y, h.z);
    d = join(
        d,
        egg(side - vec3(17.0, 2.0, 6.0), vec3(25.0, 45.0, 40.0)),
        22.0,
    );
    d = join(
        d,
        egg(h - vec3(0.0, 14.0, -30.0), vec3(27.0, 58.0, 27.0)),
        22.0,
    );
    // The long shank: bone in front, its sinews in a cord behind.
    let bone = [hock + vec3(0.0, -20.0, 9.0), ankle + vec3(0.0, 24.0, 6.0)];
    let mid = smooth(0.0, 0.35, (hock.y - p.y) / 500.0) * smooth(1.0, 0.7, (hock.y - p.y) / 500.0);
    d = join(d, limb(p, bone[0], bone[1], 29.0, 26.0) + 3.5 * mid, 16.0);
    let cord = [
        hock + vec3(0.0, -10.0, -25.0),
        ankle + vec3(0.0, 30.0, -24.0),
    ];
    d = join(d, limb(p, cord[0], cord[1], 21.0, 19.0) + 3.0 * mid, 10.0);
    // Heads of bone over the toes.
    d = join(
        d,
        egg(p - ankle - vec3(-4.0, 6.0, -2.0), vec3(36.0, 40.0, 42.0)),
        20.0,
    );
    if d > 260.0 {
        return d;
    }
    // The big toe with its three pads; the sole is flat.
    let q = toe(p, tip);
    let long = 176.0;
    let x = q.x.clamp(-26.0, long - 18.0);
    let u = (x / long).clamp(0.0, 1.0);
    let high = 31.0 - 8.0 * smooth(0.15, 0.95, u) + 2.4 * (u * 3.0 * PI).cos();
    let wide = 30.0 - 4.0 * u + 2.6 * (u * 3.0 * PI + 0.6).cos();
    let mut big = egg(
        vec3(q.x - x, q.z - high, q.y),
        vec3(high.min(wide), high, wide),
    );
    let arch = limb(
        q,
        vec3(0.0, 0.0, 74.0),
        vec3(0.62 * long, 0.0, 34.0),
        30.0,
        17.0,
    );
    big = join(big, arch, 22.0);
    d = join(d, big, 20.0);
    // The outer toe, without a nail to speak of.
    let q4 = toe(p, FOURTH);
    let long4 = FOURTH.with_y(0.0).distance(ankle.with_y(0.0));
    let x = q4.x.clamp(0.0, long4 - 17.0);
    let u4 = x / long4;
    let high = 22.0 - 4.5 * u4 + 1.6 * (u4 * 4.0 * PI).cos();
    let wide = 21.0 - 3.0 * u4 + 1.6 * (u4 * 4.0 * PI).cos();
    let small = egg(
        vec3(q4.x - x, q4.z - high, q4.y),
        vec3(high.min(wide), high, wide),
    );
    let arch = limb(
        q4,
        vec3(4.0, 0.0, 62.0),
        vec3(0.66 * long4, 0.0, 26.0),
        24.0,
        12.0,
    );
    d = join(d, join(small, arch, 14.0), 8.0);
    d = join(d, nail(p), 3.0);
    if d.abs() > 9.0 {
        return d.max(-p.y);
    }
    d += scutes(p);
    // Flat where it stands, with a soft edge.
    cut(d, p.y - 0.5, 5.0)
}

/// The nail of the big toe, blunt and thick.
#[must_use]
pub fn nail(p: Vec3) -> f32 {
    let q = toe(p, LEG[4]);
    let u = ((q.x - 158.0) / 58.0).clamp(0.0, 1.0);
    let c = vec3(158.0 + 58.0 * u, 0.0, 21.0 - 11.0 * u * u);
    let r = vec2(18.0 - 12.0 * u * u, 14.5 - 9.5 * u * u);
    let k = vec2((q.y - c.y) / r.x, (q.z - c.z) / r.y);
    let flat = k.length().max(1.0e-3);
    vec2(((flat - 1.0) * r.y).max(0.0), q.x - c.x).length() + ((flat - 1.0) * r.y).min(0.0)
}

/// Relief of the bare skin of its leg: broad plates down the front of the
/// shank and over the toes, a net of small scales elsewhere, folds at the hock.
#[must_use]
pub fn scutes(p: Vec3) -> f32 {
    let [_, knee, hock, ankle, tip] = LEG;
    if nail(p) < 1.5 {
        return 0.35 * spots(vec2(p.x * 0.5, p.y * 0.7));
    }
    let (on, s) = plates(p);
    let k = s - s.floor();
    // Each laps over the next one below.
    let step = 0.75 * k + 1.5 * smooth(0.10, 0.0, k) + 1.2 * smooth(0.93, 1.0, k) - 0.5;
    let mut d = on * 1.5 * step;
    // Pebbles between and behind.
    let c = if p.y > ankle.y {
        ankle.lerp(hock, ((p.y - ankle.y) / (hock.y - ankle.y)).min(1.0))
    } else {
        vec3(ankle.x, p.y, ankle.z + 60.0)
    };
    let round = vec2((p.x - c.x).atan2(-(p.z - c.z)) * 34.0, p.y);
    let bead = crate::beak::pebbles(round, 5.2);
    d += (1.0 - on)
        * (0.75 * (bead - 0.6) + 0.35 * noise(p * 0.10))
        * smooth(hock.y + 130.0, hock.y + 10.0, p.y);
    // Folds where the hock bends, and the wide loose ones of the drumstick.
    let h = p - hock;
    let bend = (-(h.y / 62.0).powi(2)).exp();
    d += 1.5
        * bend
        * (h.y * 0.52 + 0.010 * h.z * h.z + 2.0 * noise(p * 0.03)).sin()
        * smooth(18.0, -22.0, h.z);
    let high = smooth(hock.y + 40.0, hock.y + 140.0, p.y) * smooth(knee.y, knee.y - 120.0, p.y);
    d += 0.7 * high * (p.y * 0.16 + 3.0 * noise(p * vec3(0.02, 0.012, 0.02))).sin();
    // Creases round the joint over the toes.
    let a = p - ankle;
    let low = (-(a.length() / 58.0).powi(2)).exp() * (1.0 - on);
    d += 1.1 * low * (a.y * 0.42 - a.z * 0.38 + 1.6 * noise(p * 0.05)).sin();
    let _ = tip;
    d
}

/// Whether there are broad plates there, and which one, counted from the hock.
#[must_use]
pub fn plates(p: Vec3) -> (f32, f32) {
    let [_, _, hock, ankle, tip] = LEG;
    let wave = 0.8 * spots(vec2(p.x * 0.05, p.y * 0.02));
    if p.y > ankle.y + 26.0 {
        let t = (hock.y - 40.0 - p.y) / 13.5;
        let c = hock.lerp(ankle, ((hock.y - p.y) / (hock.y - ankle.y)).clamp(0.0, 1.0));
        let on = smooth(23.0, 17.0, (p.x - c.x).abs())
            * smooth(4.0, 16.0, p.z - c.z)
            * smooth(0.0, 3.0, t);
        return (on, t + 0.25 * wave);
    }
    // On over the joint and along the back of each toe.
    let (q, q4) = (toe(p, tip), toe(p, FOURTH));
    let over = q.x.max(0.0) * 0.86 + (ankle.y + 26.0 - p.y).max(0.0) * 0.34;
    let first = (hock.y - 40.0 - ankle.y - 26.0) / 13.5;
    let small = q4.y.abs() + 6.0 < q.y.abs() && q4.x > 26.0;
    if small {
        let on = smooth(17.0, 12.0, q4.y.abs()) * smooth(18.0, 25.0, q4.z);
        return (on, q4.x / 7.6 + 0.2 * wave);
    }
    let on = smooth(24.0, 17.0, q.y.abs()) * smooth(26.0, 36.0, q.z) * smooth(166.0, 158.0, q.x);
    (on, first + over / 8.6 + 0.2 * wave)
}

// ---------------------------------------------------------------- its colours

/// The parts of its skin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Head,
    Neck,
    Trunk,
    /// Its left leg; the right one is its mirror image.
    Leg,
}

/// How much horn there is on the head, against skin.
#[must_use]
pub fn horn(q: Vec3) -> f32 {
    let m = both(q);
    let n = 2.0 * noise(q * 0.16);
    // The bill, but not the skin round the nostrils and over the cheek.
    let bill = smooth(80.0, 88.0, q.z + n);
    let rim = smooth(6.6, 5.0, (q.y - lips(q.z)).abs()) * smooth(8.0, 18.0, q.z);
    let shield = smooth(13.4, 12.2, m.x) * smooth(58.0, 64.0, q.z) * smooth(-13.0, -9.0, q.y);
    bill.max(rim).max(shield)
}

/// Colour of the skin there, of a cock.
#[must_use]
pub fn dye(part: Part, p: Vec3) -> Vec3 {
    let blot = 0.6 * noise(p * 0.05) + 0.4 * noise(p * 0.16);
    let grey = vec3(0.165, 0.134, 0.120) * (1.0 + 0.18 * blot);
    let pink = vec3(0.400, 0.125, 0.125) * (1.0 + 0.22 * blot + 0.12 * noise(p * 0.6));
    match part {
        Part::Head => {
            let q = p - BROW;
            let m = both(q);
            // Pink round the bill and along the mouth to its corner, no further.
            let c = (q.y - lips(q.z)).abs() * 1.6 + 1.2 * (58.0 - q.z).max(0.0) * 0.35;
            let mut skin = grey.lerp(pink, 0.85 * smooth(34.0, 14.0, c + 8.0 * blot));
            let o = off(m);
            let s = slit(o);
            if o.z > 0.0 {
                // Slate lids with a dark wet rim.
                skin = skin.lerp(vec3(0.125, 0.105, 0.100), 0.8 * smooth(9.0, 5.0, s));
                skin = skin.lerp(vec3(0.030, 0.020, 0.017), smooth(1.4, 0.4, s));
            }
            let mut bill = pink.lerp(vec3(0.30, 0.170, 0.155), 0.4);
            let run = noise(vec3(q.x * 0.35, q.y * 0.35, q.z * 0.05));
            bill *= 1.0 + 0.22 * run;
            // Slate on the shield, dark at the nail.
            let shield = smooth(13.8, 12.0, m.x) * smooth(-13.0, -8.0, q.y);
            bill = bill.lerp(
                vec3(0.130, 0.118, 0.130),
                0.75 * shield * smooth(78.0, 98.0, q.z),
            );
            bill = bill.lerp(vec3(0.060, 0.056, 0.064), 0.88 * smooth(98.0, 108.0, q.z));
            let mut c = skin.lerp(bill, horn(q));
            // Inside of nose, mouth and ear.
            let n = (m - NOSTRIL) / vec3(20.0, 4.8, 11.4);
            c = c.lerp(
                vec3(0.060, 0.022, 0.018),
                0.9 * smooth(1.05, 0.75, n.length()),
            );
            let gap = (q.y - lips(q.z)).abs();
            c = c.lerp(
                vec3(0.10, 0.030, 0.026),
                smooth(1.5, 0.7, gap) * smooth(-3.0, 2.0, q.z),
            );
            let e = (m - vec3(38.0, -14.0, -47.0)) * vec3(0.35, 0.75, 1.0);
            c.lerp(vec3(0.055, 0.030, 0.026), smooth(6.0, 4.0, e.length()))
        }
        Part::Neck => grey,
        Part::Trunk => vec3(0.105, 0.085, 0.080),
        Part::Leg => {
            let base = vec3(0.150, 0.118, 0.100) * (1.0 + 0.25 * blot);
            let (on, s) = plates(p);
            let own = luck(s.floor(), 3.0);
            // The plates of a cock are red while he courts.
            let red = vec3(0.235, 0.052, 0.042).lerp(vec3(0.165, 0.078, 0.062), own);
            let courts = smooth(LEG[3].y - 8.0, LEG[3].y + 60.0, p.y);
            let horn = vec3(0.122, 0.098, 0.084) * (0.80 + 0.4 * own);
            let mut c = base.lerp(horn.lerp(red, 0.9 * courts), on);
            let k = s - s.floor();
            c *= 1.0 - 0.45 * on * smooth(0.10, 0.0, k);
            c = c.lerp(vec3(0.060, 0.051, 0.046), smooth(1.4, -0.4, nail(p)));
            // Dust below.
            let dust = smooth(120.0, 0.0, p.y) * (0.55 + 0.45 * blot);
            c.lerp(vec3(0.24, 0.165, 0.110), 0.40 * dust.max(0.0))
        }
    }
}

/// Distance to the whole skin of one part, and a little into the next.
#[must_use]
pub fn far(part: Part, p: Vec3) -> f32 {
    match part {
        Part::Head | Part::Neck => {
            let (mut d, t) = gullet(p);
            if d.abs() < 8.0 {
                // Rings of fine folds, and the windpipe down its left front.
                let ring = p.y * 0.62 + 2.4 * noise(p * vec3(0.035, 0.02, 0.035));
                d += 0.28 * ring.sin() * smooth(0.02, 0.10, t)
                    + 0.40 * noise(p * vec3(0.10, 0.16, 0.10));
                d += 1.4 * noise(p * vec3(0.03, 0.006, 0.03));
            }
            let q = p - BROW;
            if q.length() < 260.0 {
                d = join(d, head(q), 0.5 + 23.5 * smooth(20.0, -20.0, q.z));
            }
            if part == Part::Neck {
                d = join(d, trunk(p), 90.0);
            }
            d
        }
        Part::Trunk => join(trunk(p), gullet(p).0, 90.0),
        Part::Leg => leg(p),
    }
}

/// The hairlike feathers of its bare parts, at one place.
#[derive(Clone, Copy, Debug)]
pub struct Down {
    /// How many stand on a square millimetre.
    pub many: f32,
    pub long: f32,
    /// Thickness at the root.
    pub fat: f32,
    /// The way it leans, and how far it stands up from the skin, 0..1.
    pub way: Vec3,
    pub up: f32,
    pub colour: Vec3,
}

/// The down of head, neck and thigh.
#[must_use]
pub fn down(part: Part, p: Vec3) -> Down {
    let wild = 0.5 + 0.5 * noise(p * 0.11);
    let tan = vec3(0.36, 0.295, 0.235);
    let brown = vec3(0.115, 0.080, 0.058);
    let ash = vec3(0.235, 0.215, 0.205);
    let none = Down {
        many: 0.0,
        long: 1.0,
        fat: 0.1,
        way: Vec3::NEG_Y,
        up: 0.5,
        colour: tan,
    };
    match part {
        Part::Head | Part::Neck => {
            let q = p - BROW;
            let m = both(q);
            let (_, t) = gullet(p);
            let on_head = smooth(-95.0, -45.0, q.y);
            // Thin everywhere, a ruff of white wool at the foot of the neck.
            let foot = smooth(0.62, 0.71, t) * smooth(0.80, 0.75, t);
            let shut = smooth(0.80, 0.75, t);
            let mut d = Down {
                many: (0.11 + 0.10 * wild) * shut + 0.30 * foot,
                long: 9.0 + 5.0 * wild + 14.0 * foot,
                fat: 0.10,
                way: vec3(0.0, -1.0, -0.25),
                up: 0.42 - 0.12 * foot,
                colour: tan.lerp(vec3(0.62, 0.58, 0.53), 0.5 * foot),
            };
            if on_head > 0.0 {
                // Up and back over the crown, out behind the ear.
                let crown = smooth(4.0, 22.0, q.y) * smooth(66.0, 44.0, q.z);
                // Now and then a stiff bristle stands far out of the rest.
                let stiff = crown * smooth(0.85, 0.89, luck(q.x * 7.0 + q.z, q.y * 5.0));
                let nape = smooth(-28.0, -60.0, q.z);
                let chin = smooth(-34.0, -46.0, q.y) * smooth(92.0, 60.0, q.z);
                let bare = horn(q).max(smooth(58.0, 48.0, q.z) - 1.0);
                let o = off(m);
                let lids = if o.z > 0.0 {
                    smooth(8.0, 11.0, slit(o))
                } else {
                    1.0
                };
                let nose = smooth(17.0, 24.0, (m - NOSTRIL).length());
                let ear = 0.5 + 0.5 * smooth(6.0, 9.0, (m - vec3(38.0, -14.0, -47.0)).length());
                let on = lids * nose * ear * (1.0 - bare) * smooth(76.0, 60.0, q.z);
                let many = 0.30 + 0.10 * crown + 0.06 * nape + 0.10 * chin;
                let head = Down {
                    many: many * on,
                    long: 10.0 + 4.0 * crown + 17.0 * stiff + 6.0 * nape + 13.0 * chin,
                    fat: 0.09 + 0.05 * stiff,
                    way: vec3(0.35 * q.x.signum() * smooth(4.0, 24.0, m.x), 0.0, -1.0)
                        .lerp(vec3(0.25 * q.x.signum(), -0.7, -0.5), chin),
                    up: 0.34 + 0.12 * crown + 0.35 * stiff + 0.08 * chin,
                    colour: ash.lerp(brown, 0.35 * crown).lerp(tan, stiff),
                };
                d = Down {
                    many: d.many + (head.many - d.many) * on_head,
                    long: d.long + (head.long - d.long) * on_head,
                    fat: d.fat + (head.fat - d.fat) * on_head,
                    way: d.way.lerp(head.way, on_head),
                    up: d.up + (head.up - d.up) * on_head,
                    colour: d.colour.lerp(head.colour, on_head),
                };
            }
            d
        }
        Part::Leg => Down {
            // A few on the naked drumstick.
            many: 0.012 * smooth(LEG[2].y + 60.0, LEG[2].y + 200.0, p.y),
            long: 9.0,
            ..none
        },
        Part::Trunk => none,
    }
}

/// The lashes of its left eye, feathers without a vane: root, a point on the
/// way and the tip, from [`BROW`]. Long black ones above, short ones below.
#[must_use]
pub fn lashes() -> Vec<([Vec3; 3], f32)> {
    let look = look();
    let side = Vec3::Y.cross(look).normalize() * -1.0;
    let up = side.cross(look).normalize();
    let up = if up.y < 0.0 { -up } else { up };
    let mut all = Vec::new();
    for (many, above) in [(74, true), (30, false)] {
        for i in 0..many {
            let u = (i as f32 + luck(i as f32, 5.0)) / many as f32;
            let s = 1.75 * u - 0.875;
            // On the rim, a little out from the opening.
            let lift = 0.6 - 1.8 * s * s;
            let h = (1.0 - s * s).sqrt() * ALMOND.y;
            let row = 1.8 + 2.4 * luck(i as f32, 9.0);
            let o = if above {
                vec2(s * ALMOND.x * 1.05, lift + 0.90 * h + row)
            } else {
                vec2(s * ALMOND.x * 1.03, lift - 1.05 * h - 1.3)
            };
            let deep = ((BALL + 3.2).powi(2) - o.length_squared()).max(0.0).sqrt();
            let root = EYE_AT + side * o.x + up * o.y + look * deep;
            let long = if above {
                15.0 + 7.0 * luck(i as f32, 2.0)
            } else {
                5.0
            };
            let fan = 0.55 * s + 0.35 * (luck(i as f32, 7.0) - 0.5);
            let sign = if above { 1.0 } else { -1.0 };
            let mid = root + (look * 0.80 + up * (0.10 * sign) + side * fan * 0.7) * long * 0.55;
            let tip = root + (look * 0.95 + up * (0.52 * sign) + side * fan) * long;
            all.push(([root, mid, tip], if above { 0.34 } else { 0.16 }));
        }
    }
    all
}

// -------------------------------------------------------------- its plumes

/// Where a plume grows, which gives its size and colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coat {
    Body,
    /// The great white ones of the folded wing.
    Wing,
    /// The short black ones that cover its arm.
    Arm,
    Tail,
}

/// One loose plume: barbs that nothing hooks together, so they part, droop
/// and let the wind through.
#[derive(Clone, Copy, Debug)]
pub struct Plume {
    pub coat: Coat,
    pub root: Vec3,
    /// Out of the skin, and the way it lies.
    pub out: Vec3,
    pub lie: Vec3,
    pub long: f32,
    /// How long its longest barbs are.
    pub barb: f32,
    pub lift: f32,
    pub own: f32,
}

impl Plume {
    /// Its shaft, `t` from the skin to the tip.
    #[must_use]
    pub fn shaft(&self, t: f32) -> Vec3 {
        let (s, c) = self.lift.sin_cos();
        let side = self.lie.cross(self.out);
        let bow = (self.own - 0.5) * 0.35;
        self.root
            + (self.lie * c + self.out * s) * (self.long * t)
            + (Vec3::NEG_Y * 0.34 - self.out * 0.20 * s + side * bow) * (self.long * t * t)
    }

    /// The barb `t` up the shaft on one side: root, middle and tip.
    #[must_use]
    pub fn barb(&self, t: f32, side: f32, luck: [f32; 3]) -> [Vec3; 3] {
        let at = self.shaft(t);
        let way = (self.shaft((t + 0.03).min(1.0)) - self.shaft((t - 0.03).max(0.0))).normalize();
        let across = way.cross(self.out).normalize_or(Vec3::X) * side;
        let up = across.cross(way) * side;
        // Short at the root and round at the tip.
        let long = self.barb
            * (0.35 + 0.65 * smooth(0.0, 0.25, t))
            * (1.0 - 0.45 * smooth(0.75, 1.0, t))
            * (0.75 + 0.5 * luck[0]);
        let open = 0.85 - 0.5 * smooth(0.6, 1.0, t) + 0.3 * (luck[1] - 0.5);
        let go = way * open.cos() + across * open.sin() + up * (0.5 * luck[2] - 0.15);
        let mid = at + go * (0.55 * long);
        // The ends curl over and hang.
        let tip = mid + (go * 0.35 + Vec3::NEG_Y * 0.34 + way * 0.10) * (0.62 * long);
        [at, mid, tip]
    }

    /// Its colour `t` from the root.
    #[must_use]
    pub fn dye(&self, t: f32) -> Vec3 {
        let tone = 0.75 + 0.5 * self.own;
        match self.coat {
            Coat::Body | Coat::Arm => {
                // Black, brown where the sun has bleached the ends.
                let worn = smooth(0.55, 1.0, t) * smooth(0.45, 1.0, self.own);
                vec3(0.0125, 0.0112, 0.0112).lerp(vec3(0.040, 0.027, 0.020), 0.7 * worn) * tone
            }
            Coat::Wing => vec3(0.66, 0.62, 0.56) * (0.85 + 0.2 * self.own),
            Coat::Tail => {
                // Stained by the red earth.
                let rust = smooth(0.15, 0.9, t) * (0.5 + 0.5 * self.own);
                vec3(0.56, 0.48, 0.39).lerp(vec3(0.42, 0.215, 0.090), rust) * (0.8 + 0.3 * self.own)
            }
        }
    }
}

/// All its plumes; `share` of them, so fewer stand in for all from afar.
#[must_use]
pub fn plumes(share: f32) -> Vec<Plume> {
    let mut all = Vec::new();
    let body = |p: Vec3| join(trunk(p), gullet(p).0, 90.0);
    let skin = crate::shape::nets(
        vec3(-300.0, 850.0, -700.0),
        vec3(300.0, 1440.0, 660.0),
        14.0,
        &body,
    );
    let mut turn = 0.0f32;
    let mut chance = || {
        turn += 1.0;
        luck(turn * 0.731, 11.0)
    };
    let mut due = 0.0;
    for t in &skin.tris {
        let c = t.map(|i| skin.p[i]);
        let p = (c[0] + c[1] + c[2]) / 3.0;
        let area = 0.5 * (c[1] - c[0]).cross(c[2] - c[0]).length();
        let neck_at = gullet(p);
        // It begins where the white wool of the neck ends.
        let bare = if neck_at.0 < 20.0 { neck_at.1 } else { 1.0 };
        if bare < 0.690 {
            continue;
        }
        let collar = smooth(1.0, 0.70, bare);
        due += share * area / (520.0 - 390.0 * collar);
        while due >= 1.0 {
            due -= 1.0;
            let (u, v) = (chance(), chance());
            let (u, v) = if u + v > 1.0 {
                (1.0 - u, 1.0 - v)
            } else {
                (u, v)
            };
            let root = c[0] + (c[1] - c[0]) * u + (c[2] - c[0]) * v;
            let out = (skin.n[t[0]] + skin.n[t[1]] + skin.n[t[2]]).normalize_or(Vec3::Y);
            let own = chance();
            // Back along it, falling to the sides like thatch.
            let wave = 0.35 * noise(root * 0.012) + 0.30 * (chance() - 0.5);
            let fall = 0.40 + 0.75 * smooth(0.2, 0.95, out.x.abs());
            let mut way = vec3(0.45 * out.x + wave, -fall, -1.0);
            way = way.lerp(vec3(0.3 * out.x + wave, -1.0, 0.1), collar);
            let lie = (way - out * way.dot(out)).normalize_or(Vec3::NEG_Z);
            let under = smooth(-0.35, -0.9, out.y);
            let high = smooth(0.3, 0.9, out.y);
            let long =
                (205.0 - 120.0 * collar - 95.0 * under - 35.0 * high) * (0.8 + 0.4 * chance());
            all.push(Plume {
                coat: Coat::Body,
                root,
                out,
                lie,
                long,
                barb: 46.0 - 18.0 * collar - 12.0 * under,
                lift: 0.50 - 0.12 * high - 0.20 * under + 0.25 * (own - 0.5),
                own,
            });
        }
    }
    // The wing: long white ones from hand and forearm, hanging over the thigh.
    let many = (54.0 * share.max(0.4)) as usize;
    for s in [1.0f32, -1.0] {
        for i in 0..many {
            let u = (i as f32 + 0.8 * chance()) / many as f32;
            let root = if u < 0.35 {
                WING[3].lerp(WING[2], u / 0.35)
            } else {
                WING[2].lerp(WING[1], (u - 0.35) / 0.65)
            };
            let side = vec3(s, 1.0, 1.0);
            let own = chance();
            all.push(Plume {
                coat: Coat::Wing,
                root: root * side,
                out: vec3(s, 0.10, 0.0).normalize(),
                lie: vec3(
                    0.12 * s + 0.3 * (chance() - 0.5),
                    -0.75 + 0.35 * u,
                    -0.75 - 0.4 * u,
                )
                .normalize(),
                long: 330.0 * (0.8 + 0.35 * own),
                barb: 66.0,
                lift: 0.34 + 0.2 * chance(),
                own,
            });
        }
    }
    let many = (190.0 * share.max(0.3)) as usize;
    for s in [1.0f32, -1.0] {
        let side = vec3(s, 1.0, 1.0);
        for _ in 0..many {
            let u = 2.75 * chance();
            let k = u as usize;
            let line = WING[k + 1] - WING[k];
            let a = 2.0 * PI * chance();
            let across = line.cross(Vec3::X).normalize_or(Vec3::Y);
            let round = across.cross(line).normalize_or(Vec3::X);
            let out = across * a.cos() + round * a.sin();
            let out = if out.x < -0.3 { -out } else { out };
            let own = chance();
            let way = vec3(0.35 * (chance() - 0.5), -0.75, -0.75);
            all.push(Plume {
                coat: Coat::Arm,
                root: (WING[k] + line * u.fract() + out * (20.0 - 4.0 * u)) * side,
                out: out * side,
                lie: ((way - out * way.dot(out)).normalize_or(Vec3::NEG_Z)) * side,
                long: 125.0 * (0.8 + 0.4 * chance()),
                barb: 38.0,
                lift: 0.30 + 0.2 * (own - 0.5),
                own,
            });
        }
    }
    let many = (64.0 * share.max(0.4)) as usize;
    let way = (TAIL[1] - TAIL[0]).normalize();
    for i in 0..many {
        let a = (i as f32 * 2.399_963) % (2.0 * PI);
        let up = Vec3::X.cross(way);
        let ring = Vec3::X * a.cos() + up * a.sin();
        let own = chance();
        let far = chance();
        all.push(Plume {
            coat: Coat::Tail,
            root: TAIL[0].lerp(TAIL[1], 0.55 + 0.45 * far) + ring * (30.0 - 12.0 * far),
            out: ring,
            lie: (way + ring * 0.10 + Vec3::Y * 0.12).normalize(),
            long: 270.0 * (0.75 + 0.4 * own),
            barb: 62.0,
            lift: 0.25 + 0.55 * chance(),
            own,
        });
    }
    all
}
