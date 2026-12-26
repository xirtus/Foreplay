//! An African savanna elephant, a grown bull, grown as one bare skin over its
//! flesh. Measured on photographs (iNaturalist, only looked at): one bull from
//! the side for every height and depth, two more from the front for the widths.
//! In the head's own space the middle between the eyes is the origin, ahead is
//! +z and left +x; metres.

use crate::coat::{Skin, smooth};
use crate::flesh::{Body, Vertex};
use crate::mould::Mould;
use crate::muscle::{columns, relief};
use crate::plan::{Bone, Flesh, Gait, Limb, Plan, bone};
use crate::shape::{cut, egg, flow, hash, join, limb, nets, noise};
use crate::wild_coat::Wild;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

/// The middle between its eyes on the standing animal.
pub const BROW: Vec3 = vec3(0.0, 2.580, 1.915);
/// The clear front of its left eye, and the ball behind it.
pub const EYE: Vec3 = vec3(0.418, 0.0, 0.0);
pub const BALL: f32 = 0.0240;
/// Out to here from the line it looks along, the ball is clear.
pub const CLEAR: f32 = 0.72 * BALL;

/// The same on both sides.
#[must_use]
pub fn both(q: Vec3) -> Vec3 {
    vec3(q.x.abs(), q.y, q.z)
}

/// From the standing animal into the space of its head.
#[must_use]
pub fn to_head(p: Vec3) -> Vec3 {
    p - BROW
}

/// And back.
#[must_use]
pub fn from_head(q: Vec3) -> Vec3 {
    q + BROW
}

/// Where its left eye looks: out, down and a little ahead.
#[must_use]
pub fn gaze() -> Vec3 {
    vec3(0.82, -0.14, 0.55).normalize()
}

/// The way the opening of its lids faces.
fn look() -> Vec3 {
    vec3(0.84, -0.03, 0.54).normalize()
}

/// The middle of the ball of its left eye.
#[must_use]
pub fn eye_at() -> Vec3 {
    EYE - look() * BALL
}

/// A place from the middle of the ball: towards the trunk, up, and out.
#[must_use]
pub fn from_eye(m: Vec3) -> Vec3 {
    let g = look();
    let up = (Vec3::Y - g * g.y).normalize();
    let fore = g.cross(up);
    let fore = fore * fore.z.signum();
    let e = m - eye_at();
    vec3(e.dot(fore), e.dot(up), e.dot(g))
}

/// How far outside the opening between the lids a place is, seen from ahead:
/// an almond that slants down to a deep corner towards the trunk.
#[must_use]
pub fn slit(e: Vec3) -> f32 {
    let p = vec2(e.x - 0.002, e.y + 0.24 * e.x);
    let long = if p.x > 0.0 { 0.0430 } else { 0.0340 };
    let tall = if p.y > 0.0 { 0.0172 } else { 0.0180 };
    let t = (p.x.abs() / long).min(1.0);
    let edge = tall * (1.0 - t.powf(2.1));
    let lean = 2.1 * tall * t.powf(1.1) / long * (1.0 - t.powi(6));
    let up = (p.y.abs() - edge) / (1.0 + lean * lean).sqrt();
    let over = (p.x.abs() - long).max(0.0);
    up.max(0.0).hypot(over) + up.min(0.0)
}

/// Rolls and creases that run round the lids, more than 0 in a crease.
fn rolls(e: Vec3) -> f32 {
    let s = slit(e) + 0.0060 * noise(e * 17.0) + 0.0022 * noise(e * 46.0);
    let a = e.y.atan2(e.x);
    let mut deep = 0.0;
    for (at, d, wide, turn) in [
        (0.0150, 0.0050, 0.0030, 1.2f32),
        (0.0260, 0.0034, 0.0034, 4.6),
        (0.0400, 0.0040, 0.0040, 1.6),
        (0.0580, 0.0030, 0.0044, 4.0),
        (0.0790, 0.0022, 0.0056, 5.2),
    ] {
        let x = (s - at) / wide;
        // None runs all the way round.
        let own = noise(vec3(3.0 * a.cos(), 3.0 * a.sin(), at * 900.0));
        let part = (0.75 + 0.45 * (a - turn).cos() + 0.6 * own).max(0.0);
        deep += d * part * (-x * x).exp();
    }
    deep
}

/// The eye's surroundings: a low mound with heavy lids cut into it.
fn socket(d: f32, m: Vec3) -> f32 {
    let e = from_eye(m);
    let out = e.length();
    if out > 0.20 {
        return d;
    }
    let mound = egg(e - vec3(0.0, 0.0, -0.095), vec3(0.140, 0.130, 0.110));
    // Right round the ball there is nothing but lid.
    let mut d = d + (mound - d) * smooth(0.130, 0.040, out);
    let front = smooth(-0.01, 0.014, e.z);
    let s = slit(e);
    let near = smooth(0.012, 0.0, d.abs());
    d += rolls(e) * front * near * smooth(0.004, 0.012, s);
    let top = smooth(-0.004, 0.006, e.y + 0.24 * e.x);
    // The lids are thick rolls over the ball, the upper one hangs like a hood.
    let hood = (s - 0.0072).hypot(out - BALL - 0.0040) - 0.0072;
    d = join(d, hood.max(-e.z) + 0.0024 * (1.0 - top), 0.0050);
    let hole = s - 0.45 * (out - BALL).clamp(0.0, 0.007) * (1.0 - 0.5 * top);
    d = cut(d, hole.max(-e.z), 0.0020);
    let lap = (out - BALL - 0.0007 - 0.0030 * smooth(0.0, 0.0042, s))
        .max(-0.0013 - s)
        .max(-e.z);
    d = join(d, lap, 0.0013);
    let corner = egg(e, vec3(0.040, 0.026, BALL * 0.80));
    join(d.min(corner), out - BALL * 0.93, 0.001)
}

/// A point down its middle or down a leg: x, y, z, radius, and how wide it is
/// for its depth.
type Knot = [f32; 5];

/// The barrel and the neck. An elephant is far narrower than it is deep: seen
/// from above its belly is 0.36 of its length from forehead to tail across, its
/// hips 0.34 and its shoulders 0.27 (32 Asian ones, measured by hand for drones:
/// Conservation 2026, 6, 49).
const TRUNK: [Knot; 12] = [
    [0.0, 2.060, -1.000, 0.330, 0.98],
    [0.0, 2.120, -0.830, 0.590, 0.92],
    [0.0, 2.150, -0.620, 0.840, 0.71],
    [0.0, 2.190, -0.310, 1.010, 0.61],
    [0.0, 2.185, -0.100, 0.975, 0.62],
    [0.0, 2.185, 0.230, 0.930, 0.61],
    [0.0, 2.210, 0.600, 0.850, 0.60],
    [0.0, 2.330, 0.950, 0.720, 0.60],
    [0.0, 2.480, 1.200, 0.600, 0.58],
    [0.0, 2.600, 1.420, 0.540, 0.60],
    [0.0, 2.640, 1.620, 0.480, 0.68],
    [0.0, 2.640, 1.800, 0.400, 0.80],
];

/// Down the middle of the trunk that is its nose, in the space of the head:
/// up, ahead and radius.
const NOSE: [[f32; 3]; 15] = [
    [-0.420, 0.375, 0.285],
    [-0.600, 0.440, 0.268],
    [-0.780, 0.480, 0.248],
    [-0.960, 0.506, 0.228],
    [-1.140, 0.525, 0.212],
    [-1.320, 0.540, 0.195],
    [-1.500, 0.552, 0.176],
    [-1.680, 0.560, 0.158],
    [-1.850, 0.566, 0.142],
    [-2.010, 0.566, 0.124],
    [-2.150, 0.546, 0.108],
    [-2.265, 0.490, 0.094],
    [-2.310, 0.400, 0.082],
    [-2.285, 0.305, 0.069],
    [-2.215, 0.262, 0.058],
];

/// How many bones it bends by.
pub(crate) const NOSE_BONES: usize = 6;

/// Seen from ahead the trunk is narrower than it is deep, down to where it curls:
/// 0.35 metres under the tusks where its depth is 0.46.
fn slim(along: f32) -> f32 {
    0.76 + 0.24 * smooth(0.40, 0.75, along)
}

/// The nearest place on the line of its nose: how far along it is, 0..1, and
/// how far off that line.
fn nose(q: Vec3) -> (f32, f32, Vec3) {
    let mut best = (0.0, f32::MAX, Vec3::ZERO);
    let last = (NOSE.len() - 1) as f32;
    for (i, w) in NOSE.windows(2).enumerate() {
        let [a, b] = [w[0], w[1]].map(|k| vec3(0.0, k[0], k[1]));
        let ab = b - a;
        let t = ((q - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
        let r = w[0][2] + (w[1][2] - w[0][2]) * t;
        let along = (i as f32 + t) / last;
        let thin = slim(along);
        let mut off = q - a - ab * t;
        off.x /= thin;
        let far = (off.length() - r) * (0.4 + 0.6 * thin);
        if far < best.1 {
            best = (along, far, off);
        }
    }
    best
}

/// Its tusks, from inside the gum to the tip: a place and a radius. The left
/// one it works with is worn short and blunt, the right one has kept its reach.
pub const TUSKS: [[([f32; 3], f32); 9]; 2] = [
    [
        ([0.300, -0.610, 0.064], 0.074),
        ([0.312, -0.710, 0.084], 0.079),
        ([0.330, -0.830, 0.130], 0.080),
        ([0.352, -0.935, 0.205], 0.078),
        ([0.375, -1.015, 0.305], 0.074),
        ([0.395, -1.055, 0.430], 0.065),
        ([0.405, -1.050, 0.555], 0.054),
        ([0.405, -1.028, 0.655], 0.045),
        ([0.400, -1.005, 0.730], 0.036),
    ],
    [
        ([0.300, -0.610, 0.064], 0.074),
        ([0.318, -0.740, 0.100], 0.079),
        ([0.345, -0.880, 0.220], 0.080),
        ([0.375, -0.985, 0.440], 0.080),
        ([0.400, -1.070, 0.710], 0.080),
        ([0.415, -1.190, 0.960], 0.078),
        ([0.415, -1.325, 1.240], 0.066),
        ([0.400, -1.368, 1.520], 0.043),
        ([0.385, -1.350, 1.735], 0.014),
    ],
];

/// The outline of an ear laid flat: back from its root, and up.
const EAR: [[f32; 2]; 16] = [
    [-0.040, 0.560],
    [-0.020, 0.740],
    [0.120, 0.870],
    [0.440, 0.945],
    [0.660, 0.905],
    [0.860, 0.810],
    [1.070, 0.660],
    [1.150, 0.420],
    [1.040, 0.150],
    [0.800, -0.050],
    [0.610, -0.240],
    [0.370, -0.490],
    [0.130, -0.670],
    [0.020, -0.660],
    [-0.030, -0.400],
    [-0.050, 0.000],
];

/// How far outside that outline a place is.
fn outline(p: Vec2) -> f32 {
    // A round line through those places, four steps from each to the next.
    static ROUND: OnceLock<Vec<Vec2>> = OnceLock::new();
    let round = ROUND.get_or_init(|| {
        let n = EAR.len();
        let at = |i: usize| Vec2::from(EAR[i % n]);
        (0..4 * n)
            .map(|k| {
                let (i, t) = (k / 4, (k % 4) as f32 / 4.0);
                let (a, b, c, d) = (at(i + n - 1), at(i), at(i + 1), at(i + 2));
                let bend = 2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a);
                b + 0.5 * t * (c - a + t * bend)
            })
            .collect()
    });
    let mut d = f32::MAX;
    let mut inside = false;
    for i in 0..round.len() {
        let (a, b) = (round[i], round[(i + 1) % round.len()]);
        let (e, w) = (b - a, p - a);
        d = d.min((w - e * (w.dot(e) / e.length_squared()).clamp(0.0, 1.0)).length());
        if (a.y > p.y) != (b.y > p.y) && p.x < e.x * w.y / e.y + a.x {
            inside = !inside;
        }
    }
    if inside { -d } else { d }
}

/// How far its ears stand off from its neck, in radians.
const SPREAD: f32 = 0.50;

/// A place from the root of the left ear: back along it, up, and out from it.
#[must_use]
pub fn from_ear(m: Vec3) -> Vec3 {
    let (sin, cos) = SPREAD.sin_cos();
    let e = m - vec3(0.455, 0.0, -0.420);
    let back = e.dot(vec3(sin, 0.0, -cos));
    let out = e.dot(vec3(cos, 0.0, sin));
    // The upper edges of both meet over the nape, the lower lobe hangs clear of the
    // shoulder.
    let lean = 0.31 * smooth(0.05, 0.92, e.y) * (1.0 - 0.30 * back.clamp(0.0, 1.2));
    let tuck = -0.07 * smooth(-0.05, -0.50, e.y);
    // It is no board: it bellies out, and its hind edge waves.
    let belly = 0.075 * (back.clamp(0.0, 1.15) / 1.15 * PI).sin() * smooth(1.0, 0.3, e.y.abs());
    let wave = 0.030 * smooth(0.45, 1.0, back) * (e.y * 9.0 + 2.0 * back).sin()
        + 0.022 * noise(vec3(back * 3.0, e.y * 3.0, 1.0));
    vec3(back, e.y, out + lean + tuck - belly - wave)
}

/// Distance to an ear.
fn ear(m: Vec3) -> f32 {
    let e = from_ear(m);
    let edge = outline(vec2(e.x, e.y)) - 0.012 * noise(vec3(e.x * 6.0, e.y * 6.0, 3.0));
    let thick = 0.0150 + 0.022 * smooth(0.30, -0.05, e.x);
    // The upper fore edge rolls over.
    let roll = 0.012 * smooth(-0.07, -0.015, edge) * smooth(0.5, 0.8, e.y);
    let v = vec2((edge + thick).max(0.0), e.z);
    0.82 * (v.length() - thick - roll)
}

/// Distance to its head, without the trunk and the ears.
fn head(q: Vec3) -> f32 {
    let m = both(q);
    // The high dome, full of air.
    let mut d = egg(q - vec3(0.0, 0.250, 0.040), vec3(0.430, 0.520, 0.500));
    d = join(
        d,
        egg(q - vec3(0.0, 0.420, -0.330), vec3(0.330, 0.400, 0.420)),
        0.140,
    );
    // The face, broad between the eyes, down into the trunk.
    d = join(
        d,
        limb(
            q * vec3(1.20, 1.0, 1.0),
            vec3(0.0, 0.020, 0.170),
            vec3(0.0, -0.480, 0.395),
            0.415,
            0.290,
        ),
        0.120,
    );
    // The ridge over the eye, the cheekbone behind it.
    d = join(
        d,
        limb(
            m,
            vec3(0.270, 0.150, 0.270),
            vec3(0.372, 0.100, 0.085),
            0.070,
            0.058,
        ),
        0.070,
    );
    d = join(
        d,
        egg(m - vec3(0.335, -0.070, -0.140), vec3(0.105, 0.110, 0.220)),
        0.100,
    );
    // Between dome and brow the temple is hollow.
    d = cut(
        d,
        egg(m - vec3(0.470, 0.250, 0.010), vec3(0.110, 0.140, 0.170)),
        0.120,
    );
    // From ahead that hollow climbs from the brow up beside the forehead, whose
    // middle stands proud like a shield.
    d = cut(
        d,
        limb(
            m,
            vec3(0.450, 0.235, 0.250),
            vec3(0.330, 0.520, 0.440),
            0.088,
            0.094,
        ),
        0.120,
    );
    // The muscle that chews, and the jaw in it.
    d = join(
        d,
        egg(m - vec3(0.225, -0.270, -0.150), vec3(0.140, 0.300, 0.235)),
        0.110,
    );
    let jaw = limb(
        q * vec3(0.80, 1.0, 1.0),
        vec3(0.0, -0.420, -0.180),
        vec3(0.0, -0.640, -0.010),
        0.185,
        0.085,
    );
    let lip = limb(
        q,
        vec3(0.0, -0.640, 0.000),
        vec3(0.0, -0.735, 0.060),
        0.075,
        0.030,
    );
    d = join(d, join(jaw, lip, 0.050), 0.060);
    // The upper lip runs down the root of each tusk like a sleeve.
    let sleeve = limb(
        m,
        vec3(0.215, -0.240, 0.240),
        vec3(0.290, -0.600, 0.080),
        0.148,
        0.118,
    );
    d = join(d, sleeve, 0.070);
    // The corner of the mouth, a deep dark fold behind it.
    d = cut(
        d,
        limb(
            m,
            vec3(0.375, -0.640, -0.075),
            vec3(0.330, -0.400, -0.080),
            0.026,
            0.018,
        ),
        0.030,
    );
    // The gum opens round the tusk.
    let ring = limb(
        m,
        vec3(0.297, -0.600, 0.062),
        vec3(0.322, -0.800, 0.125),
        0.077,
        0.083,
    );
    d = cut(d, ring, 0.012);
    socket(d, m)
}

const FORELEG: [Knot; 7] = [
    [0.365, 1.560, 0.780, 0.300, 0.66],
    [0.375, 1.300, 0.790, 0.250, 0.72],
    [0.380, 1.050, 0.815, 0.210, 0.80],
    [0.380, 0.760, 0.835, 0.180, 0.90],
    [0.380, 0.450, 0.830, 0.166, 0.96],
    [0.380, 0.230, 0.835, 0.176, 1.00],
    [0.380, 0.125, 0.850, 0.194, 1.02],
];

const HINDLEG: [Knot; 7] = [
    [0.335, 1.500, -0.900, 0.330, 0.66],
    [0.355, 1.200, -0.850, 0.262, 0.72],
    [0.370, 0.960, -0.855, 0.205, 0.86],
    [0.370, 0.720, -0.905, 0.166, 0.92],
    [0.370, 0.440, -0.945, 0.150, 0.96],
    [0.370, 0.220, -0.930, 0.162, 0.98],
    [0.370, 0.115, -0.905, 0.182, 0.96],
];

/// A smooth line through knots.
fn line<const N: usize>(knots: &[[f32; N]], t: f32) -> [f32; N] {
    let last = knots.len() - 1;
    let (k, t) = (t as usize, t.fract());
    let at = |j: usize| knots[j.min(last)];
    let (a, b, c, d) = (at(k.max(1) - 1), at(k), at(k + 1), at(k + 2));
    std::array::from_fn(|n| {
        let (a, b, c, d) = (a[n], b[n], c[n], d[n]);
        let bend = 2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a);
        b + 0.5 * t * (c - a + t * bend)
    })
}

impl Plan {
    /// A grown savanna elephant bull: 3.2 metres at the shoulder, six tons,
    /// as at that height (Larramendi 2016).
    #[must_use]
    pub fn elephant(seed: u64) -> Self {
        use bone::*;
        let front = Limb {
            blade: Some(vec3(0.250, 2.780, 0.640)),
            joints: [
                vec3(0.340, 2.020, 1.020),
                vec3(0.380, 1.360, 0.730),
                vec3(0.380, 0.660, 0.840),
                vec3(0.380, 0.210, 0.830),
                vec3(0.380, 0.0, 1.010),
            ],
        };
        let hind = Limb {
            blade: None,
            joints: [
                vec3(0.260, 2.030, -0.860),
                vec3(0.365, 1.080, -0.770),
                vec3(0.370, 0.400, -0.965),
                vec3(0.370, 0.190, -0.930),
                vec3(0.370, 0.0, -0.750),
            ],
        };
        let mid = |y: f32, z: f32| vec3(0.0, y, z);
        let h = |x: f32, y: f32, z: f32| from_head(vec3(x, y, z));
        let (sin, cos) = SPREAD.sin_cos();
        let on_ear = |back: f32, up: f32| {
            let lean = 0.31 * smooth(0.05, 0.92, up) * (1.0 - 0.30 * back);
            let out = -lean + 0.075 * (back.clamp(0.0, 1.15) / 1.15 * PI).sin();
            vec3(0.455, up, -0.420) + vec3(sin, 0.0, -cos) * back + vec3(cos, 0.0, sin) * out
        };
        let (mut bones, mut legs) = Self::frame(
            [
                mid(2.850, -0.620),
                mid(2.900, 0.200),
                mid(2.700, 1.000),
                mid(2.740, 1.300),
                h(0.0, 0.080, -0.330),
                h(0.0, -0.420, 0.420),
            ],
            mid(2.480, -1.020),
            [on_ear(0.0, 0.10), on_ear(0.80, 0.30)].map(from_head),
            [mid(2.330, -1.160), mid(0.950, -1.470)],
            &front,
            &hind,
        );
        for leg in &mut legs {
            leg.sole = true;
        }
        let last = (NOSE.len() - 1) as f32;
        let joint = |k: usize| {
            let [y, z, _] = line(&NOSE, last * (0.12 + 0.88 * k as f32 / NOSE_BONES as f32));
            h(0.0, y, z)
        };
        let first = bones.len();
        for k in 0..NOSE_BONES {
            bones.push(Bone {
                parent: Some(if k == 0 { HEAD } else { first + k - 1 }),
                head: joint(k),
                tail: joint(k + 1),
            });
        }
        let mut flesh = Vec::new();
        let mut put = |bone: usize, a: Vec3, b: Vec3, r: [f32; 2], wide: f32, soft: f32| {
            flesh.push(Flesh {
                bone,
                a,
                b,
                ra: r[0],
                rb: r[1],
                wide,
                soft,
                flush: false,
            });
        };
        let p = |k: Knot| vec3(k[0], k[1], k[2]);
        for i in 0..(TRUNK.len() - 1) * 3 {
            let [a, b] = [i, i + 1].map(|i| line(&TRUNK, i as f32 / 3.0));
            let on = match (a[2] + b[2]) * 0.5 {
                z if z < -0.55 => PELVIS,
                z if z < 0.20 => LOIN,
                z if z < 1.05 => CHEST,
                z if z < 1.35 => NECK,
                _ => NAPE,
            };
            put(on, p(a), p(b), [a[3], b[3]], a[4], 0.050);
        }
        // The ridge of its back shows, highest over the loin.
        put(
            LOIN,
            mid(3.020, -0.500),
            mid(2.990, 0.250),
            [0.145, 0.120],
            1.0,
            0.22,
        );
        put(
            PELVIS,
            mid(3.010, -0.450),
            mid(2.820, -0.800),
            [0.150, 0.150],
            1.3,
            0.20,
        );
        put(
            PELVIS,
            mid(2.820, -0.800),
            mid(2.380, -1.090),
            [0.150, 0.140],
            1.3,
            0.20,
        );
        // Its head, roughly: what tells the skin which bone it hangs on.
        for (a, b, r) in [
            ([0.0, 0.250, -0.100], [0.0, 0.250, 0.180], [0.40, 0.36]),
            ([0.0, 0.000, 0.120], [0.0, -0.380, 0.340], [0.40, 0.31]),
            ([0.0, -0.250, -0.140], [0.0, -0.560, -0.020], [0.32, 0.16]),
        ] {
            put(HEAD, from_head(a.into()), from_head(b.into()), r, 1.0, 0.10);
        }
        let over = |v: Vec3| vec3(-v.x, v.y, v.z);
        for (back, up) in [
            (0.12f32, 0.30f32),
            (0.30, 0.86),
            (0.70, 0.80),
            (1.00, 0.60),
            (1.05, 0.35),
            (0.85, 0.08),
            (0.55, -0.18),
            (0.35, -0.42),
            (0.12, -0.60),
        ] {
            let (a, b) = (
                from_head(on_ear(0.10, up.clamp(-0.3, 0.6))),
                from_head(on_ear(back, up)),
            );
            put(EAR_L, a, b, [0.030, 0.030], 1.0, 0.03);
            put(EAR_R, over(a), over(b), [0.030, 0.030], 1.0, 0.03);
        }
        let steps = (NOSE.len() - 1) * 3;
        for i in 0..steps {
            let [a, b] = [i, i + 1].map(|i| line(&NOSE, i as f32 / 3.0));
            let t = (i as f32 + 0.5) / steps as f32;
            let on = if t < 0.12 {
                HEAD
            } else {
                first + (((t - 0.12) / 0.88 * NOSE_BONES as f32) as usize).min(NOSE_BONES - 1)
            };
            put(
                on,
                h(0.0, a[0], a[1]),
                h(0.0, b[0], b[1]),
                [a[2], b[2]],
                slim(t) + 0.08 * t,
                0.012,
            );
        }
        // The two fingers at its tip, which curls up and back.
        let tip = NOSE[NOSE.len() - 1];
        let end = first + NOSE_BONES - 1;
        for (ahead, r) in [(0.034, 0.024), (-0.034, 0.028)] {
            put(
                end,
                h(0.0, tip[0] + 0.010, tip[1] + ahead),
                h(0.0, tip[0] + 0.056, tip[1] + 0.8 * ahead + 0.006),
                [r * 1.35, r * 0.85],
                1.25,
                0.030,
            );
        }
        let hang = [
            [2.360, -1.120, 0.075],
            [2.150, -1.270, 0.058],
            [1.850, -1.360, 0.040],
            [1.500, -1.410, 0.029],
            [1.150, -1.445, 0.022],
            [0.920, -1.468, 0.014],
        ];
        for w in hang.windows(2) {
            put(
                TAIL,
                mid(w[0][0], w[0][1]),
                mid(w[1][0], w[1][1]),
                [w[0][2], w[1][2]],
                0.9,
                0.030,
            );
        }
        for (i, leg) in legs.iter().enumerate() {
            let side = |v: Vec3| if i % 2 == 0 { v } else { over(v) };
            let v = |x: f32, y: f32, z: f32| side(vec3(x, y, z));
            let knots = if leg.front {
                let blade = leg.blade.unwrap_or(CHEST);
                put(
                    blade,
                    v(0.270, 2.620, 0.640),
                    v(0.350, 2.000, 0.880),
                    [0.260, 0.310],
                    0.62,
                    0.18,
                );
                put(
                    leg.upper,
                    v(0.355, 2.000, 0.900),
                    v(0.365, 1.560, 0.780),
                    [0.330, 0.310],
                    0.64,
                    0.18,
                );
                &FORELEG
            } else {
                put(
                    leg.upper,
                    v(0.240, 2.250, -0.740),
                    v(0.335, 1.560, -0.870),
                    [0.440, 0.350],
                    0.64,
                    0.16,
                );
                put(
                    leg.upper,
                    v(0.220, 1.950, -1.050),
                    v(0.315, 1.350, -0.960),
                    [0.280, 0.230],
                    0.74,
                    0.14,
                );
                &HINDLEG
            };
            for n in 0..(knots.len() - 1) * 3 {
                let t = n as f32 / 3.0;
                let [a, b] = [n, n + 1].map(|n| line(knots, n as f32 / 3.0));
                let y = 0.5 * (a[1] + b[1]);
                let [knee, ankle] = if leg.front {
                    [1.36, 0.66]
                } else {
                    [1.08, 0.40]
                };
                let on = match y {
                    y if y > knee => leg.upper,
                    y if y > ankle => leg.lower,
                    _ => leg.cannon,
                };
                let soft = if t < 1.0 { 0.12 } else { 0.030 };
                put(on, side(p(a)), side(p(b)), [a[3], b[3]], a[4], soft);
            }
            // One round pad to stand on, a little longer than wide behind.
            let at = knots[6];
            let (r, long) = if leg.front {
                (0.105, 0.105)
            } else {
                (0.098, 0.125)
            };
            for k in 0..10 {
                let (s, c) = (k as f32 * TAU / 10.0).sin_cos();
                let out = v(at[0] + s * 0.106, 0.092, at[2] + 0.004 + c * long);
                put(leg.foot, out, out, [r, r], 1.0, 0.050);
            }
        }
        // Where its trunk hangs lowest, just before the tip curls up.
        let low = NOSE[NOSE.len() - 3];
        let low = from_head(vec3(0.0, low[0] - low[2], low[1]));
        Self {
            name: "elephant",
            seed,
            bones,
            flesh,
            hollows: Vec::new(),
            legs,
            mass: 6000.0,
            hip: 2.030,
            // It picks its food with the end of its trunk.
            mouth: low,
            eyes: [1.0, -1.0].map(|s| from_head(eye_at() * vec3(s, 1.0, 1.0))),
            eye_radius: BALL,
            sight: AnimalEye::Elephant,
            gaze: gaze(),
            lean: 0.16,
            ribs: 20,
            antlers: Vec::new(),
            locks: Vec::new(),
            ear: [0.9, 1.0],
            easy: [0.0, 0.02, 0.03],
            high: [-0.04, -0.05, -0.06],
            graze: [0.16, 0.14, 0.10],
            bow: 0.05,
            flag: 0.5,
            gaits: vec![
                // From the slowest to the fastest its feet go in the order of a
                // walk, the hind foot first and the fore foot of the same side a
                // quarter later (Hutchinson and others 2003 and 2006).
                Gait {
                    name: "walk",
                    from: 0.0,
                    lands: [0.22, 0.72, 0.0, 0.5],
                    duty: 0.70,
                    lift: 0.075,
                    bob: [0.006, 2.0, 0.25],
                    rock: [0.012, 2.0, 0.10],
                    arch: [0.0, 0.0],
                    sway: 0.022,
                    rush: 0.0,
                    stride: 0.95,
                    tip: 0.40,
                },
                Gait {
                    name: "fast walk",
                    from: 0.60,
                    lands: [0.20, 0.70, 0.0, 0.5],
                    duty: 0.48,
                    lift: 0.095,
                    bob: [0.010, 2.0, 0.25],
                    rock: [0.014, 2.0, 0.10],
                    arch: [0.0, 0.0],
                    sway: 0.014,
                    rush: 0.35,
                    stride: 0.95,
                    tip: 0.45,
                },
            ],
            skin: Skin::wild(seed, Wild::Elephant),
            paws: None,
            whiskers: (h(0.0, -0.700, 0.050), 0.0),
        }
    }
}

/// Its skin, to ask how far a place is from it.
#[derive(Debug)]
pub struct Hide {
    flesh: Mould,
}

/// The skin of the one that stands.
#[must_use]
pub fn hide() -> &'static Hide {
    static HIDE: OnceLock<Hide> = OnceLock::new();
    HIDE.get_or_init(|| Hide::new(&Plan::elephant(0)))
}

impl Hide {
    fn new(plan: &Plan) -> Self {
        let body: Vec<Flesh> = plan
            .flesh
            .iter()
            .filter(|f| !(bone::HEAD..=bone::EAR_R).contains(&f.bone))
            .copied()
            .collect();
        Self {
            flesh: Mould::new(&body, 0.12),
        }
    }

    /// Distance to the skin of the standing animal, without its creases.
    #[must_use]
    pub fn far(&self, p: Vec3) -> f32 {
        let mut d = self.flesh.far(p);
        let q = to_head(p);
        let m = both(q);
        if q.z > -1.0 && q.y > -1.3 {
            d = join(d, head(q), 0.060);
            if q.y < -0.35 && q.z > 0.0 {
                // Under the lip the root of the trunk is free of the tusks.
                let ring = limb(
                    m,
                    vec3(0.297, -0.600, 0.062),
                    vec3(0.322, -0.800, 0.125),
                    0.076,
                    0.082,
                );
                d = cut(d, ring, 0.010);
            }
        }
        if d.abs() < 0.08 {
            d += folds(p);
            d += 0.0070 * noise(p * 2.7) + 0.0035 * noise(p * 7.0);
        }
        if q.z < 0.10 && q.z > -1.95 {
            let e = ear(m);
            // It grows out of the head above and behind the eye; below that
            // its fore edge hangs free.
            let i = from_ear(m);
            let k = 0.060 * smooth(0.30, 0.05, i.x) * smooth(0.10, 0.45, i.y) + 0.004;
            d = join(d, e, k);
        }
        if p.y < 0.30 {
            d = nails(d, both(p));
            d = cut(d, p.y - 0.004, 0.022);
        }
        d
    }

    /// The same with every crease wider than a finger, for a close look.
    #[must_use]
    pub fn close(&self, p: Vec3) -> f32 {
        let d = self.far(p);
        if d.abs() < 0.018 { d + creases(p) } else { d }
    }
}

fn bell(x: f32) -> f32 {
    (-x * x).exp()
}

/// The large folds of its hide: where the legs meet the belly, behind the
/// shoulder, at the throat.
fn folds(p: Vec3) -> f32 {
    let m = both(p);
    let wave = 0.030 * noise(m * 2.3) + 0.010 * noise(m * 6.0);
    let mut deep = 0.0;
    // Behind the shoulder and before the thigh.
    let x = m.z - 0.560 - 0.16 * (m.y - 1.6) + wave;
    deep += 0.022 * bell(x / 0.060) * smooth(1.25, 1.45, m.y) * smooth(2.30, 1.90, m.y);
    let x = m.z + 0.500 + 0.55 * (m.y - 1.35) + wave;
    deep += 0.026 * bell(x / 0.055) * smooth(1.05, 1.20, m.y) * smooth(1.95, 1.60, m.y);
    // The throat hangs in a few rolls.
    if m.z > 1.05 && m.y < 2.4 {
        let x = m.z - 1.30 + 0.45 * (m.y - 2.0) + wave;
        deep += 0.016 * bell(x / 0.035) * smooth(2.35, 2.10, m.y);
        deep += 0.012 * bell((x - 0.13) / 0.030) * smooth(2.30, 2.10, m.y);
    }
    // Rings where the legs bend.
    if m.y < 1.0 {
        let part = smooth(-0.4, 0.4, noise(vec3(m.x * 6.0, 2.0, m.z * 6.0)));
        for (y, d) in [
            (0.300, 0.010),
            (0.350, 0.007),
            (0.700, 0.007),
            (0.800, 0.006),
        ] {
            let y = y - if m.z < 0.0 && y > 0.5 { 0.24 } else { 0.0 };
            deep += d * part * bell((m.y - y + wave) / 0.018);
        }
    }
    deep
}

/// A net of lines that wander, `long` as far apart along `way` as across it:
/// 1 in a line.
fn lines(p: Vec3, way: Vec3, apart: f32, long: f32, thin: f32) -> f32 {
    let q = p - way * p.dot(way) * (1.0 - 1.0 / long);
    let q = q / apart;
    let q = q + 0.45 * flow(q * 0.55);
    smooth(thin, 0.0, noise(q).abs())
}

/// How deep the creases of its hide are there, in metres.
#[must_use]
pub fn creases(p: Vec3) -> f32 {
    let q = to_head(p);
    let m = both(p);
    let n = both(q);
    let on_ear = q.z < 0.0 && ear(n) < 0.012 && from_ear(n).x > 0.06;
    if on_ear {
        // Only soft ribs run out over the ear, from its root to its edge.
        let e = from_ear(n);
        let a = (e.y - 0.10).atan2(e.x + 0.25);
        let r = vec2(e.x + 0.25, e.y - 0.10).length();
        let rib = noise(vec3(a * 6.5, r * 1.6, 2.0)) + 0.5 * noise(vec3(a * 15.0, r * 3.0, 7.0));
        return 0.0060 * rib * smooth(0.15, 0.6, r) + 0.0012 * lines(p, Vec3::Y, 0.040, 2.0, 0.16);
    }
    let (t, off, side) = nose(q);
    if off < 0.05 && t > 0.0 {
        // Rings round the trunk, closer and closer down it, deepest in front.
        let turn = side.x.atan2(side.z);
        let s = 62.0 * t - 10.0 * t * t
            + 0.55 * noise(vec3(turn * 1.3, t * 24.0, 3.0))
            + 0.20 * noise(vec3(turn * 5.0, t * 80.0, 5.0));
        let own = noise(vec3(s.floor() * 1.7, turn * 0.7, 9.0));
        let ring = bell(((s - s.floor()) - 0.5) / 0.20);
        let minor = lines(q, Vec3::X, 0.022, 3.4, 0.24);
        let front = 0.55 + 0.45 * turn.cos();
        let on = smooth(0.0, 0.12, t);
        let up = lines(q, Vec3::Y, 0.034, 2.6, 0.13);
        return on
            * ((0.0105 - 0.0045 * t) * front * ring * (0.75 + 0.5 * own)
                + 0.0018 * minor
                + 0.0020 * up * (1.0 - 0.5 * front))
            + (1.0 - on) * ripples(p);
    }
    let near = smooth(0.125, 0.085, from_eye(n).length());
    if near >= 1.0 {
        return 0.0;
    }
    // Where an ear lies on it the folds run out.
    let free = if q.z < 0.1 && q.z > -1.95 {
        smooth(0.012, 0.045, ear(n))
    } else {
        1.0
    };
    (1.0 - near) * free * ripples(p)
}

/// How its hide is drawn into fine folds, read off the photograph: ahead and
/// up on the standing animal, the way the folds run there (radians from up
/// towards ahead), how strong they are, and how far apart.
const WAYS: [[f32; 5]; 58] = [
    [0.497, 2.438, 0.34, 1.00, 0.024],
    [0.325, 2.247, 0.29, 1.00, 0.024],
    [0.229, 1.768, 0.10, 0.90, 0.024],
    [0.229, 2.726, 0.64, 0.70, 0.022],
    [0.038, 2.534, 0.79, 0.90, 0.023],
    [0.038, 2.151, 0.34, 0.90, 0.024],
    [0.038, 1.768, 0.29, 0.70, 0.024],
    [-0.250, 2.534, 0.93, 0.90, 0.024],
    [-0.250, 2.151, 0.86, 0.90, 0.025],
    [-0.346, 1.864, 0.93, 0.80, 0.025],
    [-0.250, 1.480, 1.15, 0.80, 0.025],
    [-0.633, 2.342, 0.90, 1.00, 0.026],
    [-0.633, 1.768, 0.64, 0.80, 0.024],
    [-0.729, 2.630, 2.13, 0.80, 0.025],
    [-0.920, 2.726, 2.85, 0.60, 0.020],
    [-1.016, 2.438, 2.76, 0.70, 0.020],
    [-0.633, 1.480, 0.53, 0.90, 0.024],
    [-0.959, 1.864, 0.56, 1.10, 0.025],
    [-1.208, 1.806, 0.97, 1.20, 0.026],
    [-1.016, 1.480, 0.24, 1.00, 0.024],
    [-1.208, 1.385, 0.29, 0.80, 0.024],
    [0.497, 1.519, 1.47, 1.00, 0.020],
    [0.229, 1.385, 1.28, 0.80, 0.020],
    [0.593, 2.055, 2.80, 0.70, 0.024],
    [-0.154, 2.994, 1.47, 0.35, 0.022],
    [-0.633, 2.994, 1.28, 0.35, 0.022],
    [0.325, 2.994, 1.01, 0.40, 0.022],
    [-1.265, 2.304, 0.79, 0.80, 0.022],
    [-1.016, 1.097, 0.20, 0.60, 0.024],
    [0.900, 2.036, 2.94, 0.60, 0.024],
    [0.995, 1.576, 1.35, 0.50, 0.022],
    [1.091, 1.097, 1.47, 0.50, 0.020],
    [2.298, 2.994, 1.72, 1.10, 0.024],
    [2.107, 3.205, 1.78, 0.60, 0.020],
    [1.992, 2.994, 0.86, 0.80, 0.020],
    [2.375, 2.496, 1.47, 1.00, 0.020],
    [2.375, 2.304, 1.31, 1.10, 0.020],
    [2.107, 2.457, 2.85, 0.80, 0.018],
    [2.298, 2.113, 1.01, 1.00, 0.020],
    [2.451, 2.113, 1.37, 1.20, 0.024],
    [2.490, 1.806, 1.47, 1.30, 0.026],
    [2.260, 1.883, 0.64, 0.90, 0.022],
    [1.704, 2.534, 0.15, 0.70, 0.017],
    [1.666, 2.304, 2.61, 0.80, 0.018],
    [1.762, 2.151, 1.89, 0.90, 0.018],
    [1.723, 3.013, 0.75, 0.60, 0.018],
    [1.551, 2.496, 0.00, 0.80, 0.017],
    [2.202, 2.783, 0.20, 0.35, 0.018],
    [1.992, 2.113, 0.20, 0.15, 0.018],
    [1.838, 3.300, 1.11, 0.40, 0.018],
    [1.570, 3.185, 0.93, 0.70, 0.018],
    [2.030, 2.649, 0.29, 0.20, 0.018],
    [1.436, 1.729, 0.79, 0.80, 0.024],
    [1.283, 1.634, 0.29, 0.70, 0.024],
    [0.850, 1.000, 1.57, 0.55, 0.022],
    [0.850, 0.500, 1.57, 0.55, 0.022],
    [-0.900, 1.000, 1.57, 0.55, 0.022],
    [-0.950, 0.500, 1.57, 0.55, 0.022],
];

/// A map of its side: where it begins (ahead and up), the metres to a texel, and
/// how many there are.
struct Sheet {
    from: Vec2,
    step: f32,
    wide: usize,
    high: usize,
}

/// The whole animal, and its head in finer folds.
const SHEETS: [Sheet; 2] = [
    Sheet {
        from: vec2(-1.90, -0.10),
        step: 0.0036,
        wide: 1340,
        high: 1030,
    },
    Sheet {
        from: vec2(0.95, 1.40),
        step: 0.0023,
        wide: 780,
        high: 960,
    },
];

/// The folds of its side, seen square on: long lines that follow [`WAYS`], the
/// finer ones that cross them, and how strong both are there. Noise is smeared
/// out along the way the hide is drawn, so that lines begin, end and fork.
fn side(which: usize) -> &'static [[f32; 3]] {
    static MAPS: [OnceLock<Vec<[f32; 3]>>; 2] = [const { OnceLock::new() }; 2];
    MAPS[which].get_or_init(|| {
        let sheet = &SHEETS[which];
        let (wide, many) = (sheet.wide, sheet.wide * sheet.high);
        // The way there, a unit step, and the strength.
        let ways: Vec<Vec3> = crate::flesh::each(many, |k| {
            let at = sheet.from + vec2((k % wide) as f32, (k / wide) as f32) * sheet.step;
            let mut sum = Vec3::ZERO;
            let mut all = 0.0;
            for &[z, y, a, s, _] in &WAYS {
                let w = 1.0 / (at.distance_squared(vec2(z, y)) + 0.004).powi(2);
                let (sin, cos) = (2.0 * a).sin_cos();
                sum += w * vec3(cos, sin, s);
                all += w;
            }
            let a = 0.5 * sum.y.atan2(sum.x) + 0.10 * noise(vec3(at.x * 7.0, at.y * 7.0, 4.0));
            vec3(a.sin(), a.cos(), sum.z / all)
        });
        let grain = |o: f32| -> Vec<f32> {
            (0..many)
                .map(|k| hash(vec3((k % wide) as f32, (k / wide) as f32, o)) - 0.5)
                .collect()
        };
        let long = streaks(sheet, &blur(sheet, &grain(1.0), 1), &ways, 56, false);
        let over = streaks(sheet, &blur(sheet, &grain(2.0), 1), &ways, 18, true);
        (0..many).map(|k| [long[k], over[k], ways[k].z]).collect()
    })
}

/// Noise smeared `far` texels either way along `ways`, or across them, without
/// its slow part and one strong.
fn streaks(sheet: &Sheet, grain: &[f32], ways: &[Vec3], far: usize, across: bool) -> Vec<f32> {
    let (wide, high, many) = (sheet.wide, sheet.high, sheet.wide * sheet.high);
    let id = |p: Vec2| (p.x as usize).min(wide - 1) + wide * (p.y as usize).min(high - 1);
    let run: Vec<f32> = crate::flesh::each(many, |k| {
        let from = vec2((k % wide) as f32 + 0.5, (k / wide) as f32 + 0.5);
        let way = |p: Vec2| {
            let w = ways[id(p)];
            if across {
                vec2(w.y, -w.x)
            } else {
                vec2(w.x, w.y)
            }
        };
        let mut sum = grain[k];
        for s in [1.0, -1.0] {
            let mut p = from;
            let mut last = way(p) * s;
            for i in 1..=far {
                p = (p + last).max(Vec2::ZERO);
                let v = way(p);
                last = if v.dot(last) < 0.0 { -v } else { v };
                sum += grain[id(p)] * (1.0 - i as f32 / (far + 1) as f32);
            }
        }
        sum
    });
    let slow = blur(sheet, &run, 4);
    let fine: Vec<f32> = run.iter().zip(&slow).map(|(a, b)| a - b).collect();
    let all = fine.iter().map(|v| v * v).sum::<f32>() / fine.len() as f32;
    fine.iter().map(|v| v / all.sqrt()).collect()
}

/// The mean over a square of `r` texels either way, laid on twice.
fn blur(sheet: &Sheet, map: &[f32], r: usize) -> Vec<f32> {
    let (wide, high) = (sheet.wide, sheet.high);
    let pass = |map: &[f32], step: usize, many: usize| -> Vec<f32> {
        crate::flesh::each(map.len(), |k| {
            let i = (k / step) % many;
            let (a, b) = (i.saturating_sub(r), (i + r).min(many - 1));
            let first = k - i * step;
            (a..=b).map(|i| map[first + i * step]).sum::<f32>() / (b - a + 1) as f32
        })
    };
    let mut map = map.to_vec();
    for _ in 0..2 {
        map = pass(&pass(&map, 1, wide), wide, high);
    }
    map
}

/// Folds that run the way the hide is drawn, in metres.
fn ripples(p: Vec3) -> f32 {
    // Its right side is not the mirror of its left.
    let bend = vec2(noise(p * 2.0 + 5.0), noise(p * 2.0 + 9.0)) * 0.05;
    let bend = bend * smooth(0.06, -0.14, p.x);
    // The side map runs on round the front of the face, and sags in the middle.
    let q = to_head(p);
    let front = smooth(0.10, 0.30, q.z) * smooth(-0.75, -0.55, q.y);
    let round = (0.36 - q.x.hypot(0.05)).max(0.0) * front;
    let sag = 0.26 * smooth(0.12, -0.10, q.y);
    let own = vec2(noise(p * 7.0 + 2.0), noise(p * 7.0 + 6.0)) * 0.022 * front;
    let at = vec2(p.z - 0.9 * round, p.y + sag * round) + bend + own;
    let read = |which: usize| -> Vec3 {
        let sheet = &SHEETS[which];
        let at = (at - sheet.from) / sheet.step;
        let last = vec2(sheet.wide as f32, sheet.high as f32) - 2.0;
        let at = at.clamp(Vec2::ZERO, last);
        let (i, f) = (at.floor(), at.fract());
        let k = i.x as usize + sheet.wide * i.y as usize;
        let map = side(which);
        let row = |k: usize| Vec3::from(map[k]).lerp(Vec3::from(map[k + 1]), f.x);
        row(k).lerp(row(k + sheet.wide), f.y)
    };
    let head = smooth(1.35, 1.52, at.x) * smooth(1.55, 1.75, at.y);
    let mut own = Vec3::ZERO;
    if head < 1.0 {
        own += read(0) * (1.0 - head);
    }
    if head > 0.0 {
        own += read(1) * vec3(1.0, 1.0, 0.85) * head;
    }
    let patch = 0.85 + 0.45 * noise(p * 3.7) + 0.25 * noise(p * 9.0);
    let fold = smooth(-0.3, 2.2, own[0]) + 0.62 * smooth(0.1, 2.2, own[1]);
    // The forehead is drawn tight.
    let tight = 1.0 - 0.55 * front * smooth(0.0, 0.15, q.y);
    0.0075 * own[2] * patch.max(0.25) * fold * tight
}

/// Fine relief of its skin, in metres: small cells between fine cracks.
#[must_use]
pub fn wrinkle(p: Vec3) -> f32 {
    let q = to_head(p);
    let e = from_eye(both(q));
    let near = smooth(0.09, 0.04, e.length());
    let own = p + 0.004 * flow(p * 40.0);
    let calm = if q.z < 0.0 && ear(both(q)) < 0.010 {
        0.45
    } else {
        1.0
    };
    let net = lines(own, Vec3::Y, 0.0135, 1.3, 0.24) * 0.000_35
        + lines(own + 5.0, Vec3::Z, 0.0060, 1.2, 0.26) * 0.000_22;
    let mut up = -net * calm * (1.0 - 0.7 * near) + 0.000_18 * noise(p * 520.0);
    if near > 0.0 {
        let s = slit(e) + 0.0010 * noise(e * 240.0);
        let line = noise(vec3(s * 420.0, 3.0, 6.0 * e.y.atan2(e.x))).abs();
        up -= near * smooth(0.003, 0.009, s) * 0.000_55 * smooth(0.30, 0.0, line);
    }
    up
}

/// Its nails, five in front and four behind: less than 0 on one.
#[must_use]
pub fn nail(m: Vec3) -> f32 {
    let front = m.z > 0.0;
    let (at, long, all): (&Knot, f32, &[f32]) = if front {
        (&FORELEG[6], 0.206, &[-1.15, -0.58, 0.0, 0.58, 1.15])
    } else {
        (&HINDLEG[6], 0.220, &[-0.95, -0.32, 0.32, 0.95])
    };
    let mut best = f32::MAX;
    for a in all {
        let way = vec3(a.sin(), 0.0, a.cos());
        let side = vec3(way.z, 0.0, -way.x);
        let at = vec3(at[0], 0.052, at[2] + 0.004) + vec3(way.x * 0.206, 0.0, way.z * long);
        let e = m - at;
        let e = vec3(e.dot(side), e.y, e.dot(way) + 0.20 * e.y);
        best = best.min(egg(e, vec3(0.047, 0.050, 0.016)));
    }
    best
}

fn nails(d: f32, m: Vec3) -> f32 {
    let n = nail(m);
    join(cut(d, n - 0.004, 0.005), n, 0.002)
}

const HIDE: Vec3 = vec3(0.206, 0.165, 0.131);
const DUST: Vec3 = vec3(0.345, 0.282, 0.226);

/// The colour of the standing animal, and how wet it is.
#[must_use]
pub fn dye(p: Vec3) -> (Vec3, f32) {
    let q = to_head(p);
    let m = both(q);
    let blot = noise(p * 1.9) + 0.6 * noise(p * 4.7) + 0.35 * noise(p * 11.0);
    let mut c = HIDE * (1.0 + 0.13 * blot + 0.07 * noise(p * 46.0));
    // It throws dust and earth over itself: most lies on its back and brow.
    let top = smooth(1.9, 3.1, p.y + 0.25 * blot);
    let lies = smooth(-0.3, 0.6, noise(p * 3.1 + 9.0) + 0.5 * noise(p * 13.0));
    c = c.lerp(DUST, 0.42 * top * lies);
    // Red earth on its forehead.
    let brow = smooth(0.02, 0.22, q.y - 0.35 * (0.2 - q.z).max(0.0)) * smooth(-0.35, 0.05, q.z);
    c = c.lerp(vec3(0.330, 0.232, 0.168), 0.45 * brow * lies);
    // Darker where it is damp under the belly and down the legs.
    c *= 1.0 - 0.16 * smooth(1.7, 1.0, p.y + 0.12 * blot);
    let e = from_ear(m);
    if q.z < 0.05 && ear(m) < 0.012 && e.x > 0.03 {
        let edge = smooth(-0.10, 0.0, outline(vec2(e.x, e.y)));
        c = c.lerp(vec3(0.250, 0.206, 0.170) * (1.0 + 0.12 * blot), 0.75);
        c *= 1.0 - 0.12 * edge;
    }
    let deep = creases(p);
    c *= 1.0 - 0.42 * smooth(0.0008, 0.0080, deep);
    c *= 1.0 - 0.30 * smooth(0.004, 0.024, folds(p));
    let mut wet = 0.06;
    // The temple gland leaves a dark stain behind the eye.
    let gland = vec2((m.z + 0.165) * 2.2, m.y - 0.02).length();
    c *= 1.0 - 0.30 * smooth(0.10, 0.02, gland) * smooth(0.25, 0.30, m.x);
    let i = from_eye(m);
    if i.length() < 0.13 {
        let s = slit(i);
        c *= 1.0 - 0.50 * smooth(0.0010, 0.0050, rolls(i)) * smooth(0.004, 0.010, s);
        // The skin round the ball is dark, and moist at the corner.
        c = c.lerp(
            vec3(0.040, 0.029, 0.024),
            0.92 * smooth(0.0150, 0.0060, s + 0.002 * noise(i * 90.0)),
        );
        let tear = vec2(i.x - 0.044, i.y + 0.020).length();
        c = c.lerp(vec3(0.052, 0.037, 0.029), 0.75 * smooth(0.024, 0.008, tear));
        wet += 0.70 * smooth(0.0030, 0.0, s) + 0.30 * smooth(0.020, 0.006, tear);
    }
    // The mouth is dark in its fold, and pink within.
    let fold = limb(
        m,
        vec3(0.375, -0.640, -0.075),
        vec3(0.300, -0.440, -0.095),
        0.030,
        0.010,
    );
    c = c.lerp(vec3(0.035, 0.024, 0.020), 0.8 * smooth(0.022, -0.004, fold));
    if p.y < 0.30 {
        let n = nail(both(p));
        c = c.lerp(
            vec3(0.360, 0.295, 0.220) * (1.0 + 0.15 * noise(p * vec3(160.0, 20.0, 160.0))),
            smooth(0.001, -0.001, n),
        );
        c = c.lerp(DUST * 0.9, 0.35 * smooth(0.16, 0.0, p.y));
    }
    (c, wet.min(1.0))
}

/// The colour of a tusk so far along it, 0..1.
#[must_use]
pub fn ivory(q: Vec3, t: f32) -> Vec3 {
    let stain = noise(q * vec3(9.0, 9.0, 4.0)) + 0.6 * noise(q * 31.0);
    let old = vec3(0.400, 0.255, 0.130);
    vec3(0.720, 0.615, 0.455)
        .lerp(
            old,
            (0.35 * smooth(0.45, 0.15, t) + 0.22 * stain).clamp(0.0, 0.85),
        )
        .lerp(
            old * 0.5,
            0.5 * smooth(0.30, 0.65, noise(q * vec3(60.0, 60.0, 9.0))),
        )
}

/// Rings of points down its left tusk (0) or its right one (1), both as if on
/// the left: a place, the way out there, and its colour. `round` points in each
/// of `along` rings.
pub fn tusk(
    which: usize,
    round: usize,
    along: usize,
    mut put: impl FnMut(usize, usize, Vec3, Vec3, Vec3),
) {
    let knots = TUSKS[which].map(|([x, y, z], r)| [x, y, z, r]);
    let last = (knots.len() - 1) as f32;
    for k in 0..=along {
        let t = k as f32 / along as f32;
        let u = (t * last).min(last - 1e-3);
        let at = line(&knots, u);
        let (a, b) = (
            line(&knots, (u - 0.05).max(0.0)),
            line(&knots, (u + 0.05).min(last - 1e-3)),
        );
        let way = (vec3(b[0], b[1], b[2]) - vec3(a[0], a[1], a[2])).normalize();
        let x = way.cross(Vec3::Y).normalize_or(Vec3::X);
        let y = way.cross(x);
        // The end is rubbed round.
        let end = (1.0 - ((t - 0.975) / 0.025).max(0.0).powi(2))
            .max(0.0)
            .sqrt();
        let r = at[3] * end.max(0.02);
        let c = vec3(at[0], at[1], at[2]);
        for i in 0..=round {
            let (s, co) = (i as f32 * TAU / round as f32).sin_cos();
            let out = x * co + y * s;
            let n = (out + way * (0.05 + 0.9 * smooth(0.93, 1.0, t))).normalize();
            let q = c + out * r * (1.0 + 0.02 * noise((c + out * r) * 14.0));
            put(k, i, q, n, ivory(q, t));
        }
    }
}

/// Pieces of its skull on the standing animal: two ends, their radii, and how
/// wide each is for its depth. A tall braincase full of air, the two long
/// sockets of the tusks before it, and a short deep jaw.
pub(crate) fn skull() -> Vec<(Vec3, Vec3, [f32; 2], f32)> {
    let mut all = Vec::new();
    let mut put = |a: [f32; 3], b: [f32; 3], r: [f32; 2], wide: f32| {
        all.push((from_head(a.into()), from_head(b.into()), r, wide));
    };
    put(
        [0.0, 0.230, -0.130],
        [0.0, 0.330, 0.090],
        [0.290, 0.270],
        1.05,
    );
    put(
        [-0.150, 0.080, -0.270],
        [0.150, 0.080, -0.270],
        [0.170, 0.170],
        1.0,
    );
    put(
        [0.0, 0.250, 0.160],
        [0.0, -0.060, 0.220],
        [0.220, 0.170],
        1.20,
    );
    for s in [1.0f32, -1.0] {
        let mut on = |a: [f32; 3], b: [f32; 3], r: [f32; 2]| {
            put([a[0] * s, a[1], a[2]], [b[0] * s, b[1], b[2]], r, 1.0);
        };
        // The socket of the tusk, down and out from beside the nose.
        on(
            [0.140, -0.050, 0.240],
            [0.285, -0.590, 0.090],
            [0.110, 0.092],
        );
        // Round the eye, and the cheekbone back from it.
        on(
            [0.270, 0.120, 0.100],
            [0.300, 0.050, -0.090],
            [0.045, 0.036],
        );
        on(
            [0.265, -0.120, 0.110],
            [0.280, -0.100, -0.260],
            [0.048, 0.040],
        );
        // The great grinding teeth stand in this.
        on(
            [0.100, -0.230, 0.060],
            [0.100, -0.280, -0.160],
            [0.080, 0.080],
        );
        // The jaw.
        on(
            [0.225, -0.080, -0.250],
            [0.180, -0.420, -0.200],
            [0.062, 0.085],
        );
        on(
            [0.180, -0.420, -0.200],
            [0.050, -0.590, -0.020],
            [0.088, 0.060],
        );
        on(
            [0.050, -0.590, -0.020],
            [0.0, -0.660, 0.030],
            [0.058, 0.036],
        );
    }
    all
}

/// The body of one, as a game needs it.
pub(crate) fn grow(plan: &Plan, cell: f32) -> Body {
    let hide = hide();
    let mut body = Body {
        rest: plan.bones.iter().map(|b| b.head).collect(),
        ..Default::default()
    };
    let far = |p: Vec3| hide.far(p);
    let face = |p: Vec3| to_head(p).z > -1.75 && p.y > 1.70 && !torso(p) || p.z > 1.85;
    let near = |p: Vec3| {
        let e = both(to_head(p)) - eye_at();
        e.abs().max_element() < 0.100
    };
    // Its ears are thin.
    let fine = (cell * 0.70).min(0.024);
    let sharp = (cell * 0.22).min(0.0055);
    let mut lay = |low: Vec3, high: Vec3, cell: f32, keep: &dyn Fn(Vec3) -> bool| {
        let skin = nets(low, high, cell, &far);
        let first = body.vertices.len() as u32;
        let dressed = crate::flesh::each(skin.p.len(), |i| {
            let (p, n) = (skin.p[i], skin.n[i]);
            let (colour, wet) = dye(p);
            Vertex {
                colour,
                rough: 0.80 - 0.50 * wet,
                hair: 0.0,
                ..plan.dress(p, n)
            }
        });
        body.vertices.extend(dressed);
        for t in &skin.tris {
            if t.iter().any(|&i| keep(skin.p[i])) {
                body.indices.extend(t.map(|i| first + i as u32));
            }
        }
    };
    lay(
        vec3(-1.10, -0.04, -1.62),
        vec3(1.10, 3.45, 2.10),
        cell,
        &|p| !face(p),
    );
    lay(
        vec3(-1.10, 0.12, 0.10),
        vec3(1.10, 3.62, 2.72),
        fine,
        &|p| face(p) && !near(p),
    );
    for s in [1.0f32, -1.0] {
        let at = from_head(eye_at() * vec3(s, 1.0, 1.0));
        lay(at - 0.135, at + 0.135, sharp, &near);
    }
    crate::hippo::tidy(&mut body);
    body.muscles = plan.muscles();
    body.under = columns(&body.muscles, &body.vertices, &body.indices);
    let raised: Vec<f32> = body.under.iter().map(|c| plan.lean * relief(c)).collect();
    body.raise(&raised);
    tusks(&mut body);
    for s in [1.0f32, -1.0] {
        let side = vec3(s, 1.0, 1.0);
        let at = from_head(eye_at() * side);
        crate::hippo::ball(&mut body, AnimalEye::Elephant, at, gaze() * side, BALL);
    }
    plan.faced(&mut body, 0..0);
    body
}

/// Whether a place belongs to the trunk of the body and not to an ear before
/// it.
fn torso(p: Vec3) -> bool {
    let e = from_ear(both(to_head(p)));
    p.z < 1.30 && (e.z < -0.055 || outline(vec2(e.x, e.y)) > 0.05)
}

fn tusks(body: &mut Body) {
    const ROUND: usize = 14;
    const ALONG: usize = 22;
    for s in [1.0f32, -1.0] {
        let first = body.vertices.len() as u32;
        let side = vec3(s, 1.0, 1.0);
        tusk(usize::from(s < 0.0), ROUND, ALONG, |_, _, q, n, colour| {
            body.vertices.push(Vertex {
                pos: from_head(q * side),
                normal: n * side,
                colour,
                rough: 0.34,
                hair: 0.0,
                grain: Vec3::Z,
                loose: 0.0,
                bones: [bone::HEAD as u8, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        });
        let row = ROUND as u32 + 1;
        for k in 0..ALONG as u32 {
            for i in 0..ROUND as u32 {
                let a = first + k * row + i;
                let quad = if s > 0.0 {
                    [a, a + 1, a + row, a + 1, a + row + 1, a + row]
                } else {
                    [a, a + row, a + 1, a + 1, a + row, a + row + 1]
                };
                body.indices.extend(quad);
            }
        }
    }
}
