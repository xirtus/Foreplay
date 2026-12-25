//! The giant manta, on the plan of the bat ray: wings twice as wide as its
//! body is long, a mouth across the whole front of its head, and two fins
//! rolled up beside it like horns. Measured on photographs (iNaturalist,
//! looked at only). One unit is the width of its disc; ahead is -x.

use crate::batray::{Goes, Kind};
use crate::coat::smooth;
use crate::garibaldi::{along as level, noise};
use crate::shape::{both, cut, egg, join, limb};
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::fins;

/// Front and rear edge of the disc, by the way out from its middle.
const LEAD: &[[f32; 2]] = &[
    [0.0, 0.030],
    [0.10, 0.034],
    [0.128, 0.050],
    [0.146, 0.069],
    [0.170, 0.084],
    [0.208, 0.103],
    [0.291, 0.138],
    [0.374, 0.186],
    [0.443, 0.236],
    [0.477, 0.265],
    [0.492, 0.279],
    [0.500, 0.290],
];
const TRAIL: &[[f32; 2]] = &[
    [0.0, 0.436],
    [0.015, 0.434],
    [0.043, 0.412],
    [0.098, 0.379],
    [0.167, 0.327],
    [0.236, 0.292],
    [0.319, 0.269],
    [0.401, 0.264],
    [0.457, 0.274],
    [0.492, 0.288],
    [0.500, 0.293],
];
const LOOK: Vec3 = vec3(0.030, 0.003, 0.1270);
const BALL: f32 = 0.0108;

pub static MANTA: Kind = Kind {
    wide: 4_600.0,
    mid: vec3(0.20, -0.004, 0.0),
    hinge: 0.20,
    folds: [0.150, 0.235, 0.325, 0.415],
    joints: [0.40, 0.47, 0.54, 0.62, 0.70, 0.79],
    tail: [0.440, 0.390],
    who: AnimalEye::Manta,
    look: LOOK,
    ball: BALL,
    clear: 0.80,
    gaze: vec3(-0.35, 0.02, 1.0),
    edges,
    lift,
    far,
    hide,
    bounds: [vec3(-0.10, -0.10, -0.52), vec3(0.53, 0.09, 0.52)],
    whip,
    thick,
    rough: 0.52,
    cord: vec3(0.014, 0.014, 0.016),
    sting: None,
    stroke: Stroke {
        fast: 4.2,
        slow: 1.0,
        rate: 1.0,
        sweep: 0.0,
        lag: 0.0,
        row: 0.0,
        turn: 0.55,
        rises: false,
    },
    goes: Goes::Wings(&fins::MANTA),
};

fn edges(s: f32) -> [f32; 2] {
    [level(LEAD, s), level(TRAIL, s)]
}

/// Height of the wings, raised by `up`: they curl upward at the tips.
fn lift(x: f32, s: f32, up: f32) -> f32 {
    let s2 = s * s;
    up * (0.75 * s2 + 0.95 * s2 * s2 - 0.90 * s2 * (x - 0.24))
        + 0.004 * (s * 23.0 - x * 8.0).sin() * smooth(0.18, 0.40, s) * smooth(0.18, 0.30, x)
}

fn wing(m: Vec3, up: f32, rim: f32) -> f32 {
    let s = m.z.min(0.5);
    let [a, b] = edges(s);
    let q = (m.y - lift(m.x, s, up)).abs();
    let u = ((m.x - a) / (b - a).max(0.004)).clamp(0.0, 1.0);
    let thick = 0.034 * (1.0 - s / 0.5).max(0.0).powf(0.95) + 0.0034;
    let h = (thick * 1.70 * u.sqrt() * (1.0 - u).powf(0.70)).max(rim);
    let out = (a - m.x).max(m.x - b).max(m.z - 0.5);
    let steep = 1.0 / (1.0 + (2.7 * s * up).powi(2)).sqrt();
    if out > 0.0 {
        0.8 * vec2(out, (q - 0.85 * rim).max(0.0) * steep).length()
    } else {
        0.85 * (q - h) * steep
    }
}

/// The hollow of the mouth, from corner to corner of the head.
fn mouth(m: Vec3) -> f32 {
    egg(m - vec3(-0.018, -0.010, 0.0), vec3(0.092, 0.0225, 0.0900))
}

/// How far from a gill slit on the belly, along the body, and how deep it is.
fn slits(m: Vec3) -> (f32, f32) {
    let mut near = (1.0f32, 0.0f32);
    for k in 0..5 {
        let k = k as f32;
        let t = (m.z - 0.054 - 0.0015 * k) / (0.064 - 0.0055 * k);
        let line = 0.112 + 0.0325 * k + 0.014 * t.clamp(0.0, 1.0).powi(2);
        let there = smooth(-0.04, 0.10, t) * smooth(1.04, 0.90, t);
        // The edge before it lies over the one behind like a tile.
        let off = m.x - line;
        if there > 0.0 && off.abs() < near.0.abs() {
            near = (off, there);
        }
    }
    near
}

/// How far from its skin, its wings raised by `up` and no thinner than twice
/// `rim`.
fn far(p: Vec3, up: f32, rim: f32) -> f32 {
    let m = both(p);
    let mut d = wing(m, up, rim);
    d = join(
        d,
        egg(m - vec3(0.205, -0.012, 0.0), vec3(0.205, 0.054, 0.135)),
        0.075,
    );
    // A head as broad as the body, square in front.
    let mut head = egg(m - vec3(0.066, -0.009, 0.0), vec3(0.078, 0.046, 0.122));
    head = join(
        head,
        limb(
            m,
            vec3(0.034, -0.004, 0.060),
            vec3(0.040, -0.006, 0.094),
            0.030,
            0.027,
        ),
        0.030,
    );
    head = join(
        head,
        egg(m - vec3(0.034, 0.001, 0.110), vec3(0.036, 0.026, 0.0205)),
        0.020,
    );
    // The lower jaw, a flat bow.
    head = join(
        head,
        egg(m - vec3(0.040, -0.041, 0.0), vec3(0.048, 0.013, 0.090)),
        0.022,
    );
    d = join(d, head, 0.034);
    d = cut(d, mouth(m), 0.007);
    // The horns: thin fins, rolled, standing on their edge.
    let squeeze = vec3(1.0, 0.40, 1.0);
    let horn = limb(
        m * squeeze,
        vec3(0.024, -0.0050, 0.1020),
        vec3(-0.036, -0.0105, 0.0975),
        0.0110,
        0.0088,
    )
    .min(limb(
        m * squeeze,
        vec3(-0.036, -0.0105, 0.0975),
        vec3(-0.086, -0.0155, 0.0850),
        0.0088,
        0.0036,
    ));
    // Rolled up, so that a furrow runs down the outer side.
    let furrow = limb(
        m,
        vec3(0.004, -0.016, 0.1150),
        vec3(-0.078, -0.034, 0.0925),
        0.0062,
        0.0040,
    );
    d = join(d, cut(horn, furrow, 0.005), 0.012);
    d = cut(d, egg(m - LOOK, Vec3::splat(BALL * 1.02)), 0.005);
    // Shoulders of muscle along the back.
    d = join(
        d,
        limb(
            m,
            vec3(0.13, 0.022, 0.060),
            vec3(0.31, 0.008, 0.040),
            0.016,
            0.008,
        ),
        0.05,
    );
    // Belly fins, the root of the tail and the little fin on it.
    d = join(
        d,
        egg(m - vec3(0.420, -0.004, 0.030), vec3(0.034, 0.0046, 0.019)),
        0.010,
    );
    d = join(
        d,
        limb(
            p,
            vec3(0.350, 0.002, 0.0),
            vec3(0.500, 0.006, 0.0),
            0.0135,
            0.0044,
        ),
        0.022,
    );
    let lean = vec3(m.x - 0.392 - 0.75 * (m.y - 0.012), m.y - 0.018, m.z);
    d = join(d, egg(lean, vec3(0.019, 0.0180, 0.0036)), 0.007);
    if m.y < -0.012 && m.x < 0.30 {
        let (off, there) = slits(m);
        let step = if off < 0.0 {
            smooth(-0.0070, 0.0, off) * -0.0016
        } else {
            0.0030 * smooth(0.0110, 0.0008, off)
        };
        d += there * step * smooth(-0.012, -0.022, m.y);
    }
    d
}

/// Colour of its hide: black with white shoulders above, white below.
fn hide(p: Vec3, up: f32) -> Vec3 {
    let m = both(p);
    let s = m.z.min(0.5);
    let [a, b] = edges(s);
    let q = vec2(p.x, p.z);
    let blot = noise(q * 9.0) + 0.6 * noise(q * 23.0) + 0.4 * noise(q * 61.0);
    let frayed = noise(q * 38.0) + 0.6 * noise(q * 95.0) + 0.3 * noise(q * 240.0);
    let white = vec3(0.60, 0.595, 0.575) * (1.0 + 0.05 * blot);
    let black = vec3(0.0135, 0.0135, 0.0150) * (1.0 + 0.30 * blot);
    // Above.
    let far = |a: Vec2, b: Vec2| {
        let w = vec2(m.x, m.z) - a;
        let v = b - a;
        (w - v * (w.dot(v) / v.length_squared()).clamp(0.0, 1.0)).length()
    };
    let patch = (far(vec2(0.066, 0.108), vec2(0.056, 0.052)) - 0.021)
        .min(far(vec2(0.060, 0.050), vec2(0.118, 0.040)) - 0.018)
        .min(far(vec2(0.074, 0.112), vec2(0.082, 0.138)) - 0.009)
        + 0.0045 * frayed;
    let mut c = black.lerp(white * 0.86, smooth(0.0045, -0.0045, patch));
    let tip = smooth(0.335, 0.375, s + 0.008 * frayed)
        * smooth(0.024, 0.017, b - m.x + 0.003 * frayed)
        * smooth(0.4990, 0.488, s);
    c = c.lerp(white * 0.80, tip);
    // Scratches.
    let scratch = smooth(
        0.62,
        1.1,
        noise(q * 150.0) + 0.6 * noise(vec2(q.x * 40.0, q.y * 330.0)),
    );
    c = c.lerp(vec3(0.075, 0.075, 0.080), 0.40 * scratch);
    // Below: a dark hem behind, a black face, blots of its own.
    let hem = 0.036 + 0.085 * s + 0.30 * smooth(0.40, 0.50, s) + 0.010 * frayed;
    let dark = smooth(hem + 0.010, hem - 0.012, b - m.x) * smooth(0.030, 0.075, m.z);
    let mut under = white.lerp(vec3(0.058, 0.060, 0.066) * (1.0 + 0.2 * blot), 0.93 * dark);
    let front = smooth(0.012, 0.002, m.x - a + 0.003 * frayed) * smooth(0.20, 0.36, s);
    under = under.lerp(black, 0.8 * front);
    let face = 0.014 + 0.074 * smooth(0.050, 0.108, m.z) + 0.0075 * frayed;
    under = under.lerp(
        black * 1.3,
        smooth(face + 0.004, face - 0.004, m.x) * smooth(0.158, 0.145, m.z),
    );
    for (i, [x, z, r]) in [
        [0.302f32, -0.012f32, 0.0085f32],
        [0.318, 0.006, 0.0100],
        [0.326, -0.016, 0.0075],
        [0.340, 0.010, 0.0082],
        [0.296, 0.030, 0.0060],
        [0.312, -0.040, 0.0050],
        [0.350, -0.006, 0.0070],
        [0.258, 0.060, 0.0105],
        [0.262, -0.056, 0.0125],
        [0.266, -0.074, 0.0095],
        [0.255, 0.078, 0.0110],
    ]
    .into_iter()
    .enumerate()
    {
        let d = (q - vec2(x, z)) * vec2(0.8, 1.25);
        let own = noise(q * 85.0 + i as f32 * 7.0);
        under = under.lerp(
            black * 1.6,
            0.94 * smooth(r * 1.12, r * 0.88, d.length() + 0.35 * r * own),
        );
    }
    let (off, there) = slits(m);
    let slot = smooth(0.0030, 0.0008, (off - 0.0008).abs());
    let shade = 0.30 * smooth(0.012, 0.0, off.abs()) * smooth(0.080, 0.110, m.z);
    under = under.lerp(vec3(0.020, 0.014, 0.014), there * slot.max(shade));
    let mid = lift(m.x, s, up) - 0.016 * smooth(0.24, 0.13, m.z);
    let on = smooth(
        0.0045,
        -0.0045,
        m.y - mid + 0.0022 * frayed * smooth(0.36, 0.20, s),
    );
    let mut c = c.lerp(under, on);
    // The horns are black outside; a pale stroke runs down their inner side.
    if m.x < 0.026 && m.z > 0.070 {
        let mid = 0.0965 - 0.0115 * smooth(-0.036, -0.080, m.x);
        let inner = smooth(0.0, -0.004, m.z - mid) * smooth(-0.010, -0.030, m.x);
        let ring = smooth(0.0022, 0.0008, (m.x + 0.054 + 0.4 * (m.y + 0.03)).abs());
        let horn = black.lerp(
            white * 0.7,
            (0.55 * inner * smooth(-0.1, 0.5, frayed)).max(0.75 * ring),
        );
        c = c.lerp(horn, smooth(0.022, 0.006, m.x));
    }
    let throat = smooth(0.0035, 0.0, mouth(m)) * smooth(-0.008, 0.012, m.x);
    c.lerp(vec3(0.020, 0.014, 0.015), throat)
}

fn whip(i: usize, n: usize, sway: f32) -> Vec3 {
    let t = i as f32 / n as f32;
    vec3(
        0.490 + 0.40 * t,
        0.006 - 0.020 * sway * t * t,
        0.030 * sway * t * (t * 4.2).sin(),
    )
}

fn thick(t: f32) -> f32 {
    0.0046 * (1.0 - t).powf(0.7) + 0.0008
}
