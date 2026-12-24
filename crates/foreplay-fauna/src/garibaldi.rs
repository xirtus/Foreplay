//! The garibaldi, the orange damselfish of the kelp off California: the plan
//! of its portrait and of the one that swims in a game. Body, gill cover,
//! mouth, scales and rayed fins are laid out from traced photographs (CC0) and
//! an X ray. One unit is the length from its snout to the root of its tail;
//! `x` runs back from the snout, `y` up and `z` to its left.

use crate::coat::smooth;
use crate::flesh::Body;
use crate::swim::{Stroke, Swimmer, spine_held};
use crate::wing::{Clay, Held};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

pub fn hash(p: Vec2) -> f32 {
    let q = vec2(
        (p.x * 0.1031).rem_euclid(1.0),
        (p.y * 0.1030).rem_euclid(1.0),
    );
    let k = q.x * (q.y + 33.33) + q.y * (q.x + 33.33) + (q.x + q.y) * 11.1;
    ((q.x + q.y + 2.0 * k) * (q.x + k) * 7.13).rem_euclid(1.0)
}

pub fn noise(p: Vec2) -> f32 {
    let (i, f) = (p.floor(), p - p.floor());
    let w = f * f * (3.0 - 2.0 * f);
    let at = |a: f32, b: f32| hash(i + vec2(a, b));
    let low = at(0.0, 0.0) + (at(1.0, 0.0) - at(0.0, 0.0)) * w.x;
    let high = at(0.0, 1.0) + (at(1.0, 1.0) - at(0.0, 1.0)) * w.x;
    2.0 * (low + (high - low) * w.y) - 1.0
}

pub type Line = [[f32; 2]];

/// Traced: along the back, the belly, and half the width.
pub const BACK: &Line = &[
    [0.0, 0.004],
    [0.003, 0.030],
    [0.019, 0.057],
    [0.030, 0.082],
    [0.057, 0.131],
    [0.072, 0.156],
    [0.091, 0.196],
    [0.104, 0.214],
    [0.133, 0.244],
    [0.183, 0.280],
    [0.24, 0.302],
    [0.32, 0.312],
    [0.42, 0.305],
    [0.52, 0.288],
    [0.62, 0.262],
    [0.72, 0.226],
    [0.80, 0.186],
    [0.87, 0.138],
    [0.92, 0.106],
    [0.97, 0.088],
    [1.02, 0.090],
];
pub const BELLY: &Line = &[
    [0.0, 0.004],
    [0.010, -0.026],
    [0.029, -0.048],
    [0.072, -0.078],
    [0.118, -0.109],
    [0.153, -0.133],
    [0.187, -0.156],
    [0.244, -0.196],
    [0.31, -0.230],
    [0.40, -0.256],
    [0.50, -0.268],
    [0.59, -0.256],
    [0.67, -0.223],
    [0.726, -0.189],
    [0.825, -0.127],
    [0.895, -0.100],
    [0.95, -0.096],
    [1.02, -0.106],
];
pub const WIDE: &Line = &[
    [0.0, 0.006],
    [0.012, 0.024],
    [0.04, 0.041],
    [0.08, 0.060],
    [0.15, 0.085],
    [0.24, 0.104],
    [0.34, 0.110],
    [0.48, 0.102],
    [0.62, 0.080],
    [0.76, 0.052],
    [0.88, 0.030],
    [0.96, 0.016],
    [1.0, 0.007],
    [1.02, 0.001],
];
/// Free edge of the gill cover, and the ridge before it.
pub const COVER: &Line = &[
    [0.240, 0.118],
    [0.262, 0.090],
    [0.276, 0.060],
    [0.284, 0.034],
    [0.274, -0.004],
    [0.262, -0.040],
    [0.245, -0.078],
    [0.220, -0.112],
    [0.188, -0.139],
    [0.150, -0.150],
];
pub const RIDGE: &Line = &[
    [0.186, 0.075],
    [0.176, 0.022],
    [0.166, -0.026],
    [0.152, -0.058],
    [0.128, -0.080],
    [0.098, -0.086],
];
pub const FLAP: &Line = &[
    [0.232, 0.120],
    [0.262, 0.128],
    [0.284, 0.146],
    [0.292, 0.176],
];
pub const MOUTH: &Line = &[
    [-0.02, 0.006],
    [0.016, -0.001],
    [0.029, -0.006],
    [0.036, -0.011],
];
pub const LIP: &Line = &[
    [0.010, 0.046],
    [0.024, 0.028],
    [0.035, 0.008],
    [0.042, -0.012],
    [0.043, -0.028],
    [0.034, -0.041],
    [0.022, -0.046],
];
pub const SIDE: &Line = &[
    [0.262, 0.130],
    [0.299, 0.148],
    [0.33, 0.160],
    [0.408, 0.176],
    [0.446, 0.181],
    [0.521, 0.179],
    [0.598, 0.169],
    [0.70, 0.145],
];
pub const LOOK: Vec2 = vec2(0.088, 0.041);
pub const BALL: f32 = 0.0190;

/// Height of a traced line at x, smooth through its points.
pub fn along(line: &Line, x: f32) -> f32 {
    let i = line.partition_point(|p| p[0] < x).clamp(1, line.len() - 1);
    let at = |k: isize| line[(i as isize + k).clamp(0, line.len() as isize - 1) as usize];
    let ([x0, y0], [x1, y1]) = (at(-1), at(0));
    let t = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0);
    let slope = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
        let (l, r) = (
            (b[1] - a[1]) / (b[0] - a[0]).max(1e-5),
            (c[1] - b[1]) / (c[0] - b[0]).max(1e-5),
        );
        if l * r <= 0.0 {
            0.0
        } else {
            2.0 * l * r / (l + r)
        }
    };
    let (m0, m1) = (slope(at(-2), at(-1), at(0)), slope(at(-1), at(0), at(1)));
    let (h, a) = (x1 - x0, t * t * (3.0 - 2.0 * t));
    y0 + (y1 - y0) * a + h * t * (1.0 - t) * (m0 * (1.0 - t) - m1 * t)
}

/// A place on a drawn curve, `t` along it.
pub fn trail(line: &Line, t: f32) -> Vec2 {
    let v = |i: usize| Vec2::from(line[i]);
    let all: f32 = (1..line.len()).map(|i| v(i).distance(v(i - 1))).sum();
    let mut left = t.clamp(0.0, 1.0) * all;
    for i in 1..line.len() {
        let d = v(i).distance(v(i - 1));
        if left <= d || i + 1 == line.len() {
            let t = (left / d).min(1.0);
            let (a, b) = (v(i.saturating_sub(2)), v((i + 1).min(line.len() - 1)));
            let (p, q) = (v(i - 1), v(i));
            // Through the points, bending with their neighbours.
            let (m, n) = ((q - a) * 0.5, (b - p) * 0.5);
            let (t2, t3) = (t * t, t * t * t);
            return p * (2.0 * t3 - 3.0 * t2 + 1.0)
                + m * (t3 - 2.0 * t2 + t)
                + q * (3.0 * t2 - 2.0 * t3)
                + n * (t3 - t2);
        }
        left -= d;
    }
    v(line.len() - 1)
}

/// Distance to a curve; above nought on its right as it runs.
pub fn beside(line: &Line, p: Vec2) -> f32 {
    let mut best = (f32::MAX, 0.0);
    for w in line.windows(2) {
        let (a, b) = (Vec2::from(w[0]), Vec2::from(w[1]));
        let d = b - a;
        let t = ((p - a).dot(d) / d.length_squared()).clamp(0.0, 1.0);
        let e = p - a - d * t;
        if e.length() < best.0 {
            best = (e.length(), d.perp_dot(e));
        }
    }
    best.0.copysign(-best.1)
}

/// Which scale covers a place: (how far towards its free edge, its number).
/// Those in front lie over those behind.
pub fn scale(p: Vec2, size: Vec2) -> (f32, f32) {
    let q = p / size;
    let i = q.x.floor();
    for k in -1..3 {
        let col = i - 1.0 + k as f32;
        let shift = 0.5 * col.rem_euclid(2.0);
        let row = (q.y - shift).round() + shift;
        let d = vec2((q.x - col) * 0.72, q.y - row).length();
        if d < 0.80 && q.x > col - 0.3 {
            return (d / 0.80, hash(vec2(col, row * 2.0) + 60.0));
        }
    }
    (0.5, 0.5)
}

#[derive(Clone, Copy, Debug)]
pub struct Skin {
    pub lift: f32,
    pub colour: Vec3,
    pub shine: f32,
}

pub const ORANGE: Vec3 = vec3(0.80, 0.185, 0.010);
pub const GOLD: Vec3 = vec3(0.88, 0.360, 0.022);

/// The drawn lines again, rounded between their points.
static FINE: std::sync::LazyLock<[Vec<[f32; 2]>; 6]> = std::sync::LazyLock::new(|| {
    [COVER, RIDGE, FLAP, MOUTH, LIP, SIDE].map(|l| {
        (0..=48)
            .map(|i| trail(l, i as f32 / 48.0).to_array())
            .collect()
    })
});

pub fn skin(p: Vec2, across: f32) -> Skin {
    let [cover, ridge, flap, mouth, lip, side] = &*FINE;
    let (cover, ridge) = (beside(cover, p), beside(ridge, p));
    let head =
        smooth(0.012, -0.012, cover) * smooth(0.36, 0.22, p.x + 0.35 * (p.y - 0.10).max(0.0));
    let mut lift = 0.0;
    let mut colour = ORANGE.lerp(
        GOLD,
        0.45 * smooth(-0.05, -0.24, p.y) + 0.12 * noise(p * 9.0),
    );
    colour *= 1.0 + 0.10 * noise(p * 31.0) + 0.07 * noise(p * 85.0) + 0.05 * noise(p * 210.0);
    // Browner along the back.
    let back = along(BACK, p.x) - p.y;
    colour = colour.lerp(vec3(0.58, 0.105, 0.010), 0.55 * smooth(0.11, 0.0, back));
    // The plate over the gills stands off the body, thin at its edge.
    let ends = smooth(0.128, 0.080, p.y);
    let on = smooth(0.0007, -0.0007, cover);
    let near = cover.abs();
    lift +=
        ends * (on * 0.0070 * (-near / 0.040).exp() - (1.0 - on) * 0.0060 * (-near / 0.007).exp());
    // Its soft hem.
    lift += ends * on * 0.0006 * smooth(0.0085, 0.0030, near);
    colour = colour.lerp(
        vec3(0.62, 0.12, 0.012),
        0.55 * ends * (1.0 - on) * (-near / 0.005).exp(),
    );
    let on = smooth(0.0010, -0.0010, ridge);
    let there = smooth(0.082, 0.050, p.y) * smooth(0.088, 0.112, p.x);
    lift += there
        * (on * 0.0016 * (-ridge.abs() / 0.024).exp()
            - (1.0 - on) * 0.0010 * (-ridge.abs() / 0.006).exp());
    let flap = beside(flap, p).abs();
    lift -= 0.0026 * (-(flap / 0.0052).powi(2)).exp();
    // Mouth: a deep cut between thick lips, with a fold behind them.
    let mouth = beside(mouth, p).abs();
    let snout = smooth(0.040, 0.034, p.x);
    lift -= 0.0120 * smooth(0.0020, 0.0003, mouth) * snout;
    let lip = beside(lip, p);
    let inner = smooth(0.002, -0.002, lip) * smooth(0.055, 0.042, p.x) * smooth(0.048, 0.030, p.y);
    lift += 0.0032 * (inner * smooth(0.0010, 0.012, mouth).min(1.0))
        - 0.0020
            * (-(lip / 0.0034).powi(2)).exp()
            * smooth(0.06, 0.045, p.x)
            * smooth(0.048, 0.030, p.y);
    colour = colour.lerp(
        GOLD * vec3(0.98, 1.12, 1.6),
        0.45 * inner * smooth(-0.001, -0.010, lip),
    );
    colour = colour.lerp(
        vec3(0.30, 0.050, 0.020),
        smooth(0.0030, 0.0006, mouth) * snout,
    );
    // Folds of the cheek.
    let fold = (p - vec2(0.108, -0.010)).length() - 0.040;
    lift -= 0.0005 * (-(fold / 0.0040).powi(2)).exp() * smooth(-0.005, -0.030, p.y);
    // Round the eye.
    let eye = p.distance(LOOK);
    lift += 0.0026 * (-((eye - BALL * 1.16) / 0.0060).powi(2)).exp();
    lift -= 0.020 * smooth(BALL * 1.00, BALL * 0.88, eye);
    // Pores in rows under and behind the eye.
    let q = p * 95.0;
    let pore =
        (q - q.floor() - 0.5 - 0.3 * vec2(hash(q.floor()) - 0.5, hash(q.floor() + 9.0) - 0.5))
            .length();
    lift -= head
        * 0.0007
        * smooth(0.16, 0.06, pore)
        * f32::from(u8::from(hash(q.floor() + 3.0) < 0.30));
    // Scales: large on the flank, small towards head and tail, none on lips.
    let small = smooth(0.13, 0.20, p.x);
    let size = if head > 0.5 {
        vec2(0.0165, 0.0150)
    } else {
        vec2(0.0270, 0.0238)
    };
    let bow = vec2(
        p.x + 0.06 * (p.y / 0.3).powi(2),
        p.y + 0.10 * (p.x - 0.5) * p.y,
    );
    let (edge, own) = scale(bow, size);
    let strong =
        small * (1.0 - 0.45 * head) * smooth(1.0, 0.95, across) * smooth(0.030, 0.045, eye);
    lift += strong * size.x * 0.0135 * (edge.powi(3) + 0.55 * (own - 0.5));
    // Growth rings and combs, as fine lines.
    lift += strong * size.x * 0.0007 * (edge * 44.0).sin();
    colour *= 1.0 + strong * (0.14 * (own - 0.5) - 0.17 * smooth(0.80, 1.0, edge) + 0.05 * edge);
    // The lateral line: a tube in each scale it crosses.
    let line = beside(side, p).abs();
    let bead = 0.5 + 0.5 * (p.x * TAU / 0.027).sin();
    lift += 0.0006 * (-(line / 0.0022).powi(2)).exp() * bead * smooth(0.26, 0.28, p.x);
    Skin {
        lift,
        colour,
        shine: 0.5 + 0.5 * own,
    }
}

/// The left flank, its lifts included; `a` from belly 0 to back 1.
pub fn flank(x: f32, a: f32, side: f32) -> (Vec3, Vec3) {
    let (top, low, wide) = (along(BACK, x), along(BELLY, x), along(WIDE, x).max(0.001));
    let f = (a - 0.5) * PI;
    let y = (top + low) * 0.5 + (top - low) * 0.5 * f.sin();
    let bulge = f.cos().max(0.0).powf(0.80);
    let s = skin(vec2(x, y), (a * 2.0 - 1.0).abs());
    let z = wide * bulge + s.lift * smooth(0.0, 0.25, f.cos());
    let up = s.lift * 0.4 * f.sin() * smooth(0.6, 1.0, f.sin().abs());
    (
        vec3(x, y + up, z * side),
        s.colour * (0.985 + 0.03 * s.shine),
    )
}

/// Free edges of the fins: along the back,
pub const TOP: &Line = &[
    [0.190, 0.288],
    [0.248, 0.317],
    [0.317, 0.346],
    [0.376, 0.365],
    [0.443, 0.379],
    [0.52, 0.383],
    [0.60, 0.379],
    [0.68, 0.370],
    [0.76, 0.366],
    [0.85, 0.370],
    [0.93, 0.374],
    [1.00, 0.366],
    [1.05, 0.344],
    [1.085, 0.308],
    [1.080, 0.266],
    [1.045, 0.215],
    [1.00, 0.162],
    [0.950, 0.112],
];
/// behind the vent,
pub const UNDER: &Line = &[
    [0.655, -0.228],
    [0.70, -0.243],
    [0.741, -0.258],
    [0.80, -0.286],
    [0.85, -0.300],
    [0.90, -0.300],
    [0.945, -0.288],
    [0.966, -0.268],
    [0.956, -0.215],
    [0.937, -0.165],
    [0.900, -0.100],
];
/// of the tail,
pub const TAIL: &Line = &[
    [0.985, 0.080],
    [1.040, 0.113],
    [1.100, 0.163],
    [1.160, 0.205],
    [1.195, 0.217],
    [1.232, 0.208],
    [1.236, 0.176],
    [1.205, 0.138],
    [1.170, 0.086],
    [1.143, 0.034],
    [1.122, -0.010],
    [1.124, -0.060],
    [1.130, -0.110],
    [1.128, -0.170],
    [1.112, -0.208],
    [1.085, -0.224],
    [1.052, -0.210],
    [1.010, -0.165],
    [0.985, -0.100],
];
/// of the belly,
pub const PELVIC: &Line = &[
    [0.331, -0.240],
    [0.352, -0.290],
    [0.380, -0.350],
    [0.424, -0.402],
    [0.470, -0.436],
    [0.503, -0.448],
    [0.519, -0.425],
    [0.516, -0.350],
    [0.495, -0.290],
    [0.440, -0.258],
];
/// and of the breast, from its hinge.
pub const BREAST: &Line = &[
    [0.0, 0.0],
    [0.034, 0.012],
    [0.082, 0.020],
    [0.178, 0.040],
    [0.222, 0.044],
    [0.262, 0.038],
    [0.294, 0.018],
    [0.304, -0.010],
    [0.298, -0.048],
    [0.282, -0.092],
    [0.262, -0.122],
    [0.232, -0.148],
    [0.196, -0.166],
    [0.153, -0.180],
    [0.130, -0.172],
    [0.104, -0.150],
    [0.040, -0.104],
];

/// A rayed fin between its root and its drawn rim.
#[allow(missing_debug_implementations)]
pub struct Fan<'a> {
    pub root: &'a (dyn Fn(f32) -> Vec3 + Sync),
    pub rim: &'a (dyn Fn(f32) -> Vec3 + Sync),
    pub rays: f32,
    /// The first of them are spines, with skin drawn in between.
    pub spines: f32,
    /// How it waves: height and turns.
    pub wave: Vec2,
    pub out: Vec3,
    pub nu: usize,
}

impl Fan<'_> {
    /// A place on it, `u` along its root and `v` out to its rim, and how much of
    /// it is ray.
    #[must_use]
    pub fn at(&self, u: f32, v: f32) -> (Vec3, f32) {
        let k = u * self.rays;
        let spine = smooth(self.spines + 0.5, self.spines - 0.5, k);
        let between = (k - k.floor() - 0.5).abs() * 2.0;
        // Skin hangs between the tips of spines, and frays between soft rays.
        let v = v
            * (1.0 - (1.0 - between) * (0.105 * spine + 0.018) - 0.02 * hash(vec2(k.floor(), 7.0)));
        let (a, b) = ((self.root)(u), (self.rim)(u));
        // Rays: round ribs that fork further out.
        let rib = |k: f32, w: f32| (-((k - k.round()) / w).powi(2)).exp();
        let fork = smooth(0.35, 0.60, v) * (1.0 - spine);
        let ray = rib(k, 0.17 - 0.05 * v) * (1.0 - fork) + rib(k * 2.0 + 0.5, 0.22) * fork;
        let sway = self.wave.x * v * v * (u * self.wave.y + 1.6 * v).sin();
        let lift = 0.0030 * ray * (1.0 - 0.72 * v) + sway;
        let joint = 0.00025 * ray * (v * 190.0).sin() * smooth(0.2, 0.5, v) * (1.0 - spine);
        (a.lerp(b, v) + self.out * (lift + joint), ray)
    }

    /// Its colour there.
    #[must_use]
    pub fn dye(&self, u: f32, v: f32) -> Vec3 {
        let red = smooth(0.45, 1.0, v);
        let streak = 1.0 + 0.16 * noise(vec2(u * self.rays * 2.0, v * 5.0));
        ORANGE.lerp(vec3(0.66, 0.085, 0.010), 0.75 * red) * streak
    }
}

pub fn pt(p: Vec2, z: f32) -> Vec3 {
    vec3(p.x, p.y, z)
}

/// Hands `put` every fin; those of the breast with the side they are on.
pub fn fins(mut put: impl FnMut(Option<f32>, &Fan)) {
    // Along the back: twelve spines, sixteen soft rays, one long tip.
    let back = |u: f32| {
        let x = 0.185 + 0.735 * u;
        vec3(x, along(BACK, x) - 0.012, 0.0)
    };
    put(
        None,
        &Fan {
            root: &back,
            rim: &|u| pt(trail(TOP, u.powf(0.92)), 0.0),
            rays: 28.0,
            spines: 12.0,
            wave: vec2(0.018, 9.0),
            out: Vec3::Z,
            nu: 1100,
        },
    );
    put(
        None,
        &Fan {
            root: &|u| {
                let x = 0.655 + 0.245 * u;
                vec3(x, along(BELLY, x) + 0.012, 0.0)
            },
            rim: &|u| pt(trail(UNDER, u), 0.0),
            rays: 15.0,
            spines: 2.0,
            wave: vec2(0.014, 5.0),
            out: Vec3::Z,
            nu: 600,
        },
    );
    put(
        None,
        &Fan {
            root: &|u| vec3(0.965, 0.084 - 0.178 * u, 0.0),
            rim: &|u| pt(trail(TAIL, u), 0.0),
            rays: 19.0,
            spines: 0.0,
            wave: vec2(0.022, 4.0),
            out: Vec3::Z,
            nu: 800,
        },
    );
    // Those of the belly hang spread below it.
    for side in [1.0f32, -1.0] {
        put(
            None,
            &Fan {
                root: &|u| {
                    vec3(
                        0.335 + 0.055 * u,
                        -0.226 - 0.012 * u,
                        side * (0.030 - 0.012 * u),
                    )
                },
                rim: &|u| {
                    let p = trail(PELVIC, u);
                    pt(p, side * (0.030 + 0.42 * (-0.24 - p.y).max(0.0)))
                },
                rays: 6.0,
                spines: 1.0,
                wave: vec2(0.010, 4.0),
                out: vec3(0.0, 0.3 * side, 1.0),
                nu: 340,
            },
        );
    }
    // The breast fins stand out from the body, half open.
    for side in [1.0f32, -1.0] {
        let hinge = |t: f32| {
            let p = vec2(0.292, -0.050).lerp(vec2(0.312, -0.146), t);
            let (top, low) = (along(BACK, p.x), along(BELLY, p.x));
            let s = ((p.y - (top + low) * 0.5) / ((top - low) * 0.5)).clamp(-1.0, 1.0);
            let z = along(WIDE, p.x) * (1.0 - s * s).sqrt().powf(0.80);
            vec3(p.x, p.y, z * side)
        };
        let middle = hinge(0.0);
        put(
            Some(side),
            &Fan {
                root: &|u| hinge(u) - Vec3::Z * side * 0.004,
                rim: &|u| {
                    let p = trail(BREAST, u);
                    let open = 0.66 - 0.30 * smooth(0.0, 0.30, p.x);
                    middle
                        + vec3(
                            p.x * 0.80,
                            p.y - 0.10 * p.x,
                            side * (p.x * open - 0.10 * p.y - 0.004),
                        )
                },
                rays: 20.0,
                spines: 0.0,
                wave: vec2(0.012, 6.0),
                out: vec3(-0.5, 0.1, side).normalize(),
                nu: 900,
            },
        );
    }
}

/// The middles of its eyes, left and right.
#[must_use]
pub fn eyes() -> [Vec3; 2] {
    [1.0f32, -1.0].map(|side| {
        let (top, low) = (along(BACK, LOOK.x), along(BELLY, LOOK.x));
        let s = (LOOK.y - (top + low) * 0.5) / ((top - low) * 0.5);
        let z = along(WIDE, LOOK.x) * (1.0 - s * s).sqrt().powf(0.80);
        vec3(LOOK.x, LOOK.y, side * (z - BALL * 0.70))
    })
}

/// From its snout to the root of its tail, in millimetres: a grown one is
/// about 28 cm long with the tail.
const LONG: f32 = 228.0;
/// Where its spine bends, back from the snout.
const JOINTS: [f32; 5] = [0.36, 0.52, 0.68, 0.82, 0.95];

/// From the plan into the space of a game: ahead is +z, left +x.
fn set(p: Vec3) -> Vec3 {
    vec3(p.z, p.y, JOINTS[0] - p.x) * LONG
}

fn bones() -> Vec<Vec3> {
    let mut all: Vec<Vec3> = JOINTS
        .iter()
        .map(|&x| set(vec3(x, 0.5 * (along(BACK, x) + along(BELLY, x)), 0.0)))
        .collect();
    let z = along(WIDE, 0.30) * 0.92;
    all.extend([1.0, -1.0].map(|side| set(vec3(0.30, -0.095, z * side))));
    all
}

fn lone(b: usize) -> Held {
    ([b as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// The body of one for a game, in metres, its middle at nought. Draw both sides.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let (across, rows) = (92usize, 168usize);
    for side in [1.0f32, -1.0] {
        let spot = |k: usize| {
            let (i, j) = (k % (across + 1), k / (across + 1));
            // Closer at the head.
            let x = 1.02 * (j as f32 / rows as f32).powf(1.22);
            (x, i as f32 / across as f32)
        };
        let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
            .map(|k| {
                let (x, a) = spot(k);
                let (p, colour) = flank(x, a, side);
                // Scales show by their colour, for the net is too wide for
                // their edges.
                let odd = colour / ORANGE;
                let odd = vec3(odd.x.powf(1.9), odd.y.powf(1.6), odd.z);
                (set(p), ORANGE * vec3(1.0, 0.86, 0.8) * odd)
            })
            .collect();
        let out = |k: usize| {
            let (x, a) = spot(k);
            let f = (a - 0.5) * PI;
            let nose = smooth(0.05, 0.0, x);
            vec3(side * f.cos() + 0.001 * side, f.sin(), nose).normalize()
        };
        c.sheet(across, rows, &grid, out, [0.46, 0.0], |k| {
            spine_held(&JOINTS, spot(k).0)
        });
    }
    fins(|breast, fan| {
        let nu = (fan.rays * 5.0) as usize;
        let nv = 14usize;
        let spot = |k: usize| {
            (
                (k % (nu + 1)) as f32 / nu as f32,
                (k / (nu + 1)) as f32 / nv as f32,
            )
        };
        let grid: Vec<(Vec3, Vec3)> = (0..(nu + 1) * (nv + 1))
            .map(|k| {
                let (u, v) = spot(k);
                let (p, ray) = fan.at(u, v);
                // The skin between the rays lets some light through.
                (set(p), fan.dye(u, v) * (1.12 - 0.34 * ray))
            })
            .collect();
        let out = set(fan.out + Vec3::X * JOINTS[0]).normalize();
        c.sheet(
            nu,
            nv,
            &grid,
            |_| out,
            [0.42, -1.0],
            |k| match breast {
                Some(side) => lone(JOINTS.len() + usize::from(side < 0.0)),
                None => spine_held(&JOINTS, JOINTS[0] - grid[k].0.z / LONG),
            },
        );
    });
    for (at, side) in eyes().into_iter().zip([1.0f32, -1.0]) {
        let look = vec3(side, 0.02, 0.22).normalize();
        let e = look.cross(Vec3::Y).normalize();
        let up = e.cross(look);
        let ball = |k: usize| {
            let (i, j) = (k % 21, k / 21);
            let (turn, rho) = (i as f32 / 20.0 * TAU, (j as f32 / 14.0 * 1.45).sin());
            let deep = (j as f32 / 14.0 * 1.45).cos();
            let d = look * deep + (e * turn.cos() + up * turn.sin()) * rho;
            let ring = smooth(0.44, 0.50, rho) * smooth(0.62, 0.54, rho);
            let colour = vec3(0.016, 0.030, 0.045).lerp(vec3(0.040, 0.19, 0.21), ring);
            let colour = colour.lerp(vec3(0.10, 0.050, 0.022), 0.85 * smooth(0.66, 0.82, rho));
            let colour = colour * smooth(0.355, 0.375, rho).max(0.02);
            (set(at) + d * BALL * LONG, colour)
        };
        let grid: Vec<(Vec3, Vec3)> = (0..21 * 15).map(ball).collect();
        let out = |k: usize| (grid[k].0 - set(at)).normalize_or(look);
        c.sheet(20, 14, &grid, out, [0.05, 0.0], |_| lone(0));
    }
    c.done(&bones())
}

/// How it goes: rowing with its breast fins, and with its tail in a hurry.
#[must_use]
pub fn swimmer(at: Vec3, yaw: f32, time: f32) -> Swimmer {
    let stroke = Stroke {
        fast: 1.3,
        slow: 0.22,
        rate: 4.5,
        sweep: 0.75,
        lag: 0.75,
        row: 1.0,
        turn: 3.2,
        rises: false,
    };
    let rest = bones().into_iter().map(|p| p * 0.001).collect();
    Swimmer::new(stroke, rest, at, yaw, time)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_swims_to_its_places_and_holds_together() {
        crate::swim::try_out(swimmer(vec3(1.0, 0.0, 1.0), 2.0, 0.3), 4.0);
    }

    #[test]
    fn its_body_is_whole() {
        crate::swim::look_over(&grow(), &swimmer(Vec3::ZERO, 0.0, 0.0).pose(), 0.28);
    }
}
