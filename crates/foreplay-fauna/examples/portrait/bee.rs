//! A honey bee gathering on a coneflower, in millimetres. It looks along +x,
//! its left is +z; its middle is the middle of the chest. Proportions and
//! colours follow measured photographs (iNaturalist, CC0).

use crate::macaw::tube;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{FUR, corner, hair, sheet, smooth};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::shape::{both, cut, egg, flow, join, nets, noise};
use foreplay_fauna::toucan::trail;
use std::f32::consts::{PI, TAU};

const SHELL: u16 = 16;
const EYE: u16 = 17;
const REAR: u16 = 18;
const LIMB: u16 = 19;
const POLLEN: u16 = 20;
const DROP: u16 = 21;
/// Front left, front right, hind left, hind right.
const WING: u16 = 24;

/// Brown black, chestnut, amber.
const PITCH: Vec3 = vec3(0.0130, 0.0085, 0.0062);
const RUST: Vec3 = vec3(0.105, 0.030, 0.0085);
const AMBER: Vec3 = vec3(0.400, 0.140, 0.022);
const GOLD: Vec3 = vec3(0.420, 0.260, 0.095);
const STRAW: Vec3 = vec3(0.620, 0.480, 0.270);

const FACE: Vec3 = vec3(2.62, -0.62, 0.0);

/// The head's own frame: forward out of the face, up, left.
fn turned() -> Mat3 {
    let f = vec3(0.84, -0.54, 0.0).normalize();
    Mat3::from_cols(f, vec3(-f.y, f.x, 0.0), Vec3::Z)
}

fn face(p: Vec3) -> Vec3 {
    turned().transpose() * (p - FACE)
}

fn head(p: Vec3) -> f32 {
    let q = face(p);
    let m = both(q);
    let mut d = egg(q - vec3(0.0, 0.18, 0.0), vec3(0.78, 1.38, 1.70));
    d = join(
        d,
        egg(q - vec3(0.10, -0.90, 0.0), vec3(0.62, 0.86, 0.98)),
        0.55,
    );
    // The shield over the mouth, its lip, and the rise between the feelers.
    d = join(
        d,
        egg(q - vec3(0.52, -0.80, 0.0), vec3(0.27, 0.52, 0.64)),
        0.07,
    );
    d = join(
        d,
        egg(q - vec3(0.42, -1.42, 0.0), vec3(0.24, 0.20, 0.46)),
        0.05,
    );
    d = join(
        d,
        egg(q - vec3(0.60, 0.02, 0.0), vec3(0.24, 0.34, 0.30)),
        0.16,
    );
    let pit = (m - vec3(0.80, 0.12, 0.27)).length() - 0.155;
    d = cut(d, pit, 0.05);
    let line = (m.z - 0.012).max(q.y - 1.1).max(0.36 - q.y).max(-d - 0.035);
    cut(d, line, 0.03)
}

fn chest(p: Vec3) -> f32 {
    let m = both(p);
    let mut d = egg(p, vec3(2.05, 1.88, 1.92));
    // Collar, shield, and the little shield behind it.
    d = join(
        d,
        egg(p - vec3(1.45, 0.05, 0.0), vec3(0.72, 1.20, 1.42)),
        0.20,
    );
    d = join(
        d,
        egg(p - vec3(-1.28, 1.16, 0.0), vec3(0.62, 0.46, 1.22)),
        0.10,
    );
    d = join(
        d,
        egg(p - vec3(-1.70, -0.15, 0.0), vec3(0.62, 1.05, 1.25)),
        0.20,
    );
    d = join(
        d,
        egg(m - vec3(0.55, 0.94, 1.72), vec3(0.42, 0.24, 0.27)),
        0.05,
    );
    // Neck and waist.
    d = join(
        d,
        egg(p - vec3(2.25, -0.35, 0.0), vec3(0.55, 0.42, 0.45)),
        0.15,
    );
    join(
        d,
        egg(p - vec3(-2.30, -0.42, 0.0), vec3(0.45, 0.30, 0.34)),
        0.15,
    )
}

fn bow(line: &[Vec3], t: f32) -> Vec3 {
    let n = line.len() - 1;
    let x = (t * n as f32).clamp(0.0, n as f32 - 0.001);
    let (i, f) = (x as usize, x.fract());
    let get = |k: isize| line[(i as isize + k).clamp(0, n as isize) as usize];
    let [p, q, r, s] = [get(-1), get(0), get(1), get(2)];
    ((q * 2.0)
        + (r - p) * f
        + (p * 2.0 - q * 5.0 + r * 4.0 - s) * f * f
        + (q * 3.0 - p - r * 3.0 + s) * f * f * f)
        * 0.5
}

fn level(line: &[[f32; 2]], x: f32) -> f32 {
    let i = line.partition_point(|p| p[0] < x).clamp(1, line.len() - 1);
    let (a, b) = (line[i - 1], line[i]);
    let t = ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + (b[1] - a[1]) * t
}

/// Where the rings of the hind body end.
const RINGS: [f32; 7] = [0.0, 0.185, 0.350, 0.515, 0.670, 0.815, 1.0];

/// Which ring, and how far along it.
fn ring(v: f32) -> (usize, f32) {
    let i = RINGS.partition_point(|&r| r <= v).clamp(1, 6);
    (i - 1, (v - RINGS[i - 1]) / (RINGS[i] - RINGS[i - 1]))
}

/// The hind body: `u` round from the back, `v` from waist to sting.
fn rear(u: f32, v: f32) -> Vec3 {
    const LINE: [Vec3; 6] = [
        vec3(-2.25, -0.42, 0.0),
        vec3(-3.45, -0.42, 0.0),
        vec3(-4.75, -0.78, 0.0),
        vec3(-6.05, -1.36, 0.0),
        vec3(-7.30, -2.10, 0.0),
        vec3(-8.45, -3.00, 0.0),
    ];
    const SIZE: &[[f32; 2]] = &[
        [0.0, 0.25],
        [0.03, 0.62],
        [0.08, 1.16],
        [0.15, 1.56],
        [0.25, 1.82],
        [0.38, 1.93],
        [0.52, 1.88],
        [0.65, 1.68],
        [0.77, 1.36],
        [0.87, 0.98],
        [0.95, 0.54],
        [1.0, 0.03],
    ];
    let at = bow(&LINE, v);
    let way = (bow(&LINE, (v + 0.02).min(1.0)) - bow(&LINE, (v - 0.02).max(0.0))).normalize();
    let up = Vec3::Z.cross(way);
    let up = if up.y < 0.0 { -up } else { up };
    let soft = |x: f32| level(SIZE, x.clamp(0.0, 1.0));
    let size = (soft(v - 0.03) + soft(v) * 2.0 + soft(v + 0.03)) / 4.0;
    let (k, s) = ring(v);
    // Each ring slides over the next: its rear edge stands proud.
    let edge = if k < 5 { 0.075 * s.powi(3) } else { 0.0 };
    let a = u * TAU;
    let below = smooth(0.1, -0.35, a.cos());
    let r = (size * (1.0 - 0.10 * below) + edge) * smooth(0.0, 0.01, v).max(0.3);
    // Back plates lap over belly plates at the side.
    let lap = 0.045 * smooth(-0.44, -0.40, a.cos());
    at + up * a.cos() * (r + lap) + Vec3::Z * a.sin() * (r * 1.05 + lap)
}

fn banded(u: f32, v: f32) -> Vec3 {
    let (k, s) = ring(v);
    let a = u * TAU;
    let n = noise(vec3(a.cos() * 2.0, a.sin() * 2.0, v * 9.0));
    let dark = [0.90, 0.70, 0.60, 0.46, 0.10, -0.2][k] + 0.045 * n - 0.05 * a.cos().max(0.0);
    let mut c = AMBER.lerp(vec3(0.28, 0.080, 0.014), smooth(0.0, 0.8, s));
    c = c.lerp(PITCH, smooth(dark - 0.05, dark + 0.05, s));
    // The rim of a ring is clear horn.
    c = c.lerp(vec3(0.20, 0.080, 0.022), 0.75 * smooth(0.90, 0.985, s));
    c.lerp(vec3(0.16, 0.070, 0.020), 0.6 * smooth(-0.25, -0.6, a.cos()))
}

/// Joints of the left legs from hip to claw, about the middle of the chest.
const LEGS: [[Vec3; 6]; 3] = [
    [
        vec3(0.95, -1.30, 0.70),
        vec3(1.55, -1.85, 1.35),
        vec3(2.85, -1.10, 2.45),
        vec3(3.95, -2.30, 2.65),
        vec3(4.60, -2.95, 2.55),
        vec3(5.35, -3.30, 2.60),
    ],
    [
        vec3(-0.10, -1.55, 0.85),
        vec3(-0.05, -2.05, 1.60),
        vec3(0.35, -1.10, 3.35),
        vec3(0.75, -2.30, 4.75),
        vec3(0.90, -3.10, 5.60),
        vec3(1.10, -3.75, 6.35),
    ],
    [
        vec3(-1.10, -1.45, 0.85),
        vec3(-1.50, -2.00, 1.50),
        vec3(-2.75, -1.25, 2.95),
        vec3(-4.75, -2.55, 4.05),
        vec3(-6.05, -3.75, 4.55),
        vec3(-6.95, -4.55, 5.05),
    ],
];

/// One stiff piece of a leg: thickness along it, how wide, how flat.
fn piece(
    tris: &mut Vec<Tri>,
    [a, b]: [Vec3; 2],
    size: &[[f32; 2]],
    [wide, flat]: [f32; 2],
    bend: f32,
    colour: Vec3,
) {
    let way = (b - a).normalize();
    let side = way.cross(vec3(0.0, 0.25, 1.0)).normalize();
    let out = side.cross(way);
    let long = a.distance(b);
    let at = |u: f32, v: f32| {
        let r = level(size, v) * (1.0 - (2.0 * v - 1.0).abs().powi(24)).max(0.0).sqrt();
        let (s, c) = (u * TAU).sin_cos();
        a + way * long * v + side * (c * r * wide + bend * (v * PI).sin()) + out * s * r * flat
    };
    sheet(tris, LIMB, 40, 60, |u, v| {
        let e = 0.004;
        let n = (at(u + e, v) - at(u - e, v))
            .cross(at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0)))
            .normalize_or(way);
        let mid = a + way * long * v;
        let n = if n.dot(at(u, v) - mid) < 0.0 { -n } else { n };
        let ends = smooth(0.12, 0.0, v).max(smooth(0.90, 1.0, v));
        let mut c = corner(at(u, v), n, colour.lerp(RUST, 0.7 * ends));
        c.uv = vec2(u, v);
        c
    });
}

fn legs(tris: &mut Vec<Tri>, rng: &mut Rng) {
    const THIGH: &[[f32; 2]] = &[
        [0.0, 0.13],
        [0.15, 0.24],
        [0.5, 0.30],
        [0.85, 0.22],
        [1.0, 0.15],
    ];
    const SHIN: &[[f32; 2]] = &[[0.0, 0.12], [0.2, 0.17], [0.7, 0.235], [1.0, 0.19]];
    const BROAD: &[[f32; 2]] = &[
        [0.0, 0.11],
        [0.15, 0.16],
        [0.6, 0.30],
        [0.92, 0.37],
        [1.0, 0.33],
    ];
    const BRUSH: &[[f32; 2]] = &[
        [0.0, 0.25],
        [0.12, 0.34],
        [0.55, 0.34],
        [0.9, 0.25],
        [1.0, 0.18],
    ];
    const BELL: &[[f32; 2]] = &[[0.0, 0.055], [0.5, 0.085], [1.0, 0.125]];
    for (i, leg) in LEGS.iter().enumerate() {
        for s in [1.0f32, -1.0] {
            let own = vec3(0.35 * (rng.next() - 0.5), 0.0, 0.35 * (rng.next() - 0.5));
            let p: Vec<Vec3> = leg
                .iter()
                .enumerate()
                .map(|(k, &p)| (p + own * (k as f32 / 3.0).min(1.0)) * vec3(1.0, 1.0, s))
                .collect();
            let first = tris.len();
            piece(tris, [p[0], p[1]], THIGH, [1.35, 1.25], 0.0, PITCH);
            piece(tris, [p[1], p[2]], THIGH, [1.05, 0.95], 0.06, PITCH);
            let (shin, shape) = if i == 2 {
                (BROAD, [1.25, 0.46])
            } else {
                (SHIN, [1.0, 0.8])
            };
            piece(tris, [p[2], p[3]], shin, shape, 0.05, PITCH * 1.2);
            let (toe, shape) = if i == 2 {
                (BRUSH, [1.15, 0.45])
            } else {
                (SHIN, [0.72, 0.6])
            };
            piece(tris, [p[3], p[4]], toe, shape, 0.0, RUST * 0.45);
            let mut a = p[4];
            let way = p[5] - p[4];
            for k in 0..4 {
                let b = p[4]
                    + way * ((k + 1) as f32 / 4.0)
                    + Vec3::Y * 0.10 * ((k + 1) as f32 * 0.8).sin();
                piece(tris, [a, b], BELL, [1.0, 0.8], 0.0, RUST * 0.8);
                a = b;
            }
            for c in [1.0f32, -1.0] {
                let d = way.normalize();
                let side = d.cross(Vec3::Y).normalize() * c;
                tube(
                    tris,
                    LIMB,
                    &[
                        a,
                        a + d * 0.12 + side * 0.09,
                        a + d * 0.22 + side * 0.15 - Vec3::Y * 0.05,
                        a + d * 0.25 + side * 0.17 - Vec3::Y * 0.16,
                    ],
                    |t| 0.038 * (1.0 - 0.85 * t),
                    10,
                    16,
                );
            }
            // Bristles: a loose coat, long fringes round the basket.
            let last = tris.len();
            for j in first..last {
                let t = tris[j];
                let n = t.c[0].n;
                let area = (t.c[1].p - t.c[0].p).cross(t.c[2].p - t.c[0].p).length();
                let v = t.c[0].uv.y;
                let edge = (t.c[0].uv.x * TAU).cos().abs();
                let wide = i == 2 && t.c[0].p.distance(p[2]) < p[2].distance(p[3]) + 1.3;
                let many = if wide {
                    24.0 + 190.0 * edge.powi(6)
                } else {
                    70.0
                };
                if v <= 0.0 || rng.next() > area * many {
                    continue;
                }
                let d = (p[5] - p[1]).normalize();
                let long = if wide && edge > 0.85 { 0.62 } else { 0.26 } * (0.6 + 0.7 * rng.next());
                hair(
                    tris,
                    t.c[0].p,
                    (n * 0.75 + d * 0.8 + jitter(rng) * 0.4).normalize() * long,
                    d * long * 0.25,
                    0.007,
                    [GOLD * 0.7, STRAW * 0.8],
                    rng,
                );
            }
            if i == 2 {
                load(tris, p[2].lerp(p[3], 0.72), p[3] - p[2], s, rng);
            }
        }
    }
}

fn jitter(rng: &mut Rng) -> Vec3 {
    vec3(rng.next(), rng.next(), rng.next()) - 0.5
}

fn grain(tris: &mut Vec<Tri>, at: Vec3, r: f32, tint: f32) {
    sheet(tris, POLLEN, 8, 5, |u, v| {
        let (a, b) = (u * TAU, v * PI);
        let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
        corner(at + n * r, n, vec3(0.68, 0.285, 0.020) * tint)
    });
}

/// The load of pollen in the basket: thousands of grains stuck together.
fn load(tris: &mut Vec<Tri>, at: Vec3, way: Vec3, side: f32, rng: &mut Rng) {
    let way = way.normalize();
    let out = way.cross(vec3(0.0, 0.25, 1.0)).cross(way).normalize();
    let out = if out.z * side < 0.0 { -out } else { out };
    let up = out.cross(way);
    let at = at + out * 0.22;
    for i in 0..5200 {
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / 5200.0;
        let a = i as f32 * 2.399_963;
        let r = (1.0 - y * y).sqrt();
        let d = vec3(a.cos() * r, y, a.sin() * r);
        let lump = 1.0 + 0.10 * noise(d * 2.3 + side) + 0.05 * noise(d * 6.0) + 0.02 * rng.next();
        let p = at + (way * d.x * 0.72 + up * d.y * 0.50 + out * d.z * 0.44) * lump;
        grain(tris, p, 0.021 + 0.006 * rng.next(), 0.72 + 0.5 * rng.next());
    }
}

/// A plane wing: outline and veins, in millimetres from its root to its tip
/// and from its front edge back.
struct Sail {
    lead: &'static [[f32; 2]],
    trail: &'static [[f32; 2]],
    veins: &'static [(f32, &'static [[f32; 2]])],
    long: f32,
}

const SAILS: [Sail; 2] = [
    Sail {
        lead: &[
            [0.0, 0.0],
            [1.0, -0.05],
            [4.0, -0.15],
            [6.5, -0.05],
            [7.6, 0.16],
            [8.3, 0.46],
            [8.75, 0.84],
            [9.0, 1.35],
        ],
        trail: &[
            [0.0, 0.30],
            [1.2, 0.75],
            [3.0, 1.70],
            [5.0, 2.62],
            [6.2, 2.92],
            [7.2, 2.88],
            [8.0, 2.56],
            [8.65, 2.02],
            [9.0, 1.35],
        ],
        veins: &[
            (
                0.052,
                &[[0.0, 0.03], [1.0, -0.01], [4.0, -0.10], [5.3, -0.08]],
            ),
            (0.050, &[[0.0, 0.13], [2.5, 0.09], [5.0, 0.03]]),
            (0.110, &[[5.15, -0.01], [5.85, 0.00]]),
            (0.034, &[[5.8, -0.05], [7.2, 0.10], [8.35, 0.50]]),
            (
                0.036,
                &[
                    [3.2, 0.10],
                    [3.45, 0.52],
                    [4.4, 0.76],
                    [5.5, 0.64],
                    [7.0, 0.55],
                    [8.0, 0.62],
                    [8.35, 0.50],
                ],
            ),
            (0.034, &[[5.35, 0.05], [5.5, 0.64]]),
            (
                0.036,
                &[
                    [2.95, 0.90],
                    [3.6, 1.05],
                    [4.9, 1.30],
                    [5.9, 1.52],
                    [6.9, 1.34],
                    [7.25, 1.22],
                ],
            ),
            (0.032, &[[3.45, 0.52], [3.6, 1.05]]),
            (0.032, &[[4.4, 0.76], [4.72, 1.27]]),
            (0.032, &[[5.6, 0.64], [5.45, 1.42]]),
            (0.032, &[[7.0, 0.55], [6.85, 1.35]]),
            (
                0.044,
                &[[0.0, 0.20], [1.4, 0.45], [2.6, 0.78], [2.95, 0.90]],
            ),
            (0.032, &[[5.0, 1.32], [4.7, 1.93]]),
            (0.030, &[[6.3, 1.46], [6.32, 1.98], [5.7, 2.20]]),
            (
                0.034,
                &[
                    [2.6, 0.78],
                    [3.1, 1.33],
                    [4.7, 1.93],
                    [5.7, 2.20],
                    [6.1, 2.42],
                ],
            ),
            (0.030, &[[3.1, 1.33], [2.9, 1.52]]),
            (0.038, &[[0.0, 0.27], [1.5, 0.75], [2.9, 1.52], [3.7, 1.98]]),
        ],
        long: 9.0,
    },
    Sail {
        lead: &[
            [0.0, 0.0],
            [2.0, -0.10],
            [3.5, -0.02],
            [5.0, 0.36],
            [5.8, 0.72],
            [6.3, 1.20],
        ],
        trail: &[
            [0.0, 0.30],
            [1.0, 0.95],
            [2.2, 1.62],
            [3.4, 1.92],
            [4.6, 1.92],
            [5.6, 1.68],
            [6.3, 1.20],
        ],
        veins: &[
            (
                0.042,
                &[[0.0, 0.05], [2.0, -0.02], [3.3, 0.06], [5.0, 0.52]],
            ),
            (0.034, &[[0.0, 0.15], [1.8, 0.45], [2.9, 0.75], [4.7, 1.14]]),
            (0.028, &[[2.7, 0.01], [2.9, 0.75]]),
            (0.032, &[[0.0, 0.25], [1.5, 0.86], [2.7, 1.38]]),
            (0.026, &[[1.8, 0.45], [1.5, 0.86]]),
        ],
        long: 6.3,
    },
];

impl Sail {
    /// How far to the nearest vein's middle, in its half widths, and in
    /// millimetres to its rim.
    fn vein(&self, p: Vec2) -> (f32, f32) {
        let mut best = (f32::MAX, f32::MAX);
        for (wide, line) in self.veins {
            for w in line.windows(2) {
                let (a, b) = (Vec2::from(w[0]), Vec2::from(w[1]));
                let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                let d = p.distance(a + (b - a) * t);
                best = (best.0.min(d / wide), best.1.min(d - wide));
            }
        }
        best
    }
    fn height(&self, p: Vec2) -> f32 {
        let t = p.x / self.long;
        // Pleats from the root, a slight sag, crinkles between the veins.
        0.10 * (p.y * 3.4 - 0.5).sin() * smooth(0.05, 0.4, t)
            + 0.05 * noise(vec3(p.x * 0.9, p.y * 1.3, 2.0))
            + 0.014 * noise(vec3(p.x * 3.5, p.y * 5.0, 4.0))
            - 0.25 * t * t
            + 0.030 * smooth(1.6, 0.0, self.vein(p).0)
    }
}

struct Hinge {
    at: Vec3,
    turn: Mat3,
}

fn hinges() -> [Hinge; 4] {
    let one = |at: Vec3, way: Vec3, back: Vec3, s: f32| {
        let side = vec3(1.0, 1.0, s);
        let way = (way * side).normalize();
        let back = back * side;
        let back = (back - way * back.dot(way)).normalize();
        Hinge {
            at: at * side,
            turn: Mat3::from_cols(way, back, way.cross(back) * -s),
        }
    };
    let front = (
        vec3(0.42, 1.08, 1.80),
        vec3(-0.905, 0.085, 0.420),
        vec3(-0.30, 0.52, -0.78),
    );
    let hind = (
        vec3(-0.45, 0.86, 1.72),
        vec3(-0.93, 0.030, 0.36),
        vec3(-0.30, 0.46, -0.80),
    );
    [
        one(front.0, front.1, front.2, 1.0),
        one(front.0, front.1 + vec3(0.0, 0.05, 0.12), front.2, -1.0),
        one(hind.0, hind.1, hind.2, 1.0),
        one(hind.0, hind.1 + vec3(0.0, 0.03, 0.10), hind.2, -1.0),
    ]
}

pub struct Bee {
    pub tris: Vec<Tri>,
    at: Vec3,
    turn: Quat,
}

impl Bee {
    pub fn new(cell: f32, at: Vec3, turn: Quat, rng: &mut Rng) -> Self {
        let mut tris = Vec::new();
        let skin = nets(vec3(1.3, -3.4, -2.1), vec3(4.4, 1.5, 2.1), cell, &head);
        for t in &skin.tris {
            let c = t.map(|i| {
                let q = face(skin.p[i]);
                let low = smooth(-1.15, -1.45, q.y);
                corner(skin.p[i], skin.n[i], PITCH.lerp(RUST, 0.8 * low))
            });
            tris.push(Tri { c, kind: SHELL });
        }
        let skull = tris.len();
        let skin = nets(vec3(-3.0, -2.3, -2.3), vec3(3.0, 2.3, 2.3), cell, &chest);
        for t in &skin.tris {
            let c = t.map(|i| {
                let p = skin.p[i];
                let cap = smooth(0.36, 0.20, (both(p) - vec3(0.55, 0.94, 1.78)).length());
                corner(p, skin.n[i], PITCH.lerp(RUST * 0.6, cap))
            });
            tris.push(Tri { c, kind: SHELL });
        }
        let trunk = tris.len();
        sheet(&mut tris, REAR, 420, 620, |u, v| {
            let e = 0.0014;
            let n = (rear(u + e, v) - rear(u - e, v))
                .cross(rear(u, (v + e).min(1.0)) - rear(u, (v - e).max(0.0)))
                .normalize_or(Vec3::NEG_X);
            let n = if n.dot(rear(u, v) - rear(u + 0.5, v)) < 0.0 {
                -n
            } else {
                n
            };
            let mut c = corner(rear(u, v), n, banded(u, v));
            c.uv = vec2(u, v);
            c
        });
        let end = tris.len();
        coat(&mut tris, [skull, trunk, end], rng);
        mouth(&mut tris);
        legs(&mut tris, rng);
        for (i, h) in hinges().iter().enumerate() {
            let sail = &SAILS[i / 2];
            let put = |p: Vec2| h.at + h.turn * vec3(p.x, p.y, sail.height(p));
            sheet(&mut tris, WING + i as u16, 620, 220, |u, v| {
                let p = trail(sail.lead, u).lerp(trail(sail.trail, u), v);
                let e = 0.012;
                let n = (put(p + Vec2::X * e) - put(p - Vec2::X * e))
                    .cross(put(p + Vec2::Y * e) - put(p - Vec2::Y * e))
                    .normalize();
                let mut c = corner(put(p), n, Vec3::ZERO);
                c.uv = p;
                c
            });
        }
        // Pollen caught in the coat.
        for _ in 0..420 {
            let d = jitter(rng).normalize_or(Vec3::Y);
            let p = d * vec3(2.4, 2.25, 2.3) * (0.93 + 0.12 * rng.next());
            grain(
                &mut tris,
                p,
                0.020 + 0.008 * rng.next(),
                1.0 + 0.3 * rng.next(),
            );
        }
        for t in &mut tris {
            for c in &mut t.c {
                c.p = at + turn * c.p;
                c.n = turn * c.n;
            }
        }
        Self { tris, at, turn }
    }

    pub fn put(&self, p: Vec3) -> Vec3 {
        self.at + self.turn * p
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| Matter {
            colour,
            through: Vec3::ZERO,
            rough,
            gloss,
            n,
            film: Vec2::ZERO,
        };
        let near = smooth(0.030, 0.006, fine);
        Some(match kind {
            SHELL => {
                // Horn, pitted where the hairs stand.
                let q = c.p * 13.0;
                let pits = smooth(0.35, 0.75, noise(q * 1.4)) * near;
                let tilt = flow(q) * 0.16 * near + flow(q * 3.7) * 0.07 * near;
                plain(
                    c.colour * (1.0 - 0.5 * pits),
                    0.28,
                    0.045,
                    (c.n + tilt).normalize(),
                )
            }
            REAR => {
                // Fine cross lines, as on a finger tip.
                let (u, v) = (c.uv.x * TAU * 1.9, c.uv.y * 7.0);
                let line = noise(vec3(u * 9.0, v * 46.0, 1.0));
                let tilt = flow(vec3(u * 9.0, v * 46.0, 3.0)) * 0.12 * near;
                plain(
                    c.colour * (1.0 + 0.12 * line * near),
                    0.26,
                    0.045,
                    (c.n + tilt).normalize(),
                )
            }
            LIMB => {
                let tilt = flow(c.p * 24.0) * 0.12 * near;
                plain(c.colour, 0.24, 0.048, (c.n + tilt).normalize())
            }
            EYE => {
                // Six thousand and more small lenses in a honeycomb.
                let p = c.uv * vec2(1.0, 1.1547) * 46.0;
                let hex = |p: Vec2| {
                    let row = p.y.round();
                    let odd = 0.5 * (row.rem_euclid(2.0));
                    let mid = vec2((p.x - odd).round() + odd, row);
                    p - mid
                };
                let (a, b) = (hex(p), hex(p + vec2(0.5, 1.0)));
                let d = if a.length() < b.length() { a } else { b };
                let clear = smooth(0.024, 0.008, fine);
                let x = c.n.cross(Vec3::Y).normalize_or(Vec3::X);
                let y = c.n.cross(x);
                let rim = smooth(0.38, 0.50, d.length()) * clear;
                let n = (c.n + (x * d.x + y * d.y) * 0.75 * clear).normalize();
                plain(
                    vec3(0.0085, 0.0050, 0.0045) * (1.0 - 0.6 * rim),
                    0.10,
                    0.050,
                    n,
                )
            }
            POLLEN => Matter {
                through: c.colour * 0.35,
                ..plain(c.colour, 0.6, 0.030, c.n)
            },
            DROP => plain(PITCH * 0.6, 0.03, 0.050, c.n),
            _ => {
                let i = usize::from(kind - WING);
                let sail = &SAILS[i / 2];
                let (_, rim) = sail.vein(c.uv);
                let edge = smooth(0.05, 0.02, c.uv.y - level(sail.lead, c.uv.x));
                let vein = smooth(0.010, -0.010, rim).max(edge);
                // Clear between the veins: most light passes, some is thrown
                // back by both faces and shows colours of thin films.
                let salt = c.p * 9973.0;
                let luck =
                    (salt.x.sin() * 43758.547 + salt.y.sin() * 22578.146 + salt.z.sin() * 19642.35)
                        .rem_euclid(1.0);
                let speck = noise(vec3(c.uv.x * 34.0, c.uv.y * 34.0, 0.0));
                let bristle = smooth(0.62, 0.80, speck) * near;
                let solid = 0.26 + 0.74 * vein.max(0.6 * bristle);
                if luck > solid {
                    return None;
                }
                let thick = 470.0
                    + 90.0 * noise(vec3(c.uv.x * 1.1, c.uv.y * 1.9, 9.0))
                    + 40.0 * noise(vec3(c.uv.x * 4.0, c.uv.y * 5.0, 5.0));
                let clear = 1.0 - vein;
                let tilt = flow(vec3(c.uv.x, c.uv.y, 0.0) * 9.0) * 0.05;
                Matter {
                    colour: vec3(0.105, 0.060, 0.028).lerp(vec3(0.060, 0.022, 0.009), vein),
                    through: vec3(0.34, 0.25, 0.15) * clear + RUST * 0.5 * vein,
                    rough: 0.16 + 0.14 * vein,
                    gloss: 0.045 + 0.10 * clear,
                    n: (c.n + tilt).normalize(),
                    film: vec2(thick, 0.12 * clear),
                }
            }
        })
    }
}

/// Branched hairs over head, chest and hind body.
fn coat(tris: &mut Vec<Tri>, [skull, trunk, end]: [usize; 3], rng: &mut Rng) {
    for i in 0..end {
        let t = tris[i];
        let area = (t.c[1].p - t.c[0].p).cross(t.c[2].p - t.c[0].p).length() * 0.5;
        let (p, n) = (t.c[0].p, t.c[0].n);
        let (many, long, half, lie, colour, barbs) = if i < skull {
            let q = face(p);
            // Bare where the great eyes are; thick on the crown.
            if q.z.abs() > 1.30 && q.y > -0.95 && q.y < 1.15 {
                continue;
            }
            let crown = smooth(0.2, 0.9, q.y);
            let c = STRAW.lerp(vec3(0.16, 0.095, 0.045), crown);
            let many = 170.0 * (1.0 - 0.6 * smooth(-0.6, -1.2, q.y));
            (many, 0.30 + 0.32 * crown, 0.0085, Vec3::Y * 0.3, c, 6)
        } else if i < trunk {
            // The middle of the back is worn, the sides are deep in fur.
            let worn = smooth(1.35, 0.55, vec2(p.x - 0.15, p.z).length()) * smooth(0.9, 1.5, p.y);
            let side = smooth(0.8, -0.8, p.y);
            let c = GOLD
                .lerp(STRAW, side)
                .lerp(vec3(0.24, 0.13, 0.050), 0.7 * worn);
            let many = 300.0 - 90.0 * worn;
            (many, 0.64 - 0.33 * worn, 0.0085, Vec3::NEG_X * 0.35, c, 9)
        } else {
            let (k, s) = ring(t.c[0].uv.y);
            let first = k == 0;
            // Pale felt at the front of the later rings, short bristles behind.
            let felt = if (2..5).contains(&k) {
                smooth(0.42, 0.16, s)
            } else {
                0.0
            };
            let c = GOLD.lerp(STRAW, felt).lerp(GOLD * 0.7, 0.3);
            let many = if first { 120.0 } else { 62.0 + 240.0 * felt };
            let long = if first { 0.62 } else { 0.20 + 0.07 * felt };
            (
                many,
                long,
                0.0075,
                vec3(-1.6, -0.9, 0.0),
                c,
                if first { 7 } else { 3 },
            )
        };
        for _ in 0..(area * many + rng.next()) as usize {
            let k = [rng.next(), rng.next(), rng.next()];
            let sum: f32 = k.iter().sum();
            let root = (0..3).map(|j| t.c[j].p * (k[j] / sum)).sum::<Vec3>();
            let long = long * (0.55 + 0.75 * rng.next());
            let clump = flow(root * 2.6) * 0.45;
            let way = (n * 0.85 + lie + clump + jitter(rng) * 0.55).normalize() * long;
            let bend = (jitter(rng) * 0.35 + lie * 0.20) * long;
            let shade = 0.7 + 0.6 * rng.next();
            let two = [colour * 0.72 * shade, colour * 1.12 * shade];
            hair(tris, root, way, bend, half, two, rng);
            // Side barbs, which make it hold pollen.
            for b in 0..barbs {
                let f = 0.22 + 0.72 * b as f32 / barbs as f32;
                let at = root + way * f + bend * f * f;
                let d = (way.normalize() * 0.9 + jitter(rng) * 2.2).normalize();
                let side = d.cross(n).normalize_or(Vec3::X) * half * 0.42;
                let e = at + d * long * 0.13 * (1.2 - f);
                tris.push(Tri {
                    c: [at - side, at + side, e]
                        .map(|p| corner(p, d.cross(side).normalize_or(n), two[1])),
                    kind: FUR,
                });
            }
        }
    }
}

/// Eyes, feelers, jaws and tongue.
fn mouth(tris: &mut Vec<Tri>) {
    let out = |q: Vec3| FACE + turned() * q;
    for s in [1.0f32, -1.0] {
        let side = vec3(1.0, 1.0, s);
        let ball = |a: f32, b: f32| {
            let n = vec3(b.sin() * a.sin(), b.cos(), b.sin() * a.cos());
            let p = n * vec3(0.60, 1.20, 0.46);
            // Taller behind, drawn in below.
            let lean = vec3(-0.10 * p.y, 0.0, -0.16 * p.y.max(0.0).powi(2));
            vec3(-0.06, 0.12, 1.36) + p + lean + vec3(0.0, 0.0, 0.10 * (-p.y).max(0.0))
        };
        sheet(tris, EYE, 160, 160, |u, v| {
            let (a, b) = ((u - 0.5) * PI * 1.15, 0.02 + v * (PI - 0.04));
            let e = 0.004;
            let n = (ball(a + e, b) - ball(a - e, b))
                .cross(ball(a, b + e) - ball(a, b - e))
                .normalize();
            let n = if n.z < 0.0 { -n } else { n };
            let mut c = corner(out(ball(a, b) * side), turned() * (n * side), Vec3::ZERO);
            c.uv = vec2(a * b.sin() * 0.55, b * 1.05);
            c
        });
        // Scape, then ten short joints.
        let elbow = vec3(1.55, 1.12, 0.92);
        let line = [vec3(0.76, 0.12, 0.27), vec3(1.05, 0.62, 0.50), elbow];
        tube(
            tris,
            LIMB,
            &line.map(|q| out(q * side)),
            |t| 0.066 + 0.024 * (t * PI).sin() - 0.04 * smooth(0.93, 1.0, t),
            18,
            40,
        );
        let line = [
            elbow,
            vec3(1.95, 0.98, 1.10),
            vec3(2.45, 0.48, 1.28),
            vec3(2.80, -0.22, 1.36),
            vec3(2.95, -0.98, 1.34),
        ];
        tube(
            tris,
            LIMB,
            &line.map(|q| out(q * side)),
            |t| {
                let joint = (t * 10.0).fract();
                let size = 0.055 + 0.036 * smooth(0.0, 0.25, t);
                size * (1.0 - 0.35 * (2.0 * joint - 1.0).abs().powi(8))
                    * (1.0 - smooth(0.95, 1.0, t)).max(0.05).sqrt()
            },
            22,
            260,
        );
        let jaw = [
            vec3(0.20, -1.40, 0.74),
            vec3(0.42, -1.66, 0.62),
            vec3(0.56, -1.92, 0.34),
            vec3(0.58, -2.02, 0.08),
        ];
        tube(
            tris,
            LIMB,
            &jaw.map(|q| out(q * side)),
            |t| 0.21 - 0.06 * (t * PI).sin() - 0.09 * smooth(0.8, 1.0, t),
            20,
            40,
        );
    }
    for q in [
        vec3(0.42, 1.32, 0.0),
        vec3(0.22, 1.48, 0.27),
        vec3(0.22, 1.48, -0.27),
    ] {
        sheet(tris, DROP, 20, 14, |u, v| {
            let (a, b) = (u * TAU, v * PI);
            let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
            corner(out(q) + n * 0.125, n, Vec3::ZERO)
        });
    }
    let tongue = [
        vec3(0.05, -1.45, 0.0),
        vec3(0.22, -2.10, 0.0),
        vec3(0.50, -2.80, 0.03),
        vec3(0.92, -3.55, 0.05),
    ];
    tube(
        tris,
        LIMB,
        &tongue.map(out),
        |t| 0.19 * (1.0 - t).powf(0.6) + 0.035,
        18,
        60,
    );
}
