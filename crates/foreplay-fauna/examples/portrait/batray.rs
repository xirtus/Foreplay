//! A bat ray gliding over sand, wings on their way up. Its outline is measured
//! on photographs from above (iNaturalist, CC0). One unit is the width of its
//! disc; its head points along -x.

use crate::garibaldi::{noise, ripple};
use crate::leopard::{GRASS, SAND, bottom, ground, level};
use crate::macaw::tube;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::shape::{both, cut, egg, join, limb, nets, slope};
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 1;
const TAIL: u16 = 2;
const SPINE: u16 = 3;
const EYE: u16 = 7;

/// Front and rear edge of the disc, by the way out from its middle.
const LEAD: &[[f32; 2]] = &[
    [0.0, 0.070],
    [0.06, 0.092],
    [0.10, 0.120],
    [0.16, 0.146],
    [0.25, 0.196],
    [0.35, 0.262],
    [0.43, 0.326],
    [0.47, 0.366],
    [0.492, 0.402],
    [0.50, 0.440],
];
const TRAIL: &[[f32; 2]] = &[
    [0.0, 0.560],
    [0.05, 0.548],
    [0.10, 0.520],
    [0.16, 0.480],
    [0.25, 0.436],
    [0.35, 0.418],
    [0.43, 0.424],
    [0.47, 0.436],
    [0.492, 0.446],
    [0.50, 0.448],
];

const LOOK: Vec3 = vec3(0.092, 0.019, 0.0835);
const BALL: f32 = 0.0125;

/// Height of the wings on the stroke: tips high, rear edge trailing after.
fn stroke(x: f32, s: f32) -> f32 {
    let s2 = s * s;
    0.98 * s2 - 0.80 * s2 * s2 - 1.05 * s2 * (x - 0.33)
        + 0.010 * (s * 26.0 - x * 9.0).sin() * smooth(0.16, 0.40, s) * smooth(0.25, 0.44, x)
}

fn wing(m: Vec3) -> f32 {
    let s = m.z.min(0.5);
    let (a, b) = (level(LEAD, s), level(TRAIL, s));
    let q = (m.y - stroke(m.x, s)).abs();
    let u = ((m.x - a) / (b - a).max(0.004)).clamp(0.0, 1.0);
    let thick = 0.030 * (1.0 - s / 0.5).max(0.0).powf(0.85) + 0.0035;
    let h = (thick * 1.75 * u.sqrt() * (1.0 - u).powf(0.75)).max(0.0026);
    let out = (a - m.x).max(m.x - b).max(m.z - 0.5);
    // Along a steep wing the way through is shorter than the way up.
    let steep = 1.0 / (1.0 + (1.9 * s).powi(2)).sqrt();
    if out > 0.0 {
        0.8 * vec2(out, (q - 0.0022).max(0.0) * steep).length()
    } else {
        0.85 * (q - h) * steep
    }
}

fn far(p: Vec3) -> f32 {
    let m = both(p);
    let mut d = wing(m);
    d = join(
        d,
        egg(m - vec3(0.315, 0.010, 0.0), vec3(0.245, 0.046, 0.090)),
        0.075,
    );
    let mut head = egg(m - vec3(0.118, 0.013, 0.0), vec3(0.108, 0.043, 0.080));
    // A blunt snout with a soft lip under it.
    head = join(
        head,
        egg(m - vec3(0.046, -0.010, 0.0), vec3(0.044, 0.021, 0.064)),
        0.030,
    );
    head = join(
        head,
        egg(m - vec3(0.100, 0.018, 0.070), vec3(0.036, 0.021, 0.020)),
        0.022,
    );
    d = join(d, head, 0.026);
    // The big breathing hole behind the eye.
    d = cut(
        d,
        limb(
            m,
            vec3(0.128, 0.020, 0.088),
            vec3(0.158, 0.027, 0.080),
            0.0095,
            0.0070,
        ),
        0.010,
    );
    d = cut(d, egg(m - LOOK, Vec3::splat(BALL * 1.02)), 0.006);
    // Shoulders of muscle along the back.
    d = join(
        d,
        limb(
            m,
            vec3(0.22, 0.034, 0.055),
            vec3(0.44, 0.018, 0.045),
            0.018,
            0.010,
        ),
        0.05,
    );
    // Belly fins, the root of the tail and the little fin on it.
    d = join(
        d,
        egg(m - vec3(0.575, -0.004, 0.052), vec3(0.058, 0.0055, 0.036)),
        0.016,
    );
    d = join(
        d,
        limb(
            p,
            vec3(0.50, 0.006, 0.0),
            vec3(0.68, 0.010, 0.0),
            0.022,
            0.0085,
        ),
        0.03,
    );
    let lean = vec3(m.x - 0.612 - 0.7 * (m.y - 0.02), m.y - 0.024, m.z);
    join(d, egg(lean, vec3(0.022, 0.024, 0.0045)), 0.008)
}

pub struct Batray {
    pub tris: Vec<Tri>,
}

impl Batray {
    pub fn new(cell: f32, rng: &mut Rng) -> Self {
        let mut tris = Vec::new();
        let skin = nets(
            vec3(-0.02, -0.07, -0.52),
            vec3(0.72, 0.27, 0.52),
            cell,
            &far,
        );
        let own: Vec<Corner> = skin
            .p
            .iter()
            .map(|&p| {
                let m = both(p);
                let n = slope(&far, p, cell * 0.8);
                // Dark above, white below, with a sharp border.
                let mid = stroke(m.x, m.z.min(0.5)) - 0.012 * smooth(0.16, 0.06, m.z);
                let under = smooth(
                    0.004,
                    -0.004,
                    m.y - mid + 0.0015 * noise(vec2(m.x, p.z) * 60.0),
                );
                let q = vec2(p.x, p.z);
                let blot = noise(q * 9.0) + 0.6 * noise(q * 23.0) + 0.4 * noise(q * 61.0);
                let mut c = vec3(0.046, 0.037, 0.027) * (1.0 + 0.26 * blot);
                // Paler flecks and the scratches of a long life.
                c = c.lerp(
                    vec3(0.115, 0.098, 0.072),
                    0.45 * smooth(0.55, 1.1, noise(q * 140.0) + 0.5 * noise(q * 47.0)),
                );
                c = c.lerp(
                    vec3(0.20, 0.165, 0.13),
                    0.45 * smooth(0.020, 0.0, m.x - level(LEAD, m.z.min(0.5)))
                        * smooth(0.12, 0.2, m.z),
                );
                c = c.lerp(vec3(0.62, 0.575, 0.53) * (1.0 + 0.06 * blot), under);
                let hole = limb(
                    m,
                    vec3(0.128, 0.020, 0.088),
                    vec3(0.158, 0.027, 0.080),
                    0.0080,
                    0.0058,
                );
                c = c.lerp(vec3(0.022, 0.014, 0.012), smooth(0.003, -0.001, hole));
                corner(p, n, c)
            })
            .collect();
        for t in &skin.tris {
            tris.push(Tri {
                c: t.map(|i| own[i]),
                kind: SKIN,
            });
        }
        // The whip, twice as long as the body, and the sting on its root.
        let whip: Vec<Vec3> = (0..=24)
            .map(|i| {
                let t = i as f32 / 24.0;
                vec3(
                    0.655 + 0.98 * t,
                    0.010 + 0.05 * t * t,
                    0.055 * t * (t * 5.2).sin(),
                )
            })
            .collect();
        tube(
            &mut tris,
            TAIL,
            &whip,
            |t| 0.0092 * (1.0 - t).powf(0.75) + 0.0011,
            20,
            500,
        );
        tube(
            &mut tris,
            SPINE,
            &[
                vec3(0.650, 0.016, 0.0),
                vec3(0.690, 0.022, 0.001),
                vec3(0.735, 0.022, 0.002),
            ],
            |t| 0.0034 * (1.0 - t) + 0.0003,
            10,
            50,
        );
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let at = LOOK * vec3(1.0, 1.0, side);
            sheet(&mut tris, EYE + 16 * i as u16, 60, 40, |u, v| {
                let d = vec3(
                    (u * TAU).cos() * (v * PI).sin(),
                    (v * PI).cos(),
                    (u * TAU).sin() * (v * PI).sin(),
                );
                corner(at + d * BALL, d, d)
            });
        }
        bottom(&mut tris, rng);
        Self { tris }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let make = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through: Vec3::ZERO,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        let net = 0.62 + 0.85 * ripple(c.p * 2.2) * smooth(-0.1, 0.8, c.n.y);
        match kind {
            SAND | GRASS => ground(kind, c, fine),
            SKIN | TAIL => {
                let q = vec2(c.p.x + 0.5 * c.p.y, c.p.z + 0.86 * c.p.y) * 420.0;
                let near = smooth(0.0016, 0.0003, fine);
                let g = vec3(noise(q), noise(q + 9.0), noise(q + 23.0)) * (0.05 + 0.08 * near);
                let colour = if kind == TAIL {
                    vec3(0.042, 0.034, 0.025)
                } else {
                    c.colour
                };
                make(
                    colour * net * (1.0 + 0.10 * near * noise(q * 0.7)),
                    0.34,
                    0.045,
                    (c.n + g).normalize(),
                )
            }
            SPINE => make(vec3(0.42, 0.36, 0.28), 0.5, 0.03, c.n),
            _ => {
                let d = c.colour;
                let q = vec2(d.x, d.y - 0.10);
                let slit = vec2(q.x / 0.50, (q.y + 0.18 * q.x * q.x) / 0.17).length();
                let gold = vec3(0.16, 0.125, 0.060) * (0.8 + 0.4 * noise(q * 14.0));
                let colour = gold
                    .lerp(Vec3::splat(0.005), smooth(1.12, 0.92, slit))
                    .lerp(vec3(0.022, 0.018, 0.013), smooth(0.66, 0.80, q.length()));
                make(colour, 0.06, 0.040, c.n)
            }
        }
    }
}
