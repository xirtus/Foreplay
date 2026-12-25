//! What a spider carries inside its shell, opened from above. After Foelix,
//! Biology of Spiders: the brain about the gullet with a nerve to every leg,
//! the sucking stomach whose blind pouches reach into the hips, venom glands,
//! a tube of a heart under the back, the gut's brown gland, book lungs, and
//! silk glands that lead to the spinnerets. The gland is taken away on the
//! right, to show what lies below.

use crate::hummingbird_inside::{Clay, MEAT, SOFT};
use bevy_math::{Vec3, vec3};
use foreplay_fauna::spider::{BELLY, JAW, Plan, leg};
use std::f32::consts::{PI, TAU};

const FLESH: Vec3 = Vec3::new(0.46, 0.215, 0.165);
const PALE: Vec3 = Vec3::new(0.60, 0.42, 0.33);
const NERVE: Vec3 = Vec3::new(0.80, 0.74, 0.56);
const HEART: Vec3 = Vec3::new(0.52, 0.27, 0.24);
/// Its blood carries copper, and is blue.
const BLOOD: Vec3 = Vec3::new(0.20, 0.36, 0.46);
const GUT: Vec3 = Vec3::new(0.44, 0.27, 0.12);
const GLAND: Vec3 = Vec3::new(0.27, 0.145, 0.060);
const SILK: Vec3 = Vec3::new(0.76, 0.62, 0.34);
const VENOM: Vec3 = Vec3::new(0.70, 0.66, 0.42);
const CHALK: Vec3 = Vec3::new(0.78, 0.76, 0.70);

/// A row of a table of the plan, between its rows.
fn at(rows: &[[f32; 5]], z: f32) -> [f32; 4] {
    for w in rows.windows(2) {
        let (a, b) = (w[0], w[1]);
        if (z - a[0]) * (z - b[0]) <= 0.0 && a[0] != b[0] {
            let t = (z - a[0]) / (b[0] - a[0]);
            return [1, 2, 3, 4].map(|i| a[i] + (b[i] - a[i]) * t);
        }
    }
    [0.0, 0.0, 0.0, 0.0]
}

pub fn build(c: &mut Clay, plan: &Plan, put: &dyn Fn(usize, Vec3) -> Vec3) {
    fore(c, plan, put);
    hind(c, plan, put);
    legs(c, plan, put);
}

fn fore(c: &mut Clay, plan: &Plan, put: &dyn Fn(usize, Vec3) -> Vec3) {
    let rows = plan.shell;
    let big = rows.iter().map(|r| r[1]).fold(0.0, f32::max);
    let (back, front) = (rows[0][0], rows[rows.len() - 1][0]);
    let deep = at(rows, 0.0)[2];
    let mygale = plan.name == "tarantula";
    let p = |x: f32, y: f32, z: f32| put(0, vec3(x, y, z));
    let o = p(0.0, 0.0, 0.0);
    let axes =
        |x: f32, y: f32, z: f32| [p(x, 0.0, 0.0) - o, p(0.0, y, 0.0) - o, p(0.0, 0.0, z) - o];
    // The brain: a star below, two lobes above in front.
    let mid = 0.10 * front;
    c.egg(
        SOFT,
        NERVE,
        p(0.0, -0.45 * deep, mid - 0.10 * big),
        axes(0.34 * big, 0.26 * deep, 0.50 * big),
        0.05,
    );
    for side in [1.0f32, -1.0] {
        c.egg(
            SOFT,
            NERVE * 1.05,
            p(side * 0.15 * big, 0.10 * deep, mid + 0.36 * big),
            axes(0.19 * big, 0.26 * deep, 0.23 * big),
            0.04,
        );
        for (n, e) in plan.eyes.iter().enumerate() {
            let s = 0.018 + 0.010 * (n == 0) as u8 as f32;
            c.rod(
                SOFT,
                NERVE,
                &[
                    p(side * 0.13 * big, 0.16 * deep, mid + 0.50 * big),
                    p(
                        side * e.at[0] * 0.55,
                        0.5 * e.at[1],
                        0.5 * (mid + 0.5 * big + e.at[2]),
                    ),
                    p(side * e.at[0] * 0.95, 0.88 * e.at[1], e.at[2] - 0.05 * big),
                ],
                |_| s * big,
            );
        }
        // A nerve, a pouch of the gut, and muscles to every hip.
        for (n, l) in plan.legs.iter().enumerate() {
            let [x, y, z] = l.root;
            let hip = |f: f32, up: f32, dz: f32| {
                p(side * x * f, y * f + up, mid * (1.0 - f) + (z + dz) * f)
            };
            c.rod(
                SOFT,
                NERVE,
                &[
                    p(
                        side * 0.20 * big,
                        -0.45 * deep,
                        mid + (0.25 - 0.22 * n as f32) * big,
                    ),
                    hip(0.60, -0.10 * deep, 0.0),
                    hip(1.05, 0.0, 0.0),
                ],
                |t| big * (0.050 - 0.018 * t),
            );
            c.rod(
                SOFT,
                GUT,
                &[
                    p(
                        side * 0.30 * big,
                        0.05 * deep,
                        mid + (0.02 - 0.20 * n as f32) * big,
                    ),
                    hip(0.55, 0.42 * deep, 0.10 * big),
                    hip(0.86, 0.30 * deep, 0.10 * big),
                    hip(1.02, 0.10 * deep, 0.08 * big),
                ],
                |t| big * 0.070 * (1.0 + 0.16 * (t * 33.0).sin()) * (1.0 - t.powi(12)).max(0.05),
            );
            for m in [-1.0f32, 0.0, 1.0] {
                c.meat(
                    FLESH.lerp(PALE, 0.25 + 0.2 * m),
                    &[
                        hip(0.52, 0.10 * deep, 0.16 * big * m),
                        hip(0.80, -0.02 * deep + 0.05 * big, 0.13 * big * m),
                        hip(1.08, -0.05 * deep, 0.10 * big * m),
                    ],
                    0.085 * big,
                );
            }
        }
        // Venom: in the jaws of a tarantula, behind them in the others.
        let i = usize::from(side < 0.0);
        let size = plan.jaw.2;
        let j = |x: f32, y: f32, z: f32| put(JAW + i, vec3(x * side, y, z));
        if mygale {
            let way = [
                j(0.05 * size.wide, 0.45 * size.high, 0.02 * size.long),
                j(0.10 * size.wide, 0.62 * size.high, 0.32 * size.long),
                j(0.05 * size.wide, 0.52 * size.high, 0.62 * size.long),
                j(0.0, 0.10 * size.high, 0.88 * size.long),
            ];
            c.rod(SOFT, VENOM, &way, |t| {
                size.wide
                    * (0.30 * (1.0 - t * 0.35) * (t * 9.0).min(1.0))
                    * if t > 0.72 { 0.30 } else { 1.0 }
            });
        } else {
            let way = [
                p(side * 0.42 * big, 0.38 * deep, mid - 0.18 * big),
                p(side * 0.40 * big, 0.55 * deep, mid + 0.28 * big),
                p(side * 0.28 * big, 0.45 * deep, 0.74 * front),
                j(0.0, 0.1 * size.high, 0.15 * size.long),
            ];
            c.rod(SOFT, VENOM, &way, |t| {
                let r = 0.135 * big;
                if t < 0.55 {
                    r * (t * 12.0).min(1.0) * (1.0 + 0.05 * (t * 120.0).sin())
                } else {
                    r * (0.30 + 0.70 * ((0.68 - t) / 0.13).clamp(0.0, 1.0))
                }
            });
        }
        // The jaw's own muscles.
        for m in 0..4 {
            let a = m as f32 / 3.0;
            c.meat(
                FLESH,
                &[
                    p(
                        side * (0.10 + 0.32 * a) * big,
                        0.62 * deep,
                        front * (0.44 + 0.05 * a),
                    ),
                    p(side * (0.12 + 0.26 * a) * big, 0.42 * deep, front * 0.70),
                    j((a - 0.5) * size.wide, 0.35 * size.high, 0.12 * size.long),
                ],
                0.065 * big,
            );
        }
    }
    // The sucking stomach, and the muscles that pull it open.
    let sz = 0.42 * back;
    c.egg(
        SOFT,
        GUT * 1.15,
        p(0.0, -0.02 * deep, sz),
        axes(0.24 * big, 0.36 * deep, 0.24 * big),
        0.06,
    );
    for i in 0..10 {
        let a = (i as f32 + 0.5) / 10.0 * TAU;
        let r = |f: f32, y: f32| p(a.sin() * f * big, y * deep, sz + a.cos() * f * big);
        c.meat(
            FLESH.lerp(PALE, 0.3),
            &[r(0.20, 0.08), r(0.33, 0.30), r(0.42, 0.52)],
            0.050 * big,
        );
    }
    // Gullet and gut run along the middle, the great vessel over them.
    c.rod(
        SOFT,
        GUT,
        &[
            p(0.0, -0.1 * deep, sz),
            p(0.0, -0.1 * deep, 0.8 * back),
            put(BELLY, vec3(0.0, 0.0, -0.1 * big)),
        ],
        |_| 0.075 * big,
    );
    c.rod(
        SOFT,
        BLOOD,
        &[
            put(BELLY, vec3(0.0, 0.10 * big, 0.0)),
            p(0.0, 0.20 * deep, 0.72 * back),
            p(0.0, 0.52 * deep, sz),
            p(0.0, 0.42 * deep, mid - 0.05 * big),
        ],
        |_| 0.050 * big,
    );
    for side in [1.0f32, -1.0] {
        c.rod(
            SOFT,
            BLOOD,
            &[
                p(0.0, 0.42 * deep, mid - 0.05 * big),
                p(side * 0.22 * big, 0.36 * deep, mid + 0.12 * big),
                p(side * 0.26 * big, 0.25 * deep, 0.70 * front),
            ],
            |t| big * (0.040 - 0.018 * t),
        );
    }
}

fn hind(c: &mut Clay, plan: &Plan, put: &dyn Fn(usize, Vec3) -> Vec3) {
    let rows = plan.belly;
    let end = rows[rows.len() - 1][0];
    let big = rows.iter().map(|r| r[1]).fold(0.0, f32::max);
    // A place by shares: across, up or down, and along from the waist.
    let p = |x: f32, y: f32, t: f32| {
        let z = end * t;
        let [w, up, down, mid] = at(rows, z);
        put(
            BELLY,
            vec3(x * w, mid + y * if y > 0.0 { up } else { down }, z),
        )
    };
    let o = put(BELLY, Vec3::ZERO);
    let axes =
        |x: f32, y: f32, z: f32| [Vec3::X * x, Vec3::Y * y, Vec3::Z * z].map(|v| put(BELLY, v) - o);
    // The heart, widest in front of its middle, held by pairs of bands.
    let way: Vec<Vec3> = (0..=12)
        .map(|i| {
            let t = 0.05 + 0.75 * i as f32 / 12.0;
            p(0.0, 0.52 + 0.22 * (t * PI).sin(), t)
        })
        .collect();
    c.rod(SOFT, HEART, &way, |t| {
        let valves = [0.22f32, 0.42, 0.62]
            .iter()
            .map(|v| (-((t - v) / 0.035).powi(2)).exp())
            .sum::<f32>();
        big * 0.125 * (0.45 + 0.75 * (t * 2.6).sin().max(0.0)) * (1.0 + 0.32 * valves)
    });
    for side in [1.0f32, -1.0] {
        for i in 0..4 {
            let t = 0.17 + 0.145 * i as f32;
            c.rod(
                SOFT,
                BLOOD,
                &[
                    p(side * 0.05, 0.62, t),
                    p(side * 0.28, 0.60, t + 0.035),
                    p(side * 0.50, 0.42, t + 0.080),
                ],
                |s| big * (0.034 - 0.018 * s),
            );
        }
    }
    // The gland of the gut in many lobes; on its right only the lowest.
    let mut n = 0.0f32;
    let hash = |n: f32| ((n * 12.9898).sin() * 43758.547).rem_euclid(1.0);
    for i in 0..620 {
        n += 1.0;
        let (x, y, t) = (
            2.0 * hash(n) - 1.0,
            1.75 * hash(n + 0.3) - 0.95,
            0.08 + 0.80 * hash(n + 0.6),
        );
        let level = if x > 0.04 { 0.54 } else { -0.52 };
        if x * x + y * y > 0.66 || y > level + 0.04 * hash(n + 0.8) {
            continue;
        }
        // The highest cover those below: skip what nobody sees.
        if y < level - 0.75 {
            continue;
        }
        let r = big * (0.075 + 0.050 * hash(n + 0.9));
        let tint = GLAND.lerp(GUT, 0.6 * hash(n + 0.45)) * (0.85 + 0.3 * hash(i as f32 + 0.15));
        c.egg(SOFT, tint, p(x, y, t), axes(r * 1.15, r, r * 1.25), 0.12);
    }
    // Book lungs: thin leaves with blood between them, below in front.
    let lungs: &[f32] = if plan.name == "tarantula" {
        &[0.16, 0.36]
    } else {
        &[0.20]
    };
    for &t in lungs {
        for side in [-1.0f32, 1.0] {
            for i in 0..15 {
                let f = i as f32 / 14.0;
                c.egg(
                    SOFT,
                    vec3(0.74, 0.66, 0.60).lerp(BLOOD * 1.5, if i % 2 == 0 { 0.0 } else { 0.55 }),
                    p(side * 0.46, -0.44 + 0.30 * f, t - 0.05 + 0.07 * f),
                    axes(0.24 * big * (1.0 - 0.3 * f), 0.011 * big, 0.15 * big),
                    0.03,
                );
            }
        }
    }
    // Silk glands on the opened side, each with its duct to a spinneret.
    let spin = Vec3::from(plan.spinners[0].0);
    let nozzle = |side: f32| put(BELLY, spin * vec3(side, 1.0, 1.0));
    let web = match plan.name {
        "tarantula" => 4,
        "jumping-spider" => 5,
        _ => 9,
    };
    for i in 0..web {
        let f = i as f32 / web as f32;
        let (x, y, t) = (
            -0.20 - 0.46 * ((i * 5 % web) as f32 / web as f32),
            -0.18 + 0.32 * hash(i as f32 + 3.3),
            0.48 + 0.34 * f,
        );
        let fat = big * if i % 3 == 0 { 0.105 } else { 0.070 };
        let tint = SILK.lerp(vec3(0.80, 0.74, 0.62), hash(i as f32 + 7.7));
        c.rod(
            SOFT,
            tint,
            &[
                p(x - 0.10, y + 0.14, t - 0.16),
                p(x + 0.05, y + 0.18, t - 0.06),
                p(x, y + 0.04, t + 0.02),
                p(x * 0.7, y - 0.10, t + 0.06 + 0.02 * f),
                p(x * 0.45, y - 0.16, 0.5 * (t + 0.95)),
                nozzle(-1.0),
            ],
            |s| {
                let body = (-((s - 0.20) / 0.14).powi(2)).exp();
                fat * (0.16 + 0.95 * body) * (s * 30.0).min(1.0)
            },
        );
    }
    // Thin tubes that clear the blood wind over the gland to a pocket.
    for side in [1.0f32, -1.0] {
        for k in 0..2 {
            let way: Vec<Vec3> = (0..=26)
                .map(|i| {
                    let f = i as f32 / 26.0;
                    let x = side
                        * (0.17 + 0.16 * k as f32 + 0.08 * (f * 17.0 + k as f32 * 2.0).sin())
                        * (1.0 - 0.7 * f.powi(4));
                    let y = if side > 0.0 { 0.66 } else { 0.16 };
                    p(x, y * (1.0 - 0.7 * f.powi(3)), 0.26 + 0.56 * f)
                })
                .collect();
            c.rod(SOFT, CHALK, &way, |_| 0.018 * big);
        }
    }
    c.egg(
        SOFT,
        CHALK,
        p(0.0, 0.12, 0.86),
        axes(0.17 * big, 0.15 * big, 0.17 * big),
        0.05,
    );
}

/// The legs of its left side, opened: two muscles bend each joint, and only
/// some have one that stretches it; blood pressure does the rest.
fn legs(c: &mut Clay, plan: &Plan, put: &dyn Fn(usize, Vec3) -> Vec3) {
    for (k, l) in plan.legs.iter().enumerate() {
        for (j, s) in l.links.iter().enumerate() {
            let b = leg(k, 0) + j;
            let (w, h, long) = (s.wide, s.high, s.long);
            let q = |x: f32, y: f32, t: f32| put(b, vec3(x * w, y * h, t * long));
            if j < 5 {
                for x in [0.42f32, -0.42] {
                    c.meat(
                        FLESH.lerp(PALE, if x > 0.0 { 0.15 } else { 0.35 }),
                        &[
                            q(x, 0.05, 0.05),
                            q(x * 1.05, 0.10, 0.40),
                            q(x * 0.55, -0.15, 0.97),
                        ],
                        0.40 * w,
                    );
                }
                if matches!(j, 1 | 3 | 4) {
                    c.meat(
                        FLESH.lerp(PALE, 0.5),
                        &[q(0.0, 0.42, 0.08), q(0.05, 0.48, 0.45), q(0.0, 0.30, 0.96)],
                        0.26 * w,
                    );
                }
            }
            let far = if j == 5 { 0.8 } else { 1.02 };
            c.rod(
                SOFT,
                BLOOD,
                &[q(0.20, 0.42, -0.02), q(0.26, 0.62, 0.5), q(0.20, 0.42, far)],
                |_| 0.085 * w,
            );
            c.rod(
                SOFT,
                NERVE,
                &[
                    q(-0.20, 0.40, -0.02),
                    q(-0.24, 0.56, 0.5),
                    q(-0.20, 0.40, far),
                ],
                |_| 0.075 * w,
            );
        }
    }
}

/// Muscle or organ, for the one who paints.
pub const fn is(kind: u16) -> bool {
    matches!(kind, 20 | MEAT | SOFT)
}
