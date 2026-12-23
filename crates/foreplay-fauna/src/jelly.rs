//! The moon jelly: a bell of clear jelly with one layer of muscle under it, no
//! bones, no brain, no blood and no heart. Every beat of the bell swims, feeds
//! and pumps at once.

use crate::coat::{Spot, noise, smooth};
use crate::creature::{Act, Creature, Gut, Look, Meat, Shape, cone};
use crate::flesh::{Body, Vertex, lie};
use crate::gait::{Effort, Pose};
use crate::muscle::Job;
use crate::organs::Tissue;
use crate::parts::{Hold, thread};
use crate::plan::bone::CHEST;
use crate::plan::{Bone, Plan, dice};
use bevy_math::{Quat, Vec3, vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Sixteen spokes of two bones each, then four arms of two.
const SPOKES: usize = 16;
const FIRST: usize = 9;
const ARMS: usize = FIRST + SPOKES * 2;
const COUNT: usize = ARMS + 8;

fn round(a: f32) -> Vec3 {
    vec3(a.cos(), 0.0, a.sin())
}

/// The bell in section: `t` from the top to the rim, outside or inside.
fn bell(a: f32, t: f32, inside: bool) -> Vec3 {
    let (sin, cos) = (t * FRAC_PI_2).sin_cos();
    // Eight shallow notches where the sense organs sit.
    let rim = 1.0 - 0.014 * smooth(0.90, 1.0, t) * (0.5 + 0.5 * (a * 8.0).cos()).powi(6);
    let thick = 0.080 * (1.0 - t * t) + 0.005;
    round(a) * sin * 0.5 * rim
        + Vec3::Y * (0.185 * cos.max(0.0).powf(0.85) - if inside { thick } else { 0.0 })
}

fn hold(a: f32, t: f32) -> Hold {
    let f = (a / TAU).rem_euclid(1.0) * SPOKES as f32;
    let i = f as usize % SPOKES;
    let w = f - f.floor();
    let j = (i + 1) % SPOKES;
    let out = smooth(0.15, 0.55, t);
    let rim = smooth(0.60, 0.95, t);
    let (p, q) = (FIRST + i * 2, FIRST + j * 2);
    // Four at most: near the top the middle bone, near the rim the outer ones.
    if t < 0.55 {
        (
            [CHEST as u8, p as u8, q as u8, 0],
            [1.0 - out, out * (1.0 - w), out * w, 0.0],
        )
    } else {
        (
            [p as u8, q as u8, p as u8 + 1, q as u8 + 1],
            [
                (1.0 - rim) * (1.0 - w),
                (1.0 - rim) * w,
                rim * (1.0 - w),
                rim * w,
            ],
        )
    }
}

/// Four pouches of the stomach, seen through the jelly as horseshoes.
fn pouch(a: f32, t: f32) -> f32 {
    let quarter = (a / (TAU / 4.0)).rem_euclid(1.0) - 0.5;
    let (x, y) = (quarter * TAU / 4.0 * t * 0.5, t * 0.5 - 0.170);
    let d = (x * x + (y * 0.95).powi(2)).sqrt();
    let open = smooth(-0.010, 0.025, y + 0.050);
    smooth(0.017, 0.010, (d - 0.066).abs()) * open
}

/// Canals: some run straight to the rim, some fork on the way.
fn canal(a: f32, t: f32) -> f32 {
    let f = a / TAU * 16.0;
    let near = (f - f.round()).abs() / 16.0 * TAU * t * 0.5;
    let straight = smooth(0.0060, 0.0026, near);
    let fork = if f.round().rem_euclid(2.0) < 0.5 {
        let spread = 0.46 * smooth(0.40, 1.0, t) / 16.0 * TAU * t * 0.5;
        smooth(0.0045, 0.0020, (near - spread).abs())
            .max(smooth(0.0040, 0.0018, (near - 0.55 * spread).abs()) * smooth(0.62, 0.70, t))
    } else {
        0.0
    };
    straight.max(fork) * smooth(0.40, 0.46, t)
}

fn jelly_look(a: f32, t: f32, inside: bool, seed: u64) -> Spot {
    let water = vec3(0.15, 0.225, 0.33);
    let milk = vec3(0.40, 0.45, 0.54);
    let c = water.lerp(milk, 0.25 + 0.45 * smooth(0.5, 1.0, t));
    let c = c.lerp(vec3(0.78, 0.76, 0.80), 0.75 * canal(a, t));
    let c = c.lerp(vec3(0.66, 0.40, 0.62), 0.85 * pouch(a, t));
    // Bumps of stinging cells.
    let q = round(a) * t * 9.0;
    let grain = 1.0 + 0.05 * noise(q * 4.0, seed) + 0.05 * noise(q * 18.0, seed);
    Spot {
        colour: c * grain * if inside { 0.88 } else { 1.0 },
        hair: 0.0,
        rough: 0.10,
    }
}

fn paint(_: &Look) -> Spot {
    Spot {
        colour: vec3(0.60, 0.56, 0.62),
        hair: 0.0,
        rough: 0.18,
    }
}

fn extra(it: &Creature, body: &mut Body, fine: f32) {
    let (n, m) = ((560.0 * fine) as usize + 32, (70.0 * fine) as usize + 12);
    for inside in [false, true] {
        Plan::sheet(body, n, m, !inside, |a, t| {
            let (a, e) = (a * TAU, 0.01);
            let t = 0.004 + 0.996 * t;
            let da = bell(a + e, t, inside) - bell(a - e, t, inside);
            let dt = bell(a, (t + e).min(1.0), inside) - bell(a, t - e.min(t), inside);
            let mut n = da.cross(dt).normalize_or(Vec3::Y);
            if (n.dot(round(a) + Vec3::Y * 0.6) < 0.0) != inside {
                n = -n;
            }
            let spot = jelly_look(a, t, inside, it.seed);
            let (bones, weights) = hold(a, t);
            Vertex {
                pos: bell(a, t, inside),
                normal: n,
                colour: spot.colour,
                rough: spot.rough,
                hair: 0.0,
                grain: lie(round(a), n),
                loose: 0.0,
                bones,
                weights,
            }
        });
    }
    // Hundreds of short tentacles round the rim, and eight sense organs with a
    // stone for up and down and a spot for light.
    let count = (320.0 * fine.max(0.35)) as usize;
    for i in 0..count {
        let a = i as f32 / count as f32 * TAU;
        let roll = |k: u64| dice(it.seed + k, i as u64) - 0.5;
        let from = bell(a, 0.985, true);
        let long = 0.085 * (1.0 + 0.7 * roll(1));
        let out = round(a + 0.3 * roll(2));
        let way = [
            from,
            from + out * 0.12 * long - Vec3::Y * 0.5 * long,
            from + out * (0.10 + 0.4 * roll(3)) * long - Vec3::Y * long,
        ];
        thread(body, &way, [0.0020, 0.0006], 5, &|_| hold(a, 1.0), &|t| {
            Spot {
                colour: vec3(0.70, 0.66, 0.72) * (1.0 - 0.2 * t),
                hair: 0.0,
                rough: 0.2,
            }
        });
    }
    for i in 0..8 {
        let a = i as f32 / 8.0 * TAU;
        let at = bell(a, 0.985, true) + round(a) * 0.003;
        let tan = |c: Vec3| Spot {
            colour: c,
            hair: 0.0,
            rough: 0.3,
        };
        crate::parts::knob(body, at, 0.0060, hold(a, 1.0), tan(vec3(0.46, 0.34, 0.24)));
        crate::parts::knob(
            body,
            at + vec3(0.0, 0.0045, 0.0) + round(a) * 0.0030,
            0.0022,
            hold(a, 1.0),
            tan(vec3(0.050, 0.020, 0.012)),
        );
    }
    // Four frilled arms round the mouth.
    for k in 0..4 {
        let a = (k as f32 + 0.5) / 4.0 * TAU;
        let (out, side) = (round(a), round(a + FRAC_PI_2));
        let bone = ARMS + k * 2;
        let (n, m) = ((46.0 * fine) as usize + 10, (26.0 * fine) as usize + 8);
        for face in [false, true] {
            Plan::sheet(body, m, n, face, |w, t| {
                let place = |w: f32, t: f32| {
                    let mid =
                        out * (0.028 + 0.235 * t) + Vec3::Y * (0.070 - 0.080 * t - 0.170 * t * t);
                    let x = (w - 0.5) * 2.0;
                    let wide = 0.040 * (1.0 - 0.72 * t) * smooth(-0.1, 0.1, t);
                    let frill = x.abs().powi(2)
                        * 0.018
                        * (t * 46.0 + 1.6 * x.signum()).sin()
                        * (1.0 - 0.5 * t);
                    // A groove down the middle carries food to the mouth.
                    mid + side * (x * wide + 0.3 * frill) - Vec3::Y * (0.018 * x * x - frill)
                };
                let e = 0.01;
                let n = (place((w + e).min(1.0), t) - place((w - e).max(0.0), t))
                    .cross(place(w, (t + e).min(1.0)) - place(w, (t - e).max(0.0)));
                let mut n = n.normalize_or(Vec3::Y);
                if (n.y < 0.0) != face {
                    n = -n;
                }
                let f = smooth(0.35, 0.65, t);
                Vertex {
                    pos: place(w, t) + n * 0.0008,
                    normal: n,
                    colour: vec3(0.62, 0.56, 0.64)
                        .lerp(vec3(0.76, 0.72, 0.76), (2.0 * w - 1.0).powi(2)),
                    rough: 0.16,
                    hair: 0.0,
                    grain: lie(out, n),
                    loose: 0.0,
                    bones: [CHEST as u8, bone as u8, bone as u8 + 1, 0],
                    weights: [
                        (1.0 - smooth(0.0, 0.2, t)) * (1.0 - f),
                        smooth(0.0, 0.2, t) * (1.0 - f),
                        f,
                        0.0,
                    ],
                }
            });
        }
    }
}

fn moves(it: &Creature, act: Act, time: f32) -> Pose {
    let (rate, size) = match act {
        Act::Rush => (0.75, 1.0),
        Act::Go => (0.42, 0.8),
        _ => (0.28, 0.45),
    };
    let t = (time * rate).rem_euclid(1.0);
    // A quick squeeze, and a slow opening that comes from the springy jelly
    // and costs nothing.
    let squeeze = |t: f32| {
        let t = t.rem_euclid(1.0);
        if t < 0.30 {
            smooth(0.0, 0.30, t)
        } else {
            1.0 - smooth(0.30, 0.95, t)
        }
    };
    let tilt = Quat::from_rotation_x(0.10 * (time * 0.23).sin())
        * Quat::from_rotation_z(0.12 * (time * 0.31).sin());
    let rise = 0.55 + 0.035 * size * squeeze(t - 0.12);
    let mut out = vec![(tilt, vec3(0.0, rise, 0.0)); COUNT];
    for (id, j) in out.iter_mut().enumerate() {
        j.1 += tilt * it.bones[id].head;
    }
    for i in 0..SPOKES {
        let a = i as f32 / SPOKES as f32 * TAU;
        let axis = round(a).cross(Vec3::Y);
        let id = FIRST + i * 2;
        let inner = tilt * Quat::from_axis_angle(axis, -0.42 * size * squeeze(t));
        let outer =
            inner * Quat::from_axis_angle(axis, -0.62 * size * squeeze(t - 0.07) + 0.10 * size);
        out[id].0 = inner;
        out[id + 1] = (
            outer,
            out[id].1 + inner * (it.bones[id + 1].head - it.bones[id].head),
        );
    }
    for k in 0..4 {
        let a = (k as f32 + 0.5) / 4.0 * TAU;
        let axis = round(a).cross(Vec3::Y);
        let id = ARMS + k * 2;
        let lag = squeeze(t - 0.25);
        let inner = tilt
            * Quat::from_axis_angle(
                axis,
                -0.16 * lag * size + 0.06 * (time * 0.8 + k as f32).sin(),
            );
        out[id].0 = inner;
        out[id + 1] = (
            inner * Quat::from_axis_angle(axis, -0.30 * squeeze(t - 0.40) * size),
            out[id].1 + inner * (it.bones[id + 1].head - it.bones[id].head),
        );
    }
    let work = if t < 0.30 { (t / 0.30 * PI).sin() } else { 0.0 };
    Pose {
        joints: out,
        stream: Vec3::ZERO,
        effort: Effort {
            hold: [work; 4],
            swing: [work; 4],
            back: work,
            neck: 0.0,
        },
    }
}

impl Creature {
    /// A moon jelly, a hand and a half across.
    #[must_use]
    pub fn moon_jelly(seed: u64) -> Self {
        let mut bones = vec![
            Bone {
                parent: Some(CHEST),
                head: Vec3::ZERO,
                tail: Vec3::Y * 0.05
            };
            COUNT
        ];
        bones[CHEST].parent = None;
        for i in 0..SPOKES {
            let a = i as f32 / SPOKES as f32 * TAU;
            let at = |t: f32| (bell(a, t, false) + bell(a, t, true)) * 0.5;
            bones[FIRST + i * 2] = Bone {
                parent: Some(CHEST),
                head: at(0.28),
                tail: at(0.68),
            };
            bones[FIRST + i * 2 + 1] = Bone {
                parent: Some(FIRST + i * 2),
                head: at(0.68),
                tail: at(1.0),
            };
        }
        for k in 0..4 {
            let out = round((k as f32 + 0.5) / 4.0 * TAU);
            let at =
                |t: f32| out * (0.028 + 0.235 * t) + Vec3::Y * (0.070 - 0.080 * t - 0.170 * t * t);
            for j in 0..2 {
                bones[ARMS + k * 2 + j] = Bone {
                    parent: Some(if j == 0 { CHEST } else { ARMS + k * 2 }),
                    head: at(0.5 * j as f32),
                    tail: at(0.5 * (j + 1) as f32),
                };
            }
        }
        let mut meat = Vec::new();
        let under = |a: f32, t: f32| {
            let (ids, w) = hold(a, t);
            let best = (0..4).max_by(|&i, &j| w[i].total_cmp(&w[j])).unwrap_or(0);
            (ids[best] as usize, bell(a, t, true) + Vec3::Y * 0.002)
        };
        // Rings of muscle pull the rim in, short straight ones hold the arms.
        for (row, t) in [0.60f32, 0.66, 0.72, 0.78, 0.84, 0.90]
            .into_iter()
            .enumerate()
        {
            for i in 0..SPOKES {
                let a = |f: f32| (i as f32 + f) / SPOKES as f32 * TAU;
                meat.push(Meat {
                    name: "ring muscle",
                    job: Job::Hold,
                    limb: row % 4,
                    radius: 0.0085,
                    wide: 1.0,
                    holds: vec![under(a(0.02), t), under(a(0.98), t)],
                });
            }
        }
        for i in 0..SPOKES {
            let a = (i as f32 + 0.5) / SPOKES as f32 * TAU;
            meat.push(Meat {
                name: "straight muscle",
                job: Job::Swing,
                limb: i % 4,
                radius: 0.0075,
                wide: 1.2,
                holds: vec![under(a, 0.26), under(a, 0.56)],
            });
        }
        let mut guts = Vec::new();
        let ids: Vec<usize> = std::iter::once(CHEST).chain(FIRST..ARMS).collect();
        let mut put = |name, tissue, on: &[usize], shape| {
            guts.push(Gut {
                name,
                tissue,
                on: on.to_vec(),
                shape,
            });
        };
        let mid = |a: f32, t: f32| bell(a, t, true).lerp(bell(a, t, false), 0.22);
        for k in 0..4 {
            let c = (k as f32 + 0.5) / 4.0 * TAU;
            let at = |x: f32, r: f32| {
                let p = round(c) * r + round(c + FRAC_PI_2) * x;
                let (a, t) = (
                    p.z.atan2(p.x),
                    (p.length() * 2.0).clamp(0.0, 1.0).asin() / FRAC_PI_2,
                );
                mid(a, t)
            };
            let ring: Vec<_> = (0..14)
                .map(|i| {
                    let a = i as f32 / 14.0 * TAU;
                    let b = (i + 1) as f32 / 14.0 * TAU;
                    let p = |a: f32| at(0.050 * a.sin(), 0.155 + 0.046 * a.cos());
                    cone(CHEST, p(a), p(b), [0.021, 0.021], 1.0, 0.010)
                })
                .collect();
            put(
                "stomach pouch",
                Tissue::Stomach,
                &ids[..],
                Shape::Mass(ring, 0.0),
            );
            for i in 0..16 {
                let x = -0.055 + 0.110 * i as f32 / 15.0;
                let from = at(x, 0.105 + 4.0 * x * x);
                put(
                    "digesting thread",
                    Tissue::Gland,
                    &ids[..],
                    Shape::Tube(
                        vec![
                            from,
                            from + vec3(0.0, -0.008, 0.0) + round(c) * 0.012,
                            from + vec3(0.0, -0.013, 0.0) + round(c) * 0.026,
                        ],
                        0.0013,
                    ),
                );
            }
        }
        for i in 0..SPOKES {
            let a = i as f32 / SPOKES as f32 * TAU;
            put(
                "canal",
                Tissue::Gut,
                &ids[..],
                Shape::Tube(
                    [0.40, 0.55, 0.70, 0.85, 0.985].map(|t| mid(a, t)).to_vec(),
                    0.0034,
                ),
            );
            if i % 2 == 0 {
                for x in [1.0f32, -1.0] {
                    let way = [0.45f32, 0.58, 0.72, 0.86, 0.985]
                        .map(|t| mid(a + x * 0.46 * smooth(0.40, 1.0, t) / 16.0 * TAU, t));
                    put(
                        "canal",
                        Tissue::Gut,
                        &ids[..],
                        Shape::Tube(way.to_vec(), 0.0026),
                    );
                }
                // No brain: eight little centres on the rim, and two nets.
                put(
                    "sense organ",
                    Tissue::Brain,
                    &ids[..],
                    Shape::Mass(
                        vec![cone(
                            FIRST + i * 2 + 1,
                            mid(a, 0.975),
                            mid(a, 0.995),
                            [0.0075, 0.0060],
                            1.0,
                            0.001,
                        )],
                        0.0,
                    ),
                );
            }
        }
        for s in 0..4 {
            // A quarter each, so that no closed ring has to be smoothed.
            let way: Vec<Vec3> = (0..=10)
                .map(|i| mid((s as f32 + i as f32 / 10.0) / 4.0 * TAU, 0.985))
                .collect();
            put(
                "ring canal",
                Tissue::Gut,
                &ids[..],
                Shape::Tube(way, 0.0036),
            );
        }
        for i in 0..40 {
            for x in [1.0f32, -1.0] {
                let a = i as f32 / 40.0 * TAU;
                let way: Vec<Vec3> = (0..=6)
                    .map(|j| {
                        let t = 0.30 + 0.68 * j as f32 / 6.0;
                        let a = a + x * 0.55 * (t - 0.30);
                        bell(a, t, true) + Vec3::Y * 0.004
                    })
                    .collect();
                put(
                    "nerve net",
                    Tissue::Nerve,
                    &ids[..],
                    Shape::Tube(way, 0.0009),
                );
            }
        }
        // Something solid to hang the rest on: the root of the mouth tube.
        let flesh = vec![cone(
            CHEST,
            vec3(0.0, 0.082, 0.0),
            vec3(0.0, 0.058, 0.0),
            [0.034, 0.028],
            1.0,
            0.004,
        )];
        let mut bulk = Vec::new();
        for i in 0..SPOKES * 2 {
            let a = i as f32 / (SPOKES * 2) as f32 * TAU;
            for j in 0..6 {
                let p = |j: usize| bell(a, 0.15 + 0.14 * j as f32, true) + Vec3::Y * 0.018;
                bulk.push(cone(CHEST, p(j), p(j + 1), [0.018, 0.018], 1.0, 0.03));
            }
        }
        Self {
            name: "moon jelly",
            seed,
            size: 0.26,
            mass: 0.55,
            bones,
            flesh,
            hollows: Vec::new(),
            sights: Vec::new(),
            paint,
            feathers: Vec::new(),
            extra,
            bony: Vec::new(),
            meat,
            bulk,
            guts,
            moves,
            shut: Vec::new(),
        }
    }
}
