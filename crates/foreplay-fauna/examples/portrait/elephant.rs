//! An African elephant. Everything here is its library body, only grown finer.

use crate::eye::{self, AnimalEye};
use crate::otter::{WHISKER, bristle};
use crate::smooth;
use crate::trace::{Corner, Matter, Rng, Tri};
use bevy_math::{Affine3A, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::elephant::{
    BALL, CLEAR, both, dye, eye_at, from_eye, from_head, gaze, hide, to_head, tusk, wrinkle,
};
use foreplay_fauna::shape::{flow, hash, nets, noise};

pub use foreplay_fauna::elephant::BROW;

const HIDE: u16 = 2;
const EARTH: u16 = 3;
const STRAW: u16 = 4;
const TUSK: u16 = 5;

pub struct Elephant {
    pub tris: Vec<Tri>,
    put: Affine3A,
}

impl Elephant {
    /// The standing animal, moved by `put`: its eyes, its head with trunk and
    /// ears, and its body each as fine as these.
    pub fn new(cells: [f32; 3], put: Affine3A) -> Self {
        let mut tris = Vec::new();
        let hide = hide();
        let far = |p: Vec3| hide.close(p);
        let eye = |p: Vec3| (both(to_head(p)) - eye_at()).abs().max_element() < 0.090;
        let mut lay = |low: Vec3, high: Vec3, cell: f32, keep: &dyn Fn(Vec3) -> bool| {
            let skin = nets(low, high, cell, &far);
            let own: Vec<(Vec3, f32)> = skin.p.iter().map(|&p| dye(p)).collect();
            for t in &skin.tris {
                if t.iter().any(|&i| keep(skin.p[i])) {
                    tris.push(Tri {
                        c: t.map(|i| Corner {
                            p: put.transform_point3(skin.p[i]),
                            n: put.transform_vector3(skin.n[i]),
                            colour: own[i].0,
                            uv: vec2(own[i].1, 0.0),
                        }),
                        kind: HIDE,
                    });
                }
            }
        };
        // In slices, so that no net grows too large. The head and the ears,
        // ahead of 0.2 metres, are finer than the rest.
        let mut slices = |from: f32, to: f32, step: f32, cell: f32| {
            let mut z = from;
            while z < to {
                let end = (z + step).min(to);
                lay(
                    vec3(-1.15, -0.04, z - 0.03),
                    vec3(1.15, 3.65, end + 0.03),
                    cell,
                    &|p| p.z >= z && p.z < end && !eye(p),
                );
                z = end;
            }
        };
        if cells[2] > 0.0 {
            slices(-1.58, 0.20, 0.30, cells[2]);
            slices(0.20, 2.80, 0.26, cells[1]);
        } else {
            slices(1.30, 2.80, 0.25, cells[1]);
        }
        for s in [-1.0f32, 1.0] {
            let at = from_head(eye_at() * vec3(s, 1.0, 1.0));
            lay(at - 0.125, at + 0.125, cells[0], &eye);
        }
        let place = |q: Vec3| put.transform_point3(from_head(q));
        for s in [-1.0f32, 1.0] {
            let side = vec3(s, 1.0, 1.0);
            eye::set(
                &mut tris,
                AnimalEye::Elephant,
                eye_at() * side,
                [gaze() * side, Vec3::Z],
                [BALL, CLEAR],
                place,
            );
            let (round, along) = (72, 220);
            let mut ring: Vec<Corner> = Vec::with_capacity((round + 1) * (along + 1));
            tusk(usize::from(s < 0.0), round, along, |_, _, q, n, colour| {
                ring.push(Corner {
                    p: place(q * side),
                    n: put.transform_vector3(n * side),
                    colour,
                    uv: Vec2::ZERO,
                });
            });
            for k in 0..along {
                for i in 0..round {
                    let a = k * (round + 1) + i;
                    for t in [
                        [a, a + 1, a + round + 1],
                        [a + 1, a + round + 2, a + round + 1],
                    ] {
                        tris.push(Tri {
                            c: t.map(|i| ring[i]),
                            kind: TUSK,
                        });
                    }
                }
            }
            // Long lashes that hang over the ball, down and ahead.
            for k in 0..70 {
                let own = |o: f32| hash(vec3(k as f32 * 0.71 + o, s, o * 3.7));
                let t = (k as f32 + own(1.0)) / 70.0;
                let x = -0.027 + 0.056 * t;
                let edge =
                    0.0172 * (1.0 - ((x - 0.002).abs() / 0.042).min(1.0).powf(2.1)) - 0.24 * x;
                let v = |x: f32, y: f32, z: f32| out_of_eye(vec3(x, y, z)) * side;
                let long = 0.030 + 0.022 * own(2.0);
                let root = v(x, edge + 0.002 + 0.002 * own(3.0), BALL + 0.0055);
                let aside = 0.35 * (own(4.0) - 0.5);
                let mid = v(
                    x + long * (0.18 + aside),
                    edge - 0.22 * long,
                    BALL + 0.0055 + 0.52 * long,
                );
                let end = v(
                    x + long * (0.42 + 1.6 * aside),
                    edge - 0.72 * long,
                    BALL + 0.0050 + 0.78 * long,
                );
                bristle(
                    &mut tris,
                    [root, mid, end].map(place),
                    0.000_30,
                    vec3(0.018, 0.013, 0.010),
                );
            }
        }
        // Sparse stiff hairs on chin, trunk and tail.
        let mut rng = Rng(11);
        for _ in 0..if cells[1] > 0.012 { 0 } else { 9000 } {
            let p = vec3(
                1.1 * (rng.next() - 0.5),
                0.10 + 2.6 * rng.next(),
                1.70 + 1.05 * rng.next(),
            );
            let d = hide.far(p);
            if d.abs() > 0.05 {
                continue;
            }
            let n = foreplay_fauna::shape::slope(&|p| hide.far(p), p, 0.006);
            let at = p - n * d;
            let long = 0.010 + 0.022 * rng.next();
            let lean = vec3(rng.next() - 0.5, -0.35 - 0.5 * rng.next(), rng.next() - 0.5);
            let way = (n + lean).normalize();
            let line = [
                at,
                at + way * long * 0.6,
                at + way * long - Vec3::Y * long * 0.2,
            ];
            bristle(
                &mut tris,
                line.map(|p| put.transform_point3(p)),
                0.000_30,
                vec3(0.050, 0.036, 0.025),
            );
        }
        for _ in 0..420 {
            // The brush of the tail: wires in two rows, before and behind.
            let t = rng.next();
            let s = if rng.next() < 0.5 { 1.0 } else { -1.0 };
            let at = vec3(
                0.006 * (rng.next() - 0.5),
                1.32 - 0.40 * t,
                -1.430 - 0.038 * t + s * 0.012,
            );
            let long = 0.16 + 0.22 * rng.next();
            let out = vec3(
                0.22 * (rng.next() - 0.5),
                -1.0,
                s * (0.10 + 0.25 * rng.next()),
            )
            .normalize();
            let line = [
                at,
                at + out * long * 0.55,
                at + (out + Vec3::NEG_Y * 0.3).normalize() * long,
            ];
            bristle(
                &mut tris,
                line.map(|p| put.transform_point3(p)),
                0.000_9,
                vec3(0.022, 0.017, 0.014),
            );
        }
        Self { tris, put }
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
        let near = smooth(0.0060, 0.0010, fine);
        Some(match kind {
            WHISKER => plain(c.colour, 0.35, 0.04, c.n),
            HIDE => {
                let q = self.put.inverse().transform_point3(c.p);
                let e = 0.000_5;
                let lean = |v: Vec3| wrinkle(q + v * e) - wrinkle(q - v * e);
                let bump = if near > 0.0 {
                    vec3(lean(Vec3::X), lean(Vec3::Y), lean(Vec3::Z)) / (2.0 * e)
                } else {
                    Vec3::ZERO
                };
                let bump = self.put.transform_vector3(bump);
                let bump = bump - c.n * bump.dot(c.n);
                let wet = c.uv.x;
                let deep = (-wrinkle(q) / 0.0010).clamp(0.0, 1.0);
                let dust = 1.0 + 0.10 * noise(q * 260.0) * near;
                plain(
                    c.colour * dust * (1.0 - 0.30 * deep * near),
                    0.82 - 0.62 * wet,
                    0.030,
                    (c.n - bump * 0.9 * near + flow(q * 500.0) * 0.05 * near).normalize(),
                )
            }
            TUSK => Matter {
                through: c.colour * 0.06,
                ..plain(
                    c.colour * (1.0 + 0.08 * noise(c.p * vec3(220.0, 220.0, 30.0)) * near),
                    0.36,
                    0.042,
                    c.n,
                )
            },
            EARTH => plain(
                c.colour * (1.0 + 0.22 * near * noise(c.p * 90.0) + 0.14 * noise(c.p * 17.0)),
                0.92,
                0.020,
                (c.n + flow(c.p * 40.0) * 0.25 * near).normalize(),
            ),
            STRAW => Matter {
                through: c.colour * 0.45,
                ..plain(c.colour, 0.55, 0.035, c.n)
            },
            _ => return None,
        })
    }
}

/// From the space of [`from_eye`] back to the head.
fn out_of_eye(e: Vec3) -> Vec3 {
    let o = from_eye(Vec3::ZERO);
    let axis = |a: Vec3| from_eye(a) - o;
    let m = bevy_math::Mat3::from_cols(axis(Vec3::X), axis(Vec3::Y), axis(Vec3::Z));
    m.transpose() * (e - o)
}

/// Dry earth with straw on it, where the animal stands.
pub fn ground(tris: &mut Vec<Tri>, put: Affine3A, up: Vec3, rng: &mut Rng) {
    let high = |x: f32, z: f32| {
        let p = vec3(x, 2.0, z);
        0.05 * noise(p * 0.5) + 0.016 * noise(p * 2.7) + 0.006 * noise(p * 11.0) - 0.028
    };
    crate::sheet(tris, EARTH, 900, 900, |u, v| {
        let (x, z) = ((u - 0.5) * 22.0, (v - 0.5) * 22.0);
        let flat = smooth(
            0.35,
            0.9,
            (vec2(x.abs() - 0.42, z - 0.85))
                .length()
                .min(vec2(x.abs() - 0.37, z + 0.9).length()),
        );
        let y = high(x, z) * flat;
        let e = 0.02;
        let n = vec3(
            high(x - e, z) - high(x + e, z),
            2.0 * e,
            high(x, z - e) - high(x, z + e),
        );
        crate::corner(
            put.transform_point3(vec3(x, y, z)),
            put.transform_vector3(n.normalize()),
            vec3(0.300, 0.205, 0.125) * (1.0 + 0.18 * noise(vec3(x, 7.0, z) * 1.3)),
        )
    });
    for _ in 0..5000 {
        let (x, z) = (12.0 * (rng.next() - 0.5), 14.0 * (rng.next() - 0.5));
        let thick = noise(vec3(x * 0.7, 21.0, z * 0.7));
        if thick < 0.5 * rng.next() - 0.15 || x > 0.2 && x < 1.0 && z.abs() < 1.6 {
            continue;
        }
        let straw = vec3(0.47, 0.35, 0.17).lerp(vec3(0.30, 0.20, 0.10), rng.next());
        for _ in 0..8 {
            let a = rng.next() * std::f32::consts::TAU;
            let out = vec3(a.cos(), 0.0, a.sin());
            let long = 0.08 + 0.26 * rng.next() * (0.6 + thick.max(0.0));
            let lean = 0.3 + 0.9 * rng.next();
            let root = vec3(x, high(x, z) - 0.01, z) + out * 0.04 * rng.next();
            let wide = out.cross(Vec3::Y) * (0.0016 + 0.0014 * rng.next());
            let k = 0.7 + 0.5 * rng.next();
            crate::sheet(tris, STRAW, 1, 4, |u, v| {
                let p =
                    root + Vec3::Y * long * (v - 0.35 * lean * v * v) + out * lean * long * v * v;
                let p = p + wide * (u - 0.5) * 2.0 * (1.0 - 0.9 * v);
                crate::corner(put.transform_point3(p), up, straw * k * (0.6 + 0.5 * v))
            });
        }
    }
}
