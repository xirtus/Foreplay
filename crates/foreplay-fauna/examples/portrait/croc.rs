//! The crocodile and the alligator for the path tracer, on a bank of mud.

use crate::eye;
use crate::trace::{Corner, Matter, Rng, Tri};
use bevy_math::{Affine3A, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::croc::{BALL, CLEAR, Croc, Hide, Stance, both, cells};
use foreplay_fauna::shape::{flow, nets, noise};
use std::f32::consts::TAU;

const HIDE: u16 = 2;
const WATER: u16 = 3;
const MUD: u16 = 4;
const GRASS: u16 = 5;
const TOOTH: u16 = 6;

pub struct Beast {
    pub tris: Vec<Tri>,
    pub hide: Hide,
    put: Affine3A,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Beast {
    /// Its eyes, its head and its body each as `fine` as told; a cell of 0
    /// leaves that part out. All of it is moved by `put`.
    pub fn new(who: Croc, stance: Stance, fine: [f32; 3], put: Affine3A) -> Self {
        let mut tris = Vec::new();
        let hide = Hide::new(who, stance);
        let h = who.long();
        let far = |p: Vec3| hide.far(p);
        let round = 0.085 * h;
        let eye = |p: Vec3| (both(hide.to_head(p)) - who.eye_at()).length() * h < round;
        let face = |p: Vec3| hide.to_head(p).z > -1.02;
        let mut lay = |low: Vec3, high: Vec3, cell: f32, keep: &dyn Fn(Vec3) -> bool| {
            let skin = nets(low, high, cell, &far);
            let own: Vec<(Vec3, f32)> = skin.p.iter().map(|&p| hide.dye(p)).collect();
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
        let tip = hide.from_head(Vec3::ZERO);
        if fine[2] > 0.0 {
            // In pieces along it, or the nets grow too large.
            let (mut z, end) = (tip.z - 0.92 * h, -4.95 * h);
            while z > end {
                let to = z - 0.8 * h;
                lay(
                    vec3(-1.35 * h, -0.02, to - 0.02),
                    vec3(1.35 * h, 0.90 * h, z + 0.02),
                    fine[2],
                    &|p| !face(p) && p.z <= z && p.z > to,
                );
                z = to;
            }
        }
        let side = Vec3::X * 0.30 * h;
        let middle = hide.from_head(vec3(0.0, 0.0, -0.5));
        lay(
            middle - side * 1.3 - vec3(0.0, 0.27, 0.60) * h,
            middle + side * 1.3 + vec3(0.0, 0.27, 0.56) * h,
            fine[1],
            &|p| face(p) && !eye(p),
        );
        for s in [-1.0f32, 1.0] {
            let at = hide.from_head(who.eye_at() * vec3(s, 1.0, 1.0));
            lay(at - round * 1.15, at + round * 1.15, fine[0], &eye);
        }
        let place = |q: Vec3| put.transform_point3(hide.from_head(q));
        for s in [-1.0f32, 1.0] {
            let side = vec3(s, 1.0, 1.0);
            eye::set(
                &mut tris,
                who.sight(),
                who.eye_at() * side,
                [who.gaze() * side, Vec3::Z],
                [BALL * who.eyed(), CLEAR * who.eyed()],
                place,
            );
            // Each tooth a bent cone, ivory, stained at the root.
            for (root, end, thick) in who.teeth() {
                let long = end - root;
                let (x, y) = long.normalize().any_orthonormal_pair();
                crate::sheet(&mut tris, TOOTH, 14, 10, |u, v| {
                    let a = u * TAU;
                    let out = x * a.cos() + y * a.sin();
                    let r = thick * (1.0 - v).powf(0.5).max(0.02);
                    let bow = Vec3::NEG_X * 0.10 * long.length() * (v * v);
                    let q = root + long * v + bow + out * r;
                    // Stained by old meat and mud, most at the root.
                    let stain = 0.22 * noise(q * vec3(90.0, 30.0, 90.0));
                    let old = who == foreplay_fauna::croc::Croc::Crocodile;
                    let (base, point) = if old {
                        (vec3(0.20, 0.076, 0.022), vec3(0.50, 0.32, 0.135))
                    } else {
                        {
                            // Those behind are yellow, the great ones in front white.
                            let old = smooth(-0.34, -0.46, root.z);
                            (
                                vec3(0.50, 0.38, 0.22).lerp(vec3(0.36, 0.20, 0.07), old),
                                vec3(0.72, 0.66, 0.52).lerp(vec3(0.56, 0.40, 0.19), old),
                            )
                        }
                    };
                    let c = base.lerp(point, smooth(0.25, 1.05, v + stain));
                    let n = (out + long.normalize() * 0.25).normalize();
                    crate::corner(
                        place(q * side),
                        (place((q + n * 0.01) * side) - place(q * side)).normalize(),
                        c,
                    )
                });
            }
        }
        Self { tris, hide, put }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let near = smooth(0.0040, 0.0006, fine);
        let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| Matter {
            colour,
            through: Vec3::ZERO,
            rough,
            gloss,
            n,
            film: Vec2::ZERO,
        };
        Some(match kind {
            HIDE => {
                let q = self.put.inverse().transform_point3(c.p);
                let e = 0.000_30;
                let lean = |v: Vec3| self.hide.wrinkle(q + v * e) - self.hide.wrinkle(q - v * e);
                let bump = if near > 0.0 {
                    vec3(lean(Vec3::X), lean(Vec3::Y), lean(Vec3::Z)) / (2.0 * e)
                } else {
                    Vec3::ZERO
                };
                let bump = self.put.transform_vector3(bump);
                let bump = bump - c.n * bump.dot(c.n);
                // Its marks are finer than the net.
                let (colour, wet) = if near > 0.0 {
                    self.hide.dye(q)
                } else {
                    (c.colour, c.uv.x)
                };
                let dust = 1.0 + 0.16 * noise(q * 420.0) * near + 0.10 * noise(q * 90.0);
                plain(
                    colour * dust,
                    0.56 - 0.38 * wet + 0.07 * noise(q * 60.0),
                    // Down in the black folds no sky is mirrored.
                    0.038 * (colour.y / 0.030).clamp(0.10, 1.0),
                    (c.n - bump * 0.9 * near + flow(q * 800.0) * 0.05 * near).normalize(),
                )
            }
            TOOTH => Matter {
                through: c.colour * 0.10,
                ..plain(
                    c.colour * (1.0 + 0.10 * noise(c.p * 700.0)),
                    0.26,
                    0.045,
                    c.n,
                )
            },
            WATER => plain(c.colour, 0.045, 0.020, c.n),
            MUD => plain(
                c.colour * (1.0 + 0.25 * near * noise(c.p * 260.0) + 0.14 * noise(c.p * 44.0)),
                0.88 - 0.55 * c.uv.x,
                0.030,
                (c.n + flow(c.p * 120.0) * 0.22 * near).normalize(),
            ),
            GRASS => Matter {
                through: c.colour * 0.45,
                ..plain(c.colour, 0.55, 0.035, c.n)
            },
            _ => return None,
        })
    }
}

/// How high the bank is under and round the animal: it lies in its own bed.
fn bank(p: Vec2, shore: f32) -> f32 {
    let q = vec3(p.x, 0.0, p.y);
    let far = smooth(0.4, 1.5, p.length());
    let own = 0.022 * noise(q * 2.1 + 3.0)
        + 0.011 * noise(q * 6.5)
        + 0.0050 * noise(q * 19.0)
        + 0.0022 * noise(q * 55.0);
    // Where it dried it broke into plates that curl a little at their edges.
    let (gap, _) = cells(vec3(p.x, 0.0, p.y) * 7.5 + 0.16 * flow(q * 9.0));
    let on = smooth(-0.35, 0.25, noise(q * 1.1 + 5.0)) * smooth(-0.15, -0.6, shore);
    let cracks = on * (0.0060 * smooth(0.30, 0.09, gap) - 0.0230 * smooth(0.075, 0.02, gap));
    -0.004 + own * (0.55 + 0.45 * far) + cracks - 0.16 * smooth(0.0, 1.5, shore)
}

/// The bank, the water behind it and what grows there. `ahead` is the way the
/// camera looks, `shore` how far behind the middle the water starts.
pub fn setting(tris: &mut Vec<Tri>, ahead: Vec3, shore: f32, green: f32, rng: &mut Rng) {
    let ahead = vec3(ahead.x, 0.0, ahead.z).normalize();
    let side = ahead.cross(Vec3::Y);
    let at = |x: f32, z: f32| side * x + ahead * z;
    let line = |x: f32, z: f32| z - shore - 0.25 * noise(vec3(x * 0.7, 0.0, 4.0));
    let level = -0.055;
    crate::sheet(tris, MUD, 2100, 1500, |u, v| {
        let (x, z) = ((u - 0.5) * 9.0, -4.2 + (shore + 6.2) * v);
        let y = |x: f32, z: f32| {
            let p = at(x, z);
            bank(vec2(p.x, p.z), line(x, z))
        };
        let e = 0.004;
        let n = side * (y(x - e, z) - y(x + e, z))
            + Vec3::Y * 2.0 * e
            + ahead * (y(x, z - e) - y(x, z + e));
        let own = noise(vec3(x * 1.9, 9.0, z * 1.9)) + 0.5 * noise(vec3(x * 6.0, 2.0, z * 6.0));
        let damp = smooth(0.075, 0.0, y(x, z) - level + 0.018 * own).max(0.30 + 0.25 * own);
        let dry = vec3(0.285, 0.215, 0.140) * (1.0 + 0.14 * own);
        let mut c = crate::corner(
            at(x, z) + Vec3::Y * y(x, z),
            n.normalize(),
            dry.lerp(vec3(0.090, 0.066, 0.043), damp),
        );
        c.uv = vec2(damp.clamp(0.0, 1.0), 0.0);
        c
    });
    let wave = |p: Vec3| {
        0.0030 * noise(vec3(p.x * 5.0, 1.0, p.z * 5.0))
            + 0.0012 * noise(vec3(p.x * 17.0, 4.0, p.z * 17.0))
    };
    crate::sheet(tris, WATER, 700, 500, |u, v| {
        let p = at((u - 0.5) * 26.0, shore - 0.6 + 14.0 * v * v);
        let e = 0.006;
        let d = |w: Vec3| (wave(p + w * e) - wave(p - w * e)) / (2.0 * e);
        crate::corner(
            p + Vec3::Y * (level + wave(p)),
            vec3(-d(Vec3::X), 1.0, -d(Vec3::Z)).normalize(),
            vec3(0.060, 0.050, 0.028).lerp(vec3(0.030, 0.034, 0.016), green),
        )
    });
    // Pebbles, and dry stalks the river left.
    let high = |x: f32, z: f32| {
        let p = at(x, z);
        bank(vec2(p.x, p.z), line(x, z))
    };
    for k in 0..1500 {
        let (x, z) = ((rng.next() - 0.5) * 7.0, -3.4 + (shore + 3.2) * rng.next());
        if noise(vec3(x * 1.3, 40.0, z * 1.3)) < 0.55 * rng.next() - 0.25 {
            continue;
        }
        let root = at(x, z) + Vec3::Y * high(x, z);
        if k % 3 > 0 {
            let r = 0.004 + 0.016 * rng.next().powi(4);
            let (a, f) = (rng.next() * TAU, 0.45 + 0.4 * rng.next());
            let tint = vec3(0.24, 0.19, 0.135) * (0.55 + 0.8 * rng.next());
            crate::sheet(tris, MUD, 14, 8, |u, v| {
                let (s, c) = (u * TAU).sin_cos();
                let (t, y) = (v * std::f32::consts::PI).sin_cos();
                let n = vec3(c * t, y, s * t);
                let bump = 1.0 + 0.22 * noise(n * 1.6 + k as f32);
                let q = vec3(n.x * 1.25, n.y * f, n.z) * r * bump;
                let q = vec3(
                    q.x * a.cos() + q.z * a.sin(),
                    q.y,
                    q.z * a.cos() - q.x * a.sin(),
                );
                let mut c = crate::corner(
                    root + q + Vec3::Y * r * f * 0.35,
                    vec3(n.x, n.y / f, n.z).normalize(),
                    tint,
                );
                c.n = vec3(
                    c.n.x * a.cos() + c.n.z * a.sin(),
                    c.n.y,
                    c.n.z * a.cos() - c.n.x * a.sin(),
                );
                c
            });
        } else {
            let a = rng.next() * TAU;
            let way = vec3(a.cos(), 0.0, a.sin());
            let (long, thick) = (
                0.05 + 0.32 * rng.next().powi(2),
                0.0012 + 0.0022 * rng.next(),
            );
            let bow = 0.12 * (rng.next() - 0.5);
            let tint = vec3(0.34, 0.255, 0.130) * (0.5 + 0.7 * rng.next());
            crate::sheet(tris, GRASS, 6, 12, |u, v| {
                let p = root
                    + way * long * (v - 0.5)
                    + way.cross(Vec3::Y) * bow * long * (v * 3.0).sin();
                let y = bank(vec2(p.x, p.z), line(p.dot(side), p.dot(ahead)));
                let p = vec3(p.x, y.max(root.y - 0.006) + thick + 0.004, p.z);
                let (s, c) = (u * TAU).sin_cos();
                let n = way.cross(Vec3::Y) * c + Vec3::Y * s;
                crate::corner(p + n * thick, n, tint)
            });
        }
    }
    for _ in 0..3800 {
        // Reeds over there, and a few tufts on this side.
        let z = shore + 7.0 + 5.0 * rng.next();
        let x = (rng.next() - 0.5) * 17.0;
        let thick = noise(vec3(x * 0.7, 21.0, z * 0.7));
        if thick < 0.5 * rng.next() - 0.45 {
            continue;
        }
        let tall = (0.45 + 0.8 * rng.next()) * (0.7 + 0.5 * thick);
        let straw = vec3(0.36, 0.29, 0.125).lerp(
            vec3(0.115, 0.165, 0.045),
            (0.3 + 0.6 * green + 0.4 * (rng.next() - 0.5)).clamp(0.0, 1.0),
        );
        for _ in 0..8 {
            let (a, lean) = (rng.next() * TAU, 0.10 + 0.4 * rng.next());
            let out = vec3(a.cos(), 0.0, a.sin());
            let long = tall * (0.6 + 0.5 * rng.next());
            let root = at(x, z) + Vec3::Y * level + out * 0.05 * rng.next();
            let wide = out.cross(Vec3::Y) * (0.004 + 0.004 * rng.next());
            let k = 0.75 + 0.5 * rng.next();
            crate::sheet(tris, GRASS, 1, 5, |u, v| {
                let p =
                    root + Vec3::Y * long * (v - 0.3 * lean * v * v) + out * lean * long * v * v;
                crate::corner(
                    p + wide * (u - 0.5) * 2.0 * (1.0 - 0.9 * v),
                    (-ahead + Vec3::Y * 0.5).normalize(),
                    straw * k * (0.6 + 0.5 * v),
                )
            });
        }
    }
}
