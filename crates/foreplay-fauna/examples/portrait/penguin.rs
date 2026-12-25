//! What only a penguin has: a flipper of flat bones, and the ground it stands
//! on, which is snow, a beach of pebbles, or the granite of the Cape.
//!
//! In a flipper the bones are pressed flat and stiff, and all its muscles but
//! two stay in the chest: only their sinews run out to the tip. Behind the
//! elbow sit two loose bones that guide the sinews of the stretchers. The
//! artery of the arm splits into a bundle that lies in a nest of veins, so
//! that warmth goes back into the body before it reaches the cold end. Places
//! are from general anatomy, not from a dissection.

use crate::flamingo_inside::{ARTERY, NERVE, VEIN};
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SOFT};
use crate::macaw::noise;
use crate::trace::{Matter, Tri};
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_fauna::Loft;
use foreplay_fauna::penguin::{Doing, Penguin, Wish};
use foreplay_fauna::seabird::Kind;
use std::f32::consts::{PI, TAU};

const WHITE: Vec3 = Vec3::new(0.74, 0.72, 0.68);

/// Shoulder, elbow, wrist and tip along the middle of its left flipper.
pub fn arm(kind: &Kind, body: &Loft) -> Option<[Vec3; 4]> {
    let f = kind.flipper?;
    let l = kind.blade(body);
    let [elbow, wrist] = f.joints;
    Some([0.0, elbow, wrist, f.long()].map(|s| middle(&l, s, 0.0)))
}

/// `x` from its hind edge, -1, to its front edge, 1.
fn middle(l: &Loft, s: f32, x: f32) -> Vec3 {
    // More than 0 round it is behind.
    let r = -x.clamp(-1.0, 1.0).asin();
    (l.at(s, r) + l.at(s, PI.copysign(r) - r)) * 0.5
}

/// Bones, sinews, vessels and nerves of a flipper. `shoulder` is where the arm
/// hangs in the body, on that side.
pub fn flipper(tris: &mut Vec<Tri>, kind: &Kind, body: &Loft, side: f32, shoulder: Vec3) {
    let Some(f) = kind.flipper else {
        return;
    };
    let l = kind.blade(body);
    let long = f.long();
    let [elbow, wrist] = f.joints;
    let flip = vec3(side, 1.0, 1.0);
    // Out of its broad face, in shares of its own thickness.
    let at = |s: f32, x: f32, y: f32| {
        let m = middle(&l, s, x);
        (m + (l.at(s, 0.0) - middle(&l, s, 0.0)) * y) * flip
    };
    // A flat bone: `rows` are place along, middle and half width across, and
    // half its thickness.
    let slab = |tris: &mut Vec<Tri>, rows: &[[f32; 4]]| {
        let n = rows.len() - 1;
        let row = |t: f32| {
            let x = t.clamp(0.0, 1.0) * n as f32;
            let i = (x as usize).min(n - 1);
            let g = x - i as f32;
            let get = |k: isize| rows[(i as isize + k).clamp(0, n as isize) as usize];
            let [p, q, r, s] = [get(-1), get(0), get(1), get(2)];
            [0, 1, 2, 3].map(|k| {
                0.5 * (2.0 * q[k]
                    + (r[k] - p[k]) * g
                    + (2.0 * p[k] - 5.0 * q[k] + 4.0 * r[k] - s[k]) * g * g
                    + (3.0 * q[k] - p[k] - 3.0 * r[k] + s[k]) * g * g * g)
            })
        };
        let skin = |u: f32, v: f32| {
            let [s, mid, half, thick] = row(v);
            let (y, x) = (u * TAU).sin_cos();
            // Round off either end.
            let end = (1.0 - (2.0 * v - 1.0).abs().powi(10)).max(0.0).sqrt();
            let bump = 1.0 + 0.05 * noise(vec2(v * 9.0, x * 2.0 + mid * 7.0));
            at(
                s,
                mid + half * x.signum() * x.abs().powf(0.8) * (0.25 + 0.75 * end),
                thick * y * end * bump,
            )
        };
        sheet(tris, BONE, 48, 90, |u, v| {
            let v = v.clamp(0.004, 0.996);
            let mut c = corner(skin(u, v), bent(skin, u, v), IVORY);
            let [s, mid, ..] = row(v);
            if c.n.dot(c.p - at(s, mid, 0.0)) < 0.0 {
                c.n = -c.n;
            }
            c.uv = vec2(u, v * 40.0);
            c
        });
    };
    let hand = long - wrist;
    let e = elbow;
    let fore = wrist - elbow;
    // The arm, with a head that turns in the shoulder.
    slab(
        tris,
        &[
            [-0.06 * long, 0.10, 0.30, 0.60],
            [0.20 * e, 0.12, 0.27, 0.42],
            [0.55 * e, 0.05, 0.26, 0.36],
            [0.86 * e, -0.02, 0.38, 0.38],
            [0.97 * e, -0.05, 0.42, 0.36],
        ],
    );
    // Radius in front, ulna behind it, a slit between them.
    for (x, w) in [(0.24, 0.17), (-0.22, 0.21)] {
        slab(
            tris,
            &[
                [e + 0.02 * fore, x, w * 1.1, 0.36],
                [e + 0.30 * fore, x * 1.12, w, 0.30],
                [e + 0.65 * fore, x * 1.12, w * 0.95, 0.30],
                [wrist - 0.05 * fore, x, w * 1.15, 0.34],
            ],
        );
    }
    // The two loose ones behind the elbow, and the wrist.
    for (s, x, w, r) in [
        (0.94 * e, -0.62, 0.13, 0.10),
        (e + 0.12 * fore, -0.60, 0.12, 0.09),
        (wrist + 0.02 * hand, 0.24, 0.17, 0.05),
        (wrist + 0.05 * hand, -0.40, 0.24, 0.09),
    ] {
        let d = r * 0.5 * long * 0.5;
        slab(
            tris,
            &[
                [s - d, x, w * 0.8, 0.30],
                [s, x, w, 0.34],
                [s + d, x, w * 0.7, 0.28],
            ],
        );
    }
    // The hand: three bones grown into one plate, then two rows of fingers.
    for (x, w, end) in [(0.20, 0.19, 0.47), (-0.20, 0.17, 0.50)] {
        slab(
            tris,
            &[
                [wrist + 0.06 * hand, x, w * 1.1, 0.40],
                [wrist + 0.22 * hand, x * 1.1, w * 0.9, 0.34],
                [wrist + 0.38 * hand, x * 1.1, w * 0.9, 0.34],
                [wrist + end * hand, x, w * 1.05, 0.38],
            ],
        );
    }
    for (from, to, x, w) in [
        (0.49, 0.70, 0.18, 0.20),
        (0.52, 0.74, -0.26, 0.16),
        (0.715, 0.95, 0.10, 0.19),
    ] {
        slab(
            tris,
            &[
                [wrist + from * hand, x, w * 1.05, 0.38],
                [wrist + (0.5 * (from + to)) * hand, x, w * 0.92, 0.36],
                [wrist + to * hand, x * 0.8, w * 0.45, 0.34],
            ],
        );
    }
    let mut c = Clay { tris, mm: 1.0 };
    let r = 0.018 * long;
    let head = at(-0.04 * long, 0.10, 0.0);
    c.egg(
        BONE,
        IVORY,
        shoulder.lerp(head, 0.72),
        [Vec3::X * 1.1 * r, Vec3::Y * 1.6 * r, Vec3::Z * 1.5 * r],
        0.02,
    );
    c.bone(shoulder, head, 1.2 * r);
    // What turns the arm sits on its root and no further out.
    for (x, y, colour) in [(0.45, 0.5, RED), (-0.45, 0.5, DEEP), (0.0, 0.9, RED)] {
        c.meat(
            colour,
            &[
                shoulder + vec3(0.0, 0.6 * r, x * 3.0 * r),
                at(0.04 * long, x, y),
                at(0.55 * e, 0.5 * x, 0.4),
            ],
            1.05 * r,
        );
    }
    // Sinews on both faces, out to the hand.
    for (x, y, end) in [
        (0.44, 0.52, 0.72),
        (0.02, 0.50, 0.93),
        (-0.44, 0.50, 0.70),
        (0.34, -0.52, 0.90),
        (-0.08, -0.50, 0.70),
    ] {
        let stop = wrist + end * hand;
        let way: Vec<Vec3> = (0..=16)
            .map(|k| {
                let t = k as f32 / 16.0;
                at(
                    0.12 * long + (stop - 0.12 * long) * t,
                    x * (1.0 - 0.35 * t) + 0.02 * (t * 14.0).sin(),
                    y,
                )
            })
            .collect();
        c.rod(BONE, WHITE, &way, |t| r * (0.24 - 0.14 * t));
    }
    // The bundle of small arteries between veins, along the arm bone, and what
    // goes on from there.
    for k in 0..7 {
        let x = -0.62 + 0.055 * k as f32;
        let colour = if k % 2 == 0 { VEIN } else { ARTERY };
        let way: Vec<Vec3> = (0..=12)
            .map(|i| {
                let t = i as f32 / 12.0;
                at(
                    0.03 * long + 0.92 * e * t,
                    x + 0.018 * (t * 21.0 + k as f32 * 1.7).sin(),
                    0.42 + 0.05 * (t * 17.0 + k as f32).cos(),
                )
            })
            .collect();
        c.rod(SOFT, colour, &way, |_| 0.15 * r);
    }
    for (x, colour, thick) in [
        (-0.72, VEIN, 0.24),
        (-0.64, ARTERY, 0.17),
        (0.72, VEIN, 0.18),
        (-0.56, NERVE, 0.13),
    ] {
        let way: Vec<Vec3> = (0..=20)
            .map(|i| {
                let t = i as f32 / 20.0;
                at(
                    e * 0.9 + (0.95 * long - 0.9 * e) * t,
                    x * (1.0 - 0.25 * t) + 0.03 * (t * 23.0 + x * 9.0).sin(),
                    0.30,
                )
            })
            .collect();
        c.rod(SOFT, colour, &way, |t| r * thick * (1.0 - 0.6 * t));
        // Side branches run across to the other edge.
        for i in 0..7 {
            let t = (i as f32 + 0.5) / 7.5;
            let s = e * 0.9 + (0.95 * long - 0.9 * e) * t;
            let twig: Vec<Vec3> = (0..=6)
                .map(|n| {
                    let u = n as f32 / 6.0;
                    at(
                        s + 0.05 * long * u,
                        x * (1.0 - 0.25 * t) * (1.0 - 0.85 * u) + 0.02 * (u * 11.0).sin(),
                        0.34,
                    )
                })
                .collect();
            c.rod(SOFT, colour, &twig, |t| r * thick * 0.42 * (1.0 - 0.7 * t));
        }
    }
}

/// Nearest stone and how far it is from the next: its number, and how far in
/// from its edge the place lies.
fn stone(p: Vec2) -> (f32, f32) {
    let c = p.floor();
    let own = |c: Vec2, k: f32| {
        let s = (c.x * 127.1 + c.y * 311.7 + k * 74.7).sin() * 43_758.547;
        s - s.floor()
    };
    let (mut a, mut b, mut id) = (9.0f32, 9.0f32, 0.0);
    for i in -1..=1 {
        for j in -1..=1 {
            let q = c + vec2(i as f32, j as f32);
            let at = q + 0.15 + 0.7 * vec2(own(q, 0.0), own(q, 1.0));
            let d = p.distance(at) * (0.85 + 0.35 * own(q, 2.0));
            if d < a {
                (b, a, id) = (a, d, own(q, 3.0));
            } else {
                b = b.min(d);
            }
        }
    }
    (id, b - a)
}

/// How high its land is, and its own colour, roughness and gloss there.
fn soil(who: AnimalEye, p: Vec2) -> (f32, Vec3, f32) {
    match who {
        AnimalEye::Emperor => {
            // Wind has cut the snow into low steps that lean one way.
            let w = vec2(p.x * 0.80 + p.y * 0.60, p.y * 0.80 - p.x * 0.60);
            let warp = w + 60.0 * noise(w * 0.004);
            let cut = noise(warp * vec2(0.0016, 0.0058));
            let lip = noise(warp * vec2(0.0042, 0.0150) + 9.0);
            let high = 34.0 * smooth(-0.35, 0.55, cut)
                + 11.0 * smooth(-0.1, 0.35, lip)
                + 2.4 * noise(p * 0.030)
                + 0.9 * noise(p * 0.11)
                + 0.45 * noise(p * 0.45);
            let old = smooth(0.2, -0.5, cut);
            (
                high,
                vec3(0.86, 0.885, 0.91).lerp(vec3(0.70, 0.79, 0.88), 0.35 * old)
                    * (0.98 + 0.03 * noise(p * 0.9)),
                0.75,
            )
        }
        AnimalEye::King => {
            let q = p * 0.030 + 0.5 * vec2(noise(p * 0.02), noise(p * 0.02 + 7.0));
            let (a, da) = stone(q);
            let (b, db) = stone(p * 0.085 + 31.0);
            let big = a > 0.45;
            let (id, d, size) = if big { (a, da, 13.0) } else { (b, db, 4.8) };
            let dome = smooth(0.0, 0.42, d).sqrt();
            let grey = vec3(0.115, 0.118, 0.120).lerp(vec3(0.27, 0.255, 0.23), (id * 7.3).fract());
            let tint = if (id * 31.0).fract() > 0.84 {
                vec3(0.30, 0.21, 0.15)
            } else {
                grey
            };
            let sand = vec3(0.105, 0.092, 0.078);
            (
                size * dome + 10.0 * noise(p * 0.004) + 0.25 * noise(p * 0.4),
                sand.lerp(tint, smooth(0.02, 0.14, d)) * (0.92 + 0.12 * noise(p * 0.22)),
                0.52,
            )
        }
        _ => {
            // Weathered granite: grains of three stones, orange lichen.
            let (id, _) = stone(p * 0.33);
            let grain = match (id * 10.0) as u32 {
                0 | 1 => vec3(0.095, 0.090, 0.085),
                2..=4 => vec3(0.46, 0.355, 0.29),
                _ => vec3(0.47, 0.445, 0.40),
            };
            let rough = noise(p * 0.018) + 0.5 * noise(p * 0.05) + 0.3 * noise(p * 0.13);
            let moss = noise(p * 0.0105 + 3.0) + 0.55 * noise(p * 0.045) + 0.30 * noise(p * 0.17);
            let crust = smooth(0.42, 0.62, moss);
            let pale = smooth(
                0.40,
                0.70,
                noise(p * 0.013 + 40.0) + 0.5 * noise(p * 0.07 + 8.0),
            );
            (
                26.0 * noise(p * 0.0042) + 3.6 * rough + 0.7 * noise(p * 0.5) + 0.8 * crust,
                (grain * (0.80 + 0.16 * rough))
                    .lerp(vec3(0.42, 0.42, 0.37), 0.7 * pale)
                    .lerp(
                        vec3(0.55, 0.27, 0.035) * (0.9 + 0.2 * noise(p * 0.3)),
                        0.85 * crust,
                    ),
                0.70,
            )
        }
    }
}

pub fn look(who: AnimalEye, p: Vec3, n: Vec3) -> Matter {
    let (_, colour, rough) = soil(who, vec2(p.x, p.z));
    let snow = who == AnimalEye::Emperor;
    Matter {
        colour,
        through: if snow {
            vec3(0.05, 0.08, 0.11)
        } else {
            Vec3::ZERO
        },
        rough,
        gloss: if snow { 0.03 } else { 0.035 },
        n,
        film: Vec2::ZERO,
    }
}

/// Land all round it, `at` the height of its soles. Under its feet it is
/// nearly even.
pub fn land(
    tris: &mut Vec<Tri>,
    kind_: u16,
    who: AnimalEye,
    at: Vec3,
    wide: f32,
    far: f32,
) -> impl Fn(Vec3) -> f32 + use<> {
    let here = {
        // The mean of where it stands.
        let n = 40;
        (0..n * n)
            .map(|i| {
                let q = vec2((i % n) as f32, (i / n) as f32) / n as f32 - 0.5;
                soil(who, vec2(at.x, at.z) + q * wide).0
            })
            .sum::<f32>()
            / (n * n) as f32
    };
    let high = move |p: Vec3| at.y + soil(who, vec2(p.x, p.z)).0 - here;
    let place = move |u: f32, v: f32| {
        let (s, c) = (u * TAU).sin_cos();
        let r = v * v * far;
        let p = at + vec3(c * r, 0.0, s * r);
        p.with_y(high(p))
    };
    sheet(tris, kind_, 1500, 1100, |u, v| {
        let p = place(u, v);
        let e = 0.6 + 0.0016 * p.distance(at);
        let up = |d: Vec3| (high(p + d * e) - high(p - d * e)) / (2.0 * e);
        let n = vec3(-up(Vec3::X), 1.0, -up(Vec3::Z)).normalize();
        corner(p, n, Vec3::ZERO)
    });
    high
}

/// What lies behind it, out of focus.
pub fn behind(who: AnimalEye, d: Vec3) -> Vec3 {
    let a = d.x.atan2(d.z);
    let el = d.y / vec2(d.x, d.z).length().max(1.0e-3);
    let soft = |x: f32, s: f32| smooth(-s, s, x);
    match who {
        AnimalEye::Emperor => {
            let sky = vec3(0.74, 0.80, 0.86).lerp(vec3(0.33, 0.50, 0.74), smooth(0.0, 0.55, el));
            // A shelf of ice with blue clefts.
            let top =
                0.075 + 0.018 * noise(vec2(a * 5.0, 1.0)) + 0.008 * noise(vec2(a * 19.0, 4.0));
            let cleft = noise(vec2(a * 26.0, el * 9.0)) + 0.5 * noise(vec2(a * 61.0, el * 14.0));
            let ice = vec3(0.66, 0.76, 0.85).lerp(vec3(0.34, 0.54, 0.72), smooth(-0.2, 1.0, cleft))
                * (0.86 + 1.6 * el.max(0.0));
            let snow = vec3(0.80, 0.84, 0.88);
            snow.lerp(
                ice.lerp(sky, soft(el - top, 0.006)),
                soft(el - 0.012, 0.006),
            )
        }
        AnimalEye::King => {
            let sky = vec3(0.66, 0.71, 0.75).lerp(vec3(0.42, 0.52, 0.62), smooth(0.0, 0.6, el));
            let hill = |k: f32, base: f32, h: f32| {
                base + h * (noise(vec2(a * 2.1 + k, k)) + 0.4 * noise(vec2(a * 6.3, k + 2.0)))
            };
            let far = vec3(0.30, 0.36, 0.42).lerp(
                vec3(0.74, 0.77, 0.80),
                smooth(
                    0.1,
                    0.6,
                    noise(vec2(a * 17.0, el * 26.0)) + 6.0 * (el - 0.12),
                ),
            );
            // Slanted, or the lattice of the noise shows as squares.
            let lean = |k: f32| {
                noise(vec2(a * 0.8 + el * 1.1, el * 1.9 - a * 0.6) * k)
                    + 0.6 * noise(vec2(a * 0.5 - el * 1.6, el * 1.2 + a * 0.9) * k * 1.9)
            };
            let tuft = 0.8 * lean(17.0) + 0.5 * lean(41.0);
            let near =
                vec3(0.085, 0.105, 0.036).lerp(vec3(0.27, 0.255, 0.105), smooth(-0.8, 0.9, tuft));
            let c = far.lerp(sky, soft(el - hill(3.0, 0.17, 0.06), 0.008));
            near.lerp(c, soft(el - hill(8.0, 0.045, 0.030), 0.007))
        }
        _ => {
            let sky = vec3(0.70, 0.76, 0.80).lerp(vec3(0.36, 0.54, 0.76), smooth(0.0, 0.6, el));
            let f = 1.0 / (0.02 - el.min(0.0));
            let swell = noise(vec2(a * 9.0, f * 1.3)) + 0.5 * noise(vec2(a * 23.0, f * 2.9));
            let sea =
                vec3(0.055, 0.150, 0.180).lerp(vec3(0.16, 0.30, 0.33), smooth(-0.8, 1.0, swell));
            let sea = sea.lerp(Vec3::splat(0.72), 0.7 * smooth(0.75, 1.15, swell));
            let hill =
                0.022 + 0.020 * (noise(vec2(a * 2.6, 6.0)) + 0.4 * noise(vec2(a * 9.0, 2.0)));
            let c = vec3(0.36, 0.45, 0.55).lerp(sky, soft(el - hill, 0.004));
            sea.lerp(c, soft(el, 0.004))
        }
    }
}

/// One of twelve moments of its life, from the side: on land, or of one beat
/// under water. The last kind is one that only stands.
pub fn moment(kind: &'static Kind, i: usize, what: u8) -> Penguin {
    let to = vec3(60.0, 0.0, 20.0);
    let mut one = Penguin::new(kind, Vec3::ZERO, if what == 2 { 0.0 } else { 1.2 }, 0.3);
    let dt = 1.0 / 60.0;
    if what == 1 {
        one.at.y = -3.0;
        one.doing = Doing::Flying;
        one.wish = Wish::Dive {
            to: to - Vec3::Y * 3.0,
        };
        for _ in 0..150 {
            one.step(dt, |_| -9.0, |_| 0.0);
        }
        one.phase = i as f32 / 12.0;
        one.at = Vec3::ZERO;
        return one;
    }
    if what == 2 || i == 0 {
        one.look = Vec2::ZERO;
        return one;
    }
    let high = one.at.y;
    if i < 5 {
        one.wish = Wish::Walk { to };
        for _ in 0..120 {
            one.step(dt, |_| 0.0, |_| -9.0);
        }
        one.phase = i as f32 / 4.0 - 0.17;
    } else if i < 11 {
        one.wish = Wish::Slide { to };
        for _ in 0..[24, 38, 50, 160, 190, 215][i - 5] {
            one.step(dt, |_| 0.0, |_| -9.0);
        }
    } else {
        one.at.y = 0.0;
        one.doing = Doing::Floating;
        one.wish = Wish::Float { to };
        for _ in 0..150 {
            one.step(dt, |_| -9.0, |_| 0.0);
        }
    }
    one.at = vec3(0.0, one.at.y.min(high), 0.0);
    one
}

/// One on the move for a picture of its whole coat: on its belly in the snow,
/// or flying under water. Its soles stand at the height of the table's.
pub fn mover(kind: &'static Kind, part: &str) -> Option<Penguin> {
    kind.flipper?;
    let foot = kind.legs.foot.y * 0.001;
    let mut one = Penguin::new(kind, Vec3::Y * foot, 0.0, 0.3);
    let dt = 1.0 / 60.0;
    let to = vec3(0.0, foot, 90.0);
    match part {
        "slide" => {
            one.wish = Wish::Slide { to };
            for _ in 0..214 {
                one.step(dt, |_| foot, |_| -9.0);
            }
            one.phase = 0.16;
        }
        "swim" | "turn" => {
            one.at.y = foot;
            one.doing = Doing::Flying;
            let side = if part == "turn" { 90.0 } else { 0.0 };
            one.wish = Wish::Dive {
                to: to + vec3(side, 0.0, 0.0),
            };
            for _ in 0..if side > 0.0 { 40 } else { 150 } {
                one.step(dt, |_| -9.0, |_| 9.0);
            }
            one.phase = if part == "turn" { 0.02 } else { 0.42 };
            one.at.y = foot;
            one.yaw = 0.0;
        }
        _ => return None,
    }
    (one.at.x, one.at.z) = (0.0, 0.0);
    Some(one)
}

/// The sea from below: bright where the sky comes in through its top, rays
/// that fan down from there, and blue that goes dark.
pub fn deep(d: Vec3) -> Vec3 {
    let el = d.y.clamp(-1.0, 1.0);
    let blue = vec3(0.004, 0.030, 0.062).lerp(vec3(0.030, 0.170, 0.250), smooth(-0.7, 0.45, el));
    let a = d.x.atan2(d.z);
    let rays = noise(vec2(a * 16.0 + el * 2.0, 3.0)) + 0.6 * noise(vec2(a * 37.0 + el * 3.0, 8.0));
    let blue = blue * (1.0 + 0.30 * smooth(0.0, 1.0, rays) * smooth(-0.35, 0.5, el));
    // The window of the sky, broken by waves.
    let p = vec2(d.x, d.z) / d.y.abs().max(0.05);
    let waves = noise(p * 3.0) + 0.5 * noise(p * 8.0 + 4.0);
    let window = smooth(0.52, 0.80, el + 0.10 * waves);
    blue.lerp(vec3(0.45, 0.72, 0.80), window)
}
