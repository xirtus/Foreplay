//! Seals hauled out at low tide, on rock hung with weed.

use crate::eye;
use crate::otter::WHISKER;
use crate::sealion::{self, SEA, SHELL, sea};
use crate::trace::{Corner, Lens, Matter, Rng, Scene, Tri};
use crate::{corner, save, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::elephant_seal::{BULL, COW, FAWN, PUP, SCARRED, SLEEK};
use foreplay_fauna::sea_lion::{LION, TAWNY};
use foreplay_fauna::seal::{Coat, HARBOUR, Kind, Oar, Posture, SILVER, dots};
use foreplay_fauna::shape::{Skin, flow, nets, noise};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

const HAIR: u16 = 1;
const HIDE: u16 = 2;
const ROCK: u16 = 3;
const WEED: u16 = 5;
const CLAW: u16 = 7;
const SAND: u16 = 9;

pub fn called(what: &str) -> bool {
    what == "seal"
        || what.starts_with("seal-")
        || what.starts_with("elephant-")
        || what.starts_with("sealion")
}

/// The rock without its grain.
fn bed(p: Vec2) -> f32 {
    let n = |k: f32, o: f32| noise(vec3(p.x * k, o, p.y * k));
    -0.10 * smooth(0.45, 1.3, p.x)
        - 0.9 * smooth(1.1, 2.6, p.x)
        - 0.5 * smooth(-1.3, -2.6, p.x)
        - 0.10 * smooth(0.35, 0.9, p.y)
        - 0.6 * smooth(0.8, 2.0, p.y + 0.3 * n(1.3, 8.0))
        - 0.9 * smooth(0.6, 2.0, -p.y + 0.3 * n(1.5, 3.0))
        + 0.012 * n(3.0, 1.0)
}

fn stone(p: Vec2) -> f32 {
    let n = |k: f32, o: f32| noise(vec3(p.x * k, o, p.y * k));
    let crack = smooth(0.09, 0.0, (n(4.1, 11.0) + 0.35 * n(11.0, 12.0)).abs());
    // The rock keeps below what lies on it.
    bed(p) - 0.006
        + 0.020 * n(7.0, 2.0).min(0.2)
        + 0.010 * n(21.0, 4.0).min(0.25)
        + 0.0045 * n(55.0, 6.0)
        + 0.0022 * n(130.0, 7.0)
        + 0.0009 * n(330.0, 9.0)
        - 0.035 * crack
}

/// Chest on the rock, head up, looking about.
fn resting() -> Posture {
    let head = vec3(0.545, 0.445, 0.055);
    let turn = Quat::from_rotation_y(-0.42) * Quat::from_rotation_z(0.05);
    let back = turn * vec3(-1.0, -0.42, 0.0);
    let way = [
        head,
        head + back * 0.13,
        vec3(0.345, 0.285, 0.010),
        vec3(0.200, 0.195, 0.0),
        vec3(0.020, 0.170, -0.005),
        vec3(-0.250, 0.172, -0.010),
        vec3(-0.500, 0.150, 0.0),
        vec3(-0.720, 0.135, 0.020),
        vec3(-0.880, 0.165, 0.040),
    ];
    let fore = |s: f32| {
        Oar::new(
            vec3(0.200, 0.105, 0.150 * s),
            vec3(0.10, -0.62, 0.62 * s),
            vec3(0.95, 0.0, 0.12 * s),
            1.0,
        )
    };
    let hind = |s: f32| {
        Oar::new(
            vec3(-0.850, 0.160, 0.040 + 0.022 * s),
            vec3(-1.0, 0.24, 0.06 * s),
            vec3(0.10, 1.0, 0.25 * s),
            0.0,
        )
    };
    Posture::new(
        HARBOUR,
        (turn, head),
        &way,
        [fore(-1.0), fore(1.0), hind(-1.0), hind(1.0)],
        Some(bed),
    )
}

/// Damp sand that falls to the sea behind.
fn sand(p: Vec2) -> f32 {
    let n = |k: f32, o: f32| noise(vec3(p.x * k, o, p.y * k));
    -0.055 * (-p.y - 1.5).max(0.0) + 0.035 * n(0.55, 21.0) + 0.012 * n(1.7, 22.0)
}

fn grains(p: Vec2) -> f32 {
    let n = |k: f32, o: f32| noise(vec3(p.x * k, o, p.y * k));
    // Ploughed by flippers, dimpled by feet and rain.
    let much = 0.5 + 0.5 * n(0.8, 25.0);
    sand(p) + 0.030 * n(3.1, 23.0) * much + 0.016 * n(8.0, 24.0) * much
        - 0.018 * smooth(0.2, 0.7, n(5.5, 26.0))
        + 0.005 * n(27.0, 27.0)
        + 0.0022 * n(80.0, 28.0)
        + 0.0010 * n(240.0, 29.0)
}

/// Up on its fore flippers as the harbour seal, on sand.
fn alert(kind: Kind) -> Posture {
    let k = kind.size;
    let all = resting();
    let head = vec3(0.545 * k, 0.455 * k, 0.055 * k);
    let turn = Quat::from_rotation_y(-0.62) * Quat::from_rotation_z(0.02);
    let back = turn * vec3(-1.0, -0.42, 0.0);
    let way = [
        head,
        head + back * 0.13 * k,
        vec3(0.345, 0.285, 0.010) * k,
        vec3(0.200, 0.200, 0.0) * k,
        vec3(0.020, 0.150, -0.005) * k,
        vec3(-0.250, 0.146, -0.010) * k,
        vec3(-0.500, 0.116, 0.0) * k,
        vec3(-0.720, 0.076, 0.020) * k,
        vec3(-0.900, 0.080, 0.040) * k,
    ];
    let oars = [0, 1, 2, 3].map(|i| {
        let o = all.oars[i];
        let s = if i % 2 == 1 { 1.0 } else { -1.0 };
        if i < 2 {
            Oar::new(
                o.root * k,
                vec3(0.02, -0.40, 0.70 * s),
                vec3(0.95, 0.0, 0.10 * s),
                1.2 / k,
            )
        } else {
            Oar::new(
                vec3(-0.865, 0.082, 0.040 + 0.022 * s) * k,
                vec3(-1.0, 0.02, 0.10 * s),
                vec3(0.10, 1.0, 0.45 * s),
                0.0,
            )
        }
    });
    Posture::new(kind, (turn, head), &way, oars, Some(sand))
}

/// A bull at ease: the head just off the sand, the trunk hanging to it.
fn lounging(kind: Kind) -> Posture {
    let head = vec3(1.55, 0.600, 0.10);
    let turn = Quat::from_rotation_y(-0.40) * Quat::from_rotation_z(-0.06);
    let back = turn * vec3(-1.0, -0.30, 0.0);
    let way = [
        head,
        head + back * 0.32,
        vec3(0.95, 0.470, 0.015),
        vec3(0.60, 0.415, 0.0),
        vec3(0.05, 0.405, -0.01),
        vec3(-0.60, 0.395, -0.02),
        vec3(-1.20, 0.330, 0.0),
        vec3(-1.75, 0.225, 0.03),
        vec3(-2.12, 0.180, 0.08),
        vec3(-2.30, 0.150, 0.10),
    ];
    let fore = |s: f32| {
        Oar::new(
            vec3(0.56, 0.235, 0.41 * s),
            vec3(-0.42, -0.50, 0.62 * s),
            vec3(0.90, 0.0, 0.55 * s),
            0.55,
        )
    };
    let hind = |s: f32| {
        Oar::new(
            vec3(-2.22, 0.155, 0.10 + 0.06 * s),
            vec3(-1.0, 0.0, 0.14 * s),
            vec3(0.10, 1.0, 0.45 * s),
            0.0,
        )
    };
    Posture::new(
        kind,
        (turn, head),
        &way,
        [fore(-1.0), fore(1.0), hind(-1.0), hind(1.0)],
        Some(sand),
    )
}

/// A sea lion sits up on its fore flippers, the hind ones turned forward.
fn sitting(kind: Kind) -> Posture {
    let head = vec3(0.430, 0.760, 0.030);
    let turn = Quat::from_rotation_y(-0.38) * Quat::from_rotation_z(0.06);
    let back = turn * vec3(-1.0, -0.55, 0.0);
    let way = [
        head,
        head + back * 0.10,
        vec3(0.265, 0.560, 0.0),
        vec3(0.170, 0.425, 0.0),
        vec3(0.030, 0.345, 0.0),
        vec3(-0.180, 0.285, 0.0),
        vec3(-0.410, 0.230, 0.0),
        vec3(-0.620, 0.170, 0.0),
        vec3(-0.760, 0.125, 0.0),
    ];
    let fore = |s: f32| {
        Oar::new(
            vec3(0.150, 0.265, 0.094 * s),
            vec3(0.02, -1.0, 0.16 * s),
            vec3(0.88, 0.0, 0.48 * s),
            0.0,
        )
        .bent([-1.52 * s, 0.185, 0.10], kind.fore.sweep)
    };
    let hind = |s: f32| {
        Oar::new(
            vec3(-0.600, 0.120, 0.085 * s),
            vec3(0.62, -0.12, 0.76 * s),
            vec3(0.76, 0.0, -0.62 * s),
            0.0,
        )
    };
    Posture::new(
        kind,
        (turn, head),
        &way,
        [fore(-1.0), fore(1.0), hind(-1.0), hind(1.0)],
        Some(sealion::bed),
    )
}

pub struct Seal {
    pub tris: Vec<Tri>,
    pose: Posture,
    wet: f32,
    /// 1 with hairs, 0 without.
    furred: f32,
}

impl Seal {
    /// Nothing of it yet but how it lies.
    pub fn empty(pose: Posture) -> Self {
        Self {
            tris: Vec::new(),
            pose,
            wet: 0.0,
            furred: 0.0,
        }
    }

    /// Cells of the face, of the head and of the rest; hairs on head and rest.
    pub fn new(
        pose: Posture,
        coat: Coat,
        cells: [f32; 3],
        hairs: [usize; 2],
        rng: &mut Rng,
    ) -> Self {
        let mut tris = Vec::new();
        let kind = pose.kind;
        let sight = kind.sight;
        let mm = kind.mm;
        let h = kind.head;
        let (turn, middle) = pose.head;
        let put = |q: Vec3| middle + turn * q;
        let own = |p: Vec3| turn.inverse() * (p - middle);
        let far_head = |q: Vec3| pose.far(put(q));
        let far = |p: Vec3| pose.far(p);
        let roots = (kind.roots)();

        // The skin round the eyes is the finest, then the face, then the rest.
        let hold = (sight.at + sight.gaze.normalize() * 0.55 * sight.ball) * mm;
        let half = 1.13 * sight.ball * mm;
        let near_eye = move |q: Vec3, less: f32| {
            let d = (vec3(q.x, q.y, q.z.abs()) - hold).abs();
            d.max_element() < half - less
        };
        let [low, high] = kind.box_of_face();
        let in_face =
            move |q: Vec3, less: f32| (q - low - less).min(high - less - q).min_element() > 0.0;
        let mut patches: Vec<(Skin, u8)> = Vec::new();
        for s in [1.0f32, -1.0] {
            let c = hold * vec3(1.0, 1.0, s);
            patches.push((nets(c - half, c + half, cells[0] * 0.45, &far_head), 0));
        }
        patches.push((nets(low, high, cells[0], &far_head), 1));
        let [least, most] = pose.bounds();
        patches.push((nets(least, most, cells[2], &far), 2));
        // The flippers are thin: finer too, each in its own space.
        let blade = |i: usize| if i > 1 { &kind.hind } else { &kind.fore };
        let oars = pose.oars;
        let on_oar = move |p: Vec3, less: f32| {
            oars.iter().enumerate().any(|(i, o)| {
                let (q, b) = (o.local(p), blade(i));
                q.x > 0.35 * b.long + less
                    && q.x < 1.06 * b.long - less
                    && q.y.abs() < b.wide[1] * 1.25 - less
                    && q.z.abs() < b.thick[0] * 1.6 - less
            })
        };
        for (i, o) in oars.iter().enumerate() {
            let b = blade(i);
            let half = vec3(0.355 * b.long, b.wide[1] * 1.25, b.thick[0] * 1.6);
            let mid = Vec3::X * 0.705 * b.long;
            let mut skin = nets(mid - half, mid + half, cells[2] * 0.36, &|q| {
                pose.far(o.place(q))
            });
            for (p, n) in skin.p.iter_mut().zip(&mut skin.n) {
                *n = o.square(*p, *n);
                *p = o.place(*p);
            }
            patches.push((skin, 3));
        }
        let mut share: [Vec<([Corner; 3], f32)>; 2] = [Vec::new(), Vec::new()];
        let mut all = [0.0f32; 2];
        for (skin, level) in &patches {
            let world: Vec<Vec3> = if *level < 2 {
                skin.p.iter().map(|&q| put(q)).collect()
            } else {
                skin.p.clone()
            };
            let mark: Vec<(Vec3, Vec2)> = spread(&world, |p| {
                let rest = pose.rest(p);
                let q = own(p);
                let mut bare = if q.length() < 0.25 * h {
                    kind.bare(q)
                } else {
                    0.0
                };
                let mut c = coat.dye(&kind, rest);
                if q.length() < 0.2 * h {
                    c = c.lerp(vec3(0.030, 0.023, 0.019), 0.85 * dots(&roots, q / mm));
                }
                // The webs between the toes are thinly haired.
                for (i, o) in pose.oars.iter().enumerate() {
                    let paddle = if i > 1 { &kind.hind } else { &kind.fore };
                    let e = o.local(p);
                    let on = smooth(0.022 * kind.size, 0.005 * kind.size, paddle.far(e))
                        * smooth(0.0, 0.55, e.x / paddle.long);
                    c = c.lerp(coat.flipper(), 0.86 * on);
                    bare = bare.max(0.35 * on);
                }
                (
                    c,
                    vec2(
                        1.0 - bare,
                        if q.length() < 0.2 * h {
                            kind.within(q)
                        } else {
                            0.0
                        },
                    ),
                )
            });
            for t in &skin.tris {
                let q = t.map(|i| {
                    if *level < 2 {
                        skin.p[i]
                    } else {
                        own(skin.p[i])
                    }
                });
                let hidden = match level {
                    1 => q.iter().all(|&q| near_eye(q, 1.1 * cells[0])),
                    2 => {
                        q.iter().all(|&q| in_face(q, 1.4 * cells[2]))
                            || t.iter().all(|&i| on_oar(skin.p[i], 1.4 * cells[2]))
                    }
                    _ => false,
                };
                if hidden {
                    continue;
                }
                let c = t.map(|i| Corner {
                    p: world[i],
                    n: if *level < 2 {
                        turn * skin.n[i]
                    } else {
                        skin.n[i]
                    },
                    colour: mark[i].0,
                    uv: mark[i].1,
                });
                let area = (c[1].p - c[0].p).cross(c[2].p - c[0].p).length();
                let set = usize::from(*level > 1);
                let dense = area * c[0].uv.x.powi(2);
                if dense > 0.0 {
                    all[set] += dense;
                    share[set].push((c, dense));
                }
                tris.push(Tri { c, kind: HIDE });
            }
        }
        let wet = 0.0;
        for set in 0..2 {
            let mut due = 0.0;
            for (c, dense) in &share[set] {
                due += dense / all[set] * hairs[set] as f32;
                while due >= 1.0 {
                    due -= 1.0;
                    hair(&mut tris, c, &pose, rng);
                }
            }
        }
        let [_, _, gaze] = sight.axes();
        for s in [1.0f32, -1.0] {
            let side = vec3(1.0, 1.0, s);
            eye::set(
                &mut tris,
                sight.who,
                sight.at * mm * side,
                [gaze * side, Vec3::X],
                [sight.ball * mm, 0.90 * sight.ball * mm],
                put,
            );
        }
        kind.whiskers(
            || rng.next(),
            |line, thick| bristle(&mut tris, line.map(put), thick, kind.bristle),
        );
        for (i, o) in pose.oars.iter().enumerate() {
            let paddle = if i > 1 { &kind.hind } else { &kind.fore };
            for toe in paddle.clawed() {
                let tip = paddle.along(toe, paddle.nail);
                let base = paddle.along(toe, paddle.nail - 0.055);
                let way = (tip - base).normalize();
                claw(&mut tris, |x, y, z| {
                    let q = tip
                        + way * (x - 0.10) * paddle.claw
                        + vec3(-way.y, way.x, 0.0) * y * paddle.claw
                        + Vec3::Z * z * paddle.claw;
                    o.place(q)
                });
            }
        }
        Self {
            tris,
            pose,
            wet,
            furred: f32::from(u8::from(hairs[0] > 0)),
        }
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
        Some(match kind {
            HAIR => Matter {
                through: c.colour * 0.20,
                ..plain(c.colour, 0.42 - 0.12 * self.wet, 0.045, c.n)
            },
            WHISKER => Matter {
                through: c.colour * 0.30,
                ..plain(c.colour, 0.30, 0.045, c.n)
            },
            CLAW => plain(c.colour, 0.32, 0.045, c.n),
            HIDE => {
                let near = smooth(0.0030, 0.0006, fine);
                let hair = c.uv.x;
                let mut n = c.n;
                let mut colour = c.colour;
                if hair > 0.4 {
                    let way = self.pose.lie(c.p);
                    let way = (way - c.n * way.dot(c.n)).normalize_or(Vec3::X);
                    let across = c.n.cross(way);
                    let r = self.pose.rest(c.p) + 0.006 * flow(c.p * 30.0);
                    let streak = noise(r * vec3(120.0, 1100.0, 1100.0))
                        + 0.7 * noise(r * vec3(60.0, 420.0, 420.0));
                    n += across * streak * 0.22 * near;
                    colour *= 1.0 + 0.22 * streak * near;
                    // Between hairs it lies in their shade.
                    colour *= 1.0 - 0.34 * self.furred * smooth(0.4, 0.8, hair);
                }
                // Bare skin is finely pebbled and wet.
                let hole = c.uv.y;
                n += flow(c.p * 1900.0) * 0.10 * near * (1.0 - hair) * (1.0 - hole)
                    + flow(c.p * 45.0) * 0.03;
                let rough = 0.55 - 0.27 * smooth(0.6, 0.1, hair) + 0.5 * hole;
                plain(colour, rough, 0.040 - 0.036 * hole, n.normalize())
            }
            SHELL => plain(c.colour, 0.55, 0.040, c.n),
            ROCK => {
                let near = smooth(0.006, 0.001, fine);
                let speck = 1.0 + near * 0.35 * noise(c.p * 700.0) + 0.25 * noise(c.p * 90.0);
                let n = c.n + flow(c.p * 480.0) * 0.22 * near;
                plain(c.colour * speck, 0.60 - 0.30 * c.uv.x, 0.035, n.normalize())
            }
            SAND => {
                let near = smooth(0.004, 0.0006, fine);
                let speck = 1.0 + near * (0.45 * noise(c.p * 1700.0) + 0.25 * noise(c.p * 700.0));
                let n = c.n + flow(c.p * 1300.0) * 0.30 * near;
                plain(c.colour * speck, 0.85 - 0.45 * c.uv.x, 0.030, n.normalize())
            }
            WEED => Matter {
                through: c.colour * vec3(0.55, 0.45, 0.20),
                ..plain(
                    c.colour,
                    0.24,
                    0.045,
                    (c.n + flow(c.p * 260.0) * 0.16).normalize(),
                )
            },
            SEA => plain(
                (Vec3::splat(c.colour.dot(vec3(0.3, 0.4, 0.3)) * 0.62) * vec3(0.62, 1.0, 1.12))
                    .lerp(vec3(0.70, 0.74, 0.75), c.uv.x),
                0.05 + 0.6 * c.uv.x,
                0.020,
                c.n,
            ),
            _ => return None,
        })
    }
}

/// The same for all of these, on all processors.
fn spread<T: Send, F: Fn(Vec3) -> T + Sync>(all: &[Vec3], f: F) -> Vec<T> {
    let many = all.len().div_ceil(16).max(1);
    std::thread::scope(|s| {
        let hands: Vec<_> = all
            .chunks(many)
            .map(|part| s.spawn(|| part.iter().map(|&p| f(p)).collect::<Vec<T>>()))
            .collect();
        hands
            .into_iter()
            .flat_map(|h| h.join().expect("a thread stopped"))
            .collect()
    })
}

/// One short stiff hair, flat on the skin. It is round: which way its face is
/// turned is left to chance, or all of them would flash at once.
fn hair(tris: &mut Vec<Tri>, c: &[Corner; 3], pose: &Posture, rng: &mut Rng) {
    let (mut u, mut v) = (rng.next(), rng.next());
    if u + v > 1.0 {
        (u, v) = (1.0 - u, 1.0 - v);
    }
    let w = 1.0 - u - v;
    let mix = |f: fn(&Corner) -> Vec3| f(&c[0]) * w + f(&c[1]) * u + f(&c[2]) * v;
    let (root, n) = (mix(|c| c.p), mix(|c| c.n).normalize());
    let colour = mix(|c| c.colour);
    let much = c[0].uv.x;
    let way = pose.lie(root) + flow(root * 60.0) * 0.14 + flow(root * 330.0) * 0.14;
    let way = (way - n * way.dot(n)).normalize_or(Vec3::X);
    let q = pose.head.0.inverse() * (root - pose.head.1);
    let (h, mm) = (pose.kind.head, pose.kind.mm);
    // Shorter on the face, and shortest round the eyes and on the pads.
    let e = vec3(q.x, q.y, q.z.abs()) - pose.kind.sight.at * mm;
    let short = 1.0
        - 0.45 * smooth(0.20 * h, 0.09 * h, q.length())
        - 0.25 * smooth(0.050 * h, 0.026 * h, e.length()).max(smooth(0.060 * h, 0.085 * h, q.x));
    let long = pose.kind.fur * (0.0062 + 0.0040 * rng.next()) * short * (0.35 + 0.65 * much);
    let start = (way + n * (0.10 + 0.16 * rng.next())).normalize();
    let at = |t: f32| root + (start * t - n * 0.13 * t * t) * long;
    let across = way.cross(n);
    let half = 0.000_055 + 0.000_045 * rng.next();
    let a = (rng.next() - 0.5) * 2.3;
    let face = (n * a.cos() + across * a.sin()).normalize();
    let shade = 0.80 + 0.50 * rng.next();
    let k = |t: f32, x: f32| Corner {
        p: at(t) + across * half * (1.0 - 0.8 * t) * x,
        n: face,
        colour: colour * shade * (0.75 + 0.45 * t),
        uv: Vec2::ZERO,
    };
    for c in [
        [k(0.0, -1.0), k(0.0, 1.0), k(0.55, -1.0)],
        [k(0.0, 1.0), k(0.55, 1.0), k(0.55, -1.0)],
        [k(0.55, -1.0), k(0.55, 1.0), k(1.0, 0.0)],
    ] {
        tris.push(Tri { c, kind: HAIR });
    }
}

/// A whisker of a seal is flat and beaded along its length.
fn bristle(tris: &mut Vec<Tri>, [a, b, c, d]: [Vec3; 4], thick: f32, colour: Vec3) {
    // Through all four.
    let at = |t: f32| {
        let [x, y, z] = [t * 3.0, t * 3.0 - 1.0, t * 3.0 - 2.0];
        let w = t * 3.0 - 3.0;
        a * (y * z * w / -6.0)
            + b * (x * z * w / 2.0)
            + c * (x * y * w / -2.0)
            + d * (x * y * z / 6.0)
    };
    let long = a.distance(b) + b.distance(c) + c.distance(d);
    let beads = long / 0.0042;
    sheet(tris, WHISKER, 6, 60, |u, v| {
        let p = at(v);
        let way = (at(v + 0.01) - at(v - 0.01)).normalize_or(Vec3::Y);
        let side = way.any_orthonormal_vector();
        let (s, k) = (u * TAU).sin_cos();
        let up = way.cross(side);
        let wide = thick * (1.0 - 0.86 * v.powf(1.4)) * (1.0 + 0.13 * (v * beads * TAU).sin());
        corner(
            p + side * k * wide + up * s * wide * 0.62,
            (side * k * 0.62 + up * s).normalize(),
            colour * (0.20 + 0.80 * smooth(0.02, 0.55, v)),
        )
    });
}

/// A curved claw, a length long.
fn claw(tris: &mut Vec<Tri>, put: impl Fn(f32, f32, f32) -> Vec3) {
    let at = |u: f32, v: f32| {
        let (s, k) = (u * TAU).sin_cos();
        let r = 0.155 * (1.0 - v).powf(0.62);
        put(v, k * r * 0.62, 0.10 + 0.06 * v - 0.24 * v * v + s * r)
    };
    let mid = |v: f32| put(v, 0.0, 0.10 + 0.06 * v - 0.24 * v * v);
    sheet(tris, CLAW, 14, 14, |u, v| {
        let p = at(u, v);
        let n = (p - mid((v - 0.05).max(-0.1))).normalize_or(Vec3::Y);
        corner(
            p,
            n,
            vec3(0.055, 0.045, 0.038).lerp(vec3(0.17, 0.14, 0.11), v * v),
        )
    });
}

/// A beach of sand, strewn with bits of weed and shell, and the sea.
fn beach(tris: &mut Vec<Tri>, to: Vec3, eye: Vec3, rng: &mut Rng) {
    let far = |t: f32| {
        let t = t * 2.0 - 1.0;
        t * (2.2 + 26.0 * t.abs().powi(3))
    };
    sheet(tris, SAND, 1900, 1900, |u, v| {
        let p = vec2(to.x + far(u), to.z + far(v));
        let k = |s: f32, o: f32| noise(vec3(p.x * s, o, p.y * s));
        let e = (0.0016 * (p - vec2(to.x, to.z)).length()).max(0.0016);
        let n = vec3(
            grains(p - Vec2::X * e) - grains(p + Vec2::X * e),
            2.0 * e,
            grains(p - Vec2::Y * e) - grains(p + Vec2::Y * e),
        );
        let y = grains(p);
        // Darker where it is still wet, down by the water and in the hollows.
        let wet = smooth(-0.25, -0.60, y)
            .max(0.55 * smooth(0.0, 0.5, k(0.9, 31.0) - 14.0 * (y - sand(p))));
        let c = vec3(0.335, 0.262, 0.180) * (1.0 + 0.10 * k(2.0, 32.0) + 0.10 * k(31.0, 33.0));
        let mut out = corner(vec3(p.x, y, p.y), n.normalize(), c * (1.0 - 0.52 * wet));
        out.uv = vec2(wet, 0.0);
        out
    });
    for _ in 0..1400 {
        let a = rng.next() * TAU;
        let r = 5.0 * rng.next().sqrt();
        let p = vec2(to.x + r * a.cos(), to.z + r * a.sin());
        let size = 0.002 + 0.007 * rng.next().powi(3);
        let mid = vec3(p.x, grains(p) + 0.3 * size, p.y);
        let turn =
            Quat::from_rotation_y(rng.next() * TAU) * Quat::from_rotation_x(rng.next() - 0.5);
        let half = vec3(1.0, 0.35 + 0.4 * rng.next(), 0.5 + 0.4 * rng.next()) * size;
        let tint = vec3(0.10, 0.075, 0.045).lerp(vec3(0.42, 0.38, 0.32), rng.next().powi(2));
        sheet(tris, SAND, 8, 6, |u, v| {
            let ((sa, ca), (sb, cb)) = ((u * TAU).sin_cos(), (v * PI).sin_cos());
            let n = vec3(sb * ca, cb, sb * sa);
            corner(
                mid + turn * (n * half),
                (turn * (n / half)).normalize(),
                tint,
            )
        });
    }
    sea(tris, eye);
}

/// Rock, weed, water.
fn shore(tris: &mut Vec<Tri>, eye: Vec3, weed: usize, rng: &mut Rng) {
    let normal = |f: &dyn Fn(Vec2) -> f32, p: Vec2, e: f32| {
        vec3(
            f(p - Vec2::X * e) - f(p + Vec2::X * e),
            2.0 * e,
            f(p - Vec2::Y * e) - f(p + Vec2::Y * e),
        )
        .normalize()
    };
    sheet(tris, ROCK, 1500, 1300, |u, v| {
        let p = vec2(-2.8 + 5.4 * u, -2.0 + 4.2 * v);
        let k = |s: f32, o: f32| noise(vec3(p.x * s, o, p.y * s));
        let y = stone(p);
        let mut c = vec3(0.105, 0.088, 0.070) * (1.0 + 0.35 * k(5.0, 1.0));
        c = c.lerp(
            vec3(0.046, 0.050, 0.020),
            0.7 * smooth(-0.1, 0.5, k(3.1, 21.0)),
        );
        c = c.lerp(
            vec3(0.30, 0.27, 0.22),
            0.6 * smooth(0.35, 0.75, k(17.0, 31.0)),
        );
        let wet = smooth(-0.3, 0.3, k(2.2, 41.0));
        let mut out = corner(
            vec3(p.x, y, p.y),
            normal(&stone, p, 0.0022),
            c * (1.0 - 0.45 * wet),
        );
        out.uv = vec2(wet, 0.0);
        out
    });
    for _ in 0..weed {
        let mut p = vec2(-2.0 + 3.6 * rng.next(), -1.1 + 2.3 * rng.next());
        let thick =
            noise(vec3(p.x * 1.9, 71.0, p.y * 1.9)) + 0.5 * noise(vec3(p.x * 6.0, 72.0, p.y * 6.0));
        if thick < -0.45 + 0.5 * rng.next() {
            continue;
        }
        // It hangs the way the last wave left it.
        let mut a = 0.9 + 2.2 * noise(vec3(p.x * 2.4, 81.0, p.y * 2.4)) + 1.2 * (rng.next() - 0.5);
        let wide = 0.0030 + 0.0035 * rng.next();
        let long = 0.07 + 0.11 * rng.next();
        let turn = (rng.next() - 0.5) * 0.5;
        let lift = 0.002 + 0.020 * rng.next() * rng.next();
        let tint = vec3(0.105, 0.070, 0.016).lerp(vec3(0.052, 0.040, 0.012), rng.next())
            * (0.6 + 0.8 * rng.next());
        let steps = 11;
        let mut line = Vec::new();
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let hump = lift * (0.4 + (t * PI).sin()) * (1.0 + 0.5 * (t * 9.0 + turn * 20.0).sin());
            line.push(vec3(p.x, stone(p).max(bed(p) - 0.03) + hump, p.y));
            a += turn + 0.5 * (rng.next() - 0.5);
            p += Vec2::from_angle(a) * long / steps as f32;
        }
        let bubble = rng.next();
        for fork in 0..2 {
            let spread = if fork == 0 { -1.0 } else { 1.0 };
            sheet(tris, WEED, 4, steps, |u, v| {
                let x = v * steps as f32;
                let i = (x as usize).min(steps - 1);
                let at = line[i].lerp(line[i + 1], x - i as f32);
                let way = (line[i + 1] - line[i]).normalize_or(Vec3::X);
                let side = way.cross(Vec3::Y).normalize_or(Vec3::Z);
                let out = spread * wide * 2.6 * smooth(0.45, 1.0, v);
                let w = wide * (0.55 + 0.45 * smooth(0.0, 0.4, v)) * smooth(1.04, 0.80, v);
                let swell = 1.0 + 1.0 * (-((v - 0.55 - 0.3 * bubble) / 0.07).powi(2)).exp();
                let s = u * 2.0 - 1.0;
                let p =
                    at + side * (out + s * w * swell) + Vec3::Y * 0.0016 * (1.0 - s * s) * swell;
                let n = (Vec3::Y + side * s * 0.7).normalize();
                corner(
                    p,
                    (n - way * n.dot(way)).normalize(),
                    tint * (1.0 + 0.5 * v),
                )
            });
        }
    }
    sea(tris, eye);
}

pub fn picture(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let mut rng = Rng(3);
    let bare = what.contains("-bare");
    let view = &what.replace("-bare", "");
    let draft = std::env::var_os("DRAFT").is_some();
    let (kind, coat) = breed(view);
    // The rest of the name, as if it were the harbour seal's.
    let rock = view.starts_with("seal");
    let part = if rock {
        view.as_str()
    } else {
        view.trim_start_matches("elephant-")
    };
    let part = part.split_once('-').map_or("", |p| p.1);
    let bull = view.contains("bull");
    let lion = view.starts_with("sealion");
    let pose = match (rock, bull) {
        _ if lion => sitting(kind),
        (true, _) => resting(),
        (_, true) => lounging(kind),
        _ => alert(kind),
    };
    let near = !matches!(part, "" | "side");
    let (cells, hairs) = match (bare, near) {
        (true, true) => ([0.0008, 0.0, 0.0045], [0; 2]),
        (true, false) => ([0.0020, 0.0, 0.0040], [0; 2]),
        (false, true) => (
            [0.0009, 0.0, if bull { 0.0024 } else { 0.0034 }],
            [3_200_000, 1_500_000],
        ),
        (false, false) => ([0.0012, 0.0, 0.0026], [700_000, 2_600_000]),
    };
    let (g, k) = (kind.head, kind.size);
    let cells = [cells[0] * g.powf(0.75), 0.0, cells[2] * k.powf(0.75)];
    let hairs = if draft { hairs.map(|n| n / 3) } else { hairs };
    let mut one = Seal::new(pose, coat, cells, hairs, &mut rng);
    let head = |v: Vec3| one.pose.head.0 * v;
    let at = |v: Vec3| one.pose.head.1 + one.pose.head.0 * v;
    let mid = at(if bull {
        vec3(0.075, -0.075, 0.0)
    } else {
        vec3(0.010, -0.018, 0.0) * g
    });
    // Each looks at the head from its own side, in the frame of the head.
    let wide = if bull { 0.175 } else { 0.125 };
    let (from, to, view, open) = match part {
        "front" => (head(vec3(2.4, 0.10, 0.10)) * g, mid, wide, 0.012 * g),
        "face" => (head(vec3(0.15, 0.05, 2.4)) * g, mid, wide, 0.010 * g),
        "top" => (head(vec3(1.4, 1.9, 0.0)) * g, mid, wide, 0.010 * g),
        "head" => (head(vec3(1.70, 0.16, 1.55)) * g, mid, wide, 0.012 * g),
        "side" if lion => (vec3(0.0, 0.25, 4.2), vec3(-0.08, 0.40, 0.0), 0.47, 0.012),
        "" if lion => (vec3(1.1, 0.45, 3.9), vec3(-0.04, 0.42, 0.0), 0.385, 0.020),
        "hind" if lion => (vec3(-0.6, 0.7, 2.2), vec3(-0.50, 0.08, 0.10), 0.22, 0.010),
        "fore" if lion => (vec3(1.0, 0.7, 2.2), vec3(0.22, 0.08, 0.2), 0.22, 0.010),
        "hind" => (
            vec3(-0.6, 0.5, 2.2) * k,
            vec3(-0.95, 0.17, 0.03) * k,
            0.22,
            0.010,
        ),
        "fore" => (
            vec3(0.7, 0.5, 2.2) * k,
            vec3(0.22, 0.06, 0.2) * k,
            0.18,
            0.010,
        ),
        "side" => (
            vec3(0.0, 0.35, 4.2) * k,
            vec3(-0.20, 0.20, 0.0) * k,
            0.33,
            0.012,
        ),
        _ => (
            vec3(1.75, 0.40, 3.5) * k,
            vec3(
                if bull { -0.10 } else { -0.17 },
                if rock { 0.225 } else { 0.19 },
                0.0,
            ) * k,
            if bull { 0.355 } else { 0.325 },
            0.020,
        ),
    };
    if !bare {
        if lion {
            sealion::coast(&mut one.tris, to + from, &mut rng);
        } else if rock {
            let weed = if near { 5000 } else { 16000 };
            shore(&mut one.tris, to + from, weed, &mut rng);
        } else {
            beach(&mut one.tris, to, to + from, &mut rng);
        }
    }
    println!("{} triangles", one.tris.len());
    // High thin cloud over the coast.
    let sky = |d: Vec3| {
        let up = d.y.max(0.0);
        let cloud = 0.5 + 0.5 * noise(d * 2.6) + 0.25 * noise(d * 6.1);
        let blue = vec3(0.80, 0.86, 0.92).lerp(vec3(0.34, 0.50, 0.74), 1.0 - (-2.6 * up).exp());
        blue.lerp(vec3(0.95, 0.96, 0.98), 0.75 * cloud.clamp(0.0, 1.0))
            * (0.35 + 0.70 * smooth(-0.3, 0.1, d.y))
    };
    let sun = (
        vec3(0.62, 0.70, 0.42),
        vec3(3.3, 3.05, 2.65) * PI * 0.52,
        0.05,
    );
    let tris = std::mem::take(&mut one.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| one.matter(k, c, fine);
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    let focus = if near { 0.050 * g } else { 0.10 * k };
    let lens = Lens {
        eye: to + from,
        to,
        view,
        open,
        focus: from.length() - focus,
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.60);
}

/// Seals as a game has them: eight moments of a hump over the land
/// (`game-seal-land`), or of the way through the water (`game-seal`), from the
/// side, or with `-top` from above; `-near` one of them close by.
pub fn game(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    use foreplay_fauna::sea_lion_life::{Glider, Walker};
    use foreplay_fauna::seal_life::{Diver, Frame, Hauler};
    let (kind, coat) = breed(what.trim_start_matches("game-"));
    let frame = Frame::new(kind);
    let body = frame.grow(&coat);
    println!("{} triangles", body.indices.len() / 3);
    let land = what.contains("land");
    let near = what.ends_with("near");
    let long = kind.trunk[kind.trunk.len() - 1][0] + 0.35;
    let floor = move |p: Vec2| {
        let p = p / long;
        0.030 * long * ((1.7 * p.x + 0.4 * p.y).sin() + noise(vec3(p.x * 1.3, 2.0, p.y * 1.3)))
    };
    let mut tris = Vec::new();
    for i in 0..if near { 1 } else { 8 } {
        let at = vec2((i % 2) as f32 * 1.25, (i / 2) as f32 * -0.75) * long;
        let start = vec3(at.x, 0.0, at.y);
        let lion = what.contains("sealion");
        let fast = what.contains("fast");
        let pose = if land && lion {
            let mut one = Walker::new(&frame, at, FRAC_PI_2, 0.0);
            for _ in 0..200 + if fast { 4 } else { 7 } * i {
                one.step(1.0 / 60.0, at + Vec2::X * 90.0, fast);
            }
            let gone = one.at;
            let mut pose = one.pose(|p| floor(p - gone + at));
            for j in &mut pose.joints {
                j.1 += vec3(at.x - gone.x, 0.0, at.y - gone.y);
            }
            pose
        } else if lion {
            let mut one = Glider::new(&frame, start, FRAC_PI_2, 0.0);
            for _ in 0..200 + 11 * i {
                one.step(1.0 / 60.0, start + vec3(90.0, 0.0, 0.0), i > 3);
            }
            one.way.at = start;
            one.pose()
        } else if land {
            let mut one = Hauler::new(&frame, at, FRAC_PI_2, 0.0);
            for _ in 0..200 + 7 * i {
                one.step(1.0 / 60.0, at + Vec2::X * 90.0, false);
            }
            one.at = at;
            one.pose(floor)
        } else {
            let mut one = Diver::new(&frame, start, FRAC_PI_2, 0.0);
            for _ in 0..200 + 8 * i {
                one.step(1.0 / 60.0, start + vec3(90.0, 0.0, 0.0), i > 3);
            }
            one.way.at = start;
            one.pose()
        };
        let posed = body.posed(&pose);
        for t in body.indices.chunks_exact(3) {
            let c = [t[0], t[1], t[2]].map(|k| {
                let (k, v) = (k as usize, &body.vertices[k as usize]);
                Corner {
                    p: posed[k].0,
                    n: posed[k].1,
                    colour: v.colour,
                    uv: vec2(v.rough, 0.0),
                }
            });
            tris.push(Tri { c, kind: 1 });
        }
    }
    if land {
        sheet(&mut tris, 2, 300, 300, |u, v| {
            let p = vec2(-4.0 + 9.0 * u, -8.0 + 10.0 * v) * long;
            let e = 0.01;
            let n = vec3(
                floor(p - Vec2::X * e) - floor(p + Vec2::X * e),
                2.0 * e,
                floor(p - Vec2::Y * e) - floor(p + Vec2::Y * e),
            );
            corner(
                vec3(p.x, floor(p), p.y),
                n.normalize(),
                vec3(0.34, 0.27, 0.19),
            )
        });
    }
    let (to, view) = if near {
        (vec3(-0.12, 0.05, 0.0) * long, 0.30)
    } else {
        (vec3(0.35, 0.05, -0.9) * long, 0.62)
    };
    let eye = to + vec3(0.25, if what.contains("top") { 5.0 } else { 1.6 }, 3.6) * long;
    let sky =
        |d: Vec3| vec3(0.80, 0.82, 0.84).lerp(vec3(0.36, 0.52, 0.72), smooth(-0.1, 0.7, d.y)) * 0.8;
    let sun = (
        vec3(-0.35, 0.75, 0.45),
        vec3(3.3, 3.0, 2.6) * PI * 0.55,
        0.04,
    );
    let matter = |k: u16, c: &Corner, _: bool, _: f32| {
        Some(Matter {
            colour: c.colour,
            through: Vec3::ZERO,
            rough: if k == 2 { 0.9 } else { c.uv.x },
            gloss: 0.035,
            n: c.n,
            film: Vec2::ZERO,
        })
    };
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open: 0.0,
        focus: (to - eye).length(),
    };
    save(out, &scene.picture(&lens, (w, h), rays), w, 0.62);
}

/// Which seal a view shows.
pub fn breed(what: &str) -> (Kind, Coat) {
    if what.contains("sealion") {
        (LION, TAWNY)
    } else if what.contains("bull") {
        (BULL, SCARRED)
    } else if what.contains("cow") {
        (COW, FAWN)
    } else if what.contains("pup") {
        (PUP, SLEEK)
    } else {
        (HARBOUR, SILVER)
    }
}
