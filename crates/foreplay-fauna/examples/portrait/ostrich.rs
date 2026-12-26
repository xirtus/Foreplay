//! The ostrich, on the dry grass of the veld. It grows from the plan of
//! `foreplay_fauna::ostrich`, in millimetres.

use crate::eye::{self, AnimalEye};
use crate::hummingbird_inside::{self as inside, BONE, SOFT};
use crate::ostrich_inside::{self, Open};
use crate::otter::{WHISKER, bristle};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::ostrich::{self as plan, BALL, BROW, EYE_AT, Part};
use foreplay_fauna::shape::{flow, nets, noise};

pub const HAIR: u16 = 1;
pub const HIDE: u16 = 2;
pub const LEGS: u16 = 3;
const BARB: u16 = 4;
const SHAFT: u16 = 5;
const EARTH: u16 = 8;
const GRASS: u16 = 7;

/// Marks what has gone along with the bones already.
const MOVED: u16 = 0x4000;

pub struct Ostrich {
    pub tris: Vec<Tri>,
}

/// A thin tapering hair in three pieces, bent on its way.
pub fn hair(tris: &mut Vec<Tri>, line: [Vec3; 3], fat: f32, n: Vec3, colour: Vec3) {
    let [a, b, c] = line;
    let at = |t: f32| a.lerp(b, t).lerp(b.lerp(c, t), t);
    let side = (c - a).cross(n).normalize_or(Vec3::X);
    let k = |i: usize, x: f32| {
        let t = i as f32 / 3.0;
        let mut k = corner(
            at(t) + side * x * fat * (1.0 - 0.8 * t),
            (n + side * x * 0.7).normalize_or(Vec3::Y),
            colour * (0.80 + 0.30 * t),
        );
        k.uv = vec2(t, 0.0);
        k
    };
    for i in 0..3 {
        for c in [
            [k(i, -1.0), k(i, 1.0), k(i + 1, -1.0)],
            [k(i, 1.0), k(i + 1, 1.0), k(i + 1, -1.0)],
        ] {
            tris.push(Tri { c, kind: HAIR });
        }
    }
}

/// One plume with every barb.
pub fn plume(tris: &mut Vec<Tri>, f: &plan::Plume, rng: &mut Rng) {
    let ribbon = |tris: &mut Vec<Tri>,
                  at: &dyn Fn(f32) -> Vec3,
                  n: usize,
                  fat: [f32; 2],
                  kind: u16,
                  tint: &dyn Fn(f32) -> Vec3| {
        let k = |i: usize, x: f32| {
            let t = i as f32 / n as f32;
            let e = 0.5 / n as f32;
            let way = at((t + e).min(1.0)) - at((t - e).max(0.0));
            let side = way
                .cross(f.out + vec3(0.1, 0.2, 0.05))
                .normalize_or(Vec3::X);
            let up = side.cross(way).normalize_or(Vec3::Y);
            let up = if up.dot(f.out) < 0.0 { -up } else { up };
            corner(
                at(t) + side * x * (fat[0] + (fat[1] - fat[0]) * t),
                (up + side * x * 0.8).normalize_or(Vec3::Y),
                tint(t),
            )
        };
        for i in 0..n {
            for c in [
                [k(i, -1.0), k(i, 1.0), k(i + 1, -1.0)],
                [k(i, 1.0), k(i + 1, 1.0), k(i + 1, -1.0)],
            ] {
                tris.push(Tri { c, kind });
            }
        }
    };
    ribbon(tris, &|t| f.shaft(t), 14, [0.9, 0.25], SHAFT, &|t| {
        f.dye(t) * 1.2
    });
    let many = (f.long / 2.3) as usize;
    for i in 0..many {
        for side in [1.0f32, -1.0] {
            let t = 0.04 + 0.96 * (i as f32 + rng.next()) / many as f32;
            let [a, b, c] = f.barb(t, side, [rng.next(), rng.next(), rng.next()]);
            let shade = f.dye(t) * (0.75 + 0.5 * rng.next());
            ribbon(
                tris,
                &|u| a.lerp(b, u).lerp(b.lerp(c, u), u),
                4,
                [0.75, 0.30],
                BARB,
                &|_| shade,
            );
        }
    }
}

/// Takes what was built at rest along with the bones of `pose`.
struct Bent {
    pose: foreplay_fauna::Pose,
    rest: Vec<Vec3>,
}

impl Bent {
    fn go(&self, p: Vec3, n: Vec3, held: foreplay_fauna::wing::Held) -> (Vec3, Vec3) {
        let (mut q, mut m) = (Vec3::ZERO, Vec3::ZERO);
        for (&k, &w) in held.0.iter().zip(&held.1) {
            let (turn, at) = self.pose.joints[k as usize];
            q += w * (at * 1000.0 + turn * (p - self.rest[k as usize]));
            m += w * (turn * n);
        }
        (q, m.normalize_or(n))
    }
    fn all(&self, tris: &mut [Tri], held: impl Fn(Vec3) -> foreplay_fauna::wing::Held) {
        for c in tris.iter_mut().flat_map(|t| &mut t.c) {
            (c.p, c.n) = self.go(c.p, c.n, held(c.p));
        }
    }
}

/// One at full stride.
fn running() -> Bent {
    let mut one = plan::Strider::new(Vec3::ZERO, 0.0, 0.4);
    one.wish = plan::Wish::Go {
        to: Vec3::Z * 900.0,
        pace: 12.0,
    };
    let dt = 1.0 / 240.0;
    for _ in 0..(8.0 / dt) as usize {
        one.step(dt, |_| 0.0);
    }
    while (one.phase - 0.95).abs() > 0.01 {
        one.step(dt, |_| 0.0);
    }
    let mut pose = one.pose();
    for j in &mut pose.joints {
        j.1 -= one.at;
    }
    Bent {
        pose,
        rest: plan::joints(),
    }
}

impl Ostrich {
    /// Without its coat, on the same ground.
    pub fn opened(open: Open, rng: &mut Rng) -> Self {
        let mut tris = Vec::new();
        ostrich_inside::build(&mut tris, open);
        // It keeps the horn of its bill.
        let skin = nets(
            vec3(-40.0, 1890.0, BROW.z + 26.0),
            vec3(40.0, 1980.0, 668.0),
            0.7,
            &|p| plan::far(Part::Head, p),
        );
        for t in &skin.tris {
            let c = t.map(|i| {
                let horn = plan::horn(skin.p[i] - BROW);
                let bone = inside::IVORY * 0.9;
                let dye = bone.lerp(plan::dye(Part::Head, skin.p[i]), horn);
                let mut c = corner(skin.p[i], skin.n[i], dye);
                c.uv = vec2(1.0, 0.0);
                c
            });
            // Not the cut face behind, and open between nose and eye.
            let there = |c: &Corner| {
                let q = c.p - BROW;
                let gap = (vec2(q.z - 36.0, q.y + 7.0) / vec2(14.0, 11.0)).length() > 1.0;
                q.z > 28.0 && gap && (q.y > -20.0 || q.z > 46.0 + 0.5 * (q.y + 20.0))
            };
            if c.iter().all(there) {
                tris.push(Tri { c, kind: HIDE });
            }
        }
        for s in [1.0f32, -1.0] {
            let side = vec3(s, 1.0, 1.0);
            eye::set(
                &mut tris,
                AnimalEye::Ostrich,
                EYE_AT * side,
                [plan::look() * side, Vec3::Z],
                [BALL, 0.76 * BALL],
                |p| BROW + p,
            );
        }
        land(&mut tris, rng);
        Self { tris }
    }

    pub fn new(close: bool, runs: bool, rng: &mut Rng) -> Self {
        let mut tris = Vec::new();
        let bent = runs.then(running);
        let near = if close { 0.45 } else { 0.9 };
        let boxes = [
            (
                Part::Head,
                vec3(-72.0, 1870.0, 410.0),
                vec3(72.0, 2010.0, 668.0),
                near,
            ),
            (
                Part::Neck,
                vec3(-120.0, 1080.0, 390.0),
                vec3(120.0, 1872.0, 650.0),
                1.6,
            ),
            (
                Part::Trunk,
                vec3(-280.0, 860.0, -680.0),
                vec3(280.0, 1420.0, 560.0),
                8.0,
            ),
            (
                Part::Leg,
                vec3(0.0, -6.0, -140.0),
                vec3(280.0, 880.0, 250.0),
                1.2,
            ),
            (
                Part::Leg,
                vec3(-10.0, 872.0, -160.0),
                vec3(330.0, 1180.0, 280.0),
                4.0,
            ),
        ];
        for (part, low, high, cell) in boxes {
            if close && part == Part::Leg {
                continue;
            }
            let first = tris.len();
            let skin = nets(low, high, cell, &|p| plan::far(part, p));
            let kind = if part == Part::Leg { LEGS } else { HIDE };
            let dye: Vec<Vec3> = skin.p.iter().map(|&p| plan::dye(part, p)).collect();
            for t in &skin.tris {
                let c = t.map(|i| {
                    let mut c = corner(skin.p[i], skin.n[i], dye[i]);
                    c.uv = vec2(
                        if part == Part::Head {
                            plan::horn(skin.p[i] - BROW)
                        } else {
                            0.0
                        },
                        0.0,
                    );
                    c
                });
                let sides: &[f32] = if part == Part::Leg {
                    &[1.0, -1.0]
                } else {
                    &[1.0]
                };
                for &s in sides {
                    let mut c = c;
                    if s < 0.0 {
                        for k in &mut c {
                            k.p.x = -k.p.x;
                            k.n.x = -k.n.x;
                        }
                    }
                    tris.push(Tri { c, kind });
                }
                // Its down.
                let mid = (c[0].p + c[1].p + c[2].p) / 3.0;
                let area = 0.5 * (c[1].p - c[0].p).cross(c[2].p - c[0].p).length();
                let d = plan::down(part, mid);
                if rng.next() < area * d.many {
                    let n = (c[0].n + c[1].n + c[2].n).normalize_or(Vec3::Y);
                    let own = rng.next();
                    let tuft = flow(mid * 0.13);
                    let way = d.way
                        + tuft * 0.55
                        + (vec3(rng.next(), rng.next(), rng.next()) - 0.5) * 0.7;
                    let way = (way - n * way.dot(n)).normalize_or(Vec3::Z);
                    let long = d.long * (0.55 + 0.75 * own);
                    let up = d.up * (0.6 + 0.8 * rng.next());
                    let b = mid + (n * up * 1.5 + way * 0.45) * long * 0.5;
                    let tip = mid + (n * up + way) * long * 0.8 + Vec3::NEG_Y * 0.10 * long;
                    let shade = 0.62 + 0.62 * rng.next();
                    let face = (n + way * 0.2).normalize();
                    let from = tris.len();
                    hair(
                        &mut tris,
                        [mid - n * 0.3, b, tip],
                        d.fat * (0.7 + 0.6 * own),
                        face,
                        d.colour * shade,
                    );
                    if let Some(bent) = &bent {
                        // A hair goes with the place it grows from.
                        let held = plan::held(part, mid);
                        bent.all(&mut tris[from..], |_| held);
                        for t in &mut tris[from..] {
                            t.kind |= MOVED;
                        }
                    }
                }
            }
            if let Some(bent) = &bent {
                for t in &mut tris[first..] {
                    if t.kind & MOVED != 0 {
                        t.kind &= !MOVED;
                    } else {
                        bent.all(std::slice::from_mut(t), |p| plan::held(part, p));
                    }
                }
            }
        }
        if !close {
            for f in plan::plumes(1.0) {
                let from = tris.len();
                plume(&mut tris, &f, rng);
                if let Some(bent) = &bent {
                    let held = plan::held_plume(&f);
                    bent.all(&mut tris[from..], |_| held);
                }
            }
            land(&mut tris, rng);
        }
        // Eyes and lashes go with the skull.
        let skull = |p: Vec3| match &bent {
            Some(bent) => bent.go(p, Vec3::Y, plan::held(Part::Head, BROW)).0,
            None => p,
        };
        for s in [1.0f32, -1.0] {
            let side = vec3(s, 1.0, 1.0);
            eye::set(
                &mut tris,
                AnimalEye::Ostrich,
                EYE_AT * side,
                [plan::look() * side, Vec3::Z],
                [BALL, 0.76 * BALL],
                |p| skull(BROW + p),
            );
            for (line, fat) in plan::lashes() {
                let line = line.map(|p| skull(BROW + p * side));
                bristle(&mut tris, line, fat, vec3(0.018, 0.013, 0.011));
            }
        }
        Self { tris }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let make = |colour: Vec3, through: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through,
                rough,
                gloss,
                n: n.normalize_or(Vec3::Y),
                film: Vec2::ZERO,
            })
        };
        let near = smooth(2.5, 0.3, fine);
        match kind {
            BONE..=SOFT => {
                let (colour, rough, gloss, n) = inside::look(kind, c);
                make(colour, colour * 0.05, rough, gloss, n)
            }
            BARB => make(c.colour, c.colour * 0.45, 0.42, 0.030, c.n),
            SHAFT => make(c.colour, Vec3::ZERO, 0.30, 0.045, c.n),
            GRASS => make(c.colour, c.colour * 0.5, 0.6, 0.02, c.n),
            EARTH => {
                let g = flow(c.p * 0.35) * 0.5 + flow(c.p * 1.1) * 0.5 * near;
                let speck = 1.0 + 0.22 * noise(c.p * 0.6) * near + 0.18 * noise(c.p * 0.09);
                make(c.colour * speck, Vec3::ZERO, 0.9, 0.012, c.n + g * 0.35)
            }
            HAIR => make(c.colour, c.colour * 0.35, 0.45, 0.030, c.n),
            WHISKER => make(c.colour, c.colour * 0.2, 0.35, 0.040, c.n),
            HIDE | LEGS => {
                let horn = c.uv.x;
                // Skin in tiny cobbles; horn in long worn streaks.
                let q = c.p * 1.5;
                let bump = flow(q) * 0.55 + flow(q * 2.3) * 0.35;
                let worn = vec3(
                    noise(c.p * vec3(1.9, 1.9, 0.18)),
                    noise(c.p * vec3(1.9, 1.9, 0.18) + 7.0),
                    0.3 * noise(c.p * vec3(1.2, 1.2, 0.6)),
                );
                let n = c.n + (bump * 0.30 * (1.0 - horn) + worn * 0.011 * horn) * near;
                let pore = 1.0 + 0.13 * near * noise(q * 1.7) * (1.0 - horn);
                let red = c.colour * pore;
                make(red, red * 0.05, 0.52 - 0.10 * horn, 0.030 + 0.014 * horn, n)
            }
            _ => None,
        }
    }
}

/// What lies far behind: a pale hill, dark thorn trees, dry grass.
pub fn behind(d: Vec3) -> Vec3 {
    // The seam of the circle lies ahead of the bird, where no view looks.
    let a = d.x.atan2(-d.z);
    let el = d.y / vec2(d.x, d.z).length().max(1.0e-3);
    let n = |x: f32, y: f32| noise(vec3(x, y, 3.0));
    let sky = vec3(0.80, 0.84, 0.86).lerp(vec3(0.30, 0.48, 0.74), smooth(0.0, 0.7, el));
    let hill = 0.055 + 0.030 * n(a * 3.0, 1.0) + 0.010 * n(a * 9.0, 2.0);
    let c = sky.lerp(
        vec3(0.36, 0.42, 0.50),
        smooth(hill + 0.004, hill - 0.004, el),
    );
    // Bush, and thorn trees with flat crowns on forked stems.
    let mut c = c;
    for (row, far) in [(0.0f32, 0.55f32), (1.0, 0.25), (2.0, 0.0)] {
        let step = 0.060 + 0.022 * row;
        let x = a / step + 0.37 * row;
        for i in (-3..=3).map(|k| x.floor() + k as f32) {
            let own = |o: f32| foreplay_fauna::shape::luck(i + 0.5, o + 7.0 * row);
            if own(1.0) < 0.62 {
                continue;
            }
            let tall = (0.030 + 0.016 * row) * (0.65 + 0.6 * own(2.0));
            let half = tall * (0.55 + 0.5 * own(3.0));
            let u = (x - i - own(4.0)) * step / half;
            let rag = 0.16 * n(a * 90.0, el * 160.0 + i) + 0.10 * n(a * 230.0, el * 330.0);
            let v = el / tall;
            let crown = 0.74 + 0.07 * u * u;
            let thick = 0.27 * (1.0 - u * u).max(0.0).sqrt();
            let on = smooth(0.04, -0.04, (v - crown).abs() - thick * (0.75 + rag) + 0.03);
            let fork = 0.40 * (v - 0.12).max(0.0) * u.signum();
            let stem =
                smooth(0.05, 0.0, (u - fork).abs()) * smooth(0.70, 0.62, v) * smooth(-0.02, 0.0, v);
            let light = 0.75 + 0.55 * smooth(crown - 0.15, crown + 0.2, v) + 0.5 * rag;
            let haze = |k: Vec3| k.lerp(vec3(0.50, 0.55, 0.58), far * 0.7);
            c = c.lerp(haze(vec3(0.105, 0.085, 0.060)), stem);
            c = c.lerp(haze(vec3(0.118, 0.122, 0.062) * light), on);
        }
    }
    let bush = 0.006 + 0.012 * n(a * 23.0, 5.0).max(0.0) + 0.004 * n(a * 90.0, 6.0);
    let leaf = vec3(0.165, 0.150, 0.080) * (1.0 + 0.4 * n(a * 60.0 + el * 30.0, el * 90.0));
    let c = c.lerp(leaf, smooth(bush + 0.002, bush - 0.002, el));
    let f = 1.0 / (0.02 - el.min(0.0));
    let grass = vec3(0.50, 0.385, 0.205) * (1.0 + 0.16 * n(a * 14.0 + f * 0.6, f * 1.7 - a * 5.0));
    c.lerp(grass, smooth(0.004, -0.004, el))
}

/// How high the ground lies: flat where it stands, never quite even.
fn bed(p: Vec2) -> f32 {
    let far = smooth(260.0, 900.0, p.length());
    let n = |k: f32, o: f32| noise(vec3(p.x * k, o, p.y * k));
    far * (26.0 * n(0.0011, 1.0) + 9.0 * n(0.004, 2.0)) + 2.2 * n(0.021, 3.0) + 0.9 * n(0.07, 4.0)
        - 1.5
}

/// Red earth with tufts of dry grass.
fn land(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let n = |p: Vec2, k: f32, o: f32| noise(vec3(p.x * k, o, p.y * k));
    let spread = |u: f32| {
        let t = u * 2.0 - 1.0;
        t.signum() * (900.0 * t.abs() + 60_000.0 * t.abs().powi(5))
    };
    sheet(tris, EARTH, 1100, 1100, |u, v| {
        let p = vec2(spread(u), spread(v));
        let e = 2.0 + 0.01 * p.length();
        let normal = vec3(
            bed(p - Vec2::X * e) - bed(p + Vec2::X * e),
            2.0 * e,
            bed(p - Vec2::Y * e) - bed(p + Vec2::Y * e),
        );
        let red =
            vec3(0.27, 0.150, 0.080).lerp(vec3(0.36, 0.235, 0.135), 0.5 + 0.5 * n(p, 0.0016, 9.0));
        // Far off only grass is seen.
        let c = red.lerp(vec3(0.40, 0.29, 0.145), smooth(2500.0, 7000.0, p.length()));
        corner(
            vec3(p.x, bed(p), p.y),
            normal.normalize(),
            c * (1.0 + 0.12 * n(p, 0.012, 8.0)),
        )
    });
    for k in 0..44_000 {
        // Close by many, further off fewer and larger.
        let r = if k < 26_000 {
            120.0 + 9500.0 * rng.next().powf(1.25)
        } else {
            8500.0 + 50_000.0 * rng.next().powf(1.4)
        };
        let a = rng.next() * std::f32::consts::TAU;
        let at = vec2(a.cos(), a.sin()) * r;
        let thick = n(at, 0.0021, 21.0) + 0.6 * n(at, 0.008, 22.0);
        if thick < -0.15 + 0.5 * smooth(700.0, 200.0, r) {
            continue;
        }
        let tall = (45.0 + 150.0 * smooth(-0.1, 0.9, thick) * rng.next())
            * (0.5 + 0.5 * smooth(250.0, 900.0, r));
        let blades = 10 + (18.0 * rng.next()) as usize;
        for _ in 0..blades {
            let d = rng.disc();
            let foot = at + d * 22.0;
            let long = tall * (0.5 + 0.7 * rng.next());
            let lean =
                d * 0.75 + vec2(rng.next() - 0.5, rng.next() - 0.5) * 0.7 + vec2(0.10, -0.12);
            let root = vec3(foot.x, bed(foot) - 2.0, foot.y);
            let mid = root + vec3(lean.x * 0.35, 0.62, lean.y * 0.35) * long;
            let tip = mid + vec3(lean.x * 0.75, 0.22, lean.y * 0.75) * long;
            let straw = vec3(0.46, 0.335, 0.165).lerp(vec3(0.30, 0.25, 0.115), rng.next());
            let fat = 0.9 + 1.2 * rng.next() + r * 0.00026;
            let from = tris.len();
            let face = vec3(rng.next() - 0.5, 0.8, rng.next() - 0.5).normalize();
            hair(
                tris,
                [root, mid, tip],
                fat,
                face,
                straw * (0.7 + 0.5 * rng.next()),
            );
            for t in &mut tris[from..] {
                t.kind = GRASS;
            }
        }
    }
}
