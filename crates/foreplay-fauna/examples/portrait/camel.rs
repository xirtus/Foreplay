//! A dromedary walking over the dunes, hair by hair.

use crate::trace::{Corner, Matter, Rng, Tri};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{EyeRecipe, IrisMaps};
use foreplay_fauna::{Intent, Plan, Walker, bone};
use std::f32::consts::{PI, TAU};

const HIDE: u16 = 0;
const HAIR: u16 = 1;
const SAND: u16 = 2;
/// Two eyes from here.
const EYE: u16 = 3;

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash(p: Vec3) -> f32 {
    let q = p.floor().as_ivec3();
    let mut x = (q.x as u32).wrapping_mul(73_856_093)
        ^ (q.y as u32).wrapping_mul(19_349_663)
        ^ (q.z as u32).wrapping_mul(83_492_791);
    x = (x ^ x >> 15).wrapping_mul(0x2c1b_3c6d);
    x = (x ^ x >> 12).wrapping_mul(0x297a_2d39);
    (x ^ x >> 15) as f32 / u32::MAX as f32
}

fn noise(p: Vec3) -> f32 {
    let (c, f) = (p.floor(), p - p.floor());
    let w = f * f * (3.0 - 2.0 * f);
    let mut sum = 0.0;
    for k in 0..8 {
        let o = vec3((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
        let s = (Vec3::ONE - o) + (2.0 * o - 1.0) * w;
        sum += hash(c + o) * s.x * s.y * s.z;
    }
    sum * 2.0 - 1.0
}

fn flow(p: Vec3) -> Vec3 {
    vec3(noise(p), noise(p + 31.7), noise(p - 17.3))
}

/// The big shape of the dunes: long backs up the wind, knife edges, and steep
/// faces where the sand slides.
fn dune(p: Vec2) -> f32 {
    let q = p + 9.0
        * vec2(
            noise(vec3(p.x, 0.0, p.y) * 0.021),
            noise(vec3(p.y, 7.0, p.x) * 0.017),
        );
    let ridge = |x: f32, long: f32| {
        let t = (x / long).rem_euclid(1.0);
        if t < 0.72 {
            smooth(0.0, 0.72, t).mul_add(0.55, 0.45 * t / 0.72)
        } else {
            (1.0 - t) / 0.28
        }
    };
    let far = smooth(14.0, 70.0, p.length());
    let big = ridge(q.x * 0.86 - q.y * 0.5 + 40.0, 78.0) * 15.0;
    let small = ridge(q.x * 0.55 + q.y * 0.83 + 11.0, 31.0) * 3.4;
    let here = 0.10 * noise(vec3(p.x, 3.0, p.y) * 0.35) + 0.035 * p.x;
    here + (big + small - 4.0) * far
}

/// Ripples: a hand apart, forked, steeper on the lee side.
fn ripple(p: Vec2) -> f32 {
    let at = vec3(p.x, 0.0, p.y);
    let w = 0.10 * noise(at * 1.3) + 0.030 * noise(at * 4.7) + 0.30 * noise(at * 0.22);
    let x = (p.x * 0.90 + p.y * 0.42 + w) / 0.115;
    let t = x.rem_euclid(1.0);
    let up = if t < 0.66 { t / 0.66 } else { (1.0 - t) / 0.34 };
    (smooth(0.0, 1.0, up) - 0.5) * 0.011 * (0.75 + 0.45 * noise(at * 0.9 + 4.0))
}

pub struct Camel {
    pub tris: Vec<Tri>,
    /// Steps already taken, in the sand.
    prints: Vec<(Vec3, f32)>,
    eyes: [(Vec3, Quat); 2],
    ball: f32,
    iris: IrisMaps,
    /// Middle of the head, and of the body.
    pub head: Vec3,
    pub body: Vec3,
}

impl Camel {
    pub fn new(cell: f32, hairs: usize, head_only: bool, rng: &mut Rng) -> Self {
        let plan = Plan::camel(3);
        let grown = {
            let mut near = plan.clone();
            if head_only {
                near.flesh.retain(|f| f.a.z.min(f.b.z) > 0.80);
            }
            near.grow(cell)
        };
        let mut walker = Walker::new(&plan, vec3(0.0, dune(Vec2::ZERO), 0.0), 0.0);
        let want = Intent::go(1.25);
        let mut prints: Vec<(Vec3, f32)> = Vec::new();
        for _ in 0..(6.35 * 120.0) as usize {
            walker.step(1.0 / 120.0, &want, dune);
            for (p, on) in walker.hooves().into_iter().zip(walker.standing()) {
                let new = prints.iter().all(|q| q.0.distance(p) > 0.05);
                if on && new {
                    prints.push((p, walker.yaw));
                }
            }
        }
        let pose = walker.pose();
        let posed = grown.posed(&pose);
        let mut tris = Vec::new();
        let balls: Vec<_> = grown.eyes.iter().map(|e| e.indices.clone()).collect();
        for (k, t) in grown.indices.chunks(3).enumerate() {
            let c = [t[0], t[1], t[2]].map(|i| {
                let v = &grown.vertices[i as usize];
                let fur = smooth(0.0, 0.004, v.hair);
                Corner {
                    p: posed[i as usize].0,
                    n: posed[i as usize].1,
                    // Skin under the coat, darker for the shade in it.
                    colour: v.colour * (1.0 - 0.45 * fur),
                    uv: vec2(v.rough, v.hair),
                }
            });
            let eye = balls.iter().position(|b| b.contains(&(3 * k)));
            tris.push(Tri {
                c,
                kind: eye.map_or(HIDE, |i| EYE + i as u16),
            });
        }
        let eyes = [0, 1].map(|i| grown.eyes[i].posed(&grown.rest, &pose));
        let ball = grown.eyes[0].radius;
        let head = {
            let (turn, start) = pose.joints[bone::HEAD];
            start + turn * vec3(0.0, -0.02, 0.22)
        };
        let body = pose.joints[bone::LOIN].1;

        // The coat: as many hairs on a patch as it is large, more where it is
        // short and fine.
        let area = |t: &Tri| (t.c[1].p - t.c[0].p).cross(t.c[2].p - t.c[0].p).length() * 0.5;
        let skin: Vec<(usize, f32)> = grown
            .indices
            .chunks(3)
            .enumerate()
            .filter(|(_, t)| t.iter().all(|&i| grown.vertices[i as usize].hair > 0.001))
            .map(|(k, t)| {
                let long = grown.vertices[t[0] as usize].hair;
                (k, area(&tris[k]) * (0.012 / long).clamp(0.45, 1.6))
            })
            .collect();
        let all: f32 = skin.iter().map(|s| s.1).sum();
        let mut due = 0.0;
        for (k, a) in skin {
            due += a / all * hairs as f32;
            while due >= 1.0 {
                due -= 1.0;
                let (mut u, mut v) = (rng.next(), rng.next());
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                let ids = [0, 1, 2].map(|j| grown.indices[3 * k + j] as usize);
                let w = [1.0 - u - v, u, v];
                let mix =
                    |f: &dyn Fn(usize) -> Vec3| -> Vec3 { (0..3).map(|j| f(ids[j]) * w[j]).sum() };
                let root = mix(&|i| posed[i].0);
                let n = mix(&|i| posed[i].1).normalize_or(Vec3::Y);
                let lie = mix(&|i| posed[i].2);
                let colour = mix(&|i| grown.vertices[i].colour);
                let long = (0..3)
                    .map(|j| grown.vertices[ids[j]].hair * w[j])
                    .sum::<f32>();
                // Rest place, so that locks stay on the skin.
                let q = mix(&|i| grown.vertices[i].pos);
                hair(&mut tris, (root, n, lie), q, long, colour, rng);
            }
        }
        // Sand: fine near the feet, coarser and coarser away from them.
        let ground = |p: Vec2| {
            let mut y = dune(p) + ripple(p);
            for (at, yaw) in &prints {
                let d = p - vec2(at.x, at.z);
                if d.length() > 0.34 {
                    continue;
                }
                let d = Vec2::from_angle(*yaw).rotate(d) + vec2(0.0, 0.055);
                // Two toes, side by side, and the sand they pushed out.
                let toe = |s: f32| ((d - vec2(0.038 * s, 0.02)) / vec2(0.056, 0.092)).length();
                let r = toe(1.0).min(toe(-1.0));
                let flat = dune(p) - 0.022;
                y += (flat - y) * smooth(1.12, 0.86, r);
                y += 0.014 * smooth(1.05, 1.25, r) * smooth(1.95, 1.30, r);
            }
            y
        };
        let mid = vec2(body.x, body.z);
        for (inner, outer, step) in [
            (0.0, 3.2, 0.011),
            (3.2, 9.6, 0.028),
            (9.6, 38.4, 0.16),
            (38.4, 460.8, 1.2),
        ] {
            let n = (2.0f32 * outer / step).round() as usize;
            let at = |i: usize, j: usize| mid + vec2(i as f32, j as f32) * step - outer;
            let vertex = |k: usize| {
                let p = at(k % (n + 1), k / (n + 1));
                let y = ground(p);
                let e = step.max(0.004) * 0.5;
                let lean = vec2(
                    ground(p + Vec2::X * e) - ground(p - Vec2::X * e),
                    ground(p + Vec2::Y * e) - ground(p - Vec2::Y * e),
                ) / (2.0 * e);
                Corner {
                    p: vec3(p.x, y, p.y),
                    n: vec3(-lean.x, 1.0, -lean.y).normalize(),
                    colour: Vec3::ZERO,
                    uv: p,
                }
            };
            let all = (n + 1) * (n + 1);
            let part = all.div_ceil(8);
            let grid: Vec<Corner> = std::thread::scope(|s| {
                let hands: Vec<_> = (0..8)
                    .map(|h| {
                        let ks = h * part..((h + 1) * part).min(all);
                        s.spawn(|| ks.map(&vertex).collect::<Vec<_>>())
                    })
                    .collect();
                hands
                    .into_iter()
                    .flat_map(|h| h.join().expect("a thread stopped"))
                    .collect()
            });
            for j in 0..n {
                for i in 0..n {
                    let c = (at(i, j) - mid).abs().max((at(i + 1, j + 1) - mid).abs());
                    if c.max_element() <= inner - step * 0.5 {
                        continue;
                    }
                    let a = j * (n + 1) + i;
                    for t in [[a, a + n + 1, a + 1], [a + 1, a + n + 1, a + n + 2]] {
                        tris.push(Tri {
                            c: t.map(|k| grid[k]),
                            kind: SAND,
                        });
                    }
                }
            }
        }
        Self {
            tris,
            prints,
            eyes,
            ball,
            iris: IrisMaps::grow(&EyeRecipe::animal(plan.sight, 3).iris, 1024, 128),
            head,
            body,
        }
    }

    pub fn steps(&self) -> usize {
        self.prints.len()
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let (colour, through, rough, gloss, n) = match kind {
            HAIR => (c.colour, c.colour * 0.30, 0.42, 0.030, c.n),
            HIDE => (c.colour, Vec3::ZERO, c.uv.x.max(0.3), 0.035, c.n),
            SAND => {
                let p = vec3(c.uv.x, 0.0, c.uv.y);
                let soft = noise(p * 0.7) * 0.5 + noise(p * 5.0) * 0.3;
                let grain = smooth(0.012, 0.0008, fine);
                let speck = hash(p * 1400.0);
                let base = vec3(0.56, 0.275, 0.105) * (1.0 + 0.07 * soft);
                let colour = base * (1.0 + grain * (0.55 * speck - 0.27));
                let tilt = flow(p * 900.0) * 0.22 * grain
                    + flow(p * 160.0) * 0.05 * smooth(0.02, 0.002, fine);
                (colour, Vec3::ZERO, 0.85, 0.030, (c.n + tilt).normalize())
            }
            _ => {
                let (at, turn) = self.eyes[usize::from(kind - EYE)];
                let d = turn.inverse() * (c.p - at) / self.ball;
                // A wide bar of a pupil in a dark brown iris.
                let q = vec2(d.x, d.y);
                let rho = q.length() / 0.80;
                let bar = (vec2(q.x / 0.36, q.y / 0.16)).length();
                let colour = if d.z < 0.0 || rho > 1.0 {
                    vec3(0.020, 0.012, 0.009)
                } else {
                    let s = self.iris.sample((rho - 0.2).max(0.0) / 0.8, q.y.atan2(q.x));
                    let brown = vec3(0.018, 0.0075, 0.0035);
                    let lines = s.albedo / s.albedo.max_element().max(0.02);
                    brown
                        * (0.4 + 0.6 * lines)
                        * (0.6 + 0.7 * s.shade.clamp(0.0, 1.0))
                        * smooth(1.0, 0.8, rho).max(0.12)
                        * smooth(0.92, 1.12, bar).max(0.04)
                };
                (colour, Vec3::ZERO, 0.05, 0.040, c.n)
            }
        };
        Some(Matter {
            colour,
            through,
            rough,
            gloss,
            n,
            film: Vec2::ZERO,
        })
    }
}

/// One hair: it leans the way the coat lies, curls where it is wool, and
/// keeps to its lock.
fn hair(
    tris: &mut Vec<Tri>,
    (root, n, lie): (Vec3, Vec3, Vec3),
    q: Vec3,
    long: f32,
    colour: Vec3,
    rng: &mut Rng,
) {
    let wool = smooth(0.012, 0.034, long);
    let size = 0.007 + 0.32 * long;
    // The middle of its lock: the nearest of a scatter of points.
    let mut lock = (f32::MAX, Vec3::ZERO, 0.0);
    let cell = (q / size).floor();
    for k in 0..27 {
        let c = cell + vec3((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
        let at = (c + vec3(hash(c), hash(c + 71.0), hash(c - 53.0))) * size;
        let d = at.distance_squared(q);
        if d < lock.0 {
            lock = (d, at, hash(c + 13.0));
        }
    }
    let long = long * (0.65 + 0.55 * rng.next()) * (0.85 + 0.3 * lock.2);
    let to = lock.1 - q;
    let to = to - n * to.dot(n);
    let swirl =
        flow(q * 26.0) * 0.75 * wool + flow(q * 9.0) * 0.30 + flow(lock.1 * 91.0) * 0.40 * wool;
    let way = (lie + swirl - n * swirl.dot(n)).normalize_or(lie);
    let lift = 0.12 + 0.44 * wool + 0.16 * rng.next();
    let own = vec3(rng.next(), rng.next(), rng.next()) - 0.5;
    let start = (way + n * lift + own * 0.22).normalize();
    let droop = Vec3::NEG_Y * 0.22 * smooth(0.02, 0.07, long) - n * 0.18;
    let curl = rng.next() * TAU;
    let side = start.cross(n).normalize_or(Vec3::X);
    let at = |t: f32| {
        let wave = side * ((t * 7.0 + curl).sin() - curl.sin()) * 0.05 * wool;
        root + (start * t + droop * t * t + wave) * long + to * 0.62 * t * (0.4 + 0.6 * wool)
    };
    let half = 0.000_24 + 0.000_16 * rng.next();
    let face = (side.cross(start) * 0.5 + n + own * 0.9).normalize_or(n);
    let tuft = 1.0 + 0.26 * wool * noise(q * 15.0) + 0.10 * noise(q * 34.0);
    let shade = (0.86 + 0.32 * rng.next()) * (0.90 + 0.2 * lock.2) * tuft;
    let steps = 3 + (2.0 * wool) as usize;
    let turn = Quat::from_axis_angle(start, (rng.next() - 0.5) * PI);
    let across = turn * side;
    for i in 0..steps {
        let [t, e] = [i, i + 1].map(|i| i as f32 / steps as f32);
        let c = |t: f32, x: f32| Corner {
            p: at(t) + across * half * (1.0 - 0.85 * t * t) * x,
            n: face,
            colour: colour * shade * (0.62 + 0.60 * t),
            uv: Vec2::ZERO,
        };
        tris.push(Tri {
            c: [c(t, -1.0), c(t, 1.0), c(e, -1.0)],
            kind: HAIR,
        });
        if i + 1 < steps {
            tris.push(Tri {
                c: [c(t, 1.0), c(e, 1.0), c(e, -1.0)],
                kind: HAIR,
            });
        }
    }
}
