//! A sea otter asleep on its back in the kelp: grown as one skin from round
//! forms, then given its two coats of hair, wet on the body and dry on the
//! head. Shapes follow measured photographs (all CC0; see the study notes).

use super::hummingbird_inside::{self as inside, BONE, SOFT};
use super::otter_inside;
use super::trace::{Corner, Matter, Rng, Tri};
use super::{corner, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{EyeRecipe, IrisMaps};
pub use foreplay_fauna::sea_otter::{ARM, EYE_AT, Head, finger, leg, toe};
use foreplay_fauna::sea_otter::{BALL, Coat, body_coat, claws, head_coat, trunk, whiskers};
use foreplay_fauna::shape::{Skin, flow, hash, nets, noise};
use std::f32::consts::{PI, TAU};

const HAIR: u16 = 1;
const HIDE: u16 = 2;
const WATER: u16 = 3;
const KELP: u16 = 4;
const CLAW: u16 = 5;
pub const WHISKER: u16 = 6;
const EYE: u16 = 7;

pub struct Otter {
    pub tris: Vec<Tri>,
    head: Head,
    iris: IrisMaps,
    pub face: Vec3,
}

impl Otter {
    /// `coat` is 2 whole, 1 down to the muscles, 0 opened.
    pub fn new(cells: [f32; 2], hairs: [usize; 2], coat: u8, rng: &mut Rng) -> Self {
        let head = Head::asleep();
        let legs = [leg(true), leg(false)];
        let mut tris = Vec::new();
        if coat == 2 {
            let face = |p: Vec3| Head::far(head.local(p));
            let reach = 0.125;
            let grown = nets(head.at - reach, head.at + reach, cells[0], &face);
            clothe(&mut tris, &grown, hairs[0], &|p| head_coat(&head, p), rng);
            let grown = nets(
                vec3(-0.06, -0.10, -0.20),
                vec3(1.06, 0.30, 0.20),
                cells[1],
                &|p| trunk(p, &legs, true),
            );
            clothe(&mut tris, &grown, hairs[1], &|p| body_coat(p, &legs), rng);
        }
        for s in [1.0, -1.0] {
            let side = vec3(1.0, 1.0, s);
            sheet(&mut tris, EYE + u16::from(s < 0.0), 48, 32, |u, v| {
                let (a, b) = (u * TAU, v * PI);
                let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
                corner(
                    head.world(EYE_AT * side + n * BALL),
                    head.turn * n,
                    Vec3::ZERO,
                )
            });
        }
        if coat == 2 {
            whiskers(
                || rng.next(),
                |line, thick| {
                    let line = line.map(|q| head.world(q));
                    bristle(&mut tris, line, thick, vec3(0.80, 0.74, 0.64));
                },
            );
        } else {
            otter_inside::build(&mut tris, &head, coat == 0);
        }
        claws(&legs, |at, _, _| {
            sheet(&mut tris, CLAW, 10, 10, |u, v| {
                let (p, n) = at(u, v);
                corner(p, n, Vec3::ZERO)
            });
        });
        if coat == 2 {
            sea(&mut tris, &head, rng);
        } else {
            // Lying on the water, so that all of it can be seen.
            for c in tris.iter_mut().flat_map(|t| &mut t.c) {
                c.p.y += 0.175;
            }
            let from = tris.len();
            sea(&mut tris, &head, rng);
            let mut i = 0;
            tris.retain(|t| {
                i += 1;
                i <= from || t.kind == WATER
            });
        }
        let face = head.world(vec3(0.03, -0.004, 0.0));
        Self {
            tris,
            head,
            iris: IrisMaps::grow(
                &EyeRecipe::animal(foreplay_eyes::AnimalEye::SeaOtter, 3).iris,
                1024,
                128,
            ),
            face,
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
            BONE..=SOFT => {
                // Its patterns count in millimetres.
                let mm = Corner {
                    p: c.p * 1000.0,
                    uv: vec2(c.uv.x, c.uv.y * 1000.0),
                    ..*c
                };
                let (colour, rough, gloss, n) = inside::look(kind, &mm);
                plain(colour, rough, gloss, n)
            }
            HAIR => Matter {
                through: c.colour * (0.32 - 0.22 * c.uv.x),
                ..plain(c.colour, 0.46 - 0.24 * c.uv.x, 0.030 + 0.022 * c.uv.x, c.n)
            },
            WHISKER => Matter {
                through: c.colour * 0.25,
                ..plain(c.colour, 0.25, 0.045, c.n)
            },
            HIDE => {
                // Bare skin is wet leather: small round grains with creases.
                let q = c.p * 1500.0;
                let near = smooth(0.0012, 0.0002, fine);
                let tilt = (flow(q) * 0.20 + flow(q * 0.31) * 0.14) * near * c.uv.x;
                let shade = 1.0 + 0.35 * noise(q * 0.8) * near;
                plain(
                    c.colour * shade,
                    0.62 - 0.30 * c.uv.x,
                    0.040,
                    (c.n + tilt).normalize(),
                )
            }
            CLAW => plain(vec3(0.045, 0.034, 0.028), 0.30, 0.045, c.n),
            WATER => {
                let deep = vec3(0.010, 0.030, 0.034);
                plain(deep, 0.02, 0.020, c.n)
            }
            KELP => {
                let grain = noise(vec3(c.uv.x * 5.0, c.uv.y * 14.0, 2.0) + c.p * 20.0);
                let colour = c.colour * (1.0 + 0.14 * grain);
                Matter {
                    through: colour * vec3(0.75, 0.50, 0.16),
                    ..plain(colour, 0.24, 0.042, c.n)
                }
            }
            _ => {
                let s = if kind == EYE { 1.0 } else { -1.0 };
                let q = self.head.local(c.p) * vec3(1.0, 1.0, s) - EYE_AT;
                let look = Head::look();
                let side = look.cross(Vec3::Y).normalize();
                let flat = vec2(q.dot(side), q.dot(side.cross(look))) / BALL;
                let rho = flat.length() / 0.80;
                let colour = if rho > 1.0 || q.dot(look) < 0.0 {
                    vec3(0.030, 0.018, 0.013)
                } else {
                    let s = self
                        .iris
                        .sample((rho - 0.2).max(0.0) / 0.8, flat.y.atan2(flat.x));
                    let lines = s.albedo / s.albedo.max_element().max(0.02);
                    vec3(0.017, 0.0075, 0.0038)
                        * (0.4 + 0.6 * lines)
                        * smooth(1.0, 0.82, rho).max(0.15)
                        * smooth(0.42, 0.52, rho).max(0.03)
                };
                plain(colour, 0.03, 0.045, c.n)
            }
        })
    }
}

/// Skin and hair over a grown form.
fn clothe(
    tris: &mut Vec<Tri>,
    skin: &Skin,
    hairs: usize,
    coat: &dyn Fn(Vec3) -> Coat,
    rng: &mut Rng,
) {
    let coats: Vec<Coat> = skin.p.iter().map(|&p| coat(p)).collect();
    let dry = |p: Vec3| p.y > -0.020;
    let mut share = Vec::new();
    for t in &skin.tris {
        let c = t.map(|i| {
            let fur = smooth(0.0, 0.004, coats[i].long);
            Corner {
                p: skin.p[i],
                n: skin.n[i],
                colour: coats[i].skin.lerp(coats[i].colour * 0.40, fur),
                uv: vec2(1.0 - fur, 0.0),
            }
        });
        if !t.iter().any(|&i| dry(skin.p[i])) {
            continue;
        }
        let area = (c[1].p - c[0].p).cross(c[2].p - c[0].p).length() * 0.5;
        let long = (coats[t[0]].long + coats[t[1]].long + coats[t[2]].long) / 3.0;
        if long > 0.0006 {
            share.push((*t, area * (0.012 / long).clamp(0.7, 2.6)));
        }
        tris.push(Tri { c, kind: HIDE });
    }
    let all: f32 = share.iter().map(|s| s.1).sum();
    let mut due = 0.0;
    for (t, a) in share {
        due += a / all * hairs as f32;
        while due >= 1.0 {
            due -= 1.0;
            let (mut u, mut v) = (rng.next(), rng.next());
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let w = [1.0 - u - v, u, v];
            let mix = |f: &dyn Fn(usize) -> Vec3| -> Vec3 { (0..3).map(|j| f(t[j]) * w[j]).sum() };
            let root = mix(&|i| skin.p[i]);
            let n = mix(&|i| skin.n[i]).normalize_or(Vec3::Y);
            let sizes = mix(&|i| vec3(coats[i].long, coats[i].wet, coats[i].lock));
            let own = Coat {
                colour: mix(&|i| coats[i].colour),
                lie: mix(&|i| coats[i].lie),
                long: sizes.x,
                wet: sizes.y,
                lock: sizes.z,
                skin: Vec3::ZERO,
            };
            if own.long > 0.0006 {
                hair(tris, root, n, &own, rng);
            }
        }
    }
}

/// One hair. Water draws the hairs of a lock together into one point.
fn hair(tris: &mut Vec<Tri>, root: Vec3, n: Vec3, coat: &Coat, rng: &mut Rng) {
    let lie = coat.lie - n * coat.lie.dot(n);
    let lie = lie.normalize_or(n.any_orthonormal_vector());
    let size = coat.lock.max(0.002);
    let mut lock = (f32::MAX, Vec3::ZERO, 0.0);
    // Locks are longer than wide.
    let cell = (root / size).floor();
    for k in 0..27 {
        let c = cell + vec3((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
        let at = (c + vec3(hash(c), hash(c + 71.0), hash(c - 53.0))) * size;
        let d = at - root;
        let d = d - n * d.dot(n);
        let far = d.length_squared() - 0.55 * d.dot(lie).powi(2) + 0.4 * (at - root).dot(n).powi(2);
        if far < lock.0 {
            lock = (far, at, hash(c + 13.0));
        }
    }
    let to = lock.1 - root;
    let to = to - n * to.dot(n);
    let wild = flow(root * 55.0) * 0.28 + flow(lock.1 * 390.0) * (0.22 + 0.30 * coat.wet);
    let own = vec3(rng.next(), rng.next(), rng.next()) - 0.5;
    let way = (lie + wild + own * (0.45 - 0.33 * coat.wet)).normalize();
    let way = (way - n * way.dot(n)).normalize_or(lie);
    let lift = 0.62 - 0.20 * coat.wet
        + 0.35 * lock.2 * coat.wet
        + 0.22 * rng.next() * (1.0 - 0.7 * coat.wet);
    let start = (way + n * lift).normalize();
    let long = coat.long * (0.80 + 0.40 * lock.2) * (0.62 + 0.38 * rng.next().sqrt());
    let pull = 0.30 + 0.62 * coat.wet;
    let down = Vec3::NEG_Y * 0.14 - n * 0.30;
    let at = |t: f32| root + (start * t + down * t * t) * long + to * pull * t.powf(0.75);
    let half = (0.000_10 + 0.000_05 * rng.next())
        * (0.75 + 45.0 * coat.long.min(0.02))
        * (0.42 + 0.58 * smooth(0.3, 0.9, coat.wet));
    let side = start.cross(n).normalize_or(Vec3::X);
    let turn = Quat::from_axis_angle(start, (rng.next() - 0.5) * PI);
    let across = turn * side;
    // A lock is round: hairs at its sides face its sides.
    let round = -to / size;
    let face =
        (n + round * (0.5 + 1.1 * coat.wet) + own * (0.55 - 0.25 * coat.wet) + turn * n * 0.3)
            .normalize_or(n);
    let shade = (0.80 + 0.40 * rng.next()) * (0.85 + 0.3 * lock.2);
    let steps = if coat.long > 0.008 { 4 } else { 3 };
    for i in 0..steps {
        let [t, e] = [i, i + 1].map(|i| i as f32 / steps as f32);
        let c = |t: f32, x: f32| Corner {
            p: at(t) + across * half * (1.0 - 0.80 * t * t) * x,
            n: face,
            colour: coat.colour * shade * (0.34 + 0.86 * t),
            uv: vec2(coat.wet, 0.0),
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

/// A round tapering bristle through three points.
pub fn bristle(tris: &mut Vec<Tri>, [a, b, c]: [Vec3; 3], thick: f32, colour: Vec3) {
    sheet(tris, WHISKER, 6, 22, |u, v| {
        let p = a.lerp(b, v).lerp(b.lerp(c, v), v);
        let way = (b - a).lerp(c - b, v).normalize_or(Vec3::Y);
        let side = way.any_orthonormal_vector();
        let (s, k) = (u * TAU).sin_cos();
        let n = side * k + way.cross(side) * s;
        corner(
            p + n * thick * (1.0 - 0.88 * v),
            n,
            colour * (0.72 + 0.28 * v),
        )
    });
}

/// Height of the sea.
fn wave(p: Vec2) -> f32 {
    let mut y = 0.0;
    for (way, long, high) in [
        (0.35f32, 0.92f32, 0.0075f32),
        (1.05, 0.47, 0.0038),
        (-0.50, 0.33, 0.0026),
        (0.80, 0.171, 0.0012),
        (2.10, 0.113, 0.0007),
        (-1.20, 0.071, 0.0003),
    ] {
        let d = p.dot(Vec2::from_angle(way));
        let drift = 1.8 * noise(vec3(p.x / long * 0.5, way * 9.0, p.y / long * 0.5));
        y += high * (d * TAU / long + drift).sin();
    }
    // Rings leave the body as it breathes.
    let r = vec2((p.x - 0.42) * 0.42, p.y).length();
    y + 0.0016 * ((r - 0.13) * 150.0).sin() * (-(r - 0.13).max(0.0) * 7.0).exp()
}

fn sea(tris: &mut Vec<Tri>, head: &Head, rng: &mut Rng) {
    let far = |u: f32, size: f32| {
        let t = u * 2.0 - 1.0;
        t.signum() * (size * 0.05 * t.abs() + size * 0.95 * t.abs().powi(5))
    };
    sheet(tris, WATER, 1100, 1100, |u, v| {
        let p = vec2(0.42 + far(u, 26.0), far(v, 26.0));
        let e = 0.002;
        // Far waves are finer than the net.
        let n = vec3(
            wave(p - Vec2::X * e) - wave(p + Vec2::X * e),
            2.0 * e,
            wave(p - Vec2::Y * e) - wave(p + Vec2::Y * e),
        );
        corner(vec3(p.x, wave(p), p.y), n.normalize(), Vec3::ZERO)
    });
    // On what a frond rests: the water, or the otter.
    let top = |x: f32, z: f32| {
        let mut y = 0.30;
        for _ in 0..40 {
            let p = vec3(x, y, z);
            let d = trunk(p, &[leg(true), leg(false)], true).min(Head::far(head.local(p)));
            if d < 0.013 {
                return y;
            }
            y -= (d - 0.012).max(0.0015) * 0.8;
            if y < -0.02 {
                break;
            }
        }
        -0.02
    };
    const STEP: f32 = 0.005;
    const LOW: Vec2 = vec2(-0.10, -0.26);
    let tops: Vec<f32> = (0..260 * 105)
        .map(|i| LOW + vec2((i % 260) as f32, (i / 260) as f32) * STEP)
        .map(|p| top(p.x, p.y))
        .collect();
    // A frond is stiff: it spans hollows and comes down gently.
    let tops: Vec<f32> = (0..tops.len() as i32)
        .map(|i| {
            let (x, z) = (i % 260, i / 260);
            let mut y = -0.02f32;
            for b in (z - 30).max(0)..(z + 31).min(105) {
                for a in (x - 30).max(0)..(x + 31).min(260) {
                    let away = vec2((a - x) as f32, (b - z) as f32).length() * STEP;
                    y = y.max(
                        tops[(a + 260 * b) as usize].min(0.125) - 0.75 * away - 4.0 * away * away,
                    );
                }
            }
            y
        })
        .collect();
    let rest = |x: f32, z: f32| {
        let q = (vec2(x, z) - LOW) / STEP;
        let sea = wave(vec2(x, z)) + 0.0015;
        if q.min_element() < 0.0 || q.x >= 259.0 || q.y >= 104.0 {
            return sea;
        }
        let (i, f) = (q.floor(), q - q.floor());
        let at = |a: usize, b: usize| tops[i.x as usize + a + 260 * (i.y as usize + b)];
        let row = |b: usize| at(0, b) + (at(1, b) - at(0, b)) * f.x;
        sea.max(row(0) + (row(1) - row(0)) * f.y)
    };
    for (from, to, seed) in [
        (vec2(0.63, 0.66), vec2(0.50, -0.75), 1.0f32),
        (vec2(-0.55, 0.74), vec2(0.62, 0.66), 2.0),
        (vec2(0.95, 0.52), vec2(1.45, -0.15), 3.0),
        (vec2(-0.55, -0.30), vec2(0.35, -0.55), 4.0),
    ] {
        let path = |t: f32| {
            let d = to - from;
            let bow = 0.06 * (t * 5.0 + seed * 2.0).sin() + 0.03 * (t * 13.0 + seed).sin();
            from + d * t + d.perp().normalize() * bow
        };
        let spot = |t: f32| {
            let p = path(t);
            vec3(p.x, rest(p.x, p.y), p.y)
        };
        let line: Vec<Vec3> = (0..=160).map(|i| spot(i as f32 / 160.0)).collect();
        // A stem does not follow each hollow.
        let soft: Vec<Vec3> = (0..=160usize)
            .map(|i| {
                let (a, b) = (i.saturating_sub(5), (i + 5).min(160));
                line[a..=b].iter().sum::<Vec3>() / (b - a + 1) as f32
            })
            .collect();
        let green = vec3(0.082, 0.046, 0.010);
        sheet(tris, KELP, 10, 160, |u, v| {
            let i = (v * 160.0).round() as usize;
            let way = (soft[(i + 1).min(160)] - soft[i.saturating_sub(1)]).normalize_or(Vec3::X);
            let side = way.cross(Vec3::Y).normalize_or(Vec3::X);
            let (s, k) = (u * TAU).sin_cos();
            let n = side * k + side.cross(way) * s;
            corner(soft[i] + n * 0.0036, n, green)
        });
        for k in 0..13 {
            let i = 6 + 12 * k;
            let base = soft[i];
            let way = (soft[i + 1] - soft[i - 1]).normalize_or(Vec3::X);
            let flip = if k % 2 == 0 { 1.0 } else { -1.0 };
            let out = way.cross(Vec3::Y).normalize_or(Vec3::X) * flip;
            let aim = (out + way * (0.2 + 0.9 * rng.next())).normalize();
            // The float that holds the blade up.
            let bulb = base + aim * 0.022 + Vec3::Y * 0.004;
            sheet(tris, KELP, 20, 16, |u, v| {
                let (s, c) = (u * TAU).sin_cos();
                let side = aim.cross(Vec3::Y).normalize();
                let r = 0.0085 * (v * PI).sin().max(0.0).powf(0.7) + 0.0012;
                let n = side * c + side.cross(aim) * s;
                corner(bulb + aim * (v - 0.5) * 0.036 + n * r, n, green * 1.35)
            });
            let long = 0.15 + 0.12 * rng.next();
            let (bend, turn) = (rng.next() - 0.5, rng.next() * 9.0);
            let tint = green.lerp(vec3(0.115, 0.080, 0.018), rng.next());
            let blade = |u: f32, v: f32| {
                let side = aim.cross(Vec3::Y).normalize();
                let half = 0.030 * (v * PI).sin().max(0.0).powf(0.55) * (1.0 - 0.35 * v);
                let x = u * 2.0 - 1.0;
                let p = bulb + aim * (0.018 + long * v) + side * (x * half + bend * long * v * v);
                let y = rest(p.x, p.z).max(wave(vec2(p.x, p.z)) + 0.0012);
                // Corrugated, with a frilled rim.
                let frill = 0.0045
                    * x.abs().powi(3)
                    * (v * 46.0 + turn + x + 2.5 * noise(vec3(v * 7.0, turn, x))).sin()
                    * (0.6 + 0.4 * noise(vec3(v * 5.0, 3.0, turn)));
                let ridge =
                    0.0011 * (v * long * 330.0 + 14.0 * noise(vec3(x * 2.0, v * 6.0, turn))).sin();
                vec3(
                    p.x,
                    y + 0.002 + (frill + ridge) * 0.8 + 0.004 * (1.0 - v),
                    p.z,
                )
            };
            sheet(tris, KELP, 26, 130, |u, v| {
                let e = 0.004;
                let a = blade((u + e).min(1.0), v) - blade((u - e).max(0.0), v);
                let b = blade(u, (v + e).min(1.0)) - blade(u, (v - e).max(0.0));
                let n = b.cross(a).normalize_or(Vec3::Y);
                let mut c = corner(blade(u, v), if n.y < 0.0 { -n } else { n }, tint);
                c.uv = vec2(u, v);
                c
            });
        }
    }
}
