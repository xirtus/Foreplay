//! What comes to a carcass: bluebottles, their eggs and maggots, and the black
//! carrion beetles that hunt them.
//!
//! Where they are follows the pig and boar carcasses in PMC13299472 and
//! PMC7157510: eggs and maggots at openings and wounds first, maggots packed
//! side by side in wet folds, flies scattered over the hide. Sizes are those of
//! *Calliphora vomitoria* (10 to 14 mm, maggots up to 18 mm) and *Necrodes
//! littoralis* (15 to 25 mm). How many there are is a guess.

use crate::macaw::noise;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

const GRUB: u16 = 70;
const FLY: u16 = 71;
const EYE: u16 = 72;
const WING: u16 = 73;
const BLACK: u16 = 74;

/// Where one sits: its place, the way it looks, and what is up for it.
#[derive(Clone, Copy)]
struct Seat {
    at: Vec3,
    turn: Quat,
}

impl Seat {
    fn new(at: Vec3, up: Vec3, spin: f32) -> Self {
        let lay = Quat::from_rotation_arc(Vec3::Y, up.normalize_or(Vec3::Y));
        Self { at, turn: lay * Quat::from_rotation_y(spin) }
    }
    fn put(&self, p: Vec3) -> Vec3 {
        self.at + self.turn * p
    }
}

fn ball(tris: &mut Vec<Tri>, kind: u16, s: &Seat, mid: Vec3, half: Vec3, colour: Vec3, [around, along]: [usize; 2]) {
    sheet(tris, kind, around, along, |u, v| {
        let (a, b) = (u * TAU, v * PI);
        let d = vec3(b.sin() * a.cos(), b.sin() * a.sin(), b.cos());
        Corner { p: s.put(mid + d * half), n: (s.turn * (d / half)).normalize(), colour, uv: vec2(u, v) }
    });
}

fn leg(tris: &mut Vec<Tri>, s: &Seat, way: [Vec3; 4], thick: f32) {
    let way = way.map(|p| s.put(p));
    for w in way.windows(2) {
        let along = (w[1] - w[0]).normalize_or(Vec3::Y);
        let (x, y) = along.any_orthonormal_pair();
        sheet(tris, BLACK, 4, 1, |u, v| {
            let d = x * (u * TAU).cos() + y * (u * TAU).sin();
            Corner { p: w[0].lerp(w[1], v) + d * thick, n: d, colour: Vec3::splat(0.012), uv: Vec2::ZERO }
        });
    }
}

/// A maggot: blunt behind, pointed in front, ringed, and never straight.
fn grub(tris: &mut Vec<Tri>, s: &Seat, long: f32, own: f32, fine: bool, time: f32) {
    let hue = vec3(0.40, 0.31, 0.19).lerp(vec3(0.17, 0.105, 0.060), smooth(-0.3, 0.6, noise(vec2(own, 3.0))));
    let bend = 1.6 * noise(vec2(own * 1.7, 8.0));
    let lift = 0.25 * noise(vec2(own * 2.3, 1.0));
    // Each squirms at its own pace: a bend runs along it, and rings swell and shrink from tail to head.
    let pace = time * (3.0 + 5.0 * noise(vec2(own * 0.9, 5.0)).abs()) + own * 7.0;
    let squirm = if time > 0.0 { 1.0 } else { 0.0 };
    let (around, along) = if fine { (9, 26) } else { (5, 7) };
    let r = 0.125 * long;
    sheet(tris, GRUB, around, along, |u, v| {
        let t = v - 0.5;
        let a = bend * t + squirm * 0.95 * (pace - 3.4 * v).sin() * t;
        let mid = vec3(a.sin() * t * 0.5, r / long * 0.8 + lift * t * t, t) * long;
        let thick = r * (smooth(0.0, 0.14, v) * (1.0 - v.powf(2.6))).max(0.0).sqrt() * (1.0 + if fine { 0.07 * (v * TAU * 11.0).sin() } else { 0.0 } + squirm * 0.13 * (1.7 * pace - 8.0 * v).sin());
        let d = vec3((u * TAU).cos(), (u * TAU).sin(), 0.0);
        Corner { p: s.put(mid + d * thick), n: s.turn * vec3(d.x, d.y, 0.5 * (2.0 * v - 1.0)).normalize(), colour: hue, uv: vec2(u, v) }
    });
}

/// A bluebottle; `up` lifts its wings to fly.
fn fly(tris: &mut Vec<Tri>, s: &Seat, long: f32, up: bool, rng: &mut Rng) {
    let k = long / 0.012;
    let mm = |x: f32, y: f32, z: f32| vec3(x, y, z) * 1e-3 * k;
    ball(tris, FLY, s, mm(0.0, 3.4, 1.4), mm(2.1, 2.0, 2.5), vec3(0.020, 0.024, 0.036), [14, 10]);
    ball(tris, FLY, s, mm(0.0, 3.1, -2.7), mm(2.5, 2.1, 3.5), vec3(0.018, 0.034, 0.095), [14, 10]);
    ball(tris, BLACK, s, mm(0.0, 3.2, 4.4), mm(1.7, 1.5, 1.0), Vec3::splat(0.020), [10, 8]);
    for x in [-1.0, 1.0] {
        ball(tris, EYE, s, mm(1.05 * x, 3.5, 4.6), mm(0.85, 1.25, 0.95), vec3(0.16, 0.022, 0.012), [10, 8]);
        // Three legs a side, bent at the knee.
        for (z, out) in [(2.6, 3.2), (1.2, 4.4), (-0.2, 3.8)] {
            let reach = (z - 1.2) * 1.7 + 0.5 * (rng.next() - 0.5);
            leg(tris, s, [mm(1.2 * x, 2.2, z), mm(0.72 * out * x, 3.0, z + 0.4 * reach), mm(out * x, 0.7, z + reach), mm((out + 1.1) * x, 0.05, z + 1.4 * reach)], 0.00016 * k);
        }
        // Wings lie back over the sides, longer than the body.
        let open = if up { 1.35 } else { 0.30 + 0.15 * rng.next() };
        let tilt = if up { 1.6 * (rng.next() - 0.3) } else { 0.22 };
        sheet(tris, WING, 5, 12, |u, v| {
            let wide = 1.9 * (PI * v.powf(0.75)).sin().max(0.0).powf(0.55) * (2.0 * u - 1.0);
            let q = Quat::from_rotation_z(-tilt * x) * Quat::from_rotation_y(-open * x) * vec3(wide * x, 0.12 * (u * 9.0).sin(), -9.6 * v);
            let p = mm(1.4 * x + q.x, 4.7 + q.y, 1.0 + q.z);
            Corner { p: s.put(p), n: s.turn * Vec3::Y, colour: Vec3::ONE, uv: vec2(u, v) }
        });
    }
}

fn beetle(tris: &mut Vec<Tri>, s: &Seat, long: f32) {
    let k = long / 0.020;
    let mm = |x: f32, y: f32, z: f32| vec3(x, y, z) * 1e-3 * k;
    let coal = Vec3::splat(0.011);
    ball(tris, BLACK, s, mm(0.0, 2.6, -2.8), mm(4.4, 2.0, 7.0), coal, [22, 14]);
    ball(tris, BLACK, s, mm(0.0, 2.4, 5.2), mm(3.5, 1.5, 2.7), coal, [16, 10]);
    ball(tris, BLACK, s, mm(0.0, 2.0, 8.6), mm(1.5, 1.1, 1.7), coal, [12, 8]);
    for x in [-1.0, 1.0] {
        for (z, out, reach) in [(5.0, 6.0, 3.2), (1.5, 7.4, -0.8), (-1.5, 8.0, -5.0)] {
            leg(tris, s, [mm(2.0 * x, 1.6, z), mm(0.62 * out * x, 2.9, z + 0.5 * reach), mm(out * x, 0.6, z + reach), mm((out + 1.6) * x, 0.1, z + 1.3 * reach)], 0.00036 * k);
        }
        leg(tris, s, [mm(0.7 * x, 2.4, 9.8), mm(2.0 * x, 3.2, 12.0), mm(3.4 * x, 3.2, 13.6), mm(4.2 * x, 2.8, 14.8)], 0.00022 * k);
    }
}

/// All that crawls and flies here, to be drawn at any moment.
#[derive(Default)]
pub struct Colony {
    grubs: Vec<(Seat, f32, f32)>,
    flies: Vec<(Seat, f32, u64)>,
    beetles: Vec<(Seat, f32, f32)>,
    /// Those in the air: what they keep to, and their own luck.
    air: Vec<(Vec3, f32)>,
}

impl Colony {
    /// `time` 0 is all of them at rest.
    pub fn at(&self, time: f32, eye: Vec3, near: f32) -> Vec<Tri> {
        let threads = std::thread::available_parallelism().map_or(4, usize::from);
        let part = self.grubs.len().div_ceil(threads).max(1);
        let mut all: Vec<Tri> = std::thread::scope(|s| {
            let hands: Vec<_> = self.grubs.chunks(part).map(|c| s.spawn(move || {
                let mut out = Vec::new();
                for &(seat, long, own) in c {
                    let mut seat = seat;
                    if time > 0.0 {
                        // To and fro, and the whole heap heaves.
                        let q = seat.at * 9.0;
                        let heave = noise(vec2(q.x + 0.7 * q.y + 0.55 * time, q.z - 0.4 * time));
                        seat.at += seat.turn * vec3(0.0, 0.0022 * heave, 0.0030 * (time * (1.1 + noise(vec2(own, 2.0))) + own).sin());
                        seat.turn *= Quat::from_rotation_y(0.45 * noise(vec2(own * 3.1, time * 0.8)));
                    }
                    grub(&mut out, &seat, long, own, eye.distance(seat.at) < near, time);
                }
                out
            })).collect();
            hands.into_iter().flat_map(|h| h.join().expect("a thread stopped")).collect()
        });
        for &(seat, long, own) in &self.flies {
            let mut seat = seat;
            if time > 0.0 {
                // It sits, turns with a jerk, runs a few steps, sits.
                let k = own as f32 * 0.37;
                let beat = time * 0.9 + k.fract() * 7.0;
                let (n, go) = (beat.floor(), smooth(0.0, 0.16, beat.fract()));
                let when = |n: f32| (noise(vec2(n * 1.7 + k, k)) * 2.6, noise(vec2(k, n * 2.3)) * 0.012);
                let ((a, x), (b, y)) = (when(n), when(n + 1.0));
                seat.turn *= Quat::from_rotation_y(a + (b - a) * go);
                seat.at += seat.turn * Vec3::Z * (x + (y - x) * go);
            }
            fly(&mut all, &seat, long, false, &mut Rng(own));
        }
        for &(seat, long, own) in &self.beetles {
            let mut seat = seat;
            if time > 0.0 {
                seat.at += seat.turn * Vec3::Z * 0.010 * noise(vec2(own, time * 0.6));
                seat.turn *= Quat::from_rotation_y(0.5 * noise(vec2(time * 0.5, own)));
            }
            beetle(&mut all, &seat, long);
        }
        for &(mid, own) in &self.air {
            let way = |t: f32| {
                let n = |o: f32, k: f32| noise(vec2(own * 3.7 + o, t * k)) + 0.35 * noise(vec2(own * 1.9 - o, t * 3.1 * k + 9.0));
                mid + vec3(1.1 * n(1.0, 0.75), 0.55 * n(4.0, 0.9), 1.3 * n(8.0, 0.7))
            };
            let (at, next) = (way(time), way(time + 0.03));
            let v = (next - at) / 0.03;
            let turn = Quat::from_rotation_arc(Vec3::Z, v.with_y(0.35 * v.y).normalize_or(Vec3::Z));
            fly(&mut all, &Seat { at, turn }, 0.0125, true, &mut Rng(own.to_bits() as u64 * 31 + (time * 96.0) as u64 * 977 + 5));
        }
        all
    }

    /// And so many in the air over `mid`.
    pub fn swarm(&mut self, mid: Vec3, many: usize, rng: &mut Rng) {
        self.air.extend((0..many).map(|_| (mid + vec3(rng.next() - 0.5, 0.30 + 0.5 * rng.next(), rng.next() - 0.5) * vec3(1.2, 0.8, 1.9), rng.next() * 400.0)));
    }
}

/// Lays them on what is there. `wet` says for a triangle how good a place it is
/// for maggots, 0 to 1, and how good for flies.
pub fn lay(all: &mut Vec<Tri>, wet: impl Fn(&Tri) -> [f32; 2], rng: &mut Rng) -> Colony {
    let (mut new, mut own) = (Vec::new(), Colony::default());
    let (mut grubs, mut flies, mut eggs, mut beetles) = (0, 0, 0, 0);
    let seen = all.len();
    for i in 0..seen {
        let t = all[i];
        let [good, fine] = wet(&t);
        if good <= 0.0 && fine <= 0.0 {
            continue;
        }
        let [a, b, c] = t.c.map(|c| c.p);
        let n = (b - a).cross(c - a);
        let area = 0.5 * n.length();
        let n = n.normalize_or(Vec3::Y);
        let n = if n.dot(t.c[0].n) < 0.0 { -n } else { n };
        let mut spot = |rng: &mut Rng| {
            let (mut u, mut v) = (rng.next(), rng.next());
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            a + (b - a) * u + (c - a) * v
        };
        let some = |x: f32, rng: &mut Rng| x as usize + usize::from(rng.next() < x.fract());
        for _ in 0..some(area * 46_000.0 * good, rng) {
            let at = spot(rng);
            let lean = (n + vec3(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5) * 0.9).normalize_or(n);
            let long = 0.0085 + 0.0075 * rng.next();
            own.grubs.push((Seat::new(at + n * 0.004 * rng.next() * good, lean, rng.next() * TAU), long, rng.next() * 900.0));
            grubs += 1;
        }
        for _ in 0..some(area * 110.0 * fine, rng) {
            let at = spot(rng);
            own.flies.push((Seat::new(at, n, rng.next() * TAU), 0.0105 + 0.0030 * rng.next(), (rng.next() * 1.0e6) as u64 + 1));
            flies += 1;
        }
        // Clutches are laid at the edge of what is wet.
        for _ in 0..some(area * 60.0 * fine * smooth(0.0, 0.1, good) * smooth(0.6, 0.3, good), rng) {
            let mid = spot(rng);
            let (x, y) = n.any_orthonormal_pair();
            for _ in 0..170 {
                let (r, a) = (0.011 * rng.next().sqrt(), rng.next() * TAU);
                let at = mid + (x * a.cos() + y * a.sin() * 0.6) * r + n * (0.0025 * rng.next() * (1.0 - r / 0.011));
                let s = Seat::new(at, (n + x * (rng.next() - 0.5)).normalize(), 0.6 * rng.next());
                ball(&mut new, GRUB, &s, Vec3::ZERO, vec3(0.00026, 0.00026, 0.00080), vec3(0.66, 0.60, 0.42), [5, 4]);
            }
            eggs += 1;
        }
        for _ in 0..some(area * 9.0 * good, rng) {
            let at = spot(rng);
            own.beetles.push((Seat::new(at + n * 0.003, n, rng.next() * TAU), 0.016 + 0.008 * rng.next(), rng.next() * 90.0));
            beetles += 1;
        }
    }
    println!("{grubs} maggots, {flies} flies, {eggs} clutches of eggs, {beetles} beetles");
    all.append(&mut new);
    own
}

pub fn matter(kind: u16, c: &Corner) -> Option<Matter> {
    let flat = Matter { colour: c.colour, through: Vec3::ZERO, rough: 0.3, gloss: 0.04, n: c.n, film: Vec2::ZERO };
    Some(match kind {
        GRUB => {
            // The dark gut shows through its skin.
            let dark = smooth(0.35, 0.5, c.uv.y) * smooth(0.95, 0.7, c.uv.y) * smooth(0.30, 0.0, (c.uv.x - 0.25).abs());
            Matter { colour: c.colour.lerp(vec3(0.20, 0.11, 0.06), 0.45 * dark), through: c.colour * 0.25, rough: 0.24, ..flat }
        }
        FLY => {
            // Metal blue, dusted grey, ringed.
            let ring = 0.75 + 0.25 * (c.uv.y * 28.0).sin();
            Matter { colour: c.colour * ring, rough: 0.34, gloss: 0.055, ..flat }
        }
        EYE => Matter { rough: 0.35, ..flat },
        WING => {
            let vein = smooth(0.06, 0.02, ((c.uv.x * 5.0 + 0.6 * c.uv.y).fract() - 0.5).abs());
            // Clear as glass: only some of the rays meet it.
            let luck = (c.p.x * 9719.7 + c.p.y * 6171.3 + c.p.z * 7733.1).sin() * 43758.547;
            if luck - luck.floor() > 0.16 + 0.6 * vein {
                return None;
            }
            Matter { colour: vec3(0.07, 0.062, 0.05).lerp(Vec3::splat(0.03), vein), through: Vec3::splat(0.05), rough: 0.30, gloss: 0.03, ..flat }
        }
        BLACK => Matter { colour: c.colour, rough: 0.30, gloss: 0.045, ..flat },
        _ => return None,
    })
}
