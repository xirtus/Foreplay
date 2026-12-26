//! Letters that are animals too: each wears the coat of another kind, and has
//! flesh and bone under it.
//!
//! `LETTERS` names a file with the distance to the letters (`-` inside), made
//! from a font: columns, rows, the size of a cell and of the margin where a
//! capital is 1 high, how many letters, where each ends, and the cells from
//! below upwards. `FRAMES` has for each picture: file, seconds, eye, target,
//! height seen, and from where to where coat, flesh are off, along the word.

use crate::beast::Beast;
use crate::layers;
use crate::macaw::noise;
use crate::slide::{matter, number};
use crate::trace::{Corner, Gone, Lens, Matter, Peel, Rng, Scene, Tri};
use crate::{save, scene, smooth, stride};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::shape::nets;
use matsynth::tissue::Tissue;
use std::f32::consts::PI;

/// How high a capital stands, metres, and half its depth.
const TALL: f32 = 1.45;
const HALF: f32 = 0.20;
const COAT: u16 = 900;

struct Word {
    wide: usize,
    high: usize,
    cell: f32,
    edge: f32,
    ends: Vec<f32>,
    far: Vec<f32>,
}

impl Word {
    fn read(file: &str) -> Self {
        let all = std::fs::read(file).expect("LETTERS names a file");
        let four = |i: usize| [all[4 * i], all[4 * i + 1], all[4 * i + 2], all[4 * i + 3]];
        let int = |i: usize| u32::from_le_bytes(four(i)) as usize;
        let real = |i: usize| f32::from_le_bytes(four(i));
        let many = int(4);
        let (wide, high) = (int(0), int(1));
        Self {
            wide,
            high,
            cell: real(2) * TALL,
            edge: real(3) * TALL,
            ends: (5..5 + many).map(|i| real(i) * TALL).collect(),
            far: (5 + many..5 + many + wide * high).map(|i| real(i) * TALL).collect(),
        }
    }
    fn long(&self) -> f32 {
        self.ends[self.ends.len() - 1]
    }
    /// Along the word and up, metres.
    fn at(&self, p: Vec2) -> f32 {
        let q = (p + self.edge) / self.cell;
        let q = q.clamp(Vec2::ZERO, vec2(self.wide as f32 - 1.01, self.high as f32 - 1.01));
        let (i, j) = (q.x as usize, q.y as usize);
        let t = q - vec2(i as f32, j as f32);
        let g = |i: usize, j: usize| self.far[j * self.wide + i];
        let row = |j: usize| g(i, j) + (g(i + 1, j) - g(i, j)) * t.x;
        row(j) + (row(j + 1) - row(j)) * t.y
    }
    /// How far a place in the world is from the letters: they run towards -Z,
    /// as one reads them from +X, and are round at the edges.
    fn far(&self, p: Vec3) -> f32 {
        let r = 0.13;
        let d = vec2(self.at(self.on(p)) + r, p.x.abs() - HALF + r);
        d.max(Vec2::ZERO).length() + d.max_element().min(0.0) - r
    }
    fn on(&self, p: Vec3) -> Vec2 {
        vec2(0.5 * self.long() - p.z, p.y - 0.01)
    }
    fn letter(&self, p: Vec3) -> usize {
        let x = self.on(p).x;
        self.ends.iter().position(|e| x < *e).unwrap_or(self.ends.len() - 1)
    }
}

/// The nearest and next nearest of points strewn at random.
fn cells(p: Vec2) -> (f32, f32, f32) {
    let c = p.floor();
    let (mut a, mut b, mut own) = (9.0f32, 9.0f32, 0.0);
    for k in 0..9 {
        let q = c + vec2((k % 3) as f32 - 1.0, (k / 3) as f32 - 1.0);
        let at = q + vec2(crate::macaw::hash(q.x, q.y), crate::macaw::hash(q.y + 7.0, q.x));
        let d = at.distance(p);
        if d < a {
            (b, a, own) = (a, d, crate::macaw::hash(q.x + 3.0, q.y - 5.0));
        } else {
            b = b.min(d);
        }
    }
    (a, b, own)
}

/// The colour of the hair here, for each letter that of another animal.
fn hue(letter: usize, p: Vec3) -> Vec3 {
    let q = vec2(p.z + 0.6 * p.x, p.y + 0.35 * p.x);
    let wob = q + vec2(noise(q * 2.3), noise(q * 2.3 + 9.0)) * 0.10;
    let own = 1.0 + 0.16 * noise(q * 60.0);
    own * match letter {
        // A plains zebra.
        0 => vec3(0.72, 0.66, 0.56).lerp(vec3(0.018, 0.014, 0.012), smooth(-0.08, 0.08, (wob.y * 44.0 + 5.0 * noise(q * 1.9) + 9.0 * wob.x).sin())),
        // A giraffe.
        1 => {
            let (a, b, k) = cells(wob * 6.5);
            vec3(0.66, 0.50, 0.30).lerp(vec3(0.26, 0.095, 0.030) * (0.75 + 0.5 * k), smooth(0.07, 0.13, b - a))
        }
        // A tiger.
        2 => {
            let s = (wob.y * 38.0 + 3.4 * noise(q * 2.9) + 2.2 * wob.x).sin() + 0.35 * noise(q * 6.0);
            vec3(0.56, 0.20, 0.035).lerp(vec3(0.70, 0.60, 0.46), smooth(0.5, 0.9, p.x * 4.0 - 0.9)).lerp(Vec3::splat(0.012), smooth(0.62, 0.78, s))
        }
        // A lion.
        3 => vec3(0.47, 0.285, 0.125) * (1.0 + 0.12 * noise(q * 4.0)),
        // A leopard.
        _ => {
            let (a, _, k) = cells(wob * 11.0);
            let r = 0.30 + 0.07 * k + 0.05 * noise(q * 40.0);
            let ring = smooth(0.13, 0.08, (a - r).abs()) * smooth(-0.45, -0.25, noise(q * 27.0 + 3.0));
            vec3(0.58, 0.36, 0.145).lerp(vec3(0.36, 0.175, 0.055), 0.7 * smooth(r, r - 0.08, a)).lerp(Vec3::splat(0.014), ring)
        }
    }
}

/// Hair on it, lying down and a little unruly.
fn fur(word: &Word, skin: &[Tri], many: usize, rng: &mut Rng) -> Vec<Tri> {
    let area = |t: &Tri| (t.c[1].p - t.c[0].p).cross(t.c[2].p - t.c[0].p).length();
    let all: f32 = skin.iter().map(area).sum();
    let mut out = Vec::new();
    for t in skin {
        let n = area(t) / all * many as f32;
        for _ in 0..n as usize + usize::from(rng.next() < n.fract()) {
            let (mut u, mut v) = (rng.next(), rng.next());
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let mix = |f: fn(&Corner) -> Vec3| f(&t.c[0]) * (1.0 - u - v) + f(&t.c[1]) * u + f(&t.c[2]) * v;
            let (p, n) = (mix(|c| c.p), mix(|c| c.n).normalize_or(Vec3::Y));
            let own = word.letter(p);
            // Longer on the lion.
            let long = (if own == 3 { 0.040 } else { 0.021 }) * (0.65 + 0.7 * rng.next());
            let q = vec2(p.z, p.y);
            let down = vec3(0.0, -1.0, 0.55 * noise(q * 2.1) + 0.5 * (rng.next() - 0.5));
            let lie = (down - n * down.dot(n)).normalize_or(n);
            let mid = p + (lie * 0.62 + n * 0.34) * long * 0.5;
            let tip = p + (lie * 0.92 + n * (0.28 + 0.16 * rng.next())) * long;
            let side = lie.cross(n).normalize_or(Vec3::X) * 0.00055;
            let colour = hue(own, p) * (0.78 + 0.44 * rng.next());
            let up = (n * 0.8 + side.normalize() * (rng.next() - 0.5)).normalize();
            let c = |p: Vec3| Corner { p, n: up, colour, uv: Vec2::ZERO };
            out.push(Tri { c: [c(p - side), c(p + side), c(mid)], kind: COAT + 1 });
            out.push(Tri { c: [c(mid - side * 0.8), c(mid + side * 0.8), c(tip)], kind: COAT + 1 });
        }
    }
    out
}

pub fn draw(size: (usize, usize), rays: usize) {
    let t0 = std::time::Instant::now();
    let said = |s: &str| println!("{s} {:.1} s", t0.elapsed().as_secs_f32());
    let word = Word::read(&std::env::var("LETTERS").expect("LETTERS names a file"));
    let half = 0.5 * word.long() + 0.1;
    let (low, high) = (vec3(-HALF - 0.05, -0.06, -half), vec3(HALF + 0.05, TALL + 0.08, half));
    let made = |deep: f32, cell: f32, of: &(dyn Fn(Vec3) -> (Vec3, Vec2) + Sync), kind: u16| {
        let s = nets(low, high, cell, &|p| word.far(p) + deep);
        let c = |i: usize| {
            let (colour, uv) = of(s.p[i]);
            Corner { p: s.p[i], n: s.n[i], colour, uv }
        };
        s.tris.iter().map(|t| Tri { c: t.map(c), kind }).collect::<Vec<_>>()
    };
    let hide = made(0.0, 0.008, &|p| (hue(word.letter(p), p) * 0.6, Vec2::ZERO), COAT);
    // Fibres run up the letters, with sinew where they begin and end.
    let flesh = |p: Vec3| {
        let ends = smooth(0.02, 0.30, p.y) * smooth(TALL, TALL - 0.28, p.y);
        (vec3(0.18 + 0.82 * ends * smooth(-0.55, -0.15, noise(vec2(p.z * 3.1, p.y * 1.1))), smooth(0.86, 0.98, (p.z * 17.0 + 1.3 * noise(vec2(p.z * 2.0, p.y * 1.3))).sin()), 0.4), vec2(p.z + 0.4 * p.x, p.y))
    };
    let meat = made(0.012, 0.007, &flesh, layers::kind(Tissue::Muscle));
    let bone = made(0.075, 0.006, &|_| (Vec3::Y, Vec2::ZERO), layers::kind(Tissue::Bone));
    said("letters");
    let mut rng = Rng(7);
    let mut coat = fur(&word, &hide, number("HAIRS", 900_000.0) as usize, &mut rng);
    coat.extend(hide);
    let mut world = Vec::new();
    stride::strip(&mut world, -8.0, 8.0, &mut rng);
    let borrowed = Beast::shell(&foreplay_fauna::Plan::zebra(5));
    let m = |k: u16, c: &Corner, _: bool, fine: f32| match k {
        901 => Some(Matter { colour: c.colour * 0.75, through: c.colour * 0.35, rough: 0.42, gloss: 0.030, n: c.n, film: Vec2::ZERO }),
        COAT => Some(Matter { colour: c.colour, through: Vec3::ZERO, rough: 0.8, gloss: 0.02, n: c.n, film: Vec2::ZERO }),
        layers::FIRST.. => matter(k, c, fine),
        _ => borrowed.matter(k, c, fine),
    };
    let sun = (vec3(0.75, 0.62, 0.55), vec3(3.6, 3.1, 2.4) * PI * 0.6, 0.02);
    let veld = |d: Vec3| stride::savanna(d, sun.0);
    let mut scene = Scene::new(world, &m, &scene::blue, &veld, sun);
    scene.peels = vec![Peel::new(coat, Vec::new(), None), Peel::new(bone, Vec::new(), Some(layers::kind(Tissue::SawnBone))), Peel::new(meat, Vec::new(), Some(layers::kind(Tissue::CutMuscle)))];
    said("sorted");
    let script = std::fs::read_to_string(std::env::var("FRAMES").expect("FRAMES names a file")).expect("the frames");
    for (i, l) in script.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let mut w = l.split_whitespace();
        let out = w.next().expect("a file");
        let n: Vec<f32> = w.map(|v| v.parse().expect("a number")).collect();
        if std::path::Path::new(out).exists() {
            continue;
        }
        let (eye, to) = (Vec3::from_slice(&n[1..]), Vec3::from_slice(&n[4..]));
        let far = eye.distance(to);
        let lens = Lens { eye, to, view: n[7] / far, open: 0.0, focus: far };
        let way = Vec3::Z;
        scene.peels[0].gone = Gone::Slab { way, from: n[8], to: n[9] };
        scene.peels[2].gone = Gone::Slab { way, from: n[10], to: n[11] };
        scene.peels[1].only = Gone::Slab { way, from: n[10], to: n[11] };
        scene.peels[2].only = Gone::Slab { way, from: n[8], to: n[9] };
        scene.lines = n[8..12].iter().map(|z| (*z, vec3(1.0, 0.93, 0.80) * number("LINE", 0.9))).collect();
        scene.shot = i as u64;
        save(out, &scene.clean(&lens, size, rays), size.0, number("LIGHT", 0.50));
        said(out);
    }
}
