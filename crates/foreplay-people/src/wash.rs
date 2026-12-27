// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How cloth creases when it is worn, and how jeans fade: for the photo studio per pixel, for games per point ([`crate::attire`]).

use bevy_math::Vec2;
use bevy_math::Vec3;

use crate::closet::Garment;
use crate::wardrobe::Dressed;

/// Smooth noise, -1 to 1.
#[must_use]
pub fn cloud(p: Vec2) -> f32 {
    let (c, f) = (p.floor(), p - p.floor());
    let t = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let n = |x: f32, y: f32| ((((c.x + x) * 12.9898 + (c.y + y) * 78.233).sin() * 43758.547).rem_euclid(1.0) - 0.5) * 2.0;
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    mix(mix(n(0.0, 0.0), n(1.0, 0.0), t.x), mix(n(0.0, 1.0), n(1.0, 1.0), t.x), t.y)
}

/// The streaks of a twill's warp; too fine to see from afar.
#[must_use]
pub fn warp(uv: Vec2, px: f32) -> f32 {
    let near = |size: f32| (1.5 - px / size).clamp(0.0, 1.0);
    0.13 * near(0.0009) * cloud(Vec2::new(uv.x / 0.0009, uv.y / 0.013)) + 0.055 * near(0.0022) * cloud(Vec2::new(uv.x / 0.0022, uv.y / 0.030)) + 0.03 * cloud(Vec2::new(uv.x / 0.006, uv.y / 0.05))
}

/// Indigo with this much worn off, or, less than 0, kept in a fold.
#[must_use]
pub fn washed(blue: Vec3, pale: f32) -> Vec3 {
    if pale > 0.0 { blue.lerp(blue.lerp(Vec3::new(0.30, 0.36, 0.40), 0.62), (pale * 0.75).min(1.0)) } else { blue * (1.0 + 0.7 * pale).max(0.35) }
}

/// [`washed`] for jeans of any colour: worn cloth is a lighter shade of its own dye, not grey.
#[must_use]
pub fn rubbed(dye: Vec3, pale: f32) -> Vec3 {
    if pale > 0.0 { dye.lerp(dye.max(Vec3::splat(0.004)).powf(0.5) * 0.66, (pale * 0.60).min(1.0)) } else { washed(dye, pale) }
}

/// Where wear takes the blue out of jeans: the front of the thighs, the seat, the ridges of the
/// creases that sitting presses in at the hips, and what stands up along the seams.
#[derive(Clone, Debug)]
pub struct Wash {
    /// How far the leg reaches from the middle at each height, in front and behind.
    span: [Vec<[f32; 2]>; 2],
    low: f32,
    pub fork: f32,
    knee: f32,
}

impl Wash {
    /// Of the garment worn as number `which`; `None` unless it is jeans cut from real pieces.
    #[must_use]
    pub fn new(d: &Dressed, which: usize, g: &Garment) -> Option<Self> {
        let _ = g.design.trousers.filter(|_| g.cloth == "denim")?;
        let s = &d.worn[which].sewn;
        let low = s.flat.iter().flatten().map(|p| p.y).fold(f32::MAX, f32::min);
        let mut span = [vec![[f32::MAX, 0.0f32]; 80], vec![[f32::MAX, 0.0]; 80]];
        for (q, back) in s.flat.iter().zip(&s.back) {
            let (a, b) = (q.iter().map(|p| p.y).fold(f32::MAX, f32::min), q.iter().map(|p| p.y).fold(f32::MIN, f32::max));
            for k in ((a - low) / 0.02) as usize..=(((b - low) / 0.02) as usize).min(79) {
                let e = &mut span[usize::from(*back)][k];
                q.iter().for_each(|p| *e = [e[0].min(p.x.abs()), e[1].max(p.x.abs())]);
            }
        }
        let j = d.measures().joints;
        Some(Self { span, low, fork: d.measures().for_trousers().crotch, knee: j[3].y })
    }

    /// How far across the leg `p` is: 0 at the inner seam, 1 at the outer.
    #[must_use]
    pub fn across(&self, p: Vec2, back: bool) -> f32 {
        let k = ((p.y - self.low) / 0.02 - 0.5).clamp(0.0, 78.0);
        let l = &self.span[usize::from(back)];
        let (a, b, t) = (l[k as usize], l[k as usize + 1], k.fract());
        let of = |e: [f32; 2]| if e[1] > e[0] { (p.x.abs() - e[0]) / (e[1] - e[0]) } else { 0.5 };
        (of(a) + (of(b) - of(a)) * t).clamp(0.0, 1.0)
    }

    /// How much paler the cloth is at `p` (less than 0 darker), and which way its creases tilt it.
    #[must_use]
    pub fn worn(&self, p: Vec2, back: bool) -> (f32, f32) {
        let u = self.across(p, back);
        let hill = |x: f32, mid: f32, wide: f32| (-((x - mid) / wide).powi(2)).exp();
        let step = |x: f32, a: f32, b: f32| { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) };
        let side = if p.x < 0.0 { 7.3 } else { 0.0 };
        let patchy = 1.0 + 0.30 * cloud(p / 0.045 + side) + 0.15 * cloud(p / 0.014 + side);
        let thigh = self.fork - self.knee;
        let mut pale = if back {
            0.75 * hill(u, 0.50, 0.30) * hill(p.y, self.fork + 0.045, 0.075) + 0.30 * hill(u, 0.5, 0.25) * hill(p.y, self.fork - 0.65 * thigh, 0.45 * thigh)
        } else {
            hill(u, 0.52, 0.27) * step(p.y, self.knee - 0.10, self.knee + 0.45 * thigh) * step(p.y, self.fork + 0.05, self.fork - 0.09)
        } * patchy;
        let mut tilt = 0.0;
        if !back {
            // the creases fan out from between the legs, each a little its own way
            let up = p.y - self.fork;
            let on = step(up, -0.045, -0.01) * step(up, 0.135, 0.085) * step(u, 0.06, 0.28) * (1.0 - 0.5 * step(u, 0.85, 1.0));
            if on > 0.0 {
                let way = (up + 0.022 * (1.0 - u) * (1.0 - u) - 0.018 * u * u) / 0.031 + 0.75 * cloud(Vec2::new(u * 2.6 + side, up / 0.05)) + 0.2 * cloud(Vec2::new(u * 9.0, up / 0.02 + side));
                let turn = way * std::f32::consts::TAU;
                let much = on * (0.65 + 0.55 * cloud(Vec2::new(u * 3.0 + side, way.round() * 3.7))).max(0.0);
                pale += much * (0.60 * (0.5 + 0.5 * turn.cos()).powi(3) - 0.20);
                tilt = -0.13 * much * turn.sin();
            }
        }
        (pale, tilt)
    }
}

/// How high the creases of a cloth stand when it is worn, metres, and how wide they are; by
/// [`Garment::cloth`].
#[must_use]
pub fn crease(cloth: &str) -> [f32; 2] {
    match cloth {
        "canvas" => [0.0008, 0.034],
        "jersey" => [0.0012, 0.038],
        "poplin" => [0.0012, 0.030],
        "denim" | "ripped denim" => [0.0010, 0.036],
        "corduroy" => [0.0008, 0.044],
        "linen" => [0.0017, 0.026],
        "hemp" => [0.0015, 0.030],
        "wool twill" => [0.0005, 0.045],
        "wool knit" | "cable knit" | "fair isle" | "loose knit" => [0.0006, 0.050],
        "rib knit" => [0.0004, 0.040],
        "rayon" => [0.0009, 0.034],
        "silk" => [0.0009, 0.030],
        "silk satin" => [0.0008, 0.040],
        "recycled silk" => [0.0010, 0.032],
        "velvet" => [0.0006, 0.045],
        "velour" => [0.0007, 0.045],
        "lycra" => [0.0, 0.040],
        "assuit" | "assuit club" => [0.0005, 0.035],
        "fishnet" => [0.0, 0.035],
        _ => [0.0008, 0.034],
    }
}

fn lattice(x: i32, y: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 13;
    (h & 0xFFFF) as f32 / 32_767.5 - 1.0
}

/// Smooth, -1 to 1; shaders have the same (`worn_soft`).
#[must_use]
pub fn soft(p: Vec2) -> f32 {
    let (c, f) = (p.floor(), p - p.floor());
    let t = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let (x, y) = (c.x as i32, c.y as i32);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    mix(mix(lattice(x, y), lattice(x + 1, y), t.x), mix(lattice(x, y + 1), lattice(x + 1, y + 1), t.x), t.y)
}

/// Creases of worn cloth, 0 to 1: rounded ridges that run mostly across, some long, some short,
/// and more of them in some places than in others. One wide.
#[must_use]
pub fn creased(p: Vec2) -> f32 {
    let q = p + 0.55 * Vec2::new(soft(p * 0.6 + 7.1), soft(p * 0.6 + 31.7));
    let ridge = |v: f32| { let r = 1.0 - (v * v + 0.02).sqrt(); r * r };
    let many = (0.55 + 0.75 * soft(p * 0.31 + 3.3)).clamp(0.0, 1.0);
    many * (0.68 * ridge(soft(Vec2::new(q.x * 0.42, q.y))) + 0.32 * ridge(soft(Vec2::new(q.x * 0.9 + q.y * 0.8, q.y * 1.9 - q.x * 0.7))))
}
