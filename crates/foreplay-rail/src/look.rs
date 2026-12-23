// SPDX-License-Identifier: MPL-2.0
//! What each piece is made of, worked out at a point inside the piece.
//!
//! Nothing here is a picture: grain, weave, inlay and wear are functions of the place in the piece
//! and of the piece's own seed, so no two boards match and nothing repeats.

use crate::model::{Shape, chance, mix};
use bevy_math::{Vec2, Vec3};
use matsynth::carpet::{Carpet, Design, weave};
use matsynth::mural::{self, Style, Web};
use matsynth::pile::{PILES, Pile, stand};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::sync::{Arc, LazyLock, PoisonError, RwLock};

/// The sort of surface. The tint of a [`Finish`] is its main colour, linear.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Coach enamel, rubbed and varnished.
    Enamel,
    /// The same after some weeks of road and soot: frames, bogies, roofs.
    Grimy,
    /// Bright worked steel with a film of oil.
    Steel,
    /// Dark forged or cast iron.
    Iron,
    /// Top polished by wheels, sides brown.
    Rail,
    /// Tyre of a wheel: tread bright, faces dark.
    Tyre,
    /// Rust that has settled: chairs, spikes, plates.
    Rusty,
    Brass,
    Copper,
    Nickel,
    Gilt,
    /// Planed and varnished wood; the tint is its heartwood.
    Wood,
    /// Knotty figured veneer under polish.
    Burr,
    /// A veneered panel: burr field, light and dark stringing, a spray of flowers let in.
    Marquetry,
    /// Squared stone laid in courses, weathered.
    Masonry,
    /// Creosoted sleeper out in the weather.
    Sleeper,
    /// Floorboards, waxed.
    Boards,
    /// Cut silk velvet.
    Velvet,
    /// Velvet cut to a pattern on a pale satin ground.
    Genoa,
    /// Woven silk with a pattern.
    Damask,
    /// Woven wool carpet with a border.
    Carpet,
    /// Carpet tied knot by knot to fit its floor: the design (as in `matsynth::carpet::Design::ALL`)
    /// plus four times the colourway, 0 to 2. Its wool brings its own colours; the tint does nothing.
    Persian(u8),
    /// Carpet work made to sit on: the field of such a carpet, knotted finer, repeating as in a
    /// mirror. Numbers as for [`Kind::Persian`].
    Turkey(u8),
    /// White table linen with woven ornament.
    Linen,
    Lace,
    /// Silk cord, tassels, fringe.
    Cord,
    Leather,
    /// Leather pressed with ornament and gilded.
    GiltLeather,
    /// Ceiling panel painted with ornament round its edge.
    Fresco,
    /// Ceiling panel painted by hand to its own size: 0 vines on lime, 1 gilded scrolls on blue,
    /// 2 a night of gold dust (`matsynth::mural::Style::ALL`). The tint does nothing.
    Mural(u8),
    /// Rubbed canvas on a roof or a bellows.
    Canvas,
    Glass,
    /// Glass etched with ornament.
    Etched,
    /// Cut crystal, bottles, lamp chimneys.
    Crystal,
    /// Lamp glass lit from inside; the tint is its light.
    Glow,
    Fire,
    Mirror,
    /// Glazed china; plates get a coloured and gilded rim.
    China,
    Marble,
    Paper,
    Coal,
    Stone,
    Earth,
    Wine,
    Food,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finish {
    pub kind: Kind,
    pub tint: [f32; 3],
}

/// A finish with a colour, linear.
#[must_use]
pub const fn finish(kind: Kind, r: f32, g: f32, b: f32) -> Finish {
    Finish { kind, tint: [r, g, b] }
}

/// The finishes of the train.
pub mod of {
    use super::{Finish, Kind, finish};
    pub const STEEL: Finish = finish(Kind::Steel, 0.60, 0.585, 0.56);
    pub const IRON: Finish = finish(Kind::Iron, 0.050, 0.048, 0.046);
    pub const RAIL: Finish = finish(Kind::Rail, 0.115, 0.060, 0.034);
    pub const TYRE: Finish = finish(Kind::Tyre, 0.10, 0.092, 0.086);
    pub const RUSTY: Finish = finish(Kind::Rusty, 0.105, 0.052, 0.028);
    pub const BRASS: Finish = finish(Kind::Brass, 0.88, 0.62, 0.27);
    pub const COPPER: Finish = finish(Kind::Copper, 0.91, 0.46, 0.30);
    pub const NICKEL: Finish = finish(Kind::Nickel, 0.76, 0.73, 0.68);
    pub const GILT: Finish = finish(Kind::Gilt, 0.95, 0.66, 0.25);
    pub const TEAK: Finish = finish(Kind::Wood, 0.330, 0.118, 0.036);
    pub const MAHOGANY: Finish = finish(Kind::Wood, 0.215, 0.054, 0.020);
    pub const ROSEWOOD: Finish = finish(Kind::Wood, 0.150, 0.046, 0.024);
    pub const SATINWOOD: Finish = finish(Kind::Wood, 0.560, 0.320, 0.105);
    pub const EBONY: Finish = finish(Kind::Wood, 0.020, 0.013, 0.010);
    pub const OAK: Finish = finish(Kind::Wood, 0.380, 0.215, 0.095);
    pub const BURR: Finish = finish(Kind::Burr, 0.300, 0.125, 0.042);
    pub const MARQUETRY: Finish = finish(Kind::Marquetry, 0.300, 0.125, 0.042);
    pub const SLEEPER: Finish = finish(Kind::Sleeper, 0.118, 0.090, 0.068);
    pub const BOARDS: Finish = finish(Kind::Boards, 0.330, 0.170, 0.070);
    pub const BLACK: Finish = finish(Kind::Enamel, 0.010, 0.010, 0.011);
    pub const FRAME: Finish = finish(Kind::Grimy, 0.022, 0.020, 0.019);
    pub const GLASS: Finish = finish(Kind::Glass, 0.93, 0.96, 0.94);
    pub const ETCHED: Finish = finish(Kind::Etched, 0.93, 0.95, 0.93);
    pub const CRYSTAL: Finish = finish(Kind::Crystal, 0.97, 0.98, 0.98);
    pub const MIRROR: Finish = finish(Kind::Mirror, 0.90, 0.91, 0.90);
    pub const LINEN: Finish = finish(Kind::Linen, 0.80, 0.78, 0.73);
    pub const LACE: Finish = finish(Kind::Lace, 0.78, 0.74, 0.65);
    pub const CHINA: Finish = finish(Kind::China, 0.80, 0.79, 0.76);
    pub const MARBLE: Finish = finish(Kind::Marble, 0.76, 0.73, 0.69);
    pub const COAL: Finish = finish(Kind::Coal, 0.014, 0.014, 0.015);
    pub const BALLAST: Finish = finish(Kind::Stone, 0.265, 0.245, 0.220);
    pub const CORD: Finish = finish(Kind::Cord, 0.62, 0.40, 0.13);
}

/// Silk velvet of the seats and curtains, and the wool of the floors.
pub const VELVET: Pile = PILES[0].1;
pub const PLUSH: Pile = PILES[1].1;
pub const WOOL: Pile = PILES[3].1;
/// Silk lying flat in a satin.
pub const SILK: Pile = PILES[4].1;

/// Everything a renderer needs to know at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surface {
    pub base: Vec3,
    pub metal: f32,
    pub rough: f32,
    /// Clear varnish or glaze on top.
    pub coat: f32,
    pub coat_rough: f32,
    /// Light caught by fibres that stand on end.
    pub sheen: f32,
    /// Share of it that is velvet or carpet: standing fibres, which way they point (in the space of
    /// the piece) and what they are. Light them with [`matsynth::pile::glance`].
    pub pile: f32,
    pub nap: Vec3,
    pub fibre: Pile,
    /// Share of light that goes straight through, tinted by `base`.
    pub clear: f32,
    pub glow: Vec3,
    /// In the space of the piece.
    pub normal: Vec3,
}

fn hash(x: i32, y: i32, z: i32, s: u32) -> f32 {
    let mut h = s ^ (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    ((h ^ (h >> 15)) >> 8) as f32 / 16_777_216.0
}

/// Smooth noise, 0..1.
#[must_use]
pub fn noise(p: Vec3, s: u32) -> f32 {
    let f = p.floor();
    let t = p - f;
    let u = t * t * (Vec3::splat(3.0) - 2.0 * t);
    let (x, y, z) = (f.x as i32, f.y as i32, f.z as i32);
    let c = |i, j, k| hash(x.wrapping_add(i), y.wrapping_add(j), z.wrapping_add(k), s);
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    l(
        l(l(c(0, 0, 0), c(1, 0, 0), u.x), l(c(0, 1, 0), c(1, 1, 0), u.x), u.y),
        l(l(c(0, 0, 1), c(1, 0, 1), u.x), l(c(0, 1, 1), c(1, 1, 1), u.x), u.y),
        u.z,
    )
}

#[must_use]
pub fn fbm(p: Vec3, s: u32, octaves: u32) -> f32 {
    let (mut sum, mut a, mut q, mut all) = (0.0, 0.5, p, 0.0);
    for i in 0..octaves {
        sum += a * noise(q, s.wrapping_add(i * 101));
        all += a;
        a *= 0.5;
        q = q * 2.03 + Vec3::splat(11.7);
    }
    sum / all
}

/// 0 below `a`, 1 above `b`, smooth between.
fn step(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Wool pile over a colour already there.
fn wool(s: &mut Surface, seed: u32, p: Vec3, n: Vec3, px: f32) {
    let here = stand(&WOOL, p.to_array(), n.to_array(), [0.0, 0.0, 1.0], seed, px);
    s.base *= here.tone;
    s.rough = 0.95;
    s.sheen = 0.35;
    s.pile = 1.0;
    s.nap = Vec3::from(here.way);
    s.fibre = WOOL;
}

/// The carpet of this sort and size; tied once, then kept.
fn tied(sort: u8, size: Vec2) -> Arc<Carpet> {
    type Kept = RwLock<HashMap<(u8, [u32; 2]), Arc<Carpet>>>;
    static KEPT: LazyLock<Kept> = LazyLock::new(Kept::default);
    let key = (sort, size.to_array().map(f32::to_bits));
    if let Some(c) = KEPT.read().unwrap_or_else(PoisonError::into_inner).get(&key) {
        return c.clone();
    }
    let mut all = KEPT.write().unwrap_or_else(PoisonError::into_inner);
    all.entry(key).or_insert_with(|| Arc::new(weave(Design::ALL[usize::from(sort % 4)], size.to_array(), u32::from(sort / 4)))).clone()
}

/// How much larger a mural is composed than it is painted, so that its borders suit a railway car.
const FINER: f32 = 2.4;

/// The painting for a panel of this size; painted once, then kept. Metres of the panel to a texel: 3 mm.
fn painted(style: u8, size: Vec2) -> Arc<mural::Page> {
    type Kept = RwLock<HashMap<(u8, [u32; 2]), Arc<mural::Page>>>;
    static KEPT: LazyLock<Kept> = LazyLock::new(Kept::default);
    let key = (style, size.to_array().map(f32::to_bits));
    if let Some(c) = KEPT.read().unwrap_or_else(PoisonError::into_inner).get(&key) {
        return c.clone();
    }
    let mut all = KEPT.write().unwrap_or_else(PoisonError::into_inner);
    all.entry(key).or_insert_with(|| {
        let h = size * 0.5 * FINER;
        // it grows from the middle of its lower long side
        let web = Web { edge: vec![[-h.x, -h.y], [h.x, -h.y], [h.x, h.y], [-h.x, h.y]], root: [0.0, -h.y], heart: [0.0, 0.0], seed: 11 + u32::from(style), note: 3 };
        Arc::new(mural::grow(&web, Style::ALL[usize::from(style % 3)]).paint(0.003 * FINER))
    }).clone()
}

/// Place on the carpet for a place on the seat.
fn mirrored(uv: Vec2) -> Vec2 {
    let fold = |x: f32| ((x / TURKEY).rem_euclid(1.0) - 0.5).abs() * TURKEY;
    Vec2::new(fold(uv.x), fold(uv.y)) * 1.6
}
/// Repeat of the carpet work on seats, metres.
pub const TURKEY: f32 = 0.72;

/// How much of a detail `size` wide is left when a pixel is `px` wide.
fn seen(size: f32, px: f32) -> f32 {
    1.0 - step(0.35, 1.1, px / size)
}

/// Distance to a leaf from `a` to `b`, widest `w` near its foot; negative inside.
fn leaf(p: Vec2, a: Vec2, b: Vec2, w: f32) -> f32 {
    let d = b - a;
    let l = d.length();
    let t = ((p - a).dot(d) / (l * l)).clamp(0.0, 1.0);
    let half = w * (PI * t.powf(0.75)).sin().max(0.0);
    (p - a - d * t).length() - half
}

/// Distance to a flower of `n` petals.
fn flower(p: Vec2, r: f32, n: f32, turn: f32) -> f32 {
    let a = p.y.atan2(p.x) + turn;
    p.length() - r * (0.66 + 0.34 * (a * n).cos().abs().powf(0.6))
}

/// Distance to a line through points.
fn line(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_squared().max(1e-12)).clamp(0.0, 1.0);
    (p - a - d * t).length()
}

/// The great pattern of the train: pomegranates in pointed ovals, half dropped. The cell is one
/// wide and 1.6 high. Negative inside the ornament; about a distance.
#[must_use]
pub fn damask(p: Vec2) -> f32 {
    let (w, h) = (1.0, 1.6);
    let mut best = f32::MAX;
    for (ox, oy) in [(0.0, 0.0), (0.5, 0.8)] {
        let q = Vec2::new((p.x + ox + 0.5 * w).rem_euclid(w) - 0.5 * w, (p.y + oy + 0.5 * h).rem_euclid(h) - 0.5 * h);
        let q = Vec2::new(q.x.abs(), q.y);
        // the ogee band that frames it
        let edge = 0.25 * w * (1.0 + (PI * q.y / (0.5 * h)).cos());
        let slope = (0.25 * w * PI / (0.5 * h) * (PI * q.y / (0.5 * h)).sin()).hypot(1.0);
        let band = ((q.x - edge).abs() / slope - 0.021).max(-0.02);
        let beads = {
            let k = (q.y / 0.1).round() * 0.1;
            let e = 0.25 * w * (1.0 + (PI * k / (0.5 * h)).cos());
            (q - Vec2::new(e, k)).length() - 0.036
        };
        best = best.min(band).min(beads);
        // fruit
        let fruit = Vec2::new(q.x / 0.125, (q.y + 0.02) / 0.17).length() - 1.0;
        let scales = ((q.x * 26.0 + q.y * 20.0).sin() * (q.x * 26.0 - q.y * 20.0).sin()).abs();
        best = best.min((fruit * 0.13).max(0.018 - scales * 0.06));
        // crown, calyx and leaves
        for k in 0..4 {
            let a = 0.10 + 0.42 * k as f32;
            let tip = Vec2::new(a.sin(), a.cos()) * (0.42 - 0.045 * k as f32);
            best = best.min(leaf(q, Vec2::new(0.02 + 0.02 * k as f32, 0.17 - 0.03 * k as f32), tip, 0.036));
            let low = Vec2::new(0.11 + 0.055 * k as f32, -0.30 - 0.055 * (3 - k) as f32 + 0.05 * k as f32);
            best = best.min(leaf(q, Vec2::new(0.0, -0.17 - 0.09 * k as f32), low, 0.030));
        }
        best = best.min(flower(q - Vec2::new(0.0, 0.52), 0.075, 3.0, 0.5));
        best = best.min(line(q, Vec2::new(0.0, -0.18), Vec2::new(0.0, -0.66)) - 0.012);
        best = best.min(flower(q - Vec2::new(0.0, -0.62), 0.05, 2.5, 0.0));
    }
    best
}

/// A candelabrum of flowers and leaves, in a box from -1 to 1. Which wood (0 none), and depth.
fn spray(p: Vec2, tall: f32, seed: u32) -> (u8, f32) {
    let q = Vec2::new(p.x.abs(), p.y * tall);
    let mut hit = (0u8, 0.0);
    let mut take = |d: f32, wood: u8| {
        if d < 0.0 {
            hit = (wood, -d);
        }
    };
    let n = (tall * 1.7).round().max(1.0);
    // vase
    take(Vec2::new(q.x / 0.24, (q.y + tall * 0.86) / 0.20).length() - 1.0, 3);
    take((q.x - 0.13).max((q.y + tall * 0.69).abs() - 0.035), 2);
    take(q.x - 0.016 + if q.y < -0.6 * tall || q.y > 0.8 * tall { 1.0 } else { 0.0 }, 4);
    for k in 0..n as i32 {
        let y = tall * (-0.52 + 1.22 * k as f32 / n);
        let reach = 0.72 * (1.0 - 0.45 * k as f32 / n);
        // a scrolling side branch
        let t = (q.x / reach).clamp(0.0, 1.0);
        let c = y + 0.42 * (t * PI * 0.8).sin() * reach;
        take(if q.x < reach { (q.y - c).abs() * 0.8 - 0.014 } else { 1.0 }, 4);
        for j in 1..5 {
            let t = j as f32 / 5.0;
            let a = Vec2::new(t * reach, y + 0.42 * (t * PI * 0.8).sin() * reach);
            let up = if j % 2 == 0 { 1.0 } else { -1.0 };
            take(leaf(q, a, a + Vec2::new(0.12, 0.17 * up) * (1.25 - 0.5 * t), 0.042), if j % 2 == 0 { 5 } else { 4 });
        }
        let tip = Vec2::new(reach, y + 0.42 * (PI * 0.8).sin() * reach);
        let r = 0.13 + 0.05 * chance(seed, k as u32);
        take(flower(q - tip, r, 2.5, k as f32), 1);
        take((q - tip).length() - r * 0.36, 6);
    }
    let top = Vec2::new(0.0, 0.80 * tall);
    take(flower(q - top, 0.20, 4.0, 0.3), 1);
    take(flower(q - top, 0.12, 3.0, 0.0), 6);
    take((q - top).length() - 0.045, 2);
    hit
}

/// Which way a piece lies: its longest axis first, its thinnest last.
#[derive(Clone, Copy)]
struct Lie {
    long: usize,
    mid: usize,
    thin: usize,
}

impl Lie {
    fn new(h: Vec3) -> Self {
        let mut a = [0, 1, 2];
        a.sort_by(|&i, &j| h[j].total_cmp(&h[i]));
        Self { long: a[0], mid: a[1], thin: a[2] }
    }
    fn grain(self, p: Vec3) -> Vec3 {
        Vec3::new(p[self.long], p[self.mid], p[self.thin])
    }
    /// The way the threads run on the wide side: up where `on` is 1, across where it is 0.
    fn up(self, on: f32) -> Vec3 {
        let (across, up) = match self.thin {
            1 => (Vec3::X, Vec3::Z),
            0 => (Vec3::Z, Vec3::Y),
            _ => (Vec3::X, Vec3::Y),
        };
        if on > 0.5 { up } else { across }
    }
    /// Across and up the wide side.
    fn flat(self, p: Vec3) -> Vec2 {
        match self.thin {
            1 => Vec2::new(p.x, p.z),
            0 => Vec2::new(p.z, p.y),
            _ => Vec2::new(p.x, p.y),
        }
    }
}

/// Where a point of a piece falls on its wide side, in metres.
#[must_use]
pub fn flat(shape: &Shape, p: Vec3) -> Vec2 {
    if vaulted(shape) { Vec2::new((p.x - p.y) * 0.75, p.z) } else { Lie::new(shape.half).flat(p) }
}

/// A painted cove, which bends from the wall (`x` outwards) up into the ceiling: its painting is
/// laid along the bend.
#[must_use]
pub fn vaulted(shape: &Shape) -> bool {
    matches!(shape.finish.kind, Kind::Fresco | Kind::Mural(_)) && shape.half.y > 0.08 && shape.half.z > 0.2
}

/// Half the size of its wide side, in metres.
#[must_use]
pub fn reach(shape: &Shape) -> Vec2 {
    let h = shape.half;
    if vaulted(shape) { Vec2::new((h.x + h.y) * 0.75, h.z) } else { Lie::new(h).flat(h) }
}

/// Like [`flat`], but cloth that is pulled over an edge goes on down the side.
#[must_use]
pub fn laid(shape: &Shape, p: Vec3, n: Vec3) -> Vec2 {
    if !matches!(shape.finish.kind, Kind::Turkey(_)) {
        return flat(shape, p);
    }
    let lie = Lie::new(shape.half);
    lie.flat(p) + lie.flat(n) * (shape.half[lie.thin] - p[lie.thin])
}

/// The light in velvet and carpet for shaders: `pile_kind`, `pile_stand`, `pile_glance`, and the
/// noise they are made of.
#[must_use]
pub fn pile_wgsl() -> String {
    matsynth::solid::TOOLS_WGSL.to_owned() + &matsynth::pile::pile_wgsl()
}

/// Where a point falls on whichever side it lies: along the grain first.
#[must_use]
pub fn wrapped(shape: &Shape, p: Vec3, n: Vec3) -> Vec2 {
    let lie = Lie::new(shape.half);
    let (p, n) = (lie.grain(p), lie.grain(n).abs());
    if n.x > n.y.max(n.z) { Vec2::new(p.y, p.z) } else if n.y > n.z { Vec2::new(p.x, p.z) } else { Vec2::new(p.x, p.y) }
}

/// Colour of polished wood and its open pores. `p.x` runs along the grain.
fn wood(p: Vec3, seed: u32, tint: Vec3, px: f32) -> (Vec3, f32) {
    let r = |k| chance(seed, k);
    let q = p + Vec3::new(r(1) * 40.0, r(2) * 9.0, r(3) * 9.0);
    // the board lies somewhere in a trunk whose heart wanders
    let wob = (fbm(Vec3::new(q.x * 0.9, q.y * 4.0, q.z * 4.0), seed, 3) - 0.5) * 0.10;
    let d = ((p.y + 0.10 + 0.3 * r(4)).hypot(p.z * 1.6 + 0.05 + 0.2 * r(5)) + wob + p.x * 0.012 * (r(6) - 0.5)) / 0.011;
    let ring = d - d.floor();
    let late = step(0.35, 0.85, ring) * (1.0 - step(0.90, 1.0, ring)) * seen(0.006, px);
    let broad = fbm(Vec3::new(q.x * 1.6, q.y * 16.0, q.z * 16.0), seed ^ 3, 3);
    // ribbon: the grain leans to and fro and catches the light
    let ribbon = (fbm(Vec3::new(q.x * 2.4, q.y * 42.0, q.z * 42.0), seed ^ 7, 2) - 0.5) * seen(0.02, px);
    let fibre = noise(Vec3::new(q.x * 14.0, q.y * 900.0, q.z * 900.0), seed ^ 5) * seen(0.0011, px) + 0.5 * (1.0 - seen(0.0011, px));
    let pore = step(0.70, 0.86, noise(Vec3::new(q.x * 60.0, q.y * 1500.0, q.z * 1500.0), seed ^ 9)) * seen(0.0007, px);
    let k = (0.80 + 0.40 * r(7)) * (1.0 - 0.30 * late) * (0.72 + 0.56 * broad) * (1.0 + 0.55 * ribbon) * (0.88 + 0.24 * fibre) * (1.0 - 0.45 * pore);
    let warm = Vec3::new(1.0, 1.0 + 0.16 * (r(8) - 0.5), 1.0 + 0.24 * (r(9) - 0.5));
    (tint * warm * k, pore)
}

/// Burr veneer: swirling figure full of eyes.
fn burr(p: Vec2, seed: u32, tint: Vec3, px: f32) -> Vec3 {
    let q = Vec3::new(p.x, p.y, chance(seed, 1) * 9.0);
    let w = Vec3::new(fbm(q * 9.0, seed, 3), fbm(q * 9.0 + 31.0, seed, 3), 0.0) - 0.5;
    let f = fbm(q * 22.0 + w * 5.0, seed ^ 2, 4);
    let lines = ((f * 34.0).sin() * 0.5 + 0.5) * seen(0.004, px) + 0.5 * (1.0 - seen(0.004, px));
    // eyes
    let c = p / 0.021 + Vec2::new(w.x, w.y) * 2.5;
    let i = c.floor();
    let mut near = f32::MAX;
    for x in -1..=1 {
        for y in -1..=1 {
            let k = i + Vec2::new(x as f32, y as f32);
            let (kx, ky) = (k.x as i32, k.y as i32);
            if hash(kx, ky, 1, seed) > 0.45 {
                near = near.min((k + Vec2::new(hash(kx, ky, 2, seed), hash(kx, ky, 3, seed)) - c).length());
            }
        }
    }
    let eye = (1.0 - step(0.10, 0.22, near)) * seen(0.005, px);
    tint * (0.55 + 0.75 * f) * (0.72 + 0.5 * lines) * (1.0 - 0.62 * eye)
}

fn soot(p: Vec3, seed: u32) -> f32 {
    fbm(p * 5.0, seed, 4) * 0.6 + fbm(p * 37.0, seed ^ 1, 3) * 0.4
}

/// What the piece looks like at `p` with normal `n`, both in its own space. `px` is the width of
/// a pixel there in metres: finer detail fades instead of flickering.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn shade(shape: &Shape, seed: u32, p: Vec3, n: Vec3, px: f32) -> Surface {
    let f = shape.finish;
    let tint = Vec3::from(f.tint);
    let half = shape.half;
    let lie = Lie::new(half);
    let mut s = Surface { base: tint, metal: 0.0, rough: 0.5, coat: 0.0, coat_rough: 0.04, sheen: 0.0, pile: 0.0, nap: n, fibre: VELVET, clear: 0.0, glow: Vec3::ZERO, normal: n };
    // bends the normal down the slope of a height, in metres
    let bump = |s: &mut Surface, step: f32, height: &dyn Fn(Vec3) -> f32| {
        let step = step.max(px * 0.7);
        let h = height(p);
        let g = Vec3::new(height(p + Vec3::X * step) - h, height(p + Vec3::Y * step) - h, height(p + Vec3::Z * step) - h) / step;
        s.normal = (s.normal - (g - n * g.dot(n))).normalize_or(n);
    };
    let uv = laid(shape, p, n);
    let (hu, hv) = reach(shape).into();
    let drift = p + Vec3::splat(chance(seed, 77) * 50.0);
    match f.kind {
        Kind::Enamel => {
            s.rough = 0.5;
            s.coat = 1.0;
            s.coat_rough = 0.035 + 0.05 * step(0.45, 0.8, fbm(drift * 6.0, 4, 3));
            s.base *= 0.94 + 0.12 * fbm(drift * 2.5, 5, 3);
            bump(&mut s, 0.02, &|p| fbm(p * 7.0, seed, 2) * 0.00035);
        }
        Kind::Grimy => {
            let d = soot(drift, 9);
            let dust = step(0.42, 0.75, d) * (0.45 + 0.55 * n.y.max(0.0));
            s.base = tint.lerp(Vec3::new(0.115, 0.088, 0.064), dust * 0.55);
            s.rough = 0.42 + 0.42 * dust;
            s.coat = 0.35 * (1.0 - dust);
            s.coat_rough = 0.22;
            bump(&mut s, 0.004, &|p| fbm(p * 60.0, seed, 2) * 0.0004);
        }
        Kind::Steel => {
            s.metal = 1.0;
            let oil = step(0.5, 0.75, fbm(drift * 9.0, 3, 3));
            s.base = tint * (0.92 + 0.12 * noise(Vec3::new(drift[lie.long] * 6.0, drift[lie.mid] * 900.0, drift[lie.thin] * 900.0), 1)) * (1.0 - 0.35 * oil);
            s.rough = 0.19 + 0.10 * oil;
            s.coat = 0.5 * oil;
            s.coat_rough = 0.08;
        }
        Kind::Iron => {
            let d = soot(drift, 11);
            s.metal = 0.55;
            s.base = tint * (0.7 + 0.7 * d) + Vec3::new(0.045, 0.022, 0.012) * step(0.6, 0.8, d);
            s.rough = 0.40 + 0.25 * d;
            bump(&mut s, 0.003, &|p| fbm(p * 170.0, seed, 2) * 0.00025);
        }
        Kind::Rail => {
            let top = step(0.80, 0.97, n.y) * step(half.y - 0.02, half.y - 0.006, p.y);
            let x = p.x / half.x.max(1e-3);
            let band = top * (1.0 - step(0.30, 0.46, x.abs()));
            let d = soot(drift, 2);
            s.base = (tint * (0.6 + 0.8 * d)).lerp(Vec3::splat(0.60), band);
            s.metal = band;
            s.rough = 0.80 * (1.0 - band) + band * (0.17 + 0.08 * noise(Vec3::new(p.x * 900.0, 0.0, p.z * 4.0), 1));
            if band < 0.5 {
                bump(&mut s, 0.002, &|p| fbm(p * 260.0, seed, 2) * 0.0004);
            }
        }
        Kind::Tyre => {
            // the axle lies along x
            let r = p.y.hypot(p.z);
            let tread = step(half.y - 0.055, half.y - 0.032, r) * (1.0 - step(0.55, 0.8, n.x.abs()));
            let d = soot(drift, 2);
            s.base = (tint * (0.6 + 0.8 * d)).lerp(Vec3::splat(0.58), tread);
            s.metal = 0.4 + 0.6 * tread;
            s.rough = 0.48 - 0.27 * tread;
        }
        Kind::Rusty => {
            let d = soot(drift, 6);
            s.base = tint * (0.45 + 1.1 * d) + Vec3::new(0.05, 0.016, 0.004) * step(0.55, 0.7, d);
            s.rough = 0.86;
            bump(&mut s, 0.0015, &|p| fbm(p * 420.0, seed, 3) * 0.0005);
        }
        Kind::Brass | Kind::Copper | Kind::Nickel | Kind::Gilt => {
            s.metal = 1.0;
            let t = fbm(drift * 14.0, 21, 3);
            let fine = noise(drift * 260.0, 5);
            s.base = tint * (0.90 + 0.14 * t);
            s.rough = match f.kind { Kind::Gilt => 0.24, Kind::Nickel => 0.12, _ => 0.13 } + 0.14 * step(0.45, 0.75, t) + 0.03 * fine;
            // handled metal goes brown in its corners
            let brown = step(0.62, 0.85, fbm(drift * 31.0, 8, 3)) * if f.kind == Kind::Nickel { 0.2 } else { 0.45 };
            s.base = s.base.lerp(s.base * Vec3::new(0.62, 0.50, 0.42), brown);
        }
        Kind::Wood => {
            let (c, pore) = wood(lie.grain(p), seed, tint, px);
            s.base = c;
            s.rough = 0.45;
            s.coat = 1.0;
            s.coat_rough = 0.045 + 0.05 * fbm(drift * 11.0, 4, 3) + 0.05 * pore;
            bump(&mut s, 0.012, &|p| fbm(lie.grain(p) * Vec3::new(3.0, 30.0, 30.0), seed, 2) * 0.00016);
        }
        Kind::Burr => {
            s.base = burr(uv, seed, tint, px);
            s.rough = 0.45;
            s.coat = 1.0;
            s.coat_rough = 0.045;
        }
        Kind::Marquetry => {
            // leaves cut from one piece and opened like a book, so left mirrors right
            let q = Vec2::new(uv.x.abs(), uv.y);
            s.base = burr(q, seed, tint, px);
            let edge = (hu - uv.x.abs()).min(hv - uv.y.abs());
            let small = hu.min(hv);
            let (m, w) = (small * 0.16, (small * 0.018).max(0.0011));
            let (light, dark, green, red) = (Vec3::new(0.60, 0.37, 0.135), Vec3::new(0.022, 0.013, 0.010), Vec3::new(0.150, 0.165, 0.055), Vec3::new(0.330, 0.070, 0.026));
            if edge < m {
                // cross-banded border: grain runs outwards
                let (a, b) = if hu - uv.x.abs() < hv - uv.y.abs() { (uv.x, uv.y) } else { (uv.y, uv.x) };
                s.base = wood(Vec3::new(a, b, 0.0), mix(seed ^ 5), Vec3::from(of::ROSEWOOD.tint), px).0;
            }
            let on = |c: f32| 1.0 - step(w * 0.5, w * 0.5 + px.max(0.0002), (edge - c).abs());
            s.base = s.base.lerp(light, on(m)).lerp(dark, on(m + w * 1.6)).lerp(light, on(m + w * 3.2));
            // the spray fills the field
            let (iw, ih) = (hu - m - w * 6.0, hv - m - w * 6.0);
            if edge > m + w * 5.0 && iw > 0.02 && ih > 0.02 {
                let unit = iw.min(ih * 0.8);
                let (wood_of, deep) = spray(Vec2::new(uv.x / unit, uv.y / ih), ih / unit, seed);
                if wood_of > 0 {
                    let c = [light, light, dark, red, green, green * 1.7, Vec3::new(0.50, 0.17, 0.05)][wood_of as usize];
                    let g = noise(Vec3::new(uv.x * 60.0, uv.y * 800.0, 3.0), seed ^ u32::from(wood_of));
                    // scorched in hot sand towards the edge
                    let sand = 0.55 + 0.45 * step(0.0, 0.045, deep);
                    s.base = c * (0.78 + 0.44 * g) * sand;
                }
            }
            s.rough = 0.45;
            s.coat = 1.0;
            s.coat_rough = 0.04;
        }
        Kind::Sleeper => {
            let q = lie.grain(p);
            let grey = step(0.35, 0.7, fbm(q * Vec3::new(3.0, 40.0, 40.0), seed, 3)) * n.y.max(0.0);
            let grain = noise(q * Vec3::new(9.0, 420.0, 420.0), seed ^ 1);
            let crack = |p: Vec3| {
                let q = lie.grain(p);
                let c = fbm(q * Vec3::new(1.6, 30.0, 30.0), seed ^ 4, 3);
                1.0 - step(0.0, 0.016, (c - 0.5).abs())
            };
            let c = crack(p);
            s.base = tint.lerp(Vec3::new(0.24, 0.215, 0.185), grey * 0.65) * (0.62 + 0.62 * grain) * (1.0 - 0.7 * c);
            s.rough = 0.88;
            bump(&mut s, 0.0015, &|p| {
                let q = lie.grain(p);
                noise(q * Vec3::new(9.0, 420.0, 420.0), seed ^ 1) * 0.0005 - crack(p) * 0.004
            });
        }
        Kind::Boards => {
            let q = lie.grain(p);
            s.base = wood(q, seed, tint, px).0 * 0.8;
            s.rough = 0.42;
            s.coat = 0.5;
            s.coat_rough = 0.2;
        }
        Kind::Velvet | Kind::Genoa => {
            // brushed downwards, and on a seat towards the front
            let way = |p: Vec3| stand(&VELVET, p.to_array(), n.to_array(), Vec3::new(0.0, -1.0, 0.45).to_array(), seed, px);
            let mut pile = 1.0;
            if f.kind == Kind::Genoa {
                let d = damask(uv / 0.17 + Vec2::new(0.0, 0.3));
                pile = 1.0 - step(-px * 4.0, px * 4.0 + 0.006, d);
            }
            let ground = tint.lerp(Vec3::new(0.62, 0.44, 0.20), 0.80);
            let here = way(p);
            s.base = ground.lerp(tint * here.tone, pile);
            s.pile = pile;
            s.nap = Vec3::from(here.way);
            // the satin ground is woven; sheen and roughness for renderers that know no pile
            s.rough = 0.42 + 0.48 * pile;
            s.sheen = pile;
            if px < 0.003 || f.kind == Kind::Genoa {
                bump(&mut s, 0.0004, &|p| {
                    let up = if f.kind == Kind::Genoa { step(0.02, -0.02, damask(lie.flat(p) / 0.17 + Vec2::new(0.0, 0.3))) } else { 1.0 };
                    up * (0.0011 + way(p).height)
                });
            }
        }
        Kind::Damask => {
            let d = damask(uv / 0.21 + Vec2::new(0.0, 0.45));
            let on = 1.0 - step(-0.008, 0.008 + px * 4.0, d);
            let weave = ((uv.x * 2600.0).sin() * (uv.y * 2600.0).sin()) * 0.08 * seen(0.0024, px);
            // one silk: warps on top in the figure, wefts in the ground
            s.base = tint * (1.05 + 0.95 * on) * (1.0 + weave);
            s.rough = 0.62 - 0.2 * on;
            s.sheen = 0.5;
            s.pile = 1.0;
            s.fibre = SILK;
            let slub = 0.10 * noise(Vec3::new(uv.x * 900.0, uv.y * 11.0, 0.5), seed);
            let run = (lie.up(on) + n * slub).normalize_or(n);
            s.nap = (run - n * run.dot(n) * 0.5).normalize_or(n);
            bump(&mut s, 0.001, &|p| step(0.02, -0.02, damask(lie.flat(p) / 0.21 + Vec2::new(0.0, 0.45))) * 0.0003);
        }
        Kind::Carpet => {
            let knot = 0.0035;
            let k = if px < knot { ((uv / knot).floor() + 0.5) * knot } else { uv };
            let edge = (hu - k.x.abs()).min(hv - k.y.abs());
            let (cream, blue, gold) = (Vec3::new(0.50, 0.38, 0.22), Vec3::new(0.030, 0.050, 0.105), Vec3::new(0.42, 0.22, 0.055));
            let wide = (hu.min(hv) * 0.30).min(0.16);
            s.base = tint;
            if edge > wide {
                let q = Vec2::new(k.x / 0.24, k.y / 0.24);
                let d = damask(q);
                if d < 0.0 {
                    s.base = if d < -0.022 { cream } else { gold };
                }
                let c = Vec2::new(q.x.rem_euclid(0.5) - 0.25, (q.y + 0.4).rem_euclid(0.8) - 0.4);
                if flower(c, 0.055, 2.5, 0.0) < 0.0 {
                    s.base = blue;
                }
            } else {
                let t = edge / wide;
                s.base = blue;
                let a = if hu - k.x.abs() < hv - k.y.abs() { k.y } else { k.x };
                let q = Vec2::new((a / (wide * 0.8)).rem_euclid(1.0) - 0.5, (t - 0.52) * 1.25);
                if flower(q, 0.30, 4.0, 0.4) < 0.0 {
                    s.base = tint * 1.3;
                }
                if flower(q, 0.16, 2.5, 0.0) < 0.0 {
                    s.base = cream;
                }
                if ((q.x * TAU).cos() * 0.30 - q.y).abs() < 0.035 && q.length() > 0.3 {
                    s.base = gold;
                }
                if (t - 0.12).abs() < 0.035 || (t - 0.93).abs() < 0.04 {
                    s.base = cream;
                }
            }
            s.base *= 0.75 + 0.5 * noise(Vec3::new(uv.x, uv.y, 0.0) * 700.0, seed) * seen(0.0015, px) + 0.25 * (1.0 - seen(0.0015, px));
            s.base *= 0.88 + 0.24 * fbm(Vec3::new(k.x * 2.0, k.y * 30.0, 0.0), seed, 2);
            wool(&mut s, seed, p, n, px);
            bump(&mut s, 0.0008, &|p| noise(p * 650.0, 3) * 0.0011 * seen(0.0015, px));
        }
        Kind::Persian(sort) => {
            let c = tied(sort, Vec2::new(hu, hv) * 2.0);
            let at = |uv: Vec2| c.look([uv.x.clamp(1e-3 - hu, hu - 1e-3), uv.y.clamp(1e-3 - hv, hv - 1e-3)], px);
            s.base = Vec3::from(at(uv).albedo) * 1.25;
            wool(&mut s, seed, p, n, px);
            if px < 0.004 {
                bump(&mut s, 0.0008, &|p| at(lie.flat(p)).height);
            }
        }
        Kind::Turkey(sort) => {
            let c = tied(sort, Vec2::new(2.2, 2.6));
            let at = |uv: Vec2| c.look(mirrored(uv).to_array(), px * 1.6);
            s.base = Vec3::from(at(uv).albedo) * 1.35;
            wool(&mut s, seed, p, n, px);
        }
        Kind::Mural(style) => {
            let m = painted(style, Vec2::new(hu, hv) * 2.0);
            let at = |uv: Vec2| {
                let k = |x: f32, i: usize| (((x * FINER - m.from[i]) / m.step).max(0.0) as usize).min(m.size[i] - 1);
                m.dots[k(uv.y, 1) * m.size[0] + k(uv.x, 0)]
            };
            let d = at(uv);
            s.base = Vec3::from(d.albedo);
            s.metal = d.metal;
            s.rough = d.rough;
            bump(&mut s, 0.003, &|p| at(flat(shape, p)).height / FINER);
        }
        Kind::Linen | Kind::Lace => {
            let d = damask(uv / 0.13);
            let on = 1.0 - step(-0.01, 0.01 + px * 6.0, d);
            s.base = tint * (0.93 + 0.07 * on);
            s.rough = 0.80 - 0.18 * on;
            s.sheen = 0.25;
            if f.kind == Kind::Lace {
                let net = ((uv.x + uv.y) * 1500.0).sin().max(((uv.x - uv.y) * 1500.0).sin());
                let hole = (1.0 - on) * (step(0.25, 0.5, net) * seen(0.004, px) + 0.55 * (1.0 - seen(0.004, px)));
                s.clear = 0.72 * hole;
            }
            bump(&mut s, 0.0012, &|p| {
                let q = lie.flat(p) * 2900.0;
                (q.x.sin() + q.y.sin()) * 0.00006 * seen(0.002, px)
            });
        }
        Kind::Cord => {
            let twist = (p[lie.long] * 900.0 + (p[lie.mid].atan2(p[lie.thin])) * 2.0).sin();
            s.base = tint * (0.75 + 0.25 * twist * seen(0.004, px));
            s.rough = 0.5;
            s.sheen = 0.6;
        }
        Kind::Leather | Kind::GiltLeather => {
            let grain = |p: Vec3| {
                let a = fbm(p * 420.0, seed, 2);
                (a - 0.5).abs() * 0.0009 * seen(0.003, px)
            };
            s.base = tint * (0.80 + 0.4 * fbm(drift * 9.0, 7, 3));
            s.rough = 0.46;
            s.coat = 0.35;
            s.coat_rough = 0.22;
            if f.kind == Kind::GiltLeather {
                let d = damask(uv / 0.26 + Vec2::new(0.5, 0.0));
                let on = 1.0 - step(-0.012, 0.004 + px * 4.0, d);
                let worn = step(0.30, 0.55, fbm(drift * 26.0, 6, 3));
                let g = on * (0.35 + 0.65 * worn);
                s.base = s.base.lerp(Vec3::from(of::GILT.tint) * 0.85, g);
                s.metal = g;
                s.rough = 0.46 - 0.10 * g;
                bump(&mut s, 0.0015, &|p| step(0.03, -0.045, damask(lie.flat(p) / 0.26 + Vec2::new(0.5, 0.0))) * 0.0035 + grain(p));
            } else {
                bump(&mut s, 0.0008, &grain);
            }
        }
        Kind::Fresco => {
            let edge = (hu - uv.x.abs()).min(hv - uv.y.abs());
            let small = hu.min(hv);
            let cloud = fbm(Vec3::new(uv.x * 2.4, uv.y * 3.4, chance(seed, 3) * 20.0), 3, 4);
            s.base = tint.lerp(Vec3::new(0.72, 0.62, 0.50), step(0.45, 0.75, cloud) * 0.75);
            s.rough = 0.62;
            let gold = Vec3::from(of::GILT.tint);
            let m = small * 0.21;
            let mut gild = 0.0f32;
            if edge < m {
                s.base = Vec3::new(0.60, 0.50, 0.35);
                let a = if hu - uv.x.abs() < hv - uv.y.abs() { uv.y } else { uv.x };
                let q = Vec2::new((a / (m * 1.7)).rem_euclid(1.0) - 0.5, edge / m - 0.5);
                let wave = q.y - 0.24 * (q.x * TAU).sin();
                if wave.abs() < 0.04 { gild = 1.0; }
                for k in [-0.35f32, -0.1, 0.15, 0.4] {
                    let c = Vec2::new(k, 0.24 * (k * TAU).sin());
                    if leaf(q, c, c + Vec2::new(0.13, if k.abs() > 0.2 { -0.26 } else { 0.26 }), 0.05) < 0.0 {
                        s.base = Vec3::new(0.10, 0.17, 0.085);
                    }
                }
                if flower(q - Vec2::new(-0.25, 0.10), 0.13, 2.5, 0.0) < 0.0 || flower(q - Vec2::new(0.25, -0.10), 0.13, 2.5, 0.0) < 0.0 {
                    s.base = Vec3::new(0.44, 0.095, 0.075);
                }
            }
            if (edge - m).abs() < small * 0.022 || edge < small * 0.03 {
                gild = 1.0;
            }
            s.base = s.base.lerp(gold, gild);
            s.metal = gild;
            s.rough -= 0.3 * gild;
        }
        Kind::Canvas => {
            s.base = tint * (0.7 + 0.6 * soot(drift, 13));
            s.rough = 0.82;
            bump(&mut s, 0.001, &|p| fbm(p * 500.0, seed, 2) * 0.0003 * seen(0.002, px) + fbm(p * 6.0, seed, 2) * 0.004);
        }
        Kind::Glass | Kind::Etched => {
            s.clear = 1.0;
            s.rough = 0.02;
            if f.kind == Kind::Etched {
                let edge = (hu - uv.x.abs()).min(hv - uv.y.abs());
                let d = damask(uv / 0.16);
                let clear_line = edge > 0.012 && edge < 0.020;
                if (d < 0.0 || edge < 0.03) && !clear_line {
                    s.clear = 0.45;
                    s.base = Vec3::splat(0.80);
                    s.rough = 0.5;
                }
            }
        }
        Kind::Crystal => {
            s.clear = 0.93;
            s.rough = 0.02;
            if n.y.abs() < 0.8 && half.y > 0.02 && p.y < half.y * 0.3 {
                let a = p.z.atan2(p.x);
                bump(&mut s, 0.0005, &|p| ((p.z.atan2(p.x) * 9.0 + p.y * 160.0).sin().abs() + (p.z.atan2(p.x) * 9.0 - p.y * 160.0).sin().abs()) * 0.0011);
                s.clear = 0.86 + 0.08 * (a * 18.0).sin();
            }
        }
        Kind::Glow => {
            s.glow = tint;
            s.base = Vec3::splat(0.7);
            s.rough = 0.3;
        }
        Kind::Fire => {
            let c = fbm(p * 24.0, seed, 4);
            s.base = Vec3::splat(0.03);
            s.glow = tint * (step(0.30, 0.75, c) * 1.6 + 0.12);
            s.rough = 0.9;
        }
        Kind::Mirror => {
            s.metal = 1.0;
            s.rough = 0.01;
        }
        Kind::China => {
            s.rough = 0.4;
            s.coat = 1.0;
            s.coat_rough = 0.03;
            // plates and saucers lie flat and are round
            if half.x > half.y * 3.0 && (half.x - half.z).abs() < half.x * 0.1 && n.y > 0.2 {
                let r = p.x.hypot(p.z) / half.x;
                if r > 0.965 || (r - 0.72).abs() < 0.012 {
                    s.base = Vec3::from(of::GILT.tint);
                    s.metal = 1.0;
                    s.rough = 0.2;
                } else if r > 0.79 && r < 0.93 {
                    let a = p.z.atan2(p.x) / TAU * 28.0;
                    let q = Vec2::new(a.rem_euclid(1.0) - 0.5, (r - 0.86) * 8.0);
                    s.base = if flower(q, 0.42, 2.0, 0.0) < 0.0 { Vec3::new(0.62, 0.42, 0.13) } else { Vec3::new(0.055, 0.020, 0.115) };
                }
            }
        }
        Kind::Marble => {
            let q = drift * 5.0;
            let w = fbm(q * 1.3, 3, 4) * 3.0;
            let vein = |k: f32| 1.0 - step(0.0, 0.09, ((q.x * 0.8 + q.z * 1.1 + q.y + w) * k).sin().abs());
            let c = vein(1.0) * 0.7 + vein(2.7) * 0.35;
            s.base = tint.lerp(Vec3::new(0.20, 0.13, 0.115), c * 0.7) * (0.9 + 0.2 * fbm(q * 3.0, 5, 3));
            s.rough = 0.4;
            s.coat = 1.0;
            s.coat_rough = 0.03;
        }
        Kind::Paper => {
            s.rough = 0.85;
            // lines of writing
            let row = (uv.y / 0.0052).rem_euclid(1.0);
            let ink = n.y > 0.5 && row < 0.35 && uv.x.abs() < hu * 0.8 && uv.y.abs() < hv * 0.85 && noise(Vec3::new(uv.x * 520.0, (uv.y / 0.0052).floor() * 7.0, 0.0), seed) > 0.42;
            if ink {
                s.base = s.base.lerp(Vec3::splat(0.05), 0.75 * seen(0.003, px) + 0.15);
            }
        }
        Kind::Coal => {
            s.base = tint * (0.6 + 1.2 * noise(drift * 60.0, 3));
            s.rough = 0.20 + 0.5 * noise(drift * 25.0, 4);
            s.coat = 0.4;
        }
        Kind::Stone => {
            let r = |k| chance(seed, k);
            let warm = Vec3::new(1.0 + 0.22 * (r(1) - 0.5), 1.0, 1.0 - 0.22 * (r(2) - 0.5));
            s.base = tint * warm * (0.50 + 0.95 * r(3)) * (0.72 + 0.56 * fbm(drift * 90.0, 3, 3));
            // brown dust of rail and brake
            s.base = s.base.lerp(Vec3::new(0.15, 0.085, 0.05), 0.35 * r(4));
            s.rough = 0.9;
            bump(&mut s, 0.0015, &|p| fbm(p * 240.0, seed, 3) * 0.0016);
        }
        Kind::Masonry => {
            // courses lie level; stones run along whichever way the wall faces
            let q = if n.y.abs() > 0.75 { Vec2::new(p.x, p.z) } else if n.x.abs() > n.z.abs() { Vec2::new(p.z, p.y) } else { Vec2::new(p.x, p.y) };
            let row = (q.y / 0.36).floor();
            let long = 0.62 + 0.25 * hash(row as i32, 3, 1, 5);
            let c = q.x / long + 0.5 * row + hash(row as i32, 1, 1, 9);
            let (i, j) = (c.floor() as i32, row as i32);
            let own = |k| hash(i, j, k, seed);
            // the way to the nearest joint, metres
            let gap = |q: Vec2| { let c = (q.x / long + 0.5 * row + hash(j, 1, 1, 9)).rem_euclid(1.0); let r = (q.y / 0.36).rem_euclid(1.0); (c.min(1.0 - c) * long).min(r.min(1.0 - r) * 0.36) };
            let joint = (1.0 - step(0.004, 0.012, gap(q))) * seen(0.012, px);
            let old = fbm(drift * 0.55, 5, 4);
            let run = fbm(Vec3::new(drift.x * 1.8, drift.y * 0.16, drift.z * 1.8), 8, 4);
            s.base = tint * (0.70 + 0.55 * own(4)) * Vec3::new(1.0 + 0.10 * (own(5) - 0.5), 1.0, 1.0 - 0.18 * (own(6) - 0.5)) * (0.75 + 0.5 * fbm(drift * 9.0, 3, 4));
            // soot and rain streaks, lichen, moss low down in the joints
            s.base = s.base.lerp(Vec3::new(0.060, 0.056, 0.050), 0.75 * step(0.46, 0.74, run) + 0.25 * joint);
            s.base = s.base.lerp(Vec3::new(0.30, 0.29, 0.20), 0.5 * step(0.60, 0.72, fbm(drift * 3.1, 12, 4)));
            s.base = s.base.lerp(Vec3::new(0.055, 0.075, 0.022), 0.6 * step(0.56, 0.70, old) * (0.35 + 0.65 * joint));
            s.rough = 0.92;
            bump(&mut s, 0.006, &|p| {
                let q = if n.y.abs() > 0.75 { Vec2::new(p.x, p.z) } else if n.x.abs() > n.z.abs() { Vec2::new(p.z, p.y) } else { Vec2::new(p.x, p.y) };
                // rock-faced: each stone swells out from its joints
                let g = gap(q);
                0.030 * step(0.0, 0.10, g) * seen(0.05, px) + 0.028 * fbm(p * 11.0, seed ^ (i as u32).wrapping_mul(31) ^ j as u32, 4) * step(0.0, 0.03, g)
            });
        }
        Kind::Earth => {
            s.base = tint * (0.6 + 0.8 * fbm(drift * 12.0, 3, 4)) * (0.8 + 0.4 * noise(drift * 230.0, 4));
            s.rough = 0.95;
            bump(&mut s, 0.004, &|p| fbm(p * 60.0, seed, 4) * 0.010);
        }
        Kind::Wine => {
            s.clear = 0.6;
            s.rough = 0.02;
        }
        Kind::Food => {
            s.base = tint * (0.7 + 0.6 * fbm(drift * 60.0, 3, 3));
            s.rough = 0.5;
            s.coat = 0.3;
            s.coat_rough = 0.25;
            bump(&mut s, 0.001, &|p| fbm(p * 200.0, seed, 2) * 0.0008);
        }
    }
    s.rough = s.rough.clamp(0.01, 1.0);
    s
}
