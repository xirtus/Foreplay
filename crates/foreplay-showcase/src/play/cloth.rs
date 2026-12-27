// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What people's clothes are made of, seen in a game: the threads of Matsynth's cloths up close,
//! and from any distance the small creases of worn cloth, a soft edge of loose fibres and no
//! plastic shine. [`look`] says it on the processor, for pictures; [`wgsl`] is the same for the
//! shader (`mat::CLOTH`, scene.wgsl).

use bevy_math::{Vec2, Vec3};
use foreplay_people::closet::{DRAWN, Print};
use matsynth::cloth::{Cloth, Spot, cloth};

/// A cloth as clothes wear it.
#[derive(Clone, Copy, Debug)]
pub struct Stuff {
    /// As [`foreplay_people::closet::Garment::cloth`] calls it.
    pub name: &'static str,
    /// The cloth of Matsynth it is made like, and how much finer than that.
    like: &'static str,
    finer: f32,
    /// How high its creases stand, metres, and how wide they are.
    crease: [f32; 2],
    /// The soft light of loose fibres along the edge of a shape.
    sheen: f32,
    /// How it shines: 0 cotton, 1 satin.
    gloss: f32,
}

const fn of(name: &'static str, like: &'static str, finer: f32, crease: [f32; 2], sheen: f32, gloss: f32) -> Stuff {
    Stuff { name, like, finer, crease, sheen, gloss }
}

/// The first is for a cloth that is not in the list.
pub const STUFFS: [Stuff; 24] = [
    of("canvas", "canvas", 1.4, [0.0008, 0.034], 0.16, 0.0),
    of("jersey", "jersey", 1.0, [0.0012, 0.038], 0.22, 0.0),
    of("poplin", "canvas", 3.2, [0.0012, 0.030], 0.10, 0.04),
    of("denim", "denim", 1.0, [0.0010, 0.036], 0.14, 0.0),
    of("ripped denim", "ripped denim", 1.0, [0.0010, 0.036], 0.14, 0.0),
    of("corduroy", "corduroy", 0.55, [0.0008, 0.044], 0.55, 0.0),
    of("linen", "linen", 1.0, [0.0017, 0.026], 0.10, 0.0),
    of("hemp", "hemp", 1.0, [0.0015, 0.030], 0.10, 0.0),
    of("wool twill", "wool twill", 1.6, [0.0005, 0.045], 0.34, 0.0),
    of("wool knit", "wool knit", 1.0, [0.0006, 0.050], 0.45, 0.0),
    of("rib knit", "rib knit", 1.6, [0.0004, 0.040], 0.30, 0.0),
    of("cable knit", "cable knit", 1.0, [0.0006, 0.050], 0.45, 0.0),
    of("fair isle", "wool knit", 1.0, [0.0006, 0.050], 0.45, 0.0),
    of("loose knit", "wool knit", 0.7, [0.0006, 0.050], 0.60, 0.0),
    of("rayon", "rayon", 1.0, [0.0009, 0.034], 0.10, 0.18),
    of("silk", "silk", 1.0, [0.0009, 0.030], 0.06, 0.55),
    of("silk satin", "silk satin", 1.0, [0.0008, 0.040], 0.05, 0.85),
    of("recycled silk", "recycled silk", 1.0, [0.0010, 0.032], 0.18, 0.25),
    of("velvet", "velvet", 1.0, [0.0006, 0.045], 0.95, 0.0),
    of("velour", "velour", 1.0, [0.0007, 0.045], 0.80, 0.0),
    of("lycra", "jersey", 2.4, [0.0, 0.040], 0.06, 0.38),
    of("assuit", "canvas", 1.4, [0.0005, 0.035], 0.10, 0.3),
    of("assuit club", "canvas", 1.4, [0.0005, 0.035], 0.10, 0.3),
    of("fishnet", "canvas", 1.4, [0.0, 0.035], 0.10, 0.0),
];

/// The place of a cloth in [`STUFFS`].
#[must_use]
pub fn number(name: &str) -> usize {
    STUFFS.iter().position(|s| s.name == name).unwrap_or(0)
}

impl Stuff {
    fn cloth(&self) -> Cloth {
        cloth(self.like).unwrap_or_else(|| cloth("canvas").expect("a cloth Matsynth has"))
    }

    fn place(&self) -> usize {
        matsynth::cloth::CLOTHS.iter().position(|c| c.0 == self.like).unwrap_or(0)
    }

    /// Its colour from so far off that no thread is seen, and how open to the light it is.
    fn mean(&self) -> (Vec3, f32) {
        let c = self.cloth();
        let n = 24;
        let (sum, open) = (0..n * n).map(|i| {
            let uv = [(i % n) as f32 * 0.00083, (i / n) as f32 * 0.00079];
            let l = matsynth::cloth::look(&c, &Spot { uv, px: 0.0002, ..Spot::default() });
            (Vec3::from(l.albedo), l.open)
        }).fold((Vec3::ZERO, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        (sum / (n * n) as f32, open / (n * n) as f32)
    }
}

/// [`Stuff::mean`] of all of them, worked out once.
fn means() -> &'static [(Vec3, f32)] {
    static ALL: std::sync::OnceLock<Vec<(Vec3, f32)>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| STUFFS.iter().map(Stuff::mean).collect())
}

/// White cotton under the indigo.
const WEFT: Vec3 = Vec3::new(0.50, 0.50, 0.47);

/// Dyed cloth is never as bright as its dye, for the threads shade each other.
const DYED: f32 = 0.74;

/// How uneven the yarns are, seen from a few steps away: long streaks in denim, hardly anything else.
fn uneven(which: usize, uv: Vec2, px: f32) -> f32 {
    let near = |size: f32| (1.6 - 1.2 * px / size).clamp(0.0, 1.0);
    if STUFFS[which].like.contains("denim") {
        1.0 + 0.17 * near(0.0040) * soft(Vec2::new(uv.x / 0.0040, uv.y / 0.040)) + 0.12 * near(0.0017) * soft(Vec2::new(uv.x / 0.0017, uv.y / 0.017 + 9.0)) + 0.06 * soft(uv / Vec2::new(0.013, 0.09))
    } else {
        1.0 + 0.05 * near(0.0050) * soft(uv / 0.0050) + 0.04 * soft(uv / 0.035)
    }
}

/// The cloth at one place.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub albedo: Vec3,
    /// How it rises across the threads of the warp and along them.
    pub slope: Vec2,
    pub open: f32,
    pub rough: f32,
    pub sheen: f32,
    pub gloss: f32,
}

/// The dye with what is printed on it: `drawn` is the fourth number of a vertex' colour.
#[must_use]
pub fn printed(drawn: f32, uv: Vec2, px: f32, ground: Vec3) -> Vec3 {
    if drawn < 0.5 { ground } else { Print::unpacked(drawn.round() as u32).dye(uv, ground, px) }
}

fn lattice(x: i32, y: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 13;
    (h & 0xFFFF) as f32 / 32_767.5 - 1.0
}

/// Smooth, -1 to 1.
fn soft(p: Vec2) -> f32 {
    let (c, f) = (p.floor(), p - p.floor());
    let t = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let (x, y) = (c.x as i32, c.y as i32);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    mix(mix(lattice(x, y), lattice(x + 1, y), t.x), mix(lattice(x, y + 1), lattice(x + 1, y + 1), t.x), t.y)
}

/// Creases of worn cloth, 0 to 1: rounded ridges that run mostly across, some long, some short,
/// and more of them in some places than in others.
fn creased(p: Vec2) -> f32 {
    let q = p + 0.55 * Vec2::new(soft(p * 0.6 + 7.1), soft(p * 0.6 + 31.7));
    let ridge = |v: f32| { let r = 1.0 - (v * v + 0.02).sqrt(); r * r };
    let many = (0.55 + 0.75 * soft(p * 0.31 + 3.3)).clamp(0.0, 1.0);
    many * (0.68 * ridge(soft(Vec2::new(q.x * 0.42, q.y))) + 0.32 * ridge(soft(Vec2::new(q.x * 0.9 + q.y * 0.8, q.y * 1.9 - q.x * 0.7))))
}

/// Cloth number `which` of [`STUFFS`], dyed `dye`, at `uv` metres on its flat piece; a dot of the
/// picture is `px` metres wide there.
#[must_use]
pub fn look(which: usize, uv: Vec2, px: f32, dye: Vec3) -> Look {
    let which = which.min(STUFFS.len() - 1);
    let s = &STUFFS[which];
    let dye = dye * DYED * uneven(which, uv, px);
    let mut out = Look { albedo: dye, slope: Vec2::ZERO, open: 1.0, rough: 0.95 - 0.55 * s.gloss, sheen: s.sheen, gloss: s.gloss };
    if s.crease[0] > 0.0 {
        let e = (px / s.crease[1]).max(0.03);
        let p = uv / s.crease[1];
        let at = |d: Vec2| creased(p + d);
        out.slope = Vec2::new(at(Vec2::X * e) - at(-Vec2::X * e), at(Vec2::Y * e) - at(-Vec2::Y * e)) * (s.crease[0] / s.crease[1] / (2.0 * e));
        // light finds its way into the valleys less well
        out.open *= 0.90 + 0.14 * at(Vec2::ZERO);
    }
    let fine = px * s.finer;
    let near = 1.0 - ((fine - 0.00035) / 0.0007).clamp(0.0, 1.0);
    if near > 0.0 {
        let c = s.cloth();
        let at = |d: Vec2| matsynth::cloth::look(&c, &Spot { uv: (uv * s.finer + d).to_array(), px: fine, ..Spot::default() });
        let here = at(Vec2::ZERO);
        let (mean, open) = means()[which];
        let a = Vec3::from(here.albedo);
        let threads = if s.like.contains("denim") {
            let light = |v: Vec3| v.dot(Vec3::new(0.2126, 0.7152, 0.0722));
            let (warp, weft) = (light(Vec3::from(c.dye[0])), light(Vec3::from(c.dye[1])));
            let white = ((light(a) - warp) / (weft - warp)).clamp(0.0, 1.0);
            (dye * 0.86).lerp(WEFT, white * 0.55)
        } else {
            dye * (a / mean.max(Vec3::splat(1e-3))).clamp(Vec3::ZERO, Vec3::splat(2.0))
        };
        let e = (0.5 * fine).max(0.25 * c.fibre);
        let up = |d: Vec2| (at(d * e).height - at(-d * e).height) / (2.0 * e);
        out.albedo = dye.lerp(threads, near);
        out.slope += (Vec2::new(up(Vec2::X), up(Vec2::Y)) * near).clamp_length_max(1.2);
        out.open *= 1.0 + (here.open / open.max(0.1) - 1.0) * near;
    }
    out
}

/// [`look`] as `worn_cloth(which, uv, px, dye)`, with Matsynth's cloths before it.
#[must_use]
pub fn wgsl() -> String {
    use std::fmt::Write;
    let mut o = String::from("struct WornStuff { like: u32, finer: f32, crease: vec2f, sheen: f32, gloss: f32, open: f32, mean: vec3f };\n");
    let _ = writeln!(o, "const WORN_STUFFS = array<WornStuff, {}>(", STUFFS.len());
    for s in &STUFFS {
        let (m, open) = s.mean();
        let _ = writeln!(o, "    WornStuff({}u, {:?}, vec2f({:?}, {:?}), {:?}, {:?}, {:?}, vec3f({:?}, {:?}, {:?})), // {}", s.place(), s.finer, s.crease[0], s.crease[1], s.sheen, s.gloss, open, m.x, m.y, m.z, s.name);
    }
    o.push_str(");\n");
    let _ = writeln!(o, "const WORN_LAST = {}u;", STUFFS.len() - 1);
    let _ = writeln!(o, "const WORN_DYED = {DYED:?};");
    let _ = writeln!(o, "const WORN_WEFT = vec3f({:?}, {:?}, {:?});", WEFT.x, WEFT.y, WEFT.z);
    let _ = writeln!(o, "const WORN_PRINTS = {}u;\nconst WORN_DRAWN = array<vec4f, {}>(", DRAWN.len(), DRAWN.len());
    for p in &DRAWN {
        let [kind, a, b, c] = match *p {
            Print::Aloha([_, _, leaf]) => [0.0, leaf[0], leaf[1], leaf[2]],
            Print::Stripes(wide, _, gap) => [1.0, wide, gap, 0.0],
            Print::Check(wide, _) => [2.0, wide, 0.0, 0.0],
            Print::Plain | Print::Rings(..) => [3.0, 1.0, 0.0, 0.0],
        };
        let _ = writeln!(o, "    vec4f({kind:?}, {a:?}, {b:?}, {c:?}),");
    }
    o.push_str(");\n");
    matsynth::cloth::cloth_wgsl() + &o + include_str!("../shaders/cloth.wgsl")
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_people::closet::{CLOSE, CLOSET};

    #[test]
    fn every_garment_has_its_cloth() {
        for name in CLOSET.iter().map(|g| g.cloth).chain(CLOSE.iter().map(|c| c.cloth)).filter(|n| *n != "hide") {
            assert!(STUFFS.iter().any(|s| s.name == name), "{name}");
        }
        for s in &STUFFS {
            assert!(cloth(s.like).is_some(), "{}", s.like);
        }
    }

    /// Somebody who walks up does not change colour, and creases stay creases.
    #[test]
    fn near_and_far_are_the_same_cloth() {
        let dye = Vec3::new(0.10, 0.22, 0.30);
        for (k, s) in STUFFS.iter().enumerate() {
            let all: Vec<Look> = (0..2500).map(|i| look(k, Vec2::new((i % 50) as f32, (i / 50) as f32) * 0.00061, 0.0003, dye)).collect();
            let n = all.len() as f32;
            let mean = all.iter().map(|l| l.albedo).sum::<Vec3>() / n;
            // the white cotton in denim is no dye
            if !s.like.contains("denim") {
                assert!((mean - dye * DYED).abs().max_element() < 0.05, "{}: {mean}", s.name);
            }
            let steep = all.iter().map(|l| l.slope.length()).fold(0.0, f32::max);
            assert!(steep < 1.7, "{}: {steep}", s.name);
            assert!((look(k, Vec2::splat(0.3), 0.004, dye).albedo - dye * DYED).length() < 0.05, "{}", s.name);
        }
    }

    #[test]
    fn the_shader_reads() {
        let src = matsynth::solid::TOOLS_WGSL.to_owned() + &wgsl();
        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::empty()).validate(&m).expect("valid");
    }
}
