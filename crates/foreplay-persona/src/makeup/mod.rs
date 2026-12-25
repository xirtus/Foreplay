// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Makeup, as layers of pigment that lie on the skin.
//!
//! [`Makeup`] is what lies on one face: a base, brows, lids, liner, lashes,
//! cheeks and lips. Every layer has a colour, an amount and a finish, and is
//! laid where a hand would lay it: along the lid's edge, in the crease, on the
//! cheekbone. It is worked out from the place on the mean face, so it follows
//! any face shape and any expression, at any resolution.
//!
//! [`Style`] names the looks people wear ([`styles`]); [`Style::on`] suits one
//! to a skin tone. What wears off over a day is [`Makeup::worn`].
//!
//! ```
//! use foreplay_persona::makeup::Style;
//! use foreplay_persona::face_space::FaceParams;
//! let mut face = FaceParams::default();
//! face.makeup = Style::named("Classic red").unwrap().on(face.melanin);
//! face.makeup.worn = 0.5; // by lunch
//! ```

#![forbid(unsafe_code)]

mod styles;
#[cfg(test)]
mod tests;

pub use styles::{STYLES, Style, Who};

use bevy_math::{Vec2, Vec3};

use crate::face_detail::{RegionSample, SkinLook, crepe_height, fbm, skin_albedo, value_noise, worley};
use crate::face_space::{BrowShape, EyeGlobe, FaceParams, FaceRig, HairStrand};

/// Pigment: its linear colour and how much of the skin it hides, 0 .. 1.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Paint {
    pub colour: Vec3,
    pub amount: f32,
}

impl Paint {
    pub(crate) const fn new(colour: [f32; 3], amount: f32) -> Self {
        Self { colour: Vec3::from_array(colour), amount }
    }
}

/// Foundation, concealer, powder, and the shading over them.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Base {
    /// How far it evens the skin: 0 none, 0.35 a tint, 0.9 full cover.
    pub cover: f32,
    /// Lighter (above 0) or darker than the skin under it, -1 .. 1.
    pub lighter: f32,
    /// Powder (above 0) or a dewy finish (below 0), -1 .. 1.
    pub matte: f32,
    /// Cover and light under the eyes only.
    pub conceal: f32,
    /// Shade under the cheekbones, at the temples and the jaw.
    pub contour: f32,
    /// Pearl on the cheekbones, the nose and over the lip.
    pub highlight: f32,
    /// Sun-coloured powder where the sun would reach.
    pub bronze: f32,
}

/// Blush.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Cheeks {
    pub paint: Paint,
    /// 0 on the apples .. 1 swept up the cheekbone to the temple.
    pub high: f32,
}

/// Eyeshadow and liner.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Eyes {
    /// On the lid that moves.
    pub lid: Paint,
    /// In the fold above it.
    pub crease: Paint,
    /// At the outer corner.
    pub outer: Paint,
    /// Smudged below the lower lashes.
    pub under: Paint,
    /// Light at the inner corner and under the brow.
    pub light: f32,
    /// How far up the shadow goes: 0 the lid .. 1 the brow.
    pub up: f32,
    /// Pearl in the lid colour, 0 matte .. 1 foil.
    pub shimmer: f32,
    /// Loose glitter over it.
    pub glitter: f32,
    pub liner: Paint,
    /// Thickness of the liner at the outer corner, millimetres.
    pub thick: f32,
    /// How far the liner runs past the corner, millimetres, and how steeply up.
    pub wing: f32,
    pub wing_up: f32,
    /// 0 a sharp pen .. 1 rubbed out with a finger.
    pub smudge: f32,
    /// Liner along the lower lashes, against the upper.
    pub lower: f32,
    /// A line drawn in the fold, as in the sixties.
    pub fold_line: f32,
}

/// What is done to the hairs.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Hairs {
    /// Mascara: 0 none .. 1 one good coat .. 2 heavy.
    pub mascara: f32,
    pub lash_colour: Vec3,
    /// False lashes, 0 .. 1.
    pub false_lashes: f32,
    /// Brow pencil: its amount, 0 .. 1, and how it moves the brow's thickness.
    pub brow: f32,
    pub brow_thicker: f32,
    /// Raises the brow's arch, cm.
    pub brow_arch: f32,
    /// Brow colour, when it is not the hair's own.
    pub brow_colour: Option<Vec3>,
}

/// Lipstick, liner and gloss.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Lips {
    pub paint: Paint,
    pub liner: Paint,
    /// -1 dry matte .. 0 satin .. 1 wet gloss.
    pub gloss: f32,
    /// Fades toward the lip's edge, colour in the middle only.
    pub blur: f32,
    /// How far past the lip it is drawn, 0 .. 1 (about a millimetre).
    pub over: f32,
}

/// Makeup on one face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Makeup {
    /// Which style this came from.
    pub style: Option<&'static Style>,
    pub base: Base,
    pub cheeks: Cheeks,
    pub eyes: Eyes,
    pub hairs: Hairs,
    pub lips: Lips,
    /// A drawn beauty mark by the mouth.
    pub mark: f32,
    /// How much of all of it, 1 as the style has it.
    pub strength: f32,
    /// The same for one part.
    pub on_skin: f32,
    pub on_cheeks: f32,
    pub on_eyes: f32,
    pub on_lips: f32,
    /// 0 just put on .. 1 at the end of a long day.
    pub worn: f32,
    /// The wearer's brow, for the powder under its hairs.
    pub(crate) brow_shape: Option<[BrowShape; 2]>,
    pub(crate) brow_hair: Vec3,
}

impl Default for Makeup {
    fn default() -> Self {
        Self {
            style: None,
            base: Base::default(),
            cheeks: Cheeks::default(),
            eyes: Eyes::default(),
            hairs: Hairs::default(),
            lips: Lips::default(),
            mark: 0.0,
            strength: 1.0,
            on_skin: 1.0,
            on_cheeks: 1.0,
            on_eyes: 1.0,
            on_lips: 1.0,
            worn: 0.0,
            brow_shape: None,
            brow_hair: Vec3::ZERO,
        }
    }
}

/// How a point of made-up skin shines.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Finish {
    /// Roughness of the skin with what lies on it.
    pub rough: f32,
    /// Extra mirror colour of pearl, foil and glitter.
    pub pearl: Vec3,
    /// How the flake at this point is tilted off the skin.
    pub tilt: Vec3,
    /// Share of the pores that powder and cream fill, 0 .. 1.
    pub filled: f32,
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn bump(x: f32, y: f32, at: [f32; 2], r: [f32; 2]) -> f32 {
    let (dx, dy) = ((x - at[0]) / r[0], (y - at[1]) / r[1]);
    (-(dx * dx + dy * dy)).exp()
}

/// The lid edges on the mean head (cm), inner to outer corner.
const UPPER: [[f32; 2]; 12] = [
    [2.00, 162.09], [2.06, 162.38], [2.21, 162.47], [2.44, 162.59], [2.75, 162.71], [3.06, 162.75],
    [3.41, 162.73], [3.74, 162.64], [4.07, 162.50], [4.27, 162.40], [4.41, 162.33], [4.59, 162.06],
];
const LOWER: [[f32; 2]; 9] = [
    [2.00, 162.09], [2.17, 162.04], [2.43, 161.96], [2.76, 161.92], [3.25, 161.87], [3.67, 161.90],
    [4.08, 161.96], [4.38, 162.01], [4.59, 162.06],
];
/// Where the liner's wing begins.
const CORNER: Vec2 = Vec2::new(4.56, 162.10);

/// Distance to a line, and how far along it that is, 0 .. 1.
fn along(line: &[[f32; 2]], p: Vec2) -> (f32, f32) {
    let mut best = (f32::MAX, 0.0);
    let n = (line.len() - 1) as f32;
    for (i, w) in line.windows(2).enumerate() {
        let (a, b) = (Vec2::from(w[0]), Vec2::from(w[1]));
        let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
        let d = p.distance(a + (b - a) * t);
        if d < best.0 {
            best = (d, (i as f32 + t) / n);
        }
    }
    best
}

/// What the lash roots and their shadow leave of the skin's light at rest point
/// `p` (cm).
pub(crate) fn lash_line(p: Vec3, amount: f32) -> Vec3 {
    let q = Vec2::new(p.x.abs(), p.y);
    if amount <= 0.0 || p.z < 4.0 || !(1.9..4.8).contains(&q.x) || !(161.6..163.0).contains(&q.y) {
        return Vec3::ONE;
    }
    let (du, tu) = along(&UPPER, q);
    let (dl, tl) = along(&LOWER, q);
    let up = smoothstep(0.085, 0.02, du) * smoothstep(0.02, 0.2, tu) * past_corner(q, tu);
    let low = 0.35 * smoothstep(0.06, 0.01, dl) * smoothstep(0.2, 0.6, tl);
    Vec3::ONE.lerp(Vec3::new(0.40, 0.30, 0.27), amount * up.max(low))
}

/// What is left of a line along the upper lid at `p`, `t` of the way along it:
/// it must not curl round the outer corner to the lower lid.
fn past_corner(p: Vec2, t: f32) -> f32 {
    if t < 0.985 { 1.0 } else { smoothstep(-0.035, 0.01, p.y - UPPER[UPPER.len() - 1][1]) }
}

/// Distance to the segment from `a` to `b`, and the place on it, 0 .. 1.
fn stroke(p: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-9)).clamp(0.0, 1.0);
    (p.distance(a + (b - a) * t), t)
}

/// Lays pigment on a surface. Little of it stains and lets the skin through;
/// much of it hides the skin.
fn lay(skin: Vec3, paint: Vec3, amount: f32) -> Vec3 {
    let a = amount.clamp(0.0, 1.0);
    if a <= 0.0 {
        return skin;
    }
    let ln = |v: Vec3| v.max(Vec3::splat(0.002)).map(f32::ln);
    let stained = ln(skin).lerp(ln(paint), a).map(f32::exp);
    stained.lerp(skin.lerp(paint, a), a)
}

/// Where each part of the eye makeup lies at a point, 0 .. 1.
#[derive(Debug, Clone, Copy, Default)]
struct EyeZones {
    lid: f32,
    crease: f32,
    outer: f32,
    under: f32,
    light: f32,
    liner: f32,
}

impl Makeup {
    /// Nothing lies on this face.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.style.is_none()
    }

    fn skin(&self) -> f32 {
        self.strength * self.on_skin
    }

    fn eye(&self) -> f32 {
        self.strength * self.on_eyes
    }

    /// Fits the makeup to a face, ready for its skin and hairs.
    #[must_use]
    pub fn for_face(mut self, p: &FaceParams) -> Self {
        self.brow_shape = p.brow_shape.map(|b| [self.brow(b), self.brow(p.brow_shape_right.unwrap_or(b))]);
        // There is no white pencil: the fairest hair gets a taupe one.
        self.brow_hair = self.hairs.brow_colour.unwrap_or_else(|| crate::scalp_hair::brow_colour(p.hair_colour).min(Vec3::new(0.075, 0.044, 0.028)));
        self
    }

    /// The brow as the pencil leaves it.
    #[must_use]
    pub fn brow(&self, b: BrowShape) -> BrowShape {
        let k = if self.is_none() { 0.0 } else { self.eye() };
        BrowShape {
            arch: b.arch + self.hairs.brow_arch * k,
            thickness: (b.thickness * (1.0 + self.hairs.brow_thicker * k)).max(0.16),
            density: (b.density + 0.2 * self.hairs.brow * k).min(1.0),
            ..b
        }
    }

    fn eye_zones(&self, x: f32, y: f32, side: usize, seed: u32) -> Option<EyeZones> {
        if !(1.2..6.6).contains(&x) || !(160.4..165.2).contains(&y) {
            return None;
        }
        let e = &self.eyes;
        let p = Vec2::new(x, y);
        let (du, tu) = along(&UPPER, p);
        let (dl, tl) = along(&LOWER, p);
        // Past the outer corner the lid lines run on up toward the temple.
        let past = (x - 4.45).max(0.0);
        let over = y > 162.06 + 0.35 * past;
        let mut z = EyeZones::default();
        let wide = smoothstep(1.75, 2.95, x - 0.55 * (y - 162.5).max(0.0)) * smoothstep(5.35, 4.35, x - 0.35 * (y - 162.6));
        if over {
            // Height above the lid's edge.
            let top = 0.40 + 1.05 * e.up;
            z.lid = wide * smoothstep(top * 1.3, top * 0.35, du);
            let fold = 0.47 + 0.10 * smoothstep(3.0, 4.6, x);
            let soft = 0.24 + 0.30 * e.up;
            z.crease = wide * (-((du - fold) / soft).powi(2)).exp() * (0.55 + 0.45 * smoothstep(2.3, 3.7, x));
            // A sideways V, open toward the nose.
            let lean = Vec2::new(4.45, 162.62) + Vec2::new(0.25, 0.16) * e.up;
            let q = p - lean;
            // It fades out before the line from the corner to the temple.
            let above = smoothstep(-0.02, 0.22, y - 162.06 - 0.35 * past);
            let (a, b) = (q.dot(Vec2::new(0.88, 0.47)), q.dot(Vec2::new(-0.47, 0.88)));
            z.outer = (-(a / (0.62 + 0.25 * e.up)).powi(2) - (b / (0.36 + 0.22 * e.up)).powi(2)).exp() * above;
            z.light = 0.85 * bump(x, y, [4.0, 163.72], [0.75, 0.16]);
        } else {
            z.under = smoothstep(0.0, 0.25, tl) * smoothstep(0.34 + 0.3 * e.up, 0.02, dl) * smoothstep(5.1, 4.5, x);
        }
        z.light += bump(x, y, [1.93, 162.12], [0.22, 0.24]);

        // No hand draws two equal lines.
        let hand = |k: u32| value_noise(Vec3::new(17.3 * k as f32, side as f32 * 9.7, 3.1), seed ^ 0x11e) * 2.0 - 1.0;
        let shaky = 0.010 * fbm(Vec3::new(x * 3.1, y * 3.1, side as f32 * 5.0), 2, seed ^ 0x11f);
        // Rubbed out it spreads over about 2 mm.
        let edge = 0.008 + 0.20 * e.smudge + 0.03 * self.worn;
        let line = |d: f32, half: f32| smoothstep(half + edge, (half - edge * 0.6).max(0.0), d + shaky);
        if e.liner.amount > 0.0 {
            let full = e.thick * 0.1 * (1.0 + 0.12 * hand(1));
            if over || du < 0.08 {
                let half = full * (0.22 + 0.78 * smoothstep(0.1, 0.95, tu));
                z.liner = line(du, half) * smoothstep(0.02, 0.16, tu) * past_corner(p, tu);
            }
            if e.wing > 0.0 {
                let long = e.wing * 0.1 * (1.0 + 0.10 * hand(2));
                let up = e.wing_up + 0.05 * hand(3);
                let tip = CORNER + Vec2::new(up.cos(), up.sin()) * long;
                let (d, t) = stroke(p, CORNER + Vec2::new(-0.10, 0.09), tip);
                z.liner = z.liner.max(line(d, full * 0.85 * (1.0 - t).powf(0.75)) * smoothstep(1.0, 0.93, t));
            }
            if e.lower > 0.0 && (!over || dl < 0.03) {
                let half = full * 0.45 * smoothstep(0.1, 0.9, tl);
                z.liner = z.liner.max(e.lower * line(dl, half) * smoothstep(0.12, 0.45, tl));
            }
        }
        if e.fold_line > 0.0 && over {
            let bow = 163.24 - 0.17 * ((x - 3.25) / 1.0).powi(2) + 0.02 * hand(4);
            let d = (y - bow).abs();
            let ends = smoothstep(2.25, 2.75, x) * smoothstep(4.95, 4.55, x);
            z.liner = z.liner.max(e.fold_line * ends * line(d, 0.035));
        }
        Some(z)
    }

    /// How much lip colour lies at a point, 0 .. 1, and how much liner.
    fn lip_zones(&self, x: f32, y: f32, r: &RegionSample) -> (f32, f32) {
        if r.lips <= 0.01 {
            return (0.0, 0.0);
        }
        let l = &self.lips;
        // The lip's own border is soft; lipstick has an edge.
        let from = 0.42 - 0.28 * l.over;
        let on = smoothstep(from - 0.12, from + 0.16, r.lips);
        let rim = on * smoothstep(0.995, 0.80, r.lips);
        // Toward the middle, where the lips meet.
        let seam = 155.72 - 0.045 * x * x;
        let inner = (-((y - seam) / 0.34).powi(2) - (x / 1.7).powi(2)).exp();
        let blurred = 1.0 - l.blur * (1.0 - inner);
        // Eating and talking take it from the middle first.
        let gone = self.worn * (0.35 + 0.65 * inner);
        (on * blurred * (1.0 - 0.85 * gone), rim * (1.0 - 0.3 * self.worn))
    }

    /// Cheekbones and other places on the front of the face.
    fn cheek(&self, x: f32, y: f32) -> f32 {
        let h = self.cheeks.high.clamp(0.0, 1.0);
        let apple = bump(x, y, [3.95, 158.75], [1.35, 1.05]);
        let (d, t) = stroke(Vec2::new(x, y), Vec2::new(4.0, 158.7), Vec2::new(6.3, 161.0));
        let swept = (-(d / (1.15 - 0.10 * t)).powi(2)).exp() * (1.0 - 0.35 * t);
        apple + (swept - apple) * h
    }

    fn contour(x: f32, y: f32) -> f32 {
        let p = Vec2::new(x, y);
        let (d, t) = stroke(p, Vec2::new(6.9, 159.5), Vec2::new(4.6, 157.3));
        let hollow = (-(d / 0.55).powi(2)).exp() * (1.0 - 0.5 * t);
        let temple = bump(x, y, [6.4, 165.0], [1.0, 1.8]);
        let (d, _) = stroke(p, Vec2::new(6.0, 154.6), Vec2::new(2.6, 151.2));
        let jaw = (-(d / 0.6).powi(2)).exp();
        let nose = bump(x, y, [0.98, 160.6], [0.17, 1.5]);
        (hollow + 0.6 * temple + 0.6 * jaw + 0.4 * nose).min(1.0)
    }

    fn high_places(x: f32, y: f32) -> f32 {
        let (d, _) = stroke(Vec2::new(x, y), Vec2::new(4.5, 160.2), Vec2::new(5.7, 161.3));
        let bone = (-(d / 0.36).powi(2)).exp();
        bone + 0.65 * bump(x, y, [0.0, 160.4], [0.2, 1.5]) + 0.7 * bump(x, y, [0.0, 156.72], [0.32, 0.13])
    }

    /// The skin's colour with the makeup on it, at rest point `p` (cm).
    #[must_use]
    pub(crate) fn colour(&self, p: Vec3, r: &RegionSample, look: &SkinLook, own: Vec3) -> Vec3 {
        if self.is_none() || p.z < 4.0 || p.y < 148.0 {
            return own;
        }
        let (x, y) = (p.x.abs(), p.y);
        let side = usize::from(p.x < 0.0);
        let face = r.face.max(r.lids);
        let mut c = own;
        let (skin, eye) = (self.skin(), self.eye());
        let patchy = fbm(p * 1.9, 3, look.seed ^ 0xba5e);

        // Base. It ends under the jaw, blended out.
        let b = &self.base;
        let below = smoothstep(149.0, 151.0, y);
        let not_lips = 1.0 - smoothstep(0.2, 0.6, r.lips);
        if b.cover > 0.0 || b.conceal > 0.0 {
            let clean = SkinLook { makeup: Self::default(), freckles: 0.0, flush: 0.12 + 0.4 * look.flush, uneven: 0.3 * look.uneven, eye_shade: 0.12, bare: 1.0, aged: Default::default(), ..*look };
            // Even skin from the same melanin: as on a calm patch of cheek.
            let calm = RegionSample { face: 1.0, cheeks: 0.2 + 0.6 * r.cheeks, nose: 0.4 * r.nose, ..RegionSample::default() };
            let even = skin_albedo(Vec3::new(4.6, 157.6, 12.0), &calm, &clean);
            let even = even * (1.0 + 0.45 * b.lighter) * Vec3::new(1.0, 1.0 + 0.05 * b.lighter, 1.0 + 0.10 * b.lighter);
            // It goes first where the face is oily and touched.
            let rubbed = self.worn * (0.25 + 0.5 * r.nose + 0.3 * smoothstep(0.0, 0.5, patchy));
            let beneath = bump(x, y, [3.2, 161.25], [1.25, 0.5]) + 0.5 * bump(x, y, [1.35, 159.0], [0.5, 0.8]);
            let cover = (b.cover * face * (1.0 - 0.35 * r.lids) + b.conceal * beneath * 0.75) * skin * below;
            // On old skin it leaves the plates and gathers in the lines between them.
            let old = look.aged.crepe.min(1.0);
            let line = (crepe_height(p, r, look) / -0.03).clamp(0.0, 1.0);
            let thin = 1.0 - (0.18 + 0.25 * self.worn) * old * (1.0 - line);
            c = lay(c, even * (1.0 + 0.05 * beneath * b.conceal), 0.86 * cover * (1.0 - rubbed) * thin * not_lips);
            c = lay(c, even * 1.10, 0.55 * (0.4 + 0.6 * self.worn) * line * cover * not_lips);
        }
        if b.bronze > 0.0 {
            let sun = (0.55 * r.cheeks + 0.6 * r.forehead + 0.35 * r.nose + self.cheek(x, y) * 0.5).min(1.0);
            c *= Vec3::ONE.lerp(Vec3::new(0.86, 0.66, 0.50), b.bronze * sun * skin * not_lips);
        }
        if b.contour > 0.0 {
            c *= Vec3::ONE.lerp(Vec3::new(0.66, 0.56, 0.50), b.contour * Self::contour(x, y) * skin * not_lips);
        }
        let ch = &self.cheeks;
        if ch.paint.amount > 0.0 {
            let a = ch.paint.amount * self.strength * self.on_cheeks * (1.0 - 0.6 * self.worn) * (1.0 + 0.25 * patchy);
            c = lay(c, ch.paint.colour, a * self.cheek(x, y) * face * not_lips);
        }
        if b.highlight > 0.0 {
            let a = b.highlight * Self::high_places(x, y) * skin * not_lips;
            c = c.lerp((c * 1.25 + Vec3::new(0.03, 0.022, 0.016)).min(Vec3::splat(0.93)), a.min(1.0));
        }

        // Eyes.
        if let Some(z) = self.eye_zones(x, y, side, look.seed) {
            let e = &self.eyes;
            // Fallen powder and skin showing through: no lid is an even patch.
            let grain = 1.0 + 0.16 * fbm(p * 9.0, 2, look.seed ^ 0xe7e) + 0.12 * patchy;
            let left = 1.0 - 0.45 * self.worn;
            let mut put = |paint: &Paint, w: f32| c = lay(c, paint.colour, (paint.amount * w * grain * eye * left).min(1.0));
            put(&e.lid, z.lid);
            put(&e.crease, z.crease);
            put(&e.outer, z.outer);
            put(&e.under, z.under);
            if e.light > 0.0 {
                c = c.lerp((c * 1.35 + Vec3::splat(0.04)).min(Vec3::splat(0.9)), (e.light * z.light * eye).min(1.0));
            }
            // By evening shadow gathers in the fold and black runs below.
            if self.worn > 0.0 {
                let fold = (-((y - 163.12 + 0.17 * (x - 3.25).powi(2)) / 0.03).powi(2)).exp() * z.lid.max(z.crease);
                c *= 1.0 - 0.3 * self.worn * fold * (e.lid.amount + e.crease.amount).min(1.0) * eye;
                let ran = smoothstep(0.3, 0.05, along(&LOWER, Vec2::new(x, y)).0) * z.under_side(y, x);
                let black = (0.35 * self.hairs.mascara + e.liner.amount * e.lower).min(1.0);
                c *= Vec3::ONE.lerp(Vec3::new(0.55, 0.52, 0.52), self.worn * ran * black * eye * 0.6);
            }
            let a = e.liner.amount * z.liner * eye.min(1.0) * (1.0 - 0.25 * self.worn);
            c = c.lerp(e.liner.colour, a.min(1.0));
            // Lashes stand in a dark line once they are painted.
            let (du, tu) = along(&UPPER, Vec2::new(x, y));
            let root = smoothstep(0.035, 0.0, du) * smoothstep(0.1, 0.3, tu);
            c = c.lerp(self.hairs.lash_colour, (0.55 * self.hairs.mascara.min(1.0) + 0.4 * self.hairs.false_lashes) * root * eye.min(1.0));
        }
        if let (Some(shapes), true) = (self.brow_shape, self.hairs.brow > 0.0) {
            let w = shapes[side].cover_at(x, y);
            // A brow in another colour is drawn on, not filled in.
            let drawn = if self.hairs.brow_colour.is_some() { 1.6 } else { 0.75 };
            let pencil = self.brow_hair * 0.8 + c * 0.25;
            c = lay(c, pencil, (drawn * self.hairs.brow * w * eye * (1.0 - 0.3 * self.worn)).min(0.92));
        }

        // Lips.
        let l = &self.lips;
        let (on, rim) = self.lip_zones(x, y, r);
        if on > 0.0 {
            let k = self.strength * self.on_lips;
            // The furrows hold more of it.
            let furrow = 1.0 - 0.10 * smoothstep(0.1, 0.6, fbm(Vec3::new(p.x * 9.0, y * 1.6, 2.0), 2, look.seed ^ 0x11b5));
            c = lay(c, l.paint.colour * furrow, l.paint.amount * on * k);
            c = lay(c, l.liner.colour, l.liner.amount * rim * k);
        }
        if self.mark > 0.0 && p.x > 0.0 {
            let d = Vec2::new(p.x, y).distance(Vec2::new(2.75, 156.75)) + 0.01 * patchy;
            c = c.lerp(Vec3::new(0.025, 0.014, 0.010), self.mark * smoothstep(0.075, 0.05, d) * self.strength.min(1.0));
        }
        c
    }

    /// How the made-up skin shines at rest point `p` (cm); `rough` is the bare
    /// skin's roughness.
    #[must_use]
    pub fn finish(&self, p: Vec3, r: &RegionSample, look: &SkinLook, rough: f32) -> Finish {
        let mut f = Finish { rough, pearl: Vec3::ZERO, tilt: Vec3::ZERO, filled: 0.0 };
        if self.is_none() || p.z < 4.0 || p.y < 148.0 {
            return f;
        }
        let (x, y) = (p.x.abs(), p.y);
        let face = r.face.max(r.lids) * (1.0 - smoothstep(0.2, 0.6, r.lips));
        let (skin, eye) = (self.skin(), self.eye());
        let b = &self.base;
        // Oil comes through powder during the day.
        let matte = b.matte - 0.8 * self.worn * (0.4 + 0.6 * (r.nose + r.forehead).min(1.0)) * b.matte.max(0.0);
        f.rough += face * skin * if matte > 0.0 { 0.17 * matte } else { 0.13 * matte };
        f.filled = (face * skin * 0.6 * b.cover * (1.0 - 0.5 * self.worn)).clamp(0.0, 1.0);

        let glow = b.highlight * Self::high_places(x, y) * skin * face;
        f.pearl += Vec3::new(1.0, 0.86, 0.72) * (0.16 * glow);
        let mut flakes = 0.35 * glow;
        if let Some(z) = self.eye_zones(x, y, usize::from(p.x < 0.0), look.seed) {
            let e = &self.eyes;
            let lit = (z.lid * e.lid.amount * e.shimmer + 0.6 * z.light * e.light) * eye;
            let tint = e.lid.colour / e.lid.colour.max_element().max(0.05);
            f.pearl += Vec3::ONE.lerp(tint, 0.7) * (0.42 * lit);
            flakes += lit;
            if e.glitter > 0.0 {
                let w = (z.lid + 0.5 * z.crease + 0.35 * bump(x, y, [5.0, 161.2], [0.7, 0.6])) * e.glitter * eye;
                let (d, id) = worley(p / 0.034, look.seed ^ 0x911);
                let bit = smoothstep(0.42, 0.3, d) * smoothstep(1.0 - 0.75 * w.min(1.0), 1.0 - 0.7 * w.min(1.0), id);
                f.pearl += Vec3::ONE.lerp(tint, 0.35) * (1.6 * bit);
                flakes = flakes.max(1.6 * bit);
            }
            let powder = ((z.lid * e.lid.amount + z.crease * e.crease.amount + z.outer * e.outer.amount) * eye).min(1.0);
            f.rough += (0.5 - f.rough) * powder * (1.0 - 0.7 * e.shimmer.min(1.0));
            f.rough += (0.38 - f.rough) * (z.liner * e.liner.amount * eye).min(1.0);
        }
        if flakes > 0.0 {
            // Every flake lies its own way.
            let cell = (p / 0.022).floor();
            let n = |k: u32| value_noise(cell * 1.37 + Vec3::splat(k as f32 * 7.7), look.seed ^ 0xf1a) - 0.5;
            f.tilt = Vec3::new(n(1), n(2), n(3)) * (0.5 * flakes.min(1.6));
        }
        let (on, _) = self.lip_zones(x, y, r);
        if on > 0.0 {
            let l = &self.lips;
            let k = on * (self.strength * self.on_lips).min(1.0) * l.paint.amount.max(l.gloss.abs()).min(1.0);
            let to = if l.gloss < 0.0 { 0.34 - 0.22 * l.gloss } else { 0.34 - 0.20 * l.gloss };
            f.rough += (to - f.rough) * k;
            f.pearl += Vec3::splat(0.035 * l.gloss.max(0.0) * k);
        }
        f.rough = f.rough.clamp(0.12, 0.85);
        f
    }

    /// Puts mascara on one lash.
    #[must_use]
    pub fn lash(&self, mut hair: HairStrand, colour: Vec3) -> (HairStrand, Vec3) {
        let m = self.hairs.mascara * self.eye().min(1.5);
        if self.is_none() || m <= 0.0 {
            return (hair, colour);
        }
        let root = hair.points.first().copied().unwrap_or_default();
        for p in &mut hair.points {
            *p = root + (*p - root) * (1.0 + 0.10 * m);
        }
        // It thickens the hair and leaves it blunt.
        hair.root_width *= 1.0 + 0.55 * m;
        hair.tip_width = hair.tip_width.max(0.00002) * (1.0 + 1.1 * m);
        (hair, colour.lerp(self.hairs.lash_colour, m.min(1.0)))
    }

    /// Puts mascara on all lashes, given in order along the lids: neighbours
    /// stick together toward their tips, two to five at a time.
    #[must_use]
    pub fn lashes(&self, hairs: Vec<HairStrand>, colour: Vec3, seed: u32) -> Vec<(HairStrand, Vec3)> {
        let m = self.hairs.mascara * self.eye().min(1.5);
        let mut out: Vec<_> = hairs.into_iter().map(|h| self.lash(h, colour)).collect();
        if self.is_none() || m <= 0.0 {
            return out;
        }
        let root = |h: &(HairStrand, Vec3)| h.0.points.first().copied().unwrap_or_default();
        let rises = |h: &(HairStrand, Vec3)| h.0.points.last().is_some_and(|p| p.y > root(h).y);
        let mut from = 0;
        while from < out.len() {
            let most = 2 + (value_noise(Vec3::new(from as f32 * 5.3, 1.5, 2.5), seed ^ 0x3a5c) * 3.99) as usize;
            let (first, up) = (root(&out[from]), rises(&out[from]));
            // Never across the gap to the other lid or the other eye.
            let n = out[from..].iter().take(most).take_while(|h| rises(h) == up && root(h).distance(first) < 0.0012).count().max(1);
            let group = &mut out[from..from + n];
            let len = group.iter().map(|h| h.0.points.len()).min().unwrap_or(0);
            for k in 1..len {
                let middle = group.iter().map(|h| h.0.points[k]).sum::<Vec3>() / n as f32;
                let held = (0.62 * m).min(0.85) * (k as f32 / len as f32).powf(1.3);
                for h in group.iter_mut() {
                    let p = &mut h.0.points[k];
                    *p = p.lerp(middle, held);
                }
            }
            from += n;
        }
        out
    }
}

impl Makeup {
    /// Strips of false lashes along the upper lid.
    pub(crate) fn false_lashes(&self, r: &FaceRig, normals: &[Vec3], eyes: &[EyeGlobe; 2], seed: u32) -> Vec<(HairStrand, Vec3)> {
        let k = self.hairs.false_lashes * self.eye().min(1.0);
        if self.is_none() || k <= 0.0 {
            return Vec::new();
        }
        r.natural_lashes(normals, eyes, 0.0, seed ^ 0xfa15e)
            .into_iter()
            .enumerate()
            .filter(|(i, h)| {
                // Upper lid only: those that end above their root.
                let up = h.points.last().zip(h.points.first()).is_some_and(|(a, b)| a.y > b.y);
                up && value_noise(Vec3::new(*i as f32 * 3.7, 0.5, 0.5), seed) < 0.25 + 0.4 * k
            })
            .map(|(_, mut h)| {
                let root = h.points.first().copied().unwrap_or_default();
                for p in &mut h.points {
                    *p = root + (*p - root) * (1.0 + 0.18 * k);
                }
                h.root_width *= 1.35;
                (h, self.hairs.lash_colour)
            })
            .collect()
    }

    /// The face with its brows drawn as the makeup has them.
    pub(crate) fn brow_params(&self, p: &FaceParams) -> FaceParams {
        let mut p = p.clone();
        if !self.is_none() {
            p.brow_shape = p.brow_shape.map(|b| self.brow(b));
            p.brow_shape_right = p.brow_shape_right.map(|b| self.brow(b));
            p.brow_fullness = p.brow_fullness.max(0.6 * self.hairs.brow * self.eye().min(1.0));
        }
        p
    }

    /// The colour of a brow hair under pencil.
    pub(crate) fn brow_paint(&self, own: Vec3) -> Vec3 {
        if self.is_none() {
            return own;
        }
        own.lerp(self.brow_hair, ((if self.hairs.brow_colour.is_some() { 1.2 } else { 1.0 }) * self.hairs.brow * self.eye()).min(1.0))
    }
}

impl EyeZones {
    /// 1 below the eye.
    fn under_side(&self, y: f32, x: f32) -> f32 {
        smoothstep(162.05, 161.9, y) * smoothstep(2.1, 3.0, x)
    }
}
