//! Scalp hair: strand grooms grown on the head, and their shading.
//!
//! Roots are scattered over the scalp of the learned head (by area, inside
//! a hairline measured on the MHR mean head, in centimetres), so they follow
//! any face. Strands grow from a few hundred guide hairs that bend under
//! gravity and a comb direction and slide over the head and shoulders;
//! every strand copies its nearest guide, pulled into clumps toward the tip,
//! with its own frizz, length and colour. Shading is a light Marschner model
//! (a white surface highlight, a tinted secondary one, light through the
//! hair from behind) with deep-opacity self-shadowing.
//!
//! All of it is our own: no grooms, textures or data from other tools.

use bevy_math::{Mat3, Vec3};

use crate::face_detail::value_noise;
use crate::face_space::HairStrand;
use crate::hair_edit::{Dye, HairEdit, between};
use crate::haircut::{CutPlan, Haircut, Hairline};

/// Ready hair styles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HairStyle {
    /// No scalp hair.
    None,
    /// Clipped very short all over.
    Buzz,
    /// A short men's cut: longer on top, swept back, short sides.
    Short,
    /// Chin-length blunt bob.
    Bob,
    /// Straight, past the shoulders.
    Long,
    /// Long with soft waves.
    LongWavy,
    /// Tight natural coils, rounded and full.
    Coily,
    /// A cut drawn with strokes on the scalp.
    Cut(Haircut),
}

impl HairStyle {
    /// Parses a style name (`none`, `buzz`, `short`, `bob`, `long`, `wavy`, `coily`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "none" => Self::None,
            "buzz" => Self::Buzz,
            "short" => Self::Short,
            "bob" => Self::Bob,
            "long" => Self::Long,
            "wavy" => Self::LongWavy,
            "coily" => Self::Coily,
            _ => return Haircut::parse(s).map(Self::Cut),
        })
    }
}

/// Brow colour for a head of hair: natural colours a little darker; dyed
/// (vivid) hair keeps dark natural brows.
#[must_use]
pub fn brow_colour(hair: Vec3) -> Vec3 {
    let (hi, lo) = (hair.max_element(), hair.min_element());
    let dyed = ((hi - lo) / hi.max(1e-4) - 0.7).clamp(0.0, 0.2) / 0.2 * (hi / 0.2).min(1.0);
    // Red hair is as saturated as a dye but natural.
    let red = hair.x > 2.0 * hair.y && hair.y > 1.5 * hair.z && hi < 0.5;
    let dyed = if red { 0.0 } else { dyed };
    (hair * 0.6).lerp(Vec3::new(0.02, 0.014, 0.01), dyed)
}

/// Everything that makes one groom.
#[derive(Debug, Clone, PartialEq)]
pub struct HairParams {
    /// The cut.
    pub style: HairStyle,
    /// Hair colour (linear albedo of a single fibre, e.g. 0.03, 0.018, 0.011 dark brown).
    pub colour: Vec3,
    /// 0 .. 1 share of white hairs.
    pub grey: f32,
    /// Part position: -1 far left .. 0 centre .. 1 far right.
    pub part: f32,
    /// Number of strands (real heads have ~100k; 30-60k reads as full).
    pub strands: usize,
    /// Dark natural roots under dyed hair, 0 .. 1.
    pub dark_roots: f32,
    /// Hair lost with the years.
    pub loss: HairLoss,
    /// Seed for roots, clumps and frizz.
    pub seed: u32,
    /// What somebody changed about the cut.
    pub edit: HairEdit,
}

/// Hair lost with the years. The default is a full head.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HairLoss {
    /// How far the hairline has gone back: 1 leaves deep corners over the
    /// temples, 2 a wreath round the sides and back.
    pub line: f32,
    /// Share of hairs gone everywhere, 0 .. 1.
    pub thin: f32,
    /// How much finer the others are, 0 .. 1.
    pub fine: f32,
}

impl HairLoss {
    /// Where the scalp has no hair left at a mean-mesh point (cm), 0 .. 1.
    /// Hair that only got thinner still darkens the skin under it.
    #[must_use]
    pub fn bare(&self, p: Vec3) -> f32 {
        Self { thin: 0.0, ..*self }.at(p)
    }

    /// Only the hairline that went back over the temples, with no hair missing
    /// on the crown, along the parting or anywhere else.
    #[must_use]
    pub fn temples(&self) -> Self {
        Self { line: self.line.min(0.7), thin: 0.0, fine: 0.0 }
    }

    /// The share of hairs gone at a mean-mesh point (cm).
    #[must_use]
    pub fn at(&self, p: Vec3) -> f32 {
        // Round the parting there is little to spare: thin hair is thinner in its
        // lengths, and the scalp stays covered.
        let thin = self.thin.clamp(0.0, 1.0) * (1.0 - 0.8 * smooth01((p.y - 168.0) / 4.0));
        if self.line <= 0.0 {
            return thin;
        }
        let (above, front) = above_hairline(p);
        let ax = p.x.abs();
        // The corners go first, a tongue in the middle stays longest. No line
        // is even: single hairs hold out in front of it.
        let corner = (-((ax - 4.4) / 1.9).powi(2)).exp();
        let ragged = 0.5 * value_noise(p * 0.9, 0x10c5) + 0.3 * value_noise(p * 2.7, 0x10c6);
        let back = self.line * (0.9 + 2.3 * corner) + ragged * self.line.min(1.0);
        let side = 1.0 - smooth01((p.y - 163.5) / 3.0);
        let gone = front * (1.0 - side) * (1.0 - smooth01((above - back) / 1.8 + 0.5)) * smooth01(self.line / 0.15);
        // Then the crown, and in the end the whole top.
        let crown = (self.line - 0.7).max(0.0);
        let d = (p - Vec3::new(0.0, 174.5, -4.5)).length() + ragged;
        let crown = smooth01((1.5 + 7.0 * crown - d) / 3.0) * smooth01(crown / 0.35);
        let top = smooth01((self.line - 1.2) / 0.6) * smooth01((p.y + ragged - 168.0) / 3.0);
        (1.0 - (1.0 - gone) * (1.0 - 0.9 * crown) * (1.0 - 0.97 * top) * (1.0 - thin)).clamp(0.0, 1.0)
    }
}

impl HairParams {
    /// The drawn cut these make, as it falls on this person.
    #[must_use]
    pub fn cut_plan(&self) -> Option<CutPlan> {
        match self.style {
            HairStyle::Cut(c) => Some(c.plan().varied(self.seed).edited(&self.edit)),
            _ => None,
        }
    }

    /// [`Self::part`] with the change to it, for the cuts that are not drawn.
    fn parted(&self) -> f32 {
        (self.part + 0.9 * self.edit.part).clamp(-0.9, 0.9)
    }

    /// How far to the side hair is parted, cm of the mean head, where it is.
    #[must_use]
    pub fn part_line(&self) -> Option<f32> {
        match self.style {
            HairStyle::Long | HairStyle::LongWavy | HairStyle::Bob => Some(self.parted() * 3.5),
            HairStyle::Cut(_) => self.cut_plan()?.part,
            _ => None,
        }
    }
}

impl Default for HairParams {
    fn default() -> Self {
        Self {
            style: HairStyle::Long,
            colour: Vec3::new(0.03, 0.018, 0.011),
            grey: 0.0,
            part: 0.25,
            strands: 40_000,
            dark_roots: 0.0,
            loss: HairLoss::default(),
            seed: 5,
            edit: HairEdit::default(),
        }
    }
}

/// One grown strand, with its own colour.
#[derive(Debug, Clone, PartialEq)]
pub struct GrownStrand {
    /// The fibre (root to tip, metres).
    pub strand: HairStrand,
    /// Linear fibre colour.
    pub colour: Vec3,
    /// Dark natural roots, 0 .. 1.
    pub dark_roots: f32,
    /// Colour at the ends, and its length there (m, 0 for none).
    pub ends: (Vec3, f32),
    /// Where on the mean head it grows (cm).
    pub root: Vec3,
    /// Colours put on by hand, along the hair in centimetres of the mean head.
    pub dyes: Vec<Dye>,
    /// Metres to one of those centimetres.
    pub cm: f32,
}

impl GrownStrand {
    /// Fibre colour `at` metres from the scalp: dark near the root when dyed hair has grown out.
    #[must_use]
    pub fn colour_at(&self, at: f32) -> Vec3 {
        let root = self.dark_roots * (1.0 - ((at - 0.002) / 0.014).clamp(0.0, 1.0));
        let ends = if self.ends.1 > 0.0 { smooth01((at / self.ends.1 - 0.25) / 0.65) } else { 0.0 };
        let own = self.colour.lerp(self.ends.0, ends).lerp(grown_out(self.colour), root);
        self.dyes.iter().fold(own, |c, d| c.lerp(d.colour, d.at(at / self.cm)))
    }
}

/// The colour hair grows out in below a dye: darker, but still of the same
/// family, or the part of a light head is a black stripe. Silver hair grows
/// out nearly silver.
fn grown_out(dyed: Vec3) -> Vec3 {
    let (high, low) = (dyed.max_element(), dyed.min_element());
    let silver = smooth01((high - 0.25) / 0.15) * (1.0 - smooth01((1.0 - low / high.max(1e-3) - 0.1) / 0.2));
    (Vec3::new(0.02, 0.014, 0.011) + dyed * 0.25).min(dyed).lerp(dyed * 0.75, silver)
}

/// How far a mean-mesh point (cm) is above the hairline, and how much that
/// hairline is the front one (1) rather than the nape (0).
pub(crate) fn above_hairline(p: Vec3) -> (f32, f32) {
    let ax = p.x.abs();
    // Real hairlines wander a few millimetres and recede a little at the temples.
    let wander = 0.12 * (p.x * 1.3 + 0.7).sin() + 0.05 * (p.x * 4.3 + 2.0).sin();
    // Front (face side) hairline: forehead, temples, then sideburns in front of the ear.
    let front_y = 167.0 + wander - 1.4 * smooth01((ax - 2.5) / 3.5);
    let sideburn = smooth01((ax - 5.2) / 1.7) * smooth01((8.6 - p.z) / 2.4);
    let front_y = front_y - 5.6 * sideburn;
    // Back: the nape, higher toward the sides and behind the ears.
    let back_y = 154.8 + 1.8 * smooth01((ax - 3.0) / 3.2);
    let face_side = smooth01((p.z - 1.5) / 3.5);
    let y_line = back_y + (front_y - back_y) * face_side;
    (p.y - y_line, face_side)
}

/// Scalp weight (0 bare skin .. 1 full hair) at a mean-mesh point (cm).
#[must_use]
pub fn scalp_weight(p: Vec3) -> f32 {
    let ax = p.x.abs();
    let (above, front) = above_hairline(p);
    // The front fills in quickly behind the first hairs; the nape fades out.
    let mut w = smooth01(above / (1.3 - 0.2 * front));
    // Never on the ears.
    let ear = smooth01((ax - 8.1) / 0.3)
        * smooth01((p.y - 156.3) / 0.5)
        * smooth01((166.8 - p.y) / 0.5)
        * smooth01((p.z + 0.2) / 0.6)
        * smooth01((6.2 - p.z) / 0.6);
    w *= 1.0 - ear;
    // Never on the face itself.
    if p.y < 166.0 && p.z > 7.5 {
        w *= smooth01((p.y - 160.0) / 2.0) * smooth01((ax - 5.5) / 1.0);
    }
    w.clamp(0.0, 1.0)
}

/// Hairs per area at a mean-mesh point (cm), 1 on the crown. Hair combed back
/// from the forehead and temples has no hair in front to lie over it, so those
/// first centimetres need more of their own to hide the skin.
fn hair_density(p: Vec3) -> f32 {
    let (above, front) = above_hairline(p);
    scalp_weight(p).sqrt() * (1.0 + FRONT_FILL * front * (1.0 - smooth01((above - 1.5) / 2.5)))
}

/// Extra hairs at the front hairline, as a share of the crown's density.
const FRONT_FILL: f32 = 2.0;

/// How far from the skin (metres) the head stops casting its shadow on hair:
/// less, and hair lying on the scalp goes dark along the part and temples.
pub const HAIR_BIAS: f32 = 0.007;

/// Extra hairs right at a part, as a share of the crown's density.
const PART_FILL: f32 = 5.0;

/// Extra long hairs behind the crown, where the locks fall apart to both sides
/// and would leave holes between them.
const BACK_FILL: f32 = 1.5;

/// How much a root (mean-mesh cm) lies behind the crown, 0 .. 1.
fn behind_crown(q: Vec3) -> f32 {
    smooth01((q.y - 154.5) / 3.0) * smooth01((-1.0 - q.z) / 3.0) * (1.0 - smooth01((q.x.abs() - 5.0) / 2.0))
}

/// How close a root (mean-mesh cm) is to a part `x` cm to the side, 0 .. 1.
/// The part runs from the hairline to behind the crown.
fn along_part(q: Vec3, x: f32) -> f32 {
    (1.0 - smooth01((q.x - x).abs() / 1.3)) * smooth01((q.z + 7.5) / 2.0) * smooth01((q.y - 164.5) / 1.5)
}

/// What the scalp below one person's hair is painted with. Every renderer
/// that shows people has to use it: drawn strands never hide all of the skin,
/// and skin between them reads as going bald.
#[derive(Debug, Clone)]
pub struct HairPaint {
    style: HairStyle,
    cut: Option<CutPlan>,
    colour: Vec3,
    part: f32,
    seed: u32,
    edit: HairEdit,
    loss: HairLoss,
    ears: EarFlaps,
}

impl HairPaint {
    /// The paint that goes with the hair [`ScalpHair::grow`] makes of
    /// `params`. `rest_cm` is the mean head in centimetres.
    #[must_use]
    pub fn new(rest_cm: &[Vec3], params: &HairParams) -> Self {
        let grown = params.colour.lerp(Vec3::splat(0.42), 0.8 * params.grey);
        Self {
            style: params.style,
            cut: params.cut_plan(),
            colour: grown.lerp(grown_out(grown), 0.8 * params.dark_roots),
            part: params.part_line().map_or(params.part, |x| x / 3.5),
            edit: params.edit.clone(),
            seed: params.seed,
            loss: params.loss,
            ears: EarFlaps::new(rest_cm),
        }
    }

    /// The colour at a mean-mesh point (cm), and how much of the skin it
    /// hides (0 .. 1), in a picture whose pixels are `px` centimetres wide.
    /// Fades, shaved heads and a line that went back with the years show their
    /// skin, and ears stay bare.
    #[must_use]
    pub fn at(&self, q: Vec3, px: f32) -> (Vec3, f32) {
        if self.style == HairStyle::None || scalp_weight(q) <= 0.0 {
            return (self.colour, 0.0);
        }
        let own = self.edit.dyed(q, 0.0, self.colour);
        let paint = hair_under_hair(q, own, self.part, self.seed, px);
        let (colour, hidden) = match &self.cut {
            Some(cut) => cut.under(q, paint, own, self.seed, px),
            None if self.style == HairStyle::Buzz => (paint.0, (0.7 + 0.3 * smooth01(self.edit.length * 2.0)) * paint.1),
            None => (paint.0, paint.1 * self.edit.grows(q) * (0.3 + 0.7 * smooth01(self.edit.cut_at(q) / 1.5))),
        };
        (colour, hidden * (1.0 - self.ears.at(q)) * (1.0 - self.loss.bare(q)))
    }

    /// `skin` at a mean-mesh point (cm) with the paint on it, for renderers
    /// that colour the corners of a mesh.
    #[must_use]
    pub fn over(&self, q: Vec3, skin: Vec3) -> Vec3 {
        let (colour, own) = self.at(q, 0.5);
        if self.cut.as_ref().is_none_or(|c| c.hairline != Hairline::LinedUp) {
            return skin.lerp(colour, own);
        }
        // Nothing hangs over this line, and the corners lie half a centimetre apart:
        // taking all or nothing, they make teeth of it. Well inside it no scalp shows.
        let ways = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z];
        let around = (own + ways.iter().map(|d| self.at(q + *d * 0.6, 0.5).1).sum::<f32>()) / 7.0;
        let hidden = own + (around - own) * above_hairline(q).1 * (1.0 - smooth01((q.x.abs() - 5.5) / 1.5));
        skin.lerp(colour, hidden.max(0.93 * own * smooth01((own - 0.65) / 0.25)))
    }
}

/// The skin under a head of hair at `q` (mean-mesh cm): what to paint on it so
/// that it looks like more hair lying below the strands. Returns the colour
/// and how much of the skin it hides. `part` as in [`HairParams::part`], `px`
/// the size of a pixel in centimetres.
///
/// Fine hairs run the way the hair is combed, in lighter and darker shades of
/// `colour`; the edge breaks up into single hairs, and specks of scalp a
/// fraction of a millimetre wide are left between them, more along the part.
#[must_use]
pub fn hair_under_hair(q: Vec3, colour: Vec3, part: f32, seed: u32, px: f32) -> (Vec3, f32) {
    let w = scalp_weight(q);
    if w <= 0.0 {
        return (colour, 0.0);
    }
    // The way the hair lies: away from the part and back, down at the sides.
    let off = q.x - part * 3.5;
    let n = ((q - Vec3::new(0.0, 163.0, 2.0)) / Vec3::new(56.0, 144.0, 90.0)).normalize_or(Vec3::Y);
    let low = smooth01((168.0 - q.y) / 6.0);
    let comb = Vec3::new((off / 1.5).clamp(-1.0, 1.0) * (1.0 - 0.8 * low), -low, -0.8);
    let comb = (comb - n * comb.dot(n)).normalize_or(-Vec3::Z);
    // Noise drawn out along the hair.
    let fine = px.max(0.018);
    let streak = |cell: f32, salt: u32| -> f32 {
        let s: f32 = (-4..=4)
            .map(|k| value_noise((q + comb * (k as f32 * cell * 1.6)) / cell, seed ^ salt))
            .sum();
        (0.5 + s / 9.0 * 1.6).clamp(0.0, 1.0)
    };
    let hairs = streak(fine, 0x1A);
    let locks = streak(fine * 5.0, 0x2B);
    // Specks of scalp. Too small to see from afar, where they average out.
    let parting = (1.0 - smooth01(off.abs() / 0.5)) * smooth01((q.y - 167.0) / 2.0) * smooth01((q.z + 1.0) / 3.0);
    let near = (0.05 / px.max(0.05)).min(1.0);
    let speck = smooth01((0.12 + 0.18 * parting - hairs) / 0.1) * near;
    // The paint starts behind the first real hairs, one hair at a time.
    // Where a part meets the forehead nothing hangs over it, so there it
    // starts at once, or a pale notch is left.
    let mouth = 1.0 - smooth01((off.abs() - 0.5) / 1.2);
    let behind = ((above_hairline(q).0 - 0.4 + 0.3 * mouth) / (2.0 - 1.2 * mouth)).clamp(0.0, 1.0);
    let edge = w * smooth01((behind * 1.8 - 0.9 * (1.0 - hairs)) / 0.9);
    // Light hair lets light through, so what lies below it is brighter.
    let pale = smooth01((colour.max_element() - 0.08) / 0.4);
    let shade = (0.12 + 0.35 * hairs + 0.2 * locks) * (1.0 + 0.7 * pale);
    (colour * shade, edge * (1.0 - (0.08 + 0.08 * parting) * speck))
}

/// The ears of the mean head, which never grow hair. The flap stands off the
/// skull: per 5 mm (y, z) cell around the ear, the skull is the innermost
/// surface, and anything well outside it is ear.
#[derive(Debug, Clone)]
struct EarFlaps {
    skull: Vec<[f32; 2]>,
}

impl EarFlaps {
    fn new(rest_cm: &[Vec3]) -> Self {
        let mut skull = vec![[f32::MAX; 2]; 26 * 18];
        for &p in rest_cm {
            if let Some((cell, side)) = Self::cell(p) {
                skull[cell][side] = skull[cell][side].min(p.x.abs());
            }
        }
        Self { skull }
    }

    fn cell(p: Vec3) -> Option<(usize, usize)> {
        let near = p.x.abs() > 5.5 && p.y > 155.5 && p.y < 168.0 && p.z > -1.5 && p.z < 7.0;
        let (y, z) = (((p.y - 155.5) / 0.5) as usize, ((p.z + 1.5) / 0.5) as usize);
        near.then(|| (y.min(25) * 18 + z.min(17), usize::from(p.x > 0.0)))
    }

    /// How much a mean-mesh point (cm) belongs to an ear, 0 .. 1.
    fn at(&self, p: Vec3) -> f32 {
        Self::cell(p).map_or(0.0, |(cell, side)| smooth01((p.x.abs() - self.skull[cell][side] - 0.35) / 0.3))
    }
}

#[derive(Debug, Clone, Copy)]
struct Root {
    tri: u32,
    b: [f32; 3],
}

/// Hair roots on one head mesh (they follow any identity or expression).
#[derive(Debug, Clone)]
pub struct ScalpHair {
    roots: Vec<Root>,
    faces: Vec<[u32; 3]>,
    head_n: usize,
    rest_cm: Vec<Vec3>,
}

impl ScalpHair {
    /// Scatters `count` roots over the scalp. `rest_cm` is the mean head in
    /// centimetres; `faces` index it (faces touching vertices past `rest_cm`
    /// are ignored).
    #[must_use]
    pub fn new(rest_cm: &[Vec3], faces: &[[u32; 3]], count: usize, seed: u32) -> Self {
        let n = rest_cm.len();
        let ears = EarFlaps::new(rest_cm);
        let ear_at = |p: Vec3| ears.at(p);
        let mut tris = Vec::new();
        let mut cdf = Vec::new();
        let mut acc = 0.0_f32;
        for (ti, f) in faces.iter().enumerate() {
            if f.iter().any(|&i| i as usize >= n) {
                continue;
            }
            let [a, b, c] = f.map(|i| rest_cm[i as usize]);
            let w = scalp_weight((a + b + c) / 3.0)
                .max(scalp_weight(a))
                .max(scalp_weight(b))
                .max(scalp_weight(c))
                * (1.0 - ear_at(a).max(ear_at(b)).max(ear_at(c)));
            if w <= 0.01 {
                continue;
            }
                        acc += 0.5 * (b - a).cross(c - a).length();
            tris.push(ti as u32);
            cdf.push(acc);
        }
        let mut roots = Vec::with_capacity(count);
        if acc > 0.0 {
            // Most tries on the crown are turned down to leave the front denser.
            for k in 0..(count * 4) as u32 {
                if roots.len() == count {
                    break;
                }
                let r = rand01(seed, k * 3) * acc;
                let i = cdf.partition_point(|&c| c < r).min(tris.len() - 1);
                let (mut u, mut v) = (rand01(seed, k * 3 + 1), rand01(seed, k * 3 + 2));
                if u + v > 1.0 {
                    u = 1.0 - u;
                    v = 1.0 - v;
                }
                // Thin the hairline out softly (single hairs at the edge).
                let f = faces[tris[i] as usize];
                let p = rest_cm[f[0] as usize] * (1.0 - u - v)
                    + rest_cm[f[1] as usize] * u
                    + rest_cm[f[2] as usize] * v;
                if rand01(seed ^ 0x51, k) * (1.0 + FRONT_FILL) > hair_density(p) * (1.0 - ear_at(p)) {
                    continue;
                }
                roots.push(Root {
                    tri: tris[i],
                    b: [1.0 - u - v, u, v],
                });
            }
        }
        Self {
            roots,
            faces: faces.to_vec(),
            head_n: n,
            rest_cm: rest_cm.to_vec(),
        }
    }

    /// Per head vertex, 0 bare skin .. 1 under full hair: tint the skin under
    /// the hair with this. Ears stay bare.
    #[must_use]
    pub fn cover(&self) -> Vec<f32> {
        let ears = EarFlaps::new(&self.rest_cm);
        self.rest_cm
            .iter()
            .map(|&p| scalp_weight(p) * (1.0 - ears.at(p)))
            .collect()
    }

    /// What to paint on the skin below the hair of `params`.
    #[must_use]
    pub fn paint(&self, params: &HairParams) -> HairPaint {
        HairPaint::new(&self.rest_cm, params)
    }

    /// Number of roots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.roots.len()
    }

    /// True with no roots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }

    /// Grows the groom on evaluated head positions/normals (metres, feet on
    /// y = 0; the first `rest_cm.len()` entries are the head). `height_m` is
    /// the body height (sets lengths and the shoulder line).
    #[must_use]
    pub fn grow(
        &self,
        pos: &[Vec3],
        nrm: &[Vec3],
        params: &HairParams,
        height_m: f32,
    ) -> Vec<GrownStrand> {
        if params.style == HairStyle::None || self.roots.is_empty() {
            return Vec::new();
        }
        let mut col = Collider::fit(&self.rest_cm, pos, self.head_n, height_m);
        let style = StyleSpec::of(params, height_m);
        let plan = params.cut_plan();
        // A fringe lies on the forehead too.
        for (r, p) in self.rest_cm.iter().zip(pos) {
            if plan.is_some() && r.y > 163.8 && r.z > 2.0 {
                col.touch(*p);
            }
        }
        let mut rng_i = 0u32;
        let mut rnd = |s: u32| {
            rng_i = rng_i.wrapping_add(1);
            rand01(params.seed ^ s, rng_i)
        };
        let n_strands = ((params.strands as f32 * (0.7 * params.edit.thickness).exp2()) as usize).min(self.roots.len());
        let root_at = |r: &Root| -> (Vec3, Vec3, Vec3) {
            let f = self.faces[r.tri as usize];
            let p = pos[f[0] as usize] * r.b[0]
                + pos[f[1] as usize] * r.b[1]
                + pos[f[2] as usize] * r.b[2];
            let n = (nrm[f[0] as usize] * r.b[0]
                + nrm[f[1] as usize] * r.b[1]
                + nrm[f[2] as usize] * r.b[2])
                .normalize_or(Vec3::Y);
            let rc = self.rest_cm[f[0] as usize] * r.b[0]
                + self.rest_cm[f[1] as usize] * r.b[1]
                + self.rest_cm[f[2] as usize] * r.b[2];
            (p, n, rc)
        };
        // Hair lies on this person's own skull, not on a round one.
        for r in &self.roots {
            col.touch(root_at(r).0);
        }
        // And over their own neck, shoulders and back.
        for f in &self.faces {
            if f.iter().all(|&i| (i as usize) < pos.len()) {
                col.touch_body(f.map(|i| pos[i as usize]));
            }
        }
        // Guides: every k-th root.
        // A head with few hairs still needs a lock every centimetre or so.
        let n_guides = (n_strands / style.per_clump).clamp(if plan.is_some() { 400 } else { 32 }, if plan.is_some() { 6000 } else { 3000 });
        let step_g = (n_strands / n_guides).max(1);
        let guide = |gi: usize| -> (Vec3, Vec<Vec3>, Vec3, u32) {
            let (p, n, rc) = root_at(&self.roots[gi]);
            let pts = match &plan {
                Some(plan) => cut_guide(plan, p, n, rc, &col, params.seed, height_m, gi as u32),
                None => grow_guide(p, n, rc, &col, &style, params, height_m, gi as u32),
            };
            (p, pts, rc, gi as u32)
        };
        let ids: Vec<usize> = (0..n_strands).step_by(step_g).collect();
        let share = ids.len().div_ceil(std::thread::available_parallelism().map_or(4, usize::from)).max(1);
        let guides: Vec<_> = std::thread::scope(|sc| {
            let guide = &guide;
            let parts: Vec<_> = ids.chunks(share).map(|c| sc.spawn(move || c.iter().map(|&i| guide(i)).collect::<Vec<_>>())).collect();
            parts.into_iter().flat_map(|p| p.join().expect("hair grows")).collect()
        });
        // Nearest guide by a coarse grid over root positions.
        let cell = 0.012_f32;
        let key = |p: Vec3| {
            (
                (p.x / cell).floor() as i32,
                (p.y / cell).floor() as i32,
                (p.z / cell).floor() as i32,
            )
        };
        let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<usize>> =
            std::collections::HashMap::new();
        for (i, g) in guides.iter().enumerate() {
            grid.entry(key(g.0)).or_default().push(i);
        }
        let side = |rc: Vec3| plan.as_ref().map_or(0.0, |c| c.side(rc));
        let nearest = |p: Vec3, rc: Vec3| -> usize {
            let k = key(p);
            let mut best = (f32::MAX, 0usize);
            // Never a guide from across the part.
            let far = |i: usize| {
                let across = side(rc) * side(guides[i].2) < 0.0;
                (guides[i].0 - p).length_squared() + if across { 1.0 } else { 0.0 }
            };
            for r in 1..=3 {
                for dx in -r..=r {
                    for dy in -r..=r {
                        for dz in -r..=r {
                            for &i in grid
                                .get(&(k.0 + dx, k.1 + dy, k.2 + dz))
                                .into_iter()
                                .flatten()
                            {
                                let d = far(i);
                                if d < best.0 {
                                    best = (d, i);
                                }
                            }
                        }
                    }
                }
                if best.0 < 1.0 {
                    return best.1;
                }
            }
            // Nothing close on this side: look at them all.
            (0..guides.len()).min_by(|&a, &b| far(a).total_cmp(&far(b))).unwrap_or(best.1)
        };
        // Hair is combed away from a part on both sides, so nothing lies over
        // the first centimetre: that skin needs many more hairs of its own.
        let part = params.part_line();
        let long = |q: Vec3| plan.as_ref().map_or(style.gravity > 0.5, |c| c.gather.is_none() && c.stroke_at(q).length > 12.0);
        let mut all: Vec<(usize, u32)> = (0..n_strands).map(|i| (i, 0)).collect();
        for i in 0..n_strands {
            let q = root_at(&self.roots[i]).2;
            let more = PART_FILL * part.map_or(0.0, |x| along_part(q, x)) + if long(q) { BACK_FILL * behind_crown(q) } else { 0.0 };
            let more = (more + rand01(params.seed ^ 0xF1, i as u32)) as u32;
            all.extend((1..=more).map(|copy| (i, copy)));
        }
        let mut out = Vec::with_capacity(all.len());
        for (si, copy) in all {
            let (mut p, n, mut rc) = root_at(&self.roots[si]);
            if copy > 0 {
                let luck = |s: u32| rand01(params.seed ^ s ^ (copy * 0x101), si as u32) - 0.5;
                let aside = Vec3::new(luck(0xF2), luck(0xF3), luck(0xF4)) * 0.5;
                let aside = aside - n * aside.dot(n);
                rc += aside;
                p += aside * (0.01 * height_m / 1.726);
            }
            if rand01(params.seed ^ 0x9E, si as u32) >= plan.as_ref().map_or_else(|| params.edit.grows(rc), |c| c.grows(rc)) {
                continue;
            }
            if params.loss != HairLoss::default() && rand01(params.seed ^ 0xA6E, si as u32) < params.loss.at(rc) {
                continue;
            }
            let (gp, gpts, grc, gid) = &guides[nearest(p, rc)];
            let off = p - *gp;
            let m = gpts.len();
            let len_f = 1.0 - style.length_jitter * rnd(11);
            let own = plan.as_ref().map_or(f32::MAX, |c| c.stroke_at(rc).length);
            // In a drawn cut every hair has the length of its own spot.
            let keep = match &plan {
                Some(c) if c.gather.is_none() => {
                    let own = own / c.stroke_at(*grc).length.max(1e-3);
                    ((m as f32 - 1.0) * len_f * own.min(1.0)).max(0.05)
                }
                _ => ((m as f32 - 1.0) * len_f).max(1.0),
            };
            // Short hair doesn't hold together in locks.
            // Every third hair keeps out of the locks: it covers the
            // skin between them, as the lower layers of a real head do.
            let loose = if style.gravity > 0.5 && rand01(params.seed ^ 0xF5, (si as u32) ^ (copy << 24)) < 0.4 { 0.25 } else { 1.0 };
            let clump = loose * style.clump * (0.75 + 0.5 * rnd(12)) * smooth01((own - 0.8) / 2.0);
            let phase = rnd(13) * 6.283;
            let frizz_dir =
                Vec3::new(rnd(14) - 0.5, rnd(15) - 0.5, rnd(16) - 0.5).normalize_or(Vec3::X);
            let frizz_dir2 = n.cross(frizz_dir).normalize_or(Vec3::Z);
            let mut pts = Vec::with_capacity(m);
            let k = 0.01 * height_m / 1.726;
            let (lock, wind) = (lock_luck(params.seed, *gid), [rnd(22), rnd(23)]);
            let mut gone = 0.0;
            for (j, g) in gpts.iter().enumerate() {
                let fj = j as f32;
                if fj > keep + 1.0 {
                    break;
                }
                let t = fj / (m - 1).max(1) as f32;
                let pull = 1.0 - clump * smooth01(t * 1.6);
                let fr = style.frizz * t * (phase + t * 23.0).sin();
                let fr2 = style.frizz * t * (phase * 1.7 + t * 31.0).cos();
                let mut q = *g + off * pull + frizz_dir * fr + frizz_dir2 * fr2;
                if j == 0 {
                    q = p;
                } else if let Some(c) = &plan {
                    let along = gpts[(j + 1).min(m - 1)] - gpts[j - 1];
                    gone += (*g - gpts[j - 1]).length() / k;
                    q += c.wave(*grc, n, along.normalize_or(Vec3::NEG_Y), gone, params.seed, lock, wind) * k;
                }
                pts.push(if own < SHORT_HAIR { q } else { col.push_out(q, 0.0012) });
            }
            // Fractional tip.
            if pts.len() > 2 {
                let fl = keep - (pts.len() - 2) as f32;
                let k = pts.len() - 1;
                if fl < 1.0 {
                    pts[k] = pts[k - 1].lerp(pts[k], fl.max(0.05));
                }
            }
            if keep < 1.0 && pts.len() == 2 {
                pts[1] = pts[0].lerp(pts[1], keep);
            }
            if let Some(cut) = style.cut_y {
                trim_below(&mut pts, cut + 0.012 * (rnd(17) - 0.5));
            }
            let cut = params.edit.cut_at(rc);
            if cut < f32::MAX {
                trim_to(&mut pts, cut * k * (0.985 + 0.03 * rnd(24)));
            }
            if pts.len() < 2 {
                continue;
            }
            let shade = 0.82 + 0.36 * rnd(18);
            let colour = if rnd(19) < params.grey {
                Vec3::new(0.55, 0.53, 0.5) * (0.8 + 0.3 * rnd(20))
            } else {
                params.colour * shade
            };
            let long = if params.edit.ends == 0.0 { 0.0 } else { pts.windows(2).map(|p| p[0].distance(p[1])).sum() };
            out.push(GrownStrand {
                strand: HairStrand {
                    points: pts,
                    root_width: style.width * (1.0 - 0.45 * params.loss.fine),
                    tip_width: style.width * 0.3 * (1.0 - 0.45 * params.loss.fine),
                },
                colour,
                dark_roots: params.dark_roots * (0.7 + 0.3 * rnd(21)),
                ends: (params.edit.ends_of(colour), long),
                root: rc,
                dyes: params.edit.dyes(rc).into_iter().map(|d| Dye { colour: d.colour * shade, ..d }).collect(),
                cm: k,
            });
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
struct StyleSpec {
    length: f32,
    /// Extra length factor on top of the head (short cuts).
    top_extra: f32,
    gravity: f32,
    lift: f32,
    stiffness: f32,
    volume: f32,
    wave_amp: f32,
    wave_len: f32,
    clump: f32,
    per_clump: usize,
    frizz: f32,
    length_jitter: f32,
    cut_y: Option<f32>,
    width: f32,
    swept_back: f32,
    helix: f32,
}

impl StyleSpec {
    fn of(p: &HairParams, h: f32) -> Self {
        let (k, e) = (h / 1.726, &p.edit);
        let mut s = Self::drawn(p.style, h);
        if e.is_none() {
            return s;
        }
        s.width *= (0.5 * e.thickness).exp2();
        if let Some(c) = p.cut_plan() {
            return Self { length_jitter: c.uneven, clump: c.clump, frizz: c.frizz * 0.01 * k, ..s };
        }
        s.volume = between(s.volume, 0.0, s.volume * 2.0 + 0.008, e.volume);
        let [r, turn, spiral] = e.curled([s.wave_amp * 100.0 / k, s.wave_len * 100.0 / k, s.helix]);
        (s.wave_amp, s.wave_len, s.helix) = (r * 0.01 * k, turn * 0.01 * k, spiral);
        s.clump = between(s.clump, 0.0, 0.92, e.locks);
        s.frizz = between(s.frizz, 0.0, s.frizz + 0.003, e.frizz + 0.5 * e.mess.max(0.0));
        s.length_jitter = between(s.length_jitter, 0.0, s.length_jitter + 0.45, e.layers);
        s.cut_y = s.cut_y.map(|y| 0.98 * h - (0.98 * h - y) * (1.6 * e.length).exp2());
        s
    }

    fn drawn(s: HairStyle, h: f32) -> Self {
        let k = h / 1.726;
        let base = Self {
            length: 0.45 * k,
            top_extra: 0.0,
            gravity: 1.0,
            lift: 0.45,
            stiffness: 0.4,
            volume: 0.02,
            wave_amp: 0.0,
            wave_len: 0.06,
            clump: 0.4,
            per_clump: 20,
            frizz: 0.0012,
            length_jitter: 0.12,
            cut_y: None,
            width: 0.00007,
            swept_back: 0.35,
            helix: 0.0,
        };
        match s {
            HairStyle::None | HairStyle::Long => Self {
                cut_y: Some(0.70 * h),
                ..base
            },
            HairStyle::LongWavy => Self {
                cut_y: Some(0.70 * h),
                wave_amp: 0.012 * k,
                wave_len: 0.11 * k,
                clump: 0.6,
                per_clump: 40,
                frizz: 0.0005,
                volume: 0.016,
                ..base
            },
            HairStyle::Bob => Self {
                length: 0.26 * k,
                cut_y: Some(0.874 * h),
                length_jitter: 0.03,
                clump: 0.5,
                ..base
            },
            HairStyle::Short => Self {
                length: 0.036 * k,
                top_extra: 1.3,
                gravity: 0.08,
                lift: 0.55,
                stiffness: 0.5,
                volume: 0.008,
                clump: 0.3,
                per_clump: 16,
                frizz: 0.0006,
                length_jitter: 0.25,
                width: 0.000075,
                swept_back: 0.9,
                ..base
            },
            HairStyle::Buzz => Self {
                length: 0.007 * k,
                gravity: 0.0,
                lift: 0.5,
                stiffness: 0.9,
                volume: 0.0005,
                clump: 0.1,
                per_clump: 8,
                frizz: 0.0002,
                length_jitter: 0.3,
                swept_back: 0.8,
                ..base
            },
            HairStyle::Cut(c) => {
                let p = c.plan();
                Self {
                    length_jitter: p.uneven,
                    clump: p.clump,
                    per_clump: p.per_lock,
                    frizz: p.frizz * 0.01 * k,
                    cut_y: None,
                    ..base
                }
            }
            HairStyle::Coily => Self {
                length: 0.09 * k,
                gravity: 0.03,
                lift: 3.0,
                stiffness: 0.5,
                volume: 0.05,
                wave_amp: 0.004,
                wave_len: 0.006,
                clump: 0.3,
                per_clump: 6,
                frizz: 0.0025,
                length_jitter: 0.2,
                width: 0.00008,
                swept_back: 0.1,
                helix: 1.0,
                ..base
            },
        }
    }
}

/// Three random numbers for one guide and the lock around it.
fn lock_luck(seed: u32, id: u32) -> [f32; 3] {
    [31, 41, 77].map(|s| rand01(seed ^ s, id))
}

/// Hair shorter than this (cm) stands on its root and can't reach anything.
const SHORT_HAIR: f32 = 2.6;

/// A guide of a drawn cut, on this person's head and size.
#[allow(clippy::too_many_arguments)]
fn cut_guide(plan: &CutPlan, root: Vec3, n: Vec3, rc: Vec3, col: &Collider, seed: u32, h: f32, id: u32) -> Vec<Vec3> {
    let k = 0.01 * h / 1.726;
    let luck = lock_luck(seed, id);
    // The plan works in centimetres of the mean head, about this root.
    let out = |p: Vec3| root + (p - rc) * k;
    // Short hair only has the skin at its own root to stay clear of.
    let short = plan.stroke_at(rc).length < SHORT_HAIR;
    let slide = |p: Vec3, off: f32| {
        if short {
            p + n * (0.05 - (p - rc).dot(n)).max(0.0)
        } else {
            (col.push_out(out(p), off * k) - root) / k + rc
        }
    };
    let mut pts: Vec<Vec3> = plan.guide(rc, n, seed, luck, slide).into_iter().map(out).collect();
    drape(&mut pts, col.shoulder_y + 9.0 * k);
    // The fringe has its own length.
    if let Some(level) = plan.level.filter(|_| plan.stroke_at(rc).length > 20.0 * plan.edit.longer(rc).min(1.0)) {
        trim_below(&mut pts, col.centre.y + (level - 163.0) * k);
    }
    pts
}

#[allow(clippy::too_many_arguments)]
fn grow_guide(
    root: Vec3,
    n: Vec3,
    rc: Vec3,
    col: &Collider,
    st: &StyleSpec,
    hp: &HairParams,
    h: f32,
    id: u32,
) -> Vec<Vec3> {
    let k = h / 1.726;
    // Short cuts: longer on top and at the front, short at the sides and nape.
    let top = smooth01((rc.y - 166.0) / 4.0) * smooth01((6.5 - rc.x.abs()) / 2.0);
    let len = (hp.edit.longer(rc) * st.length).clamp(0.002, 0.9) * (1.0 + st.top_extra * top) * (0.92 + 0.16 * rand01(hp.seed ^ 77, id));
    let segs = if hp.edit.curl > 0.0 && st.wave_amp > 0.0 {
        ((len / (st.wave_len / 9.0)).ceil() as usize).clamp(5, 200)
    } else {
        ((len / (0.009 * k)).ceil() as usize).clamp(5, 48)
    };
    let step = len / segs as f32;
    // Comb direction: away from the part, back from the forehead.
    // Hairs near the part fall either way, so no bare line opens along it.
    let mixed = (rand01(hp.seed ^ 23, id) - 0.5) * 0.024 * k;
    let part_x = col.centre.x + hp.parted() * 0.035 * k + mixed;
    let side = if (root.x - part_x).abs() < 0.002 {
        if rand01(hp.seed ^ 9, id) < 0.5 {
            -1.0
        } else {
            1.0
        }
    } else {
        (root.x - part_x).signum()
    };
    let front = smooth01((rc.z - 4.0) / 6.0);
    // Hair falls to either side of a part gradually, not in two walls. Cropped
    // and coily cuts have no combed part at all.
    let parted = if st.gravity > 0.5 { 1.0 } else { 0.35 };
    let away = 0.25 + 0.75 * smooth01((root.x - part_x).abs() / (0.03 * k));
    let mut comb = Vec3::new(
        side * parted * away * (1.0 - 0.5 * st.swept_back) * (1.0 + 0.5 * front * parted),
        0.0,
        -(0.3 + st.swept_back * (0.4 + front)),
    );
    comb.y += 0.25 * front * st.swept_back;
    // The part ends at the crown: behind it the hair falls straight down and
    // closes over the neck instead of splitting to both sides.
    let behind = smooth01((1.0 - rc.z) / 5.0) * parted;
    comb.x *= 1.0 - 0.9 * behind;
    comb.y -= behind;
    // Low on the sides and nape the hair lies down and back; long hair is
    // tucked back from the temples rather than hanging over the cheeks.
    let low = smooth01((165.5 - rc.y) / 3.0);
    comb = comb
        .normalize_or(-Vec3::Z)
        .lerp(Vec3::new(0.0, -1.0, -0.35).normalize(), 0.8 * low);
    if st.gravity > 0.5 {
        let tuck = smooth01((rc.z - 0.5) / 3.0) * smooth01((rc.x.abs() - 3.5) / 2.0);
        comb.z -= 1.2 * tuck;
    }
    comb = hp.edit.combed(rc, comb);
    comb -= n * comb.dot(n);
    let comb = comb.normalize_or(-Vec3::Z);
    // The short sides of a cut lie flatter than its top.
    let flat = if st.top_extra > 0.0 { 0.35 + 0.65 * top } else { 1.0 };
    // Beside a part long hair starts out nearly flat, or the scalp shows.
    let part_off = |p: Vec3| 1.0 - smooth01((p.x - part_x).abs() / (0.04 * k));
    let near = if st.gravity > 0.5 { part_off(root) * smooth01((rc.z + 7.0) / 4.0) * smooth01((rc.y - 166.0) / 3.0) } else { 0.0 };
    let flat = flat * (1.0 - 0.7 * near);
    let mut dir = (n * st.lift * flat + comb).normalize();
    let layer = rand01(hp.seed ^ 31, id);
    let offset = 0.0015 + st.volume * layer * if near > 0.0 { 1.0 } else { flat };
    let mut p = root;
    let mut pts = Vec::with_capacity(segs + 1);
    pts.push(p);
    // Wave frame.
    let wv = n.cross(comb).normalize_or(Vec3::X);
    // Neighbouring locks wave together (phase from the root position).
    let phase = rc.y * 0.9 + rc.x.abs() * 0.5 + rc.z * 0.3 + rand01(hp.seed ^ 41, id) * 1.2;
    let mut travelled = 0.0;
    let mut prev_wave = Vec3::ZERO;
    for i in 0..segs {
        let t = (i + 1) as f32 / segs as f32;
        // Surface normal under the hair (ellipsoid gradient), so the comb lies along it.
        let sn = col.normal(p);
        let mut cm = comb - sn * comb.dot(sn);
        if cm.length_squared() < 1e-6 {
            cm = -Vec3::Y - sn * (-sn.y);
        }
        let cm = cm.normalize_or(-Vec3::Y);
        // Long hair turns to lie along the head within a couple of centimetres.
        let settle = if st.gravity > 0.5 { 0.022 * k / len } else { 1.0 / 7.0 };
        let lift = n * (st.lift * flat * (-t / settle).exp());
        let g = -Vec3::Y * (st.gravity * smooth01(t * 2.5 + 0.2));
        let desired =
            (lift + cm * (1.0 - 0.8 * st.gravity * smooth01(t * 2.0)) + g).normalize_or(dir);
        dir = dir.lerp(desired, 1.0 - st.stiffness * 0.6).normalize();
        let mut q = p + dir * step;
        travelled += step;
        let mut wave = Vec3::ZERO;
        if st.wave_amp > 0.0 {
            let a = st.wave_amp * smooth01(t * 3.0);
            let ph = travelled / st.wave_len * 6.283 + phase;
            let side2 = dir.cross(sn).normalize_or(wv);
            wave = side2 * (a * ph.sin())
                + sn.cross(side2).normalize_or(wv) * (a * 0.35 * ph.cos()) * st.helix;
        }
        let dw = wave - prev_wave;
        q += dw;
        prev_wave = wave;
        q = col.push_out(q, offset * (0.4 + 0.6 * smooth01(t * 4.0)) * (1.0 - 0.7 * near * part_off(q)));
        dir = (q - p - dw).normalize_or(dir);
        p = q;
        pts.push(p);
    }
    drape(&mut pts, col.shoulder_y + 0.09 * k);
    pts
}

/// Cuts a hair off `long` metres from its root.
fn trim_to(pts: &mut Vec<Vec3>, long: f32) {
    let mut gone = 0.0;
    for i in 1..pts.len() {
        let step = pts[i].distance(pts[i - 1]);
        if gone + step >= long {
            pts[i] = pts[i - 1].lerp(pts[i], (long - gone) / step.max(1e-6));
            pts.truncate(i + 1);
            return;
        }
        gone += step;
    }
}

/// Below height `from`, lets hair slope out over the shoulders and back ahead
/// of reaching them, where otherwise it would drop straight and bend sharply.
fn drape(pts: &mut [Vec3], from: f32) {
    /// Metres back per metre down.
    const SLOPE: f32 = 0.9;
    for i in (0..pts.len().saturating_sub(1)).rev() {
        let below = pts[i + 1];
        let down = (pts[i].y - below.y).max(0.0);
        let ease = smooth01((from - pts[i].y) / 0.08);
        let z = pts[i].z.min(below.z + SLOPE * down);
        pts[i].z += (z - pts[i].z) * ease;
    }
    // Hair is springy: round the bends off over a few centimetres.
    for _ in 0..30 {
        for i in 1..pts.len().saturating_sub(1) {
            let ease = smooth01((from + 0.06 - pts[i].y) / 0.08);
            pts[i].z += (0.5 * (pts[i - 1].z + pts[i + 1].z) - pts[i].z) * ease;
        }
    }
}

fn trim_below(pts: &mut Vec<Vec3>, cut: f32) {
    if let Some(i) = pts.iter().position(|p| p.y < cut) {
        if i == 0 {
            pts.clear();
            return;
        }
        let (a, b) = (pts[i - 1], pts[i]);
        let t = ((a.y - cut) / (a.y - b.y).max(1e-6)).clamp(0.0, 1.0);
        pts.truncate(i);
        pts.push(a.lerp(b, t));
    }
}

/// Head ellipsoid + neck/shoulder volume the hair slides over.
#[derive(Debug, Clone)]
struct Collider {
    centre: Vec3,
    radii: Vec3,
    shoulder_y: f32,
    torso: Vec3,
    torso_r: Vec3,
    /// Distance from `centre` to the scalp by direction, as a share of the
    /// ellipsoid's; 0 where no hair grows.
    skull: Vec<f32>,
    /// Back and front (z) of the neck and upper body by width and height;
    /// back > front where there is none.
    body: Vec<[f32; 2]>,
    /// Lowest corner of `body` (x, y).
    body_from: [f32; 2],
}

/// Cells of [`Collider::body`] across and up, and their size in metres.
const BODY: (usize, usize, f32) = (46, 42, 0.01);

/// Directions of [`Collider::skull`]: around and up.
const SKULL: (usize, usize) = (72, 36);

impl Collider {
    fn fit(rest_cm: &[Vec3], pos: &[Vec3], head_n: usize, h: f32) -> Self {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let mut eye_y = (0.0, 0.0);
        for i in 0..head_n.min(pos.len()) {
            let r = rest_cm[i];
            if r.y > 157.0
                && r.z < 9.5
                && !(r.x.abs() > 6.2 && r.y < 166.0 && r.z > -1.5 && r.z < 5.5)
            {
                lo = lo.min(pos[i]);
                hi = hi.max(pos[i]);
            }
            if (r.y - 163.0).abs() < 0.4 {
                eye_y.0 += pos[i].y;
                eye_y.1 += 1.0;
            }
        }
        let cy = if eye_y.1 > 0.0 {
            eye_y.0 / eye_y.1
        } else {
            0.945 * h
        };
        let centre = Vec3::new(0.5 * (lo.x + hi.x), cy, 0.5 * (lo.z + hi.z));
        let radii = Vec3::new(
            0.5 * (hi.x - lo.x) * 0.98,
            (hi.y - cy) * 0.99,
            0.5 * (hi.z - lo.z) * 0.97,
        );
        let shoulder_y = 0.83 * h;
        Self {
            centre,
            radii,
            shoulder_y,
            torso: Vec3::new(centre.x, shoulder_y - 0.2 * h, centre.z - 0.01),
            torso_r: Vec3::new(0.115 * h, 0.21 * h, 0.072 * h),
            skull: vec![0.0; SKULL.0 * SKULL.1],
            body: vec![[f32::MAX, f32::MIN]; BODY.0 * BODY.1],
            body_from: [centre.x - 0.5 * BODY.0 as f32 * BODY.2, 0.875 * h - BODY.1 as f32 * BODY.2],
        }
    }

    /// Where a direction from the centre (in ellipsoid units) falls in `skull`.
    fn skull_at(q: Vec3) -> (f32, f32) {
        let around = q.x.atan2(q.z) / std::f32::consts::TAU + 0.5;
        let up = (q.y / q.length()).clamp(-1.0, 1.0).asin() / std::f32::consts::PI + 0.5;
        (around * SKULL.0 as f32 - 0.5, up * SKULL.1 as f32 - 0.5)
    }

    /// Notes a point of the scalp.
    fn touch(&mut self, p: Vec3) {
        let q = (p - self.centre) / self.radii;
        let (u, v) = Self::skull_at(q);
        let i = (u.round() as i32).rem_euclid(SKULL.0 as i32) as usize;
        let j = (v.round() as usize).min(SKULL.1 - 1);
        let c = &mut self.skull[j * SKULL.0 + i];
        *c = c.max(q.length());
    }

    /// Notes a triangle of the body.
    fn touch_body(&mut self, [a, b, c]: [Vec3; 3]) {
        const N: i32 = 5;
        for i in 0..=N {
            for j in 0..=N - i {
                let (u, v) = (i as f32 / N as f32, j as f32 / N as f32);
                let p = a + (b - a) * u + (c - a) * v;
                let x = ((p.x - self.body_from[0]) / BODY.2).floor();
                let y = ((p.y - self.body_from[1]) / BODY.2).floor();
                if x >= 0.0 && y >= 0.0 && x < BODY.0 as f32 && y < BODY.1 as f32 {
                    let cell = &mut self.body[y as usize * BODY.0 + x as usize];
                    *cell = [cell[0].min(p.z), cell[1].max(p.z)];
                }
            }
        }
    }

    /// Moves a point out of the body, to the back or the front.
    fn push_body(&self, p: Vec3, offset: f32) -> Vec3 {
        let u = (p.x - self.body_from[0]) / BODY.2 - 0.5;
        let v = (p.y - self.body_from[1]) / BODY.2 - 0.5;
        if u < 0.0 || v < 0.0 || u >= (BODY.0 - 1) as f32 || v >= (BODY.1 - 1) as f32 {
            return p;
        }
        let (fu, fv) = (u.fract(), v.fract());
        // Cells beside the body count for nothing, so it ends without a step.
        let (mut back, mut front, mut all) = (0.0, 0.0, 0.0);
        for (di, dj, w) in [(0, 0, (1.0 - fu) * (1.0 - fv)), (1, 0, fu * (1.0 - fv)), (0, 1, (1.0 - fu) * fv), (1, 1, fu * fv)] {
            let [b, f] = self.body[(v as usize + dj) * BODY.0 + u as usize + di];
            if b <= f {
                back += w * b;
                front += w * f;
                all += w;
            }
        }
        if all < 0.05 {
            return p;
        }
        let (back, front) = (back / all - offset, front / all + offset);
        if p.z <= back || p.z >= front {
            return p;
        }
        let z = if p.z < self.centre.z + 0.06 { back } else { front };
        Vec3::new(p.x, p.y, z)
    }

    /// The scalp's distance in the direction `q`, as a share of the ellipsoid's.
    fn skull_share(&self, q: Vec3) -> f32 {
        let (u, v) = Self::skull_at(q);
        let (fu, fv) = (u - u.floor(), (v - v.floor()));
        let at = |di: i32, dj: i32| {
            let i = (u.floor() as i32 + di).rem_euclid(SKULL.0 as i32) as usize;
            let j = (v.floor() as i32 + dj).clamp(0, SKULL.1 as i32 - 1) as usize;
            let c = self.skull[j * SKULL.0 + i];
            if c > 0.0 { c } else { 1.0 }
        };
        let low = at(0, 0) * (1.0 - fu) + at(1, 0) * fu;
        let high = at(0, 1) * (1.0 - fu) + at(1, 1) * fu;
        low * (1.0 - fv) + high * fv
    }

    fn normal(&self, p: Vec3) -> Vec3 {
        if p.y < self.shoulder_y + 0.03 {
            let q = (p - self.torso) / (self.torso_r * self.torso_r);
            return q.normalize_or(Vec3::Y);
        }
        if p.y < self.centre.y - 0.4 * self.radii.y {
            return Vec3::new(p.x - self.centre.x, 0.0, p.z - self.centre.z).normalize_or(Vec3::Z);
        }
        ((p - self.centre) / (self.radii * self.radii)).normalize_or(Vec3::Y)
    }

    fn push_out(&self, p: Vec3, offset: f32) -> Vec3 {
        let share = self.skull_share((p - self.centre) / self.radii);
        let mut p = push_ellipsoid(p, self.centre, self.radii * share + Vec3::splat(offset));
        // Neck: a cylinder below the head down to the shoulders.
        if p.y < self.centre.y - 0.4 * self.radii.y && p.y > self.shoulder_y - 0.02 {
            let r = 0.06 * self.radii.x / 0.075 + offset;
            let d = Vec3::new(p.x - self.centre.x, 0.0, p.z - (self.centre.z - 0.01));
            let l = d.length();
            if l < r && l > 1e-5 {
                p += d / l * (r - l);
            }
        }
        // Shoulders and upper back.
        self.push_body(p, offset)
    }
}

fn push_ellipsoid(p: Vec3, c: Vec3, r: Vec3) -> Vec3 {
    let q = (p - c) / r;
    let l = q.length();
    if l >= 1.0 || l < 1e-6 {
        return p;
    }
    // Scale out along the ellipsoid's radial direction (good near the surface).
    c + (q / l) * r
}

/// Deep-opacity shadow map for hair: how much hair lies between a point and
/// a light (or the sky), from the first hair the light meets.
#[derive(Debug, Clone)]
pub struct HairOpacityMap {
    basis: Mat3,
    origin: Vec3,
    scale: f32,
    n: usize,
    first: Vec<f32>,
    last: Vec<f32>,
    alpha: Vec<f32>,
    /// Opacity added per hair crossing a texel.
    pub density: f32,
}

/// Hair takes at least this depth (metres) to shut the light out. Lying flat
/// beside a part it is thinner, and its roots stay as bright as its lengths.
const THIN_LAYER: f32 = 0.012;

impl HairOpacityMap {
    /// Builds a map looking from `toward_light` over a square of half-size
    /// `half` around `centre`. `density` is the opacity one hair adds to a
    /// texel (about hair width / texel size).
    #[must_use]
    pub fn build(
        strands: &[GrownStrand],
        toward_light: Vec3,
        centre: Vec3,
        half: f32,
        res: usize,
        density: f32,
    ) -> Self {
        let d = -toward_light.normalize_or(Vec3::Y);
        let up = if d.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
        let r = up.cross(d).normalize();
        let u = d.cross(r);
        let nn = res * res;
        let mut m = Self {
            basis: Mat3::from_cols(r, u, d),
            origin: centre,
            scale: res as f32 / (2.0 * half),
            n: res,
            first: vec![f32::INFINITY; nn],
            last: vec![f32::NEG_INFINITY; nn],
            alpha: vec![0.0; nn],
            density,
        };
        let mut count = vec![0.0_f32; nn];
        for s in strands {
            for w in s.strand.points.windows(2) {
                let (a, b) = (m.to_map(w[0]), m.to_map(w[1]));
                let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
                let k = (len.ceil() as usize).clamp(1, 64);
                for j in 0..k {
                    let f = (j as f32 + 0.5) / k as f32;
                    let (x, y, z) = (
                        a.0 + (b.0 - a.0) * f,
                        a.1 + (b.1 - a.1) * f,
                        a.2 + (b.2 - a.2) * f,
                    );
                    if x >= 0.0 && y >= 0.0 && (x as usize) < res && (y as usize) < res {
                        let i = y as usize * res + x as usize;
                        m.first[i] = m.first[i].min(z);
                        m.last[i] = m.last[i].max(z);
                        count[i] += (len / k as f32).min(1.0);
                    }
                }
            }
        }
        // Blur counts (5x5 box) and spread depths (3x3 min/max) so the shadow is soft.
        let rr = 2usize;
        for y in 0..res {
            for x in 0..res {
                let (mut c, mut tot) = (0.0, 0.0);
                for yy in y.saturating_sub(rr)..=(y + rr).min(res - 1) {
                    for xx in x.saturating_sub(rr)..=(x + rr).min(res - 1) {
                        c += count[yy * res + xx];
                        tot += 1.0;
                    }
                }
                m.alpha[y * res + x] = 1.0 - (-(c / tot) * density).exp();
            }
        }
        let (f0, l0) = (m.first.clone(), m.last.clone());
        for y in 1..res - 1 {
            for x in 1..res - 1 {
                let (mut f, mut l) = (f32::INFINITY, f32::NEG_INFINITY);
                for dy in 0..3 {
                    for dx in 0..3 {
                        let i = (y + dy - 1) * res + x + dx - 1;
                        f = f.min(f0[i]);
                        l = l.max(l0[i]);
                    }
                }
                m.first[y * res + x] = f;
                m.last[y * res + x] = l;
            }
        }
        m
    }

    fn to_map(&self, p: Vec3) -> (f32, f32, f32) {
        let v = self.basis.transpose() * (p - self.origin);
        (
            v.x * self.scale + self.n as f32 * 0.5,
            v.y * self.scale + self.n as f32 * 0.5,
            v.z,
        )
    }

    /// Light reaching `p` through the hair, 0 .. 1 (bilinear).
    #[must_use]
    pub fn transmittance(&self, p: Vec3) -> f32 {
        let (x, y, z) = self.to_map(p);
        let (x, y) = (x - 0.5, y - 0.5);
        if x < 0.0 || y < 0.0 || x as usize + 1 >= self.n || y as usize + 1 >= self.n {
            return 1.0;
        }
        let (xi, yi) = (x as usize, y as usize);
        let (fx, fy) = (x - xi as f32, y - yi as f32);
        let mut acc = 0.0;
        for (dx, dy, w) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let i = (yi + dy) * self.n + xi + dx;
            let a = self.alpha[i];
            let t = if a <= 0.0 || !self.first[i].is_finite() {
                1.0
            } else {
                let thick = (self.last[i] - self.first[i]).max(THIN_LAYER);
                let inside = ((z - self.first[i]) / thick).clamp(0.0, 1.0);
                1.0 - a * inside
            };
            acc += t * w;
        }
        acc
    }

    /// As [`Self::transmittance`], from a light as wide as a lamp or a window:
    /// `spread` is its radius over its distance. The farther a lock hangs from
    /// `p`, the softer its shadow; a single direction would draw every strand
    /// on the skin like a stain.
    #[must_use]
    pub fn soft_transmittance(&self, p: Vec3, spread: f32) -> f32 {
        const TAPS: usize = 40;
        let (x, y, z) = self.to_map(p);
        // A sunflower: even over the disc, and the same for every point.
        let tap = |i: usize, r: f32| {
            let r = r * ((i as f32 + 0.5) / TAPS as f32).sqrt();
            let a = i as f32 * 2.399_963;
            (x + r * a.cos(), y + r * a.sin())
        };
        // How far off the hair is that lies between here and the light.
        let reach = spread * 0.09 * self.scale;
        let (mut far, mut sum) = (0.0_f32, 0.0_f32);
        for i in 0..TAPS {
            let (tx, ty) = tap(i, reach);
            if tx < 0.0 || ty < 0.0 || tx as usize >= self.n || ty as usize >= self.n {
                continue;
            }
            let k = ty as usize * self.n + tx as usize;
            let (a, d) = (self.alpha[k], z - self.first[k]);
            if a > 0.0 && d.is_finite() && d > 0.0 {
                far += a * d;
                sum += a;
            }
        }
        if sum <= 0.0 {
            return 1.0;
        }
        let r = (spread * far / sum).clamp(0.004, spread * 0.09) * self.scale;
        let at = |(tx, ty): (f32, f32)| {
            let v = Vec3::new(
                (tx - self.n as f32 * 0.5) / self.scale,
                (ty - self.n as f32 * 0.5) / self.scale,
                z,
            );
            self.transmittance(self.origin + self.basis * v)
        };
        (0..TAPS).map(|i| at(tap(i, r))).sum::<f32>() / TAPS as f32
    }
}

/// Shades one hair point: tangent `t` (root to tip), view `v`, light `l`
/// (unit, toward the light) of colour `lc` reaching it with `lit`, fibre
/// colour `c`. A light Marschner model: R (white, shifted toward the root),
/// TRT (tinted, shifted toward the tip), TT (light through the hair from behind)
/// and a multiple-scattering diffuse.
#[must_use]
pub fn shade_hair(t: Vec3, v: Vec3, l: Vec3, lc: Vec3, lit: f32, c: Vec3) -> Vec3 {
    let si = t.dot(l).clamp(-1.0, 1.0);
    let so = t.dot(v).clamp(-1.0, 1.0);
    let th = 0.5 * (si.asin() + so.asin());
    let lobe = |alpha: f32, beta: f32| {
        (-((th - alpha) * (th - alpha)) / (2.0 * beta * beta)).exp() / (beta * 2.5066)
    };
    // Azimuth between light and view around the fibre.
    let lp = (l - t * si).normalize_or(Vec3::Y);
    let vp = (v - t * so).normalize_or(Vec3::Y);
    let cos_phi = lp.dot(vp).clamp(-1.0, 1.0);
    let cos_half = (0.5 * (1.0 + cos_phi)).max(0.0).sqrt();
    let cos_d = (1.0 - si * si).max(0.0).sqrt();
    // Absorption colour for paths through the fibre.
    let sigma = Vec3::new(
        -c.x.max(1e-3).ln(),
        -c.y.max(1e-3).ln(),
        -c.z.max(1e-3).ln(),
    ) * 0.5;
    let tt_col = Vec3::new(
        (-sigma.x * 2.0).exp(),
        (-sigma.y * 2.0).exp(),
        (-sigma.z * 2.0).exp(),
    );
    let trt_col = Vec3::new(
        (-sigma.x * 3.0).exp(),
        (-sigma.y * 3.0).exp(),
        (-sigma.z * 3.0).exp(),
    );
    let r = 0.014 * lobe(-0.06, 0.1) * cos_half;
    let trt = trt_col * (1.4 * lobe(0.09, 0.16) * (0.4 + 0.6 * cos_half));
    let tt = tt_col * (0.5 * lobe(0.03, 0.12) * (-(cos_phi + 1.0).powi(2) / 0.25).exp());
    let diffuse = c.powf(0.85) * (0.32 * cos_d);
    (Vec3::splat(r) + trt + tt + diffuse) * lc * lit * cos_d.max(0.25)
}

pub(crate) fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

pub(crate) fn rand01(seed: u32, i: u32) -> f32 {
    (hash(seed ^ hash(i.wrapping_mul(0x9e37_79b9))) >> 8) as f32 / (1u32 << 24) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalp_is_on_the_head_not_the_face() {
        assert!(scalp_weight(Vec3::new(0.0, 172.0, 2.0)) > 0.9);
        assert!(scalp_weight(Vec3::new(0.0, 160.0, -5.0)) > 0.9);
        assert!(scalp_weight(Vec3::new(0.0, 165.0, 13.2)) < 0.01);
        assert!(scalp_weight(Vec3::new(3.3, 162.2, 12.0)) < 0.01);
        assert!(scalp_weight(Vec3::new(0.0, 152.0, -4.0)) < 0.01);
    }

    #[test]
    fn the_front_hairline_is_denser_than_the_crown() {
        let crown = hair_density(Vec3::new(0.0, 175.0, 2.0));
        assert!((crown - 1.0).abs() < 0.01, "crown {crown}");
        // A centimetre behind the front line: middle and temple.
        for p in [Vec3::new(0.0, 168.1, 12.5), Vec3::new(5.0, 166.8, 10.0)] {
            assert!(hair_density(p) > 2.0, "{p}: {}", hair_density(p));
        }
        assert!(hair_density(Vec3::new(0.0, 165.0, 13.2)) < 0.01, "the forehead stays bare");
    }

    #[test]
    fn paint_under_the_hair_hides_the_scalp_and_not_the_forehead() {
        let black = Vec3::splat(0.02);
        let hidden = |p: Vec3| {
            let at = |k: i32| p + Vec3::new(k as f32 * 0.013, 0.0, 0.0);
            (0..64).map(|k| hair_under_hair(at(k), black, 0.3, 7, 0.02).1).sum::<f32>() / 64.0
        };
        assert!(hidden(Vec3::new(-4.0, 174.0, 0.0)) > 0.85, "crown");
        assert!(hidden(Vec3::new(0.0, 164.0, 13.2)) < 0.01, "forehead");
    }

    #[test]
    fn hair_drapes_without_a_ledge() {
        // Straight down, then 6 cm back at once, as on top of a shoulder.
        let at = |i: usize| Vec3::new(0.0, 1.5 - 0.01 * i as f32, if i < 20 { -0.05 } else { -0.11 });
        let mut pts: Vec<Vec3> = (0..30).map(at).collect();
        drape(&mut pts, 1.48);
        for w in pts[11..].windows(2) {
            assert!((w[0].z - w[1].z) <= 0.9 * 0.01 + 1e-5, "ledge at {}", w[0]);
        }
        assert_eq!(pts[0], at(0));
    }

    #[test]
    fn hair_slides_over_the_back() {
        let head = [Vec3::new(-7.0, 163.0, -7.0), Vec3::new(7.0, 163.0, 9.0), Vec3::new(0.0, 178.0, 1.0)];
        let mut col = Collider::fit(&head, &head.map(|p| p * 0.01), 3, 1.726);
        // A chest 20 cm deep.
        for z in [-0.1, 0.1] {
            col.touch_body([Vec3::new(-0.05, 1.35, z), Vec3::new(0.05, 1.35, z), Vec3::new(0.0, 1.45, z)]);
        }
        let inside = Vec3::new(0.0, 1.38, -0.05);
        assert!((col.push_body(inside, 0.01).z + 0.11).abs() < 1e-4);
        let clear = Vec3::new(0.0, 1.38, -0.2);
        assert_eq!(col.push_body(clear, 0.01), clear);
    }

    #[test]
    fn hair_is_lit_from_behind_and_front() {
        let t = Vec3::Y;
        let c = Vec3::new(0.3, 0.2, 0.1);
        let front = shade_hair(
            t,
            Vec3::Z,
            Vec3::new(0.0, 0.2, 1.0).normalize(),
            Vec3::ONE,
            1.0,
            c,
        );
        let back = shade_hair(t, Vec3::Z, Vec3::new(0.0, 0.0, -1.0), Vec3::ONE, 1.0, c);
        assert!(front.x > 0.0 && back.x > 0.0);
        assert!(front.x > front.z, "hair keeps its colour");
    }

    #[test]
    fn trim_cuts_at_height() {
        let mut p = vec![
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
        ];
        trim_below(&mut p, 0.25);
        assert_eq!(p.len(), 3);
        assert!((p[2].y - 0.25).abs() < 1e-6);
    }
}
