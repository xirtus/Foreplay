// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Photographs a Persona head: every ray of light is followed as it would go
//! in a real studio, on the processor.
//!
//! [`Scene::photograph`] takes the same scene as [`Scene::draw`] and differs in
//! how light behaves:
//! * it enters the skin, wanders below and leaves elsewhere, red furthest;
//! * every hair, lash and brow scatters it ([`fibre`]), and so does the fine
//!   down that covers a face;
//! * eyes mirror the room, the lids and the lashes in front of them;
//! * softboxes and reflectors have a size, and the lens has an aperture.
//!
//! It takes minutes, not milliseconds: for stills, and as the measure for the
//! game renderer.

mod clean;
mod fibre;
mod tree;

use std::cell::RefCell;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::sync::atomic::{AtomicUsize, Ordering};

use bevy_math::{Mat3, Vec2, Vec3};
use foreplay_eyes::{Eye, EyeLight, Surroundings};

use crate::EyeGlobe;
use crate::face_control::FaceControls;
use crate::makeup::Finish;
use crate::face_detail::{FaceLandmarks, RegionSample, SkinLook, detail_normal, skin_albedo, skin_cavity, skin_roughness};
use crate::face_space::{FaceRig, IrisColour};
use crate::mouth::MouthMaterial;
use crate::portrait::{Camera, Scene, Shot, knit};
use crate::skin_shading::{encode_srgb, eye_lid_distances, eye_surface_point, grown_eye};
use clean::{Dot, clean};
use fibre::Fibre;
use tree::{Bvh, Hit, Piece, Ray, Tri};

/// A glowing rectangle: a softbox, a window, a lit reflector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Softbox {
    /// Middle, from the head's middle (metres; x to the camera's right, y up,
    /// z toward the camera).
    pub at: Vec3,
    /// What it points at.
    pub toward: Vec3,
    /// Width and height (metres).
    pub size: [f32; 2],
    /// Radiance.
    pub light: Vec3,
}

/// Lights, room and lens of a photograph.
#[derive(Debug, Clone, PartialEq)]
pub struct Studio {
    pub lights: Vec<Softbox>,
    /// The dim room all round: from below, and from above.
    pub room: [Vec3; 2],
    /// What the camera sees behind the head: the middle, and the edges.
    pub backdrop: [Vec3; 2],
    /// Radius of the lens opening (metres); 0 is sharp everywhere.
    pub aperture: f32,
    pub exposure: f32,
    /// Rays per pixel.
    pub samples: u32,
    /// Fine hairs per square centimetre of face.
    pub down: f32,
    /// The part of the picture to take, left, top, right, bottom (0..1); the
    /// rest stays black.
    pub window: [f32; 4],
}

impl Studio {
    /// A large softbox high at the front left, a white board opposite and a
    /// narrow light from behind.
    #[must_use]
    pub fn portrait() -> Self {
        let c = |v: f32, warm: f32| Vec3::new(v * (1.0 + warm), v, v * (1.0 - warm));
        Self {
            lights: vec![
                Softbox { at: Vec3::new(-0.95, 0.75, 1.0), toward: Vec3::ZERO, size: [0.55, 0.7], light: c(22.0, 0.03) },
                Softbox { at: Vec3::new(1.3, 0.0, 0.7), toward: Vec3::ZERO, size: [1.1, 1.6], light: c(0.9, 0.0) },
                Softbox { at: Vec3::new(0.9, 0.7, -1.1), toward: Vec3::ZERO, size: [0.3, 1.1], light: c(4.0, -0.04) },
            ],
            room: [Vec3::new(0.05, 0.045, 0.04), Vec3::new(0.09, 0.09, 0.095)],
            backdrop: [Vec3::new(0.15, 0.155, 0.165), Vec3::new(0.035, 0.036, 0.04)],
            aperture: 0.006,
            exposure: 1.25,
            samples: 64,
            down: 35.0,
            window: [0.0, 0.0, 1.0, 1.0],
        }
    }
}

/// Small, fast random numbers.
struct Dice(u64);

impl Dice {
    fn new(seed: u64) -> Self {
        let mut d = Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03);
        d.f();
        d.f();
        d
    }
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 24) as f32
    }
}

fn frame(n: Vec3) -> (Vec3, Vec3) {
    let a = n.cross(if n.y.abs() > 0.9 { Vec3::X } else { Vec3::Y }).normalize();
    (a, n.cross(a))
}

fn cosine(n: Vec3, d: &mut Dice) -> Vec3 {
    let (r, a) = (d.f(), TAU * d.f());
    let (x, y) = frame(n);
    (x * (r.sqrt() * a.cos()) + y * (r.sqrt() * a.sin()) + n * (1.0 - r).sqrt()).normalize()
}

fn sphere(d: &mut Dice) -> Vec3 {
    let (z, a) = (2.0 * d.f() - 1.0, TAU * d.f());
    let s = (1.0 - z * z).sqrt();
    Vec3::new(s * a.cos(), s * a.sin(), z)
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

const F0: f32 = 0.028;
/// Depth of pores and fine lines against the game renderer's.
const RELIEF: f32 = 2.2;
/// Wrinkles against their measured depth: light that wanders under the skin
/// fills them in more here than it does in people.
const FOLD: f32 = 1.45;
/// Share of the broad and the tight shine of skin, and the tight one's
/// roughness against the broad one's.
const SHINE: [(f32, f32); 2] = [(0.75, 1.0), (0.25, 0.55)];

fn schlick(f0: f32, c: f32) -> f32 {
    f0 + (1.0 - f0) * (1.0 - c.clamp(0.0, 1.0)).powi(5)
}

/// GGX shine times the cosine, and the odds of drawing `l`.
fn shine(n: Vec3, v: Vec3, l: Vec3, rough: f32, f0: f32, lobes: &[(f32, f32)]) -> (f32, f32) {
    let (nl, nv) = (n.dot(l), n.dot(v).max(1e-3));
    if nl <= 0.0 {
        return (0.0, 0.0);
    }
    let h = (v + l).normalize_or(n);
    let (nh, vh) = (n.dot(h).max(0.0), v.dot(h).max(1e-4));
    let f = schlick(f0, vh);
    let (mut e, mut pdf) = (0.0, 0.0);
    for &(w, k) in lobes {
        let a2 = (rough * k).powi(4).max(1e-7);
        let d = a2 / (PI * (nh * nh * (a2 - 1.0) + 1.0).powi(2));
        let g = |c: f32| 2.0 * c / (c + (a2 + (1.0 - a2) * c * c).sqrt());
        e += w * d * f * g(nl) * g(nv) / (4.0 * nv);
        pdf += w * d * nh / (4.0 * vh);
    }
    (e, pdf)
}

fn draw_shine(n: Vec3, v: Vec3, rough: f32, lobes: &[(f32, f32)], d: &mut Dice) -> Vec3 {
    let mut u = d.f();
    let mut k = lobes[0].1;
    for &(w, r) in lobes {
        k = r;
        if u < w {
            break;
        }
        u -= w;
    }
    let a2 = (rough * k).powi(4).max(1e-7);
    let (u, a) = (d.f(), TAU * d.f());
    let c = ((1.0 - u) / (1.0 + (a2 - 1.0) * u)).sqrt();
    let s = (1.0 - c * c).max(0.0).sqrt();
    let (x, y) = frame(n);
    let h = x * (s * a.cos()) + y * (s * a.sin()) + n * c;
    (h * (2.0 * v.dot(h)) - v).normalize_or(n)
}

/// A corner of the finely split skin.
#[derive(Debug, Clone, Copy)]
struct Corner {
    p: Vec3,
    n: Vec3,
    rest: Vec3,
    region: [f32; 8],
    /// On the head, where [`Corner::rest`] is known.
    head: f32,
    cover: f32,
}

impl Corner {
    fn mix(c: [&Corner; 3], w: [f32; 3]) -> Self {
        let v = |f: fn(&Corner) -> Vec3| f(c[0]) * w[0] + f(c[1]) * w[1] + f(c[2]) * w[2];
        let s = |f: &dyn Fn(&Corner) -> f32| f(c[0]) * w[0] + f(c[1]) * w[1] + f(c[2]) * w[2];
        Self {
            p: v(|c| c.p),
            n: v(|c| c.n).normalize_or(c[0].n),
            rest: v(|c| c.rest),
            region: std::array::from_fn(|k| s(&|c| c.region[k])),
            head: s(&|c| c.head),
            cover: s(&|c| c.cover),
        }
    }

    /// Between two corners, on the curve that their normals ask for.
    fn between(a: &Corner, b: &Corner) -> Self {
        let mut m = Self::mix([a, b, b], [0.5, 0.5, 0.0]);
        let on = |c: &Corner| m.p - c.n * (m.p - c.p).dot(c.n);
        m.p = m.p.lerp(0.5 * (on(a) + on(b)), 0.75);
        m
    }

    fn region(&self) -> RegionSample {
        let [lips, lids, nose, cheeks, forehead, beard, ears, face] = self.region;
        RegionSample { lips, lids, nose, cheeks, forehead, beard, ears, face }
    }
}

/// Splits every triangle into four.
fn split(corners: &mut Vec<Corner>, tris: &[[u32; 3]]) -> Vec<[u32; 3]> {
    let mut mids: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 2);
    let mut out = Vec::with_capacity(tris.len() * 4);
    for &[a, b, c] in tris {
        let [ab, bc, ca] = [(a, b), (b, c), (c, a)].map(|(i, j)| {
            *mids.entry((i.min(j), i.max(j))).or_insert_with(|| {
                let m = Corner::between(&corners[i.min(j) as usize], &corners[i.max(j) as usize]);
                corners.push(m);
                corners.len() as u32 - 1
            })
        });
        out.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
    }
    out
}

/// The part of a triangle inside the top, as new triangles.
fn clip(t: [&Corner; 3], out: &mut Vec<[Corner; 3]>) {
    let inside = |c: &Corner| neckline(c.rest);
    let mut poly: Vec<Corner> = Vec::with_capacity(4);
    for k in 0..3 {
        let (a, b) = (t[k], t[(k + 1) % 3]);
        let (da, db) = (inside(a), inside(b));
        if da > 0.0 {
            poly.push(*a);
        }
        if (da > 0.0) != (db > 0.0) {
            let s = da / (da - db);
            poly.push(Corner::mix([a, b, b], [1.0 - s, s, 0.0]));
        }
    }
    for k in 1..poly.len().max(1) - 1 {
        out.push([poly[0], poly[k], poly[k + 1]]);
    }
}

/// How far (cm) a rest point is inside the edge of the top.
fn neckline(p: Vec3) -> f32 {
    let k = knit(p);
    // `knit` starts at 0.05 on the edge; its slope is one per 0.9 cm.
    if k > 0.05 { return k * 0.9; }
    let step = 0.05;
    (1..60).map(|i| i as f32 * step).find(|d| knit(p - Vec3::Y * *d) > 0.0).map_or(-3.0, |d| if k > 0.0 { 0.02 } else { -d })
}

/// Height of the stitches (mm) at a rest point.
fn stitches(p: Vec3) -> f32 {
    let (x, y) = (p.x / 0.11, p.y / 0.085);
    let col = x - x.round();
    // Each stitch is a V: two slanted loops side by side.
    let v = (y + 1.3 * col.abs()).fract().abs();
    let loops = (PI * v).sin().abs();
    (0.10 * loops + 0.12 * (1.0 - (2.0 * (col.abs() - 0.25).abs() * 2.0).powi(2))) * 1.0
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum What {
    Skin,
    Cloth,
    Mouth,
    Eye(u8),
    Hair,
}

/// Everything a ray can meet, with the head's middle at the origin.
struct World<'a> {
    studio: &'a Studio,
    corners: Vec<Corner>,
    tris: Vec<[u32; 3]>,
    skin: Bvh<Tri>,
    cloth: Vec<[Corner; 3]>,
    others: Bvh<Tri>,
    /// The eyeballs, apart: light at an eyeball must not meet its rough mesh.
    balls: Bvh<Tri>,
    ball_of: Vec<u8>,
    other_kind: Vec<(What, u32)>,
    mouth: Vec<(Vec3, Vec3)>,
    hair: Bvh<Piece>,
    pieces: Vec<Piece>,
    colours: Vec<Vec3>,
    /// This many pieces, from the first, are lashes and brows.
    short: usize,
    eyes: Vec<(EyeGlobe, std::sync::Arc<Eye>)>,
    look: SkinLook,
    marks: FaceLandmarks,
    creases: Option<&'a crate::aging::Creases>,
    /// From the rest pose to the head as it stands.
    turn: Mat3,
    top: Vec3,
    scalp: Option<&'a crate::scalp_hair::HairPaint>,
    lights: Vec<(Softbox, Vec3, Vec3, Vec3, f32)>,
    camera: Camera,
}

/// What a ray from the lens met, if that was skin.
#[derive(Debug, Clone, Copy, Default)]
struct First {
    /// Light gathered before the ray went into the skin.
    before: Option<Vec3>,
    /// The way the hair runs, if it was hair.
    hair: Option<Vec3>,
    /// Whether skin came first, also when its oil mirrored the ray away.
    oil: bool,
    /// It met an eyeball.
    eye: bool,
    colour: Vec3,
    facing: Vec3,
    place: Vec3,
}

/// How many times the rays of other places an eye gets.
const EYE_RAYS: u32 = 5;

/// Light on its way: how it got here decides what may still be added.
#[derive(Debug, Clone, Copy)]
struct Way {
    depth: u32,
    /// Odds with which this direction was drawn; infinite for mirrors and the
    /// lens, 0 if the softboxes were counted already.
    odds: f32,
    /// It leaves an eyeball.
    from_eye: bool,
}

impl World<'_> {
    fn nearest(&self, r: &Ray, balls: bool) -> Option<(What, Hit)> {
        let mut far = f32::MAX;
        let mut best = None;
        if let Some(h) = self.skin.hit(r, far, false) {
            far = h.t;
            best = Some((What::Skin, h));
        }
        if let Some(h) = self.others.hit(r, far, false) {
            far = h.t;
            best = Some((self.other_kind[h.id as usize].0, h));
        }
        if let Some(h) = balls.then(|| self.balls.hit(r, far, false)).flatten() {
            far = h.t;
            best = Some((What::Eye(self.ball_of[h.id as usize]), h));
        }
        if let Some(h) = self.hair.hit(r, far, false) {
            best = Some((What::Hair, h));
        }
        best
    }

    fn open(&self, o: Vec3, d: Vec3, far: f32) -> bool {
        let r = Ray { o, d };
        self.balls.hit(&r, far, true).is_none() && self.open_to_eye(o, d, far)
    }

    /// [`Self::open`], seen from an eyeball.
    fn open_to_eye(&self, o: Vec3, d: Vec3, far: f32) -> bool {
        let r = Ray { o, d };
        self.skin.hit(&r, far, true).is_none()
            && self.others.hit(&r, far, true).is_none()
            && self.hair.hit(&r, far, true).is_none()
    }

    /// The nearest softbox along a ray: distance, glow, and the odds that
    /// [`Self::draw_light`] picks that direction.
    fn glow(&self, r: &Ray, far: f32) -> Option<(f32, Vec3, f32)> {
        let mut best: Option<(f32, Vec3, f32)> = None;
        for (l, x, y, n, share) in &self.lights {
            let c = -r.d.dot(*n);
            if c <= 1e-4 {
                continue;
            }
            let t = (r.o - l.at).dot(*n) / c;
            if t <= 0.0 || t >= best.map_or(far, |b| b.0) {
                continue;
            }
            let q = r.o + r.d * t - l.at;
            let (a, b) = (q.dot(*x) / l.size[0], q.dot(*y) / l.size[1]);
            if a.abs() > 0.5 || b.abs() > 0.5 {
                continue;
            }
            best = Some((t, l.light * Self::cloth_glow(a, b), share * t * t / (c * l.size[0] * l.size[1])));
        }
        best
    }

    /// A softbox is brightest in the middle.
    fn cloth_glow(a: f32, b: f32) -> f32 {
        1.15 - 1.0 * (a * a + b * b)
    }

    /// Picks a point on a softbox: direction, distance, glow over odds, odds.
    fn draw_light(&self, p: Vec3, d: &mut Dice) -> Option<(Vec3, f32, Vec3, f32)> {
        let mut u = d.f();
        for (k, (l, x, y, n, share)) in self.lights.iter().enumerate() {
            if u >= *share && k + 1 < self.lights.len() {
                u -= share;
                continue;
            }
            let (a, b) = (d.f() - 0.5, d.f() - 0.5);
            let q = l.at + *x * (a * l.size[0]) + *y * (b * l.size[1]) - p;
            let dist = q.length();
            let w = q / dist;
            let c = -w.dot(*n);
            if c <= 1e-4 {
                return None;
            }
            let odds = share * dist * dist / (c * l.size[0] * l.size[1]);
            return Some((w, dist, l.light * Self::cloth_glow(a, b) / odds, odds));
        }
        None
    }

    fn behind(&self, d: Vec3, lens: bool) -> Vec3 {
        let [low, high] = self.studio.room;
        if lens {
            let v = self.camera.basis.transpose() * d;
            let (x, y) = (v.x / -v.z * self.camera.focal, v.y / -v.z * self.camera.focal);
            let k = smooth((x * x + (y + 0.05).powi(2)).sqrt() / 0.75);
            return self.studio.backdrop[0].lerp(self.studio.backdrop[1], k);
        }
        low.lerp(high, smooth(0.5 + 0.5 * d.y))
    }

    fn corner(&self, h: &Hit) -> Corner {
        let t = self.tris[h.id as usize];
        Corner::mix(t.map(|i| &self.corners[i as usize]), [1.0 - h.u - h.v, h.u, h.v])
    }

    /// The true outward normal of a skin triangle.
    fn facing(&self, id: u32) -> Vec3 {
        let [a, b, c] = self.tris[id as usize].map(|i| &self.corners[i as usize]);
        let n = (b.p - a.p).cross(c.p - a.p).normalize_or(a.n);
        if n.dot(a.n + b.n + c.n) < 0.0 { -n } else { n }
    }

    fn skin_colour(&self, c: &Corner) -> Vec3 {
        let at = if c.head > 0.99 { c.rest } else { c.p * 100.0 };
        let mut a = skin_albedo(at, &c.region(), &self.look);
        if let (Some(k), true) = (self.creases, c.head > 0.99) {
            // Blood shows more in the floor of a fold, and less light gets out.
            let deep = (-k.relief(c.rest, self.turn.transpose() * c.n).0).clamp(0.0, 1.0);
            a *= Vec3::ONE.lerp(Vec3::new(0.66, 0.52, 0.47), 0.45 * deep);
        }
        if self.look.freckles > 0.0 {
            // The game washes freckles out a little; this light does not.
            let clear = SkinLook { freckles: 0.0, ..self.look };
            a = a.lerp(skin_albedo(at, &c.region(), &clear), 0.3);
        }
        a
    }

    /// The many short hairs that are not drawn: their colour, and how much of
    /// the skin they hide.
    fn under_hair(&self, c: &Corner) -> (Vec3, f32) {
        match self.scalp {
            // Film grain hides single specks between hairs.
            Some(hair) if c.head > 0.99 => hair.at(c.rest, 0.05),
            _ => (Vec3::ZERO, 0.0),
        }
    }

    /// Follows light that entered the skin at `p` until it comes out: the
    /// triangle, the place, and what is left of it.
    fn wander(&self, p: Vec3, n: Vec3, colour: Vec3, weight: Vec3, dice: &mut Dice) -> Option<(Hit, Vec3, Vec3)> {
        /// How far each colour spreads in skin (metres).
        const REACH: Vec3 = Vec3::new(0.0014, 0.00055, 0.00030);
        let a = colour.clamp(Vec3::splat(0.004), Vec3::splat(0.96));
        // Chiang et al. 2016: from the colour seen to what happens inside.
        let single = Vec3::ONE - (-5.09406 * a + 2.61188 * a * a - 4.31805 * a * a * a).exp();
        let s = Vec3::splat(1.9) - a + 3.5 * (a - 0.8) * (a - 0.8);
        let total = 1.0 / (REACH * s);
        let odds = weight * a / (weight * a).element_sum().max(1e-9);
        let (mut left, mut pdf) = (Vec3::ONE, Vec3::ONE);
        let mut r = Ray { o: p - n * 4e-6, d: cosine(-n, dice) };
        for _ in 0..200 {
            let u = dice.f();
            let c = if u < odds.x { 0 } else if u < odds.x + odds.y { 1 } else { 2 };
            let t = -(1.0 - dice.f()).ln() / total[c];
            if let Some(h) = self.skin.hit(&r, t, false) {
                let through = (-total * h.t).exp();
                let w = left * through / (odds * pdf * through).element_sum().max(1e-20);
                return Some((h, r.o + r.d * h.t, w));
            }
            let through = (-total * t).exp();
            left *= total * single * through;
            pdf *= total * through;
            // Keep the numbers in range; only their ratio matters.
            let k = 1.0 / pdf.max_element().max(1e-30);
            left *= k;
            pdf *= k;
            if (left / (odds * pdf).element_sum()).max_element() < 1e-3 {
                return None;
            }
            r = Ray { o: r.o + r.d * t, d: sphere(dice) };
        }
        None
    }

    /// Light arriving along `r`.
    fn light(&self, r: Ray, way: Way, dice: &mut Dice) -> Vec3 {
        self.light_and(r, way, dice, &mut First::default())
    }

    /// [`Self::light`], and what the ray met first.
    #[allow(clippy::too_many_lines)]
    fn light_and(&self, mut r: Ray, mut way: Way, dice: &mut Dice, first: &mut First) -> Vec3 {
        let mut sum = Vec3::ZERO;
        let mut left = Vec3::ONE;
        let lens = way.depth == 0;
        let heed = |odds: f32, other: f32| if odds.is_infinite() { 1.0 } else { odds * odds / (odds * odds + other * other) };
        for step in 0..24 {
            let hit = self.nearest(&r, !way.from_eye);
            way.from_eye = false;
            if let Some((_, glow, odds)) = self.glow(&r, hit.map_or(f32::MAX, |h| h.1.t)) {
                if !(lens && step == 0) && way.odds > 0.0 {
                    sum += left * glow * heed(way.odds, odds);
                }
                if !(lens && step == 0) {
                    return sum;
                }
            }
            let Some((what, h)) = hit else {
                return sum + left * self.behind(r.d, lens && step == 0);
            };
            if step > 3 {
                let keep = left.max_element().clamp(0.05, 0.97);
                if dice.f() > keep {
                    return sum;
                }
                left /= keep;
            }
            let p = r.o + r.d * h.t;
            let v = -r.d;
            let near = way.depth == 0;
            way.depth += 1;
            // Matte light leaving `p` in every direction, colour already in `left`.
            let matte = |p: Vec3, n: Vec3, ng: Vec3, left: Vec3, sum: &mut Vec3, dice: &mut Dice| -> Option<(Ray, f32)> {
                let o = p + ng * 8e-6;
                if let Some((l, far, e, odds)) = self.draw_light(p, dice) {
                    let c = n.dot(l);
                    if c > 0.0 && ng.dot(l) > 0.0 && self.open(o, l, far) {
                        *sum += left * e * (c / PI) * heed(odds, c / PI);
                    }
                }
                let d = cosine(n, dice);
                (d.dot(ng) > 0.0).then_some((Ray { o, d }, n.dot(d).max(1e-4) / PI))
            };
            match what {
                What::Skin => {
                    let c = self.corner(&h);
                    let mut ng = self.facing(h.id);
                    let mut n = c.n;
                    if ng.dot(v) < 0.0 {
                        (ng, n) = (-ng, -n);
                    }
                    let bare = self.skin_colour(&c);
                    let (hair, hidden) = self.under_hair(&c);
                    let colour = bare.lerp(hair, hidden);
                    if !near && way.depth > 2 {
                        left *= colour;
                        let Some((next, odds)) = matte(p, n, ng, left, &mut sum, dice) else { return sum };
                        (r, way.odds) = (next, odds);
                        continue;
                    }
                    first.oil |= step == 0;
                    let region = c.region();
                    let fine = |c: &Corner, n: Vec3| {
                        if c.head < 0.99 {
                            return n;
                        }
                        let (x, y) = frame(n);
                        let fine = detail_normal(n, c.rest, x, y, &c.region(), &self.look, &self.marks);
                        // Drawn for the game's flatter light: here pores need
                        // their true depth.
                        (n + (fine - n * fine.dot(n)) * RELIEF - self.fold(c, n)).normalize_or(n)
                    };
                    let nd = fine(&c, n);
                    // Oil evens out the finest relief.
                    let gloss = n.lerp(nd, 0.85).normalize_or(n);
                    let gloss = if gloss.dot(v) < 0.05 { (gloss + v * (0.05 - gloss.dot(v))).normalize() } else { gloss };
                    let on = if c.head > 0.99 {
                        self.look.makeup.finish(c.rest, &region, &self.look, skin_roughness(&region, &self.look))
                    } else {
                        Finish { rough: skin_roughness(&region, &self.look), pearl: Vec3::ZERO, tilt: Vec3::ZERO, filled: 0.0 }
                    };
                    let rough = on.rough;
                    let dull = 1.0 - (skin_cavity(c.rest, &region, &self.look) * 3.0).min(0.6) * (1.0 - on.filled);
                    // Seen edge on, rough skin mirrors far less than a smooth
                    // surface would, and more light comes from within.
                    let f = F0 + 0.4 * (1.0 - rough) * (1.0 - gloss.dot(v).clamp(0.0, 1.0)).powi(5);
                    let odds_shine = (2.0 * f).clamp(0.12, 0.7);
                    let o = p + ng * 8e-6;
                    if let Some((l, far, e, odds)) = self.draw_light(p, dice) {
                        let (s, pdf) = shine(gloss, v, l, rough, F0, &SHINE);
                        if s > 0.0 && ng.dot(l) > 0.0 && self.open(o, l, far) {
                            sum += left * e * (s * dull * heed(odds, pdf * odds_shine));
                            if on.pearl != Vec3::ZERO {
                                let flake = (gloss + on.tilt).normalize_or(gloss);
                                sum += left * e * on.pearl * shine(flake, v, l, 0.42, 0.9, &[(1.0, 1.0)]).0;
                            }
                        }
                    }
                    if dice.f() < odds_shine {
                        let d = draw_shine(gloss, v, rough, &SHINE, dice);
                        let (s, pdf) = shine(gloss, v, d, rough, F0, &SHINE);
                        if s <= 0.0 || d.dot(ng) <= 0.0 {
                            return sum;
                        }
                        left *= s * dull / (pdf * odds_shine);
                        way.odds = pdf * odds_shine;
                        r = Ray { o, d };
                        continue;
                    }
                    left *= (1.0 - f) / (1.0 - odds_shine);
                    if step == 0 {
                        *first = First { before: Some(sum), hair: None, oil: true, eye: false, colour, facing: nd, place: p };
                    }
                    // Hair lies on top of the skin. Light that wandered through skin of its
                    // colour would come out green: red goes furthest and gets lost.
                    if hidden > 0.0 && dice.f() < hidden {
                        left *= hair;
                        let Some((next, odds)) = matte(p, nd, ng, left, &mut sum, dice) else { return sum };
                        (r, way.odds) = (next, odds);
                        continue;
                    }
                    let Some((out, q, kept)) = self.wander(p, ng, bare, left, dice) else { return sum };
                    left *= kept;
                    let c = self.corner(&out);
                    let ng = self.facing(out.id);
                    // Relief shows less in light that comes from within.
                    let n = c.n.lerp(fine(&c, c.n), if self.creases.is_some() { 0.85 } else { 0.7 }).normalize_or(c.n);
                    let Some((next, odds)) = matte(q, n, ng, left, &mut sum, dice) else { return sum };
                    (r, way.odds) = (next, odds);
                }
                What::Cloth => {
                    let t = &self.cloth[self.other_kind[h.id as usize].1 as usize];
                    let c = Corner::mix([&t[0], &t[1], &t[2]], [1.0 - h.u - h.v, h.u, h.v]);
                    let (x, y) = frame(c.n);
                    let e = 0.004;
                    let at = |d: Vec3| stitches(c.rest + d * e);
                    let h0 = stitches(c.rest);
                    let bump = |d: Vec3| (at(d) - h0) * 0.1 / e;
                    let n = (c.n - x * bump(x) - y * bump(y)).normalize_or(c.n);
                    // Light off a neon top would tint the chin like a beard
                    // shadow; photographers hold a white card there.
                    let grey = Vec3::splat(self.top.dot(Vec3::new(0.21, 0.72, 0.07)));
                    let top = if step == 0 { self.top } else { self.top.lerp(grey, 0.8) };
                    left *= top * (0.55 + 2.0 * h0).min(1.0);
                    let Some((next, odds)) = matte(p, n, c.n, left, &mut sum, dice) else { return sum };
                    (r, way.odds) = (next, odds);
                }
                What::Mouth => {
                    let (n, colour) = self.mouth[self.other_kind[h.id as usize].1 as usize];
                    let n = if n.dot(v) < 0.0 { -n } else { n };
                    left *= colour;
                    let Some((next, odds)) = matte(p, n, n, left, &mut sum, dice) else { return sum };
                    (r, way.odds) = (next, odds);
                }
                What::Eye(k) => {
                    first.eye |= lens;
                    let e = &self.eyes[k as usize].0;
                    let n = (p - e.centre).normalize();
                    if way.depth <= 2 {
                        return sum + left * self.eye(k, p, v, way, dice).min(Vec3::splat(60.0));
                    }
                    left *= Vec3::new(0.5, 0.42, 0.38);
                    let Some((next, odds)) = matte(p, n, n, left, &mut sum, dice) else { return sum };
                    (r, way.odds) = (next, odds);
                }
                What::Hair => {
                    let s = &self.pieces[h.id as usize];
                    let x = (s.b - s.a).normalize_or(Vec3::Y);
                    let y = x.cross(r.d).normalize_or(frame(x).0);
                    if lens && step == 0 {
                        first.hair = Some(x);
                    }
                    let z = x.cross(y);
                    let own = |w: Vec3| Vec3::new(w.dot(x), w.dot(y), w.dot(z));
                    let wide = s.ra + (s.rb - s.ra) * h.u;
                    let fibre = Fibre::new(h.v, self.colours[h.id as usize], if (h.id as usize) < self.short { [0.4, 0.7] } else { [0.26, 0.32] });
                    let wo = own(v);
                    if let Some((l, far, e, odds)) = self.draw_light(p, dice) {
                        let (f, pdf) = fibre.eval(wo, own(l));
                        if pdf > 0.0 && self.open(p + l * (2.6 * wide), l, far) {
                            sum += left * e * f * heed(odds, pdf);
                        }
                    }
                    let wi = fibre.sample(wo, [dice.f(), dice.f(), dice.f(), dice.f()]);
                    let (f, pdf) = fibre.eval(wo, wi);
                    if !(pdf > 1e-6) {
                        return sum;
                    }
                    left *= f / pdf;
                    let d = (x * wi.x + y * wi.y + z * wi.z).normalize();
                    way.odds = pdf;
                    // Bounces between hairs are cheap in colour: do not let
                    // them use up the skin's.
                    way.depth -= u32::from(step > 0);
                    r = Ray { o: p + d * (2.6 * wide), d };
                }
            }
        }
        sum
    }

    /// Light leaving the eyeball at `p` toward `v`.
    fn eye(&self, k: u8, p: Vec3, v: Vec3, way: Way, dice: &mut Dice) -> Vec3 {
        let (globe, eye) = &self.eyes[k as usize];
        let p = eye_surface_point(globe, p, v);
        let g = globe.gaze;
        let x = Vec3::Y.cross(g).normalize_or(Vec3::X);
        let y = g.cross(x);
        let own = |w: Vec3| Vec3::new(w.dot(x), w.dot(y), w.dot(g));
        let world = |l: Vec3| x * l.x + y * l.y + g * l.z;
        let lids = eye_lid_distances(globe, p);
        let n = (p - globe.centre).normalize_or(g);
        let out = p + n * 0.00025;
        let sample = self.draw_light(out, dice);
        // The corner nearest the nose holds pink, moist flesh.
        let flesh = smooth(1.2 - lids.inner / 0.0032);
        if dice.f() < flesh {
            let left = Vec3::new(0.52, 0.22, 0.2);
            let mut sum = Vec3::ZERO;
            let wet = (n + 0.5 * v).normalize();
            if let Some((l, far, e, _)) = sample {
                if n.dot(l) > 0.0 && self.open_to_eye(out, l, far) {
                    sum += e * (left * (n.dot(l) / PI) + Vec3::splat(shine(wet, v, l, 0.3, 0.03, &[(1.0, 1.0)]).0));
                }
            }
            let d = cosine(n, dice);
            return sum + left * self.light(Ray { o: out, d }, Way { depth: way.depth + 1, odds: 0.0, from_eye: true }, dice);
        }
        struct Around<'a, 'w> {
            world: &'a World<'w>,
            dice: RefCell<&'a mut Dice>,
            turn: &'a dyn Fn(Vec3) -> Vec3,
            out: Vec3,
            depth: u32,
            /// Only the one softbox point, or all but the softboxes.
            lit: Option<f32>,
        }
        impl Around<'_, '_> {
            fn from(&self, d: Vec3, odds: f32) -> Vec3 {
                self.world.light(Ray { o: self.out, d }, Way { depth: self.depth + 1, odds, from_eye: true }, &mut self.dice.borrow_mut())
            }
        }
        impl Surroundings for Around<'_, '_> {
            fn sky(&self, d: Vec3) -> Vec3 {
                if self.lit.is_some() { Vec3::ZERO } else { self.from((self.turn)(d).normalize(), f32::INFINITY) }
            }
            fn visibility(&self, _: Vec3, _: Vec3) -> f32 {
                self.lit.unwrap_or(1.0)
            }
            fn irradiance(&self, _: Vec3, n: Vec3) -> Vec3 {
                if self.lit.is_some() {
                    return Vec3::ZERO;
                }
                let d = cosine((self.turn)(n).normalize(), &mut self.dice.borrow_mut());
                self.from(d, 0.0)
            }
        }
        let mm = 1000.0;
        let at = own(p - globe.centre) * mm;
        let vl = own(v);
        let on = own(n) * (globe.radius * mm);
        // Toward the lids the mesh leaves the ball: slide onto it.
        let phi = own(n).z.clamp(-1.0, 1.0).acos();
        let edge = (globe.iris_radius / globe.radius).clamp(0.0, 1.0).asin();
        let start = at + (on - at) * smooth((phi - edge - 0.08) / 0.45);
        let mut see = |lit: Option<f32>, lights: &[EyeLight]| {
            let env = Around { world: self, dice: RefCell::new(dice), turn: &world, out, depth: way.depth, lit };
            eye.trace(start + vl * 40.0, -vl, &env, lights)
                .or_else(|| eye.trace(on + vl * 40.0, -vl, &env, lights))
                .map_or(Vec3::ZERO, |h| h.radiance)
        };
        let mut c = see(None, &[]);
        if let Some((l, far, e, _)) = sample {
            if self.open_to_eye(out, l, far) {
                // So wide a lobe leaves no glint: the mirror above has it.
                c += see(Some(1.0), &[EyeLight { dir: own(l), colour: e, size: 100.0 }]);
            }
        }
        // The bead of tears along the lower lid.
        let bead = smooth(1.0 - lids.lower / 0.0006);
        if bead > 0.0 {
            let n = (n * 0.6 + Vec3::Y * 0.7 + v * 0.35).normalize();
            let d = (n * (2.0 * n.dot(v)) - v).normalize();
            let f = schlick(0.025, n.dot(v));
            c = c * (1.0 - 0.3 * bead)
                + self.light(Ray { o: out, d }, Way { depth: way.depth + 1, odds: f32::INFINITY, from_eye: true }, dice) * (f * bead);
        }
        c
    }
}

/// The fine pale hairs that cover a face: they catch light along its edge.
fn down(corners: &[Corner], tris: &[[u32; 3]], per_cm2: f32, seed: u32, out: &mut Vec<(Piece, Vec3)>) {
    let mut dice = Dice::new(u64::from(seed) ^ 0xD0_17);
    for t in tris {
        let c = t.map(|i| &corners[i as usize]);
        let area = 0.5 * (c[1].p - c[0].p).cross(c[2].p - c[0].p).length() * 1e4;
        let mut count = area * per_cm2;
        while count > 0.0 {
            if dice.f() >= count {
                break;
            }
            count -= 1.0;
            let (a, b) = (dice.f().sqrt(), dice.f());
            let m = Corner::mix(c, [1.0 - a, a * (1.0 - b), a * b]);
            let r = m.region();
            let here = r.face * (1.0 - r.lips) * (1.0 - r.lids) * (1.0 - 0.8 * r.nose) * (1.0 - m.cover);
            if m.head < 0.99 || dice.f() > here * (0.5 + 0.5 * r.cheeks.max(r.beard)) {
                continue;
            }
            // They lie down and outward, each a little its own way.
            let side = m.rest.x.signum() * (m.rest.x.abs() / 5.0).min(1.0);
            let flow = Vec3::new(0.7 * side, -1.0, -0.2) + 0.6 * sphere(&mut dice);
            let flat = (flow - m.n * flow.dot(m.n)).normalize_or(m.n);
            let long = 0.0006 + 0.0009 * dice.f();
            let up = 0.35 + 0.4 * dice.f();
            let mut p = m.p;
            for k in 0..3 {
                let d = (flat + m.n * up * (1.0 - 0.35 * k as f32)).normalize();
                let q = p + d * (long / 3.0);
                let wide = |k: i32| 0.000_007 * (1.0 - 0.28 * k as f32);
                out.push((Piece { a: p, ra: wide(k), b: q, rb: wide(k + 1) }, Vec3::new(0.90, 0.82, 0.70)));
                p = q;
            }
        }
    }
}

/// Subtracts the head's middle so that small numbers stay exact.
fn world<'a>(s: &'a Scene, studio: &'a Studio, camera: Camera, middle: Vec3, cut: f32) -> World<'a> {
    let mut corners: Vec<Corner> = (0..s.pos.len())
        .map(|i| {
            let head = i < s.face_n;
            let r = |f: fn(&crate::face_space::FaceRegions) -> &Vec<f32>| match (&s.regions, head) {
                (Some(r), true) => f(r)[i],
                _ => 0.0,
            };
            Corner {
                p: s.pos[i] - middle,
                n: s.nrm[i].normalize_or(Vec3::Y),
                rest: if head { s.rest_cm[i] } else { s.pos[i] * 100.0 },
                region: [
                    r(|r| &r.lips), r(|r| &r.lids), r(|r| &r.nose), r(|r| &r.cheeks),
                    r(|r| &r.forehead), r(|r| &r.beard), r(|r| &r.ears), r(|r| &r.face),
                ],
                head: f32::from(u8::from(head)),
                cover: s.hair_cover.get(i).copied().unwrap_or(0.0),
            }
        })
        .collect();
    let mut tris: Vec<[u32; 3]> = s.tris.iter().copied().filter(|t| t.iter().any(|&i| s.pos[i as usize].y > cut)).collect();
    for _ in 0..2 {
        tris = split(&mut corners, &tris);
    }
    if let Some(creases) = &s.creases {
        // Wrinkles are part of the shape, so light falls into them. The normals
        // stay those of the smooth face; see `World::fold`.
        for c in corners.iter_mut().filter(|c| c.head > 0.99) {
            c.p += c.n * creases.relief(c.rest, s.turn.transpose() * c.n).0 * 0.001 * FOLD;
        }
    }
    let tri = |t: &[u32; 3]| Tri(t.map(|i| corners[i as usize].p));
    let skin = Bvh::new(&tris.iter().map(tri).collect::<Vec<_>>());

    let mut others = Vec::new();
    let mut other_kind = Vec::new();
    let mut cloth = Vec::new();
    if s.top.is_some() {
        for t in &tris {
            clip(t.map(|i| &corners[i as usize]), &mut cloth);
        }
        for t in &mut cloth {
            for c in t.iter_mut() {
                // The edge rolls in toward the skin.
                let k = (neckline(c.rest).max(0.0) / 0.3).min(1.0);
                c.p += c.n * (0.0002 + 0.0024 * (1.0 - (1.0 - k).powi(2)).sqrt());
            }
        }
        for (k, t) in cloth.iter().enumerate() {
            others.push(Tri(t.map(|c| c.p)));
            other_kind.push((What::Cloth, k as u32));
        }
    }
    let mut mouth = Vec::new();
    let teeth = s.params.teeth_now();
    let (enamel, gums) = (teeth.enamel(), teeth.gums());
    for (t, m) in s.mouth.indices.iter().zip(&s.mouth.material) {
        let n = t.iter().map(|&i| s.mouth.normals[i as usize]).sum::<Vec3>().normalize_or(Vec3::Z);
        others.push(Tri(t.map(|i| s.mouth.positions[i as usize] - middle)));
        other_kind.push((What::Mouth, mouth.len() as u32));
        mouth.push((n, match m {
            MouthMaterial::Enamel => Vec3::new(0.72, 0.66, 0.55) * enamel,
            MouthMaterial::Gum => Vec3::new(0.45, 0.15, 0.14) * gums,
            MouthMaterial::Tongue => Vec3::new(0.42, 0.16, 0.14),
            MouthMaterial::Cavity => Vec3::new(0.2, 0.05, 0.045),
        }));
    }
    let mut eyes = Vec::new();
    let (mut balls, mut ball_of) = (Vec::new(), Vec::new());
    for (k, e) in s.eyes.iter().enumerate() {
        let mut e = e.clone();
        e.centre -= middle;
        for p in e.positions.iter_mut().chain(&mut e.upper_margin).chain(&mut e.lower_margin) {
            *p -= middle;
        }
        for t in e.indices.chunks_exact(3) {
            balls.push(Tri([t[0], t[1], t[2]].map(|i| e.positions[i as usize])));
            ball_of.push(k as u8);
        }
        // The lids cast their own shadow here.
        let mut own = (*grown_eye(&e, s.params.iris, s.params.seed)).clone();
        own.surface.cornea_roughness = 0.03;
        // Light under the lids is counted ray by ray, so the white of the eye
        // needs no help: it is a warm grey.
        own.sclera.albedo.iter_mut().for_each(|a| *a *= Vec3::new(0.66, 0.64, 0.62));
        // Real light shows how flat the fibres of the iris are drawn: more
        // contrast, and a warmer brown.
        let warm = if s.params.iris == IrisColour::Brown { Vec3::new(0.85, 0.52, 0.32) } else { Vec3::splat(0.55) };
        let grey = |c: Vec3| c.dot(Vec3::new(0.25, 0.6, 0.15)).max(1e-4);
        let mean = own.iris.albedo.iter().map(|c| grey(*c)).sum::<f32>() / own.iris.albedo.len() as f32;
        own.iris.albedo.iter_mut().for_each(|c| *c *= warm * (grey(*c) / mean).powf(0.7).min(3.0));
        if s.params.iris != IrisColour::Brown {
            own.iris.albedo.iter_mut().for_each(|c| *c = c.lerp(Vec3::splat(grey(*c)), 0.35));
        }
        eyes.push((e, std::sync::Arc::new(own)));
    }

    let mut hairs: Vec<(Piece, Vec3)> = Vec::new();
    let grow = |hairs: &mut Vec<(Piece, Vec3)>, pts: &[Vec3], w0: f32, w1: f32, colour: &dyn Fn(f32) -> Vec3| {
        let n = (pts.len() - 1).max(1) as f32;
        let mut run = 0.0;
        for (k, w) in pts.windows(2).enumerate() {
            let wide = |k: f32| 0.5 * (w0 + (w1 - w0) * k / n);
            let long = (w[1] - w[0]).length();
            if long > 1e-7 {
                hairs.push((
                    Piece { a: w[0] - middle, ra: wide(k as f32), b: w[1] - middle, rb: wide(k as f32 + 1.0) },
                    colour(run + 0.5 * long),
                ));
            }
            run += long;
        }
    };
    for (h, c) in &s.strands {
        // Lashes are thicker than brow hairs.
        let lash = s.eyes.iter().any(|e| (h.points[0] - e.centre).length() < 1.35 * e.radius);
        let (k, c) = if lash { (1.1, *c * 0.3) } else { (0.7, *c) };
        grow(&mut hairs, &h.points, h.root_width * k, h.tip_width * k, &|_| c);
    }
    let short = hairs.len();
    for h in &s.hair {
        grow(&mut hairs, &h.strand.points, h.strand.root_width, h.strand.tip_width, &|at| h.colour_at(at));
    }
    down(&corners, &tris, studio.down, s.params.seed, &mut hairs);
    let pieces: Vec<Piece> = hairs.iter().map(|h| h.0).collect();

    // The root of its power: a weak light behind the head still gets its rays.
    let power = |l: &Softbox| (l.light.element_sum() * l.size[0] * l.size[1] / l.at.length_squared()).sqrt();
    let all: f32 = studio.lights.iter().map(power).sum();
    let lights = studio
        .lights
        .iter()
        .map(|l| {
            let n = (l.toward - l.at).normalize();
            let x = Vec3::Y.cross(n).normalize_or(Vec3::X);
            (*l, x, n.cross(x), n, power(l) / all)
        })
        .collect();
    World {
        studio,
        skin,
        cloth,
        others: Bvh::new(&others),
        balls: Bvh::new(&balls),
        ball_of,
        other_kind,
        mouth,
        hair: Bvh::new(&pieces),
        colours: hairs.iter().map(|h| h.1).collect(),
        pieces,
        short,
        eyes,
        look: s.look(),
        marks: FaceLandmarks::default(),
        creases: s.creases.as_ref(),
        turn: s.turn,
        top: s.top.unwrap_or(Vec3::splat(0.5)),
        scalp: s.hair_paint.as_ref(),
        lights,
        camera: Camera { eye: camera.eye - middle, ..camera },
        corners,
        tris,
    }
}

impl World<'_> {
    /// Slope of the wrinkles at a corner of the smooth skin.
    fn fold(&self, c: &Corner, n: Vec3) -> Vec3 {
        // mm per cm.
        self.creases.map_or(Vec3::ZERO, |k| self.turn * k.relief(c.rest, self.turn.transpose() * n).1 * 0.1 * FOLD)
    }

    fn shoot(&self, w: usize, h: usize, focus: f32) -> Vec<Vec3> {
        let next = AtomicUsize::new(0);
        let cam = &self.camera;
        let s = cam.focal * h as f32;
        let [x0, y0, x1, y1] = self.studio.window;
        let inside = |v: usize, n: usize, a: f32, b: f32| (a..b).contains(&((v as f32 + 0.5) / n as f32));
        let row = |y: usize| -> Vec<Dot> {
            (0..w)
                .map(|x| {
                    let mut dot = Dot::default();
                    if !inside(x, w, x0, x1) || !inside(y, h, y0, y1) {
                        return dot;
                    }
                    let mut dice = Dice::new((y * w + x) as u64 + 1);
                    // The eyes are what one looks at, and their light comes in
                    // through a slit: they get more rays.
                    let (mut taken, mut goal) = (0, self.studio.samples);
                    while taken < goal {
                        taken += 1;
                        let mut tent = || dice.f() + dice.f() - 1.0;
                        let (jx, jy) = (0.5 + 0.8 * tent(), 0.5 + 0.8 * tent());
                        let d = Vec3::new((x as f32 + jx - 0.5 * w as f32) / s, (0.5 * h as f32 - y as f32 - jy) / s, -1.0);
                        let (r, a) = (self.studio.aperture * dice.f().sqrt(), TAU * dice.f());
                        let lens = Vec3::new(r * a.cos(), r * a.sin(), 0.0);
                        let ray = Ray { o: cam.eye + cam.basis * lens, d: (cam.basis * (d * focus - lens)).normalize() };
                        let mut first = First::default();
                        let c = self.light_and(ray, Way { depth: 0, odds: f32::INFINITY, from_eye: false }, &mut dice, &mut first);
                        if first.eye {
                            goal = self.studio.samples * EYE_RAYS;
                        }
                        if !c.is_finite() {
                            continue;
                        }
                        // One lucky ray must not leave a white dot.
                        let tame = |c: Vec3| c * (12.0 / c.max_element().max(12.0));
                        dot.oil += f32::from(u8::from(first.oil));
                        if let Some(before) = first.before {
                            let soft = tame(c - before);
                            dot.plain += tame(before);
                            dot.soft += soft;
                            dot.squared += soft.dot(Vec3::new(0.25, 0.6, 0.15)).powi(2);
                            dot.colour += first.colour;
                            dot.facing += first.facing;
                            dot.place += first.place;
                            dot.skin += 1.0;
                        } else if let Some(x) = first.hair {
                            let (a, b) = (x.dot(cam.basis.x_axis), x.dot(cam.basis.y_axis));
                            dot.hair += tame(c);
                            dot.hairs += 1.0;
                            dot.along += Vec2::new(a * a - b * b, 2.0 * a * b) / (a * a + b * b).max(1e-6);
                        } else {
                            dot.plain += tame(c);
                        }
                    }
                    dot.of(self.studio.samples as f32 / taken.max(1) as f32)
                })
                .collect()
        };
        let threads = std::thread::available_parallelism().map_or(4, usize::from);
        let mut rows: Vec<(usize, Vec<Dot>)> = std::thread::scope(|scope| {
            let all: Vec<_> = (0..threads)
                .map(|_| {
                    scope.spawn(|| {
                        let mut mine = Vec::new();
                        loop {
                            let y = next.fetch_add(1, Ordering::Relaxed);
                            if y >= h {
                                return mine;
                            }
                            mine.push((y, row(y)));
                        }
                    })
                })
                .collect();
            all.into_iter().flat_map(|t| t.join().expect("a drawing thread")).collect()
        });
        rows.sort_by_key(|r| r.0);
        let dots: Vec<Dot> = rows.into_iter().flat_map(|r| r.1).collect();
        clean(&dots, w, self.studio.samples as f32)
    }
}

/// Turns light into 8-bit colour the way film does: shadows stay open and
/// highlights roll off, losing colour as they burn out.
#[must_use]
pub fn print(img: &[Vec3], exposure: f32) -> Vec<u8> {
    let curve = |x: f32| {
        let x = x.max(0.0);
        // Hable's shape, set so that middle grey stays put and 6 is white.
        let f = |x: f32| (x * (0.22 * x + 0.03) + 0.002) / (x * (0.22 * x + 0.3) + 0.06) - 0.002 / 0.06;
        f(1.6 * x) / f(9.6)
    };
    img.iter()
        .flat_map(|c| {
            let c = *c * exposure;
            let y = c.dot(Vec3::new(0.2126, 0.7152, 0.0722)).max(1e-6);
            let whole = c * (curve(y) / y);
            let each = c.map(curve);
            let c = whole.lerp(each, 0.7);
            [c.x, c.y, c.z].map(encode_srgb)
        })
        .collect()
}

impl Scene {
    /// Takes a photograph: linear light, `width` x `height`. [`print`] makes a
    /// picture of it.
    #[must_use]
    pub fn photograph(
        &mut self,
        rig: Option<&FaceRig>,
        controls: &FaceControls,
        height: f32,
        shot: &Shot,
        studio: &Studio,
    ) -> Vec<Vec3> {
        let mut stage = self.stage(shot);
        if let Some(r) = rig {
            self.groom(r, controls, &mut stage, shot);
            self.grow_hair(r, height, shot);
        }
        let world = world(self, studio, stage.camera, stage.centre, stage.cut);
        // Sharp at the front of the eyes.
        let back = stage.camera.basis.col(2);
        let focus = self
            .eyes
            .iter()
            .map(|e| (stage.camera.eye - e.centre).dot(back) - e.radius)
            .fold(f32::MAX, f32::min);
        let focus = if focus.is_finite() && focus < 100.0 { focus } else { (stage.camera.eye - stage.centre).dot(back) };
        world.shoot(shot.width, shot.height, focus)
    }
}
