//! Coats of the cats.

use crate::cats::{Face, in_tail};
use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone, dice};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec2, Vec3, vec2, vec3};

/// Which cat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cat {
    Puma,
    Lion,
    Lioness,
    Tiger,
    Leopard,
    Bobcat,
}

const BLACK: Vec3 = vec3(0.016, 0.013, 0.012);
const WHITE: Vec3 = vec3(0.66, 0.61, 0.54);

/// How far a place is from the line between two others, and how far along.
fn along(m: Vec3, a: Vec3, b: Vec3) -> (f32, f32) {
    let t = ((m - a).dot(b - a) / a.distance_squared(b)).clamp(0.0, 1.0);
    (m.distance(a.lerp(b, t)), t)
}

/// The nearest of points strewn one to a cube of this size: how far it is in
/// sizes, which way (seen along the third axis), and a number of its own.
pub(crate) fn cell(q: Vec3, size: f32, seed: u64) -> (f32, f32, f32) {
    let q = q / size;
    let at = q.floor();
    let flat = q.z == 0.0;
    let mut best = (f32::MAX, 0.0, 0.0);
    for i in 0..27 {
        let n = at + vec3((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - Vec3::ONE;
        if flat && n.z != 0.0 {
            continue;
        }
        let c = n.as_ivec3();
        let key = (i64::from(c.x) as u64).wrapping_mul(73_856_093)
            ^ (i64::from(c.y) as u64).wrapping_mul(19_349_663)
            ^ (i64::from(c.z) as u64).wrapping_mul(83_492_791);
        let own = |j: u64| dice(seed + j, key);
        let off = q
            - n
            - vec3(
                0.3 + 0.4 * own(1),
                0.3 + 0.4 * own(2),
                if flat { 0.0 } else { 0.3 + 0.4 * own(3) },
            );
        let d = off.length();
        if d < best.0 {
            best = (d, off.y.atan2(off.x), own(4));
        }
    }
    best
}

/// A line painted on a face, seen from in front: steps out from the middle and
/// up from the pupil, 37 of them from the middle to the pupil, and its half
/// breadth there.
type Stroke = &'static [[f32; 3]];

/// Where a place of the face is seen from in front, in those steps.
fn seen(m: Vec3, f: &Face) -> Vec2 {
    let [x, y, z] = ((m - Vec3::from_array(f.iris)) * 37.0 / f.iris[0]).to_array();
    // Round the side of the head it goes on outwards.
    vec2(x + 37.0 + 0.6 * (-20.0 - y).max(0.0), 0.92 * z - 0.39 * y)
}

/// How much of a place such lines cover.
fn drawn(at: Vec2, lines: &[Stroke]) -> f32 {
    let mut best = f32::MAX;
    for line in lines {
        for w in line.windows(2) {
            let [a, b] = [w[0], w[1]];
            let (p, q) = (vec2(a[0], a[1]), vec2(b[0], b[1]));
            let t = ((at - p).dot(q - p) / p.distance_squared(q)).clamp(0.0, 1.0);
            best = best.min(at.distance(p.lerp(q, t)) - (a[2] + (b[2] - a[2]) * t));
        }
    }
    smooth(1.0, -1.0, best)
}

/// Black on a tiger's face, from a real one's.
#[rustfmt::skip]
const TIGER_BLACK: &[Stroke] = &[
    // The forehead, in pairs that lean to the middle.
    &[[3.0, 40.0, 2.0], [1.0, 27.0, 0.8]],
    &[[8.0, 46.0, 2.2], [13.0, 45.0, 3.2], [24.0, 50.0, 5.5], [35.0, 46.0, 3.2]],
    &[[24.0, 44.0, 3.0], [29.0, 37.0, 2.2], [34.0, 28.0, 1.9], [39.0, 21.0, 2.5]],
    &[[2.0, 52.0, 2.2], [11.0, 60.0, 3.5], [24.0, 62.0, 4.5], [35.0, 56.0, 2.0]],
    &[[4.0, 67.0, 2.0], [16.0, 71.0, 3.5], [30.0, 72.0, 3.5], [41.0, 67.0, 1.5]],
    &[[0.0, 79.0, 1.5], [18.0, 81.0, 3.5], [34.0, 81.0, 3.0], [46.0, 74.0, 1.2]],
    &[[5.0, 91.0, 2.5], [22.0, 92.0, 3.8], [44.0, 86.0, 1.8]],
    &[[0.0, 102.0, 3.0], [24.0, 103.0, 3.8], [48.0, 96.0, 1.8]],
    &[[18.0, 23.0, 1.4], [20.0, 9.0, 0.8]],
    // Over the eye.
    &[[38.0, 23.0, 2.0], [47.0, 21.0, 3.6], [56.0, 16.0, 1.8]],
    &[[51.0, 32.0, 2.2], [57.0, 24.0, 3.5], [61.0, 12.0, 2.0]],
    // Round it and down the cheek.
    &[[71.0, 24.0, 1.5], [75.0, 6.0, 3.2], [75.0, -12.0, 3.5], [71.0, -28.0, 3.2], [66.0, -44.0, 4.5], [59.0, -54.0, 2.8]],
    &[[60.0, 7.0, 1.5], [66.0, -6.0, 2.0], [67.0, -24.0, 2.0], [62.0, -37.0, 3.2], [53.0, -36.0, 1.8]],
    &[[54.0, -15.0, 2.0], [58.0, -23.0, 2.8], [53.0, -31.0, 1.5]],
    &[[49.0, -50.0, 1.2], [58.0, -63.0, 2.5]],
    &[[90.0, -14.0, 2.2], [86.0, -42.0, 5.8], [80.0, -64.0, 6.5], [70.0, -80.0, 2.8]],
    &[[101.0, -34.0, 1.8], [97.0, -62.0, 4.5], [87.0, -85.0, 4.8], [73.0, -99.0, 2.0]],
    // Behind the cheek, seen only from the side.
    &[[113.0, -6.0, 2.0], [118.0, -40.0, 4.0], [110.0, -78.0, 3.0]],
    &[[131.0, 4.0, 2.4], [137.0, -34.0, 4.6], [128.0, -74.0, 3.0]],
    &[[150.0, 10.0, 2.4], [157.0, -28.0, 5.0], [148.0, -70.0, 3.0]],
];

/// Dark on a bobcat's face, from a real one's.
#[rustfmt::skip]
const BOBCAT_BLACK: &[Stroke] = &[
    &[[4.0, 92.0, 2.2], [5.0, 60.0, 2.5], [4.0, 26.0, 0.8]],
    &[[13.0, 94.0, 3.1], [12.0, 60.0, 3.4], [10.0, 18.0, 1.1]],
    &[[23.0, 90.0, 2.8], [21.0, 60.0, 3.1], [16.0, 28.0, 1.3]],
    &[[36.0, 80.0, 2.0], [30.0, 52.0, 2.1], [24.0, 20.0, 1.3]],
    // Down beside the nose from the corner of the eye.
    &[[17.0, 6.0, 0.6], [21.0, -12.0, 1.8], [21.0, -26.0, 1.2], [19.0, -36.0, 0.0]],
    // Out from the eye and over the cheek.
    &[[53.0, 1.0, 2.2], [65.0, -4.0, 2.0], [80.0, -5.0, 2.2], [93.0, -16.0, 1.7]],
    &[[36.0, -23.0, 1.4], [54.0, -27.0, 2.4], [72.0, -24.0, 2.0], [84.0, -34.0, 1.4]],
    &[[30.0, -31.0, 1.7], [46.0, -37.0, 2.4], [64.0, -37.0, 2.0], [74.0, -46.0, 1.1]],
    &[[86.0, -26.0, 1.7], [88.0, -56.0, 3.9], [77.0, -90.0, 2.8]],
    &[[101.0, -26.0, 1.7], [103.0, -60.0, 3.9], [92.0, -98.0, 2.5]],
    // The rows of the whiskers.
    &[[23.0, -58.0, 1.7], [36.0, -57.0, 2.4], [51.0, -54.0, 1.1]],
    &[[25.0, -66.0, 1.4], [38.0, -65.0, 2.2], [51.0, -65.0, 1.1]],
    &[[27.0, -74.0, 1.1], [38.0, -74.0, 1.8], [46.0, -76.0, 0.8]],
];

/// Whether a place wears the coat of the head: that runs on over the crown,
/// where the skin already moves with the neck.
fn on_head(p: &Place, m: Vec3, f: &Face) -> bool {
    matches!(p.on, bone::HEAD | bone::EAR_L | bone::EAR_R)
        || matches!(p.on, bone::NAPE | bone::NECK)
            && m.y > f.crown[1] - 1.1 * f.iris[0]
            && m.z > 0.2 * f.crown[2]
}

/// How far from the middle of the nearest spot a place is.
fn spots(q: Vec3, size: f32, seed: u64) -> f32 {
    let (d, _, own) = cell(vec3(q.x.abs(), q.y, q.z + 1e-6), size, seed);
    d + 0.10 * (own - 0.5)
}

impl Cat {
    pub(crate) fn face(self) -> &'static Face {
        match self {
            Self::Puma => &crate::cats::PUMA,
            Self::Lion => &crate::cats::LION,
            Self::Lioness => &crate::cats::LIONESS,
            Self::Tiger => &crate::cats::TIGER,
            Self::Leopard => &crate::cats::LEOPARD,
            Self::Bobcat => &crate::cats::BOBCAT,
        }
    }
}

impl Skin {
    /// Back from where the head is carried to millimetres of face.
    fn face_mm(q: Vec3, bones: &[Bone], size: f32, f: &Face) -> Vec3 {
        // The bone runs from the poll to the tip of the nose, both of them
        // places on the face.
        let b = bones[bone::HEAD];
        let (tip, poll) = (
            Vec3::from_array(f.tip),
            Vec3::from_array(crate::plan::Plan::poll(f)),
        );
        let (way, mm) = ((b.head - b.tail) / size, poll - tip);
        let (a, k) = (
            way.y.atan2(-way.z) - mm.z.atan2(-mm.y),
            mm.length() / way.length(),
        );
        let d = q - b.tail / size;
        let (s, c) = a.sin_cos();
        let (ahead, up) = (d.z * c - d.y * s, d.y * c + d.z * s);
        vec3(d.x * k, tip.y + ahead * k, tip.z + up * k)
    }

    pub(crate) fn cat_at(&self, who: Cat, p: &Place, bones: &[Bone]) -> Spot {
        let f = who.face();
        // Out, ahead, up; the paint is the same on both sides.
        let m = Self::face_mm(p.q, bones, self.size, f);
        let m = vec3(m.x.abs(), m.y, m.z);
        if p.on == bone::HEAD
            && let Some(nose) = cat_nose(who, p, m, f)
        {
            return nose;
        }
        let mut spot = match who {
            Cat::Puma => self.puma_at(p, m, f),
            Cat::Lion | Cat::Lioness => self.lion_at(p, m, f, who == Cat::Lion),
            Cat::Tiger => self.tiger_at(p, m, f),
            Cat::Leopard => self.leopard_at(p, m, f),
            Cat::Bobcat => self.bobcat_at(p, m, f),
        };
        if p.on == bone::HEAD {
            // Short on the face, longer back over the cheeks.
            let k = f.iris[0] / 37.0;
            let eye = m.distance(Vec3::from_array(f.iris));
            spot.hair *= 0.55 + 0.45 * smooth(18.0 * k, 36.0 * k, eye);
            // Black lids and the line that runs from them to the nose.
            let [inner, _] = f.slit.map(Vec3::from_array);
            let (d, t) = along(m, inner, inner + vec3(-5.0, 14.0, -13.0) * k);
            blend(
                &mut spot.colour,
                BLACK,
                smooth(6.0 * k, 2.5 * k, d + p.w * k) * (0.95 - 0.6 * t),
            );
            // Dark lips.
            let [lip, corner] = [f.lip, f.corner].map(Vec3::from_array);
            let lips = along(m, lip - vec3(0.0, 6.0 * k, 0.0), lip.lerp(corner, 0.7)).0;
            blend(
                &mut spot.colour,
                BLACK * 1.4,
                smooth(3.0 * k, 1.2 * k, lips) * 0.8,
            );
        }
        spot
    }

    /// Tawny over white, no marks but a dark muzzle, ears and tip of the tail.
    fn puma_at(&self, p: &Place, m: Vec3, f: &Face) -> Spot {
        // In steps of which 37 are from the middle to the eye.
        let (k, whole) = (f.iris[0] / 37.0, m);
        let m = m / k;
        let tawny = vec3(0.290, 0.202, 0.132).lerp(vec3(0.262, 0.200, 0.146), self.tint);
        let pale = vec3(0.50, 0.385, 0.265);
        let mut c = tawny * (1.0 + 0.5 * p.mottle);
        let mut hair = 0.017;
        let y = p.q.y + p.w * 0.012;
        // The head's short grey coat goes over into the neck's by degrees.
        let crest = 0.0045 + 0.009 * smooth(-85.0, -230.0, m.y);
        let ash = 0.70 * smooth(-240.0, -130.0, m.y);
        if in_tail(p.on) {
            let tip = smooth(-0.86, -0.94, p.q.z - 0.6 * (p.q.y - 0.10) + p.w * 0.02);
            blend(&mut c, tawny * 0.62, smooth(0.0, 0.8, p.top) * 0.6);
            blend(&mut c, pale, smooth(0.0, -0.8, p.top) * 0.4);
            blend(&mut c, BLACK * 1.6, tip * 0.92);
            hair = 0.022;
        } else if p.on == bone::HEAD {
            hair = crest;
            blend(&mut c, tawny * vec3(0.84, 0.87, 0.92), ash);
            // Grey brown down the bridge, dark between the ears.
            let middle = smooth(24.0, 10.0, m.x + p.w * 2.0);
            blend(
                &mut c,
                vec3(0.170, 0.128, 0.098),
                middle * smooth(-62.0, -30.0, m.y) * 0.45,
            );
            let line = smooth(5.0, 1.0, m.x + p.w * 1.5) * smooth(80.0, 93.0, m.z);
            blend(&mut c, BLACK * 3.0, line * 0.55);
            // Grey and pale round the eyes and down the sides of the face.
            let [eye, deep, level] = f.iris.map(|v| v / k);
            let grey = vec3(0.420, 0.355, 0.285);
            let side = smooth(16.0, 30.0, m.x + p.w * 3.0)
                * smooth(level + 34.0, level + 6.0, m.z + p.w * 4.0)
                * smooth(-118.0, -78.0, m.y);
            blend(&mut c, grey, side * 0.70);
            let over = m.distance(vec3(0.86 * eye, deep + 6.0, level + 21.0));
            blend(&mut c, WHITE, smooth(17.0, 5.0, over + p.w * 2.0) * 0.70);
            self.under_eye(&mut c, p, whole, f, WHITE, 0.85, 0.90);
            // White lips and chin, and the black patch where the whiskers end.
            let white = smooth(21.0, 12.0, m.z - 0.45 * m.y.min(8.0) + p.w * 2.0)
                * smooth(-54.0, -36.0, m.y);
            blend(&mut c, WHITE, white);
            blend(&mut c, WHITE, smooth(-8.0, -20.0, m.z + p.w * 2.0) * 0.80);
            let knee = vec3(36.0, -14.0, 17.0);
            let (high, t) = along(m, vec3(21.0, -12.0, 29.0), knee);
            let low = along(m, knee, vec3(46.0, -30.0, -8.0)).0;
            blend(
                &mut c,
                BLACK * 2.2,
                smooth(11.0, 4.0, high + p.w * 2.0) * (0.60 + 0.25 * t),
            );
            blend(
                &mut c,
                BLACK * 1.8,
                smooth(10.0, 4.0, low + p.w * 2.0) * 0.85,
            );
            // The cheek behind it goes over into the tawny of the neck.
            let cheek =
                smooth(-50.0, -80.0, m.y) * smooth(26.0, 0.0, m.z) * smooth(-50.0, -10.0, m.z);
            blend(&mut c, pale, cheek * 0.70);
        } else {
            // Darker and redder along the back, white below.
            blend(
                &mut c,
                tawny * vec3(0.70, 0.62, 0.56),
                smooth(0.60, 0.69, y) * 0.65,
            );
            let limb = p.on >= bone::LEGS;
            let low = smooth(0.440, 0.385, y);
            if limb {
                hair = 0.014 - 0.006 * smooth(0.34, 0.12, p.q.y);
                blend(
                    &mut c,
                    WHITE,
                    smooth(0.15, 0.80, p.inside) * smooth(0.12, 0.30, y) * 0.60,
                );
                blend(&mut c, pale, smooth(0.26, 0.05, y) * 0.40);
            } else if p.on == bone::NECK || p.on == bone::NAPE {
                hair = crest;
                blend(&mut c, tawny * vec3(0.84, 0.87, 0.92), ash);
                let breast = smooth(0.40, 0.54, p.q.z + 0.02 * p.w);
                blend(
                    &mut c,
                    WHITE,
                    smooth(0.15, 0.85, p.under + 0.10 * p.w) * breast * 0.70,
                );
            } else {
                blend(&mut c, WHITE, low * 0.85);
                hair += 0.012 * low;
            }
        }
        Spot {
            colour: c,
            hair,
            rough: 0.62,
        }
    }

    /// Sand with a paler belly. The male has a mane, blond round the face and
    /// nearly black behind and below.
    fn lion_at(&self, p: &Place, m: Vec3, f: &Face, male: bool) -> Spot {
        let k = f.iris[0] / 37.0;
        let sand = vec3(0.350, 0.258, 0.168).lerp(vec3(0.318, 0.246, 0.176), self.tint);
        let pale = vec3(0.52, 0.41, 0.28);
        let mut c = sand * (1.0 + 0.5 * p.mottle);
        let mut hair = 0.009;
        let y = p.q.y + p.w * 0.012;
        if in_tail(p.on) {
            // A black tuft on a thin tail.
            let tuft = smooth(-0.86, -0.94, p.q.z - 0.6 * (p.q.y - 0.10) + p.w * 0.02);
            blend(&mut c, BLACK * 1.4, tuft * 0.95);
            hair = 0.009 + 0.040 * tuft;
        } else if on_head(p, m, f) {
            hair = 0.0040 + 0.007 * smooth(-85.0 * k, -190.0 * k, m.y);
            let [eye, deep, level] = f.iris;
            // A dark smear from the forehead back.
            let smear = smooth(20.0 * k, 5.0 * k, m.x + p.w * 5.0 * k)
                * smooth(level + 12.0 * k, level + 34.0 * k, m.z);
            blend(&mut c, vec3(0.110, 0.078, 0.054), smear * 0.55);
            // Pale over the inner corner of the eye with a brown spot in it,
            // and pale under it.
            let over = m.distance(vec3(0.62 * eye, deep + 10.0 * k, level + 24.0 * k)) / k;
            blend(
                &mut c,
                pale.lerp(WHITE, 0.4),
                smooth(17.0, 8.0, over + p.w * 2.0) * 0.85,
            );
            blend(
                &mut c,
                vec3(0.200, 0.108, 0.052),
                smooth(7.5, 3.5, over + p.w) * 0.75,
            );
            // Dark on the end of the bridge, grizzled.
            let soot = smooth(deep + 14.0 * k, deep + 42.0 * k, m.y)
                * smooth(21.0 * k, 8.0 * k, m.x + p.w * 4.0 * k);
            blend(&mut c, vec3(0.120, 0.088, 0.066), soot * 0.45);
            self.under_eye(
                &mut c,
                p,
                m,
                f,
                pale.lerp(WHITE, 0.45),
                if male { 0.60 } else { 0.80 },
                0.75,
            );
            self.muzzle(
                &mut c,
                p,
                m,
                f,
                pale.lerp(WHITE, if male { 0.30 } else { 0.55 }),
                0.85,
                0.0,
            );
            // A white beard on the chin.
            let chin = smooth(f.lip[2] - 6.0 * k, f.lip[2] - 18.0 * k, m.z)
                * smooth(f.corner[1] - 8.0 * k, f.corner[1] + 12.0 * k, m.y);
            blend(&mut c, WHITE, chin * 0.85);
            hair += if male { 0.020 } else { 0.007 } * chin;
        } else {
            blend(&mut c, sand * 0.72, smooth(0.60, 0.69, y) * 0.55);
            blend(
                &mut c,
                pale,
                if p.on >= bone::LEGS {
                    smooth(0.30, 0.05, y) * 0.35
                } else {
                    smooth(0.440, 0.385, y) * 0.60
                },
            );
            if p.on >= bone::LEGS {
                hair = 0.009 - 0.003 * smooth(0.34, 0.12, p.q.y);
                blend(&mut c, pale, smooth(0.15, 0.80, p.inside) * 0.5);
            }
        }
        if male && !in_tail(p.on) {
            // How far behind the face a place is, and whether it is his mane's.
            // It starts close behind the eyes and at the corner of the mouth.
            let back = m.y - 0.8 * (m.x - 48.0 * k).max(0.0)
                + 0.9 * (m.z - 10.0 * k).min(0.0)
                + 0.15 * (m.z - 40.0 * k).max(0.0);
            let face = smooth(-80.0 * k, -138.0 * k, back + p.w * 16.0 * k);
            let end = smooth(
                0.13,
                0.25,
                p.q.z + 0.35 * (0.52 - p.q.y).max(-0.12) + p.w * 0.03,
            );
            let body = if p.on >= bone::LEGS {
                end * smooth(0.40, 0.50, p.q.y)
            } else {
                end
            };
            let mane = if on_head(p, m, f) { face } else { body };
            // His ears stand clear of it.
            let [root, tip] = f.ear.map(Vec3::from_array);
            let ear = along(m, root, tip).0 / k;
            let mane = mane * (0.06 + 0.94 * smooth(12.0, 38.0, ear + p.w * 5.0));
            let far = smooth(
                -175.0 * k,
                -330.0 * k,
                m.y + 0.5 * m.z.min(0.0) + p.w * 30.0 * k,
            );
            let gold = vec3(0.430, 0.270, 0.128).lerp(vec3(0.045, 0.027, 0.018), far);
            let gold = if on_head(p, m, f) {
                vec3(0.520, 0.385, 0.235).lerp(
                    gold,
                    smooth(0.45, 1.0, face) * smooth(-115.0 * k, -190.0 * k, back),
                )
            } else {
                gold
            };
            blend(
                &mut c,
                gold * (1.0 + 1.6 * p.mottle),
                smooth(0.0, 0.8, mane),
            );
            hair += (0.055 + 0.050 * far) * mane;
        }
        Spot {
            colour: c,
            hair,
            rough: 0.64,
        }
    }

    /// Rows of dark dots the whiskers grow from, on a pale pad, and a pale lip.
    fn muzzle(
        &self,
        c: &mut Vec3,
        p: &Place,
        m: Vec3,
        f: &Face,
        white: Vec3,
        dots: f32,
        rise: f32,
    ) {
        let k = f.iris[0] / 37.0;
        let [pad, ahead, up] = f.pad;
        // White from beside the nose to the corner of the mouth.
        let [low, [_, end, _]] = [f.nose[1], f.corner];
        let near = smooth(
            low[2] + (rise + 11.0) * k,
            low[2] + rise * k,
            m.z - 0.25 * (m.y - ahead) + p.w * 2.0 * k,
        ) * smooth(end - 16.0 * k, end + 6.0 * k, m.y);
        let pads = smooth(
            31.0,
            23.0,
            m.distance(vec3(0.72 * pad, ahead - 4.0 * k, up)) / k,
        );
        blend(c, white, near * 0.9);
        let row = (m.z - up + 0.18 * (m.y - ahead)) / (7.2 * k);
        let line = (m.y + 0.6 * m.x) / (8.0 * k) + 0.5 * row.round();
        let dot = (row - row.round()).hypot(0.75 * (line - line.round()));
        blend(
            c,
            BLACK * 1.5,
            smooth(0.46, 0.32, dot) * near * pads * smooth(2.4, 1.6, row.abs()) * dots,
        );
    }

    /// The pale band that lies under the lower lid, and the dark line that
    /// runs down from the inner corner beside the nose.
    fn under_eye(
        &self,
        c: &mut Vec3,
        p: &Place,
        m: Vec3,
        f: &Face,
        pale: Vec3,
        share: f32,
        tear: f32,
    ) {
        let k = f.iris[0] / 37.0;
        let [eye, deep, level] = f.iris;
        let mid = vec3(eye, deep, level - 13.0 * k);
        let inner = along(m, vec3(0.74 * eye, deep + 10.0 * k, level - 17.0 * k), mid).0;
        let outer = along(m, mid, vec3(1.42 * eye, deep - 14.0 * k, level - 4.0 * k)).0;
        blend(
            c,
            pale,
            smooth(8.5, 3.5, inner.min(outer) / k + p.w * 2.0) * share,
        );
        let [root, end] = [
            vec3(0.60 * eye, deep + 17.0 * k, level - 13.0 * k),
            vec3(0.56 * eye, deep + 26.0 * k, level - 40.0 * k),
        ];
        let (d, t) = along(m, root, end);
        blend(
            c,
            BLACK * 2.0,
            smooth(4.2 - 2.0 * t, 1.2, d / k + p.w * 0.8) * (1.0 - 0.6 * t) * tear,
        );
    }

    /// Black stripes on orange and white; hardly any on the forelegs.
    fn tiger_at(&self, p: &Place, m: Vec3, f: &Face) -> Spot {
        let k = f.iris[0] / 37.0;
        let orange = vec3(0.420, 0.170, 0.042).lerp(vec3(0.370, 0.165, 0.052), self.tint);
        let white = vec3(0.68, 0.63, 0.55);
        let mut c = orange * (1.0 + 0.5 * p.mottle);
        let mut hair = 0.014;
        let q = p.q;
        let y = q.y + p.w * 0.012;
        // A stripe every step of `x`, as broad as `wide`, open in the middle
        // in places.
        let stripe = |x: f32, wide: f32, key: f32| {
            let off = (x - x.round()).abs();
            let own = noise(vec3(x.round() * 3.7, key * 2.2, 0.5), self.seed + 9);
            let w = (wide * (1.0 + 0.5 * own)).max(0.0);
            let open = smooth(0.15, 0.45, own) * smooth(0.45, 0.20, off / w.max(0.01));
            smooth(w + 0.045, w - 0.045, off) * smooth(0.02, 0.07, w) * (1.0 - 0.85 * open)
        };
        if in_tail(p.on) {
            blend(&mut c, white, smooth(0.2, -0.6, p.top) * 0.8);
            let run = q.z - 0.55 * q.y;
            let tip = smooth(-0.97, -1.02, run);
            blend(&mut c, BLACK, stripe(run / 0.062, 0.24, 0.0).max(tip));
        } else if on_head(p, m, f) {
            let [_, deep, level] = f.iris;
            let back = smooth(-85.0 * k, -190.0 * k, m.y);
            hair = 0.0045 + 0.010 * back;
            // Each side a little different.
            let sway = 2.6
                * vec2(
                    noise(p.q / (0.030 * k), self.seed + 4),
                    noise(p.q / (0.030 * k), self.seed + 5),
                );
            let at = seen(m, f) + sway + 0.7 * p.w * Vec2::ONE;
            // White over the eyes, in two patches, and on the cheeks.
            let patch = drawn(
                at,
                &[
                    &[[22.0, 36.0, 6.0], [29.0, 15.0, 4.2]],
                    &[[37.0, 43.0, 6.5], [48.0, 29.0, 6.5]],
                ],
            );
            blend(&mut c, white, patch * 0.95);
            let cheek = smooth(42.0, 64.0, at.x + 3.0 * p.w) * smooth(-14.0, -46.0, at.y);
            let strip =
                smooth(58.0, 66.0, at.x) * smooth(84.0, 74.0, at.x) * smooth(10.0, -12.0, at.y);
            blend(&mut c, white, cheek.max(strip * 0.75) * 0.95);
            self.under_eye(&mut c, p, m, f, white * 1.1, 1.0, 0.5);
            // The bridge goes over into grey towards the nose.
            let grey = smooth(deep + 30.0 * k, deep + 62.0 * k, m.y) * smooth(26.0, 8.0, at.x);
            blend(&mut c, vec3(0.250, 0.150, 0.085), grey * 0.35);
            self.muzzle(&mut c, p, m, f, white, 0.9, 1.0);
            blend(
                &mut c,
                white,
                smooth(f.corner[2] + 6.0 * k, f.corner[2] - 10.0 * k, m.z) * 0.95,
            );
            blend(&mut c, BLACK, drawn(at, TIGER_BLACK));
            // The ruff behind the cheeks.
            hair += 0.045
                * back
                * smooth(0.45 * f.cheek[0], 0.9 * f.cheek[0], m.x)
                * smooth(level + 20.0 * k, level - 10.0 * k, m.z);
        } else {
            let limb = p.on >= bone::LEGS;
            let fore = smooth(-0.10, 0.06, q.z);
            blend(
                &mut c,
                white,
                if limb {
                    0.0
                } else {
                    smooth(0.460, 0.400, y) * 0.95
                },
            );
            if limb {
                hair = 0.013 - 0.006 * smooth(0.34, 0.12, q.y);
                blend(&mut c, white, smooth(0.0, 0.60, p.inside) * 0.95);
            }
            if p.on == bone::NECK || p.on == bone::NAPE {
                blend(&mut c, white, smooth(0.10, 0.70, p.under) * 0.95);
            }
            // Upright on the flank, and turning to rings down the hind legs.
            let down = (0.60 - q.y).max(0.0);
            let turn = smooth(-0.16, -0.36, q.z) * 1.6 * down * down;
            let lower = if limb && q.z > -0.10 {
                1.3 * (0.45 - q.y).max(0.0)
            } else {
                0.0
            };
            let wave =
                0.020 * noise(vec3(q.z * 9.0, q.y * 7.0, 0.3), self.seed + 2) + 0.05 * (q.y - 0.55);
            let run = q.z - turn - lower + wave;
            let broken = noise(vec3(q.z * 16.0, q.y * 9.0, q.x.abs() * 9.0), self.seed + 3);
            let mut wide = 0.165 + 0.09 * broken;
            // The shoulder and the outside of the foreleg are nearly plain.
            let plain = smooth(0.12, 0.24, q.z) * smooth(0.62, 0.54, q.y) * smooth(0.42, 0.30, q.z);
            wide *= 1.0 - 0.9 * plain;
            if limb && q.z > -0.10 {
                wide *= 0.15 + 0.85 * smooth(0.10, 0.60, p.inside);
            }
            wide += 0.05 * smooth(0.30, 0.42, q.z);
            let step = 0.054 + 0.010 * fore;
            blend(&mut c, BLACK, stripe(run / step, wide, q.y * 5.0));
        }
        Spot {
            colour: c,
            hair,
            rough: 0.62,
        }
    }

    /// Rosettes on the body, spots on the head, the legs and the belly.
    fn leopard_at(&self, p: &Place, m: Vec3, f: &Face) -> Spot {
        let k = f.iris[0] / 37.0;
        let buff = vec3(0.480, 0.310, 0.145).lerp(vec3(0.450, 0.305, 0.165), self.tint);
        let white = vec3(0.66, 0.59, 0.48);
        let mut c = buff * (1.0 + 0.5 * p.mottle);
        let mut hair = 0.010;
        let q = p.q;
        let y = q.y + p.w * 0.012;
        if in_tail(p.on) {
            blend(&mut c, white, smooth(0.1, -0.6, p.top) * 0.8);
            let spots = smooth(0.42, 0.34, spots(q, 0.036, self.seed + 3));
            let run = q.z - 0.55 * q.y;
            let rings = smooth(0.30, 0.20, (run / 0.07 - (run / 0.07).round()).abs())
                * smooth(-0.78, -0.86, run)
                * smooth(-0.5, 0.0, p.top);
            blend(
                &mut c,
                BLACK * 1.2,
                spots.max(rings).max(smooth(-1.07, -1.11, run)),
            );
        } else if on_head(p, m, f) {
            hair = 0.0040 + 0.007 * smooth(-85.0 * k, -190.0 * k, m.y);
            let [eye, deep, level] = f.iris;
            self.under_eye(&mut c, p, m, f, white, 0.9, 0.95);
            let over = m.distance(vec3(0.90 * eye, deep + 2.0 * k, level + 21.0 * k)) / k;
            blend(&mut c, white, smooth(14.0, 6.0, over + p.w * 2.0) * 0.6);
            blend(
                &mut c,
                white,
                smooth(f.corner[2] + 8.0 * k, f.corner[2] - 10.0 * k, m.z) * 0.9,
            );
            // The bridge is plain, rusty, and greyer to the nose.
            let bridge = smooth(24.0 * k, 9.0 * k, m.x + p.w * 4.0 * k)
                * smooth(deep + 4.0 * k, deep + 30.0 * k, m.y + p.w * 4.0 * k);
            let grey = smooth(deep + 22.0 * k, deep + 50.0 * k, m.y + p.w * 5.0 * k);
            blend(
                &mut c,
                vec3(0.390, 0.215, 0.090).lerp(vec3(0.215, 0.145, 0.085), grey),
                bridge * 0.75,
            );
            let eyes = m.distance(Vec3::from_array(f.iris)) / k;
            let pads = smooth(
                30.0,
                38.0,
                m.distance(vec3(0.6 * f.pad[0], f.pad[1], f.pad[2])) / k,
            );
            let size = 6.4 * k + 4.4 * k * smooth(-60.0 * k, -150.0 * k, m.y);
            let marks = smooth(0.50, 0.40, spots(m, size, self.seed + 3) + 0.05 * p.w);
            blend(
                &mut c,
                BLACK,
                marks * (1.0 - bridge) * pads * smooth(17.0, 22.0, eyes),
            );
            self.muzzle(&mut c, p, m, f, buff.lerp(white, 0.55), 1.0, -4.0);
        } else {
            let limb = p.on >= bone::LEGS;
            let low = smooth(0.460, 0.400, y);
            if limb {
                hair = 0.010 - 0.004 * smooth(0.34, 0.12, q.y);
                blend(&mut c, white, smooth(0.10, 0.70, p.inside) * 0.9);
            } else {
                blend(&mut c, white, low * 0.95);
            }
            let neck = p.on == bone::NECK || p.on == bone::NAPE;
            if neck {
                blend(&mut c, white, smooth(0.20, 0.80, p.under) * 0.9);
            }
            // Solid spots down the legs, on the neck and under the belly.
            let solid = smooth(0.455, 0.435, q.y)
                .max(smooth(0.37, 0.39, q.z))
                .max(smooth(0.660, 0.680, q.y));
            let pitch = 0.040 - 0.012 * smooth(0.40, 0.15, q.y);
            let dots = smooth(
                0.47,
                0.39,
                spots(q, pitch - if neck { 0.006 } else { 0.0 }, self.seed + 5) + 0.04 * p.w,
            );
            // Rosettes, laid out along the body and round it.
            let round = vec3(q.z, q.x.abs().atan2(q.y - 0.53) * 0.155, 0.0);
            let (d, way, own) = cell(round, 0.056, self.seed + 6);
            let broken = noise(
                vec3(way.cos() * 1.35, way.sin() * 1.35, own * 40.0),
                self.seed + 7,
            );
            let ring =
                smooth(0.14, 0.08, (d - 0.31 - 0.05 * p.w).abs()) * smooth(-0.22, -0.08, broken);
            blend(
                &mut c,
                buff * vec3(0.72, 0.62, 0.52),
                smooth(0.36, 0.27, d) * (1.0 - solid) * 0.85,
            );
            blend(&mut c, BLACK, ring * (1.0 - solid));
            blend(&mut c, BLACK, dots * solid);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.60,
        }
    }

    /// Grey brown with small dark spots, striped cheeks and forehead, black
    /// bars inside the legs, and a short tail that is white below.
    fn bobcat_at(&self, p: &Place, m: Vec3, f: &Face) -> Spot {
        let k = f.iris[0] / 37.0;
        let brown = vec3(0.300, 0.212, 0.132).lerp(vec3(0.268, 0.206, 0.148), self.tint);
        let mut c = brown * (1.0 + 0.9 * p.mottle);
        let mut hair = 0.019;
        let q = p.q;
        let y = q.y + p.w * 0.012;
        if in_tail(p.on) {
            let run = (0.55 - q.z) / 0.04;
            let bars = smooth(0.30, 0.18, (run - run.round()).abs()) * 0.6;
            blend(
                &mut c,
                BLACK * 1.3,
                bars.max(smooth(-0.62, -0.66, q.z)) * smooth(-0.1, 0.3, p.top),
            );
            blend(&mut c, WHITE, smooth(0.0, -0.3, p.top));
        } else if on_head(p, m, f) {
            let back = smooth(-75.0 * k, -170.0 * k, m.y);
            hair = 0.0050 + 0.010 * back;
            let [_, _, level] = f.iris;
            let sway = 2.4
                * vec2(
                    noise(p.q / (0.026 * k), self.seed + 4),
                    noise(p.q / (0.026 * k), self.seed + 5),
                );
            let at = seen(m, f) + sway + p.w * Vec2::ONE;
            // White from the corner of the eye up over it, under it, and in
            // streaks on the cheeks.
            self.under_eye(&mut c, p, m, f, WHITE, 0.95, 0.6);
            let over = drawn(
                at,
                &[
                    &[
                        [19.0, 0.0, 1.4],
                        [23.0, 12.0, 2.6],
                        [31.0, 24.0, 2.6],
                        [37.0, 36.0, 1.0],
                    ],
                    &[[30.0, 19.0, 1.6], [44.0, 19.0, 2.2], [58.0, 12.0, 0.8]],
                ],
            );
            blend(&mut c, WHITE, over * 0.85);
            let streak = noise(vec3(at.x / 22.0, at.y / 5.0, 0.5), self.seed + 6);
            let cheek =
                smooth(34.0, 50.0, at.x) * smooth(-10.0, -24.0, at.y) * smooth(112.0, 88.0, at.x);
            blend(
                &mut c,
                WHITE * 0.85,
                cheek * smooth(-0.25, 0.35, streak) * 0.75,
            );
            let torn = smooth(-0.70, -0.20, noise(m / (8.0 * k), self.seed + 8));
            let torn = torn.max(smooth(20.0, 0.0, at.y));
            self.muzzle(&mut c, p, m, f, WHITE, 0.0, -2.0);
            blend(&mut c, BLACK * 1.5, drawn(at, BOBCAT_BLACK) * torn * 0.92);
            blend(
                &mut c,
                WHITE,
                smooth(f.corner[2] + 4.0 * k, f.corner[2] - 10.0 * k, m.z) * 0.9,
            );
            hair += 0.034
                * smooth(-60.0 * k, -120.0 * k, m.y)
                * smooth(0.55 * f.cheek[0], 0.95 * f.cheek[0], m.x)
                * smooth(level + 30.0 * k, level, m.z);
        } else {
            let limb = p.on >= bone::LEGS;
            let low = smooth(0.460, 0.400, y);
            blend(&mut c, brown * 0.62, smooth(0.60, 0.69, y) * 0.6);
            if limb {
                hair = 0.017 - 0.009 * smooth(0.34, 0.12, q.y);
                blend(&mut c, WHITE, smooth(0.10, 0.70, p.inside) * 0.75);
                // Black bars across the inside.
                let bar = q.y / 0.062;
                let bars = smooth(0.28, 0.16, (bar - bar.round()).abs())
                    * smooth(0.25, 0.60, p.inside)
                    * smooth(0.14, 0.18, q.y)
                    * smooth(0.42, 0.36, q.y);
                blend(&mut c, BLACK * 1.4, bars * 0.9);
            } else {
                blend(&mut c, WHITE, low * 0.9);
            }
            if p.on == bone::NECK || p.on == bone::NAPE {
                blend(&mut c, WHITE, smooth(0.20, 0.80, p.under) * 0.75);
            }
            let clear = 0.65 + 0.30 * smooth(0.50, 0.36, q.y);
            let dots = smooth(0.40, 0.26, spots(q, 0.034, self.seed + 5) + 0.05 * p.w);
            blend(&mut c, BLACK * 1.8, dots * clear);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.66,
        }
    }

    pub(crate) fn cat_ear(&self, who: Cat, across: f32, up: f32, inside: bool) -> Spot {
        let edge = smooth(0.72, 0.95, across.abs()).max(smooth(0.85, 1.0, up));
        let sand = vec3(0.29, 0.195, 0.115);
        let band = |from: f32, to: f32| {
            smooth(from - 0.06, from + 0.06, up) * smooth(to + 0.06, to - 0.06, up)
        };
        let (c, rim, hair) = if inside {
            // Bare and dark in the middle, long pale hair from both edges.
            let deep = smooth(0.60, 0.10, across.abs()) * smooth(0.95, 0.5, up);
            let hair = match who {
                Cat::Lion | Cat::Lioness => vec3(0.400, 0.285, 0.175),
                Cat::Leopard => vec3(0.460, 0.360, 0.250),
                _ => vec3(0.50, 0.42, 0.33),
            };
            let c = hair.lerp(vec3(0.120, 0.066, 0.050), deep * 0.30);
            let long = if matches!(who, Cat::Lion | Cat::Lioness) {
                0.046
            } else {
                0.022
            };
            (c, hair.lerp(WHITE, 0.4), long * (1.0 - 0.5 * up))
        } else {
            let dark = BLACK * 1.8;
            let c = match who {
                Cat::Puma => {
                    vec3(0.060, 0.044, 0.036).lerp(vec3(0.25, 0.170, 0.110), smooth(0.40, 0.0, up))
                }
                Cat::Lion | Cat::Lioness => sand.lerp(dark, band(0.20, 0.72) * 0.85),
                Cat::Tiger => dark.lerp(WHITE, band(0.40, 0.70) * smooth(0.75, 0.45, across.abs())),
                Cat::Leopard => dark.lerp(vec3(0.52, 0.42, 0.29), band(0.45, 0.72)),
                Cat::Bobcat => dark.lerp(WHITE * 0.85, band(0.35, 0.66)),
            };
            let rim = if who == Cat::Tiger || who == Cat::Bobcat {
                dark
            } else {
                vec3(0.40, 0.32, 0.24)
            };
            (
                c,
                rim,
                if matches!(who, Cat::Lion | Cat::Lioness) {
                    0.026
                } else {
                    0.006
                },
            )
        };
        // Short tufts on a bobcat's.
        let hair = if who == Cat::Bobcat {
            hair + 0.026 * smooth(0.95, 1.0, up)
        } else {
            hair
        };
        let rim = if who == Cat::Bobcat {
            rim.lerp(BLACK, smooth(0.90, 0.97, up))
        } else {
            rim
        };
        let own = noise(
            vec3(across * 6.0, up * 9.0, f32::from(u8::from(inside))),
            self.seed,
        );
        Spot {
            colour: c.lerp(rim, edge * 0.6) * (1.0 + 0.12 * own),
            hair: hair * self.size,
            rough: 0.66,
        }
    }
}

/// The bare nose: a broad triangle whose point runs down to the lip.
fn cat_nose(who: Cat, p: &Place, m: Vec3, f: &Face) -> Option<Spot> {
    let [top, low] = f.nose.map(|n| n[2]);
    let up = (m.z - low) / (top - low);
    let half = f.wing[0] * (0.12 + 0.92 * up.clamp(0.0, 1.0).powf(1.35));
    let back = f.nose[0][1] - 0.30 * f.wing[0] - 9.0 * smooth(0.4, 1.0, m.x / f.wing[0]);
    let over = top - 0.02 * f.wing[0] - 0.22 * m.x - m.z;
    let bare = (half - m.x + p.w * 0.6)
        .min(m.z - low + 2.0)
        .min(m.y - back)
        .min(over);
    (bare > 0.0).then(|| {
        let pink = match who {
            Cat::Puma => vec3(0.140, 0.052, 0.040),
            Cat::Lion | Cat::Lioness => vec3(0.034, 0.024, 0.021),
            Cat::Tiger => vec3(0.165, 0.068, 0.048),
            Cat::Leopard => vec3(0.095, 0.048, 0.038),
            Cat::Bobcat => vec3(0.190, 0.064, 0.048),
        };
        // Black where it meets the fur.
        let rim = smooth(0.24, 0.04, bare / f.wing[0]);
        // The nostrils run out and up in a dark comma.
        let hole = vec3(0.56 * f.wing[0], m.y, 0.45 * f.wing[2] + 0.55 * low);
        let comma = along(m, hole, hole + vec3(0.50, 0.0, 0.32) * f.wing[0]).0 / f.wing[0];
        let rim = rim
            .max(smooth(0.30, 0.12, comma))
            .max(0.6 * smooth(0.30, 0.0, up));
        Spot {
            colour: (pink * (1.0 + 0.7 * p.mottle)).lerp(BLACK * 1.3, 0.12 + 0.75 * rim),
            hair: 0.0,
            rough: 0.50,
        }
    })
}
