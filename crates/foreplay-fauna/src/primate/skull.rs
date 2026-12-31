//! The skull of an ape or a monkey, cut from the same marked places as its
//! face, with teeth and the two muscles that close the jaw.
//!
//! Millimetres of the head.

use super::head::Head;
use crate::coat::smooth;
use crate::shape::{cut, egg, join, limb, noise};
use bevy_math::{Vec3, vec3};

fn overlap(a: f32, b: f32, k: f32) -> f32 {
    -join(-a, -b, k)
}

/// One tooth: where it leaves the bone, its tip, and its half width.
#[derive(Clone, Copy, Debug)]
pub struct Tooth {
    pub root: Vec3,
    pub tip: Vec3,
    pub wide: f32,
}

impl Head {
    fn both(p: Vec3) -> Vec3 {
        vec3(p.x.abs(), p.y, p.z)
    }

    /// The row of teeth, seen from above: a place on it, `t` from the middle
    /// to the last molar.
    pub(super) fn row(&self, t: f32) -> Vec3 {
        let k = self.scale;
        let wide = 0.64 * self.mouth[1].x;
        let front = self.mouth[0].z - 11.0 * k;
        let back = self.eye.z - 22.0 * k;
        let turn = smooth(0.0, 0.36, t);
        vec3(wide * (turn * std::f32::consts::FRAC_PI_2).sin(), self.mouth[0].y, front - (front - back) * (0.10 * turn + 0.90 * ((t - 0.20) / 0.80).max(0.0)))
    }

    /// Teeth of the left half, upper ones first: two that cut, a long pointed
    /// one, two small and three big ones that grind.
    #[must_use]
    pub fn teeth(&self) -> Vec<Tooth> {
        let k = self.scale;
        let mut all = Vec::new();
        for upper in [true, false] {
            let s = if upper { -1.0 } else { 1.0 };
            for (i, (t, wide, long)) in [(0.05_f32, 5.0, 11.0), (0.16, 4.2, 10.0), (0.285, 6.2, 27.0), (0.41, 5.4, 9.0), (0.52, 5.6, 8.0), (0.65, 7.6, 8.0), (0.80, 8.0, 7.5), (0.95, 7.4, 7.0)].into_iter().enumerate() {
                let t = if upper { t } else { (t - 0.035).max(0.04) };
                let p = self.row(t);
                let long = long * k * if i == 2 && !upper { 0.8 } else { 1.0 };
                // The long upper one passes outside the lower.
                let out = if i == 2 { if upper { 5.5 } else { 1.0 } } else { 0.0 } * k;
                let root = p + vec3(out, -s * 6.0 * k, 0.0);
                all.push(Tooth { root, tip: root + vec3(0.0, s * long, if i < 2 { 1.5 * k } else { 0.0 }), wide: wide * k });
            }
        }
        all
    }

    /// Distance to the teeth.
    #[must_use]
    pub fn bite(&self, p: Vec3, teeth: &[Tooth]) -> f32 {
        let m = Self::both(p);
        teeth
            .iter()
            .map(|t| {
                let sharp = t.root.distance(t.tip) > 2.4 * t.wide;
                limb(m, t.root, t.tip, t.wide * 0.86, t.wide * if sharp { 0.22 } else { 0.62 })
            })
            .fold(f32::MAX, f32::min)
    }

    /// The brain's case alone. It is lower than the flesh over it where the
    /// jaw's muscles are big: middle and radii.
    fn cased(&self) -> [Vec3; 2] {
        let [at, r, _] = self.forms[0];
        let over = self.strength();
        [at - vec3(0.0, 0.26 * r.y * over, 0.0), r * vec3(0.90 - 0.14 * over, 0.93 - 0.12 * over, 0.95)]
    }

    /// How big the jaw's muscles are, 0 to 1: how far the flesh stands over
    /// the brain's case tells.
    fn strength(&self) -> f32 {
        let [at, r, _] = self.forms[0];
        (-self.bulk(at + Vec3::Y * r.y) / (40.0 * self.scale)).clamp(0.0, 1.0)
    }

    /// Distance to the skull without its jaw.
    #[must_use]
    pub fn skull(&self, p: Vec3) -> f32 {
        let k = self.scale;
        let m = Self::both(p);
        let flesh = self.bulk(m);
        let ball = self.ball;
        let [case, size] = self.cased();
        let mut d = egg(p - case, size);
        // The head is drawn in behind the eyes, then the brow stands before it.
        let brow = self.brow.map(|b| b - vec3(0.0, 1.0, 3.5) * k);
        d = join(d, limb(m, vec3(0.30 * brow[1].x, brow[1].y - 4.0 * k, brow[1].z - 12.0 * k), case + vec3(0.25 * size.x, 0.2 * size.y, 0.45 * size.z), 11.0 * k, 24.0 * k), 14.0 * k);
        // A crest along the middle where strong jaws need hold, and one across
        // behind it.
        let behind = smooth(brow[0].z - 14.0 * k, brow[0].z - 60.0 * k, m.z);
        let strong = self.strength();
        let keel = overlap((m.x - 2.4 * k).max(flesh + (36.0 - 12.0 * behind) * k), (m.z - brow[0].z + 10.0 * k).max(case.y - m.y).max(m.y - case.y - size.y - (6.0 + (28.0 + 22.0 * strong) * behind) * k), 9.0 * k);
        let back = case.z - 0.80 * size.z + 0.22 * (m.y - case.y);
        // It ends where it meets the one across.
        let keel = overlap(keel, (back - m.z).max(egg(p - case, size) - (24.0 + 20.0 * strong) * k), 7.0 * k);
        d = join(d, keel, 12.0 * k);
        let wings = overlap(((m.z - back).abs() - 2.4 * k).max(flesh + 26.0 * k), (case.y - 0.45 * size.y - m.y).max(m.y - case.y - size.y - (34.0 + 22.0 * strong) * k + 0.55 * size.y * (m.x / (0.8 * size.x)).powi(2)), 9.0 * k);
        // Plates of bone, no further from the case than they grow.
        let wings = overlap(wings, egg(p - case, size) - (22.0 + 18.0 * strong) * k, 7.0 * k);
        d = join(d, wings, 12.0 * k);
        // The bar over the eyes.
        let thick = self.brow_thick.map(|r| 0.74 * r);
        let bar = join(limb(m, brow[0], brow[1], thick[0], thick[1]), limb(m, brow[1], brow[2], thick[1], thick[2]), 5.0 * k);
        d = join(d, bar, 12.0 * k);

        // One broad plate from the sockets down to the teeth.
        let rim = self.brow[2] + vec3(-3.0, -4.0, -6.0) * k;
        let out = self.corners[1].x;
        let cheek = vec3(1.02 * out, -2.25 * ball, self.eye.z - 0.25 * ball);
        let ear = vec3(self.ear.x * 0.84, self.ear.y - 0.42 * self.ear_size.x.min(48.0 * k) - 28.0 * strong * k, self.ear.z + 20.0 * k);
        let bow = cheek.lerp(ear, 0.5) + vec3(9.0, -1.0, 0.0) * k;
        let canine = self.row(0.30);
        let grind = self.row(0.90);
        let gum = self.mouth[0].y + 17.0 * k;
        let mut face = limb(m, vec3(0.0, 0.5 * ball, self.eye.z + 0.45 * ball), self.bridge[0].lerp(self.bridge[1], 0.5) - Vec3::Z * 7.0 * k, 0.55 * ball, 7.0 * k);
        face = join(face, limb(m, rim, cheek, 7.0 * k, 11.0 * k), 9.0 * k);
        face = join(face, limb(m, vec3(0.30 * out, -1.95 * ball, self.eye.z + 0.25 * ball), cheek, 9.5 * k, 11.5 * k), 10.0 * k);
        let root = vec3(canine.x - 4.0 * k, gum + 2.0 * k, canine.z - 12.0 * k);
        face = join(face, limb(m, vec3(0.42 * out, -2.3 * ball, self.eye.z - 4.0 * k), root, 15.0 * k, 13.0 * k), 13.0 * k);
        face = join(face, limb(m, cheek + vec3(-10.0, -6.0, -6.0) * k, vec3(grind.x - 1.0 * k, gum + 1.0 * k, 0.5 * (grind.z + canine.z)), 16.0 * k, 12.0 * k), 20.0 * k);
        face = join(face, limb(m, root, vec3(grind.x - 1.0 * k, gum, grind.z), 11.0 * k, 10.0 * k), 9.0 * k);
        face = join(face, egg(m - vec3(0.0, gum, self.row(0.0).z - 9.0 * k), vec3(canine.x + 1.0 * k, 15.0 * k, 12.0 * k)), 10.0 * k);
        // Bone behind the sockets and the nose.
        face = join(face, egg(m - vec3(0.0, -0.9 * ball, self.eye.z - 2.3 * ball), vec3(0.86 * out, 2.3 * ball, 1.25 * ball)), 6.0 * k);
        face = join(face, limb(m, vec3(0.0, -1.0 * ball, self.eye.z - 2.0 * ball), vec3(0.0, gum + 14.0 * k, canine.z - 44.0 * k), 0.9 * ball, 0.8 * canine.x), 10.0 * k);
        // The outer wall of the sockets.
        face = join(face, limb(m, rim - vec3(4.0, 8.0, 12.0) * k, vec3(0.55 * size.x, -0.7 * ball, self.eye.z - 3.2 * ball), 6.5 * k, 9.0 * k), 12.0 * k);
        // The roof of the mouth.
        face = join(face, limb(m, vec3(0.0, gum + 8.0 * k, canine.z - 18.0 * k), vec3(0.0, gum + 10.0 * k, grind.z), 0.55 * canine.x, 0.6 * canine.x), 12.0 * k);
        // Swellings of the bone beside a long snout.
        if let Some(([a, b], thick)) = self.swell {
            let snout = vec3(0.0, gum + 16.0 * k, canine.z - 12.0 * k);
            face = join(face, limb(m, vec3(0.0, -0.9 * ball, self.eye.z - 0.4 * ball), snout, 1.35 * ball, 0.85 * canine.x), 8.0 * k);
            let lower = vec3(-0.35 * thick, 0.0, -1.0 * thick);
            face = join(face, limb(m, a + lower, b + lower, 0.42 * thick, 0.40 * thick), 9.0 * k);
        }
        face = overlap(face, self.mouth[0].y + 6.0 * k - m.y, 4.0 * k);
        d = join(d, face, 9.0 * k);
        d = join(d, join(limb(m, cheek, bow, 9.0 * k, 6.0 * k), limb(m, bow, ear, 6.0 * k, 7.5 * k), 5.0 * k), 8.0 * k);
        // Where it joins the case before and over the ear, and the bump behind.
        d = join(d, limb(m, ear, ear + vec3(-12.0, 0.0, -24.0) * k, 7.0 * k, 12.0 * k), 10.0 * k);
        d = join(d, egg(m - vec3(0.72 * size.x, case.y - 0.85 * size.y, self.ear.z - 6.0 * k), vec3(12.0, 16.0, 14.0) * k), 9.0 * k);

        // Sockets run back and inward to a point.
        let e = m - self.eye;
        let socket = limb(e, vec3(0.16, 0.10, 1.9) * ball, vec3(-0.40, 0.0, -1.5) * ball, 1.55 * ball, 0.45 * ball);
        d = cut(d, socket, 3.0 * k);
        // The nose is an open pear, wide below.
        let pear = limb(vec3(m.x, m.y, 0.0), vec3(0.0, 0.46 * self.mouth[0].y, 0.0), vec3(0.0, 0.63 * self.mouth[0].y, 0.0), 0.30 * ball + 1.5 * k, 0.36 * ball + 8.0 * k);
        let deep = self.eye.z - 1.0 * ball - m.z;
        d = cut(d, pear.max(deep), 2.5 * k);
        // Grain of the bone.
        d + 0.5 * k * noise(p * 0.06 / k) + 0.22 * k * noise(p * 0.25 / k)
    }

    /// Where the lower jaw turns.
    pub(super) fn hinge(&self) -> Vec3 {
        let k = self.scale;
        vec3(self.ear.x * 0.80, self.ear.y - 0.66 * self.ear_size.x.min(48.0 * k) - 30.0 * self.strength() * k, self.ear.z + 24.0 * k)
    }

    /// Distance to the lower jaw.
    #[must_use]
    pub fn jaw(&self, p: Vec3) -> f32 {
        let k = self.scale;
        let m = Self::both(p);
        let row = self.row(0.25);
        let gum = self.mouth[0].y - 10.0 * k;
        let base = self.chin();
        let deep = 0.5 * (gum - base);
        let strong = self.strength();
        let hinge = self.hinge();
        let angle = vec3(self.row(1.0).x + 15.0 * k, base + (0.75 + 0.45 * strong) * deep, self.ear.z + (34.0 - 22.0 * strong) * k);
        // The body: a deep bar on each side that meets at the chin.
        let bar = |a: Vec3, b: Vec3, high: [f32; 2], thick: f32| {
            let way = b - a;
            let t = ((m - a).dot(way) / way.length_squared()).clamp(0.0, 1.0);
            let off = m - a - way * t;
            let side = way.cross(Vec3::Y).normalize_or(Vec3::X);
            let across = off.dot(side);
            let up = (off - side * across).length();
            ((across / thick).hypot(up / (high[0] + (high[1] - high[0]) * t)) - 1.0) * thick
        };
        let mid = vec3(row.x + 0.5 * k, gum - deep, row.z - 12.0 * k);
        let far = vec3(self.row(1.0).x + 6.0 * k, gum - 0.92 * deep, self.row(1.0).z - 4.0 * k);
        let chin = vec3(0.0, gum - 1.02 * deep, row.z + 1.0 * k);
        let mut d = join(egg(m - chin, vec3(row.x + 0.5 * k, deep, 10.5 * k)), bar(mid, far, [deep, 0.98 * deep], (8.0 + 2.5 * self.strength()) * k), 9.0 * k);
        // The branch goes up behind the teeth: broad, thin, two horns on top.
        let up = hinge - vec3(2.0, 4.0, -8.0) * k;
        let way = (up - angle).normalize_or(Vec3::Y);
        let long = up.distance(angle);
        let ahead = (Vec3::Z - way * way.z).normalize_or(Vec3::Z);
        let flat = way.cross(ahead);
        let q = m - angle;
        let (h, w, t) = (q.dot(way), q.dot(ahead), q.dot(flat));
        let half = (0.17 + 0.06 * strong) * long + 5.0 * k;
        // Rounded at its corners, wider below.
        let (u, v) = ((h - 0.46 * long) / (0.60 * long), (w - 0.30 * half + 0.10 * h) / (half * (1.12 - 0.22 * h / long - 0.10 * strong * smooth(0.3, 0.0, h / long))));
        let edge = ((u.abs().powi(3) + v.abs().powi(3)).cbrt() - 1.0) * half;
        // Hollow where the muscles hold.
        let hollow = 1.6 * strong * k * (-(1.8 * u).powi(2) - (1.8 * v).powi(2)).exp();
        let plate = overlap(edge, t.abs() + hollow - (3.4 + (1.5 + 1.2 * strong) * smooth(0.4, 1.0, v.abs().max(u.abs()))) * k, 4.0 * k);
        d = join(d, plate, 11.0 * k);
        d = join(d, limb(m, up, hinge, 6.0 * k, 6.5 * k), 5.0 * k);
        // The notch between the horns.
        let notch = vec3(0.0, h - 1.12 * long, w - 0.45 * half).length() - 0.50 * half;
        d = cut(d, notch, 3.0 * k);
        // Never out of the flesh of the chin; behind it the throat hides more.
        let throat = smooth(row.z - 10.0 * k, angle.z + 30.0 * k, m.z);
        d = overlap(d, self.bulk(m) + (3.0 - 21.0 * throat) * k, 8.0 * k);
        d + 0.4 * k * noise(p * 0.07 / k)
    }

    /// Lowest place of the chin's flesh.
    fn chin(&self) -> f32 {
        let f = self.forms.iter().filter(|f| f[0].x < 1.0 && f[0].z > self.eye.z).map(|f| f[0].y - 0.82 * f[1].y).fold(f32::MAX, f32::min);
        f.min(1.12 * self.mouth[0].y)
    }

    /// The fan from the crest under the arch to the jaw.
    #[must_use]
    pub fn temple(&self, p: Vec3) -> f32 {
        let k = self.scale;
        let m = Self::both(p);
        let arch = -2.4 * self.ball;
        let behind = self.forms[0][0].z - 0.62 * self.forms[0][1].z - m.z;
        let place = overlap(overlap(m.z - self.eye.z + 15.0 * k, behind, 8.0 * k), overlap(arch - m.y, 3.0 * k - m.x, 3.0 * k), 6.0 * k);
        // No thicker than it is, whatever pads the cheeks carry.
        let thick = overlap(self.bulk(m) + 7.0 * k, self.skull(p) - 24.0 * k, 8.0 * k);
        overlap(thick, place, 6.0 * k)
    }

    /// The one from the arch to the angle of the jaw.
    #[must_use]
    pub fn chew(&self, p: Vec3) -> f32 {
        let k = self.scale;
        let m = Self::both(p);
        let cheek = vec3(self.corners[1].x * 1.12, -3.0 * self.ball, self.eye.z - 1.4 * self.ball);
        let ear = vec3(self.ear.x * 0.90, -3.0 * self.ball, self.ear.z + 30.0 * k);
        let angle = vec3(self.row(1.0).x + 18.0 * k, self.mouth[1].y - 6.0 * k, self.ear.z + 40.0 * k);
        // A broad flat sheet, under the skin of the cheek.
        let band = |t: f32, z: f32| limb(m, cheek.lerp(ear, t), angle + Vec3::Z * z * k, 12.0 * k, 14.0 * k);
        let all = join(join(band(0.0, 22.0), band(0.35, 4.0), 14.0 * k), band(0.70, -14.0), 14.0 * k);
        overlap(all, self.bulk(m) + 4.0 * k, 6.0 * k)
    }
}
