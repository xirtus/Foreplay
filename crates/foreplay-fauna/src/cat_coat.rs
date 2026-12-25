//! Coats of the cats.

use crate::cats::{Face, in_tail};
use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone, dice};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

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
fn cell(q: Vec3, size: f32, seed: u64) -> (f32, f32, f32) {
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
        let off = q - n - vec3(0.2 + 0.6 * own(1), 0.2 + 0.6 * own(2), if flat { 0.0 } else { 0.2 + 0.6 * own(3) });
        let d = off.length();
        if d < best.0 {
            best = (d, off.y.atan2(off.x), own(4));
        }
    }
    best
}

/// Whether a place wears the coat of the head: that runs on over the crown,
/// where the skin already moves with the neck.
fn on_head(p: &Place, m: Vec3, f: &Face) -> bool {
    matches!(p.on, bone::HEAD | bone::EAR_L | bone::EAR_R) || matches!(p.on, bone::NAPE | bone::NECK) && m.y > f.crown[1] - 1.1 * f.iris[0] && m.z > 0.2 * f.crown[2]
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
        let (tip, poll) = (Vec3::from_array(f.tip), Vec3::from_array(crate::plan::Plan::poll(f)));
        let (way, mm) = ((b.head - b.tail) / size, poll - tip);
        let (a, k) = (way.y.atan2(-way.z) - mm.z.atan2(-mm.y), mm.length() / way.length());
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
            blend(&mut spot.colour, BLACK, smooth(6.0 * k, 2.5 * k, d + p.w * k) * (0.95 - 0.6 * t));
            // Dark lips.
            let [lip, corner] = [f.lip, f.corner].map(Vec3::from_array);
            let lips = along(m, lip - vec3(0.0, 6.0 * k, 0.0), lip.lerp(corner, 0.7)).0;
            blend(&mut spot.colour, BLACK * 1.4, smooth(3.0 * k, 1.2 * k, lips) * 0.8);
        }
        spot
    }

    /// Tawny over white, no marks but a dark muzzle, ears and tip of the tail.
    fn puma_at(&self, p: &Place, m: Vec3, f: &Face) -> Spot {
        let tawny = vec3(0.262, 0.193, 0.137).lerp(vec3(0.242, 0.194, 0.152), self.tint);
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
            blend(&mut c, vec3(0.170, 0.128, 0.098), middle * smooth(-62.0, -30.0, m.y) * 0.45);
            let line = smooth(5.0, 1.0, m.x + p.w * 1.5) * smooth(80.0, 93.0, m.z);
            blend(&mut c, BLACK * 3.0, line * 0.55);
            // Grey and pale round the eyes and down the sides of the face.
            let [eye, deep, level] = f.iris;
            let grey = vec3(0.420, 0.355, 0.285);
            let side = smooth(16.0, 30.0, m.x + p.w * 3.0) * smooth(level + 34.0, level + 6.0, m.z + p.w * 4.0) * smooth(-118.0, -78.0, m.y);
            blend(&mut c, grey, side * 0.50);
            let over = m.distance(vec3(0.86 * eye, deep + 6.0, level + 21.0));
            blend(&mut c, WHITE, smooth(17.0, 5.0, over + p.w * 2.0) * 0.50);
            let under = along(m, vec3(0.62 * eye, deep + 26.0, level - 22.0), vec3(1.25 * eye, deep - 20.0, level - 24.0)).0;
            blend(&mut c, pale * 1.05, smooth(20.0, 6.0, under + p.w * 2.0) * 0.75);
            // White lips and chin, and the black patch where the whiskers end.
            let white = smooth(21.0, 12.0, m.z - 0.45 * m.y.min(8.0) + p.w * 2.0) * smooth(-54.0, -36.0, m.y);
            blend(&mut c, WHITE, white);
            blend(&mut c, WHITE, smooth(-8.0, -20.0, m.z + p.w * 2.0) * 0.80);
            let knee = vec3(36.0, -14.0, 17.0);
            let (high, t) = along(m, vec3(21.0, -12.0, 29.0), knee);
            let low = along(m, knee, vec3(46.0, -30.0, -8.0)).0;
            blend(&mut c, BLACK * 2.2, smooth(11.0, 4.0, high + p.w * 2.0) * (0.60 + 0.25 * t));
            blend(&mut c, BLACK * 1.8, smooth(10.0, 4.0, low + p.w * 2.0) * 0.85);
            // The cheek behind it goes over into the tawny of the neck.
            let cheek = smooth(-50.0, -80.0, m.y) * smooth(26.0, 0.0, m.z) * smooth(-50.0, -10.0, m.z);
            blend(&mut c, pale, cheek * 0.70);
        } else {
            // Darker and redder along the back, white below.
            blend(&mut c, tawny * vec3(0.70, 0.62, 0.56), smooth(0.60, 0.69, y) * 0.65);
            let limb = p.on >= bone::LEGS;
            let low = smooth(0.440, 0.385, y);
            if limb {
                hair = 0.014 - 0.006 * smooth(0.34, 0.12, p.q.y);
                blend(&mut c, WHITE, smooth(0.15, 0.80, p.inside) * smooth(0.12, 0.30, y) * 0.60);
                blend(&mut c, pale, smooth(0.26, 0.05, y) * 0.40);
            } else if p.on == bone::NECK || p.on == bone::NAPE {
                hair = crest;
                blend(&mut c, tawny * vec3(0.84, 0.87, 0.92), ash);
                let breast = smooth(0.40, 0.54, p.q.z + 0.02 * p.w);
                blend(&mut c, WHITE, smooth(0.15, 0.85, p.under + 0.10 * p.w) * breast * 0.70);
            } else {
                blend(&mut c, WHITE, low * 0.85);
                hair += 0.012 * low;
            }
        }
        Spot { colour: c, hair, rough: 0.62 }
    }

    /// Sand with a paler belly. The male has a mane, blond round the face and
    /// nearly black behind and below.
    fn lion_at(&self, p: &Place, m: Vec3, f: &Face, male: bool) -> Spot {
        let k = f.iris[0] / 37.0;
        let sand = vec3(0.430, 0.300, 0.172).lerp(vec3(0.385, 0.275, 0.170), self.tint);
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
            let smear = smooth(20.0 * k, 5.0 * k, m.x + p.w * 5.0 * k) * smooth(level + 12.0 * k, level + 34.0 * k, m.z);
            blend(&mut c, vec3(0.110, 0.078, 0.054), smear * 0.55);
            // Pale over the inner corner of the eye with a brown spot in it,
            // and pale under it.
            let over = m.distance(vec3(0.62 * eye, deep + 10.0 * k, level + 24.0 * k)) / k;
            blend(&mut c, pale, smooth(15.0, 7.0, over + p.w * 2.0) * 0.8);
            blend(&mut c, vec3(0.20, 0.105, 0.050), smooth(6.5, 3.0, over + p.w) * 0.6);
            let (d, _) = along(m, vec3(0.70 * eye, deep + 22.0 * k, level - 17.0 * k), vec3(1.28 * eye, deep - 18.0 * k, level - 13.0 * k));
            blend(&mut c, pale.lerp(WHITE, 0.5), smooth(17.0, 1.0, d / k + p.w * 4.0) * 0.55);
            self.muzzle(&mut c, p, m, f, pale, 0.85);
            blend(&mut c, WHITE, smooth(f.corner[2], f.corner[2] - 14.0 * k, m.z) * 0.75);
        } else {
            blend(&mut c, sand * 0.72, smooth(0.60, 0.69, y) * 0.55);
            blend(&mut c, pale, if p.on >= bone::LEGS { smooth(0.30, 0.05, y) * 0.35 } else { smooth(0.440, 0.385, y) * 0.60 });
            if p.on >= bone::LEGS {
                hair = 0.009 - 0.003 * smooth(0.34, 0.12, p.q.y);
                blend(&mut c, pale, smooth(0.15, 0.80, p.inside) * 0.5);
            }
        }
        if male && !in_tail(p.on) {
            // How far behind the face a place is, and whether it is his mane's.
            let face = smooth(-92.0 * k, -150.0 * k, m.y + 0.45 * (m.x - 40.0 * k) + 0.55 * (m.z - 30.0 * k).min(0.0) + p.w * 10.0 * k);
            let end = smooth(0.13, 0.25, p.q.z + 0.35 * (0.52 - p.q.y).max(-0.12) + p.w * 0.03);
            let body = if p.on >= bone::LEGS { end * smooth(0.40, 0.50, p.q.y) } else { end };
            let mane = if on_head(p, m, f) { face } else { body };
            // His ears stand clear of it.
            let [root, tip] = f.ear.map(Vec3::from_array);
            let ear = along(m, root, tip).0 / k;
            let mane = mane * (0.06 + 0.94 * smooth(20.0, 58.0, ear + p.w * 5.0));
            let far = smooth(-150.0 * k, -290.0 * k, m.y + 0.5 * m.z.min(0.0) + p.w * 30.0 * k);
            let gold = vec3(0.300, 0.165, 0.066).lerp(vec3(0.040, 0.024, 0.016), far);
            blend(&mut c, gold * (1.0 + 1.6 * p.mottle), smooth(0.0, 0.5, mane));
            hair += (0.055 + 0.050 * far) * mane;
        }
        Spot { colour: c, hair, rough: 0.64 }
    }

    /// Rows of dark dots the whiskers grow from, on a pale pad, and a pale lip.
    fn muzzle(&self, c: &mut Vec3, p: &Place, m: Vec3, f: &Face, white: Vec3, dots: f32) {
        let k = f.iris[0] / 37.0;
        let [pad, ahead, up] = f.pad;
        // White from beside the nose to the corner of the mouth.
        let [low, [_, end, _]] = [f.nose[1], f.corner];
        let near = smooth(low[2] + 9.0 * k, low[2] - 1.0 * k, m.z - 0.25 * (m.y - ahead) + p.w * 2.0 * k) * smooth(end - 16.0 * k, end + 6.0 * k, m.y);
        let pads = smooth(31.0, 23.0, m.distance(vec3(0.72 * pad, ahead - 4.0 * k, up)) / k);
        blend(c, white, near * 0.9);
        let row = (m.z - up + 0.18 * (m.y - ahead)) / (7.2 * k);
        let line = (m.y + 0.6 * m.x) / (8.0 * k) + 0.5 * row.round();
        let dot = (row - row.round()).hypot(1.25 * (line - line.round()));
        blend(c, BLACK * 1.5, smooth(0.46, 0.32, dot) * near * pads * smooth(2.4, 1.6, row.abs()) * dots);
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
            let [eye, deep, level] = f.iris;
            let back = smooth(-85.0 * k, -190.0 * k, m.y);
            hair = 0.0045 + 0.010 * back;
            // White over the eyes, on the cheeks, the pads and the chin.
            let over = m.distance(vec3(0.95 * eye, deep - 2.0 * k, level + 22.0 * k)) / k;
            blend(&mut c, white, smooth(21.0, 11.0, over + p.w * 4.0) * 0.95);
            let (d, _) = along(m, vec3(0.95 * eye, deep + 10.0 * k, level - 19.0 * k), vec3(1.75 * eye, deep - 52.0 * k, level - 34.0 * k));
            blend(&mut c, white, smooth(17.0, 7.0, d / k + p.w * 3.0) * 0.95);
            let (d, _) = along(m, vec3(1.15 * eye, deep, level - 30.0 * k), vec3(1.1 * f.pad[0], f.pad[1] - 14.0 * k, f.pad[2] + 10.0 * k));
            blend(&mut c, white, smooth(17.0, 7.0, d / k + p.w * 3.0) * 0.9);
            self.muzzle(&mut c, p, m, f, white, 0.9);
            blend(&mut c, white, smooth(f.corner[2] + 6.0 * k, f.corner[2] - 10.0 * k, m.z) * 0.95);
            // Bars across the forehead, meeting in the middle.
            let up = (0.80 * (m.z - level) - 0.60 * (m.y - deep)) / k;
            let bent = up - 0.30 * m.x / k + 5.0 * noise(vec3(m.x, m.y, 0.0) / (22.0 * k), self.seed + 4);
            let bars = stripe(bent / 13.5, 0.29 + 0.12 * noise(m / (17.0 * k), self.seed + 5), m.x / (15.0 * k));
            blend(&mut c, BLACK, bars * smooth(13.0, 19.0, up) * smooth(1.95 * eye, 1.55 * eye, m.x));
            // Arcs round the outer side of the eye and down the cheeks.
            let from = m - Vec3::from_array(f.iris);
            let r = from.length() / k + 4.0 * noise(m / (24.0 * k), self.seed + 6);
            let side = smooth(13.0 * k, 0.0, from.y + 0.35 * from.z) * smooth(20.0, 27.0, r) * smooth(30.0, 12.0, up);
            let arcs = stripe(r / 17.0, 0.29 + 0.16 * noise(m / (20.0 * k), self.seed + 7), from.z / (24.0 * k));
            blend(&mut c, BLACK, arcs * side);
            // The ruff behind the cheeks.
            hair += 0.045 * back * smooth(0.45 * f.cheek[0], 0.9 * f.cheek[0], m.x) * smooth(level + 20.0 * k, level - 10.0 * k, m.z);
        } else {
            let limb = p.on >= bone::LEGS;
            let fore = smooth(-0.10, 0.06, q.z);
            blend(&mut c, white, if limb { 0.0 } else { smooth(0.460, 0.400, y) * 0.95 });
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
            let lower = if limb && q.z > -0.10 { 1.3 * (0.45 - q.y).max(0.0) } else { 0.0 };
            let wave = 0.020 * noise(vec3(q.z * 9.0, q.y * 7.0, 0.3), self.seed + 2) + 0.05 * (q.y - 0.55);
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
        Spot { colour: c, hair, rough: 0.62 }
    }

    /// Rosettes on the body, spots on the head, the legs and the belly.
    fn leopard_at(&self, p: &Place, m: Vec3, f: &Face) -> Spot {
        let k = f.iris[0] / 37.0;
        let buff = vec3(0.440, 0.315, 0.175).lerp(vec3(0.410, 0.305, 0.190), self.tint);
        let white = vec3(0.66, 0.59, 0.48);
        let mut c = buff * (1.0 + 0.5 * p.mottle);
        let mut hair = 0.010;
        let q = p.q;
        let y = q.y + p.w * 0.012;
        if in_tail(p.on) {
            blend(&mut c, white, smooth(0.1, -0.6, p.top) * 0.8);
            let spots = smooth(0.42, 0.34, spots(q, 0.036, self.seed + 3));
            let run = q.z - 0.55 * q.y;
            let rings = smooth(0.30, 0.20, (run / 0.07 - (run / 0.07).round()).abs()) * smooth(-0.78, -0.86, run) * smooth(-0.5, 0.0, p.top);
            blend(&mut c, BLACK * 1.2, spots.max(rings).max(smooth(-1.07, -1.11, run)));
        } else if on_head(p, m, f) {
            hair = 0.0040 + 0.007 * smooth(-85.0 * k, -190.0 * k, m.y);
            let [eye, deep, level] = f.iris;
            let (d, _) = along(m, vec3(0.80 * eye, deep + 12.0 * k, level - 18.0 * k), vec3(1.40 * eye, deep - 26.0 * k, level - 20.0 * k));
            blend(&mut c, white, smooth(17.0, 6.0, d / k + p.w * 3.0) * 0.9);
            let over = m.distance(vec3(0.90 * eye, deep + 2.0 * k, level + 21.0 * k)) / k;
            blend(&mut c, white, smooth(14.0, 6.0, over + p.w * 2.0) * 0.6);
            blend(&mut c, white, smooth(f.corner[2] + 8.0 * k, f.corner[2] - 10.0 * k, m.z) * 0.9);
            // The bridge is plain and grey.
            let bridge = smooth(23.0 * k, 15.0 * k, m.x) * smooth(deep + 4.0 * k, deep + 30.0 * k, m.y + p.w * 4.0 * k);
            blend(&mut c, vec3(0.255, 0.185, 0.115), bridge * 0.8);
            let eyes = m.distance(Vec3::from_array(f.iris)) / k;
            let pads = smooth(30.0, 38.0, m.distance(vec3(0.6 * f.pad[0], f.pad[1], f.pad[2])) / k);
            let size = 6.4 * k + 4.4 * k * smooth(-60.0 * k, -150.0 * k, m.y);
            let marks = smooth(0.50, 0.40, spots(m, size, self.seed + 3) + 0.05 * p.w);
            blend(&mut c, BLACK, marks * (1.0 - bridge) * pads * smooth(17.0, 22.0, eyes));
            self.muzzle(&mut c, p, m, f, white, 1.0);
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
            let solid = smooth(0.455, 0.435, q.y).max(smooth(0.37, 0.39, q.z)).max(smooth(0.660, 0.680, q.y));
            let pitch = 0.040 - 0.012 * smooth(0.40, 0.15, q.y);
            let dots = smooth(0.47, 0.39, spots(q, pitch - if neck { 0.006 } else { 0.0 }, self.seed + 5) + 0.04 * p.w);
            // Rosettes, laid out along the body and round it.
            let round = vec3(q.z, q.x.abs().atan2(q.y - 0.53) * 0.155, 0.0);
            let (d, way, own) = cell(round, 0.056, self.seed + 6);
            let broken = noise(vec3(way.cos() * 1.35, way.sin() * 1.35, own * 40.0), self.seed + 7);
            let ring = smooth(0.17, 0.10, (d - 0.35 - 0.06 * p.w).abs()) * smooth(-0.22, -0.08, broken);
            blend(&mut c, buff * vec3(0.72, 0.62, 0.52), smooth(0.40, 0.30, d) * (1.0 - solid) * 0.85);
            blend(&mut c, BLACK, ring * (1.0 - solid));
            blend(&mut c, BLACK, dots * solid);
        }
        Spot { colour: c, hair, rough: 0.60 }
    }

    /// Grey brown with small dark spots, striped cheeks and forehead, black
    /// bars inside the legs, and a short tail that is white below.
    fn bobcat_at(&self, p: &Place, m: Vec3, f: &Face) -> Spot {
        let k = f.iris[0] / 37.0;
        let brown = vec3(0.262, 0.202, 0.145).lerp(vec3(0.240, 0.198, 0.155), self.tint);
        let mut c = brown * (1.0 + 0.9 * p.mottle);
        let mut hair = 0.019;
        let q = p.q;
        let y = q.y + p.w * 0.012;
        if in_tail(p.on) {
            let run = (0.55 - q.z) / 0.04;
            let bars = smooth(0.30, 0.18, (run - run.round()).abs()) * 0.6;
            blend(&mut c, BLACK * 1.3, bars.max(smooth(-0.62, -0.66, q.z)) * smooth(-0.1, 0.3, p.top));
            blend(&mut c, WHITE, smooth(0.0, -0.3, p.top));
        } else if on_head(p, m, f) {
            let back = smooth(-75.0 * k, -170.0 * k, m.y);
            hair = 0.0050 + 0.010 * back;
            let [eye, deep, level] = f.iris;
            let up = (0.80 * (m.z - level) - 0.60 * (m.y - deep)) / k;
            // Lines from the eyes back over the forehead.
            let line = (m.x / k + 5.0 * noise(m / (15.0 * k), self.seed + 4) + 2.0 * noise(m / (6.0 * k), self.seed + 5)) / 10.0;
            let torn = smooth(-0.45, 0.15, noise(m / (9.0 * k), self.seed + 8));
            let lines = torn * smooth(0.30, 0.10, (line - line.round()).abs()) * smooth(1.35 * eye, 1.0 * eye, m.x);
            blend(&mut c, BLACK * 2.0, lines * smooth(20.0, 27.0, up) * 0.85);
            // White rings over and under the eyes.
            for (up, share) in [(20.0, 0.85), (-19.0, 0.9)] {
                let (d, _) = along(m, vec3(0.70 * eye, deep + 14.0 * k, level + up * k), vec3(1.30 * eye, deep - 16.0 * k, level + (up + 3.0) * k));
                blend(&mut c, WHITE, smooth(9.0, 4.0, d / k + p.w * 2.0) * share);
            }
            // Dark lines from the eye back and down the cheek.
            let from = m - Vec3::from_array(f.iris);
            let r = from.length() / k + 3.0 * noise(m / (20.0 * k), self.seed + 6);
            let arcs = smooth(0.30, 0.16, (r / 15.0 - (r / 15.0).round()).abs());
            let side = smooth(0.0, -16.0 * k, from.y) * smooth(20.0, 27.0, r) * smooth(26.0, 10.0, up);
            blend(&mut c, WHITE * 0.8, side * 0.35);
            blend(&mut c, BLACK * 1.5, arcs * side * 0.85);
            self.muzzle(&mut c, p, m, f, WHITE, 1.0);
            blend(&mut c, WHITE, smooth(f.corner[2] + 4.0 * k, f.corner[2] - 10.0 * k, m.z) * 0.9);
            hair += 0.022 * back * smooth(0.45 * f.cheek[0], 0.9 * f.cheek[0], m.x) * smooth(level + 20.0 * k, level - 10.0 * k, m.z);
        } else {
            let limb = p.on >= bone::LEGS;
            let low = smooth(0.460, 0.400, y);
            blend(&mut c, brown * 0.62, smooth(0.60, 0.69, y) * 0.6);
            if limb {
                hair = 0.017 - 0.009 * smooth(0.34, 0.12, q.y);
                blend(&mut c, WHITE, smooth(0.10, 0.70, p.inside) * 0.75);
                // Black bars across the inside.
                let bar = q.y / 0.062;
                let bars = smooth(0.28, 0.16, (bar - bar.round()).abs()) * smooth(0.25, 0.60, p.inside) * smooth(0.14, 0.18, q.y) * smooth(0.42, 0.36, q.y);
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
        Spot { colour: c, hair, rough: 0.66 }
    }

    pub(crate) fn cat_ear(&self, who: Cat, across: f32, up: f32, inside: bool) -> Spot {
        let edge = smooth(0.72, 0.95, across.abs()).max(smooth(0.85, 1.0, up));
        let sand = vec3(0.29, 0.195, 0.115);
        let band = |from: f32, to: f32| smooth(from - 0.06, from + 0.06, up) * smooth(to + 0.06, to - 0.06, up);
        let (c, rim, hair) = if inside {
            // Bare and dark in the middle, long pale hair from both edges.
            let deep = smooth(0.60, 0.10, across.abs()) * smooth(0.95, 0.5, up);
            let c = vec3(0.50, 0.42, 0.33).lerp(vec3(0.120, 0.066, 0.050), deep * 0.30);
            (c, WHITE * 0.8, 0.022 - 0.012 * up)
        } else {
            let dark = BLACK * 1.8;
            let c = match who {
                Cat::Puma => vec3(0.060, 0.044, 0.036).lerp(vec3(0.25, 0.170, 0.110), smooth(0.40, 0.0, up)),
                Cat::Lion | Cat::Lioness => sand.lerp(dark, band(0.20, 0.72) * 0.85),
                Cat::Tiger => dark.lerp(WHITE, band(0.40, 0.70) * smooth(0.75, 0.45, across.abs())),
                Cat::Leopard => dark.lerp(vec3(0.52, 0.42, 0.29), band(0.45, 0.72)),
                Cat::Bobcat => dark.lerp(WHITE * 0.85, band(0.35, 0.66)),
            };
            let rim = if who == Cat::Tiger || who == Cat::Bobcat { dark } else { vec3(0.40, 0.32, 0.24) };
            (c, rim, 0.006)
        };
        // Short tufts on a bobcat's.
        let hair = if who == Cat::Bobcat { hair + 0.038 * smooth(0.93, 1.0, up) } else { hair };
        let rim = if who == Cat::Bobcat { rim.lerp(BLACK, smooth(0.90, 0.97, up)) } else { rim };
        let own = noise(vec3(across * 6.0, up * 9.0, f32::from(u8::from(inside))), self.seed);
        Spot { colour: c.lerp(rim, edge * 0.6) * (1.0 + 0.12 * own), hair: hair * self.size, rough: 0.66 }
    }
}

/// The bare nose: a broad triangle whose point runs down to the lip.
fn cat_nose(who: Cat, p: &Place, m: Vec3, f: &Face) -> Option<Spot> {
    let [top, low] = f.nose.map(|n| n[2]);
    let up = (m.z - low) / (top - low);
    let half = f.wing[0] * (0.12 + 0.92 * up.clamp(0.0, 1.0).powf(1.35));
    let back = f.nose[0][1] - 0.30 * f.wing[0] - 9.0 * smooth(0.4, 1.0, m.x / f.wing[0]);
    let over = top - 0.02 * f.wing[0] - 0.22 * m.x - m.z;
    let bare = (half - m.x + p.w * 0.6).min(m.z - low + 2.0).min(m.y - back).min(over);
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
        let rim = rim.max(smooth(0.30, 0.12, comma)).max(0.6 * smooth(0.30, 0.0, up));
        Spot { colour: (pink * (1.0 + 0.7 * p.mottle)).lerp(BLACK * 1.3, 0.12 + 0.75 * rim), hair: 0.0, rough: 0.50 }
    })
}
