//! Coats of the cats.

use crate::cats::{Face, in_tail};
use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

/// Which cat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cat {
    Puma,
}

const BLACK: Vec3 = vec3(0.016, 0.013, 0.012);
const WHITE: Vec3 = vec3(0.66, 0.61, 0.54);

/// How far a place is from the line between two others, and how far along.
fn along(m: Vec3, a: Vec3, b: Vec3) -> (f32, f32) {
    let t = ((m - a).dot(b - a) / a.distance_squared(b)).clamp(0.0, 1.0);
    (m.distance(a.lerp(b, t)), t)
}

impl Cat {
    fn face(self) -> &'static Face {
        match self {
            Self::Puma => &crate::cats::PUMA,
        }
    }
}

impl Skin {
    /// Back from where the head is carried to millimetres of face.
    fn face_mm(q: Vec3, bones: &[Bone], size: f32, f: &Face) -> Vec3 {
        // The bone runs from the poll to the tip of the nose, both of them
        // places on the face.
        let b = bones[bone::HEAD];
        let (tip, poll) = (Vec3::from_array(f.tip), vec3(0.0, f.crown[1] - 14.0, 0.55 * f.crown[2]));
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
        };
        if p.on == bone::HEAD {
            // Short on the face, longer back over the cheeks.
            let k = f.iris[0] / 37.0;
            let eye = m.distance(Vec3::from_array(f.iris));
            spot.hair *= 0.25 + 0.75 * smooth(15.0 * k, 34.0 * k, eye);
            // Black lids and the line that runs from them to the nose.
            let [inner, _] = f.slit.map(Vec3::from_array);
            let (d, t) = along(m, inner, inner + vec3(-5.0, 14.0, -13.0) * k);
            blend(&mut spot.colour, BLACK, smooth(6.0 * k, 2.5 * k, d + p.w * k) * (0.95 - 0.6 * t));
        }
        spot
    }

    /// Tawny over white, no marks but a dark muzzle, ears and tip of the tail.
    fn puma_at(&self, p: &Place, m: Vec3, f: &Face) -> Spot {
        let tawny = vec3(0.300, 0.196, 0.120).lerp(vec3(0.275, 0.200, 0.140), self.tint);
        let pale = vec3(0.50, 0.385, 0.265);
        let mut c = tawny * (1.0 + 0.8 * p.mottle);
        let mut hair = 0.017;
        let y = p.q.y + p.w * 0.012;
        if in_tail(p.on) {
            let tip = smooth(-0.86, -0.94, p.q.z - 0.6 * (p.q.y - 0.10) + p.w * 0.02);
            blend(&mut c, tawny * 0.62, smooth(0.0, 0.8, p.top) * 0.6);
            blend(&mut c, pale, smooth(0.0, -0.8, p.top) * 0.4);
            blend(&mut c, BLACK * 1.6, tip * 0.92);
            hair = 0.022;
        } else if p.on == bone::HEAD {
            hair = 0.0045 + 0.013 * smooth(-95.0, -165.0, m.y);
            blend(&mut c, tawny * vec3(0.80, 0.78, 0.76), 0.45);
            // Grey brown down the bridge, dark between the ears.
            let middle = smooth(24.0, 10.0, m.x + p.w * 2.0);
            blend(&mut c, vec3(0.170, 0.128, 0.098), middle * smooth(110.0, 70.0, m.z) * 0.60);
            let line = smooth(5.0, 1.0, m.x + p.w * 1.5) * smooth(84.0, 100.0, m.z);
            blend(&mut c, BLACK * 3.0, line * 0.55);
            // Pale over and under the eye.
            let [eye, deep, level] = f.iris;
            let over = m.distance(vec3(0.86 * eye, deep + 6.0, level + 21.0));
            blend(&mut c, WHITE, smooth(15.0, 5.0, over + p.w * 2.0) * 0.35);
            let under = along(m, vec3(0.62 * eye, deep + 26.0, level - 22.0), vec3(1.25 * eye, deep - 20.0, level - 24.0)).0;
            blend(&mut c, pale * 1.05, smooth(20.0, 6.0, under + p.w * 2.0) * 0.75);
            // White lips and chin, and the black patch where the whiskers end.
            let white = smooth(27.0, 17.0, m.z - 0.10 * m.y + p.w * 2.0) * smooth(-74.0, -52.0, m.y);
            blend(&mut c, WHITE, white);
            blend(&mut c, WHITE, smooth(-2.0, -12.0, m.z + p.w * 2.0) * smooth(-190.0, -120.0, m.y) * 0.85);
            let (patch, low) = along(m, vec3(27.0, -38.0, 31.0), vec3(45.0, -52.0, 0.0));
            blend(&mut c, BLACK * 1.6, smooth(13.0, 6.0, patch + 3.0 * low + p.w * 2.0) * 0.86);
            // The cheek behind it goes over into the tawny of the neck.
            let cheek = smooth(-70.0, -105.0, m.y) * smooth(34.0, 8.0, m.z);
            blend(&mut c, pale, cheek * 0.55);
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
                blend(&mut c, WHITE, smooth(0.30, 0.90, p.under) * 0.60);
                hair = 0.019;
            } else {
                blend(&mut c, WHITE, low * 0.85);
                hair += 0.012 * low;
            }
        }
        Spot { colour: c, hair, rough: 0.62 }
    }

    pub(crate) fn cat_ear(&self, who: Cat, across: f32, up: f32, inside: bool) -> Spot {
        let edge = smooth(0.72, 0.95, across.abs()).max(smooth(0.85, 1.0, up));
        let (c, rim, hair) = match (who, inside) {
            (Cat::Puma, true) => {
                // Bare and dark in the middle, long pale hair from both edges.
                let deep = smooth(0.60, 0.10, across.abs()) * smooth(0.95, 0.5, up);
                (vec3(0.50, 0.42, 0.33).lerp(vec3(0.120, 0.066, 0.050), deep * 0.45), WHITE * 0.8, 0.017 - 0.009 * up)
            }
            (Cat::Puma, false) => {
                let c = vec3(0.060, 0.044, 0.036);
                (c.lerp(vec3(0.25, 0.170, 0.110), smooth(0.40, 0.0, up)), vec3(0.40, 0.32, 0.24), 0.006)
            }
        };
        let own = noise(vec3(across * 6.0, up * 9.0, f32::from(u8::from(inside))), self.seed);
        Spot { colour: c.lerp(rim, edge * 0.6) * (1.0 + 0.12 * own), hair: hair * self.size, rough: 0.66 }
    }
}

/// The bare nose: a broad triangle whose point runs down to the lip.
fn cat_nose(who: Cat, p: &Place, m: Vec3, f: &Face) -> Option<Spot> {
    let [top, low] = f.nose.map(|n| n[2]);
    let up = (m.z - low) / (top - low);
    let half = f.wing[0] * (0.12 + 0.92 * up.clamp(0.0, 1.0).powf(1.15));
    let back = f.nose[0][1] - 0.30 * f.wing[0] - 9.0 * smooth(0.4, 1.0, m.x / f.wing[0]);
    let bare = (half - m.x + p.w * 0.6).min(m.z - low + 2.0).min(m.y - back);
    (bare > 0.0).then(|| {
        let pink = match who {
            Cat::Puma => vec3(0.215, 0.092, 0.072),
        };
        // Black where it meets the fur.
        let rim = smooth(0.24, 0.04, bare / f.wing[0]);
        Spot { colour: (pink * (1.0 + 2.0 * p.mottle)).lerp(BLACK * 1.3, 0.12 + 0.75 * rim), hair: 0.0, rough: 0.36 }
    })
}
