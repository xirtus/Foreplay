//! Coats of the cats.

use crate::cats::{Face, in_tail};
use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone, dice};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec2, vec2, Vec3, vec3};

/// Which cat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cat {
    Puma,
    Lion,
    Lioness,
    Tiger,
    Leopard,
    Bobcat,
    House,
    Lynx,
}

pub(crate) const BLACK: Vec3 = vec3(0.016, 0.013, 0.012);
pub(crate) const WHITE: Vec3 = vec3(0.66, 0.61, 0.54);

/// How far a place is from the line between two others, and how far along.
pub(crate) fn along(m: Vec3, a: Vec3, b: Vec3) -> (f32, f32) {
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

/// How far a place wears the coat of the head: that runs on over the crown,
/// where the skin already moves with the neck, and ends down the neck.
fn on_head(p: &Place, m: Vec3, f: &Face) -> f32 {
    if matches!(p.on, bone::EAR_L | bone::EAR_R) {
        return 1.0;
    }
    if !matches!(p.on, bone::HEAD | bone::NAPE | bone::NECK) {
        return 0.0;
    }
    let from = f.crown[1] - 1.1 * f.iris[0];
    let along = smooth(from - 2.6 * f.iris[0], from, m.y);
    if p.on == bone::HEAD {
        along
    } else {
        along * smooth(-0.15, 0.30, m.z / f.crown[2])
    }
}

/// How far outside the nearest blot a place of the body is, in steps from blot
/// to blot: uneven rounds and ovals that lie any way.
fn blots(at: Vec2, seed: u64) -> f32 {
    let mut best = f32::MAX;
    let home = at.floor();
    for i in 0..25 {
        let n = home + vec2((i % 5) as f32, (i / 5) as f32) - Vec2::splat(2.0);
        let key = (n.x as i64 as u64).wrapping_mul(73_856_093)
            ^ (n.y as i64 as u64).wrapping_mul(19_349_663);
        let own = |j: u64| dice(seed + j, key);
        let aside = if n.y.rem_euclid(2.0) < 1.0 { 0.0 } else { 0.5 };
        let off = at - n - vec2(aside + 0.55 * own(1), 0.55 * own(2));
        let way = Vec2::from_angle(std::f32::consts::PI * own(3));
        let (along, across) = (off.dot(way), off.perp_dot(way));
        let size = 0.17 + 0.13 * own(4);
        best = best.min((along * (0.66 + 0.34 * own(5))).hypot(across) - size);
    }
    best
}

/// A place laid flat: along the animal, and up its side, over the back to the
/// one hand and under the belly to the other.
fn flat(q: Vec3) -> Vec2 {
    let round = 0.9 * (0.11 - q.x.abs()).max(0.0);
    vec2(q.z, q.y + round * (2.0 * smooth(0.48, 0.60, q.y) - 1.0) * smooth(0.36, 0.42, q.y))
}

/// How far from the middle of the nearest spot a place is.
fn spots(q: Vec3, size: f32, seed: u64) -> f32 {
    let (d, _, own) = cell(vec3(q.x.abs(), q.y, q.z + 1e-6), size, seed);
    d + 0.10 * (own - 0.5)
}

/// The rose nearest to a place: how far off its middle is, which way, and a
/// number of its own. Roses stand in rows, every other one half a step aside,
/// each a little out of line, so that none grows into the next.
fn rosette(at: Vec2, seed: u64) -> (f32, f32, f32) {
    let home = at.floor();
    let mut best = (f32::MAX, 0.0, 0.0);
    for i in 0..9 {
        let n = home + vec2((i % 3) as f32, (i / 3) as f32) - 1.0;
        let own = |k: f32| 0.5 + 0.5 * noise(vec3(n.x * 7.3, n.y * 5.9, k), seed).clamp(-1.0, 1.0);
        let aside = if n.y.rem_euclid(2.0) < 1.0 { 0.25 } else { 0.75 };
        let off = at - n - vec2(aside, 0.5) - 0.30 * (vec2(own(0.5), own(3.5)) - 0.5);
        if off.length() < best.0 {
            best = (off.length(), off.y.atan2(off.x), own(6.5));
        }
    }
    best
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
            Self::House => &crate::cats::HOUSE,
            Self::Lynx => &crate::cats::LYNX,
        }
    }
}

/// How much higher the withers of the lioness are drawn than those of the lion.
const MALE_LOW: f32 = 1.11;

impl Skin {
    /// Back from where the head is carried to millimetres of face.
    pub(crate) fn face_mm(q: Vec3, bones: &[Bone], size: f32, f: &Face) -> Vec3 {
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

    /// A direction on the face, out, ahead and up, as the animal carries it.
    pub(crate) fn face_way(d: Vec3, bones: &[Bone], f: &Face) -> Vec3 {
        let b = bones[bone::HEAD];
        let [_, back, high] = crate::plan::Plan::poll(f);
        let way = b.head - b.tail;
        let a = way.y.atan2(-way.z) - (high - f.tip[2]).atan2(f.tip[1] - back);
        let (s, c) = a.sin_cos();
        vec3(d.x, d.z * c - d.y * s, d.y * c + d.z * s)
    }

    pub(crate) fn cat_at(&self, who: Cat, p: &Place, bones: &[Bone]) -> Spot {
        let f = who.face();
        // Out, ahead, up; the paint is the same on both sides.
        let m = Self::face_mm(p.q, bones, self.size, f);
        let m = vec3(m.x.abs(), m.y, m.z);
        let head = || match who {
            Cat::Lion | Cat::Lioness => self.lion_head(p, m, f, who == Cat::Lion),
            Cat::Leopard => self.leopard_head(p, m),
            Cat::Tiger => self.tiger_head(p, m),
            Cat::Puma => self.puma_head(p, m),
            Cat::Bobcat => self.bobcat_head(p, m),
            Cat::House => self.house_head(p, m),
            Cat::Lynx => self.lynx_head(p, m),
        };
        let body = || match who {
            Cat::Puma => self.puma_at(p, m, f),
            Cat::Lion | Cat::Lioness => self.lion_at(p, m, f, who == Cat::Lion),
            Cat::Tiger => self.tiger_at(p),
            Cat::Leopard => self.leopard_at(p),
            Cat::Bobcat => self.bobcat_at(p),
            Cat::House => self.house_at(p),
            Cat::Lynx => self.lynx_at(p),
        };
        let t = on_head(p, m, f);
        if who == Cat::Lynx {
            let mut spot = match smooth(0.0, 1.0, t + p.w * (1.0 - t) * t) {
                t if t <= 0.0 => body(),
                t if t >= 1.0 => head(),
                t => body().toward(head(), t),
            };
            if matches!(p.on, bone::HEAD | bone::NAPE | bone::NECK) {
                Self::lynx_ruff(m, p.w, &mut spot);
            }
            return spot;
        }
        // Longer hair before the ears covers where they grow out of the head.
        let root = |mut spot: Spot| {
            if matches!(who, Cat::Lioness | Cat::Leopard | Cat::Tiger | Cat::Puma) && matches!(p.on, bone::HEAD | bone::NAPE | bone::NECK) {
                let k = (f.tip[1] - f.iris[1]) / 143.0;
                let r = Vec3::from_array(f.ear[0]);
                let line = [r + vec3(-26.0, 40.0, 14.0) * k, r + vec3(-4.0, 42.0, -4.0) * k, r + vec3(4.0, 34.0, -42.0) * k].map(|v| v.to_array());
                let near = crate::lion_coat::near(m, &line);
                spot.hair = spot.hair.max((40.0 + 12.0 * p.w) * k * 0.001 / self.size.max(1.0) * smooth(38.0 * k, 10.0 * k, near));
                let pale = 0.4 * spot.colour + 0.6 * vec3(0.560, 0.420, 0.270);
                blend(&mut spot.colour, pale, 0.55 * smooth(30.0 * k, 8.0 * k, near));
            }
            spot
        };
        if t >= 1.0 {
            return root(head());
        }
        if t <= 0.0 {
            return root(body());
        }
        // One coat goes over into the other in locks.
        let t = smooth(0.0, 1.0, t + 0.25 * p.w * (1.0 - t) * t * 4.0);
        root(body().toward(head(), t))
    }

    /// Tawny over white, no marks but a dark muzzle, ears and tip of the tail.
    fn puma_at(&self, p: &Place, m: Vec3, f: &Face) -> Spot {
        // In steps of which 37 are from the middle to the eye.
        let k = f.iris[0] / 37.0;
        let m = m / k;
        // As grey as the face, which comes from a mountain lion of the south.
        let tawny = vec3(0.352, 0.246, 0.156).lerp(vec3(0.332, 0.248, 0.170), self.tint);
        let pale = vec3(0.50, 0.385, 0.265);
        let mut c = tawny * (1.0 + 0.5 * p.mottle);
        let mut hair = 0.017;
        let y = p.q.y + p.w * 0.012;
        // The head's short grey coat goes over into the neck's by degrees.
        let crest = 0.0045 + 0.009 * smooth(-85.0, -230.0, m.y);
        let ash = 0.80 * smooth(-700.0, -230.0, m.y + 60.0 * p.w) * smooth(0.36, 0.62, p.q.z + 0.05 * p.w);
        if in_tail(p.on) {
            let tip = smooth(-0.86, -0.94, p.q.z - 0.6 * (p.q.y - 0.10) + p.w * 0.02);
            blend(&mut c, tawny * 0.62, smooth(0.0, 0.8, p.top) * 0.6);
            blend(&mut c, pale, smooth(0.0, -0.8, p.top) * 0.4);
            blend(&mut c, BLACK * 1.6, tip * 0.92);
            hair = 0.022;
        } else {
            // Darker and redder along the back, white below.
            blend(
                &mut c,
                tawny * vec3(0.70, 0.62, 0.56),
                smooth(0.60, 0.69, y) * 0.65,
            );
            let limb = p.on >= bone::LEGS;
            let low = smooth(0.440, 0.385, y);
            if !limb {
                blend(&mut c, WHITE, bib(p, y) * 0.45);
            }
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
                blend(&mut c, vec3(0.318, 0.236, 0.162), ash);
                let breast = smooth(0.40, 0.54, p.q.z + 0.02 * p.w);
                blend(
                    &mut c,
                    WHITE,
                    smooth(0.15, 0.85, p.under + 0.10 * p.w) * breast * 0.70,
                );
            } else {
                // The neck's coat runs on over the breast and the withers.
                let on = smooth(0.40, 0.50, p.q.z + 0.03 * p.w);
                blend(&mut c, vec3(0.318, 0.236, 0.162), ash);
                hair += (crest - hair) * on;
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

    /// Where the mane of a lion ends, 1 inside it: in a point on the withers, and
    /// from there down over the shoulder to the elbow: a full dark mane.
    fn mane_end(&self, p: &Place) -> f32 {
        let q = p.q * MALE_LOW;
        let line = [[0.40, 0.270], [0.54, 0.235], [0.62, 0.205], [0.70, 0.150], [0.77, 0.080]];
        let i = line.iter().rposition(|l| l[0] <= q.y).unwrap_or(0).min(line.len() - 2);
        let ([low, a], [high, b]) = (line[i], line[i + 1]);
        let edge = a + (b - a) * ((q.y - low) / (high - low)).clamp(0.0, 1.0);
        let point = 0.055 * smooth(0.045, 0.0, q.x.abs()) * smooth(0.66, 0.74, q.y);
        // Hair by hair, not in waves.
        let ragged = 0.012 * noise(q * 60.0, self.seed + 21) + 0.010 * noise(q * 24.0, self.seed + 22);
        smooth(-0.035, 0.055, q.z - edge + point + ragged) * smooth(0.36, 0.42, q.y)
    }

    /// How dark the mane is, `m` in millimetres of the face: more and more
    /// behind and below, in streaks.
    pub(crate) fn mane_dark(&self, m: Vec3) -> f32 {
        let streak = noise(vec3(m.x / 16.0, m.y / 46.0, m.z / 46.0), self.seed + 9)
            + 0.7 * noise(vec3(m.x / 8.0, m.y / 22.0, m.z / 22.0), self.seed + 10);
        smooth(-150.0, -400.0, m.y + 0.42 * m.z.min(0.0) + 62.0 * streak)
    }

    /// From gold round the face over brown to nearly black.
    pub(crate) fn mane_tone(&self, m: Vec3, far: f32) -> Vec3 {
        let lock = noise(vec3(m.x / 9.0, m.y / 30.0, m.z / 30.0), self.seed + 9);
        let gold = vec3(0.560, 0.360, 0.195).lerp(vec3(0.500, 0.345, 0.205), self.tint);
        let brown = vec3(0.185, 0.100, 0.052);
        gold.lerp(brown, smooth(0.0, 0.54, far)).lerp(vec3(0.040, 0.026, 0.018), smooth(0.45, 1.0, far) * (0.84 + 0.16 * lock)) * (1.0 + 0.35 * lock)
    }

    /// Sand with a paler belly. The male has a mane, blond round the face and
    /// nearly black behind and below.
    fn lion_at(&self, p: &Place, m: Vec3, f: &Face, male: bool) -> Spot {
        let sand = vec3(0.440, 0.285, 0.155).lerp(vec3(0.400, 0.275, 0.165), self.tint);
        let pale = vec3(0.620, 0.510, 0.375);
        let mut c = sand * (1.0 + 0.5 * p.mottle);
        let mut hair = 0.007;
        // He is drawn a tenth lower than she is.
        let q = p.q * if male { MALE_LOW } else { 1.0 };
        let y = q.y + p.w * 0.012;
        if in_tail(p.on) {
            // A black tuft on a thin tail.
            let tuft = smooth(-0.86, -0.94, p.q.z - 0.6 * (p.q.y - 0.10) + p.w * 0.02);
            blend(&mut c, BLACK * 1.4, tuft * 0.95);
            hair = 0.009 + 0.040 * tuft;
        } else {
            blend(&mut c, sand * 0.72, smooth(0.60, 0.69, y) * 0.55);
            blend(
                &mut c,
                pale,
                if p.on >= bone::LEGS {
                    smooth(0.42, 0.04, y) * 0.40
                } else {
                    smooth(0.465, 0.395, y) * 0.90
                },
            );
            if p.on < bone::LEGS && !male {
                blend(&mut c, pale, bib(p, y) * 0.70);
            }
            if p.on >= bone::LEGS {
                hair = 0.007 - 0.002 * smooth(0.34, 0.12, q.y);
                blend(&mut c, pale, smooth(0.05, 0.70, p.inside) * 0.85);
            }
        }
        if male && !in_tail(p.on) {
            let mane = self.mane_end(p);
            let far = self.mane_dark(m);
            blend(&mut c, self.mane_tone(m, far), smooth(0.0, 0.55, mane));
            // A black tuft behind each elbow.
            let tuft = smooth(0.040, 0.012, vec3(0.75 * (q.x.abs() - 0.080), q.y - 0.378, q.z - 0.180).length() + 0.010 * p.w);
            blend(&mut c, BLACK * 2.0, tuft * 0.85);
            hair += 0.022 * tuft;
            hair += (0.044 + 0.022 * far) * mane;
            // And a dark fringe from there along the middle of the belly.
            if p.on < bone::LEGS {
                let fringe = smooth(0.405, 0.355, y) * smooth(-0.28, 0.06, q.z) * (1.0 - mane);
                blend(&mut c, vec3(0.120, 0.070, 0.040), fringe * 0.80);
                hair += 0.030 * fringe;
            }
        }
        Spot {
            colour: c,
            hair,
            rough: 0.64,
        }
    }

    /// Black stripes on orange and white; hardly any on the forelegs.
    fn tiger_at(&self, p: &Place) -> Spot {
        let (orange, ink) = if self.pale {
            (vec3(0.615, 0.550, 0.460).lerp(vec3(0.56, 0.485, 0.390), self.tint), vec3(0.092, 0.056, 0.037))
        } else {
            (vec3(0.510, 0.232, 0.070).lerp(vec3(0.370, 0.165, 0.052), self.tint), BLACK)
        };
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
            let w = (wide * (1.0 + 0.8 * own)).max(0.0);
            let open = smooth(0.05, 0.30, own) * smooth(0.62, 0.40, off / w.max(0.01));
            smooth(w + 0.045, w - 0.045, off) * smooth(0.02, 0.07, w) * (1.0 - 0.85 * open)
        };
        if in_tail(p.on) {
            blend(&mut c, white, smooth(0.2, -0.6, p.top) * 0.8);
            // It hangs down and runs on behind.
            let run = q.z + 0.9 * q.y;
            let tip = smooth(-0.74, -0.79, run);
            blend(&mut c, ink, stripe(run / 0.062, 0.24, 0.0).max(tip));
        } else {
            let limb = p.on >= bone::LEGS;
            let fore = smooth(-0.10, 0.06, q.z);
            let mut bib = 0.0;
            blend(
                &mut c,
                white,
                if limb {
                    0.0
                } else {
                    smooth(0.385, 0.320, y + 0.05 * noise(q * 22.0, self.seed + 12)) * 0.92
                },
            );
            // The breast between the forelegs is white as well.
            if !limb {
                let ragged = 0.04 * noise(q * 22.0, self.seed + 14);
                let breast = smooth(0.330, 0.400, q.z) * smooth(0.520, 0.440, y + ragged);
                // And runs up into the white of the throat.
                let throat = smooth(0.300, 0.400, q.z) * smooth(0.0, 0.55, p.under + 6.0 * ragged);
                bib = breast.max(throat);
                blend(&mut c, white, bib * 0.92);
                hair += 0.010 * bib;
            }
            // On the back it is 8 to 18 millimetres long in summer, on the belly
            // 20 to 60: hides of the Caspian tiger.
            hair += 0.014 * smooth(0.56, 0.42, y) + 0.014 * smooth(0.40, 0.33, y);
            if limb {
                hair = 0.013 - 0.006 * smooth(0.34, 0.12, q.y) + 0.008 * smooth(0.36, 0.50, q.y);
                blend(&mut c, white, smooth(0.0, 0.60, p.inside) * 0.95);
            }
            if p.on == bone::NECK || p.on == bone::NAPE {
                blend(&mut c, white, smooth(0.10, 0.70, p.under) * 0.95);
                // Longer behind the cheeks, so that the ruff goes over into it.
                hair += 0.020 * smooth(0.46, 0.58, q.z);
                // And longest down the throat.
                hair += 0.026 * smooth(0.0, 0.70, p.under);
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
                0.026 * noise(vec3(q.z * 9.0, q.y * 7.0, 0.3), self.seed + 2) - 0.26 * (q.y - 0.55) * smooth(-0.36, -0.16, q.z);
            let run = q.z - turn - lower + wave;
            let broken = noise(vec3(q.z * 16.0, q.y * 9.0, q.x.abs() * 9.0), self.seed + 3);
            let mut wide = 0.170 + 0.16 * broken;
            // The shoulder and the outside of the foreleg are nearly plain.
            let plain = smooth(0.12, 0.24, q.z) * smooth(0.62, 0.54, q.y) * smooth(0.42, 0.30, q.z);
            wide *= 1.0 - 0.62 * plain;
            if limb && q.z > -0.10 {
                wide *= 0.15 + 0.85 * smooth(0.10, 0.60, p.inside);
            }
            let step = 0.056 + 0.010 * fore;
            // On the white of throat and breast they run down and round to
            // the front instead.
            let front = bib.max(if p.on == bone::NECK || p.on == bone::NAPE { smooth(-0.10, 0.45, p.under) } else { 0.0 });
            blend(&mut c, ink, stripe(run / step, wide, q.y * 5.0) * (1.0 - front));
            let band = (q.y - 0.08 * q.z + 0.030 * noise(q * 6.0, self.seed + 15)) / 0.070;
            let thin = 0.27 * smooth(1.25, 0.55, p.under) * (1.0 + 0.5 * noise(vec3(band.round() * 2.3, q.x * 9.0, 0.7), self.seed + 16));
            blend(&mut c, ink, stripe(band, thin, q.x * 5.0) * front);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.62,
        }
    }

    /// Rosettes on the body, spots on the head, the legs and the belly.
    fn leopard_at(&self, p: &Place) -> Spot {
        let buff = vec3(0.500, 0.345, 0.185).lerp(vec3(0.480, 0.345, 0.205), self.tint);
        let white = vec3(0.66, 0.59, 0.48);
        let mut c = buff * (1.0 + 0.5 * p.mottle);
        let mut hair = 0.010;
        let q = p.q;
        let y = q.y + p.w * 0.012;
        if in_tail(p.on) {
            blend(&mut c, white, smooth(0.1, -0.6, p.top) * 0.8);
            // Towards its end it is white all round, between broad black rings.
            let end = smooth(-0.62, -0.80, q.z + 0.9 * q.y);
            blend(&mut c, white, end * 0.85);
            let spots = smooth(0.44, 0.36, spots(q, 0.030, self.seed + 3));
            let run = q.z + 0.9 * q.y;
            let rings = smooth(0.30, 0.20, (run / 0.07 - (run / 0.07).round()).abs())
                * smooth(-0.42, -0.52, run)
                * smooth(-0.5, 0.0, p.top).max(end);
            blend(
                &mut c,
                BLACK * 1.2,
                (spots * (1.0 - end)).max(rings),
            );
        } else {
            let limb = p.on >= bone::LEGS;
            let low = smooth(0.460, 0.400, y);
            // Longer down the flanks, 25 to 30 millimetres at the belly.
            hair += 0.003 * smooth(0.58, 0.46, y) + 0.015 * smooth(0.415, 0.350, y);
            if limb {
                hair = 0.010 - 0.004 * smooth(0.34, 0.12, q.y) + 0.002 * smooth(0.36, 0.52, q.y);
                blend(&mut c, white, smooth(0.10, 0.70, p.inside) * 0.9);
                blend(&mut c, white, smooth(0.36, 0.14, q.y) * 0.60);
            } else {
                blend(&mut c, white, low * 0.95);
            }
            let neck = p.on == bone::NECK || p.on == bone::NAPE;
            if neck {
                blend(&mut c, white, smooth(-0.20, 0.40, p.under) * 0.9);
            }
            // Small black blots all over; on the flank they stand in rings round
            // a darker middle, down the legs they grow round and solid.
            let at = flat(q) + 0.0035 * vec2(noise(q * 38.0, self.seed + 2), noise(q * 38.0, self.seed + 4));
            let flank = smooth(0.36, 0.30, q.z) * smooth(0.425, 0.460, q.y) * smooth(0.690, 0.665, q.y);
            let thigh = smooth(-0.24, -0.36, q.z) * smooth(0.22, 0.30, q.y);
            let blot = blots(at / 0.0265 + 300.5, self.seed + 5) + 0.05 * p.w;
            // A rose: four to six blots of their own sizes round a darker middle.
            // Their rows wander up and down the flank.
            let row = at + 0.030 * vec2(noise(q * 7.0, self.seed + 8), noise(q * 7.0, self.seed + 9));
            let (d, way, own) = rosette(vec2(row.x, row.y * 1.05) / 0.062 + 300.5, self.seed + 6);
            let full = std::f32::consts::TAU;
            let n = 4.0 + (own * 2.99).floor();
            let a = (way + own * 17.0).rem_euclid(full) * n / full;
            let k = a.round().rem_euclid(n);
            let one = noise(vec3(k * 3.1, own * 97.0, 0.5), self.seed + 7);
            let ring = 0.300 + 0.03 * one;
            let aside = (a - a.round()) * full / n;
            let to = (d * d + ring * ring - 2.0 * d * ring * aside.cos()).max(0.0).sqrt();
            let rose = to - (0.158 + 0.035 * one) + 0.02 * p.w;
            blend(
                &mut c,
                buff * vec3(0.74, 0.60, 0.44),
                flank * smooth(0.36, 0.24, d) * (1.0 - low) * 0.80,
            );
            let grown = 0.055 + 0.050 * thigh - 0.07 * smooth(0.20, 0.06, q.y);
            let solid = smooth(0.07, -0.05, blot - grown);
            // Under the belly the side runs in flat: there the blots are laid out in
            // depth, single and round, with white between them.
            let under = if limb || neck { 0.0 } else { smooth(0.440, 0.415, q.y) };
            let solid = solid + (smooth(0.50, 0.40, spots(q, 0.041, self.seed + 10)) - solid) * under;
            blend(&mut c, BLACK, solid + (smooth(0.035, -0.025, rose) - solid) * flank);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.60,
        }
    }

    /// Grey brown with small dark spots, striped cheeks and forehead, black
    /// bars inside the legs, and a short tail that is white below.
    fn bobcat_at(&self, p: &Place) -> Spot {
        let brown = vec3(0.325, 0.258, 0.192).lerp(vec3(0.300, 0.255, 0.205), self.tint);
        let mut c = brown * (1.0 + 0.9 * p.mottle);
        let q = p.q;
        // It begins by degrees, not where one bone ends.
        let neck = if matches!(p.on, bone::CHEST | bone::NECK | bone::NAPE) {
            smooth(0.26, 0.43, q.z + 0.03 * p.w)
        } else {
            0.0
        };
        // Deep fur on the scruff and under the belly, close on the legs.
        let low = smooth(0.520, 0.440, q.y + p.w * 0.012);
        let mut hair = 0.030 + 0.030 * neck + 0.010 * low;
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
        } else {
            let limb = p.on >= bone::LEGS;
            blend(&mut c, brown * 0.62, smooth(0.69, 0.77, y) * 0.6);
            if limb {
                hair = 0.019 - 0.011 * smooth(0.40, 0.14, q.y);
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
            blend(&mut c, WHITE, smooth(0.20, 0.80, p.under) * 0.75 * neck);
            // The ruff goes over into the neck.
            if neck > 0.0 {
                let tuft = noise(vec3(q.x * 70.0, q.y * 24.0, q.z * 70.0), self.seed + 21);
                let buff = vec3(0.400, 0.325, 0.240) * (1.0 + 0.9 * tuft);
                blend(&mut c, buff, 0.55 * neck * smooth(0.9, 0.2, p.under));
            }
            let clear = (0.38 + 0.57 * smooth(0.56, 0.44, q.y)) * (1.0 - 0.60 * neck);
            let at = flat(q);
            let dots = smooth(0.13, -0.03, blots(at / 0.032 + 300.5, self.seed + 5) + 0.06 * p.w);
            blend(&mut c, BLACK * 1.8, dots * clear);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.66,
        }
    }

    pub(crate) fn cat_ear(&self, who: Cat, across: f32, up: f32, inside: bool) -> Spot {
        let edge = if who == Cat::Tiger && inside {
            // Black runs far in from the outer edge and the tip.
            smooth(-0.15, -0.55, across).max(smooth(0.66, 0.88, up))
        } else {
            smooth(0.72, 0.95, across.abs()).max(smooth(0.85, 1.0, up))
        };
        let sand = vec3(0.29, 0.195, 0.115);
        let band = |from: f32, to: f32| {
            smooth(from - 0.06, from + 0.06, up) * smooth(to + 0.06, to - 0.06, up)
        };
        let (c, rim, hair) = if inside {
            let hair = match who {
                Cat::Lion => vec3(0.720, 0.410, 0.150),
                Cat::Lioness => vec3(0.560, 0.390, 0.230),
                Cat::Leopard => vec3(0.600, 0.430, 0.250),
                Cat::Bobcat => vec3(0.460, 0.400, 0.330),
                Cat::Lynx => vec3(0.330, 0.285, 0.240),
                Cat::Puma => vec3(0.330, 0.262, 0.200),
                Cat::House => self.house_ear().lerp(self.fur.unwrap_or(crate::house_coat::BROWN).white, 0.55),
                _ => vec3(0.56, 0.47, 0.37),
            };
            // Bare and dark only in the hollow, low and to the outside; long
            // pale hair grows at the inner edge and lies towards it.
            let hollow = (across + 0.36).hypot(1.15 * (up - 0.30));
            let skin = match who {
                Cat::Puma => vec3(0.130, 0.058, 0.036),
                Cat::Bobcat | Cat::Lynx => vec3(0.115, 0.066, 0.050),
                Cat::House => vec3(0.400, 0.255, 0.215),
                Cat::Lioness => vec3(0.150, 0.085, 0.045),
                _ => vec3(0.045, 0.026, 0.018),
            };
            // The hollow of a tiger's and a leopard's shows further out.
            let wide = match who {
                Cat::Tiger => 0.06,
                Cat::Leopard | Cat::Puma => 0.10,
                _ => 0.0,
            };
            // A bobcat's white hair reaches across most of the ear.
            let (from, to) = match who {
                Cat::Bobcat | Cat::Lynx => (-0.45, 0.15),
                Cat::Tiger => (-0.35, 0.20),
                Cat::Leopard => (-0.25, 0.30),
                Cat::Puma => (-0.05, 0.40),
                _ => (-0.15, 0.45),
            };
            let top = if who == Cat::Tiger { 0.92 } else { 0.80 };
            let tuft = smooth(from, to, across) * smooth(top, 0.45, up);
            let white = match who {
                Cat::Bobcat => 0.85,
                Cat::Lynx => 0.55,
                Cat::Puma => 0.70,
                Cat::Tiger => 0.90,
                _ => 0.45,
            };
            let c = hair
                .lerp(WHITE * if who == Cat::Tiger { 1.25 } else { 1.0 }, white * tuft)
                .lerp(skin, 0.90 * smooth(0.62 + wide, 0.22 + wide, hollow));
            // The hair of a tiger's crown goes on over the front edge.
            let c = if who == Cat::Tiger {
                let crown = if self.pale { vec3(0.560, 0.490, 0.415) } else { vec3(0.760, 0.390, 0.130) };
                c.lerp(crown, 0.90 * smooth(0.35, 0.80, across + 0.25 * smooth(0.5, 0.1, up)) * smooth(0.92, 0.70, up))
            } else {
                c
            };
            let long = match who {
                Cat::Lion => 0.030,
                Cat::Lioness => 0.052,
                Cat::Bobcat | Cat::Lynx => 0.042,
                Cat::House => 0.040,
                Cat::Tiger => 0.052,
                Cat::Leopard => 0.042,
                Cat::Puma => 0.032,
            };
            let rim = match who {
                Cat::Tiger => BLACK * 1.8,
                Cat::Lynx => vec3(0.340, 0.235, 0.150),
                _ => hair.lerp(WHITE, 0.4),
            };
            let bare = smooth(0.70, 0.35, hollow) * if who == Cat::Tiger { 0.6 } else { 1.0 };
            (c, rim, (0.006 + long * tuft) * (1.0 - 0.9 * bare))
        } else {
            let dark = BLACK * 1.8;
            let c = match who {
                Cat::Puma => {
                    vec3(0.060, 0.044, 0.036).lerp(vec3(0.25, 0.170, 0.110), smooth(0.40, 0.0, up))
                }
                Cat::Lion => vec3(0.62, 0.360, 0.140).lerp(dark, band(0.25, 0.60) * 0.20),
                Cat::Lioness => sand.lerp(dark, band(0.20, 0.72) * 0.85),
                Cat::Tiger => dark.lerp(WHITE, band(0.40, 0.70) * smooth(0.75, 0.45, across.abs())),
                Cat::Leopard => dark.lerp(vec3(0.52, 0.42, 0.29), band(0.45, 0.72)),
                Cat::Bobcat => dark.lerp(WHITE * 0.85, band(0.35, 0.66)),
                Cat::House => self.house_ear().lerp(dark, smooth(0.55, 0.95, up)),
                Cat::Lynx => vec3(0.24, 0.205, 0.17).lerp(dark, smooth(0.66, 0.84, up)),
            };
            let rim = if matches!(who, Cat::Tiger | Cat::Bobcat) || who == Cat::Lynx && up > 0.8 {
                dark
            } else {
                vec3(0.40, 0.32, 0.24)
            };
            (
                c,
                rim,
                if who == Cat::Lion {
                    0.012
                } else if who == Cat::Lioness {
                    0.010
                } else {
                    0.006
                },
            )
        };
        // Where it grows out of the head long hair covers it all round.
        let root = smooth(0.40, 0.10, up);
        let hair = if matches!(who, Cat::House | Cat::Lynx) { hair } else { hair.max(if inside { 0.046 } else { 0.016 } * root) };
        // Short tufts on a bobcat's.
        let hair = if who == Cat::Bobcat {
            hair + 0.050 * smooth(0.92, 0.98, up)
        } else {
            hair
        };
        let rim = if matches!(who, Cat::Bobcat | Cat::Lynx) {
            rim.lerp(BLACK, smooth(0.86, 0.94, up))
        } else {
            rim
        };
        let own = noise(
            vec3(across * 6.0, up * 9.0, f32::from(u8::from(inside))),
            self.seed,
        );
        Spot {
            colour: c.lerp(rim, edge * if who == Cat::Tiger || matches!(who, Cat::Bobcat | Cat::Lynx) && up > 0.92 { 0.95 } else { 0.6 }) * (1.0 + 0.12 * own),
            hair: hair * self.size,
            rough: 0.66,
        }
    }
}

/// The pale breast of a big cat, from between its forelegs up into the throat.
fn bib(p: &Place, y: f32) -> f32 {
    let breast = smooth(0.330, 0.420, p.q.z) * smooth(0.500, 0.420, y);
    let throat = smooth(0.300, 0.400, p.q.z) * smooth(0.10, 0.80, p.under);
    breast.max(throat)
}
