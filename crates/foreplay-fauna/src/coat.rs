//! What colour an animal is where, and how long the hair grows there.

use crate::horse_coat::Paint;
use crate::plan::{Bone, bone, dice};
use crate::stock_coat::Coat;
use crate::wild_coat::Wild;
use bevy_math::{Vec3, vec3};

/// The coat of one animal.
#[derive(Clone, Copy, Debug)]
pub struct Skin {
    pub seed: u64,
    /// 0 is the short red summer coat, 1 the long grey winter one.
    pub winter: f32,
    /// What it wears if it is a horse.
    pub horse: Option<Paint>,
    /// Whose it is if it has paws.
    pub wild: Option<Wild>,
    /// What it wears if it is a dog.
    pub(crate) dog: Option<crate::dog::Look>,
    /// What it wears if it is a farm animal or kin of one.
    pub(crate) stock: Option<Coat>,
    /// Its size beside the plan's sheet.
    pub size: f32,
    pub(crate) tint: f32,
}

/// One spot of skin.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Spot {
    /// Linear colour.
    pub colour: Vec3,
    /// Length of the hair, in metres. Nose and hooves have none.
    pub hair: f32,
    pub rough: f32,
}

pub(crate) fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth noise in -1..1, always the same in the same place.
pub(crate) fn noise(p: Vec3, seed: u64) -> f32 {
    let (c, f) = (p.floor(), p - p.floor());
    let w = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let at = |dx: f32, dy: f32, dz: f32| {
        let q = (c + vec3(dx, dy, dz)).as_ivec3();
        let key = (q.x as i64 as u64).wrapping_mul(73_856_093)
            ^ (q.y as i64 as u64).wrapping_mul(19_349_663)
            ^ (q.z as i64 as u64).wrapping_mul(83_492_791);
        dice(seed ^ 77, key)
    };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let layer = |z: f32| {
        mix(
            mix(at(0.0, 0.0, z), at(1.0, 0.0, z), w.x),
            mix(at(0.0, 1.0, z), at(1.0, 1.0, z), w.x),
            w.y,
        )
    };
    mix(layer(0.0), layer(1.0), w.z) * 2.0 - 1.0
}

impl Skin {
    pub(crate) fn white_tail(seed: u64) -> Self {
        Self {
            seed,
            winter: 0.0,
            horse: None,
            wild: None,
            dog: None,
            stock: None,
            size: 1.0,
            tint: dice(seed, 4),
        }
    }

    /// The coat at `p` on an animal at rest, with the skin facing `n`.
    pub(crate) fn at(&self, p: Vec3, n: Vec3, on: usize, bones: &[Bone]) -> Spot {
        let q = p / self.size;
        if let Some(paint) = &self.horse {
            return self.horse_at(paint, q, n, on, bones);
        }
        if let Some(who) = self.wild {
            return self.wild_at(who, q, n, on, bones);
        }
        if let Some(coat) = &self.stock {
            return self.stock_at(coat, q, n, on, bones);
        }
        let red = vec3(0.200, 0.090, 0.040).lerp(vec3(0.225, 0.118, 0.062), self.tint);
        let grey = vec3(0.135, 0.100, 0.075);
        let base = red.lerp(grey, self.winter);
        let white = vec3(0.68, 0.62, 0.53);
        let dark = vec3(0.022, 0.018, 0.016);
        let mottle = noise(q * 9.0, self.seed) * 0.13 + noise(q * 31.0, self.seed) * 0.09;
        // Wobble, so that no border on the animal is a clean line.
        let w = noise(q * 22.0, self.seed + 1) * 0.012;
        let mut hair = 0.011 + 0.014 * self.winter;
        let mut c = base * (1.0 + mottle);
        let limb = on >= bone::LEGS;
        let blend = |c: &mut Vec3, to: Vec3, k: f32| *c = c.lerp(to, k.clamp(0.0, 1.0));

        if on <= bone::CHEST || limb {
            // Darker along the spine, paler down the flanks.
            blend(
                &mut c,
                base * 0.55,
                smooth(0.900, 0.955, q.y + w) * smooth(0.36, 0.10, q.z + w * 3.0) * 0.6,
            );
            blend(
                &mut c,
                base * 1.25 + 0.02,
                smooth(0.80, 0.62, q.y + w) * 0.6,
            );
        }
        if limb {
            let inside = -n.x * q.x.signum();
            let low = smooth(0.58, 0.40, q.y);
            hair *= 1.0 - 0.62 * low;
            blend(&mut c, base * 1.05 + vec3(0.03, 0.02, 0.01), low * 0.7);
            // Inside of the thigh and the upper arm.
            blend(
                &mut c,
                white * 0.9,
                smooth(0.25, 0.75, inside) * smooth(0.36, 0.55, q.y) * smooth(0.92, 0.80, q.y),
            );
            // A white ring over each hoof.
            blend(
                &mut c,
                white * 0.8,
                smooth(0.075, 0.058, q.y + w * 0.4) * 0.45,
            );
            if q.y < 0.041 + w * 0.15 {
                return Spot {
                    colour: dark * (1.0 + mottle),
                    hair: 0.0,
                    rough: 0.38,
                };
            }
        } else if on <= bone::CHEST {
            // The white belly, and the white under the tail.
            let belly = smooth(0.35, 0.85, -n.y + w * 4.0) * smooth(0.27, 0.16, q.z);
            blend(&mut c, white, belly);
            let rump = smooth(-0.55, -0.60, q.z + w)
                * smooth(0.055, 0.035, q.x.abs() + w)
                * smooth(0.88, 0.84, q.y);
            blend(&mut c, white, rump);
        }
        if on == bone::TAIL {
            // Brown above, bright white below and along the edge: the flag.
            let below = smooth(0.10, 0.45, n.z.mul_add(0.9, -n.y * 0.45) + w * 6.0);
            blend(
                &mut c,
                white * 1.15,
                below.max(smooth(0.030, 0.040, q.x.abs())),
            );
            hair = 0.038;
        }
        if on == bone::NECK || on == bone::NAPE {
            hair *= 1.35;
            // The throat patch, high up under the jaw.
            let throat = smooth(0.1, 0.6, n.z - n.y * 0.4)
                * smooth(1.10, 1.16, q.y + w)
                * smooth(0.055, 0.03, q.x.abs() + w);
            blend(&mut c, white, throat);
        }
        if on == bone::HEAD {
            let axis = bones[bone::HEAD];
            let along = (axis.tail - axis.head).normalize_or_zero();
            let t = (p - axis.head).dot(along) / self.size;
            let up = n.dot(vec3(0.0, along.z, -along.y));
            hair *= 1.0 - 0.72 * smooth(0.02, 0.18, t);
            // Dark forehead, grey cheeks, white chin and rings.
            blend(
                &mut c,
                base * 0.62,
                smooth(0.35, 0.8, up) * smooth(0.20, 0.10, t) * 0.8,
            );
            blend(
                &mut c,
                vec3(0.20, 0.145, 0.10),
                smooth(0.6, -0.1, up) * smooth(0.02, 0.10, t) * 0.45,
            );
            blend(
                &mut c,
                white,
                smooth(-0.55, -0.85, up + w * 5.0) * smooth(0.0, 0.06, t),
            );
            // A pale ring, open in front, and the dark rim of the lid.
            let to = vec3(q.x.abs(), q.y, q.z) - vec3(0.0360, 1.291, 0.724);
            let d = to.length();
            let back = smooth(0.012, -0.004, to.z + to.y * 0.5);
            blend(
                &mut c,
                white * 0.6,
                smooth(0.031, 0.024, d + w * 0.4) * (0.25 + 0.55 * back),
            );
            blend(&mut c, dark, smooth(0.0235, 0.0205, d));
            // The tear line that runs down from its corner.
            let line = (to.y + to.z * 0.75).abs();
            blend(
                &mut c,
                dark * 2.5,
                smooth(0.005, 0.002, line)
                    * smooth(0.0, 0.01, to.z)
                    * smooth(0.036, 0.024, to.z)
                    * 0.8,
            );
            // White band, then the black nose.
            blend(
                &mut c,
                white * 0.95,
                smooth(0.202, 0.222, t + w * 0.4) * smooth(0.95, 0.45, up),
            );
            // The nose is bare and black, with a nostril on each side.
            let pad = smooth(0.236, 0.243, t + w * 0.15)
                * smooth(-0.15, 0.10, up)
                * smooth(0.021, 0.017, q.x.abs());
            blend(&mut c, dark * 1.4, pad);
            if pad > 0.5 {
                let hole = vec3(q.x.abs() - 0.0125, 0.0, (t - 0.253) * 0.7).length();
                return Spot {
                    colour: dark * (0.55 - 0.5 * smooth(0.006, 0.003, hole)),
                    hair: 0.0,
                    rough: 0.45,
                };
            }
        }
        Spot {
            colour: c.max(Vec3::ZERO),
            hair: hair * self.size,
            rough: 0.72,
        }
    }

    /// The ear: brown outside with a dark rim, white hair inside.
    pub(crate) fn ear(&self, across: f32, up: f32, inside: bool) -> Spot {
        if let Some(paint) = &self.horse {
            return self.horse_ear(paint, across, up, inside);
        }
        if let Some(who) = self.wild {
            return self.wild_ear(who, across, up, inside);
        }
        if let Some(coat) = &self.stock {
            return self.stock_ear(coat, across, up, inside);
        }
        let base =
            vec3(0.235, 0.098, 0.040).lerp(vec3(0.135, 0.100, 0.075), 0.35 + 0.65 * self.winter);
        let rim = smooth(0.72, 0.95, across.abs()).max(smooth(0.80, 0.98, up));
        let c = if inside {
            vec3(0.55, 0.45, 0.38)
        } else {
            base * 0.85
        };
        Spot {
            colour: c.lerp(vec3(0.035, 0.026, 0.020), rim * 0.85),
            hair: if inside { 0.009 } else { 0.005 } * self.size,
            rough: 0.7,
        }
    }
}
