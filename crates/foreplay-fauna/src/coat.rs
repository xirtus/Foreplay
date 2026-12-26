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
    /// The colours of a house cat.
    pub(crate) fur: Option<crate::house_coat::Fur>,
    /// What it wears if it is a farm animal or kin of one.
    pub(crate) stock: Option<Coat>,
    /// Its size beside the plan's sheet.
    pub size: f32,
    /// How far its skin lies under the outline it was drawn to, in metres: see
    /// `Plan::undress`.
    pub(crate) deep: f32,
    /// Whether it is a wolf on its lean body, whose hair is held up by wool.
    pub lean: bool,
    pub(crate) tint: f32,
    /// Without the yellow and red pigment, as a white tiger is.
    pub(crate) pale: bool,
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

impl Spot {
    /// Part of the way to another.
    pub(crate) fn toward(self, b: Self, t: f32) -> Self {
        Self {
            colour: self.colour.lerp(b.colour, t),
            hair: self.hair + (b.hair - self.hair) * t,
            rough: self.rough + (b.rough - self.rough) * t,
        }
    }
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
            fur: None,
            dog: None,
            stock: None,
            size: 1.0,
            deep: 0.0,
            lean: false,
            tint: dice(seed, 4),
            pale: false,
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
        let winter = self.winter_at(q, on);
        let base = self.deer_brown(winter);
        let white = vec3(0.68, 0.62, 0.53);
        let dark = vec3(0.022, 0.018, 0.016);
        let mottle = noise(q * 9.0, self.seed) * 0.13 + noise(q * 31.0, self.seed) * 0.09;
        // Wobble, so that no border on the animal is a clean line.
        let w = noise(q * 22.0, self.seed + 1) * 0.012;
        // Guard hairs of a doe in winter: 51 mm on the shoulder, 66 on the back,
        // 63 on the neck, 82 on the belly, 17 on the legs (Acta Theriologica 41).
        let long = 0.051 + 0.015 * smooth(0.84, 0.94, q.y) + 0.012 * smooth(0.4, 0.9, -n.y);
        // While it moults the new hair is as long under the old as beside it.
        let grown = if self.winter >= 1.0 { 1.0 } else { 0.55 * self.winter };
        let mut hair = 0.011 + (long - 0.011) * grown;
        let mut c = base * (1.0 + mottle);
        let limb = on >= bone::LEGS;
        let blend = |c: &mut Vec3, to: Vec3, k: f32| *c = c.lerp(to, k.clamp(0.0, 1.0));

        if on <= bone::CHEST || limb || on == bone::NECK {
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
            hair *= 1.0 - (0.62 + 0.10 * grown) * low;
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
            hair = 0.038 + 0.050 * grown;
        }
        if on == bone::NECK || on == bone::NAPE {
            hair *= 1.35 - 0.20 * grown;
            // The brown of the cheeks runs out on the neck.
            let m = crate::deer::SKULL.mm(q);
            c = Self::deer_cheek(c, m);
            // It begins as short as the fur of the head is.
            hair = hair.min(0.016 + 0.000_16 * (-190.0 - m.z).max(0.0));
            // The throat patch, high up under the jaw.
            let throat = smooth(0.1, 0.6, n.z - n.y * 0.4)
                * smooth(-150.0, -84.0, m.y + 1000.0 * w)
                * smooth(0.055, 0.03, q.x.abs() + w);
            blend(&mut c, white, throat);
        }
        if on == bone::HEAD {
            return self.deer_face(q, base, mottle, w / 0.012);
        }
        Spot {
            colour: c.max(Vec3::ZERO),
            hair: hair * self.size,
            rough: 0.72,
        }
    }

    /// How much of the winter coat is through at a place. In autumn it comes
    /// first on back and face, and the summer hair falls out in patches.
    fn winter_at(&self, q: Vec3, on: usize) -> f32 {
        if self.winter <= 0.0 || self.winter >= 1.0 {
            return self.winter;
        }
        let patch = 0.75 * noise(q * vec3(6.0, 8.0, 6.0), self.seed + 8)
            + 0.55 * noise(q * vec3(24.0, 30.0, 11.0), self.seed + 9);
        let first = 0.8 * smooth(0.84, 0.93, q.y) + match on {
                bone::HEAD => 0.9,
                bone::NECK | bone::NAPE => -0.45,
                _ => 0.0,
            };
        smooth(-0.85, 0.85, 3.0 * self.winter - 1.8 + patch + first)
    }

    /// The colour of one hair of a moulting deer, where the coat has `colour`:
    /// it is an old tan one or a new grey one, by `pick`, a number of its own
    /// from 0 to 1. All the year else it is the colour of the coat.
    pub fn one_hair(&self, colour: Vec3, p: Vec3, on: usize, pick: f32) -> Vec3 {
        if self.winter <= 0.0 || self.winter >= 1.0 {
            return colour;
        }
        let q = p / self.size;
        let much = self.winter_at(q, on);
        // They fall out in tufts, longer than they are wide.
        let tuft = 0.5 + 0.5 * noise(q * vec3(110.0, 130.0, 40.0), self.seed + 12);
        let one = self.deer_brown(f32::from(u8::from(0.45 * pick + 0.55 * tuft < much)));
        let brown = 1.0 - smooth(0.24, 0.45, colour.min_element());
        colour.lerp(colour * one / self.deer_brown(much), brown)
    }

    /// The brown of its back: tan to rufous in summer, by the seed, and grey in
    /// winter. Measured on photographs of eight wild ones in plain daylight.
    fn deer_brown(&self, winter: f32) -> Vec3 {
        let red = vec3(0.262, 0.138, 0.068).lerp(vec3(0.280, 0.168, 0.090), self.tint);
        red.lerp(vec3(0.190, 0.152, 0.116), winter)
    }

    /// Greyer brown on the cheeks, `m` on the skull in millimetres. It runs out
    /// down the neck, with no line where head and neck meet.
    fn deer_cheek(base: Vec3, m: Vec3) -> Vec3 {
        let ahead = m.z + 0.8 * (m.y + 40.0).min(0.0);
        base.lerp(vec3(0.225, 0.172, 0.125), 0.45 * smooth(-350.0, -200.0, ahead))
    }

    /// The face of a white-tailed deer: a rufous cap, a dusky bridge, white
    /// round the eye, behind the nose and on chin and throat.
    fn deer_face(&self, q: Vec3, base: Vec3, mottle: f32, w: f32) -> Spot {
        use crate::deer::{PUPIL, SKULL};
        let blend = |c: &mut Vec3, to: Vec3, k: f32| *c = c.lerp(to, k.clamp(0.0, 1.0));
        let white = vec3(0.62, 0.56, 0.48);
        let dark = vec3(0.018, 0.015, 0.014);
        let m = SKULL.mm(q);
        let m = vec3(m.x.abs(), m.y, m.z);
        let stroke = noise(q * vec3(60.0, 46.0, 18.0), self.seed + 3);
        let fleck = 1.0 + mottle + 0.14 * stroke;
        // The bare nose reaches back over the nostrils, highest in the middle.
        let edge = 6.0 - 0.55 * (m.y - 26.0).max(0.0) - 0.30 * (m.x - 12.0).max(0.0);
        let pad = m.z - edge;
        if pad > 0.0 && m.y > 13.0 && m.x < 31.0 {
            return Spot {
                colour: dark * (1.0 + 2.0 * mottle),
                hair: 0.0,
                rough: 0.42,
            };
        }
        let mut hair = 0.0032
            + 0.0050 * smooth(-60.0, -200.0, m.z)
            + 0.0060 * smooth(-190.0, -260.0, m.z);
        // Brown cheeks, paler and greyer towards the nose.
        let mut c = Self::deer_cheek(base, m) * fleck;
        blend(
            &mut c,
            vec3(0.260, 0.205, 0.155) * fleck,
            smooth(-150.0, -50.0, m.z) * 0.55,
        );
        // The bridge, dusky, broad between the eyes and narrow at the nose.
        let half = 14.0 + 11.0 * smooth(-60.0, -150.0, m.z);
        let above = m.y - (34.0 - 0.27 * m.z);
        let bridge = smooth(half + 8.0, half - 6.0, m.x + 3.0 * w) * smooth(-14.0, 2.0, above);
        blend(
            &mut c,
            vec3(0.085, 0.064, 0.052) * fleck,
            bridge * smooth(-196.0, -160.0, m.z + 5.0 * w) * 0.78,
        );
        // The cap of the forehead, with dark hairs in it.
        let cap = smooth(-150.0, -176.0, m.z + 5.0 * w) * smooth(84.0, 102.0, m.y + 0.10 * m.x);
        blend(
            &mut c,
            base * vec3(0.92, 0.88, 0.86) * (1.0 + 1.6 * mottle + 0.35 * stroke),
            cap * 0.85,
        );
        hair += 0.004 * cap;
        // White round the eye, most above and before it, and a black rim.
        let d = m - PUPIL;
        let ring = vec3(d.x * 0.5, d.y, d.z * 0.72).length() + 2.5 * w;
        blend(&mut c, white * 0.88, smooth(30.0, 18.0, ring) * (0.68 + 0.10 * smooth(-10.0, 10.0, d.y)));
        blend(&mut c, dark, smooth(16.5, 13.5, ring) * 0.85);
        // The gland before the eye, where the tears run.
        let tear = smooth(4.0, 1.5, (d.y + 0.50 * d.z.max(0.0) + 2.0).abs())
            * smooth(16.0, 21.0, d.z)
            * smooth(40.0, 32.0, d.z);
        blend(&mut c, dark * 2.0, tear * 0.85);
        // The white band behind the nose, broken by black on top.
        let band = smooth(-19.0, -9.0, pad + 3.0 * w) * smooth(48.0, 38.0, m.y);
        blend(&mut c, white, band * 0.92);
        let rim = smooth(-9.0, -2.0, pad + 2.0 * w) * smooth(32.0, 42.0, m.y);
        blend(&mut c, dark * 2.0, rim * 0.8);
        // White chin, jaw and throat, and a black mark on the lower lip.
        let chin = smooth(3.0, -5.0, m.y + 2.0 * w) * smooth(-120.0, -60.0, m.z);
        blend(&mut c, white, chin * 0.95);
        let mark = vec3((m.x - 19.0) / 9.0, (m.y + 2.0) / 8.0, (m.z + 40.0) / 9.0).length();
        blend(&mut c, dark * 2.0, smooth(1.2, 0.6, mark + 0.2 * w) * 0.8);
        let throat = smooth(-12.0, -26.0, m.y + 4.0 * w) * smooth(-105.0, -140.0, m.z);
        blend(&mut c, white, throat * 0.85);
        hair += 0.008 * throat;
        // Short before the eye, or it could not see ahead.
        let clear = (d - vec3(0.0, 0.0, 8.0)).length();
        hair *= 1.0 - 0.75 * smooth(36.0, 17.0, clear);
        Spot {
            colour: c.max(Vec3::ZERO),
            hair: hair * self.size,
            rough: 0.68,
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
            self.deer_brown(0.35 + 0.65 * self.winter);
        let rim = smooth(0.80, 0.97, across.abs()).max(smooth(0.88, 0.99, up));
        let c = if inside {
            // Long white hair off both edges, thin skin showing between.
            let thin = smooth(0.62, 0.10, (across + 0.12).abs()) * smooth(0.02, 0.30, up);
            vec3(0.56, 0.49, 0.42).lerp(vec3(0.250, 0.150, 0.105), 0.62 * thin)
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
