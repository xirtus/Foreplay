//! Horse colours: bay, chestnut, black, dapple grey, palomino, and the white
//! marks that make each one somebody.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone, dice};
use bevy_math::{Vec3, vec3};

/// The colour of a horse.
#[derive(Clone, Copy, Debug)]
pub struct Paint {
    pub body: Vec3,
    /// Lower legs, and the rims of the ears.
    pub points: Vec3,
    /// Mane and tail.
    pub mane: Vec3,
    /// How clearly it is dappled.
    pub dapple: f32,
    /// How high the white goes on each leg, in metres.
    pub socks: [f32; 4],
    /// Width of the white down the face, and how far down it runs, 0..1.
    pub blaze: [f32; 2],
    /// A zebra's stripes, instead of all of it.
    pub stripes: bool,
}

impl Paint {
    const PLAIN: Self = Self {
        body: vec3(0.150, 0.056, 0.022),
        points: vec3(0.012, 0.009, 0.008),
        mane: vec3(0.011, 0.009, 0.008),
        dapple: 0.10,
        socks: [0.0; 4],
        blaze: [0.0; 2],
        stripes: false,
    };
    pub(crate) const STRIPES: Self = Self {
        mane: vec3(0.017, 0.013, 0.011),
        stripes: true,
        ..Self::PLAIN
    };
    pub const BAY: Self = Self::PLAIN;
    pub const CHESTNUT: Self = Self {
        body: vec3(0.215, 0.080, 0.030),
        points: vec3(0.170, 0.062, 0.025),
        mane: vec3(0.235, 0.098, 0.042),
        ..Self::PLAIN
    };
    pub const BLACK: Self = Self {
        body: vec3(0.017, 0.013, 0.011),
        ..Self::PLAIN
    };
    pub const GREY: Self = Self {
        body: vec3(0.360, 0.355, 0.345),
        points: vec3(0.060, 0.058, 0.058),
        mane: vec3(0.300, 0.290, 0.275),
        dapple: 1.0,
        ..Self::PLAIN
    };
    pub const PALOMINO: Self = Self {
        body: vec3(0.375, 0.194, 0.107),
        points: vec3(0.390, 0.210, 0.115),
        mane: vec3(0.720, 0.640, 0.500),
        ..Self::PLAIN
    };

    /// The colour and the marks this seed was born with.
    pub fn pick(seed: u64) -> Self {
        let own = |k: u64| dice(seed, 60 + k);
        let mut paint = match own(0) {
            x if x < 0.36 => Self::BAY,
            x if x < 0.62 => Self::CHESTNUT,
            x if x < 0.76 => Self::BLACK,
            x if x < 0.89 => Self::GREY,
            _ => Self::PALOMINO,
        };
        paint.body *= 0.85 + 0.35 * own(1);
        for (i, sock) in paint.socks.iter_mut().enumerate() {
            if own(2 + i as u64) < 0.42 {
                *sock = 0.13 + 0.26 * own(6 + i as u64);
            }
        }
        if own(10) < 0.65 {
            paint.blaze = [
                0.017 + 0.018 * own(11),
                if own(12) < 0.4 { 0.22 } else { 0.95 },
            ];
        }
        paint
    }
}

const WHITE: Vec3 = vec3(0.70, 0.67, 0.61);
const BARE: Vec3 = vec3(0.045, 0.037, 0.035);

/// How far it is to the middle of the nearest coin, where coins lie about one
/// apart in no order.
fn coins(p: Vec3, seed: u64) -> f32 {
    let cell = p.floor();
    let mut near = 9.0f32;
    for i in 0..27 {
        let c = cell + vec3((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - 1.0;
        let id = c.to_array().iter().fold(0u64, |id, &n| {
            id.wrapping_mul(1031).wrapping_add((n as i64 + 512) as u64)
        });
        let at = vec3(
            dice(seed, 3 * id),
            dice(seed, 3 * id + 1),
            dice(seed, 3 * id + 2),
        );
        near = near.min(p.distance(c + at * 0.8 + 0.1));
    }
    near
}

impl Skin {
    pub(crate) fn horse(seed: u64, paint: Paint) -> Self {
        Self {
            horse: Some(paint),
            ..Self::white_tail(seed)
        }
    }

    pub(crate) fn horse_at(
        &self,
        paint: &Paint,
        q: Vec3,
        n: Vec3,
        on: usize,
        bones: &[Bone],
    ) -> Spot {
        if paint.stripes {
            return self.zebra_at(q, n, on, bones);
        }
        let w = noise(q * 14.0, self.seed + 1);
        let mottle = noise(q * 7.0, self.seed) * 0.07 + noise(q * 26.0, self.seed) * 0.05;
        let mut c = paint.body * (1.0 + mottle);
        // 12 mm in summer on the neck (PMC5900864, British horses,
        // winter 47); shorter down the legs.
        let mut hair = 0.012 - 0.006 * smooth(0.75, 0.45, q.y);
        let blend = |c: &mut Vec3, to: Vec3, k: f32| *c = c.lerp(to, k.clamp(0.0, 1.0));
        if on <= bone::NAPE || on >= bone::LEGS {
            // Lighter in the flank and under the belly, darker along the back.
            blend(
                &mut c,
                paint.body * 1.45,
                smooth(1.10, 0.86, q.y + w * 0.02) * 0.45,
            );
            blend(
                &mut c,
                paint.body * 0.62,
                smooth(1.36, 1.46, q.y + w * 0.02) * 0.45 * f32::from(u8::from(on <= bone::CHEST)),
            );
            // Dapples: pale coins in a darker net.
            let coin = 1.0 - coins(q * 17.0 + w * 0.12, self.seed + 5);
            let round = smooth(1.55, 1.30, q.y) * 0.4 + 0.6;
            let net = smooth(0.72, 0.38, coin) * round * smooth(0.55, 0.85, q.y);
            blend(&mut c, paint.body * 0.42, net * paint.dapple * 0.62);
        }
        if on >= bone::LEGS {
            let leg = usize::from(q.x < 0.0) + if q.z > -0.1 { 0 } else { 2 };
            let high = if leg < 2 { 0.52 } else { 0.66 };
            blend(
                &mut c,
                paint.points,
                smooth(high + 0.10, high - 0.08, q.y + w * 0.03),
            );
            let sock = paint.socks[leg];
            if sock > 0.0 {
                blend(
                    &mut c,
                    WHITE,
                    smooth(sock + 0.012, sock - 0.012, q.y + w * 0.022),
                );
            }
            // The coronet, and the horn of the hoof with its growth rings.
            let slant = q.y - 0.10 + (if leg < 2 { q.z - 0.535 } else { q.z + 0.572 }) * -0.16;
            if slant < 0.0 {
                let horn = if sock > 0.0 {
                    vec3(0.235, 0.185, 0.135)
                } else {
                    vec3(0.060, 0.050, 0.043)
                };
                let ring = 1.0 + 0.16 * noise(vec3(q.x * 9.0, q.y * 190.0, q.z * 9.0), self.seed);
                return Spot {
                    colour: horn * ring,
                    hair: 0.0,
                    rough: 0.42,
                };
            }
        }
        if on == bone::HEAD {
            let axis = bones[bone::HEAD];
            let along = (axis.tail - axis.head).normalize_or_zero();
            let t = (q - axis.head / self.size).dot(along);
            let up = n.dot(vec3(0.0, along.z, -along.y));
            // The short dark velvet of the muzzle and round the eye.
            let velvet = smooth(0.39, 0.475, t - up * 0.02 + w * 0.012);
            let grey = vec3(0.058, 0.050, 0.048).lerp(paint.body * 0.4, 0.15);
            blend(&mut c, grey * (1.0 + 2.0 * mottle), velvet * 0.95);
            hair *= 0.55 * (1.0 - 0.72 * velvet);
            let eye = vec3(q.x.abs(), q.y, q.z) - vec3(0.0935, 1.724, 1.207);
            let d = eye.length();
            blend(&mut c, BARE, smooth(0.033, 0.024, d + w * 0.004) * 0.7);
            // Star, stripe or blaze.
            let [wide, long] = paint.blaze;
            if wide > 0.0 {
                let from = smooth(0.085, 0.115, t + w * 0.01)
                    * smooth(long * 0.55, long * 0.55 - 0.05, t + w * 0.02);
                let half = wide
                    * (1.25
                        + 0.6 * smooth(0.22, 0.12, t)
                        + 0.35 * noise(vec3(0.0, t * 16.0, 0.0), self.seed + 2));
                blend(
                    &mut c,
                    WHITE,
                    from * smooth(half + 0.004, half - 0.004, q.x.abs() + w * 0.003)
                        * smooth(0.1, 0.35, up),
                );
            }
        }
        if on == bone::TAIL {
            blend(&mut c, paint.mane, 0.8);
        }
        Spot {
            colour: c.max(Vec3::ZERO),
            hair: hair * self.size,
            rough: 0.64,
        }
    }

    pub(crate) fn horse_ear(&self, paint: &Paint, across: f32, up: f32, inside: bool) -> Spot {
        if paint.stripes {
            return self.zebra_ear(across, up, inside);
        }
        let rim = smooth(0.70, 0.95, across.abs()).max(smooth(0.80, 0.98, up));
        let c = if inside {
            paint.body * 0.55 + 0.06
        } else {
            paint.body
        };
        Spot {
            colour: c.lerp(paint.points, rim * 0.7),
            hair: if inside { 0.014 } else { 0.004 } * self.size,
            rough: 0.6,
        }
    }

    /// The colour of one lock of mane or tail.
    pub(crate) fn lock(&self, id: u64) -> Spot {
        let shade = 0.75 + 0.55 * dice(self.seed + 21, id);
        Spot {
            colour: self.horse.map_or(vec3(0.075, 0.040, 0.024), |p| p.mane) * shade,
            hair: 0.030 * self.size,
            rough: 0.49,
        }
    }
}
