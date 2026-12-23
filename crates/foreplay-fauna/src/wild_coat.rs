//! Coats of the wild animals with paws.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone, dice};
use bevy_math::{Vec3, vec3};

/// Whose coat it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wild {
    Bear,
}

/// Where a point is on an animal, with the numbers a coat is painted by.
struct Place {
    q: Vec3,
    n: Vec3,
    on: usize,
    /// Metres from the poll towards the nose, and how much it faces the brow.
    down: f32,
    brow: f32,
    /// Wobble, so that no border is a clean line.
    w: f32,
    /// Coarse and fine mottle.
    mottle: f32,
}

fn blend(c: &mut Vec3, to: Vec3, k: f32) {
    *c = c.lerp(to, k.clamp(0.0, 1.0));
}

const BARE: Vec3 = vec3(0.020, 0.017, 0.016);

impl Skin {
    pub(crate) fn wild(seed: u64, who: Wild) -> Self {
        Self {
            wild: Some(who),
            ..Self::white_tail(seed)
        }
    }

    pub(crate) fn wild_at(&self, who: Wild, q: Vec3, n: Vec3, on: usize, bones: &[Bone]) -> Spot {
        let head = bones[bone::HEAD];
        let along = (head.tail - head.head).normalize_or_zero();
        let place = Place {
            q,
            n,
            on,
            down: (q - head.head / self.size).dot(along),
            brow: n.dot(vec3(0.0, along.z, -along.y)),
            w: noise(q * 18.0, self.seed + 1),
            mottle: noise(q * 8.0, self.seed) * 0.12 + noise(q * 34.0, self.seed) * 0.10,
        };
        let mut spot = match who {
            Wild::Bear => self.bear_at(&place),
        };
        // Pads under the feet.
        if on >= bone::LEGS && n.y < -0.55 && q.y < 0.035 {
            spot = Spot {
                colour: BARE * 1.6,
                hair: 0.0,
                rough: 0.75,
            };
        }
        spot.colour = spot.colour.max(Vec3::ZERO);
        spot.hair *= self.size;
        spot
    }

    /// The bare nose, with its two nostrils: `None` off it.
    fn nose(&self, p: &Place, from: f32, half: f32, hole: Vec3) -> Option<Spot> {
        let on = p.on == bone::HEAD
            && p.down + p.w * 0.002 > from
            && p.brow > -0.35
            && p.q.x.abs() < half;
        on.then(|| {
            let d = vec3(p.q.x.abs(), p.q.y, p.q.z).distance(hole);
            Spot {
                colour: BARE * (1.0 - 0.85 * smooth(0.42 * half, 0.22 * half, d)),
                hair: 0.0,
                rough: 0.34,
            }
        })
    }

    /// Darker, shorter hair round the eyes. The eye is where the plan put it.
    fn mask(&self, p: &Place, c: &mut Vec3, eye: Vec3, wide: f32, k: f32) {
        let d = vec3(p.q.x.abs(), p.q.y, p.q.z).distance(eye);
        blend(c, BARE, smooth(wide, wide * 0.45, d + p.w * 0.1 * wide) * k);
    }

    fn bear_at(&self, p: &Place) -> Spot {
        if let Some(nose) = self.nose(p, 0.375, 0.034, vec3(0.015, 0.752, 1.140)) {
            return nose;
        }
        // Dark brown to honey, by the bear.
        let base = vec3(0.070, 0.036, 0.018).lerp(vec3(0.165, 0.092, 0.045), self.tint);
        let straw = vec3(0.36, 0.245, 0.135);
        let mut c = base * (1.0 + p.mottle);
        let mut hair = 0.050;
        if p.on != bone::HEAD {
            // Grizzled over the hump and down the back.
            let up = smooth(0.62, 0.98, p.q.y + p.w * 0.05);
            let tips = noise(p.q * 60.0, self.seed + 3) * 0.5 + 0.5;
            blend(&mut c, straw, up * (0.18 + 0.42 * tips));
            hair += 0.022 * smooth(0.45, 0.10, (p.q.z - 0.22).abs()) * up;
            let low = smooth(0.62, 0.22, p.q.y + p.w * 0.04);
            blend(&mut c, base * 0.42, low * 0.85);
            hair -= 0.032 * smooth(0.42, 0.10, p.q.y) + 0.010 * smooth(0.08, 0.03, p.q.y);
        }
        if p.on == bone::HEAD {
            let short = smooth(0.02, 0.24, p.down);
            hair = 0.036 * (1.0 - short) + 0.007;
            blend(&mut c, straw * 0.8, smooth(0.16, 0.05, p.down) * 0.30);
            // The muzzle is paler, and dark round the lips and the eyes.
            blend(&mut c, straw * 0.75, smooth(0.20, 0.28, p.down + p.w * 0.01) * 0.6);
            self.mask(p, &mut c, vec3(0.062, 0.850, 0.962), 0.040, 0.75);
            blend(&mut c, BARE * 1.5, smooth(-0.45, -0.8, p.brow) * short * 0.7);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.62,
        }
    }

    pub(crate) fn wild_ear(&self, who: Wild, across: f32, up: f32, inside: bool) -> Spot {
        let rim = smooth(0.70, 0.95, across.abs()).max(smooth(0.80, 0.98, up));
        let (c, edge, hair) = match who {
            Wild::Bear => {
                let base = vec3(0.070, 0.036, 0.018).lerp(vec3(0.165, 0.092, 0.045), self.tint);
                (base * if inside { 0.8 } else { 1.0 }, base * 1.5, 0.028)
            }
        };
        Spot {
            colour: c.lerp(edge, rim * 0.6),
            hair: hair * self.size,
            rough: 0.66,
        }
    }

    pub(crate) fn claw(&self) -> Vec3 {
        match self.wild {
            Some(Wild::Bear) => vec3(0.075, 0.055, 0.038) * (0.7 + 0.8 * dice(self.seed, 9)),
            _ => vec3(0.05, 0.042, 0.036),
        }
    }

    pub(crate) fn whisker(&self) -> Vec3 {
        Vec3::splat(0.62)
    }
}
