//! Coats of the wild animals with paws.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone, dice};
use bevy_math::{Vec3, vec2, vec3};

/// Whose coat it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wild {
    Bear,
    Raccoon,
    Mouse,
    Wolf,
    Lynx,
    Camel,
    Hippo,
    Croc(crate::croc::Croc),
}

/// Where a point is on an animal, with the numbers a coat is painted by.
struct Place {
    q: Vec3,
    on: usize,
    /// Metres from the poll towards the nose, and how much it faces the brow.
    down: f32,
    brow: f32,
    /// 1 on the throat side of the neck, -1 along the mane.
    under: f32,
    /// In front of the foot, where a nail is.
    nail: bool,
    /// Wobble, so that no border is a clean line.
    w: f32,
    /// Coarse and fine mottle.
    mottle: f32,
}

fn blend(c: &mut Vec3, to: Vec3, k: f32) {
    *c = c.lerp(to, k.clamp(0.0, 1.0));
}

/// The eye of a wolf, for its mask.
const EYE: Vec3 = vec3(0.044, 0.8404, 0.6507);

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
            on,
            down: (q - head.head / self.size).dot(along),
            brow: n.dot(vec3(0.0, along.z, -along.y)),
            under: {
                let b = bones[on];
                let along = (b.tail - b.head).normalize_or(Vec3::Z);
                n.dot(vec3(0.0, -along.z, along.y))
            },
            nail: q.z > bones[on].tail.z / self.size + 0.040,
            w: noise(q * 18.0, self.seed + 1),
            mottle: noise(q * 8.0, self.seed) * 0.12 + noise(q * 34.0, self.seed) * 0.10,
        };
        let mut spot = match who {
            Wild::Bear => self.bear_at(&place),
            Wild::Raccoon => self.raccoon_at(&place, bones),
            Wild::Mouse => self.mouse_at(&place, bones),
            Wild::Wolf => self.wolf_at(&place, bones),
            Wild::Lynx => self.lynx_at(&place, bones),
            Wild::Camel => self.camel_at(&place),
            Wild::Hippo => Spot {
                colour: crate::hippo::dye(q).0,
                hair: 0.0,
                rough: 0.40,
            },
            Wild::Croc(who) => {
                return Spot {
                    colour: crate::croc_body::hide(who).dye(q).0,
                    hair: 0.0,
                    rough: 0.45,
                };
            }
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

    /// The bare nose: `None` off it.
    fn nose(&self, p: &Place, from: f32, half: f32) -> Option<Spot> {
        let on = p.on == bone::HEAD
            && p.down + p.w * 0.002 > from
            && p.brow > -0.35
            && p.q.x.abs() < half;
        on.then(|| Spot {
            colour: BARE * (1.0 + 2.0 * p.mottle),
            hair: 0.0,
            rough: 0.34,
        })
    }

    /// Darker, shorter hair round the eyes. The eye is where the plan put it.
    fn mask(&self, p: &Place, c: &mut Vec3, eye: Vec3, wide: f32, k: f32) {
        let d = vec3(p.q.x.abs(), p.q.y, p.q.z).distance(eye);
        blend(c, BARE, smooth(wide, wide * 0.45, d + p.w * 0.1 * wide) * k);
    }

    /// Sand on the legs and the belly; rusty wool on the hump, the shoulders
    /// and down the back and throat of the neck.
    fn camel_at(&self, p: &Place) -> Spot {
        let q = p.q;
        let sand = vec3(0.400, 0.245, 0.135).lerp(vec3(0.480, 0.320, 0.190), self.tint);
        let rust = vec3(0.255, 0.115, 0.045);
        let dark = vec3(0.085, 0.040, 0.020);
        let mut c = sand * (1.0 + 0.8 * p.mottle);
        let mut hair = 0.010;
        let w = p.w * 0.05;
        // How far up the trunk: the wool begins above a line that dips over
        // the shoulder and rises to the flank.
        let line =
            1.30 + 0.22 * smooth(0.10, -0.60, q.z) - 0.10 * smooth(0.16, 0.0, (q.z - 0.42).abs());
        let neck = p.on == bone::NECK || p.on == bone::NAPE;
        if p.on <= bone::NECK || p.on >= bone::LEGS {
            let wool =
                smooth(line - 0.06, line + 0.12, q.y + w) * smooth(1.02, 0.60, q.z + w * 2.0);
            blend(&mut c, rust * (1.0 + p.mottle * 1.6), wool * 0.80);
            hair += 0.026 * wool;
            // The crest of the hump, dark and long.
            let crest = smooth(1.76, 1.90, q.y + w * 0.6) * smooth(0.30, 0.12, (q.z - 0.02).abs());
            blend(&mut c, dark, crest * 0.75);
            hair += 0.050 * crest;
            let spine = smooth(0.09, 0.03, q.x.abs() + w * 0.3) * smooth(1.55, 1.64, q.y);
            blend(&mut c, dark, spine * 0.45);
            blend(
                &mut c,
                sand * 1.25 + 0.02,
                smooth(1.16, 1.02, q.y + w) * 0.6,
            );
        }
        if neck {
            hair += 0.003;
            // Where the neck's middle line is at this height or this far out.
            let throat = smooth(0.30, 0.85, p.under) * smooth(0.06, 0.03, q.x.abs() + w * 0.4);
            let mane = smooth(0.30, 0.85, -p.under) * smooth(0.055, 0.02, q.x.abs() + w * 0.4);
            let high = smooth(1.30, 1.75, q.y);
            blend(
                &mut c,
                dark * 1.6,
                (throat * (0.35 + 0.5 * high)).max(mane * 0.75),
            );
            hair += 0.050 * throat * high + 0.045 * mane;
        }
        if p.on == bone::HEAD {
            hair = 0.0055 + 0.022 * smooth(0.06, -0.03, p.down);
            blend(&mut c, rust, smooth(0.10, 0.0, p.down + p.w * 0.02) * 0.6);
            // Paler round the mouth, dark in the corners of the eye.
            blend(
                &mut c,
                sand * 0.62,
                smooth(0.32, 0.40, p.down + p.w * 0.01) * 0.55,
            );
            self.mask(p, &mut c, vec3(0.080, 2.138, 1.655), 0.036, 0.85);
            hair *= 1.0 - 0.6 * smooth(0.36, 0.42, p.down);
            // The beard under the jaw.
            let beard = smooth(-0.55, -0.85, p.brow) * smooth(0.24, 0.12, p.down);
            blend(&mut c, dark, beard * 0.8);
            hair += 0.055 * beard;
        }
        if p.on >= bone::LEGS {
            hair += (0.0075 - hair) * smooth(1.14, 0.90, q.y + w);
            // Worn, grey and bare where it kneels.
            let knee = if q.z > -0.1 {
                vec3(0.149, 0.570, 0.478)
            } else {
                vec3(0.170, 1.040, -0.319)
            };
            let pad = smooth(
                0.062,
                0.036,
                vec3(q.x.abs(), q.y, q.z).distance(knee) + p.w * 0.004,
            );
            blend(&mut c, vec3(0.120, 0.085, 0.062), pad * 0.8);
            hair *= 1.0 - pad;
            blend(
                &mut c,
                sand * 0.55,
                smooth(0.16, 0.03, q.y + p.w * 0.01) * 0.6,
            );
            if q.y < 0.040 && p.nail {
                return Spot {
                    colour: vec3(0.055, 0.040, 0.030),
                    hair: 0.0,
                    rough: 0.45,
                };
            }
        }
        // The pad of the breast.
        let breast = smooth(1.010, 0.985, q.y) * smooth(0.14, 0.08, (q.z - 0.25).abs());
        if p.on == bone::CHEST {
            blend(&mut c, vec3(0.075, 0.055, 0.042), breast);
            hair *= 1.0 - breast;
        }
        if p.on == bone::TAIL {
            blend(&mut c, dark, smooth(1.40, 1.15, q.y) * 0.8);
            hair = 0.016;
        }
        Spot {
            colour: c,
            hair,
            rough: 0.62,
        }
    }

    fn bear_at(&self, p: &Place) -> Spot {
        if let Some(nose) = self.nose(p, 0.375, 0.034) {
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
            blend(&mut c, straw * 0.8, smooth(0.23, 0.12, p.down) * 0.30);
            // The muzzle is paler, and dark round the lips and the eyes.
            blend(
                &mut c,
                straw * 0.75,
                smooth(0.20, 0.28, p.down + p.w * 0.01) * 0.6,
            );
            self.mask(p, &mut c, vec3(0.062, 0.850, 0.962), 0.040, 0.75);
            blend(
                &mut c,
                BARE * 1.5,
                smooth(-0.45, -0.8, p.brow) * short * 0.7,
            );
        }
        Spot {
            colour: c,
            hair,
            rough: 0.62,
        }
    }

    /// How far along the tail a point is, 0 at the root and 1 at the tip.
    fn tail_way(&self, p: &Place, bones: &[Bone]) -> f32 {
        let b = bones[bone::TAIL];
        let way = (b.tail - b.head) / self.size;
        ((p.q - b.head / self.size).dot(way) / way.length_squared()).clamp(0.0, 1.0)
    }

    fn raccoon_at(&self, p: &Place, bones: &[Bone]) -> Spot {
        if let Some(nose) = self.nose(p, 0.326, 0.026) {
            return nose;
        }
        let grey = vec3(0.150, 0.125, 0.098).lerp(vec3(0.115, 0.098, 0.082), self.tint);
        let black = vec3(0.016, 0.013, 0.012);
        let white = vec3(0.60, 0.56, 0.49);
        // Grizzled: every hair is banded, so tips and roots mix.
        let tips = noise(p.q * 70.0, self.seed + 3) * 0.5 + 0.5;
        let mut c = grey.lerp(white, 0.10 + 0.30 * tips * tips) * (1.0 + p.mottle);
        let mut hair = 0.060;
        if p.on != bone::HEAD && p.on != bone::TAIL {
            blend(&mut c, black, smooth(0.80, 0.96, p.q.y + p.w * 0.05) * 0.45);
            blend(&mut c, grey * 1.5, smooth(0.52, 0.40, p.q.y) * 0.4);
        }
        if p.on >= bone::LEGS {
            let low = smooth(0.42, 0.16, p.q.y + p.w * 0.02);
            blend(&mut c, grey * 1.1, low * 0.8);
            hair = 0.052 - 0.043 * smooth(0.40, 0.14, p.q.y);
        }
        if p.on == bone::TAIL {
            // Five to seven dark rings and a dark tip.
            let t = self.tail_way(p, bones) + p.w * 0.010;
            let ring = smooth(-0.15, 0.25, (t * 6.4 * std::f32::consts::TAU).cos());
            c = c.lerp(grey * 1.7, 0.5);
            blend(&mut c, black, ring * smooth(0.04, 0.12, t) * 0.92);
            blend(&mut c, black, smooth(0.90, 0.95, t));
            hair = 0.075;
        }
        if p.on == bone::HEAD {
            let x = p.q.x.abs();
            hair = 0.036 * smooth(0.22, 0.04, p.down) + 0.009;
            // White brow, black mask that runs down the cheek, pale muzzle with
            // a dark line up the middle.
            let face = smooth(0.055, 0.085, p.down);
            blend(&mut c, white, face * smooth(0.24, 0.20, p.down) * 0.75);
            let d = vec3(x, p.q.y, p.q.z) - vec3(0.062, 0.738, 0.790);
            let slant = vec3(d.x * 0.62 + d.y * 0.42, d.y * 1.15 - d.x * 0.45, d.z * 0.62);
            blend(
                &mut c,
                black,
                smooth(0.070, 0.056, slant.length() + p.w * 0.004),
            );
            blend(
                &mut c,
                white,
                smooth(0.215, 0.235, p.down) * smooth(0.012, 0.022, x) * 0.95,
            );
            let line = smooth(0.020, 0.011, x + p.w * 0.002) * smooth(0.2, 0.5, p.brow);
            blend(&mut c, black, line * smooth(0.10, 0.15, p.down) * 0.9);
            blend(&mut c, white, smooth(-0.35, -0.7, p.brow) * 0.7);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.66,
        }
    }

    fn mouse_at(&self, p: &Place, bones: &[Bone]) -> Spot {
        let pink = vec3(0.46, 0.235, 0.190);
        if let Some(nose) = self.nose(p, 0.363, 0.018) {
            return Spot {
                colour: pink * 0.95,
                ..nose
            };
        }
        let brown = vec3(0.150, 0.102, 0.062).lerp(vec3(0.115, 0.092, 0.070), self.tint);
        let mut c = brown * (1.0 + p.mottle);
        let mut hair = 0.050;
        blend(
            &mut c,
            brown * 0.6,
            smooth(0.46, 0.60, p.q.y + p.w * 0.03) * 0.6,
        );
        blend(
            &mut c,
            vec3(0.36, 0.30, 0.235),
            smooth(0.31, 0.20, p.q.y + p.w * 0.03) * 0.85,
        );
        if p.on == bone::TAIL {
            // Rings of scales with a few short hairs.
            let t = self.tail_way(p, bones);
            let ring = 0.90 + 0.14 * (t * 900.0).sin();
            let bare = smooth(0.02, 0.09, t);
            blend(&mut c, vec3(0.30, 0.185, 0.150) * ring, bare);
            hair = 0.040 * (1.0 - bare) + 0.0035 * smooth(0.4, 0.6, p.mottle * 4.0 + 0.5);
        }
        if p.on >= bone::LEGS {
            let bare = smooth(0.075, 0.045, p.q.y);
            blend(&mut c, pink, bare * 0.95);
            hair = 0.034 * smooth(0.04, 0.16, p.q.y) + 0.003;
        }
        if p.on == bone::HEAD {
            hair = 0.028 * smooth(0.36, 0.05, p.down) + 0.007;
        }
        Spot {
            colour: c,
            hair,
            rough: 0.60,
        }
    }

    fn wolf_at(&self, p: &Place, bones: &[Bone]) -> Spot {
        // Bare down to the lip, with a coarse skin.
        let high = (p.q - vec3(0.0, 0.858, 0.515)).dot(vec3(0.0, 0.953, 0.304));
        let under = Place {
            brow: if high > -0.010 - 0.011 * smooth(0.012, 0.003, p.q.x.abs()) {
                1.0
            } else {
                -1.0
            },
            ..*p
        };
        if let Some(nose) = self.nose(&under, 0.266, 0.024) {
            return nose;
        }
        // From pale to black by the wolf; most are grey over cream.
        let dark = smooth(0.80, 0.95, self.tint);
        let grey = vec3(0.190, 0.176, 0.157).lerp(vec3(0.030, 0.027, 0.026), dark);
        let cream = vec3(0.60, 0.55, 0.465).lerp(vec3(0.060, 0.052, 0.046), dark);
        let tan = vec3(0.270, 0.182, 0.112).lerp(vec3(0.040, 0.034, 0.030), dark);
        let black = vec3(0.022, 0.019, 0.018);
        // Black tips lie in clumps that run down the flank.
        let tips = noise(p.q * vec3(30.0, 13.0, 40.0), self.seed + 3) * 0.6
            + noise(p.q * vec3(70.0, 34.0, 95.0), self.seed + 5) * 0.4;
        let tips = smooth(-0.45, 0.55, tips);
        let mut c = grey * (1.0 + p.mottle);
        let mut hair = 0.036;
        if p.on != bone::HEAD {
            let (up, z) = (p.q.y + p.w * 0.014, p.q.z);
            // Pale behind the shoulder, under a dark cape and saddle.
            let low = smooth(0.66, 0.50, up);
            blend(&mut c, cream, low * 0.60);
            let band = (-((z - 0.055 + 0.35 * (up - 0.62)) / 0.045).powi(2)).exp();
            blend(&mut c, cream, band * smooth(0.76, 0.68, up) * 0.45);
            let cape = (-((z - 0.150 + 0.45 * (up - 0.62)) / 0.040).powi(2)).exp();
            let mut saddle = smooth(0.58, 0.75, up).max(cape * smooth(0.50, 0.60, up) * 0.8);
            if p.on == bone::NECK || p.on == bone::NAPE {
                // Dark only along the mane, pale at the throat.
                saddle = 0.12 + 0.75 * smooth(0.25, -0.65, p.under);
                blend(&mut c, cream, smooth(-0.55, 0.25, p.under) * 0.95);
                // Rust behind the ears.
                let rust =
                    smooth(0.40, 0.46, z) * smooth(0.51, 0.47, z) * smooth(-0.95, -0.60, p.under);
                blend(
                    &mut c,
                    tan * 1.25,
                    rust * smooth(0.0, -0.30, p.under) * 0.55,
                );
            }
            blend(&mut c, black, saddle * (0.42 + 0.56 * tips));
            blend(
                &mut c,
                black,
                (1.0 - saddle) * tips * smooth(0.46, 0.60, up) * 0.35,
            );
            // Rust on the back of the thighs, cream under the belly.
            blend(
                &mut c,
                tan,
                smooth(-0.34, -0.43, z) * smooth(0.64, 0.54, up) * 0.75,
            );
            blend(&mut c, cream, smooth(0.48, 0.41, up) * 0.85);
            hair += 0.022 * smooth(-0.10, 0.25, z) * smooth(0.52, 0.66, p.q.y);
        }
        if p.on >= bone::LEGS {
            let front = smooth(0.0, 0.04, p.q.z - bones[p.on].head.z / self.size);
            let leg = cream.lerp(tan, 0.20 + 0.25 * front) * (1.0 + p.mottle);
            blend(&mut c, leg, smooth(0.48, 0.34, p.q.y));
            hair = 0.034 - 0.022 * smooth(0.46, 0.26, p.q.y);
        }
        if p.on == bone::TAIL {
            let t = self.tail_way(p, bones);
            c = grey.lerp(cream, 0.30) * (1.0 + p.mottle);
            blend(
                &mut c,
                black,
                0.55 * tips + smooth(0.80, 0.92, t + p.w * 0.03),
            );
            hair = 0.055;
        }
        if p.on == bone::HEAD {
            c = self.wolf_face(p, c, [cream, tan, black], tips);
            // Close on the muzzle, a ruff behind the cheeks.
            let side = smooth(0.8, 0.1, p.brow);
            hair = 0.0050
                + 0.013 * smooth(0.165, 0.105, p.down)
                + (0.008 + 0.024 * side) * smooth(0.085, 0.0, p.down);
            hair += 0.016 * smooth(0.2, -0.3, p.brow) * smooth(0.150, 0.095, p.down);
            let eye = vec3(p.q.x.abs(), p.q.y, p.q.z).distance(EYE);
            hair *= 0.45 + 0.55 * smooth(0.014, 0.036, eye);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.66,
        }
    }

    /// A dark grizzled cap that comes down between the eyes and runs out behind
    /// them onto the cheek; under it a pale mask, a tan bridge, white lips.
    fn wolf_face(&self, p: &Place, coat: Vec3, [cream, tan, black]: [Vec3; 3], tips: f32) -> Vec3 {
        let x = p.q.x.abs();
        // From the eye: towards the nose, and up over the brow.
        let d = vec3(x, p.q.y, p.q.z) - EYE;
        let (on, up) = (
            d.dot(vec3(0.0, -0.304, 0.953)),
            d.dot(vec3(0.0, 0.953, 0.304)),
        );
        let w = p.w * 0.004;
        let white = cream * vec3(1.22, 1.27, 1.36);
        let mut c = coat;
        blend(&mut c, black, 0.20 + 0.45 * tips);
        // Darkest along the middle of the forehead.
        blend(
            &mut c,
            black,
            smooth(0.009, 0.002, x + w) * smooth(0.012, 0.030, up) * 0.45,
        );
        // Under a line from the eye back and down to the cheek it is white;
        // further back the white goes over into the grey of the ruff.
        let line = -0.013 + 0.42 * on.min(0.0) - 0.10 * (on + 0.05).min(0.0);
        let ruff = smooth(-0.050, -0.100, on);
        blend(
            &mut c,
            white,
            smooth(0.004, -0.007, up - line + w * 1.5) * (1.0 - 0.55 * ruff),
        );
        // The bridge begins between the eyes and narrows to the nose.
        let wide = 0.0290 - 0.080 * on.clamp(0.0, 0.13);
        let middle = smooth(wide + 0.005, wide - 0.005, x + w)
            // Under the nose and on the chin it is white.
            * smooth(0.758, 0.772, p.q.y + 4.0 * (0.755 - p.q.z).max(0.0))
            * smooth(-0.10, 0.30, p.brow);
        let bridge = smooth(0.020, 0.044, on + w * 2.0) * middle;
        blend(
            &mut c,
            white,
            smooth(-0.006, 0.014, on + w) * smooth(0.010, -0.004, up + w) * (1.0 - middle),
        );
        let dust = (tan * vec3(1.24, 1.22, 1.20)).lerp(cream, 0.20);
        blend(&mut c, dust * (1.0 + 0.7 * p.mottle), bridge * 0.92);
        blend(&mut c, black, bridge * (0.06 + 0.20 * tips));
        // Rust beside the bridge, before the inner corner of the eye.
        let spot = |on0: f32, up0: f32, long: f32, high: f32| {
            let r = ((on - on0) / long).powi(2) + ((up - up0) / high).powi(2);
            smooth(1.35, 0.45, r.sqrt() + w * 40.0)
        };
        let beside = smooth(0.012, 0.020, x);
        blend(
            &mut c,
            tan,
            spot(0.026, -0.012, 0.018, 0.012) * beside * 0.65,
        );
        // Pale over the inner half of the eye, and a cream ring all round.
        let over = vec2((x - 0.0265) / 0.0085, (up - 0.0215) / 0.0135).length();
        blend(&mut c, white, smooth(1.35, 0.45, over + w * 40.0) * 0.50);
        blend(&mut c, cream, spot(0.0, 0.0, 0.021, 0.016) * beside * 0.55);
        // The black of the lids runs on from the inner corner towards the nose.
        let (from, way) = (vec2(0.0310, -0.0005), vec2(-0.0065, -0.0125));
        let off = vec2(x, up) - from;
        let t = (off.dot(way) / way.length_squared()).clamp(0.0, 1.0);
        let tear = smooth(0.0046 - 0.0024 * t, 0.0014, off.distance(way * t) + w * 0.4);
        blend(
            &mut c,
            black,
            tear * (0.95 - 0.45 * t) * smooth(-0.006, 0.0, on),
        );
        // Black, bare lower lip, seen in front.
        let lip = 0.7424 + 0.034 * (0.7515 - p.q.z);
        let below = lip - p.q.y;
        let front = smooth(0.735, 0.752, p.q.z);
        blend(
            &mut c,
            black,
            smooth(0.0075, 0.0045, below + w) * smooth(-0.001, 0.001, below) * front * 0.95,
        );
        c
    }

    fn lynx_at(&self, p: &Place, bones: &[Bone]) -> Spot {
        if let Some(mut nose) = self.nose(p, 0.214, 0.014).filter(|_| p.q.y > 0.767) {
            // A brick pink nose with a dark rim.
            nose.colour = vec3(0.165, 0.066, 0.052);
            return nose;
        }
        let red = vec3(0.300, 0.175, 0.090).lerp(vec3(0.270, 0.200, 0.130), self.tint);
        let white = vec3(0.62, 0.55, 0.45);
        let black = vec3(0.024, 0.019, 0.017);
        let mut c = red * (1.0 + p.mottle);
        let mut hair = 0.030;
        // Spots in loose rows, smaller and denser down the legs.
        let limb = p.on >= bone::LEGS;
        let grain = if limb { 44.0 } else { 33.0 };
        let spot = noise(p.q * vec3(grain, grain, grain * 0.72), self.seed + 9);
        let spot = smooth(0.22, 0.42, spot);
        if p.on != bone::HEAD {
            blend(&mut c, red * 0.62, smooth(0.70, 0.80, p.q.y) * 0.6);
            blend(
                &mut c,
                white,
                smooth(0.53, 0.45, p.q.y + p.w * 0.02) * if limb { 0.25 } else { 0.95 },
            );
            blend(&mut c, black, spot * 0.62);
        }
        if limb {
            hair = 0.028 - 0.012 * smooth(0.45, 0.20, p.q.y);
        }
        if p.on == bone::TAIL {
            blend(&mut c, black, smooth(0.52, 0.62, self.tail_way(p, bones)));
            hair = 0.030;
        }
        if p.on == bone::HEAD {
            let at = vec3(p.q.x.abs(), p.q.y, p.q.z);
            hair = 0.022 * smooth(0.12, 0.02, p.down) + 0.006;
            // The ruff: white with a black edge.
            let ruff = smooth(0.775, 0.745, at.y) * smooth(0.060, 0.076, at.x);
            blend(&mut c, white, ruff * 0.8);
            blend(
                &mut c,
                black,
                smooth(0.722, 0.700, at.y) * smooth(0.070, 0.082, at.x) * 0.85,
            );
            hair += 0.040 * ruff;
            blend(&mut c, white, smooth(0.765, 0.745, at.y) * 0.85);
            blend(
                &mut c,
                black,
                spot * smooth(0.2, 0.7, p.brow) * smooth(0.13, 0.08, p.down) * 0.5,
            );
            // White round the eyes, inside a dark rim.
            let eye = at.distance(vec3(0.041, 0.808, 0.622));
            blend(
                &mut c,
                white,
                smooth(0.034, 0.020, eye + (at.y - 0.808) * 0.35) * 0.45,
            );
            blend(&mut c, black, smooth(0.0215, 0.0165, eye) * 0.9);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.64,
        }
    }

    /// `across` is 1 at the edge near the middle of the head, -1 at the other.
    pub(crate) fn wild_ear(&self, who: Wild, across: f32, up: f32, inside: bool) -> Spot {
        let rim = if who == Wild::Wolf && inside {
            smooth(0.90, 1.0, across.abs()).max(smooth(0.90, 1.0, up))
        } else {
            smooth(0.70, 0.95, across.abs()).max(smooth(0.80, 0.98, up))
        };
        let (c, edge, hair) = match who {
            Wild::Bear => {
                let base = vec3(0.070, 0.036, 0.018).lerp(vec3(0.165, 0.092, 0.045), self.tint);
                (base * if inside { 0.8 } else { 1.0 }, base * 1.5, 0.028)
            }
            Wild::Raccoon => {
                let c = if inside { 0.16 } else { 0.10 };
                let c = if up > 0.80 { 0.55 } else { c };
                (
                    Vec3::splat(c) * vec3(1.0, 0.93, 0.84),
                    vec3(0.62, 0.58, 0.51),
                    0.034,
                )
            }
            Wild::Mouse => (vec3(0.30, 0.175, 0.140), vec3(0.24, 0.150, 0.115), 0.004),
            Wild::Wolf => {
                // Long pale hair closes over the opening; the back is rusty.
                let (c, hair) = if inside {
                    let deep = smooth(0.45, 0.05, across.abs()) * smooth(0.6, 0.2, up);
                    let c = vec3(0.72, 0.67, 0.59).lerp(vec3(0.44, 0.37, 0.31), deep);
                    (c, 0.0195 - 0.009 * up)
                } else {
                    (vec3(0.225, 0.160, 0.105), 0.010)
                };
                (c, vec3(0.060, 0.050, 0.043), hair)
            }
            // Their ears are part of the skin.
            Wild::Hippo | Wild::Croc(_) => (vec3(0.10, 0.06, 0.05), vec3(0.08, 0.05, 0.04), 0.0),
            Wild::Camel => {
                let c = if inside { 0.62 } else { 1.0 };
                (
                    vec3(0.30, 0.165, 0.085) * c,
                    vec3(0.085, 0.040, 0.020),
                    0.018,
                )
            }
            Wild::Lynx => {
                let back = !(0.25..=0.62).contains(&up);
                let c = match (inside, back) {
                    (true, _) => vec3(0.52, 0.44, 0.34),
                    (_, true) => vec3(0.024, 0.019, 0.017),
                    _ => vec3(0.34, 0.31, 0.27),
                };
                (
                    c,
                    vec3(0.024, 0.019, 0.017),
                    0.012 + 0.050 * smooth(0.90, 1.0, up),
                )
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
        if matches!(self.wild, Some(Wild::Wolf)) {
            Vec3::splat(0.018)
        } else if self.wild.is_some() {
            Vec3::splat(0.62)
        } else {
            Vec3::splat(0.10)
        }
    }
}
