//! Coats of the wild animals with paws.

use crate::cat_coat::Cat;
use crate::cats::in_tail;
use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone, dice};
use bevy_math::{Vec3, vec2, vec3};

/// Whose coat it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wild {
    Bear,
    PolarBear,
    Raccoon,
    Mouse,
    Rat,
    Wolf {
        male: bool,
    },
    /// Any dog: its breed is in the skin's `dog`.
    Dog,
    Coyote,
    Fox,
    /// The first one, a little of a cartoon.
    FoxCartoon,
    Camel,
    /// Any cat.
    Cat(Cat),
    /// The spotted hyena.
    Hyena,
    Hippo,
    Elephant,
    Croc(crate::croc::Croc),
    /// A lizard, a frog, a tortoise.
    Herp(&'static crate::herp::Kind),
    /// How much of the winter coat is through, in hundredths.
    Hare {
        white: u8,
    },
    Squirrel,
    Elk {
        bull: bool,
    },
    /// The red stag.
    Stag,
}

/// Where a point is on an animal, with the numbers a coat is painted by.
pub(crate) struct Place {
    pub q: Vec3,
    pub on: usize,
    /// Metres from the poll towards the nose, and how much it faces the brow.
    pub down: f32,
    pub brow: f32,
    /// 1 on the throat side of the neck, -1 along the mane.
    pub under: f32,
    /// How much it faces up, and how much it faces the other legs.
    pub top: f32,
    pub inside: f32,
    /// In front of the foot, where a nail is.
    pub nail: bool,
    /// Wobble, so that no border is a clean line.
    pub w: f32,
    /// Coarse and fine mottle.
    pub mottle: f32,
}

pub(crate) fn blend(c: &mut Vec3, to: Vec3, k: f32) {
    *c = c.lerp(to, k.clamp(0.0, 1.0));
}

/// Between two hairs, a pale one and a dark one.
fn grey_brown(pale: Vec3, dark: Vec3) -> Vec3 {
    pale.lerp(dark, 0.55)
}

/// The eye of a wolf, for its mask.
const EYE: Vec3 = vec3(0.0448, 0.8190, 0.6400);

pub(crate) const BARE: Vec3 = vec3(0.020, 0.017, 0.016);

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
            top: n.y,
            inside: -n.x * q.x.signum(),
            nail: q.z > bones[on].tail.z / self.size + 0.040,
            w: noise(q * 18.0, self.seed + 1),
            mottle: noise(q * 8.0, self.seed) * 0.12 + noise(q * 34.0, self.seed) * 0.10,
        };
        let mut spot = match who {
            Wild::Bear => self.bear_at(&place),
            Wild::PolarBear => crate::polar_bear::coat(&place, self.tint, self.bear_at(&place)),
            Wild::Raccoon => self.raccoon_at(&place, bones),
            Wild::Mouse => self.mouse_at(&place, bones),
            Wild::Rat => self.rat_at(&place, bones),
            Wild::Wolf { male } => {
                let mut spot = self.wolf_at(&place, bones, male);
                if self.lean && on != bone::HEAD {
                    // As long as on the fuller wolves, but its legs and tail are
                    // bare of flesh and have more, and so has his neck.
                    spot.hair *= match on {
                        bone::TAIL => 1.50,
                        bone::NECK | bone::NAPE | bone::CHEST if male => 1.55,
                        _ if on >= bone::LEGS => 1.25 + 0.55 * smooth(0.40, 0.20, place.q.y),
                        _ => 1.0,
                    };
                }
                spot
            }
            Wild::Dog => self.dog_at(&place, &self.dog.expect("a dog has a look")),
            Wild::Coyote | Wild::Fox => {
                let coyote = who == Wild::Coyote;
                let mut spot = if coyote { self.coyote_at(&place, bones) } else { self.fox_at(&place, bones) };
                if self.lean && on != bone::HEAD {
                    // Its winter coat has to fill what is flesh on the other.
                    spot.hair *= match on {
                        bone::TAIL => if coyote { 1.45 } else { 1.90 },
                        bone::NECK | bone::NAPE => if coyote { 1.55 } else { 1.35 },
                        bone::CHEST if !coyote => 1.18 + 0.17 * smooth(0.16, 0.32, place.q.z),
                        _ if on >= bone::LEGS => 1.15 + 0.35 * smooth(0.42, 0.24, place.q.y),
                        _ if coyote => 1.30 + 0.35 * smooth(0.60, 0.50, place.q.y),
                        _ => 1.18,
                    };
                }
                spot
            }
            Wild::Hyena => self.hyena_at(&place, bones),
            Wild::FoxCartoon => self.fox_cartoon_at(&place, bones),
            Wild::Camel => self.camel_at(&place),
            Wild::Cat(cat) => self.cat_at(cat, &place, bones),
            Wild::Hippo => Spot {
                colour: crate::hippo::dye(q).0,
                hair: 0.0,
                rough: 0.40,
            },
            Wild::Elephant => {
                return Spot {
                    colour: crate::elephant::dye(q).0,
                    hair: 0.0,
                    rough: 0.78,
                };
            }
            Wild::Herp(kind) => {
                let dye = kind.dye(q);
                return Spot {
                    colour: dye.colour,
                    hair: dye.fur,
                    rough: 0.45,
                };
            }
            Wild::Croc(who) => {
                return Spot {
                    colour: crate::croc_body::hide(who).dye(q).0,
                    hair: 0.0,
                    rough: 0.45,
                };
            }
            Wild::Hare { white } => self.hare_at(&place, n, f32::from(white) * 0.01, bones),
            Wild::Squirrel => self.squirrel_at(&place, n, bones),
            Wild::Elk { bull } => self.elk_at(&place, n, bull),
            Wild::Stag => self.stag_at(&place, n),
        };
        // Pads under the feet.
        // Those of a cat are laid on where its toes are.
        let soled = matches!(who, Wild::Hare { .. } | Wild::Squirrel | Wild::Cat(_));
        if on >= bone::LEGS && !in_tail(on) && !soled && n.y < -0.55 && q.y < 0.035 {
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

    /// The bare nose of a head drawn on its skull, `None` off it, where `m` is the place on it: as
    /// far back, as low and as far out as this, in millimetres.
    fn pad(&self, p: &Place, m: Vec3, [back, low, half]: [f32; 3]) -> Option<Spot> {
        let round = 1.0 - 0.45 * smooth(low + 0.5 * half, low, m.y);
        let on = p.on == bone::HEAD && m.z > back && m.y > low && m.x.abs() < half * round;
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
            1.30 + 0.22 * smooth(0.16, -0.44, q.z) - 0.10 * smooth(0.16, 0.0, (q.z - 0.43).abs());
        let neck = p.on == bone::NECK || p.on == bone::NAPE;
        if p.on <= bone::NECK || p.on >= bone::LEGS {
            let wool =
                smooth(line - 0.06, line + 0.12, q.y + w) * smooth(1.02, 0.60, q.z + w * 2.0);
            blend(&mut c, rust * (1.0 + p.mottle * 1.6), wool * 0.80);
            hair += 0.026 * wool;
            // The crest of the hump, dark and long.
            let crest = smooth(1.76, 1.90, q.y + w * 0.6) * smooth(0.27, 0.10, (q.z - 0.09).abs());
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
            self.mask(p, &mut c, vec3(0.080, 2.120, 1.716), 0.044, 0.90);
            hair *= 1.0 - 0.6 * smooth(0.36, 0.42, p.down);
            // The beard under the jaw.
            let beard = smooth(-0.55, -0.85, p.brow) * smooth(0.24, 0.12, p.down);
            blend(&mut c, dark, beard * 0.8);
            hair += 0.055 * beard;
        }
        if p.on >= bone::LEGS {
            hair += (0.0075 - hair) * smooth(1.14, 0.90, q.y + w);
            // Worn, grey and bare where it kneels.
            let knee = if q.z > 0.06 {
                vec3(0.149, 0.570, 0.490)
            } else {
                vec3(0.170, 1.040, -0.151)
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
        let breast = smooth(1.010, 0.985, q.y) * smooth(0.12, 0.07, (q.z - 0.285).abs());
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
        let white = self.wild == Some(Wild::PolarBear);
        let paint = if white { &crate::polar_bear::PAINT } else { &crate::bear::PAINT };
        let m = paint.mm(p.q);
        // A big black nose, wet, rounder below.
        let round = (m.x.abs() / 41.0).powf(2.6) + ((m.y - 50.0).abs() / 31.0).powf(2.6);
        if p.on == bone::HEAD && m.z > -17.0 && round < 1.0 {
            return Spot {
                colour: vec3(0.009, 0.008, 0.008) * (1.0 + 2.0 * p.mottle),
                hair: 0.0,
                rough: 0.30,
            };
        }
        // Dark brown to honey, by the bear.
        let base = vec3(0.066, 0.039, 0.025).lerp(vec3(0.140, 0.086, 0.049), self.tint);
        let straw = vec3(0.37, 0.265, 0.160);
        let mut c = base * (1.0 + p.mottle);
        // Guard hairs of a prime skin are 76 to 102 mm long, the underfur hardly
        // less (Alaska Department of Fish and Game, Furs of Alaska Mammals).
        let mut hair = 0.080;
        if p.on != bone::HEAD {
            // Pale tips over hump, shoulder and neck, a little down the back;
            // the hairs are mixed one by one where they are drawn, never in spots.
            let q = p.q;
            let fore = smooth(-0.10, 0.22, q.z + p.w * 0.06);
            let up = smooth(0.52, 0.86, q.y + p.w * 0.06);
            blend(&mut c, straw, up * (0.04 + 0.50 * fore));
            hair += 0.018 * smooth(0.40, 0.10, (q.z - 0.22).abs()) * up;
            // The ruff of the neck.
            hair += 0.030 * smooth(0.34, 0.50, q.z) * smooth(0.45, 0.60, q.y);
            let low = smooth(0.66, 0.34, q.y + p.w * 0.05);
            blend(&mut c, base * 0.42, low * 0.85);
            // It hangs longest under the belly and behind the thighs and arms.
            if p.on < bone::LEGS {
                hair += 0.070 * smooth(0.64, 0.46, q.y);
            }
            hair -= 0.016 * smooth(0.40, 0.14, q.y) + 0.030 * smooth(0.14, 0.03, q.y);
        }
        if p.on == bone::HEAD {
            let short = smooth(-255.0, -120.0, m.z);
            // Longer and longer towards the neck, so that it flows into the ruff.
            let back = smooth(-190.0, -310.0, m.z);
            // Full cheeks are all hair: the bone and the jaw muscle under them are
            // slim.
            let side = smooth(30.0, 85.0, m.x.abs()) * smooth(120.0, 60.0, m.y);
            hair = 0.036 * (1.0 - short) + 0.006 + 0.030 * back + 0.030 * side * (1.0 - short);
            blend(&mut c, straw * 0.85, (0.30 + 0.20 * p.mottle) * (1.0 - 0.45 * back));
            // Darkest beside the muzzle, from the eye down over the cheek.
            let cheek = vec3(m.x.abs(), m.y * 0.75, m.z).distance(vec3(80.0, 45.0, -168.0));
            blend(&mut c, base * 0.55, smooth(62.0, 18.0, cheek + p.w * 8.0) * 0.70);
            // The muzzle is paler, and dark round the lips and the eyes.
            blend(
                &mut c,
                vec3(0.285, 0.185, 0.115) * (1.0 + 1.4 * p.mottle),
                smooth(-185.0, -60.0, m.z + p.w * 14.0) * smooth(-55.0, 45.0, m.y) * 0.55,
            );
            // Dusky close round the nose, and on lips and chin.
            let by_nose = smooth(2.6, 1.0, round + p.w * 0.5) * smooth(-60.0, -25.0, m.z);
            let chin = smooth(-4.0, -26.0, m.y + p.w * 5.0) * smooth(-120.0, -70.0, m.z);
            blend(&mut c, base * 0.45, (0.96 * by_nose).max(0.55 * chin));
            let eye = vec3(m.x.abs(), m.y, m.z).distance(vec3(62.0, 104.0, -160.0));
            blend(&mut c, BARE, smooth(34.0, 15.0, eye + p.w * 4.0) * 0.70);
            hair *= 0.16 + 0.84 * smooth(15.0, 38.0, eye);
            // The lower lip is a broad bare band, the upper one has a dark edge.
            let own = crate::bear::SKULL.mm(p.q);
            let over = own.y - crate::bear::lip_up(own.z);
            let along = smooth(-96.0, -80.0, own.z);
            let lip = smooth(-15.0, -11.0, over + p.w * 1.5) * smooth(5.0, 2.0, over + p.w) * along;
            blend(&mut c, vec3(0.026, 0.023, 0.024), 0.95 * lip);
            hair *= 1.0 - lip;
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
    pub(crate) fn tail_way(&self, p: &Place, bones: &[Bone]) -> f32 {
        let b = bones[bone::TAIL];
        let way = (b.tail - b.head) / self.size;
        ((p.q - b.head / self.size).dot(way) / way.length_squared()).clamp(0.0, 1.0)
    }

    fn raccoon_at(&self, p: &Place, bones: &[Bone]) -> Spot {
        let m = crate::raccoon::SKULL.mm(p.q);
        // A big black nose, wet, rounder below.
        let round = (m.x.abs() / 12.0).powf(2.5) + ((m.y - 12.0).abs() / 10.0).powf(2.5);
        if p.on == bone::HEAD && m.z > -4.5 && round < 1.0 {
            return Spot {
                colour: vec3(0.007, 0.0065, 0.0065) * (1.0 + 2.0 * p.mottle),
                hair: 0.0,
                rough: 0.26,
            };
        }
        let grey = vec3(0.150, 0.125, 0.098).lerp(vec3(0.115, 0.098, 0.082), self.tint);
        let black = vec3(0.016, 0.013, 0.012);
        let white = vec3(0.60, 0.56, 0.49);
        // Grizzled: every hair is banded, so tips and roots mix.
        let tips = noise(p.q * 70.0, self.seed + 3) * 0.5 + 0.5;
        let locks = noise(p.q * 24.0, self.seed + 7) * 0.5 + 0.5;
        let mut c = black.lerp(white * vec3(0.95, 0.90, 0.82), 0.10 + 0.42 * (tips * locks).sqrt())
            * (1.0 + p.mottle);
        let mut hair = 0.066;
        if p.on != bone::HEAD && p.on != bone::TAIL {
            blend(&mut c, black, smooth(0.80, 0.96, p.q.y + p.w * 0.05) * 0.45);
            blend(&mut c, grey * 1.5, smooth(0.52, 0.40, p.q.y) * 0.4);
        }
        if p.on >= bone::LEGS {
            let low = smooth(0.42, 0.16, p.q.y + p.w * 0.02);
            blend(&mut c, grey * 1.1, low * 0.8);
            hair = 0.052 - 0.043 * smooth(0.40, 0.14, p.q.y);
        }
        // Colder and darker behind the ears.
        let crown = smooth(-175.0, -120.0, m.z) * smooth(20.0, 45.0, m.y);
        if p.on == bone::NAPE || p.on == bone::NECK {
            c = c.lerp(c.element_sum() / 3.0 * vec3(0.80, 0.765, 0.72), crown);
        }
        if p.on == bone::TAIL {
            // Five to seven dark rings and a dark tip.
            let t = self.tail_way(p, bones) + p.w * 0.010;
            let ring = smooth(-0.05, 0.20, (t * 5.8 * std::f32::consts::TAU).cos());
            c = c.lerp(vec3(0.44, 0.37, 0.28), 0.88);
            blend(&mut c, black, ring * smooth(0.04, 0.12, t));
            blend(&mut c, black, smooth(0.90, 0.95, t));
            hair = 0.046;
        }
        if p.on == bone::HEAD {
            let m = vec3(m.x.abs(), m.y, m.z);
            hair = 0.008 + 0.050 * smooth(-38.0, -84.0, m.z);
            // All edges were read off three photographs, in millimetres of the
            // skull as seen from in front. The crown is black hair with white
            // tips.
            let pepper = noise(p.q * 190.0, self.seed + 5) * 0.5 + 0.5;
            let frost = vec3(0.56, 0.535, 0.50);
            c = black.lerp(frost, 0.06 + 0.46 * pepper * pepper) * (1.0 + p.mottle);
            let line = |at: &[(f32, f32)], x: f32| {
                let i = at.windows(2).position(|w| x < w[1].0).unwrap_or(at.len() - 2);
                let ((x0, y0), (x1, y1)) = (at[i], at[i + 1]);
                y0 + (y1 - y0) * (x - x0) / (x1 - x0)
            };
            let w = p.w * 1.6;
            let ahead = smooth(-112.0, -92.0, m.z);
            let top = line(&[(0.0, 34.0), (25.0, 33.5), (38.0, 18.0), (50.0, 3.0), (60.0, -13.0)], m.x);
            let low = line(&[(0.0, 4.0), (24.0, -5.0), (31.0, -19.0), (46.0, -24.0), (60.0, -17.0)], m.x);
            // Behind and under the mask the cheek is cream.
            blend(
                &mut c,
                white * vec3(0.95, 0.88, 0.76),
                smooth(top + 4.0, top - 6.0, m.y)
                    * smooth(-122.0, -96.0, m.z)
                    * (0.85 - 0.45 * smooth(-22.0, -40.0, m.y)),
            );
            // White over the brow, brightest beside the dark line.
            let brow = line(&[(0.0, 50.0), (20.0, 45.0), (38.0, 32.0), (48.0, 23.0), (66.0, 8.0)], m.x);
            blend(
                &mut c,
                white * 1.15,
                smooth(brow + 7.0, brow - 4.0, m.y + w) * (0.97 - 0.25 * smooth(20.0, 50.0, m.x)) * ahead,
            );
            // The mask runs across the bridge and slopes down over the cheek.
            let edge = smooth(1.8, -1.8, m.y - top + w).min(smooth(-2.2, 2.2, m.y - low + w));
            let end = smooth(60.5, 56.5, m.x + w) * smooth(-85.0, -80.0, m.z + w);
            blend(&mut c, black, edge * end * ahead * 0.97);
            // White beside the nose, along the lips and on the chin.
            let bridge = 7.6 + 7.4 * smooth(-12.0, -30.0, m.z);
            let lips = smooth(-2.5, 2.5, m.z + 25.0 + 0.9 * (23.0 - m.y) + w)
                * smooth(24.0, 20.0, m.x + w).max(smooth(low, low - 4.0, m.y));
            let beside = smooth(-2.0, 2.0, m.x - bridge + w).max(smooth(9.0, 5.0, m.y));
            blend(&mut c, white * 1.15, lips * beside * 0.97);
            // Between them the bridge is a dark brown.
            let brown = vec3(0.047, 0.036, 0.030);
            blend(
                &mut c,
                brown,
                smooth(13.0, 5.0, m.x + w) * smooth(-58.0, -46.0, m.z) * smooth(8.0, 12.0, m.y) * 0.75,
            );
            // A dark line from the bridge up over the forehead, sharp between
            // the eyes, lost among the grizzled hairs above.
            let wide = 6.6 - 3.0 * smooth(-48.0, -62.0, m.z) + 5.0 * smooth(-74.0, -92.0, m.z);
            let lost = 2.4 + 6.0 * smooth(-60.0, -84.0, m.z);
            let stray = noise(p.q * 230.0, self.seed + 9) * 2.6;
            let line = smooth(wide + lost, wide - lost, m.x + p.w * 0.8 * lost + stray)
                * smooth(-104.0, -78.0, m.z)
                * smooth(24.0, 29.0, m.y)
                * smooth(-34.0, -40.0, m.z);
            blend(&mut c, black.lerp(brown, 0.25), line * 0.88);
            let eye = m.distance(vec3(21.5, 25.0, -46.0));
            // Black up to the lids, over them too.
            blend(&mut c, black, smooth(13.5, 9.5, eye + p.w * 0.8) * 0.97);
            hair *= 0.24 + 0.76 * smooth(6.0, 13.0, eye);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.66,
        }
    }

    fn mouse_at(&self, p: &Place, bones: &[Bone]) -> Spot {
        let pink = vec3(0.46, 0.235, 0.190);
        let m = crate::mouse::PAINT.mm(p.q);
        let m = vec3(m.x.abs(), m.y, m.z);
        // Only a speck low in the front of the snout is bare, cleft in the middle.
        let round = vec2(m.x / 0.80, (m.y + 0.80) / 0.50).length();
        if p.on == bone::HEAD && m.z > -1.0 && round < 1.0 {
            let cleft = smooth(0.12, 0.03, m.x) * smooth(-0.6, -0.9, m.y);
            return Spot {
                colour: vec3(0.40, 0.185, 0.150) * (1.0 - 0.5 * cleft) * (1.0 + p.mottle),
                hair: 0.0,
                rough: 0.40,
            };
        }
        // Brown grey, banded hair by hair, darker along the back and paler
        // underneath, with no line between.
        let brown = vec3(0.216, 0.153, 0.091).lerp(vec3(0.185, 0.140, 0.092), self.tint);
        let pale = vec3(0.40, 0.33, 0.25);
        let streak = noise(p.q * vec3(60.0, 44.0, 24.0), self.seed + 3);
        let mut c = brown * (1.0 + p.mottle + 0.28 * streak);
        let mut hair = 0.105;
        blend(
            &mut c,
            brown * 0.55,
            smooth(0.44, 0.60, p.q.y + p.w * 0.04) * 0.6,
        );
        if p.on != bone::HEAD {
            // On the legs only what faces the belly is pale.
            let low = if p.on >= bone::LEGS { 0.13 } else { 0.0 };
            blend(&mut c, pale, smooth(0.27 - low, 0.17 - low, p.q.y + p.w * 0.05) * 0.70);
        }
        if p.on == bone::TAIL {
            // Rings of scales with a few short hairs.
            let t = self.tail_way(p, bones);
            let ring = 0.90 + 0.14 * (t * 900.0).sin();
            let bare = smooth(0.02, 0.09, t);
            // Dark above, flesh coloured only near the root.
            let skin = vec3(0.30, 0.185, 0.150).lerp(vec3(0.105, 0.070, 0.062), smooth(0.03, 0.28, t + p.w * 0.03));
            blend(&mut c, skin * ring, bare);
            hair = 0.055 * (1.0 - bare) + 0.0035 * smooth(0.4, 0.6, p.mottle * 4.0 + 0.5);
        }
        if p.on >= bone::LEGS {
            let bare = smooth(0.075, 0.045, p.q.y);
            blend(&mut c, pink, bare * 0.95);
            hair = 0.044 * smooth(0.04, 0.16, p.q.y) + 0.003;
        }
        if p.on == bone::HEAD {
            // Short on the nose, long on the cheeks.
            hair = 0.010 + 0.022 * smooth(-1.5, -9.0, m.z) + 0.040 * smooth(-9.0, -19.0, m.z);
            // Pink skin shows through the thinner fur of the whisker pads; the
            // end of the snout is furred like the bridge, only paler.
            let pad = vec3(m.x, m.y, m.z).distance(vec3(2.0, 0.0, -3.6));
            hair = hair.max(0.017 * smooth(4.6, 3.0, pad));
            blend(
                &mut c,
                vec3(0.265, 0.128, 0.116),
                smooth(4.0, 1.6, pad + p.w * 0.6 + 0.5 * noise(p.q * 260.0, self.seed + 8)) * 0.85,
            );
            blend(
                &mut c,
                vec3(0.205, 0.140, 0.108),
                smooth(-2.6, -0.8, m.z + p.w * 0.4) * 0.70,
            );
            // The bridge is darker, the cheek under the eye warmer, and lips
            // and chin are pale. It all runs out before the neck.
            let cheek = smooth(-17.5, -9.5, m.z + p.w * 1.5);
            blend(
                &mut c,
                brown * 0.62,
                smooth(2.6, 0.8, m.x + p.w * 0.4) * smooth(-2.5, -6.0, m.z) * 0.45,
            );
            blend(
                &mut c,
                vec3(0.300, 0.200, 0.110),
                smooth(2.0, -0.6, m.y + p.w) * smooth(-4.0, -9.0, m.z) * cheek * 0.45,
            );
            blend(
                &mut c,
                pale,
                smooth(-1.9, -4.2, m.y + p.w * 0.5 + 0.10 * (m.z + 4.0))
                    * cheek.max(smooth(-4.0, -6.5, m.y))
                    * 0.85,
            );
            // A narrow pale ring round the eye, and short hair that leaves it free.
            let far = m.distance(vec3(4.0, 2.9, -9.0));
            hair -= (hair - 0.018) * smooth(3.0, 1.7, far);
            let before = m.distance(vec3(4.2, 2.8, -7.4));
            hair *= 1.0 - 0.25 * smooth(2.6, 1.2, before);
            blend(
                &mut c,
                pale * 0.95,
                smooth(2.5, 1.9, far + p.w * 0.3) * 0.12,
            );
        }
        Spot {
            colour: c,
            hair,
            rough: 0.60,
        }
    }

    fn rat_at(&self, p: &Place, bones: &[Bone]) -> Spot {
        let pink = vec3(0.50, 0.285, 0.235);
        let m = crate::rat::SKULL.mm(p.q);
        let m = vec3(m.x.abs(), m.y, m.z);
        // The bare end of the nose, cleft in the middle.
        let round = vec2(m.x / 2.1, (m.y + 1.7) / 1.5).length();
        if p.on == bone::HEAD && m.z > -2.6 && round < 1.0 {
            let cleft = smooth(0.35, 0.08, m.x) * smooth(-1.2, -2.0, m.y);
            return Spot {
                colour: vec3(0.33, 0.165, 0.135) * (1.0 - 0.5 * cleft) * (1.0 + p.mottle),
                hair: 0.0,
                rough: 0.42,
            };
        }
        // Grizzled: brown and buff bands under black guard hairs, darkest along
        // the back; the belly pale grey.
        let brown = vec3(0.176, 0.124, 0.078).lerp(vec3(0.140, 0.108, 0.078), self.tint);
        let pale = vec3(0.36, 0.325, 0.28);
        let streak = noise(p.q * vec3(80.0, 60.0, 30.0), self.seed + 3);
        let mut c = brown * (1.0 + p.mottle + 0.26 * streak);
        let mut hair = 0.125;
        blend(&mut c, brown * 0.42, smooth(0.42, 0.60, p.q.y + p.w * 0.05) * 0.65);
        if p.on != bone::HEAD {
            let low = if p.on >= bone::LEGS { 0.13 } else { 0.0 };
            blend(&mut c, pale, smooth(0.31 - low, 0.19 - low, p.q.y + p.w * 0.05) * 0.85);
        }
        if p.on == bone::TAIL {
            // About 200 rings of scales with short stiff hairs; dark above,
            // paler below.
            let t = self.tail_way(p, bones);
            let ring = 0.86 + 0.20 * (t * 1250.0).sin();
            let bare = smooth(0.02, 0.09, t);
            let skin = vec3(0.105, 0.076, 0.062).lerp(vec3(0.270, 0.195, 0.165), smooth(0.15, -0.55, p.top + 0.3 * p.w));
            blend(&mut c, skin * ring, bare);
            hair = 0.050 * (1.0 - bare) + 0.0045 * smooth(0.3, 0.6, p.mottle * 4.0 + 0.5);
        }
        if p.on >= bone::LEGS {
            let bare = smooth(0.075, 0.045, p.q.y);
            blend(&mut c, pink, bare * 0.90);
            hair = 0.044 * smooth(0.04, 0.16, p.q.y) + 0.004;
        }
        if p.on == bone::HEAD {
            // Short on the nose, long on the cheeks.
            hair = 0.009 + 0.020 * smooth(-4.0, -24.0, m.z) + 0.045 * smooth(-24.0, -44.0, m.z);
            let pad = m.distance(vec3(4.6, -4.4, -9.0));
            blend(&mut c, vec3(0.190, 0.125, 0.098), smooth(8.5, 3.0, pad + 1.4 * p.w) * 0.60);
            // Greyer and darker on the bridge, pale lips and chin.
            blend(&mut c, brown * 0.62, smooth(6.0, 2.0, m.x + p.w) * smooth(-3.0, -10.0, m.z) * 0.55);
            let cheek = smooth(-44.0, -22.0, m.z + p.w * 3.0);
            blend(
                &mut c,
                pale * 0.85,
                smooth(-7.5, -12.5, m.y + p.w * 1.2 + 0.08 * (m.z + 10.0)) * cheek.max(smooth(-10.0, -15.0, m.y)) * 0.85,
            );
            // Short hair leaves the eye free, dark skin round it.
            let far = m.distance(vec3(9.0, 4.3, -25.5));
            hair -= (hair - 0.013) * smooth(6.6, 3.8, far);
            blend(&mut c, brown * 0.45, smooth(5.2, 3.6, far + p.w * 0.6) * 0.45);
        }
        Spot { colour: c, hair, rough: 0.60 }
    }

    /// How far inside the bare nose of a dog a place of its skull is: down to
    /// the lip, round at the top, narrower below, and drawn into the cleft.
    pub(crate) fn dog_nose(p: &Place, m: Vec3, wide: f32) -> f32 {
        let x = m.x.abs() + p.w * 0.5;
        let half = 8.5 + 12.5 * smooth(11.0, 23.0, m.y);
        let half = half.max(2.6 * smooth(2.0, 4.0, m.y)) * wide;
        let top = m.z + 20.0 - 6.0 * (x / 20.0).powi(2);
        (half - x)
            .min(top)
            .min(m.y - 13.0 + 12.0 * smooth(3.0, 1.0, x))
    }

    /// The same of a male wolf: broad and rounded above, narrow below, where it
    /// ends in a point over the lip.
    fn male_nose(p: &Place, m: Vec3) -> f32 {
        const HALF: [(f32, f32); 10] = [
            (-62.0, 3.0),
            (-63.0, 13.0),
            (-68.0, 19.5),
            (-74.0, 22.0),
            (-84.0, 21.4),
            (-91.0, 17.0),
            (-95.0, 10.5),
            (-97.5, 4.0),
            (-99.5, 1.4),
            (-101.0, 0.8),
        ];
        let at = Self::from_front(m);
        let half = HALF
            .windows(2)
            .find(|w| at.y <= w[0].0 && at.y > w[1].0)
            .map_or(if at.y > -62.0 { 62.0 + at.y } else { 0.8 }, |w| {
                let t = (w[0].0 - at.y) / (w[0].0 - w[1].0);
                w[0].1 + (w[1].1 - w[0].1) * t
            });
        let half = if at.y > -62.0 { -half.abs() } else { half };
        (half - at.x - 0.3 * p.w).min(m.z + 26.0).min(2.0 * (at.y + 102.5))
    }

    /// Its coarse black skin.
    pub(crate) fn leather(p: &Place) -> Spot {
        Spot {
            colour: BARE * 0.45 * (1.0 + 1.5 * p.mottle),
            hair: 0.0,
            rough: 0.27,
        }
    }

    fn wolf_at(&self, p: &Place, bones: &[Bone], male: bool) -> Spot {
        // His coat is laid out on a muzzle as long as hers.
        let short;
        let p = if male && p.on == bone::HEAD {
            let q = crate::wolf::undrawn(p.q);
            short = Place { q, down: p.down - q.distance(p.q), ..*p };
            &short
        } else {
            p
        };
        let m = crate::wolf::SKULL.mm(p.q);
        // His nose sits lower, close over the lip.
        let bare = if male { Self::male_nose(p, m) } else { Self::dog_nose(p, m, 1.0) };
        if p.on == bone::HEAD && bare > 0.0 {
            return Self::leather(p);
        }
        // From pale to black by the wolf; most are grey over cream.
        let dark = smooth(0.80, 0.95, self.tint);
        let grey = vec3(0.172, 0.166, 0.157).lerp(vec3(0.030, 0.027, 0.026), dark);
        let cream = vec3(0.60, 0.56, 0.49).lerp(vec3(0.060, 0.052, 0.046), dark);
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
            let mut crown = 0.0;
            let mut saddle = smooth(0.58, 0.75, up).max(cape * smooth(0.50, 0.60, up) * 0.8);
            if p.on == bone::NECK || p.on == bone::NAPE {
                // Dark only along the mane, pale at the throat.
                saddle = 0.24 + 0.68 * smooth(0.45, -0.55, p.under);
                blend(&mut c, cream, smooth(-0.55, 0.25, p.under) * 0.95);
                // The cap runs on over the crown.
                crown = smooth(0.46, 0.53, z) * smooth(0.85, 0.89, p.q.y);
                saddle = saddle.max(crown);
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
            // Short on the crown, as on the forehead before it.
            hair *= 1.0 - if male { 0.80 } else { 0.62 } * crown;
            if male {
                // Dust and rust between the ears, not a cap, and a longer,
                // shaggier mane with pale and black tips.
                let pepper = smooth(-0.5, 0.5, noise(p.q * 150.0, self.seed + 9));
                let grey = cream.lerp(black, 0.42).lerp(tan, 0.16) * (1.0 + p.mottle);
                blend(&mut c, grey, crown * 0.94);
                blend(&mut c, black, crown * (0.30 + 0.24 * pepper));
                // The forehead runs on over it, without a step.
                let brow = self.male_face(p, [cream, tan, black], tips);
                blend(&mut c, brow, crown);
                blend(&mut c, black, crown * (0.26 + 0.30 * pepper) * smooth(0.535, 0.480, z));
                hair += (Self::male_crown(crate::wolf::MALE.mm(p.q)) - hair) * crown;
                if p.on == bone::NECK || p.on == bone::NAPE || p.on == bone::CHEST {
                    // Shorter under the jaw, or it buries the mouth.
                    let jaw = smooth(0.49, 0.56, z) * smooth(0.77, 0.72, p.q.y);
                    hair -= 0.016 * jaw;
                    // Its colour breaks into layers, one hanging over the next,
                    // also where it is short.
                    let mane = smooth(0.18, 0.36, z) * (1.0 - crown);
                    let tuft = noise(p.q * vec3(34.0, 16.0, 34.0), self.seed + 13);
                    let torn = noise(p.q * vec3(26.0, 9.0, 26.0), self.seed + 17);
                    let layer = (p.q.y * 105.0 + 2.6 * torn).sin() * 0.5 + 0.35 * tuft;
                    // Each layer is short at its lower edge and long above, so
                    // that its ends hang free over the next.
                    let shingle = (p.q.y * 26.0 + 0.9 * torn + 0.5 * tuft).rem_euclid(1.0);
                    // The ruff beside the cheeks stays long.
                    let ruff = smooth(0.36, 0.44, z) * smooth(0.70, 0.76, p.q.y);
                    // A fuller dorsal ruff tapers into the short crown and cheek coat.
                    // The added 12 mm is an estimate for the guard hairs.
                    let nape = smooth(-0.35, -0.75, p.under) * smooth(0.28, 0.45, z);
                    let long = 0.017 + 0.015 * shingle + 0.006 * tuft + 0.008 * ruff + 0.012 * nape;
                    hair += (long - hair) * mane * (1.0 - jaw);
                    blend(&mut c, cream.lerp(black, 0.26).lerp(tan, 0.12), mane * 0.74);
                    blend(&mut c, cream, mane * smooth(-0.1, -0.6, layer) * 0.40);
                    blend(
                        &mut c,
                        tan.lerp(black, 0.80),
                        mane * smooth(-0.10, 0.35, layer) * 0.38,
                    );
                    // Dark along the top, behind the ears.
                    blend(&mut c, black, smooth(-0.35, -0.75, p.under) * (0.34 + 0.26 * pepper) * (1.0 - crown));
                    // Pale under the throat, where it hangs between the cheeks.
                    let throat = smooth(0.125, 0.060, p.q.x.abs() + 0.024 * torn);
                    let throat = throat * smooth(0.30, 0.40, z) * smooth(0.50, 0.60, p.q.y);
                    let throat = throat * (1.0 - crown);
                    blend(&mut c, cream.lerp(tan, 0.16) * 1.35, throat * 0.90);
                }
            }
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
            c = if male {
                self.male_face(p, [cream, tan, black], tips)
            } else {
                self.wolf_face(p, c, [cream, tan, black], tips)
            };
            // Close on the muzzle, a ruff behind the cheeks.
            let side = smooth(0.8, 0.1, p.brow);
            hair = 0.0072 - 0.0040 * smooth(0.225, 0.262, p.down)
                + 0.005 * smooth(0.160, 0.105, p.down)
                + (0.008 + 0.024 * side) * smooth(0.085, 0.0, p.down);
            hair += 0.006 * smooth(0.2, -0.3, p.brow) * smooth(0.150, 0.095, p.down);
            // The ruff hangs from the back of the cheeks and hides the neck.
            hair += 0.022 * smooth(-168.0, -205.0, m.z) * smooth(50.0, 10.0, m.y);
            let eye = vec3(p.q.x.abs(), p.q.y, p.q.z).distance(EYE);
            // The male's runs over the lid as well.
            let least = if male { 0.55 } else { 0.18 };
            hair *= least + (1.0 - least) * smooth(0.018, 0.038, eye);
            // It is short along the lips, so that they show.
            // His hang lower in front than hers.
            let low = if male { Self::male_lip_drop(m.z) } else { 0.0 };
            let (edge, wide) = Self::wolf_lip(vec3(m.x.abs(), m.y + low, m.z));
            // Only below: from above it hangs over them and half hides them.
            let (least, bare_by) = if m.y + low > Self::lip_line(m.z) {
                (0.50 - 0.35 * smooth(-32.0, -56.0, m.z), 3.0)
            } else {
                (0.25, 7.0)
            };
            // In front his close over the edge.
            let least = if male { least.max(0.85 * smooth(-60.0, -34.0, m.z)) } else { least };
            hair *= least + (1.0 - least) * smooth(wide * 0.5, wide + bare_by, edge);
            // As long as that of the crown where the two meet.
            if male {
                let crown = smooth(-140.0, -172.0, m.z) * smooth(56.0, 72.0, m.y);
                hair += (Self::male_crown(m) - hair) * crown;
            } else {
                hair += 0.006 * smooth(-172.0, -205.0, m.z) * smooth(60.0, 80.0, m.y);
            }
            hair *= 1.0 - 0.85 * Self::wolf_corner(vec3(m.x.abs(), m.y, m.z), male);
            if male {
                // Keep the coat close behind the eye until the back of the cheek.
                hair += 0.016 * smooth(-184.0, -218.0, m.z) * smooth(66.0, 30.0, m.y);
                hair += (0.007 - hair) * Self::temple(m);
                // Long under the jaw, where it hangs over the throat.
                hair += 0.017 * smooth(-112.0, -142.0, m.z) * smooth(-14.0, -34.0, m.y);
                hair += 0.012 * smooth(-46.0, -80.0, m.z) * smooth(-26.0, -36.0, m.y);
                // A parting along the stripe of the forehead.
                let parting = smooth(9.0, 4.0, m.x.abs()) * smooth(89.0, 97.0, m.y);
                hair *= 1.0 - 0.15 * parting;
            }
            // The short fur thins out over the edge of the nose.
            hair *= 0.35 + 0.65 * smooth(0.0, -5.0, bare);
            blend(&mut c, BARE * 0.45, smooth(-2.4, 0.0, bare) * 0.75);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.66,
        }
    }

    /// The male's upper lip dips over the chin and turns up at the cheek.
    /// The jaw split, short hair and bare rim follow the same curve.
    pub(crate) fn male_lip_drop(z: f32) -> f32 {
        let dip = smooth(-16.0, -50.0, z) * smooth(-92.0, -50.0, z);
        4.9 + 3.5 * dip - 1.2 * smooth(-65.0, -92.0, z)
    }

    /// How far a place on the skull is from the bare edge of the lips, and how
    /// broad that edge is there: a line in front, a loose fold at the corner.
    pub(crate) fn wolf_lip(m: Vec3) -> (f32, f32) {
        let back = smooth(-50.0, -90.0, m.z);
        let past = (-97.0 - m.z).max(0.0) + (m.z + 12.0).max(0.0);
        (
            (m.y - Self::lip_line(m.z)).abs().hypot(past),
            1.3 + 0.2 * smooth(-24.0, -14.0, m.z) + 1.6 * smooth(-34.0, -58.0, m.z) + 2.4 * back,
        )
    }

    /// The loose black fold of the lip at the corner of the mouth.
    fn wolf_corner(m: Vec3, male: bool) -> f32 {
        let ([z, y], [long, high]) = if male {
            ([-85.0, Self::lip_line(m.z) - Self::male_lip_drop(m.z)], [10.0, 3.8])
        } else {
            ([-77.0, -13.0], [18.0, 7.5])
        };
        let r = vec2((m.z - z) / long, (m.y - y) / high).length();
        smooth(1.15, 0.65, r) * smooth(16.0, 24.0, m.x)
    }

    /// How high the upper lip's edge runs, by the place along the muzzle: down
    /// from the cleft, then nearly straight back, and drooping at the corner.
    pub(crate) fn lip_line(z: f32) -> f32 {
        let back = ((-20.0 - z) / 70.0).clamp(0.0, 1.1);
        -8.0 - 7.0 * back - 4.0 * (back.min(1.0) * std::f32::consts::PI).sin()
    }

    /// A dark grizzled cap that comes down between the eyes and runs out behind
    /// them onto the cheek; under it a pale mask, a tan bridge, white lips.
    fn wolf_face(
        &self,
        p: &Place,
        coat: Vec3,
        [cream, tan, black]: [Vec3; 3],
        tips: f32,
    ) -> Vec3 {
        let x = p.q.x.abs();
        // From the eye: towards the nose, and up over the brow.
        let d = vec3(x, p.q.y, p.q.z) - EYE;
        let (on, up) = (
            d.dot(vec3(0.0, -0.304, 0.953)),
            d.dot(vec3(0.0, 0.953, 0.304)),
        );
        let w = p.w * 0.004;
        let white = cream * vec3(1.06, 1.10, 1.17);
        let mut c = coat;
        blend(&mut c, black, 0.26 + 0.48 * tips);
        // A dark cap from the brows back to the ears and down behind the eye,
        // of black hairs with grey ones between.
        let far = smooth(-205.0, -172.0, crate::wolf::SKULL.mm(p.q).z);
        let cap = (0.30 + 0.70 * far)
            * smooth(
                -0.017,
                0.019,
                up + w * 2.0 + 0.30 * (-0.012 - on).max(0.0) + 0.75 * (x - EYE.x - 0.009).max(0.0),
            );
        blend(&mut c, black, cap * (0.18 + 0.40 * tips));
        // White only low down: along the lips and under the cheek, below a line
        // that climbs from there to the nose. Grey hairs run through its edge.
        let line = -0.030 + 0.20 * on.min(0.0) + 0.44 * on.clamp(0.0, 0.11);
        let ruff = smooth(-0.050, -0.100, on);
        let low = smooth(0.028, -0.026, up - line + w * 2.5);
        blend(
            &mut c,
            white,
            low * (0.96 - 0.54 * ruff) * (1.0 - 0.32 * tips),
        );
        // Between that and the eye the grey has tan in it.
        blend(
            &mut c,
            cream.lerp(tan, 0.62) * (1.0 + 1.2 * p.mottle),
            (1.0 - low) * smooth(0.004, -0.014, up + w) * smooth(-0.055, -0.010, on) * 0.24,
        );
        // The bridge goes over into tan and grey towards the nose, with no edge.
        let middle = smooth(0.038, 0.011, x + w) * smooth(-0.10, 0.45, p.brow);
        let above = smooth(2.0, 14.0, crate::wolf::SKULL.mm(p.q).y);
        let bridge = smooth(0.000, 0.060, on + w * 2.0) * middle * above;
        let dust = tan.lerp(grey_brown(cream, black), 0.62);
        blend(&mut c, dust * (1.0 + 0.9 * p.mottle), bridge * 0.84);
        blend(&mut c, black, bridge * (0.05 + 0.22 * tips));
        // Rust beside the bridge, before the inner corner of the eye.
        let spot = |on0: f32, up0: f32, long: f32, high: f32| {
            let r = ((on - on0) / long).powi(2) + ((up - up0) / high).powi(2);
            smooth(1.35, 0.45, r.sqrt() + w * 40.0)
        };
        // Not out onto the temple, which is dark.
        let beside = smooth(0.012, 0.020, x) * smooth(0.066, 0.052, x);
        blend(
            &mut c,
            tan,
            spot(0.030, -0.006, 0.024, 0.012) * beside * 0.30,
        );
        // Pale over the inner half of the eye, and a cream ring all round.
        let over = vec2((x - 0.0300) / 0.0095, (up - 0.0180) / 0.0120).length();
        blend(
            &mut c,
            cream.lerp(tan, 0.30),
            smooth(1.80, 0.20, over + w * 60.0) * 0.32,
        );
        blend(
            &mut c,
            cream.lerp(tan, 0.45),
            spot(0.0, 0.0, 0.021, 0.016) * beside * 0.60,
        );
        // White right under the lower lid, and a dark crease over the upper one.
        let away = vec2(on, up).length();
        let below = smooth(-0.002, -0.010, up) * smooth(0.026, 0.016, away);
        blend(&mut c, white, below * beside * 0.12);
        let crease = smooth(
            0.0046,
            0.0014,
            (away - 0.0150 + 0.12 * on.abs()).abs() + w * 0.3,
        );
        blend(
            &mut c,
            black,
            crease * smooth(0.001, 0.007, up) * beside * 0.85,
        );
        // Black, bare lower lip, seen in front.
        let lip = 0.7316 + 0.128 * (0.7753 - p.q.z);
        let below = lip - p.q.y;
        let front = smooth(0.742, 0.764, p.q.z);
        blend(
            &mut c,
            black,
            smooth(0.0075, 0.0045, below + w) * smooth(-0.001, 0.001, below) * front * 0.95,
        );
        // Grey runs down from under the eye and ends in a dark line; behind that
        // the cheek is white again, and then the grizzled ruff begins.
        let m = crate::wolf::SKULL.mm(p.q);
        let m = vec3(m.x.abs(), m.y, m.z);
        let ragged = p.w * 5.0;
        let round = |at: [f32; 2], size: [f32; 2]| {
            let r = vec2((m.z - at[0]) / size[0], (m.y - at[1]) / size[1]).length();
            smooth(1.25, 0.70, r + p.w * 0.25) * smooth(28.0, 38.0, m.x)
        };
        let under = round([-143.0, 34.0], [31.0, 32.0]) * smooth(56.0, 46.0, m.y);
        blend(
            &mut c,
            grey_brown(cream, black).lerp(tan, 0.25),
            under * 0.70,
        );
        blend(&mut c, black, under * (0.26 + 0.45 * tips));
        blend(&mut c, white, round([-168.0, 2.0], [19.0, 26.0]) * 0.10);
        let bend = -150.0 - 10.0 * ((m.y - 30.0) / 30.0).powi(2);
        let line = smooth(13.0, 1.0, (m.z - bend).abs() + ragged.abs());
        blend(
            &mut c,
            black,
            line * smooth(2.0, 14.0, m.y)
                * smooth(62.0, 50.0, m.y)
                * smooth(34.0, 42.0, m.x)
                * 0.40,
        );
        // A dark triangle stands on its point between the eyes, with a black
        // stripe along its middle.
        let t = ((m.y - 90.0) / 34.0).clamp(0.0, 1.0);
        let top = smooth(89.0, 97.0, m.y);
        let wedge = smooth(3.0 + 23.0 * t, 1.0 + 10.0 * t, m.x + p.w * 3.0) * top;
        blend(&mut c, black, wedge * (0.30 + 0.45 * tips));
        let [from, to] = [3.4 + 3.4 * t, 2.0 + 1.8 * t];
        let stripe = smooth(from, to, m.x + p.w * 1.2) * top;
        blend(&mut c, black, stripe * 0.96);
        // Rust runs from the corner of the eye along the side of the bridge and
        // goes over into dust before the white of the lips begins.
        let along = vec2(m.x - 27.0, m.z - m.z.clamp(-106.0, -68.0)).length();
        let rust = smooth(17.0, 2.0, along + p.w * 5.0) * smooth(28.0, 42.0, m.y);
        let rust = rust * smooth(66.0, 54.0, m.y) * (1.0 - 0.6 * smooth(-94.0, -64.0, m.z));
        blend(
            &mut c,
            tan * vec3(0.98, 0.95, 0.88),
            rust * 0.66,
        );
        let side = vec2((m.y - 34.0) / 10.0, (m.z + 78.0) / 26.0).length();
        let side = smooth(1.3, 0.5, side + p.w * 0.3) * smooth(20.0, 25.0, m.x);
        blend(&mut c, tan.lerp(cream, 0.30), side * (0.52 + 0.26 * tips));
        // Grizzled under the eye.
        let low = vec2((m.x - 41.0) / 15.0, (m.z + 114.0) / 16.0).length();
        let low = smooth(1.3, 0.5, low + p.w * 0.3) * smooth(30.0, 40.0, m.y);
        blend(&mut c, grey_brown(cream, black), low * (0.40 + 0.35 * tips));
        // Under the cheekbone a dark hollow, over the outer end of the eye and
        // behind it a dark smudge, and tan between the brows and the lid.
        let patch = |at: [f32; 2], size: [f32; 2], lean: f32, least: f32| {
            let (z, y) = (m.z - at[0], m.y - at[1]);
            let r = vec2(z / size[0], (y + lean * z) / size[1]).length();
            smooth(1.35, 0.45, r + p.w * 0.25) * smooth(least, least + 8.0, m.x)
        };
        let over = patch([-128.0, 88.0], [13.0, 11.0], 0.0, 26.0);
        blend(&mut c, tan * (1.0 + 0.8 * p.mottle), over * 0.46);
        blend(&mut c, black, over * 0.22 * tips);
        let hollow = patch([-114.0, 39.0], [21.0, 8.0], 0.30, 36.0);
        blend(&mut c, black, hollow * (0.62 + 0.34 * tips));
        let smudge = patch([-141.0, 92.0], [11.0, 7.0], 0.0, 44.0).max(patch(
            [-146.0, 60.0],
            [12.0, 6.0],
            0.3,
            56.0,
        ));
        blend(&mut c, black, smudge * (0.35 + 0.50 * tips));
        // The black of the nose fades out over the top of the muzzle.
        let shade = smooth(-62.0, -20.0, m.z) * smooth(21.0, 9.0, m.x + p.w * 3.0);
        let shade = shade * smooth(24.0, 32.0, m.y);
        blend(&mut c, black, shade * shade.sqrt() * (0.34 + 0.24 * tips));
        // The white of the lips is dusty in front.
        let front = smooth(-88.0, -52.0, m.z) * smooth(24.0, 12.0, m.y);
        blend(
            &mut c,
            grey_brown(cream, black),
            front * (0.22 + 0.36 * tips),
        );
        // Rows of dark dots where the whiskers grow.
        let (row, along) = ((m.y - 3.0) / 6.0, (-m.z - 27.0) / 7.5);
        let along = along + 0.5 * row.round();
        // None sits quite in its row, and some hardly show.
        let id = row.round() * 7.3 + along.round() * 3.1;
        let off = vec2((id * 5.7).sin() * 1.6, (id * 9.1).sin() * 2.1);
        let dot = vec2((row - row.round()) * 6.0, (along - along.round()) * 7.5) - off;
        if (0.0..=2.0).contains(&row.round()) && (0.0..=5.0).contains(&along.round()) {
            let dark = 0.38 + 0.22 * (id * 2.3).sin();
            blend(&mut c, black, smooth(2.2, 0.6, dot.length()) * dark);
        }
        // A dark edge behind the white of the cheek, from under the ear down.
        let back = smooth(-178.0, -196.0, m.z + p.w * 10.0) * smooth(-62.0, -30.0, m.y);
        blend(&mut c, coat, back * 0.75);
        blend(&mut c, black, back * (0.15 + 0.50 * tips));
        // The bare lip shows from there back to the corner of the mouth.
        let (edge, wide) = Self::wolf_lip(m);
        blend(
            &mut c,
            black,
            smooth(wide + 1.4, wide - 1.4, edge + p.w * 2.6) * 0.92,
        );
        blend(&mut c, black, Self::wolf_corner(m, false) * 0.95);
        c
    }

    /// How long the fur is over the top of the male's head and on to his nape.
    fn male_crown(m: Vec3) -> f32 {
        0.013 + 0.003 * smooth(-165.0, -235.0, m.z)
    }

    /// Short, swept-back hair between the outer corner and the ruff.
    fn temple(m: Vec3) -> f32 {
        smooth(-149.0, -164.0, m.z) * smooth(-219.0, -193.0, m.z)
            * smooth(38.0, 54.0, m.x.abs())
            * smooth(-2.0, 24.0, m.y) * smooth(104.0, 81.0, m.y)
    }

    /// The hair of his head parts over the brow: out over the temples, and down
    /// over the cheeks into the ruff.
    pub(crate) fn wolf_hair(&self, pos: Vec3, way: Vec3) -> Vec3 {
        let m = crate::wolf::MALE.mm(crate::wolf::undrawn(pos / self.size));
        let at = Self::from_front(m);
        let long = way.length();
        let out = smooth(6.0, 52.0, at.x) * smooth(-58.0, -8.0, at.y);
        let cheek = smooth(34.0, 60.0, at.x) * smooth(4.0, -46.0, at.y) * smooth(-120.0, -146.0, m.z);
        let out = out * smooth(-96.0, -118.0, m.z);
        let under = smooth(-14.0, -34.0, m.y) * smooth(-108.0, -130.0, m.z);
        let down = 1.5 * cheek.max(under) + 0.45 * out;
        // Locks of the ruff and the neck swing this way and that.
        // They fall outward from the middle of the throat.
        let loose = smooth(-105.0, -150.0, m.z) * smooth(20.0, -40.0, m.y);
        let swing = noise(pos * vec3(38.0, 17.0, 38.0), self.seed + 23) * 1.5;
        let lift = noise(pos * vec3(31.0, 22.0, 31.0), self.seed + 29) * 0.5;
        let fan = pos.x.signum() * 0.55 * smooth(4.0, 60.0, at.x);
        let way = way + vec3(swing + fan, 0.0, lift) * loose * long;
        let way = way * (1.0 - 0.6 * under)
            + vec3(pos.x.signum() * (1.25 * out + 0.55 * cheek), -down, 0.0) * long;
        let back = vec3(pos.x.signum() * 0.28, -0.23, -1.0);
        way.lerp(back * long, 0.88 * Self::temple(m))
    }

    /// Out from the middle and up from the eyes, as it is seen from the front.
    fn from_front(m: Vec3) -> bevy_math::Vec2 {
        vec2(m.x.abs(), (m.y - 66.5) * 0.959 - (m.z + 138.0) * 0.284)
    }

    /// The male's face, laid out as it is seen from the front: millimetres of
    /// skull out from the middle, and up from the eyes. Grizzled over the brow, a
    /// dark band from the eye back under the temple, a tan bridge, and pale
    /// sides of the muzzle that stand out from the cheeks behind them.
    fn male_face(&self, p: &Place, [cream, tan, black]: [Vec3; 3], tips: f32) -> Vec3 {
        let m = crate::wolf::MALE.mm(p.q);
        let m = vec3(m.x.abs(), m.y, m.z);
        let ragged = p.w * 3.0 + 2.2 * noise(p.q * 210.0, self.seed + 19);
        let at = Self::from_front(m);
        let stroke = |line: &[[f32; 2]], wide: f32, soft: f32| {
            let away = line.windows(2).fold(f32::MAX, |near, w| {
                let (a, b) = (vec2(w[0][0], w[0][1]), vec2(w[1][0], w[1][1]));
                let t = ((at - a).dot(b - a) / a.distance_squared(b)).clamp(0.0, 1.0);
                near.min(at.distance(a.lerp(b, t)))
            });
            smooth(wide + soft, wide - soft * 0.4, away + ragged * (soft / 7.0).min(1.0))
        };
        // The muzzle, and what lies behind it.
        let front = smooth(-134.0, -118.0, m.z);
        let grey = cream.lerp(black, 0.50).lerp(tan, 0.16) * (1.0 + p.mottle);
        let pale = cream.lerp(tan, 0.18);
        let white = cream * vec3(1.14, 1.18, 1.24);
        let ink = black.lerp(tan, 0.06);
        let mut c = grey;
        // Browner and paler in the ruff.
        blend(&mut c, cream.lerp(tan, 0.45), smooth(64.0, 96.0, at.x) * 0.56);
        blend(&mut c, ink, 0.24 * tips);
        // Darker over the brow, up to the ears.
        blend(&mut c, ink, smooth(17.0, 40.0, at.y + ragged) * smooth(70.0, 44.0, at.x) * (0.34 + 0.24 * tips));
        // Browner between the ears.
        blend(&mut c, tan.lerp(cream, 0.25), smooth(62.0, 90.0, at.y) * (0.34 - 0.20 * tips));
        blend(&mut c, ink, smooth(48.0, 82.0, at.y) * smooth(76.0, 52.0, at.x) * 0.22 * tips);
        // It narrows downward and ends between the eyes.
        let wedge = smooth(-30.0, 2.0, at.y) * smooth(9.0, 0.0, at.x + ragged - 7.0 - 0.34 * at.y.max(0.0));
        blend(&mut c, ink, wedge * (0.56 + 0.22 * tips));
        // A thin dark stripe down the middle of the forehead.
        blend(&mut c, ink, stroke(&[[0.0, 26.0], [0.0, 150.0]], 7.0, 11.0) * 0.44);
        blend(&mut c, ink, stroke(&[[0.0, 30.0], [0.0, 150.0]], 2.6, 3.4) * 0.97);
        // The temples, and the band from the corner of the eye to the ruff.
        blend(&mut c, ink, stroke(&[[58.0, 17.0], [80.0, 25.0]], 9.0, 13.0) * 0.58);
        blend(
            &mut c,
            ink,
            stroke(&[[51.0, 4.0], [60.0, -1.0], [72.0, -11.0], [96.0, -19.0]], 5.0, 7.0) * 0.95,
        );
        // Pale over the inner half of the eye and under it.
        // A soft arch of cream hairs above the fold, fading before the temple.
        blend(&mut c, pale, stroke(&[[20.0, 11.0], [27.0, 17.0], [35.0, 18.5], [42.0, 16.5]], 4.0, 7.0) * 0.82);
        blend(&mut c, pale, stroke(&[[40.0, -11.0], [52.0, -8.0]], 6.0, 6.0) * 0.90);
        blend(&mut c, pale, stroke(&[[30.0, -20.0], [40.0, -18.0]], 4.0, 6.0) * 0.88);
        // The bridge, greyer between the eyes and towards the nose.
        let bridge = stroke(&[[0.0, -14.0], [0.0, -50.0]], 15.0, 9.0) * front.max(0.5);
        blend(&mut c, tan.lerp(cream, 0.42) * (1.0 + p.mottle), bridge * 0.86);
        blend(&mut c, ink, stroke(&[[0.0, -57.0], [0.0, -64.0]], 7.0, 9.0) * 0.36);
        blend(
            &mut c,
            tan * vec3(1.20, 1.16, 1.06),
            stroke(&[[25.0, -8.0], [23.0, -36.0]], 2.5, 8.0) * 0.74,
        );
        // A groove runs from under the eye to the side of the muzzle.
        blend(
            &mut c,
            ink,
            stroke(&[[54.0, -13.0], [51.0, -23.0], [40.0, -31.0]], 2.0, 7.0) * 0.52,
        );
        // White along the side of the muzzle and round the lips.
        let side = stroke(&[[48.0, -44.0], [44.0, -54.0], [35.0, -68.0]], 8.0, 7.0);
        blend(&mut c, white, side * front.max(0.75) * 0.96 * smooth(-24.0, -40.0, at.y));
        let lips = stroke(&[[32.0, -64.0], [30.0, -94.0], [0.0, -110.0]], 11.0, 8.0);
        blend(&mut c, white, lips * front * 0.74);
        // Dark behind it, then the white of the cheek with a dark edge below.
        let cheek = 1.0 - smooth(-124.0, -110.0, m.z);
        blend(
            &mut c,
            ink,
            stroke(&[[60.0, -30.0], [57.0, -46.0], [48.0, -64.0]], 3.0, 7.0) * cheek * 0.55,
        );
        blend(&mut c, white, stroke(&[[78.0, -35.0], [71.0, -54.0]], 10.0, 9.0) * cheek * 0.95);
        blend(&mut c, ink, stroke(&[[74.0, -70.0], [94.0, -61.0]], 3.0, 8.0) * cheek * 0.50);
        blend(
            &mut c,
            pale * 1.30,
            smooth(-66.0, -82.0, at.y) * smooth(88.0, 54.0, at.x + ragged) * cheek * 0.88,
        );
        // Dark along the mouth and up at its corners, dusky on the chin.
        let mouth = stroke(&[[0.0, -105.0], [21.0, -104.5]], 1.8, 3.0);
        blend(&mut c, BARE * 0.12, mouth * smooth(-46.0, -34.0, m.z) * 0.96);
        blend(&mut c, ink, stroke(&[[0.0, -112.0], [9.0, -111.0]], 3.0, 6.0) * front * 0.62);
        let corner = stroke(&[[42.0, -78.0], [40.5, -92.0]], 1.2, 3.0);
        blend(&mut c, ink, corner * front * smooth(-36.0, -48.0, m.z) * smooth(-21.0, -15.0, m.y) * 0.90);
        // The lower jaw is as pale as the lips over it, back to the throat.
        blend(&mut c, white, smooth(-14.0, -20.0, m.y) * smooth(-26.0, -44.0, m.z) * front * 0.85);
        // Rows of dark dots where the whiskers grow.
        let (row, along) = ((m.y - 1.0) / 6.0, (-m.z - 27.0) / 7.5);
        let along = along + 0.5 * row.round();
        let id = row.round() * 7.3 + along.round() * 3.1;
        let off = vec2((id * 5.7).sin() * 1.6, (id * 9.1).sin() * 2.1);
        let dot = vec2((row - row.round()) * 6.0, (along - along.round()) * 7.5) - off;
        if (0.0..=2.0).contains(&row.round()) && (0.0..=5.0).contains(&along.round()) {
            let dark = 0.34 + 0.20 * (id * 2.3).sin();
            blend(&mut c, black, smooth(1.8, 0.5, dot.length()) * dark);
        }
        // The bare lip shows from the front back to the corner of the mouth.
        let low = Self::male_lip_drop(m.z);
        let (edge, wide) = Self::wolf_lip(m + Vec3::Y * low);
        // A soft fold at the corner, tapering behind it.
        let wide = wide * (1.0 - 0.43 * smooth(-48.0, -80.0, m.z))
            * smooth(-103.0, -87.0, m.z);
        blend(
            &mut c,
            black,
            smooth(wide + 1.0, wide - 1.4, edge + p.w * 2.0) * 0.92,
        );
        blend(&mut c, black, Self::wolf_corner(m, true) * 0.45);
        c
    }

    /// `across` is 1 at the edge near the middle of the head, -1 at the other.
    pub(crate) fn wild_ear(&self, who: Wild, across: f32, up: f32, inside: bool) -> Spot {
        match who {
            Wild::Hare { white } => {
                return self.hare_ear(across, up, inside, f32::from(white) * 0.01);
            }
            Wild::Elk { .. } | Wild::Stag => return self.elk_ear(across, up, inside),
            Wild::Squirrel => return self.squirrel_ear(across, up, inside),
            Wild::Fox => return self.fox_ear(across, up, inside),
            Wild::Dog => {
                let look = self.dog.expect("a dog has a look");
                return self.dog_ear(&look, across, up, inside);
            }
            Wild::Cat(cat) => return self.cat_ear(cat, across, up, inside),
            _ => {}
        }
        let rim = if matches!(who, Wild::Wolf { .. } | Wild::Coyote | Wild::FoxCartoon) && inside {
            smooth(0.90, 1.0, across.abs()).max(smooth(0.90, 1.0, up))
        } else {
            smooth(0.70, 0.95, across.abs()).max(smooth(0.80, 0.98, up))
        };
        let (c, edge, hair) = match who {
            Wild::Bear | Wild::PolarBear => {
                let base = vec3(0.066, 0.039, 0.025).lerp(vec3(0.140, 0.086, 0.049), self.tint);
                let deep = smooth(0.70, 0.15, across.abs()) * smooth(0.85, 0.30, up);
                let c = if inside { 1.3 - 0.70 * deep } else { 1.5 };
                let hair = if inside { 0.046 - 0.026 * up } else { 0.032 - 0.010 * up };
                if who == Wild::PolarBear {
                    let white = vec3(0.77, 0.745, 0.68);
                    (white * if inside { 1.0 - 0.94 * smooth(0.05, 0.75, deep) } else { 1.0 }, white, if inside { hair } else { 0.046 - 0.010 * up })
                } else {
                    (base.lerp(vec3(0.30, 0.205, 0.115), 0.22) * c, vec3(0.30, 0.205, 0.115), hair)
                }
            }
            Wild::Raccoon => {
                // Grey with a white edge all round, black behind the root.
                let deep = smooth(0.70, 0.15, across.abs()) * smooth(0.85, 0.30, up);
                let c = if inside {
                    0.44 - 0.24 * deep
                } else {
                    0.09 + 0.24 * smooth(0.10, 0.45, up)
                };
                (
                    Vec3::splat(c) * vec3(1.0, 0.93, 0.84),
                    vec3(0.80, 0.75, 0.66),
                    0.030 - 0.014 * up,
                )
            }
            Wild::Cat(_) => (Vec3::ZERO, Vec3::ZERO, 0.0),
            Wild::Hyena => {
                // Thin grey fur, black only down in the cup, a pale fringe along the edges.
                let deep = smooth(1.0, 0.30, ((across - 0.30) / 0.55).hypot((up - 0.50) / 0.38));
                let dim = 0.80 * smooth(0.40, 0.85, up);
                let c = if inside {
                    vec3(0.225, 0.217, 0.206).lerp(vec3(0.190, 0.190, 0.192), dim).lerp(vec3(0.030, 0.026, 0.025), deep)
                } else {
                    vec3(0.150, 0.122, 0.100)
                };
                let hair = if inside { (0.015 - 0.008 * deep) * (1.0 - 0.65 * rim) } else { 0.004 };
                let edge = vec3(0.270, 0.254, 0.232).lerp(vec3(0.330, 0.322, 0.310), smooth(0.10, 0.35, up));
                (c, edge, hair)
            }
            Wild::Rat => {
                // Thin skin the light shines through, with hardly a hair.
                let deep = smooth(0.62, 0.10, up + 0.35 * across.abs());
                let skin = vec3(0.250, 0.160, 0.125);
                (if inside { skin.lerp(vec3(0.40, 0.245, 0.200), deep) } else { skin * 0.85 }, vec3(0.170, 0.115, 0.090), 0.003)
            }
            Wild::Mouse if inside => {
                // Pale flesh down in the cup, thin and grey brown above.
                let deep = smooth(0.62, 0.10, up + 0.35 * across.abs());
                (vec3(0.165, 0.118, 0.092).lerp(vec3(0.44, 0.290, 0.240), deep), vec3(0.150, 0.110, 0.086), 0.004 * (1.0 - deep))
            },
            Wild::Mouse => (vec3(0.185, 0.130, 0.098), vec3(0.160, 0.115, 0.090), 0.006),
            Wild::Wolf { .. } => {
                // Long pale hair closes over the opening; the back is rusty.
                let (c, hair) = if inside {
                    let deep = smooth(0.80, 0.25, across.abs()) * smooth(0.98, 0.50, up);
                    let c = vec3(0.50, 0.46, 0.40).lerp(vec3(0.050, 0.038, 0.034), deep * 0.88);
                    // His is filled with pale hair, dark only at the bottom.
                    let c = if who == (Wild::Wolf { male: true }) {
                        let low = smooth(0.55, 0.20, up) * smooth(0.55, 0.15, across.abs());
                        let pale = vec3(0.82, 0.765, 0.685);
                        pale.lerp(vec3(0.050, 0.038, 0.034), 0.72 * low.max(0.16 * deep))
                    } else {
                        c
                    };
                    let hair = 0.030 - 0.014 * up;
                    // Pale tufts grow in from both sides of his cup.
                    let hair = if who == (Wild::Wolf { male: true }) {
                        let tuft = smooth(0.20, 0.60, across.abs()) * smooth(0.78, 0.42, up);
                        hair * (1.0 - 0.25 * deep) + 0.008 * tuft
                    } else {
                        hair * (1.0 - 0.6 * deep)
                    };
                    (c, hair)
                } else if who == (Wild::Wolf { male: true }) {
                    (vec3(0.215, 0.158, 0.110), 0.012)
                } else {
                    (vec3(0.135, 0.102, 0.074), 0.012)
                };
                let rim = if who == (Wild::Wolf { male: true }) { 1.7 } else { 1.0 };
                (c, vec3(0.070, 0.050, 0.038) * rim, hair)
            }
            Wild::Coyote | Wild::FoxCartoon => {
                // Long pale hair over the opening. Behind, a coyote's are rust
                // and a fox's black.
                let fox = who != Wild::Coyote;
                let (c, hair) = if inside {
                    // The bare hollow lies towards the outer edge.
                    let deep = smooth(0.42, 0.10, (across + 0.12).abs())
                        * smooth(0.80, 0.45, up)
                        * if fox { 0.80 } else { 0.12 };
                    let c = if fox {
                        vec3(0.66, 0.58, 0.44)
                    } else {
                        vec3(0.66, 0.62, 0.56)
                    };
                    let c = c.lerp(vec3(0.070, 0.052, 0.045), deep);
                    let root = 0.010 * smooth(0.25, -0.10, up);
                    (c, (0.032 - 0.014 * up.max(0.0) + root) * (1.0 - 0.45 * deep))
                } else {
                    // Down where it goes into the cheek it has the fur of the cheek.
                    let root = smooth(0.24, -0.02, up);
                    let c = if fox {
                        vec3(0.30, 0.125, 0.042)
                            .lerp(vec3(0.020, 0.016, 0.015), smooth(0.22, 0.46, up))
                            .lerp(vec3(0.420, 0.215, 0.085), root)
                    } else {
                        vec3(0.270, 0.140, 0.062).lerp(vec3(0.300, 0.220, 0.145), root)
                    };
                    (c, 0.012 + 0.018 * root)
                };
                let edge = if fox {
                    vec3(0.030, 0.022, 0.019)
                } else {
                    vec3(0.190, 0.098, 0.046)
                };
                (c, edge, hair)
            }
            // Their ears are part of the skin.
            Wild::Hippo | Wild::Elephant | Wild::Croc(_) | Wild::Herp(_) => (vec3(0.10, 0.06, 0.05), vec3(0.08, 0.05, 0.04), 0.0),
            Wild::Camel => {
                let c = if inside { 0.62 } else { 1.0 };
                (
                    vec3(0.30, 0.165, 0.085) * c,
                    vec3(0.085, 0.040, 0.020),
                    0.018,
                )
            }
            // Dealt with above.
            Wild::Hare { .. } | Wild::Squirrel | Wild::Elk { .. } | Wild::Stag | Wild::Dog | Wild::Fox => (Vec3::ZERO, Vec3::ZERO, 0.0),
        };
        Spot {
            colour: c.lerp(edge, rim * 0.6),
            hair: hair * self.size,
            rough: 0.66,
        }
    }

    pub(crate) fn claw(&self) -> Vec3 {
        match self.wild {
            Some(Wild::PolarBear) => vec3(0.022, 0.019, 0.017),
            Some(Wild::Bear) => vec3(0.075, 0.055, 0.038) * (0.7 + 0.8 * dice(self.seed, 9)),
            _ => vec3(0.05, 0.042, 0.036),
        }
    }

    pub(crate) fn whisker(&self) -> Vec3 {
        if matches!(self.wild, Some(Wild::Wolf { .. } | Wild::Coyote | Wild::Fox | Wild::FoxCartoon | Wild::Dog | Wild::Squirrel | Wild::Hyena)) {
            Vec3::splat(0.018)
        } else if matches!(self.wild, Some(Wild::Bear | Wild::PolarBear)) {
            Vec3::splat(0.03)
        } else if self.wild.is_some() {
            Vec3::splat(0.62)
        } else {
            Vec3::splat(0.10)
        }
    }
}
