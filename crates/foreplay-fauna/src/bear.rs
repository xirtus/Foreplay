//! The brown bear: about a metre at the hump, on the whole sole behind.
//!
//! Its gaits are those measured on grizzly bears (Shine et al. 2015, Journal
//! of Experimental Biology 218, 3102-3109): a walk, a running walk that never
//! leaves the ground altogether, a canter, and the gallop. Bears do not trot.

use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Gait, Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use foreplay_eyes::AnimalEye;

#[rustfmt::skip]
const FLESH: &[Row] = &[
    // The body without its fur. Fifty five male grizzlies of Yellowstone were
    // 95 cm at the shoulder and 193 kg, 130 cm round the chest and 79 cm round
    // the neck (Pasitschniak-Arts 1993); this one is a twentieth larger.
    (Mid(CHEST), [0.0, 0.690, 0.300], [0.0, 0.690, 0.020], 0.200, 0.232, 0.84, 0.08),
    (Mid(CHEST), [0.0, 0.900, 0.260], [0.0, 0.838, -0.020], 0.098, 0.080, 1.30, 0.12),
    (Mid(CHEST), [0.0, 0.640, 0.400], [0.0, 0.590, 0.200], 0.128, 0.118, 1.00, 0.10),
    (Mid(LOIN), [0.0, 0.680, 0.020], [0.0, 0.680, -0.340], 0.232, 0.205, 0.88, 0.04),
    (Mid(LOIN), [0.0, 0.830, 0.040], [0.0, 0.790, -0.320], 0.082, 0.086, 1.20, 0.08),
    (Mid(PELVIS), [0.0, 0.680, -0.340], [0.0, 0.660, -0.530], 0.205, 0.150, 1.00, 0.05),
    (Mid(PELVIS), [0.0, 0.745, -0.360], [0.0, 0.650, -0.545], 0.110, 0.080, 1.35, 0.09),
    (Mid(TAIL), [0.0, 0.715, -0.620], [0.0, 0.660, -0.690], 0.032, 0.022, 1.10, 0.04),
    // The neck, slim under a deep ruff.
    (Mid(CHEST), [0.0, 0.760, 0.330], [0.0, 0.770, 0.480], 0.172, 0.150, 0.84, 0.10),
    (Mid(NECK), [0.0, 0.765, 0.420], [0.0, 0.795, 0.600], 0.146, 0.128, 0.90, 0.07),
    (Mid(NAPE), [0.0, 0.795, 0.600], [0.0, 0.778, 0.760], 0.128, 0.108, 1.00, 0.06),
    // Shoulder and arm, as heavy as the haunch.
    (Fore(0), [0.072, 0.868, 0.300], [0.130, 0.735, 0.400], 0.074, 0.092, 0.62, 0.10),
    (Fore(0), [0.105, 0.760, 0.200], [0.140, 0.580, 0.260], 0.080, 0.080, 0.66, 0.09),
    (Fore(1), [0.138, 0.690, 0.420], [0.160, 0.480, 0.285], 0.092, 0.082, 0.80, 0.09),
    (Fore(2), [0.164, 0.480, 0.262], [0.162, 0.300, 0.300], 0.080, 0.060, 0.92, 0.08),
    (Fore(2), [0.162, 0.300, 0.300], [0.156, 0.150, 0.330], 0.060, 0.048, 1.00, 0.02),
    (Fore(3), [0.156, 0.145, 0.330], [0.152, 0.062, 0.390], 0.050, 0.046, 1.25, 0.02),
    // Thigh, shin and heel.
    (Hind(1), [0.090, 0.690, -0.450], [0.150, 0.400, -0.410], 0.150, 0.098, 0.70, 0.10),
    (Hind(1), [0.095, 0.650, -0.570], [0.144, 0.395, -0.490], 0.090, 0.066, 0.78, 0.11),
    (Hind(2), [0.156, 0.360, -0.415], [0.153, 0.230, -0.495], 0.090, 0.060, 0.90, 0.09),
    (Hind(2), [0.153, 0.230, -0.495], [0.150, 0.100, -0.560], 0.060, 0.050, 0.96, 0.02),
];

/// The head on a brown bear's skull, laid over a scan of a real one 367 mm long
/// and 227 mm across the cheekbones ("Brown Bear Skull", Scan the World), and
/// that skull laid over photographs of living bears: muscle, skin and lips on
/// the bone. The fur comes on top.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 0.00103,
    tip: [21.0, 47.4],
    nose: [0.757, 1.088],
    lean: 0.1977,
    rows: &[
    // The brain case: a finger of muscle and skin on the crest, thick jaw
    // muscle beside it.
    (Mid(HEAD), [0.0, -312.0, 58.0], [0.0, -215.0, 74.0], 52.0, 55.0, 1.30, 30.0),
    (Mid(HEAD), [0.0, -215.0, 78.0], [0.0, -152.0, 78.0], 51.0, 37.0, 1.30, 26.0),
    (Side(HEAD), [44.0, -205.0, 84.0], [66.0, -290.0, 66.0], 34.0, 44.0, 1.0, 30.0),
    // The brow over the socket.
    (Side(HEAD), [34.0, -146.0, 98.0], [56.0, -178.0, 98.0], 13.0, 15.0, 1.0, 20.0),
    // The bridge and the deep blunt muzzle.
    (Mid(HEAD), [0.0, -138.2, 83.5], [0.0, -25.5, 51.7], 26.6, 20.6, 1.35, 22.3),
    (Mid(HEAD), [0.0, -140.9, 41.3], [0.0, -31.5, 29.2], 37.7, 29.1, 1.20, 18.9),
    (Side(HEAD), [20.6, -15.6, 16.0], [30.9, -75.4, 10.4], 20.6, 23.1, 1.0, 18.9),
    (Side(HEAD), [25.0, -22.0, 2.0], [32.0, -44.0, 8.0], 18.0, 20.0, 1.0, 14.0),
    (Side(HEAD), [30.9, -75.4, 10.4], [42.9, -148.4, 12.7], 23.1, 25.7, 1.0, 17.1),
    // The upper lip: it hangs down beside the fang and hides it.
    (Mid(HEAD), [0.0, -13.0, 0.0], [0.0, -36.0, 1.0], 13.0, 16.0, 1.60, 8.0),
    (Side(HEAD), [29.0, -23.0, -5.0], [35.0, -62.0, -7.0], 12.5, 14.0, 1.0, 10.0),
    // The lower lip, right before the front teeth.
    (Mid(HEAD), [0.0, -14.0, -21.0], [0.0, -40.0, -27.0], 15.5, 19.0, 1.50, 8.0),
    // Lower jaw, down to the bone and a finger under it.
    (Mid(HEAD), [0.0, -27.0, -29.0], [0.0, -115.0, -36.0], 24.0, 33.0, 1.35, 9.0),
    (Side(HEAD), [24.0, -100.0, -34.0], [50.0, -215.0, -30.0], 27.0, 36.0, 1.0, 28.0),
    // The cheekbone, and the jaw muscle that hangs from it.
    (Side(HEAD), [60.0, -138.0, 50.0], [92.0, -185.0, 40.0], 17.0, 24.0, 1.0, 26.0),
    (Side(HEAD), [92.0, -185.0, 40.0], [92.0, -248.0, 32.0], 26.0, 28.0, 1.0, 26.0),
    (Side(HEAD), [70.0, -180.0, 2.0], [74.0, -245.0, -4.0], 36.0, 42.0, 1.0, 32.0),
    // What the ear stands on.
    (Side(HEAD), [66.0, -262.0, 88.0], [98.0, -290.0, 108.0], 36.0, 26.0, 1.0, 26.0),
    // The throat.
    (Mid(HEAD), [0.0, -150.0, -30.0], [0.0, -290.0, -22.0], 34.0, 62.0, 1.35, 30.0),
    // The nose.
    (Mid(HEAD), [0.0, -16.8, 50.3], [0.0, 2.1, 48.4], 23.1, 18.0, 1.60, 12.0),
    (Mid(HEAD), [0.0, -14.6, 34.9], [0.0, -0.8, 33.8], 18.9, 16.3, 1.40, 10.3),
    ],
};

/// The line between its lips from the front to the corner, ahead and up: on one bear in true
/// profile, once with its lips just parted (iNaturalist, V. Kovaleva), this skull laid in by eye
/// and nose.
const LIPS: [[f32; 2]; 3] = [[-9.4, -13.0], [-30.0, -18.5], [-91.0, -21.0]];

/// Its height so far along the muzzle.
pub(crate) fn lip_up(ahead: f32) -> f32 {
    let [a, b, c] = LIPS;
    let (a, b) = if ahead > b[0] { (a, b) } else { (b, c) };
    a[1] + (b[1] - a[1]) * (ahead - a[0]) / (b[0] - a[0])
}

/// That place in the middle, where the head is carried.
pub(crate) fn lip(z: f32) -> bevy_math::Vec3 {
    SKULL.at([0.0, z, lip_up(z)]).into()
}

/// The same head in the measure its colours were laid out in.
pub(crate) const PAINT: Skull = Skull {
    big: 0.000883,
    tip: [24.0, 55.0],
    nose: SKULL.nose,
    lean: 0.16,
    rows: &[],
};

impl Plan {
    /// A brown bear, dark or honey coloured, with a grizzled hump.
    pub fn bear(seed: u64) -> Self {
        let mut plan = Self::bear_base(seed);
        // Fill over the leading edge of the scapula, keeping the grizzly
        // crest and leg pivots. Carry the loin back into the haunch instead
        // of falling continuously from the crest to the rump. The slopes are
        // visual estimates from iNaturalist 304474737 and 243001968.
        let k = plan.skin.size;
        for f in &mut plan.flesh {
            if f.bone == CHEST && f.a.y > 0.84 * k {
                f.a.z += 0.014 * k;
                f.b.y += 0.009 * k;
                f.rb += 0.004 * k;
            } else if f.bone == LOIN && f.a.y > 0.8 * k {
                f.a.y += 0.010 * k;
                f.b.y += 0.045 * k;
            } else if f.bone == PELVIS && f.a.y > 0.72 * k {
                f.a.y += 0.061 * k;
                f.b.y += 0.016 * k;
            } else if plan.legs[..2].iter().any(|leg| leg.blade == Some(f.bone)) && f.a.y > 0.84 * k {
                f.a.y += 0.027 * k;
                f.a.z += 0.046 * k;
                f.wide *= 1.32;
            }
        }
        plan
    }

    /// The original grizzly frame, before species-specific adjustments.
    pub(crate) fn bear_base(seed: u64) -> Self {
        let paw = |claw: f32, wide: f32| Paw {
            toes: 5,
            wide,
            toe: 0.021,
            claw,
        };
        Self::pawed(
            seed,
            Sheet {
                name: "brown bear",
                coat: Wild::Bear,
                sight: AnimalEye::Bear,
                spine: [
                    [0.0, 0.820, -0.360],
                    [0.0, 0.850, 0.020],
                    [0.0, 0.800, 0.420],
                    [0.0, 0.825, 0.600],
                    [0.0, 0.800, 0.735],
                    [0.0, 0.735, 1.120],
                ],
                rump: [0.0, 0.750, -0.620],
                ear: [
                    SKULL.at([106.0, -296.0, 128.0]),
                    SKULL.at([176.0, -338.0, 232.0]),
                ],
                ear_cup: [0.485, 0.60],
                tail: [[0.0, 0.725, -0.635], [0.0, 0.655, -0.710]],
                // Shoulder blade 27, humerus 36, radius 31, femur 39 and tibia 29 cm
                // long: a male's (Ruzhanova-Gospodinova, The Skeleton of the Brown
                // Bear), a twentieth larger.
                fore: [
                    [0.075, 0.965, 0.290],
                    [0.145, 0.745, 0.445],
                    [0.170, 0.440, 0.260],
                    [0.156, 0.135, 0.330],
                    [0.150, 0.045, 0.400],
                    [0.150, 0.0, 0.490],
                ],
                hind: [
                    [0.110, 0.700, -0.500],
                    [0.165, 0.328, -0.382],
                    [0.150, 0.095, -0.555],
                    [0.150, 0.036, -0.410],
                    [0.155, 0.0, -0.315],
                ],
                sole: true,
                paws: [paw(0.060, 0.150), paw(0.034, 0.138)],
                flesh: FLESH,
                head: SKULL.head(),
                mask: None,
                cuts: Vec::new(),
                mouth: SKULL.at([0.0, LIPS[0][0], LIPS[0][1]]),
                nostril: (SKULL.at([15.4, 16.8, 44.7]), 0.0110),
                lips: (
                    [SKULL.at([0.0, LIPS[1][0], LIPS[1][1]]), SKULL.at([0.0, LIPS[2][0], LIPS[2][1]])],
                    0.0019,
                ),
                eye: SKULL.at([51.4, -146.8, 85.7]),
                eye_radius: 0.0125,
                gaze: [0.54, 0.04, 0.84],
                mass: 190.0,
                lean: 0.25,
                ribs: 14,
                whiskers: (SKULL.at([0.0, -41.4, 19.4]), 0.045),
                easy: [0.16, 0.05, -0.05],
                graze: [1.00, 0.63, -0.65],
                bow: 1.5,
                flag: 0.0,
                gaits: vec![
                    Gait {
                        name: "walk",
                        from: 0.0,
                        lands: [0.18, 0.68, 0.0, 0.5],
                        duty: 0.68,
                        lift: 0.09,
                        bob: [0.012, 2.0, 0.30],
                        rock: [-0.012, 2.0, 0.05],
                        arch: [0.0, 0.0],
                        sway: 0.050,
                        rush: 0.0,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "running walk",
                        from: 0.60,
                        lands: [0.24, 0.74, 0.0, 0.5],
                        duty: 0.55,
                        lift: 0.13,
                        bob: [0.018, 2.0, 0.26],
                        rock: [-0.012, 2.0, 0.05],
                        arch: [0.0, 0.0],
                        sway: 0.030,
                        rush: 0.1,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "canter",
                        from: 1.35,
                        lands: [0.56, 0.32, 0.28, 0.0],
                        duty: 0.37,
                        lift: 0.17,
                        bob: [0.040, 1.0, 0.42],
                        rock: [0.085, 1.0, 0.10],
                        arch: [0.12, 0.95],
                        sway: 0.0,
                        rush: 0.3,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "gallop",
                        from: 3.0,
                        lands: [0.50, 0.37, 0.10, 0.0],
                        duty: 0.24,
                        lift: 0.21,
                        bob: [0.040, 1.0, 0.34],
                        rock: [0.075, 1.0, 0.10],
                        arch: [0.24, 0.93],
                        sway: 0.0,
                        rush: 0.8,
                        stride: 1.0,
                        tip: 1.0,
                    },
                ],
                size: 1.0,
                dog: None,
            }
            // Its trunk against its height, from a photograph of one that walks.
            .shorter(0.86),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_upper_blade_sits_under_the_bare_shoulder() {
        let plan = Plan::bear(1);
        let skeleton = plan.skeleton(0.008);
        let mut count = 0;
        for v in &skeleton.vertices {
            let p = v.pos / plan.skin.size;
            if p.y > 0.885 && (0.1..0.4).contains(&p.z) {
                assert!(plan.outside(v.pos) < 0.0, "exposed shoulder at {p:?}");
                count += 1;
            }
        }
        assert!(count > 0);
    }
}
