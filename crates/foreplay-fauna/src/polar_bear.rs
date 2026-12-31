//! The polar bear: a grown female, built from her own measures.
//!
//! Medians of females of 6 to 20 years caught in the Chukchi and Beaufort Seas
//! (Rode 2020, U.S. Geological Survey, doi:10.5066/P9TVK3PX, CC0): 196 cm from
//! nose to tail (811 bears), 117 cm round the chest (863), 20.5 cm across the
//! cheeks (835), 196 kg (550). Her outline is read off one that walks past
//! exactly from the side (iNaturalist 138598514, CC BY), scaled by that length:
//! a long neck, level with the back, a low long head with the ears far behind
//! the eyes, and the rump as the highest place. Legs are the brown bear's,
//! scaled to her height. Guessed are how thick her fur lies, how wide she is at
//! neck and loin, and that she walks like a grizzly.

use crate::bear;
use crate::coat::{Spot, smooth};
use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Plan, bone::{self, *}};
use crate::wild_coat::{Place, Wild};
use On::{Fore, Hind, Mid, Side};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

/// How much larger the median female is than the one in the photograph's scale.
const SIZE: f32 = 1.05;

#[rustfmt::skip]
const FLESH: &[Row] = &[
    (Mid(CHEST), [0.0, 0.605, 0.400], [0.0, 0.610, 0.050], 0.205, 0.215, 0.70, 0.07),
    (Mid(CHEST), [0.0, 0.735, 0.360], [0.0, 0.765, 0.000], 0.075, 0.078, 1.30, 0.10),
    (Mid(CHEST), [0.0, 0.550, 0.500], [0.0, 0.510, 0.280], 0.105, 0.110, 1.00, 0.09),
    (Mid(LOIN), [0.0, 0.615, 0.050], [0.0, 0.620, -0.280], 0.215, 0.200, 0.76, 0.04),
    (Mid(LOIN), [0.0, 0.775, 0.020], [0.0, 0.790, -0.280], 0.078, 0.082, 1.25, 0.08),
    (Mid(PELVIS), [0.0, 0.620, -0.280], [0.0, 0.600, -0.460], 0.190, 0.150, 1.00, 0.05),
    (Mid(PELVIS), [0.0, 0.735, -0.300], [0.0, 0.660, -0.500], 0.105, 0.090, 1.35, 0.09),
    (Mid(TAIL), [0.0, 0.655, -0.540], [0.0, 0.565, -0.600], 0.034, 0.022, 1.20, 0.04),
    // The long neck, as deep as the head.
    (Mid(CHEST), [0.0, 0.640, 0.420], [0.0, 0.620, 0.560], 0.165, 0.152, 0.80, 0.09),
    (Mid(NECK), [0.0, 0.620, 0.520], [0.0, 0.600, 0.700], 0.152, 0.140, 0.80, 0.07),
    (Mid(NAPE), [0.0, 0.600, 0.700], [0.0, 0.585, 0.850], 0.140, 0.120, 0.84, 0.06),
    (Fore(0), [0.060, 0.720, 0.380], [0.108, 0.610, 0.466], 0.067, 0.083, 0.62, 0.085),
    (Fore(0), [0.087, 0.631, 0.294], [0.116, 0.481, 0.346], 0.072, 0.072, 0.66, 0.076),
    (Fore(1), [0.115, 0.573, 0.483], [0.133, 0.398, 0.367], 0.083, 0.074, 0.80, 0.076),
    (Fore(2), [0.136, 0.398, 0.348], [0.134, 0.249, 0.380], 0.080, 0.070, 0.92, 0.068),
    (Fore(2), [0.134, 0.249, 0.380], [0.129, 0.124, 0.406], 0.070, 0.066, 1.00, 0.017),
    (Fore(3), [0.129, 0.120, 0.406], [0.126, 0.051, 0.458], 0.065, 0.056, 1.25, 0.017),
    (Hind(1), [0.075, 0.573, -0.389], [0.124, 0.332, -0.355], 0.135, 0.088, 0.70, 0.085),
    (Hind(1), [0.079, 0.539, -0.488], [0.120, 0.328, -0.422], 0.081, 0.059, 0.78, 0.093),
    (Hind(2), [0.129, 0.299, -0.359], [0.127, 0.191, -0.426], 0.088, 0.072, 0.90, 0.076),
    (Hind(2), [0.127, 0.191, -0.426], [0.124, 0.083, -0.480], 0.072, 0.064, 0.96, 0.017),
];

/// The brown bear's head, a little narrower, with a low brain case that runs
/// far back to the ears.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 0.00100,
    tip: [21.0, 47.4],
    nose: [0.440, 1.185],
    lean: 0.42,
    rows: &[
    (Mid(HEAD), [0.0, -370.0, 40.0], [0.0, -225.0, 64.0], 56.0, 50.0, 1.25, 30.0),
    (Mid(HEAD), [0.0, -225.0, 66.0], [0.0, -152.0, 72.0], 49.0, 35.0, 1.30, 26.0),
    (Side(HEAD), [40.0, -205.0, 72.0], [60.0, -330.0, 50.0], 32.0, 44.0, 1.0, 30.0),
    (Side(HEAD), [32.0, -146.0, 94.0], [50.0, -178.0, 90.0], 13.0, 15.0, 1.0, 20.0),
    (Mid(HEAD), [0.0, -138.2, 81.5], [0.0, -25.5, 51.7], 26.6, 20.6, 1.35, 22.3),
    (Mid(HEAD), [0.0, -140.9, 41.3], [0.0, -31.5, 29.2], 37.7, 29.1, 1.15, 18.9),
    (Side(HEAD), [19.6, -15.6, 16.0], [28.9, -75.4, 10.4], 20.6, 23.1, 1.0, 18.9),
    (Side(HEAD), [24.0, -22.0, 2.0], [30.0, -44.0, 8.0], 18.0, 20.0, 1.0, 14.0),
    (Side(HEAD), [28.9, -75.4, 10.4], [39.9, -148.4, 12.7], 23.1, 25.7, 1.0, 17.1),
    (Mid(HEAD), [0.0, -27.0, -29.0], [0.0, -115.0, -36.0], 24.0, 33.0, 1.30, 9.0),
    (Side(HEAD), [24.0, -100.0, -34.0], [46.0, -235.0, -36.0], 27.0, 38.0, 1.0, 28.0),
    (Side(HEAD), [56.0, -138.0, 50.0], [80.0, -190.0, 38.0], 16.0, 22.0, 1.0, 26.0),
    (Side(HEAD), [80.0, -190.0, 38.0], [78.0, -270.0, 26.0], 23.0, 26.0, 1.0, 26.0),
    (Side(HEAD), [60.0, -180.0, 2.0], [64.0, -265.0, -10.0], 36.0, 42.0, 1.0, 32.0),
    // What the ear stands on.
    (Side(HEAD), [62.0, -315.0, 70.0], [84.0, -350.0, 84.0], 34.0, 24.0, 1.0, 26.0),
    (Mid(HEAD), [0.0, -150.0, -36.0], [0.0, -330.0, -40.0], 34.0, 64.0, 1.30, 30.0),
    (Mid(HEAD), [0.0, -16.8, 50.3], [0.0, 2.1, 48.4], 23.1, 18.0, 1.60, 12.0),
    (Mid(HEAD), [0.0, -14.6, 34.9], [0.0, -0.8, 33.8], 18.9, 16.3, 1.40, 10.3),
    ],
};

/// The same head in the measure its colours were laid out in.
pub(crate) const PAINT: Skull = Skull {
    big: SKULL.big * 0.857,
    tip: bear::PAINT.tip,
    nose: SKULL.nose,
    lean: SKULL.lean - 0.0377,
    rows: &[],
};

impl Plan {
    /// A grown female polar bear.
    pub fn polar_bear(seed: u64) -> Self {
        let paw = |claw: f32, wide: f32| Paw { toes: 5, wide, toe: 0.020, claw };
        Self::pawed(
            seed,
            Sheet {
                name: "polar bear",
                coat: Wild::PolarBear,
                sight: AnimalEye::Bear,
                spine: [
                    [0.0, 0.765, -0.330],
                    [0.0, 0.765, 0.020],
                    [0.0, 0.700, 0.460],
                    [0.0, 0.665, 0.620],
                    [0.0, 0.650, 0.800],
                    [0.0, 0.420, 1.205],
                ],
                rump: [0.0, 0.700, -0.550],
                ear: [SKULL.at([88.0, -352.0, 78.0]), SKULL.at([130.0, -372.0, 124.0])],
                ear_cup: [0.62, 0.75],
                tail: [[0.0, 0.655, -0.560], [0.0, 0.550, -0.610]],
                fore: [
                    [0.062, 0.800, 0.360],
                    [0.115, 0.615, 0.505],
                    [0.140, 0.365, 0.345],
                    [0.130, 0.112, 0.400],
                    [0.125, 0.038, 0.460],
                    [0.125, 0.0, 0.540],
                ],
                hind: [
                    [0.092, 0.600, -0.430],
                    [0.137, 0.280, -0.335],
                    [0.125, 0.079, -0.475],
                    [0.125, 0.030, -0.355],
                    [0.128, 0.0, -0.275],
                ],
                sole: true,
                // Claws of 5 to 7 cm along the curve (DeMaster and Stirling 1981).
                paws: [paw(0.042, 0.170), paw(0.030, 0.150)],
                flesh: FLESH,
                head: SKULL.head(),
                mask: None,
                cuts: Vec::new(),
                mouth: SKULL.at([0.0, -9.4, -11.2]),
                nostril: (SKULL.at([15.4, 16.8, 44.7]), 0.0107),
                lips: ([SKULL.at([0.0, -23.3, -5.7]), SKULL.at([0.0, -75.9, -21.4])], 0.0019),
                eye: SKULL.at([49.0, -146.8, 84.0]),
                eye_radius: 0.0108,
                gaze: [0.54, 0.04, 0.84],
                mass: 196.0 / (SIZE * SIZE * SIZE),
                lean: 0.25,
                ribs: 14,
                whiskers: (SKULL.at([0.0, -41.4, 19.4]), 0.035),
                easy: [0.16, 0.05, -0.05],
                graze: [1.00, 0.63, -0.65],
                bow: 1.5,
                flag: 0.0,
                gaits: bear::gaits(),
                size: SIZE,
                dog: None,
            },
        )
    }
}

/// Preserve the brown bear nose, guard lengths outside the saddle
/// and roughness, with dark skin visible beneath shorter facial fur.
pub(crate) fn coat(p: &Place, tint: f32, mut tuft: Spot) -> Spot {
    if tuft.hair <= 0.0 { return tuft; }
    let ivory = vec3(0.79, 0.77, 0.71);
    let warm = vec3(0.66, 0.575, 0.436);
    let low = smooth(0.74, 0.32, p.q.y + 0.055 * p.w);
    let mut c = ivory.lerp(warm, 0.06 + 0.19 * tint + 0.28 * low) * (1.0 + 0.45 * p.mottle);
    if p.on == bone::HEAD {
        let m = PAINT.mm(p.q);
        let eye = vec3(m.x.abs(), m.y, m.z).distance(vec3(62.0, 104.0, -160.0));
        let rim = smooth(30.0, 14.0, eye + 4.0 * p.w);
        let nose = (m.x.abs() / 41.0).powf(2.6) + ((m.y - 50.0).abs() / 31.0).powf(2.6);
        let lip = smooth(5.0, -18.0, m.y + 3.0 * p.w) * smooth(-139.0, -75.0, m.z);
        let smoke = smooth(3.5, 0.9, nose + 0.32 * p.w) * smooth(-86.0, -15.0, m.z);
        c = c.lerp(Vec3::splat(0.017), (0.86 * smoke).max(0.93 * rim).max(0.56 * lip));
    }
    // Shorter all over than the grizzly's, and it has no ruff.
    tuft.hair *= match p.on {
        bone::HEAD => 0.80,
        bone::TAIL => 0.35,
        bone::NAPE | bone::NECK => 0.42,
        // It hangs under the belly and behind the arms and thighs.
        _ => 0.62 + 0.55 * smooth(0.62, 0.44, p.q.y) * smooth(0.14, 0.34, p.q.y),
    };
    tuft.colour = c;
    tuft
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Intent, Walker, zoo};

    /// Length of the outline of the skin where a plane across her cuts it.
    fn girth(plan: &Plan, z: f32, mid: f32, only: f32) -> f32 {
        let n = 240;
        let at = |i: usize| {
            let (s, c) = (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos();
            let mut r = 0.02;
            while r < only && plan.outside(vec3(r * s, mid + r * c, z)) < 0.0 {
                r += 0.001;
            }
            vec3(r * s, r * c, 0.0)
        };
        (0..n).map(|i| at(i).distance(at(i + 1))).sum()
    }

    #[test]
    fn she_has_the_measures_of_a_wild_one() {
        let plan = Plan::polar_bear(3);
        let k = plan.skin.size / SIZE;
        let bare = plan.grow(0.012);
        // Caught bears lie stretched out, so along the spine.
        let nose = bare.vertices.iter().map(|v| v.pos).max_by(|a, b| a.z.total_cmp(&b.z)).unwrap();
        let spine = [bone::PELVIS, bone::LOIN, bone::CHEST, bone::NECK, bone::NAPE, bone::HEAD];
        let mut way = vec![plan.bones[bone::TAIL].head];
        way.extend(spine.map(|b| plan.bones[b].head));
        way.push(nose);
        println!("{:?}", way.iter().map(|p| *p / k).collect::<Vec<_>>());
        let long = way.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>() / k;
        println!("long {long}, girth {}", girth(&plan, 0.12 * k, 0.6 * k, 0.4 * k) / k);
        assert!((1.855..2.065).contains(&long), "{long} m from nose to tail");
        let round = girth(&plan, 0.12 * k, 0.6 * k, 0.4 * k) / k;
        assert!((1.07..1.34).contains(&round), "{round} m round the chest");
        assert_eq!(zoo::called("polar-bear").unwrap().latin, "Ursus maritimus");
        assert_eq!(zoo::called("bear").unwrap().latin, "Ursus arctos");
    }

    #[test]
    fn the_coat_and_internal_layers_follow_the_same_walking_frame() {
        let plan = Plan::polar_bear(3);
        let bare = plan.grow(0.021);
        let coat = bare.furred(1200);
        let skeleton = plan.skeleton(0.017);
        let inside = plan.innards(0.017);
        let muscles = plan.muscles();
        assert!(coat.vertices.len() > bare.vertices.len());
        assert!(bare.vertices.iter().any(|v| v.hair > 0.05 && v.colour.x > 0.5));
        for name in ["heart", "liver", "left kidney", "right kidney"] {
            assert!(inside.organs.iter().any(|o| o.name == name && o.litres > 0.0));
        }
        assert!(!inside.organs.iter().any(|o| o.name == "caecum"));
        assert!(!muscles.is_empty());
        let mut walker = Walker::new(&plan, Vec3::ZERO, 0.0);
        for i in 0..360 {
            walker.step(1.0 / 120.0, &Intent::go(1.1), |_| 0.0);
            if i % 90 != 0 { continue; }
            let pose = walker.pose();
            for body in [&coat, &skeleton, &inside.body] {
                assert_eq!(body.rest.len(), pose.joints.len());
                assert!(!body.indices.is_empty());
                assert!(body.posed(&pose).iter().all(|(p, n, _)| p.is_finite() && n.is_finite()));
            }
            for muscle in &muscles {
                let state = muscle.state(&bare.rest, &pose);
                assert!(state.thickness.is_finite() && state.thickness > 0.0);
            }
        }
    }
}
