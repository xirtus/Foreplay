//! The llama, a camel of the Andes: 1.1 m at the shoulder under its wool.
//!
//! The outline is read off a photograph from the side (iNaturalist 420498582,
//! CC0) at that height, less the wool on it. Legs above the feet and skull are
//! scaled from the gazelle. Each foot bears two padded toes with short nails.
//! How wide it is and how thick the wool lies are guesses.

use crate::coat::{Spot, noise, smooth};
use crate::paws::On::{Fore, Hind, Mid, Side};
use crate::paws::{Row, Skull};
use crate::plan::{Flesh, Plan, bone::*, dice};
use crate::stock::{Hoof, Muzzle, Sheet, gaits};
use crate::stock_coat::{Coat, Kind};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

/// Millimetres: out, ahead of the front teeth, up from their line.
#[rustfmt::skip]
const HEAD_ROWS: &[Row] = &[
    // A small soft muzzle.
    (Mid(HEAD), [0.0, -30.4, 29.0], [0.0, -13.7, 27.6], 23.2, 18.6, 1.18, 9.3),
    (Side(HEAD), [17.8, -30.4, 33.4], [16.2, -13.7, 30.4], 14.0, 11.6, 1.00, 9.3),
    (Side(HEAD), [14.6, -45.6, 14.5], [11.3, -16.7, 13.0], 17.1, 13.2, 1.00, 10.8),
    // Lower lip and chin.
    (Mid(HEAD), [0.0, -54.7, -7.2], [0.0, -24.3, -8.7], 19.4, 14.7, 1.12, 9.3),
    // The bridge, straight, and the jaw under it.
    (Mid(HEAD), [0.0, -33.4, 29.0], [0.0, -170.2, 58.0], 24.8, 43.4, 0.96, 15.5),
    (Mid(HEAD), [0.0, -45.6, 1.4], [0.0, -185.4, -17.4], 23.2, 41.1, 0.84, 15.5),
    // The skull, and behind the horns down to the neck.
    (Mid(HEAD), [0.0, -167.2, 58.0], [0.0, -261.4, 75.4], 45.0, 51.1, 1.16, 18.6),
    (Mid(HEAD), [0.0, -261.4, 75.4], [0.0, -313.1, 66.7], 51.1, 45.0, 1.10, 21.7),
    // Over the eye, and the cheekbone from under it to the ear.
    (Side(HEAD), [38.9, -161.1, 84.1], [48.6, -221.9, 95.7], 15.5, 17.1, 1.00, 15.5),
    (Side(HEAD), [27.5, -100.3, 39.1], [51.8, -191.5, 52.2], 14.0, 15.5, 1.00, 21.7),
    // The gland before the eye swells under the skin.
    (Side(HEAD), [30.0, -121.6, 50.8], [37.3, -150.5, 56.5], 14.0, 16.3, 1.00, 10.8),
    (Side(HEAD), [51.8, -191.5, 52.2], [53.5, -258.4, 60.9], 15.5, 17.1, 1.00, 18.6),
    // The jaw to its corner.
    (Side(HEAD), [22.7, -170.2, -5.8], [29.2, -243.2, -1.4], 35.6, 41.9, 0.78, 21.7),
    // Root of the ear.
    (Side(HEAD), [48.6, -270.6, 84.1], [66.4, -276.6, 98.6], 20.2, 15.5, 1.00, 18.6),
    // A deep cheek.
    (Side(HEAD), [20.0, -170.0, 8.0], [30.0, -250.0, 20.0], 28.0, 38.0, 0.90, 22.0),
];

/// Metres: out, up, ahead.
#[rustfmt::skip]
const TRUNK: &[Row] = &[
    (Mid(CHEST), [0.0, 0.795, 0.400], [0.0, 0.800, 0.150], 0.205, 0.225, 0.72, 0.05),
    (Mid(LOIN), [0.0, 0.800, 0.150], [0.0, 0.815, -0.100], 0.225, 0.215, 0.80, 0.04),
    (Mid(LOIN), [0.0, 0.815, -0.100], [0.0, 0.850, -0.260], 0.215, 0.185, 0.82, 0.04),
    (Mid(PELVIS), [0.0, 0.850, -0.260], [0.0, 0.850, -0.400], 0.185, 0.155, 0.88, 0.04),
    (Mid(PELVIS), [0.0, 0.850, -0.400], [0.0, 0.830, -0.480], 0.155, 0.105, 0.94, 0.04),
    // A straight back.
    (Mid(CHEST), [0.0, 0.960, 0.420], [0.0, 0.985, 0.150], 0.070, 0.065, 0.80, 0.07),
    (Mid(LOIN), [0.0, 0.985, 0.150], [0.0, 0.990, -0.160], 0.065, 0.065, 1.10, 0.07),
    (Mid(PELVIS), [0.0, 0.990, -0.160], [0.0, 0.940, -0.430], 0.070, 0.055, 1.25, 0.06),
    // Breast.
    (Mid(CHEST), [0.0, 0.800, 0.480], [0.0, 0.680, 0.400], 0.115, 0.090, 0.85, 0.06),
    // The long neck, straight up.
    (Mid(CHEST), [0.0, 0.870, 0.430], [0.0, 0.990, 0.560], 0.170, 0.120, 0.66, 0.08),
    (Mid(NECK), [0.0, 0.990, 0.560], [0.0, 1.210, 0.655], 0.115, 0.080, 0.78, 0.05),
    (Mid(NAPE), [0.0, 1.210, 0.655], [0.0, 1.440, 0.730], 0.080, 0.068, 0.84, 0.04),
    // The tail, carried a little off the rump.
    (Mid(TAIL), [0.0, 0.930, -0.520], [0.0, 0.760, -0.590], 0.026, 0.016, 1.10, 0.02),
    // Shoulder, arm, rump and thigh, and the tendons of the shanks.
    (Fore(0), [0.061, 0.907, 0.240], [0.102, 0.713, 0.337], 0.102, 0.094, 0.48, 0.045),
    (Fore(0), [0.085, 0.806, 0.209], [0.105, 0.651, 0.266], 0.094, 0.081, 0.50, 0.045),
    (Fore(1), [0.119, 0.698, 0.342], [0.122, 0.586, 0.285], 0.080, 0.065, 0.73, 0.045),
    (Hind(1), [0.078, 0.938, -0.228], [0.119, 0.744, -0.207], 0.148, 0.109, 0.55, 0.045),
    (Hind(1), [0.078, 0.914, -0.307], [0.109, 0.620, -0.289], 0.123, 0.084, 0.62, 0.045),
    (Hind(2), [0.112, 0.535, -0.333], [0.107, 0.431, -0.380], 0.018, 0.015, 0.84, 0.021),
    (Hind(3), [0.107, 0.425, -0.379], [0.105, 0.326, -0.362], 0.021, 0.016, 0.89, 0.015),
    (Fore(3), [0.111, 0.267, 0.263], [0.107, 0.121, 0.263], 0.013, 0.015, 0.84, 0.009),
    (Hind(3), [0.105, 0.310, -0.360], [0.105, 0.130, -0.342], 0.013, 0.015, 0.84, 0.009),
];

#[rustfmt::skip]
const FORELEG: [[f32; 5]; 11] = [
    [0.126, 0.597, 0.266, 0.0774, 0.680],
    [0.124, 0.519, 0.269, 0.0551, 0.780],
    [0.119, 0.442, 0.275, 0.0415, 0.840],
    [0.114, 0.349, 0.280, 0.0338, 0.920],
    [0.112, 0.302, 0.281, 0.0333, 0.940],
    [0.111, 0.248, 0.276, 0.0230, 0.960],
    [0.109, 0.178, 0.274, 0.0209, 1.000],
    [0.107, 0.132, 0.273, 0.0234, 1.040],
    [0.107, 0.099, 0.272, 0.0279, 1.060],
    [0.107, 0.074, 0.282, 0.0243, 1.100],
    [0.107, 0.056, 0.290, 0.0252, 1.150],
];

#[rustfmt::skip]
const HINDLEG: [[f32; 5]; 11] = [
    [0.131, 0.628, -0.196, 0.0862, 0.580],
    [0.124, 0.550, -0.259, 0.0704, 0.600],
    [0.117, 0.488, -0.317, 0.0488, 0.700],
    [0.111, 0.431, -0.357, 0.0366, 0.780],
    [0.107, 0.380, -0.362, 0.0323, 0.800],
    [0.105, 0.310, -0.353, 0.0230, 0.900],
    [0.105, 0.225, -0.342, 0.0209, 0.960],
    [0.105, 0.152, -0.335, 0.0238, 1.020],
    [0.105, 0.109, -0.332, 0.0279, 1.040],
    [0.105, 0.079, -0.319, 0.0243, 1.100],
    [0.105, 0.057, -0.309, 0.0252, 1.150],
];

/// Galotta, Nuevo Freire & Galotta (1983), Las almohadillas digitales de la
/// llama, figs. 1–5 and 7, reprinted in Excerta Anatomica Camelidae §6.2,
/// pp. 48–50. Mean length and maximum width of ONE pad, fore then hind.
/// Nail height, spacing, thickness and splay are estimates from the plates.
/// The existing individual scale applies to the nominal measurements.
#[rustfmt::skip]
const PADS: [Hoof; 2] = [
    Hoof { half: 0.0165, long: 0.090, high: 0.027, apart: 0.034, dew: [0.0; 3] },
    Hoof { half: 0.0125, long: 0.085, high: 0.025, apart: 0.029, dew: [0.0; 3] },
];

/// The second and third phalanges lie over the pad, with the nail confined
/// to the distal tip (doi:10.1002/9781119860792.ch46). The forefoot has a
/// longer interdigital fold and a shallower groove than the hindfoot.
pub(crate) fn digits(toe: Vec3, foot: Hoof) -> Vec<Flesh> {
    let r = foot.half;
    let long = foot.long;
    let mut all = Vec::new();
    let mut put = |a, b, ra, rb, wide, soft| {
        all.push(Flesh { bone: 0, a, b, ra, rb, wide, soft, flush: false });
    };
    for side in [-1.0, 1.0] {
        let p = |x: f32, y: f32, back: f32| toe + vec3(side * x, y, -back);
        let x = foot.apart * 0.5;
        // Rounded fibroelastic heel, then a tapering pad under each digit.
        // The stock ground cut flattens the contact patch.
        let heel = p(x - 0.001, r - 0.004, long - r);
        let middle = p(x, r - 0.004, long * 0.52);
        let ball = p(x + 0.002, 0.008, long * 0.245);
        let apex = p(x + 0.003, 0.0035, 0.0045);
        put(heel, middle, r, r, 1.0, 0.005);
        put(middle, ball, r, 0.011, 1.0, -0.005);
        put(ball, apex, 0.011, 0.005, 1.0, -0.003);
        // The pastern splits into two digits under short hair. The nail
        // rides over the acute pad apex instead of encasing the heel.
        let knuckle = p(x * 0.82, 0.031, long * 0.57);
        let crown = p(x + 0.001, foot.high - 0.010, long * 0.275);
        put(p(0.009, 0.056, 0.042), knuckle, 0.018, 0.016, 0.91, 0.011);
        put(knuckle, crown, 0.016, 0.011, 0.92, -0.006);
        put(crown, p(x + 0.003, 0.008, 0.004), 0.011, 0.005, 0.93, 0.002);
    }
    let fold = if toe.z > 0.0 { 0.036 } else { 0.052 };
    let heel = toe + vec3(0.0, 0.022, -0.069);
    put(heel, toe + vec3(0.0, 0.021, -fold), 0.014, 0.010, 1.05, 0.007);
    all
}

/// Hair, pad and nail meet on the same skin, in the same unscaled frame.
/// Reference: Merck Veterinary Manual, Nail trimming, llama (Johnson).
pub(crate) fn slipper(q: Vec3, n: Vec3, toe: Vec3, seed: u64, coat: Vec3) -> Spot {
    let foot = PADS[usize::from(toe.z < 0.0)];
    let d = q - toe;
    let back = -d.z;
    let along = back / foot.long;
    let lateral = (d.x.abs() - 0.5 * foot.apart - 0.002).abs();
    let worn = noise(q * vec3(450.0, 390.0, 320.0), seed + 91);
    let ridge = noise(q * vec3(540.0, 120.0, 86.0), seed + 92);
    // The rough hairless sole turns up around the heel. The dark nail
    // wraps around a narrow pad tip and ends below the coronary band.
    let heel = smooth(0.66, 0.90, along);
    let pad = smooth(0.014, 0.009, d.y - 0.010 * heel - 0.002 * worn);
    let border = along + 0.046 * ridge + 0.15 * (lateral / foot.half).powi(2);
    let nail = smooth(0.34, 0.25, border)
        * smooth(foot.high + 0.002, foot.high - 0.003, d.y)
        * smooth(-0.85, -0.28, n.y);
    let bare = pad.max(nail);
    let sole = vec3(0.037, 0.029, 0.024) * (1.0 + 0.45 * worn);
    let horn = vec3(0.021, 0.016, 0.014) * (1.0 + 0.43 * ridge + 0.25 * worn);
    Spot {
        colour: coat.lerp(sole.lerp(horn, nail), bare),
        rough: 0.72 + 0.14 * pad - 0.37 * nail,
        hair: (0.002 + 0.009 * smooth(0.018, 0.065, d.y)) * (1.0 - bare),
    }
}

impl Plan {
    /// A grown llama in a coat of a year.
    pub fn llama(seed: u64) -> Self {
        let skull = Skull {
            rows: HEAD_ROWS,
            big: 0.00100,
            tip: [14.0, 37.0],
            nose: [1.390, 1.045],
            lean: 0.12,
        };
        let sheet = Sheet {
            name: "llama",
            sight: AnimalEye::Elk,
            coat: Coat {
                kind: Kind::Llama,
                bull: true,
                poll: [-288.8, 107.3],
                nose: [0.0, 36.2],
            },
            spine: [[0.000, 0.940, -0.220], [0.000, 0.950, 0.090], [0.000, 0.850, 0.440], [0.000, 1.170, 0.620]],
            rump: [0.000, 0.920, -0.450],
            tail: [[0.000, 0.930, -0.510], [0.000, 0.750, -0.600]],
            fore: [[0.051, 1.000, 0.209], [0.122, 0.745, 0.385], [0.129, 0.595, 0.253], [0.112, 0.318, 0.280], [0.107, 0.102, 0.272], [0.107, 0.000, 0.329]],
            hind: [[0.080, 0.900, -0.265], [0.133, 0.628, -0.175], [0.107, 0.406, -0.367], [0.105, 0.112, -0.332], [0.105, 0.000, -0.275]],
            flesh: TRUNK.to_vec(),
            lines: [FORELEG.to_vec(), HINDLEG.to_vec()],
            joints: [[3.6, 8.0]; 2],
            hooves: PADS,
            poll: [0.0, -288.8, 107.3],
            nose: [0.0, 0.0, 36.2],
            ear: [[44.0, -276.0, 112.0], [74.0, -312.0, 262.0]],
            muzzle: Muzzle::Mirror([
                ([5.5, -7.6, 26.8], 2.6),
                ([13.0, -10.6, 29.7], 3.4),
                ([20.2, -19.8, 36.2], 3.1),
                ([25.1, -31.9, 44.9], 2.1),
            ]),
            lips: ([[0.0, -33.4, 10.2], [0.0, -63.8, 7.2]], [1.4, 3.0, 4.0]),
            eye: [19.4, -190.8, 55.1],
            mouth: [0.0, -15.2, 4.3],
            whiskers: ([0.0, -24.3, 20.3], 0.025),
            horn: Vec::new(),
            ear_cup: [0.155, 1.7],
            eye_radius: 0.019,
            deep: 0.60,
            gaze: [0.90, 0.10, 0.38],
            mass: 130.0,
            lean: 0.35,
            ribs: 12,
            locks: Vec::new(),
            skull,
            easy: [0.04, 0.02, 0.0],
            high: [-0.06, -0.04, 0.06],
            graze: [1.55, 0.85, -1.3],
            bow: 0.9,
            flag: 0.4,
            // It walks and paces like its cousin the camel: both legs of a side
            // nearly together.
            gaits: {
                let mut g = gaits(0.68, 0.92);
                g[0].lands = [0.23, 0.73, 0.0, 0.5];
                g[1].lands = [0.04, 0.54, 0.0, 0.5];
                // Centre the load on each lateral pair instead of the old diagonal trot.
                g[1].bob[2] = 0.0;
                g
            },
            size: 0.91 + 0.08 * dice(seed, 5),
        };
        Self::cloven(seed, sheet)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Intent, Walker};

    #[test]
    fn each_foot_has_two_pads_with_a_short_nail() {
        let plan = Plan::llama(5);
        let size = plan.skin.size;
        for (i, leg) in plan.legs.iter().enumerate() {
            let toe = plan.bones[leg.foot].tail;
            let inside = |x, y, back: f32| {
                let p = toe + size * vec3(x, y, -back);
                plan.outside(p) < 0.0
            };
            let (long, width) = if leg.front { (0.090, 0.033) } else { (0.085, 0.025) };
            let middle = long * 0.52;
            assert!(!inside(0.0, 0.002, middle), "bridged sole on foot {i}");
            for side in [-1.0, 1.0] {
                let x = side * 0.5 * PADS[i / 2].apart;
                let high = 0.5 * width - 0.004;
                assert!(inside(x, 0.002, middle));
                assert!(inside(x, high, long - 0.003));
                assert!(!inside(x, high, long + 0.003));
                assert!(inside(x + side * (0.5 * width - 0.002), high, middle));
                assert!(!inside(x + side * (0.5 * width + 0.002), high, middle));
                assert!(inside(x + side * 0.003, 0.005, 0.004));
                assert!(!inside(x + side * 0.003, 0.005, -0.003));
                let sample = |y, back: f32, n| {
                    let tip = toe / size;
                    slipper(tip + vec3(x, y, -back), n, tip, 5, Vec3::ONE)
                };
                let nail = sample(0.015, 0.014, Vec3::Z);
                let pad = sample(0.0, middle, Vec3::NEG_Y);
                assert_eq!((nail.hair, pad.hair), (0.0, 0.0));
                assert!(nail.rough < pad.rough);
                assert!(sample(0.035, middle, Vec3::X).hair > 0.0);
            }
        }
    }

    #[test]
    fn planted_pads_bear_level_until_the_heel_lifts() {
        let plan = Plan::llama(5);
        for speed in [0.0, 0.9, 2.1, 3.2] {
            let mut walker = Walker::new(&plan, Vec3::ZERO, 0.0);
            let mut contacts = [0; 4];
            let mut peels = false;
            for frame in 0..540 {
                walker.step(1.0 / 120.0, &Intent::go(speed), |_| 0.0);
                if frame < 300 {
                    continue; // Steady walk and pace, after accelerating from rest.
                }
                let pose = walker.pose();
                for (i, leg) in plan.legs.iter().enumerate() {
                    if walker.standing()[i] {
                        contacts[i] += 1;
                        let (q, at) = pose.joints[leg.foot];
                        let b = &plan.bones[leg.foot];
                        let toe = at + q * (b.tail - b.head);
                        let heel = toe - q * Vec3::Z * PADS[i / 2].long * plan.skin.size;
                        assert!(toe.distance(walker.hooves()[i]) < 0.002, "lost toe {i} at {speed}");
                        assert!(heel.y > -0.0001, "buried heel {i} at {speed}");
                        peels |= heel.y > 0.005;
                    }
                }
            }
            assert!(contacts.iter().all(|&count| count > 0));
            assert_eq!(peels, speed > 0.0, "heel lift at {speed}");
        }
    }
}
