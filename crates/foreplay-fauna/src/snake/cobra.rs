//! The spectacled cobra of India: its long ribs behind the head swing out and
//! stretch the skin to a hood with a pair of eyes drawn on it. Measured on
//! photographs of living ones.

use super::head::{BROW, Hole, JAW, LIP, NOSE, Skull, side, top};
use super::rattler::{hue, line};
use super::{Part, Place, Plan};
use crate::coat::smooth;
use crate::decapod::{Look, cloud, dots};
use bevy_math::{Vec2, vec2, vec3};
use foreplay_eyes::AnimalEye;

pub static COBRA: Plan = Plan {
    name: "cobra",
    long: 1300.0,
    vent: 0.835,
    girth: &[
        [0.0, 8.0, 6.4, 7.0],
        [0.032, 8.2, 6.6, 7.2],
        [0.10, 9.6, 8.4, 7.2],
        [0.18, 12.6, 11.6, 9.0],
        [0.32, 15.6, 14.6, 11.0],
        [0.52, 16.2, 15.4, 11.4],
        [0.70, 13.6, 13.0, 10.0],
        [0.835, 8.8, 8.8, 7.2],
        [0.93, 4.6, 4.8, 4.2],
        [1.0, 0.8, 0.9, 0.8],
    ],
    rows: 23,
    plates: [188, 60],
    leaf: [1.40, 1.14, 0.16, 0.0],
    hood: [38.0, 156.0, 21.0, 2.6],
    skull: Skull {
        long: 36.0,
        cuts: &[
            [
                0.000, 0.080, 0.080, 0.060, 0.105, 0.010, 0.085, -0.060, 0.060, -0.080, -0.085,
            ],
            [
                0.050, 0.115, 0.105, 0.092, 0.130, 0.015, 0.120, -0.080, 0.085, -0.110, -0.115,
            ],
            [
                0.140, 0.150, 0.130, 0.126, 0.160, 0.025, 0.152, -0.100, 0.110, -0.135, -0.150,
            ],
            [
                0.250, 0.172, 0.150, 0.146, 0.182, 0.030, 0.178, -0.110, 0.130, -0.150, -0.175,
            ],
            [
                0.380, 0.182, 0.162, 0.156, 0.200, 0.025, 0.200, -0.118, 0.148, -0.160, -0.195,
            ],
            [
                0.550, 0.188, 0.170, 0.158, 0.228, 0.010, 0.228, -0.120, 0.165, -0.168, -0.205,
            ],
            [
                0.720, 0.190, 0.178, 0.156, 0.250, -0.005, 0.246, -0.112, 0.175, -0.165, -0.205,
            ],
            [
                0.880, 0.188, 0.178, 0.152, 0.255, -0.010, 0.244, -0.095, 0.175, -0.155, -0.200,
            ],
            [
                1.020, 0.185, 0.170, 0.150, 0.240, -0.010, 0.225, -0.090, 0.165, -0.150, -0.198,
            ],
            [
                1.160, 0.182, 0.165, 0.148, 0.228, -0.010, 0.210, -0.090, 0.155, -0.150, -0.198,
            ],
        ],
        tip: [0.075, 0.005],
        eye: [0.385, 0.084, 0.056],
        gaze: [0.26, 0.10],
        ledge: [0.046, 0.014],
        holes: &[Hole {
            at: [0.092, 0.040],
            size: [0.018, 0.030],
            deep: 0.036,
            lean: 0.2,
        }],
        shields: &[
            side([0.002, 0.045], [0.002, -0.040], 0.030).of(NOSE, 0.0),
            side([0.060, 0.060], [0.064, 0.000], 0.020).of(NOSE, 0.0),
            side([0.128, 0.064], [0.134, 0.000], 0.022).of(NOSE, 0.0),
            side([0.215, 0.090], [0.270, 0.060], 0.026),
            side([0.300, 0.020], [0.316, 0.010], 0.018),
            side([0.478, 0.120], [0.486, 0.105], 0.016),
            side([0.488, 0.060], [0.490, 0.046], 0.017),
            side([0.470, 0.000], [0.480, -0.010], 0.016),
            top([0.074, 0.040], [0.118, 0.044], 0.036),
            top([0.186, 0.058], [0.236, 0.062], 0.046),
            top([0.300, 0.142], [0.462, 0.158], 0.026).of(BROW, 0.003),
            top([0.320, 0.0], [0.460, 0.0], 0.056),
            top([0.560, 0.066], [0.800, 0.080], 0.072),
            side([0.590, 0.050], [0.690, 0.050], 0.044),
            side([0.590, -0.030], [0.650, -0.040], 0.026),
            side([0.800, 0.070], [0.880, 0.070], 0.046),
            side([0.800, -0.030], [0.880, -0.030], 0.044),
        ],
        lips: [7, 8],
        tall: 0.32,
        small: [0.095, 0.095, 0.095, 0.085],
        rough: [0.09, 0.0],
        corner: 0.72,
        hinge: [0.88, -0.060],
        fang: 0.075,
        tongue: vec3(0.55, 0.026, -0.30),
    },
    paint,
    eye: AnimalEye::Cobra,
    rattle: (0, [1.0; 3]),
};

/// The spectacles, across and along the hood in millimetres: how much of the
/// black of its rings, and of the pale that lies about them.
fn spectacles(q: Vec2) -> (f32, f32) {
    let x = q.x.abs();
    let c = vec2(x - 9.2, q.y - 92.0);
    // Each eye leans in towards the bridge behind.
    let r = vec2(c.x + 0.16 * c.y, c.y * 0.62).length();
    let eye = smooth(4.4, 3.7, r);
    let ring = smooth(6.0, 6.6, r) * smooth(8.6, 8.0, r) * smooth(12.5, 8.0, c.y);
    // The bow that joins them.
    let bow =
        line([x, q.y], [13.6, 101.0], [6.2, 114.0]).min(line([x, q.y], [6.2, 114.0], [0.0, 118.0]));
    let bridge = smooth(1.7, 1.1, bow);
    let black = eye.max(ring).max(bridge);
    let pale = smooth(10.8, 9.4, r).max(smooth(4.0, 2.8, bow));
    (black, pale * (1.0 - black))
}

fn paint(a: &Place) -> Look {
    let p = a.p;
    let fine = cloud(p * 3.0);
    let mid = cloud(p * 0.8);
    let brown = hue(0.120, 0.070, 0.032);
    let gold = hue(0.330, 0.220, 0.105);
    let dark = hue(0.030, 0.018, 0.013);
    let cream = hue(0.640, 0.540, 0.360);
    let (d, k) = dots(p * 4.0);
    let speck = smooth(0.46, 0.15, d) * smooth(0.5, 0.75, k);
    match a.part {
        Part::Leaf | Part::Plate | Part::Skin => {
            let v = a.v.abs();
            let s = -p.z;
            let hood = smooth(36.0, 60.0, s) * smooth(170.0, 130.0, s);
            let back = v < 0.25;
            let mut c = brown.over(gold, 0.20 + 0.25 * a.own + 0.15 * mid);
            // Faint bands of lighter scales down the back.
            let band = (a.t * 26.0 + 0.4 * (a.own - 0.5)).rem_euclid(1.0);
            c = c.over(gold, 0.45 * smooth(0.80, 0.86, band) * (1.0 - hood));
            // Behind the hood it is dark.
            let nape = smooth(116.0, 140.0, s + 9.0 * (a.own - 0.5)) * smooth(196.0, 170.0, s);
            c = c.over(dark, 0.72 * nape);
            let (black, pale) = if back {
                spectacles(vec2(p.x, s))
            } else {
                (0.0, 0.0)
            };
            if a.part == Part::Plate {
                let mut u = cream.over(gold, 0.18 + 0.2 * mid.max(0.0));
                // Broad smoky bands across the throat.
                let smoke = smooth(98.0, 104.0, s) * smooth(150.0, 142.0, s);
                u = u.over(hue(0.110, 0.085, 0.090), 0.75 * smoke);
                let far = smooth(170.0, 300.0, s);
                u = u.over(hue(0.360, 0.270, 0.170), 0.5 * far);
                u.colour *= 1.0 - 0.18 * smooth(0.85, 1.0, a.on.y);
                u.rough = 0.26;
                return u;
            }
            if a.part == Part::Skin {
                // Stretched between the scales of the hood it is pale.
                let mut u = brown.over(cream, 0.50 * hood * (1.0 - 0.8 * nape));
                if back {
                    u = u.over(dark, black).over(cream, 0.8 * pale);
                }
                u.rough = 0.6;
                return u;
            }
            c = c.over(dark, black).over(cream, 0.85 * pale);
            if !back {
                // Under the hood: pale by the throat, a black spot each side.
                let x = p.x.abs();
                c = c.over(
                    cream,
                    0.70 * hood * smooth(23.0, 13.0, x) * smooth(120.0, 90.0, s),
                );
                let spot = vec2((x - 16.5) / 4.6, (s - 76.0) / 6.4).length();
                c = c.over(dark, 0.95 * smooth(1.15, 0.85, spot + 0.3 * (a.own - 0.5)));
            }
            c.colour *= 1.0 + 0.10 * mid + 0.10 * fine;
            // Each scale is lighter at its rim and dark at its root.
            let rim = smooth(0.70, 0.98, a.on.y).max(smooth(0.70, 0.98, a.on.x.abs()));
            c = c.over(gold, 0.38 * rim * (1.0 - black) * (1.0 - 0.6 * nape));
            c.colour *= 1.0 - 0.45 * smooth(0.40, 0.10, a.on.y);
            c.lift = 0.005 * fine;
            c.rough = 0.30;
            c
        }
        Part::Crown | Part::Shield => {
            let (far, y) = (-p.z / 36.0, p.y / 36.0);
            let mut c = brown.over(gold, 0.30 + 0.30 * a.own + 0.15 * mid);
            // Dark brown on the crown, horn on the cheeks.
            c = c.over(
                hue(0.080, 0.045, 0.026),
                0.60 * smooth(0.09, 0.16, y + 0.02 * mid),
            );
            c = c.over(gold, 0.45 * smooth(0.10, -0.06, y));
            c = c.over(cream, 0.60 * smooth(-0.06, -0.15, y + 0.03 * mid));
            // A dark drop under the eye.
            let drop = line([far, y], [0.400, 0.050], [0.440, -0.090]);
            c = c.over(
                dark,
                0.45 * smooth(0.034, 0.012, drop) * smooth(0.09, 0.05, y),
            );
            if a.part == Part::Shield && (a.nth == LIP || a.nth == JAW) {
                c = c.over(brown, 0.40 * smooth(0.30, 0.05, a.on.y));
            }
            c = c.over(dark, 0.18 * speck);
            c.colour *= (1.0 + 0.10 * fine) * (0.45 + 0.55 * smooth(0.0, 0.35, a.on.y));
            c.lift = 0.004 * fine;
            c.rough = 0.24;
            c
        }
        Part::Mouth => Look {
            rough: 0.20,
            clear: 0.25,
            ..hue(0.70, 0.44, 0.40)
        },
        Part::Tooth => hue(0.80, 0.74, 0.60),
        Part::Tongue | Part::Rattle => Look {
            rough: 0.22,
            ..hue(0.060, 0.035, 0.050)
        },
    }
}
