//! The red-sided garter snake of the Californian coast: small, slender, with
//! nine great shields on its head. Measured on photographs of living ones.

use super::head::{BROW, Hole, JAW, LIP, NOSE, Skull, side, top};
use super::rattler::{hue, line};
use super::{Part, Place, Plan};
use crate::coat::smooth;
use crate::decapod::{Look, cloud, dots};
use bevy_math::vec3;
use foreplay_eyes::AnimalEye;

pub static GARTER: Plan = Plan {
    name: "garter",
    long: 820.0,
    vent: 0.765,
    girth: &[
        [0.0, 5.0, 5.6, 6.6],
        [0.035, 5.1, 5.9, 7.2],
        [0.10, 6.3, 6.4, 6.6],
        [0.25, 8.3, 7.8, 6.6],
        [0.45, 9.2, 8.6, 6.8],
        [0.65, 8.2, 7.8, 6.2],
        [0.765, 5.8, 5.8, 4.8],
        [0.88, 3.4, 3.5, 3.1],
        [0.97, 1.3, 1.4, 1.3],
        [1.0, 0.3, 0.4, 0.4],
    ],
    rows: 19,
    plates: [158, 82],
    leaf: [1.46, 1.16, 0.20, 0.16],
    hood: [0.0; 4],
    skull: Skull {
        long: 24.0,
        cuts: &[
            [
                0.000, 0.085, 0.060, 0.070, 0.080, 0.020, 0.062, -0.060, 0.045, -0.085, -0.092,
            ],
            [
                0.060, 0.108, 0.085, 0.088, 0.108, 0.020, 0.098, -0.088, 0.070, -0.120, -0.130,
            ],
            [
                0.155, 0.152, 0.110, 0.130, 0.140, 0.030, 0.132, -0.115, 0.095, -0.155, -0.195,
            ],
            [
                0.245, 0.186, 0.132, 0.160, 0.165, 0.035, 0.158, -0.135, 0.115, -0.175, -0.232,
            ],
            [
                0.336, 0.212, 0.150, 0.180, 0.180, 0.045, 0.175, -0.155, 0.130, -0.195, -0.262,
            ],
            [
                0.520, 0.243, 0.160, 0.200, 0.205, 0.045, 0.200, -0.180, 0.150, -0.220, -0.290,
            ],
            [
                0.700, 0.258, 0.165, 0.205, 0.228, 0.030, 0.222, -0.195, 0.165, -0.235, -0.305,
            ],
            [
                0.850, 0.264, 0.165, 0.205, 0.238, 0.020, 0.230, -0.170, 0.170, -0.235, -0.310,
            ],
            [
                1.000, 0.260, 0.160, 0.200, 0.228, 0.015, 0.220, -0.150, 0.165, -0.230, -0.312,
            ],
            [
                1.160, 0.250, 0.155, 0.195, 0.218, 0.010, 0.205, -0.140, 0.155, -0.225, -0.312,
            ],
        ],
        tip: [0.085, 0.010],
        eye: [0.415, 0.038, 0.079],
        gaze: [0.24, 0.10],
        ledge: [0.062, 0.026],
        holes: &[Hole {
            at: [0.100, 0.036],
            size: [0.015, 0.018],
            deep: 0.030,
            lean: 0.2,
        }],
        shields: &[
            side([0.002, 0.055], [0.002, -0.045], 0.020).of(NOSE, 0.0),
            side([0.070, 0.060], [0.074, 0.000], 0.018).of(NOSE, 0.0),
            side([0.132, 0.056], [0.136, 0.004], 0.018).of(NOSE, 0.0),
            side([0.206, 0.030], [0.244, 0.020], 0.022),
            side([0.312, 0.085], [0.312, -0.020], 0.014),
            side([0.514, 0.108], [0.520, 0.088], 0.016),
            side([0.532, 0.045], [0.534, 0.030], 0.017),
            side([0.522, -0.015], [0.526, -0.025], 0.016),
            top([0.066, 0.034], [0.112, 0.038], 0.030),
            top([0.186, 0.055], [0.240, 0.060], 0.046),
            top([0.320, 0.138], [0.510, 0.150], 0.028).of(BROW, 0.0025),
            top([0.320, 0.0], [0.530, 0.0], 0.058),
            top([0.640, 0.066], [0.900, 0.090], 0.070),
            side([0.620, 0.080], [0.730, 0.085], 0.046),
            side([0.840, 0.110], [0.920, 0.110], 0.044),
            side([0.840, 0.010], [0.910, 0.010], 0.044),
        ],
        lips: [7, 10],
        tall: 0.66,
        small: [0.090, 0.090, 0.095, 0.085],
        rough: [0.10, 0.0],
        corner: 0.80,
        hinge: [0.95, -0.090],
        fang: 0.0,
        tongue: vec3(0.62, 0.030, -0.30),
    },
    paint,
    eye: AnimalEye::Garter,
    rattle: (0, [1.0; 3]),
};

fn paint(a: &Place) -> Look {
    let p = a.p;
    let fine = cloud(p * 4.2);
    let mid = cloud(p * 1.1);
    let night = hue(0.017, 0.015, 0.016);
    let red = hue(0.225, 0.043, 0.025);
    let cream = hue(0.470, 0.490, 0.290);
    let sea = hue(0.215, 0.345, 0.325);
    let rust = hue(0.330, 0.085, 0.020);
    let (d, k) = dots(p * 5.0);
    let speck = smooth(0.46, 0.15, d) * smooth(0.5, 0.75, k);
    let shine = |mut c: Look| {
        c.rough = 0.34;
        c
    };
    match a.part {
        Part::Leaf | Part::Plate | Part::Skin => {
            // The lines run on across the scales.
            let on = if a.part == Part::Leaf {
                0.022 * a.on.x
            } else {
                0.0
            };
            let v = (a.v + on).abs();
            // Three light lines on black, red bars between them.
            let x = (a.t * 96.0 + 0.05 * (a.own - 0.5)).rem_euclid(1.0);
            let bar = smooth(0.17, 0.25, x) * smooth(0.89, 0.81, x);
            let edge = 0.004 * (a.own - 0.5) + 0.004 * mid;
            let field = smooth(0.082, 0.098, v + edge) * smooth(0.276, 0.262, v + edge);
            let old = 0.55 + 0.45 * smooth(0.80, 0.55, a.t);
            let mut c = night.over(red, field * bar * (0.75 + 0.25 * a.own) * old);
            c = c.over(cream, smooth(0.040, 0.030, v + edge));
            c = c.over(sea, smooth(0.280, 0.292, v + edge));
            // Black specks where the flank meets the belly.
            let nick = smooth(0.40, 0.50, x)
                * smooth(0.80, 0.70, x)
                * smooth(0.345, 0.355, v)
                * smooth(0.385, 0.375, v);
            c = c.over(night, 0.8 * nick * smooth(0.45, 0.25, a.on.y));
            // The head's rust runs out over the nape.
            c = c.over(
                rust,
                smooth(0.042, 0.030, a.t + 0.010 * a.own) * smooth(0.30, 0.26, v),
            );
            if a.part == Part::Plate {
                let mut under = sea.over(hue(0.400, 0.480, 0.400), 0.35 + 0.2 * mid);
                under.colour *= 1.0 - 0.18 * smooth(0.80, 1.0, a.on.y);
                return shine(under);
            }
            if a.part == Part::Skin {
                c = c.over(night, 0.6);
                c.colour *= 0.6;
                c.rough = 0.7;
                return c;
            }
            c.colour *= 1.0 + 0.12 * mid + 0.10 * fine;
            c.colour *= 1.0 - 0.45 * smooth(0.40, 0.10, a.on.y);
            // Pale scales have thin dark rims.
            c.colour *= 1.0 - 0.35 * smooth(0.90, 1.0, a.on.y).max(smooth(0.90, 1.0, a.on.x.abs()));
            c.lift = 0.004 * fine;
            shine(c)
        }
        Part::Crown | Part::Shield => {
            let (far, y) = (-p.z / 24.0, p.y / 24.0);
            let q = p.lerp(a.mid, 0.75);
            let (cf, cy) = (-q.z / 24.0, q.y / 24.0);
            let mut c = rust;
            c.colour *= 0.88 + 0.24 * a.own + 0.12 * mid;
            // Darker on the crown, brighter on the cheek.
            c = c.over(hue(0.450, 0.140, 0.028), 0.55 * smooth(0.14, 0.02, y));
            // The snout is brown.
            c = c.over(
                hue(0.050, 0.022, 0.015),
                0.88 * smooth(0.36, 0.14, far + 0.05 * mid),
            );
            c = c.over(
                hue(0.110, 0.040, 0.022),
                0.60 * smooth(0.0, 0.6, cloud(p * 0.9 + 4.0)),
            );
            let scuff = smooth(0.25, 0.60, cloud(p * 0.62) + 0.35 * cloud(p * 2.6));
            c = c.over(night, (0.70 * scuff + 0.40 * speck).min(0.9));
            // Lips and throat are blue green, with black seams.
            let lip = if a.part == Part::Shield && (a.nth == LIP || a.nth == JAW) {
                1.0
            } else {
                smooth(-0.150, -0.180, cy + 0.03 * mid)
            };
            // The rust runs down into them, further towards the cheek.
            let from = -0.098 - 0.075 * smooth(0.45, 0.80, cf) + 0.030 * mid + 0.018 * fine;
            let blend = lip * smooth(from + 0.014, from - 0.014, y);
            c = c.over(sea, blend);
            let white = smooth(-0.195, -0.215, y).max(if a.part == Part::Shield && a.nth == JAW {
                1.0
            } else {
                0.0
            });
            c = c.over(hue(0.420, 0.490, 0.460), 0.60 * white);
            // Black grains, thickest where the two colours meet.
            let grain = smooth(0.10, 0.45, fine + 0.7 * cloud(p * 9.0));
            let meet = smooth(-0.255, -0.215, y) * smooth(-0.03, -0.12, y);
            c = c.over(
                night,
                0.90 * grain * (0.26 + 0.70 * meet) * smooth(0.10, 0.25, far),
            );
            if a.part == Part::Shield && a.nth == LIP {
                let seam = smooth(0.35, 0.05, a.on.y) * smooth(-0.05, 0.15, a.on.x);
                c = c.over(night, 0.85 * seam * smooth(0.20, 0.30, far));
            }
            // Black strokes slant down behind the eye.
            let stroke = line([far, y], [0.500, -0.060], [0.545, -0.125]).min(line(
                [far, y],
                [0.625, -0.035],
                [0.700, -0.085],
            ));
            c = c.over(night, 0.90 * smooth(0.016, 0.006, stroke + 0.006 * fine));
            // Every seam is black.
            c = c.over(night, 0.80 * smooth(0.55, 0.05, a.on.y));
            c.colour *= 1.0 + 0.10 * fine;
            // Black flecks towards the nape.
            c = c.over(
                night,
                0.85 * smooth(0.86, 1.02, far + 0.22 * a.own) * smooth(-0.06, 0.06, y),
            );
            c.lift = 0.003 * fine;
            c.rough = 0.26;
            c
        }
        Part::Mouth => Look {
            rough: 0.20,
            clear: 0.25,
            ..hue(0.68, 0.34, 0.33)
        },
        Part::Tooth => hue(0.80, 0.74, 0.60),
        Part::Tongue | Part::Rattle => Look {
            rough: 0.22,
            ..hue(0.420, 0.030, 0.026).over(night, smooth(0.42, 0.60, a.on.y))
        },
    }
}
