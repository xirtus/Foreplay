//! The Burmese python: heavy, smooth, its scales small and very many.
//! Measured on photographs of living ones.

use super::head::{BROW, Hole, JAW, LIP, NOSE, Skull, side, top};
use super::rattler::{hue, line};
use super::{Part, Place, Plan};
use crate::coat::smooth;
use crate::decapod::{Look, cloud, dots};
use bevy_math::{vec2, vec3};
use foreplay_eyes::AnimalEye;

pub static PYTHON: Plan = Plan {
    name: "python",
    long: 2700.0,
    vent: 0.880,
    girth: &[
        [0.0, 14.0, 9.0, 15.0],
        [0.040, 15.0, 11.0, 15.5],
        [0.075, 20.0, 17.0, 16.5],
        [0.14, 30.0, 26.0, 20.0],
        [0.26, 41.0, 35.0, 26.0],
        [0.42, 47.0, 40.0, 29.0],
        [0.60, 46.0, 39.5, 28.5],
        [0.76, 36.0, 32.0, 23.5],
        [0.88, 22.0, 20.5, 15.5],
        [0.95, 11.0, 11.0, 9.0],
        [1.0, 2.2, 2.4, 2.2],
    ],
    rows: 65,
    plates: [262, 66],
    leaf: [1.42, 1.16, 0.12, 0.0],
    hood: [0.0; 4],
    skull: Skull {
        long: 92.0,
        cuts: &[
            [
                0.000, 0.052, 0.080, 0.030, 0.100, -0.005, 0.085, -0.050, 0.062, -0.078, -0.086,
            ],
            [
                0.040, 0.082, 0.100, 0.058, 0.128, 0.000, 0.122, -0.066, 0.090, -0.098, -0.108,
            ],
            [
                0.100, 0.105, 0.116, 0.080, 0.150, 0.004, 0.150, -0.074, 0.115, -0.112, -0.132,
            ],
            [
                0.160, 0.111, 0.124, 0.090, 0.162, 0.006, 0.165, -0.078, 0.130, -0.118, -0.150,
            ],
            [
                0.290, 0.120, 0.138, 0.102, 0.178, 0.010, 0.186, -0.078, 0.150, -0.122, -0.170,
            ],
            [
                0.410, 0.126, 0.150, 0.108, 0.200, 0.008, 0.208, -0.074, 0.170, -0.122, -0.194,
            ],
            [
                0.540, 0.130, 0.160, 0.106, 0.232, -0.004, 0.236, -0.074, 0.190, -0.126, -0.218,
            ],
            [
                0.680, 0.128, 0.170, 0.100, 0.258, -0.012, 0.254, -0.088, 0.200, -0.142, -0.232,
            ],
            [
                0.800, 0.114, 0.166, 0.088, 0.260, -0.018, 0.248, -0.100, 0.195, -0.150, -0.228,
            ],
            [
                0.920, 0.100, 0.150, 0.078, 0.230, -0.020, 0.215, -0.096, 0.175, -0.142, -0.200,
            ],
            [
                1.040, 0.100, 0.130, 0.076, 0.190, -0.018, 0.180, -0.090, 0.145, -0.132, -0.178,
            ],
            [
                1.160, 0.110, 0.122, 0.082, 0.168, -0.016, 0.160, -0.088, 0.128, -0.128, -0.170,
            ],
        ],
        tip: [0.070, -0.010],
        eye: [0.385, 0.066, 0.045],
        gaze: [0.30, 0.22],
        ledge: [0.0; 2],
        holes: &[
            Hole {
                at: [0.082, 0.056],
                size: [0.016, 0.013],
                deep: 0.026,
                lean: 0.4,
            },
            // Pits in the first shields of the lip feel warmth.
            Hole {
                at: [0.012, -0.036],
                size: [0.010, 0.011],
                deep: 0.016,
                lean: 0.0,
            },
            Hole {
                at: [0.062, -0.036],
                size: [0.012, 0.013],
                deep: 0.018,
                lean: 0.4,
            },
            Hole {
                at: [0.112, -0.040],
                size: [0.011, 0.013],
                deep: 0.016,
                lean: 0.5,
            },
        ],
        shields: &[
            side([0.001, 0.020], [0.001, -0.040], 0.014).of(NOSE, 0.0),
            side([0.045, 0.040], [0.050, 0.010], 0.016).of(NOSE, 0.0),
            side([0.112, 0.060], [0.118, 0.020], 0.018).of(NOSE, 0.0),
            top([0.032, 0.026], [0.080, 0.030], 0.024),
            top([0.130, 0.036], [0.200, 0.042], 0.032),
            top([0.250, 0.034], [0.290, 0.036], 0.026),
            top([0.350, 0.032], [0.400, 0.034], 0.026),
            top([0.355, 0.122], [0.440, 0.132], 0.020).of(BROW, 0.0015),
            top([0.350, 0.084], [0.440, 0.090], 0.012),
            side([0.185, 0.050], [0.190, 0.030], 0.016),
            side([0.240, 0.050], [0.245, 0.030], 0.015),
            side([0.300, 0.050], [0.310, 0.030], 0.015),
        ],
        lips: [12, 18],
        tall: 0.32,
        small: [0.040, 0.026, 0.034, 0.030],
        rough: [0.09, 0.0],
        corner: 0.74,
        hinge: [0.90, -0.050],
        fang: 0.0,
        tongue: vec3(0.40, 0.016, -0.26),
    },
    paint,
    eye: AnimalEye::Python,
    rattle: (0, [1.0; 3]),
};

fn paint(a: &Place) -> Look {
    let p = a.p;
    let fine = cloud(p * 1.6);
    let mid = cloud(p * 0.35);
    let tan = hue(0.270, 0.165, 0.070);
    let sand = hue(0.420, 0.290, 0.145);
    let brown = hue(0.085, 0.036, 0.014);
    let dark = hue(0.016, 0.011, 0.010);
    let cream = hue(0.700, 0.630, 0.480);
    match a.part {
        Part::Leaf | Part::Plate | Part::Skin => {
            // The pattern was drawn by hand, not with a ruler.
            let bend = vec3(a.t * 210.0, a.v * 11.0, a.v.signum() * 4.0);
            let v = a.v.abs() + 0.030 * cloud(bend) * smooth(0.36, 0.30, a.v.abs());
            let jag = 0.10 * (a.own - 0.5);
            // Saddles down the back, square with soft corners, each of its
            // own width; a net of tan between them.
            let x = (a.t - 0.030) * 36.0
                + 0.16 * cloud(bend * 0.8 + 7.0)
                + 0.10 * cloud(vec3(a.t * 90.0, 0.0, 0.0));
            let n = x.floor();
            let own = |k: f32| (((n + k) * 12.989).sin() * 4375.5).rem_euclid(1.0);
            let u = 2.0 * (x - n - 0.5).abs();
            let lean = if a.v > 0.0 { 1.0 } else { -1.0 };
            let half = 0.158 + 0.040 * own(0.3) + 0.012 * lean * (own(5.0) - 0.5);
            let block = ((u / (0.84 + 0.08 * own(2.0))).powi(4) + (v / half).powi(4)).powf(0.25)
                + jag * 0.6;
            // On the flank a second row, set between them.
            let y = x + 0.5 + 0.12 * (own(9.0) - 0.5);
            let w = 2.0 * (y - y.floor() - 0.5).abs();
            let side = ((w / 0.80).powi(3) + ((v - 0.278).abs() / 0.070).powi(3)).powf(0.333) + jag;
            let near = block.min(side);
            let mut c = tan.over(sand, 0.55 * smooth(1.16, 1.03, near) + 0.2 * a.own);
            // Dark border, a brown heart.
            c = c.over(dark, smooth(1.02, 0.96, near));
            c = c.over(brown, 0.90 * smooth(0.86, 0.62, block));
            let heart = smooth(0.70, 0.45, side);
            c = c.over(tan, 0.75 * heart);
            // Freckles in the net, and dark specks low on the flank.
            c = c.over(
                brown,
                0.40 * smooth(0.55, 0.9, a.own) * smooth(1.10, 1.25, near),
            );
            let low = smooth(0.325, 0.355, v);
            c = c.over(cream, 0.70 * low);
            c = c.over(
                dark,
                0.75 * low * smooth(0.70, 0.78, a.own) * smooth(0.2, 0.6, w),
            );
            if a.part == Part::Plate {
                let mut u = cream;
                u.colour *= 1.0 + 0.08 * mid - 0.12 * smooth(0.85, 1.0, a.on.y);
                let spot = smooth(0.55, 0.8, a.on.x.abs() + 0.5 * (a.own - 0.5));
                u = u.over(dark, 0.7 * spot * smooth(0.45, 0.6, a.own));
                u = u.over(dark, 0.55 * smooth(0.87, 0.92, a.t));
                u.rough = 0.28;
                return u;
            }
            if a.part == Part::Skin {
                c.colour *= 0.35;
                c.rough = 0.6;
                return c;
            }
            c.colour *= 1.0 + 0.10 * mid + 0.08 * fine;
            c.colour *= 1.0 - 0.45 * smooth(0.40, 0.08, a.on.y);
            let rim = smooth(0.80, 1.0, a.on.y);
            c.colour += c.colour * 0.35 * rim;
            c.lift = 0.006 * fine;
            // Its skin shines like oil.
            c.rough = 0.25;
            c
        }
        Part::Crown | Part::Shield => {
            let q = p.lerp(a.mid, if a.part == Part::Crown { 0.8 } else { 0.2 });
            let (far, y, x) = (-q.z / 92.0, q.y / 92.0, q.x.abs() / 92.0);
            let n = 0.012 * cloud(p * 0.25);
            let mut c = hue(0.500, 0.300, 0.175).over(tan, 0.25 * a.own);
            // On the crown a dark spear with a light shaft.
            let edge =
                0.165 * smooth(0.12, 0.74, far).powf(0.8) * (1.0 - 0.3 * smooth(0.86, 1.10, far));
            let up = smooth(0.055, 0.075, y);
            let spear = up * smooth(edge + 0.006, edge - 0.006, x + n) * smooth(0.13, 0.20, far);
            c = c.over(
                hue(0.060, 0.034, 0.018).over(dark, 0.55 * smooth(edge - 0.05, edge, x)),
                0.96 * spear,
            );
            let shaft = smooth(0.020, 0.012, x + 0.5 * n)
                * smooth(0.50, 0.54, far)
                * smooth(0.84, 0.80, far);
            c = c.over(sand, 0.90 * shaft * up);
            // A dark stripe through the eye that widens to the jaw.
            let eye = line([far, y], [0.180, 0.045], [0.400, 0.062])
                .min(line([far, y], [0.400, 0.062], [0.640, 0.036]))
                .min(line([far, y], [0.640, 0.036], [0.900, -0.020]));
            let wide = 0.016 + 0.036 * smooth(0.42, 0.66, far);
            let low = smooth(0.026, 0.0, y);
            c = c.over(
                cream,
                0.72 * smooth(0.030, -0.030, y) * smooth(0.18, 0.40, far + 0.2 * low),
            );
            let mask = smooth(wide + 0.010, wide, eye + n);
            c = c.over(
                dark.over(
                    hue(0.200, 0.120, 0.040),
                    0.45 * smooth(0.52, 0.62, far) * smooth(0.55 * wide, 0.25 * wide, eye),
                ),
                0.97 * mask,
            );
            // A wedge under the eye, and blots on the lips.
            let drop = line([far, y], [0.415, 0.020], [0.470, -0.060]);
            c = c.over(
                dark,
                0.90 * smooth(0.030, 0.022, drop + n) * smooth(0.05, 0.03, y),
            );
            c = c.over(cream, 0.85 * smooth(-0.070, -0.090, y));
            let (d, k) = dots(p * 0.20);
            c = c.over(
                dark,
                0.75 * smooth(0.40, 0.25, d)
                    * smooth(0.55, 0.65, k)
                    * smooth(0.0, -0.05, y)
                    * smooth(-0.16, -0.12, y),
            );
            // Snout: brown, darker at the sides.
            c = c.over(
                hue(0.180, 0.095, 0.050),
                0.60 * smooth(0.22, 0.05, far) * smooth(-0.045, -0.02, y),
            );
            if a.part == Part::Shield && (a.nth == LIP || a.nth == JAW) {
                c.colour *= 0.75 + 0.25 * smooth(0.0, 0.25, a.on.y);
            }
            c.colour *= 1.0 + 0.10 * fine + 0.12 * (a.own - 0.5);
            // On the nape the pattern of the body begins.
            let nape = smooth(1.00, 1.08, far + 0.06 * (a.own - 0.5));
            if nape > 0.0 {
                let body = paint(&Place {
                    part: Part::Leaf,
                    on: vec2(0.0, 0.6),
                    ..*a
                });
                c = c.over(body, nape);
            }
            c.lift = 0.008 * fine;
            c.rough = 0.27;
            c
        }
        Part::Mouth => Look {
            rough: 0.20,
            clear: 0.25,
            ..hue(0.70, 0.46, 0.42)
        },
        Part::Tooth => hue(0.80, 0.74, 0.60),
        Part::Tongue | Part::Rattle => Look {
            rough: 0.22,
            ..hue(0.030, 0.020, 0.026)
        },
    }
}
