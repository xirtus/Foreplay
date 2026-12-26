//! Spider crabs: a pear for a shell, two horns in front, and long round legs.

use super::lobster::night;
use super::{
    Claw, Eye, Feeler, Leg, Look, Part, Place, Plan, cloud, dots, hollow, link, plate, thorn,
};
use crate::coat::smooth;
use bevy_math::vec3;

fn hue(r: f32, g: f32, b: f32) -> Look {
    Look::of(vec3(r, g, b))
}

const fn stilt(root: [f32; 3], k: f32, foot: [f32; 2]) -> Leg {
    Leg {
        root,
        links: [
            link(92.0 * k, 9.0 * k, 9.8 * k),
            link(34.0 * k, 8.6 * k, 9.6 * k),
            link(64.0 * k, 7.6 * k, 8.4 * k),
            link(36.0 * k, 5.2 * k, 5.8 * k),
        ],
        foot,
        nip: false,
    }
}

/// The sheep crab, the largest crab of California: a grown male.
pub static SHEEP: Plan = Plan {
    name: "sheepcrab",
    shell: &[
        [-72.0, -4.0, 0.0, 0.0, 0.0],
        [-71.5, -4.0, 16.0, 8.0, 10.0],
        [-68.0, -4.0, 29.0, 19.4, 19.0],
        [-60.0, -3.0, 43.0, 30.8, 28.0],
        [-48.0, -2.0, 54.0, 39.9, 34.0],
        [-34.0, -1.0, 61.0, 46.2, 37.0],
        [-18.0, 0.0, 64.0, 49.0, 39.0],
        [-2.0, 0.0, 61.5, 48.4, 40.0],
        [14.0, 0.0, 54.0, 44.5, 40.0],
        [28.0, 0.0, 44.5, 37.6, 38.0],
        [40.0, 0.0, 35.0, 30.2, 34.0],
        [50.0, 0.0, 27.0, 21.7, 27.0],
        [59.0, -0.5, 21.0, 16.7, 18.0],
        [69.0, -2.5, 17.2, 12.4, 11.0],
        [76.0, -4.2, 15.4, 10.0, 8.5],
        [82.0, -6.4, 14.4, 8.6, 7.0],
        [88.0, -8.2, 13.6, 7.6, 6.2],
        [93.0, -10.0, 12.9, 6.8, 5.6],
        [98.0, -12.0, 12.0, 6.0, 5.0],
        [102.0, -13.6, 11.2, 5.2, 4.4],
        [105.0, -14.8, 10.5, 4.6, 4.0],
    ],
    full: 1.04,
    high: 96.0,
    nose: 0.04,
    fork: Some([84.0, 105.0]),
    thorns: &[
        // The hook over the eye, and those behind and under it.
        thorn(0.750, 0.125, [0.72, 0.62, 0.55], 13.0, 4.6),
        thorn(0.735, 0.215, [1.0, 0.10, 0.60], 10.0, 3.8),
        thorn(0.850, 0.250, [0.90, -0.20, 0.90], 7.0, 2.6),
        thorn(0.690, 0.260, [1.0, -0.05, 0.50], 8.0, 3.4),
        thorn(0.630, 0.255, [1.0, 0.0, 0.40], 8.5, 3.6),
        thorn(0.560, 0.250, [1.0, 0.05, 0.25], 8.5, 3.6),
        thorn(0.490, 0.245, [1.0, 0.05, 0.10], 8.0, 3.6),
        thorn(0.420, 0.245, [1.0, 0.05, 0.0], 7.5, 3.4),
        thorn(0.350, 0.245, [1.0, 0.05, -0.1], 7.0, 3.2),
        thorn(0.280, 0.240, [1.0, 0.05, -0.3], 7.0, 3.2),
        // Along the middle.
        thorn(0.660, 0.0, [0.0, 1.0, 0.25], 6.0, 3.6),
        thorn(0.560, 0.0, [0.0, 1.0, 0.15], 6.5, 3.8),
        thorn(0.450, 0.0, [0.0, 1.0, 0.05], 7.0, 4.0),
        thorn(0.330, 0.0, [0.0, 1.0, -0.1], 7.0, 4.0),
        thorn(0.220, 0.0, [0.0, 1.0, -0.4], 6.0, 3.6),
    ],
    rough: (150, 3.3),
    tail: None,
    claw: Some(Claw {
        root: [36.0, -26.0, 26.0],
        arm: [
            link(82.0, 11.5, 13.0),
            link(42.0, 13.5, 15.0),
            link(128.0, 11.5, 16.0),
        ],
        palm: 0.50,
        ways: [
            [0.90, 0.05, 0.45],
            [0.35, -0.55, 0.90],
            [-0.45, -0.60, 0.75],
        ],
        open: 0.34,
        other: 1.0,
        knobs: (13, 1.15),
        hook: 0.42,
    }),
    legs: &[
        stilt([42.0, -26.0, 8.0], 1.10, [172.0, 78.0]),
        stilt([44.0, -26.0, -11.0], 1.02, [178.0, 8.0]),
        stilt([42.0, -26.0, -30.0], 0.94, [156.0, -62.0]),
        stilt([34.0, -24.0, -46.0], 0.86, [116.0, -112.0]),
    ],
    feelers: &[
        Feeler {
            root: [13.0, -9.0, 68.0],
            base: [[6.0, 2.4], [5.0, 1.5], [4.0, 1.1]],
            way: [0.35, -0.15, 1.0],
            whip: [16.0, 0.55],
            whips: 1,
            bend: [0.55, -0.20, 0.0],
        },
        Feeler {
            root: [4.5, -14.0, 66.0],
            base: [[4.0, 1.8], [3.5, 1.3], [3.0, 1.0]],
            way: [0.10, -0.4, 1.0],
            whip: [7.0, 0.7],
            whips: 1,
            bend: [0.10, 0.25, 0.0],
        },
    ],
    eye: Eye {
        root: [15.5, 2.0, 62.0],
        way: [1.0, 0.10, 0.62],
        stalk: 6.0,
        ball: 3.0,
        oval: 1.1,
    },
    mouth: ([13.0, -20.0, 52.0], 36.0, 6.2),
    doors: true,
    plates: &[
        plate(0, [4.6, -24.0, 54.0], [4.2, 7.0, 2.0], 0.55).splayed(0.35),
        plate(1, [8.4, -33.5, 54.0], [8.2, 9.5, 1.3], 1.00).splayed(-0.12),
        plate(1, [17.6, -26.5, 53.5], [4.4, 11.0, 1.4], 0.72).splayed(0.34),
        plate(2, [2.2, -16.0, 62.0], [1.3, 3.6, 1.3], 0.2),
        plate(2, [4.8, -16.5, 61.5], [1.1, 3.0, 1.1], -0.1),
        plate(3, [0.0, -13.0, 64.0], [6.5, 2.2, 2.0], 0.3),
    ],
    scale: [0.0, 0.0],
    hairy: 0.5,
    moss: 120,
    paint: sheep,
    sideways: true,
    house: None,
};

fn sheep(s: &Place) -> Look {
    let p = s.p
        + vec3(
            300.0 * s.side,
            90.0 * s.nth as f32 + 37.0 * s.seg as f32,
            0.0,
        );
    let big = cloud(p * 0.035);
    let mid = cloud(p * 0.12);
    let small = cloud(p * 0.42);
    let fine = cloud(p * 1.3);
    let around = (s.u - s.u.round()).abs();
    let (d, own) = dots(p * 0.62);
    let grain = smooth(0.45, 0.10, d) * own;
    let rust = hue(0.300, 0.135, 0.055);
    let gold = hue(0.470, 0.300, 0.115);
    let wine = hue(0.088, 0.036, 0.028);
    let olive = hue(0.225, 0.165, 0.078);
    let cream = hue(0.400, 0.270, 0.130);
    let china = hue(0.330, 0.420, 0.590);
    let rose = hue(0.560, 0.255, 0.330);
    // Turf, crust and silt have settled on all that it cannot reach.
    let turf = |c: Look, k: f32| {
        let c = c.over(
            wine,
            0.95 * k * smooth(-0.08, 0.26, mid + 0.5 * big + 0.25 * small),
        );
        c.over(
            hue(0.235, 0.190, 0.110),
            0.55 * k * smooth(0.10, 0.45, small - 0.4 * mid),
        )
    };
    let mut c = match s.part {
        Part::Shell | Part::Thorn => {
            let mut c = rust.over(gold, 0.8 * smooth(0.0, 0.40, small + 0.6 * mid - 0.3 * big));
            c.colour *= 0.72;
            let shell = s.part == Part::Shell;
            let below = if shell {
                smooth(0.24, 0.34, around)
            } else {
                0.0
            };
            let c = c.over(hue(0.400, 0.265, 0.140), 0.5 * below);
            let c = c.over(rose, 0.12 * smooth(0.18, 0.40, cloud(p * 0.21 + 9.0)));
            // Grey silt lies on it.
            let c = c.over(
                hue(0.150, 0.130, 0.118),
                0.75 * smooth(-0.30, 0.20, mid - 0.5 * big) * (1.0 - 0.6 * below),
            );

            let mut c = turf(c, (1.0 - 0.6 * below) * smooth(98.0, 78.0, s.p.z));
            // Pocked and lumpy, with crusts.
            c.lift = 2.0 * mid + 0.9 * small + 0.9 * grain + 0.20 * fine;
            if shell {
                // The mouth is a dark hollow behind its open plates.
                let mouth = s.p.distance(vec3(s.p.x.clamp(-5.0, 5.0), -24.0, 53.0));
                c = c.over(hue(0.030, 0.012, 0.010), 0.95 * smooth(15.0, 10.5, mouth));
                c.lift *= smooth(8.0, 15.0, mouth);
                c.lift += hollow(s.p, [5.0, -24.0, 53.0], 12.5, 8.0);
                // So are the ends of the horns.
                c.lift *= smooth(100.0, 80.0, s.p.z);
                c.over(
                    china,
                    0.9 * smooth(95.5, 100.0, s.p.z + 3.0 * small + 2.0 * fine),
                )
            } else {
                // Only the points are worn down to blue china.
                let tip = if s.nth >= 300 { 0.35 } else { 0.70 };
                let worn = if s.nth < 100 || s.nth >= 300 {
                    0.90
                } else {
                    0.55 * own
                };
                c.lift *= 0.3 * smooth(0.9, 0.3, s.t);
                c.over(
                    china,
                    worn * smooth(tip, tip + 0.18, s.t + 0.10 * small + 0.06 * fine),
                )
            }
        }
        Part::Arm | Part::Leg | Part::Hand => {
            let mut c = olive.over(cream, 0.75 * smooth(-0.15, 0.35, mid + 0.6 * small));
            c = c.over(
                hue(0.105, 0.052, 0.036),
                0.85 * smooth(0.02, 0.30, 0.9 * small - 0.45 * mid + 0.5 * big),
            );
            // Worn to blue china in blots, most at the joints.
            let end = smooth(0.80, 0.97, s.t) + 0.8 * smooth(0.10, 0.02, s.t);
            let blot = smooth(
                0.34,
                0.44,
                cloud(p * vec3(0.20, 0.20, 0.13) + 4.0) + 0.52 * end,
            );
            c = c.over(china, 0.85 * blot);
            c = c.over(rose, 0.25 * smooth(0.26, 0.42, cloud(p * 0.19 + 21.0)));
            // The rim of the cuff is bare.
            if s.part != Part::Hand && s.seg < 3 {
                c = c.over(
                    hue(0.520, 0.390, 0.240),
                    0.75 * smooth(0.935, 0.975, s.t + 0.02 * small),
                );
            }
            if s.part == Part::Hand {
                // Slate blue above, lilac below, ivory at the fingers.
                c = c.over(
                    hue(0.190, 0.225, 0.330),
                    0.55 * smooth(0.0, 0.35, mid + 0.6 * big),
                );
                let below = smooth(0.20, 0.34, around + 0.14 * mid);
                c = c.over(hue(0.500, 0.370, 0.450), 0.80 * below);
                c = c.over(hue(0.620, 0.400, 0.350), smooth(0.50, 0.60, s.t));
                c = c.over(hue(0.740, 0.665, 0.560), smooth(0.60, 0.76, s.t));
            }
            if s.part == Part::Leg && s.seg == 3 {
                c = olive
                    .over(china, 0.6 * smooth(-0.1, 0.2, small))
                    .over(
                        hue(0.430, 0.190, 0.270),
                        smooth(0.18, 0.55, s.t + 0.1 * small),
                    )
                    .over(hue(0.300, 0.110, 0.120), smooth(0.90, 0.99, s.t));
            }
            let clean = if s.part == Part::Hand {
                smooth(0.50, 0.62, s.t)
            } else {
                0.0
            };
            c.lift = (0.45 * small + 0.55 * grain + 0.12 * fine) * (1.0 - clean);
            c.rough = 0.55 - 0.25 * clean;
            c
        }
        Part::Finger => Look {
            rough: 0.28,
            lift: 0.05 * fine,
            ..hue(0.740, 0.665, 0.560).over(
                hue(0.330, 0.200, 0.120),
                0.90 * smooth(0.48, 0.12, s.t + 0.40 * small + 0.15 * fine),
            )
        },
        Part::Knob => Look {
            rough: 0.25,
            ..hue(0.820, 0.790, 0.745)
        },
        Part::Mouth => {
            // Pale plates close it from below; what they hold is dark.
            let pale = s.nth == 1;
            let c = if pale {
                hue(0.330, 0.225, 0.125)
            } else {
                hue(0.120, 0.062, 0.042)
            };
            let edge = smooth(0.80, 0.97, (2.0 * s.t - 1.0).abs());
            let mut c = c.over(wine, 0.80 * smooth(0.0, 0.32, mid + 0.4 * small));
            if pale {
                // The thin rim is bare and worn.
                let half = (s.u + 0.25).rem_euclid(0.5);
                let side = smooth(0.13, 0.03, half.min(0.5 - half));
                c = c.over(cream, 0.85 * edge.max(side));
            }
            c.lift = 0.45 * grain + 0.45 * small + 0.9 * mid;
            c
        }
        Part::Stalk => cream.over(rust, 0.45 + 0.4 * smooth(-0.1, 0.3, small)),
        Part::Base | Part::Whip => gold.over(wine, 0.5 * smooth(0.0, 0.3, small)),
        Part::Eye => Look {
            rough: 0.10,
            ..hue(0.045, 0.034, 0.022)
        }
        .over(night(s), 0.4),
        Part::Hair => {
            // Bristles, and the weed that grows on it: wine red or brown.
            let c = match s.nth {
                0 => hue(0.260, 0.190, 0.095),
                n if n % 5 == 0 => hue(0.170, 0.055, 0.025),
                n if n % 5 == 1 => hue(0.120, 0.070, 0.030),
                _ => hue(0.085, 0.020, 0.020),
            };
            return Look {
                rough: 0.5,
                clear: 0.35,
                ..c
            };
        }
        _ => rust,
    };
    if !matches!(s.part, Part::Finger | Part::Knob | Part::Eye) {
        c.colour *= 1.0 + 0.45 * fine + 0.25 * small;
        c.rough = c.rough.max(0.5);
    }
    c
}
