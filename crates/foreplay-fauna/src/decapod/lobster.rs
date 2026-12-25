//! Lobsters with long tails: the spiny one of California, which has no
//! claws, and the clawed one of the cold Atlantic.

use super::{
    Claw, Eye, Feeler, Leg, Look, Part, Place, Plan, Tail, cloud, dots, hollow, link, plate, thorn,
};
use crate::coat::smooth;
use bevy_math::{Vec3, vec3};

const fn walker(root: [f32; 3], k: f32, foot: [f32; 2]) -> Leg {
    Leg {
        root,
        links: [
            link(60.0 * k, 5.4, 5.0),
            link(17.0 * k, 4.9, 4.7),
            link(43.0 * k, 4.2, 3.9),
            link(25.0 * k, 3.1, 2.9),
        ],
        foot,
        nip: false,
    }
}

/// The California spiny lobster. It fights with its feelers, which are as
/// thick as a finger.
pub static SPINY: Plan = Plan {
    name: "spinylobster",
    shell: &[
        [-54.0, 0.0, 0.0, 0.0, 0.0],
        [-54.0, 0.0, 31.0, 25.0, 19.0],
        [-50.0, 0.0, 35.5, 30.0, 23.0],
        [-35.0, 0.0, 38.0, 33.0, 26.0],
        [-15.0, 0.0, 38.5, 34.0, 27.0],
        [5.0, 0.0, 36.0, 32.5, 27.0],
        [25.0, 0.0, 32.0, 28.5, 25.0],
        [41.0, 0.0, 28.0, 23.0, 21.0],
        [52.0, -1.0, 23.0, 16.0, 16.0],
        [57.0, -3.0, 15.0, 8.0, 10.0],
        [58.0, -4.0, 0.0, 0.0, 0.0],
    ],
    full: 0.88,
    high: 45.0,
    nose: 0.08,
    thorns: &[
        // Two great horns over the eyes, and those behind them.
        thorn(0.740, 0.070, [0.18, 0.78, 1.0], 25.0, 5.6),
        thorn(0.660, 0.060, [0.05, 0.55, 1.0], 10.0, 3.8),
        thorn(0.590, 0.055, [0.05, 0.50, 1.0], 8.5, 3.4),
        thorn(0.520, 0.050, [0.05, 0.45, 1.0], 7.5, 3.2),
        thorn(0.730, 0.170, [0.60, 0.35, 1.0], 12.0, 3.8),
        thorn(0.660, 0.175, [0.60, 0.35, 1.0], 9.0, 3.4),
        thorn(0.590, 0.180, [0.60, 0.30, 1.0], 8.0, 3.2),
        thorn(0.800, 0.030, [0.05, 0.40, 1.0], 6.0, 2.0),
        thorn(0.850, 0.240, [0.70, 0.10, 1.0], 9.0, 3.0),
    ],
    rough: (130, 6.4),
    tail: Some(Tail {
        rings: [
            [20.0, 33.5, 26.0, 12.0],
            [22.0, 34.0, 26.0, 12.0],
            [22.0, 33.5, 25.0, 12.0],
            [22.0, 32.0, 23.5, 11.5],
            [21.0, 30.0, 21.5, 11.0],
            [22.0, 27.0, 18.5, 10.0],
        ],
        curl: [0.05, 0.10, 0.13, 0.16, 0.16, 0.12],
        flap: 21.0,
        fan: [[50.0, 15.0], [54.0, 16.5]],
        spread: 0.40,
        paddle: 24.0,
    }),
    claw: None,
    legs: &[
        walker([20.0, -19.0, 26.0], 0.94, [66.0, 100.0]),
        walker([24.0, -20.0, 12.0], 1.04, [98.0, 66.0]),
        walker([26.0, -20.0, -3.0], 1.06, [116.0, 20.0]),
        walker([26.0, -20.0, -18.0], 1.00, [110.0, -30.0]),
        walker([24.0, -19.0, -32.0], 0.90, [88.0, -76.0]),
    ],
    feelers: &[
        Feeler {
            root: [14.8, -5.0, 49.0],
            base: [[22.0, 11.5], [21.0, 10.2], [20.0, 8.6]],
            way: [0.62, 0.22, 1.0],
            whip: [300.0, 5.6],
            whips: 1,
            bend: [0.80, 0.62, 0.10],
        },
        Feeler {
            root: [5.0, 3.0, 56.0],
            base: [[26.0, 2.7], [20.0, 2.2], [18.0, 1.9]],
            way: [0.24, -0.05, 1.0],
            whip: [70.0, 1.3],
            whips: 2,
            bend: [0.42, -0.35, 0.0],
        },
    ],
    eye: Eye {
        root: [11.5, 12.5, 48.0],
        way: [0.85, 0.55, 0.62],
        stalk: 7.5,
        ball: 5.4,
        oval: 0.92,
    },
    mouth: ([7.0, -17.0, 38.0], 40.0, 4.0),
    doors: false,
    plates: &[
        // The red plate between the feelers, with its two thorns, and the lip.
        plate(0, [0.0, -1.5, 57.0], [6.4, 7.0, 5.0], -0.35),
        plate(2, [2.6, -6.5, 60.5], [1.1, 2.4, 1.6], 0.9),
        plate(3, [0.0, -12.5, 52.0], [6.5, 4.0, 5.0], 0.5),
        plate(4, [3.0, -15.5, 50.0], [2.8, 3.4, 4.0], 0.2),
    ],
    scale: [0.0, 0.0],
    hairy: 1.0,
    paint: spiny,
    sideways: false,
    house: None,
};

fn hue(r: f32, g: f32, b: f32) -> Look {
    Look::of(vec3(r, g, b))
}

/// Orange of its edges.
const FLAME: Vec3 = Vec3::new(0.58, 0.108, 0.010);
const SAND: Vec3 = Vec3::new(0.25, 0.160, 0.090);

fn spiny(s: &Place) -> Look {
    let p = s.p + vec3(300.0 * s.side, 60.0 * s.nth as f32, 0.0);
    let big = cloud(p * 0.085);
    let fine = cloud(p * 0.75);
    let wine = hue(0.190, 0.014, 0.014);
    let dusk = hue(0.070, 0.016, 0.018);
    // Pits, each with a pale speck, are all over it.
    let (d, own) = dots(p * 0.48);
    let pit = smooth(0.34, 0.12, d) * smooth(0.25, 0.5, own);
    let mut c = wine.over(dusk, smooth(-0.15, 0.45, big));
    c.colour *= 1.0 + 0.35 * fine;
    c.lift = 0.12 * fine;
    let around = |u: f32| (u - u.round()).abs();
    match s.part {
        Part::Shell => {
            c = c.over(
                hue(0.32, 0.022, 0.016),
                0.55 * smooth(0.0, 0.4, cloud(p * 0.11 + 9.0)),
            );
            // Silt and turf lie between the thorns.
            let silt = smooth(-0.12, 0.22, cloud(p * 0.16 + 4.0) + 0.25 * fine)
                * smooth(0.36, 0.22, around(s.u));
            let mut mud = Look::of(SAND * (0.75 + 0.5 * cloud(p * 2.1)));
            mud.rough = 0.75;
            mud.lift = 0.35 + 0.45 * cloud(p * 1.6);
            c = c.over(mud, 0.72 * silt * smooth(56.0, 40.0, s.p.z));
            // The groove of the neck, and one before the hind edge.
            let side = around(s.u);
            let neck = (s.p.z - 6.0 - 95.0 * side * side).abs();
            c.lift -= 1.9 * smooth(3.2, 0.4, neck);
            c.colour *= 1.0 - 0.45 * smooth(2.4, 0.3, neck);
            let hem = (s.p.z + 45.0).abs();
            c.lift -= 1.4 * smooth(2.6, 0.4, hem);
            c = c.over(
                Look {
                    rough: 0.7,
                    ..Look::of(FLAME * 0.62)
                },
                0.8 * smooth(1.8, 0.6, hem) * smooth(0.30, 0.20, side),
            );
            // The face is pale, with scarlet.
            let face = smooth(45.0, 53.0, s.p.z);
            let band = smooth(-1.0, 3.0, s.p.y) * smooth(13.0, 9.0, s.p.y);
            c = c.over(
                hue(0.60, 0.36, 0.170),
                0.92 * face * band * smooth(-0.45, 0.0, cloud(p * 0.20)),
            );
            let blot = vec3(s.p.x.abs() - 8.0, 0.9 * (s.p.y - 3.5), 0.0).length() + 1.6 * big;
            c = c.over(
                hue(0.020, 0.010, 0.016),
                0.95 * face * smooth(2.6, 1.9, blot),
            );
            // The bridge between its eyes is ringed like a throat.
            let bridge =
                smooth(9.0, 6.5, s.p.x.abs()) * smooth(6.5, 8.0, s.p.y) * smooth(48.0, 51.0, s.p.z);
            c = c.over(hue(0.44, 0.135, 0.110), 0.9 * bridge);
            c.lift += bridge * 0.35 * (s.p.y * 3.4).sin();
            c.lift += hollow(s.p, [12.5, 13.5, 50.0], 8.2, 2.6);
            let below = smooth(0.30, 0.40, side);
            c = c.over(hue(0.52, 0.27, 0.145), 0.7 * below);
            c.lift += 0.35 * pit * (1.0 - silt);
        }
        Part::Ring => {
            c = c.over(hue(0.31, 0.022, 0.022), 0.6);
            let side = around(s.u);
            let across = s.t - 0.505 - 0.010 * (side * 40.0).sin();
            // A groove full of short hair on either side of the middle.
            let there = smooth(0.030, 0.045, side) * smooth(0.215, 0.195, side);
            let groove = smooth(0.030, 0.014, across.abs()) * there;
            c.lift -= 1.1 * smooth(0.040, 0.016, across.abs()) * there;
            let fur = Look {
                colour: vec3(0.60, 0.250, 0.085)
                    * (0.65
                        + 0.7 * smooth(-0.3, 0.4, cloud(vec3(p.x * 3.4, p.y * 1.2, p.z * 0.6)))),
                rough: 0.8,
                lift: -0.5 + 0.5 * cloud(vec3(p.x * 3.4, p.y * 1.2, p.z * 0.6)),
                clear: 0.0,
            };
            c = c.over(fur, groove);
            let hem = smooth(0.735, 0.765, s.t);
            c = c.over(
                Look {
                    lift: 0.25,
                    ..Look::of(FLAME * vec3(0.75, 0.9, 1.6))
                },
                0.85 * hem,
            );
            c.lift -= 0.7 * smooth(0.020, 0.004, (s.t - 0.715).abs());
            c = c.over(hue(0.70, 0.50, 0.34), 0.55 * pit * (1.0 - groove));
            c = c.over(hue(0.55, 0.33, 0.19), 0.85 * smooth(0.29, 0.34, side));
            c.rough = 0.27 + 0.4 * groove;
        }
        Part::Flap => {
            let edge = smooth(0.70, 0.96, s.t).max(smooth(0.10, 0.02, (s.u - 0.75).abs()));
            c = c.over(Look::of(FLAME), 0.85 * edge);
            c = c.over(hue(0.70, 0.50, 0.34), 0.4 * pit);
        }
        Part::Fan => {
            // Horn at the root and soft rays behind.
            let soft = smooth(0.42, 0.60, s.t + 0.02 * fine);
            let ray = (s.p.x * 5.0 + 0.6 * fine).sin();
            let mut web = hue(0.235, 0.050, 0.055);
            web.lift = 0.10 * ray;
            web.clear = 0.30;
            web.rough = 0.42;
            web.colour *= 1.0 + 0.25 * ray;
            c = c.over(web, soft);
            let band = smooth(0.80, 0.86, s.t) * smooth(0.95, 0.90, s.t);
            c = c.over(hue(0.075, 0.055, 0.11), 0.7 * band);
            c = c.over(Look::of(FLAME), 0.9 * smooth(0.94, 0.97, s.t));
        }
        Part::Paddle => {
            c = hue(0.36, 0.070, 0.045).over(Look::of(FLAME), smooth(0.72, 0.95, s.t));
            c.clear = 0.35;
        }
        Part::Leg => {
            // Dark, with a stripe of flame above and below.
            c = hue(0.085, 0.018, 0.022);
            c.colour *= 1.0 + 0.4 * fine;
            let top = around(s.u + 0.012 * big);
            let stripe = smooth(0.085, 0.055, top).max(0.8 * smooth(0.385, 0.42, top));
            c = c.over(Look::of(FLAME * (1.0 + 0.25 * fine)), 0.96 * stripe);
            let knee = smooth(0.12, 0.02, s.t).max(smooth(0.93, 0.98, s.t));
            c = c.over(hue(0.66, 0.140, 0.030), 0.7 * knee);
            c = c.over(hue(0.52, 0.240, 0.085), 0.35 * pit);
            if s.seg == 3 {
                c = c.over(hue(0.56, 0.170, 0.035), 0.75);
                c = c.over(hue(0.050, 0.022, 0.015), smooth(0.80, 0.90, s.t));
            }
            c.rough = 0.26;
        }
        Part::Base => {
            c = c.over(hue(0.34, 0.062, 0.060), 0.55 + 0.35 * big);
            c = c.over(
                hue(0.64, 0.40, 0.27),
                0.5 * smooth(0.12, 0.02, s.t).max(smooth(0.90, 0.97, s.t)),
            );
            c = c.over(
                hue(0.06, 0.016, 0.018),
                0.7 * smooth(0.18, 0.42, cloud(p * 0.28 + 2.0)),
            );
            c.lift += 0.5 * big;
            if s.nth == 1 {
                c = hue(0.60, 0.150, 0.030);
                c.colour *= 1.0 + 0.3 * fine;
            }
        }
        Part::Whip => {
            // Ring upon ring.
            let turn = if s.nth == 0 { 170.0 } else { 90.0 };
            let ring = (s.t * turn * std::f32::consts::TAU).sin();
            if s.nth == 0 {
                c = hue(0.235, 0.050, 0.040);
                c = c.over(hue(0.40, 0.145, 0.080), 0.6 * smooth(0.0, 0.5, big));
                c.lift = 0.26 * ring * (1.0 - 0.8 * s.t);
            } else {
                c = Look::of(FLAME * 0.9);
                c.lift = 0.05 * ring;
            }
            c.colour *= 1.0 + 0.28 * ring;
        }
        Part::Stalk => {
            c = hue(0.48, 0.130, 0.050).over(hue(0.07, 0.020, 0.020), smooth(-0.1, 0.3, big))
        }
        Part::Eye => c = night(s),
        Part::Thorn => {
            c = hue(0.30, 0.026, 0.018)
                .over(hue(0.46, 0.135, 0.050), 0.8 * smooth(0.35, 0.02, s.t));
            c = c.over(hue(0.026, 0.012, 0.014), smooth(0.18, 0.52, s.t));
            if s.nth == 0 && s.seg == 0 {
                // The horns are banded.
                let band = (s.t * 9.0 + 0.4 * big).sin();
                c = hue(0.150, 0.022, 0.020).over(
                    hue(0.66, 0.22, 0.060),
                    smooth(0.2, 0.7, band) * smooth(0.95, 0.6, s.t),
                );
                c = c.over(hue(0.024, 0.010, 0.012), smooth(0.72, 0.90, s.t));
            }
            c.rough = 0.24;
        }
        Part::Mouth => match s.nth {
            0 => {
                // Scarlet, with two dark eyespots.
                c = hue(0.46, 0.060, 0.030).over(hue(0.56, 0.20, 0.10), smooth(0.0, 0.4, fine));
                let spot = vec3(s.p.x.abs() - 2.6, s.p.y + 1.0, 0.0).length();
                c = c.over(
                    hue(0.045, 0.014, 0.020),
                    smooth(1.5, 1.0, spot + 0.2 * fine),
                );
                c.lift -= 0.5 * smooth(1.6, 0.0, s.p.x.abs());
            }
            2 => c = hue(0.045, 0.014, 0.020),
            3 => c = hue(0.46, 0.24, 0.14).over(hue(0.30, 0.040, 0.030), smooth(0.0, 0.3, big)),
            4 => {
                c = Look {
                    rough: 0.2,
                    ..hue(0.62, 0.48, 0.34)
                }
            }
            _ => {
                c = hue(0.44, 0.150, 0.075).over(hue(0.24, 0.032, 0.030), smooth(-0.1, 0.3, big));
                let top = smooth(0.09, 0.05, around(s.u));
                c = c.over(Look::of(FLAME), 0.8 * top);
                c.lift = 0.10 * fine;
            }
        },
        Part::Hair => {
            c = Look {
                rough: 0.55,
                clear: 0.3,
                ..hue(0.56, 0.240, 0.060)
            }
        }
        _ => {}
    }
    c
}

/// An eye of a thousand facets.
pub(super) fn night(s: &Place) -> Look {
    let mut c = hue(0.010, 0.009, 0.012);
    c.rough = 0.10;
    // Facets in rows, too fine to count.
    let k = 74.0;
    c.lift = 0.006 * ((s.t * k).sin() + (s.u * 2.4 * k).sin());
    c
}

const fn thin(root: [f32; 3], k: f32, foot: [f32; 2], nip: bool) -> Leg {
    Leg {
        root,
        links: [
            link(44.0 * k, 3.7, 4.4),
            link(15.0 * k, 3.4, 3.9),
            link(30.0 * k, 3.2, 3.6),
            link(21.0 * k, 2.4, 2.6),
        ],
        foot,
        nip,
    }
}

/// The American lobster: one claw crushes, the other cuts.
pub static CLAWED: Plan = Plan {
    name: "lobster",
    shell: &[
        [-52.0, 0.0, 0.0, 0.0, 0.0],
        [-52.0, 0.0, 24.0, 22.0, 16.0],
        [-48.0, 0.0, 28.0, 26.0, 20.0],
        [-34.0, 0.0, 30.0, 28.0, 22.0],
        [-14.0, 0.0, 30.5, 28.5, 23.0],
        [6.0, 0.0, 29.0, 27.0, 23.0],
        [24.0, 0.0, 26.0, 23.5, 21.0],
        [38.0, 0.0, 21.0, 18.5, 18.0],
        [48.0, 0.0, 14.0, 12.0, 14.0],
        [54.0, 0.5, 8.0, 6.5, 9.0],
        [56.0, 1.0, 0.0, 0.0, 0.0],
    ],
    full: 0.95,
    high: 38.0,
    nose: 0.07,
    thorns: &[
        // The beak between its eyes, and the teeth beside.
        thorn(0.820, 0.0, [0.0, 0.10, 1.0], 27.0, 4.6),
        thorn(0.830, 0.090, [0.42, 0.22, 1.0], 9.0, 2.0),
        thorn(0.790, 0.090, [0.38, 0.22, 1.0], 8.0, 2.0),
        thorn(0.740, 0.095, [0.25, 0.25, 1.0], 6.5, 2.0),
        thorn(0.800, 0.210, [0.45, 0.10, 1.0], 8.0, 2.4),
    ],
    rough: (0, 0.0),
    tail: Some(Tail {
        rings: [
            [17.0, 26.0, 21.0, 10.0],
            [21.0, 27.0, 21.0, 10.0],
            [20.0, 26.5, 20.5, 10.0],
            [20.0, 25.5, 19.5, 9.5],
            [19.0, 24.0, 18.0, 9.0],
            [21.0, 21.5, 16.0, 8.0],
        ],
        curl: [0.04, 0.06, 0.08, 0.10, 0.10, 0.06],
        flap: 17.0,
        fan: [[34.0, 12.0], [37.0, 14.5]],
        spread: 0.46,
        paddle: 20.0,
    }),
    claw: Some(Claw {
        root: [15.0, -14.0, 32.0],
        arm: [
            link(48.0, 9.0, 11.0),
            link(25.0, 10.5, 12.0),
            link(118.0, 15.0, 25.0),
        ],
        palm: 0.50,
        ways: [[0.62, 0.08, 0.80], [0.42, -0.10, 0.90], [-0.10, -0.10, 1.0]],
        open: 0.30,
        other: 0.90,
        knobs: (13, 2.7),
        hook: 0.42,
    }),
    legs: &[
        thin([17.0, -17.0, 20.0], 1.05, [66.0, 62.0], true),
        thin([19.0, -18.0, 6.0], 1.10, [84.0, 30.0], true),
        thin([20.0, -18.0, -8.0], 1.06, [86.0, -10.0], false),
        thin([19.0, -17.0, -22.0], 1.00, [74.0, -50.0], false),
    ],
    feelers: &[
        Feeler {
            root: [9.0, -3.0, 50.0],
            base: [[9.0, 4.8], [8.0, 4.0], [9.0, 3.1]],
            way: [0.42, 0.10, 1.0],
            whip: [235.0, 1.7],
            whips: 1,
            bend: [0.62, 0.55, -0.25],
        },
        Feeler {
            root: [3.8, 0.0, 55.0],
            base: [[8.0, 1.9], [6.0, 1.6], [5.0, 1.4]],
            way: [0.22, 0.12, 1.0],
            whip: [46.0, 0.75],
            whips: 2,
            bend: [0.40, 0.35, 0.0],
        },
    ],
    eye: Eye {
        root: [6.5, 7.0, 51.0],
        way: [0.70, 0.35, 0.75],
        stalk: 5.0,
        ball: 3.6,
        oval: 0.95,
    },
    mouth: ([6.5, -14.0, 36.0], 40.0, 3.4),
    doors: false,
    plates: &[
        plate(0, [0.0, -6.0, 52.0], [5.6, 3.2, 4.0], 0.3),
        plate(3, [0.0, -10.5, 48.5], [4.6, 3.0, 4.0], 0.5),
        plate(4, [2.6, -13.0, 46.0], [2.4, 3.0, 3.4], 0.2),
    ],
    scale: [17.0, 4.2],
    hairy: 0.8,
    paint: clawed,
    sideways: false,
    house: None,
};

fn clawed(s: &Place) -> Look {
    let p = s.p
        + vec3(
            300.0 * s.side,
            70.0 * s.nth as f32 + 31.0 * s.seg as f32,
            0.0,
        );
    let big = cloud(p * 0.075);
    let torn = cloud(p * 0.26 + 0.6 * cloud(p * 0.5));
    let fine = cloud(p * 0.9);
    let around = (s.u - s.u.round()).abs();
    // Rust under a coat of bottle green and black that is worn through.
    let rust = hue(0.36, 0.085, 0.018);
    let mut c = rust;
    c.colour *= 1.0 + 0.30 * fine;
    let mut dark = hue(0.040, 0.046, 0.030).over(hue(0.018, 0.022, 0.026), smooth(-0.2, 0.4, big));
    dark.colour *= 1.0 + 0.30 * fine;
    let worn = |much: f32| smooth(much + 0.16, much - 0.10, torn + 0.4 * big);
    let (d, own) = dots(p * 0.62);
    let pit = smooth(0.30, 0.12, d) * smooth(0.4, 0.6, own);
    match s.part {
        Part::Shell => {
            c = c.over(dark, 0.97 * worn(0.42) * smooth(0.38, 0.22, around));
            // The groove of the neck runs down and forward on each side.
            let neck = (s.p.z - 4.0 - 150.0 * (around - 0.02).max(0.0).powi(2)).abs();
            let there = smooth(0.33, 0.26, around);
            c.lift -= 1.7 * smooth(2.6, 0.3, neck) * there;
            c.colour *= 1.0 - 0.5 * smooth(1.8, 0.2, neck) * there;
            c.lift -= 0.45 * smooth(0.0045, 0.0010, around) * smooth(4.0, 0.0, s.p.z);
            c.lift -= 1.0 * smooth(1.8, 0.3, (s.p.z + 45.0).abs());
            c = c.over(hue(0.46, 0.215, 0.090), 0.75 * smooth(0.30, 0.40, around));
            c.lift -= 0.22 * pit;
            c.lift += hollow(s.p, [6.8, 7.4, 52.0], 5.4, 2.0);
        }
        Part::Ring => {
            c = c.over(dark, 0.96 * worn(0.38) * smooth(0.36, 0.22, around));
            c.lift -= 0.8 * smooth(0.018, 0.004, (s.t - 0.36).abs())
                + 0.4 * smooth(0.018, 0.004, (s.t - 0.71).abs());
            c = c.over(rust, 0.8 * smooth(0.735, 0.765, s.t));
            c = c.over(hue(0.66, 0.38, 0.20), 0.8 * smooth(0.29, 0.35, around));
            c.lift -= 0.12 * pit;
            c.rough = 0.26;
        }
        Part::Flap => c = c.over(dark, 0.9 * worn(0.10) * smooth(0.85, 0.55, s.t)),
        Part::Fan => {
            c = c.over(dark, 0.93 * worn(0.22) * smooth(0.90, 0.80, s.t));
            c = c.over(hue(0.62, 0.26, 0.070), smooth(0.88, 0.94, s.t));
            c.lift += 0.12 * (s.p.x * 3.2).sin() * smooth(0.5, 0.8, s.t);
            c.clear = 0.08;
            c.rough = 0.48;
        }
        Part::Paddle if s.nth == 9 => c = rust.over(dark, 0.9 * worn(0.2)),
        Part::Paddle => {
            c = Look {
                clear: 0.35,
                ..hue(0.52, 0.170, 0.075)
            }
        }
        Part::Arm | Part::Hand | Part::Finger => {
            c = c.over(
                dark,
                0.94 * worn(if s.seg == 3 { 0.26 } else { 0.32 })
                    * smooth(0.46, 0.30, around + 0.10 * big),
            );
            // Orange below, speckles above, scarlet at the tips.
            c = c.over(hue(0.62, 0.225, 0.045), 0.75 * smooth(0.36, 0.48, around));
            c = c.over(hue(0.62, 0.30, 0.085), 0.55 * pit);
            c.lift += 0.35 * big - 0.30 * pit;
            let tip = match s.part {
                Part::Hand => smooth(0.86, 0.97, s.t),
                Part::Finger => smooth(0.80, 0.96, s.t),
                _ => 0.0,
            };
            c = c.over(hue(0.62, 0.050, 0.026), 0.85 * tip);
            c.rough = 0.25;
        }
        Part::Knob => {
            c = Look {
                rough: 0.25,
                ..hue(0.80, 0.66, 0.50)
            }
        }
        Part::Leg => {
            c = hue(0.56, 0.200, 0.050).over(dark, 0.94 * worn(0.24) * smooth(0.40, 0.25, around));
            let joint = smooth(0.10, 0.02, s.t).max(smooth(0.92, 0.98, s.t));
            c = c.over(hue(0.62, 0.085, 0.030), 0.8 * joint);
            if s.seg == 3 {
                c = c.over(hue(0.55, 0.115, 0.032), 0.8);
            }
            c.rough = 0.28;
        }
        Part::Base => c = c.over(dark, 0.85 * worn(0.15)),
        Part::Whip => {
            let ring = (s.t * if s.nth == 0 { 190.0 } else { 70.0 } * std::f32::consts::TAU).sin();
            c = hue(0.52, 0.050, 0.026);
            c.colour *= 1.0 + 0.25 * ring;
            c.lift = 0.06 * ring * (1.0 - s.t);
        }
        Part::Stalk => c = dark,
        Part::Eye => c = night(s),
        Part::Thorn => {
            c = rust
                .over(dark, smooth(0.75, 0.35, s.t))
                .over(hue(0.70, 0.10, 0.035), smooth(0.72, 0.95, s.t))
        }
        Part::Mouth if s.nth == 4 => {
            c = Look {
                rough: 0.2,
                ..hue(0.62, 0.50, 0.36)
            }
        }
        Part::Mouth => {
            c = hue(0.36, 0.110, 0.034).over(dark, 0.8 * worn(0.0));
        }
        Part::Hair => {
            c = Look {
                rough: 0.55,
                clear: 0.3,
                ..hue(0.42, 0.250, 0.110)
            }
        }
    }
    c
}
