//! Crabs: the shell is broad, and the tail lies folded under it.

use super::lobster::night;
use super::{
    Claw, Eye, Feeler, Leg, Look, Part, Place, Plan, cloud, dots, hollow, link, plate, thorn,
};
use crate::coat::smooth;
use bevy_math::vec3;

fn hue(r: f32, g: f32, b: f32) -> Look {
    Look::of(vec3(r, g, b))
}

const fn digger(root: [f32; 3], k: f32, foot: [f32; 2]) -> Leg {
    Leg {
        root,
        links: [
            link(60.0 * k, 6.4 * k, 8.8 * k),
            link(25.0 * k, 6.0 * k, 7.8 * k),
            link(32.0 * k, 5.6 * k, 7.2 * k),
            link(41.0 * k, 3.8 * k, 5.2 * k),
        ],
        foot,
        nip: false,
    }
}

/// The Dungeness crab of the sandy bottoms from Alaska to Monterey.
pub static DUNGENESS: Plan = Plan {
    name: "dungeness",
    shell: &[
        [-58.0, -2.0, 0.0, 0.0, 0.0],
        [-58.0, -2.0, 24.0, 5.0, 12.0],
        [-51.0, -1.0, 36.0, 11.0, 19.0],
        [-42.0, 0.0, 47.0, 15.0, 25.0],
        [-30.0, 0.0, 62.0, 18.5, 28.0],
        [-17.0, 0.0, 77.0, 21.0, 32.0],
        [-7.0, 0.0, 85.5, 21.0, 32.0],
        [3.0, 0.0, 87.5, 21.5, 32.0],
        [14.0, 0.0, 84.5, 20.5, 32.0],
        [24.0, 0.0, 78.5, 19.5, 32.0],
        [33.0, 0.0, 70.0, 17.0, 32.0],
        [42.0, 0.0, 57.0, 14.0, 31.0],
        [48.0, 0.0, 43.0, 10.0, 26.0],
        [52.0, 0.0, 30.0, 7.5, 21.0],
        [54.5, 0.0, 17.0, 5.0, 14.0],
        [55.5, 0.0, 0.0, 0.0, 0.0],
    ],
    full: 1.28,
    high: 37.0,
    nose: 0.10,
    fork: None,
    thorns: &[
        // Ten teeth from the widest place to the eye.
        thorn(0.470, 0.247, [1.0, 0.05, 0.28], 6.0, 2.2),
        thorn(0.520, 0.246, [1.0, 0.05, 0.6], 3.9, 2.4),
        thorn(0.565, 0.245, [0.95, 0.05, 0.65], 3.7, 2.2),
        thorn(0.607, 0.244, [0.9, 0.05, 0.7], 3.6, 2.2),
        thorn(0.650, 0.243, [0.85, 0.05, 0.75], 3.4, 2.0),
        thorn(0.690, 0.242, [0.75, 0.05, 0.8], 3.2, 1.9),
        thorn(0.727, 0.241, [0.65, 0.05, 0.9], 3.1, 1.9),
        thorn(0.765, 0.240, [0.55, 0.05, 1.0], 2.9, 1.7),
        thorn(0.800, 0.239, [0.45, 0.05, 1.0], 2.7, 1.6),
        thorn(0.835, 0.238, [0.35, 0.05, 1.0], 2.5, 1.4),
        thorn(0.915, 0.170, [0.2, 0.15, 1.0], 2.2, 1.3),
        thorn(0.950, 0.080, [0.1, 0.15, 1.0], 2.0, 1.2),
        thorn(0.950, 0.0, [0.0, 0.15, 1.0], 2.6, 1.2),
    ],
    rough: (0, 0.0),
    tail: None,
    claw: Some(Claw {
        root: [38.0, -15.0, 28.0],
        arm: [
            link(42.0, 9.0, 11.0),
            link(31.0, 11.5, 13.0),
            link(80.0, 9.6, 14.6),
        ],
        palm: 0.50,
        ways: [[0.95, 0.12, 0.12], [0.42, -0.06, 1.0], [-0.48, -0.24, 0.90]],
        open: 0.32,
        other: 1.0,
        knobs: (8, 2.0),
        hook: 0.55,
    }),
    legs: &[
        digger([44.0, -20.0, 18.0], 1.00, [182.0, 40.0]),
        digger([47.0, -20.0, 0.0], 1.06, [195.0, -8.0]),
        digger([44.0, -20.0, -19.0], 1.00, [178.0, -62.0]),
        digger([35.0, -18.0, -35.0], 0.86, [136.0, -112.0]),
    ],
    feelers: &[
        Feeler {
            root: [11.6, -1.6, 53.0],
            base: [[2.6, 1.5], [2.0, 1.1], [1.8, 0.8]],
            way: [0.35, 0.45, 1.0],
            whip: [9.0, 0.40],
            whips: 1,
            bend: [0.55, 0.30, 0.0],
        },
        Feeler {
            root: [5.0, 0.2, 53.6],
            base: [[3.0, 1.7], [2.6, 1.3], [2.6, 0.95]],
            way: [0.12, 1.0, 0.75],
            whip: [9.0, 0.7],
            whips: 1,
            bend: [0.10, 0.15, 0.0],
        },
    ],
    eye: Eye {
        root: [19.8, -1.5, 45.6],
        way: [0.30, 0.45, 1.0],
        stalk: 6.0,
        ball: 4.5,
        oval: 1.0,
    },
    mouth: ([13.0, -13.5, 45.0], 30.0, 6.2),
    doors: true,
    plates: &[
        // Doors in two leaves, the rods beside them, the feet between, the
        // lids beside the eyes, and the sill.
        plate(0, [10.6, -13.0, 52.8], [6.7, 6.7, 2.7], 0.34).splayed(-0.30),
        plate(0, [11.6, -23.6, 47.6], [8.2, 5.8, 2.4], 0.70).splayed(-0.42),
        plate(1, [21.2, -19.6, 47.4], [2.5, 7.4, 2.4], 0.55).splayed(0.38),
        plate(2, [2.7, -11.6, 54.4], [1.5, 2.5, 1.5], 0.2),
        plate(2, [2.6, -16.2, 53.2], [1.45, 2.5, 1.5], 0.3),
        plate(2, [2.4, -21.0, 51.0], [1.2, 2.7, 1.3], 0.5),
        plate(4, [16.4, 1.0, 53.4], [3.2, 3.5, 2.6], 0.1).splayed(-0.35),
        plate(3, [0.0, -5.4, 54.6], [4.4, 1.7, 1.5], 0.0),
    ],
    scale: [0.0, 0.0],
    hairy: 0.35,
    moss: 0,
    paint: dungeness,
    sideways: true,
    house: None,
};

fn dungeness(s: &Place) -> Look {
    let p = s.p
        + vec3(
            300.0 * s.side,
            80.0 * s.nth as f32 + 31.0 * s.seg as f32,
            0.0,
        );
    let big = cloud(p * 0.050);
    let mid = cloud(p * 0.16);
    let fine = cloud(p * 0.9);
    let around = (s.u - s.u.round()).abs();
    let mut c = hue(0.60, 0.285, 0.105);
    c.colour *= 1.0 + 0.22 * mid + 0.12 * fine;
    // Grains stand on it like on fine leather.
    let (d, own) = dots(p * 0.80);
    let grain = smooth(0.42, 0.10, d);
    let plum = hue(0.095, 0.036, 0.048);
    match s.part {
        Part::Shell => {
            let x = s.p.x.abs();
            let above = smooth(0.262, 0.236, around);
            // Tan in the middle, dusky plum towards the rim.
            let out = (x / 84.0).powi(2) + (s.p.z / 60.0).powi(2);
            c = hue(0.250, 0.138, 0.096).over(
                hue(0.150, 0.070, 0.074),
                smooth(0.25, 0.95, out + 0.25 * big),
            );
            c = c.over(plum, 0.45 * smooth(0.05, 0.6, big + 0.4 * mid));
            // Pale dots along the lines that part its lobes.
            let lobe = |cx: f32, cz: f32, rx: f32, rz: f32| {
                let (dx, dz) = ((x - cx) / rx, (s.p.z - cz) / rz);
                1.0 - (dx * dx + dz * dz).sqrt()
            };
            let mounds = [
                lobe(0.0, 18.0, 13.0, 15.0),
                lobe(19.0, 22.0, 14.0, 13.0),
                lobe(0.0, -8.0, 17.0, 12.0),
                lobe(37.0, 12.0, 16.0, 11.0),
                lobe(40.0, -14.0, 25.0, 14.0),
                lobe(0.0, -33.0, 17.0, 12.0),
            ];
            let near = mounds.iter().copied().fold(-1.0f32, f32::max);
            let seam = smooth(0.16, 0.02, near.abs());
            c.colour *= 1.0 - 0.10 * seam;
            // A chain of cream spots bends over each shoulder.
            let arc = (vec3(x - 33.0, 0.0, (s.p.z - 17.0) * 1.5).length() - 15.0).abs();
            let (e, k) = dots(p * 0.30);
            c = c.over(
                hue(0.72, 0.56, 0.42),
                0.85 * smooth(0.44, 0.32, e)
                    * smooth(0.35, 0.5, k)
                    * smooth(4.5, 2.0, arc)
                    * smooth(8.0, 14.0, s.p.z),
            );
            // Fine dark grains all over, as if peppered.
            let (g, own2) = dots(p * 1.7);
            c = c.over(
                hue(0.060, 0.028, 0.034),
                0.70 * smooth(0.46, 0.26, g) * smooth(0.10, 0.4, own2),
            );
            c.lift += 0.05 * grain * (0.5 + own);
            c.colour *= 1.0 + 0.20 * mid + 0.10 * fine;
            c.lift += 1.5 * smooth(-0.35, 0.65, near);
            // Silt has settled on the back.
            let silt =
                smooth(0.05, 0.40, cloud(p * 0.09 + 8.0)) * smooth(60.0, 10.0, x + s.p.z.max(0.0));
            c = c.over(
                Look {
                    rough: 0.8,
                    lift: c.lift + 0.15 * fine,
                    ..hue(0.27, 0.205, 0.135)
                },
                0.25 * silt,
            );
            // The face is pale up to the brow, mottled with plum.
            let brow = smooth(27.0, 22.0, x) * smooth(44.0, 48.0, s.p.z);
            let above = above * (1.0 - brow * smooth(6.0, 4.4, s.p.y + 0.8 * mid));
            let mut below = hue(0.70, 0.630, 0.490);
            below.colour *= 1.0 + 0.12 * mid;
            below.lift = 0.22 * grain * smooth(-0.1, 0.3, big);
            below = below.over(
                plum,
                0.7 * brow * smooth(-3.5, -1.5, s.p.y) * smooth(0.05, 0.25, cloud(p * 0.45)),
            );
            // The frame round the doors.
            let frame =
                smooth(23.6, 22.6, x) * smooth(-0.5, -1.5, s.p.y) * smooth(39.0, 43.0, s.p.z);
            below = below.over(hue(0.40, 0.270, 0.120), 0.8 * frame);
            below.lift -= 3.4 * frame;
            let rim = smooth(0.9, 0.2, (x - 24.3).abs())
                * smooth(-0.5, -1.5, s.p.y)
                * smooth(35.0, 41.0, s.p.z);
            below.lift += 0.7 * rim;
            // Folds run out from it under the rim of the shell.
            let fold = (s.p.y + 5.0 - 0.055 * x + 0.5 * mid).abs();
            below.lift -= 0.5 * smooth(0.8, 0.1, fold) * smooth(24.0, 27.0, x);
            below = below.over(
                hue(0.50, 0.390, 0.230),
                0.40 * smooth(0.1, 0.4, cloud(p * vec3(0.07, 0.22, 0.12))),
            );
            c = below.over(c, above);
            // The eyes lie in china bowls, and the whole rim is beaded.
            let bowl = vec3(x, s.p.y, s.p.z).distance(vec3(21.6, 1.5, 53.0)) / 7.2;
            c = c.over(hue(0.36, 0.290, 0.215), smooth(1.04, 0.94, bowl));
            let edge = smooth(0.010, 0.003, (around - 0.244).abs()).max(smooth(
                0.09,
                0.03,
                (bowl - 1.06).abs(),
            )) * smooth(-20.0, -5.0, s.p.z);
            let (e, _) = dots(p * 0.85);
            c = c.over(hue(0.42, 0.170, 0.075), 0.8 * edge * smooth(0.50, 0.30, e));
            c.lift += 0.55 * edge * smooth(0.50, 0.15, e);
            c.lift += hollow(s.p, [21.6, 1.5, 53.0], 7.2, 5.0);
            c.rough = 0.33;
        }
        Part::Arm | Part::Hand | Part::Finger => {
            let dark = smooth(0.24, 0.06, around + 0.12 * mid);
            c = hue(0.62, 0.44, 0.27)
                .over(hue(0.60, 0.215, 0.070), 0.85 * smooth(0.42, 0.18, around));
            // Plum grains, thick on the wrist and thin on the hand.
            let (g, _) = dots(p * 0.75);
            let net = smooth(0.62, 0.30, g);
            let much = if s.part == Part::Arm { 0.95 } else { 0.55 };
            c = c.over(hue(0.200, 0.060, 0.075), much * dark * (0.25 + 0.75 * net));
            // Ridges of grains run along the hand.
            let rows = ((around * 31.0).sin()).max(0.0).powi(4);
            c.lift = 0.85 * rows * smooth(0.55, 0.2, d) + 0.12 * grain;
            c = c.over(hue(0.70, 0.46, 0.32), 0.55 * rows * smooth(0.55, 0.2, d));
            let white = if s.part == Part::Hand {
                smooth(0.55, 0.72, s.t)
            } else if s.part == Part::Finger {
                smooth(0.10, 0.45, s.t)
            } else {
                0.0
            };
            c = c.over(
                Look {
                    rough: 0.25,
                    ..hue(0.56, 0.45, 0.32)
                },
                0.90 * white,
            );
            c.colour *= 1.0 + 0.10 * fine;
        }
        Part::Knob => {
            c = Look {
                rough: 0.2,
                ..hue(0.60, 0.50, 0.38)
            }
        }
        Part::Leg => {
            // Orange above in blots, cream on the flanks, plum along the ridges.
            let blot = smooth(0.40, 0.10, around + 0.22 * mid + 0.10 * big);
            c = hue(0.66, 0.520, 0.330).over(hue(0.60, 0.200, 0.055), 0.92 * blot);
            let ridge = smooth(0.045, 0.012, (around - 0.13 + 0.02 * mid).abs());
            c = c.over(
                hue(0.300, 0.070, 0.050),
                0.65 * ridge * f32::from(u8::from(s.seg < 3)),
            );
            let (e, _) = dots(p * 0.55);
            c = c.over(hue(0.34, 0.085, 0.040), 0.5 * blot * smooth(0.45, 0.25, e));
            c.lift = 0.10 * grain;
            if s.seg == 3 {
                // Grooves run to the point.
                let rib = (s.u * std::f32::consts::TAU * 5.0).sin();
                c.lift = 0.22 * rib;
                c.colour *= 1.0 + 0.10 * rib;
                c = c.over(hue(0.130, 0.055, 0.025), smooth(0.84, 0.95, s.t));
            }
            let joint = smooth(0.06, 0.01, s.t).max(smooth(0.95, 0.99, s.t));
            c = c.over(hue(0.70, 0.40, 0.22), 0.7 * joint);
            c.colour *= 1.0 + 0.10 * fine;
        }
        Part::Thorn => {
            c = hue(0.42, 0.190, 0.100).over(hue(0.80, 0.66, 0.50), smooth(0.45, 0.80, s.t))
        }
        Part::Mouth => {
            // The leaves are china white, amber at their rims.
            c = hue(0.60, 0.520, 0.370).over(hue(0.66, 0.60, 0.48), smooth(-0.2, 0.3, mid));
            let top = smooth(0.80, 0.97, s.t);
            let rim = smooth(0.70, 0.98, (2.0 * s.t - 1.0).abs()).max(smooth(
                0.09,
                0.02,
                (around - 0.25).abs(),
            ));
            c = c.over(hue(0.54, 0.330, 0.120), 0.65 * rim);
            let (e, _) = dots(p * 0.62);
            if s.nth == 0 {
                c = c.over(hue(0.20, 0.060, 0.035), 0.85 * top * smooth(0.40, 0.28, e));
            }
            if s.nth == 4 {
                let blot = smooth(0.0, 0.16, cloud(p * 0.42 + 3.0));
                c = c.over(hue(0.130, 0.040, 0.065), 0.9 * blot);
            }
            c.lift = 0.07 * grain + 0.10 * mid;
            c.rough = 0.28;
        }
        Part::Base | Part::Whip => {
            // Pale rings with plum between.
            let ring =
                (s.t * std::f32::consts::TAU * if s.part == Part::Whip { 9.0 } else { 1.0 }).cos();
            c = hue(0.60, 0.510, 0.400).over(
                hue(0.170, 0.070, 0.090),
                0.75 * smooth(0.3, 0.9, ring + 0.5 * fine),
            );
        }
        Part::Stalk => c = hue(0.52, 0.360, 0.230).over(plum, 0.6 * smooth(0.1, 0.3, fine)),
        Part::Eye => {
            c = Look {
                rough: 0.10,
                ..hue(0.066, 0.072, 0.050)
            }
            .over(night(s), 0.3)
        }
        Part::Hair => {
            c = Look {
                rough: 0.6,
                clear: 0.3,
                ..hue(0.34, 0.215, 0.110)
            }
        }
        _ => {}
    }
    c
}

const fn sprinter(root: [f32; 3], k: f32, foot: [f32; 2]) -> Leg {
    Leg {
        root,
        links: [
            link(40.0 * k, 2.9, 8.6 * k),
            link(17.0 * k, 2.8, 6.2 * k),
            link(26.0 * k, 2.3, 4.6 * k),
            link(17.0 * k, 1.8, 2.8 * k),
        ],
        foot,
        nip: false,
    }
}

/// Sally Lightfoot, which runs over the wet rocks of the Sea of Cortez.
pub static SALLY: Plan = Plan {
    name: "sallylightfoot",
    shell: &[
        [-33.0, 0.0, 0.0, 0.0, 0.0],
        [-33.0, 0.0, 17.0, 4.0, 7.0],
        [-29.0, 0.0, 24.0, 8.0, 11.0],
        [-18.0, 0.0, 33.0, 11.0, 13.0],
        [-4.0, 0.0, 38.0, 12.0, 14.0],
        [8.0, 0.0, 37.5, 11.5, 14.0],
        [19.0, 0.0, 33.0, 10.5, 13.5],
        [25.0, 0.0, 31.5, 9.5, 14.0],
        [28.5, -0.5, 29.0, 8.4, 13.6],
        [30.6, -1.0, 24.0, 6.4, 11.6],
        [31.2, -1.5, 0.0, 0.0, 0.0],
    ],
    full: 0.96,
    high: 32.0,
    nose: 0.14,
    fork: None,
    thorns: &[
        // A tooth beside each eye.
        thorn(0.760, 0.235, [0.7, 0.2, 1.0], 5.0, 2.2),
        thorn(0.700, 0.240, [0.8, 0.1, 1.0], 4.0, 2.2),
    ],
    rough: (0, 0.0),
    tail: None,
    claw: Some(Claw {
        root: [15.0, -7.0, 20.0],
        arm: [
            link(23.0, 5.6, 6.6),
            link(13.5, 6.4, 6.6),
            link(39.0, 7.2, 10.8),
        ],
        palm: 0.58,
        ways: [
            [0.74, -0.05, 0.66],
            [0.10, -0.50, 0.90],
            [-0.34, -0.95, 0.42],
        ],
        open: 0.36,
        other: 1.0,
        knobs: (4, 1.3),
        hook: 0.60,
    }),
    legs: &[
        sprinter([21.0, -7.0, 12.0], 1.06, [88.0, 50.0]),
        sprinter([24.0, -7.0, 2.0], 1.21, [110.0, 16.0]),
        sprinter([24.0, -7.0, -9.0], 1.21, [107.0, -30.0]),
        sprinter([19.0, -7.0, -19.0], 1.04, [80.0, -68.0]),
    ],
    feelers: &[Feeler {
        root: [9.6, -3.0, 30.6],
        base: [[2.4, 1.0], [2.0, 0.8], [2.0, 0.7]],
        way: [0.35, 0.10, 1.0],
        whip: [9.0, 0.32],
        whips: 1,
        bend: [0.60, 0.30, 0.0],
    }],
    eye: Eye {
        root: [17.6, 3.6, 26.6],
        way: [0.50, 0.86, 0.34],
        stalk: 4.6,
        ball: 3.1,
        oval: 1.55,
    },
    mouth: ([4.6, -8.0, 28.5], 12.5, 3.6),
    doors: true,
    plates: &[
        // The black brow of four lobes hangs between its eyes.
        plate(5, [3.4, 4.2, 30.4], [4.0, 4.8, 3.6], 0.30),
        plate(5, [10.2, 4.2, 29.6], [4.1, 4.6, 3.6], 0.30),
        plate(5, [6.4, 0.9, 31.2], [7.6, 2.2, 2.2], 0.30),
        // Sill, doors in two leaves, and rods.
        plate(3, [0.0, -2.0, 31.6], [4.2, 1.5, 1.2], 0.0),
        plate(3, [6.4, -1.2, 31.2], [2.1, 1.1, 1.1], 0.0),
        plate(0, [3.4, -6.6, 31.0], [2.2, 2.4, 1.3], 0.15),
        plate(0, [3.6, -11.4, 30.0], [1.9, 2.3, 1.3], 0.30),
        plate(1, [6.2, -9.0, 30.4], [0.55, 4.8, 0.9], 0.22),
        plate(2, [0.9, -8.6, 30.8], [0.6, 2.6, 0.8], 0.2),
    ],
    scale: [0.0, 0.0],
    hairy: 0.45,
    moss: 0,
    paint: sally,
    sideways: true,
    house: None,
};

fn sally(s: &Place) -> Look {
    let p = s.p
        + vec3(
            300.0 * s.side,
            80.0 * s.nth as f32 + 31.0 * s.seg as f32,
            0.0,
        );
    let big = cloud(p * 0.11);
    let mid = cloud(p * 0.34);
    let fine = cloud(p * 1.7);
    let around = (s.u - s.u.round()).abs();
    let blood = hue(0.29, 0.012, 0.012);
    let ember = hue(0.52, 0.085, 0.010);
    let ice = hue(0.21, 0.43, 0.52);
    let (d, own) = dots(p * 0.42);
    let speck = smooth(0.34, 0.20, d + 0.10 * fine) * smooth(0.30, 0.45, own);
    let mut c = blood;
    match s.part {
        Part::Shell => {
            let x = s.p.x.abs();
            // Night blue in the middle, wine at the rim, with slanting lines
            // down the flanks and drops of pale blue and gold.
            c = hue(0.020, 0.030, 0.070).over(hue(0.115, 0.016, 0.022), smooth(-0.1, 0.4, big));
            let slant = (s.p.z * 1.25 - x * 0.62 + 1.2 * mid).sin();
            let flank = smooth(13.0, 24.0, x) * smooth(24.0, 12.0, s.p.z);
            c = c.over(
                hue(0.62, 0.155, 0.030),
                0.85 * flank * smooth(0.55, 0.85, slant),
            );
            c.lift = 0.30 * flank * slant;
            c = c.over(
                hue(0.55, 0.62, 0.62).over(hue(0.76, 0.50, 0.12), smooth(0.55, 0.75, own)),
                0.9 * speck * smooth(1.0, 0.4, flank + 0.2),
            );
            c = c.over(
                ember,
                0.65 * smooth(0.12, 0.40, cloud(p * 0.16 + 6.0)) * smooth(30.0, 10.0, x),
            );
            // Cheeks of old gold; in each a window of pale blue.
            let face = smooth(24.0, 27.5, s.p.z).max(smooth(0.245, 0.285, around));
            let mut cheek =
                hue(0.46, 0.155, 0.014).over(hue(0.33, 0.060, 0.010), smooth(-0.1, 0.35, mid));
            let y = s.p.y + 0.6 * mid;
            // The window narrows toward the mouth.
            let wide = 0.52 * (x - 7.0);
            let window = smooth(8.0, 9.5, x)
                * smooth(21.0, 19.0, x + 0.5 * y)
                * smooth(0.6, -0.6, (y + 4.6).abs() - wide.min(4.6));
            cheek = cheek.over(ice, 0.95 * window);
            cheek = cheek.over(
                hue(0.46, 0.155, 0.014),
                0.9 * smooth(1.6, 0.9, vec3(x - 15.0, 0.6 * (y + 2.0), 0.0).length()),
            );
            cheek = cheek.over(
                ice,
                0.7 * smooth(0.05, 0.3, cloud(p * 0.13 + 3.0)) * smooth(-9.0, -11.0, y),
            );
            // A sharp fold parts the cheek below, and one runs up its side.
            let fold = (y + 9.6 - 0.10 * x).abs();
            cheek.lift = -0.8 * smooth(0.7, 0.1, fold) * smooth(7.0, 8.5, x);
            cheek = cheek.over(
                hue(0.28, 0.018, 0.010),
                0.8 * smooth(1.0, 0.3, fold) * smooth(7.0, 8.5, x),
            );
            // Within the frame of the mouth it is dark and sunk.
            let frame = smooth(7.6, 6.8, x) * smooth(-2.2, -3.2, s.p.y) * smooth(20.0, 27.0, s.p.z);
            cheek = cheek.over(hue(0.060, 0.020, 0.012), 0.95 * frame);
            cheek.lift -= 1.6 * frame;
            c = c.over(
                cheek,
                face * smooth(0.10, 0.16, around).max(smooth(3.0, 0.0, s.p.y)),
            );
            c.lift += hollow(s.p, [17.8, 5.2, 28.6], 5.0, 1.8);
            c.lift += 0.10 * fine;
        }
        Part::Arm => {
            c = ember
                .over(ice, 0.9 * smooth(0.05, 0.35, mid))
                .over(blood, 0.8 * smooth(0.30, 0.08, around));
            c = c.over(hue(0.78, 0.55, 0.16), 0.7 * speck);
        }
        Part::Hand | Part::Finger => {
            c = hue(0.205, 0.008, 0.007).over(hue(0.105, 0.005, 0.009), smooth(-0.15, 0.35, big));
            c = c.over(hue(0.32, 0.036, 0.018), 0.35 * smooth(0.0, 0.4, mid));
            // Fine pits and low folds.
            let (e, k) = dots(p * 0.95);
            c.lift = 0.16 * mid + 0.05 * fine - 0.14 * smooth(0.30, 0.10, e) * smooth(0.4, 0.6, k);
            c = c.over(
                hue(0.46, 0.110, 0.075),
                0.5 * smooth(0.20, 0.10, e) * smooth(0.7, 0.8, k),
            );
            let tip = if s.part == Part::Hand {
                smooth(0.90, 0.98, s.t)
            } else {
                smooth(0.84, 0.97, s.t)
            };
            c = c.over(hue(0.70, 0.44, 0.34), 0.8 * tip);
            c.rough = 0.18;
        }
        Part::Knob => c = hue(0.72, 0.30, 0.20),
        Part::Leg => {
            c = ember.over(
                blood,
                smooth(
                    -0.15,
                    0.30,
                    big + 0.6 * (s.t - 0.5) * f32::from(u8::from(s.seg != 3)),
                ),
            );
            c = c.over(hue(0.30, 0.020, 0.010), 0.62);
            // Dusky between the drops, with short dark dashes along it.
            c = c.over(
                hue(0.115, 0.012, 0.010),
                0.6 * smooth(0.05, 0.4, cloud(p * vec3(0.5, 0.5, 0.16) + 5.0)),
            );
            // Gold drops on the thighs, a dark line above.
            c = c.over(
                hue(0.66, 0.38, 0.070),
                0.90 * speck * f32::from(u8::from(s.seg < 2)),
            );
            c = c.over(hue(0.115, 0.016, 0.022), 0.55 * smooth(0.10, 0.02, around));
            let wrinkle = (s.p.z * 1.9 + 3.0 * mid).sin();
            c.lift = 0.09 * wrinkle * f32::from(u8::from(s.seg == 0)) + 0.05 * fine;
            let joint = smooth(0.08, 0.02, s.t).max(smooth(0.93, 0.98, s.t));
            c = c.over(hue(0.78, 0.33, 0.050), 0.75 * joint);
            c = c.over(hue(0.70, 0.38, 0.150), 0.5 * smooth(0.34, 0.45, around));
            if s.seg == 3 {
                c = c.over(hue(0.045, 0.016, 0.014), smooth(0.80, 0.93, s.t));
            }
            c.rough = 0.24;
        }
        Part::Thorn => {
            c = hue(0.030, 0.020, 0.034).over(hue(0.30, 0.050, 0.040), smooth(0.0, 0.4, mid));
            c.rough = 0.18;
        }
        Part::Mouth => {
            c = match s.nth {
                5 => {
                    let mut c = hue(0.020, 0.008, 0.018)
                        .over(hue(0.075, 0.012, 0.030), smooth(0.0, 0.4, mid));
                    c.lift = 0.22 * smooth(0.40, 0.1, dots(p * 0.95).0);
                    c.rough = 0.12;
                    c
                }
                1 | 2 => hue(0.20, 0.055, 0.020),
                _ => ice
                    .over(hue(0.52, 0.58, 0.60), smooth(-0.2, 0.3, mid))
                    .over(
                        hue(0.30, 0.075, 0.020),
                        smooth(0.72, 0.90, (2.0 * s.t - 1.0).abs()),
                    ),
            };
        }
        Part::Stalk => c = hue(0.56, 0.120, 0.070).over(ice, smooth(0.1, 0.4, mid)),
        Part::Eye => {
            c = night(s);
            // Rose and brick in fine rings, with a dark false pupil.
            let ring = 0.5 + 0.5 * (s.t * 46.0 + 0.5 * fine).sin();
            c.colour = vec3(0.30, 0.045, 0.040).lerp(vec3(0.42, 0.135, 0.105), 0.45 * ring);
            let pupil =
                smooth(0.13, 0.05, around) * smooth(0.18, 0.30, s.t) * smooth(0.80, 0.62, s.t);
            c = c.over(hue(0.030, 0.010, 0.010), 0.9 * pupil);
            c.rough = 0.10;
        }
        Part::Hair => {
            c = Look {
                rough: 0.5,
                ..hue(0.10, 0.030, 0.020)
            }
        }
        _ => {}
    }
    c
}
