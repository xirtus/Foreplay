//! Four families, measured on photographs of living ones (iNaturalist, only
//! looked at).

use super::{BALD, Eye, Fur, Leg, Part, Plan, Spot};
use crate::coat::smooth;
use crate::decapod::{Look, cloud, dots, link};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

const fn eye(at: [f32; 3], gaze: [f32; 3], size: f32, who: AnimalEye) -> Eye {
    Eye {
        at,
        gaze,
        size,
        who,
    }
}

const fn leg(root: [f32; 3], long: [f32; 6], wide: [f32; 6], foot: [f32; 2]) -> Leg {
    let mut links = [link(0.0, 0.0, 0.0); 6];
    let mut i = 0;
    while i < 6 {
        links[i] = link(long[i], wide[i], wide[i] * 1.06);
        i += 1;
    }
    Leg { root, links, foot }
}

const fn hue(r: f32, g: f32, b: f32) -> Look {
    Look {
        colour: vec3(r, g, b),
        rough: 0.45,
        lift: 0.0,
        clear: 0.0,
    }
}

/// How far from the back, 0, to the belly, 1, a place round a piece is.
fn under(u: f32) -> f32 {
    1.0 - 2.0 * (u.rem_euclid(1.0) - 0.5).abs()
}

/// The furrows of a shell: a pit in its middle, others run out from it to
/// the hips.
fn furrows(p: Vec3, pit: f32, size: f32) -> f32 {
    let (x, z) = (p.x / size, (p.z - pit) / size);
    let r = x.hypot(z);
    let a = x.abs().atan2(z);
    let spoke = [0.62f32, 1.15, 1.65, 2.2]
        .iter()
        .map(|b| (-((a - b) / 0.10).powi(2)).exp())
        .fold(0.0, f32::max);
    let spokes = spoke * smooth(0.12, 0.30, r) * smooth(1.05, 0.70, r);
    let hole = (-(x / 0.10).powi(2) - (z / 0.05).powi(2)).exp();
    spokes.max(1.6 * hole)
}

/// A desert tarantula: heavy, brown, furred all over.
pub static TARANTULA: Plan = Plan {
    name: "tarantula",
    shell: &[
        [-10.1, 0.0, 0.0, 0.0, 0.6],
        [-9.8, 4.0, 0.9, 1.6, 0.5],
        [-8.4, 6.4, 1.9, 2.6, 0.3],
        [-5.0, 8.4, 2.9, 3.2, 0.1],
        [-1.0, 8.9, 3.4, 3.4, 0.0],
        [3.0, 8.1, 3.9, 3.4, 0.0],
        [6.6, 6.7, 4.0, 3.2, 0.0],
        [9.2, 5.6, 3.3, 2.6, 0.1],
        [10.0, 5.0, 2.3, 1.8, 0.1],
        [10.2, 0.0, 0.0, 0.0, 0.1],
    ],
    square: 0.92,
    hump: Some([[0.0, 3.55, 8.1], [1.55, 1.05, 1.15]]),
    belly: &[
        [0.4, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.6, 1.4, 1.4, 0.0],
        [-2.0, 4.4, 3.8, 3.2, 0.6],
        [-6.0, 7.6, 6.6, 5.4, 1.4],
        [-12.0, 9.4, 8.2, 6.8, 1.8],
        [-18.0, 9.0, 7.8, 6.8, 1.6],
        [-23.0, 6.2, 5.2, 5.0, 1.0],
        [-26.0, 2.8, 2.2, 2.4, 0.4],
        [-26.9, 0.0, 0.0, 0.0, 0.2],
    ],
    waist: [0.0, 0.2, -10.6],
    tilt: 0.06,
    eyes: [
        eye(
            [0.52, 3.9, 8.4],
            [0.22, 0.62, 0.75],
            0.33,
            AnimalEye::Ocellus,
        ),
        eye(
            [1.12, 3.6, 8.5],
            [0.75, 0.10, 0.66],
            0.36,
            AnimalEye::Ocellus,
        ),
        eye(
            [0.86, 3.9, 7.6],
            [0.45, 0.85, -0.25],
            0.20,
            AnimalEye::Pearl,
        ),
        eye(
            [1.22, 3.7, 7.5],
            [0.86, 0.40, -0.35],
            0.28,
            AnimalEye::Pearl,
        ),
    ],
    jaw: (
        [2.75, 0.3, 8.4],
        [0.03, -0.26, 1.0],
        link(10.6, 3.05, 4.3),
        5.6,
    ),
    palp: (
        [5.2, -1.2, 8.2],
        [
            link(5.0, 1.9, 2.1),
            link(9.0, 1.8, 2.0),
            link(5.0, 1.8, 1.9),
            link(7.0, 1.75, 1.8),
            link(6.0, 1.75, 1.8),
        ],
    ),
    legs: [
        leg(
            [7.0, -1.0, 5.6],
            [6.5, 15.0, 8.2, 11.5, 10.0, 8.0],
            [2.07, 2.12, 1.98, 1.84, 1.57, 1.57],
            [21.0, 45.0],
        ),
        leg(
            [8.4, -1.0, 2.2],
            [6.2, 13.8, 7.6, 10.0, 9.8, 7.8],
            [2.07, 2.07, 1.94, 1.80, 1.53, 1.53],
            [40.0, 26.0],
        ),
        leg(
            [8.6, -1.0, -1.8],
            [6.0, 12.4, 6.8, 9.4, 11.0, 7.6],
            [2.07, 2.21, 1.89, 1.75, 1.44, 1.44],
            [44.0, -9.0],
        ),
        leg(
            [7.4, -1.0, -5.6],
            [6.4, 15.0, 7.4, 12.5, 15.0, 8.4],
            [2.16, 2.07, 1.89, 1.75, 1.44, 1.44],
            [38.0, -45.0],
        ),
    ],
    spinners: &[
        ([1.1, -0.2, -25.6], [0.35, 0.30, -1.0], [5.4, 0.78]),
        ([0.6, -1.0, -25.6], [0.10, -0.2, -1.0], [1.8, 0.50]),
    ],
    high: 9.6,
    bends: [0.42, 0.62, 1.05, 1.22],
    paint: tarantula,
    coats: 3,
    fur: tarantula_fur,
};

fn tarantula(a: &Spot) -> Look {
    let p = a.p;
    let mid = cloud(p * 0.35);
    let mut c = match a.part {
        Part::Shell | Part::Hump => {
            let mut c = hue(0.420, 0.300, 0.185).over(hue(0.250, 0.165, 0.100), 0.4 + 0.3 * mid);
            if a.part == Part::Shell && under(a.u) < 0.5 {
                let f = furrows(p, -2.0, 9.0);
                c.lift = -0.55 * f;
                c.colour *= 1.0 - 0.45 * f;
            }
            if a.part == Part::Hump {
                c = c.over(hue(0.016, 0.011, 0.009), 0.85);
            }
            c
        }
        Part::Fang | Part::Claw => Look {
            rough: 0.14,
            ..hue(0.012, 0.007, 0.006)
        },
        Part::Leg if a.seg == 5 && under(a.u) > 0.55 => hue(0.030, 0.022, 0.018),
        Part::Leg if a.seg >= 3 => hue(0.230, 0.165, 0.115),
        _ => hue(0.040, 0.024, 0.016),
    };
    c.colour *= 1.0 + 0.2 * mid;
    if !matches!(a.part, Part::Fang | Part::Claw | Part::Hump) {
        c.rough = 0.72;
    }
    c.lift += 0.02 * cloud(p * 2.2);
    c
}

fn tarantula_fur(a: &Spot, sort: usize) -> Fur {
    let low = under(a.u);
    let tan = vec3(0.620, 0.465, 0.310);
    let ash = vec3(0.660, 0.535, 0.415);
    let soot = vec3(0.028, 0.018, 0.014);
    let rust = vec3(0.260, 0.120, 0.055);
    if a.part == Part::Hump {
        return if sort == 0 {
            Fur {
                many: 5.0,
                long: 0.7,
                wide: 0.022,
                rise: -0.5,
                colour: tan,
            }
        } else {
            BALD
        };
    }
    // The bare joints between the stretches of a leg.
    let joint = if a.part == Part::Leg {
        smooth(0.0, 0.06, a.t) * smooth(1.0, 0.95, a.t)
    } else {
        1.0
    };
    match (a.part, sort) {
        // Velvet that hides the shell.
        (Part::Shell, 0) => {
            let rim = smooth(0.42, 0.52, low);
            Fur {
                many: 26.0,
                long: 1.05 + 1.5 * rim,
                wide: 0.022,
                rise: -0.10,
                colour: tan.lerp(ash, 0.8 * rim) * (1.0 - 0.35 * furrows(a.p, -2.0, 9.0).min(1.0)),
            }
        }
        (Part::Shell, 1) => Fur {
            many: 1.6 * smooth(0.36, 0.50, low),
            long: 2.6,
            wide: 0.030,
            rise: 0.35,
            colour: ash,
        },
        (Part::Belly, 0) => Fur {
            many: 13.0,
            long: 1.3,
            wide: 0.024,
            rise: 0.12,
            colour: soot * 1.3,
        },
        (Part::Belly, 1) => Fur {
            many: 2.4,
            long: 4.4,
            wide: 0.034,
            rise: 0.30,
            colour: rust.lerp(ash, 0.45),
        },
        (Part::Jaw, 0) => Fur {
            many: 16.0,
            long: 1.0,
            wide: 0.024,
            rise: 0.10,
            colour: tan.lerp(soot, 0.30),
        },
        (Part::Jaw, 1) => Fur {
            many: 2.6,
            long: 2.8,
            wide: 0.036,
            rise: 0.30,
            colour: ash,
        },
        // A red fringe over the fangs.
        (Part::Jaw, _) => Fur {
            many: 12.0 * smooth(0.72, 0.85, low) * smooth(0.35, 0.55, a.t),
            long: 2.4,
            wide: 0.034,
            rise: 0.45,
            colour: vec3(0.300, 0.085, 0.030),
        },
        (Part::Leg | Part::Palp, 0) => {
            // Black to the knee, blond below it; black pads under the feet.
            let dark: f32 = [0.95, 0.97, 0.45, 0.08, 0.05, 0.75][a.seg.min(5)];
            let pad = if a.seg >= 4 {
                smooth(0.60, 0.72, low)
            } else {
                0.0
            };
            Fur {
                many: (15.0 + 26.0 * pad) * joint,
                long: 1.05,
                wide: 0.024,
                rise: 0.14 + 0.5 * pad,
                colour: tan.lerp(ash, 0.6).lerp(soot, dark.max(pad)),
            }
        }
        (Part::Leg | Part::Palp, 1) => Fur {
            many: if a.seg >= 5 { 0.5 } else { 2.0 } * joint,
            long: if a.seg >= 5 { 1.8 } else { 3.3 },
            wide: 0.032,
            rise: 0.42,
            colour: ash
                .lerp(rust, 0.15)
                .lerp(soot, if a.seg <= 1 { 0.75 } else { 0.0 }),
        },
        (Part::Spinner, 0) => Fur {
            many: 8.0,
            long: 0.9,
            wide: 0.022,
            rise: 0.2,
            colour: soot * 1.5,
        },
        _ => BALD,
    }
}

/// The bold jumping spider: a box of a head with four eyes in front, two of
/// them great, and green jaws that shine like metal.
pub static JUMPER: Plan = Plan {
    name: "jumping-spider",
    shell: &[
        [-3.05, 0.0, 0.0, 0.0, -0.4],
        [-2.95, 1.1, 0.4, 0.5, -0.4],
        [-2.5, 1.85, 0.95, 0.9, -0.3],
        [-1.5, 2.35, 1.65, 1.25, -0.15],
        [-0.3, 2.50, 2.05, 1.4, 0.0],
        [0.9, 2.45, 2.10, 1.45, 0.0],
        [1.9, 2.28, 1.95, 1.45, 0.0],
        [2.45, 2.10, 1.72, 1.30, 0.0],
        [2.66, 1.80, 1.42, 1.05, 0.0],
        [2.72, 0.0, 0.0, 0.0, 0.0],
    ],
    square: 0.74,
    hump: None,
    belly: &[
        [0.15, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.7, 0.6, 0.5, 0.0],
        [-0.6, 1.85, 1.6, 1.1, 0.2],
        [-1.8, 2.75, 2.35, 1.7, 0.4],
        [-3.6, 2.95, 2.45, 1.9, 0.4],
        [-5.4, 2.40, 2.00, 1.6, 0.25],
        [-6.8, 1.35, 1.20, 1.1, 0.0],
        [-7.5, 0.60, 0.60, 0.6, -0.1],
        [-7.75, 0.0, 0.0, 0.0, -0.1],
    ],
    waist: [0.0, -0.35, -3.1],
    tilt: 0.05,
    eyes: [
        eye(
            [0.62, 0.62, 2.4],
            [0.04, 0.02, 1.0],
            0.52,
            AnimalEye::Jumper,
        ),
        eye(
            [1.58, 0.86, 2.2],
            [0.34, 0.06, 0.93],
            0.29,
            AnimalEye::Ocellus,
        ),
        eye(
            [1.95, 1.50, 1.2],
            [0.86, 0.42, 0.20],
            0.10,
            AnimalEye::Ocellus,
        ),
        eye(
            [1.85, 1.62, -0.1],
            [0.84, 0.46, -0.25],
            0.27,
            AnimalEye::Ocellus,
        ),
    ],
    jaw: (
        [0.88, -0.42, 2.14],
        [0.02, -1.0, 0.10],
        link(2.10, 0.78, 0.70),
        1.0,
    ),
    palp: (
        [1.80, -0.9, 1.75],
        [
            link(0.7, 0.32, 0.34),
            link(1.4, 0.34, 0.36),
            link(0.65, 0.32, 0.34),
            link(0.75, 0.32, 0.34),
            link(1.05, 0.34, 0.36),
        ],
    ),
    legs: [
        leg(
            [1.75, -0.75, 1.35],
            [1.1, 3.4, 1.9, 2.5, 1.75, 1.05],
            [0.57, 0.79, 0.64, 0.63, 0.39, 0.33],
            [5.5, 7.6],
        ),
        leg(
            [2.05, -0.75, 0.35],
            [1.0, 2.8, 1.5, 1.8, 1.5, 0.95],
            [0.52, 0.63, 0.52, 0.48, 0.34, 0.30],
            [6.1, 2.4],
        ),
        leg(
            [2.05, -0.75, -0.75],
            [1.0, 2.8, 1.35, 1.8, 1.75, 0.95],
            [0.50, 0.57, 0.48, 0.44, 0.31, 0.29],
            [6.0, -2.5],
        ),
        leg(
            [1.70, -0.75, -1.75],
            [1.1, 3.2, 1.45, 2.2, 2.1, 1.0],
            [0.50, 0.57, 0.48, 0.44, 0.31, 0.29],
            [5.0, -6.7],
        ),
    ],
    spinners: &[
        ([0.26, -0.15, -7.3], [0.2, 0.05, -1.0], [0.75, 0.19]),
        ([0.22, -0.42, -7.2], [0.15, -0.2, -1.0], [0.62, 0.19]),
    ],
    high: 3.35,
    bends: [0.55, 0.85, 1.35, 1.50],
    paint: jumper,
    coats: 3,
    fur: jumper_fur,
};

/// White patches of a jumping spider: on its hind body and round its legs.
fn chalk(a: &Spot) -> f32 {
    let (x, z) = (a.p.x.abs(), a.p.z);
    match a.part {
        Part::Belly if under(a.u) < 0.62 => {
            // A band in front, one large spot, two pairs of small ones.
            let front = smooth(-1.25, -0.95, z + 0.12 * x);
            let r = (x / 0.78).hypot((z + 3.55) / 0.62);
            let great = smooth(1.08, 0.92, r + 0.35 * smooth(-3.6, -4.1, z) * (x / 0.5));
            let spot = |sx: f32, sz: f32, w: f32| {
                smooth(1.15, 0.85, ((x - sx) / w).hypot((z - sz) / (0.6 * w)))
            };
            let side = smooth(1.15, 0.85, ((x - 2.35) / 0.55).hypot((z + 3.3) / 1.0));
            front
                .max(great)
                .max(spot(1.05, -5.35, 0.42))
                .max(spot(0.72, -6.25, 0.28))
                .max(0.9 * side)
        }
        Part::Leg if a.seg >= 2 => {
            let ring = smooth(0.30, 0.22, a.t) * smooth(0.02, 0.06, a.t);
            if a.seg == 5 { 0.0 } else { ring }
        }
        Part::Palp if a.seg >= 1 => {
            smooth(0.75, 0.55, under(a.u)) * smooth(0.15, 0.3, a.t) * smooth(0.95, 0.75, a.t)
        }
        _ => 0.0,
    }
}

fn jumper(a: &Spot) -> Look {
    let black = Look {
        rough: 0.80,
        ..hue(0.008, 0.0065, 0.006)
    };
    match a.part {
        Part::Jaw => {
            // Fine warts that split the light: green, darker round the sides.
            let ridge = cloud(a.p * 9.0);
            let turn = a.t * 0.55 + 0.20 * ridge + 0.30 * under(a.u);
            let green = vec3(0.012, 0.100, 0.070);
            let teal = vec3(0.008, 0.080, 0.090);
            let blue = vec3(0.003, 0.020, 0.024);
            let c = green
                .lerp(teal, smooth(0.25, 0.55, turn))
                .lerp(blue, smooth(0.65, 1.05, turn));
            let face = smooth(0.62, 0.40, under(a.u)) * smooth(0.04, 0.14, a.t);
            Look {
                rough: 0.27,
                lift: 0.045 * ridge * face,
                ..black.over(hue(c.x, c.y, c.z), face)
            }
        }
        Part::Fang | Part::Claw => Look {
            rough: 0.14,
            ..hue(0.050, 0.016, 0.008)
        },
        Part::Belly => black.over(hue(0.55, 0.53, 0.50), 0.6 * chalk(a)),
        Part::Leg | Part::Palp => black.over(hue(0.45, 0.42, 0.38), 0.45 * chalk(a)),
        _ => Look {
            lift: 0.010 * cloud(a.p * 6.0),
            ..black
        },
    }
}

fn jumper_fur(a: &Spot, sort: usize) -> Fur {
    let low = under(a.u);
    let white = vec3(0.780, 0.750, 0.700);
    let ink = vec3(0.030, 0.026, 0.028);
    let grey = vec3(0.330, 0.310, 0.300);
    let chalk = chalk(a);
    match (a.part, sort) {
        (Part::Shell, 0) => {
            // Pale down along the sides and behind; the face is barer.
            let side = smooth(0.42, 0.60, low) * smooth(1.2, -0.5, a.p.z);
            let back = smooth(-1.6, -2.4, a.p.z);
            Fur {
                many: 150.0,
                long: 0.30 + 0.16 * side,
                wide: 0.0085,
                rise: -0.24,
                colour: ink
                    .lerp(
                        grey,
                        0.85 * smooth(0.40, 0.52, 0.5 + 0.5 * cloud(a.p * 14.0)),
                    )
                    .lerp(white, 0.85 * side.max(back)),
            }
        }
        // Tufts and lashes about the eyes.
        (Part::Shell, 1) => Fur {
            many: 6.0 * smooth(0.55, 0.30, low) * smooth(0.6, 1.8, a.p.z),
            long: 0.95,
            wide: 0.013,
            rise: 0.85,
            colour: ink,
        },
        // A moustache under the eyes.
        (Part::Shell, _) => Fur {
            many: 90.0 * smooth(2.30, 2.55, a.p.z) * smooth(0.10, -0.25, a.p.y),
            long: 0.40,
            wide: 0.009,
            rise: 0.35,
            colour: grey.lerp(white, 0.5),
        },
        (Part::Belly, 0) => Fur {
            many: 150.0,
            long: 0.30,
            wide: 0.0085,
            rise: 0.10,
            colour: ink
                .lerp(white, chalk)
                .lerp(grey * 0.5, 0.6 * smooth(0.7, 0.9, low)),
        },
        (Part::Belly, 1) => Fur {
            many: 7.0,
            long: 0.75,
            wide: 0.011,
            rise: 0.45,
            colour: ink.lerp(grey, 0.5),
        },
        (Part::Leg | Part::Palp, 0) => Fur {
            many: 130.0,
            long: 0.34 + 0.22 * chalk,
            wide: 0.0095,
            rise: 0.22 + 0.15 * chalk,
            colour: ink
                .lerp(
                    grey,
                    0.35 * smooth(0.75, 0.95, cloud(a.p * 9.0).abs() + 0.4),
                )
                .lerp(white, chalk),
        },
        (Part::Leg, 1) => Fur {
            many: if a.seg == 0 { 0.0 } else { 20.0 },
            long: if a.nth == 0 { 1.05 } else { 0.75 },
            wide: 0.012,
            rise: 0.55,
            colour: grey.lerp(white, 0.30 + 0.5 * chalk),
        },
        (Part::Palp, 1) => Fur {
            many: 26.0,
            long: 0.75,
            wide: 0.011,
            rise: 0.5,
            colour: white * 0.8,
        },
        // The front thighs carry a white fringe on top.
        (Part::Leg, _) => Fur {
            many: if a.seg == 1 {
                34.0 * smooth(0.30, 0.10, low) * smooth(0.55, 0.85, a.t)
            } else {
                0.0
            },
            long: 0.55,
            wide: 0.010,
            rise: 0.45,
            colour: white,
        },
        (Part::Jaw, 1) => Fur {
            many: 14.0 * smooth(0.5, 0.75, low),
            long: 0.5,
            wide: 0.010,
            rise: 0.4,
            colour: grey,
        },
        (Part::Spinner, 0) => Fur {
            many: 60.0,
            long: 0.2,
            wide: 0.008,
            rise: 0.2,
            colour: ink,
        },
        _ => BALD,
    }
}

/// The garden orb weaver with the white cross on its back.
pub static ORB_WEAVER: Plan = Plan {
    name: "orb-weaver",
    shell: &[
        [-3.25, 0.0, 0.0, 0.0, 0.0],
        [-3.15, 1.1, 0.35, 0.5, 0.0],
        [-2.6, 1.95, 0.80, 0.9, 0.0],
        [-1.4, 2.55, 1.20, 1.1, 0.0],
        [-0.2, 2.62, 1.35, 1.15, 0.0],
        [0.9, 2.15, 1.40, 1.15, 0.0],
        [1.8, 1.65, 1.42, 1.1, 0.0],
        [2.5, 1.50, 1.30, 1.0, 0.0],
        [2.85, 1.38, 1.14, 0.9, 0.0],
        [3.02, 1.15, 0.94, 0.76, 0.0],
        [3.12, 0.80, 0.66, 0.55, 0.0],
        [3.18, 0.40, 0.33, 0.28, 0.0],
        [3.2, 0.0, 0.0, 0.0, 0.0],
    ],
    square: 0.90,
    hump: None,
    belly: &[
        [2.2, 0.0, 0.0, 0.0, 1.9],
        [1.9, 1.5, 0.9, 1.1, 1.8],
        [1.1, 3.0, 1.9, 1.9, 1.6],
        [-0.4, 4.35, 2.9, 2.7, 1.3],
        [-1.8, 4.75, 3.35, 3.2, 1.1],
        [-3.8, 4.35, 3.30, 3.3, 0.9],
        [-6.0, 3.20, 2.65, 2.8, 0.5],
        [-7.8, 1.75, 1.60, 1.8, 0.0],
        [-8.7, 0.70, 0.60, 0.8, -0.3],
        [-8.95, 0.0, 0.0, 0.0, -0.3],
    ],
    waist: [0.0, -0.1, -3.4],
    tilt: 0.10,
    eyes: [
        eye(
            [0.29, 0.55, 2.8],
            [0.20, 0.00, 0.97],
            0.140,
            AnimalEye::Ocellus,
        ),
        eye(
            [0.23, 1.02, 2.7],
            [0.18, 0.55, 0.80],
            0.140,
            AnimalEye::Ocellus,
        ),
        eye(
            [1.12, 0.62, 2.6],
            [0.72, 0.02, 0.70],
            0.115,
            AnimalEye::Ocellus,
        ),
        eye(
            [1.20, 0.82, 2.45],
            [0.80, 0.30, 0.50],
            0.115,
            AnimalEye::Ocellus,
        ),
    ],
    jaw: (
        [0.68, -0.30, 2.55],
        [0.02, -1.0, 0.06],
        link(1.95, 0.68, 0.74),
        1.0,
    ),
    palp: (
        [1.15, -0.75, 2.55],
        [
            link(0.8, 0.28, 0.30),
            link(1.7, 0.26, 0.28),
            link(0.7, 0.26, 0.28),
            link(1.1, 0.25, 0.27),
            link(1.7, 0.23, 0.25),
        ],
    ),
    legs: [
        leg(
            [1.55, -0.65, 1.55],
            [1.4, 6.0, 2.9, 5.0, 5.0, 1.9],
            [0.50, 0.56, 0.50, 0.42, 0.29, 0.21],
            [6.2, 14.8],
        ),
        leg(
            [2.05, -0.65, 0.65],
            [1.3, 5.5, 2.6, 4.2, 4.6, 1.8],
            [0.48, 0.54, 0.46, 0.40, 0.27, 0.21],
            [11.6, 9.2],
        ),
        leg(
            [2.15, -0.65, -0.45],
            [1.1, 3.8, 1.7, 2.2, 2.6, 1.3],
            [0.43, 0.46, 0.40, 0.34, 0.24, 0.19],
            [9.6, 0.4],
        ),
        leg(
            [1.75, -0.65, -1.55],
            [1.3, 5.6, 2.4, 3.8, 4.4, 1.6],
            [0.48, 0.51, 0.43, 0.37, 0.26, 0.20],
            [9.2, -13.0],
        ),
    ],
    spinners: &[
        ([0.42, -1.05, -7.5], [0.2, -0.75, -0.65], [0.95, 0.30]),
        ([0.36, -1.15, -6.9], [0.1, -1.0, -0.1], [0.80, 0.30]),
    ],
    high: 3.6,
    bends: [0.45, 0.72, 1.15, 1.30],
    paint: orb,
    coats: 3,
    fur: orb_fur,
};

/// Rings on a leg: how dark.
fn rings(a: &Spot) -> f32 {
    let t = a.t + 0.07 * cloud(a.p * 2.0) + 0.04 * cloud(a.p * 7.0);
    match a.seg {
        0 => 0.0,
        1 => smooth(0.62, 0.72, t) + 0.55 * smooth(0.28, 0.34, t) * smooth(0.50, 0.44, t),
        2 => smooth(0.55, 0.70, t),
        5 => smooth(0.40, 0.55, t),
        _ => (smooth(0.36, 0.44, t) * smooth(0.62, 0.54, t))
            .max(smooth(0.80, 0.88, t))
            .max(0.6 * smooth(0.10, 0.05, t)),
    }
}

/// The pattern on the back of an orb weaver: white of the cross, pale of the
/// leaf's rim, and dark within it.
fn cross(p: Vec3) -> (f32, f32, f32) {
    let (x, z) = (p.x.abs(), p.z);
    let n = 0.10 * cloud(p * 1.4);
    let blob = |bx: f32, bz: f32, rx: f32, rz: f32| {
        smooth(1.10, 0.90, ((x - bx) / rx).hypot((z - bz) / rz) + n)
    };
    let white = blob(0.0, 0.95, 0.34, 0.66)
        .max(blob(0.0, -0.35, 0.40, 0.66))
        .max(blob(0.0, -1.55, 0.32, 0.58))
        .max(blob(0.0, -2.75, 0.17, 0.45))
        .max(blob(0.0, -3.75, 0.13, 0.32))
        .max(blob(0.82, -0.62, 0.42, 0.28))
        .max(blob(1.58, -0.85, 0.30, 0.22))
        .max(blob(1.0, 0.75, 0.13, 0.13))
        .max(blob(1.75, -2.1, 0.12, 0.12))
        .max(blob(1.45, -3.3, 0.10, 0.10));
    // A leaf with a scalloped rim, narrower behind.
    let wave = 0.20 * (z * 3.4).sin().abs();
    let edge = 0.65 + 2.05 * smooth(-8.6, -2.6, z) + 1.6 * wave;
    let rim = (-((x - edge) / 0.20).powi(2)).exp() * smooth(1.2, 0.4, z);
    let leaf = smooth(edge + 0.05, edge - 0.10, x) * smooth(1.4, 0.4, z);
    (white, rim, leaf)
}

fn orb(a: &Spot) -> Look {
    let p = a.p;
    let mid = cloud(p * 1.1);
    let fine = cloud(p * 4.5);
    let honey = hue(0.420, 0.230, 0.090);
    let straw = hue(0.620, 0.470, 0.280);
    let brown = hue(0.120, 0.046, 0.020);
    let mut c = match a.part {
        Part::Belly => {
            let low = under(a.u);
            let (white, rim, leaf) = cross(p);
            let mut c = hue(0.360, 0.150, 0.050).over(honey, 0.35 + 0.4 * mid);
            c = c.over(brown, 0.80 * leaf * (0.8 + 0.4 * mid));
            // Darker bars across the leaf.
            c = c.over(
                hue(0.050, 0.020, 0.012),
                0.55 * leaf * smooth(0.55, 0.9, (p.z * 3.4 + 0.8 * p.x.abs()).sin()),
            );
            c = c.over(hue(0.690, 0.560, 0.360), 0.85 * rim);
            c = c.over(hue(0.90, 0.87, 0.78), white * smooth(0.5, 0.4, low));
            c = c.over(hue(0.090, 0.045, 0.028), 0.75 * smooth(0.66, 0.82, low));
            c.lift = 0.05 * white + 0.02 * fine;
            // Dimples where muscles hold the skin.
            for (dx, dz) in [(0.95, -1.7), (1.10, -3.0)] {
                let r = (p.x.abs() - dx).hypot(p.z - dz) / 0.15;
                let hole = (-r * r).exp() * smooth(0.5, 0.4, low);
                c.lift -= 0.12 * hole;
                c.colour *= 1.0 - 0.6 * hole;
            }
            c.clear = 0.06;
            c
        }
        Part::Shell => {
            let x = p.x.abs();
            let dark = smooth(0.55, 0.25, x + 0.15 * mid)
                .max(0.8 * smooth(0.25, 0.12, (x - 1.75).abs() - 0.05 * mid));
            let mut c = honey.over(brown, 0.75 * dark);
            // A yellow face, black between the middle eyes and the side ones.
            let front = smooth(2.1, 2.5, p.z);
            c = c.over(hue(0.190, 0.125, 0.060), 0.80 * front);
            let near = |bx: f32, by: f32, r: f32| {
                smooth(r, 0.72 * r, (x - bx).hypot(p.y - by) + 0.04 * mid)
            };
            let yellow = near(0.0, 0.76, 0.62)
                .max(near(1.16, 0.74, 0.34))
                .max(0.7 * smooth(0.36, 0.20, p.y));
            c = c.over(hue(0.270, 0.150, 0.018), 0.85 * front * yellow);
            let patch = smooth(0.34, 0.48, x)
                * smooth(1.08, 0.94, x)
                * smooth(0.36, 0.46, p.y)
                * smooth(0.98, 0.82, p.y);
            c = c.over(hue(0.008, 0.006, 0.005), 0.97 * front * patch);
            c.lift = -0.10 * furrows(p, -1.0, 2.6);
            c.clear = 0.12 * (1.0 - front);
            c
        }
        Part::Fang | Part::Claw => Look {
            rough: 0.15,
            ..hue(0.045, 0.015, 0.008)
        },
        Part::Jaw => {
            // Dark lace over amber, plain amber at the tip.
            let (d, _) = dots(p * 6.0);
            let lace = smooth(0.30, 0.55, d) * smooth(0.90, 0.70, a.t);
            Look {
                rough: 0.17,
                clear: 0.45,
                ..hue(0.330, 0.165, 0.040).over(hue(0.085, 0.040, 0.018), 0.75 * lace)
            }
        }
        // Bald olive hips, like glass.
        Part::Leg if a.seg == 0 => Look {
            rough: 0.14,
            clear: 0.45,
            ..hue(0.300, 0.250, 0.085)
        },
        Part::Leg | Part::Palp => Look {
            clear: 0.14,
            ..straw
                .over(honey, 0.45 + 0.45 * cloud(p * 2.6) + 0.2 * fine)
                .over(hue(0.170, 0.056, 0.020), 0.95 * rings(a).min(1.0))
        },
        _ => brown,
    };
    c.colour *= 1.0 + 0.10 * mid + 0.08 * fine;
    c.rough = c.rough.min(0.38);
    c
}

fn orb_fur(a: &Spot, sort: usize) -> Fur {
    let pale = vec3(0.780, 0.650, 0.460);
    let low = under(a.u);
    match (a.part, sort) {
        (Part::Shell, 0) => Fur {
            // Sparse where they meet between the eyes.
            many: 36.0
                * (0.12 + 0.88 * smooth(0.25, 1.0, a.p.x.hypot(a.p.y - 0.2)))
                    .max(smooth(2.9, 2.6, a.p.z)),
            long: 0.48,
            wide: 0.011,
            rise: 0.30,
            colour: vec3(0.860, 0.780, 0.620),
        },
        (Part::Belly, 0) => {
            let (white, ..) = cross(a.p);
            Fur {
                many: 34.0 * (1.0 - 0.8 * white * smooth(0.5, 0.4, low)),
                long: 0.36,
                wide: 0.0085,
                rise: 0.16,
                colour: vec3(0.52, 0.32, 0.17),
            }
        }
        (Part::Belly, 1) => Fur {
            many: 5.0,
            long: 0.80,
            wide: 0.012,
            rise: 0.40,
            colour: pale,
        },
        (Part::Leg | Part::Palp, 0) => Fur {
            many: if a.part == Part::Leg && a.seg == 0 {
                0.0
            } else {
                60.0
            },
            long: 0.34,
            wide: 0.0085,
            rise: 0.20,
            colour: pale.lerp(vec3(0.10, 0.045, 0.022), 0.75 * rings(a).min(1.0)),
        },
        // Stiff bristles all round the palps.
        (Part::Palp, 1) => Fur {
            many: 14.0 * smooth(0.0, 1.0, a.seg as f32),
            long: 0.62,
            wide: 0.016,
            rise: 0.85,
            colour: pale,
        },
        // Stout spines stand off the legs.
        (Part::Leg, 1) => Fur {
            many: if (1..=4).contains(&a.seg) { 2.8 } else { 0.0 },
            long: 1.10,
            wide: 0.034,
            rise: 0.62,
            colour: vec3(0.720, 0.500, 0.300),
        },
        (Part::Jaw, 0) => Fur {
            many: 16.0,
            long: 0.45,
            wide: 0.010,
            rise: 0.3,
            colour: pale,
        },
        (Part::Spinner, 0) => Fur {
            many: 40.0,
            long: 0.16,
            wide: 0.008,
            rise: 0.2,
            colour: pale * 0.5,
        },
        _ => BALD,
    }
}

/// The western black widow, with the red hourglass under its hind body.
pub static WIDOW: Plan = Plan {
    name: "black-widow",
    shell: &[
        [-2.45, 0.0, 0.0, 0.0, 0.0],
        [-2.35, 0.9, 0.25, 0.4, 0.0],
        [-1.8, 1.55, 0.55, 0.7, 0.0],
        [-0.8, 2.00, 0.80, 0.85, 0.0],
        [0.2, 1.90, 1.00, 0.9, 0.0],
        [1.1, 1.45, 1.10, 0.9, 0.0],
        [1.8, 1.12, 1.05, 0.8, 0.0],
        [2.25, 0.95, 0.80, 0.65, 0.0],
        [2.35, 0.0, 0.0, 0.0, 0.0],
    ],
    square: 0.92,
    hump: None,
    belly: &[
        [0.9, 0.0, 0.0, 0.0, 1.0],
        [0.7, 1.4, 1.1, 0.9, 1.0],
        [-0.2, 2.9, 2.5, 1.9, 1.2],
        [-1.8, 4.15, 3.75, 2.9, 1.4],
        [-3.6, 4.55, 4.20, 3.4, 1.4],
        [-5.4, 4.15, 3.85, 3.4, 1.2],
        [-7.0, 2.85, 2.70, 2.8, 0.7],
        [-8.1, 1.30, 1.25, 1.5, 0.1],
        [-8.6, 0.55, 0.50, 0.6, -0.3],
        [-8.75, 0.0, 0.0, 0.0, -0.3],
    ],
    waist: [0.0, 0.0, -2.6],
    tilt: 0.16,
    eyes: [
        eye(
            [0.24, 0.42, 2.0],
            [0.16, 0.0, 0.98],
            0.115,
            AnimalEye::Ocellus,
        ),
        eye(
            [0.26, 0.76, 1.95],
            [0.18, 0.55, 0.80],
            0.120,
            AnimalEye::Ocellus,
        ),
        eye(
            [0.74, 0.40, 1.9],
            [0.62, 0.0, 0.78],
            0.110,
            AnimalEye::Ocellus,
        ),
        eye(
            [0.78, 0.74, 1.75],
            [0.68, 0.42, 0.55],
            0.110,
            AnimalEye::Ocellus,
        ),
    ],
    jaw: (
        [0.42, -0.35, 1.85],
        [0.05, -1.0, 0.20],
        link(1.45, 0.40, 0.42),
        0.55,
    ),
    palp: (
        [0.82, -0.55, 1.85],
        [
            link(0.5, 0.17, 0.18),
            link(1.1, 0.16, 0.17),
            link(0.45, 0.16, 0.17),
            link(0.7, 0.155, 0.165),
            link(1.1, 0.14, 0.15),
        ],
    ),
    legs: [
        leg(
            [1.20, -0.45, 1.10],
            [1.2, 8.0, 2.2, 6.6, 7.6, 2.3],
            [0.46, 0.44, 0.40, 0.31, 0.23, 0.17],
            [7.6, 18.6],
        ),
        leg(
            [1.55, -0.45, 0.40],
            [1.1, 5.7, 1.7, 3.9, 5.0, 1.8],
            [0.44, 0.41, 0.37, 0.29, 0.22, 0.17],
            [12.4, 7.8],
        ),
        leg(
            [1.55, -0.45, -0.45],
            [1.0, 4.4, 1.35, 2.7, 3.6, 1.45],
            [0.42, 0.39, 0.35, 0.27, 0.21, 0.17],
            [10.4, -1.6],
        ),
        leg(
            [1.25, -0.45, -1.25],
            [1.2, 7.4, 2.0, 5.3, 6.4, 2.1],
            [0.46, 0.43, 0.38, 0.30, 0.23, 0.17],
            [9.6, -16.0],
        ),
    ],
    spinners: &[
        ([0.26, -0.75, -8.0], [0.1, -0.65, -0.75], [0.70, 0.24]),
        ([0.24, -1.05, -7.7], [0.05, -1.0, -0.35], [0.60, 0.24]),
    ],
    high: 4.6,
    bends: [0.40, 0.70, 1.05, 1.18],
    paint: widow,
    coats: 2,
    fur: widow_fur,
};

fn widow(a: &Spot) -> Look {
    let p = a.p;
    let mut c = Look {
        rough: 0.17,
        ..hue(0.0085, 0.0070, 0.0075)
    };
    match a.part {
        Part::Belly => {
            // The hourglass: two triangles that meet at a narrow waist.
            if under(a.u) > 0.70 {
                let x = p.x.abs();
                let z = p.z + 4.3;
                let wide = if z > 0.0 {
                    0.20 + 0.78 * smooth(0.0, 1.35, z)
                } else {
                    0.20 + 0.92 * smooth(0.0, -0.95, z)
                };
                let ends = smooth(1.55, 1.40, z) * smooth(-1.20, -1.05, z);
                let red = smooth(wide + 0.05, wide - 0.05, x + 0.05 * cloud(p * 2.5)) * ends;
                c = c.over(
                    Look {
                        rough: 0.24,
                        clear: 0.10,
                        ..hue(0.640, 0.030, 0.010)
                    },
                    red,
                );
            }
            // Pits where muscles hold the skin, two pairs on the back.
            for (dx, dz) in [(0.85, -2.6), (1.05, -4.6)] {
                let r = (p.x.abs() - dx).hypot(p.z - dz) / 0.20;
                if under(a.u) < 0.5 {
                    c.lift -= 0.14 * (-r * r).exp();
                }
            }
            c.lift += 0.006 * cloud(p * 5.0);
            c.rough = 0.20 + 0.05 * cloud(p * 3.0).abs();
        }
        Part::Shell => {
            c.lift = -0.14 * furrows(p, -0.8, 1.9) + 0.006 * cloud(p * 7.0);
            c.rough = 0.24;
        }
        // The shanks are a little brown towards the joints.
        Part::Leg if a.seg >= 2 => {
            let warm = smooth(0.25, 0.0, a.t).max(0.5 * smooth(0.85, 1.0, a.t));
            c = c.over(hue(0.045, 0.014, 0.008), 0.6 * warm);
            c.rough = 0.22;
        }
        Part::Fang | Part::Claw => c = c.over(hue(0.060, 0.016, 0.008), 0.7),
        Part::Spinner => c = c.over(hue(0.040, 0.020, 0.015), 0.6),
        _ => {}
    }
    let (d, _) = dots(p * 3.4);
    c.colour *= 1.0 + 0.3 * smooth(0.3, 0.1, d);
    c
}

fn widow_fur(a: &Spot, sort: usize) -> Fur {
    let dark = vec3(0.040, 0.032, 0.030);
    match (a.part, sort) {
        (Part::Belly, 0) => Fur {
            many: 16.0,
            long: 0.20,
            wide: 0.0055,
            rise: 0.22,
            colour: dark,
        },
        (Part::Shell, 0) => Fur {
            many: 9.0,
            long: 0.18,
            wide: 0.0055,
            rise: 0.25,
            colour: dark,
        },
        (Part::Leg | Part::Palp, 0) => Fur {
            many: 46.0,
            long: 0.22,
            wide: 0.0060,
            rise: 0.24,
            colour: dark,
        },
        (Part::Leg, 1) => Fur {
            many: 3.0,
            long: 0.42,
            wide: 0.0085,
            rise: 0.45,
            colour: dark,
        },
        (Part::Spinner, 0) => Fur {
            many: 40.0,
            long: 0.14,
            wide: 0.006,
            rise: 0.2,
            colour: dark,
        },
        // A comb of bristles on the last foot throws the silk.
        (Part::Jaw, 0) => Fur {
            many: 14.0,
            long: 0.20,
            wide: 0.006,
            rise: 0.3,
            colour: dark,
        },
        _ => BALD,
    }
}
