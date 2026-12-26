//! Fishes of the kelp forests of California, from Monterey to Baja.

use super::photo::Photo;
use super::{
    Coat, Eye, Film, Fin, Inside, Mouth, PERCH, Plan, ROWER, SOFT, Scales, Seat, Skull, Spot,
    Teeth, grains, past, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::noise;
use crate::swim::Stroke;
use bevy_math::{Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

/// The garibaldi, whose orange is the brightest thing in the kelp; it is a
/// damselfish and guards a nest of red weed.
pub static GARIBALDI: Plan = {
    const AT: Photo = Photo {
        x: 0.0,
        y: -0.02,
        k: 1.03,
    };
    Plan {
        name: "garibaldi",
        long: 240.0,
        back: line![AT; [0.0, -0.016], [0.003, -0.006], [0.010, 0.001], [0.015, 0.007], [0.018, 0.024], [0.024, 0.042], [0.036, 0.057], [0.050, 0.077], [0.072, 0.102], [0.092, 0.111], [0.106, 0.119], [0.130, 0.144], [0.18, 0.174], [0.24, 0.201], [0.32, 0.219], [0.45, 0.218], [0.60, 0.194],
            [0.74, 0.140], [0.84, 0.084], [0.91, 0.050], [0.97, 0.042], [1.01, 0.044]],
        belly: line![AT; [0.0, -0.026], [0.003, -0.040], [0.010, -0.051], [0.018, -0.056], [0.03, -0.074], [0.07, -0.104], [0.13, -0.140],
            [0.20, -0.184], [0.28, -0.216], [0.38, -0.232], [0.50, -0.228], [0.62, -0.208], [0.72, -0.176],
            [0.80, -0.142], [0.87, -0.120], [0.93, -0.114], [0.97, -0.118], [1.01, -0.122]],
        wide: &[
            [0.0, 0.0],
            [0.004, 0.012],
            [0.02, 0.026],
            [0.06, 0.044],
            [0.12, 0.062],
            [0.22, 0.082],
            [0.34, 0.090],
            [0.48, 0.084],
            [0.62, 0.066],
            [0.76, 0.042],
            [0.88, 0.024],
            [0.96, 0.014],
            [1.0, 0.007],
            [1.03, 0.001],
        ],
        full: 0.86,
        mouth: Mouth {
            cleft: line![AT; [0.001, -0.022], [0.020, -0.034], [0.045, -0.050], [0.070, -0.064]],
            gape: 0.03,
            lip: 0.0075,
            tip: 0.001,
            strap: &[],
            strap_wide: 0.0,
            teeth: Teeth::Cones(12, 0.0034),
        },
        cover: line![AT; [0.225, 0.110], [0.258, 0.072], [0.276, 0.022], [0.279, -0.035], [0.266, -0.090],
            [0.235, -0.140], [0.180, -0.166]],
        ridge: line![AT; [0.185, 0.070], [0.202, 0.020], [0.202, -0.040], [0.185, -0.095], [0.150, -0.130]],
        crisp: 0.55,
        eye: Eye {
            kind: AnimalEye::Garibaldi,
            at: AT.at(0.133, 0.040),
            open: 0.0215,
            bulge: 0.12,
        },
        nostrils: &[[0.0720, 0.0500, 0.0032]],
        side: line![AT; [0.250, 0.120], [0.34, 0.152], [0.48, 0.150], [0.62, 0.122], [0.74, 0.080], [0.80, 0.050]],
        scales: Scales {
            high: 0.040,
            long: 0.66,
            rise: 0.009,
            jitter: 0.026,
            cheek: 0.35,
        },
        keel: [0.0; 3],
        fins: &[
            Fin {
                seat: Seat::Back(0.25, 0.90),
                rim: line![AT; [0.275, 0.238], [0.35, 0.264], [0.45, 0.274], [0.58, 0.258], [0.72, 0.236],
                    [0.84, 0.232], [0.945, 0.222], [1.015, 0.186], [0.995, 0.124], [0.930, 0.060]],
                rays: 27.0,
                spines: 12.0,
                cut: 0.20,
                dye: |u, v, ray| orange(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Belly(0.63, 0.885),
                rim: line![AT; [0.690, -0.222], [0.79, -0.240], [0.89, -0.262], [0.965, -0.268], [0.965, -0.225],
                    [0.920, -0.165], [0.880, -0.128]],
                rays: 15.0,
                spines: 2.0,
                cut: 0.04,
                dye: |u, v, ray| orange(u, v, ray),
                ..SOFT
            },
            Fin {
                rim: line![AT; [1.205, 0.108], [1.272, 0.096], [1.280, 0.050], [1.222, -0.004], [1.138, -0.042],
                    [1.222, -0.086], [1.282, -0.134], [1.274, -0.182], [1.206, -0.194]],
                rays: 18.0,
                dye: |u, v, ray| orange(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Pelvic(0.335, 0.385, 0.40),
                rim: &[
                    [0.500, -0.345],
                    [0.520, -0.352],
                    [0.510, -0.310],
                    [0.480, -0.270],
                    [0.445, -0.240],
                ],
                rays: 6.0,
                spines: 1.0,
                cut: 0.03,
                dye: |u, v, ray| orange(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Breast {
                    at: AT.at(0.290, -0.066),
                    base: 0.066,
                    off: 0.62,
                    hang: 0.62,
                    twist: 0.55,
                },
                rim: &[
                    [0.215, 0.040],
                    [0.250, 0.006],
                    [0.262, -0.045],
                    [0.240, -0.100],
                    [0.190, -0.140],
                    [0.125, -0.150],
                    [0.070, -0.130],
                ],
                rays: 20.0,
                dye: |u, v, ray| orange(u, v, ray),
                ..SOFT
            },
        ],
        dress: super::Dress {
            skull: Some(&GARIBALDI_SKULL),
            ..super::BARE
        },
        finlets: None,
        paint: |s| {
            let cloud = soft_noise(s.p * 8.0);
            let fine = soft_noise(s.p * 90.0);
            let deep = smooth(0.55, 0.95, s.up + 0.10 * cloud);
            let base = vec3(0.93, 0.128, 0.002).lerp(vec3(0.86, 0.084, 0.002), deep);
            let gold = vec3(0.95, 0.165, 0.003);
            let mut c = Coat {
                silver: 0.02,
                rough: 0.36,
                ..Coat::dull(base * (1.0 + 0.08 * cloud + 0.05 * fine))
            };
            let face = smooth(0.0, -0.09, s.cover) * smooth(0.95, 0.4, s.up);
            c.colour = c
                .colour
                .lerp(gold, 0.6 * face.max(smooth(0.35, 0.10, s.up)));
            // Lips and brow are a little yellower than the rest, as on most;
            // few wear a clear yellow mask.
            let hem = [
                [0.080, 0.175],
                [0.146, 0.120],
                [0.164, 0.070],
                [0.152, 0.000],
                [0.112, -0.036],
                [0.100, -0.120],
            ];
            let from = -past(&hem, s.p) + 0.006 * soft_noise(s.p * 40.0);
            let mask = smooth(-0.020, 0.035, from);
            c.colour = c
                .colour
                .lerp(vec3(0.96, 0.60, 0.003) * (1.0 + 0.10 * fine), 0.12 * mask);
            let (d, own) = grains(s.q * 420.0);
            let freckle = smooth(0.34, 0.20, d) * smooth(0.45, 0.6, own);
            c.colour *= 1.0 - 0.20 * freckle * (-(from / 0.010).powi(2)).exp();
            let off = (s.p - vec2(0.072, 0.050)) * vec2(0.55, 1.0);
            let white = smooth(0.016, 0.005, off.length() + 0.004 * soft_noise(s.p * 110.0));
            c.colour = c.colour.lerp(vec3(0.80, 0.74, 0.58), 0.18 * white);
            c.rough = 0.46;
            // Its bare skin is wrinkled like leather.
            let head = smooth(0.0, -0.03, s.cover);
            let q = s.p * 75.0 + 0.8 * vec2(soft_noise(s.p * 50.0), soft_noise(s.p * 50.0 + 9.0));
            let crease = (-(soft_noise(q) / 0.07).powi(2)).exp();
            let small = (-(soft_noise(q * 2.7 + 5.0) / 0.09).powi(2)).exp();
            c.colour *= 1.0 - head * (0.07 * crease + 0.05 * small);
            c.lift -= head * (0.00011 * crease + 0.00007 * small);
            // Hems of the scales are a shade redder.
            let hem = smooth(0.70, 0.98, s.edge) * smooth(-0.01, 0.01, s.cover);
            c.colour *= Vec3::ONE.lerp(vec3(0.98, 0.88, 0.9), hem);
            c.colour *= 1.0 + 0.05 * (s.own - 0.5);
            let lips = smooth(0.030, 0.012, s.p.x);
            c.colour = c.colour.lerp(vec3(0.82, 0.30, 0.050), 0.6 * lips);
            c
        },
        inside: Inside {
            trunk: 11,
            loops: 2,
            fingers: 3,
            gas: 0.30,
            flesh: vec3(0.58, 0.30, 0.22),
            ..PERCH
        },
        stroke: Stroke { fast: 1.2, ..ROWER },
    }
};

static GARIBALDI_SKULL: Skull = Skull {
    lips: [0.0165, 0.0160],
    plate: &[
        [0.040, -0.030, 0.0050],
        [0.066, -0.040, 0.0085],
        [0.080, -0.050, 0.0095],
    ],
    ring: (1.25, vec3(0.30, 0.085, 0.010)),
    spines: &[],
    edges: [0.5, 0.55],
    soft: 1.0,
    rays: 0.0,
};

fn orange(u: f32, v: f32, ray: f32) -> Film {
    let edge = smooth(0.80, 1.0, v);
    Film {
        colour: vec3(0.93, 0.125, 0.002).lerp(vec3(0.84, 0.080, 0.002), 0.8 * edge + 0.1 * u)
            * (0.85 + 0.28 * ray),
        clear: (0.10 + 0.16 * v) * (1.0 - 0.75 * ray),
    }
}

/// The vermilion rockfish of the reefs off Monterey, one of some sixty kinds
/// there; some of them live for a hundred years.
pub static VERMILION: Plan = {
    const AT: Photo = Photo {
        x: 0.0,
        y: 0.0,
        k: 1.0,
    };
    Plan {
        name: "rockfish",
        long: 400.0,
        back: line![AT; [0.0, 0.0], [0.0023, 0.0091], [0.0083, 0.0170], [0.0177, 0.0250], [0.0210, 0.0350],
            [0.0400, 0.0560], [0.0794, 0.0829], [0.1322, 0.1150], [0.1808, 0.1420], [0.2174, 0.1655],
            [0.2756, 0.1950], [0.3445, 0.2170], [0.4340, 0.2277], [0.5308, 0.2226], [0.6263, 0.2040],
            [0.7116, 0.1710], [0.7942, 0.1239], [0.8710, 0.0740], [0.9438, 0.0580], [1.0, 0.0590], [1.05, 0.063]],
        belly: line![AT; [0.0, -0.0015], [0.0046, -0.0090], [0.0154, -0.0195], [0.0409, -0.0400],
            [0.0874, -0.0670], [0.1485, -0.0960], [0.1958, -0.1086], [0.2659, -0.1246], [0.3382, -0.1340],
            [0.4580, -0.1350], [0.5949, -0.1304], [0.7048, -0.1135], [0.7928, -0.0919], [0.8961, -0.0760],
            [0.9660, -0.0718], [1.05, -0.069]],
        wide: &[
            [0.0, 0.0],
            [0.004, 0.012],
            [0.02, 0.028],
            [0.06, 0.050],
            [0.12, 0.072],
            [0.20, 0.090],
            [0.30, 0.098],
            [0.45, 0.090],
            [0.60, 0.070],
            [0.75, 0.045],
            [0.88, 0.026],
            [0.96, 0.015],
            [1.0, 0.007],
            [1.03, 0.001],
        ],
        full: 0.84,
        mouth: Mouth {
            cleft: line![AT; [0.0180, 0.0240], [0.0347, 0.0115], [0.0550, -0.0027], [0.0711, -0.0173],
                [0.0936, -0.0437], [0.1102, -0.0690]],
            gape: 0.045,
            lip: 0.0060,
            tip: -0.017,
            strap: &[],
            strap_wide: 0.0,
            teeth: Teeth::Cones(34, 0.0010),
        },
        cover: line![AT; [0.2530, 0.0900], [0.3050, 0.0800], [0.3340, 0.0755], [0.3335, 0.0540], [0.3290, 0.0270],
            [0.3210, -0.0110], [0.3040, -0.0520], [0.2800, -0.0850], [0.2450, -0.1050], [0.2030, -0.1130],
            [0.1500, -0.1060]],
        ridge: line![AT; [0.2099, 0.0483], [0.2215, 0.0242], [0.2365, -0.0055], [0.2446, -0.0336],
            [0.2415, -0.0615], [0.2177, -0.0896], [0.1776, -0.1000]],
        crisp: 0.85,
        eye: Eye {
            kind: AnimalEye::Rockfish,
            at: AT.at(0.1345, 0.0480),
            open: 0.0288,
            bulge: 0.18,
        },
        nostrils: &[[0.0699, 0.0340, 0.0036], [0.0785, 0.0420, 0.0034]],
        side: line![AT; [0.340, 0.118], [0.4519, 0.1070], [0.5517, 0.0880], [0.6775, 0.0538], [0.7843, 0.0170],
            [0.8742, -0.0030], [1.0, -0.0080]],
        scales: Scales {
            high: 0.0078,
            long: 0.72,
            rise: 0.060,
            jitter: 0.050,
            cheek: 0.55,
        },
        keel: [0.0; 3],
        fins: &[
            Fin {
                seat: Seat::Back(0.300, 0.705),
                rim: line![AT; [0.350, 0.268], [0.420, 0.300], [0.500, 0.306], [0.580, 0.290], [0.640, 0.262],
                    [0.690, 0.225], [0.722, 0.180]],
                rays: 13.0,
                spines: 13.0,
                cut: 0.48,
                bow: 0.05,
                dye: |_, v, ray| Film {
                    colour: vec3(0.62, 0.105, 0.020)
                        .lerp(vec3(0.70, 0.40, 0.30), 0.8 * smooth(0.5, 1.0, v) * ray)
                        * (0.8 + 0.3 * ray),
                    clear: 0.35 * (1.0 - ray),
                },
                ..SOFT
            },
            Fin {
                seat: Seat::Back(0.708, 0.905),
                rim: line![AT; [0.7426, 0.2085], [0.8343, 0.2271], [0.9154, 0.2173], [0.9697, 0.1713],
                    [0.9893, 0.1194], [0.9618, 0.0720]],
                rays: 14.0,
                dye: |u, v, ray| red(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Belly(0.605, 0.875),
                rim: line![AT; [0.6658, -0.1500], [0.7500, -0.1720], [0.8383, -0.1960], [0.8856, -0.1890],
                    [0.8918, -0.1400], [0.8780, -0.0980]],
                rays: 10.0,
                spines: 3.0,
                cut: 0.18,
                dye: |u, v, ray| red(u, v, ray),
                ..SOFT
            },
            Fin {
                rim: line![AT; [1.2771, 0.1441], [1.2853, 0.0821], [1.2813, 0.0145], [1.2655, -0.0791],
                    [1.2390, -0.1891]],
                rays: 17.0,
                bow: 0.05,
                dye: |u, v, ray| red(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Pelvic(0.322, 0.371, 0.42),
                rim: line![AT; [0.5000, -0.2920], [0.5481, -0.3062], [0.5578, -0.2642], [0.5433, -0.2230],
                    [0.5019, -0.1700]],
                rays: 6.0,
                spines: 1.0,
                cut: 0.10,
                dye: |u, v, ray| red(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Breast {
                    at: AT.at(0.318, -0.052),
                    base: 0.074,
                    off: 0.42,
                    hang: 0.06,
                    twist: 0.50,
                },
                rim: &[
                    [0.117, 0.021],
                    [0.223, 0.017],
                    [0.297, -0.007],
                    [0.275, -0.028],
                    [0.197, -0.057],
                    [0.121, -0.075],
                    [0.046, -0.081],
                ],
                rays: 17.0,
                dye: |u, v, ray| {
                    let skin = red(u, v, ray);
                    let pale = 0.75 * (1.0 - ray) + 0.35 * smooth(0.6, 0.0, v);
                    Film {
                        colour: skin.colour.lerp(vec3(0.56, 0.190, 0.130), pale.min(0.9)),
                        clear: 0.6 * skin.clear,
                    }
                },
                ..SOFT
            },
        ],
        dress: super::Dress {
            skull: Some(&VERMILION_SKULL),
            ..super::BARE
        },
        finlets: None,
        paint: vermilion,
        inside: Inside {
            trunk: 11,
            tail: 15,
            fingers: 9,
            throat: 7,
            ..PERCH
        },
        stroke: Stroke {
            row: 0.5,
            fast: 1.8,
            ..ROWER
        },
    }
};

fn red(u: f32, v: f32, ray: f32) -> Film {
    let dusk = smooth(0.1, 0.6, noise(vec2(u * 6.0, v * 5.0)) + 0.5 * v - 0.25);
    Film {
        colour: vec3(0.90, 0.100, 0.018).lerp(
            vec3(0.30, 0.030, 0.020),
            (0.35 + 0.55 * dusk) * (1.0 - ray).powi(2),
        ) * (0.80 + 0.30 * ray),
        clear: (0.30 + 0.35 * v) * (1.0 - 0.85 * ray),
    }
}

static VERMILION_SKULL: Skull = Skull {
    lips: [0.0062, 0.0095],
    plate: &[
        [0.040, 0.0190, 0.0050],
        [0.0560, 0.0070, 0.0072],
        [0.0790, -0.0110, 0.0095],
        [0.1000, -0.0290, 0.0130],
        [0.1240, -0.0510, 0.0185],
    ],
    ring: (1.36, vec3(0.50, 0.050, 0.022)),
    spines: &[
        [0.2530, -0.0164, -0.10, 0.020, 0.0050],
        [0.2700, -0.0541, 0.05, 0.026, 0.0075],
        [0.2314, -0.0815, -0.30, 0.016, 0.0050],
        [0.3224, 0.0760, -0.10, 0.030, 0.0060],
        [0.3250, 0.0204, -0.05, 0.020, 0.0050],
    ],
    edges: [0.32, 0.10],
    soft: 0.0,
    rays: 0.0,
};

fn vermilion(s: &Spot) -> Coat {
    let p = s.p;
    let coat = |colour: Vec3| Coat {
        silver: 0.08,
        play: 0.1,
        rough: 0.46,
        ..Coat::dull(colour)
    };
    let cloud = soft_noise(p * 9.0);
    let head = smooth(0.02, -0.02, s.cover);
    // Deep red over the back, orange on flank and cheeks.
    let orange = smooth(0.80, 0.50, s.up + 0.10 * cloud) * smooth(0.10, 0.30, s.up);
    let mut c = coat(vec3(0.56, 0.048, 0.012)).over(coat(vec3(0.95, 0.120, 0.018)), orange);
    // Crusts of greyish pink with ragged edges, as if grown over with stone
    // weed: thick on nape and snout, thin and in streaks on the flank.
    let bend = 0.030 * vec2(soft_noise(p * 22.0 + 4.0), soft_noise(p * 22.0 + 31.0))
        + 0.012 * vec2(soft_noise(p * 70.0), soft_noise(p * 70.0 + 13.0));
    let q = p + bend;
    let snout = smooth(0.15, 0.05, p.x);
    let net = 0.50 * soft_noise(q * vec2(17.0, 30.0) + 5.0)
        + (0.55 + 0.20 * snout) * soft_noise(q * vec2(58.0, 84.0) + 17.0);
    let top = smooth(0.35, 0.85, s.up);
    // On the head they lie in bands: over the nape, behind and below the eye
    // and over the gill cover. Cheeks stay clear.
    let band = |line: &[[f32; 2]], wide: f32| (-(past(line, p) / wide).powi(2)).exp();
    let bands = 0.0f32;
    let bands = bands.max(band(
        &[
            [0.105, 0.088],
            [0.139, 0.123],
            [0.202, 0.129],
            [0.317, 0.126],
            [0.340, 0.148],
        ],
        0.020,
    ));
    let bands = bands.max(band(
        &[[0.148, 0.070], [0.175, 0.060], [0.204, 0.022]],
        0.016,
    ));
    let bands = bands.max(band(
        &[
            [0.118, -0.007],
            [0.159, -0.013],
            [0.211, -0.039],
            [0.194, -0.063],
        ],
        0.012,
    ));
    let bands = bands.max(band(
        &[
            [0.231, 0.021],
            [0.284, 0.017],
            [0.307, -0.013],
            [0.275, -0.042],
        ],
        0.017,
    ));
    let bands = bands.max(band(
        &[[0.202, 0.081], [0.249, 0.093], [0.319, 0.058]],
        0.012,
    ));
    let clear = |x: f32, y: f32, r: f32| (-(p.distance(vec2(x, y)) / r).powi(2)).exp();
    let clears = clear(0.203, 0.001, 0.03)
        .max(clear(0.161, -0.043, 0.028))
        .max(clear(0.264, 0.056, 0.024))
        .max(clear(0.272, -0.052, 0.024))
        .max(clear(0.15, 0.103, 0.013));
    let some = head * (0.36 * bands - 0.55 * clears - 0.05 + 0.07 * snout)
        + (1.0 - head) * (-0.27 + 0.17 * top);
    let fine = soft_noise(p * 210.0);
    let k = net + some + 0.07 * fine;
    let crust = smooth(0.0, 0.10, k) * smooth(0.02, 0.16, s.up);
    let grey = vec3(0.40, 0.200, 0.145) * (1.0 + 0.55 * soft_noise(p * 160.0 + 40.0));
    let grey = grey.lerp(
        vec3(0.085, 0.042, 0.030),
        0.85 * smooth(0.0, 0.34, soft_noise(q * 125.0 + 71.0)) * smooth(0.25, 0.7, s.up),
    );
    c = c.over(
        Coat {
            rough: 0.5,
            ..coat(grey)
        },
        0.92 * crust,
    );
    // They stand up a little, and are rough.
    c.lift += crust * (0.00016 + 0.00030 * soft_noise(p * 170.0 + 3.0));
    // The clear skin is clouded with darker red.
    c.colour *= 1.0
        + (1.0 - crust) * (0.22 * soft_noise(p * 38.0 + 9.0) + 0.16 * soft_noise(p * 190.0 + 90.0));
    // Dark grains gather along their edges.
    let rim = (-((k - 0.03) / 0.05).powi(2)).exp();
    let (d, own) = grains(s.q * 620.0);
    let grain = smooth(0.42, 0.22, d) * smooth(0.35 + 0.4 * (1.0 - rim), 0.95, own + 0.15 * rim);
    c.colour *= 1.0 - 0.60 * grain * smooth(0.15, 0.35, s.up);
    // The line of the side stands clear and pale.
    let line = (-(s.arc / 0.0060).powi(2)).exp() * smooth(0.03, 0.16, s.cover);
    c = c.over(
        coat(vec3(0.62, 0.27, 0.19)),
        0.60 * line * smooth(-0.5, 0.1, fine + 0.3),
    );
    // Chin, throat and belly are smooth and pink.
    let chin = head
        * smooth(
            0.004,
            -0.006,
            past(
                &[
                    [0.0, 0.004],
                    [0.040, -0.030],
                    [0.112, -0.084],
                    [0.170, -0.096],
                    [0.300, -0.108],
                ],
                p,
            ),
        );
    c = c.over(coat(vec3(0.56, 0.235, 0.190)), 0.9 * chin);
    c = c.over(
        coat(vec3(0.62, 0.175, 0.105)),
        0.7 * (1.0 - head) * smooth(0.26, 0.08, s.up),
    );
    // Lips and the blade of the jaw are red, dappled with pink.
    let cleft = past(
        &[
            [0.0, 0.026],
            [0.018, 0.027],
            [0.035, 0.0145],
            [0.055, 0.001],
            [0.071, -0.014],
            [0.094, -0.040],
            [0.115, -0.075],
        ],
        p,
    );
    let jaws =
        smooth(0.030, 0.022, cleft) * smooth(-0.025, -0.017, cleft) * smooth(0.140, 0.132, p.x);
    let dapple = smooth(-0.05, 0.25, soft_noise(p * 85.0 + 7.0));
    let red = vec3(0.60, 0.085, 0.045).lerp(vec3(0.60, 0.215, 0.150), 0.75 * dapple);
    c = c.over(coat(red), 0.88 * jaws);
    c = c.over(
        coat(vec3(0.46, 0.060, 0.045)),
        0.8 * smooth(0.032, 0.006, p.x) * smooth(0.030, 0.015, p.y),
    );
    let hem = smooth(0.62, 0.98, s.edge);
    c.colour *= 1.0 + 0.10 * (s.own - 0.5) - 0.08 * hem * smooth(-0.02, 0.02, s.cover);
    c
}
