//! The yellowfin tuna of the warm Pacific, down to the mouth of the Sea of
//! Cortez and up to southern California. Measured on photographs.

use super::{
    Coat, Dress, Eye, Film, Fin, Finlets, Inside, Mouth, Plan, Scales, Seat, Skull, Spot, Teeth,
    grains, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::noise;
use crate::swim::Stroke;
use bevy_math::{Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

const YELLOW: Vec3 = vec3(0.86, 0.50, 0.020);

pub static YELLOWFIN: Plan = Plan {
    name: "tuna",
    long: 1150.0,
    back: &[
        [0.0, 0.026],
        [0.005, 0.038],
        [0.020, 0.053],
        [0.050, 0.073],
        [0.100, 0.099],
        [0.150, 0.119],
        [0.200, 0.134],
        [0.250, 0.146],
        [0.300, 0.153],
        [0.360, 0.157],
        [0.450, 0.155],
        [0.520, 0.149],
        [0.580, 0.138],
        [0.650, 0.115],
        [0.720, 0.090],
        [0.800, 0.060],
        [0.880, 0.032],
        [0.940, 0.017],
        [0.980, 0.015],
        [1.000, 0.018],
        [1.030, 0.022],
    ],
    belly: &[
        [0.0, 0.022],
        [0.005, 0.011],
        [0.020, -0.004],
        [0.050, -0.023],
        [0.100, -0.050],
        [0.150, -0.071],
        [0.200, -0.087],
        [0.270, -0.101],
        [0.350, -0.110],
        [0.450, -0.112],
        [0.550, -0.107],
        [0.620, -0.098],
        [0.700, -0.079],
        [0.780, -0.053],
        [0.860, -0.029],
        [0.930, -0.013],
        [0.980, -0.011],
        [1.000, -0.014],
        [1.030, -0.018],
    ],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.0120],
        [0.020, 0.0265],
        [0.050, 0.0440],
        [0.100, 0.0640],
        [0.180, 0.0850],
        [0.280, 0.0980],
        [0.400, 0.1000],
        [0.520, 0.0900],
        [0.640, 0.0690],
        [0.760, 0.0430],
        [0.860, 0.0230],
        [0.930, 0.0135],
        [0.980, 0.0100],
        [1.000, 0.0060],
        [1.030, 0.0010],
    ],
    full: 0.92,
    mouth: Mouth {
        cleft: &[
            [0.001, 0.0235],
            [0.015, 0.0170],
            [0.040, 0.0075],
            [0.068, -0.0025],
        ],
        gape: 0.10,
        lip: 0.0036,
        tip: 0.001,
        strap: &[
            [0.022, 0.0215],
            [0.045, 0.0135],
            [0.066, 0.0050],
            [0.077, 0.0000],
        ],
        strap_wide: 0.0062,
        teeth: Teeth::Cones(26, 0.0018),
    },
    cover: &[
        [0.205, 0.086],
        [0.222, 0.058],
        [0.234, 0.022],
        [0.239, -0.018],
        [0.234, -0.052],
        [0.215, -0.075],
        [0.180, -0.080],
        [0.140, -0.066],
    ],
    ridge: &[
        [0.163, 0.045],
        [0.177, 0.015],
        [0.179, -0.020],
        [0.166, -0.046],
        [0.138, -0.056],
    ],
    crisp: 0.75,
    eye: Eye {
        kind: AnimalEye::Tuna,
        at: vec2(0.082, 0.045),
        open: 0.0230,
        bulge: 0.02,
    },
    nostrils: &[[0.044, 0.053, 0.0014]],
    side: &[
        [0.225, 0.092],
        [0.300, 0.094],
        [0.420, 0.078],
        [0.550, 0.052],
        [0.750, 0.020],
        [1.000, 0.002],
    ],
    scales: Scales {
        high: 0.0048,
        long: 0.85,
        rise: 0.012,
        jitter: 0.030,
        cheek: 0.0,
    },
    keel: [0.965, 0.030, 0.014],
    fins: &[
        Fin {
            // It lies half down in its groove while the fish goes fast.
            seat: Seat::Back(0.315, 0.540),
            rim: &[
                [0.408, 0.196],
                [0.436, 0.190],
                [0.468, 0.177],
                [0.505, 0.165],
                [0.550, 0.152],
            ],
            rays: 13.0,
            spines: 13.0,
            cut: 0.22,
            bow: 0.05,
            wave: vec2(0.002, 5.0),
            dye: |_, v, ray| Film {
                colour: vec3(0.16, 0.15, 0.10).lerp(YELLOW * 0.8, smooth(0.1, 0.7, v))
                    * (0.75 + 0.3 * ray),
                clear: 0.4 * (1.0 - ray),
            },
        },
        Fin {
            seat: Seat::Back(0.568, 0.648),
            rim: &[
                [0.735, 0.240],
                [0.716, 0.208],
                [0.684, 0.180],
                [0.672, 0.150],
                [0.674, 0.122],
            ],
            rays: 14.0,
            spines: 0.0,
            cut: 0.0,
            bow: 0.10,
            wave: vec2(0.003, 3.0),
            dye: |u, v, ray| golden(u, v, ray),
        },
        Fin {
            seat: Seat::Belly(0.620, 0.692),
            rim: &[
                [0.742, -0.226],
                [0.730, -0.186],
                [0.714, -0.140],
                [0.706, -0.108],
                [0.710, -0.084],
            ],
            rays: 14.0,
            spines: 0.0,
            cut: 0.0,
            bow: 0.10,
            wave: vec2(0.003, 3.0),
            dye: |u, v, ray| golden(u, v, ray),
        },
        Fin {
            seat: Seat::Tail,
            rim: &[
                [1.185, 0.190],
                [1.145, 0.128],
                [1.103, 0.066],
                [1.078, 0.022],
                [1.072, 0.002],
                [1.078, -0.018],
                [1.103, -0.062],
                [1.145, -0.124],
                [1.185, -0.186],
            ],
            rays: 34.0,
            spines: 0.0,
            cut: 0.0,
            bow: 0.09,
            wave: vec2(0.002, 3.0),
            dye: |u, v, ray| {
                let s = (2.0 * u - 1.0).abs();
                let olive = vec3(0.070, 0.072, 0.045);
                Film {
                    colour: olive.lerp(YELLOW * 0.35, 0.22 * smooth(0.85, 0.4, s) * v)
                        * (0.8 + 0.3 * ray),
                    clear: 0.12,
                }
            },
        },
        Fin {
            seat: Seat::Pelvic(0.300, 0.338, 0.20),
            rim: &[
                [0.392, -0.158],
                [0.390, -0.144],
                [0.380, -0.130],
                [0.364, -0.122],
            ],
            rays: 6.0,
            spines: 1.0,
            cut: 0.0,
            bow: 0.05,
            wave: vec2(0.002, 3.0),
            dye: |u, v, ray| golden(u, v, ray),
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.246, 0.030),
                base: 0.032,
                off: 0.34,
                hang: 0.02,
                twist: 0.40,
            },
            rim: &[
                [0.330, -0.016],
                [0.285, -0.028],
                [0.220, -0.038],
                [0.150, -0.043],
                [0.075, -0.040],
            ],
            rays: 30.0,
            spines: 0.0,
            cut: 0.0,
            bow: 0.05,
            wave: vec2(0.002, 3.0),
            dye: |u, v, ray| Film {
                colour: vec3(0.030, 0.036, 0.045).lerp(YELLOW * 0.35, 0.35 * smooth(0.3, 0.9, u))
                    * (0.8 + 0.3 * ray + 0.1 * v),
                clear: 0.10,
            },
        },
    ],
    dress: Dress {
        skull: Some(&TUNA_SKULL),
        ..super::BARE
    },
    finlets: Some(Finlets {
        above: (9, 0.700, 0.948),
        below: (9, 0.722, 0.950),
        high: 0.016,
        colour: YELLOW,
    }),
    paint,
    inside: Inside {
        trunk: 18,
        tail: 21,
        spine: &[
            [0.20, 0.052],
            [0.35, 0.040],
            [0.60, 0.022],
            [0.85, 0.004],
            [1.00, 0.002],
        ],
        flesh: vec3(0.42, 0.055, 0.050),
        red: 0.028,
        warm: true,
        fingers: 90,
        throat: 7,
        loops: 2,
        stomach: true,
        gas: 0.20,
        waist: 0.0,
    },
    stroke: Stroke {
        fast: 9.0,
        slow: 1.6,
        rate: 5.5,
        sweep: 0.52,
        lag: 0.55,
        row: 0.0,
        turn: 1.7,
        rises: false,
    },
};

static TUNA_SKULL: Skull = Skull {
    lips: [0.0026, 0.0028],
    plate: &[
        [0.0200, 0.0200, 0.0022],
        [0.0450, 0.0105, 0.0040],
        [0.0640, 0.0010, 0.0062],
        [0.0745, -0.0060, 0.0082],
    ],
    ring: (1.22, vec3(0.035, 0.038, 0.042)),
    spines: &[],
    edges: [1.0, 1.0],
    soft: 0.15,
    rays: 0.0,
};

fn golden(u: f32, v: f32, ray: f32) -> Film {
    Film {
        colour: vec3(0.42, 0.34, 0.20).lerp(YELLOW, smooth(0.05, 0.45, v)) * (0.80 + 0.25 * ray)
            - vec3(0.05, 0.04, 0.0) * smooth(0.10, 0.0, u),
        clear: 0.30 * (1.0 - 0.6 * ray),
    }
}

fn paint(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * vec2(5.0, 11.0));
    let fine = soft_noise(p * 80.0);
    let silver = |colour: Vec3, silver: f32| Coat {
        colour,
        silver,
        play: 0.30,
        rough: 0.26,
        lift: 0.0,
    };
    // Silver below.
    let mut c = silver(vec3(0.52, 0.54, 0.55) * (1.0 + 0.06 * cloud), 0.80);
    // Pale lines and rows of dots down the belly.
    let bend = p.x + 0.16 * (p.y + 0.02).powi(2) / 0.01 * 0.10;
    let k = bend / 0.0265;
    let own = noise(vec2(k.round() * 3.7, 1.0));
    let off = (k - k.round()).abs() * 0.0265;
    let dots = if k.round().rem_euclid(2.0) < 0.5 {
        1.0
    } else {
        smooth(0.2, 0.6, (s.arc * 340.0 + 9.0 * own).sin())
    };
    let lines = smooth(0.0052, 0.0022, off + 0.0015 * noise(p * 130.0))
        * dots
        * smooth(0.27, 0.34, p.x)
        * smooth(0.93, 0.80, p.x)
        * smooth(0.045, 0.020, p.y)
        * smooth(0.02, 0.16, s.up);
    c = c.over(
        silver(vec3(0.36, 0.38, 0.41), 0.62),
        0.45 * smooth(0.28, 0.40, p.x),
    );
    c = c.over(silver(vec3(0.80, 0.82, 0.83), 0.72), 0.85 * lines);
    // A band of gold along the side, over which the back is steel blue to
    // black with a green and violet gleam where they meet.
    let edge = 0.098 - 0.02 * smooth(0.55, 0.30, p.x) - 0.115 * smooth(0.50, 1.0, p.x)
        + 0.004 * cloud
        + 0.002 * fine;
    let gold = smooth(edge - 0.052, edge - 0.020, p.y) * smooth(0.05, 0.12, p.x);
    c = c.over(silver(vec3(0.78, 0.47, 0.045), 0.50), 0.80 * gold);
    let green = smooth(edge - 0.014, edge - 0.002, p.y);
    c = c.over(silver(vec3(0.110, 0.17, 0.13), 0.55), 0.8 * green);
    let back = smooth(edge - 0.004, edge + 0.012, p.y);
    c = c.over(
        Coat {
            colour: vec3(0.009, 0.019, 0.040),
            silver: 0.32,
            play: 0.5,
            rough: 0.24,
            lift: 0.0,
        },
        back,
    );
    c.colour *= 1.0 + 0.10 * (s.own - 0.5) + 0.05 * fine;
    // The corselet: thicker scales behind the head.
    let head = smooth(0.003, -0.003, s.cover);
    if head > 0.0 {
        let mut h = silver(
            vec3(0.44, 0.45, 0.50) * (1.0 + 0.30 * soft_noise(p * 26.0) + 0.15 * fine),
            0.72,
        );
        let brass = smooth(0.030, 0.062, p.y) * smooth(0.10, 0.13, p.x);
        h = h.over(silver(vec3(0.58, 0.46, 0.12), 0.60), 0.6 * brass);
        // Black from the tip of the snout, over the eye, up to the shoulder.
        let top = 0.026 + 0.62 * p.x - 0.55 * (p.x - 0.060).max(0.0) + 0.10 * (p.x - 0.11).max(0.0);
        let under = p.y - top + 0.003 * soft_noise(p * 40.0);
        h = h.over(
            silver(vec3(0.30, 0.27, 0.075), 0.55),
            0.75 * smooth(-0.022, -0.004, under),
        );
        h = h.over(
            Coat {
                colour: vec3(0.006, 0.009, 0.015),
                silver: 0.25,
                play: 0.2,
                rough: 0.22,
                lift: 0.0,
            },
            smooth(-0.003, 0.004, under),
        );
        // Dusky lower jaw.
        h = h.over(
            silver(vec3(0.26, 0.27, 0.29), 0.45),
            0.7 * smooth(0.050, 0.020, p.x) * smooth(0.018, 0.006, p.y),
        );
        let (d, own) = grains(s.q * 420.0);
        h.colour *= 1.0 - 0.18 * smooth(0.35, 0.15, d) * own;
        c = c.over(h, head);
    }
    // Dark edges round the blade of the upper jaw.
    let mid = [
        [0.020, 0.0200],
        [0.045, 0.0105],
        [0.064, 0.0010],
        [0.0745, -0.0060],
    ];
    let wide = 0.0022 + 0.110 * (p.x - 0.020);
    let hem = (-((super::past(&mid, p).abs() - 1.08 * wide) / 0.0013).powi(2)).exp();
    let hem = hem * smooth(0.022, 0.040, p.x) * smooth(0.082, 0.078, p.x);
    c = c.over(silver(vec3(0.030, 0.034, 0.042), 0.25), 0.80 * hem);

    c
}
