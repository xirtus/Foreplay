//! The bluebarred parrotfish, which grazes the reefs from the Sea of Cortez to
//! the Red Sea: a grown male. Measured on photographs of living ones, the main
//! one in the public domain (CC0).

use super::{Coat, Eye, Film, Fin, Inside, Mouth, Plan, Scales, Seat, Spot, Teeth, soft_noise};
use crate::coat::smooth;
use crate::garibaldi::noise;
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

const TEAL: Vec3 = vec3(0.012, 0.175, 0.265);
const PINK: Vec3 = vec3(0.640, 0.140, 0.175);
const BLUE: Vec3 = vec3(0.006, 0.130, 0.660);

pub static BLUEBARRED: Plan = Plan {
    name: "parrotfish",
    long: 420.0,
    back: &[
        [0.0, -0.002],
        [0.004, 0.018],
        [0.015, 0.035],
        [0.030, 0.049],
        [0.050, 0.063],
        [0.080, 0.083],
        [0.100, 0.100],
        [0.140, 0.130],
        [0.200, 0.160],
        [0.250, 0.181],
        [0.300, 0.198],
        [0.350, 0.209],
        [0.420, 0.216],
        [0.500, 0.217],
        [0.560, 0.212],
        [0.620, 0.198],
        [0.680, 0.180],
        [0.740, 0.154],
        [0.800, 0.122],
        [0.850, 0.095],
        [0.880, 0.087],
        [0.920, 0.084],
        [0.970, 0.086],
        [1.000, 0.089],
        [1.030, 0.091],
    ],
    belly: &[
        [0.0, -0.010],
        [0.005, -0.022],
        [0.014, -0.044],
        [0.030, -0.060],
        [0.050, -0.073],
        [0.100, -0.095],
        [0.150, -0.115],
        [0.200, -0.131],
        [0.270, -0.144],
        [0.350, -0.150],
        [0.450, -0.145],
        [0.550, -0.130],
        [0.600, -0.119],
        [0.700, -0.092],
        [0.800, -0.058],
        [0.850, -0.046],
        [0.900, -0.044],
        [0.950, -0.050],
        [1.000, -0.058],
        [1.030, -0.060],
    ],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.0120],
        [0.015, 0.0225],
        [0.040, 0.0345],
        [0.080, 0.0480],
        [0.150, 0.0670],
        [0.250, 0.0820],
        [0.350, 0.0870],
        [0.500, 0.0810],
        [0.650, 0.0620],
        [0.800, 0.0380],
        [0.900, 0.0230],
        [0.960, 0.0140],
        [1.000, 0.0070],
        [1.030, 0.0010],
    ],
    full: 0.86,
    mouth: Mouth {
        cleft: &[
            [0.002, -0.0165],
            [0.012, -0.0195],
            [0.028, -0.0205],
            [0.046, -0.0190],
        ],
        gape: 0.27,
        lip: 0.0034,
        tip: 0.004,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Beak(0.0070),
    },
    cover: &[
        [0.268, 0.108],
        [0.296, 0.085],
        [0.316, 0.050],
        [0.322, 0.012],
        [0.316, -0.030],
        [0.295, -0.070],
        [0.255, -0.105],
        [0.205, -0.122],
    ],
    ridge: &[
        [0.225, 0.045],
        [0.232, 0.010],
        [0.228, -0.030],
        [0.205, -0.065],
        [0.165, -0.085],
    ],
    crisp: 0.22,
    eye: Eye {
        kind: AnimalEye::Parrotfish,
        at: vec2(0.158, 0.043),
        open: 0.0190,
        bulge: 0.14,
    },
    nostrils: &[[0.112, 0.064, 0.0026], [0.122, 0.069, 0.0020]],
    side: &[
        [0.290, 0.112],
        [0.400, 0.135],
        [0.550, 0.130],
        [0.680, 0.098],
        [0.780, 0.055],
        [0.900, 0.024],
        [1.000, 0.016],
    ],
    scales: Scales {
        high: 0.0500,
        long: 0.68,
        rise: 0.022,
        jitter: 0.020,
        cheek: 0.04,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.300, 0.872),
            rim: &[
                [0.335, 0.216],
                [0.400, 0.235],
                [0.500, 0.246],
                [0.580, 0.240],
                [0.660, 0.220],
                [0.740, 0.192],
                [0.800, 0.162],
                [0.850, 0.128],
                [0.884, 0.098],
            ],
            rays: 19.0,
            spines: 9.0,
            cut: 0.06,
            bow: 0.04,
            wave: vec2(0.010, 7.0),
            dye: |u, v, ray| banded(v * (1.0 + 0.1 * u), ray, 0.10, 0.70),
        },
        Fin {
            seat: Seat::Belly(0.600, 0.868),
            rim: &[
                [0.632, -0.140],
                [0.680, -0.152],
                [0.720, -0.147],
                [0.760, -0.133],
                [0.820, -0.098],
                [0.870, -0.074],
                [0.896, -0.060],
            ],
            rays: 12.0,
            spines: 3.0,
            cut: 0.05,
            bow: 0.05,
            wave: vec2(0.008, 5.0),
            dye: |_, v, ray| banded(v, ray, 0.26, 0.62),
        },
        Fin {
            seat: Seat::Tail,
            rim: &[
                [1.290, 0.112],
                [1.225, 0.090],
                [1.180, 0.062],
                [1.156, 0.026],
                [1.146, -0.010],
                [1.148, -0.046],
                [1.166, -0.082],
                [1.204, -0.118],
                [1.262, -0.148],
            ],
            rays: 16.0,
            spines: 0.0,
            cut: 0.0,
            bow: 0.05,
            wave: vec2(0.008, 4.0),
            dye: |u, v, ray| {
                // Blue, with a rose stripe along each lobe.
                let s = (2.0 * u - 1.0).abs();
                let rose = smooth(0.13, 0.05, (s - 0.80).abs()) * smooth(0.06, 0.25, v);
                let web = smooth(0.0, 0.5, v) * (1.0 - s);
                let base = vec3(0.004, 0.150, 0.400).lerp(vec3(0.006, 0.085, 0.300), web);
                Film {
                    colour: base.lerp(vec3(0.50, 0.105, 0.240), 0.85 * rose) * (0.80 + 0.35 * ray),
                    clear: 0.45 * web * (1.0 - 0.7 * ray),
                }
            },
        },
        Fin {
            seat: Seat::Pelvic(0.342, 0.385, 0.42),
            rim: &[
                [0.452, -0.206],
                [0.466, -0.196],
                [0.462, -0.178],
                [0.446, -0.164],
                [0.424, -0.156],
            ],
            rays: 6.0,
            spines: 1.0,
            cut: 0.04,
            bow: 0.05,
            wave: vec2(0.004, 4.0),
            dye: |u, v, ray| Film {
                colour: BLUE
                    .lerp(vec3(0.48, 0.42, 0.50), smooth(0.05, 0.22, u))
                    .lerp(BLUE * 1.2, 0.5 * smooth(0.85, 1.0, v))
                    * (0.8 + 0.3 * ray),
                clear: 0.5 * smooth(0.05, 0.2, u),
            },
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.32, -0.030),
                base: 0.036,
                off: 0.72,
                hang: 0.42,
                twist: 0.35,
            },
            rim: &[
                [0.140, 0.016],
                [0.150, -0.004],
                [0.142, -0.030],
                [0.122, -0.056],
                [0.094, -0.074],
                [0.058, -0.074],
            ],
            rays: 14.0,
            spines: 0.0,
            cut: 0.0,
            bow: 0.05,
            wave: vec2(0.005, 5.0),
            dye: |u, v, ray| {
                let edge = smooth(0.24, 0.06, u);
                Film {
                    colour: vec3(0.070, 0.180, 0.330).lerp(BLUE, 0.9 * edge)
                        * (0.75 + 0.40 * ray)
                        * (1.0 - 0.2 * v),
                    clear: 0.70 * (1.0 - edge) * (1.0 - 0.75 * ray),
                }
            },
        },
    ],
    dress: super::BARE,
    finlets: None,
    paint,
    inside: Inside {
        trunk: 11,
        tail: 14,
        spine: &[
            [0.27, 0.098],
            [0.40, 0.080],
            [0.60, 0.052],
            [0.80, 0.030],
            [0.95, 0.020],
            [1.00, 0.024],
        ],
        flesh: vec3(0.62, 0.42, 0.36),
        red: 0.020,
        warm: false,
        fingers: 0,
        throat: 5,
        loops: 4,
        stomach: false,
        gas: 0.27,
        waist: 0.0,
    },
    stroke: Stroke {
        fast: 1.8,
        slow: 0.35,
        rate: 3.2,
        sweep: 0.62,
        lag: 0.75,
        row: 1.0,
        turn: 2.4,
        rises: false,
    },
};

/// Rose between two blue hems.
fn banded(v: f32, ray: f32, low: f32, high: f32) -> Film {
    let rose = smooth(low - 0.05, low + 0.06, v) * smooth(high + 0.06, high - 0.04, v);
    Film {
        colour: vec3(0.006, 0.180, 0.720).lerp(vec3(0.50, 0.075, 0.190), rose)
            * (0.82 + 0.30 * ray),
        clear: 0.25 * rose * (1.0 - 0.7 * ray),
    }
}

fn paint(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * 11.0);
    let fine = soft_noise(p * 70.0);
    let coat = |colour: Vec3| Coat {
        colour,
        silver: 0.16,
        play: 0.25,
        rough: 0.36,
        lift: 0.0,
    };
    let edge = 0.012 * cloud;
    // Rose all over, paling to grey blue at the belly.
    let mut c = coat(PINK * (1.0 + 0.10 * cloud + 0.05 * fine));
    c = c.over(
        coat(vec3(0.42, 0.38, 0.46)),
        0.85 * smooth(0.30, 0.10, s.up + 0.5 * edge),
    );
    // Every scale of the flank bears a teal field that leaves its hem rose:
    // narrow and weak in front and below, wide behind.
    let far = smooth(0.30, 0.95, p.x);
    let side = smooth(0.265, 0.36, p.x + 0.35 * (p.y - 0.10).max(0.0));
    let oval = vec2(
        (s.on.x - 0.36) / (0.25 + 0.15 * far),
        s.on.y / (0.47 + 0.05 * far),
    );
    let round = oval.length() + 0.10 * noise(p * 90.0);
    let strong = side
        * (0.62 + 0.38 * smooth(0.40, 0.80, s.up).max(smooth(0.62, 0.84, p.x)))
        * smooth(0.04, 0.22, s.up);
    c = c.over(
        coat(TEAL * (1.0 + 0.12 * fine)),
        0.94 * strong * smooth(1.12, 0.80, round),
    );
    // The back is teal; rose hems run up into it like flames.
    let back = s.up + 0.4 * edge;
    let flame = side
        * smooth(0.16, 0.05, (s.on.x - 0.92).abs().min((s.on.x + 0.08).abs()))
        * smooth(0.99, 0.80, s.up);
    c = c.over(
        coat(TEAL * (1.0 + 0.15 * cloud)),
        smooth(0.70, 0.79, back) * (1.0 - 0.80 * flame),
    );
    // The root of the tail is blue.
    c = c.over(
        coat(vec3(0.005, 0.170, 0.420)),
        0.75 * smooth(0.955, 1.0, p.x),
    );

    // The head: teal above, rose cheeks, and marks round eye and mouth.
    let head = smooth(0.012, -0.012, s.cover);
    if head > 0.0 {
        let mark = |line: &[[f32; 2]], wide: f32| {
            let d = crate::garibaldi::beside(line, p).abs();
            let a = Vec2::from(line[0]);
            let b = Vec2::from(line[line.len() - 1]);
            let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
            let w = wide * (1.0 - 0.75 * t) + 0.0022 * soft_noise(p * 95.0);
            smooth(w + 0.0036, w - 0.0030, d)
        };
        let mut h = coat(PINK * vec3(1.0, 1.06, 1.0) * (1.0 + 0.08 * cloud));
        // Blushes of teal and lilac, no plain paint.
        let torn = soft_noise(p * 17.0 + 5.0) + 0.5 * soft_noise(p * 61.0);
        h.colour = h
            .colour
            .lerp(
                vec3(0.20, 0.17, 0.26),
                0.55 * smooth(-0.1, 0.8, torn + 2.2 * (0.115 - p.x)),
            )
            .lerp(
                vec3(0.70, 0.18, 0.16),
                0.4 * smooth(0.16, 0.26, p.x + 0.03 * torn),
            );
        h.silver = 0.16 + 0.14 * smooth(-0.2, 0.6, soft_noise(p * 120.0));
        let forehead = 0.052 + 0.34 * (p.x - 0.08) - 0.05 * smooth(0.12, 0.03, p.x);
        let teal = coat(TEAL * (1.0 + 0.18 * cloud));
        h = h.over(teal, smooth(-0.006, 0.012, p.y - forehead - 0.010 * cloud));
        // Snout and upper lip.
        h = h.over(
            coat(vec3(0.030, 0.215, 0.420)),
            0.92 * smooth(0.050, 0.022, p.x + 0.35 * (p.y - 0.01).abs())
                * smooth(-0.009, -0.004, p.y),
        );
        let stripes = mark(&[[0.176, 0.049], [0.200, 0.050], [0.224, 0.046]], 0.0075)
            .max(mark(
                &[[0.140, 0.052], [0.118, 0.048], [0.088, 0.042]],
                0.0055,
            ))
            .max(mark(
                &[[0.130, 0.018], [0.160, 0.024], [0.202, 0.019]],
                0.0055,
            ))
            .max(mark(
                &[[0.040, -0.034], [0.066, -0.031], [0.080, -0.036]],
                0.0085,
            ))
            .max(mark(
                &[[0.050, -0.070], [0.075, -0.057], [0.114, -0.048]],
                0.0080,
            ));
        h = h.over(coat(vec3(0.004, 0.235, 0.330)), 0.92 * stripes);
        h = h.over(
            coat(vec3(0.012, 0.050, 0.270)),
            0.92 * smooth(0.052, 0.030, p.x - 0.25 * (p.y + 0.06)) * smooth(-0.038, -0.048, p.y),
        );
        // Blue lid over the eye.
        let lid = smooth(1.75, 1.35, s.eye / 0.019) * smooth(0.044, 0.056, p.y);
        h = h.over(coat(vec3(0.006, 0.220, 0.560)), 0.9 * lid);
        h = h.over(
            coat(vec3(0.42, 0.38, 0.46)),
            0.85 * smooth(0.25, 0.09, s.up + 0.03 * cloud) * smooth(0.06, 0.12, p.x),
        );
        c = c.over(h, head);
    }
    c.colour *= 1.0 + 0.05 * (s.own - 0.5);
    c
}
