//! The rainbow trout of the rivers of the Pacific coast. Measured on
//! photographs of living ones; numbers of fin rays, scales and bones are
//! those of the kind.

use super::{
    Coat, Eye, Film, Fin, Inside, Mouth, Plan, Scales, Seat, Skull, Spot, Teeth, flecks, grains,
    soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::{along, noise};
use crate::swim::Stroke;
use bevy_math::{vec2, vec3};
use foreplay_eyes::AnimalEye;

pub static RAINBOW: Plan = Plan {
    name: "trout",
    long: 380.0,
    back: &[
        [0.0, 0.0],
        [0.004, 0.012],
        [0.012, 0.022],
        [0.030, 0.033],
        [0.050, 0.042],
        [0.080, 0.052],
        [0.100, 0.058],
        [0.150, 0.074],
        [0.200, 0.086],
        [0.250, 0.094],
        [0.300, 0.099],
        [0.400, 0.105],
        [0.480, 0.106],
        [0.550, 0.097],
        [0.600, 0.086],
        [0.700, 0.069],
        [0.800, 0.054],
        [0.860, 0.045],
        [0.920, 0.041],
        [0.970, 0.045],
        [1.000, 0.049],
        [1.030, 0.052],
    ],
    belly: &[
        [0.0, -0.006],
        [0.004, -0.021],
        [0.010, -0.031],
        [0.030, -0.0475],
        [0.060, -0.062],
        [0.100, -0.077],
        [0.150, -0.087],
        [0.200, -0.094],
        [0.250, -0.103],
        [0.300, -0.110],
        [0.400, -0.120],
        [0.500, -0.121],
        [0.560, -0.114],
        [0.620, -0.107],
        [0.700, -0.100],
        [0.740, -0.092],
        [0.800, -0.072],
        [0.850, -0.057],
        [0.920, -0.052],
        [0.970, -0.057],
        [1.000, -0.061],
        [1.030, -0.062],
    ],
    wide: &[
        [0.0, 0.0],
        [0.003, 0.0085],
        [0.012, 0.0165],
        [0.030, 0.0255],
        [0.060, 0.0350],
        [0.100, 0.0430],
        [0.150, 0.0500],
        [0.220, 0.0560],
        [0.320, 0.0610],
        [0.450, 0.0610],
        [0.600, 0.0530],
        [0.720, 0.0410],
        [0.820, 0.0290],
        [0.900, 0.0195],
        [0.960, 0.0120],
        [1.000, 0.0060],
        [1.030, 0.0010],
    ],
    full: 0.80,
    mouth: Mouth {
        cleft: &[
            [0.002, -0.012],
            [0.012, -0.0185],
            [0.030, -0.0290],
            [0.060, -0.0445],
            [0.090, -0.0600],
        ],
        gape: 0.16,
        lip: 0.0042,
        tip: 0.001,
        strap: &[
            [0.026, -0.0215],
            [0.055, -0.0370],
            [0.085, -0.0540],
            [0.108, -0.0670],
        ],
        strap_wide: 0.0082,
        teeth: Teeth::Cones(19, 0.0026),
    },
    cover: &[
        [0.190, 0.036],
        [0.212, 0.018],
        [0.232, -0.004],
        [0.244, -0.030],
        [0.243, -0.055],
        [0.228, -0.075],
        [0.200, -0.087],
        [0.160, -0.090],
    ],
    ridge: &[
        [0.172, 0.018],
        [0.180, -0.008],
        [0.185, -0.035],
        [0.181, -0.058],
        [0.165, -0.074],
        [0.140, -0.080],
    ],
    crisp: 0.90,
    eye: Eye {
        kind: AnimalEye::Trout,
        at: vec2(0.080, -0.007),
        open: 0.0225,
        bulge: 0.10,
    },
    nostrils: &[[0.0315, 0.0055, 0.0044]],
    side: &[
        [0.205, 0.016],
        [0.300, 0.004],
        [0.450, -0.002],
        [0.600, -0.010],
        [0.800, -0.011],
        [1.000, -0.006],
    ],
    scales: Scales {
        high: 0.0068,
        long: 0.88,
        rise: 0.085,
        jitter: 0.22,
        cheek: 0.0,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.478, 0.602),
            rim: &[
                [0.548, 0.214],
                [0.565, 0.226],
                [0.582, 0.220],
                [0.605, 0.196],
                [0.632, 0.160],
                [0.660, 0.120],
                [0.670, 0.100],
            ],
            rays: 13.0,
            spines: 0.0,
            cut: 0.0,
            bow: 0.10,
            wave: vec2(0.008, 5.0),
            dye: |u, v, ray| {
                let (d, own) = flecks(vec2(u * 9.0 + 2.0 * v, v * 8.0), 0.7);
                spotted(ray, v, d + 0.16 * own, 0.34)
            },
        },
        Fin {
            seat: Seat::Back(0.803, 0.842),
            rim: &[
                [0.820, 0.068],
                [0.838, 0.074],
                [0.854, 0.069],
                [0.862, 0.055],
            ],
            rays: 0.01,
            spines: 0.0,
            cut: 0.0,
            bow: 0.10,
            wave: vec2(0.001, 3.0),
            dye: |u, v, _| Film {
                colour: vec3(0.115, 0.105, 0.045).lerp(
                    vec3(0.02, 0.02, 0.015),
                    0.8 * smooth(0.75, 0.95, v) + 0.1 * u,
                ),
                clear: 0.25,
            },
        },
        Fin {
            seat: Seat::Belly(0.727, 0.842),
            rim: &[
                [0.800, -0.148],
                [0.825, -0.157],
                [0.845, -0.146],
                [0.858, -0.115],
                [0.858, -0.075],
            ],
            rays: 12.0,
            spines: 0.0,
            cut: 0.0,
            bow: 0.10,
            wave: vec2(0.006, 4.0),
            dye: |u, v, ray| rosy(u, v, ray),
        },
        Fin {
            seat: Seat::Tail,
            rim: &[
                [1.135, 0.122],
                [1.142, 0.104],
                [1.133, 0.066],
                [1.118, 0.030],
                [1.108, 0.000],
                [1.118, -0.032],
                [1.134, -0.070],
                [1.145, -0.108],
                [1.138, -0.126],
            ],
            rays: 24.0,
            spines: 0.0,
            cut: 0.0,
            bow: 0.05,
            wave: vec2(0.007, 4.0),
            dye: |u, v, ray| {
                let (d, own) = flecks(vec2(u * 13.0, v * 7.0), 0.8);
                spotted(ray, v, d + 0.20 * own, 0.30)
            },
        },
        Fin {
            seat: Seat::Pelvic(0.520, 0.560, 0.45),
            rim: &[
                [0.565, -0.196],
                [0.582, -0.206],
                [0.602, -0.186],
                [0.612, -0.155],
                [0.606, -0.130],
            ],
            rays: 10.0,
            spines: 0.0,
            cut: 0.0,
            bow: 0.08,
            wave: vec2(0.004, 4.0),
            dye: |u, v, ray| rosy(u, v, ray),
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.232, -0.078),
                base: 0.026,
                off: 0.62,
                hang: 0.42,
                twist: 0.95,
            },
            rim: &[
                [0.128, 0.000],
                [0.139, -0.014],
                [0.134, -0.034],
                [0.116, -0.050],
                [0.086, -0.058],
                [0.050, -0.052],
            ],
            rays: 14.0,
            spines: 0.0,
            cut: 0.0,
            bow: 0.06,
            wave: vec2(0.004, 5.0),
            dye: |u, v, ray| rosy(u, v, ray),
        },
    ],
    dress: super::Dress {
        skull: Some(&TROUT_SKULL),
        ..super::BARE
    },
    finlets: None,
    paint,
    inside: Inside {
        trunk: 38,
        tail: 25,
        spine: &[
            [0.19, 0.022],
            [0.30, 0.012],
            [0.50, 0.000],
            [0.75, -0.006],
            [0.94, -0.004],
            [1.00, 0.012],
        ],
        flesh: vec3(0.62, 0.235, 0.130),
        red: 0.013,
        warm: false,
        fingers: 60,
        throat: 11,
        loops: 0,
        stomach: true,
        gas: 0.36,
        waist: 0.0,
    },
    stroke: Stroke {
        fast: 2.6,
        slow: 0.35,
        rate: 4.2,
        sweep: 0.80,
        lag: 0.95,
        row: 0.35,
        turn: 2.6,
        rises: false,
    },
};

static TROUT_SKULL: Skull = Skull {
    lips: [0.0032, 0.0042],
    plate: &[
        [0.024, -0.0215, 0.0028],
        [0.05, -0.0385, 0.0055],
        [0.078, -0.056, 0.008],
        [0.1, -0.069, 0.0092],
    ],
    ring: (1.09, vec3(0.1, 0.075, 0.03)),
    spines: &[],
    edges: [1.0, 1.0],
    soft: 0.35,
    rays: 1.0,
};

/// Olive grey skin with black spots in rows.
fn spotted(ray: f32, v: f32, d: f32, size: f32) -> Film {
    let base = vec3(0.150, 0.130, 0.070).lerp(vec3(0.185, 0.150, 0.110), v);
    let dark = smooth(size + 0.10, size - 0.04, d) * smooth(0.02, 0.14, v);
    let colour = base.lerp(vec3(0.012, 0.012, 0.010), 0.93 * dark);
    let rim = smooth(0.90, 1.0, v);
    Film {
        colour: colour.lerp(vec3(0.33, 0.30, 0.28), 0.35 * rim) * (0.85 + 0.25 * ray),
        clear: 0.55 * (1.0 - 0.8 * dark) * (1.0 - 0.7 * ray),
    }
}

/// Those below: rosy olive, with a white leading edge.
fn rosy(u: f32, v: f32, ray: f32) -> Film {
    let base = vec3(0.260, 0.140, 0.085).lerp(vec3(0.150, 0.120, 0.090), smooth(0.1, 0.8, v));
    let white = smooth(0.10, 0.03, u) * smooth(0.25, 0.6, v);
    Film {
        colour: base.lerp(vec3(0.66, 0.64, 0.60), 0.85 * white) * (0.82 + 0.28 * ray),
        clear: 0.55 * (1.0 - 0.7 * ray) * (1.0 - 0.6 * white),
    }
}

fn paint(s: &Spot) -> Coat {
    let p = s.p;
    let up = s.up;
    let cloud = soft_noise(p * 9.0);
    let fine = soft_noise(p * 60.0);
    // Olive over the back, silver with a breath of brass down the side, white
    // below.
    let high = up + 0.018 * cloud + 0.010 * fine;
    let mut c = Coat {
        colour: vec3(0.60, 0.58, 0.50),
        silver: 0.62,
        play: 0.35,
        rough: 0.30,
        lift: 0.0,
    };
    c = c.over(
        Coat {
            colour: vec3(0.46, 0.40, 0.22),
            silver: 0.58,
            play: 0.30,
            rough: 0.30,
            lift: 0.0,
        },
        smooth(0.50, 0.66, high),
    );
    c = c.over(
        Coat {
            colour: vec3(0.105, 0.105, 0.036) * (1.0 + 0.25 * fine),
            silver: 0.22,
            play: 0.25,
            rough: 0.34,
            lift: 0.0,
        },
        smooth(0.60, 0.80, high),
    );
    c = c.over(
        Coat {
            colour: vec3(0.70, 0.69, 0.66),
            silver: 0.18,
            play: 0.1,
            rough: 0.36,
            lift: 0.0,
        },
        smooth(0.27, 0.12, high),
    );
    // The rainbow: a rose band along the line of the side.
    let band = (-((s.arc + 0.004 + 0.006 * cloud) / 0.0165).powi(2)).exp()
        * smooth(0.215, 0.27, p.x)
        * smooth(1.02, 0.90, p.x)
        * (0.86 + 0.25 * soft_noise(vec2(p.x * 30.0, s.arc * 40.0)));
    c = c.over(
        Coat {
            colour: vec3(0.72, 0.105, 0.105),
            silver: 0.46,
            play: 0.35,
            rough: 0.30,
            lift: 0.0,
        },
        0.88 * band.min(1.0),
    );
    // Each scale has a dark hem, sown with dark grains, and its own shade.
    let body = smooth(0.0, 0.006, s.cover);
    let hem = smooth(0.42, 0.95, s.edge + 0.10 * noise(p * 420.0)) * smooth(0.12, 0.50, up);
    c.colour *= 1.0 + body * (0.26 * (s.own - 0.5) - 0.66 * hem);
    c.silver *= 1.0 - body * 0.55 * hem;
    // Some of the scales catch gold.
    let gold = body * smooth(0.55, 0.75, up) * smooth(0.93, 0.99, s.own);
    c.colour = c.colour.lerp(vec3(0.95, 0.72, 0.28), 0.45 * gold);
    c.silver = c.silver.max(0.8 * gold);

    // The head: olive brown above, brass and rose on the cheeks.
    let head = 1.0 - smooth(-0.004, 0.004, s.cover);
    if head > 0.0 {
        let brown = vec3(0.048, 0.038, 0.018) * (1.0 + 0.30 * fine + 0.20 * cloud);
        let mut h = Coat {
            colour: vec3(0.235, 0.165, 0.105) * (1.0 + 0.25 * soft_noise(p * 30.0)),
            silver: 0.42,
            play: 0.4,
            rough: 0.30,
            lift: 0.0,
        };
        // The upper lip is as dark as the snout, right to the front.
        let lip = along(RAINBOW.mouth.cleft, p.x);
        let nose = smooth(0.030, 0.010, p.x) * smooth(lip - 0.002, lip + 0.001, p.y);
        let top = (up + 0.02 * soft_noise(p * 24.0)).max(0.85 * nose);
        h = h.over(
            Coat {
                silver: 0.10,
                ..Coat::dull(brown)
            },
            smooth(0.56, 0.72, top).max(smooth(0.055, 0.020, p.x)),
        );
        // Dusk and pale brass in patches, as crystals lie under it unevenly.
        let torn = |f: f32, o: f32| soft_noise(p * f + o + 0.6 * soft_noise(p * 40.0 + o));
        h.colour *= (1.0 + 0.75 * torn(38.0, 3.0) + 0.45 * torn(95.0, 17.0)).max(0.2);
        h.silver = (h.silver + 0.35 * torn(46.0, 11.0)).clamp(0.05, 0.9);
        // Rose on the plate over the gills, and before its ridge.
        let on = |x: f32, y: f32, a: f32, b: f32| {
            let off = vec2((p.x - x) / a, (p.y - y) / b).length();
            smooth(
                1.30,
                0.35,
                off + 0.55 * torn(34.0, 20.0) + 0.22 * torn(120.0, 9.0),
            )
        };
        let rose = on(0.212, -0.024, 0.036, 0.040).max(0.70 * on(0.160, -0.024, 0.030, 0.034));
        h = h.over(
            Coat {
                colour: vec3(0.56, 0.185, 0.180)
                    .lerp(
                        vec3(0.62, 0.34, 0.15),
                        0.6 * smooth(0.0, 0.5, torn(60.0, 31.0)),
                    )
                    .lerp(
                        vec3(0.42, 0.18, 0.34),
                        0.25 * smooth(0.1, 0.5, torn(52.0, 47.0)),
                    ),
                silver: 0.62,
                play: 0.7,
                rough: 0.25,
                lift: 0.0,
            },
            0.80 * rose * smooth(-0.55, 0.15, torn(70.0, 63.0)),
        );
        // Patches of gold behind and over the eye, a blue one on the jaw.
        let patch = smooth(0.05, 0.45, soft_noise(p * 55.0 + 4.0));
        let gold = on(0.140, 0.014, 0.040, 0.024)
            .max(on(0.118, -0.026, 0.016, 0.014))
            .max(on(0.205, 0.012, 0.028, 0.016))
            * patch;
        h = h.over(
            Coat {
                colour: vec3(0.85, 0.66, 0.24),
                silver: 0.85,
                play: 0.6,
                rough: 0.24,
                lift: 0.0,
            },
            0.85 * gold,
        );
        h = h.over(
            Coat {
                colour: vec3(0.42, 0.52, 0.62),
                silver: 0.65,
                play: 0.8,
                rough: 0.28,
                lift: 0.0,
            },
            0.65 * on(0.128, -0.058, 0.018, 0.014),
        );
        // White under the jaw.
        h = h.over(
            Coat {
                silver: 0.10,
                ..Coat::dull(vec3(0.62, 0.59, 0.55))
            },
            smooth(0.26, 0.08, up + 0.03 * fine) * (1.0 - nose),
        );
        // Grains of black all over it, finer towards the lips.
        let (d, own) = grains(s.q * 620.0);
        let grain = smooth(0.42, 0.22, d) * smooth(0.25, 0.75, own + 0.35 * cloud);
        h.colour *= 1.0 - 0.60 * grain * smooth(0.10, 0.35, up);
        h.silver *= 1.0 - 0.4 * grain;
        c = c.over(h, head);
    }
    // Black spots: many on back and tail, few below the band, some on the head.
    let q = vec2(p.x, s.arc) * vec2(66.0, 72.0);
    let warp = 0.24 * vec2(noise(q * 1.7), noise(q * 1.7 + 40.0))
        + 0.14 * vec2(noise(q * 4.6 + 9.0), noise(q * 4.6 + 60.0));
    let (d, own) = flecks(q + warp, 0.95);
    let many = smooth(0.44, 0.62, up) * 0.80 + 0.25 * smooth(0.65, 0.95, p.x)
        - 0.45 * smooth(0.20, 0.10, p.x);
    let size = 0.13 + 0.24 * (own * 7.3).fract();
    let spot = smooth(
        size + 0.07,
        size - 0.09,
        d + 0.10 * noise(q * 5.0) + 0.05 * noise(q * 13.0),
    ) * smooth(1.0, 0.9, own / many.max(0.01));
    c = c.over(
        Coat {
            colour: vec3(0.012, 0.012, 0.010),
            silver: 0.05,
            play: 0.0,
            rough: 0.34,
            lift: 0.0,
        },
        0.94 * spot * smooth(1.25, 1.6, s.eye / 0.0225),
    );
    c
}
