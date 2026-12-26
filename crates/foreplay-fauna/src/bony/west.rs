//! More fishes of the Pacific coast: sheephead, kelp bass, lingcod and king
//! salmon. And from the rivers of South America, the red piranha.

use super::photo::Photo;
use super::{
    Coat, Dress, Eye, Film, Fin, Inside, Mouth, PERCH, Plan, ROWER, RUNNER, SOFT, Scales, Seat,
    Skull, Spot, Teeth, flecks, grains, past, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::noise;
use crate::swim::Stroke;
use bevy_math::{Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

fn hue(colour: Vec3) -> Coat {
    Coat {
        silver: 0.08,
        play: 0.1,
        rough: 0.36,
        ..Coat::dull(colour)
    }
}

fn foil(colour: Vec3, silver: f32) -> Coat {
    Coat {
        silver,
        play: 0.4,
        rough: 0.30,
        ..Coat::dull(colour)
    }
}

/// Skin between rays that is darker than they are.
fn web(colour: Vec3, clear: f32, ray: f32) -> Film {
    Film {
        colour: colour * (0.78 + 0.36 * ray),
        clear: clear * (1.0 - 0.75 * ray),
    }
}

/// A male California sheephead, with the heavy brow and white chin that a
/// female grows when she becomes one.
pub static SHEEPHEAD: Plan = {
    const AT: Photo = Photo {
        x: 0.005,
        y: 0.0,
        k: 1.01,
    };
    Plan {
        name: "sheephead",
        long: 620.0,
        back: line![AT; [0.005, 0.004], [0.010, 0.018], [0.024, 0.040], [0.048, 0.074], [0.090, 0.135], [0.115, 0.170],
            [0.145, 0.193], [0.190, 0.206], [0.240, 0.209], [0.300, 0.208], [0.440, 0.199], [0.580, 0.177],
            [0.720, 0.141], [0.820, 0.108], [0.900, 0.084], [0.960, 0.082], [1.000, 0.088], [1.040, 0.092]],
        belly: line![AT; [0.005, -0.010], [0.010, -0.034], [0.022, -0.058], [0.045, -0.084], [0.080, -0.106],
            [0.130, -0.120], [0.200, -0.132], [0.290, -0.143], [0.410, -0.154], [0.550, -0.146], [0.705, -0.120],
            [0.820, -0.088], [0.900, -0.068], [0.960, -0.062], [1.000, -0.064], [1.040, -0.068]],
        wide: &[
            [0.0, 0.0],
            [0.004, 0.014],
            [0.015, 0.027],
            [0.04, 0.042],
            [0.08, 0.058],
            [0.14, 0.074],
            [0.22, 0.086],
            [0.34, 0.090],
            [0.48, 0.084],
            [0.62, 0.066],
            [0.76, 0.044],
            [0.88, 0.027],
            [0.96, 0.017],
            [1.0, 0.009],
            [1.03, 0.001],
        ],
        full: 0.80,
        mouth: Mouth {
            cleft: line![AT; [0.005, -0.012], [0.026, -0.024], [0.055, -0.040], [0.084, -0.054], [0.130, -0.066]],
            gape: 0.03,
            lip: 0.0105,
            tip: 0.001,
            strap: &[],
            strap_wide: 0.0,
            teeth: Teeth::Cones(6, 0.0135),
        },
        cover: line![AT; [0.300, 0.110], [0.340, 0.078], [0.368, 0.040], [0.380, -0.010], [0.368, -0.060],
            [0.335, -0.105], [0.270, -0.130]],
        ridge: line![AT; [0.245, 0.070], [0.258, 0.020], [0.254, -0.040], [0.232, -0.085], [0.200, -0.110]],
        crisp: 0.55,
        eye: Eye {
            kind: AnimalEye::Sheephead,
            at: AT.at(0.184, 0.064),
            open: 0.0180,
            bulge: 0.22,
        },
        nostrils: &[[0.128, 0.052, 0.0022], [0.140, 0.058, 0.0020]],
        side: line![AT; [0.360, 0.090], [0.480, 0.108], [0.620, 0.096], [0.740, 0.070], [0.830, 0.032], [1.000, 0.010]],
        scales: Scales {
            high: 0.0240,
            long: 0.74,
            rise: 0.022,
            jitter: 0.040,
            cheek: 0.0,
        },
        keel: [0.0; 3],
        fins: &[
            Fin {
                seat: Seat::Back(0.300, 0.900),
                rim: line![AT; [0.345, 0.238], [0.440, 0.244], [0.540, 0.232], [0.640, 0.212], [0.740, 0.196],
                    [0.840, 0.178], [0.930, 0.148], [0.985, 0.116], [0.950, 0.090]],
                rays: 22.0,
                spines: 12.0,
                cut: 0.30,
                dye: |u, v, ray| {
                    web(
                        vec3(0.46, 0.060, 0.040).lerp(
                            vec3(0.030, 0.022, 0.026),
                            smooth(0.55, 0.75, u).max(smooth(0.25, 0.8, v)),
                        ),
                        0.18,
                        ray,
                    )
                },
                ..SOFT
            },
            Fin {
                seat: Seat::Belly(0.660, 0.895),
                rim: line![AT; [0.715, -0.158], [0.790, -0.160], [0.870, -0.156], [0.950, -0.132], [0.985, -0.104], [0.940, -0.075]],
                rays: 13.0,
                spines: 3.0,
                cut: 0.10,
                dye: |_, v, ray| {
                    web(
                        vec3(0.030, 0.024, 0.028)
                            .lerp(vec3(0.24, 0.25, 0.27), smooth(0.86, 0.97, v)),
                        0.2,
                        ray,
                    )
                },
                ..SOFT
            },
            Fin {
                rim: line![AT; [1.265, 0.200], [1.212, 0.128], [1.188, 0.062], [1.180, 0.006], [1.188, -0.050], [1.212, -0.112],
                    [1.250, -0.172]],
                rays: 16.0,
                bow: 0.05,
                dye: |_, v, ray| {
                    web(
                        vec3(0.022, 0.020, 0.024)
                            .lerp(vec3(0.42, 0.44, 0.46), smooth(0.93, 0.985, v)),
                        0.12,
                        ray,
                    )
                },
                ..SOFT
            },
            Fin {
                seat: Seat::Pelvic(0.395, 0.440, 0.45),
                rim: &[
                    [0.545, -0.262],
                    [0.560, -0.262],
                    [0.545, -0.225],
                    [0.520, -0.195],
                    [0.490, -0.175],
                ],
                rays: 6.0,
                spines: 1.0,
                cut: 0.05,
                dye: |u, v, ray| {
                    web(
                        vec3(0.46, 0.10, 0.085)
                            .lerp(vec3(0.030, 0.024, 0.030), smooth(0.2, 0.8, v + 0.2 * u)),
                        0.2,
                        ray,
                    )
                },
                ..SOFT
            },
            Fin {
                seat: Seat::Breast {
                    at: AT.at(0.392, -0.040),
                    base: 0.054,
                    off: 0.62,
                    hang: 0.15,
                    twist: 0.55,
                },
                rim: &[
                    [0.250, 0.052],
                    [0.256, 0.008],
                    [0.232, -0.044],
                    [0.186, -0.084],
                    [0.130, -0.098],
                    [0.070, -0.084],
                ],
                rays: 18.0,
                dye: |_, v, ray| {
                    web(
                        vec3(0.66, 0.115, 0.065)
                            .lerp(vec3(0.46, 0.120, 0.085), smooth(0.25, 0.95, v)),
                        0.34,
                        ray,
                    )
                },
                ..SOFT
            },
        ],
        dress: super::Dress {
            skull: Some(&SHEEPHEAD_SKULL),
            ..super::BARE
        },
        finlets: None,
        paint: sheephead,
        inside: Inside {
            trunk: 11,
            tail: 17,
            loops: 2,
            fingers: 0,
            stomach: false,
            throat: 6,
            flesh: vec3(0.68, 0.50, 0.45),
            ..PERCH
        },
        stroke: Stroke { fast: 1.8, ..ROWER },
    }
};

static SHEEPHEAD_SKULL: Skull = Skull {
    lips: [0.0135, 0.0125],
    plate: &[],
    ring: (1.3, vec3(0.03, 0.01, 0.016)),
    spines: &[],
    edges: [0.7, 0.15],
    soft: 0.0,
    rays: 0.0,
};

fn sheephead(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * 7.0);
    let fine = soft_noise(p * 60.0);
    let rag = 0.016 * soft_noise(p * 22.0) + 0.008 * (s.own - 0.5);
    let night = vec3(0.026, 0.021, 0.024);
    // Red between, paler below, each scale with a dusky hem.
    let mut c = hue(vec3(0.64, 0.105, 0.045) * (1.0 + 0.16 * cloud));
    c = c.over(
        hue(vec3(0.72, 0.38, 0.32)),
        0.85 * smooth(0.36, 0.10, s.up + 0.06 * cloud),
    );
    c = c.over(hue(vec3(0.46, 0.050, 0.044)), 0.5 * smooth(0.6, 0.95, s.up));
    let body = smooth(0.0, 0.008, s.cover);
    let hem = smooth(0.62, 0.96, s.edge) * body;
    c.colour *= Vec3::ONE.lerp(vec3(0.55, 0.46, 0.46), 0.50 * hem) * (1.0 + 0.16 * (s.own - 0.5));
    // Black behind.
    let aft = smooth(-0.022, 0.030, p.x - 0.742 + rag + 0.05 * (0.5 - s.up).abs());
    let mut dark = hue(night * (1.0 + 0.5 * (s.own - 0.5) - 0.3 * hem));
    dark.rough = 0.30;
    c = c.over(dark, 0.97 * aft);
    // The head: dusky wine that is black in front, and a white chin.
    let nape = [
        [0.262, 0.260],
        [0.292, 0.170],
        [0.32, 0.118],
        [0.352, 0.076],
    ];
    let head = smooth(0.006, -0.014, past(&nape, p) + rag * 0.8) * smooth(0.040, 0.076, p.y)
        + smooth(0.003, -0.003, s.cover) * smooth(0.110, 0.070, p.y);
    let mut h = hue(vec3(0.036, 0.025, 0.028) * (1.0 + 0.35 * cloud + 0.18 * fine));
    h = h.over(
        hue(vec3(0.095, 0.034, 0.036)),
        0.6 * smooth(-0.1, 0.4, soft_noise(p * 11.0 + 5.0)) * smooth(0.10, 0.25, p.x),
    );
    h.rough = 0.62;
    let (d, own) = grains(s.q * 210.0);
    h.colour *= 1.0 - 0.4 * smooth(0.36, 0.15, d) * smooth(0.4, 0.8, own);
    let lash = smooth(1.75, 1.10, s.eye / 0.0170) * (0.7 + 0.3 * fine);
    h = h.over(hue(vec3(0.58, 0.075, 0.070)), 0.75 * lash);
    let chin = [
        [0.0, -0.012],
        [0.040, -0.028],
        [0.082, -0.046],
        [0.125, -0.066],
        [0.175, -0.086],
        [0.215, -0.118],
    ];
    let white = smooth(
        0.003,
        -0.003,
        past(&chin, p) + 0.5 * rag * smooth(0.06, 0.12, p.x),
    ) * smooth(0.235, 0.205, p.x + rag);
    let mut pale = hue(vec3(0.74, 0.70, 0.68) * (1.0 + 0.05 * fine));
    pale.rough = 0.42;
    h = h.over(pale, 0.97 * white);
    c.over(h, head.clamp(0.0, 1.0))
}

/// The kelp bass, with pale squares down its back as light falls through kelp.
pub static KELP_BASS: Plan = Plan {
    name: "kelpbass",
    long: 380.0,
    back: &[
        [0.0, 0.006],
        [0.006, 0.018],
        [0.030, 0.036],
        [0.070, 0.062],
        [0.120, 0.088],
        [0.180, 0.116],
        [0.260, 0.146],
        [0.350, 0.166],
        [0.450, 0.172],
        [0.560, 0.162],
        [0.680, 0.136],
        [0.790, 0.098],
        [0.880, 0.062],
        [0.940, 0.050],
        [1.000, 0.052],
        [1.040, 0.054],
    ],
    belly: &[
        [0.0, -0.004],
        [0.004, -0.020],
        [0.020, -0.037],
        [0.060, -0.060],
        [0.110, -0.081],
        [0.180, -0.102],
        [0.270, -0.119],
        [0.380, -0.130],
        [0.500, -0.132],
        [0.620, -0.125],
        [0.720, -0.110],
        [0.810, -0.087],
        [0.890, -0.070],
        [0.950, -0.062],
        [1.000, -0.062],
        [1.040, -0.064],
    ],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.012],
        [0.02, 0.025],
        [0.06, 0.042],
        [0.12, 0.060],
        [0.20, 0.076],
        [0.30, 0.084],
        [0.45, 0.080],
        [0.60, 0.064],
        [0.75, 0.042],
        [0.88, 0.025],
        [0.96, 0.015],
        [1.0, 0.008],
        [1.03, 0.001],
    ],
    full: 0.84,
    mouth: Mouth {
        cleft: &[
            [0.002, 0.003],
            [0.030, -0.011],
            [0.065, -0.026],
            [0.100, -0.045],
            [0.122, -0.062],
        ],
        gape: 0.04,
        lip: 0.0058,
        tip: -0.004,
        strap: &[
            [0.040, -0.008],
            [0.075, -0.024],
            [0.105, -0.040],
            [0.132, -0.054],
        ],
        strap_wide: 0.0140,
        teeth: Teeth::Cones(16, 0.0030),
    },
    cover: &[
        [0.265, 0.076],
        [0.302, 0.040],
        [0.322, 0.000],
        [0.308, -0.048],
        [0.275, -0.084],
        [0.225, -0.104],
        [0.170, -0.104],
    ],
    ridge: &[
        [0.210, 0.058],
        [0.230, 0.010],
        [0.226, -0.045],
        [0.200, -0.078],
        [0.155, -0.090],
    ],
    crisp: 0.80,
    eye: Eye {
        kind: AnimalEye::Lingcod,
        at: vec2(0.131, 0.046),
        open: 0.0170,
        bulge: 0.16,
    },
    nostrils: &[[0.0854, 0.0395, 0.0032], [0.0934, 0.0450, 0.0028]],
    side: &[
        [0.290, 0.078],
        [0.420, 0.092],
        [0.560, 0.084],
        [0.700, 0.056],
        [0.820, 0.018],
        [1.000, -0.004],
    ],
    scales: Scales {
        high: 0.0125,
        long: 0.72,
        rise: 0.070,
        jitter: 0.080,
        cheek: 0.6,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.300, 0.610),
            rim: &[
                [0.330, 0.196],
                [0.355, 0.224],
                [0.395, 0.256],
                [0.440, 0.256],
                [0.500, 0.236],
                [0.560, 0.210],
                [0.625, 0.178],
            ],
            rays: 10.0,
            spines: 10.0,
            cut: 0.42,
            bow: 0.05,
            dye: |u, v, ray| bassy(u, v, ray, 0.0),
            ..SOFT
        },
        Fin {
            seat: Seat::Back(0.615, 0.880),
            rim: &[
                [0.660, 0.196],
                [0.720, 0.202],
                [0.800, 0.182],
                [0.870, 0.146],
                [0.920, 0.108],
                [0.915, 0.080],
            ],
            rays: 14.0,
            dye: |u, v, ray| bassy(u, v, ray, 0.3),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.660, 0.810),
            rim: &[
                [0.720, -0.156],
                [0.775, -0.176],
                [0.840, -0.174],
                [0.880, -0.156],
                [0.880, -0.128],
                [0.845, -0.105],
            ],
            rays: 10.0,
            spines: 3.0,
            cut: 0.15,
            dye: |u, v, ray| bassy(u, v, ray, 0.8),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.216, 0.132],
                [1.214, 0.090],
                [1.206, 0.042],
                [1.202, -0.006],
                [1.206, -0.054],
                [1.213, -0.100],
                [1.214, -0.143],
            ],
            rays: 17.0,
            bow: 0.05,
            dye: |u, v, ray| bassy(u, v, ray, 0.9),
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.320, 0.365, 0.45),
            rim: &[
                [0.455, -0.262],
                [0.480, -0.272],
                [0.480, -0.235],
                [0.460, -0.205],
                [0.430, -0.180],
            ],
            rays: 6.0,
            spines: 1.0,
            cut: 0.10,
            dye: |u, v, ray| bassy(u, v, ray, 0.9),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.322, -0.040),
                base: 0.046,
                off: 0.60,
                hang: -0.05,
                twist: 0.50,
            },
            rim: &[
                [0.140, 0.030],
                [0.164, 0.008],
                [0.168, -0.022],
                [0.154, -0.050],
                [0.122, -0.066],
                [0.084, -0.066],
            ],
            rays: 17.0,
            dye: |u, v, ray| bassy(u, v, ray, 1.0),
            ..SOFT
        },
    ],
    dress: super::Dress {
        skull: Some(&KELP_BASS_SKULL),
        ..super::BARE
    },
    finlets: None,
    paint: kelp_bass,
    inside: Inside {
        trunk: 10,
        tail: 14,
        fingers: 7,
        throat: 7,
        ..PERCH
    },
    stroke: Stroke {
        row: 0.4,
        fast: 2.4,
        ..ROWER
    },
};

static KELP_BASS_SKULL: Skull = Skull {
    lips: [0.0120, 0.0140],
    plate: &[
        [0.010, 0.0100, 0.0085],
        [0.036, 0.0010, 0.0095],
        [0.070, -0.0120, 0.0115],
        [0.108, -0.0310, 0.0128],
        [0.136, -0.0480, 0.0150],
    ],
    ring: (1.48, vec3(0.2, 0.17, 0.07)),
    spines: &[[0.33, -0.004, -0.15, 0.022, 0.006]],
    edges: [0.9, 0.55],
    soft: 0.75,
    rays: 0.0,
};

fn bassy(u: f32, v: f32, ray: f32, gold: f32) -> Film {
    let blot = smooth(0.05, 0.45, soft_noise(vec2(u * 7.0 + 3.0 * gold, v * 4.0)));
    let base = vec3(0.105, 0.090, 0.050).lerp(vec3(0.66, 0.32, 0.018), 0.92 * gold);
    web(
        base.lerp(
            vec3(0.045, 0.040, 0.026),
            (0.35 * blot + 0.50 * ray) * (1.0 - 0.6 * gold),
        ),
        0.66,
        ray,
    )
}

fn kelp_bass(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * 8.0);
    let torn = soft_noise(p * 46.0);
    let high = s.up + 0.05 * cloud;
    let mut c = foil(vec3(0.40, 0.34, 0.19), 0.22);
    c = c.over(foil(vec3(0.58, 0.56, 0.48), 0.28), smooth(0.36, 0.18, high));
    c = c.over(
        foil(vec3(0.040, 0.034, 0.018), 0.10),
        smooth(0.42, 0.60, high + 0.10 * (s.own - 0.5)),
    );
    // Pale squares in rows on the back, dusky ones in rows on the flank.
    let q = vec2(
        p.x * 21.0 + 1.3 * soft_noise(p * 20.0),
        s.arc * 27.0 + 1.1 * soft_noise(p * 18.0 + 9.0),
    );
    let row = q.y.round();
    let cell = vec2(q.x + 0.5 * row.rem_euclid(2.0), q.y);
    let off = (cell - cell.round()).abs();
    let block = smooth(
        0.36,
        0.26,
        off.x.max(off.y * 0.95) + 0.30 * torn + 0.22 * (s.own - 0.5),
    ) * smooth(0.30, 0.75, crate::garibaldi::hash(cell.round() + 5.0));
    let trunk = smooth(0.0, 0.03, s.cover);
    c = c.over(
        foil(vec3(0.42, 0.40, 0.31), 0.26),
        0.72 * block * smooth(0.56, 0.68, high) * smooth(0.98, 0.90, s.up) * trunk,
    );
    c = c.over(
        foil(vec3(0.070, 0.056, 0.028), 0.10),
        0.80 * smooth(
            0.0,
            0.5,
            (p.x * 88.0 + 3.2 * torn + 3.0 * cloud).sin() + 0.7 * torn - 0.30 + 0.9 * (s.own - 0.5),
        ) * smooth(0.66, 0.56, high)
            * smooth(0.30, 0.56, high)
            * trunk,
    );
    // Lines like worms over the cheeks, brass on the lower jaw.
    let head = smooth(0.008, -0.008, s.cover);
    let worm = (soft_noise(p * 40.0 + 1.6 * soft_noise(p * 24.0))).abs();
    c = c.over(
        foil(vec3(0.20, 0.150, 0.060), 0.16),
        0.7 * head * smooth(0.12, 0.03, worm) * smooth(0.95, 0.7, s.up),
    );
    c = c.over(
        foil(vec3(0.50, 0.36, 0.11), 0.2),
        0.6 * head * smooth(0.36, 0.14, high),
    );
    let (d, own) = grains(s.q * 260.0);
    c.colour *=
        1.0 - 0.45 * smooth(0.36, 0.16, d) * smooth(0.35, 0.8, own) * smooth(0.2, 0.5, s.up);
    // Pale fleshy lips, yellow at their edge.
    let cleft = past(
        &[
            [0.0, 0.004],
            [0.030, -0.011],
            [0.065, -0.026],
            [0.100, -0.045],
            [0.122, -0.062],
        ],
        p,
    );
    let lips =
        smooth(0.019, 0.013, cleft) * smooth(-0.024, -0.014, cleft) * smooth(0.158, 0.140, p.x);
    let flesh = vec3(0.33, 0.285, 0.165) * (1.0 + 0.20 * soft_noise(p * 40.0));
    let flesh = Coat {
        silver: 0.0,
        rough: 0.62,
        ..hue(flesh)
    };
    c = c.over(flesh, 0.92 * lips);
    let edge = smooth(0.010, 0.002, cleft.abs()) * smooth(0.120, 0.090, p.x);
    c = c.over(hue(vec3(0.52, 0.36, 0.09)), 0.5 * edge);
    let hem = smooth(0.6, 0.98, s.edge) * trunk;
    c.colour *= 1.0 + 0.22 * (s.own - 0.5) - 0.30 * hem;
    c
}

/// The lingcod, which lies on the rocks and swallows fishes half its size.
pub static LINGCOD: Plan = Plan {
    name: "lingcod",
    long: 900.0,
    back: &[
        [0.0, 0.004],
        [0.004, 0.014],
        [0.016, 0.026],
        [0.045, 0.042],
        [0.085, 0.060],
        [0.110, 0.070],
        [0.145, 0.074],
        [0.200, 0.082],
        [0.280, 0.092],
        [0.380, 0.094],
        [0.500, 0.086],
        [0.640, 0.070],
        [0.780, 0.050],
        [0.890, 0.036],
        [0.950, 0.033],
        [1.000, 0.036],
        [1.040, 0.038],
    ],
    belly: &[
        [0.0, -0.005],
        [0.004, -0.020],
        [0.018, -0.036],
        [0.050, -0.054],
        [0.100, -0.074],
        [0.160, -0.088],
        [0.240, -0.098],
        [0.340, -0.102],
        [0.460, -0.096],
        [0.580, -0.080],
        [0.700, -0.062],
        [0.820, -0.045],
        [0.910, -0.036],
        [0.960, -0.035],
        [1.000, -0.037],
        [1.040, -0.039],
    ],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.015],
        [0.018, 0.031],
        [0.05, 0.048],
        [0.10, 0.064],
        [0.17, 0.077],
        [0.25, 0.078],
        [0.38, 0.070],
        [0.52, 0.056],
        [0.68, 0.039],
        [0.82, 0.026],
        [0.92, 0.017],
        [1.0, 0.008],
        [1.03, 0.001],
    ],
    full: 0.82,
    mouth: Mouth {
        cleft: &[
            [0.004, 0.012],
            [0.018, 0.001],
            [0.042, -0.013],
            [0.070, -0.031],
            [0.118, -0.062],
        ],
        gape: 0.03,
        lip: 0.0060,
        tip: -0.007,
        strap: &[
            [0.045, -0.010],
            [0.085, -0.026],
            [0.120, -0.040],
            [0.143, -0.050],
        ],
        strap_wide: 0.0115,
        teeth: Teeth::Cones(15, 0.0062),
    },
    cover: &[
        [0.232, 0.052],
        [0.262, 0.024],
        [0.276, -0.010],
        [0.264, -0.046],
        [0.232, -0.076],
        [0.180, -0.088],
    ],
    ridge: &[
        [0.180, 0.036],
        [0.196, 0.004],
        [0.190, -0.034],
        [0.164, -0.064],
        [0.120, -0.074],
    ],
    crisp: 0.75,
    eye: Eye {
        kind: AnimalEye::Lingcod,
        at: vec2(0.104, 0.043),
        open: 0.0135,
        bulge: 0.30,
    },
    nostrils: &[[0.0686, 0.0330, 0.0028], [0.0790, 0.0500, 0.0022]],
    side: &[
        [0.250, 0.052],
        [0.400, 0.044],
        [0.600, 0.028],
        [0.800, 0.008],
        [1.000, 0.000],
    ],
    scales: Scales {
        high: 0.0056,
        long: 0.80,
        rise: 0.055,
        jitter: 0.060,
        cheek: 0.3,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.225, 0.610),
            rim: &[
                [0.238, 0.134],
                [0.270, 0.156],
                [0.330, 0.162],
                [0.410, 0.156],
                [0.490, 0.142],
                [0.560, 0.120],
                [0.625, 0.084],
            ],
            rays: 25.0,
            spines: 25.0,
            cut: 0.38,
            bow: 0.05,
            dye: |u, v, ray| ling(u * 2.0, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Back(0.620, 0.910),
            rim: &[
                [0.645, 0.106],
                [0.690, 0.126],
                [0.760, 0.124],
                [0.840, 0.110],
                [0.910, 0.084],
                [0.940, 0.050],
            ],
            rays: 21.0,
            dye: |u, v, ray| ling(u * 1.4 + 3.0, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.580, 0.900),
            rim: &[
                [0.625, -0.122],
                [0.690, -0.132],
                [0.770, -0.118],
                [0.850, -0.098],
                [0.920, -0.076],
                [0.935, -0.045],
            ],
            rays: 24.0,
            dye: |u, v, ray| ling(u * 1.4 + 6.0, v, ray),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.156, 0.096],
                [1.176, 0.076],
                [1.180, 0.038],
                [1.178, 0.000],
                [1.182, -0.038],
                [1.178, -0.078],
                [1.156, -0.100],
            ],
            rays: 18.0,
            bow: 0.05,
            dye: |u, v, ray| ling(u + 9.0, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.275, 0.300, 0.50),
            rim: &[
                [0.400, -0.158],
                [0.412, -0.158],
                [0.400, -0.138],
                [0.380, -0.125],
                [0.350, -0.114],
            ],
            rays: 6.0,
            spines: 1.0,
            cut: 0.20,
            dye: |u, v, ray| ling(u, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.280, -0.036),
                base: 0.062,
                off: 0.60,
                hang: 0.34,
                twist: 0.45,
            },
            rim: &[
                [0.130, 0.078],
                [0.172, 0.054],
                [0.194, 0.010],
                [0.192, -0.046],
                [0.168, -0.092],
                [0.126, -0.122],
                [0.078, -0.130],
            ],
            rays: 17.0,
            bow: 0.10,
            wave: vec2(0.006, 5.0),
            dye: |u, v, ray| ling(u * 1.2 + 12.0, v, ray),
            ..SOFT
        },
    ],
    dress: super::Dress {
        skull: Some(&LINGCOD_SKULL),
        ..super::BARE
    },
    finlets: None,
    paint: lingcod,
    inside: Inside {
        trunk: 25,
        tail: 32,
        fingers: 24,
        throat: 6,
        loops: 1,
        gas: 0.0,
        flesh: vec3(0.42, 0.58, 0.52),
        ..PERCH
    },
    stroke: Stroke {
        fast: 3.0,
        slow: 0.35,
        rate: 3.0,
        sweep: 0.75,
        row: 0.4,
        ..ROWER
    },
};

static LINGCOD_SKULL: Skull = Skull {
    lips: [0.0090, 0.0150],
    plate: &[
        [0.012, 0.012, 0.0040],
        [0.036, 0.0005, 0.0052],
        [0.064, -0.0140, 0.0070],
        [0.092, -0.0320, 0.0098],
        [0.122, -0.0530, 0.0130],
    ],
    ring: (1.42, vec3(0.13, 0.08, 0.045)),
    spines: &[],
    edges: [0.8, 0.45],
    soft: 0.0,
    rays: 0.0,
};

fn ling(u: f32, v: f32, ray: f32) -> Film {
    let bar = smooth(-0.1, 0.3, soft_noise(vec2(u * 7.0, v * 4.5)));
    web(
        vec3(0.215, 0.200, 0.140).lerp(vec3(0.050, 0.040, 0.028), 0.45 * bar + 0.40 * ray),
        0.30,
        ray,
    )
}

fn lingcod(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * 6.0);
    let high = s.up + 0.07 * cloud;
    let mut c = hue(vec3(0.46, 0.40, 0.30));
    c = c.over(hue(vec3(0.390, 0.360, 0.235)), smooth(0.24, 0.50, high));
    c = c.over(
        hue(vec3(0.230, 0.190, 0.115)),
        0.8 * smooth(0.60, 0.95, high),
    );
    // Brown spots packed so close that the ground between is a net of brass.
    let near = smooth(0.30, 0.18, p.x);
    let q = p * vec2(66.0, 78.0) * (1.0 + 0.45 * near)
        + 0.55 * vec2(noise(p * 60.0), noise(p * 60.0 + 30.0));
    let (d, own) = flecks(q, 0.80);
    let there = smooth(0.16, 0.36, s.up);
    let spot = smooth(
        0.45 + 0.16 * own,
        0.33 + 0.16 * own,
        d + 0.10 * soft_noise(p * 160.0),
    );
    c = c.over(
        hue(vec3(0.075, 0.044, 0.024) * (0.7 + 0.8 * own)),
        0.85 * spot * there,
    );
    c = c.over(
        hue(vec3(0.40, 0.240, 0.090)),
        0.15 * (1.0 - spot) * there * smooth(-0.3, 0.3, soft_noise(p * 16.0)),
    );
    // Large dark clouds saddle it.
    let blot =
        smooth(0.08, 0.34, soft_noise(p * vec2(11.0, 9.0) + 17.0)) * smooth(0.36, 0.56, s.up);
    c.colour = c.colour.lerp(vec3(0.040, 0.028, 0.019), 0.80 * blot);
    let ash = smooth(0.20, 0.45, soft_noise(p * 21.0 + 3.0)) * there;
    c = c.over(hue(vec3(0.33, 0.33, 0.27)), 0.35 * ash);
    let lips = smooth(
        0.0085,
        0.004,
        past(
            &[
                [0.0, -0.002],
                [0.030, -0.014],
                [0.070, -0.029],
                [0.115, -0.045],
            ],
            p,
        )
        .abs(),
    ) * smooth(0.125, 0.105, p.x);
    c = c.over(
        hue(vec3(0.38, 0.33, 0.23)),
        0.55 * lips * smooth(-0.2, 0.2, soft_noise(p * 50.0)),
    );
    let line = (-(s.arc / 0.0028).powi(2)).exp() * smooth(0.0, 0.03, s.cover);
    c = c.over(hue(vec3(0.44, 0.34, 0.20)), 0.6 * line);
    c.rough = 0.32;
    c
}

/// The king salmon as it comes in from the sea, bright still.
pub static KING_SALMON: Plan = Plan {
    name: "kingsalmon",
    long: 820.0,
    back: &[
        [0.0, 0.002],
        [0.005, 0.012],
        [0.020, 0.024],
        [0.055, 0.041],
        [0.100, 0.058],
        [0.160, 0.078],
        [0.240, 0.098],
        [0.340, 0.112],
        [0.450, 0.115],
        [0.560, 0.104],
        [0.680, 0.082],
        [0.790, 0.060],
        [0.880, 0.043],
        [0.930, 0.038],
        [0.980, 0.042],
        [1.000, 0.046],
        [1.040, 0.050],
    ],
    belly: &[
        [0.0, -0.004],
        [0.005, -0.018],
        [0.022, -0.036],
        [0.060, -0.062],
        [0.110, -0.087],
        [0.180, -0.111],
        [0.280, -0.132],
        [0.390, -0.144],
        [0.500, -0.142],
        [0.600, -0.130],
        [0.700, -0.106],
        [0.790, -0.072],
        [0.870, -0.050],
        [0.930, -0.042],
        [0.980, -0.045],
        [1.000, -0.048],
        [1.040, -0.052],
    ],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.009],
        [0.015, 0.018],
        [0.04, 0.030],
        [0.08, 0.043],
        [0.15, 0.058],
        [0.25, 0.071],
        [0.38, 0.077],
        [0.50, 0.074],
        [0.64, 0.058],
        [0.78, 0.038],
        [0.90, 0.021],
        [0.96, 0.014],
        [1.0, 0.007],
        [1.03, 0.001],
    ],
    full: 0.84,
    mouth: Mouth {
        cleft: &[
            [0.001, -0.002],
            [0.030, -0.017],
            [0.065, -0.034],
            [0.100, -0.050],
        ],
        gape: 0.15,
        lip: 0.0036,
        tip: 0.001,
        strap: &[
            [0.030, -0.013],
            [0.065, -0.030],
            [0.095, -0.045],
            [0.118, -0.057],
        ],
        strap_wide: 0.0078,
        teeth: Teeth::Cones(15, 0.0038),
    },
    cover: &[
        [0.200, 0.046],
        [0.228, 0.016],
        [0.239, -0.020],
        [0.232, -0.056],
        [0.204, -0.078],
        [0.155, -0.088],
    ],
    ridge: &[
        [0.160, 0.030],
        [0.174, -0.002],
        [0.172, -0.040],
        [0.150, -0.066],
        [0.112, -0.076],
    ],
    crisp: 1.0,
    eye: Eye {
        kind: AnimalEye::Salmon,
        at: vec2(0.088, 0.012),
        open: 0.0112,
        bulge: 0.10,
    },
    nostrils: &[[0.040, 0.013, 0.0019], [0.047, 0.016, 0.0030]],
    side: &[
        [0.225, 0.024],
        [0.400, 0.014],
        [0.600, 0.002],
        [0.800, -0.004],
        [1.000, -0.001],
    ],
    scales: Scales {
        high: 0.0072,
        long: 0.88,
        rise: 0.070,
        jitter: 0.17,
        cheek: 0.0,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.462, 0.590),
            rim: &[
                [0.525, 0.204],
                [0.545, 0.214],
                [0.568, 0.205],
                [0.596, 0.180],
                [0.628, 0.148],
                [0.645, 0.118],
            ],
            rays: 13.0,
            dye: |u, v, ray| kingly(u, v, ray, 1.0),
            ..SOFT
        },
        Fin {
            seat: Seat::Back(0.800, 0.838),
            rim: &[
                [0.816, 0.082],
                [0.836, 0.088],
                [0.856, 0.080],
                [0.862, 0.062],
            ],
            rays: 0.01,
            wave: vec2(0.001, 3.0),
            dye: |u, v, _| Film {
                colour: vec3(0.075, 0.080, 0.060) * (1.0 - 0.3 * u * v),
                clear: 0.2,
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.700, 0.845),
            rim: &[
                [0.770, -0.176],
                [0.796, -0.184],
                [0.826, -0.158],
                [0.856, -0.118],
                [0.872, -0.082],
            ],
            rays: 17.0,
            dye: |u, v, ray| kingly(u, v, ray, 0.0),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.152, 0.140],
                [1.158, 0.118],
                [1.136, 0.070],
                [1.118, 0.028],
                [1.112, -0.002],
                [1.118, -0.032],
                [1.136, -0.074],
                [1.160, -0.122],
                [1.152, -0.144],
            ],
            rays: 24.0,
            bow: 0.05,
            dye: |u, v, ray| kingly(u, v, ray, 1.0),
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.530, 0.570, 0.45),
            rim: &[
                [0.590, -0.208],
                [0.606, -0.216],
                [0.622, -0.196],
                [0.626, -0.172],
                [0.616, -0.152],
            ],
            rays: 10.0,
            dye: |u, v, ray| kingly(u, v, ray, 0.0),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.240, -0.086),
                base: 0.028,
                off: 0.55,
                hang: 0.45,
                twist: 0.95,
            },
            rim: &[
                [0.132, 0.000],
                [0.138, -0.016],
                [0.126, -0.036],
                [0.100, -0.050],
                [0.068, -0.055],
                [0.040, -0.048],
            ],
            rays: 15.0,
            dye: |u, v, ray| kingly(u, v, ray, 0.4),
            ..SOFT
        },
    ],
    dress: super::Dress {
        skull: Some(&KING_SALMON_SKULL),
        ..super::BARE
    },
    finlets: None,
    paint: king_salmon,
    inside: Inside {
        trunk: 40,
        tail: 28,
        spine: &[
            [0.20, 0.026],
            [0.32, 0.018],
            [0.50, 0.004],
            [0.75, -0.006],
            [0.94, -0.002],
            [1.00, 0.012],
        ],
        flesh: vec3(0.72, 0.195, 0.070),
        red: 0.014,
        fingers: 90,
        throat: 14,
        loops: 0,
        gas: 0.42,
        ..PERCH
    },
    stroke: Stroke {
        fast: 4.0,
        slow: 0.6,
        rate: 3.2,
        sweep: 0.80,
        ..RUNNER
    },
};

/// Its jaw ends in a long blade behind the eye; wide clear skin runs forward
/// from the eye.
static KING_SALMON_SKULL: Skull = Skull {
    lips: [0.0026, 0.0034],
    plate: &[
        [0.022, -0.0090, 0.0024],
        [0.050, -0.0225, 0.0042],
        [0.082, -0.0390, 0.0066],
        [0.107, -0.0570, 0.0088],
    ],
    ring: (1.28, vec3(0.045, 0.050, 0.060)),
    spines: &[],
    edges: [1.0, 0.9],
    soft: 0.35,
    rays: 1.0,
};

fn kingly(u: f32, v: f32, ray: f32, dark: f32) -> Film {
    let (d, own) = flecks(vec2(u * 11.0, v * 7.0), 0.8);
    let spot = dark * smooth(0.36, 0.22, d + 0.2 * own) * smooth(0.02, 0.14, v);
    let base = vec3(0.26, 0.255, 0.225).lerp(
        vec3(0.050, 0.054, 0.048),
        (0.45 + 0.55 * dark) * smooth(0.0, 0.9, v + 0.4 * dark),
    );
    web(
        base.lerp(vec3(0.010, 0.011, 0.012), 0.92 * spot),
        0.42 * (1.0 - 0.7 * spot),
        ray,
    )
}

fn king_salmon(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * 7.0);
    let fine = soft_noise(p * 60.0);
    let high = s.up + 0.025 * cloud + 0.010 * fine;
    let mut c = foil(vec3(0.66, 0.67, 0.66), 0.93);
    c = c.over(foil(vec3(0.46, 0.46, 0.38), 0.62), smooth(0.50, 0.64, high));
    c = c.over(
        foil(vec3(0.070, 0.090, 0.066), 0.30),
        smooth(0.60, 0.80, high),
    );
    c = c.over(foil(vec3(0.72, 0.71, 0.70), 0.62), smooth(0.26, 0.10, high));
    // A breath of rose and violet that comes and goes over the silver.
    let sheen = smooth(0.30, 0.45, s.up) * smooth(0.76, 0.60, s.up);
    c.colour *= Vec3::ONE.lerp(vec3(1.10, 0.86, 0.96), sheen * smooth(-0.2, 0.4, cloud));
    let body = smooth(0.0, 0.006, s.cover);
    let hem = smooth(0.42, 0.95, s.edge + 0.10 * noise(p * 420.0)) * smooth(0.30, 0.62, s.up);
    c.colour *= 1.0 + body * (0.22 * (s.own - 0.5) - 0.55 * hem);
    c.silver *= 1.0 - body * 0.45 * hem;
    // The head is dark above, with cheeks like beaten brass, and black gums.
    let head = 1.0 - smooth(-0.004, 0.004, s.cover);
    let torn = |f: f32, o: f32| soft_noise(p * f + o + 0.6 * soft_noise(p * 40.0 + o));
    let mut h = foil(
        vec3(0.175, 0.178, 0.135) * (1.0 + 0.9 * torn(30.0, 3.0)),
        (0.58 + 0.40 * torn(44.0, 11.0)).clamp(0.05, 0.9),
    );
    h = h.over(
        foil(vec3(0.056, 0.064, 0.050), 0.12),
        smooth(0.58, 0.76, high + 0.05 * torn(30.0, 8.0)).max(smooth(0.045, 0.015, p.x)),
    );
    h = h.over(
        foil(vec3(0.62, 0.60, 0.57), 0.25),
        smooth(0.24, 0.08, high) * smooth(0.02, 0.05, p.x),
    );
    let gum = smooth(
        0.0045,
        0.0015,
        past(
            &[
                [0.0, -0.002],
                [0.030, -0.017],
                [0.065, -0.034],
                [0.100, -0.050],
            ],
            p,
        )
        .abs(),
    ) * smooth(0.108, 0.095, p.x);
    h = h.over(hue(vec3(0.014, 0.013, 0.014)), 0.85 * gum);
    // The gill cover is bright silver in patches, with olive between.
    let plate = smooth(
        1.25,
        0.45,
        vec2((p.x - 0.192) / 0.056, (p.y + 0.014) / 0.062).length(),
    );
    h = h.over(
        foil(vec3(0.58, 0.59, 0.56), 0.88),
        0.92 * plate
            * smooth(-0.38, 0.42, torn(24.0, 19.0) + 0.6 * torn(75.0, 5.0))
            * smooth(0.85, 0.66, high),
    );
    let (d, own) = grains(s.q * 560.0);
    h.colour *= 1.0
        - 0.55
            * smooth(0.42, 0.22, d)
            * smooth(0.25, 0.75, own + 0.35 * cloud)
            * smooth(0.15, 0.4, s.up);
    h.play = 0.05;
    c = c.over(h, head);
    // Black spots with ragged edges on the back.
    let q = vec2(p.x, s.arc) * vec2(98.0, 106.0);
    let warp = 0.30 * vec2(noise(q * 1.7), noise(q * 1.7 + 40.0))
        + 0.16 * vec2(noise(q * 4.6 + 9.0), noise(q * 4.6 + 60.0));
    let (d, own) = flecks(q + warp, 0.95);
    let many = smooth(0.58, 0.74, s.up) * 0.95 + 0.25 * smooth(0.90, 1.0, p.x)
        - 0.45 * smooth(0.18, 0.08, p.x);
    let size = 0.12 + 0.22 * (own * 7.3).fract();
    let spot = smooth(
        size + 0.07,
        size - 0.09,
        d + 0.12 * noise(q * 5.0) + 0.05 * noise(q * 13.0),
    ) * smooth(1.0, 0.9, own / many.max(0.01));
    c.over(
        foil(vec3(0.010, 0.011, 0.012), 0.05),
        0.94 * spot * smooth(1.25, 1.6, s.eye / 0.0122),
    )
}

/// The red piranha: a jaw like a trap on a silver plate.
pub static PIRANHA: Plan = {
    const AT: Photo = Photo {
        x: 0.0,
        y: 0.030,
        k: 0.96,
    };
    Plan {
        name: "piranha",
        long: 230.0,
        back: line![AT; [0.0, 0.042], [0.005, 0.060], [0.015, 0.084], [0.032, 0.112], [0.060, 0.142], [0.100, 0.176],
            [0.160, 0.218], [0.258, 0.266], [0.370, 0.298], [0.468, 0.312], [0.600, 0.317], [0.720, 0.308], [0.860, 0.250],
            [0.944, 0.198], [1.000, 0.148], [1.030, 0.120], [1.050, 0.114], [1.080, 0.116]],
        belly: line![AT; [0.0, 0.020], [0.004, -0.014], [0.014, -0.040], [0.036, -0.074], [0.076, -0.108], [0.130, -0.138],
            [0.200, -0.166], [0.300, -0.196], [0.420, -0.220], [0.560, -0.230], [0.700, -0.222], [0.800, -0.186], [0.900, -0.126],
            [0.970, -0.074], [1.010, -0.044], [1.050, -0.032], [1.080, -0.034]],
        wide: &[
            [0.0, 0.0],
            [0.004, 0.022],
            [0.015, 0.038],
            [0.04, 0.054],
            [0.08, 0.068],
            [0.14, 0.080],
            [0.24, 0.088],
            [0.38, 0.084],
            [0.52, 0.074],
            [0.66, 0.058],
            [0.80, 0.038],
            [0.92, 0.020],
            [1.0, 0.009],
            [1.03, 0.001],
        ],
        full: 0.96,
        mouth: Mouth {
            cleft: line![AT; [0.001, 0.040], [0.035, 0.026], [0.075, 0.000], [0.115, -0.034], [0.144, -0.064]],
            gape: 0.20,
            lip: 0.0072,
            tip: 0.001,
            strap: line![AT; [0.080, 0.012], [0.110, -0.016], [0.138, -0.044], [0.157, -0.072]],
            strap_wide: 0.0090,
            teeth: Teeth::Blades(12, 0.0074),
        },
        cover: line![AT; [0.340, 0.140], [0.395, 0.090], [0.420, 0.030], [0.410, -0.040], [0.372, -0.104], [0.310, -0.150],
            [0.240, -0.168]],
        ridge: line![AT; [0.290, 0.110], [0.312, 0.050], [0.304, -0.020], [0.270, -0.080], [0.205, -0.116]],
        crisp: 0.80,
        eye: Eye {
            kind: AnimalEye::Piranha,
            at: AT.at(0.188, 0.050),
            open: 0.0335,
            bulge: 0.08,
        },
        nostrils: &[[0.082, 0.090, 0.0070], [0.100, 0.097, 0.0076]],
        side: line![AT; [0.390, 0.130], [0.500, 0.084], [0.650, 0.056], [0.850, 0.044], [1.040, 0.040]],
        scales: Scales {
            high: 0.0130,
            long: 0.74,
            rise: 0.045,
            jitter: 0.19,
            cheek: 0.0,
        },
        keel: [0.0; 3],
        fins: &[
            Fin {
                seat: Seat::Back(0.600, 0.850),
                rim: line![AT; [0.765, 0.440], [0.820, 0.448], [0.890, 0.410], [0.950, 0.350], [0.985, 0.285], [0.955, 0.225]],
                rays: 16.0,
                dye: |_, v, ray| {
                    web(
                        vec3(0.200, 0.170, 0.130)
                            .lerp(vec3(0.050, 0.044, 0.042), smooth(0.4, 1.0, v)),
                        0.40,
                        ray,
                    )
                },
                ..SOFT
            },
            Fin {
                seat: Seat::Back(0.915, 0.945),
                rim: line![AT; [0.985, 0.225], [1.004, 0.226], [1.014, 0.210], [1.010, 0.190]],
                rays: 0.01,
                wave: vec2(0.001, 3.0),
                dye: |_, _, _| Film {
                    colour: vec3(0.075, 0.066, 0.058),
                    clear: 0.2,
                },
                ..SOFT
            },
            Fin {
                seat: Seat::Belly(0.690, 0.955),
                rim: line![AT; [0.880, -0.330], [0.925, -0.32], [0.965, -0.250], [0.995, -0.190], [1.030, -0.130], [1.045, -0.080]],
                rays: 28.0,
                dye: |_, v, ray| {
                    web(
                        vec3(0.72, 0.170, 0.030)
                            .lerp(vec3(0.060, 0.030, 0.026), smooth(0.72, 0.95, v)),
                        0.30,
                        ray,
                    )
                },
                ..SOFT
            },
            Fin {
                rim: line![AT; [1.345, 0.262], [1.330, 0.180], [1.290, 0.100], [1.268, 0.044], [1.288, -0.014], [1.325, -0.092],
                    [1.340, -0.170]],
                rays: 19.0,
                bow: 0.05,
                dye: |_, v, ray| {
                    web(
                        vec3(0.115, 0.100, 0.085)
                            .lerp(vec3(0.028, 0.026, 0.028), smooth(0.35, 0.9, v)),
                        0.32,
                        ray,
                    )
                },
                ..SOFT
            },
            Fin {
                seat: Seat::Pelvic(0.470, 0.510, 0.35),
                rim: line![AT; [0.590, -0.32], [0.606, -0.316], [0.602, -0.288], [0.590, -0.262]],
                rays: 8.0,
                dye: |_, _, ray| web(vec3(0.74, 0.180, 0.030), 0.30, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Breast {
                    at: AT.at(0.400, -0.110),
                    base: 0.040,
                    off: 0.55,
                    hang: 0.60,
                    twist: 0.55,
                },
                rim: &[
                    [0.165, 0.000],
                    [0.172, -0.026],
                    [0.155, -0.056],
                    [0.120, -0.074],
                    [0.075, -0.074],
                ],
                rays: 14.0,
                dye: |_, _, ray| web(vec3(0.78, 0.200, 0.028), 0.34, ray),
                ..SOFT
            },
        ],
        dress: Dress {
            skull: Some(&PIRANHA_SKULL),
            ..super::BARE
        },
        finlets: None,
        paint: piranha,
        inside: Inside {
            trunk: 18,
            tail: 18,
            fingers: 12,
            throat: 4,
            loops: 2,
            gas: 0.28,
            flesh: vec3(0.60, 0.34, 0.29),
            ..PERCH
        },
        stroke: Stroke {
            fast: 2.0,
            row: 0.6,
            ..ROWER
        },
    }
};

static PIRANHA_SKULL: Skull = Skull {
    lips: [0.0072, 0.0090],
    plate: &[
        [0.0710, -0.0211, 0.0040],
        [0.1018, -0.0499, 0.0072],
        [0.1306, -0.0768, 0.0092],
        [0.1498, -0.0998, 0.0100],
    ],
    ring: (1.20, vec3(0.16, 0.13, 0.10)),
    spines: &[],
    edges: [0.8, 0.5],
    soft: 0.8,
    rays: 0.0,
};

fn piranha(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * 7.0);
    let fine = soft_noise(p * 44.0);
    let high = s.up + 0.05 * cloud + 0.02 * fine;
    let mut c = foil(vec3(0.40, 0.41, 0.36), 0.46);
    c = c.over(
        foil(vec3(0.085, 0.090, 0.070), 0.26),
        smooth(0.50, 0.82, high),
    );
    c.colour *= 1.0 + 0.30 * soft_noise(p * 16.0 + 4.0);
    // Scales here and there blaze like glitter.
    let body = smooth(0.0, 0.010, s.cover);
    let spark = body * smooth(0.93, 0.99, s.own) * smooth(0.25, 0.45, s.up);
    c = c.over(foil(vec3(0.66, 0.60, 0.40), 0.80), 0.55 * spark);
    // Fire from the throat along the belly.
    let warm = [
        [0.0, 0.120],
        [0.150, 0.020],
        [0.300, -0.060],
        [0.450, -0.115],
        [0.650, -0.165],
        [0.850, -0.150],
    ];
    let fire = smooth(0.035, -0.045, past(&warm, p) + 0.030 * cloud + 0.018 * fine);
    c = c.over(foil(vec3(0.84, 0.270, 0.016), 0.24), 0.94 * fire);
    c = c.over(
        foil(vec3(0.78, 0.090, 0.012), 0.16),
        0.6 * fire * smooth(0.34, 0.10, s.up + 0.06 * fine),
    );
    // Olive brass on the cheeks, a dark brow and lips, a shadow behind the gills.
    let head = smooth(0.006, -0.006, s.cover);
    let torn = soft_noise(p * 26.0 + 0.7 * soft_noise(p * 40.0));
    c = c.over(
        foil(
            vec3(0.50, 0.33, 0.040) * (1.0 + 0.7 * torn),
            0.34 + 0.25 * torn,
        ),
        0.72 * head * smooth(0.90, 0.60, s.up) * smooth(0.05, 0.14, p.x),
    );
    c = c.over(
        foil(vec3(0.066, 0.062, 0.050), 0.10),
        0.92 * head * smooth(0.56, 0.76, high + 0.06 * torn),
    );
    // Gold leaf on the cheek below and behind the eye.
    let leaf = smooth(0.13, 0.03, p.distance(vec2(0.245, -0.045)) + 0.02 * torn) * head;
    c = c.over(foil(vec3(0.88, 0.50, 0.030), 0.42), 0.80 * leaf);
    // The naked snout is the grey of slate.
    let snout = smooth(0.150, 0.105, p.x - 0.25 * p.y + 0.012 * torn) * smooth(-0.030, 0.0, p.y);
    c = c.over(foil(vec3(0.115, 0.105, 0.110), 0.10), 0.85 * snout);
    // The lower jaw is slate too, with fire breaking through below.
    let chin = smooth(0.14, 0.07, p.x) * smooth(-0.115, -0.050, p.y + 0.015 * torn);
    c = c.over(
        foil(vec3(0.130, 0.105, 0.085), 0.12),
        0.55 * chin * (1.0 - snout),
    );
    let jaw = smooth(0.15, 0.09, p.x) * smooth(-0.130, -0.070, p.y) * (1.0 - snout);
    c = c.over(
        foil(vec3(0.17, 0.110, 0.066) * (1.0 + 0.5 * torn), 0.12),
        0.80 * jaw,
    );
    let shade = smooth(0.045, 0.015, p.distance(vec2(0.440, 0.040)) + 0.012 * fine);
    c = c.over(foil(vec3(0.050, 0.048, 0.044), 0.10), 0.65 * shade);
    let (d, own) = grains(s.q * 230.0);
    c.colour *= 1.0 - 0.16 * smooth(0.38, 0.18, d) * smooth(0.45, 0.8, own);
    let hem = smooth(0.62, 0.98, s.edge) * body;
    c.colour *= 1.0 + 0.20 * (s.own - 0.5) - 0.20 * hem;
    c
}
