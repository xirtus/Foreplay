//! Runners of the open water and the surf along Baja and California.

use super::photo::Photo;
use super::{
    Coat, Dress, Eye, Film, Fin, Inside, Mouth, PERCH, Plan, RUNNER, SOFT, Scales, Seat, Skull,
    Spot, Teeth, flecks, past, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::noise;
use crate::swim::Stroke;
use bevy_math::{Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

pub(super) fn silver(colour: Vec3, silver: f32) -> Coat {
    Coat {
        silver,
        play: 0.45,
        rough: 0.26,
        ..Coat::dull(colour)
    }
}

pub(super) fn web(colour: Vec3, clear: f32, ray: f32) -> Film {
    Film {
        colour: colour * (0.80 + 0.30 * ray),
        clear: clear * (1.0 - 0.75 * ray),
    }
}

const COMB: Photo = Photo {
    x: -0.042,
    y: -0.030,
    k: 0.930,
};

/// The roosterfish, which hunts along the beaches of Baja with its comb up.
pub static ROOSTER: Plan = Plan {
    name: "roosterfish",
    long: 900.0,
    back: line![COMB; [-0.042, -0.026], [-0.036, -0.006], [-0.015, 0.026], [0.020, 0.062], [0.060, 0.094],
        [0.120, 0.128], [0.190, 0.154], [0.270, 0.168], [0.380, 0.158], [0.500, 0.134], [0.600, 0.105],
        [0.700, 0.070], [0.800, 0.030], [0.880, -0.008], [0.950, -0.036], [1.000, -0.044], [1.035, -0.040],
        [1.065, -0.036]],
    belly: line![COMB; [-0.042, -0.034], [-0.034, -0.052], [-0.010, -0.080], [0.050, -0.110], [0.120, -0.143],
        [0.220, -0.176], [0.350, -0.200], [0.500, -0.204], [0.650, -0.184], [0.780, -0.146], [0.880, -0.112],
        [0.950, -0.098], [1.000, -0.096], [1.035, -0.102], [1.065, -0.106]],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.010],
        [0.02, 0.022],
        [0.06, 0.038],
        [0.12, 0.054],
        [0.22, 0.070],
        [0.34, 0.076],
        [0.48, 0.070],
        [0.62, 0.054],
        [0.76, 0.035],
        [0.88, 0.020],
        [0.95, 0.013],
        [1.0, 0.007],
        [1.03, 0.001],
    ],
    full: 0.86,
    mouth: Mouth {
        cleft: line![COMB; [-0.041, -0.030], [-0.020, -0.040], [0.010, -0.056], [0.034, -0.070]],
        gape: 0.10,
        lip: 0.0048,
        tip: 0.001,
        strap: line![COMB; [-0.018, -0.024], [0.010, -0.036], [0.034, -0.050], [0.050, -0.062]],
        strap_wide: 0.0190,
        teeth: Teeth::Cones(34, 0.0008),
    },
    cover: line![COMB; [0.160, 0.078], [0.188, 0.040], [0.200, -0.005], [0.196, -0.052], [0.172, -0.096],
        [0.135, -0.124], [0.085, -0.128]],
    ridge: line![COMB; [0.118, 0.050], [0.134, 0.006], [0.130, -0.045], [0.108, -0.086], [0.072, -0.100]],
    crisp: 0.62,
    eye: Eye {
        kind: AnimalEye::Silverside,
        at: COMB.at(0.0315, 0.017),
        open: 0.0235,
        bulge: 0.04,
    },
    nostrils: &[[0.032, 0.056, 0.0018], [0.038, 0.059, 0.0015]],
    side: line![COMB; [0.180, 0.080], [0.270, 0.072], [0.400, 0.030], [0.600, -0.020], [0.800, -0.056], [1.030, -0.070]],
    scales: Scales {
        high: 0.0088,
        long: 0.8,
        rise: 0.045,
        jitter: 0.100,
        cheek: 0.0,
    },
    keel: [0.965, 0.022, 0.004],
    fins: &[
        Fin {
            // The comb: seven long threads, free for most of their length.
            seat: Seat::Back(0.270, 0.420),
            rim: line![COMB; [0.560, 0.455], [0.640, 0.430], [0.700, 0.370], [0.700, 0.300], [0.650, 0.238],
                [0.560, 0.190], [0.470, 0.166]],
            rays: 7.0,
            spines: 7.0,
            cut: 0.72,
            bow: 0.13,
            wave: vec2(0.012, 9.0),
            dye: |_, v, ray| {
                web(
                    vec3(0.44, 0.44, 0.30)
                        .lerp(vec3(0.015, 0.018, 0.026), smooth(0.05, 0.35, v + 0.2 * ray)),
                    0.4,
                    ray,
                )
            },
        },
        Fin {
            seat: Seat::Back(0.440, 0.930),
            rim: line![COMB; [0.505, 0.180], [0.560, 0.152], [0.680, 0.104], [0.820, 0.044], [0.930, -0.004], [0.990, -0.040]],
            rays: 26.0,
            dye: |u, _, ray| {
                web(
                    vec3(0.12, 0.125, 0.115).lerp(vec3(0.02, 0.025, 0.03), smooth(0.25, 0.0, u)),
                    0.4,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.620, 0.930),
            rim: line![COMB; [0.690, -0.232], [0.740, -0.196], [0.840, -0.152], [0.930, -0.126], [0.990, -0.104]],
            rays: 16.0,
            dye: |_, _, ray| web(vec3(0.40, 0.41, 0.40), 0.5, ray),
            ..SOFT
        },
        Fin {
            rim: line![COMB; [1.340, 0.110], [1.250, 0.056], [1.160, -0.012], [1.124, -0.068], [1.160, -0.126],
                [1.250, -0.206], [1.335, -0.268]],
            rays: 20.0,
            bow: 0.06,
            wave: vec2(0.004, 3.0),
            dye: |u, v, ray| {
                web(
                    vec3(0.15, 0.155, 0.15)
                        .lerp(vec3(0.03, 0.035, 0.04), 0.7 * smooth(0.5, 0.0, u) * v),
                    0.25,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.240, 0.275, 0.20),
            rim: line![COMB; [0.405, -0.225], [0.400, -0.206], [0.360, -0.196], [0.320, -0.190]],
            rays: 6.0,
            spines: 1.0,
            cut: 0.0,
            dye: |u, _, ray| {
                web(
                    vec3(0.50, 0.50, 0.48).lerp(Vec3::splat(0.05), smooth(0.4, 0.1, u)),
                    0.4,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: COMB.at(0.222, -0.024),
                base: 0.040,
                off: 0.34,
                hang: 0.10,
                twist: 0.40,
            },
            rim: &[
                [0.395, 0.034],
                [0.300, 0.004],
                [0.215, -0.020],
                [0.140, -0.038],
                [0.080, -0.046],
            ],
            rays: 16.0,
            wave: vec2(0.003, 3.0),
            dye: |u, v, ray| {
                web(
                    vec3(0.24, 0.25, 0.24).lerp(
                        Vec3::splat(0.012),
                        smooth(0.36, 0.12, v) * smooth(0.25, 0.55, u),
                    ),
                    0.45,
                    ray,
                )
            },
            ..SOFT
        },
    ],
    dress: super::Dress {
        skull: Some(&ROOSTER_SKULL),
        ..super::BARE
    },
    finlets: None,
    paint: rooster,
    inside: Inside {
        trunk: 10,
        tail: 14,
        fingers: 40,
        throat: 7,
        red: 0.026,
        flesh: vec3(0.60, 0.36, 0.31),
        ..PERCH
    },
    stroke: RUNNER,
};

static ROOSTER_SKULL: Skull = Skull {
    lips: [0.0056, 0.0062],
    plate: &[
        [0.0205, 0.0037, 0.0045],
        [0.0465, -0.0074, 0.0085],
        [0.0670, -0.0205, 0.0125],
        [0.0818, -0.0335, 0.015],
    ],
    ring: (1.26, vec3(0.33, 0.35, 0.33)),
    spines: &[],
    edges: [1.0, 1.0],
    soft: 0.45,
    rays: 0.0,
};

fn rooster(s: &Spot) -> Coat {
    let p = COMB.back(s.p);
    let cloud = soft_noise(s.p * 9.0);
    let rag = 0.008 * soft_noise(s.p * 30.0);
    // Mother of pearl: blue grey above, white below, rose in between.
    let mut c = silver(vec3(0.62, 0.64, 0.64), 0.66);
    c = c.over(
        silver(vec3(0.62, 0.52, 0.52), 0.66),
        0.5 * smooth(0.0, 0.4, cloud) * smooth(0.7, 0.4, s.up),
    );
    c = c.over(
        silver(vec3(0.13, 0.27, 0.50), 0.55),
        0.90 * smooth(0.46, 0.84, s.up + 0.05 * cloud),
    );
    c = c.over(
        silver(vec3(0.72, 0.72, 0.70), 0.35),
        smooth(0.24, 0.08, s.up),
    );
    // Dark bands: over the eye, down behind the head, and two that sweep back
    // along the side.
    let dark = silver(vec3(0.040, 0.052, 0.066), 0.32);
    let bands: [(&[[f32; 2]], f32); 4] = [
        (
            &[
                [0.035, 0.10],
                [0.018, 0.045],
                [0.004, 0.010],
                [-0.010, -0.010],
            ],
            0.016,
        ),
        (
            &[
                [0.132, 0.150],
                [0.142, 0.080],
                [0.164, 0.020],
                [0.176, -0.045],
            ],
            0.030,
        ),
        (
            &[
                [0.235, 0.180],
                [0.290, 0.090],
                [0.385, 0.018],
                [0.520, -0.022],
                [0.700, -0.052],
                [0.900, -0.076],
            ],
            0.025,
        ),
        (
            &[
                [0.360, 0.180],
                [0.440, 0.110],
                [0.560, 0.066],
                [0.720, 0.018],
                [0.880, -0.038],
                [1.00, -0.062],
            ],
            0.022,
        ),
    ];
    for (line, w) in bands {
        c = c.over(
            dark,
            0.85 * smooth(w + 0.012, w - 0.010, past(line, p).abs() + rag),
        );
    }
    let body = smooth(0.0, 0.006, s.cover);
    c.colour *= 1.0 + body * (0.18 * (s.own - 0.5) - 0.20 * smooth(0.55, 0.98, s.edge));
    let head = 1.0 - body;
    c.colour *= 1.0 + 0.25 * head * soft_noise(s.p * 36.0);
    c
}

const BULL: Photo = Photo {
    x: 0.0,
    y: 0.0,
    k: 0.985,
};

/// The dorado, a bull with its high forehead, in its hunting colours.
pub static DORADO: Plan = Plan {
    name: "dorado",
    long: 950.0,
    back: line![BULL; [0.0, 0.006], [0.004, 0.040], [0.012, 0.075], [0.030, 0.112], [0.060, 0.142], [0.100, 0.162],
        [0.160, 0.177], [0.250, 0.182], [0.400, 0.166], [0.550, 0.134], [0.700, 0.092], [0.850, 0.040],
        [0.940, 0.004], [0.985, -0.012], [1.015, -0.014], [1.050, -0.012]],
    belly: line![BULL; [0.0, -0.010], [0.006, -0.030], [0.030, -0.056], [0.080, -0.090], [0.160, -0.122],
        [0.260, -0.144], [0.380, -0.150], [0.520, -0.144], [0.660, -0.128], [0.780, -0.110], [0.880, -0.092],
        [0.950, -0.080], [0.985, -0.074], [1.015, -0.074], [1.050, -0.078]],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.012],
        [0.02, 0.022],
        [0.06, 0.036],
        [0.12, 0.048],
        [0.22, 0.058],
        [0.36, 0.060],
        [0.52, 0.052],
        [0.68, 0.038],
        [0.82, 0.024],
        [0.92, 0.015],
        [0.97, 0.011],
        [1.0, 0.007],
        [1.03, 0.001],
    ],
    full: 0.80,
    mouth: Mouth {
        cleft: line![BULL; [0.001, -0.002], [0.040, -0.012], [0.085, -0.028], [0.122, -0.043]],
        gape: 0.12,
        lip: 0.0044,
        tip: 0.001,
        strap: line![BULL; [0.050, -0.006], [0.085, -0.018], [0.115, -0.031], [0.136, -0.043]],
        strap_wide: 0.0070,
        teeth: Teeth::Cones(34, 0.0012),
    },
    cover: line![BULL; [0.290, 0.070], [0.316, 0.036], [0.328, -0.006], [0.324, -0.050], [0.300, -0.092],
        [0.262, -0.118], [0.205, -0.124]],
    ridge: line![BULL; [0.232, 0.040], [0.244, 0.000], [0.240, -0.045], [0.216, -0.082], [0.175, -0.096]],
    crisp: 0.65,
    eye: Eye {
        kind: AnimalEye::Dorado,
        at: BULL.at(0.168, -0.002),
        open: 0.0175,
        bulge: 0.06,
    },
    nostrils: &[[0.120, 0.022, 0.0016], [0.126, 0.023, 0.0013]],
    side: line![BULL; [0.310, 0.060], [0.390, 0.074], [0.480, 0.036], [0.560, -0.006], [0.700, -0.026], [1.00, -0.044]],
    scales: Scales {
        high: 0.0042,
        long: 0.9,
        rise: 0.022,
        jitter: 0.050,
        cheek: 0.0,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.145, 0.975),
            rim: line![BULL; [0.185, 0.212], [0.260, 0.262], [0.350, 0.280], [0.450, 0.252], [0.580, 0.188],
                [0.740, 0.124], [0.890, 0.068], [0.985, 0.030], [1.020, -0.008]],
            rays: 58.0,
            bow: 0.05,
            wave: vec2(0.010, 9.0),
            dye: |u, v, ray| {
                let c =
                    vec3(0.010, 0.110, 0.300).lerp(vec3(0.012, 0.046, 0.190), smooth(0.3, 0.9, v));
                web(
                    c.lerp(vec3(0.03, 0.30, 0.42), 0.5 * smooth(0.96, 1.0, v) + 0.1 * u),
                    0.12,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.590, 0.965),
            rim: line![BULL; [0.645, -0.166], [0.690, -0.146], [0.800, -0.130], [0.920, -0.110], [1.000, -0.094]],
            rays: 27.0,
            wave: vec2(0.004, 6.0),
            dye: |_, v, ray| {
                web(
                    vec3(0.72, 0.60, 0.16).lerp(vec3(0.70, 0.72, 0.60), v),
                    0.3,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            rim: line![BULL; [1.268, 0.180], [1.205, 0.098], [1.142, 0.018], [1.102, -0.044], [1.140, -0.106],
                [1.196, -0.188], [1.252, -0.272]],
            rays: 24.0,
            bow: 0.05,
            wave: vec2(0.004, 3.0),
            dye: |_, v, ray| {
                web(
                    vec3(0.62, 0.50, 0.050).lerp(vec3(0.40, 0.38, 0.060), v),
                    0.18,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.300, 0.335, 0.30),
            rim: line![BULL; [0.455, -0.320], [0.462, -0.300], [0.435, -0.255], [0.405, -0.215], [0.375, -0.180]],
            rays: 6.0,
            spines: 1.0,
            cut: 0.0,
            dye: |u, _, ray| {
                web(
                    vec3(0.05, 0.22, 0.30).lerp(vec3(0.60, 0.56, 0.20), smooth(0.2, 0.8, u)),
                    0.25,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: BULL.at(0.345, -0.030),
                base: 0.036,
                off: 0.55,
                hang: 0.30,
                twist: 0.65,
            },
            rim: &[
                [0.205, 0.000],
                [0.175, -0.026],
                [0.130, -0.044],
                [0.080, -0.050],
                [0.040, -0.046],
            ],
            rays: 19.0,
            wave: vec2(0.003, 3.0),
            dye: |u, _, ray| {
                web(
                    vec3(0.05, 0.20, 0.34).lerp(vec3(0.56, 0.54, 0.24), smooth(0.05, 0.5, u)),
                    0.4,
                    ray,
                )
            },
            ..SOFT
        },
    ],
    dress: Dress {
        skull: Some(&DORADO_SKULL),
        ..super::BARE
    },
    finlets: None,
    paint: dorado,
    inside: Inside {
        trunk: 13,
        tail: 18,
        fingers: 60,
        throat: 7,
        loops: 0,
        gas: 0.0,
        red: 0.024,
        flesh: vec3(0.58, 0.31, 0.26),
        ..PERCH
    },
    stroke: Stroke {
        fast: 9.0,
        slow: 1.2,
        ..RUNNER
    },
};

static DORADO_SKULL: Skull = Skull {
    lips: [0.0060, 0.0066],
    plate: &[
        [0.0220, -0.0060, 0.0048],
        [0.0550, -0.0150, 0.0075],
        [0.0950, -0.0275, 0.0098],
        [0.1280, -0.0420, 0.0125],
    ],
    ring: (1.12, vec3(0.045, 0.070, 0.050)),
    spines: &[],
    edges: [1.0, 1.0],
    soft: 0.35,
    rays: 0.0,
};

fn dorado(s: &Spot) -> Coat {
    let cloud = soft_noise(s.p * vec2(5.0, 9.0));
    let fine = soft_noise(s.p * 60.0);
    let high = s.up + 0.05 * cloud + 0.015 * fine;
    // Gold below, green on the flank, electric blue along the back.
    let mut c = silver(vec3(0.72, 0.64, 0.12), 0.50);
    c = c.over(
        silver(vec3(0.27, 0.54, 0.13), 0.56),
        smooth(0.34, 0.56, high),
    );
    c = c.over(
        silver(vec3(0.050, 0.360, 0.230), 0.56),
        smooth(0.58, 0.76, high),
    );
    c = c.over(
        silver(vec3(0.010, 0.125, 0.330), 0.46),
        smooth(0.76, 0.92, high),
    );
    c = c.over(
        silver(vec3(0.80, 0.74, 0.46), 0.42),
        0.7 * smooth(0.16, 0.05, high),
    );
    // Spots, blue and dark, thickest along the middle of the flank.
    let (d, own) = flecks(s.p * vec2(58.0, 62.0) + 0.2 * noise(s.p * 90.0), 0.95);
    let there = smooth(0.18, 0.34, s.up) * smooth(0.95, 0.70, s.up) * smooth(0.05, 0.16, s.p.x);
    let size = 0.06 + 0.14 * (own * 9.7).fract();
    let on = smooth(size + 0.05, size - 0.04, d) * there * smooth(0.75, 0.60, own);
    let hue = if (own * 31.0).fract() < 0.55 {
        vec3(0.015, 0.16, 0.58)
    } else {
        vec3(0.02, 0.06, 0.09)
    };
    c = c.over(silver(hue, 0.25), 0.9 * on);
    let head = smooth(0.004, -0.004, s.cover);
    c.colour *= 1.0 + 0.30 * head * soft_noise(s.p * 26.0);
    c = c.over(
        silver(vec3(0.030, 0.26, 0.42), 0.45),
        0.55 * head * smooth(0.12, 0.42, soft_noise(s.p * 42.0 + 7.0)),
    );
    // Lips and jaws are pale, with a breath of blue.
    let jaw =
        smooth(0.017, 0.008, (s.p.y + 0.002 + 0.33 * s.p.x).abs()) * smooth(0.140, 0.125, s.p.x);
    c = c.over(
        silver(vec3(0.38, 0.60, 0.48) * (1.0 + 0.3 * fine), 0.50),
        0.50 * jaw,
    );
    c.colour *= 1.0 + 0.12 * (s.own - 0.5);
    c
}

/// The Pacific sardine, whose schools fed Cannery Row.
pub static SARDINE: Plan = Plan {
    name: "sardine",
    long: 185.0,
    back: &[
        [0.0, 0.0],
        [0.004, 0.0035],
        [0.012, 0.0065],
        [0.040, 0.0165],
        [0.070, 0.0275],
        [0.100, 0.0360],
        [0.140, 0.0465],
        [0.180, 0.0545],
        [0.220, 0.0612],
        [0.280, 0.0690],
        [0.330, 0.0745],
        [0.400, 0.0795],
        [0.480, 0.0835],
        [0.550, 0.0840],
        [0.600, 0.0810],
        [0.700, 0.0715],
        [0.800, 0.0555],
        [0.900, 0.0365],
        [0.955, 0.0272],
        [0.990, 0.0280],
        [1.030, 0.0320],
    ],
    belly: &[
        [0.0, -0.007],
        [0.005, -0.018],
        [0.020, -0.035],
        [0.040, -0.052],
        [0.070, -0.069],
        [0.100, -0.082],
        [0.140, -0.094],
        [0.200, -0.104],
        [0.260, -0.109],
        [0.320, -0.111],
        [0.400, -0.109],
        [0.500, -0.105],
        [0.600, -0.098],
        [0.700, -0.083],
        [0.800, -0.066],
        [0.900, -0.046],
        [0.965, -0.0350],
        [0.990, -0.0335],
        [1.030, -0.037],
    ],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.007],
        [0.02, 0.014],
        [0.06, 0.024],
        [0.12, 0.033],
        [0.22, 0.042],
        [0.36, 0.046],
        [0.52, 0.042],
        [0.68, 0.032],
        [0.82, 0.021],
        [0.92, 0.013],
        [0.97, 0.009],
        [1.0, 0.006],
        [1.03, 0.001],
    ],
    full: 0.84,
    mouth: Mouth {
        cleft: &[[0.001, -0.004], [0.018, -0.020], [0.036, -0.037]],
        gape: 0.10,
        lip: 0.0028,
        tip: 0.003,
        strap: &[[0.014, -0.007], [0.030, -0.021], [0.048, -0.037]],
        strap_wide: 0.0085,
        teeth: Teeth::None,
    },
    cover: &[
        [0.186, 0.037],
        [0.203, 0.031],
        [0.213, 0.0175],
        [0.217, -0.0075],
        [0.220, -0.0375],
        [0.218, -0.070],
        [0.200, -0.089],
        [0.165, -0.097],
    ],
    ridge: &[
        [0.146, 0.022],
        [0.142, -0.008],
        [0.137, -0.040],
        [0.131, -0.060],
        [0.105, -0.0725],
    ],
    crisp: 0.85,
    eye: Eye {
        kind: AnimalEye::Silverside,
        at: vec2(0.0920, -0.0040),
        open: 0.0215,
        bulge: 0.04,
    },
    nostrils: &[[0.030, 0.0085, 0.0014]],
    side: &[
        [0.235, 0.014],
        [0.400, 0.012],
        [0.600, 0.008],
        [0.800, 0.000],
        [1.000, -0.003],
    ],
    scales: Scales {
        high: 0.0185,
        long: 0.78,
        rise: 0.022,
        jitter: 0.040,
        cheek: 0.0,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.440, 0.575),
            rim: &[
                [0.507, 0.184],
                [0.528, 0.172],
                [0.555, 0.128],
                [0.592, 0.096],
            ],
            rays: 18.0,
            dye: |_, _, ray| web(vec3(0.18, 0.20, 0.18), 0.75, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.800, 0.930),
            rim: &[
                [0.832, -0.078],
                [0.870, -0.068],
                [0.920, -0.057],
                [0.962, -0.047],
            ],
            rays: 18.0,
            dye: |_, _, ray| web(vec3(0.42, 0.43, 0.42), 0.75, ray),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.148, 0.104],
                [1.112, 0.064],
                [1.078, 0.022],
                [1.062, -0.004],
                [1.080, -0.036],
                [1.118, -0.084],
                [1.152, -0.122],
            ],
            rays: 19.0,
            dye: |_, v, ray| {
                web(
                    vec3(0.17, 0.19, 0.18).lerp(vec3(0.05, 0.06, 0.06), smooth(0.7, 1.0, v)),
                    0.55,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.500, 0.530, 0.25),
            rim: &[[0.548, -0.156], [0.566, -0.140], [0.568, -0.124]],
            rays: 8.0,
            dye: |_, _, ray| web(vec3(0.44, 0.45, 0.44), 0.75, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.226, -0.086),
                base: 0.018,
                off: 0.45,
                hang: 0.30,
                twist: 0.80,
            },
            rim: &[
                [0.130, 0.000],
                [0.125, -0.018],
                [0.100, -0.032],
                [0.070, -0.036],
            ],
            rays: 17.0,
            dye: |_, _, ray| web(vec3(0.38, 0.40, 0.38), 0.75, ray),
            ..SOFT
        },
    ],
    dress: super::BARE,
    finlets: None,
    paint: |s| {
        let cloud = soft_noise(s.p * vec2(5.0, 14.0));
        let high = s.up + 0.02 * cloud;
        let mut c = silver(vec3(0.72, 0.73, 0.72), 0.82);
        c = c.over(
            silver(vec3(0.46, 0.52, 0.60), 0.70),
            0.6 * smooth(0.50, 0.64, high),
        );
        c = c.over(
            silver(vec3(0.022, 0.066, 0.135), 0.20),
            smooth(0.61, 0.71, high),
        );
        c = c.over(
            silver(vec3(0.007, 0.018, 0.034), 0.10),
            0.9 * smooth(0.82, 0.95, high),
        );
        // A row of dark spots, and a fainter one below.
        let q = vec2((s.p.x - 0.03) / 0.045, (s.p.y - 0.0155) / 0.045);
        let own = noise(vec2(q.x.floor() * 3.1, 2.0));
        let on = vec2(q.x - q.x.floor() - 0.5 + 0.30 * own, q.y + 0.05 * own).length();
        let r = 0.13 + 0.05 * own;
        let there = smooth(0.005, 0.015, s.cover) * smooth(0.74, 0.66, s.p.x);
        c = c.over(
            silver(vec3(0.02, 0.026, 0.034), 0.15),
            0.85 * there * smooth(r + 0.09, r - 0.05, on),
        );
        let body = smooth(0.0, 0.006, s.cover);
        c.colour *= 1.0 + body * (0.22 * (s.own - 0.5) - 0.22 * smooth(0.72, 0.98, s.edge));
        // Fine ribs fan over the lower gill cover, which marks this sardine.
        let head = 1.0 - body;
        let v = s.p - vec2(0.158, 0.004);
        let ribs = smooth(0.164, 0.176, s.p.x) * smooth(-0.004, -0.022, v.y);
        c.lift += head * ribs * 0.0003 * (v.to_angle() * 34.0).sin();
        c.colour *= 1.0 + 0.30 * head * soft_noise(s.p * 46.0);
        // The snout is dusky down to the eye, with shade in the seams between
        // the bones of the cheek.
        c = c.over(
            silver(vec3(0.10, 0.075, 0.070), 0.25),
            0.8 * head
                * smooth(
                    -0.012,
                    0.004,
                    s.p.y - 0.10 * s.p.x + 0.004 * soft_noise(s.p * 60.0),
                )
                * smooth(0.085, 0.055, s.p.x),
        );
        let seam = |x: f32, lean: f32| {
            (-((s.p.x - x - lean * s.p.y + 0.002 * soft_noise(s.p * 70.0)) / 0.0022).powi(2)).exp()
                * smooth(-0.075, -0.050, s.p.y)
        };
        c.colour *= 1.0 - 0.55 * head * seam(0.144, 0.08).max(seam(0.163, -0.04));
        c = c.over(
            silver(vec3(0.045, 0.055, 0.075), 0.2),
            0.8 * head * smooth(0.70, 0.86, high),
        );
        c
    },
    inside: Inside {
        trunk: 32,
        tail: 19,
        fingers: 80,
        throat: 7,
        loops: 3,
        gas: 0.34,
        red: 0.016,
        flesh: vec3(0.52, 0.30, 0.25),
        ..PERCH
    },
    stroke: Stroke {
        fast: 3.0,
        slow: 0.7,
        rate: 6.5,
        ..RUNNER
    },
};
