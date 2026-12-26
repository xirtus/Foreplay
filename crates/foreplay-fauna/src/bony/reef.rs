//! Fishes of the coral and rock reefs of the Sea of Cortez, and two tangs of
//! the wider Pacific.

use super::photo::Photo;
use super::{
    Coat, Eye, Film, Fin, Inside, Mouth, PERCH, Plan, ROWER, SOFT, Scales, Seat, Skull, Spot,
    Teeth, flecks, past, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::noise;
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::TAU;

fn coat(colour: Vec3) -> Coat {
    Coat {
        silver: 0.12,
        play: 0.2,
        rough: 0.37,
        ..Coat::dull(colour)
    }
}

/// Plain skin of a fin: paler where it is thin.
fn plain(colour: Vec3, clear: f32, v: f32, ray: f32) -> Film {
    Film {
        colour: colour * (0.80 + 0.32 * ray),
        clear: clear * (0.4 + 0.6 * v) * (1.0 - 0.75 * ray),
    }
}

const FLAT: &[[f32; 2]] = &[
    [0.0, 0.0],
    [0.004, 0.0085],
    [0.02, 0.018],
    [0.06, 0.032],
    [0.12, 0.047],
    [0.22, 0.066],
    [0.34, 0.075],
    [0.48, 0.070],
    [0.62, 0.055],
    [0.76, 0.036],
    [0.88, 0.021],
    [0.96, 0.0105],
    [1.0, 0.0045],
    [1.03, 0.0005],
];

const ANGEL: Photo = Photo {
    x: -0.072,
    y: -0.032,
    k: 0.99,
};

/// The king angelfish of the Sea of Cortez.
pub static KING: Plan = Plan {
    name: "kingangel",
    long: 230.0,
    back: line![ANGEL; [-0.072, -0.030], [-0.068, -0.005], [-0.055, 0.040], [-0.030, 0.090], [0.000, 0.135],
        [0.050, 0.200], [0.100, 0.262], [0.170, 0.325], [0.250, 0.372], [0.350, 0.402], [0.480, 0.405],
        [0.620, 0.376], [0.750, 0.310], [0.850, 0.218], [0.910, 0.130], [0.945, 0.082], [0.975, 0.078]],
    belly: line![ANGEL; [-0.072, -0.036], [-0.068, -0.060], [-0.055, -0.105], [-0.030, -0.150], [0.010, -0.190],
        [0.070, -0.226], [0.150, -0.248], [0.280, -0.262], [0.420, -0.264], [0.560, -0.255], [0.700, -0.226],
        [0.800, -0.180], [0.870, -0.130], [0.920, -0.096], [0.945, -0.088], [0.975, -0.092]],
    wide: FLAT,
    full: 0.82,
    mouth: Mouth {
        cleft: line![ANGEL; [-0.071, -0.033], [-0.050, -0.036], [-0.025, -0.040], [-0.010, -0.044]],
        gape: 0.02,
        lip: 0.0085,
        tip: 0.001,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(30, 0.0030),
    },
    cover: line![ANGEL; [0.205, 0.105], [0.232, 0.060], [0.246, 0.000], [0.240, -0.070], [0.212, -0.130],
        [0.165, -0.172], [0.110, -0.192]],
    ridge: line![ANGEL; [0.150, 0.060], [0.163, 0.000], [0.160, -0.065], [0.140, -0.120], [0.090, -0.140]],
    crisp: 0.55,
    eye: Eye {
        kind: AnimalEye::ReefDark,
        at: ANGEL.at(0.100, 0.054),
        open: 0.0215,
        bulge: 0.12,
    },
    nostrils: &[[0.108, 0.078, 0.0028], [0.120, 0.086, 0.0022]],
    side: line![ANGEL; [0.225, 0.110], [0.340, 0.200], [0.500, 0.235], [0.680, 0.200], [0.820, 0.110], [0.930, 0.010]],
    scales: Scales {
        high: 0.0235,
        long: 0.72,
        rise: 0.050,
        jitter: 0.040,
        cheek: 0.6,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.215, 0.985),
            rim: line![ANGEL; [0.170, 0.352], [0.270, 0.432], [0.390, 0.486], [0.520, 0.494], [0.680, 0.472],
                [0.850, 0.432], [1.030, 0.398], [1.190, 0.380], [1.080, 0.360], [0.990, 0.310], [0.950, 0.220],
                [0.930, 0.110]],
            rays: 32.0,
            spines: 14.0,
            cut: 0.02,
            bow: 0.03,
            dye: |u, v, ray| angel_fin(u, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.545, 0.985),
            rim: line![ANGEL; [0.560, -0.292], [0.700, -0.345], [0.860, -0.400], [1.010, -0.440], [1.125, -0.475],
                [1.020, -0.395], [0.945, -0.290], [0.915, -0.190], [0.918, -0.110]],
            rays: 21.0,
            spines: 3.0,
            cut: 0.02,
            bow: 0.03,
            dye: |u, v, ray| angel_fin(u, v, ray),
            ..SOFT
        },
        Fin {
            rim: line![ANGEL; [1.230, 0.165], [1.262, 0.120], [1.276, 0.040], [1.262, -0.050], [1.226, -0.150],
                [1.170, -0.235], [1.118, -0.282]],
            rays: 17.0,
            bow: 0.04,
            dye: |u, v, ray| {
                plain(
                    vec3(0.88, 0.430, 0.008).lerp(vec3(0.84, 0.36, 0.006), u),
                    0.35,
                    v,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.215, 0.265, 0.36),
            rim: line![ANGEL; [0.418, -0.448], [0.385, -0.408], [0.350, -0.360], [0.320, -0.320], [0.290, -0.292]],
            rays: 6.0,
            spines: 1.0,
            cut: 0.02,
            dye: |_, v, ray| plain(vec3(0.62, 0.72, 0.74), 0.45, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: ANGEL.at(0.245, -0.070),
                base: 0.052,
                off: 0.70,
                hang: 0.18,
                twist: 0.35,
            },
            rim: &[
                [0.205, 0.060],
                [0.225, 0.028],
                [0.222, -0.020],
                [0.196, -0.070],
                [0.150, -0.110],
                [0.092, -0.124],
                [0.040, -0.110],
            ],
            rays: 18.0,
            dye: |_, v, ray| plain(vec3(0.86, 0.42, 0.030), 0.75, 0.3 + v, ray),
            ..SOFT
        },
    ],
    dress: super::Dress {
        skull: Some(&KING_SKULL),
        ..super::BARE
    },
    finlets: None,
    paint: king,
    inside: Inside {
        trunk: 10,
        tail: 14,
        fingers: 12,
        loops: 4,
        gas: 0.30,
        ..PERCH
    },
    stroke: ROWER,
};

static KING_SKULL: Skull = Skull {
    lips: [0.0125, 0.0120],
    plate: &[],
    ring: (1.28, vec3(0.010, 0.014, 0.050)),
    spines: &[],
    edges: [1.0, 1.0],
    soft: 1.0,
    rays: 0.0,
};

/// Dark by the body, then orange, with a hem of bright blue.
fn angel_fin(u: f32, v: f32, ray: f32) -> Film {
    let waves = smooth(
        0.0,
        0.5,
        (v * 34.0 + 5.0 * noise(vec2(u * 9.0, v * 5.0))).sin(),
    );
    let dark = vec3(0.012, 0.012, 0.050);
    let orange = vec3(0.74, 0.130, 0.012);
    let k = smooth(0.18, 0.55, v);
    let c = dark.lerp(orange, k * (1.0 - 0.7 * waves * smooth(0.95, 0.5, v)));
    Film {
        colour: c.lerp(vec3(0.030, 0.060, 0.86), smooth(0.925, 0.965, v)) * (0.88 + 0.2 * ray),
        clear: 0.15 * k * (1.0 - ray),
    }
}

fn king(s: &Spot) -> Coat {
    let p = ANGEL.back(s.p);
    let cloud = soft_noise(s.p * 9.0);
    let rag = 0.006 * noise(s.p * 60.0);
    // Violet blue, each scale of the flank with a blue heart.
    let mut c = coat(vec3(0.017, 0.016, 0.075) * (1.0 + 0.25 * cloud));
    let back = smooth(0.36, 0.44, p.x);
    c = c.over(coat(vec3(0.012, 0.010, 0.030)), 0.8 * back);
    let heart = vec2((s.on.x - 0.45) / 0.26, s.on.y / 0.34).length();
    c = c.over(
        coat(vec3(0.020, 0.066, 0.165) * (0.6 + 0.8 * s.own)),
        0.85 * back * smooth(1.1, 0.6, heart),
    );
    // Orange along the nape, where the fin of the back begins.
    let nape = smooth(0.945, 0.975, s.up) * smooth(0.10, 0.15, p.x) * smooth(0.45, 0.32, p.x);
    c = c.over(coat(vec3(0.88, 0.36, 0.015)), nape);
    // The white bar.
    let bar = [
        [0.362, 0.42],
        [0.385, 0.340],
        [0.402, 0.220],
        [0.396, 0.080],
        [0.384, -0.030],
        [0.378, -0.10],
    ];
    let w = 0.026 - 0.012 * smooth(0.25, -0.05, p.y);
    c = c.over(
        coat(vec3(0.84, 0.88, 0.88)),
        smooth(w + 0.004, w - 0.003, past(&bar, p).abs() + rag) * smooth(-0.12, -0.04, p.y),
    );
    // Blue brow, blue dots on the crown, a yellow mark at the lips.
    let brow = [
        [-0.040, 0.078],
        [0.020, 0.078],
        [0.080, 0.068],
        [0.115, 0.080],
    ];
    c = c.over(
        coat(vec3(0.010, 0.085, 0.58)),
        0.9 * smooth(0.011, 0.005, past(&brow, p).abs() + rag),
    );
    let crown = smooth(0.07, 0.03, p.distance(vec2(0.105, 0.265)));
    let q = p * 58.0;
    let dot = smooth(0.32, 0.20, (q - q.floor() - 0.5).length());
    c = c.over(coat(vec3(0.020, 0.260, 0.70)), 0.9 * crown * dot);
    let m = vec2(p.x + 0.002, p.y + 0.052)
        + 0.004 * vec2(soft_noise(p * 90.0), soft_noise(p * 70.0 + 9.0));
    let mark = smooth(
        0.013,
        0.007,
        vec2(m.x * 1.1 + m.y * 0.25, m.y * 0.62).length() + rag,
    );
    c = c.over(coat(vec3(0.80, 0.55, 0.020)), mark);
    c = c.over(
        coat(vec3(0.75, 0.33, 0.015)),
        smooth(0.940, 0.952, p.x + rag),
    );
    c.colour *= 1.0 + 0.10 * (s.own - 0.5);
    c
}

/// The barberfish, which picks parasites off larger fishes, sharks too.
pub static BARBER: Plan = Plan {
    name: "barberfish",
    long: 130.0,
    back: &[
        [0.0, 0.0],
        [0.004, 0.010],
        [0.018, 0.014],
        [0.040, 0.028],
        [0.070, 0.045],
        [0.090, 0.062],
        [0.110, 0.095],
        [0.140, 0.140],
        [0.170, 0.185],
        [0.210, 0.244],
        [0.250, 0.300],
        [0.300, 0.355],
        [0.340, 0.388],
        [0.400, 0.405],
        [0.470, 0.405],
        [0.560, 0.378],
        [0.660, 0.315],
        [0.760, 0.228],
        [0.850, 0.132],
        [0.920, 0.066],
        [0.970, 0.049],
        [1.0, 0.053],
    ],
    belly: &[
        [0.0, -0.022],
        [0.006, -0.044],
        [0.020, -0.053],
        [0.050, -0.061],
        [0.100, -0.089],
        [0.150, -0.121],
        [0.200, -0.156],
        [0.300, -0.205],
        [0.400, -0.244],
        [0.500, -0.264],
        [0.600, -0.272],
        [0.690, -0.263],
        [0.780, -0.214],
        [0.860, -0.140],
        [0.920, -0.078],
        [0.960, -0.055],
        [1.0, -0.053],
    ],
    wide: FLAT,
    full: 0.84,
    mouth: Mouth {
        cleft: &[[0.0, -0.023], [0.012, -0.029], [0.030, -0.036]],
        gape: 0.10,
        lip: 0.0070,
        tip: 0.001,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(14, 0.0018),
    },
    cover: &[
        [0.298, 0.094],
        [0.308, 0.045],
        [0.325, 0.002],
        [0.352, -0.020],
        [0.336, -0.050],
        [0.300, -0.092],
        [0.250, -0.128],
        [0.200, -0.145],
    ],
    ridge: &[
        [0.244, 0.090],
        [0.243, 0.020],
        [0.244, -0.050],
        [0.249, -0.105],
        [0.225, -0.132],
    ],
    crisp: 0.55,
    eye: Eye {
        kind: AnimalEye::ReefDark,
        at: vec2(0.165, 0.037),
        open: 0.0430,
        bulge: 0.12,
    },
    nostrils: &[[0.098, 0.062, 0.0030], [0.106, 0.074, 0.0024]],
    side: &[
        [0.315, 0.135],
        [0.360, 0.165],
        [0.410, 0.200],
        [0.470, 0.232],
        [0.530, 0.248],
        [0.620, 0.246],
        [0.700, 0.226],
        [0.760, 0.182],
        [0.820, 0.128],
        [0.870, 0.066],
        [0.910, 0.022],
        [0.950, 0.000],
    ],
    scales: Scales {
        high: 0.0205,
        long: 0.78,
        rise: 0.012,
        jitter: 0.050,
        cheek: 0.35,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.325, 0.975),
            rim: &[
                [0.335, 0.396],
                [0.390, 0.418],
                [0.480, 0.440],
                [0.580, 0.436],
                [0.680, 0.415],
                [0.790, 0.372],
                [0.880, 0.315],
                [0.940, 0.245],
                [0.968, 0.165],
                [0.975, 0.095],
                [0.968, 0.055],
            ],
            rays: 34.0,
            spines: 12.0,
            cut: 0.22,
            bow: 0.05,
            dye: |u, v, ray| {
                let dark = smooth(0.17, 0.22, u)
                    * smooth(
                        0.05,
                        -0.05,
                        v - 0.92
                            + 0.50 * smooth(0.22, 0.60, u)
                            + 0.05 * noise(vec2(u * 30.0, v * 6.0)),
                    );
                let gold = vec3(0.86, 0.68, 0.030);
                let lime = vec3(0.78, 0.74, 0.16);
                plain(
                    gold.lerp(lime, smooth(0.45, 0.75, u))
                        .lerp(Vec3::splat(0.008), dark),
                    0.45 * (1.0 - dark),
                    v,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.680, 0.970),
            rim: &[
                [0.710, -0.277],
                [0.800, -0.283],
                [0.885, -0.264],
                [0.940, -0.226],
                [0.968, -0.176],
                [0.976, -0.120],
                [0.966, -0.068],
            ],
            rays: 20.0,
            spines: 3.0,
            cut: 0.10,
            dye: |u, v, ray| {
                plain(
                    vec3(0.80, 0.74, 0.30).lerp(
                        vec3(0.86, 0.68, 0.030),
                        smooth(0.45, 0.9, v) * smooth(0.55, 0.30, u),
                    ),
                    0.45,
                    v,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            rim: &[
                [1.140, 0.156],
                [1.166, 0.090],
                [1.176, 0.030],
                [1.174, -0.030],
                [1.164, -0.085],
                [1.138, -0.128],
            ],
            rays: 17.0,
            dye: |_, v, ray| {
                let root = smooth(0.20, 0.12, v);
                plain(
                    vec3(0.62, 0.72, 0.10).lerp(Vec3::splat(0.010), root),
                    0.75 * (1.0 - root),
                    0.3 + v,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.400, 0.450, 0.10),
            rim: &[
                [0.690, -0.284],
                [0.680, -0.276],
                [0.630, -0.272],
                [0.580, -0.270],
            ],
            rays: 6.0,
            spines: 1.0,
            cut: 0.02,
            dye: |_, v, ray| plain(vec3(0.86, 0.68, 0.030), 0.35, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.390, -0.035),
                base: 0.078,
                off: 0.40,
                hang: -0.30,
                twist: 0.12,
            },
            rim: &[
                [0.268, 0.122],
                [0.270, 0.085],
                [0.254, 0.048],
                [0.206, -0.020],
                [0.137, -0.065],
                [0.062, -0.086],
            ],
            rays: 16.0,
            dye: |u, v, ray| plain(vec3(0.86, 0.74, 0.16), 0.80, 0.4 + v - 0.3 * u, ray),
            ..SOFT
        },
    ],
    dress: super::BARE,
    finlets: None,
    paint: barber,
    inside: Inside {
        trunk: 11,
        tail: 13,
        loops: 3,
        fingers: 5,
        gas: 0.30,
        ..PERCH
    },
    stroke: ROWER,
};

fn barber(s: &Spot) -> Coat {
    let p = s.p;
    let rag = 0.0035 * noise(p * 80.0) + 0.0025 * noise(p * 190.0);
    let cloud = soft_noise(p * 8.0);
    let black = coat(Vec3::splat(0.0075));
    let snow = coat(vec3(0.82, 0.81, 0.78));
    // Cream, warmer above, with a pearl in every scale and a shade between.
    let mut c = coat(vec3(0.70, 0.60, 0.33) * (1.0 + 0.06 * cloud));
    c = c.over(
        coat(vec3(0.54, 0.36, 0.17)),
        0.75 * smooth(-0.02, 0.05, s.arc) * smooth(0.70, 0.45, p.x),
    );
    let heart = vec2((s.on.x - 0.50) / 0.34, s.on.y / 0.36).length();
    let mut pearl = coat(vec3(0.80, 0.77, 0.66));
    pearl.silver = 0.40;
    c = c.over(pearl, 0.75 * smooth(1.25, 0.35, heart));
    c.lift += 0.0010 * smooth(1.6, 0.2, heart);
    c.colour *= 1.0 - 0.22 * smooth(1.2, 2.2, heart);
    let line = smooth(0.30, 0.31, p.x);
    c = c.over(
        coat(vec3(0.80, 0.56, 0.05)),
        0.85 * line * (-(s.arc / 0.0085).powi(2)).exp() * smooth(1.0, 0.8, p.x),
    );
    c = c.over(
        coat(vec3(0.30, 0.17, 0.02)),
        0.7 * line
            * (-(s.arc / 0.0065).powi(2)).exp()
            * smooth(0.44, 0.33, p.x + 0.06 * noise(p * 120.0)),
    );
    c = c.over(
        coat(vec3(0.86, 0.68, 0.05)),
        0.8 * smooth(0.965, 0.99, s.up) * smooth(0.33, 0.36, p.x) * smooth(0.50, 0.42, p.x),
    );
    // Black from the fin of the back down over the root of the tail, with a
    // white border.
    let band = [
        [0.440, 0.435],
        [0.500, 0.410],
        [0.560, 0.372],
        [0.630, 0.338],
        [0.700, 0.268],
        [0.780, 0.208],
        [0.840, 0.120],
        [0.880, 0.055],
        [0.940, -0.004],
        [0.954, -0.055],
    ];
    let far = past(&band, p) + rag;
    c = c.over(
        snow,
        0.85 * smooth(0.030, 0.008, far.abs()) * smooth(0.44, 0.50, p.x),
    );
    c = c.over(black, smooth(-0.003, 0.003, far));
    // The chest and the cheeks are lilac white.
    let lilac = coat(vec3(0.56, 0.57, 0.66) * (1.0 + 0.05 * cloud));
    let chest = smooth(0.42, 0.33, p.x - 0.35 * (p.y + 0.12)) * smooth(0.12, 0.05, p.y);
    c = c.over(lilac, 0.85 * chest);
    c = c.over(
        lilac,
        smooth(0.004, -0.004, s.cover) * smooth(0.40, 0.33, p.x),
    );
    let hem = [
        [0.324, 0.390],
        [0.336, 0.300],
        [0.332, 0.200],
        [0.319, 0.120],
        [0.330, 0.060],
        [0.335, 0.030],
    ];
    c = c.over(
        snow,
        smooth(0.012, -0.012, past(&hem, p) + 1.5 * rag) * smooth(0.02, 0.10, p.y),
    );
    // A hood of dark plum over the brow.
    let hood = [
        [0.320, 0.390],
        [0.310, 0.320],
        [0.296, 0.260],
        [0.280, 0.202],
        [0.262, 0.165],
        [0.252, 0.110],
    ];
    let shade = smooth(0.225, 0.19, p.x) * smooth(0.05, 0.08, p.y);
    c = c.over(coat(vec3(0.10, 0.10, 0.17)), 0.8 * shade);
    // The cheeks have grey scales in a pale net.
    let cell = flecks(p * vec2(58.0, 92.0), 0.7);
    let cheek = smooth(0.08, 0.13, p.x) * smooth(-0.02, -0.05, p.y) * smooth(0.0, -0.01, s.cover);
    c = c.over(
        coat(vec3(0.36, 0.38, 0.50)),
        0.55 * cheek * smooth(0.46, 0.26, cell.0),
    );
    c.lift += 0.0005 * cheek * smooth(0.25, 0.5, cell.0);
    let plum = coat(vec3(0.026, 0.017, 0.040));
    let low = 0.119 + 0.10 * (0.25 - p.x).max(0.0);
    c = c.over(
        plum,
        smooth(0.003, -0.003, past(&hood, p) + rag) * smooth(-0.005, 0.005, p.y - low + rag),
    );
    // A black patch round the eye, drawn up to a point, and a black snout
    // behind white lips.
    let night = coat(vec3(0.010, 0.008, 0.014));
    let q = p - vec2(0.167, 0.040);
    let patch = vec2(
        q.x + 0.12 * q.y.max(0.0),
        q.y / (1.0 + 0.62 * smooth(0.0, 0.05, q.y)),
    );
    c = c.over(night, smooth(0.0570, 0.0545, patch.length() + 0.25 * rag));
    let behind = 0.108 - 2.0 * (p.y - 0.020).powi(2) + 0.15 * (p.y - 0.02);
    c = c.over(
        night,
        smooth(0.003, -0.003, p.x - behind + rag)
            * smooth(
                0.025,
                0.030,
                p.x + 0.4 * rag - 0.25 * (-0.025 - p.y).max(0.0),
            ),
    );
    // Three black strokes: along the gill cover, behind it, and at the root
    // of the breast fin.
    let stroke = |line: &[[f32; 2]], wide: f32| {
        let near = line
            .windows(2)
            .map(|w| {
                let (a, b) = (Vec2::from(w[0]), Vec2::from(w[1]));
                let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                p.distance(a.lerp(b, t))
            })
            .fold(1.0, f32::min);
        smooth(1.2 * wide + 0.001, 1.2 * wide - 0.001, near + 0.7 * rag)
    };
    let ink = stroke(
        &[
            [0.303, 0.092],
            [0.316, 0.050],
            [0.328, 0.010],
            [0.345, -0.014],
        ],
        0.0075,
    )
    .max(stroke(
        &[[0.340, -0.022], [0.330, -0.052], [0.300, -0.090]],
        0.0046,
    ))
    .max(stroke(&[[0.300, -0.090], [0.250, -0.127]], 0.0016))
    .max(stroke(
        &[[0.324, 0.122], [0.337, 0.098], [0.339, 0.034]],
        0.0045,
    ))
    .max(stroke(
        &[
            [0.350, -0.036],
            [0.372, -0.040],
            [0.396, -0.070],
            [0.412, -0.108],
        ],
        0.0055,
    ));
    c.over(black, ink)
}

const ZAN: Photo = Photo {
    x: 0.245,
    y: 0.014,
    k: 1.37,
};

/// The Moorish idol.
pub static IDOL: Plan = Plan {
    name: "moorishidol",
    long: 130.0,
    back: line![ZAN; [0.245, 0.017], [0.250, 0.026], [0.275, 0.036], [0.310, 0.046], [0.340, 0.066], [0.362, 0.105],
        [0.385, 0.160], [0.420, 0.225], [0.470, 0.292], [0.520, 0.332], [0.580, 0.340], [0.660, 0.300],
        [0.750, 0.220], [0.840, 0.130], [0.910, 0.066], [0.960, 0.046], [1.000, 0.046]],
    belly: line![ZAN; [0.245, 0.011], [0.250, 0.001], [0.275, -0.012], [0.310, -0.030], [0.350, -0.056],
        [0.385, -0.110], [0.430, -0.172], [0.490, -0.222], [0.560, -0.255], [0.640, -0.268], [0.720, -0.258],
        [0.800, -0.216], [0.870, -0.148], [0.930, -0.078], [0.960, -0.056], [1.000, -0.056]],
    wide: FLAT,
    full: 0.84,
    mouth: Mouth {
        cleft: line![ZAN; [0.246, 0.014], [0.256, 0.011], [0.266, 0.009]],
        gape: 0.05,
        lip: 0.0055,
        tip: 0.001,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(8, 0.0042),
    },
    cover: line![ZAN; [0.470, 0.095], [0.486, 0.050], [0.490, 0.000], [0.480, -0.052], [0.455, -0.095],
        [0.420, -0.120]],
    ridge: line![ZAN; [0.435, 0.050], [0.442, 0.005], [0.432, -0.045], [0.405, -0.078]],
    crisp: 0.30,
    eye: Eye {
        kind: AnimalEye::ReefDark,
        at: ZAN.at(0.402, 0.052),
        open: 0.0275,
        bulge: 0.14,
    },
    nostrils: &[[0.158, 0.062, 0.0030], [0.166, 0.070, 0.0022]],
    side: line![ZAN; [0.480, 0.100], [0.560, 0.170], [0.660, 0.170], [0.780, 0.100], [0.950, 0.000]],
    scales: Scales {
        high: 0.0085,
        long: 0.8,
        rise: 0.020,
        jitter: 0.020,
        cheek: 0.5,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            // The long whip of the back.
            seat: Seat::Back(0.385, 0.425),
            rim: line![ZAN; [1.300, 0.560], [1.302, 0.557]],
            rays: 2.0,
            bow: 0.16,
            wave: vec2(0.03, 2.0),
            dye: |_, v, ray| plain(vec3(0.84, 0.83, 0.76), 0.3, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Back(0.390, 0.960),
            rim: line![ZAN; [1.120, 0.545], [0.930, 0.508], [0.810, 0.456], [0.752, 0.392], [0.762, 0.322], [0.808, 0.245],
                [0.870, 0.170], [0.930, 0.100], [0.970, 0.055]],
            rays: 42.0,
            spines: 6.0,
            cut: 0.0,
            bow: 0.04,
            dye: |u, v, ray| {
                let white = vec3(0.84, 0.83, 0.76);
                let c = white
                    .lerp(
                        vec3(0.010, 0.009, 0.010),
                        smooth(0.26, 0.32, u) * smooth(0.94, 0.84, v),
                    )
                    .lerp(
                        vec3(0.86, 0.66, 0.020),
                        smooth(0.62, 0.68, u) * smooth(0.97, 0.92, v),
                    );
                plain(c, 0.2, v, ray)
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.600, 0.960),
            rim: line![ZAN; [0.850, -0.345], [0.985, -0.412], [0.968, -0.320], [0.955, -0.230], [0.958, -0.140],
                [0.970, -0.070]],
            rays: 34.0,
            spines: 3.0,
            cut: 0.0,
            bow: 0.02,
            dye: |u, v, ray| {
                let white = vec3(0.84, 0.83, 0.76);
                let c = white.lerp(
                    vec3(0.010, 0.009, 0.010),
                    smooth(0.14, 0.20, u) * smooth(0.95, 0.90, v),
                );
                plain(c, 0.2, v, ray)
            },
            ..SOFT
        },
        Fin {
            rim: line![ZAN; [1.158, 0.142], [1.105, 0.070], [1.075, 0.000], [1.075, -0.070], [1.108, -0.190]],
            rays: 17.0,
            bow: 0.07,
            dye: |_, v, ray| {
                plain(
                    vec3(0.010, 0.009, 0.010).lerp(vec3(0.80, 0.82, 0.82), smooth(0.88, 0.94, v)),
                    0.15,
                    v,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.370, 0.410, 0.16),
            rim: line![ZAN; [0.745, -0.380], [0.700, -0.340], [0.665, -0.300], [0.640, -0.280]],
            rays: 6.0,
            spines: 1.0,
            cut: 0.02,
            dye: |_, v, ray| plain(vec3(0.012, 0.010, 0.011), 0.1, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: ZAN.at(0.505, 0.012),
                base: 0.042,
                off: 0.66,
                hang: 0.05,
                twist: 0.45,
            },
            rim: &[
                [0.170, 0.050],
                [0.186, 0.020],
                [0.178, -0.020],
                [0.150, -0.055],
                [0.104, -0.076],
                [0.050, -0.072],
            ],
            rays: 18.0,
            dye: |_, v, ray| plain(vec3(0.16, 0.14, 0.11), 0.97, 0.5 + v, ray),
            ..SOFT
        },
    ],
    dress: super::Dress {
        skull: Some(&IDOL_SKULL),
        ..super::BARE
    },
    finlets: None,
    paint: idol,
    inside: Inside {
        trunk: 9,
        tail: 13,
        loops: 3,
        fingers: 4,
        gas: 0.26,
        ..PERCH
    },
    stroke: ROWER,
};

static IDOL_SKULL: Skull = Skull {
    lips: [0.0060, 0.0065],
    plate: &[],
    ring: (1.12, vec3(0.012, 0.012, 0.016)),
    spines: &[],
    edges: [1.0, 1.0],
    soft: 1.0,
    rays: 0.0,
};

fn idol(s: &Spot) -> Coat {
    let p = ZAN.back(s.p);
    let rag = 0.0016 * noise(s.p * 90.0);
    let black = coat(vec3(0.0085, 0.0075, 0.0085));
    let white = coat(vec3(0.84, 0.83, 0.77));
    let yellow = coat(vec3(0.86, 0.66, 0.020));
    let edge = |line: &[[f32; 2]], soft: f32| smooth(-soft, soft, past(line, p) + rag);
    let mut c = white;
    // From white through yellow to black.
    let gold = [
        [0.640, 0.420],
        [0.575, 0.300],
        [0.562, 0.160],
        [0.592, 0.040],
        [0.640, -0.080],
        [0.740, -0.200],
    ];
    c = c.over(
        yellow,
        edge(&gold, 0.030) * smooth(-0.24, -0.09, p.y + 0.4 * (p.x - 0.70)),
    );
    let second = [
        [0.720, 0.420],
        [0.672, 0.330],
        [0.668, 0.250],
        [0.705, 0.150],
        [0.755, 0.030],
        [0.795, -0.080],
        [0.825, -0.180],
        [0.860, -0.300],
    ];
    c = c.over(black, edge(&second, 0.0022));
    let last = [
        [0.735, 0.400],
        [0.752, 0.300],
        [0.790, 0.200],
        [0.848, 0.100],
        [0.890, 0.020],
        [0.925, -0.090],
        [0.945, -0.200],
    ];
    c = c.over(white, edge(&last, 0.0022));
    let tail = past(&last, p) + rag - 0.0085;
    c = c.over(yellow, smooth(-0.0022, 0.0022, tail));
    c = c.over(black, smooth(0.968, 0.973, p.x));
    // The first black band, from the nape over the eye to the belly.
    let back = [
        [0.560, 0.400],
        [0.522, 0.330],
        [0.502, 0.240],
        [0.498, 0.140],
        [0.520, 0.060],
        [0.560, -0.030],
        [0.600, -0.130],
        [0.660, -0.270],
    ];
    let front = [
        [0.380, 0.200],
        [0.370, 0.110],
        [0.372, 0.020],
        [0.376, -0.060],
        [0.400, -0.150],
    ];
    let band = edge(&front, 0.002) * (1.0 - edge(&back, 0.0022));
    c = c.over(black, band);
    // A thin blue grey line runs down behind the cheek.
    let line = [
        [0.432, -0.040],
        [0.422, -0.080],
        [0.430, -0.130],
        [0.470, -0.185],
    ];
    c = c.over(
        coat(vec3(0.22, 0.26, 0.36)),
        0.7 * smooth(0.0030, 0.0010, past(&line, p).abs()),
    );
    // Snout: white, with a yellow wedge edged in black that hangs from its
    // ridge; the ridge and the lower jaw are black, the throat is white.
    let snout = 1.0 - edge(&front, 0.002);
    let jaw = smooth(
        0.002,
        -0.002,
        p.y - 0.0125 + 0.50 * (p.x - 0.246) + 0.5 * rag,
    ) * smooth(0.309, 0.302, p.x + rag);
    c = c.over(black, snout * jaw);
    c = c.over(
        black,
        snout * smooth(0.83, 0.90, s.up) * smooth(0.366, 0.354, p.x),
    );
    let left = [
        [0.286, 0.080],
        [0.298, 0.040],
        [0.314, 0.010],
        [0.334, -0.024],
    ];
    let right = [
        [0.330, 0.085],
        [0.349, 0.052],
        [0.346, 0.010],
        [0.340, -0.024],
    ];
    let within = past(&left, p).min(-past(&right, p)) + rag;
    let above = smooth(-0.034, -0.030, p.y);
    c = c.over(black, snout * above * smooth(-0.0085, -0.0060, within));
    c = c.over(
        coat(vec3(0.84, 0.42, 0.010)),
        snout
            * smooth(-0.026, -0.020, p.y)
            * smooth(-0.0010, 0.0014, within)
            * smooth(0.90, 0.84, s.up),
    );
    c
}

const SARGE: Photo = Photo {
    x: 0.0,
    y: -0.052,
    k: 1.0,
};

/// The Panamic sergeant major.
pub static SERGEANT: Plan = Plan {
    name: "sergeant",
    long: 150.0,
    back: line![SARGE; [0.0, -0.049], [0.006, -0.025], [0.025, 0.000], [0.050, 0.022], [0.100, 0.062], [0.170, 0.114],
        [0.250, 0.166], [0.350, 0.216], [0.480, 0.224], [0.620, 0.190], [0.740, 0.134], [0.840, 0.080],
        [0.920, 0.046], [0.970, 0.036], [1.000, 0.036], [1.040, 0.040]],
    belly: line![SARGE; [0.0, -0.056], [0.008, -0.076], [0.040, -0.108], [0.100, -0.152], [0.180, -0.202],
        [0.280, -0.246], [0.400, -0.270], [0.530, -0.268], [0.650, -0.242], [0.760, -0.186], [0.850, -0.128],
        [0.920, -0.096], [0.970, -0.088], [1.000, -0.090], [1.040, -0.094]],
    wide: FLAT,
    full: 0.84,
    mouth: Mouth {
        cleft: line![SARGE; [0.001, -0.052], [0.020, -0.062], [0.042, -0.072]],
        gape: 0.03,
        lip: 0.0065,
        tip: 0.001,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(12, 0.0028),
    },
    cover: line![SARGE; [0.235, 0.075], [0.262, 0.035], [0.276, -0.015], [0.272, -0.070], [0.248, -0.120],
        [0.205, -0.156], [0.150, -0.172]],
    ridge: line![SARGE; [0.185, 0.040], [0.200, -0.010], [0.196, -0.065], [0.172, -0.110], [0.130, -0.132]],
    crisp: 0.55,
    eye: Eye {
        kind: AnimalEye::ReefGold,
        at: SARGE.at(0.128, 0.006),
        open: 0.0320,
        bulge: 0.12,
    },
    nostrils: &[[0.062, 0.072, 0.0030]],
    side: line![SARGE; [0.255, 0.090], [0.360, 0.120], [0.500, 0.118], [0.640, 0.092], [0.740, 0.055]],
    scales: Scales {
        high: 0.0330,
        long: 0.68,
        rise: 0.030,
        jitter: 0.050,
        cheek: 0.3,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.325, 0.880),
            rim: line![SARGE; [0.360, 0.250], [0.450, 0.296], [0.560, 0.300], [0.670, 0.270], [0.770, 0.244],
                [0.880, 0.240], [0.965, 0.212], [0.955, 0.140], [0.915, 0.066]],
            rays: 26.0,
            spines: 13.0,
            cut: 0.30,
            bow: 0.05,
            dye: |u, v, ray| {
                plain(
                    // Yellow between the spines, clear and grey behind them.
                    vec3(0.50, 0.43, 0.04)
                        .lerp(vec3(0.05, 0.05, 0.03), 0.6 * smooth(0.3, 0.9, v))
                        .lerp(vec3(0.62, 0.70, 0.74), smooth(0.93, 1.0, v))
                        .lerp(vec3(0.20, 0.23, 0.24), smooth(0.46, 0.60, u)),
                    0.55,
                    v,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.600, 0.880),
            rim: line![SARGE; [0.680, -0.262], [0.780, -0.272], [0.890, -0.254], [0.985, -0.220], [0.985, -0.165],
                [0.930, -0.108]],
            rays: 14.0,
            spines: 2.0,
            cut: 0.08,
            dye: |_, v, ray| plain(vec3(0.30, 0.38, 0.44), 0.55, v, ray),
            ..SOFT
        },
        Fin {
            rim: line![SARGE; [1.275, 0.130], [1.250, 0.078], [1.185, 0.014], [1.158, -0.026], [1.185, -0.066],
                [1.250, -0.130], [1.275, -0.182]],
            rays: 18.0,
            dye: |_, v, ray| plain(vec3(0.24, 0.31, 0.37), 0.55, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.325, 0.375, 0.32),
            rim: line![SARGE; [0.540, -0.355], [0.530, -0.330], [0.500, -0.300], [0.460, -0.285]],
            rays: 6.0,
            spines: 1.0,
            cut: 0.03,
            dye: |_, v, ray| plain(vec3(0.34, 0.42, 0.48), 0.5, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: SARGE.at(0.290, -0.040),
                base: 0.056,
                off: 0.62,
                hang: 0.20,
                twist: 0.45,
            },
            rim: &[
                [0.220, 0.050],
                [0.245, 0.018],
                [0.236, -0.032],
                [0.198, -0.080],
                [0.140, -0.108],
                [0.074, -0.104],
            ],
            rays: 19.0,
            dye: |u, v, ray| {
                plain(
                    vec3(0.50, 0.50, 0.42).lerp(
                        Vec3::splat(0.02),
                        smooth(0.10, 0.03, u) * smooth(0.25, 0.1, v),
                    ),
                    1.65,
                    0.5 + v,
                    ray,
                )
            },
            ..SOFT
        },
    ],
    dress: super::Dress {
        skull: Some(&SERGEANT_SKULL),
        ..super::BARE
    },
    finlets: None,
    paint: |s| {
        let p = SARGE.back(s.p);
        let rag = 0.006 * soft_noise(s.p * 40.0);
        let mut c = Coat {
            silver: 0.42,
            play: 0.5,
            rough: 0.30,
            ..Coat::dull(vec3(0.44, 0.55, 0.60))
        };
        // Yellow over the back, silver blue below.
        let high = smooth(0.42, 0.74, s.up + 0.05 * soft_noise(s.p * 9.0))
            * smooth(0.13, 0.20, p.x)
            * smooth(0.93, 0.80, p.x);
        c = c.over(
            Coat {
                silver: 0.22,
                ..coat(vec3(0.76, 0.62, 0.030))
            },
            0.92 * high,
        );
        c = c.over(
            Coat {
                silver: 0.30,
                ..coat(vec3(0.30, 0.34, 0.33))
            },
            smooth(-0.03, -0.10, s.cover) * smooth(0.45, 0.80, s.up),
        );
        c = c.over(
            Coat {
                silver: 0.45,
                ..coat(vec3(0.74, 0.77, 0.77))
            },
            smooth(0.28, 0.10, s.up),
        );
        c.colour *= 1.0 + 0.10 * (s.own - 0.5)
            - 0.62 * smooth(0.55, 0.95, s.edge) * smooth(0.10, 0.45, s.up);
        // A warm light in the middle of each scale.
        c.colour *= Vec3::ONE.lerp(
            vec3(1.22, 1.06, 0.72),
            smooth(0.7, 0.2, s.edge) * smooth(0.0, 0.02, s.cover),
        );
        // Nape and cheek gleam turquoise and violet in patches.
        let front = smooth(0.30, 0.20, p.x);
        let torn = |f: f32, o: f32| soft_noise(s.p * f + o + 0.7 * soft_noise(s.p * 40.0 + o));
        for (tint, at) in [
            (vec3(0.05, 0.26, 0.24), 3.0),
            (vec3(0.10, 0.10, 0.24), 17.0),
            (vec3(0.42, 0.33, 0.08), 31.0),
        ] {
            c.colour = c.colour.lerp(
                tint,
                0.60 * front * smooth(0.02, 0.34, torn(46.0, at)) * smooth(0.22, 0.45, s.up),
            );
        }
        let brow = front * smooth(0.60, 0.85, s.up + 0.05 * torn(40.0, 50.0));
        c.colour = c.colour.lerp(vec3(0.095, 0.092, 0.030), 0.88 * brow);
        // Snout and lips are olive grey, sown with fine dark grains.
        let snout = smooth(0.085, 0.030, p.x) * smooth(0.10, 0.30, s.up);
        c.colour = c.colour.lerp(vec3(0.21, 0.19, 0.14), 0.75 * snout);
        c.silver *= 1.0 - 0.7 * snout.max(brow);
        let grain = smooth(0.30, 0.14, flecks(s.p * 260.0, 0.8).0);
        c.colour *= 1.0 - 0.42 * grain * front;
        for (line, wide) in [
            ([[0.270, 0.24], [0.290, 0.02], [0.315, -0.22]], 0.030),
            ([[0.420, 0.25], [0.440, 0.00], [0.465, -0.27]], 0.034),
            ([[0.572, 0.22], [0.587, 0.00], [0.610, -0.26]], 0.034),
            ([[0.715, 0.18], [0.728, 0.00], [0.742, -0.22]], 0.030),
            ([[0.852, 0.12], [0.860, 0.00], [0.866, -0.14]], 0.024),
        ] {
            let w = wide * (0.55 + 0.45 * smooth(0.10, 0.50, s.up));
            let on =
                smooth(w + 0.007, w - 0.007, past(&line, p).abs() + rag) * smooth(0.06, 0.24, s.up);
            c = c.over(coat(vec3(0.010, 0.014, 0.026)), 0.95 * on);
        }
        c
    },
    inside: Inside {
        trunk: 11,
        tail: 15,
        loops: 2,
        fingers: 3,
        gas: 0.28,
        ..PERCH
    },
    stroke: Stroke { fast: 1.6, ..ROWER },
};

static SERGEANT_SKULL: Skull = Skull {
    lips: [0.0135, 0.0125],
    plate: &[],
    ring: (1.42, vec3(0.34, 0.31, 0.12)),
    spines: &[],
    edges: [0.8, 0.7],
    soft: 1.0,
    rays: 0.0,
};

/// The blue tang of the Pacific reefs.
pub static BLUE_TANG: Plan = Plan {
    name: "bluetang",
    long: 200.0,
    back: &[
        [0.0, -0.002],
        [0.004, 0.014],
        [0.020, 0.044],
        [0.050, 0.084],
        [0.090, 0.128],
        [0.130, 0.164],
        [0.180, 0.195],
        [0.230, 0.219],
        [0.290, 0.234],
        [0.360, 0.235],
        [0.450, 0.230],
        [0.550, 0.217],
        [0.650, 0.196],
        [0.750, 0.165],
        [0.850, 0.122],
        [0.930, 0.078],
        [0.970, 0.059],
        [1.0, 0.054],
    ],
    belly: &[
        [0.0, -0.008],
        [0.008, -0.030],
        [0.014, -0.043],
        [0.030, -0.061],
        [0.060, -0.091],
        [0.100, -0.126],
        [0.150, -0.161],
        [0.200, -0.189],
        [0.250, -0.208],
        [0.300, -0.219],
        [0.400, -0.225],
        [0.500, -0.223],
        [0.600, -0.214],
        [0.700, -0.192],
        [0.800, -0.148],
        [0.870, -0.102],
        [0.930, -0.064],
        [0.970, -0.051],
        [1.0, -0.050],
    ],
    wide: FLAT,
    full: 0.84,
    mouth: Mouth {
        cleft: &[[0.0, -0.007], [0.012, -0.014], [0.030, -0.019]],
        gape: 0.03,
        lip: 0.0060,
        tip: 0.009,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(8, 0.0034),
    },
    cover: &[
        [0.232, 0.135],
        [0.243, 0.095],
        [0.247, 0.055],
        [0.237, 0.020],
        [0.220, -0.014],
        [0.190, -0.041],
        [0.160, -0.058],
        [0.128, -0.068],
    ],
    ridge: &[
        [0.200, 0.080],
        [0.208, 0.040],
        [0.196, 0.002],
        [0.165, -0.026],
        [0.110, -0.045],
    ],
    crisp: 0.75,
    eye: Eye {
        kind: AnimalEye::ReefDark,
        at: vec2(0.161, 0.126),
        open: 0.0245,
        bulge: 0.16,
    },
    nostrils: &[[0.126, 0.120, 0.0022], [0.133, 0.126, 0.0018]],
    side: &[
        [0.260, 0.150],
        [0.400, 0.190],
        [0.580, 0.170],
        [0.800, 0.080],
        [0.960, 0.005],
    ],
    scales: Scales {
        high: 0.0052,
        long: 0.8,
        rise: 0.016,
        jitter: 0.012,
        cheek: 0.8,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.270, 0.975),
            rim: &[
                [0.290, 0.241],
                [0.360, 0.248],
                [0.470, 0.249],
                [0.580, 0.239],
                [0.690, 0.214],
                [0.800, 0.176],
                [0.900, 0.124],
                [0.965, 0.084],
                [1.002, 0.062],
            ],
            rays: 29.0,
            spines: 9.0,
            cut: 0.01,
            bow: 0.05,
            dye: |u, v, _| surgeon(u, v, 29.0),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.545, 0.970),
            rim: &[
                [0.580, -0.231],
                [0.660, -0.243],
                [0.740, -0.241],
                [0.820, -0.217],
                [0.890, -0.173],
                [0.950, -0.116],
                [1.000, -0.060],
            ],
            rays: 24.0,
            spines: 3.0,
            cut: 0.01,
            bow: 0.05,
            dye: |u, v, _| surgeon(u, v, 24.0),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.200, 0.098],
                [1.252, 0.100],
                [1.236, 0.086],
                [1.218, 0.035],
                [1.214, -0.020],
                [1.222, -0.068],
                [1.246, -0.098],
                [1.200, -0.092],
            ],
            rays: 17.0,
            bow: 0.03,
            dye: |u, v, ray| {
                let edge = smooth(0.255, 0.205, u.min(1.0 - u));
                plain(
                    vec3(0.86, 0.66, 0.012).lerp(vec3(0.008, 0.008, 0.012), edge),
                    0.30,
                    v,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.300, 0.330, 0.08),
            rim: &[
                [0.465, -0.232],
                [0.455, -0.226],
                [0.425, -0.224],
                [0.395, -0.222],
            ],
            rays: 4.0,
            spines: 1.0,
            cut: 0.0,
            dye: |_, v, ray| plain(vec3(0.015, 0.110, 0.560), 0.2, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.238, -0.028),
                base: 0.042,
                off: 0.35,
                hang: -0.45,
                twist: 0.0,
            },
            rim: &[
                [0.210, 0.116],
                [0.190, 0.072],
                [0.156, 0.018],
                [0.122, -0.030],
                [0.090, -0.068],
                [0.058, -0.084],
            ],
            rays: 17.0,
            dye: |u, v, ray| {
                plain(
                    vec3(0.012, 0.090, 0.560)
                        .lerp(
                            vec3(0.42, 0.52, 0.060),
                            smooth(0.78, 0.84, v) * smooth(0.85, 0.45, u),
                        )
                        .lerp(Vec3::splat(0.010), smooth(0.13, 0.07, u)),
                    0.4,
                    v,
                    ray,
                )
            },
            ..SOFT
        },
    ],
    dress: super::Dress {
        skull: Some(&BLUE_TANG_SKULL),
        ..super::BARE
    },
    finlets: None,
    paint: |s| {
        let p = s.p;
        let rag = 0.004 * soft_noise(p * 60.0);
        let cloud = soft_noise(p * 7.0);
        let deep = vec3(0.008, 0.120, 0.760);
        // Fine paler grains all over the blue.
        let grain = smooth(0.55, 0.25, flecks(p * 230.0, 0.9).0);
        let mut blue = coat(deep * (1.0 + 0.10 * cloud) * (0.78 + 0.34 * grain));
        blue.rough = 0.45;
        let mut black = coat(vec3(0.003, 0.0035, 0.008));
        black.rough = 0.62;
        let mut c = blue;
        c = c.over(
            coat(vec3(0.030, 0.190, 0.700)),
            0.5 * smooth(0.40, 0.12, s.up),
        );
        // The palette: black from the eye along the back to the tail, with a
        // blue island in it.
        let top = [
            [0.150, 0.140],
            [0.175, 0.160],
            [0.200, 0.186],
            [0.220, 0.200],
            [0.260, 0.212],
            [0.300, 0.223],
            [0.360, 0.231],
            [0.450, 0.231],
            [0.650, 0.198],
            [0.850, 0.125],
            [1.0, 0.055],
        ];
        let low = [
            [0.150, 0.120],
            [0.185, 0.137],
            [0.205, 0.154],
            [0.250, 0.176],
            [0.300, 0.172],
            [0.334, 0.155],
            [0.338, 0.100],
            [0.350, 0.045],
            [0.380, 0.020],
            [0.420, 0.005],
            [0.500, -0.011],
            [0.560, -0.016],
            [0.600, -0.031],
            [0.700, -0.042],
            [0.800, -0.050],
            [0.900, -0.054],
            [1.02, -0.046],
        ];
        let on = smooth(0.0025, -0.0025, past(&top, p) + rag)
            * smooth(-0.0025, 0.0025, past(&low, p) + rag)
            * smooth(0.150, 0.165, p.x);
        c = c.over(black, on);
        let q = p - vec2(0.487, 0.106);
        let q = vec2(q.x * 0.975 - q.y * 0.22, q.x * 0.22 + q.y * 0.975);
        let island = (q.x / 0.112).abs().powi(3) + (q.y / 0.040).abs().powi(3);
        c = c.over(blue, smooth(1.12, 0.94, island + 12.0 * rag));
        // A wedge of yellow runs into the tail.
        let wedge = 0.044 * smooth(0.79, 1.02, p.x) - (p.y - 0.006).abs();
        c = c.over(
            coat(vec3(0.86, 0.66, 0.012)),
            smooth(-0.004, 0.003, wedge + 2.0 * rag) * smooth(0.81, 0.83, p.x),
        );
        // A dark maze from the snout to under the eye.
        let way = vec2(p.x - 0.010, p.y - 0.005);
        let off = (way.y - 0.62 * way.x).abs();
        let face = smooth(0.066, 0.036, off + 0.10 * way.x)
            * smooth(0.185, 0.150, p.x)
            * smooth(1.05, 1.25, s.eye / 0.0245);
        let bend = 0.35 * vec2(noise(p * 60.0), noise(p * 60.0 + 9.0));
        let maze = smooth(
            0.44,
            0.32,
            flecks(p * vec2(215.0, 270.0) + 1.6 * bend, 1.0).0 + 0.10 * soft_noise(p * 45.0),
        );
        c = c.over(coat(vec3(0.004, 0.032, 0.075)), 0.80 * face * maze);
        // Dark lips, and a black slit behind the gill cover.
        c = c.over(
            coat(vec3(0.010, 0.030, 0.060)),
            0.6 * smooth(0.014, 0.004, p.x),
        );
        let slit = smooth(-0.001, 0.001, s.cover)
            * smooth(0.009, 0.004, s.cover)
            * smooth(0.10, 0.06, p.y);
        c = c.over(black, 0.9 * slit);
        // The blade that gives surgeonfishes their name, folded in its groove.
        let blade = vec2((p.x - 0.945) / 0.030, (p.y - 0.006) / 0.0055).length();
        c.lift += 0.0007 * smooth(1.1, 0.7, blade);
        c.colour *= 1.0 - 0.10 * smooth(0.25, 0.05, (blade - 1.15).abs());
        c
    },
    inside: Inside {
        trunk: 9,
        tail: 13,
        loops: 5,
        fingers: 5,
        gas: 0.30,
        ..PERCH
    },
    stroke: Stroke { fast: 1.8, ..ROWER },
};

static BLUE_TANG_SKULL: Skull = Skull {
    lips: [0.0085, 0.0085],
    plate: &[],
    ring: (1.16, vec3(0.010, 0.050, 0.220)),
    spines: &[],
    edges: [1.0, 0.7],
    soft: 1.0,
    rays: 0.0,
};

/// Blue with a black hem.
fn surgeon(u: f32, v: f32, rays: f32) -> Film {
    let ray = 0.5 + 0.5 * (u * rays * TAU).cos();
    plain(
        vec3(0.006, 0.020, 0.120)
            .lerp(
                vec3(0.016, 0.130, 0.800),
                smooth(0.30, 0.62, ray + 0.5 * smooth(0.25, 0.10, v)),
            )
            .lerp(vec3(0.006, 0.007, 0.014), smooth(0.84, 0.92, v)),
        0.15,
        v,
        ray,
    )
}

/// The yellow tang of Hawaii.
pub static YELLOW_TANG: Plan = Plan {
    name: "yellowtang",
    long: 150.0,
    back: &[
        [0.0, 0.002],
        [0.006, 0.014],
        [0.020, 0.024],
        [0.050, 0.043],
        [0.080, 0.066],
        [0.110, 0.096],
        [0.130, 0.128],
        [0.150, 0.168],
        [0.170, 0.208],
        [0.200, 0.252],
        [0.240, 0.302],
        [0.300, 0.350],
        [0.380, 0.376],
        [0.480, 0.374],
        [0.600, 0.342],
        [0.720, 0.276],
        [0.820, 0.190],
        [0.900, 0.102],
        [0.950, 0.050],
        [0.975, 0.037],
        [1.0, 0.040],
    ],
    belly: &[
        [0.0, -0.012],
        [0.010, -0.034],
        [0.022, -0.047],
        [0.040, -0.051],
        [0.070, -0.048],
        [0.100, -0.056],
        [0.130, -0.080],
        [0.160, -0.120],
        [0.200, -0.166],
        [0.250, -0.218],
        [0.300, -0.250],
        [0.400, -0.290],
        [0.500, -0.316],
        [0.600, -0.322],
        [0.700, -0.300],
        [0.800, -0.238],
        [0.880, -0.154],
        [0.930, -0.092],
        [0.965, -0.069],
        [1.0, -0.074],
    ],
    wide: FLAT,
    full: 0.84,
    mouth: Mouth {
        cleft: &[[0.0, -0.012], [0.012, -0.026], [0.026, -0.031]],
        gape: 0.03,
        lip: 0.0070,
        tip: 0.012,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(8, 0.0032),
    },
    cover: &[
        [0.262, 0.205],
        [0.277, 0.160],
        [0.281, 0.120],
        [0.278, 0.080],
        [0.264, 0.043],
        [0.238, 0.012],
        [0.205, -0.012],
        [0.158, -0.037],
    ],
    ridge: &[
        [0.236, 0.110],
        [0.243, 0.070],
        [0.232, 0.030],
        [0.200, 0.000],
        [0.140, -0.026],
    ],
    crisp: 0.38,
    eye: Eye {
        kind: AnimalEye::ReefGold,
        at: vec2(0.207, 0.163),
        open: 0.0245,
        bulge: 0.18,
    },
    nostrils: &[[0.168, 0.172, 0.0040], [0.155, 0.153, 0.0024]],
    side: &[
        [0.275, 0.215],
        [0.400, 0.262],
        [0.580, 0.240],
        [0.780, 0.130],
        [0.960, -0.015],
    ],
    scales: Scales {
        high: 0.0065,
        long: 0.8,
        rise: 0.022,
        jitter: 0.022,
        cheek: 0.8,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.270, 0.965),
            rim: &[
                [0.290, 0.366],
                [0.340, 0.408],
                [0.420, 0.448],
                [0.520, 0.478],
                [0.620, 0.503],
                [0.730, 0.516],
                [0.830, 0.503],
                [0.910, 0.452],
                [0.965, 0.350],
                [1.000, 0.225],
                [1.020, 0.110],
                [1.012, 0.058],
            ],
            rays: 30.0,
            spines: 5.0,
            cut: 0.01,
            bow: 0.05,
            dye: |_, v, ray| lemon(v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.480, 0.965),
            rim: &[
                [0.520, -0.337],
                [0.600, -0.370],
                [0.700, -0.391],
                [0.800, -0.397],
                [0.890, -0.373],
                [0.965, -0.312],
                [1.008, -0.230],
                [1.024, -0.150],
                [1.004, -0.086],
            ],
            rays: 24.0,
            spines: 3.0,
            cut: 0.01,
            bow: 0.05,
            dye: |_, v, ray| lemon(v, ray),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.215, 0.154],
                [1.262, 0.158],
                [1.274, 0.120],
                [1.268, 0.045],
                [1.263, -0.030],
                [1.252, -0.110],
                [1.240, -0.190],
                [1.226, -0.215],
                [1.190, -0.204],
            ],
            rays: 17.0,
            bow: 0.05,
            dye: |_, v, ray| lemon(v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.330, 0.370, 0.18),
            rim: &[
                [0.545, -0.330],
                [0.530, -0.317],
                [0.490, -0.312],
                [0.450, -0.306],
            ],
            rays: 6.0,
            spines: 1.0,
            cut: 0.0,
            dye: |_, v, ray| lemon(v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.284, 0.012),
                base: 0.085,
                off: 0.30,
                hang: -0.62,
                twist: 0.0,
            },
            rim: &[
                [0.252, 0.118],
                [0.265, 0.075],
                [0.252, 0.012],
                [0.212, -0.045],
                [0.155, -0.086],
                [0.092, -0.110],
            ],
            rays: 16.0,
            dye: |_, v, ray| Film {
                colour: vec3(0.90, 0.60, 0.010)
                    .lerp(vec3(0.84, 0.36, 0.010), 0.8 * ray)
                    .lerp(vec3(0.80, 0.46, 0.32), smooth(0.12, 0.05, v)),
                clear: 0.75 * (1.0 - 0.6 * ray) * smooth(0.0, 0.2, v),
            },
            ..SOFT
        },
    ],
    dress: super::Dress {
        skull: Some(&YELLOW_TANG_SKULL),
        ..super::BARE
    },
    finlets: None,
    paint: |s| {
        let p = s.p;
        let cloud = soft_noise(p * 7.0);
        let mut c =
            coat(vec3(0.94, 0.58, 0.004) * (1.0 + 0.06 * cloud + 0.03 * soft_noise(p * 70.0)));
        c = c.over(
            coat(vec3(0.94, 0.64, 0.030)),
            0.5 * smooth(0.35, 0.15, s.up),
        );
        // Its folded blade is white.
        let blade = vec2((p.x - 0.938) / 0.030, (p.y + 0.017) / 0.0100).length();
        c = c.over(coat(vec3(0.88, 0.88, 0.84)), smooth(1.05, 0.85, blade));
        c.lift += 0.005 * smooth(1.1, 0.7, blade);
        // Olive on the snout, and orange lips.
        c.colour = c.colour.lerp(
            vec3(0.62, 0.44, 0.012),
            0.55 * smooth(0.20, 0.10, p.x) * smooth(-0.05, 0.02, p.y),
        );
        c.colour = c
            .colour
            .lerp(vec3(0.66, 0.30, 0.030), 0.6 * smooth(0.016, 0.004, p.x));
        // Rings of skin round the eye, the inner one orange.
        let eye = s.eye / 0.0290;
        c.lift += 0.0016 * (-((eye - 1.38) / 0.13).powi(2)).exp();
        c.colour = c
            .colour
            .lerp(vec3(0.72, 0.30, 0.008), 0.7 * smooth(1.22, 1.05, eye));
        // Bare pale skin shows behind the gill cover and at the root of the
        // breast fin.
        let pale = coat(vec3(0.74, 0.52, 0.34));
        let slit = smooth(0.006, 0.002, (s.cover - 0.002).abs()) * smooth(0.13, 0.09, p.y);
        c = c.over(pale, 0.75 * slit);
        let root = [[0.300, 0.006], [0.322, -0.030], [0.342, -0.080]];
        let near = root
            .windows(2)
            .map(|w| {
                let (a, b) = (Vec2::from(w[0]), Vec2::from(w[1]));
                let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                p.distance(a.lerp(b, t))
            })
            .fold(1.0, f32::min);
        c.over(pale, 0.7 * smooth(0.010, 0.003, near))
    },
    inside: Inside {
        trunk: 9,
        tail: 13,
        loops: 5,
        fingers: 5,
        gas: 0.30,
        ..PERCH
    },
    stroke: Stroke { fast: 1.6, ..ROWER },
};

static YELLOW_TANG_SKULL: Skull = Skull {
    lips: [0.0090, 0.0090],
    plate: &[],
    ring: (1.32, vec3(0.62, 0.40, 0.010)),
    spines: &[],
    edges: [1.0, 0.8],
    soft: 1.0,
    rays: 0.0,
};

fn lemon(v: f32, ray: f32) -> Film {
    plain(
        vec3(0.86, 0.62, 0.006).lerp(vec3(0.76, 0.62, 0.008), smooth(0.2, 0.8, v)),
        0.60,
        v,
        ray,
    )
}
