//! Fishes of the coral and rock reefs of the Sea of Cortez, and two tangs of
//! the wider Pacific.

use super::photo::Photo;
use super::{
    Coat, Eye, Film, Fin, Inside, Mouth, PERCH, Plan, ROWER, SOFT, Scales, Seat, Spot, Teeth, past,
    soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::noise;
use crate::swim::Stroke;
use bevy_math::{Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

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
    [0.96, 0.013],
    [1.0, 0.007],
    [1.03, 0.001],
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
        gape: 0.08,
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
    dress: super::BARE,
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

const BARB: Photo = Photo {
    x: 0.0,
    y: -0.024,
    k: 0.943,
};

/// The barberfish, which picks parasites off larger fishes, sharks too.
pub static BARBER: Plan = Plan {
    name: "barberfish",
    long: 130.0,
    back: line![BARB; [0.0, -0.020], [0.006, -0.005], [0.030, 0.012], [0.070, 0.025], [0.105, 0.045],
        [0.140, 0.090], [0.180, 0.148], [0.250, 0.245], [0.320, 0.335], [0.385, 0.395], [0.460, 0.420],
        [0.550, 0.402], [0.660, 0.340], [0.780, 0.240], [0.900, 0.110], [0.980, 0.028], [1.030, -0.008],
        [1.060, -0.014], [1.100, -0.012]],
    belly: line![BARB; [0.0, -0.028], [0.008, -0.044], [0.040, -0.060], [0.090, -0.086], [0.150, -0.128],
        [0.220, -0.182], [0.300, -0.236], [0.400, -0.284], [0.510, -0.304], [0.630, -0.296], [0.750, -0.260],
        [0.870, -0.200], [0.970, -0.140], [1.020, -0.122], [1.060, -0.118], [1.100, -0.120]],
    wide: FLAT,
    full: 0.84,
    mouth: Mouth {
        cleft: line![BARB; [0.001, -0.024], [0.015, -0.030], [0.030, -0.034]],
        gape: 0.10,
        lip: 0.0055,
        tip: 0.001,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(14, 0.0018),
    },
    cover: line![BARB; [0.345, 0.110], [0.366, 0.060], [0.378, 0.005], [0.374, -0.045], [0.346, -0.095],
        [0.300, -0.135], [0.240, -0.162]],
    ridge: line![BARB; [0.262, 0.030], [0.270, -0.020], [0.262, -0.075], [0.235, -0.115], [0.190, -0.130]],
    crisp: 0.55,
    eye: Eye {
        kind: AnimalEye::ReefDark,
        at: BARB.at(0.180, 0.034),
        open: 0.0330,
        bulge: 0.16,
    },
    nostrils: &[[0.098, 0.068, 0.0034], [0.110, 0.075, 0.0026]],
    side: line![BARB; [0.350, 0.115], [0.430, 0.165], [0.540, 0.212], [0.650, 0.222], [0.780, 0.190], [0.880, 0.120],
        [0.960, 0.030]],
    scales: Scales {
        high: 0.0270,
        long: 0.78,
        rise: 0.055,
        jitter: 0.060,
        cheek: 0.75,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.365, 0.975),
            rim: line![BARB; [0.400, 0.432], [0.520, 0.456], [0.650, 0.446], [0.780, 0.404], [0.900, 0.362],
                [1.000, 0.292], [1.055, 0.190], [1.080, 0.090], [1.060, 0.010]],
            rays: 34.0,
            spines: 12.0,
            cut: 0.22,
            bow: 0.05,
            dye: |u, v, ray| {
                let dark = smooth(0.20, 0.28, u)
                    * smooth(0.52, 0.42, v + 0.03 * noise(vec2(u * 30.0, v * 6.0)));
                plain(
                    vec3(0.86, 0.68, 0.030).lerp(Vec3::splat(0.008), dark),
                    0.45 * (1.0 - dark),
                    v,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.620, 0.970),
            rim: line![BARB; [0.700, -0.335], [0.820, -0.362], [0.940, -0.355], [1.030, -0.300], [1.065, -0.220],
                [1.030, -0.135]],
            rays: 20.0,
            spines: 3.0,
            cut: 0.10,
            dye: |_, v, ray| {
                plain(
                    vec3(0.84, 0.74, 0.20).lerp(vec3(0.86, 0.68, 0.030), smooth(0.3, 0.9, v)),
                    0.45,
                    v,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            rim: line![BARB; [1.225, 0.088], [1.262, 0.050], [1.268, -0.020], [1.264, -0.100], [1.250, -0.165],
                [1.212, -0.212]],
            rays: 17.0,
            dye: |_, v, ray| plain(vec3(0.80, 0.72, 0.10), 0.75, 0.3 + v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.400, 0.450, 0.20),
            rim: line![BARB; [0.690, -0.362], [0.680, -0.338], [0.630, -0.322], [0.580, -0.312]],
            rays: 6.0,
            spines: 1.0,
            cut: 0.02,
            dye: |_, v, ray| plain(vec3(0.86, 0.68, 0.030), 0.35, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: BARB.at(0.400, -0.050),
                base: 0.044,
                off: 0.62,
                hang: -0.10,
                twist: 0.45,
            },
            rim: &[
                [0.225, 0.070],
                [0.250, 0.036],
                [0.246, -0.010],
                [0.214, -0.056],
                [0.160, -0.092],
                [0.095, -0.100],
                [0.040, -0.084],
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
    let p = BARB.back(s.p);
    let rag = 0.007 * noise(s.p * 70.0) + 0.004 * noise(s.p * 160.0);
    let cloud = soft_noise(s.p * 8.0);
    let black = coat(Vec3::splat(0.0075));
    let body = smooth(0.0, 0.015, s.cover);
    // Cream, yellower above and behind; a pearl in every scale.
    let mut c = coat(vec3(0.74, 0.63, 0.36) * (1.0 + 0.06 * cloud));
    c = c.over(
        coat(vec3(0.70, 0.52, 0.26)),
        0.6 * smooth(0.60, 0.85, s.up) * smooth(0.75, 0.5, p.x),
    );
    let heart = vec2((s.on.x - 0.55) / 0.30, s.on.y / 0.36).length();
    let mut pearl = coat(vec3(0.72, 0.70, 0.62));
    pearl.silver = 0.45;
    c = c.over(pearl, 0.65 * smooth(1.2, 0.5, heart));
    c.colour *= 1.0 - 0.22 * smooth(0.70, 0.98, s.edge);
    c = c.over(
        coat(vec3(0.84, 0.60, 0.05)),
        0.75 * body * (-(s.arc / 0.013).powi(2)).exp() * smooth(1.0, 0.8, p.x),
    );
    c = c.over(
        coat(vec3(0.86, 0.68, 0.05)),
        0.8 * smooth(0.955, 0.99, s.up) * smooth(0.36, 0.42, p.x),
    );
    // Black from the fin of the back down over the root of the tail.
    let band = [
        [0.500, 0.440],
        [0.600, 0.385],
        [0.720, 0.310],
        [0.840, 0.200],
        [0.930, 0.080],
        [0.990, -0.030],
        [1.020, -0.110],
        [1.030, -0.150],
    ];
    let on = smooth(-0.006, 0.006, past(&band, p) + rag);
    let rim = smooth(0.028, 0.010, (past(&band, p) + rag).abs());
    c = c.over(
        coat(vec3(0.84, 0.82, 0.74)),
        0.8 * rim * smooth(0.52, 0.62, p.x),
    );
    c = c.over(black, on * smooth(0.52, 0.60, p.x));
    // The head: black over the eye and on the snout, lilac white between.
    let mut h = coat(vec3(0.56, 0.55, 0.66) * (1.0 + 0.05 * cloud));
    let hood = [
        [0.395, 0.44],
        [0.352, 0.330],
        [0.312, 0.230],
        [0.285, 0.150],
        [0.262, 0.095],
    ];
    let above = [
        [0.05, 0.035],
        [0.12, 0.030],
        [0.180, 0.075],
        [0.262, 0.100],
        [0.34, 0.110],
    ];
    let hood = smooth(0.004, -0.004, past(&hood, p) + rag) * smooth(-0.006, 0.012, past(&above, p));
    let night = coat(vec3(0.012, 0.010, 0.022));
    let head = smooth(0.42, 0.33, p.x + 0.0 * p.y);
    let front = [
        [0.440, 0.44],
        [0.390, 0.330],
        [0.345, 0.230],
        [0.325, 0.140],
        [0.352, 0.090],
    ];
    let white = coat(vec3(0.82, 0.80, 0.76));
    let top = smooth(0.09, 0.13, p.y);
    c = c.over(white, top * smooth(0.010, -0.010, past(&front, p) + rag));
    c = c.over(h, (1.0 - top) * smooth(0.004, -0.004, s.cover) * head);
    h = night;
    c = c.over(h, hood);
    c = c.over(
        night,
        smooth(0.112, 0.094, p.x + rag + 0.15 * (p.y + 0.02))
            * smooth(0.026, 0.034, p.x + 0.4 * rag),
    );
    let eye = s.eye / 0.0330;
    c = c.over(night, smooth(1.95, 1.72, eye + 6.0 * rag));
    // Black along the free edge of the gill cover.
    let edge = smooth(0.014, 0.006, (s.cover + 0.005).abs() + rag)
        * smooth(0.12, 0.08, p.y)
        * smooth(-0.16, -0.12, p.y);
    c = c.over(black, 0.95 * edge);
    c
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
        gape: 0.14,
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
            rim: line![ZAN; [0.880, 0.500], [0.790, 0.462], [0.735, 0.415], [0.745, 0.340], [0.800, 0.255],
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
                        smooth(0.30, 0.36, u) * smooth(0.90, 0.80, v),
                    )
                    .lerp(
                        vec3(0.86, 0.66, 0.020),
                        smooth(0.70, 0.76, u) * smooth(0.96, 0.90, v),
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
            dye: |_, v, ray| plain(vec3(0.30, 0.26, 0.20), 0.9, 0.5 + v, ray),
            ..SOFT
        },
    ],
    dress: super::BARE,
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
    // Snout: white, black below, with a saddle of orange edged in black.
    let snout = 1.0 - edge(&front, 0.002);
    c = c.over(
        black,
        snout * smooth(0.004, -0.002, p.y - 0.004 + 0.35 * (p.x - 0.300)),
    );
    let r = vec2(
        (p.x - 0.326) / 0.022,
        (p.y - 0.010 - 0.9 * (0.326 - p.x)) / 0.040,
    )
    .length();
    c = c.over(black, snout * smooth(1.22, 1.08, r));
    c = c.over(coat(vec3(0.84, 0.32, 0.010)), snout * smooth(1.0, 0.88, r));
    c = c.over(black, smooth(0.258, 0.252, p.x));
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
    back: line![SARGE; [0.0, -0.049], [0.006, -0.025], [0.025, 0.010], [0.050, 0.048], [0.100, 0.104], [0.170, 0.152],
        [0.250, 0.180], [0.350, 0.190], [0.480, 0.186], [0.620, 0.166], [0.740, 0.130], [0.840, 0.086],
        [0.920, 0.050], [0.970, 0.036], [1.000, 0.036], [1.040, 0.040]],
    belly: line![SARGE; [0.0, -0.056], [0.008, -0.076], [0.040, -0.114], [0.100, -0.160], [0.180, -0.204],
        [0.280, -0.242], [0.400, -0.262], [0.530, -0.256], [0.650, -0.228], [0.760, -0.180], [0.850, -0.128],
        [0.920, -0.096], [0.970, -0.088], [1.000, -0.090], [1.040, -0.094]],
    wide: FLAT,
    full: 0.84,
    mouth: Mouth {
        cleft: line![SARGE; [0.001, -0.052], [0.020, -0.062], [0.042, -0.072]],
        gape: 0.10,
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
        at: SARGE.at(0.112, 0.014),
        open: 0.0310,
        bulge: 0.12,
    },
    nostrils: &[[0.062, 0.072, 0.0030]],
    side: line![SARGE; [0.255, 0.090], [0.360, 0.120], [0.500, 0.118], [0.640, 0.092], [0.740, 0.055]],
    scales: Scales {
        high: 0.0410,
        long: 0.68,
        rise: 0.030,
        jitter: 0.050,
        cheek: 0.5,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.210, 0.880),
            rim: line![SARGE; [0.250, 0.215], [0.350, 0.246], [0.500, 0.246], [0.640, 0.226], [0.760, 0.222],
                [0.880, 0.214], [0.990, 0.180], [0.985, 0.125], [0.930, 0.060]],
            rays: 26.0,
            spines: 13.0,
            cut: 0.14,
            bow: 0.05,
            dye: |u, v, ray| {
                plain(
                    vec3(0.34, 0.40, 0.32).lerp(
                        vec3(0.05, 0.06, 0.08),
                        smooth(0.5, 1.0, v) * (1.0 - 0.6 * u),
                    ),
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
                    vec3(0.42, 0.42, 0.34).lerp(
                        Vec3::splat(0.02),
                        smooth(0.10, 0.03, u) * smooth(0.25, 0.1, v),
                    ),
                    0.88,
                    0.5 + v,
                    ray,
                )
            },
            ..SOFT
        },
    ],
    dress: super::BARE,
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
        c.colour *= 1.0 + 0.10 * (s.own - 0.5) - 0.22 * smooth(0.72, 0.98, s.edge);
        for (line, wide) in [
            ([[0.205, 0.20], [0.232, 0.02], [0.262, -0.22]], 0.030),
            ([[0.375, 0.20], [0.395, 0.00], [0.425, -0.27]], 0.034),
            ([[0.545, 0.20], [0.560, 0.00], [0.590, -0.26]], 0.034),
            ([[0.705, 0.18], [0.720, 0.00], [0.735, -0.22]], 0.030),
            ([[0.870, 0.12], [0.880, 0.00], [0.885, -0.14]], 0.024),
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

const DORY: Photo = Photo {
    x: -0.025,
    y: 0.016,
    k: 0.866,
};

/// The blue tang of the Pacific reefs.
pub static BLUE_TANG: Plan = Plan {
    name: "bluetang",
    long: 200.0,
    back: line![DORY; [-0.025, 0.020], [-0.018, 0.040], [0.000, 0.062], [0.050, 0.112], [0.100, 0.155], [0.170, 0.203],
        [0.250, 0.242], [0.350, 0.266], [0.500, 0.268], [0.650, 0.244], [0.800, 0.190], [0.950, 0.114],
        [1.050, 0.060], [1.100, 0.036], [1.130, 0.030], [1.170, 0.030]],
    belly: line![DORY; [-0.025, 0.012], [-0.015, -0.010], [0.030, -0.070], [0.100, -0.135], [0.180, -0.188],
        [0.270, -0.232], [0.400, -0.258], [0.550, -0.264], [0.700, -0.252], [0.850, -0.212], [0.970, -0.150],
        [1.060, -0.102], [1.110, -0.086], [1.140, -0.086], [1.170, -0.090]],
    wide: FLAT,
    full: 0.84,
    mouth: Mouth {
        cleft: line![DORY; [-0.024, 0.016], [-0.008, 0.010], [0.010, 0.004]],
        gape: 0.10,
        lip: 0.0060,
        tip: 0.001,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(8, 0.0034),
    },
    cover: line![DORY; [0.310, 0.200], [0.330, 0.150], [0.332, 0.095], [0.312, 0.040], [0.270, -0.005],
        [0.210, -0.040], [0.140, -0.058]],
    ridge: line![DORY; [0.250, 0.110], [0.264, 0.066], [0.254, 0.020], [0.220, -0.020], [0.150, -0.048]],
    crisp: 0.40,
    eye: Eye {
        kind: AnimalEye::ReefDark,
        at: DORY.at(0.170, 0.168),
        open: 0.0215,
        bulge: 0.16,
    },
    nostrils: &[[0.142, 0.142, 0.0024], [0.150, 0.146, 0.0020]],
    side: line![DORY; [0.330, 0.200], [0.450, 0.215], [0.620, 0.190], [0.850, 0.090], [1.080, -0.020]],
    scales: Scales {
        high: 0.0070,
        long: 0.8,
        rise: 0.030,
        jitter: 0.030,
        cheek: 0.8,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.215, 0.965),
            rim: line![DORY; [0.260, 0.275], [0.380, 0.300], [0.550, 0.300], [0.700, 0.270], [0.850, 0.218],
                [1.000, 0.156], [1.110, 0.096], [1.168, 0.050], [1.120, 0.034]],
            rays: 29.0,
            spines: 9.0,
            cut: 0.01,
            bow: 0.05,
            dye: |_, v, ray| surgeon(v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.545, 0.965),
            rim: line![DORY; [0.640, -0.282], [0.760, -0.306], [0.880, -0.298], [1.000, -0.240], [1.100, -0.162],
                [1.168, -0.102], [1.130, -0.088]],
            rays: 24.0,
            spines: 3.0,
            cut: 0.01,
            bow: 0.05,
            dye: |_, v, ray| surgeon(v, ray),
            ..SOFT
        },
        Fin {
            rim: line![DORY; [1.470, 0.150], [1.420, 0.086], [1.398, 0.000], [1.395, -0.060], [1.420, -0.145],
                [1.465, -0.210]],
            rays: 17.0,
            bow: 0.05,
            dye: |u, v, ray| {
                let edge = smooth(0.13, 0.08, u.min(1.0 - u));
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
            seat: Seat::Pelvic(0.330, 0.365, 0.15),
            rim: line![DORY; [0.520, -0.292], [0.500, -0.284], [0.470, -0.276], [0.440, -0.272]],
            rays: 4.0,
            spines: 1.0,
            cut: 0.0,
            dye: |_, v, ray| plain(vec3(0.015, 0.110, 0.560), 0.2, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: DORY.at(0.375, 0.110),
                base: 0.060,
                off: 0.62,
                hang: 0.55,
                twist: 0.50,
            },
            rim: &[
                [0.190, 0.040],
                [0.206, 0.010],
                [0.198, -0.035],
                [0.168, -0.078],
                [0.120, -0.102],
                [0.064, -0.100],
            ],
            rays: 17.0,
            dye: |u, v, ray| {
                plain(
                    vec3(0.012, 0.090, 0.560)
                        .lerp(vec3(0.76, 0.62, 0.030), smooth(0.45, 0.8, v))
                        .lerp(Vec3::splat(0.010), smooth(0.08, 0.03, u)),
                    0.4,
                    v,
                    ray,
                )
            },
            ..SOFT
        },
    ],
    dress: super::BARE,
    finlets: None,
    paint: |s| {
        let p = DORY.back(s.p);
        let rag = 0.006 * soft_noise(s.p * 60.0);
        let cloud = soft_noise(s.p * 7.0);
        let blue = coat(vec3(0.010, 0.085, 0.620) * (1.0 + 0.10 * cloud));
        let black = coat(vec3(0.006, 0.007, 0.014));
        let mut c = blue;
        c = c.over(
            coat(vec3(0.030, 0.170, 0.640)),
            0.7 * smooth(0.40, 0.12, s.up),
        );
        // The palette: black from the eye along the back to the tail, with a
        // blue island in it.
        let top = [
            [0.10, 0.165],
            [0.170, 0.196],
            [0.240, 0.238],
            [0.340, 0.262],
            [0.50, 0.272],
            [0.70, 0.250],
            [0.90, 0.160],
            [1.13, 0.050],
        ];
        let low = [
            [0.10, 0.150],
            [0.175, 0.170],
            [0.225, 0.208],
            [0.290, 0.222],
            [0.365, 0.196],
            [0.378, 0.120],
            [0.405, 0.055],
            [0.470, 0.012],
            [0.600, -0.026],
            [0.740, -0.056],
            [0.900, -0.082],
            [1.05, -0.096],
            [1.17, -0.098],
        ];
        let on = smooth(0.003, -0.003, past(&top, p) + rag)
            * smooth(-0.003, 0.003, past(&low, p) + rag)
            * smooth(0.150, 0.165, p.x);
        c = c.over(black, on);
        let q = p - vec2(0.560, 0.122);
        let q = vec2(q.x * 0.97 - q.y * 0.24, q.x * 0.24 + q.y * 0.97);
        let island = (q.x / 0.142).abs().powi(3) + (q.y / 0.066).abs().powi(3);
        c = c.over(blue, smooth(1.12, 0.94, island + 9.0 * rag));
        // A wedge of yellow runs into the tail.
        let wedge = 0.060 * smooth(0.93, 1.14, p.x) - (p.y + 0.024).abs();
        c = c.over(
            coat(vec3(0.86, 0.66, 0.012)),
            smooth(-0.003, 0.004, wedge + rag) * smooth(0.94, 0.97, p.x),
        );
        // Fine dark freckles on the snout.
        let face = smooth(0.16, 0.06, p.x) * smooth(0.45, 0.60, s.up);
        c = c.over(
            coat(vec3(0.010, 0.040, 0.20)),
            0.7 * face * smooth(0.12, 0.35, soft_noise(s.p * 170.0)),
        );
        // The blade that gives surgeonfishes their name, folded in its groove.
        let blade = vec2((p.x - 1.065) / 0.034, (p.y + 0.024) / 0.0062).length();
        c.lift += 0.0035 * smooth(1.1, 0.7, blade);
        c.colour *= 1.0 - 0.5 * smooth(0.25, 0.05, (blade - 1.15).abs());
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

/// Blue with a black hem.
fn surgeon(v: f32, ray: f32) -> Film {
    plain(
        vec3(0.010, 0.080, 0.620).lerp(vec3(0.006, 0.007, 0.014), smooth(0.80, 0.86, v)),
        0.15,
        v,
        ray,
    )
}

const SAIL: Photo = Photo {
    x: -0.112,
    y: -0.062,
    k: 0.925,
};

/// The yellow tang of Hawaii.
pub static YELLOW_TANG: Plan = Plan {
    name: "yellowtang",
    long: 150.0,
    back: line![SAIL; [-0.112, -0.058], [-0.108, -0.045], [-0.085, -0.024], [-0.050, -0.004], [-0.015, 0.014],
        [0.012, 0.048], [0.040, 0.115], [0.080, 0.190], [0.140, 0.254], [0.220, 0.300], [0.320, 0.320],
        [0.450, 0.312], [0.600, 0.270], [0.750, 0.188], [0.860, 0.088], [0.925, 0.006], [0.965, -0.034],
        [1.000, -0.036]],
    belly: line![SAIL; [-0.112, -0.066], [-0.106, -0.084], [-0.080, -0.100], [-0.040, -0.116], [0.000, -0.142],
        [0.050, -0.200], [0.120, -0.270], [0.220, -0.338], [0.350, -0.382], [0.500, -0.386], [0.630, -0.358],
        [0.760, -0.298], [0.860, -0.230], [0.925, -0.184], [0.965, -0.172], [1.000, -0.172]],
    wide: FLAT,
    full: 0.84,
    mouth: Mouth {
        cleft: line![SAIL; [-0.111, -0.062], [-0.098, -0.068], [-0.084, -0.073]],
        gape: 0.10,
        lip: 0.0060,
        tip: 0.001,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(8, 0.0032),
    },
    cover: line![SAIL; [0.148, 0.110], [0.172, 0.068], [0.182, 0.018], [0.172, -0.030], [0.140, -0.068],
        [0.090, -0.094], [0.030, -0.104]],
    ridge: line![SAIL; [0.128, 0.070], [0.138, 0.024], [0.128, -0.020], [0.095, -0.054], [0.030, -0.080]],
    crisp: 0.38,
    eye: Eye {
        kind: AnimalEye::ReefGold,
        at: SAIL.at(0.092, 0.130),
        open: 0.0240,
        bulge: 0.18,
    },
    nostrils: &[[0.150, 0.150, 0.0022], [0.156, 0.156, 0.0018]],
    side: line![SAIL; [0.180, 0.130], [0.320, 0.190], [0.520, 0.170], [0.750, 0.060], [0.930, -0.090]],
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
            seat: Seat::Back(0.255, 0.955),
            rim: line![SAIL; [0.200, 0.352], [0.320, 0.388], [0.460, 0.392], [0.620, 0.372], [0.760, 0.326],
                [0.880, 0.250], [0.960, 0.160], [1.005, 0.060], [1.000, -0.018]],
            rays: 29.0,
            spines: 5.0,
            cut: 0.01,
            bow: 0.05,
            dye: |_, v, ray| lemon(v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.440, 0.955),
            rim: line![SAIL; [0.420, -0.422], [0.560, -0.452], [0.720, -0.444], [0.860, -0.396], [0.970, -0.320],
                [1.002, -0.240], [0.985, -0.182]],
            rays: 22.0,
            spines: 3.0,
            cut: 0.01,
            bow: 0.05,
            dye: |_, v, ray| lemon(v, ray),
            ..SOFT
        },
        Fin {
            rim: line![SAIL; [1.275, 0.112], [1.308, 0.100], [1.296, 0.010], [1.286, -0.080], [1.286, -0.170],
                [1.300, -0.262], [1.268, -0.282]],
            rays: 17.0,
            bow: 0.05,
            dye: |_, v, ray| lemon(v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.300, 0.340, 0.18),
            rim: line![SAIL; [0.400, -0.450], [0.390, -0.428], [0.360, -0.410], [0.330, -0.400]],
            rays: 6.0,
            spines: 1.0,
            cut: 0.0,
            dye: |_, v, ray| lemon(v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: SAIL.at(0.195, -0.010),
                base: 0.058,
                off: 0.62,
                hang: 0.40,
                twist: 0.50,
            },
            rim: &[
                [0.170, 0.050],
                [0.190, 0.018],
                [0.184, -0.028],
                [0.156, -0.070],
                [0.108, -0.094],
                [0.054, -0.092],
            ],
            rays: 16.0,
            dye: |_, v, ray| Film {
                clear: 0.8 * (1.0 - 0.7 * ray),
                ..lemon(v, ray)
            },
            ..SOFT
        },
    ],
    dress: super::BARE,
    finlets: None,
    paint: |s| {
        let p = SAIL.back(s.p);
        let cloud = soft_noise(s.p * 7.0);
        let mut c =
            coat(vec3(0.86, 0.60, 0.006) * (1.0 + 0.06 * cloud + 0.03 * soft_noise(s.p * 70.0)));
        c = c.over(
            coat(vec3(0.88, 0.68, 0.050)),
            0.7 * smooth(0.35, 0.15, s.up),
        );
        // Its folded blade is white.
        let blade = vec2((p.x - 0.905) / 0.044, (p.y + 0.105) / 0.0105).length();
        c = c.over(coat(vec3(0.88, 0.88, 0.84)), smooth(1.05, 0.85, blade));
        c.lift += 0.005 * smooth(1.1, 0.7, blade);
        c.colour = c
            .colour
            .lerp(vec3(0.60, 0.36, 0.05), 0.5 * smooth(-0.095, -0.110, p.x));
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
    stroke: Stroke { fast: 1.6, ..ROWER },
};

fn lemon(v: f32, ray: f32) -> Film {
    plain(
        vec3(0.86, 0.60, 0.006).lerp(vec3(0.80, 0.46, 0.006), smooth(0.3, 0.9, v)),
        0.40,
        v,
        ray,
    )
}
