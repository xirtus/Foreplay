//! The green moray of Baja and the Gulf: one long muscle with a fin all round
//! it, no scales, no fins at breast or belly, and a small round gill hole.

use super::{
    BARE, Coat, Dress, Eye, Film, Fin, Flap, Inside, Mouth, PERCH, Plan, ROWER, SOFT, Scales, Seat,
    Spot, Teeth, flecks, grains, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::hash;
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

pub static GREEN_MORAY: Plan = Plan {
    name: "moray",
    long: 1150.0,
    back: &[
        [0.0, 0.0050],
        [0.002, 0.0090],
        [0.006, 0.0125],
        [0.015, 0.0170],
        [0.028, 0.0225],
        [0.042, 0.0275],
        [0.058, 0.0345],
        [0.080, 0.0440],
        [0.110, 0.0500],
        [0.160, 0.0510],
        [0.280, 0.0470],
        [0.450, 0.0420],
        [0.620, 0.0350],
        [0.760, 0.0260],
        [0.880, 0.0155],
        [0.950, 0.0090],
        [1.000, 0.0050],
        [1.050, 0.0040],
    ],
    belly: &[
        [0.0, 0.0010],
        [0.002, -0.0060],
        [0.006, -0.0095],
        [0.018, -0.0135],
        [0.040, -0.0185],
        [0.065, -0.0250],
        [0.090, -0.0330],
        [0.120, -0.0390],
        [0.170, -0.0420],
        [0.280, -0.0420],
        [0.450, -0.0400],
        [0.620, -0.0320],
        [0.760, -0.0230],
        [0.880, -0.0135],
        [0.950, -0.0080],
        [1.000, -0.0045],
        [1.050, -0.0040],
    ],
    wide: &[
        [0.0, 0.0],
        [0.0015, 0.0058],
        [0.005, 0.0088],
        [0.014, 0.0120],
        [0.028, 0.0150],
        [0.048, 0.0200],
        [0.075, 0.0270],
        [0.110, 0.0315],
        [0.170, 0.0320],
        [0.300, 0.0300],
        [0.480, 0.0255],
        [0.650, 0.0190],
        [0.800, 0.0110],
        [0.920, 0.0045],
        [1.000, 0.0018],
        [1.030, 0.0008],
    ],
    full: 0.94,
    mouth: Mouth {
        cleft: &[
            [0.0006, 0.0030],
            [0.020, 0.0008],
            [0.050, -0.0040],
            [0.076, -0.0090],
        ],
        gape: 0.20,
        lip: 0.0026,
        tip: 0.0004,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(15, 0.0042),
    },
    // A round hole is all that shows of its gills.
    cover: &[
        [0.1395, 0.0060],
        [0.1415, 0.0040],
        [0.1425, 0.0015],
        [0.1425, -0.0010],
        [0.1415, -0.0035],
        [0.1395, -0.0055],
    ],
    ridge: &[
        [0.120, 0.006],
        [0.121, 0.002],
        [0.121, -0.002],
        [0.120, -0.006],
    ],
    crisp: 0.0,
    eye: Eye {
        kind: AnimalEye::Moray,
        at: vec2(0.0400, 0.0120),
        open: 0.0052,
        bulge: 0.22,
    },
    nostrils: &[[0.0335, 0.0205, 0.0011], [0.1430, 0.0, 0.0034]],
    side: &[[0.15, 0.006], [0.40, 0.003], [0.70, 0.001], [1.00, 0.000]],
    scales: Scales {
        high: 0.0030,
        long: 1.0,
        rise: 0.0,
        jitter: 0.0,
        cheek: 0.0,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.100, 0.990),
            rim: &[
                [0.130, 0.056],
                [0.165, 0.065],
                [0.220, 0.069],
                [0.320, 0.068],
                [0.450, 0.064],
                [0.600, 0.064],
                [0.740, 0.054],
                [0.860, 0.041],
                [0.950, 0.028],
                [1.008, 0.013],
            ],
            rays: 110.0,
            wave: vec2(0.0022, 9.0),
            dye: |u, v, ray| sleeve(u, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.470, 0.990),
            rim: &[
                [0.500, -0.047],
                [0.560, -0.050],
                [0.680, -0.044],
                [0.800, -0.036],
                [0.900, -0.027],
                [0.970, -0.018],
                [1.008, -0.011],
            ],
            rays: 70.0,
            wave: vec2(0.0016, 7.0),
            dye: |u, v, ray| sleeve(u + 4.0, v, ray),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.010, 0.012],
                [1.022, 0.007],
                [1.026, 0.000],
                [1.022, -0.007],
                [1.010, -0.010],
            ],
            rays: 10.0,
            dye: |u, v, ray| sleeve(u + 8.0, v, ray),
            ..SOFT
        },
    ],
    dress: Dress {
        // The nostrils in front are little pipes.
        flaps: &[Flap {
            at: [0.0030, 0.0085],
            way: [-0.7, 0.7, 0.5],
            long: 0.0060,
            thick: 0.0010,
            colour: vec3(0.16, 0.17, 0.035),
        }],
        folds: Some(moray_folds),
        ..BARE
    },
    finlets: None,
    paint: moray,
    inside: Inside {
        trunk: 66,
        tail: 74,
        fingers: 0,
        throat: 0,
        gas: 0.10,
        flesh: vec3(0.72, 0.62, 0.55),
        ..PERCH
    },
    stroke: Stroke {
        fast: 1.5,
        slow: 0.35,
        rate: 1.5,
        sweep: 1.5,
        lag: 1.15,
        row: 0.0,
        ..ROWER
    },
};

/// The fin is a fold of the same hide.
fn sleeve(u: f32, v: f32, ray: f32) -> Film {
    let cloud = soft_noise(vec2(u * 26.0, v * 3.0));
    let c = vec3(0.105, 0.125, 0.026).lerp(vec3(0.20, 0.21, 0.050), smooth(0.80, 1.0, v));
    Film {
        colour: c * (1.0 + 0.30 * cloud - 0.18 * ray),
        clear: 0.06,
    }
}

fn moray(s: &Spot) -> Coat {
    let q = s.q;
    let at = vec2(q.x, s.arc);
    let (big, mid) = (soft_noise(at * 16.0), soft_noise(at * 60.0));
    let fine = soft_noise(at * 260.0);
    let slime = |c: Vec3| Coat {
        rough: 0.27,
        ..Coat::dull(c)
    };
    let mut c = slime(vec3(0.165, 0.150, 0.056) * (1.0 + 0.26 * big + 0.20 * mid));
    // Ochre at the head, brown over the brow, paler at the throat.
    let head = smooth(0.120, 0.030, s.p.x);
    c = c.over(
        slime(vec3(0.260, 0.165, 0.060)),
        0.60 * head * (0.7 + 0.6 * mid),
    );
    c = c.over(
        slime(vec3(0.085, 0.060, 0.018)),
        0.55 * smooth(0.60, 0.95, s.up + 0.15 * mid),
    );
    c = c.over(
        slime(vec3(0.330, 0.285, 0.170)),
        0.60 * smooth(0.36, 0.05, s.up + 0.10 * mid),
    );
    if s.plain {
        c.colour *= 1.25;
        return pores(s, c);
    }
    // A fine net of brown, and a dust of pale flecks.
    let bent = q + vec3(mid, big, fine) * 0.0022;
    let (d, own) = grains(bent * 330.0);
    c.colour *= 1.0 - 0.24 * smooth(0.30, 0.66, d + 0.12 * fine);
    let (d, _) = grains(bent * 760.0);
    c.colour *= 1.0 - 0.22 * smooth(0.35, 0.60, d);
    let (e, _) = grains(q * 210.0);
    c = c.over(
        slime(vec3(0.50, 0.50, 0.24)),
        0.45 * smooth(0.20, 0.10, e) * smooth(0.55, 0.8, own) * smooth(0.3, 0.7, s.up),
    );
    c.colour *= 1.0 + 0.14 * fine;
    pores(s, c)
}

/// The pores along both lips, and the dark round the gill hole.
fn pores(s: &Spot, mut c: Coat) -> Coat {
    for x in [0.008, 0.017, 0.027, 0.038] {
        for y in [0.0064, -0.0052] {
            let d = (s.p - vec2(x, y - 0.075 * x)).length();
            c.colour *= 1.0 - 0.80 * smooth(0.0011, 0.0006, d);
        }
    }
    let hole = ((s.p - vec2(0.1430, 0.0)) * vec2(1.0, 0.75)).length();
    c = c.over(
        Coat {
            rough: 0.27,
            ..Coat::dull(vec3(0.020, 0.016, 0.008))
        },
        0.85 * smooth(0.0062, 0.0022, hole),
    );
    c
}

/// Long creases that run back from the corner of the mouth and under the
/// jaw, over the throat that pumps, as far as the gill hole and past it.
fn moray_folds(p: Vec2, a: f32) -> [f32; 2] {
    let behind = smooth(0.062, 0.092, p.x) * smooth(0.225, 0.150, p.x);
    let under = smooth(0.016, 0.040, p.x) * smooth(0.20, 0.10, a);
    let on = (behind * smooth(0.66, 0.46, a)).max(under * smooth(0.225, 0.150, p.x));
    if on <= 0.0 {
        return [0.0; 2];
    }
    // They sway, part and end.
    let sway = soft_noise(vec2(p.x * 26.0, a * 5.0));
    let t = (a + 0.030 * sway + 0.35 * (p.x - 0.11)) * 21.0;
    let own = hash(vec2(t.floor(), 3.0));
    let here = smooth(
        -0.35,
        0.25,
        soft_noise(vec2(p.x * 21.0 + 40.0 * own, own * 9.0)) + 0.15,
    );
    let to = (t - t.floor() - 0.5).abs() * 2.0;
    // Round between, and sharp where two meet.
    let round = (1.0 - to.powi(4)).max(0.0) - 0.8;
    let crease = smooth(0.70, 1.0, to);
    // Between them the hide is crimped the other way.
    let crimp = (p.x * 1300.0 + 9.0 * sway + 6.0 * own).sin();
    [
        on * (0.0017 * here * round + 0.00016 * crimp),
        on * here * crease,
    ]
}

/// The wolf eel of the cold rocky coast, an old male: a heavy brow, jowls and
/// teeth that crush urchins. No eel, but a blenny's kin.
pub static WOLF_EEL: Plan = Plan {
    name: "wolfeel",
    long: 1800.0,
    back: &[
        [0.0, 0.0050],
        [0.002, 0.0100],
        [0.007, 0.0160],
        [0.016, 0.0235],
        [0.030, 0.0365],
        [0.045, 0.0460],
        [0.062, 0.0490],
        [0.080, 0.0460],
        [0.105, 0.0395],
        [0.140, 0.0375],
        [0.200, 0.0385],
        [0.280, 0.0390],
        [0.400, 0.0365],
        [0.550, 0.0305],
        [0.700, 0.0225],
        [0.850, 0.0130],
        [0.950, 0.0065],
        [1.000, 0.0040],
        [1.050, 0.0035],
    ],
    belly: &[
        [0.0, 0.0030],
        [0.002, -0.0070],
        [0.006, -0.0160],
        [0.014, -0.0250],
        [0.030, -0.0350],
        [0.055, -0.0430],
        [0.085, -0.0480],
        [0.120, -0.0510],
        [0.170, -0.0550],
        [0.220, -0.0560],
        [0.280, -0.0510],
        [0.350, -0.0440],
        [0.470, -0.0370],
        [0.620, -0.0285],
        [0.760, -0.0195],
        [0.880, -0.0110],
        [0.950, -0.0065],
        [1.000, -0.0040],
        [1.050, -0.0035],
    ],
    wide: &[
        [0.0, 0.0],
        [0.0015, 0.0085],
        [0.006, 0.0165],
        [0.016, 0.0245],
        [0.032, 0.0325],
        [0.055, 0.0390],
        [0.085, 0.0410],
        [0.130, 0.0380],
        [0.200, 0.0375],
        [0.300, 0.0330],
        [0.480, 0.0250],
        [0.650, 0.0175],
        [0.800, 0.0100],
        [0.920, 0.0042],
        [1.000, 0.0018],
        [1.030, 0.0008],
    ],
    full: 0.86,
    mouth: Mouth {
        cleft: &[
            [0.0008, 0.0030],
            [0.010, 0.0005],
            [0.024, -0.0050],
            [0.040, -0.0130],
        ],
        gape: 0.10,
        lip: 0.0072,
        tip: 0.0006,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Pegs(3, 0.0092),
    },
    cover: &[
        [0.106, 0.0260],
        [0.122, 0.0130],
        [0.1300, -0.0030],
        [0.1270, -0.0200],
        [0.1150, -0.0360],
        [0.0960, -0.0460],
    ],
    ridge: &[
        [0.082, 0.012],
        [0.088, -0.006],
        [0.084, -0.024],
        [0.072, -0.034],
    ],
    crisp: 0.40,
    eye: Eye {
        kind: AnimalEye::ReefDark,
        at: vec2(0.0420, 0.0200),
        open: 0.0062,
        bulge: 0.24,
    },
    nostrils: &[[0.0200, 0.0185, 0.0010]],
    side: &[[0.15, 0.006], [0.40, 0.003], [0.70, 0.001], [1.00, 0.000]],
    scales: Scales {
        high: 0.0030,
        long: 1.0,
        rise: 0.0,
        jitter: 0.0,
        cheek: 0.0,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.112, 0.990),
            rim: &[
                [0.122, 0.0500],
                [0.145, 0.0540],
                [0.220, 0.0565],
                [0.320, 0.0570],
                [0.450, 0.0530],
                [0.600, 0.0460],
                [0.740, 0.0370],
                [0.860, 0.0270],
                [0.950, 0.0180],
                [1.008, 0.0100],
            ],
            rays: 120.0,
            spines: 120.0,
            cut: 0.05,
            wave: vec2(0.0018, 9.0),
            dye: |u, v, ray| wolf_fin(u, v, ray, 1.0),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.300, 0.990),
            rim: &[
                [0.325, -0.0600],
                [0.400, -0.0580],
                [0.560, -0.0480],
                [0.700, -0.0390],
                [0.830, -0.0290],
                [0.930, -0.0190],
                [1.008, -0.0100],
            ],
            rays: 100.0,
            wave: vec2(0.0016, 8.0),
            dye: |u, v, ray| wolf_fin(u + 3.0, v, ray, 0.0),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.012, 0.010],
                [1.026, 0.006],
                [1.032, 0.000],
                [1.026, -0.006],
                [1.012, -0.010],
            ],
            rays: 12.0,
            dye: |u, v, ray| wolf_fin(u + 8.0, v, ray, 0.0),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.1330, -0.0300),
                base: 0.032,
                off: 0.75,
                hang: 0.35,
                twist: 0.45,
            },
            rim: &[
                [0.058, 0.050],
                [0.086, 0.034],
                [0.102, 0.008],
                [0.100, -0.022],
                [0.084, -0.047],
                [0.055, -0.062],
                [0.024, -0.060],
            ],
            rays: 20.0,
            dye: |u, v, ray| {
                let f = wolf_fin(u * 0.2 + 12.0, v, ray, 0.0);
                Film {
                    clear: 0.10 * (1.0 - ray),
                    ..f
                }
            },
            ..SOFT
        },
    ],
    dress: Dress {
        folds: Some(wolf_folds),
        ..BARE
    },
    finlets: None,
    paint: wolf,
    inside: Inside {
        trunk: 60,
        tail: 150,
        fingers: 0,
        throat: 7,
        gas: 0.0,
        flesh: vec3(0.74, 0.66, 0.60),
        ..PERCH
    },
    stroke: Stroke {
        fast: 1.5,
        slow: 0.55,
        rate: 1.4,
        sweep: 1.5,
        lag: 1.15,
        row: 0.0,
        ..ROWER
    },
};

/// Slate with a pale hem and, on the back, black spots with pale rings.
fn wolf_fin(u: f32, v: f32, ray: f32, spots: f32) -> Film {
    let cloud = soft_noise(vec2(u * 30.0, v * 2.0));
    let mut c = vec3(0.105, 0.115, 0.130) * (1.0 + 0.35 * cloud);
    let (d, own) = flecks(vec2(u * 34.0, v * 0.9 + 0.1), 0.5);
    let on = spots * smooth(0.30, 0.45, own);
    c = c.lerp(vec3(0.36, 0.37, 0.38), 0.7 * on * smooth(0.44, 0.38, d));
    c = c.lerp(vec3(0.012, 0.013, 0.016), on * smooth(0.36, 0.29, d));
    c = c.lerp(vec3(0.23, 0.24, 0.26), 0.8 * smooth(0.88, 1.0, v));
    Film {
        colour: c * (0.86 + 0.24 * ray),
        clear: 0.05,
    }
}

fn wolf(s: &Spot) -> Coat {
    let at = vec2(s.q.x, s.arc);
    let (big, mid) = (soft_noise(at * 14.0), soft_noise(at * 55.0));
    let fine = soft_noise(at * 280.0);
    let hide = |c: Vec3| Coat {
        rough: 0.36,
        ..Coat::dull(c)
    };
    let head = smooth(0.150, 0.105, s.p.x + 0.010 * mid);
    let mut c = hide(vec3(0.215, 0.225, 0.240) * (1.0 + 0.20 * big + 0.12 * mid));
    c = c.over(
        hide(vec3(0.33, 0.33, 0.33)),
        0.7 * smooth(0.34, 0.08, s.up + 0.08 * mid),
    );
    if s.plain {
        // What the ink of the cover leaves: pale, a little violet, warm at the lips.
        let bar = smooth(-0.2, 0.5, ((s.p.x + 0.010 * mid) * 128.0).sin() + 0.6 * big);
        let mut c = hide(vec3(0.27, 0.27, 0.29) * (1.0 + 0.30 * big + 0.16 * mid));
        c.colour *= 1.0 - 0.45 * bar * smooth(0.30, 0.52, s.up) * (1.0 - head);
        c = c.over(
            hide(vec3(0.36, 0.345, 0.345) * (1.0 + 0.26 * big + 0.20 * mid)),
            head,
        );
        let lips = smooth(
            0.0085,
            0.0030,
            (s.p.y - crate::garibaldi::along(WOLF_EEL.mouth.cleft, s.p.x)).abs(),
        ) * smooth(0.050, 0.036, s.p.x);
        return c.over(hide(vec3(0.44, 0.34, 0.31)), 0.55 * lips);
    }
    // Dusky bars across the back, and in them black spots with pale rings.
    let bar = smooth(
        -0.15,
        0.25,
        ((s.p.x + 0.006 * mid - 0.012) * 128.0).sin() + 0.35 * big,
    );
    let high = smooth(0.30, 0.52, s.up + 0.06 * mid);
    let body = 1.0 - head;
    c = c.over(
        hide(vec3(0.070, 0.076, 0.088) * (1.0 + 0.3 * mid)),
        0.80 * bar * high * body,
    );
    let (d, own) = flecks(at * 46.0 + 0.25 * mid, 0.75);
    let r = 0.20 + 0.16 * own;
    let on = high * body * smooth(0.25, 0.40, own + 0.45 * bar);
    c = c.over(
        hide(vec3(0.42, 0.42, 0.42)),
        0.80 * on * smooth(r + 0.13, r + 0.06, d + 0.03 * fine),
    );
    c = c.over(
        hide(vec3(0.011, 0.012, 0.015)),
        0.97 * on * smooth(r + 0.03, r - 0.02, d + 0.03 * fine),
    );
    // Pale all over the head, thickly sown with black pepper of two sizes.
    let bent = s.q + vec3(mid, big, fine) * 0.0018;
    let mut h = hide(vec3(0.36, 0.365, 0.375) * (1.0 + 0.10 * big + 0.08 * mid));
    let (d, own) = grains(bent * 560.0);
    h = h.over(
        hide(vec3(0.030, 0.029, 0.034)),
        0.88 * smooth(0.56, 0.38, d + 0.10 * fine) * smooth(0.02, 0.15, own),
    );
    let (d, own) = grains(bent * 130.0 + 9.0);
    h = h.over(
        hide(vec3(0.022, 0.021, 0.025)),
        0.92 * smooth(0.32, 0.22, d + 0.08 * fine)
            * smooth(0.55, 0.70, own)
            * smooth(0.45, 0.80, s.up),
    );
    c = c.over(h, head);
    let (d, _) = grains(bent * 520.0);
    c.colour *= 1.0 - 0.38 * body * smooth(0.52, 0.32, d);
    c.lift += head * (0.0011 * soft_noise(at * 120.0) + 0.00016 * fine);
    c
}

/// Loose hide: thick rolls round the corner of the mouth, jowls, and lumps on
/// the brow. An old male's head is all pads and cushions.
fn wolf_folds(p: Vec2, a: f32) -> [f32; 2] {
    let head = smooth(0.150, 0.100, p.x);
    if head <= 0.0 {
        return [0.0; 2];
    }
    let at = vec2(p.x, 0.10 * a);
    let (big, mid) = (soft_noise(at * 32.0 + 3.0), soft_noise(at * 75.0));
    // Rolls that lie round the corner of the mouth and fade up the cheek.
    let d = (p - vec2(0.030, -0.009)).length();
    let rolls = smooth(0.046, 0.022, d) * smooth(0.007, 0.012, d) * smooth(0.030, 0.044, p.x);
    let t = d * 96.0 + 0.55 * mid;
    let to = (t - t.floor() - 0.5).abs() * 2.0;
    let round = (1.0 - to.powi(4)).max(0.0) - 0.8;
    let crease = smooth(0.66, 1.0, to);
    // Finer ones run back over jowls and chin.
    let jowl = smooth(0.012, 0.050, p.x) * smooth(0.135, 0.095, p.x) * smooth(0.42, 0.22, a);
    let u = (a + 0.05 * mid + 0.8 * (p.x - 0.05)) * 17.0;
    let tu = (u - u.floor() - 0.5).abs() * 2.0;
    let here = smooth(-0.3, 0.3, soft_noise(vec2(p.x * 18.0, u.floor() * 3.7)));
    // Both lips are cushions that hang over the jaws and droop past the corner.
    let line = if p.x < 0.040 {
        crate::garibaldi::along(WOLF_EEL.mouth.cleft, p.x)
    } else {
        -0.0130 - 0.75 * (p.x - 0.040)
    };
    let far = p.y - line;
    let tall = 0.0098 + 0.0016 * soft_noise(vec2(p.x * 70.0, 5.0));
    let along_it = smooth(0.003, 0.014, p.x) * smooth(0.064, 0.050, p.x);
    let v = if far > 0.0 {
        far / tall
    } else {
        -far / (1.25 * tall)
    };
    let pad = (1.0 - (2.0 * v - 1.0).powi(2)).max(0.0).sqrt();
    let edge = smooth(0.17, 0.02, (v - 1.04).abs());
    // Small tucks run up from the lips.
    let tuck =
        (p.x * 900.0 + 3.0 * mid + 9.0 * v).sin() * smooth(0.0, 0.5, v) * smooth(2.0, 1.0, v);
    let clear = 1.0 - smooth(0.020, 0.010, p.distance(WOLF_EEL.eye.at));
    [
        head * clear * (0.0042 * big + 0.0024 * mid)
            + along_it * (0.0054 * pad - 0.0020 * edge + 0.00045 * tuck)
            + 0.0046 * rolls * round
            + 0.0022 * jowl * here * ((1.0 - tu.powi(4)).max(0.0) - 0.8),
        (rolls * crease)
            .max(along_it * edge)
            .max(0.8 * jowl * here * smooth(0.66, 1.0, tu)),
    ]
}
