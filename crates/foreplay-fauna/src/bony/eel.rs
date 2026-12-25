//! The green moray of Baja and the Gulf: one long muscle with a fin all round
//! it, no scales, no fins at breast or belly, and a small round gill hole.

use super::{
    BARE, Coat, Dress, Eye, Film, Fin, Flap, Inside, Mouth, PERCH, Plan, ROWER, SOFT, Scales, Seat,
    Spot, Teeth, grains, soft_noise,
};
use crate::coat::smooth;
use crate::swim::Stroke;
use bevy_math::{Vec3, vec2, vec3};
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
        teeth: Teeth::Cones(26, 0.0036),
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
        open: 0.0058,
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
                [0.130, 0.060],
                [0.165, 0.073],
                [0.220, 0.078],
                [0.320, 0.076],
                [0.450, 0.071],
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
    let mut c = slime(vec3(0.125, 0.150, 0.030) * (1.0 + 0.26 * big + 0.20 * mid));
    // Ochre at the head, brown over the brow, paler at the throat.
    let head = smooth(0.120, 0.030, s.p.x);
    c = c.over(
        slime(vec3(0.235, 0.165, 0.038)),
        0.60 * head * (0.7 + 0.6 * mid),
    );
    c = c.over(
        slime(vec3(0.085, 0.060, 0.018)),
        0.55 * smooth(0.60, 0.95, s.up + 0.15 * mid),
    );
    c = c.over(
        slime(vec3(0.285, 0.270, 0.115)),
        0.60 * smooth(0.36, 0.05, s.up + 0.10 * mid),
    );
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
    // The pores along both lips, and folds of loose hide on the throat.
    for x in [0.008, 0.017, 0.027, 0.038] {
        for y in [0.0064, -0.0052] {
            let d = (s.p - vec2(x, y - 0.075 * x)).length();
            c.colour *= 1.0 - 0.80 * smooth(0.0011, 0.0006, d);
        }
    }
    let loose =
        smooth(0.060, 0.090, s.p.x) * smooth(0.180, 0.130, s.p.x) * smooth(0.55, 0.25, s.up);
    let fold = ((s.p.x + 0.5 * s.p.y) * 1500.0 + 5.0 * mid).sin();
    c.lift += 0.00028 * loose * fold;
    c.colour *= 1.0 - 0.22 * loose * smooth(0.0, -0.9, fold);
    // The dark round the gill hole.
    let hole = ((s.p - vec2(0.1430, 0.0)) * vec2(1.0, 0.75)).length();
    c = c.over(
        slime(vec3(0.020, 0.016, 0.008)),
        0.85 * smooth(0.0062, 0.0022, hole),
    );
    c.colour *= 1.0 + 0.14 * fine;
    c
}
