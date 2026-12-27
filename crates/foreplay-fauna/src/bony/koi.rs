//! The carp of rivers and ponds, and two of the koi that were bred from it in
//! Japan: one white with red and black, one all gold. They share one body.
//!
//! Outline, eye and fins are the mean of two wild carp photographed from the
//! side. Checked against carp that were measured: head 24 to 28 % of the length
//! without tail fin, 17 % wide (doi 10.21608/ejabf.2025.419824), eye 3.6 %,
//! dorsal fin from the middle on, 36 scales along the side with 6 rows above
//! that line and 6 below, 36 or 37 bones in the spine, rays of the fins III 19,
//! III 6, I 16 and II 8 (43 carp of Lake Mogan; FishBase). Barbels: 1/26 of
//! that length at the corners of the mouth and 1/62 on the lip before them.

use super::{
    Coat, Dress, Eye, Film, Fin, Flap, Inside, Mouth, Plan, Scales, Seat, Skull, Spot, Teeth,
    flecks, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::noise;
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

/// White with patches of red, and black over both.
pub static KOI: Plan = Plan {
    name: "koi",
    long: 480.0,
    fins: &fins(|u, v, ray| pale(Vec3::new(0.80, 0.77, 0.72), u, v, ray)),
    dress: Dress {
        unlike: true,
        flaps: &barbels(vec3(0.74, 0.58, 0.50)),
        ..DRESS
    },
    paint: patched,
    wide: PLUMP,
    ..BODY
};

/// All of one metal, as if gilt.
pub static GOLD: Plan = Plan {
    name: "goldkoi",
    long: 480.0,
    fins: &fins(|u, v, ray| pale(Vec3::new(0.84, 0.74, 0.54), u, v, ray)),
    dress: Dress {
        flaps: &barbels(vec3(0.75, 0.46, 0.09)),
        ..DRESS
    },
    paint: gilt,
    wide: PLUMP,
    ..BODY
};

/// The wild one.
pub static CARP: Plan = Plan {
    name: "carp",
    fins: &[
        Fin {
            dye: |u, v, ray| rusty(0.05, u, v, ray),
            ..DORSAL
        },
        Fin {
            dye: |u, v, ray| rusty(0.85, u, v, ray),
            ..ANAL
        },
        Fin {
            dye: |u, v, ray| rusty(0.35 + 0.60 * smooth(0.35, 0.75, u), u, v, ray),
            ..TAIL
        },
        Fin {
            dye: |u, v, ray| rusty(0.70, u, v, ray),
            ..PELVIC
        },
        Fin {
            dye: |u, v, ray| rusty(0.55, u, v, ray),
            ..BREAST
        },
    ],
    dress: Dress {
        flaps: &barbels(vec3(0.62, 0.30, 0.11)),
        ..DRESS
    },
    paint: brass,
    ..BODY
};

/// Koi are fed: broader in the snout, the nape and the trunk than a wild one.
/// Judged by one photographed from above, whose widest place is a fifth of its
/// length; not measured on a row of them.
const PLUMP: &crate::garibaldi::Line = &[
    [0.0, 0.0],
    [0.004, 0.022],
    [0.015, 0.038],
    [0.050, 0.057],
    [0.100, 0.074],
    [0.150, 0.087],
    [0.220, 0.097],
    [0.350, 0.108],
    [0.450, 0.108],
    [0.550, 0.100],
    [0.700, 0.076],
    [0.800, 0.054],
    [0.900, 0.033],
    [0.960, 0.019],
    [1.000, 0.010],
    [1.030, 0.001],
];

const BODY: Plan = Plan {
    name: "",
    long: 400.0,
    back: &[
        [0.0, 0.0],
        [0.004, 0.013],
        [0.014, 0.027],
        [0.030, 0.039],
        [0.050, 0.052],
        [0.075, 0.070],
        [0.100, 0.088],
        [0.150, 0.124],
        [0.200, 0.158],
        [0.250, 0.185],
        [0.300, 0.203],
        [0.350, 0.212],
        [0.400, 0.216],
        [0.470, 0.215],
        [0.550, 0.206],
        [0.650, 0.181],
        [0.750, 0.143],
        [0.820, 0.110],
        [0.900, 0.079],
        [0.950, 0.069],
        [1.000, 0.067],
        [1.030, 0.069],
    ],
    belly: &[
        [0.0, -0.006],
        [0.006, -0.019],
        [0.020, -0.029],
        [0.050, -0.038],
        [0.100, -0.047],
        [0.150, -0.060],
        [0.200, -0.074],
        [0.250, -0.086],
        [0.300, -0.095],
        [0.400, -0.104],
        [0.550, -0.105],
        [0.700, -0.099],
        [0.760, -0.089],
        [0.820, -0.072],
        [0.880, -0.061],
        [0.930, -0.060],
        [0.970, -0.063],
        [1.000, -0.067],
        [1.030, -0.069],
    ],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.018],
        [0.015, 0.031],
        [0.050, 0.047],
        [0.100, 0.064],
        [0.150, 0.077],
        [0.220, 0.086],
        [0.350, 0.094],
        [0.450, 0.094],
        [0.550, 0.088],
        [0.700, 0.067],
        [0.800, 0.047],
        [0.900, 0.029],
        [0.960, 0.017],
        [1.000, 0.009],
        [1.030, 0.001],
    ],
    full: 0.88,
    mouth: Mouth {
        cleft: &[
            [0.002, -0.009],
            [0.012, -0.0145],
            [0.026, -0.0215],
            [0.041, -0.0290],
        ],
        gape: 0.05,
        lip: 0.0085,
        tip: 0.001,
        strap: &[[0.020, -0.006], [0.034, -0.016], [0.044, -0.027]],
        strap_wide: 0.0070,
        teeth: Teeth::None,
    },
    cover: &[
        [0.205, 0.084],
        [0.232, 0.066],
        [0.249, 0.036],
        [0.250, 0.000],
        [0.236, -0.034],
        [0.208, -0.058],
        [0.170, -0.062],
    ],
    ridge: &[
        [0.176, 0.055],
        [0.181, 0.026],
        [0.177, -0.002],
        [0.161, -0.027],
        [0.132, -0.043],
    ],
    crisp: 0.85,
    eye: Eye {
        kind: AnimalEye::Carp,
        at: vec2(0.093, 0.043),
        open: 0.0180,
        bulge: 0.14,
    },
    nostrils: &[[0.063, 0.038, 0.0052], [0.071, 0.042, 0.0038]],
    side: &[
        [0.252, 0.050],
        [0.350, 0.036],
        [0.500, 0.024],
        [0.700, 0.011],
        [0.850, 0.004],
        [1.000, 0.000],
    ],
    scales: Scales {
        high: 0.0355,
        long: 0.67,
        rise: 0.050,
        jitter: 0.035,
        cheek: 0.0,
    },
    keel: [0.0; 3],
    fins: &[],
    dress: DRESS,
    finlets: None,
    paint: brass,
    inside: Inside {
        trunk: 21,
        tail: 16,
        spine: &[],
        flesh: vec3(0.60, 0.36, 0.30),
        red: 0.022,
        warm: false,
        // It has no stomach: the gut begins at the gullet, and is long.
        fingers: 0,
        throat: 3,
        loops: 3,
        stomach: false,
        gas: 0.38,
        waist: 0.42,
    },
    stroke: Stroke {
        fast: 1.9,
        slow: 0.25,
        rate: 2.6,
        sweep: 0.85,
        lag: 0.95,
        row: 0.45,
        turn: 2.4,
        rises: false,
    },
};

const DRESS: Dress = Dress {
    skull: Some(&SKULL),
    ..super::BARE
};

static SKULL: Skull = Skull {
    lips: [0.0088, 0.0080],
    plate: &[
        [0.022, -0.0060, 0.0045],
        [0.033, -0.0145, 0.0060],
        [0.043, -0.0255, 0.0055],
    ],
    ring: (1.13, vec3(0.34, 0.25, 0.14)),
    spines: &[],
    edges: [1.0, 0.7],
    soft: 1.0,
    rays: 0.7,
};

/// A long one at each corner of its mouth, a short one on the lip before it.
const fn barbels(colour: Vec3) -> [Flap; 2] {
    [
        Flap {
            at: [0.044, -0.026],
            way: [0.25, -1.0, 0.55],
            long: 0.038,
            thick: 0.0030,
            colour,
        },
        Flap {
            at: [0.022, -0.010],
            way: [0.15, -1.0, 0.75],
            long: 0.017,
            thick: 0.0019,
            colour,
        },
    ]
}

const fn fins(dye: fn(f32, f32, f32) -> Film) -> [Fin; 5] {
    [
        Fin { dye, ..DORSAL },
        Fin { dye, ..ANAL },
        Fin { dye, ..TAIL },
        Fin { dye, ..PELVIC },
        Fin { dye, ..BREAST },
    ]
}

const DORSAL: Fin = Fin {
    seat: Seat::Back(0.468, 0.822),
    rim: &[
        [0.534, 0.280],
        [0.556, 0.292],
        [0.580, 0.284],
        [0.615, 0.268],
        [0.660, 0.244],
        [0.720, 0.217],
        [0.790, 0.184],
        [0.850, 0.152],
        [0.876, 0.126],
        [0.872, 0.108],
    ],
    rays: 22.0,
    spines: 1.0,
    cut: 0.0,
    bow: 0.08,
    wave: vec2(0.010, 5.0),
    dye: |u, v, ray| pale(Vec3::ONE, u, v, ray),
};

const ANAL: Fin = Fin {
    seat: Seat::Belly(0.756, 0.832),
    rim: &[
        [0.812, -0.184],
        [0.834, -0.194],
        [0.858, -0.182],
        [0.880, -0.152],
        [0.892, -0.118],
        [0.888, -0.090],
    ],
    rays: 9.0,
    ..DORSAL
};

const TAIL: Fin = Fin {
    seat: Seat::Tail,
    rim: &[
        [1.196, 0.172],
        [1.224, 0.158],
        [1.222, 0.116],
        [1.186, 0.056],
        [1.136, 0.000],
        [1.186, -0.056],
        [1.222, -0.116],
        [1.224, -0.158],
        [1.196, -0.172],
    ],
    rays: 19.0,
    spines: 0.0,
    bow: 0.05,
    wave: vec2(0.012, 4.0),
    ..DORSAL
};

const PELVIC: Fin = Fin {
    seat: Seat::Pelvic(0.462, 0.510, 0.50),
    rim: &[
        [0.545, -0.206],
        [0.570, -0.219],
        [0.600, -0.208],
        [0.618, -0.178],
        [0.614, -0.145],
    ],
    rays: 9.0,
    spines: 0.0,
    wave: vec2(0.006, 4.0),
    ..DORSAL
};

const BREAST: Fin = Fin {
    seat: Seat::Breast {
        at: vec2(0.246, -0.052),
        base: 0.040,
        off: 0.70,
        hang: 0.38,
        twist: 0.95,
    },
    rim: &[
        [0.180, 0.004],
        [0.196, -0.016],
        [0.192, -0.046],
        [0.170, -0.072],
        [0.132, -0.086],
        [0.080, -0.078],
    ],
    rays: 17.0,
    spines: 0.0,
    wave: vec2(0.006, 5.0),
    ..DORSAL
};

/// Milky skin between pale rays, clearer towards the rim.
fn pale(base: Vec3, u: f32, v: f32, ray: f32) -> Film {
    let cloud = soft_noise(vec2(u * 6.0, v * 3.0));
    Film {
        colour: base * (0.88 + 0.14 * ray + 0.05 * cloud),
        clear: (0.18 + 0.42 * smooth(0.15, 0.95, v)) * (1.0 - 0.65 * ray),
    }
}

/// Slate grey that turns to rust red by its share of `red`.
fn rusty(red: f32, u: f32, v: f32, ray: f32) -> Film {
    let cloud = soft_noise(vec2(u * 5.0, v * 3.0 + 9.0));
    let slate = vec3(0.085, 0.070, 0.042);
    let rust = vec3(0.46, 0.155, 0.022).lerp(vec3(0.50, 0.27, 0.060), smooth(0.6, 0.1, v));
    let on = (red + 0.18 * cloud).clamp(0.0, 1.0);
    Film {
        colour: slate.lerp(rust, on) * (1.10 - 0.42 * ray),
        clear: 0.50 * (1.0 - 0.7 * ray),
    }
}

/// Where a place lies with the skin unrolled from the ridge of the back, the
/// left flank above nought.
fn unrolled(s: &Spot) -> Vec2 {
    vec2(s.p.x, s.side * 0.36 * (1.0 - s.up))
}

/// How deep in one of these patches a place is: middle, half length, half
/// width and lean of each. Above nought it is within.
fn within(p: Vec2, all: &[[f32; 5]], torn: f32) -> f32 {
    let warp = vec2(soft_noise(p * 11.0), soft_noise(p * 11.0 + 31.0)) * 0.030
        + vec2(soft_noise(p * 34.0 + 5.0), soft_noise(p * 34.0 + 77.0)) * 0.009;
    let p = p + warp * torn;
    let deep = |b: &[f32; 5]| {
        let q = Vec2::from_angle(-b[4]).rotate(p - vec2(b[0], b[1]));
        (1.0 - (q / vec2(b[2], b[3])).length()) * b[2].min(b[3])
    };
    all.iter().map(deep).fold(f32::MIN, f32::max)
}

/// On its scales: the shade of the hem, and that of the pocket where the next
/// ones begin.
fn hems(s: &Spot) -> (f32, f32) {
    let body = smooth(0.0, 0.008, s.cover);
    let grain = 0.05 * noise(s.p * 300.0);
    let hem = body * smooth(0.80, 0.97, s.edge + grain);
    let pocket = body * smooth(0.50, 0.95, s.edge + grain) * smooth(0.14, 0.40, s.on.y.abs());
    (hem, pocket)
}

fn patched(s: &Spot) -> Coat {
    let p = s.p;
    let flat = unrolled(s);
    let fine = soft_noise(p * 70.0);
    let body = smooth(0.0, 0.006, s.cover);
    let (hem, pocket) = hems(s);
    // Snow white; the flesh shines through on lips, gill cover and belly.
    let blush = (0.35 * smooth(0.060, 0.010, p.x))
        .max(0.20 * smooth(-0.05, 0.0, s.cover) * (1.0 - body))
        .max(0.10 * smooth(0.25, 0.05, s.up));
    let white = vec3(0.84, 0.785, 0.70).lerp(vec3(0.74, 0.46, 0.38), blush);
    let mut c = Coat {
        colour: white * (1.0 + 0.04 * fine),
        silver: 0.16,
        play: 0.25,
        rough: 0.24,
        lift: 0.0,
    };
    c.colour *= 1.0 - (0.16 * hem + 0.10 * pocket) * smooth(0.10, 0.35, s.up);
    // Red in steps down the back, one on the head. Its edge follows whole
    // scales where it ends behind, and runs out under them in front.
    let torn = 0.008 * body * (s.own - 0.5);
    let red = within(
        flat,
        &[
            [0.135, 0.004, 0.066, 0.068, 0.0],
            [0.315, 0.040, 0.085, 0.125, 0.3],
            [0.385, -0.070, 0.095, 0.095, -0.4],
            [0.585, 0.030, 0.090, 0.130, -0.2],
            [0.660, -0.055, 0.060, 0.080, 0.5],
            [0.865, 0.010, 0.062, 0.090, 0.0],
        ],
        1.0,
    ) + torn;
    let on = smooth(-0.0012, 0.0016, red);
    let deep = smooth(0.0, 0.030, red);
    let hi = vec3(0.74, 0.130, 0.030).lerp(vec3(0.60, 0.050, 0.012), deep);
    let shade = 1.0 + 0.10 * fine + body * (0.14 * (s.own - 0.5) - 0.30 * hem - 0.12 * pocket);
    c = c.over(
        Coat {
            colour: hi * shade,
            silver: 0.10,
            play: 0.05,
            rough: 0.24,
            lift: 0.0,
        },
        on,
    );
    // Black like lacquer in a few smaller ones; round them a blue breath
    // where it lies deeper in the skin.
    let ink = within(
        flat,
        &[
            [0.262, -0.050, 0.030, 0.040, 0.4],
            [0.470, 0.060, 0.034, 0.042, -0.5],
            [0.500, -0.020, 0.022, 0.020, 0.0],
            [0.555, -0.120, 0.030, 0.034, 0.3],
            [0.745, 0.045, 0.034, 0.034, 0.2],
            [0.780, -0.070, 0.022, 0.026, 0.0],
        ],
        1.0,
    ) + 1.3 * torn;
    c = c.over(
        Coat {
            silver: 0.10,
            ..Coat::dull(vec3(0.20, 0.23, 0.28))
        },
        0.45 * smooth(-0.012, 0.0, ink) * (1.0 - on),
    );
    c.over(
        Coat {
            colour: vec3(0.012, 0.013, 0.017) * (1.0 + 0.8 * hem),
            silver: 0.04,
            play: 0.0,
            rough: 0.20,
            lift: 0.0,
        },
        smooth(-0.001, 0.0015, ink),
    )
}

fn gilt(s: &Spot) -> Coat {
    let p = s.p;
    let fine = soft_noise(p * 60.0);
    let cloud = soft_noise(p * 12.0);
    let body = smooth(0.0, 0.006, s.cover);
    let (hem, pocket) = hems(s);
    // Yellow above, paler below, with a net of light hems over it.
    let mut c = Coat {
        colour: vec3(0.92, 0.345, 0.018).lerp(vec3(0.88, 0.58, 0.22), smooth(0.40, 0.10, s.up))
            * (1.0 + 0.05 * fine + 0.05 * cloud),
        silver: 0.42,
        play: 0.05,
        rough: 0.32,
        lift: 0.0,
    };
    // Its head is smoother and of a deeper yellow.
    c.colour = c
        .colour
        .lerp(vec3(0.88, 0.310, 0.010), 0.75 * (1.0 - body) * smooth(0.2, 0.5, s.up));
    c.silver -= 0.22 * (1.0 - body);
    // Each scale is orange towards its end, with a thin pale hem.
    let warm = body * smooth(0.50, 0.84, s.edge) * (1.0 - hem);
    c.colour = c.colour.lerp(vec3(0.80, 0.230, 0.010), 0.42 * warm);
    c.colour *= 1.0 + body * 0.12 * (s.own - 0.5) - 0.12 * pocket * (1.0 - hem);
    c.colour = c.colour.lerp(vec3(0.95, 0.72, 0.40), 0.75 * hem);
    c
}

fn brass(s: &Spot) -> Coat {
    let p = s.p;
    let fine = soft_noise(p * 60.0);
    let cloud = soft_noise(p * 10.0);
    let body = smooth(0.0, 0.006, s.cover);
    let (hem, pocket) = hems(s);
    let high = s.up + 0.03 * cloud + 0.012 * fine;
    let mut c = Coat {
        colour: vec3(0.34, 0.262, 0.138),
        silver: 0.42,
        play: 0.20,
        rough: 0.32,
        lift: 0.0,
    };
    c = c.over(
        Coat {
            colour: vec3(0.130, 0.108, 0.054),
            silver: 0.34,
            play: 0.30,
            rough: 0.33,
            lift: 0.0,
        },
        smooth(0.45, 0.92, high),
    );
    c = c.over(
        Coat {
            silver: 0.16,
            ..Coat::dull(vec3(0.66, 0.52, 0.30))
        },
        smooth(0.26, 0.08, high),
    );
    // Rows of dark marks: black gathers in the pockets between scales, and a
    // thin line of it runs along every hem.
    let dark = smooth(0.12, 0.45, high);
    c.colour *= 1.0 + body * (0.16 * (s.own - 0.5)) + 0.10 * fine;
    let black = (0.72 * hem + 0.92 * pocket * (1.0 - hem)) * dark;
    c.colour *= 1.0 - black;
    c.silver *= 1.0 - 0.7 * black;
    // The head is one smooth bronze, dark above, brassy on the cheek.
    let head = 1.0 - body;
    if head > 0.0 {
        let mut h = Coat {
            colour: vec3(0.31, 0.232, 0.115) * (1.0 + 0.16 * cloud + 0.12 * fine),
            silver: 0.40,
            play: 0.25,
            rough: 0.28,
            lift: 0.0,
        };
        h = h.over(
            Coat {
                silver: 0.12,
                ..Coat::dull(vec3(0.090, 0.075, 0.036) * (1.0 + 0.25 * fine))
            },
            smooth(0.50, 0.84, high),
        );
        h = h.over(Coat::dull(vec3(0.62, 0.47, 0.28)), smooth(0.24, 0.06, high));
        let lips = smooth(0.050, 0.025, p.x) * smooth(0.012, -0.004, p.y);
        h = h.over(Coat::dull(vec3(0.60, 0.27, 0.095)), 0.8 * lips);
        let (d, own) = flecks(p * 330.0, 0.9);
        h.colour *= 1.0 - 0.30 * smooth(0.36, 0.18, d) * smooth(0.5, 0.8, own);
        c = c.over(h, head);
    }
    c
}
