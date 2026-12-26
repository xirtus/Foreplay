//! Four more of the Sea of Cortez and the coast north of it: the Cortez
//! angelfish, the Cortez rainbow wrasse, the leopard grouper and the blue
//! rockfish.

use super::photo::Photo;
use super::{
    BARE, Coat, Dress, Eye, Film, Fin, Flap, Inside, Mouth, PERCH, Plan, ROWER, SOFT, Scales, Seat,
    Skull, Spot, Teeth, flecks, grains, past, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::noise;
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::TAU;

fn hue(colour: Vec3) -> Coat {
    Coat {
        silver: 0.10,
        play: 0.15,
        rough: 0.37,
        ..Coat::dull(colour)
    }
}

/// Skin between rays that is thinner than they are.
fn web(colour: Vec3, clear: f32, ray: f32) -> Film {
    Film {
        colour: colour * (0.80 + 0.32 * ray),
        clear: clear * (1.0 - 0.75 * ray),
    }
}

/// Lines that wander side by side and join here and there, from 0 between
/// them to 1; `t` counts them.
fn worms(t: f32, p: Vec2) -> f32 {
    let t = t + 0.55 * noise(p) + 0.25 * noise(p * 2.3 + 5.1);
    smooth(0.25, 0.85, (t * TAU).cos() + 0.45 * noise(p * 3.1 + 11.0))
}

const ANGEL: Photo = Photo {
    x: -0.002,
    y: -0.012,
    k: 0.998,
};

/// The Cortez angelfish.
pub static CORTEZ_ANGEL: Plan = Plan {
    name: "cortezangel",
    long: 300.0,
    back: line![ANGEL; [-0.002, -0.008], [0.002, 0.010], [0.015, 0.034], [0.050, 0.092], [0.100, 0.168], [0.150, 0.244],
        [0.200, 0.306], [0.300, 0.380], [0.400, 0.426], [0.500, 0.446], [0.620, 0.438], [0.750, 0.380],
        [0.850, 0.278], [0.920, 0.160], [0.965, 0.068], [1.000, 0.046], [1.040, 0.048]],
    belly: line![ANGEL; [-0.002, -0.016], [0.004, -0.032], [0.030, -0.066], [0.060, -0.096], [0.100, -0.138],
        [0.150, -0.182], [0.200, -0.218], [0.300, -0.264], [0.400, -0.286], [0.500, -0.288], [0.600, -0.278],
        [0.700, -0.256], [0.800, -0.220], [0.900, -0.165], [0.965, -0.112], [1.000, -0.098], [1.040, -0.100]],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.011],
        [0.02, 0.021],
        [0.06, 0.034],
        [0.12, 0.049],
        [0.22, 0.068],
        [0.34, 0.077],
        [0.48, 0.072],
        [0.62, 0.057],
        [0.76, 0.037],
        [0.88, 0.022],
        [0.96, 0.014],
        [1.0, 0.007],
        [1.03, 0.001],
    ],
    full: 0.82,
    mouth: Mouth {
        cleft: line![ANGEL; [-0.001, -0.012], [0.018, -0.014], [0.036, -0.019], [0.050, -0.025]],
        gape: 0.08,
        lip: 0.0105,
        tip: 0.001,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(30, 0.0030),
    },
    cover: line![ANGEL; [0.290, 0.105], [0.314, 0.065], [0.327, 0.015], [0.322, -0.030], [0.300, -0.070],
        [0.262, -0.115], [0.205, -0.150]],
    ridge: line![ANGEL; [0.250, 0.085], [0.254, 0.030], [0.244, -0.040], [0.224, -0.105], [0.150, -0.132]],
    crisp: 0.65,
    eye: Eye {
        kind: AnimalEye::ReefDark,
        at: ANGEL.at(0.168, 0.080),
        open: 0.0310,
        bulge: 0.14,
    },
    nostrils: &[[0.086, 0.088, 0.0030], [0.098, 0.096, 0.0024]],
    side: line![ANGEL; [0.320, 0.110], [0.420, 0.255], [0.550, 0.330], [0.700, 0.300], [0.850, 0.170], [0.945, 0.030],
        [1.000, -0.024]],
    scales: Scales {
        high: 0.0190,
        long: 0.72,
        rise: 0.045,
        jitter: 0.040,
        cheek: 0.5,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.285, 0.985),
            rim: line![ANGEL; [0.300, 0.415], [0.370, 0.470], [0.450, 0.515], [0.540, 0.548], [0.640, 0.568],
                [0.760, 0.572], [0.880, 0.562], [1.000, 0.542], [1.130, 0.526], [1.075, 0.470], [1.038, 0.390],
                [1.030, 0.260], [1.015, 0.120]],
            rays: 34.0,
            spines: 11.0,
            cut: 0.03,
            bow: 0.03,
            dye: |u, v, ray| laced(u, v, ray, true),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.560, 0.985),
            rim: line![ANGEL; [0.590, -0.300], [0.690, -0.330], [0.800, -0.365], [0.910, -0.392], [1.005, -0.398],
                [1.038, -0.350], [1.036, -0.260], [1.022, -0.150]],
            rays: 22.0,
            spines: 3.0,
            cut: 0.02,
            bow: 0.03,
            dye: |u, v, ray| laced(u, v, ray, false),
            ..SOFT
        },
        Fin {
            rim: line![ANGEL; [1.275, 0.120], [1.300, 0.085], [1.312, 0.020], [1.310, -0.045], [1.290, -0.110], [1.255, -0.175],
                [1.225, -0.205]],
            rays: 17.0,
            bow: 0.04,
            dye: |u, v, ray| {
                // Pale, sown with dusky grains between the rays.
                let q = vec2(u * 17.0, v * 15.0);
                let (d, own) = flecks(q, 0.7);
                let mote = smooth(0.46, 0.22, d + 0.10 * own) * smooth(1.02, 0.70, v);
                let pale = vec3(0.50, 0.50, 0.36);
                let c = pale.lerp(vec3(0.10, 0.095, 0.080), 0.80 * mote);
                web(
                    c.lerp(vec3(0.62, 0.64, 0.46), smooth(0.92, 0.98, v)),
                    0.30,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.310, 0.360, 0.36),
            rim: line![ANGEL; [0.525, -0.455], [0.492, -0.425], [0.458, -0.385], [0.428, -0.350], [0.398, -0.322]],
            rays: 6.0,
            spines: 1.0,
            cut: 0.02,
            dye: |_, v, ray| {
                web(
                    vec3(0.30, 0.21, 0.018).lerp(vec3(0.020, 0.022, 0.022), smooth(0.0, 0.4, v)),
                    0.12,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: ANGEL.at(0.338, -0.070),
                base: 0.054,
                off: 0.62,
                hang: 0.22,
                twist: 0.40,
            },
            rim: &[
                [0.208, 0.055],
                [0.226, 0.024],
                [0.222, -0.024],
                [0.196, -0.074],
                [0.150, -0.112],
                [0.092, -0.124],
                [0.040, -0.110],
            ],
            rays: 18.0,
            dye: |_, v, ray| {
                web(
                    vec3(0.46, 0.31, 0.018).lerp(vec3(0.070, 0.062, 0.034), smooth(0.05, 0.45, v)),
                    0.55 * smooth(0.0, 0.5, v),
                    ray,
                )
            },
            ..SOFT
        },
    ],
    dress: Dress {
        // The spine at the corner of the cheek that all angelfishes bear.
        flaps: &[Flap {
            at: [0.212, -0.112],
            way: [1.0, -0.04, 0.16],
            long: 0.062,
            thick: 0.0062,
            colour: vec3(0.115, 0.150, 0.190),
        }],
        ..BARE
    },
    finlets: None,
    paint: cortez_angel,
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

/// Dark, laced with fine lines of sea green; a hem of bright blue above.
fn laced(u: f32, v: f32, ray: f32, above: bool) -> Film {
    let k = worms(
        v * 21.0 + 12.0 * u,
        vec2(u * 40.0, v * 11.0 + if above { 0.0 } else { 40.0 }),
    );
    let ground = vec3(0.026, 0.028, 0.020);
    let line = vec3(0.150, 0.330, 0.245).lerp(vec3(0.33, 0.35, 0.25), smooth(0.45, 0.1, u));
    let mut c = ground.lerp(line, 0.85 * k);
    if above {
        let on = smooth(0.74, 0.66, u);
        c = c.lerp(vec3(0.155, 0.085, 0.030), 0.85 * on * smooth(0.83, 0.92, v));
        c = c.lerp(vec3(0.006, 0.42, 0.90), on * smooth(0.950, 0.972, v));
    } else {
        c = c.lerp(vec3(0.010, 0.12, 0.30), 0.8 * smooth(0.955, 0.98, v));
    }
    Film {
        colour: c * (0.92 + 0.12 * ray),
        clear: 0.06 * (1.0 - ray),
    }
}

fn cortez_angel(s: &Spot) -> Coat {
    let p = ANGEL.back(s.p);
    let cloud = soft_noise(s.p * 9.0);
    let rag = 0.010 * soft_noise(s.p * 45.0);
    let night = vec3(0.022, 0.022, 0.017);
    // How far behind the dark bar that leans back as it climbs.
    let bar = past(
        &[
            [0.530, 0.44],
            [0.496, 0.340],
            [0.462, 0.220],
            [0.446, 0.100],
            [0.446, 0.000],
            [0.466, -0.090],
            [0.520, -0.200],
            [0.556, -0.30],
        ],
        p,
    ) + rag;
    // Fine upright lines wander over the flank from back to belly.
    let aft = smooth(0.18, 0.40, bar + 0.35 * (p.y - 0.10).abs())
        * smooth(0.02, 0.12, (p.y + 0.02).abs());
    // They follow the bar and spread behind it, joining here and there.
    let line = worms(
        bar * 104.0 + 0.3 * (s.own - 0.5),
        vec2(p.x * 76.0, p.y * 30.0),
    );
    let mid = smooth(0.09, 0.19, bar) * smooth(0.46, 0.26, bar);
    let cream = vec3(0.34, 0.335, 0.215);
    let sea = vec3(0.155, 0.330, 0.245);
    let ground = night.lerp(vec3(0.115, 0.110, 0.088), 0.75 * mid);
    let mut c = hue(ground * (1.0 + 0.2 * cloud));
    let strong = 0.18 + 0.82 * smooth(0.045, 0.10, bar);
    c = c.over(
        hue(cream.lerp(sea, aft) * (0.8 + 0.5 * s.own)),
        strong * line,
    );
    // The yellow bar, of broken strokes, and thin gold in the dark before it.
    let gold = vec3(0.70, 0.490, 0.022);
    // Whole in its middle, with dark islands towards its ragged edges.
    let from = (bar + 0.004).abs();
    let isle = worms(bar * 62.0 + 0.2, vec2(p.x * 60.0, p.y * 58.0))
        * smooth(-0.75, -0.25, noise(vec2(p.x * 95.0, p.y * 62.0)));
    let stroke = isle;
    c = c.over(
        hue(gold * (0.85 + 0.4 * s.own)),
        0.95 * smooth(0.040, 0.030, from + 1.4 * rag) * stroke,
    );
    let fore = smooth(-0.035, -0.060, bar);
    c = c.over(hue(night.lerp(vec3(0.42, 0.29, 0.030), 0.55 * line)), fore);
    // Yellow nape, whole in front and breaking up into the dark behind.
    let nape = past(
        &[
            [0.390, 0.44],
            [0.352, 0.330],
            [0.338, 0.200],
            [0.335, 0.090],
            [0.330, -0.060],
        ],
        p,
    );
    let up = smooth(0.040, 0.085, p.y);
    let solid = smooth(0.000, -0.080, nape + 1.5 * rag);
    let yellow = hue(vec3(0.62, 0.405, 0.014) * (1.0 + 0.12 * cloud));
    c = c.over(
        yellow,
        0.95 * up * solid.max(0.8 * line * smooth(0.045, 0.0, nape)),
    );
    // And its throat.
    let d = ((p - vec2(0.275, -0.170)) * vec2(0.80, 1.05)).length();
    c = c.over(
        yellow,
        0.95 * smooth(0.090, 0.060, d + rag).max(0.75 * line * smooth(0.125, 0.085, d)),
    );
    // The cover: lilac grey, yellow along its front.
    let head = smooth(0.004, -0.004, s.cover);
    let front = past(
        &[
            [0.262, 0.16],
            [0.264, 0.080],
            [0.256, 0.0],
            [0.236, -0.070],
            [0.215, -0.13],
        ],
        p,
    );
    let plate = head * smooth(-0.006, 0.004, front) * smooth(0.090, 0.070, p.y);
    let mut lilac = hue(vec3(0.30, 0.275, 0.150) * (1.0 + 0.10 * cloud));
    lilac = lilac.over(yellow, 0.9 * smooth(0.060, 0.030, front + rag));
    c = c.over(lilac, plate * smooth(-0.125, -0.108, p.y));
    c = c.over(
        hue(vec3(0.012, 0.012, 0.014)),
        0.9 * smooth(0.0085, 0.0045, s.cover.abs())
            * smooth(-0.08, -0.03, p.y)
            * smooth(0.10, 0.07, p.y),
    );
    // The face: slate green under a net of dark lines.
    let face = smooth(0.004, -0.008, front + 0.3 * rag)
        * smooth(0.0, -0.02, nape + 0.05)
        * smooth(-0.128, -0.120, p.y.max(-0.22 + p.x * 0.6 + 0.0))
        * smooth(
            0.030,
            -0.030,
            p.y - 0.265 + 0.9 * (p.x - 0.17).max(0.0) + 1.5 * rag,
        );
    let cell = smooth(0.34, 0.52, s.on.y.abs()).max(smooth(0.74, 0.92, s.edge));
    let mut slate = hue(vec3(0.040, 0.066, 0.064) * (1.0 + 0.25 * cloud));
    slate.colour *= 1.0 - 0.45 * cell * smooth(0.05, 0.12, p.x);
    slate = slate.over(
        hue(vec3(0.105, 0.135, 0.165)),
        0.85 * smooth(0.075, 0.020, p.x + 0.3 * p.y.abs() + rag),
    );
    c = c.over(slate, face);
    c.colour *= 1.0 + 0.10 * (s.own - 0.5);
    c
}

const WRASSE: Photo = Photo {
    x: 0.0,
    y: 0.006,
    k: 1.0,
};

/// A grown male of the Cortez rainbow wrasse.
pub static CORTEZ_RAINBOW: Plan = Plan {
    name: "cortezrainbow",
    long: 110.0,
    back: line![WRASSE; [0.000, 0.012], [0.004, 0.022], [0.020, 0.037], [0.050, 0.068], [0.100, 0.103], [0.150, 0.125],
        [0.200, 0.143], [0.250, 0.156], [0.300, 0.165], [0.400, 0.173], [0.500, 0.171], [0.600, 0.162], [0.700, 0.142],
        [0.800, 0.108], [0.870, 0.080], [0.930, 0.064], [1.000, 0.062], [1.050, 0.064]],
    belly: line![WRASSE; [0.000, 0.000], [0.005, -0.016], [0.030, -0.040], [0.080, -0.062], [0.150, -0.082],
        [0.220, -0.097], [0.300, -0.107], [0.420, -0.110], [0.550, -0.104], [0.700, -0.094], [0.800, -0.086],
        [0.870, -0.080], [0.930, -0.078], [1.000, -0.082], [1.050, -0.086]],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.010],
        [0.02, 0.022],
        [0.05, 0.034],
        [0.10, 0.047],
        [0.18, 0.059],
        [0.30, 0.065],
        [0.45, 0.062],
        [0.60, 0.050],
        [0.76, 0.034],
        [0.88, 0.022],
        [0.96, 0.014],
        [1.0, 0.008],
        [1.03, 0.001],
    ],
    full: 0.84,
    mouth: Mouth {
        cleft: line![WRASSE; [0.001, 0.006], [0.016, 0.001], [0.034, -0.006], [0.050, -0.013]],
        gape: 0.05,
        lip: 0.0078,
        tip: 0.001,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Cones(8, 0.0060),
    },
    cover: line![WRASSE; [0.232, 0.096], [0.252, 0.062], [0.276, 0.030], [0.282, 0.004], [0.266, -0.036],
        [0.236, -0.070], [0.190, -0.094]],
    ridge: line![WRASSE; [0.166, 0.030], [0.180, 0.000], [0.174, -0.035], [0.146, -0.060], [0.110, -0.066]],
    crisp: 0.45,
    eye: Eye {
        kind: AnimalEye::Wrasse,
        at: WRASSE.at(0.108, 0.048),
        open: 0.0200,
        bulge: 0.24,
    },
    nostrils: &[[0.062, 0.050, 0.0016], [0.070, 0.055, 0.0013]],
    side: line![WRASSE; [0.262, 0.104], [0.340, 0.124], [0.500, 0.122], [0.660, 0.104], [0.770, 0.070], [0.840, 0.012],
        [1.000, -0.010]],
    scales: Scales {
        high: 0.0300,
        long: 0.78,
        rise: 0.030,
        jitter: 0.040,
        cheek: 0.0,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.270, 0.905),
            rim: line![WRASSE; [0.300, 0.193], [0.400, 0.206], [0.500, 0.205], [0.600, 0.198], [0.700, 0.182],
                [0.800, 0.150], [0.880, 0.116], [0.945, 0.090], [0.930, 0.072]],
            rays: 21.0,
            spines: 8.0,
            cut: 0.06,
            dye: |u, v, ray| {
                let c = vec3(0.34, 0.012, 0.085).lerp(
                    vec3(0.050, 0.022, 0.26),
                    smooth(0.48, 0.66, v).max(smooth(0.04, 0.0, u)),
                );
                web(
                    c.lerp(vec3(0.05, 0.36, 0.62), smooth(0.86, 0.95, v)),
                    0.22,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.550, 0.895),
            rim: line![WRASSE; [0.600, -0.134], [0.680, -0.142], [0.780, -0.134], [0.870, -0.122], [0.935, -0.106],
                [0.922, -0.088]],
            rays: 14.0,
            spines: 3.0,
            cut: 0.05,
            dye: |_, v, ray| {
                let c = vec3(0.32, 0.030, 0.36).lerp(vec3(0.17, 0.020, 0.40), smooth(0.3, 0.8, v));
                web(
                    c.lerp(vec3(0.05, 0.34, 0.80), smooth(0.80, 0.93, v)),
                    0.25,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            rim: line![WRASSE; [1.205, 0.122], [1.160, 0.082], [1.136, 0.040], [1.128, -0.008], [1.136, -0.056],
                [1.160, -0.098], [1.200, -0.142]],
            rays: 14.0,
            bow: 0.05,
            dye: |u, v, ray| {
                let edge = (2.0 * u - 1.0).abs();
                let c = vec3(0.014, 0.200, 0.70)
                    .lerp(vec3(0.045, 0.060, 0.52), smooth(0.60, 0.98, edge))
                    .lerp(vec3(0.016, 0.120, 0.62), smooth(0.55, 0.95, v));
                web(
                    c.lerp(vec3(0.42, 0.50, 0.62), smooth(0.945, 0.985, v)),
                    0.28,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.320, 0.345, 0.30),
            rim: line![WRASSE; [0.435, -0.168], [0.432, -0.158], [0.418, -0.146], [0.400, -0.137], [0.380, -0.130]],
            rays: 6.0,
            spines: 1.0,
            dye: |u, _, ray| {
                web(
                    vec3(0.040, 0.300, 0.62).lerp(vec3(0.34, 0.12, 0.46), smooth(0.1, 0.5, u)),
                    0.4,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: WRASSE.at(0.294, 0.000),
                base: 0.034,
                off: 0.55,
                hang: 0.05,
                twist: 0.45,
            },
            rim: &[
                [0.180, 0.068],
                [0.182, 0.038],
                [0.166, 0.004],
                [0.132, -0.024],
                [0.090, -0.040],
                [0.048, -0.038],
            ],
            rays: 15.0,
            dye: |u, v, ray| {
                // Clear yellow, then a broad blue band over the tips of the
                // first rays.
                let far = smooth(0.50, 0.60, v + 0.10 * (0.4 - u));
                let c = vec3(0.60, 0.52, 0.020)
                    .lerp(vec3(0.008, 0.075, 0.74), far)
                    .lerp(vec3(0.016, 0.014, 0.10), smooth(0.05, 0.0, u));
                web(
                    c.lerp(vec3(0.030, 0.026, 0.09), 0.7 * smooth(0.90, 0.97, v)),
                    0.62 - 0.45 * far,
                    ray,
                )
            },
            ..SOFT
        },
    ],
    dress: Dress {
        skull: Some(&CORTEZ_RAINBOW_SKULL),
        ..BARE
    },
    finlets: None,
    paint: cortez_rainbow,
    inside: Inside {
        trunk: 11,
        tail: 14,
        loops: 2,
        fingers: 0,
        stomach: false,
        throat: 6,
        flesh: vec3(0.70, 0.54, 0.48),
        ..PERCH
    },
    stroke: Stroke {
        rate: 4.6,
        fast: 2.4,
        ..ROWER
    },
};

static CORTEZ_RAINBOW_SKULL: Skull = Skull {
    lips: [0.0165, 0.0160],
    plate: &[],
    ring: (1.34, vec3(0.020, 0.035, 0.260)),
    spines: &[],
    edges: [1.0, 0.8],
    soft: 1.0,
    rays: 0.0,
};

fn cortez_rainbow(s: &Spot) -> Coat {
    let p = WRASSE.back(s.p);
    let cloud = soft_noise(s.p * 8.0);
    let rag = 0.012 * soft_noise(s.p * 40.0) + 0.008 * (s.own - 0.5);
    let fine = soft_noise(s.p * 90.0);
    // Wine red above, rose along the belly, violet towards the tail.
    let rose = vec3(0.43, 0.058, 0.205);
    let wine = vec3(0.235, 0.030, 0.125);
    let violet = vec3(0.30, 0.050, 0.42);
    let mut c = hue(rose.lerp(wine, smooth(0.35, 0.80, s.up + 0.08 * cloud)));
    c = c.over(
        hue(violet),
        0.75 * smooth(0.28, 0.08, s.up) * smooth(0.36, 0.55, p.x),
    );
    c = c.over(
        hue(vec3(0.115, 0.025, 0.32)),
        0.85 * smooth(0.78, 1.00, p.x + 0.4 * rag),
    );
    // An upright stroke of sky blue on each scale.
    let stroke = smooth(
        0.13,
        0.03,
        (s.on.x - 0.62 + 0.14 * fine + 0.24 * (s.own - 0.5)).abs(),
    ) * smooth(
        0.52,
        0.30,
        s.on.y.abs() + 0.24 * ((s.own * 13.0).fract() - 0.5),
    ) * smooth(0.01, 0.06, s.cover);
    let sky = vec3(0.25, 0.36, 0.52).lerp(vec3(0.020, 0.250, 0.62), smooth(0.45, 0.80, p.x));
    let there = smooth(0.96, 0.80, s.up) * smooth(0.02, 0.20, s.up);
    c = c.over(
        hue(sky),
        0.60 * stroke * there * (0.45 + 0.55 * (s.own * 5.0).fract()),
    );
    // Gold along the middle of the tail stem.
    c = c.over(
        hue(vec3(0.42, 0.40, 0.10)),
        0.25 * smooth(0.20, 0.06, (s.up - 0.50 + 0.10 * cloud).abs())
            * smooth(0.48, 0.66, p.x)
            * smooth(0.99, 0.90, p.x)
            * smooth(0.30, 0.55, s.on.x),
    );
    // The saddle, bright yellow, from the nape down behind the breast fin.
    let hind = [
        [0.375, 0.200],
        [0.388, 0.130],
        [0.398, 0.080],
        [0.384, 0.030],
        [0.386, -0.020],
        [0.352, -0.050],
        [0.300, -0.080],
        [0.225, -0.13],
    ];
    let saddle = smooth(0.006, -0.006, past(&hind, p) + rag) * smooth(-0.090, -0.060, p.y + rag);
    let green = smooth(-0.016, 0.004, past(&hind, p) + rag);
    c = c.over(
        hue(
            vec3(0.80, 0.68, 0.004).lerp(vec3(0.42, 0.56, 0.04), 0.7 * green)
                * (1.0 + 0.04 * cloud),
        ),
        0.98 * saddle,
    );
    // The head: mauve above, sea green below, blue at the lips.
    let nape = [
        [0.214, 0.180],
        [0.234, 0.130],
        [0.250, 0.104],
        [0.262, 0.070],
        [0.284, 0.030],
        [0.288, 0.0],
    ];
    let head = (smooth(0.004, -0.004, past(&nape, p) + 0.5 * rag) * smooth(0.0, 0.012, p.y))
        .max(smooth(0.0015, -0.0015, s.cover) * smooth(0.10, 0.08, p.y));
    let mauve = vec3(0.066, 0.026, 0.165) * (1.0 + 0.30 * cloud + 0.10 * fine);
    let crown = vec3(0.030, 0.105, 0.33);
    let mut h = hue(mauve.lerp(crown, 0.8 * smooth(0.62, 0.95, s.up + 0.10 * cloud)));
    let cheek = [
        [0.0, 0.026],
        [0.040, 0.030],
        [0.082, 0.032],
        [0.130, 0.030],
        [0.190, 0.030],
        [0.252, 0.030],
        [0.30, 0.024],
    ];
    let low = past(&cheek, p) + 0.5 * rag;
    let tab = smooth(
        0.034,
        0.028,
        (p - vec2(0.262, 0.052)).abs().max_element() + rag,
    );
    let sea = vec3(0.010, 0.060, 0.460).lerp(
        vec3(0.010, 0.032, 0.54),
        smooth(0.45, 0.15, s.up + 0.10 * cloud),
    );
    h = h.over(
        hue(sea * (1.0 + 0.08 * fine)),
        smooth(0.003, -0.003, low).max(tab),
    );
    h = h.over(
        hue(vec3(0.012, 0.050, 0.60)),
        0.9 * smooth(0.055, 0.025, p.x + 0.5 * p.y.abs() + rag),
    );
    let smudge = ((p - vec2(0.072, -0.030)) * vec2(1.0, 1.5)).length();
    h = h.over(
        hue(vec3(0.20, 0.110, 0.34)),
        0.7 * smooth(0.024, 0.012, smudge + rag),
    );
    c = c.over(h, head.clamp(0.0, 1.0));
    // A violet line round the edge of the cover.
    c = c.over(
        hue(vec3(0.055, 0.020, 0.22)),
        0.85 * smooth(0.0045, 0.0015, (past(&nape, p) + 0.3 * rag).abs()) * smooth(0.02, 0.05, p.y),
    );
    let hem = smooth(0.70, 0.98, s.edge) * smooth(0.0, 0.02, s.cover);
    c.colour *= 1.0 - 0.16 * hem * (1.0 - 0.7 * saddle);
    c.rough = 0.32;
    c
}

const GROUPER: Photo = Photo {
    x: 0.0,
    y: 0.004,
    k: 1.0,
};

/// The leopard grouper, in its spotted dress.
pub static LEOPARD_GROUPER: Plan = Plan {
    name: "leopardgrouper",
    long: 560.0,
    back: line![GROUPER; [0.000, 0.010], [0.006, 0.020], [0.025, 0.035], [0.060, 0.056], [0.100, 0.079], [0.160, 0.105],
        [0.220, 0.127], [0.300, 0.146], [0.400, 0.154], [0.500, 0.150], [0.600, 0.140], [0.700, 0.121], [0.800, 0.090],
        [0.880, 0.058], [0.940, 0.042], [1.000, 0.042], [1.050, 0.046]],
    belly: line![GROUPER; [0.000, 0.000], [0.006, -0.012], [0.030, -0.027], [0.080, -0.047], [0.150, -0.069],
        [0.220, -0.092], [0.300, -0.115], [0.400, -0.138], [0.500, -0.146], [0.600, -0.137], [0.700, -0.122],
        [0.800, -0.100], [0.880, -0.082], [0.940, -0.076], [1.000, -0.080], [1.050, -0.086]],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.012],
        [0.02, 0.025],
        [0.06, 0.040],
        [0.12, 0.056],
        [0.20, 0.071],
        [0.30, 0.081],
        [0.45, 0.080],
        [0.60, 0.064],
        [0.75, 0.043],
        [0.88, 0.025],
        [0.96, 0.015],
        [1.0, 0.007],
        [1.03, 0.001],
    ],
    full: 0.86,
    mouth: Mouth {
        cleft: line![GROUPER; [0.001, 0.005], [0.040, -0.010], [0.090, -0.031], [0.145, -0.056]],
        gape: 0.0,
        lip: 0.0062,
        tip: -0.003,
        strap: line![GROUPER; [0.058, -0.004], [0.100, -0.018], [0.140, -0.034], [0.176, -0.050]],
        strap_wide: 0.0125,
        teeth: Teeth::Cones(30, 0.0034),
    },
    cover: line![GROUPER; [0.305, 0.075], [0.342, 0.040], [0.372, 0.000], [0.356, -0.042], [0.316, -0.080],
        [0.262, -0.100], [0.210, -0.100]],
    ridge: line![GROUPER; [0.246, 0.050], [0.262, 0.005], [0.260, -0.040], [0.232, -0.070], [0.185, -0.084]],
    crisp: 0.75,
    eye: Eye {
        kind: AnimalEye::Lingcod,
        at: GROUPER.at(0.150, 0.022),
        open: 0.0165,
        bulge: 0.16,
    },
    nostrils: &[[0.0890, 0.0330, 0.0026], [0.0970, 0.0370, 0.0030]],
    side: line![GROUPER; [0.330, 0.080], [0.440, 0.092], [0.580, 0.076], [0.720, 0.046], [0.840, 0.006], [1.000, -0.018]],
    scales: Scales {
        high: 0.0115,
        long: 0.80,
        rise: 0.055,
        jitter: 0.060,
        cheek: 0.6,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.330, 0.690),
            rim: line![GROUPER; [0.365, 0.190], [0.415, 0.216], [0.480, 0.218], [0.560, 0.206], [0.640, 0.188],
                [0.715, 0.164]],
            rays: 11.0,
            spines: 11.0,
            cut: 0.34,
            dye: |u, v, ray| olive(u * 2.0, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Back(0.692, 0.920),
            rim: line![GROUPER; [0.760, 0.160], [0.830, 0.162], [0.895, 0.146], [0.948, 0.120], [0.968, 0.078],
                [0.950, 0.050]],
            rays: 17.0,
            dye: |u, v, ray| olive(u, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.690, 0.890),
            rim: line![GROUPER; [0.750, -0.160], [0.815, -0.182], [0.880, -0.190], [0.925, -0.172], [0.940, -0.135],
                [0.922, -0.090]],
            rays: 13.0,
            spines: 3.0,
            cut: 0.12,
            dye: |u, v, ray| olive(u, v, ray),
            ..SOFT
        },
        Fin {
            rim: line![GROUPER; [1.196, 0.122], [1.180, 0.088], [1.170, 0.044], [1.168, -0.016], [1.170, -0.074],
                [1.180, -0.118], [1.196, -0.154]],
            rays: 17.0,
            bow: 0.05,
            dye: |u, v, ray| olive(1.4 * u, v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.375, 0.415, 0.34),
            rim: line![GROUPER; [0.552, -0.235], [0.560, -0.226], [0.545, -0.200], [0.520, -0.185], [0.485, -0.172]],
            rays: 6.0,
            spines: 1.0,
            cut: 0.08,
            dye: |u, v, ray| {
                web(
                    vec3(0.42, 0.30, 0.20).lerp(
                        vec3(0.42, 0.60, 0.66),
                        smooth(0.90, 0.97, v).max(smooth(0.10, 0.0, u)),
                    ),
                    0.35,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: GROUPER.at(0.388, -0.050),
                base: 0.056,
                off: 0.48,
                hang: 0.22,
                twist: 0.45,
            },
            rim: &[
                [0.200, 0.044],
                [0.226, 0.014],
                [0.228, -0.022],
                [0.204, -0.056],
                [0.160, -0.078],
                [0.108, -0.086],
                [0.060, -0.080],
            ],
            rays: 17.0,
            dye: |_, v, ray| {
                web(
                    vec3(0.56, 0.205, 0.070).lerp(vec3(0.62, 0.36, 0.20), smooth(0.80, 1.0, v)),
                    0.48,
                    ray,
                )
            },
            ..SOFT
        },
    ],
    dress: Dress {
        skull: Some(&LEOPARD_GROUPER_SKULL),
        ..BARE
    },
    finlets: None,
    paint: leopard_grouper,
    inside: Inside {
        trunk: 10,
        tail: 14,
        fingers: 14,
        throat: 7,
        ..PERCH
    },
    stroke: Stroke {
        row: 0.4,
        fast: 2.2,
        ..ROWER
    },
};

static LEOPARD_GROUPER_SKULL: Skull = Skull {
    lips: [0.0075, 0.011],
    plate: &[
        [0.05, 0.0, 0.0055],
        [0.1, -0.018, 0.0088],
        [0.14, -0.037, 0.0125],
        [0.164, -0.050, 0.0135],
    ],
    ring: (1.34, vec3(0.26, 0.21, 0.13)),
    spines: &[],
    edges: [0.45, 0.45],
    soft: 0.7,
    rays: 0.0,
};

/// Olive gold, streaked with dark spots between the rays, a pale blue hem.
fn olive(u: f32, v: f32, ray: f32) -> Film {
    let (d, own) = flecks(vec2(u * 15.0, v * 6.0), 0.55);
    let spot = smooth(0.40, 0.24, d + 0.08 * own) * smooth(0.92, 0.80, v);
    let c = vec3(0.30, 0.175, 0.060).lerp(vec3(0.42, 0.165, 0.045), smooth(0.70, 0.93, v));
    let c = c.lerp(vec3(0.050, 0.026, 0.012), 0.85 * spot);
    web(
        c.lerp(vec3(0.34, 0.58, 0.66), smooth(0.960, 0.985, v)),
        0.32,
        ray,
    )
}

fn leopard_grouper(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * 7.0);
    let mottle = soft_noise(p * 26.0 + 3.0);
    let up = s.up + 0.05 * cloud;
    // Umber above, sand on the flank, white below.
    let mut c = hue(vec3(0.345, 0.240, 0.178) * (1.0 + 0.12 * cloud));
    c = c.over(
        hue(vec3(0.066, 0.034, 0.021)),
        0.95 * smooth(0.46, 0.80, up),
    );
    c = c.over(hue(vec3(0.68, 0.61, 0.56)), 0.95 * smooth(0.28, 0.08, up));
    // Pale clouds in rough bars across the back.
    let bars = smooth(
        0.1,
        0.8,
        (p.x * 46.0 + 1.6 * mottle).sin() * 0.7 + 0.5 * mottle,
    );
    c = c.over(
        hue(vec3(0.250, 0.180, 0.130)),
        0.38 * bars * smooth(0.45, 0.70, up) * smooth(0.25, 0.40, p.x),
    );
    c = c.over(
        hue(vec3(0.090, 0.056, 0.040)),
        0.7 * smooth(0.15, 0.04, p.x) * smooth(0.45, 0.6, up),
    );
    // Its spots: rust with a dark heart, smaller on the head.
    let near = smooth(0.40, 0.12, p.x);
    let step = 0.035 - 0.012 * near;
    let (d, own) = flecks(
        p / step + 0.35 * vec2(noise(p * 9.0), noise(p * 9.0 + 5.0)),
        0.52,
    );
    let d = d * step + 0.0011 * noise(p * 230.0);
    let r = (0.0070 - 0.0032 * near) * (0.80 + 0.40 * own);
    let below = smooth(0.10, 0.24, s.up);
    let face = smooth(0.06, 0.13, p.x);
    let spot = smooth(r + 0.0016, r - 0.0012, d) * below * face;
    let heart = smooth(0.70 * r, 0.30 * r, d);
    c = c.over(
        hue(vec3(0.33, 0.058, 0.012).lerp(vec3(0.120, 0.022, 0.010), 0.75 * heart)),
        0.95 * spot,
    );
    // A dusky stripe along the jaw.
    let jaw = [
        [0.02, 0.004],
        [0.08, -0.010],
        [0.140, -0.030],
        [0.185, -0.052],
    ];
    c = c.over(
        hue(vec3(0.145, 0.070, 0.035)),
        0.6 * smooth(0.0050, 0.0018, (past(&jaw, p) + 0.003 * mottle).abs())
            * smooth(0.19, 0.17, p.x),
    );
    // The skin of its jaws is dull, with fine freckles in place of scales.
    let mouth = smooth(0.024, 0.014, past(&jaw, p)) * smooth(0.196, 0.180, p.x);
    c.rough += (0.64 - c.rough) * mouth;
    c.silver *= 1.0 - mouth;
    let (f, one) = grains(s.q * 150.0);
    let freckle = smooth(0.34, 0.20, f) * smooth(0.25, 0.45, one);
    c.colour *= 1.0 - 0.45 * freckle * mouth;
    let (g, seed) = grains(s.q * 380.0);
    c.colour *=
        1.0 - 0.22 * smooth(0.36, 0.16, g) * smooth(0.5, 0.8, seed) * smooth(0.2, 0.5, s.up);
    let hem = smooth(0.60, 0.98, s.edge) * smooth(-0.02, 0.02, s.cover);
    c.colour *= 1.0 + 0.12 * (s.own - 0.5) - 0.20 * hem;
    c
}

const BLUE: Photo = Photo {
    x: 0.0,
    y: 0.0,
    k: 1.0,
};

/// The blue rockfish that hangs in schools in the kelp of Monterey.
pub static BLUE_ROCKFISH: Plan = Plan {
    name: "bluerockfish",
    long: 320.0,
    back: line![BLUE; [0.000, 0.008], [0.005, 0.020], [0.025, 0.036], [0.060, 0.074], [0.100, 0.112], [0.150, 0.152],
        [0.200, 0.184], [0.260, 0.210], [0.330, 0.227], [0.420, 0.233], [0.520, 0.229], [0.620, 0.214], [0.720, 0.184],
        [0.810, 0.142], [0.880, 0.102], [0.940, 0.074], [1.000, 0.066], [1.050, 0.068]],
    belly: line![BLUE; [0.000, -0.006], [0.006, -0.022], [0.030, -0.046], [0.070, -0.074], [0.130, -0.102],
        [0.200, -0.126], [0.290, -0.145], [0.400, -0.154], [0.500, -0.152], [0.600, -0.143], [0.700, -0.125],
        [0.800, -0.096], [0.880, -0.075], [0.940, -0.066], [1.000, -0.066], [1.050, -0.070]],
    wide: &[
        [0.0, 0.0],
        [0.004, 0.012],
        [0.02, 0.027],
        [0.06, 0.047],
        [0.12, 0.067],
        [0.20, 0.083],
        [0.30, 0.092],
        [0.45, 0.087],
        [0.60, 0.069],
        [0.75, 0.045],
        [0.88, 0.026],
        [0.96, 0.015],
        [1.0, 0.007],
        [1.03, 0.001],
    ],
    full: 0.84,
    mouth: Mouth {
        cleft: line![BLUE; [0.001, 0.000], [0.026, -0.014], [0.054, -0.031], [0.080, -0.048]],
        gape: 0.03,
        lip: 0.0058,
        tip: 0.000,
        strap: line![BLUE; [0.034, -0.008], [0.060, -0.024], [0.085, -0.041], [0.106, -0.056]],
        strap_wide: 0.0120,
        teeth: Teeth::Cones(34, 0.0010),
    },
    cover: line![BLUE; [0.268, 0.122], [0.298, 0.090], [0.328, 0.050], [0.312, 0.004], [0.282, -0.050],
        [0.244, -0.098], [0.190, -0.118]],
    ridge: line![BLUE; [0.206, 0.088], [0.230, 0.040], [0.232, -0.012], [0.212, -0.058], [0.165, -0.088]],
    crisp: 0.80,
    eye: Eye {
        kind: AnimalEye::BlueRockfish,
        at: BLUE.at(0.110, 0.043),
        open: 0.0335,
        bulge: 0.18,
    },
    nostrils: &[[0.064, 0.054, 0.0028], [0.073, 0.059, 0.0022]],
    side: line![BLUE; [0.290, 0.130], [0.420, 0.148], [0.560, 0.128], [0.700, 0.086], [0.840, 0.032], [1.000, 0.000]],
    scales: Scales {
        high: 0.0165,
        long: 0.74,
        rise: 0.055,
        jitter: 0.080,
        cheek: 0.55,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.275, 0.700),
            rim: line![BLUE; [0.300, 0.272], [0.350, 0.320], [0.410, 0.350], [0.480, 0.352], [0.560, 0.334],
                [0.640, 0.300], [0.715, 0.254]],
            rays: 13.0,
            spines: 13.0,
            cut: 0.36,
            bow: 0.05,
            dye: |_, v, ray| Film {
                colour: vec3(0.050, 0.056, 0.064)
                    .lerp(vec3(0.150, 0.160, 0.170), smooth(0.4, 1.0, v) * ray),
                clear: 0.28 * (1.0 - ray),
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Back(0.702, 0.935),
            rim: line![BLUE; [0.755, 0.262], [0.815, 0.276], [0.885, 0.248], [0.945, 0.196], [0.985, 0.142],
                [0.990, 0.092]],
            rays: 16.0,
            dye: |_, v, ray| dusk(v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.680, 0.895),
            rim: line![BLUE; [0.745, -0.176], [0.800, -0.216], [0.858, -0.250], [0.892, -0.216], [0.922, -0.150],
                [0.930, -0.090]],
            rays: 12.0,
            spines: 3.0,
            cut: 0.14,
            dye: |_, v, ray| dusk(v, ray),
            ..SOFT
        },
        Fin {
            rim: line![BLUE; [1.340, 0.190], [1.296, 0.122], [1.262, 0.056], [1.250, 0.000], [1.262, -0.058],
                [1.296, -0.124], [1.340, -0.192]],
            rays: 17.0,
            bow: 0.05,
            dye: |_, v, ray| dusk(0.4 + 0.6 * v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.365, 0.415, 0.42),
            rim: line![BLUE; [0.545, -0.285], [0.562, -0.290], [0.556, -0.262], [0.534, -0.236], [0.498, -0.210]],
            rays: 6.0,
            spines: 1.0,
            cut: 0.08,
            dye: |_, v, ray| dusk(v, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: BLUE.at(0.334, -0.022),
                base: 0.066,
                off: 0.55,
                hang: 0.30,
                twist: 0.50,
            },
            rim: &[
                [0.225, 0.046],
                [0.252, 0.012],
                [0.258, -0.032],
                [0.238, -0.076],
                [0.196, -0.106],
                [0.142, -0.118],
                [0.088, -0.112],
            ],
            rays: 18.0,
            dye: |_, v, ray| dusk(v, ray),
            ..SOFT
        },
    ],
    dress: Dress {
        skull: Some(&BLUE_ROCKFISH_SKULL),
        ..BARE
    },
    finlets: None,
    paint: blue_rockfish,
    inside: Inside {
        trunk: 11,
        tail: 15,
        fingers: 9,
        throat: 7,
        gas: 0.30,
        ..PERCH
    },
    stroke: Stroke {
        row: 0.5,
        fast: 1.8,
        ..ROWER
    },
};

static BLUE_ROCKFISH_SKULL: Skull = Skull {
    lips: [0.0062, 0.0085],
    plate: &[
        [0.012, 0.007, 0.005],
        [0.04, -0.007, 0.007],
        [0.068, -0.024, 0.01],
        [0.098, -0.045, 0.0135],
    ],
    ring: (1.32, vec3(0.055, 0.06, 0.062)),
    spines: &[[0.303, 0.078, -0.2, 0.022, 0.005]],
    edges: [0.75, 0.3],
    soft: 0.45,
    rays: 0.0,
};

fn dusk(v: f32, ray: f32) -> Film {
    web(
        vec3(0.120, 0.135, 0.140).lerp(vec3(0.060, 0.066, 0.072), smooth(0.1, 0.9, v))
            * (0.85 + 0.55 * ray),
        0.40,
        ray,
    )
}

fn blue_rockfish(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * 6.0);
    let fine = soft_noise(p * 85.0);
    let shine = |colour: Vec3, silver: f32| Coat {
        silver,
        play: 0.25,
        rough: 0.34,
        ..Coat::dull(colour)
    };
    let up = s.up + 0.05 * cloud;
    // Slate blue above, pale sea green on the flank, dusky white below.
    let mut c = shine(vec3(0.285, 0.310, 0.285) * (1.0 + 0.14 * cloud), 0.30);
    c = c.over(
        shine(vec3(0.052, 0.068, 0.078), 0.18),
        0.92 * smooth(0.46, 0.78, up),
    );
    c = c.over(
        shine(vec3(0.42, 0.42, 0.41), 0.25),
        0.9 * smooth(0.26, 0.08, up),
    );
    // Dark blotches, frayed, that stand rather upright.
    let warp = vec2(soft_noise(p * 44.0), soft_noise(p * 44.0 + 7.0));
    let q = p * vec2(78.0, 50.0) + 0.70 * warp;
    let blot =
        soft_noise(q) + 0.35 * soft_noise(p * 13.0 + 21.0) + 0.38 * fine + 0.30 * (s.own - 0.5);
    let most = 0.10 - 0.16 * smooth(0.55, 0.85, up) + 0.45 * smooth(0.32, 0.12, up);
    c = c.over(
        shine(vec3(0.022, 0.034, 0.042), 0.10),
        0.86 * smooth(most - 0.08, most + 0.26, blot) * smooth(0.0, 0.03, s.cover),
    );
    // The head: slate, with dark bars that run back from the eye and over
    // the brow.
    let head = smooth(0.012, -0.012, s.cover);
    let mut h = shine(
        vec3(0.145, 0.155, 0.162) * (1.0 + 0.22 * cloud + 0.10 * fine),
        0.16,
    );
    h = h.over(
        shine(vec3(0.33, 0.33, 0.33), 0.22),
        0.85 * smooth(0.40, 0.14, s.up + 0.08 * cloud),
    );
    h = h.over(
        shine(vec3(0.050, 0.074, 0.090), 0.10),
        0.8 * smooth(0.68, 0.92, s.up),
    );
    let bar = |line: &[[f32; 2]], w: f32| {
        smooth(
            w,
            0.45 * w,
            past(line, p).abs() + 0.013 * soft_noise(p * 46.0),
        )
    };
    let bars = bar(
        &[
            [0.130, 0.052],
            [0.190, 0.044],
            [0.255, 0.052],
            [0.315, 0.048],
        ],
        0.016,
    )
    .max(bar(
        &[
            [0.122, 0.026],
            [0.170, -0.004],
            [0.225, -0.030],
            [0.290, -0.040],
        ],
        0.013,
    ))
    .max(bar(
        &[
            [0.105, 0.075],
            [0.150, 0.104],
            [0.205, 0.128],
            [0.27, 0.135],
        ],
        0.013,
    ));
    h = h.over(
        shine(vec3(0.026, 0.038, 0.048), 0.08),
        0.72 * bars * smooth(0.10, 0.13, p.x),
    );
    // Clouds of pale and dusky crystals, small dark flecks, and scales that
    // run on over the cheek.
    let torn = |f: f32, o: f32| soft_noise(p * f + o + 0.7 * soft_noise(p * 1.4 * f + o));
    let pale = smooth(0.0, 0.42, torn(24.0, 3.0) + 0.5 * torn(90.0, 8.0));
    h = h.over(
        shine(vec3(0.34, 0.35, 0.33), 0.35),
        0.55 * pale * smooth(0.75, 0.45, s.up) * (1.0 - 0.6 * bars),
    );
    h.colour *= 1.0 + 0.30 * torn(60.0, 15.0) - 0.35 * smooth(0.18, 0.5, torn(130.0, 27.0));
    c = c.over(h, head);
    let (g, seed) = grains(s.q * 330.0);
    c.colour *=
        1.0 - 0.35 * smooth(0.36, 0.18, g) * smooth(0.45, 0.8, seed) * smooth(0.15, 0.4, s.up);
    let hem = smooth(0.62, 0.98, s.edge) * smooth(-0.02, 0.02, s.cover);
    c.colour *= 1.0 + 0.16 * (s.own - 0.5) - 0.22 * hem;
    c
}
