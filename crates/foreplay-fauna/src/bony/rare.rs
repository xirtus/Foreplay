//! Fishes of odd shapes: the green jack that schools off Mexico, and the
//! cabezon, the balloonfish, the ocean sunfish and the striped marlin.

use super::photo::Photo;
use super::{
    BARE, Coat, Dress, Eye, Film, Fin, Flap, Inside, Mouth, PERCH, Plan, Quills, ROWER, RUNNER,
    SOFT, Scales, Seat, Skull, Spot, Teeth, grains, soft_noise,
};
use crate::coat::smooth;
use crate::swim::Stroke;
use bevy_math::{Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

fn hue(colour: Vec3) -> Coat {
    Coat {
        silver: 0.06,
        play: 0.1,
        rough: 0.40,
        ..Coat::dull(colour)
    }
}

fn foil(colour: Vec3, silver: f32) -> Coat {
    Coat {
        silver,
        play: 0.4,
        rough: 0.28,
        ..Coat::dull(colour)
    }
}

fn web(colour: Vec3, clear: f32, ray: f32) -> Film {
    Film {
        colour: colour * (0.80 + 0.34 * ray),
        clear: clear * (1.0 - 0.75 * ray),
    }
}

/// The green jack: silver with a green back, a black spot on the gill cover
/// and armoured plates before the tail.
pub static GREEN_JACK: Plan = {
    Plan {
        name: "greenjack",
        long: 330.0,
        back: &[
            [0.0, 0.004],
            [0.004, 0.009],
            [0.012, 0.015],
            [0.040, 0.039],
            [0.071, 0.063],
            [0.099, 0.081],
            [0.140, 0.099],
            [0.180, 0.114],
            [0.230, 0.130],
            [0.280, 0.141],
            [0.375, 0.156],
            [0.500, 0.162],
            [0.590, 0.161],
            [0.700, 0.141],
            [0.800, 0.104],
            [0.900, 0.056],
            [0.950, 0.028],
            [0.985, 0.0145],
            [1.030, 0.013],
        ],
        belly: &[
            [0.0, -0.004],
            [0.008, -0.015],
            [0.040, -0.048],
            [0.080, -0.076],
            [0.120, -0.100],
            [0.160, -0.117],
            [0.200, -0.127],
            [0.280, -0.132],
            [0.360, -0.131],
            [0.460, -0.134],
            [0.560, -0.137],
            [0.630, -0.133],
            [0.700, -0.119],
            [0.800, -0.085],
            [0.900, -0.040],
            [0.950, -0.021],
            [0.985, -0.0165],
            [1.030, -0.018],
        ],
        wide: &[
            [0.0, 0.0],
            [0.004, 0.012],
            [0.015, 0.022],
            [0.04, 0.033],
            [0.08, 0.045],
            [0.14, 0.057],
            [0.22, 0.066],
            [0.34, 0.071],
            [0.48, 0.068],
            [0.62, 0.057],
            [0.76, 0.040],
            [0.88, 0.022],
            [0.96, 0.011],
            [1.0, 0.007],
            [1.03, 0.001],
        ],
        full: 0.96,
        mouth: Mouth {
            cleft: &[
                [0.001, -0.002],
                [0.030, -0.019],
                [0.060, -0.036],
                [0.078, -0.046],
            ],
            gape: 0.10,
            lip: 0.0050,
            tip: -0.002,
            strap: &[
                [0.025, -0.008],
                [0.050, -0.024],
                [0.070, -0.038],
                [0.086, -0.050],
            ],
            strap_wide: 0.0120,
            teeth: Teeth::Cones(30, 0.0012),
        },
        cover: &[
            [0.257, 0.084],
            [0.290, 0.052],
            [0.307, 0.020],
            [0.311, 0.000],
            [0.306, -0.032],
            [0.288, -0.074],
            [0.258, -0.103],
            [0.215, -0.120],
        ],
        ridge: &[
            [0.200, 0.053],
            [0.210, 0.006],
            [0.220, -0.035],
            [0.217, -0.066],
            [0.198, -0.092],
            [0.160, -0.104],
        ],
        crisp: 0.9,
        eye: Eye {
            kind: AnimalEye::Jack,
            at: vec2(0.108, 0.012),
            open: 0.0310,
            bulge: 0.16,
        },
        nostrils: &[[0.056, 0.038, 0.0022], [0.063, 0.043, 0.0026]],
        side: &[
            [0.312, 0.074],
            [0.380, 0.090],
            [0.450, 0.082],
            [0.520, 0.054],
            [0.570, 0.037],
            [0.700, 0.026],
            [0.800, 0.016],
            [0.900, 0.005],
            [1.000, -0.002],
        ],
        scales: Scales {
            high: 0.0062,
            long: 0.85,
            rise: 0.018,
            jitter: 0.050,
            cheek: 0.2,
        },
        keel: [0.900, 0.090, 0.0030],
        fins: &[
            Fin {
                seat: Seat::Back(0.383, 0.556),
                rim: &[
                    [0.455, 0.190],
                    [0.490, 0.202],
                    [0.525, 0.206],
                    [0.540, 0.194],
                    [0.553, 0.177],
                    [0.564, 0.166],
                ],
                rays: 8.0,
                spines: 8.0,
                cut: 0.35,
                dye: |_, _, ray| web(vec3(0.27, 0.28, 0.24), 0.66, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Back(0.583, 0.960),
                rim: &[
                    [0.690, 0.240],
                    [0.698, 0.234],
                    [0.700, 0.180],
                    [0.720, 0.161],
                    [0.800, 0.125],
                    [0.870, 0.089],
                    [0.930, 0.052],
                    [0.966, 0.030],
                ],
                rays: 23.0,
                spines: 1.0,
                dye: |_, v, ray| web(vec3(0.27, 0.28, 0.24) * (1.0 - 0.3 * v), 0.60, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Belly(0.632, 0.960),
                rim: &[
                    [0.740, -0.213],
                    [0.748, -0.206],
                    [0.738, -0.168],
                    [0.750, -0.142],
                    [0.800, -0.113],
                    [0.870, -0.071],
                    [0.930, -0.036],
                    [0.966, -0.022],
                ],
                rays: 20.0,
                spines: 1.0,
                dye: |_, _, ray| web(vec3(0.50, 0.49, 0.40), 0.62, ray),
                ..SOFT
            },
            Fin {
                rim: &[
                    [1.262, 0.142],
                    [1.180, 0.068],
                    [1.130, 0.016],
                    [1.112, -0.018],
                    [1.124, -0.050],
                    [1.165, -0.115],
                    [1.228, -0.215],
                ],
                rays: 18.0,
                bow: 0.05,
                dye: |_, v, ray| {
                    web(
                        vec3(0.15, 0.155, 0.12).lerp(vec3(0.05, 0.05, 0.05), smooth(0.80, 1.0, v)),
                        0.30,
                        ray,
                    )
                },
                ..SOFT
            },
            Fin {
                seat: Seat::Pelvic(0.360, 0.392, 0.22),
                rim: &[
                    [0.488, -0.158],
                    [0.492, -0.152],
                    [0.474, -0.138],
                    [0.455, -0.128],
                    [0.430, -0.126],
                ],
                rays: 6.0,
                spines: 1.0,
                dye: |_, _, ray| web(vec3(0.58, 0.56, 0.48), 0.6, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Breast {
                    at: vec2(0.319, -0.022),
                    base: 0.032,
                    off: 0.30,
                    hang: 0.30,
                    twist: 0.40,
                },
                rim: &[
                    [0.262, -0.056],
                    [0.235, -0.046],
                    [0.180, -0.040],
                    [0.125, -0.038],
                    [0.075, -0.034],
                ],
                rays: 21.0,
                bow: 0.09,
                dye: |u, _, ray| {
                    web(
                        vec3(0.46, 0.42, 0.26).lerp(vec3(0.18, 0.16, 0.10), smooth(0.25, 0.0, u)),
                        0.62,
                        ray,
                    )
                },
                ..SOFT
            },
        ],
        dress: Dress {
            skull: Some(&GREEN_JACK_SKULL),
            ..BARE
        },
        finlets: None,
        paint: green_jack,
        inside: Inside {
            trunk: 10,
            tail: 15,
            fingers: 18,
            ..PERCH
        },
        stroke: Stroke {
            fast: 5.0,
            ..RUNNER
        },
    }
};

static GREEN_JACK_SKULL: Skull = Skull {
    lips: [0.0050, 0.0055],
    plate: &[
        [0.018, -0.0065, 0.0036],
        [0.046, -0.0215, 0.0070],
        [0.068, -0.0350, 0.0098],
        [0.082, -0.0450, 0.0112],
    ],
    ring: (1.34, vec3(0.16, 0.15, 0.09)),
    spines: &[],
    edges: [1.0, 1.0],
    soft: 0.25,
    rays: 0.0,
};

fn green_jack(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * 7.0);
    let fine = soft_noise(p * 50.0);
    let up = s.up + 0.03 * cloud;
    let mut c = foil(vec3(0.68, 0.69, 0.63), 0.78);
    // A breath of brass on the flank, broken into upright bars.
    let bars =
        0.5 + 0.5 * ((p.x + 0.40 * p.y) * 172.0 + 1.6 * soft_noise(p * vec2(4.0, 12.0))).sin();
    let flank = smooth(0.14, 0.30, up)
        * smooth(0.66, 0.50, up)
        * smooth(0.30, 0.42, p.x)
        * smooth(0.95, 0.80, p.x);
    c = c.over(
        foil(vec3(0.60, 0.47, 0.13), 0.50),
        0.85 * flank * (0.30 + 0.70 * bars),
    );
    c = c.over(
        foil(vec3(0.100, 0.115, 0.085), 0.22),
        smooth(0.54, 0.70, up),
    );
    c = c.over(
        foil(vec3(0.040, 0.052, 0.046), 0.12),
        smooth(0.74, 0.92, up),
    );
    // The head is bare, brass on the cheek; the brow is dusky.
    let head = smooth(0.006, -0.006, s.cover);
    c = c.over(
        foil(vec3(0.74, 0.70, 0.52), 0.80),
        0.85 * head * smooth(0.20, 0.40, up) * smooth(0.70, 0.55, up),
    );
    c = c.over(
        hue(vec3(0.060, 0.070, 0.055)),
        0.55 * head * smooth(0.70, 0.86, up),
    );
    // Brass gathers in patches on the cheek and the gill cover, with a pale
    // band of naked bone between; the rim of the eye is dusky.
    let blob = |x: f32, y: f32, a: f32, b: f32| {
        let q = (p - vec2(x, y)) / vec2(a, b);
        smooth(1.15, 0.55, q.length() + 0.30 * cloud + 0.16 * fine)
    };
    let gold = blob(0.140, -0.052, 0.050, 0.034)
        .max(blob(0.182, 0.022, 0.018, 0.030))
        .max(blob(0.256, -0.004, 0.026, 0.042))
        .max(0.8 * blob(0.240, -0.066, 0.034, 0.016));
    c = c.over(foil(vec3(0.76, 0.60, 0.20), 0.70), 0.75 * head * gold);
    let bone = blob(0.203, -0.040, 0.016, 0.055).max(blob(0.235, 0.055, 0.040, 0.012));
    c = c.over(foil(vec3(0.86, 0.78, 0.82), 0.80), 0.85 * head * bone);
    let rim = s.eye / 0.031;
    c = c.over(
        hue(vec3(0.10, 0.095, 0.055)),
        0.90 * smooth(1.60, 1.42, rim) * smooth(-0.022, 0.010, p.y - 0.012 + 0.006 * fine),
    );
    c = c.over(
        hue(vec3(0.075, 0.080, 0.070)),
        0.7 * head
            * smooth(0.016, 0.030, p.y - 0.62 * p.x + 0.004 * fine)
            * smooth(0.10, 0.04, p.x),
    );
    // Warm on the breast, white behind the shoulder.
    c = c.over(
        foil(vec3(0.66, 0.44, 0.17), 0.45),
        0.6 * (1.0 - head)
            * smooth(-0.045, -0.090, p.y + 0.02 * cloud)
            * smooth(0.50, 0.34, p.x)
            * smooth(-0.128, -0.115, p.y),
    );
    c = c.over(
        foil(vec3(0.80, 0.80, 0.80), 0.70),
        0.7 * (1.0 - head) * blob(0.335, 0.022, 0.034, 0.012),
    );
    // A black thumb print where cover and shoulder meet.
    let at = p - vec2(0.2885, 0.024);
    let print = (at * vec2(1.0, 0.72)).length() + 0.002 * fine;
    c = c.over(
        hue(Vec3::splat(0.004)),
        0.98 * smooth(0.0155, 0.0115, print),
    );
    // Plates along the last of the side.
    let line = smooth(0.0085, 0.0055, s.arc.abs()) * smooth(0.56, 0.64, p.x);
    let plate = (p.x * 210.0).fract();
    c = c.over(
        foil(vec3(0.30, 0.31, 0.27), 0.5),
        line * (0.55 + 0.45 * smooth(0.0, 0.8, plate)),
    );
    let (d, own) = grains(s.q * 240.0);
    c.colour *= 1.0 - 0.45 * smooth(0.36, 0.16, d) * smooth(0.45, 0.8, own) * smooth(0.5, 0.8, up);
    c.colour *= 1.0 + 0.08 * cloud + 0.05 * fine;
    c
}

/// The cabezon, the great sculpin of the kelp: no scales, a flap over each eye
/// and one on the nose, and a hide like the rock it lies on.
pub static CABEZON: Plan = {
    const AT: Photo = Photo {
        x: 0.0,
        y: 0.0,
        k: 1.0,
    };
    Plan {
        name: "cabezon",
        long: 560.0,
        back: line![AT; [0.0, 0.004], [0.006, 0.018], [0.020, 0.030], [0.050, 0.055], [0.080, 0.078], [0.110, 0.098],
            [0.150, 0.112], [0.200, 0.121], [0.260, 0.142], [0.320, 0.158], [0.420, 0.156], [0.520, 0.146],
            [0.620, 0.142], [0.720, 0.122], [0.820, 0.080], [0.900, 0.045], [0.960, 0.022], [1.000, 0.018], [1.050, 0.022]],
        belly: line![AT; [0.0, -0.006], [0.006, -0.022], [0.025, -0.052], [0.050, -0.074], [0.100, -0.094],
            [0.160, -0.120], [0.230, -0.140], [0.320, -0.146], [0.420, -0.134], [0.520, -0.112], [0.620, -0.100],
            [0.740, -0.088], [0.850, -0.076], [0.920, -0.066], [0.980, -0.058], [1.050, -0.060]],
        wide: &[
            [0.0, 0.0],
            [0.004, 0.026],
            [0.018, 0.052],
            [0.05, 0.078],
            [0.10, 0.104],
            [0.17, 0.126],
            [0.25, 0.134],
            [0.36, 0.116],
            [0.48, 0.090],
            [0.62, 0.066],
            [0.76, 0.045],
            [0.88, 0.029],
            [0.96, 0.019],
            [1.0, 0.011],
            [1.03, 0.001],
        ],
        full: 0.86,
        mouth: Mouth {
            cleft: line![AT; [0.001, -0.002], [0.035, -0.020], [0.075, -0.037], [0.112, -0.051], [0.142, -0.060]],
            gape: 0.03,
            lip: 0.0125,
            tip: 0.012,
            strap: line![AT; [0.045, -0.016], [0.080, -0.032], [0.112, -0.046], [0.132, -0.054]],
            strap_wide: 0.0120,
            teeth: Teeth::Cones(36, 0.0022),
        },
        cover: line![AT; [0.300, 0.110], [0.345, 0.096], [0.386, 0.074], [0.376, 0.020], [0.350, -0.050],
            [0.310, -0.110], [0.240, -0.132]],
        ridge: line![AT; [0.235, 0.080], [0.258, 0.040], [0.248, -0.020], [0.212, -0.072], [0.160, -0.098]],
        crisp: 0.85,
        eye: Eye {
            kind: AnimalEye::Rockfish,
            at: AT.at(0.127, 0.070),
            open: 0.0215,
            bulge: 0.30,
        },
        nostrils: &[[0.0767, 0.0410, 0.0036], [0.0620, 0.0600, 0.0034]],
        side: line![AT; [0.400, 0.098], [0.500, 0.080], [0.600, 0.056], [0.700, 0.028], [0.820, 0.004], [1.000, -0.010]],
        scales: Scales {
            high: 0.0050,
            long: 0.9,
            rise: 0.0,
            jitter: 0.0,
            cheek: 0.0,
        },
        keel: [0.0; 3],
        fins: &[
            Fin {
                seat: Seat::Back(0.300, 0.600),
                rim: line![AT; [0.246, 0.262], [0.272, 0.276], [0.320, 0.270], [0.378, 0.262], [0.425, 0.266], [0.490, 0.260],
                    [0.545, 0.240], [0.590, 0.196], [0.612, 0.164]],
                rays: 11.0,
                spines: 11.0,
                cut: 0.24,
                bow: 0.03,
                dye: |u, v, ray| rock_fin(u * 1.5, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Back(0.615, 0.945),
                rim: line![AT; [0.662, 0.208], [0.725, 0.250], [0.780, 0.246], [0.830, 0.226], [0.885, 0.186], [0.940, 0.138],
                    [0.966, 0.084], [0.970, 0.042]],
                rays: 17.0,
                spines: 17.0,
                cut: 0.09,
                dye: |u, v, ray| rock_fin(u * 1.8 + 3.0, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Belly(0.660, 0.935),
                rim: line![AT; [0.700, -0.160], [0.752, -0.184], [0.810, -0.176], [0.870, -0.164], [0.930, -0.152],
                    [0.968, -0.148], [0.974, -0.100]],
                rays: 13.0,
                spines: 13.0,
                cut: 0.12,
                dye: |u, v, ray| rock_fin(u * 1.4 + 6.0, v, ray),
                ..SOFT
            },
            Fin {
                rim: line![AT; [1.126, 0.124], [1.158, 0.112], [1.180, 0.070], [1.194, 0.020], [1.196, -0.040], [1.186, -0.100],
                    [1.160, -0.154], [1.120, -0.166]],
                rays: 13.0,
                bow: 0.04,
                dye: |u, v, ray| rock_fin(u + 9.0, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Pelvic(0.395, 0.430, 0.50),
                rim: line![AT; [0.590, -0.206], [0.606, -0.202], [0.590, -0.180], [0.560, -0.164]],
                rays: 4.0,
                spines: 1.0,
                cut: 0.25,
                dye: |u, v, ray| rock_fin(u + 12.0, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Breast {
                    at: AT.at(0.372, -0.040),
                    base: 0.130,
                    off: 0.95,
                    hang: 0.30,
                    twist: 0.50,
                },
                rim: &[
                    [0.110, 0.112],
                    [0.156, 0.088],
                    [0.186, 0.040],
                    [0.192, -0.020],
                    [0.176, -0.082],
                    [0.142, -0.134],
                    [0.096, -0.162],
                    [0.052, -0.156],
                ],
                rays: 16.0,
                spines: 16.0,
                cut: 0.17,
                bow: 0.10,
                wave: vec2(0.009, 5.0),
                dye: |u, v, ray| rock_fin(u * 1.2 + 15.0, v, ray),
            },
        ],
        dress: Dress {
            skull: Some(&CABEZON_SKULL),
            flaps: &[
                Flap {
                    at: [0.150, 0.110],
                    way: [0.25, 1.0, 0.35],
                    long: 0.050,
                    thick: 0.0052,
                    colour: vec3(0.27, 0.15, 0.065),
                },
                Flap {
                    at: [0.158, 0.109],
                    way: [0.70, 0.9, 0.55],
                    long: 0.030,
                    thick: 0.0036,
                    colour: vec3(0.30, 0.17, 0.075),
                },
                Flap {
                    at: [0.062, 0.062],
                    way: [-0.1, 1.0, 0.1],
                    long: 0.022,
                    thick: 0.0036,
                    colour: vec3(0.27, 0.15, 0.065),
                },
                Flap {
                    at: [0.130, -0.052],
                    way: [0.5, -0.5, 1.0],
                    long: 0.018,
                    thick: 0.0034,
                    colour: vec3(0.34, 0.22, 0.10),
                },
            ],
            ..BARE
        },
        finlets: None,
        paint: cabezon,
        inside: Inside {
            trunk: 11,
            tail: 24,
            fingers: 8,
            gas: 0.0,
            ..PERCH
        },
        stroke: Stroke {
            fast: 1.8,
            slow: 0.25,
            row: 0.8,
            ..ROWER
        },
    }
};

static CABEZON_SKULL: Skull = Skull {
    lips: [0.015, 0.017],
    plate: &[
        [0.012, 0.0070, 0.0120],
        [0.050, -0.0040, 0.0125],
        [0.090, -0.0200, 0.0135],
        [0.125, -0.0330, 0.0160],
        [0.155, -0.0430, 0.0180],
    ],
    ring: (1.42, vec3(0.26, 0.075, 0.04)),
    spines: &[[0.262, -0.03, 0.1, 0.022, 0.007]],
    edges: [0.55, 0.25],
    soft: 0.0,
    rays: 0.0,
};

/// Banded like weed: dark clouds, pale rays, a warm hem.
fn rock_fin(u: f32, v: f32, ray: f32) -> Film {
    let band = smooth(-0.18, 0.14, soft_noise(vec2(u * 3.4, v * 7.0)));
    let base = vec3(0.30, 0.180, 0.080).lerp(vec3(0.060, 0.028, 0.014), band);
    let pale = vec3(0.56, 0.380, 0.190);
    let c = base
        .lerp(pale, 0.75 * ray * (1.0 - 0.45 * band))
        .lerp(vec3(0.42, 0.115, 0.045), 0.6 * smooth(0.90, 1.0, v));
    web(c, 0.45 * (1.0 - band), ray)
}

fn cabezon(s: &Spot) -> Coat {
    let p = s.p;
    let q = s.q;
    let layer = |k: f32| soft_noise(vec2(q.x, s.arc) * k + q.z * k * 0.4);
    let (big, mid, fine) = (layer(9.0), layer(24.0), layer(80.0));
    let mut c = hue(vec3(0.235, 0.135, 0.055) * (1.0 + 0.25 * big));
    c.rough = 0.46;
    // Clouds of umber and saddles of ink over cream and olive.
    c = c.over(
        hue(vec3(0.045, 0.025, 0.014)),
        0.92 * smooth(
            -0.06,
            0.20,
            big + 0.45 * mid + 0.10 * smooth(0.5, 0.9, s.up),
        ),
    );
    c = c.over(
        hue(vec3(0.30, 0.080, 0.035)),
        0.35 * smooth(0.10, 0.34, layer(13.0)),
    );
    c = c.over(
        hue(vec3(0.16, 0.140, 0.048)),
        0.5 * smooth(0.12, 0.36, layer(17.0) - 0.2 * big),
    );
    // Round pale marks, large on the flank and like pepper on the back.
    let bent = q + vec3(mid, big, fine * 0.3) * 0.016;
    for (k, much) in [(27.0, 0.62), (52.0, 0.50)] {
        let (d, own) = grains(bent * k);
        let blot =
            smooth(0.24 + 0.24 * own, 0.10 + 0.16 * own, d + 0.12 * fine) * smooth(0.40, 0.7, own);
        c = c.over(
            hue(vec3(0.44, 0.315, 0.145) * (0.8 + 0.4 * own)),
            much * blot * smooth(0.80, 0.55, s.up),
        );
    }
    let (e, own) = grains(q * 120.0);
    c = c.over(
        hue(vec3(0.50, 0.39, 0.22)),
        0.6 * smooth(0.34, 0.18, e) * smooth(0.5, 0.8, own),
    );
    c.colour *= 1.0 - 0.5 * smooth(0.34, 0.18, e) * smooth(0.35, 0.1, own);
    // Slanting stripes on the cheek, and a pale belly.
    let head = smooth(0.006, -0.010, s.cover);
    let stripe = ((p.x * 0.8 + p.y) * 210.0 + 3.0 * mid).sin();
    c = c.over(
        hue(vec3(0.40, 0.24, 0.095)),
        0.50 * head * smooth(0.1, 0.7, stripe) * smooth(0.65, 0.4, s.up) * smooth(0.14, 0.2, p.x),
    );
    c = c.over(
        hue(vec3(0.44, 0.40, 0.29)),
        0.8 * smooth(0.20, 0.06, s.up + 0.05 * mid),
    );
    c.colour *= 1.0 + 0.16 * fine;
    c
}

/// The balloonfish at rest, its spines laid back along its body.
pub static BALLOONFISH: Plan = {
    const AT: Photo = Photo {
        x: 0.0,
        y: 0.020,
        k: 0.99,
    };
    Plan {
        name: "balloonfish",
        long: 260.0,
        back: line![AT; [0.0, 0.028], [0.004, 0.044], [0.012, 0.058], [0.030, 0.076], [0.050, 0.100], [0.070, 0.136],
            [0.100, 0.166], [0.150, 0.194], [0.210, 0.217], [0.290, 0.234], [0.380, 0.245], [0.480, 0.250], [0.580, 0.240],
            [0.680, 0.211], [0.780, 0.172], [0.860, 0.128], [0.930, 0.078], [0.980, 0.044], [1.050, 0.038]],
        belly: line![AT; [0.0, 0.012], [0.004, -0.010], [0.012, -0.030], [0.030, -0.052], [0.060, -0.077], [0.110, -0.111],
            [0.170, -0.137], [0.250, -0.148], [0.360, -0.150], [0.480, -0.151], [0.620, -0.148], [0.720, -0.134],
            [0.810, -0.104], [0.880, -0.063], [0.940, -0.033], [0.980, -0.028], [1.050, -0.030]],
        wide: &[
            [0.0, 0.0],
            [0.003, 0.018],
            [0.010, 0.030],
            [0.025, 0.046],
            [0.05, 0.078],
            [0.08, 0.112],
            [0.13, 0.144],
            [0.20, 0.164],
            [0.32, 0.180],
            [0.46, 0.184],
            [0.60, 0.166],
            [0.74, 0.122],
            [0.86, 0.068],
            [0.94, 0.032],
            [1.0, 0.014],
            [1.03, 0.001],
        ],
        full: 0.86,
        mouth: Mouth {
            cleft: line![AT; [0.001, 0.020], [0.018, 0.010], [0.036, 0.000], [0.046, -0.006]],
            gape: 0.12,
            lip: 0.0100,
            tip: 0.002,
            strap: &[],
            strap_wide: 0.0,
            teeth: Teeth::Beak(0.017),
        },
        // Only a slit before the breast fin opens its gills.
        cover: line![AT; [0.408, 0.066], [0.420, 0.044], [0.426, 0.022], [0.426, 0.000], [0.420, -0.022], [0.408, -0.040]],
        ridge: line![AT; [0.300, 0.040], [0.306, 0.020], [0.306, 0.000], [0.302, -0.020]],
        crisp: 0.25,
        eye: Eye {
            kind: AnimalEye::Porcupine,
            at: AT.at(0.145, 0.034),
            open: 0.0430,
            bulge: 0.30,
        },
        nostrils: &[[0.040, 0.066, 0.0036]],
        side: &[[0.45, 0.10], [0.70, 0.06], [1.0, 0.0]],
        scales: Scales {
            high: 0.0060,
            long: 0.9,
            rise: 0.0,
            jitter: 0.0,
            cheek: 0.0,
        },
        keel: [0.0; 3],
        fins: &[
            Fin {
                seat: Seat::Back(0.815, 0.905),
                rim: line![AT; [0.874, 0.232], [0.910, 0.254], [0.955, 0.256], [0.995, 0.232], [1.018, 0.180], [1.015, 0.120],
                    [0.995, 0.082]],
                rays: 14.0,
                bow: 0.04,
                dye: |_, v, ray| lemon(v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Belly(0.835, 0.930),
                rim: line![AT; [0.855, -0.150], [0.890, -0.180], [0.930, -0.186], [0.975, -0.162], [1.008, -0.112], [1.015, -0.060],
                    [1.004, -0.036]],
                rays: 14.0,
                bow: 0.04,
                dye: |_, v, ray| lemon(v, ray),
                ..SOFT
            },
            Fin {
                rim: line![AT; [1.150, 0.086], [1.180, 0.082], [1.196, 0.046], [1.202, 0.005], [1.196, -0.040], [1.176, -0.084],
                    [1.142, -0.096]],
                rays: 9.0,
                bow: 0.03,
                dye: |_, v, ray| lemon(v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Breast {
                    at: AT.at(0.470, 0.015),
                    base: 0.120,
                    off: 0.60,
                    hang: 0.20,
                    twist: 0.40,
                },
                rim: &[
                    [0.120, 0.138],
                    [0.180, 0.134],
                    [0.232, 0.090],
                    [0.240, 0.010],
                    [0.220, -0.080],
                    [0.176, -0.158],
                    [0.114, -0.184],
                    [0.060, -0.160],
                ],
                rays: 22.0,
                bow: 0.05,
                wave: vec2(0.010, 6.0),
                dye: |_, v, ray| lemon(v, ray),
                ..SOFT
            },
        ],
        dress: Dress {
            skull: Some(&BALLOONFISH_SKULL),
            quills: Some(Quills {
                many: 170,
                long: 0.040,
                thick: 0.0036,
                colour: vec3(0.40, 0.29, 0.155),
            }),
            flaps: &[Flap {
                at: [0.040, 0.066],
                way: [-0.6, 1.0, 0.4],
                long: 0.020,
                thick: 0.0040,
                colour: vec3(0.42, 0.30, 0.17),
            }],
            ..BARE
        },
        finlets: None,
        paint: balloonfish,
        inside: Inside {
            trunk: 11,
            tail: 10,
            fingers: 0,
            throat: 0,
            loops: 3,
            stomach: true,
            ..PERCH
        },
        stroke: Stroke {
            fast: 0.7,
            slow: 0.12,
            ..ROWER
        },
    }
};

static BALLOONFISH_SKULL: Skull = Skull {
    lips: [0.0150, 0.0140],
    plate: &[],
    ring: (1.2, vec3(0.36, 0.31, 0.12)),
    spines: &[],
    edges: [1.0, 1.0],
    soft: 1.0,
    rays: 0.0,
};

fn lemon(v: f32, ray: f32) -> Film {
    web(
        vec3(0.56, 0.47, 0.20).lerp(vec3(0.46, 0.26, 0.12), smooth(0.3, 0.0, v)),
        0.76,
        ray,
    )
}

fn balloonfish(s: &Spot) -> Coat {
    let p = s.p;
    let q = s.q;
    let at = vec2(q.x, s.arc);
    let (big, mid, fine) = (
        soft_noise(at * 6.0 + 3.0),
        soft_noise(at * 21.0),
        soft_noise(at * 90.0),
    );
    let mut c = hue(vec3(0.56, 0.365, 0.300) * (1.0 + 0.18 * big));
    c.rough = 0.34;
    c = c.over(
        hue(vec3(0.33, 0.185, 0.115)),
        smooth(0.55, 0.85, s.up + 0.10 * mid),
    );
    c = c.over(
        hue(vec3(0.72, 0.68, 0.58)),
        smooth(0.30, 0.14, s.up + 0.06 * mid),
    );
    // Great dusky blots: over the eyes, across the back, round the back fin.
    let blot = |x: f32, y: f32, rx: f32, ry: f32| {
        let d = (p - vec2(x, y)) / vec2(rx, ry);
        smooth(1.15, 0.75, d.length() + 0.30 * mid)
    };
    let dark = blot(0.150, 0.110, 0.050, 0.085)
        .max(blot(0.150, -0.045, 0.032, 0.045))
        .max(blot(0.330, 0.215, 0.085, 0.060))
        .max(blot(0.560, 0.200, 0.100, 0.055))
        .max(blot(0.850, 0.110, 0.055, 0.055))
        .max(0.7 * blot(0.680, 0.060, 0.060, 0.030));
    c = c.over(hue(vec3(0.52, 0.170, 0.110)), 0.85 * dark);
    // The root of the arm is pale.
    c = c.over(
        hue(vec3(0.74, 0.68, 0.55)),
        0.8 * blot(0.455, 0.020, 0.036, 0.075),
    );
    // Black pepper all over, fine on the face.
    let size = if p.x > 0.24 + 0.05 * mid {
        125.0
    } else {
        185.0
    };
    let (d, own) = grains((q + vec3(mid, big, fine) * 0.006) * size);
    let much = smooth(0.16, 0.34, s.up);
    c = c.over(
        hue(vec3(0.020, 0.014, 0.010)),
        0.94 * smooth(0.34, 0.25, d + 0.02 * fine) * smooth(0.04, 0.16, own) * much,
    );
    c.colour *= 1.0 + 0.08 * fine;
    c
}

/// The ocean sunfish: a head with fins. Where others have a tail it has a
/// rudder with a scalloped hem.
pub static SUNFISH: Plan = {
    const AT: Photo = Photo {
        x: 0.004,
        y: 0.004,
        k: 1.0,
    };
    Plan {
        name: "sunfish",
        long: 1700.0,
        back: line![AT; [0.004, 0.022], [0.006, 0.040], [0.012, 0.050], [0.030, 0.066], [0.060, 0.091], [0.100, 0.120],
            [0.160, 0.151], [0.250, 0.174], [0.350, 0.200], [0.450, 0.219], [0.560, 0.231], [0.660, 0.226], [0.760, 0.212],
            [0.850, 0.180], [0.920, 0.142], [0.970, 0.105], [1.000, 0.080], [1.050, 0.060]],
        belly: line![AT; [0.004, -0.004], [0.006, -0.012], [0.015, -0.032], [0.040, -0.078], [0.080, -0.132], [0.130, -0.180],
            [0.200, -0.220], [0.280, -0.256], [0.380, -0.284], [0.500, -0.302], [0.620, -0.316], [0.720, -0.312],
            [0.800, -0.292], [0.870, -0.262], [0.930, -0.224], [0.980, -0.180], [1.050, -0.140]],
        wide: &[
            [0.0, 0.0],
            [0.003, 0.017],
            [0.012, 0.028],
            [0.04, 0.048],
            [0.09, 0.080],
            [0.16, 0.114],
            [0.26, 0.128],
            [0.40, 0.124],
            [0.54, 0.102],
            [0.68, 0.070],
            [0.80, 0.042],
            [0.90, 0.022],
            [0.97, 0.012],
            [1.0, 0.008],
            [1.03, 0.004],
        ],
        full: 1.10,
        mouth: Mouth {
            cleft: line![AT; [0.005, 0.010], [0.016, 0.006], [0.028, 0.000], [0.036, -0.005]],
            gape: 0.16,
            lip: 0.0130,
            tip: -0.003,
            strap: &[],
            strap_wide: 0.0,
            teeth: Teeth::Beak(0.0060),
        },
        cover: line![AT; [0.298, 0.008], [0.306, -0.006], [0.310, -0.022], [0.309, -0.038], [0.302, -0.052], [0.292, -0.062]],
        ridge: line![AT; [0.230, 0.020], [0.234, 0.000], [0.234, -0.020], [0.230, -0.040]],
        crisp: 0.5,
        eye: Eye {
            kind: AnimalEye::Silverside,
            at: AT.at(0.131, 0.034),
            open: 0.0205,
            bulge: 0.22,
        },
        nostrils: &[[0.078, 0.038, 0.0016], [0.086, 0.041, 0.0014]],
        side: &[[0.45, 0.06], [0.70, 0.03], [1.0, 0.0]],
        scales: Scales {
            high: 0.0034,
            long: 1.0,
            rise: 0.030,
            jitter: 0.020,
            cheek: 0.6,
        },
        keel: [0.0; 3],
        fins: &[
            Fin {
                seat: Seat::Back(0.745, 0.950),
                rim: line![AT; [0.840, 0.330], [0.920, 0.420], [0.990, 0.490], [1.035, 0.512], [1.080, 0.504], [1.098, 0.450],
                    [1.050, 0.330], [1.010, 0.220], [0.970, 0.140]],
                rays: 18.0,
                bow: 0.03,
                wave: vec2(0.004, 1.5),
                dye: |u, v, ray| slate(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Belly(0.640, 0.845),
                rim: line![AT; [0.650, -0.420], [0.656, -0.540], [0.662, -0.640], [0.674, -0.662], [0.694, -0.630], [0.728, -0.540],
                    [0.768, -0.430], [0.820, -0.320]],
                rays: 17.0,
                bow: 0.02,
                wave: vec2(0.004, 1.5),
                dye: |u, v, ray| slate(u + 3.0, v, ray),
                ..SOFT
            },
            Fin {
                // The rudder.
                rim: line![AT; [0.996, 0.130], [1.040, 0.082], [1.074, 0.020], [1.088, -0.050], [1.084, -0.116], [1.058, -0.182],
                    [1.004, -0.240]],
                rays: 12.0,
                spines: 12.0,
                cut: 0.10,
                bow: 0.0,
                wave: vec2(0.003, 1.0),
                dye: |u, v, ray| slate(u + 6.0, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Breast {
                    at: AT.at(0.3185, -0.036),
                    base: 0.062,
                    off: 0.55,
                    hang: 0.0,
                    twist: 0.35,
                },
                rim: &[
                    [0.040, 0.050],
                    [0.074, 0.044],
                    [0.092, 0.020],
                    [0.094, -0.008],
                    [0.080, -0.032],
                    [0.052, -0.042],
                ],
                rays: 12.0,
                bow: 0.05,
                dye: |u, v, ray| slate(u + 9.0, v, ray),
                ..SOFT
            },
        ],
        dress: BARE,
        finlets: None,
        paint: sunfish,
        inside: Inside {
            trunk: 8,
            tail: 8,
            fingers: 0,
            throat: 0,
            loops: 4,
            stomach: false,
            gas: 0.0,
            flesh: vec3(0.72, 0.64, 0.58),
            ..PERCH
        },
        stroke: Stroke {
            fast: 1.8,
            slow: 0.55,
            rate: 1.0,
            sweep: 0.22,
            row: 0.3,
            ..ROWER
        },
    }
};

fn slate(u: f32, v: f32, ray: f32) -> Film {
    let cloud = soft_noise(vec2(u * 5.0, v * 4.0));
    Film {
        colour: vec3(0.120, 0.098, 0.078) * (1.0 + 0.30 * cloud + 0.015 * ray - 0.15 * v),
        clear: 0.02,
    }
}

fn sunfish(s: &Spot) -> Coat {
    let q = s.q;
    let at = vec2(q.x, s.arc);
    let (big, mid) = (soft_noise(at * 5.0), soft_noise(at * 19.0));
    let fine = soft_noise(at * 130.0);
    let mut c = hue(vec3(0.250, 0.262, 0.252) * (1.0 + 0.22 * big));
    c.rough = 0.50;
    c = c.over(
        hue(vec3(0.150, 0.160, 0.158)),
        smooth(0.55, 0.90, s.up + 0.10 * big),
    );
    // Brown above, in blotches with sharp borders like a map, white below.
    let brown = smooth(0.34, 0.44, s.up + 0.16 * big + 0.05 * mid);
    c = c.over(
        hue(vec3(0.110, 0.074, 0.050) * (1.0 + 0.25 * mid)),
        0.92 * brown,
    );
    let warp = vec3(mid, soft_noise(at * 21.0 + 7.0), 0.0) * 0.20;
    let (d, own) = grains(q * 24.0 + 1.6 * warp);
    let isle = smooth(0.50, 0.44, d) * smooth(0.30, 0.34, own + 0.20 * big);
    c = c.over(
        hue(vec3(0.290, 0.235, 0.175) * (1.0 + 0.30 * mid + 0.20 * (own - 0.6))),
        0.80 * isle * smooth(0.98, 0.80, s.up) * smooth(0.26, 0.42, s.up + 0.1 * big),
    );
    c = c.over(
        foil(vec3(0.62, 0.60, 0.55), 0.12),
        0.92 * smooth(0.40, 0.24, s.up + 0.12 * big + 0.04 * mid),
    );
    // A pale ring round the eye, and white lips.
    c = c.over(
        hue(vec3(0.62, 0.62, 0.60)),
        0.85 * smooth(1.55, 1.30, s.eye / 0.0205),
    );
    c = c.over(
        hue(vec3(0.66, 0.65, 0.62)),
        0.85 * smooth(0.034, 0.018, vec2(s.p.x, 0.8 * (s.p.y - 0.004)).length()),
    );
    // The hole that it breathes out of, before the breast fin.
    let hole = ((s.p - vec2(0.292, -0.030)) * vec2(2.1, 1.0)).length();
    c = c.over(
        hue(vec3(0.50, 0.46, 0.42)),
        0.8 * smooth(0.040, 0.034, hole),
    );
    c = c.over(
        hue(vec3(0.030, 0.028, 0.030)),
        0.92 * smooth(0.031, 0.027, hole),
    );
    // Torn pale clouds on the flank, and drops toward the rudder.
    let torn = smooth(
        0.12,
        0.30,
        soft_noise(at * vec2(9.0, 7.0) + 2.0) + 0.45 * mid,
    );
    c = c.over(
        hue(vec3(0.46, 0.47, 0.45)),
        0.20 * torn * smooth(0.95, 0.70, s.up),
    );
    let (d, own) = grains(q * 30.0);
    let hind = smooth(0.62, 0.86, s.p.x);
    c = c.over(
        hue(vec3(0.56, 0.56, 0.52)),
        0.75 * hind * smooth(0.40, 0.28, d + 0.08 * mid) * smooth(0.40, 0.6, own),
    );
    let (d, own) = grains(q * 95.0);
    c = c.over(
        hue(vec3(0.62, 0.62, 0.58)),
        0.6 * smooth(0.22, 0.14, d) * smooth(0.78, 0.86, own),
    );
    // Folds of hide where the rudder swings.
    let fold = ((s.p.x - 0.930 + 0.30 * (s.p.y + 0.05).powi(2)) * 330.0 + 1.2 * mid).sin();
    c.colour *= 1.0
        - 0.28 * smooth(0.0, 0.9, fold) * smooth(0.880, 0.905, s.p.x) * smooth(0.975, 0.950, s.p.x);
    // Hide like sandpaper over thick gristle, with shallow wrinkles.
    c.lift += 0.00035 * fine + 0.0006 * soft_noise(at * vec2(16.0, 44.0));
    c.colour *= 1.0 + 0.20 * fine;
    c
}

/// The striped marlin of Baja, lit up as it is when it hunts.
pub static MARLIN: Plan = Plan {
    name: "marlin",
    long: 2050.0,
    back: &[
        [0.0, 0.014],
        [0.004, 0.0165],
        [0.020, 0.020],
        [0.050, 0.027],
        [0.090, 0.037],
        [0.130, 0.047],
        [0.170, 0.061],
        [0.205, 0.076],
        [0.240, 0.090],
        [0.300, 0.101],
        [0.380, 0.099],
        [0.480, 0.092],
        [0.600, 0.080],
        [0.720, 0.062],
        [0.820, 0.045],
        [0.900, 0.030],
        [0.960, 0.021],
        [1.000, 0.020],
        [1.050, 0.022],
    ],
    belly: &[
        [0.0, 0.004],
        [0.004, 0.000],
        [0.020, -0.004],
        [0.060, -0.013],
        [0.110, -0.026],
        [0.160, -0.040],
        [0.220, -0.055],
        [0.300, -0.068],
        [0.400, -0.072],
        [0.520, -0.071],
        [0.640, -0.064],
        [0.760, -0.050],
        [0.860, -0.034],
        [0.930, -0.023],
        [0.980, -0.020],
        [1.050, -0.022],
    ],
    wide: &[
        [0.0, 0.0],
        [0.003, 0.0095],
        [0.02, 0.0125],
        [0.06, 0.019],
        [0.12, 0.030],
        [0.18, 0.040],
        [0.26, 0.047],
        [0.38, 0.048],
        [0.52, 0.045],
        [0.66, 0.037],
        [0.78, 0.027],
        [0.88, 0.018],
        [0.95, 0.012],
        [1.0, 0.008],
        [1.03, 0.001],
    ],
    full: 0.92,
    mouth: Mouth {
        cleft: &[
            [0.001, 0.008],
            [0.050, 0.004],
            [0.110, -0.004],
            [0.160, -0.014],
        ],
        gape: 0.012,
        lip: 0.0016,
        tip: 0.0,
        strap: &[[0.120, 0.000], [0.145, -0.007], [0.168, -0.015]],
        strap_wide: 0.0026,
        teeth: Teeth::None,
    },
    cover: &[
        [0.250, 0.046],
        [0.272, 0.028],
        [0.282, 0.004],
        [0.276, -0.022],
        [0.256, -0.044],
        [0.215, -0.056],
    ],
    ridge: &[
        [0.196, 0.034],
        [0.208, 0.008],
        [0.204, -0.018],
        [0.180, -0.036],
    ],
    crisp: 0.9,
    eye: Eye {
        kind: AnimalEye::Tuna,
        at: vec2(0.149, 0.020),
        open: 0.0132,
        bulge: 0.10,
    },
    nostrils: &[[0.122, 0.030, 0.0011], [0.127, 0.031, 0.0011]],
    side: &[
        [0.290, 0.040],
        [0.360, 0.024],
        [0.500, 0.012],
        [0.750, 0.005],
        [1.000, 0.000],
    ],
    scales: Scales {
        high: 0.0052,
        long: 1.6,
        rise: 0.012,
        jitter: 0.030,
        cheek: 0.0,
    },
    keel: [0.965, 0.022, 0.006],
    fins: &[
        Fin {
            seat: Seat::Back(0.252, 0.790),
            rim: &[
                [0.319, 0.190],
                [0.362, 0.234],
                [0.398, 0.252],
                [0.408, 0.226],
                [0.420, 0.194],
                [0.445, 0.174],
                [0.500, 0.152],
                [0.570, 0.132],
                [0.660, 0.108],
                [0.760, 0.076],
                [0.808, 0.056],
            ],
            rays: 42.0,
            spines: 42.0,
            cut: 0.045,
            bow: 0.05,
            dye: |u, v, ray| {
                let lit = smooth(0.35, 0.0, u);
                let c = vec3(0.012, 0.020, 0.105)
                    .lerp(vec3(0.080, 0.24, 0.72), 0.85 * lit * smooth(1.0, 0.2, v));
                web(c.lerp(vec3(0.03, 0.10, 0.40), 0.35 * ray), 0.24, ray)
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Back(0.880, 0.925),
            rim: &[
                [0.915, 0.056],
                [0.935, 0.052],
                [0.950, 0.040],
                [0.960, 0.026],
            ],
            rays: 6.0,
            dye: |_, _, ray| web(vec3(0.012, 0.018, 0.060), 0.1, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.690, 0.830),
            rim: &[
                [0.775, -0.142],
                [0.792, -0.140],
                [0.794, -0.110],
                [0.812, -0.078],
                [0.845, -0.050],
            ],
            rays: 15.0,
            dye: |_, v, ray| web(vec3(0.020, 0.035, 0.130) * (1.2 - 0.6 * v), 0.12, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.880, 0.920),
            rim: &[
                [0.915, -0.052],
                [0.932, -0.048],
                [0.946, -0.036],
                [0.955, -0.025],
            ],
            rays: 6.0,
            dye: |_, _, ray| web(vec3(0.015, 0.022, 0.070), 0.1, ray),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.158, 0.222],
                [1.122, 0.148],
                [1.075, 0.070],
                [1.052, 0.022],
                [1.048, 0.000],
                [1.052, -0.022],
                [1.075, -0.070],
                [1.118, -0.145],
                [1.150, -0.215],
            ],
            rays: 34.0,
            bow: 0.09,
            dye: |_, v, ray| web(vec3(0.012, 0.020, 0.075) * (1.1 - 0.4 * v), 0.05, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.282, 0.292, 0.20),
            rim: &[[0.470, -0.132], [0.474, -0.131], [0.470, -0.129]],
            rays: 3.0,
            dye: |_, _, ray| web(vec3(0.012, 0.018, 0.060), 0.0, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.284, -0.040),
                base: 0.030,
                off: 0.80,
                hang: 0.50,
                twist: 0.35,
            },
            rim: &[
                [0.226, -0.052],
                [0.200, -0.058],
                [0.150, -0.058],
                [0.098, -0.050],
                [0.046, -0.034],
            ],
            rays: 20.0,
            bow: 0.06,
            wave: vec2(0.002, 3.0),
            dye: |u, _, ray| {
                web(
                    vec3(0.46, 0.56, 0.72).lerp(vec3(0.05, 0.09, 0.20), smooth(0.10, 0.0, u)),
                    0.08,
                    ray,
                )
            },
            ..SOFT
        },
    ],
    dress: Dress {
        skull: Some(&MARLIN_SKULL),
        bill: [0.215, 0.0112],
        bill_colour: vec3(0.032, 0.050, 0.072),
        ..BARE
    },
    finlets: None,
    paint: marlin,
    inside: Inside {
        trunk: 12,
        tail: 12,
        red: 0.034,
        warm: false,
        fingers: 0,
        flesh: vec3(0.62, 0.36, 0.28),
        gas: 0.36,
        ..PERCH
    },
    stroke: Stroke {
        fast: 8.0,
        slow: 1.6,
        rate: 2.6,
        sweep: 0.42,
        turn: 3.2,
        ..RUNNER
    },
};

static MARLIN_SKULL: Skull = Skull {
    lips: [0.0024, 0.0026],
    plate: &[
        [0.1050, 0.0020, 0.0022],
        [0.1350, -0.0050, 0.0036],
        [0.1580, -0.0120, 0.0050],
        [0.1720, -0.0170, 0.0060],
    ],
    ring: (1.35, vec3(0.040, 0.055, 0.075)),
    spines: &[],
    edges: [1.0, 1.0],
    soft: 0.2,
    rays: 0.0,
};

fn marlin(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * 6.0);
    let mid = soft_noise(p * 26.0);
    let fine = soft_noise(p * 90.0);
    let up = s.up + 0.03 * cloud;
    let mut c = foil(vec3(0.62, 0.68, 0.72), 0.50);
    let back = smooth(0.16, 0.36, up + 0.05 * mid);
    c = c.over(foil(vec3(0.006, 0.014, 0.046), 0.14), back);
    c = c.over(
        foil(vec3(0.018, 0.085, 0.240), 0.28),
        0.55 * smooth(0.12, 0.24, up) * smooth(0.44, 0.28, up),
    );
    // Bars of light, each a string of spots, brightest in the middle.
    let trunk = smooth(0.0, 0.02, s.cover) * smooth(0.96, 0.90, p.x);
    let k = (p.x - 0.300 - 0.012 * (up - 0.5)) / 0.0590;
    let off = (k - k.round()) * 0.0590;
    let half = 0.0044 * (1.0 + 0.5 * mid + 0.35 * fine);
    let bar = smooth(half + 0.0035, half - 0.0020, off.abs()) * smooth(-0.6, 0.0, k);
    let reach = smooth(0.06, 0.24, up) * smooth(1.0, 0.92, up);
    c = c.over(
        foil(
            vec3(0.20, 0.55, 0.98)
                .lerp(vec3(0.62, 0.84, 0.98), smooth(0.55, 0.0, off.abs() / half)),
            0.34,
        ),
        0.80 * bar * reach * trunk * smooth(-0.75, -0.10, mid + 0.4 * fine),
    );
    // The head is bronze over silver, dark along the brow.
    let head = smooth(0.292, 0.222, p.x - 0.35 * (p.y - 0.04) + 0.010 * mid);
    c = c.over(
        foil(vec3(0.030, 0.060, 0.090), 0.25),
        head * smooth(0.44, 0.60, up),
    );
    c = c.over(
        foil(vec3(0.16, 0.46, 0.62), 0.55),
        0.9 * head * smooth(0.62, 0.46, up) * smooth(0.10, 0.22, up),
    );
    c = c.over(
        hue(vec3(0.020, 0.030, 0.055)),
        0.75 * smooth(
            0.034,
            0.014,
            ((p - vec2(0.152, 0.021)) * vec2(0.8, 1.1)).length(),
        ),
    );
    // A dusky stroke stands along the cheek behind the eye.
    let stroke =
        ((p - vec2(0.210 - 0.10 * (p.y - 0.005).powi(2) / 0.03, 0.006)) * vec2(1.0, 0.0)).length();
    c = c.over(
        foil(vec3(0.010, 0.022, 0.050), 0.18),
        0.9 * smooth(0.0085, 0.0045, stroke + 0.002 * mid)
            * smooth(0.040, 0.026, (p.y - 0.006).abs()),
    );
    c.colour *= 1.0 + 0.08 * cloud + 0.06 * fine;
    c
}
