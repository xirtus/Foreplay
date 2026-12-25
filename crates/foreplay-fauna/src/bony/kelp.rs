//! Fishes of the kelp forests of California, from Monterey to Baja.

use super::photo::Photo;
use super::{
    Coat, Eye, Film, Fin, Inside, Mouth, PERCH, Plan, ROWER, SOFT, Scales, Seat, Spot, Teeth,
    grains, past, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::noise;
use crate::swim::Stroke;
use bevy_math::{Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

/// The garibaldi, whose orange is the brightest thing in the kelp; it is a
/// damselfish and guards a nest of red weed.
pub static GARIBALDI: Plan = {
    const AT: Photo = Photo {
        x: 0.0,
        y: -0.02,
        k: 1.03,
    };
    Plan {
        name: "garibaldi",
        long: 240.0,
        back: line![AT; [0.0, -0.018], [0.004, 0.004], [0.02, 0.034], [0.05, 0.074], [0.09, 0.110],
            [0.13, 0.142], [0.18, 0.174], [0.24, 0.201], [0.32, 0.219], [0.45, 0.218], [0.60, 0.194],
            [0.74, 0.140], [0.84, 0.084], [0.91, 0.050], [0.97, 0.042], [1.01, 0.044]],
        belly: line![AT; [0.0, -0.025], [0.006, -0.042], [0.03, -0.074], [0.07, -0.104], [0.13, -0.140],
            [0.20, -0.184], [0.28, -0.216], [0.38, -0.232], [0.50, -0.228], [0.62, -0.208], [0.72, -0.176],
            [0.80, -0.142], [0.87, -0.120], [0.93, -0.114], [0.97, -0.118], [1.01, -0.122]],
        wide: &[
            [0.0, 0.0],
            [0.004, 0.012],
            [0.02, 0.026],
            [0.06, 0.044],
            [0.12, 0.062],
            [0.22, 0.082],
            [0.34, 0.090],
            [0.48, 0.084],
            [0.62, 0.066],
            [0.76, 0.042],
            [0.88, 0.024],
            [0.96, 0.014],
            [1.0, 0.007],
            [1.03, 0.001],
        ],
        full: 0.86,
        mouth: Mouth {
            cleft: line![AT; [0.001, -0.022], [0.020, -0.036], [0.045, -0.050], [0.060, -0.057]],
            gape: 0.10,
            lip: 0.0075,
            tip: 0.001,
            strap: &[],
            strap_wide: 0.0,
            teeth: Teeth::Cones(12, 0.0034),
        },
        cover: line![AT; [0.225, 0.110], [0.258, 0.072], [0.276, 0.022], [0.279, -0.035], [0.266, -0.090],
            [0.235, -0.140], [0.180, -0.166]],
        ridge: line![AT; [0.185, 0.070], [0.202, 0.020], [0.202, -0.040], [0.185, -0.095], [0.150, -0.130]],
        crisp: 0.55,
        eye: Eye {
            kind: AnimalEye::Garibaldi,
            at: AT.at(0.121, 0.040),
            open: 0.0255,
            bulge: 0.12,
        },
        nostrils: &[[0.066, 0.058, 0.0030]],
        side: line![AT; [0.250, 0.120], [0.34, 0.152], [0.48, 0.150], [0.62, 0.122], [0.74, 0.080], [0.80, 0.050]],
        scales: Scales {
            high: 0.040,
            long: 0.66,
            rise: 0.009,
            jitter: 0.026,
            cheek: 0.35,
        },
        keel: [0.0; 3],
        fins: &[
            Fin {
                seat: Seat::Back(0.25, 0.90),
                rim: line![AT; [0.275, 0.238], [0.35, 0.264], [0.45, 0.274], [0.58, 0.258], [0.72, 0.236],
                    [0.84, 0.232], [0.945, 0.222], [1.015, 0.186], [0.995, 0.124], [0.930, 0.060]],
                rays: 27.0,
                spines: 12.0,
                cut: 0.05,
                dye: |u, v, ray| orange(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Belly(0.63, 0.885),
                rim: line![AT; [0.690, -0.222], [0.79, -0.240], [0.89, -0.262], [0.965, -0.268], [0.965, -0.225],
                    [0.920, -0.165], [0.880, -0.128]],
                rays: 15.0,
                spines: 2.0,
                cut: 0.04,
                dye: |u, v, ray| orange(u, v, ray),
                ..SOFT
            },
            Fin {
                rim: line![AT; [1.205, 0.108], [1.272, 0.096], [1.280, 0.050], [1.222, -0.004], [1.138, -0.042],
                    [1.222, -0.086], [1.282, -0.134], [1.274, -0.182], [1.206, -0.194]],
                rays: 18.0,
                dye: |u, v, ray| orange(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Pelvic(0.335, 0.385, 0.40),
                rim: &[
                    [0.500, -0.345],
                    [0.520, -0.352],
                    [0.510, -0.310],
                    [0.480, -0.270],
                    [0.445, -0.240],
                ],
                rays: 6.0,
                spines: 1.0,
                cut: 0.03,
                dye: |u, v, ray| orange(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Breast {
                    at: AT.at(0.290, -0.066),
                    base: 0.066,
                    off: 0.62,
                    hang: 0.62,
                    twist: 0.55,
                },
                rim: &[
                    [0.215, 0.040],
                    [0.250, 0.006],
                    [0.262, -0.045],
                    [0.240, -0.100],
                    [0.190, -0.140],
                    [0.125, -0.150],
                    [0.070, -0.130],
                ],
                rays: 20.0,
                dye: |u, v, ray| orange(u, v, ray),
                ..SOFT
            },
        ],
        dress: super::BARE,
        finlets: None,
        paint: |s| {
            let cloud = soft_noise(s.p * 8.0);
            let fine = soft_noise(s.p * 90.0);
            let deep = smooth(0.55, 0.95, s.up + 0.10 * cloud);
            let base = vec3(0.93, 0.128, 0.002).lerp(vec3(0.86, 0.084, 0.002), deep);
            let gold = vec3(0.95, 0.165, 0.003);
            let mut c = Coat {
                silver: 0.02,
                rough: 0.36,
                ..Coat::dull(base * (1.0 + 0.08 * cloud + 0.05 * fine))
            };
            let face = smooth(0.0, -0.09, s.cover) * smooth(0.95, 0.4, s.up);
            c.colour = c
                .colour
                .lerp(gold, 0.6 * face.max(smooth(0.35, 0.10, s.up)));
            // Hems of the scales are a shade redder.
            let hem = smooth(0.70, 0.98, s.edge) * smooth(-0.01, 0.01, s.cover);
            c.colour *= Vec3::ONE.lerp(vec3(0.98, 0.88, 0.9), hem);
            c.colour *= 1.0 + 0.05 * (s.own - 0.5);
            let lips = smooth(0.030, 0.012, s.p.x);
            c.colour = c.colour.lerp(vec3(0.82, 0.30, 0.050), 0.6 * lips);
            c
        },
        inside: Inside {
            trunk: 11,
            loops: 2,
            fingers: 3,
            gas: 0.30,
            flesh: vec3(0.58, 0.30, 0.22),
            ..PERCH
        },
        stroke: Stroke { fast: 1.2, ..ROWER },
    }
};

fn orange(u: f32, v: f32, ray: f32) -> Film {
    let edge = smooth(0.80, 1.0, v);
    Film {
        colour: vec3(0.93, 0.125, 0.002).lerp(vec3(0.84, 0.080, 0.002), 0.8 * edge + 0.1 * u)
            * (0.85 + 0.28 * ray),
        clear: (0.10 + 0.16 * v) * (1.0 - 0.75 * ray),
    }
}

/// The vermilion rockfish of the reefs off Monterey, one of some sixty kinds
/// there; some of them live for a hundred years.
pub static VERMILION: Plan = {
    const AT: Photo = Photo {
        x: 0.008,
        y: -0.112,
        k: 0.99,
    };
    Plan {
        name: "rockfish",
        long: 400.0,
        back: line![AT; [0.008, -0.108], [0.014, -0.090], [0.030, -0.068], [0.060, -0.040], [0.100, -0.008],
            [0.150, 0.030], [0.200, 0.062], [0.270, 0.096], [0.350, 0.114], [0.450, 0.120], [0.550, 0.114],
            [0.650, 0.098], [0.750, 0.068], [0.850, 0.022], [0.930, -0.014], [1.000, -0.020], [1.050, -0.016]],
        belly: line![AT; [0.008, -0.118], [0.014, -0.136], [0.040, -0.164], [0.080, -0.195], [0.130, -0.226],
            [0.200, -0.250], [0.300, -0.262], [0.400, -0.262], [0.500, -0.258], [0.600, -0.255], [0.700, -0.244],
            [0.800, -0.208], [0.900, -0.176], [1.000, -0.165], [1.050, -0.170]],
        wide: &[
            [0.0, 0.0],
            [0.004, 0.012],
            [0.02, 0.028],
            [0.06, 0.050],
            [0.12, 0.072],
            [0.20, 0.090],
            [0.30, 0.098],
            [0.45, 0.090],
            [0.60, 0.070],
            [0.75, 0.045],
            [0.88, 0.026],
            [0.96, 0.015],
            [1.0, 0.007],
            [1.03, 0.001],
        ],
        full: 0.84,
        mouth: Mouth {
            cleft: line![AT; [0.009, -0.114], [0.035, -0.132], [0.070, -0.153], [0.106, -0.173]],
            gape: 0.14,
            lip: 0.0060,
            tip: 0.002,
            strap: line![AT; [0.045, -0.122], [0.080, -0.142], [0.115, -0.163], [0.142, -0.181]],
            strap_wide: 0.0135,
            teeth: Teeth::Cones(34, 0.0010),
        },
        cover: line![AT; [0.245, -0.010], [0.285, -0.050], [0.305, -0.100], [0.298, -0.150], [0.270, -0.195],
            [0.230, -0.225], [0.180, -0.238]],
        ridge: line![AT; [0.190, -0.030], [0.212, -0.080], [0.210, -0.135], [0.188, -0.185], [0.145, -0.212]],
        crisp: 0.85,
        eye: Eye {
            kind: AnimalEye::Rockfish,
            at: AT.at(0.103, -0.068),
            open: 0.0265,
            bulge: 0.18,
        },
        nostrils: &[[0.056, 0.058, 0.0030], [0.064, 0.063, 0.0022]],
        side: line![AT; [0.270, 0.048], [0.400, 0.026], [0.550, -0.018], [0.700, -0.062], [0.850, -0.095],
            [1.000, -0.094]],
        scales: Scales {
            high: 0.0185,
            long: 0.72,
            rise: 0.060,
            jitter: 0.090,
            cheek: 0.55,
        },
        keel: [0.0; 3],
        fins: &[
            Fin {
                seat: Seat::Back(0.262, 0.655),
                rim: line![AT; [0.32, 0.178], [0.385, 0.210], [0.455, 0.224], [0.525, 0.218], [0.600, 0.194],
                    [0.650, 0.172], [0.700, 0.142]],
                rays: 13.0,
                spines: 13.0,
                cut: 0.48,
                bow: 0.05,
                dye: |_, v, ray| Film {
                    colour: vec3(0.62, 0.105, 0.020)
                        .lerp(vec3(0.70, 0.40, 0.30), 0.8 * smooth(0.5, 1.0, v) * ray)
                        * (0.8 + 0.3 * ray),
                    clear: 0.35 * (1.0 - ray),
                },
                ..SOFT
            },
            Fin {
                seat: Seat::Back(0.660, 0.930),
                rim: line![AT; [0.745, 0.128], [0.815, 0.158], [0.890, 0.152], [0.955, 0.108], [0.990, 0.045],
                    [0.985, -0.010]],
                rays: 14.0,
                dye: |u, v, ray| red(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Belly(0.690, 0.880),
                rim: line![AT; [0.770, -0.262], [0.860, -0.290], [0.945, -0.302], [0.990, -0.292], [0.975, -0.245],
                    [0.925, -0.190]],
                rays: 10.0,
                spines: 3.0,
                cut: 0.18,
                dye: |u, v, ray| red(u, v, ray),
                ..SOFT
            },
            Fin {
                rim: line![AT; [1.195, 0.108], [1.232, 0.086], [1.246, 0.030], [1.250, -0.040], [1.258, -0.105],
                    [1.262, -0.160], [1.230, -0.190]],
                rays: 17.0,
                bow: 0.05,
                dye: |u, v, ray| red(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Pelvic(0.350, 0.405, 0.42),
                rim: line![AT; [0.480, -0.420], [0.515, -0.445], [0.522, -0.400], [0.510, -0.350], [0.480, -0.300]],
                rays: 6.0,
                spines: 1.0,
                cut: 0.10,
                dye: |u, v, ray| red(u, v, ray),
                ..SOFT
            },
            Fin {
                seat: Seat::Breast {
                    at: AT.at(0.320, -0.150),
                    base: 0.074,
                    off: 0.58,
                    hang: 0.30,
                    twist: 0.50,
                },
                rim: &[
                    [0.215, 0.050],
                    [0.250, 0.016],
                    [0.262, -0.030],
                    [0.242, -0.078],
                    [0.200, -0.112],
                    [0.145, -0.128],
                    [0.090, -0.122],
                ],
                rays: 17.0,
                dye: |u, v, ray| red(u, v, ray),
                ..SOFT
            },
        ],
        dress: super::BARE,
        finlets: None,
        paint: vermilion,
        inside: Inside {
            trunk: 11,
            tail: 15,
            fingers: 9,
            throat: 7,
            ..PERCH
        },
        stroke: Stroke {
            row: 0.5,
            fast: 1.8,
            ..ROWER
        },
    }
};

fn red(u: f32, v: f32, ray: f32) -> Film {
    let dusk = smooth(0.1, 0.6, noise(vec2(u * 6.0, v * 5.0)) + 0.5 * v - 0.25);
    Film {
        colour: vec3(0.80, 0.090, 0.018).lerp(vec3(0.42, 0.045, 0.020), 0.7 * dusk * (1.0 - ray))
            * (0.80 + 0.30 * ray),
        clear: (0.20 + 0.25 * v) * (1.0 - 0.75 * ray),
    }
}

fn vermilion(s: &Spot) -> Coat {
    let p = s.p;
    let cloud = soft_noise(p * 7.0);
    let mottle = soft_noise(p * 42.0 + 0.8 * soft_noise(p * 90.0));
    let coat = |colour: Vec3| Coat {
        silver: 0.12,
        play: 0.1,
        rough: 0.38,
        ..Coat::dull(colour)
    };
    let mut c = coat(vec3(0.82, 0.105, 0.016) * (1.0 + 0.10 * cloud));
    // Gold down the flank, sown with orange scales; grey clouds on the back.
    c = c.over(
        coat(vec3(0.90, 0.205, 0.024)),
        0.9 * smooth(
            -0.05,
            0.35,
            mottle + 0.7 * (0.5 - (s.up - 0.52).abs() * 3.0),
        ),
    );
    let high = smooth(0.62, 0.92, s.up + 0.08 * cloud);
    c = c.over(
        coat(vec3(0.60, 0.060, 0.014)),
        0.8 * high * smooth(-0.35, 0.15, mottle),
    );
    c = c.over(
        coat(vec3(0.27, 0.17, 0.125)),
        0.75 * high * smooth(0.10, 0.42, soft_noise(p * 24.0 + 9.0)),
    );
    c = c.over(coat(vec3(0.80, 0.42, 0.28)), 0.8 * smooth(0.24, 0.08, s.up));
    // The line of the side stands clear and pale.
    let line = (-(s.arc / 0.0105).powi(2)).exp() * smooth(0.0, 0.05, s.cover);
    c = c.over(coat(vec3(0.72, 0.42, 0.30)), 0.8 * line);
    // Grey over the head, with orange bars that run out from the eye.
    let head = smooth(0.012, -0.012, s.cover);
    let ash = smooth(
        -0.15,
        0.35,
        soft_noise(p * 30.0 + 3.0) + 0.7 * (s.up - 0.55),
    );
    let mut h = coat(vec3(0.72, 0.080, 0.022)).over(coat(vec3(0.27, 0.135, 0.110)), 0.72 * ash);
    let ray =
        |line: &[[f32; 2]]| smooth(0.012, 0.005, past(line, p).abs() + 0.004 * noise(p * 80.0));
    let bars = ray(&[[0.118, 0.030], [0.190, 0.008], [0.262, -0.008]])
        .max(ray(&[[0.112, 0.018], [0.165, -0.030], [0.225, -0.062]]))
        .max(ray(&[[0.100, 0.075], [0.145, 0.098], [0.200, 0.130]]));
    h = h.over(coat(vec3(0.86, 0.150, 0.028)), 0.85 * bars);
    h = h.over(coat(vec3(0.52, 0.22, 0.16)), 0.7 * smooth(0.30, 0.12, s.up));
    c = c.over(h, head);
    // Fine dark grains.
    let (d, own) = grains(s.q * 330.0);
    c.colour *=
        1.0 - 0.35 * smooth(0.36, 0.18, d) * smooth(0.45, 0.8, own) * smooth(0.2, 0.5, s.up);
    let hem = smooth(0.62, 0.98, s.edge);
    c.colour *= 1.0 + 0.16 * (s.own - 0.5) - 0.14 * hem * smooth(-0.02, 0.02, s.cover);
    c
}
