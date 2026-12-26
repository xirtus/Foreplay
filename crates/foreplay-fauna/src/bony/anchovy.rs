//! The northern anchovy, small and slender, with its snout over its mouth. Its
//! schools feed everything on the west coast.

use super::open::{silver, web};
use super::{
    BARE, Eye, Fin, Inside, Mouth, PERCH, Plan, RUNNER, SOFT, Scales, Seat, Teeth, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::noise;
use crate::swim::Stroke;
use bevy_math::{vec2, vec3};
use foreplay_eyes::AnimalEye;

pub static NORTHERN: Plan = Plan {
    name: "anchovy",
    long: 112.0,
    back: &[
        [0.0, 0.0],
        [0.002, 0.0045],
        [0.008, 0.0100],
        [0.020, 0.0185],
        [0.040, 0.0275],
        [0.060, 0.0325],
        [0.080, 0.0360],
        [0.100, 0.0390],
        [0.140, 0.0425],
        [0.180, 0.0455],
        [0.220, 0.0485],
        [0.280, 0.0525],
        [0.360, 0.0535],
        [0.460, 0.0540],
        [0.560, 0.0540],
        [0.660, 0.0520],
        [0.760, 0.0480],
        [0.860, 0.0425],
        [0.940, 0.0385],
        [0.985, 0.0385],
        [1.030, 0.0420],
    ],
    belly: &[
        [0.0, -0.001],
        [0.002, -0.006],
        [0.008, -0.013],
        [0.020, -0.0220],
        [0.040, -0.0335],
        [0.060, -0.0440],
        [0.080, -0.0530],
        [0.100, -0.0610],
        [0.140, -0.0745],
        [0.180, -0.0850],
        [0.220, -0.0925],
        [0.280, -0.0985],
        [0.360, -0.1025],
        [0.460, -0.1045],
        [0.560, -0.1035],
        [0.660, -0.0980],
        [0.720, -0.0925],
        [0.800, -0.0735],
        [0.880, -0.0545],
        [0.950, -0.0455],
        [0.985, -0.0440],
        [1.030, -0.0480],
    ],
    wide: &[
        [0.0, 0.0],
        [0.003, 0.0055],
        [0.012, 0.0110],
        [0.03, 0.0175],
        [0.06, 0.0245],
        [0.10, 0.0300],
        [0.16, 0.0355],
        [0.24, 0.0405],
        [0.36, 0.0450],
        [0.50, 0.0455],
        [0.62, 0.0420],
        [0.75, 0.0330],
        [0.86, 0.0225],
        [0.94, 0.0135],
        [0.99, 0.0080],
        [1.03, 0.0010],
    ],
    full: 0.86,
    mouth: Mouth {
        cleft: &[
            [0.036, -0.0310],
            [0.070, -0.0410],
            [0.120, -0.0520],
            [0.170, -0.0600],
            [0.208, -0.0650],
        ],
        gape: 0.0,
        lip: 0.0016,
        tip: 0.040,
        strap: &[
            [0.040, -0.0275],
            [0.080, -0.0370],
            [0.130, -0.0470],
            [0.175, -0.0540],
            [0.206, -0.0600],
        ],
        strap_wide: 0.0062,
        teeth: Teeth::None,
    },
    cover: &[
        [0.232, 0.0400],
        [0.252, 0.0260],
        [0.270, 0.0060],
        [0.282, -0.0200],
        [0.287, -0.0450],
        [0.283, -0.0700],
        [0.262, -0.0890],
        [0.225, -0.0950],
    ],
    ridge: &[
        [0.190, 0.022],
        [0.206, 0.000],
        [0.218, -0.026],
        [0.222, -0.050],
        [0.214, -0.070],
    ],
    crisp: 0.70,
    eye: Eye {
        kind: AnimalEye::Anchovy,
        at: vec2(0.0895, 0.0035),
        open: 0.0290,
        bulge: 0.05,
    },
    nostrils: &[[0.0490, 0.0185, 0.0014], [0.0550, 0.0190, 0.0011]],
    // It has no line along its side.
    side: &[[1.400, 0.0], [1.500, 0.0]],
    scales: Scales {
        high: 0.0240,
        long: 0.74,
        rise: 0.014,
        jitter: 0.030,
        cheek: 0.0,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.535, 0.665),
            rim: &[
                [0.612, 0.150],
                [0.632, 0.142],
                [0.668, 0.104],
                [0.712, 0.072],
            ],
            rays: 16.0,
            dye: |_, _, ray| web(vec3(0.24, 0.25, 0.23), 0.85, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.690, 0.860),
            rim: &[
                [0.728, -0.142],
                [0.752, -0.130],
                [0.800, -0.099],
                [0.892, -0.068],
            ],
            rays: 22.0,
            dye: |_, _, ray| web(vec3(0.44, 0.45, 0.43), 0.85, ray),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.160, 0.098],
                [1.120, 0.063],
                [1.082, 0.022],
                [1.064, -0.003],
                [1.082, -0.030],
                [1.128, -0.066],
                [1.178, -0.092],
            ],
            rays: 19.0,
            dye: |_, v, ray| {
                web(
                    vec3(0.050, 0.046, 0.045).lerp(vec3(0.02, 0.02, 0.02), smooth(0.7, 1.0, v)),
                    0.35,
                    ray,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.478, 0.498, 0.25),
            rim: &[[0.526, -0.145], [0.542, -0.133], [0.543, -0.120]],
            rays: 7.0,
            dye: |_, _, ray| web(vec3(0.46, 0.47, 0.45), 0.85, ray),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.296, -0.0830),
                base: 0.016,
                off: 0.35,
                hang: 0.22,
                twist: 0.80,
            },
            rim: &[
                [0.124, 0.000],
                [0.120, -0.016],
                [0.092, -0.030],
                [0.060, -0.032],
            ],
            rays: 16.0,
            dye: |_, _, ray| web(vec3(0.42, 0.44, 0.42), 0.85, ray),
            ..SOFT
        },
    ],
    dress: BARE,
    finlets: None,
    paint: |s| {
        let cloud = soft_noise(s.p * vec2(6.0, 18.0));
        let body = smooth(0.0, 0.006, s.cover);
        let head = 1.0 - body;
        let high = s.up + 0.015 * cloud;
        let mut c = silver(vec3(0.75, 0.77, 0.79), 0.86);
        // Violet and blue over the silver where it turns up to the back, each
        // scale with its own share, then the dark back.
        let tooth = 0.05 * (s.edge - 0.5) * body;
        c = c.over(
            silver(vec3(0.24, 0.17, 0.56), 0.60),
            0.80 * smooth(0.60, 0.82, high + tooth),
        );
        c = c.over(
            silver(vec3(0.050, 0.050, 0.22), 0.35),
            0.85 * smooth(0.79, 0.88, high + tooth),
        );
        c = c.over(
            silver(vec3(0.004, 0.007, 0.010), 0.04),
            0.97 * smooth(0.85, 0.92, high + tooth),
        );
        // Dye runs down from the back and out over the tail.
        c = c.over(
            silver(vec3(0.16, 0.055, 0.22), 0.35),
            0.7 * smooth(
                0.925,
                1.0,
                s.p.x + 0.030 * cloud + 0.020 * soft_noise(s.p * 60.0),
            ),
        );
        // Skin like glass along the belly.
        c = c.over(
            silver(vec3(0.60, 0.58, 0.55), 0.45),
            0.5 * smooth(0.16, 0.06, high) * body,
        );
        c.colour *= 1.0 + body * (0.16 * (s.own - 0.5) - 0.14 * smooth(0.72, 0.98, s.edge));
        c.colour *= 1.0 + 0.14 * head * soft_noise(s.p * 40.0);
        // Whiter and quieter on the gill cover, rose at the corner of the jaws.
        c = c.over(silver(vec3(0.90, 0.92, 0.95), 0.52), 0.8 * head);
        let rose = ((s.p - vec2(0.178, -0.061)) / vec2(0.030, 0.0085)).length();
        c = c.over(
            silver(vec3(0.86, 0.46, 0.42), 0.5),
            0.55 * smooth(1.2, 0.4, rose),
        );
        // The snout is clear and dusky with a pale window before the eye.
        let snout = smooth(0.074, 0.048, s.p.x - 0.35 * (s.p.y - 0.01).max(-0.03));
        c = c.over(silver(vec3(0.014, 0.012, 0.013), 0.03), 0.95 * snout);
        let pane = ((s.p - vec2(0.036, -0.003)) / vec2(0.0120, 0.0150)).length()
            + 0.22 * soft_noise(s.p * 120.0);
        c = c.over(
            silver(vec3(0.62, 0.60, 0.42), 0.25),
            0.9 * smooth(1.10, 0.75, pane),
        );
        // A dusky line behind the lip, and the skull shining dark through the
        // nape in torn patches.
        let lip = (s.p.y + 0.0225 + 0.21 * (s.p.x - 0.040)).abs();
        c = c.over(
            silver(vec3(0.075, 0.066, 0.045), 0.2),
            0.85 * head
                * smooth(0.0052, 0.0014, lip + 0.0016 * soft_noise(s.p * 90.0))
                * smooth(0.034, 0.046, s.p.x)
                * smooth(0.185, 0.120, s.p.x),
        );
        let torn = soft_noise(s.p * vec2(38.0, 64.0)) + 0.4 * noise(s.p * 210.0);
        c = c.over(
            silver(vec3(0.010, 0.009, 0.012), 0.05),
            0.95 * smooth(
                0.024,
                0.032,
                s.p.y + 0.016 * torn + 0.16 * (s.p.x - 0.14).max(0.0),
            ) * smooth(0.122, 0.140, s.p.x)
                * smooth(0.236, 0.200, s.p.x),
        );
        c = c.over(
            silver(vec3(0.24, 0.19, 0.60), 0.60),
            0.75 * head
                * smooth(-0.15, 0.35, soft_noise(s.p * vec2(26.0, 44.0) + 3.0))
                * smooth(-0.008, 0.014, s.p.y + 0.10 * (s.p.x - 0.15))
                * smooth(0.135, 0.160, s.p.x),
        );
        // Black round the lids, open behind and below.
        let eye = s.p - vec2(0.0895, 0.0035);
        let rim = (eye.length() - 0.0315).abs();
        c = c.over(
            silver(vec3(0.008, 0.008, 0.010), 0.05),
            0.9 * smooth(0.0030, 0.0010, rim) * smooth(-0.9, 0.2, eye.normalize_or_zero().y + 0.6),
        );
        c
    },
    inside: Inside {
        trunk: 23,
        tail: 22,
        fingers: 18,
        throat: 13,
        loops: 2,
        gas: 0.30,
        red: 0.018,
        flesh: vec3(0.56, 0.36, 0.31),
        ..PERCH
    },
    stroke: Stroke {
        fast: 2.4,
        slow: 0.5,
        rate: 8.5,
        ..RUNNER
    },
};
