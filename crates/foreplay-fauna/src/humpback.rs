//! A humpback whale and her calf, on the plan of the blue whale. Measured on
//! photographs of living ones (iNaturalist, looked at only).

use crate::coat::smooth;
use crate::garibaldi::{along, noise};
use crate::swim::{Stroke, water};
use crate::whale::{Blade, Fin, Line, Rorqual, Spot, bump};
use bevy_math::{Vec2, Vec3, vec2, vec3};

const BACK: &Line = &[
    [0.0, -0.0235],
    [0.0015, -0.0192],
    [0.004, -0.0165],
    [0.010, -0.0125],
    [0.020, -0.0055],
    [0.060, 0.0100],
    [0.099, 0.0230],
    [0.139, 0.0330],
    [0.169, 0.0385],
    [0.199, 0.0415],
    [0.238, 0.0455],
    [0.268, 0.0485],
    [0.320, 0.0560],
    [0.400, 0.0665],
    [0.480, 0.0725],
    [0.540, 0.0735],
    [0.590, 0.0725],
    [0.630, 0.0690],
    [0.680, 0.0580],
    [0.740, 0.0465],
    [0.800, 0.0375],
    [0.860, 0.0290],
    [0.920, 0.0200],
    [0.965, 0.0110],
    [1.0, 0.0018],
];
const BELLY: &Line = &[
    [0.0, -0.0245],
    [0.0015, -0.0288],
    [0.004, -0.0318],
    [0.010, -0.0360],
    [0.020, -0.0435],
    [0.032, -0.0480],
    [0.060, -0.0520],
    [0.099, -0.0570],
    [0.139, -0.0640],
    [0.169, -0.0700],
    [0.200, -0.0770],
    [0.250, -0.0885],
    [0.330, -0.1050],
    [0.420, -0.1160],
    [0.520, -0.1150],
    [0.620, -0.0960],
    [0.710, -0.0720],
    [0.790, -0.0490],
    [0.860, -0.0310],
    [0.920, -0.0200],
    [0.965, -0.0105],
    [1.0, -0.0018],
];
const WIDE: &Line = &[
    [0.0, 0.0006],
    [0.0015, 0.0062],
    [0.004, 0.0100],
    [0.014, 0.0175],
    [0.033, 0.0285],
    [0.070, 0.0415],
    [0.120, 0.0520],
    [0.160, 0.0590],
    [0.200, 0.0675],
    [0.250, 0.0790],
    [0.320, 0.0890],
    [0.420, 0.0940],
    [0.520, 0.0885],
    [0.620, 0.0740],
    [0.710, 0.0545],
    [0.800, 0.0320],
    [0.870, 0.0170],
    [0.920, 0.0100],
    [0.960, 0.0068],
    [1.0, 0.0030],
];
/// The line climbs evenly almost to the eye, then turns over and drops steeply
/// in front of it.
const LIPS: &Line = &[
    [0.0, -0.0240],
    [0.010, -0.0165],
    [0.040, -0.0137],
    [0.060, -0.0115],
    [0.099, -0.0060],
    [0.139, 0.0018],
    [0.159, 0.0034],
    [0.173, -0.0005],
    [0.184, -0.0105],
    [0.191, -0.0225],
    [0.196, -0.0365],
];

pub static HUMPBACK: Rorqual = Rorqual {
    back: BACK,
    belly: BELLY,
    wide: WIDE,
    lips: LIPS,
    corner: 0.196,
    look: vec2(0.2010, -0.0295),
    ball: 0.0038,
    pleats: 13.0,
    gorge: 0.0030,
    smooth: 0.55,
    furrow: vec3(0.026, 0.026, 0.030),
    arm: vec3(0.295, -0.060, 0.074),
    coat,
    fins,
    reach: |q, side| {
        let o = q.y;
        vec3(
            q.x,
            -0.060 - 0.66 * o - 0.55 * o * o,
            side * (0.074 + 0.76 * o - 0.80 * o * o),
        )
    },
    edge,
    dye,
    long: [13_500.0, 5_200.0],
    stroke: [
        Stroke {
            fast: 5.0,
            slow: 1.5,
            rate: 0.32,
            sweep: 0.95,
            lag: 0.55,
            row: 0.12,
            turn: 0.30,
            rises: true,
        },
        Stroke {
            fast: 4.2,
            slow: 1.3,
            rate: 0.50,
            sweep: 0.95,
            lag: 0.55,
            row: 0.12,
            turn: 0.42,
            rises: true,
        },
    ],
    ways: [&water::HUMPBACK, &water::BLUE_WHALE_CALF],
};

/// A knob as big as a fist wherever one stiff hair grows: where along a row
/// with one each `step`, and how far from it `off` lies.
fn knob(x: f32, off: f32, step: f32, seed: f32) -> f32 {
    let k = (x / step).round();
    let luck = |s: f32| noise(vec2(k * 3.7 + s, seed));
    let at = vec2((k + 0.28 * luck(1.0)) * step, 0.0030 * luck(5.0));
    (0.8 + 0.3 * luck(9.0)) * bump((vec2(x, off) - at).length(), 0.0034)
}

/// Barnacles: crowns that stand out, with a dark mouth in the middle. How far
/// out, how bright, from places a `crowd` of them holds.
fn crowns(q: Vec2, crowd: f32) -> [f32; 2] {
    let cell = (q * 135.0).floor();
    let luck = |s: f32| noise(cell * 2.73 + s);
    if luck(2.0) > crowd * 1.7 - 0.85 {
        return [0.0, 0.0];
    }
    let at = (cell + 0.5 + 0.25 * vec2(luck(1.0), luck(5.0))) / 135.0;
    let r = (q - at).length() / (0.0030 * (1.0 + 0.3 * luck(7.0)));
    let ribs = 0.85 + 0.15 * ((q - at).to_angle() * 6.0).sin();
    let body = smooth(1.0, 0.72, r) * ribs;
    [
        body * (1.0 - 0.7 * smooth(0.45, 0.25, r)),
        body * (1.0 - 0.9 * smooth(0.40, 0.25, r)),
    ]
}

/// Rings that fallen barnacles leave, and round specks: how strong.
fn rings(q: Vec2, many: f32) -> [f32; 2] {
    let one = |scale: f32, s: f32| {
        let cell = (q * scale).floor();
        let luck = |k: f32| noise(cell * 3.17 + k + s);
        let at = (cell + 0.5 + 0.42 * vec2(luck(1.0), luck(5.0))) / scale;
        let d = (q - at) * vec2(0.85, 1.0);
        (
            luck(9.0) + 0.5 * noise(q * 31.0 + s),
            d.length() * scale,
            0.22 + 0.17 * luck(3.0),
        )
    };
    let (l, d, r) = one(105.0, 0.0);
    let ring = if l < many - 0.55 {
        bump(d - r, 0.075)
    } else {
        0.0
    };
    let (l, d, r) = one(150.0, 40.0);
    let speck = if l < many - 0.10 {
        smooth(r, 0.75 * r, d)
    } else {
        0.0
    };
    [ring, speck]
}

const NIGHT: Vec3 = vec3(0.0165, 0.0185, 0.0205);
const SNOW: Vec3 = vec3(0.560, 0.590, 0.590);

/// Black above, and white below up to a ragged border; knobs on both jaws.
fn coat(s: Spot) -> (Vec3, f32) {
    let Vec3 { x, y, z } = s.at;
    let up = s.f.sin();
    // Laid flat, so that the pattern is as large everywhere.
    let q = vec2(x, s.f * 0.090 + 0.9 * s.side);
    let warp = vec2(noise(q * 24.0), noise(q * 24.0 + 17.0)) * 0.009;
    let p = q + warp;
    let clouds = noise(p * vec2(18.0, 26.0)) + 0.6 * noise(p * vec2(55.0, 70.0));
    let blots = noise(p * vec2(120.0, 150.0)) + 0.7 * noise(p * vec2(280.0, 330.0));
    let grain = noise(p * 700.0);
    let mut c = NIGHT * (1.25 + 0.35 * clouds + 0.18 * blots + 0.10 * grain);

    // How far up the white goes, by the sine of the way round.
    let border = along(
        &[
            [0.0, -1.30],
            [0.05, -1.05],
            [0.13, -0.80],
            [0.20, -0.74],
            [0.27, -0.70],
            [0.315, 0.00],
            [0.36, 0.16],
            [0.45, 0.02],
            [0.55, -0.02],
            [0.65, 0.10],
            [0.73, 0.18],
            [0.80, -0.20],
            [0.86, -1.10],
            [1.0, -1.30],
        ],
        x,
    );
    let rag = 0.16 * noise(p * vec2(22.0, 30.0) + 7.0)
        + 0.09 * noise(p * vec2(70.0, 95.0) + 3.0)
        + 0.04 * noise(p * vec2(240.0, 320.0));
    let white = smooth(0.055, -0.055, up - border - rag);
    // The sweep behind the eye.
    let e = vec2(x - 0.241, y + 0.034 + 0.10 * (x - 0.241)) / vec2(0.022, 0.0125);
    let e = e
        + 0.55 * vec2(noise(q * 70.0 + 9.0), noise(q * 70.0 + 29.0))
        + 0.25 * vec2(noise(q * 230.0), noise(q * 230.0 + 5.0));
    let white = white.max(0.85 * smooth(1.05, 0.70, e.length()));
    let [ring, speck] = rings(
        q,
        0.10 + 0.35 * noise(q * 14.0 + 3.0)
            + 0.20 * smooth(0.20, 0.17, x) * smooth(0.004, -0.004, y - along(LIPS, x.min(0.196))),
    );
    let soft = SNOW * (1.0 + 0.06 * clouds + 0.05 * blots);
    c = c.lerp(soft, white);
    c = c.lerp(NIGHT * 1.6, 0.85 * speck * white);
    c = c.lerp(vec3(0.30, 0.32, 0.33), 0.34 * ring * (1.0 - white));
    // Long scratches.
    let scratch = noise(p * vec2(9.0, 330.0) + 60.0) * noise(p * vec2(26.0, 34.0) + 3.0);
    c = c.lerp(
        vec3(0.25, 0.27, 0.28),
        0.20 * smooth(0.34, 0.60, scratch) * (1.0 - white),
    );

    let mut lift = 0.00010 * blots + 0.00005 * grain;
    // Two folds run from under the lip down to the corner of the jaw.
    for (row, deep) in [
        (
            [
                [0.131, -0.0150],
                [0.146, -0.0180],
                [0.162, -0.0270],
                [0.178, -0.0420],
            ],
            0.0011,
        ),
        (
            [
                [0.124, -0.0165],
                [0.141, -0.0205],
                [0.157, -0.0310],
                [0.172, -0.0455],
            ],
            0.0008,
        ),
    ] {
        let there = smooth(row[0][0] - 0.002, row[0][0] + 0.008, x)
            * smooth(row[3][0], row[3][0] - 0.010, x);
        lift -= deep * there * bump(y - along(&row, x), 0.0013);
    }
    // Knobs: a row on the ridge, two on each side of it, two on the lower lip.
    let lip = along(LIPS, x.min(0.196));
    let head = smooth(0.010, 0.022, x) * smooth(0.158, 0.146, x);
    let mut knobs = 0.0f32;
    if x < 0.170 && y > lip + 0.0012 {
        let wide = along(WIDE, x);
        knobs = knob(x, z, 0.0235, 1.0)
            .max(knob(x + 0.010, z - 0.46 * wide, 0.0215, 2.0 + s.side))
            .max(knob(x, z - 0.80 * wide, 0.0195, 5.0 + s.side));
    } else if x < 0.170 {
        knobs = knob(x, y - lip + 0.0125, 0.0185, 8.0 + s.side)
            .max(0.9 * knob(x + 0.009, y - lip + 0.0245, 0.0240, 11.0 + s.side));
    }
    lift += 0.0025 * head * knobs;
    c = c.lerp(NIGHT * 1.9, 0.5 * head * knobs);
    // Barnacles crowd on the chin and on the tips of the knobs.
    let chin = smooth(0.034, 0.010, x) * smooth(0.004, 0.010, x);
    let throat = 0.10 * smooth(-0.55, -0.90, up) * smooth(0.02, 0.05, x) * smooth(0.22, 0.10, x);
    let crowd = (0.62 * chin)
        .max(throat)
        .max(0.30 * head * smooth(0.3, 0.8, knobs));
    // At the tip the way round is short.
    let round = if x < 0.036 {
        along(WIDE, x).max(0.004)
    } else {
        0.090
    };
    let [out, bright] = crowns(
        vec2(x, s.f * round + 0.9 * s.side),
        crowd * smooth(0.24, 0.20, x) + 0.10 * smooth(0.1, 0.6, clouds) * smooth(0.25, 0.1, x),
    );
    lift += 0.0022 * out;
    c = c.lerp(
        vec3(0.420, 0.350, 0.265) * (1.0 + 0.2 * blots),
        0.92 * bright,
    );
    (c, lift)
}

/// Knobs along the front of the flippers, two of them large; a ragged rear
/// edge of the flukes.
fn edge(kind: Fin, u: f32, v: f32) -> f32 {
    match kind {
        Fin::Back => 0.0,
        Fin::Flipper(side) => {
            let front = smooth(0.40, 0.0, u);
            let row: f32 = [
                (0.30, 1.35),
                (0.40, 0.55),
                (0.485, 0.75),
                (0.565, 0.60),
                (0.655, 1.25),
                (0.735, 0.70),
                (0.805, 0.80),
                (0.865, 0.65),
                (0.920, 0.60),
                (0.965, 0.45),
            ]
            .into_iter()
            .map(|(at, tall)| tall * bump(v - at - 0.006 * side, 0.021))
            .sum();
            let rear = smooth(0.7, 1.0, u) * smooth(0.25, 0.4, v);
            -0.0082 * front * row + 0.0022 * rear * (v * 46.0 + side).sin()
        }
        Fin::Fluke(side) => {
            let rear = smooth(0.82, 1.0, u) * smooth(0.06, 0.16, v) * smooth(0.99, 0.90, v);
            let q = vec2(v * 34.0, 7.0 * side);
            rear * (0.0032 * noise(q) + 0.0022 * noise(q * 2.7 + 5.0))
        }
    }
}

fn dye(kind: Fin, face: f32, q: Vec2, Vec2 { x: u, y: v }: Vec2) -> Vec3 {
    let warp = vec2(noise(q * 36.0), noise(q * 36.0 + 9.0)) * 0.014;
    let p = q + warp;
    let cloud = noise(p * vec2(30.0, 24.0) + 5.0) + 0.5 * noise(p * 90.0);
    let grain = noise(p * 400.0);
    let night = NIGHT * (1.3 + 0.4 * cloud + 0.12 * grain);
    let snow = SNOW * (1.0 + 0.05 * cloud + 0.04 * grain);
    let root = |side: f32, at: Vec3, f: f32| coat(Spot { at, f, side }).0;
    match kind {
        Fin::Back => night,
        Fin::Flipper(side) => {
            let [ring, speck] = rings(q + 0.3 * side, 0.05 + 0.4 * cloud);
            // White beneath; above it runs in from the front edge and the tip.
            let far = if face < 0.0 {
                smooth(0.14, 0.26, v + 0.10 * cloud)
            } else {
                let from = 0.72 * smooth(0.16, 0.02, u) * smooth(0.12, 0.40, v) + 1.1 * (v - 0.62);
                smooth(-0.04, 0.10, from + 0.22 * cloud)
            };
            let c = night.lerp(snow, far);
            let c = c.lerp(NIGHT * 1.5, 0.8 * speck * far);
            let c = c.lerp(vec3(0.30, 0.32, 0.33), 0.5 * ring * (1.0 - far));
            // Barnacles sit on its knobs.
            let front = smooth(0.12, 0.0, u) * smooth(0.45, 0.70, v);
            let [_, bright] = crowns(q * 1.0 + 3.0, 0.75 * front);
            let c = c.lerp(vec3(0.42, 0.35, 0.265), 0.9 * bright);
            // The hide of the flank runs out over its root.
            c.lerp(night, smooth(0.30, 0.10, v + 0.08 * cloud))
        }
        Fin::Fluke(side) => {
            let [ring, speck] = rings(q + 0.7 * side, 0.18 + 0.35 * cloud);
            let hem = smooth(0.05, 0.16, u + 0.05 * cloud)
                * smooth(0.99, 0.90, u + 0.05 * cloud)
                * smooth(0.98, 0.86, v)
                * smooth(0.10, 0.30, v + 0.12 * cloud - 0.10 * (u - 0.5));
            let far = if face < 0.0 { hem } else { 0.0 };
            let c = night.lerp(snow, far);
            let c = c.lerp(NIGHT * 1.5, 0.85 * speck * far);
            let c = c.lerp(vec3(0.30, 0.32, 0.33), 0.55 * ring * (1.0 - far));
            c.lerp(
                root(side, vec3(q.x.min(0.99), 0.0, 0.004), 0.2),
                smooth(0.26, 0.08, v + 0.06 * cloud),
            )
        }
    }
}

/// Its five fins; no whale has longer flippers.
#[must_use]
pub fn fins() -> Vec<Blade> {
    let mut all = vec![Blade {
        lead: &[
            [0.570, 0.0660],
            [0.588, 0.0760],
            [0.604, 0.0830],
            [0.617, 0.0885],
            [0.6270, 0.0918],
            [0.6325, 0.0920],
        ],
        trail: &[
            [0.652, 0.0600],
            [0.643, 0.0690],
            [0.6370, 0.0760],
            [0.6345, 0.0830],
            [0.6350, 0.0880],
            [0.6365, 0.0905],
        ],
        kind: Fin::Back,
        thick: 0.0075,
    }];
    for side in [1.0f32, -1.0] {
        all.push(Blade {
            lead: &[
                [0.262, -0.020],
                [0.267, 0.010],
                [0.282, 0.050],
                [0.304, 0.100],
                [0.330, 0.158],
                [0.358, 0.215],
                [0.386, 0.262],
                [0.408, 0.288],
                [0.4200, 0.2965],
            ],
            trail: &[
                [0.330, -0.020],
                [0.332, 0.010],
                [0.350, 0.050],
                [0.374, 0.100],
                [0.396, 0.158],
                [0.412, 0.215],
                [0.4240, 0.260],
                [0.4265, 0.285],
                [0.4225, 0.2960],
            ],
            kind: Fin::Flipper(side),
            thick: 0.0125,
        });
        all.push(Blade {
            lead: &[
                [0.918, -0.001],
                [0.934, 0.0130],
                [0.953, 0.0400],
                [0.973, 0.0760],
                [0.996, 0.1110],
                [1.020, 0.1410],
                [1.043, 0.1600],
                [1.0600, 0.1665],
            ],
            trail: &[
                [0.998, -0.001],
                [1.0160, 0.0130],
                [1.0290, 0.0400],
                [1.0330, 0.0760],
                [1.0355, 0.1110],
                [1.0415, 0.1390],
                [1.0530, 0.1570],
                [1.0625, 0.1655],
            ],
            kind: Fin::Fluke(side),
            thick: 0.0062,
        });
    }
    all
}

#[cfg(test)]
mod tests {
    use super::HUMPBACK;
    use bevy_math::{Vec3, vec3};

    #[test]
    fn they_are_whole_and_swim() {
        for (calf, long) in [(false, 14.35), (true, 5.55)] {
            let pose = HUMPBACK.swimmer(calf, Vec3::ZERO, 0.0, 0.0).pose();
            crate::swim::look_over(&HUMPBACK.grow(calf), &pose, long);
            let way = HUMPBACK.swimmer(calf, vec3(5.0, 0.0, 5.0), 2.0, 0.3);
            crate::swim::try_out(way, 30.0);
        }
    }
}
