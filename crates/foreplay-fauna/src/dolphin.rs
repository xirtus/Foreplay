//! Orcas and bottlenose dolphins, for the game and for their portraits. One
//! plan for each kind holds its outline, fins and coat, measured on
//! photographs of living ones under water and in the air (iNaturalist, only
//! looked at). In a plan one unit is the length from snout to the notch of
//! the flukes.

use crate::coat::smooth;
use crate::flesh::Body;
use crate::garibaldi::{along, noise};
use crate::swim::{Stroke, Swimmer, spine_held};
use crate::whale::{Line, curve};
use crate::wing::{Clay, Held};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// The coat of a kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Coat {
    Orca,
    Dolphin,
}

/// Everything one kind is grown from.
#[derive(Debug)]
pub struct Plan {
    pub coat: Coat,
    pub back: &'static Line,
    pub belly: &'static Line,
    /// Half its width.
    pub wide: &'static Line,
    /// The gap between the jaws, back to its corner.
    pub lips: &'static Line,
    /// Where it looks out, and the radius of its eye.
    pub look: Vec2,
    pub ball: f32,
    /// Where the blowhole is, and where the beak meets the brow; 0 without a
    /// beak.
    pub blow: f32,
    pub crease: f32,
    /// Front and rear edges of the fins: back, flipper, fluke.
    pub fins: [[&'static Line; 2]; 3],
    /// How much larger flipper and fluke are than drawn.
    pub grown: [f32; 2],
    pub thick: [f32; 3],
    /// Where the flipper hangs.
    pub arm: Vec3,
    /// Millimetres.
    pub long: f32,
}

const ORCA_BACK: &Line = &[
    [0.0, -0.0190],
    [0.003, -0.0100],
    [0.010, 0.0015],
    [0.030, 0.0200],
    [0.060, 0.0380],
    [0.090, 0.0510],
    [0.120, 0.0600],
    [0.150, 0.0680],
    [0.200, 0.0800],
    [0.300, 0.0965],
    [0.400, 0.1030],
    [0.500, 0.0985],
    [0.600, 0.0840],
    [0.700, 0.0640],
    [0.800, 0.0450],
    [0.880, 0.0320],
    [0.940, 0.0210],
    [0.980, 0.0090],
    [1.0, 0.0018],
];
const ORCA_BELLY: &Line = &[
    [0.0, -0.0200],
    [0.003, -0.0270],
    [0.010, -0.0335],
    [0.030, -0.0440],
    [0.070, -0.0585],
    [0.120, -0.0740],
    [0.200, -0.0935],
    [0.300, -0.1100],
    [0.400, -0.1155],
    [0.500, -0.1080],
    [0.600, -0.0890],
    [0.700, -0.0655],
    [0.800, -0.0430],
    [0.880, -0.0290],
    [0.940, -0.0195],
    [0.980, -0.0085],
    [1.0, -0.0018],
];
const ORCA_WIDE: &Line = &[
    [0.0, 0.0008],
    [0.003, 0.0090],
    [0.010, 0.0165],
    [0.030, 0.0300],
    [0.060, 0.0435],
    [0.100, 0.0560],
    [0.150, 0.0675],
    [0.200, 0.0770],
    [0.300, 0.0900],
    [0.400, 0.0935],
    [0.500, 0.0855],
    [0.600, 0.0680],
    [0.700, 0.0460],
    [0.800, 0.0270],
    [0.880, 0.0150],
    [0.940, 0.0090],
    [1.0, 0.0030],
];
const ORCA_LIPS: &Line = &[
    [0.0, -0.0194],
    [0.015, -0.0215],
    [0.040, -0.0245],
    [0.070, -0.0290],
    [0.095, -0.0325],
    [0.110, -0.0320],
];
const ORCA_FLIPPER: [&Line; 2] = [
    &[
        [0.198, -0.020],
        [0.199, 0.008],
        [0.203, 0.040],
        [0.212, 0.074],
        [0.227, 0.108],
        [0.248, 0.137],
        [0.270, 0.155],
        [0.288, 0.1605],
    ],
    &[
        [0.268, -0.020],
        [0.274, 0.008],
        [0.287, 0.040],
        [0.300, 0.074],
        [0.310, 0.105],
        [0.312, 0.132],
        [0.304, 0.151],
        [0.293, 0.1600],
    ],
];
const FLUKE: [&Line; 2] = [
    &[
        [0.925, -0.001],
        [0.938, 0.010],
        [0.955, 0.028],
        [0.974, 0.052],
        [0.994, 0.078],
        [1.012, 0.100],
        [1.026, 0.116],
        [1.036, 0.123],
    ],
    &[
        [0.998, -0.001],
        [1.006, 0.008],
        [1.012, 0.024],
        [1.014, 0.046],
        [1.017, 0.070],
        [1.0245, 0.094],
        [1.032, 0.112],
        [1.0375, 0.1222],
    ],
];

/// A grown bull: a back fin as tall as a man, and flippers like oars.
pub static ORCA_BULL: Plan = Plan {
    coat: Coat::Orca,
    back: ORCA_BACK,
    belly: ORCA_BELLY,
    wide: ORCA_WIDE,
    lips: ORCA_LIPS,
    look: vec2(0.1050, -0.0105),
    ball: 0.0034,
    blow: 0.130,
    crease: 0.0,
    fins: [
        [
            &[
                [0.360, 0.092],
                [0.386, 0.150],
                [0.406, 0.200],
                [0.424, 0.248],
                [0.438, 0.286],
                [0.4475, 0.308],
                [0.4530, 0.3135],
            ],
            &[
                [0.476, 0.086],
                [0.4680, 0.138],
                [0.4630, 0.188],
                [0.4610, 0.233],
                [0.4608, 0.272],
                [0.4595, 0.301],
                [0.4560, 0.3130],
            ],
        ],
        ORCA_FLIPPER,
        FLUKE,
    ],
    grown: [1.12, 1.16],
    thick: [0.0085, 0.0092, 0.0062],
    arm: vec3(0.236, -0.058, 0.066),
    long: 7_200.0,
};

/// A grown cow: smaller fins, that of the back curved like a sickle.
pub static ORCA_COW: Plan = Plan {
    coat: Coat::Orca,
    back: ORCA_BACK,
    belly: ORCA_BELLY,
    wide: ORCA_WIDE,
    lips: ORCA_LIPS,
    look: vec2(0.1050, -0.0105),
    ball: 0.0038,
    blow: 0.130,
    crease: 0.0,
    fins: [
        [
            &[
                [0.375, 0.092],
                [0.396, 0.133],
                [0.416, 0.167],
                [0.435, 0.194],
                [0.453, 0.2105],
                [0.467, 0.2155],
                [0.4740, 0.2140],
            ],
            &[
                [0.480, 0.086],
                [0.4710, 0.122],
                [0.4668, 0.152],
                [0.4660, 0.177],
                [0.4690, 0.197],
                [0.4730, 0.2095],
                [0.4760, 0.2132],
            ],
        ],
        ORCA_FLIPPER,
        FLUKE,
    ],
    grown: [0.82, 1.02],
    thick: [0.0075, 0.0080, 0.0058],
    arm: vec3(0.236, -0.058, 0.066),
    long: 6_000.0,
};

pub static BOTTLENOSE: Plan = Plan {
    coat: Coat::Dolphin,
    back: &[
        [0.0, -0.0100],
        [0.003, -0.0045],
        [0.010, -0.0005],
        [0.028, 0.0035],
        [0.042, 0.0070],
        [0.050, 0.0135],
        [0.060, 0.0255],
        [0.075, 0.0385],
        [0.100, 0.0500],
        [0.130, 0.0560],
        [0.180, 0.0670],
        [0.250, 0.0800],
        [0.350, 0.0890],
        [0.450, 0.0870],
        [0.550, 0.0750],
        [0.650, 0.0580],
        [0.750, 0.0410],
        [0.850, 0.0275],
        [0.920, 0.0195],
        [0.970, 0.0095],
        [1.0, 0.0018],
    ],
    belly: &[
        [0.0, -0.0116],
        [0.003, -0.0180],
        [0.010, -0.0222],
        [0.030, -0.0255],
        [0.050, -0.0300],
        [0.080, -0.0410],
        [0.120, -0.0560],
        [0.180, -0.0730],
        [0.250, -0.0850],
        [0.350, -0.0920],
        [0.450, -0.0880],
        [0.550, -0.0740],
        [0.650, -0.0560],
        [0.750, -0.0385],
        [0.850, -0.0250],
        [0.920, -0.0170],
        [0.970, -0.0085],
        [1.0, -0.0018],
    ],
    wide: &[
        [0.0, 0.0006],
        [0.003, 0.0066],
        [0.010, 0.0110],
        [0.028, 0.0140],
        [0.045, 0.0180],
        [0.060, 0.0280],
        [0.080, 0.0400],
        [0.100, 0.0480],
        [0.130, 0.0550],
        [0.180, 0.0630],
        [0.250, 0.0710],
        [0.350, 0.0755],
        [0.450, 0.0700],
        [0.550, 0.0560],
        [0.650, 0.0380],
        [0.750, 0.0240],
        [0.850, 0.0135],
        [0.920, 0.0085],
        [1.0, 0.0030],
    ],
    lips: &[
        [0.0, -0.0108],
        [0.018, -0.0122],
        [0.040, -0.0150],
        [0.065, -0.0205],
        [0.085, -0.0245],
        [0.098, -0.0240],
        [0.104, -0.0220],
    ],
    look: vec2(0.1210, -0.0110),
    ball: 0.0046,
    blow: 0.128,
    crease: 0.0475,
    fins: [
        [
            &[
                [0.395, 0.078],
                [0.418, 0.113],
                [0.440, 0.141],
                [0.462, 0.1625],
                [0.484, 0.1760],
                [0.503, 0.1815],
                [0.5130, 0.1812],
            ],
            &[
                [0.522, 0.070],
                [0.5060, 0.097],
                [0.4975, 0.122],
                [0.4957, 0.143],
                [0.4990, 0.161],
                [0.5070, 0.1735],
                [0.5145, 0.1797],
            ],
        ],
        [
            &[
                [0.203, -0.015],
                [0.205, 0.008],
                [0.212, 0.032],
                [0.224, 0.058],
                [0.243, 0.085],
                [0.264, 0.108],
                [0.283, 0.124],
                [0.293, 0.130],
            ],
            &[
                [0.258, -0.015],
                [0.262, 0.008],
                [0.265, 0.030],
                [0.2675, 0.052],
                [0.2735, 0.076],
                [0.2825, 0.100],
                [0.2915, 0.119],
                [0.2955, 0.1295],
            ],
        ],
        FLUKE,
    ],
    grown: [1.0, 1.0],
    thick: [0.0066, 0.0076, 0.0058],
    arm: vec3(0.232, -0.044, 0.050),
    long: 2_700.0,
};

/// Where the spine bends, back from the snout.
pub const JOINTS: [f32; 8] = [0.30, 0.42, 0.53, 0.63, 0.73, 0.82, 0.90, 0.955];

fn bump(x: f32, wide: f32) -> f32 {
    (-(x / wide).powi(2)).exp()
}

/// Which fin it is; a pair knows its side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fin {
    Back,
    Flipper(f32),
    Fluke(f32),
}

pub const FINS: [Fin; 5] = [
    Fin::Back,
    Fin::Flipper(1.0),
    Fin::Flipper(-1.0),
    Fin::Fluke(1.0),
    Fin::Fluke(-1.0),
];

impl Plan {
    /// Half its smooth hull with nothing cut into it, `a` from the belly 0 to
    /// the back 1.
    #[must_use]
    pub fn hull(&self, x: f32, a: f32) -> Vec3 {
        let (top, low) = (along(self.back, x), along(self.belly, x));
        let wide = along(self.wide, x).max(0.0004);
        let (s, c) = ((a - 0.5) * PI).sin_cos();
        let head = smooth(0.16, 0.06, x);
        let stock = smooth(0.66, 0.90, x);
        // The snout is a flat arch, the stock of the tail a blade.
        let round = 0.94 - 0.16 * head + 0.40 * stock;
        let y = (top + low) * 0.5 + (top - low) * 0.5 * s;
        vec3(x, y, wide * c.max(0.0).powf(round))
    }

    /// Colour of the coat, and how far marks stand out of it.
    fn skin(&self, x: f32, y: f32, f: f32, side: f32) -> (Vec3, f32) {
        let a = f / PI + 0.5;
        let q = vec2(x, f * 0.085 + 0.7 * side);
        let warp = vec2(noise(q * 30.0), noise(q * 30.0 + 17.0)) * 0.004;
        let p = q + warp;
        let fine = noise(p * 420.0) + 0.6 * noise(p * 900.0);
        let cloud = noise(p * vec2(22.0, 34.0)) + 0.6 * noise(p * vec2(60.0, 90.0));
        let (mut colour, mut lift) = match self.coat {
            Coat::Orca => {
                let black = vec3(0.0105, 0.0112, 0.0135) * (1.0 + 0.30 * cloud + 0.12 * fine);
                let white = vec3(0.70, 0.705, 0.67) * (1.0 - 0.05 * cloud.abs() - 0.03 * fine);
                (black.lerp(white, self.white(x, y, a, cloud)), 0.0)
            }
            Coat::Dolphin => {
                let sway = 0.035 * noise(p * vec2(9.0, 14.0)) + 0.012 * cloud;
                let cape = vec3(0.070, 0.082, 0.094);
                let flank = vec3(0.180, 0.194, 0.202);
                let belly = vec3(0.490, 0.445, 0.425);
                let t = a + sway;
                let from = 0.735 - 0.10 * smooth(0.55, 0.85, x) + 0.05 * bump(x - 0.13, 0.06);
                let mut c = flank.lerp(cape, smooth(from - 0.09, from + 0.08, t));
                let low = 0.30 - 0.05 * bump(x - 0.23, 0.05) - 0.24 * smooth(0.60, 0.80, x);
                // The jaw and the throat are pale up to the lips.
                let low = low + 0.09 * smooth(0.16, 0.08, x);
                c = c.lerp(belly, 0.92 * smooth(low + 0.06, low - 0.06, t));
                // A blaze runs from the brow to the blowhole, a stripe from
                // the eye to the beak and another to the flipper.
                let on = smooth(0.045, 0.06, x) * smooth(0.13, 0.115, x);
                c = c.lerp(flank * 1.25, 0.45 * on * bump(a - 0.80, 0.035));
                let line = self.look.y + (self.look.x - x) * 0.05;
                let stripe = smooth(self.crease, 0.060, x) * smooth(0.124, 0.114, x);
                c = c.lerp(cape * 0.8, 0.72 * stripe * bump(y - line, 0.0036));
                let down = self.look.y - (x - self.look.x) * 0.34;
                let arm = smooth(0.122, 0.135, x) * smooth(0.215, 0.18, x);
                c = c.lerp(cape, 0.42 * arm * bump(y - down, 0.0055));
                // The tip of the beak is worn white.
                c = c.lerp(
                    vec3(0.46, 0.43, 0.41),
                    0.55 * smooth(0.012, 0.002, x + 0.004 * fine),
                );
                (c * (1.0 + 0.09 * cloud + 0.05 * fine), 0.0)
            }
        };
        // Marks of the teeth of others: a few lines side by side.
        for (k, wide) in [(0.0f32, 0.17f32), (1.0, 0.11), (2.0, 0.085)] {
            let cell = ((q + 3.0 * k) / wide).floor();
            let luck = |s: f32| noise(cell * 3.17 + s + 7.0 * k);
            if luck(9.0) < 0.05 {
                continue;
            }
            let mid = (cell + 0.5 + 0.25 * vec2(luck(1.0), luck(5.0))) * wide - 3.0 * k;
            let d = q - mid;
            let (s, c) = (luck(2.0) * 2.4).sin_cos();
            let (go, off) = (
                d.x * c + d.y * s,
                d.y * c - d.x * s + 0.8 * d.length_squared(),
            );
            let step = 0.0021 + 0.0007 * luck(3.0);
            let own = (off / step).round();
            if own.abs() > 2.5 || go.abs() > 0.16 * wide {
                continue;
            }
            let ends = smooth(0.16, 0.10, go.abs() / wide + 0.02 * own.abs());
            let on = ends * bump(off - own * step, 0.00022) * (0.6 + 0.4 * noise(q * 500.0));
            let mark = if self.coat == Coat::Orca { 0.075 } else { 0.30 };
            colour = colour.lerp(colour.max(Vec3::splat(mark)), 0.75 * on);
            lift -= 0.00006 * on;
        }
        lift += 0.00003 * fine;
        (colour, lift)
    }

    /// How white an orca is there.
    fn white(&self, x: f32, y: f32, a: f32, cloud: f32) -> f32 {
        let wave = 0.004 * noise(vec2(x * 34.0, a * 9.0)) + 0.0010 * cloud;
        // Chin, throat, a narrow band between the flippers, and the belly.
        let up = along(
            &[
                [0.0, 0.50],
                [0.115, 0.44],
                [0.150, 0.33],
                [0.190, 0.20],
                [0.235, 0.115],
                [0.330, 0.095],
                [0.450, 0.110],
                [0.540, 0.175],
                [0.620, 0.170],
                [0.720, 0.120],
                [0.800, 0.080],
                [0.860, 0.0],
                [1.0, -0.1],
            ],
            x,
        );
        let edge = 0.006;
        let mut white = smooth(up + edge, up - edge, a + 2.0 * wave);
        if x < 0.125 {
            // It stops at the lips.
            let lip = along(self.lips, x.min(0.110)) - 0.0012;
            white *= smooth(lip + 0.0007, lip - 0.0007, y);
        }
        let egg = |at: Vec2, half: Vec2, turn: f32| {
            let d = vec2(x, a * 0.30) - at;
            let (s, c) = turn.sin_cos();
            let e = vec2(d.x * c + d.y * s, d.y * c - d.x * s) / half;
            // Blunter in front than behind.
            let e = vec2(e.x, e.y * (1.0 + 0.22 * e.x));
            (e.length() - 1.0) * half.y + 0.6 * wave
        };
        // Over the eye, and the lobe that runs up the flank.
        let eye = egg(vec2(0.1530, 0.1770), vec2(0.0400, 0.0150), 0.10);
        let lobe = egg(vec2(0.645, 0.075), vec2(0.112, 0.030), 0.32);
        white = white
            .max(smooth(0.0008, -0.0008, eye))
            .max(smooth(0.0010, -0.0010, lobe));
        // The saddle behind the fin is grey, with a hook that runs forward.
        let back = (x - 0.480 - 0.55 * (0.90 - a).max(0.0)) / 0.018;
        let end = (0.645 - x + 0.35 * (a - 0.90)) / 0.050;
        let low = (a - 0.800 - 0.22 * (x - 0.53).max(0.0)) / 0.022;
        let saddle = smooth(0.0, 1.0, back) * smooth(0.0, 1.0, end) * smooth(0.0, 1.0, low);
        let streak = 0.75 + 0.35 * noise(vec2(x * 60.0, a * 130.0));
        white.max(0.30 * saddle * streak)
    }

    /// The hide with all that is cut into it, `a` from the belly 0 to the
    /// back 1.
    #[must_use]
    pub fn flank(&self, x: f32, a: f32, side: f32) -> (Vec3, Vec3) {
        let Vec3 { y, z, .. } = self.hull(x, a);
        let f = (a - 0.5) * PI;
        let (s, c) = f.sin_cos();
        let c = c.max(0.0);
        let (mut colour, mut lift) = self.skin(x, y, f, side);
        let dark = vec3(0.012, 0.012, 0.014);

        // The mouth.
        let corner = self.lips[self.lips.len() - 1][0];
        if x < corner + 0.01 {
            let d = y - along(self.lips, x.min(corner));
            let there = smooth(corner + 0.003, corner - 0.004, x);
            lift -= there * 0.0034 * bump(d, 0.00042);
            lift += there * 0.0007 * bump(d + 0.0016, 0.0011);
            lift += there * 0.0005 * bump(d - 0.0015, 0.0010);
            colour = colour.lerp(dark, 0.90 * there * bump(d, 0.00055));
            let q = vec2(x, y) - vec2(corner, along(self.lips, corner));
            let far = q.length() + 0.0004 * noise(q * 500.0);
            lift -= 0.0005 * bump(far - 0.0042, 0.0006) * smooth(-0.001, 0.002, q.x);
        }
        if self.crease > 0.0 && s > -0.25 {
            // A fold where the beak meets the brow.
            let at = self.crease + 0.024 * (1.0 - s).powi(2);
            let on = smooth(-0.22, 0.10, s);
            lift -= on * 0.0026 * bump(x - at, 0.0016);
            lift += on * 0.0014 * bump(x - at - 0.0055, 0.0040);
            colour *= 1.0 - 0.45 * on * bump(x - at, 0.0013);
        }

        // The eye between its lids.
        let k = self.ball / 0.0031;
        let e = (vec2(x, y) - self.look) / vec2(1.0, 0.60) / k;
        let r = e.length();
        lift += k * 0.0010 * bump(r - 0.0050, 0.0026);
        lift -= k * 0.0042 * smooth(0.0034, 0.0022, r);
        let ring = r + 0.0006 * noise(e * 110.0) + 0.0003 * noise(e * 420.0);
        lift -= k * 0.0004 * bump(ring - 0.0072, 0.0005) * (0.5 + 0.5 * noise(e * 200.0));
        lift -= k * 0.0003 * bump(ring - 0.0098, 0.0005) * smooth(0.002, -0.004, e.y);
        colour = colour.lerp(dark * 2.0, 0.80 * smooth(0.0052, 0.0028, r));
        // The hole of its ear, as wide as a needle.
        let ear = vec2(x - self.look.x - 0.030, y - self.look.y + 0.004).length();
        colour *= 1.0 - 0.5 * smooth(0.0007, 0.0003, ear);

        if s > 0.0 {
            // One blowhole, a crescent that opens forward, shut by its plug.
            let at = self.blow - 34.0 * z * z;
            let on = smooth(0.0105, 0.0085, z);
            lift -= on * 0.0030 * bump(x - at, 0.0007);
            lift += on * 0.0011 * bump(x - at + 0.0036, 0.0028);
            colour = colour.lerp(dark * 0.6, 0.92 * on * bump(x - at, 0.0009));
            lift += 0.0030 * smooth(0.68, 0.86, x) * bump(f - 0.5 * PI, 0.24);
        } else {
            lift += 0.0026 * smooth(0.68, 0.86, x) * bump(f + 0.5 * PI, 0.24);
            let navel = vec2(x - 0.53, z).length();
            lift -= 0.0014 * smooth(0.0034, 0.0010, navel);
        }
        // Long muscles of the tail show, and folds in the neck.
        let belt = smooth(0.45, 0.62, x) * smooth(0.96, 0.80, x);
        lift += belt * 0.0016 * (bump(a - 0.70, 0.11) + bump(a - 0.30, 0.11));
        let neck = bump(x - 0.185, 0.030) * smooth(-0.75, -0.1, s) * smooth(0.95, 0.5, s);
        let fold = noise(vec2(x * 120.0 + noise(vec2(f * 4.0, side)), f * 1.6));
        lift -= 0.00035 * neck * (1.0 - fold.abs()).powi(6);

        let (top, low) = (along(self.back, x), along(self.belly, x));
        let n = vec2((top - low) * 0.5 * c, along(self.wide, x) * s).normalize_or(Vec2::X);
        let lift = lift * smooth(0.0, 0.006, x) * smooth(1.0, 0.985, x);
        (
            vec3(x, y + n.y * lift, (z + n.x * lift).max(0.0) * side),
            colour,
        )
    }

    /// Across the flat side of a fin.
    #[must_use]
    pub fn out(fin: Fin) -> Vec3 {
        match fin {
            Fin::Back => Vec3::Z,
            Fin::Flipper(side) => vec3(-0.06, 0.62, 0.78 * side).normalize(),
            Fin::Fluke(_) => Vec3::Y,
        }
    }

    /// Which way is outside there, roughly.
    #[must_use]
    pub fn side(fin: Fin, face: f32, v: f32) -> Vec3 {
        let out = Self::out(fin) * face;
        match fin {
            Fin::Flipper(side) => out.lerp(vec3(0.0, -0.45, 0.9 * side), smooth(0.30, 0.06, v)),
            _ => out,
        }
    }

    /// Where a fin is drawn, `u` from its front to its rear edge and `v` out
    /// to the tip.
    #[must_use]
    pub fn drawn(&self, fin: Fin, u: f32, v: f32) -> Vec2 {
        let ([lead, trail], root, k) = match fin {
            Fin::Back => (self.fins[0], 0.0, 1.0),
            Fin::Flipper(_) => (self.fins[1], self.arm.x, self.grown[0]),
            Fin::Fluke(_) => (self.fins[2], 0.96, self.grown[1]),
        };
        let q = curve(lead, v).lerp(curve(trail, v), u);
        vec2(root + (q.x - root) * k, q.y * k)
    }

    /// A place on the left or upper (1) or the other face (-1) of a fin.
    #[must_use]
    pub fn fin(&self, fin: Fin, face: f32, u: f32, v: f32) -> Vec3 {
        let mut q = self.drawn(fin, u, v);
        let u = u.clamp(0.0, 1.0);
        // Cut like a wing: thickest a third back.
        let shape = 1.48 * u.sqrt() - 0.63 * u - 1.76 * u * u + 1.42 * u.powi(3) - 0.51 * u.powi(4);
        let shape = shape.max(0.0);
        let full = match fin {
            Fin::Back => self.thick[0],
            Fin::Flipper(_) => self.thick[1],
            Fin::Fluke(_) => self.thick[2],
        };
        let mut thick = full * shape * (1.0 - 0.80 * v);
        let rear = smooth(0.80, 1.0, u);
        let nick = (noise(vec2(v * 9.0, full * 900.0)) - 0.55).max(0.0) * 0.010;
        q.x += rear * (0.0006 * noise(vec2(v * 26.0, full * 900.0)) - nick);
        let put = match fin {
            Fin::Back => vec3(q.x, q.y, 0.0),
            Fin::Flipper(side) => {
                let o = q.y;
                let root = smooth(0.040, 0.0, o);
                q.x += root * root * (0.036 * u - 0.017);
                vec3(
                    q.x,
                    self.arm.y - 0.70 * o - 0.8 * o * o,
                    side * (self.arm.z + 0.68 * o - 0.9 * o * o),
                )
            }
            Fin::Fluke(side) => {
                let o = q.y;
                thick += 0.0042 * smooth(0.030, 0.0, o) * shape;
                vec3(q.x, 0.0004 - 0.10 * o * o, side * o)
            }
        };
        let p = put + Self::out(fin) * face * thick;
        match fin {
            Fin::Flipper(side) => {
                // Its root is a ring on the hull, so hide runs on without an
                // edge.
                let h = self.hull(q.x, 0.345 + face * 0.16 * shape);
                p.lerp(h * vec3(1.0, 1.0, side), smooth(0.44, 0.0, v))
            }
            Fin::Back => {
                // It grows out of the back with a wide foot.
                let foot = smooth(0.30, 0.0, v);
                p + Vec3::Z * face * 0.010 * foot * foot * shape
            }
            Fin::Fluke(_) => p,
        }
    }

    #[must_use]
    pub fn tint(&self, fin: Fin, face: f32, u: f32, v: f32) -> Vec3 {
        let q = self.drawn(fin, u, v);
        let grain = noise(q * 90.0) + 0.5 * noise(q * 300.0) + 0.25 * noise(q * 900.0);
        let under = face < 0.0;
        match self.coat {
            Coat::Orca => {
                let black = vec3(0.0105, 0.0112, 0.0135) * (1.0 + 0.30 * grain);
                if matches!(fin, Fin::Fluke(_)) && under {
                    // White beneath, with a dark rim.
                    let rim = smooth(0.10, 0.18, u) * smooth(0.90, 0.80, u) * smooth(0.93, 0.80, v);
                    return black.lerp(vec3(0.62, 0.63, 0.60), rim * smooth(0.02, 0.10, v));
                }
                black
            }
            Coat::Dolphin => {
                let c = vec3(0.078, 0.090, 0.102) * (1.0 + 0.22 * grain);
                match fin {
                    Fin::Flipper(side) => c.lerp(
                        self.skin(q.x, self.arm.y, -0.45, side).0,
                        smooth(0.46, 0.10, v + 0.06 * grain),
                    ),
                    Fin::Fluke(_) if under => c * 1.5,
                    _ => c,
                }
            }
        }
    }

    /// The middles of its eyes, left and right.
    #[must_use]
    pub fn eyes(&self) -> [Vec3; 2] {
        let (top, low) = (
            along(self.back, self.look.x),
            along(self.belly, self.look.x),
        );
        let s = (self.look.y - 0.5 * (top + low)) / (0.5 * (top - low));
        let z = self
            .hull(self.look.x, s.clamp(-1.0, 1.0).asin() / PI + 0.5)
            .z;
        [1.0f32, -1.0].map(|side| self.look.extend((z - 0.72 * self.ball) * side))
    }

    /// From the plan into the space of a game: ahead is +z, left +x.
    fn set(&self, p: Vec3) -> Vec3 {
        vec3(p.z, p.y, JOINTS[0] - p.x) * self.long
    }

    fn bones(&self) -> Vec<Vec3> {
        let mut all: Vec<Vec3> = JOINTS
            .iter()
            .map(|&x| {
                let mid = 0.5 * (along(self.back, x) + along(self.belly, x));
                self.set(vec3(x, mid, 0.0))
            })
            .collect();
        all.extend([1.0, -1.0].map(|side| self.set(self.arm * vec3(1.0, 1.0, side))));
        all
    }

    /// The body for a game, in metres.
    #[must_use]
    pub fn grow(&self) -> Body {
        let mut c = Clay::default();
        let (across, rows) = (110usize, 330usize);
        for side in [1.0f32, -1.0] {
            let spot = |k: usize| {
                let (i, j) = (k % (across + 1), k / (across + 1));
                ((j as f32 / rows as f32).powf(1.6), i as f32 / across as f32)
            };
            let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                .map(|k| {
                    let (x, a) = spot(k);
                    let (p, colour) = self.flank(x, a, side);
                    (self.set(p), colour)
                })
                .collect();
            let out = |k: usize| {
                let (x, a) = spot(k);
                let f = (a - 0.5) * PI;
                vec3(side * (f.cos() + 0.001), f.sin(), smooth(0.02, 0.0, x)).normalize()
            };
            c.sheet(across, rows, &grid, out, [0.26, 0.0], |k| {
                spine_held(&JOINTS, spot(k).0)
            });
        }
        for fin in FINS {
            let (nu, nv) = (20usize, 34usize);
            for face in [1.0f32, -1.0] {
                let spot = |k: usize| {
                    let u = (k % (nu + 1)) as f32 / nu as f32;
                    (u * u * (1.6 - 0.6 * u), (k / (nu + 1)) as f32 / nv as f32)
                };
                let grid: Vec<(Vec3, Vec3)> = (0..(nu + 1) * (nv + 1))
                    .map(|k| {
                        let (u, v) = spot(k);
                        (
                            self.set(self.fin(fin, face, u, v)),
                            self.tint(fin, face, u, v),
                        )
                    })
                    .collect();
                let out = |k: usize| {
                    let o = Self::side(fin, face, spot(k).1);
                    vec3(o.z, o.y, -o.x)
                };
                c.sheet(nu, nv, &grid, out, [0.28, 0.0], |k| match fin {
                    Fin::Flipper(side) => lone(JOINTS.len() + usize::from(side < 0.0)),
                    _ => spine_held(&JOINTS, JOINTS[0] - grid[k].0.z / self.long),
                });
            }
        }
        for (at, side) in self.eyes().into_iter().zip([1.0f32, -1.0]) {
            let ball = |k: usize| {
                let turn = (k % 21) as f32 / 20.0 * TAU * side;
                let (rho, deep) = ((k / 21) as f32 / 14.0 * 1.45).sin_cos();
                let d = vec3(rho * turn.cos(), rho * turn.sin(), deep * side);
                (self.set(at + d * self.ball), crate::whale::iris(d))
            };
            let grid: Vec<(Vec3, Vec3)> = (0..21 * 15).map(ball).collect();
            c.sheet(20, 14, &grid, |_| Vec3::X * side, [0.05, 0.0], |_| lone(0));
        }
        c.done(&self.bones())
    }

    /// How it goes: the tail beats up and down.
    #[must_use]
    pub fn swimmer(&self, at: Vec3, yaw: f32, time: f32) -> Swimmer {
        let stroke = match self.coat {
            Coat::Orca => Stroke {
                fast: 11.0,
                slow: 1.9,
                rate: 0.95,
                sweep: 0.95,
                lag: 0.60,
                row: 0.18,
                turn: 0.55,
                rises: true,
            },
            Coat::Dolphin => Stroke {
                fast: 7.5,
                slow: 1.6,
                rate: 2.1,
                sweep: 1.05,
                lag: 0.62,
                row: 0.25,
                turn: 1.3,
                rises: true,
            },
        };
        let rest = self.bones().into_iter().map(|p| p * 0.001).collect();
        Swimmer::new(stroke, rest, at, yaw, time)
    }
}

fn lone(b: usize) -> Held {
    ([b as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn they_are_whole() {
        for plan in [&ORCA_BULL, &ORCA_COW, &BOTTLENOSE] {
            let pose = plan.swimmer(Vec3::ZERO, 0.0, 0.0).pose();
            crate::swim::look_over(&plan.grow(), &pose, plan.long * 0.001 * 1.04);
        }
    }

    #[test]
    fn they_swim_to_their_places() {
        crate::swim::try_out(ORCA_BULL.swimmer(vec3(5.0, 0.0, 5.0), 2.0, 0.3), 40.0);
        crate::swim::try_out(BOTTLENOSE.swimmer(vec3(2.0, 0.0, 1.0), 2.0, 0.3), 24.0);
    }

    #[test]
    fn an_orca_is_white_where_it_should_be() {
        let colour =
            |x: f32, a: f32| ORCA_BULL.flank(x, a, 1.0).0.x + ORCA_BULL.flank(x, a, 1.0).1.x;
        let bright = |x: f32, a: f32| colour(x, a) - x > 0.4;
        assert!(bright(0.153, 0.59), "the patch over its eye");
        assert!(bright(0.40, 0.03), "its belly");
        assert!(bright(0.645, 0.25), "the lobe on its flank");
        assert!(
            !bright(0.30, 0.6) && !bright(0.55, 0.6),
            "its flank is black"
        );
        assert!(!bright(0.05, 0.7), "so is its snout");
    }
}
