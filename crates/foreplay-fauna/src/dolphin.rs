//! Orcas, bottlenose dolphins, belugas and sperm whales, for the game and for their portraits. One
//! plan for each kind holds its outline, fins and coat, measured on
//! photographs of living ones under water and in the air (iNaturalist, only
//! looked at). In a plan one unit is the length from snout to the notch of
//! the flukes.

use crate::coat::smooth;
use crate::flesh::Body;
use crate::garibaldi::{along, noise};
use crate::lids::Orbit;
use crate::organs::Innards;
use crate::sight::{CARRIED, Lids};
use crate::swim::{Stroke, Swimmer, spine_held, water};
use crate::whale::{CetaceanRig, Line, cetacean_innards, curve};
use crate::wing::{Clay, Held, Seam, settle};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};

/// The coat of a kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Coat {
    Orca,
    Dolphin,
    Sperm,
    Beluga,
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
    [0.0000, 0.0195],
    [0.0012, 0.0270],
    [0.0035, 0.0325],
    [0.0080, 0.0382],
    [0.0170, 0.0460],
    [0.0300, 0.0540],
    [0.0470, 0.0610],
    [0.0640, 0.0655],
    [0.0840, 0.0690],
    [0.1120, 0.0722],
    [0.1560, 0.0770],
    [0.2340, 0.0835],
    [0.3100, 0.0880],
    [0.4000, 0.0905],
    [0.4700, 0.0890],
    [0.5470, 0.0805],
    [0.6250, 0.0690],
    [0.7000, 0.0580],
    [0.7800, 0.0450],
    [0.8600, 0.0325],
    [0.9400, 0.0205],
    [0.9800, 0.0090],
    [1.0000, 0.0018],
];
const ORCA_BELLY: &Line = &[
    [0.0000, 0.0175],
    [0.0012, 0.0120],
    [0.0040, 0.0072],
    [0.0090, 0.0025],
    [0.0190, -0.0065],
    [0.0320, -0.0165],
    [0.0450, -0.0250],
    [0.0780, -0.0415],
    [0.1100, -0.0550],
    [0.1450, -0.0680],
    [0.1800, -0.0790],
    [0.2700, -0.1000],
    [0.3900, -0.1135],
    [0.4700, -0.1130],
    [0.5470, -0.1020],
    [0.6250, -0.0880],
    [0.7000, -0.0720],
    [0.7800, -0.0520],
    [0.8600, -0.0345],
    [0.9400, -0.0190],
    [0.9800, -0.0085],
    [1.0000, -0.0018],
];
const ORCA_WIDE: &Line = &[
    [0.0000, 0.0015],
    [0.0012, 0.0095],
    [0.0035, 0.0160],
    [0.0080, 0.0225],
    [0.0170, 0.0310],
    [0.0300, 0.0395],
    [0.0500, 0.0485],
    [0.0840, 0.0590],
    [0.1120, 0.0655],
    [0.1500, 0.0730],
    [0.2000, 0.0800],
    [0.3000, 0.0905],
    [0.4000, 0.0935],
    [0.5000, 0.0855],
    [0.6000, 0.0680],
    [0.7000, 0.0460],
    [0.8000, 0.0270],
    [0.8800, 0.0150],
    [0.9400, 0.0090],
    [1.0000, 0.0030],
];
const ORCA_LIPS: &Line = &[
    [0.0000, 0.0185],
    [0.0030, 0.0118],
    [0.0100, 0.0085],
    [0.0200, 0.0055],
    [0.0320, 0.0015],
    [0.0450, -0.0035],
    [0.0580, -0.0090],
    [0.0690, -0.0135],
    [0.0760, -0.0150],
    [0.0810, -0.0140],
];
const ORCA_FLIPPER: [&Line; 2] = [
    &[
        [0.1700, -0.0200],
        [0.1690, 0.0080],
        [0.1685, 0.0300],
        [0.1720, 0.0600],
        [0.1820, 0.0900],
        [0.1990, 0.1180],
        [0.2210, 0.1410],
        [0.2390, 0.1530],
        [0.2530, 0.1588],
        [0.2620, 0.1608],
        [0.2660, 0.1612],
    ],
    &[
        [0.2420, -0.0200],
        [0.2510, 0.0080],
        [0.2680, 0.0300],
        [0.2880, 0.0600],
        [0.3010, 0.0900],
        [0.3040, 0.1170],
        [0.2980, 0.1370],
        [0.2870, 0.1510],
        [0.2770, 0.1582],
        [0.2700, 0.1606],
        [0.2661, 0.1612],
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
    look: vec2(0.0845, 0.0025),
    ball: 0.0036,
    blow: 0.112,
    crease: 0.0,
    fins: [
        [
            &[
                [0.332, 0.083],
                [0.358, 0.097],
                [0.378, 0.128],
                [0.398, 0.172],
                [0.415, 0.216],
                [0.430, 0.256],
                [0.4420, 0.2850],
                [0.4510, 0.3015],
                [0.4590, 0.3075],
            ],
            &[
                [0.488, 0.084],
                [0.4780, 0.104],
                [0.4735, 0.134],
                [0.4700, 0.172],
                [0.4685, 0.212],
                [0.4700, 0.250],
                [0.4715, 0.2790],
                [0.4695, 0.2980],
                [0.4620, 0.3072],
            ],
        ],
        ORCA_FLIPPER,
        FLUKE,
    ],
    grown: [1.15, 1.27],
    thick: [0.0085, 0.0092, 0.0062],
    arm: vec3(0.206, -0.060, 0.066),
    long: 7_200.0,
};

/// A grown cow: smaller fins, that of the back curved like a sickle.
pub static ORCA_COW: Plan = Plan {
    coat: Coat::Orca,
    back: ORCA_BACK,
    belly: ORCA_BELLY,
    wide: ORCA_WIDE,
    lips: ORCA_LIPS,
    look: vec2(0.0845, 0.0025),
    ball: 0.0040,
    blow: 0.112,
    crease: 0.0,
    fins: [
        [
            &[
                [0.352, 0.084],
                [0.376, 0.099],
                [0.396, 0.131],
                [0.416, 0.167],
                [0.435, 0.194],
                [0.453, 0.2105],
                [0.467, 0.2155],
                [0.4740, 0.2140],
            ],
            &[
                [0.490, 0.084],
                [0.4780, 0.101],
                [0.4710, 0.124],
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
    grown: [0.86, 1.08],
    thick: [0.0075, 0.0080, 0.0058],
    arm: vec3(0.206, -0.060, 0.066),
    long: 6_000.0,
};

pub static BOTTLENOSE: Plan = Plan {
    coat: Coat::Dolphin,
    back: &[
        [0.0000, -0.0100],
        [0.0012, -0.0062],
        [0.0040, -0.0030],
        [0.0100, -0.0005],
        [0.0200, 0.0018],
        [0.0310, 0.0035],
        [0.0375, 0.0050],
        [0.0405, 0.0085],
        [0.0445, 0.0155],
        [0.0515, 0.0245],
        [0.0600, 0.0325],
        [0.0700, 0.0400],
        [0.0887, 0.0498],
        [0.1150, 0.0570],
        [0.1500, 0.0632],
        [0.1900, 0.0700],
        [0.2500, 0.0800],
        [0.3500, 0.0890],
        [0.4500, 0.0870],
        [0.5500, 0.0750],
        [0.6500, 0.0580],
        [0.7500, 0.0410],
        [0.8500, 0.0275],
        [0.9200, 0.0195],
        [0.9700, 0.0095],
        [1.0000, 0.0018],
    ],
    belly: &[
        [0.0000, -0.0116],
        [0.0012, -0.0158],
        [0.0040, -0.0195],
        [0.0100, -0.0222],
        [0.0220, -0.0248],
        [0.0360, -0.0275],
        [0.0550, -0.0300],
        [0.0800, -0.0355],
        [0.1050, -0.0432],
        [0.1340, -0.0530],
        [0.1800, -0.0665],
        [0.2500, -0.0790],
        [0.3500, -0.0840],
        [0.4500, -0.0790],
        [0.5500, -0.0690],
        [0.6500, -0.0560],
        [0.7500, -0.0385],
        [0.8500, -0.0250],
        [0.9200, -0.0170],
        [0.9700, -0.0085],
        [1.0000, -0.0018],
    ],
    wide: &[
        [0.0000, 0.0006],
        [0.0012, 0.0052],
        [0.0040, 0.0085],
        [0.0100, 0.0115],
        [0.0220, 0.0138],
        [0.0340, 0.0160],
        [0.0420, 0.0195],
        [0.0520, 0.0265],
        [0.0650, 0.0345],
        [0.0850, 0.0430],
        [0.1050, 0.0490],
        [0.1340, 0.0555],
        [0.1800, 0.0635],
        [0.2500, 0.0710],
        [0.3500, 0.0755],
        [0.4500, 0.0700],
        [0.5500, 0.0560],
        [0.6500, 0.0380],
        [0.7500, 0.0240],
        [0.8500, 0.0135],
        [0.9200, 0.0085],
        [1.0000, 0.0030],
    ],
    lips: &[
        [0.0000, -0.0108],
        [0.0040, -0.0112],
        [0.0140, -0.0132],
        [0.0300, -0.0162],
        [0.0480, -0.0184],
        [0.0640, -0.0188],
        [0.0800, -0.0166],
        [0.0940, -0.0143],
        [0.1030, -0.0136],
        [0.1090, -0.0143],
        [0.1140, -0.0162],
    ],
    look: vec2(0.1340, -0.0075),
    ball: 0.0046,
    blow: 0.131,
    crease: 0.0385,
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

/// A grown beluga: white, with a soft round brow over short lips, a neck that
/// can bend, and a low ridge where others have a back fin. The span of its
/// flukes is the mean of Fish 1998 (doi 10.1242/jeb.201.20.2867), the head is
/// measured on photographs from the side.
pub static BELUGA: Plan = Plan {
    coat: Coat::Beluga,
    back: &[
        [0.0, 0.0048],
        [0.0003, 0.0095],
        [0.0012, 0.0132],
        [0.0040, 0.0175],
        [0.0080, 0.0202],
        [0.0105, 0.0222],
        [0.0125, 0.0262],
        [0.0155, 0.0330],
        [0.0215, 0.0425],
        [0.0300, 0.0500],
        [0.0400, 0.0540],
        [0.0500, 0.0552],
        [0.0620, 0.0545],
        [0.0800, 0.0512],
        [0.1000, 0.0490],
        [0.1250, 0.0500],
        [0.1500, 0.0532],
        [0.1900, 0.0615],
        [0.2500, 0.0765],
        [0.3300, 0.0860],
        [0.4200, 0.0890],
        [0.5200, 0.0835],
        [0.6200, 0.0700],
        [0.7200, 0.0535],
        [0.8200, 0.0375],
        [0.9000, 0.0265],
        [0.9500, 0.0170],
        [0.9850, 0.0070],
        [1.0, 0.0018],
    ],
    belly: &[
        [0.0, 0.0047],
        [0.0003, 0.0004],
        [0.0012, -0.0036],
        [0.0040, -0.0092],
        [0.0100, -0.0170],
        [0.0200, -0.0272],
        [0.0350, -0.0392],
        [0.0550, -0.0500],
        [0.0800, -0.0590],
        [0.1100, -0.0660],
        [0.1400, -0.0700],
        [0.1700, -0.0755],
        [0.2100, -0.0880],
        [0.2700, -0.1030],
        [0.3500, -0.1120],
        [0.4400, -0.1110],
        [0.5400, -0.0980],
        [0.6400, -0.0745],
        [0.7300, -0.0525],
        [0.8200, -0.0355],
        [0.9000, -0.0240],
        [0.9500, -0.0155],
        [0.9850, -0.0065],
        [1.0, -0.0018],
    ],
    wide: &[
        [0.0, 0.0006],
        [0.0003, 0.0060],
        [0.0012, 0.0108],
        [0.0040, 0.0162],
        [0.0100, 0.0222],
        [0.0200, 0.0300],
        [0.0350, 0.0382],
        [0.0550, 0.0450],
        [0.0800, 0.0510],
        [0.1000, 0.0545],
        [0.1250, 0.0565],
        [0.1500, 0.0600],
        [0.1900, 0.0715],
        [0.2500, 0.0850],
        [0.3300, 0.0930],
        [0.4200, 0.0925],
        [0.5200, 0.0800],
        [0.6200, 0.0590],
        [0.7200, 0.0380],
        [0.8200, 0.0215],
        [0.9000, 0.0125],
        [0.9500, 0.0080],
        [1.0, 0.0030],
    ],
    lips: &[
        [0.0, 0.0046],
        [0.0060, 0.0040],
        [0.0150, 0.0024],
        [0.0300, -0.0010],
        [0.0450, -0.0046],
        [0.0580, -0.0078],
        [0.0660, -0.0106],
        [0.0700, -0.0132],
    ],
    look: vec2(0.1010, -0.0115),
    ball: 0.0037,
    blow: 0.106,
    crease: 0.0106,
    fins: [
        // Not used: it has a ridge.
        [&[[0.45, 0.0], [0.50, 0.01]], &[[0.60, 0.0], [0.51, 0.01]]],
        [
            &[
                [0.200, -0.015],
                [0.201, 0.005],
                [0.205, 0.022],
                [0.214, 0.044],
                [0.227, 0.066],
                [0.243, 0.086],
                [0.258, 0.0985],
                [0.272, 0.1035],
            ],
            &[
                [0.256, -0.015],
                [0.261, 0.004],
                [0.273, 0.018],
                [0.288, 0.036],
                [0.299, 0.058],
                [0.302, 0.077],
                [0.294, 0.095],
                [0.2760, 0.1036],
            ],
        ],
        [
            &[
                [0.930, -0.001],
                [0.942, 0.010],
                [0.960, 0.030],
                [0.982, 0.054],
                [1.004, 0.078],
                [1.022, 0.098],
                [1.034, 0.111],
                [1.043, 0.117],
            ],
            &[
                [0.997, -0.001],
                [1.012, 0.005],
                [1.028, 0.018],
                [1.041, 0.038],
                [1.049, 0.062],
                [1.051, 0.085],
                [1.049, 0.104],
                [1.0445, 0.1165],
            ],
        ],
    ],
    grown: [1.0, 1.0],
    thick: [0.0040, 0.0085, 0.0060],
    arm: vec3(0.228, -0.052, 0.062),
    long: 4_100.0,
};

const SPERM_BELLY: &Line = &[
    [0.0, 0.0289],
    [0.0004, 0.0202],
    [0.002, 0.0100],
    [0.008, -0.0080],
    [0.020, -0.0260],
    [0.040, -0.0440],
    [0.060, -0.0540],
    [0.090, -0.0600],
    [0.140, -0.0630],
    [0.200, -0.0700],
    [0.212, -0.0785],
    [0.225, -0.0890],
    [0.240, -0.0975],
    [0.280, -0.1085],
    [0.360, -0.1160],
    [0.460, -0.1160],
    [0.560, -0.1040],
    [0.660, -0.0840],
    [0.750, -0.0600],
    [0.840, -0.0400],
    [0.920, -0.0250],
    [0.970, -0.0100],
    [1.0, -0.0018],
];

/// A grown sperm whale bull. Its hull is the great nose alone; the lower jaw
/// hangs under it, see [`Plan::jaw`].
pub static SPERM_BULL: Plan = Plan {
    coat: Coat::Sperm,
    back: &[
        [0.0, 0.0290],
        [0.0004, 0.0378],
        [0.002, 0.0480],
        [0.008, 0.0650],
        [0.020, 0.0780],
        [0.040, 0.0850],
        [0.080, 0.0870],
        [0.150, 0.0868],
        [0.250, 0.0890],
        [0.320, 0.0935],
        [0.420, 0.1000],
        [0.520, 0.1010],
        [0.600, 0.0960],
        [0.660, 0.0875],
        [0.750, 0.0690],
        [0.840, 0.0480],
        [0.920, 0.0285],
        [0.970, 0.0110],
        [1.0, 0.0018],
    ],
    belly: SPERM_BELLY,
    wide: &[
        [0.0, 0.0010],
        [0.0004, 0.0084],
        [0.002, 0.0180],
        [0.008, 0.0320],
        [0.020, 0.0440],
        [0.040, 0.0530],
        [0.080, 0.0610],
        [0.150, 0.0690],
        [0.220, 0.0770],
        [0.300, 0.0840],
        [0.400, 0.0890],
        [0.500, 0.0860],
        [0.600, 0.0730],
        [0.700, 0.0520],
        [0.800, 0.0320],
        [0.880, 0.0180],
        [0.940, 0.0100],
        [1.0, 0.0030],
    ],
    lips: &[
        [0.0, 0.0200],
        [0.020, -0.0260],
        [0.040, -0.0440],
        [0.060, -0.0540],
        [0.090, -0.0600],
        [0.140, -0.0630],
        [0.200, -0.0700],
    ],
    look: vec2(0.2400, -0.0310),
    ball: 0.0034,
    blow: 0.030,
    crease: 0.0,
    fins: [
        [
            &[
                [0.545, 0.086],
                [0.572, 0.094],
                [0.597, 0.1005],
                [0.618, 0.1055],
                [0.634, 0.1085],
                [0.648, 0.1096],
            ],
            &[
                [0.716, 0.072],
                [0.704, 0.083],
                [0.692, 0.093],
                [0.681, 0.1010],
                [0.670, 0.1065],
                [0.656, 0.1094],
            ],
        ],
        [
            &[
                [0.312, -0.020],
                [0.312, 0.008],
                [0.316, 0.030],
                [0.324, 0.053],
                [0.337, 0.073],
                [0.352, 0.0845],
            ],
            &[
                [0.366, -0.020],
                [0.371, 0.008],
                [0.379, 0.030],
                [0.3845, 0.053],
                [0.379, 0.073],
                [0.361, 0.0842],
            ],
        ],
        [
            &[
                [0.912, -0.001],
                [0.928, 0.012],
                [0.953, 0.040],
                [0.980, 0.075],
                [1.003, 0.104],
                [1.020, 0.1225],
                [1.031, 0.1290],
            ],
            &[
                [1.000, -0.001],
                [1.013, 0.007],
                [1.021, 0.028],
                [1.027, 0.060],
                [1.033, 0.090],
                [1.038, 0.113],
                [1.036, 0.1282],
            ],
        ],
    ],
    grown: [1.10, 1.04],
    thick: [0.0190, 0.0088, 0.0066],
    arm: vec3(0.338, -0.056, 0.068),
    long: 15_500.0,
};

/// Teeth on each side of a sperm whale's lower jaw; above it has pits.
pub const PEGS: usize = 22;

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
    /// The fins it has; a beluga has none on its back.
    #[must_use]
    pub fn blades(&self) -> &'static [Fin] {
        &FINS[usize::from(self.coat == Coat::Beluga)..]
    }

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
        let mut round = 0.94 - 0.16 * head + 0.40 * stock;
        let (mut up, mut wide) = (s, wide);
        if self.coat == Coat::Sperm {
            // A box with round edges in front, drawn in towards the palate.
            let nose = smooth(0.262, 0.160, x);
            up = s.signum() * s.abs().powf(1.0 - 0.24 * nose);
            round = 0.94 - 0.24 * nose + 0.40 * stock;
            wide *= 1.0 - 0.52 * nose * smooth(0.05, -0.95, s);
        }
        let y = (top + low) * 0.5 + (top - low) * 0.5 * up;
        vec3(x, y, wide * c.max(0.0).powf(round))
    }

    /// How far back the fold between beak and brow is, `s` from the side 0
    /// to the top 1.
    fn fold(&self, s: f32) -> f32 {
        self.crease + 0.0190 * (1.0 - s).max(0.0).powf(1.3)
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
                let black = vec3(0.0060, 0.0062, 0.0070) * (1.0 + 0.30 * cloud + 0.12 * fine);
                let white = vec3(0.80, 0.775, 0.70) * (1.0 - 0.06 * cloud.abs() - 0.03 * fine);
                (black.lerp(white, self.white(x, y, a, cloud)), 0.0)
            }
            Coat::Dolphin => {
                let sway = 0.035 * noise(p * vec2(9.0, 14.0)) + 0.012 * cloud;
                let cape = vec3(0.034, 0.040, 0.047);
                let flank = vec3(0.118, 0.124, 0.130);
                let belly = vec3(0.490, 0.445, 0.425);
                let t = a + sway;
                let from = 0.735 - 0.10 * smooth(0.55, 0.85, x) + 0.05 * bump(x - 0.13, 0.06);
                let mut c = flank.lerp(cape, smooth(from - 0.09, from + 0.08, t));
                let low = 0.37 - 0.05 * bump(x - 0.23, 0.05) - 0.31 * smooth(0.60, 0.80, x);
                // The jaw and the throat are pale up to the lips.
                let low = low + 0.09 * smooth(0.18, 0.10, x);
                c = c.lerp(belly, 0.92 * smooth(low + 0.09, low - 0.05, t));
                // A blaze runs from the brow to the blowhole, a stripe from
                // the eye to the beak and another to the flipper.
                let on = smooth(0.045, 0.06, x) * smooth(0.13, 0.115, x);
                c = c.lerp(flank * 1.35, 0.70 * on * bump(a - 0.80, 0.060));
                let line = self.look.y + 0.0010 + (self.look.x - x) * 0.17;
                let stripe = smooth(0.054, 0.064, x) * smooth(0.146, 0.130, x);
                let wide = 0.0046 + 0.0012 * noise(p * vec2(60.0, 40.0));
                c = c.lerp(cape * 0.9, 0.80 * stripe * bump(y - line, wide));
                // It turns up there, and hugs the fold round the brow.
                let to = x - self.fold(f.sin()) - 0.0020;
                let brow = smooth(line - 0.003, line + 0.002, y);
                c = c.lerp(cape * 0.9, 0.75 * brow * bump(to, 0.0036));
                let down = self.look.y - (x - self.look.x) * 0.34;
                let arm = smooth(0.135, 0.148, x) * smooth(0.220, 0.19, x);
                c = c.lerp(cape, 0.55 * arm * bump(y - down, 0.0065));
                // The tip of the beak is worn white.
                c = c.lerp(
                    vec3(0.46, 0.43, 0.41),
                    0.55 * smooth(0.012, 0.002, x + 0.004 * fine),
                );
                (c * (1.0 + 0.09 * cloud + 0.05 * fine), 0.0)
            }
            Coat::Sperm => {
                // Seen from in front the hide has no pole: there it is laid
                // out flat.
                let flat = smooth(0.030, 0.016, x);
                let (mut c, mut l) = (Vec3::ZERO, 0.0);
                if flat < 1.0 {
                    let (own, lift) = Self::prune(q, x, a, cloud, fine);
                    (c, l) = (own * (1.0 - flat), lift * (1.0 - flat));
                }
                if flat > 0.0 {
                    let z = self.hull(x, a).z;
                    let q = vec2(y + 3.0, z * side + 1.7);
                    let fine = noise(q * 420.0) + 0.6 * noise(q * 900.0);
                    let cloud = noise(q * vec2(22.0, 34.0)) + 0.6 * noise(q * vec2(60.0, 90.0));
                    let (own, lift) = Self::prune(q, x, a, cloud, fine);
                    (c, l) = (c + own * flat, l + lift * flat);
                }
                (c, l)
            }
            Coat::Beluga => self.pale(q, y, a, cloud, fine),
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
            let mark = match self.coat {
                Coat::Orca => 0.075,
                Coat::Dolphin => 0.30,
                Coat::Sperm => 0.17,
                Coat::Beluga => 0.0,
            };
            // On white hide they heal darker.
            let healed = if self.coat == Coat::Beluga {
                colour * 0.72
            } else {
                colour.max(Vec3::splat(mark))
            };
            colour = colour.lerp(healed, 0.75 * on);
            lift -= 0.00006 * on;
        }
        lift += 0.00003 * fine;
        (colour, lift)
    }

    /// The hide of a beluga: ivory, thick and soft, with ripples as fine as
    /// those in sand round its eye and over its cheeks.
    fn pale(&self, q: Vec2, y: f32, a: f32, cloud: f32, fine: f32) -> (Vec3, f32) {
        let x = q.x;
        let mut c = vec3(0.520, 0.508, 0.472) * (1.0 + 0.035 * cloud + 0.020 * fine);
        // A yellow bloom where old skin has not come off yet.
        let old = smooth(0.05, 0.55, noise(q * vec2(7.0, 11.0) + 21.0) + 0.35 * cloud);
        c = c.lerp(vec3(0.490, 0.445, 0.350), 0.30 * old);
        // Small dents and spots, grey.
        let pock = noise(q * vec2(120.0, 150.0) + 4.0) + 0.4 * noise(q * 420.0 + 2.0);
        c = c.lerp(vec3(0.33, 0.32, 0.31), 0.34 * smooth(0.60, 0.78, pock));
        // The ripples run round the eye, and up and down over the cheek.
        let p = vec2(x, y);
        let to = p - self.look;
        let r = to.length();
        let sway = 0.0022 * noise(p * 95.0) + 0.0008 * noise(p * 330.0);
        let round = ((r + sway) * TAU / 0.00235).sin();
        let down = ((x + 0.35 * y + 1.4 * sway) * TAU / 0.00210).sin();
        let patch = 0.55 + 0.75 * noise(p * vec2(38.0, 30.0) + 6.0);
        let face = smooth(0.012, 0.030, x) * smooth(0.165, 0.125, x) * patch.clamp(0.0, 1.0);
        let some = smooth(
            -0.25,
            0.45,
            noise(to * vec2(70.0, 90.0) + 12.0) + 0.5 * to.x / r.max(0.001),
        );
        let near = bump(r - 0.0165, 0.0080) * some;
        let cheek = face * bump(x - 0.066, 0.026) * bump(y - 0.004, 0.017) * (1.0 - near);
        let mut lift = 0.000070 * near * face.max(0.45) * round + 0.000095 * cheek * down;
        // Folds of the neck run round it, under the chin deepest.
        let ring = noise(vec2(x * 130.0 + 0.9 * noise(vec2(a * 9.0, 3.0)), a * 3.0));
        let neck = bump(x - 0.150, 0.026) * (0.35 + 0.65 * smooth(0.75, 0.2, a));
        lift -= 0.00050 * neck * (1.0 - (2.2 * ring).abs()).max(0.0).powi(3);
        // Thinner hide lets a little blood through at the lips.
        let lip = along(self.lips, x.min(0.070));
        let near = bump(y - lip, 0.0040) * smooth(0.078, 0.060, x);
        c = c.lerp(vec3(0.50, 0.43, 0.40), 0.35 * near);
        // Tan and scuffed at the tip.
        let tip = smooth(0.012, 0.002, x + 0.006 * noise(p * 260.0));
        c = c.lerp(vec3(0.40, 0.33, 0.27), 0.40 * tip);
        (c, lift)
    }

    /// How the soft parts of a beluga stand out of its smooth hull.
    fn blubber(&self, x: f32, y: f32, a: f32, z: f32) -> f32 {
        let mut lift = 0.0;
        // The brow hangs over the lips: a hollow runs back from the front and
        // dies out short of the eye.
        let lip = along(self.lips, x.min(0.070));
        let shelf = lip + 0.0165 - 0.05 * x;
        let on = smooth(0.006, 0.014, x) * smooth(0.085, 0.045, x);
        lift -= on * 0.0021 * bump(y - shelf, 0.0066);
        lift += on * 0.0022 * bump(y - shelf - 0.0170, 0.0125);
        // The upper lip is a soft roll, the lower one a fuller roll.
        let lips = smooth(0.0, 0.008, x) * smooth(0.074, 0.050, x);
        lift += lips * 0.0008 * bump(y - lip - 0.0068, 0.0046);
        lift += lips * 0.0006 * bump(y - lip + 0.0070, 0.0055);
        // A dimple and a pad behind the corner of the mouth.
        let q = vec2(x, y) - vec2(0.0760, -0.0150);
        lift += 0.0016 * bump(q.length(), 0.0070);
        // The skull shows over the eye, and the temple is hollow.
        let q = vec2(x, y) - self.look;
        lift += 0.0014 * bump(vec2(q.x, 1.5 * (q.y - 0.0125)).length(), 0.0110);
        lift -= 0.0012 * bump(vec2(q.x + 0.022, q.y - 0.012).length(), 0.0100);
        // Behind the jaw the head ends in a collar of blubber.
        let at = 0.1390 + 0.018 * smooth(0.05, 0.55, a) + 0.0015 * noise(vec2(a * 7.0, 9.0));
        let on = smooth(0.70, 0.40, a);
        lift -= on * 0.0030 * bump(x - at, 0.0036);
        lift += on * 0.0022 * bump(x - at - 0.0130, 0.0110);
        // Long rolls of fat along the belly, with a furrow between them.
        let roll = smooth(0.30, 0.38, x) * smooth(0.76, 0.62, x);
        let sway = 0.035 * noise(vec2(x * 7.0, 3.0));
        lift += roll * 0.0042 * bump(a - 0.215 - sway, 0.085);
        lift -= roll * 0.0034 * bump(a - 0.375 - sway, 0.040);
        lift -= roll * 0.0022 * bump(a, 0.070);
        // The ridge on its back, notched across.
        let ridge = smooth(0.425, 0.475, x) * smooth(0.635, 0.560, x);
        let notch = 1.0 - 0.35 * smooth(0.25, 0.55, noise(vec2(x * 210.0, 5.0)));
        lift + ridge * 0.0068 * notch * bump(z, 0.0052)
    }

    /// The hide of a sperm whale: smooth on the nose, wrinkled like a prune
    /// behind it, with the ring marks of squid.
    fn prune(q: Vec2, x: f32, a: f32, cloud: f32, fine: f32) -> (Vec3, f32) {
        let mut lift = 0.0;
        let base = vec3(0.092, 0.086, 0.081);
        let mut c = base * (1.0 + 0.20 * cloud + 0.10 * fine);
        // Old skin comes off in sheets and leaves paler ground.
        let bare = noise(q * vec2(9.0, 13.0) + 3.0) + 0.5 * noise(q * vec2(31.0, 44.0));
        c = c.lerp(
            vec3(0.155, 0.149, 0.142),
            0.55 * smooth(0.10, 0.32, bare + 0.10 * fine),
        );
        // The wrinkles: short waves that run on along the body.
        let there = smooth(0.225, 0.33, x) * smooth(0.985, 0.90, x);
        let bend = vec2(noise(q * 17.0), noise(q * 17.0 + 40.0)) * 0.012;
        let w = q + bend;
        for (long, across, deep) in [(13.0f32, 92.0f32, 0.00105f32), (30.0, 190.0, 0.00034)] {
            let n = noise(w * vec2(long, across));
            let fold = smooth(1.0, 0.0, (2.2 * n).abs());
            lift -= there * deep * fold * fold;
            c *= 1.0 - 0.20 * there * fold * fold;
        }
        lift += there * 0.0015 * noise(w * vec2(9.0, 46.0));
        // Round the mouth and under the belly it is white, in blotches.
        let blot = noise(q * vec2(26.0, 38.0) + 8.0) + 0.6 * noise(q * vec2(80.0, 110.0));
        let lip = smooth(0.10, 0.02, a) * smooth(0.215, 0.18, x) * smooth(0.03, 0.05, x);
        let belly = 0.8 * bump(x - 0.60, 0.10) * smooth(0.24, 0.02, a);
        let pale = smooth(0.42, 0.62, lip.max(belly) * (1.0 + 0.9 * blot));
        c = c.lerp(vec3(0.52, 0.51, 0.49), 0.85 * pale);
        // Where a squid held on.
        for (k, wide) in [(0.0f32, 0.021f32), (1.0, 0.013)] {
            let cell = ((q + 0.37 * k) / wide).floor();
            let luck = |s: f32| noise(cell * 2.71 + s + 11.0 * k);
            let front = smooth(0.30, 0.12, x) + 0.10;
            if luck(4.0) + 0.5 > 0.40 * front {
                continue;
            }
            let mid = (cell + 0.5 + 0.35 * vec2(luck(1.0), luck(7.0))) * wide - 0.37 * k;
            let far = (q - mid).length() * (1.0 + 0.06 * noise(q * 900.0));
            let r = wide * (0.13 + 0.10 * luck(2.0).abs());
            let ring = bump(far - r, 0.00034) * (0.75 + 0.5 * noise(q * 700.0));
            c = c.lerp(vec3(0.21, 0.205, 0.195), 0.42 * ring.clamp(0.0, 1.0));
            lift -= 0.00010 * ring;
        }
        // Long rakes over the nose.
        let rake = q + 0.02 * vec2(noise(q * 6.0), noise(q * 6.0 + 9.0));
        let line = noise(vec2(
            rake.x * 5.0 + rake.y * 9.0,
            rake.y * 210.0 - rake.x * 90.0,
        ));
        let on = smooth(0.62, 0.70, line) * smooth(0.36, 0.20, x);
        c = c.lerp(vec3(0.17, 0.165, 0.16), 0.40 * on);
        // Old fights and the arms of squid leave thin loose lines all over
        // the head.
        for (k, size) in [(0.0f32, 13.0f32), (1.0, 21.0), (2.0, 31.0)] {
            let way = noise(q * size + 0.25 * noise(q * 60.0 + k) + 50.0 + 9.0 * k);
            let near = noise(q * vec2(24.0, 31.0) + 80.0 + 13.0 * k);
            let there = smooth(0.12, 0.30, near) * smooth(0.40, 0.18, x);
            let thin = 0.0032 * size / 13.0;
            c = c.lerp(
                vec3(0.24, 0.235, 0.225),
                0.50 * there * bump(way - 0.08, thin),
            );
        }
        // The front of the nose is worn pale below.
        let worn = smooth(0.032, 0.004, x) * smooth(0.62, 0.30, a);
        let flake = 0.5 * blot + 1.1 * noise(q * vec2(170.0, 210.0) + 3.0) + 0.7 * fine;
        let pale = smooth(0.75, 1.75, worn * (1.0 + 1.3 * flake));
        c = c.lerp(vec3(0.33, 0.32, 0.305), 0.60 * pale);
        (c, lift)
    }

    /// The lower jaw of a sperm whale and its hide: `u` from tip to root and
    /// `v` round it from the top, `gape` how far it hangs open.
    #[must_use]
    pub fn jaw(u: f32, v: f32, gape: f32) -> (Vec3, Vec3) {
        let x = 0.052 + 0.200 * u;
        let (s, c) = (v * TAU).sin_cos();
        let tip = (1.0 - (1.0 - (u / 0.05).min(1.0)).powi(2)).sqrt();
        let half = (0.0072 + 0.0040 * smooth(0.0, 0.55, u) + 0.0250 * smooth(0.45, 1.0, u)) * tip;
        let tall = (0.0060 + 0.0036 * smooth(0.1, 0.7, u) + 0.0110 * smooth(0.60, 1.0, u)) * tip;
        // Flat on top between the rows of teeth.
        let up = if c > 0.0 {
            c.powf(0.55) * 0.75
        } else {
            -(-c).powf(0.85)
        };
        // Shut, it lies in a trough of the palate and its teeth in their pits.
        let mid = along(SPERM_BELLY, x.min(0.20)) - 0.0024 - 0.0050 * smooth(0.45, 0.80, u)
            + 0.0130 * smooth(0.78, 1.0, u);
        let hinge = vec2(0.236, -0.070);
        let p = vec2(x, mid + tall * up) - hinge;
        let (sg, cg) = gape.sin_cos();
        let y = hinge.y + p.y * cg + p.x * sg;
        let q = vec2(x * 1.0, 0.06 * v);
        let fine = noise(q * 420.0) + 0.6 * noise(q * 900.0);
        let blot = noise(q * vec2(60.0, 90.0)) + 0.6 * noise(q * vec2(170.0, 240.0));
        let dark = vec3(0.066, 0.063, 0.061) * (1.0 + 0.12 * fine);
        let gum = vec3(0.60, 0.56, 0.535) * (1.0 + 0.04 * fine);
        // White within and on the lips, speckled; grey below.
        let white = smooth(0.0, 0.45, c + 0.35 * blot) * smooth(0.90, 0.62, u);
        let spots = smooth(0.42, 0.56, noise(q * vec2(150.0, 210.0) + 5.0)) * smooth(0.65, 0.1, c);
        let colour = dark.lerp(gum, white * (1.0 - 0.85 * spots));
        (
            vec3(
                hinge.x + p.x * cg - p.y * sg,
                y,
                half * s.signum() * s.abs().powf(0.8),
            ),
            colour,
        )
    }

    /// A tooth of that jaw, root and tip and how thick it is.
    #[must_use]
    pub fn peg(i: usize, side: f32, gape: f32) -> (Vec3, Vec3, f32) {
        let t = (i as f32 + 0.5) / PEGS as f32;
        let u = 0.035 + 0.80 * t;
        let at = Self::jaw(u, 0.155, gape).0;
        let size = 0.0080 * (0.62 + 0.45 * (t * PI).sin()) * (1.0 + 0.10 * (i as f32 * 2.4).sin());
        let lean = vec3(0.16 + 0.06 * (i as f32 * 1.7).sin(), 1.0, 0.22).normalize();
        let at = vec3(at.x, at.y - 0.0016, at.z * 0.80);
        let tip = at + lean * size;
        let s = vec3(1.0, 1.0, side);
        (at * s, tip * s, size * 0.24)
    }

    /// How white an orca is there.
    fn white(&self, x: f32, y: f32, a: f32, cloud: f32) -> f32 {
        let wave = 0.0030 * noise(vec2(x * 34.0, a * 9.0)) + 0.0008 * cloud;
        let soft = |d: f32, wide: f32| smooth(wide, -wide, d);
        // Chin and throat, up to the lips and back to the flippers.
        let throat = {
            let edge = along(
                &[
                    [0.078, -0.0150],
                    [0.086, -0.0165],
                    [0.100, -0.0225],
                    [0.120, -0.0330],
                    [0.145, -0.0470],
                    [0.168, -0.0600],
                    [0.182, -0.0670],
                    [0.190, -0.0760],
                    [0.194, -0.0900],
                    [0.196, -0.1200],
                ],
                x,
            );
            let lip = along(self.lips, x.min(0.078)) - 0.0010;
            // Under the eye a black hook reaches down into it.
            let hook = 0.0056 * bump(x - 0.0825, 0.0040) + 0.0026 * bump(x - 0.089, 0.0034);
            let edge = if x < 0.078 { lip } else { edge } - hook;
            // The tip of the nose is black all round.
            let nose = 0.0075 + 0.0010 * noise(vec2(y * 300.0, 3.0));
            soft(y - edge - 1.2 * wave * smooth(0.075, 0.10, x), 0.0008) * soft(nose - x, 0.0010)
        };
        // A narrow band between the flippers, wider over the belly, that
        // ends in a point under the tail.
        let half = along(
            &[
                [0.170, 0.160],
                [0.205, 0.108],
                [0.290, 0.085],
                [0.360, 0.088],
                [0.450, 0.112],
                [0.530, 0.165],
                [0.590, 0.180],
                [0.640, 0.140],
                [0.700, 0.085],
                [0.760, 0.030],
                [0.775, -0.030],
                [1.0, -0.100],
            ],
            x,
        );
        let band = if x < 0.170 {
            0.0
        } else {
            soft(a - half - 2.0 * wave, 0.006)
        };
        // From it a broad lobe swings up either flank.
        let up = along(
            &[
                [0.500, -0.050],
                [0.530, 0.120],
                [0.565, 0.225],
                [0.600, 0.330],
                [0.640, 0.425],
                [0.680, 0.485],
                [0.720, 0.510],
                [0.752, 0.495],
                [0.775, 0.445],
                [0.788, 0.380],
                [0.794, 0.300],
                [0.796, 0.100],
            ],
            x,
        );
        let low = along(
            &[
                [0.500, -0.100],
                [0.620, -0.050],
                [0.650, 0.060],
                [0.690, 0.150],
                [0.730, 0.215],
                [0.765, 0.270],
                [0.788, 0.320],
                [0.800, 0.360],
            ],
            x,
        );
        let edge = 0.007;
        let lobe = smooth(up + edge, up - edge, a + 2.5 * wave)
            * smooth(low - edge, low + edge, a + 2.5 * wave);
        // Over the eye a leaf, blunt in front and drawn out behind.
        let patch = {
            let d = vec2(x, y) - vec2(0.1265, 0.0105);
            let (s, c) = 0.21f32.sin_cos();
            let e = vec2(d.x * c - d.y * s, d.y * c + d.x * s) / vec2(0.0440, 0.0112);
            let e = vec2(
                e.x,
                e.y * (1.0 + 0.26 * e.x)
                    + 0.08 * (1.0 - e.x * e.x)
                    + 0.42 * (-e.x).max(0.0).powi(2),
            );
            let far = (e.x.abs().powf(if e.x < 0.0 { 2.0 } else { 1.5 }) + e.y.abs().powf(1.75))
                .powf(0.5);
            soft((far - 1.0) * 0.0180 + 0.35 * wave, 0.0007)
        };
        // White under the flukes runs a little way up the stock.
        let stock = smooth(0.905, 0.955, x + 0.10 * wave) * soft(a - 0.24 - 2.0 * wave, 0.03);
        // The saddle: pale behind the fin, brushed out along the back, with
        // a hook that reaches down and forward.
        let low = along(
            &[
                [0.418, 1.500],
                [0.428, 1.020],
                [0.434, 0.860],
                [0.440, 0.700],
                [0.452, 0.630],
                [0.466, 0.625],
                [0.486, 0.680],
                [0.515, 0.755],
                [0.560, 0.845],
                [0.620, 0.915],
                [0.700, 0.985],
                [0.760, 1.050],
            ],
            x,
        );
        let brushed = 0.012 + 0.16 * smooth(0.46, 0.64, x);
        let comb = 0.05 * smooth(0.45, 0.56, x) * noise(vec2(x * 16.0 + a * 5.0, a * 95.0));
        let saddle = smooth(-0.35 * brushed, brushed, a - low + 2.0 * wave + comb);
        let streak = 0.82 + 0.30 * noise(vec2(x * 40.0 + a * 9.0, a * 160.0)) + 0.08 * cloud;
        throat
            .max(band)
            .max(lobe)
            .max(patch)
            .max(stock)
            .max(0.26 * saddle * streak.clamp(0.0, 1.2))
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
        let beluga = self.coat == Coat::Beluga;
        if beluga {
            lift += self.blubber(x, y, a, if s > 0.0 { z } else { 1.0 });
            let ridge = smooth(0.43, 0.48, x) * smooth(0.64, 0.58, x);
            if s > 0.0 {
                let worn = 0.5 + 0.7 * noise(vec2(x * 150.0, 5.0));
                colour = colour.lerp(
                    vec3(0.20, 0.19, 0.18),
                    0.55 * ridge * worn.clamp(0.0, 1.0) * bump(z, 0.0030),
                );
            }
        }

        // The mouth.
        let corner = self.lips[self.lips.len() - 1][0];
        let sperm = self.coat == Coat::Sperm;
        if sperm {
            // A fold runs back from the corner of the mouth, under the eye.
            // It climbs where the lips end.
            let path = |x: f32| {
                along(
                    &[
                        [0.1500, -0.0660],
                        [0.1650, -0.0655],
                        [0.1780, -0.0635],
                        [0.1880, -0.0600],
                        [0.1950, -0.0560],
                        [0.2005, -0.0515],
                        [0.2045, -0.0470],
                    ],
                    x,
                )
            };
            let steep = (path(x + 0.002) - path(x - 0.002)) / 0.004;
            let d = (y - path(x)) / (1.0 + steep * steep).sqrt();
            let on = smooth(0.155, 0.172, x) * smooth(0.2040, 0.194, x);
            lift -= on * 0.0026 * bump(d, 0.0010);
            lift += on * 0.0015 * bump(d - 0.0040, 0.0032);
            lift += on * 0.0022 * bump(d + 0.0050, 0.0042);
            colour *= 1.0 - 0.55 * on * bump(d, 0.0009);
            let gum = on * smooth(0.0, -0.0010, d) * smooth(-0.0060, -0.0030, d);
            colour = colour.lerp(vec3(0.42, 0.40, 0.38), 0.55 * gum * smooth(0.197, 0.182, x));
            // A second, shorter one behind it.
            let d = y + 0.0690 - 0.45 * (x - 0.222);
            let on = smooth(0.214, 0.224, x) * smooth(0.250, 0.236, x);
            lift -= on * 0.0013 * bump(d, 0.0010);
            // The skull stands out round the eye; before it the head is
            // hollow, down to the jaw.
            let q = vec2(x, y) - self.look;
            lift += 0.0042 * bump(vec2(q.x, 1.25 * q.y).length(), 0.0170);
            lift += 0.0018 * bump(vec2(0.7 * q.x, q.y - 0.0070).length(), 0.0065);
            lift -= 0.0062 * bump(vec2(0.55 * (q.x + 0.066), q.y - 0.002).length(), 0.0200);
            lift -= 0.0020 * bump(vec2(0.4 * (q.x + 0.110), q.y - 0.030).length(), 0.0180);
            // Pits for the teeth, along the roof of the mouth.
            let step = 0.200 * 0.80 / PEGS as f32;
            let k = ((x - 0.059) / step - 0.5)
                .round()
                .clamp(0.0, PEGS as f32 - 2.0);
            let pit = vec2(x - 0.059 - (k + 0.5) * step, z - 0.0105).length();
            if s < -0.5 {
                lift -= 0.0022 * smooth(0.0024, 0.0012, pit);
                colour = colour.lerp(vec3(0.40, 0.33, 0.31), 0.7 * bump(pit - 0.0026, 0.0009));
            }
            // Furrows in the throat.
            let furrow = noise(vec2(
                x * 11.0,
                z * 165.0 + 0.8 * noise(vec2(x * 60.0, z * 90.0)),
            ));
            let on = smooth(0.235, 0.255, x) * smooth(0.325, 0.29, x) * smooth(-0.55, -0.8, s);
            lift -= on * 0.0018 * (1.0 - (3.0 * furrow).abs()).max(0.0).powi(2);
        } else if x < corner + 0.01 {
            let d = y - along(self.lips, x.min(corner));
            let there = smooth(corner + 0.003, corner - 0.004, x);
            // The soft lips of a beluga close without a rim.
            let rim = if beluga { 0.35 } else { 1.0 };
            lift -= there * 0.0034 * (0.5 + 0.5 * rim) * bump(d, 0.00042 * (0.4 + 0.6 * rim));
            lift += rim * there * 0.0007 * bump(d + 0.0016, 0.0011);
            lift += rim * there * 0.0005 * bump(d - 0.0015, 0.0010);
            let ink = if beluga {
                0.62 * smooth(0.0002, 0.0014, x)
            } else {
                0.90
            };
            colour = colour.lerp(dark, ink * there * bump(d, 0.00055 * (0.4 + 0.6 * rim)));
            let q = vec2(x, y) - vec2(corner, along(self.lips, corner));
            let far = q.length() + 0.0004 * noise(q * 500.0);
            lift -= rim.powi(2) * 0.0005 * bump(far - 0.0042, 0.0006) * smooth(-0.001, 0.002, q.x);
        }
        if self.crease > 0.0 && s > -0.25 && !beluga {
            // A fold where the beak meets the brow.
            // It runs down and back over the side of the jaw, and fades there.
            let at = self.fold(s);
            let on = smooth(-0.12, 0.45, s);
            lift -= on * 0.0020 * bump(x - at, 0.0014);
            lift += on * on * 0.0006 * bump(x - at - 0.0050, 0.0036);
            colour *= 1.0 - 0.45 * on * bump(x - at, 0.0011);
        }

        if self.coat == Coat::Orca && x < 0.28 && s < 0.1 {
            // Creases where the throat folds when it swallows.
            for (from, to, down, bow) in [
                (0.104f32, 0.172f32, -0.0110f32, 0.0055f32),
                (0.062, 0.118, 0.0020, 0.0040),
            ] {
                let t = (x - from) / (to - from);
                if !(0.0..=1.0).contains(&t) {
                    continue;
                }
                let line = -0.0350 - down - 0.0340 * t * t + bow * (t * PI).sin();
                let line = line + 0.0008 * noise(vec2(x * 90.0, 7.0 + down));
                let ends = (t * PI).sin().max(0.0).sqrt();
                lift -= 0.0011 * ends * bump(y - line, 0.00055);
                lift += 0.0006 * ends * bump(y - line - 0.0022, 0.0018);
                colour *= 1.0 - 0.50 * ends * bump(y - line, 0.00042);
            }
        }

        // The eye between its lids.
        let k = self.ball / 0.0031;
        let e = (vec2(x, y) - self.look) / vec2(1.0, 0.60) / k;
        let r = e.length();
        lift += k * if beluga { 0.0004 } else { 0.0010 } * bump(r - 0.0050, 0.0026);
        lift -= k * 0.0042 * smooth(0.0034, 0.0022, r);
        let ring = r + 0.0006 * noise(e * 110.0) + 0.0003 * noise(e * 420.0);
        // The hide of a beluga folds over the eye alone.
        let over = if beluga {
            0.8 * smooth(-0.0015, 0.004, e.y - 0.25 * e.x)
        } else {
            1.0
        };
        lift -= over * k * 0.0004 * bump(ring - 0.0072, 0.0005) * (0.5 + 0.5 * noise(e * 200.0));
        lift -= if beluga { 0.0 } else { k }
            * 0.0003
            * bump(ring - 0.0098, 0.0005)
            * smooth(0.002, -0.004, e.y);
        let ink = if sperm { 0.55 } else { 0.80 };
        colour = colour.lerp(dark * 2.0, ink * smooth(0.0052, 0.0028, r));
        if beluga {
            // Grey round its lids.
            let ring = smooth(0.0130, 0.0040, r + 0.0010 * noise(e * 300.0));
            colour = colour.lerp(vec3(0.15, 0.145, 0.150), 0.60 * ring);
        }
        // The hole of its ear, as wide as a needle.
        let ear = vec2(x - self.look.x - 0.030, y - self.look.y + 0.004).length();
        colour *= 1.0 - 0.5 * smooth(0.0007, 0.0003, ear);

        if s > 0.0 && sperm {
            // The blowhole is a curved slit, far in front and to the left.
            let to = z * side - 0.019 - 0.0040 * ((x - self.blow) * 260.0).sin();
            let on = smooth(0.0150, 0.0120, (x - self.blow).abs());
            lift += 0.0042 * bump(x - self.blow, 0.020) * bump(z * side - 0.017, 0.017);
            lift -= on * 0.0036 * bump(to, 0.0011);
            lift += on * 0.0012 * bump(to.abs() - 0.0036, 0.0020);
            colour = colour.lerp(dark * 0.6, 0.92 * on * bump(to, 0.0013));
            // Knuckles down the back of the tail.
            let k = ((x - 0.715) / 0.034).clamp(0.0, 6.0);
            let knob = bump(k - k.round(), 0.30) * (1.0 - 0.10 * k);
            let there = smooth(0.700, 0.715, x) * smooth(0.945, 0.92, x);
            lift += there * (0.0030 + 0.0062 * knob) * bump(f - 0.5 * PI, 0.17);
        } else if s > 0.0 {
            // One blowhole, a crescent that opens forward, shut by its plug.
            let at = self.blow - 34.0 * z * z;
            let on = smooth(0.0105, 0.0085, z);
            lift -= on * 0.0030 * bump(x - at, 0.0007);
            lift += on * 0.0011 * bump(x - at + 0.0036, 0.0028);
            if self.coat == Coat::Orca {
                // Its lips stand up round it, with a dip behind.
                lift += 0.0024 * bump(x - at + 0.0030, 0.0060) * smooth(0.024, 0.006, z);
                lift -= 0.0020 * bump(x - at - 0.0100, 0.0070) * smooth(0.020, 0.004, z);
            }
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
        let neck =
            bump(x - self.look.x - 0.060, 0.030) * smooth(-0.75, -0.1, s) * smooth(0.95, 0.5, s);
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
        let rear = smooth(0.80, 1.0, u) * smooth(1.0, 0.86, v);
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
                ) + if self.coat == Coat::Beluga {
                    // The tips of an old bull turn up.
                    vec3(0.0, 0.78, 0.62 * side) * 26.0 * o.powi(3)
                } else {
                    Vec3::ZERO
                }
            }
            Fin::Fluke(side) => {
                let o = q.y;
                thick += 0.0042 * smooth(0.030, 0.0, o) * shape;
                // The tips of a grown bull curl down.
                let curl = if self.coat == Coat::Orca {
                    32.0 * o.powi(4)
                } else {
                    0.0
                };
                vec3(q.x, 0.0004 - 0.10 * o * o - curl, side * o)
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
                let black = vec3(0.0060, 0.0062, 0.0070) * (1.0 + 0.30 * grain);
                if matches!(fin, Fin::Fluke(_)) && under {
                    // White beneath, with a dark rim.
                    let u = u + 0.012 * grain;
                    let rim = smooth(0.06, 0.09, u) * smooth(0.93, 0.89, u) * smooth(0.95, 0.90, v);
                    return black.lerp(vec3(0.78, 0.755, 0.68), rim * smooth(0.02, 0.10, v));
                }
                black
            }
            Coat::Beluga => {
                let c = vec3(0.620, 0.605, 0.560) * (1.0 + 0.05 * grain);
                // The flukes brown with age along their rear edge.
                let rim = match fin {
                    Fin::Fluke(_) => smooth(0.80, 0.99, u + 0.05 * grain),
                    _ => 0.55 * smooth(0.90, 1.0, u.max(v) + 0.03 * grain),
                };
                c.lerp(vec3(0.16, 0.145, 0.125), 0.75 * rim)
            }
            Coat::Sperm => {
                let scar = smooth(0.30, 0.45, noise(q * vec2(34.0, 110.0)) + 0.3 * grain);
                let c = vec3(0.072, 0.068, 0.065) * (1.0 + 0.25 * grain);
                c.lerp(vec3(0.14, 0.137, 0.13), 0.30 * scar)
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

    /// Whose eyes it has.
    #[must_use]
    pub fn sight(&self) -> AnimalEye {
        match self.coat {
            Coat::Sperm => AnimalEye::SpermWhale,
            Coat::Dolphin => AnimalEye::Dolphin,
            // Nearly black, as in every photograph.
            Coat::Orca | Coat::Beluga => AnimalEye::Orca,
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
        let s = if self.coat == Coat::Sperm {
            let nose = smooth(0.262, 0.160, self.look.x);
            s.signum() * s.abs().powf(1.0 / (1.0 - 0.24 * nose))
        } else {
            s
        };
        let z = self
            .hull(self.look.x, s.clamp(-1.0, 1.0).asin() / PI + 0.5)
            .z;
        [1.0f32, -1.0].map(|side| {
            self.look
                .extend((z - if self.coat == Coat::Sperm { 0.52 } else { 0.72 } * self.ball) * side)
        })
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

    /// One of its eyes with what is round it.
    fn orbit(&self, at: Vec3, side: f32) -> Orbit {
        let gaze = vec3(-0.12, 0.0, side).normalize() * self.ball;
        let far = |d: Vec3| self.set(at + d) - self.set(at);
                Orbit {
            who: self.sight(),
            bone: 0,
            at: self.set(at),
            gaze: far(gaze),
            nose: far(Vec3::NEG_X),
            clear: 0.74,
            open: vec2(0.92, 0.70),
            oval: false,
            // Short of the white patch over an orca's eye.
            reach: if self.coat == Coat::Orca { 0.62 } else { 1.00 },
            dark: 0.30,
            edge: Vec3::splat(0.012),
        }
    }

    /// The same with eyes that look about and shut.
    #[must_use]
    pub fn grow_seeing(&self) -> (Body, Lids) {
        let mut body = self.grow();
        let lids = self.orbit(self.eyes()[0], 1.0).moves(&mut body, CARRIED, false);
        (body, lids)
    }

    /// The body for a game, in metres.
    #[must_use]
    pub fn grow(&self) -> Body {
        let mut c = Clay::default();
        let corner = self.lips[self.lips.len() - 1][0];
        let mouth = |x: f32| {
            let on = smooth(0.0, 0.012, x) * smooth(corner + 0.06, corner, x);
            if on <= 0.0 || self.coat == Coat::Sperm {
                return (0.5, 0.0);
            }
            let lip = along(self.lips, x.min(corner));
            (Seam::find(lip, |a| self.hull(x, a).y), on)
        };
        let seam = {
            let home = mouth(0.6 * corner).0;
            Seam::new([120.0 * home, 120.0 * (1.0 - home)], 16.0, home)
        };
        let (across, rows) = (seam.across(), 360usize);
        let mouths: Vec<(f32, f32)> = (0..=rows)
            .map(|j| mouth((j as f32 / rows as f32).powf(1.6)))
            .collect();
        for side in [1.0f32, -1.0] {
            let mut spots: Vec<Vec2> = (0..(across + 1) * (rows + 1))
                .map(|k| {
                    let (i, j) = (k % (across + 1), k / (across + 1));
                    vec2(
                        (j as f32 / rows as f32).powf(1.6),
                        seam.at(i, mouths[j].0, mouths[j].1),
                    )
                })
                .collect();
            let hues = settle(across, &mut spots, |q| self.flank(q.x, q.y, side).1);
            let spot = |k: usize| (spots[k].x, spots[k].y);
            let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                .map(|k| {
                    let (x, a) = spot(k);
                    let p = self.flank(x, a, side).0;
                    (self.set(p), hues[k])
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
        for &fin in self.blades() {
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
        if self.coat == Coat::Sperm {
            let gape = 0.0;
            let spot = |k: usize| ((k / 41) as f32 / 90.0, (k % 41) as f32 / 40.0);
            let grid: Vec<(Vec3, Vec3)> = (0..41 * 91)
                .map(|k| {
                    let (u, v) = spot(k);
                    let (p, colour) = Self::jaw(u, v, gape);
                    (self.set(p), colour)
                })
                .collect();
            let out = |k: usize| {
                let (s, c) = (spot(k).1 * TAU).sin_cos();
                vec3(s, c, smooth(0.03, 0.0, spot(k).0))
            };
            c.sheet(40, 90, &grid, out, [0.30, 0.0], |_| lone(0));
            for i in 0..2 * PEGS {
                let side = if i < PEGS { 1.0 } else { -1.0 };
                let (at, tip, thick) = Self::peg(i % PEGS, side, gape);
                let grid: Vec<(Vec3, Vec3)> = (0..9 * 6)
                    .map(|k| {
                        let (s, c) = ((k % 9) as f32 / 8.0 * TAU).sin_cos();
                        let t = (k / 9) as f32 / 5.0;
                        let r = thick * (1.0 - t.powf(2.4)).max(0.0).sqrt();
                        let p = at.lerp(tip, t) + vec3(c * r, 0.0, s * r);
                        (self.set(p), vec3(0.66, 0.58, 0.42))
                    })
                    .collect();
                let out = |k: usize| {
                    let (s, c) = ((k % 9) as f32 / 8.0 * TAU).sin_cos();
                    vec3(s, 0.2, -c)
                };
                c.sheet(8, 5, &grid, out, [0.22, 0.0], |_| lone(0));
            }
        }
        for (at, side) in self.eyes().into_iter().zip([1.0f32, -1.0]) {
            self.orbit(at, side).fit(&mut c);
        }
        c.done(&self.bones())
    }

    /// What is inside this cetacean, skinned to [`Self::bones`].
    #[must_use]
    pub fn innards(&self, cell: f32) -> Innards {
        let (brain_x, cavity, blow_z, seed) = match self.coat {
            Coat::Orca => (0.145, [0.22, 0.71], 0.0, 0x0ACA_0001),
            Coat::Dolphin => (0.175, [0.24, 0.72], 0.0, 0xD01F_0002),
            Coat::Beluga => (0.150, [0.22, 0.71], 0.0, 0xBE10_0003),
            Coat::Sperm => (0.275, [0.35, 0.75], 0.014, 0x59E4_0004),
        };
        let rig = CetaceanRig {
            back: self.back,
            belly: self.belly,
            wide: self.wide,
            joints: &JOINTS,
            long_mm: self.long,
            rest_mm: self.bones(),
            blow_x: self.blow,
            blow_z,
            brain_x,
            cavity,
            calf: false,
            seed,
            hull: |x, a| self.hull(x, a),
        };
        cetacean_innards(&rig, cell)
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
            Coat::Sperm => Stroke {
                fast: 8.5,
                slow: 1.4,
                rate: 0.42,
                sweep: 0.80,
                lag: 0.62,
                row: 0.14,
                turn: 0.32,
                rises: true,
            },
            Coat::Beluga => Stroke {
                fast: 3.8,
                slow: 1.1,
                rate: 0.70,
                sweep: 0.90,
                lag: 0.60,
                row: 0.24,
                turn: 1.0,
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
        let way = match self.coat {
            Coat::Orca => &water::ORCA,
            Coat::Sperm => &water::SPERM_WHALE,
            Coat::Dolphin => &water::BOTTLENOSE,
            Coat::Beluga => &water::BELUGA,
        };
        Swimmer::new(stroke, rest, at, yaw, time).by(way, self.long * 0.001, &JOINTS)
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
        for plan in [&ORCA_BULL, &ORCA_COW, &BOTTLENOSE, &SPERM_BULL, &BELUGA] {
            let pose = plan.swimmer(Vec3::ZERO, 0.0, 0.0).pose();
            crate::swim::look_over(&plan.grow(), &pose, plan.long * 0.001 * 1.04);
        }
    }

    #[test]
    fn they_swim_to_their_places() {
        crate::swim::try_out(ORCA_BULL.swimmer(vec3(5.0, 0.0, 5.0), 2.0, 0.3), 40.0);
        crate::swim::try_out(SPERM_BULL.swimmer(vec3(5.0, 0.0, 5.0), 2.0, 0.3), 48.0);
        crate::swim::try_out(BOTTLENOSE.swimmer(vec3(2.0, 0.0, 1.0), 2.0, 0.3), 24.0);
        crate::swim::try_out(BELUGA.swimmer(vec3(2.0, 0.0, 1.0), 2.0, 0.3), 30.0);
    }

    /// Every move begins and ends in plain swimming, with nothing thrown about
    /// on the way, and it can hang still and look up.
    #[test]
    fn it_plays() {
        use crate::swim::Move;
        let mut fish = BOTTLENOSE.swimmer(Vec3::ZERO, 0.0, 0.3);
        let dt = 1.0 / 60.0;
        let left = |f: &Swimmer| (f.pose().joints[0].0 * Vec3::X).y;
        for what in [
            Move::Roll {
                left: true,
                turns: 2,
            },
            Move::Nudge,
            Move::Nod,
            Move::Tilt { left: false },
        ] {
            assert!(fish.play(what) && !fish.play(Move::Nod));
            let (mut was, mut span) = (fish.pose(), [0.0f32; 2]);
            let mut steps = 0;
            while fish.playing().is_some() {
                fish.step(dt, vec3(0.0, 0.0, 900.0), false);
                let now = fish.pose();
                for (a, b) in was.joints.iter().zip(&now.joints) {
                    let turned = a.0.angle_between(b.0);
                    assert!(turned < 0.16, "{what:?} turns {turned} in one step");
                    assert!(a.1.distance(b.1) < 0.12, "{what:?}");
                }
                was = now;
                let l = left(&fish);
                span = [span[0].min(l), span[1].max(l)];
                steps += 1;
                assert!(steps < 60 * 6, "{what:?} does not end");
            }
            if matches!(what, Move::Roll { .. }) {
                assert!(span[0] < -0.9 && span[1] > 0.9, "{span:?}");
            }
        }
        fish.lean = 1.2;
        for _ in 0..60 * 4 {
            fish.step(dt, vec3(0.0, 0.0, 900.0), false);
        }
        assert!(left(&fish) < -0.7, "its left side is down: {}", left(&fish));
        (fish.lean, fish.hang) = (0.0, Some(0.6));
        for _ in 0..60 * 8 {
            fish.step(dt, vec3(0.0, 0.0, 900.0), false);
        }
        let nose = (fish.pose().joints[0].0 * Vec3::Z).y;
        assert!(
            fish.speed < 0.2 && nose > 0.35,
            "{} m/s, {nose}",
            fish.speed
        );
    }

    /// Over the top of a leap its back is round and its tail beats no more.
    #[test]
    fn it_lies_along_its_leap() {
        let mut fish = BOTTLENOSE.swimmer(Vec3::ZERO, 0.0, 0.3);
        let dt = 1.0 / 120.0;
        for _ in 0..240 {
            fish.step(dt, vec3(0.0, 0.0, 900.0), true);
        }
        let (mut at, mut way) = (fish.at, vec3(0.0, 3.6, 5.6));
        let bent = |f: &Swimmer| {
            let j = f.pose().joints;
            let along = |k: usize| (j[k].0 * Vec3::Z).normalize();
            let (head, tail) = (along(0), along(JOINTS.len() - 2));
            tail.y.asin() - head.y.asin()
        };
        let (mut top, mut was) = (0.0f32, bent(&fish));
        while at.y >= 0.0 {
            fish.aloft = true;
            fish.step(dt, at + way, true);
            way.y -= 9.81 * dt;
            at += way * dt;
            (fish.at, fish.speed) = (at, way.length());
            fish.tilt = way.y.atan2(way.z);
            let now = bent(&fish);
            assert!((now - was).abs() < 0.12, "it snaps by {}", now - was);
            was = now;
            if way.y.abs() < 0.1 {
                top = now;
            }
        }
        assert!((0.3..1.2).contains(&top), "bent {top} over the top");
        assert!(was > 0.2, "its flukes follow it in: {was}");
    }

    #[test]
    fn an_orca_is_white_where_it_should_be() {
        let colour =
            |x: f32, a: f32| ORCA_BULL.flank(x, a, 1.0).0.x + ORCA_BULL.flank(x, a, 1.0).1.x;
        let bright = |x: f32, a: f32| colour(x, a) - x > 0.4;
        // As high on its side as the patch is on photographs.
        let high = |a: f32| (ORCA_BULL.hull(0.1265, a).y - 0.0105).abs();
        let over = (30..80).map(|k| 0.01 * k as f32);
        let over = over.min_by(|a, b| high(*a).total_cmp(&high(*b))).unwrap();
        assert!(bright(0.1265, over), "the patch over its eye, at {over}");
        assert!(bright(0.40, 0.03), "its belly");
        assert!(bright(0.70, 0.35), "the lobe on its flank");
        assert!(
            !bright(0.30, 0.6) && !bright(0.55, 0.6),
            "its flank is black"
        );
        assert!(!bright(0.05, 0.75), "so is its snout");
    }
}
