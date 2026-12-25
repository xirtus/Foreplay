//! The great hammerhead, on the plan of the great sharks, with a wing for a
//! head. Measured on photographs of living ones from the side, from above and
//! from below (iNaturalist, looked at only).

use crate::coat::smooth;
use crate::garibaldi::along;
use crate::shark::{Fin, Hide, Line, Mouth, Shark, Stand};
use bevy_math::{Vec3, vec2, vec3};
use std::f32::consts::{FRAC_PI_2, PI};

/// The hammer: what makes a wing of the snout. All in lengths of the shark;
/// `ahead` and `aside` follow its outline from the front edge, round its end
/// and back along the rear edge to the neck, at every place along the plan.
#[derive(Debug)]
pub struct Hammer {
    pub ahead: &'static Line,
    pub aside: &'static Line,
    /// Its front and its rear edge, by how far out it is.
    pub lead: &'static Line,
    pub rear: &'static Line,
    /// Half as thick as it is there, and how high its middle lies.
    pub thick: &'static Line,
    pub high: &'static Line,
    /// Behind this it is neck.
    pub until: f32,
    /// How far out its nostrils are.
    pub nose: f32,
}

impl Hammer {
    /// Draws the snout out into the wing: `p` is the plain hull at `x`, `a`
    /// from the belly 0 to the back 1.
    #[must_use]
    pub fn bend(&self, x: f32, a: f32, p: Vec3, wide: f32, round: f32) -> Vec3 {
        if x >= self.until {
            return p;
        }
        let f = (a - 0.5) * PI;
        let q = f.cos().max(0.0).powf(round);
        let reach = along(self.aside, x).max(wide);
        let t = ((q - 0.42) / 0.58).clamp(0.0, 1.0);
        let z = wide * q + (reach - wide) * t * t * (1.6 - 0.6 * t);
        // The front edge has its own line; the rows behind it follow, less so.
        let first = self.aside[0][1];
        let line = along(self.lead, z * first / reach) / self.ahead[0][1];
        let put = x + (along(self.ahead, x) - x) * line;
        // Its end is as thick as what lies a little further in.
        let near = z.min(0.965 * self.aside[4][1]);
        let (lead, rear) = (along(self.lead, near), along(self.rear, near));
        let lead = lead - 0.0030 * smooth(0.001, 0.012, x);
        let k = ((put - lead) / (rear - lead).max(0.002)).clamp(0.0, 1.0);
        // Blunt in front, thin behind, round at its end.
        let blunt = (1.0 - (1.0 - (k / 0.30).min(1.0)).powi(2)).sqrt();
        let thin = 1.0 - 0.70 * ((k - 0.35) / 0.65).max(0.0).powf(1.5);
        let end = ((f.abs() / 0.36).min(1.0) * FRAC_PI_2).sin();
        let half = along(self.thick, z) * blunt * thin * end;
        let y = along(self.high, z) + half * f.signum();
        let on = smooth(0.35, 0.78, q) * smooth(self.until, 0.62 * self.until, x);
        vec3(put, p.y + (y - p.y) * on, z)
    }

    /// The place along the plan whose row ends that far back on its outline.
    #[must_use]
    pub fn row(&self, ahead: f32) -> f32 {
        let (mut lo, mut hi) = (0.0f32, 0.45 * self.until);
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if along(self.ahead, mid) < ahead {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

pub static WING: Hammer = Hammer {
    ahead: &[
        [0.000, 0.0155],
        [0.006, 0.0185],
        [0.012, 0.0225],
        [0.020, 0.0295],
        [0.030, 0.0400],
        [0.040, 0.0510],
        [0.047, 0.0580],
        [0.054, 0.0605],
        [0.062, 0.0608],
        [0.072, 0.0622],
        [0.082, 0.0690],
        [0.095, 0.0850],
        [0.115, 0.1150],
    ],
    aside: &[
        [0.000, 0.1040],
        [0.006, 0.1125],
        [0.012, 0.1185],
        [0.020, 0.1222],
        [0.030, 0.1230],
        [0.040, 0.1205],
        [0.047, 0.1140],
        [0.054, 0.1000],
        [0.062, 0.0820],
        [0.072, 0.0640],
        [0.082, 0.0520],
        [0.095, 0.0455],
        [0.115, 0.0450],
    ],
    lead: &[
        [0.000, 0.0022],
        [0.006, 0.0012],
        [0.014, 0.0001],
        [0.026, 0.0004],
        [0.038, 0.0034],
        [0.048, 0.0048],
        [0.064, 0.0052],
        [0.082, 0.0066],
        [0.090, 0.0088],
        [0.096, 0.0120],
        [0.104, 0.0155],
        [0.1125, 0.0185],
        [0.1185, 0.0225],
        [0.1222, 0.0295],
        [0.1230, 0.0400],
    ],
    rear: &[
        [0.044, 0.1000],
        [0.0455, 0.0850],
        [0.052, 0.0690],
        [0.064, 0.0622],
        [0.082, 0.0608],
        [0.100, 0.0605],
        [0.114, 0.0580],
        [0.1205, 0.0510],
        [0.1230, 0.0420],
    ],
    thick: &[
        [0.000, 0.0125],
        [0.050, 0.0118],
        [0.085, 0.0098],
        [0.105, 0.0100],
        [0.117, 0.0112],
        [0.123, 0.0105],
    ],
    high: &[
        [0.000, 0.0000],
        [0.050, 0.0010],
        [0.090, 0.0020],
        [0.123, 0.0005],
    ],
    until: 0.115,
    nose: 0.0935,
};

pub static GREAT_HAMMERHEAD: Shark = Shark {
    hide: Hide::Hammer,
    hammer: Some(&WING),
    back: &[
        [0.0000, 0.0001],
        [0.0004, 0.0020],
        [0.0014, 0.0040],
        [0.0040, 0.0064],
        [0.0120, 0.0108],
        [0.0300, 0.0168],
        [0.0500, 0.0232],
        [0.0800, 0.0335],
        [0.1200, 0.0470],
        [0.1700, 0.0620],
        [0.2350, 0.0790],
        [0.3030, 0.0925],
        [0.3600, 0.0925],
        [0.4400, 0.0855],
        [0.5100, 0.0775],
        [0.5800, 0.0680],
        [0.6450, 0.0590],
        [0.7000, 0.0490],
        [0.7450, 0.0390],
        [0.7850, 0.0300],
        [0.8100, 0.0265],
        [0.8350, 0.0215],
        [0.8520, 0.0150],
        [0.8620, 0.0085],
    ],
    belly: &[
        [0.0000, -0.0001],
        [0.0004, -0.0020],
        [0.0014, -0.0040],
        [0.0040, -0.0064],
        [0.0120, -0.0105],
        [0.0300, -0.0135],
        [0.0460, -0.0155],
        [0.0560, -0.0205],
        [0.0700, -0.0250],
        [0.1000, -0.0315],
        [0.1400, -0.0385],
        [0.1900, -0.0450],
        [0.2350, -0.0500],
        [0.3000, -0.0555],
        [0.4000, -0.0595],
        [0.5000, -0.0590],
        [0.5800, -0.0545],
        [0.6450, -0.0475],
        [0.7200, -0.0360],
        [0.7800, -0.0255],
        [0.8200, -0.0195],
        [0.8450, -0.0080],
        [0.8620, 0.0040],
    ],
    wide: &[
        [0.0000, 0.0400],
        [0.0600, 0.0450],
        [0.1200, 0.0455],
        [0.1600, 0.0490],
        [0.2100, 0.0545],
        [0.2700, 0.0590],
        [0.3300, 0.0600],
        [0.4200, 0.0570],
        [0.5200, 0.0490],
        [0.6200, 0.0390],
        [0.7200, 0.0260],
        [0.7800, 0.0185],
        [0.8100, 0.0165],
        [0.8400, 0.0088],
        [0.8620, 0.0008],
    ],
    round: &[
        [0.0, 0.90],
        [0.12, 0.86],
        [0.30, 0.92],
        [0.68, 1.00],
        [0.80, 1.15],
        [0.875, 1.30],
    ],
    pale: &[
        [0.0000, 0.0010],
        [0.0300, -0.0005],
        [0.0450, -0.0030],
        [0.0700, -0.0080],
        [0.1000, -0.0130],
        [0.1300, -0.0170],
        [0.1800, -0.0230],
        [0.2300, -0.0310],
        [0.3000, -0.0400],
        [0.4500, -0.0425],
        [0.6000, -0.0380],
        [0.7000, -0.0280],
        [0.7800, -0.0190],
        [0.8750, -0.0150],
    ],
    mouth: Mouth {
        front: 0.0480,
        corner: vec2(0.0860, 0.290),
        bow: 4.5,
        gape: 0.0040,
        teeth: [15, 15],
        tall: 0.0062,
    },
    gills: [0.1820, 0.1940, 0.2055, 0.2160, 0.2250],
    slit: vec2(0.0160, -0.0330),
    look: vec2(0.0335, 0.0005),
    ball: 0.0058,
    nose: vec2(0.0110, -0.0030),
    fins: &[
        // The tallest back fin of all sharks for their size.
        Fin {
            lead: &[
                [0.2900, 0.0700],
                [0.3060, 0.0960],
                [0.3370, 0.1440],
                [0.3710, 0.1940],
                [0.4050, 0.2370],
                [0.4300, 0.2600],
                [0.4440, 0.2675],
                [0.4500, 0.2670],
            ],
            trail: &[
                [0.4080, 0.0700],
                [0.4390, 0.0890],
                [0.4210, 0.1010],
                [0.4140, 0.1220],
                [0.4140, 0.1530],
                [0.4220, 0.2010],
                [0.4350, 0.2370],
                [0.4512, 0.2650],
            ],
            stand: Stand::Middle,
            thick: 0.0082,
            pale: false,
        },
        Fin {
            lead: &[
                [0.6500, 0.0430],
                [0.6680, 0.0640],
                [0.6900, 0.0800],
                [0.7140, 0.0920],
                [0.7290, 0.0955],
            ],
            trail: &[
                [0.7050, 0.0360],
                [0.7420, 0.0480],
                [0.7180, 0.0600],
                [0.7170, 0.0740],
                [0.7300, 0.0950],
            ],
            stand: Stand::Middle,
            thick: 0.0034,
            pale: false,
        },
        Fin {
            lead: &[
                [0.6300, -0.0360],
                [0.6440, -0.0580],
                [0.6650, -0.0745],
                [0.6880, -0.0800],
                [0.6950, -0.0795],
            ],
            trail: &[
                [0.7000, -0.0280],
                [0.7330, -0.0380],
                [0.7040, -0.0470],
                [0.6860, -0.0580],
                [0.6955, -0.0785],
            ],
            stand: Stand::Middle,
            thick: 0.0032,
            pale: false,
        },
        // The upper lobe of the tail is a long scythe.
        Fin {
            lead: &[
                [0.7780, 0.0170],
                [0.8050, 0.0340],
                [0.8470, 0.0590],
                [0.8860, 0.0900],
                [0.9250, 0.1230],
                [0.9600, 0.1520],
                [0.9880, 0.1730],
                [0.9990, 0.1790],
            ],
            trail: &[
                [0.8350, -0.0060],
                [0.8620, 0.0020],
                [0.8820, 0.0170],
                [0.9140, 0.0460],
                [0.9450, 0.0840],
                [0.9720, 0.1230],
                [0.9820, 0.1420],
                [1.0000, 0.1780],
            ],
            stand: Stand::Middle,
            thick: 0.0074,
            pale: false,
        },
        Fin {
            lead: &[
                [0.7800, 0.0000],
                [0.7980, -0.0300],
                [0.8120, -0.0620],
                [0.8260, -0.0900],
                [0.8400, -0.1100],
                [0.8480, -0.1160],
            ],
            trail: &[
                [0.8300, 0.0180],
                [0.8620, 0.0060],
                [0.8500, -0.0160],
                [0.8420, -0.0480],
                [0.8430, -0.0800],
                [0.8495, -0.1150],
            ],
            stand: Stand::Middle,
            thick: 0.0062,
            pale: false,
        },
        Fin {
            lead: &[
                [0.2080, -0.0180],
                [0.2194, 0.0198],
                [0.2373, 0.0616],
                [0.2604, 0.1056],
                [0.2862, 0.1452],
                [0.3057, 0.1661],
                [0.3130, 0.1700],
            ],
            trail: &[
                [0.2870, -0.0180],
                [0.3114, 0.0055],
                [0.2941, 0.0297],
                [0.2865, 0.0638],
                [0.2916, 0.1078],
                [0.3044, 0.1474],
                [0.3144, 0.1694],
            ],
            stand: Stand::Pair(vec3(0.250, -0.0350, 0.0430), 0.62),
            thick: 0.0078,
            pale: false,
        },
        Fin {
            lead: &[
                [0.4840, -0.0100],
                [0.4980, 0.0180],
                [0.5180, 0.0410],
                [0.5400, 0.0570],
                [0.5500, 0.0590],
            ],
            trail: &[
                [0.5440, -0.0100],
                [0.5790, 0.0080],
                [0.5540, 0.0180],
                [0.5450, 0.0360],
                [0.5515, 0.0585],
            ],
            stand: Stand::Pair(vec3(0.510, -0.0440, 0.0260), 0.80),
            thick: 0.0038,
            pale: false,
        },
    ],
    parts: &[
        [0.0, 0.0],
        [30.0, 22.0],
        [62.0, 46.0],
        [98.0, 84.0],
        [120.0, 122.0],
        [204.0, 226.0],
        [541.0, 505.0],
        [900.0, 890.0],
        [984.0, 975.0],
        [1000.0, 1000.0],
    ],
    throat: &[
        [0.0, 0.0],
        [62.0, 62.0],
        [119.0, 168.0],
        [173.0, 216.0],
        [214.0, 234.0],
        [1000.0, 1000.0],
    ],
    links: 204,
    turns: 30.0,
    warm: false,
    long: 3_600.0,
};
