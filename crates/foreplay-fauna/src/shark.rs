//! Sharks for the game and for their portraits: great white first. Each is a
//! plan of drawn lines, measured on photographs of living ones (iNaturalist)
//! and held against the shares of length that books of sharks give. In a plan
//! one unit is the length from snout to the tip of the tail, the snout at 0,
//! up +y, left +z.

use crate::coat::smooth;
use crate::flesh::Body;
use crate::gait::Pose;
use crate::garibaldi::{along, noise};
use crate::hammerhead::Hammer;
use crate::leopard::Blade;
use crate::lids::Orbit;
use crate::shape::noise as solid;
use crate::swim::{Stroke, Swimmer, spine_held, water};
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::PI;

pub type Line = [[f32; 2]];

/// The hide of a kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hide {
    White,
    Hammer,
    Reef,
    Whale,
    Goblin,
    Giant,
}

/// The colours of a hide.
struct Dye {
    back: Vec3,
    flank: Vec3,
    belly: Vec3,
    /// How frayed the border of the pale belly is, and how soft.
    torn: f32,
    soft: f32,
    /// Fins by their front edge and by their rear one, and their tips below.
    fin: [Vec3; 2],
    tip: Vec3,
}

impl Hide {
    fn dye(self) -> Dye {
        match self {
            Self::White => Dye {
                back: vec3(0.030, 0.031, 0.033),
                flank: vec3(0.074, 0.070, 0.066),
                belly: vec3(0.74, 0.725, 0.68),
                torn: 1.0,
                soft: 0.0,
                fin: [vec3(0.062, 0.061, 0.060), vec3(0.032, 0.032, 0.034)],
                tip: vec3(0.050, 0.050, 0.052),
            },
            Self::Hammer => Dye {
                back: vec3(0.054, 0.046, 0.035),
                flank: vec3(0.118, 0.102, 0.077),
                belly: vec3(0.66, 0.645, 0.59),
                torn: 0.30,
                soft: 0.0075,
                fin: [vec3(0.080, 0.073, 0.062), vec3(0.046, 0.043, 0.038)],
                tip: vec3(0.100, 0.094, 0.085),
            },
            Self::Whale => Dye {
                back: vec3(0.026, 0.032, 0.038),
                flank: vec3(0.050, 0.057, 0.063),
                belly: vec3(0.66, 0.66, 0.63),
                torn: 0.30,
                soft: 0.0130,
                fin: [vec3(0.036, 0.042, 0.048), vec3(0.028, 0.034, 0.040)],
                tip: vec3(0.30, 0.31, 0.31),
            },
            Self::Goblin => Dye {
                back: vec3(0.150, 0.098, 0.106),
                flank: vec3(0.262, 0.160, 0.162),
                belly: vec3(0.370, 0.245, 0.232),
                torn: 0.12,
                soft: 0.0240,
                fin: [vec3(0.190, 0.130, 0.140), vec3(0.040, 0.046, 0.082)],
                tip: vec3(0.045, 0.052, 0.090),
            },
            Self::Giant => Dye {
                back: vec3(0.036, 0.034, 0.030),
                flank: vec3(0.098, 0.090, 0.076),
                belly: vec3(0.60, 0.585, 0.53),
                torn: 0.80,
                soft: 0.0060,
                fin: [vec3(0.060, 0.057, 0.051), vec3(0.030, 0.029, 0.028)],
                tip: vec3(0.045, 0.043, 0.040),
            },
            Self::Reef => Dye {
                back: vec3(0.050, 0.046, 0.038),
                flank: vec3(0.135, 0.126, 0.105),
                belly: vec3(0.70, 0.69, 0.65),
                torn: 0.45,
                soft: 0.0100,
                fin: [vec3(0.100, 0.096, 0.086), vec3(0.070, 0.067, 0.060)],
                tip: vec3(0.012, 0.012, 0.013),
            },
        }
    }

    /// The eye it looks with.
    #[must_use]
    pub fn eye(self) -> AnimalEye {
        match self {
            Self::White | Self::Giant => AnimalEye::WhiteShark,
            Self::Whale => AnimalEye::WhaleShark,
            Self::Goblin => AnimalEye::GoblinShark,
            Self::Hammer => AnimalEye::Hammerhead,
            Self::Reef => AnimalEye::ReefShark,
        }
    }
}

/// Where a fin stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stand {
    /// Upright, on back, belly or tail.
    Middle,
    /// A pair: the place of its root, and how far it falls for every step out.
    Pair(Vec3, f32),
}

#[derive(Debug)]
pub struct Fin {
    pub lead: &'static Line,
    pub trail: &'static Line,
    pub stand: Stand,
    pub thick: f32,
    /// As pale as the belly on both faces.
    pub pale: bool,
}

/// A mouth under the snout, a bow from corner to corner. Shares up the side
/// run from the belly 0 to the back 1.
#[derive(Debug)]
pub struct Mouth {
    /// The middle of the upper lip, and its corners.
    pub front: f32,
    pub corner: Vec2,
    /// 2 for a bow that rises evenly to its corners; more, and it climbs at
    /// once behind the snout and then runs flat to them.
    pub bow: f32,
    pub gape: f32,
    /// Teeth on each side, above and below, and how tall the largest is.
    pub teeth: [usize; 2],
    pub tall: f32,
}

#[derive(Debug)]
pub struct Shark {
    pub hide: Hide,
    pub hammer: Option<&'static Hammer>,
    pub back: &'static Line,
    pub belly: &'static Line,
    /// Half its width.
    pub wide: &'static Line,
    /// How its cross-cut is rounded: 0.7 a box, 1 an ellipse, 1.6 an edge.
    pub round: &'static Line,
    /// Below this line it is pale.
    pub pale: &'static Line,
    pub mouth: Mouth,
    /// Gill slits at the height of the axis, and their upper and lower ends.
    pub gills: [f32; 5],
    pub slit: Vec2,
    pub look: Vec2,
    pub ball: f32,
    pub nose: Vec2,
    pub fins: &'static [Fin],
    /// Where the parts of a small shark lie in it: its thousandths, and those
    /// of this one; first of skull, spine and belly, then of the gills.
    pub parts: &'static Line,
    pub throat: &'static Line,
    /// Pieces of its spine, and turns of the stair in its gut.
    pub links: usize,
    pub turns: f32,
    /// Its deep red muscle runs warm, as in the mackerel sharks.
    pub warm: bool,
    /// Millimetres.
    pub long: f32,
}

pub static GREAT_WHITE: Shark = Shark {
    hide: Hide::White,
    hammer: None,
    back: &[
        [0.0000, 0.0001],
        [0.0020, 0.0052],
        [0.0080, 0.0100],
        [0.0200, 0.0158],
        [0.0400, 0.0226],
        [0.0700, 0.0308],
        [0.1100, 0.0402],
        [0.1600, 0.0504],
        [0.2200, 0.0598],
        [0.3000, 0.0676],
        [0.3700, 0.0692],
        [0.4500, 0.0666],
        [0.5200, 0.0603],
        [0.6000, 0.0492],
        [0.6800, 0.0373],
        [0.7400, 0.0288],
        [0.7850, 0.0236],
        [0.8100, 0.0220],
        [0.8350, 0.0217],
        [0.8600, 0.0180],
        [0.8750, 0.0140],
    ],
    belly: &[
        [0.0000, -0.0001],
        [0.0020, -0.0054],
        [0.0080, -0.0108],
        [0.0200, -0.0162],
        [0.0400, -0.0232],
        [0.0600, -0.0280],
        [0.0800, -0.0318],
        [0.0880, -0.0385],
        [0.0980, -0.0460],
        [0.1150, -0.0540],
        [0.1500, -0.0664],
        [0.2100, -0.0806],
        [0.3000, -0.0994],
        [0.3800, -0.1064],
        [0.4600, -0.1042],
        [0.5400, -0.0900],
        [0.6200, -0.0655],
        [0.7000, -0.0388],
        [0.7500, -0.0240],
        [0.7850, -0.0145],
        [0.8100, -0.0105],
        [0.8350, -0.0050],
        [0.8600, 0.0045],
        [0.8750, 0.0130],
    ],
    wide: &[
        [0.0000, 0.0006],
        [0.0020, 0.0062],
        [0.0080, 0.0130],
        [0.0200, 0.0214],
        [0.0400, 0.0315],
        [0.0700, 0.0425],
        [0.1100, 0.0545],
        [0.1600, 0.0656],
        [0.2200, 0.0762],
        [0.3000, 0.0853],
        [0.3800, 0.0859],
        [0.4600, 0.0799],
        [0.5400, 0.0670],
        [0.6200, 0.0494],
        [0.7000, 0.0323],
        [0.7450, 0.0250],
        [0.7800, 0.0262],
        [0.8050, 0.0275],
        [0.8300, 0.0215],
        [0.8550, 0.0095],
        [0.8750, 0.0008],
    ],
    round: &[
        [0.0, 0.95],
        [0.05, 0.86],
        [0.12, 0.84],
        [0.30, 0.92],
        [0.68, 1.00],
        [0.76, 1.45],
        [0.80, 1.75],
        [0.875, 1.60],
    ],
    pale: &[
        [0.0000, -0.0010],
        [0.0200, -0.0040],
        [0.0450, -0.0095],
        [0.0700, -0.0125],
        [0.1000, -0.0128],
        [0.1300, -0.0170],
        [0.1700, -0.0255],
        [0.2250, -0.0320],
        [0.2600, -0.0430],
        [0.2950, -0.0560],
        [0.3300, -0.0610],
        [0.4000, -0.0620],
        [0.4800, -0.0600],
        [0.5600, -0.0510],
        [0.6300, -0.0370],
        [0.6900, -0.0280],
        [0.7400, -0.0180],
        [0.8000, -0.0120],
        [0.8750, -0.0100],
    ],
    mouth: Mouth {
        front: 0.0840,
        corner: vec2(0.1310, 0.372),
        bow: 4.4,
        gape: 0.0135,
        teeth: [10, 10],
        tall: 0.0106,
    },
    gills: [0.2480, 0.2630, 0.2770, 0.2890, 0.2980],
    slit: vec2(0.0340, -0.0650),
    look: vec2(0.0710, 0.0050),
    ball: 0.0058,
    nose: vec2(0.0430, -0.0095),
    fins: &[
        Fin {
            lead: &[
                [0.3850, 0.0529],
                [0.4090, 0.0678],
                [0.4346, 0.0901],
                [0.4586, 0.1143],
                [0.4810, 0.1343],
                [0.4994, 0.1470],
                [0.5114, 0.1516],
                [0.5170, 0.1519],
            ],
            trail: &[
                [0.5066, 0.0436],
                [0.5338, 0.0608],
                [0.5154, 0.0692],
                [0.5066, 0.0854],
                [0.5058, 0.1068],
                [0.5106, 0.1273],
                [0.5162, 0.1431],
                [0.5186, 0.1513],
            ],
            stand: Stand::Middle,
            thick: 0.0088,
            pale: false,
        },
        Fin {
            lead: &[
                [0.6920, 0.0310],
                [0.7040, 0.0415],
                [0.7140, 0.0480],
                [0.7205, 0.0498],
            ],
            trail: &[
                [0.7200, 0.0250],
                [0.7365, 0.0325],
                [0.7255, 0.0390],
                [0.7215, 0.0495],
            ],
            stand: Stand::Middle,
            thick: 0.0024,
            pale: false,
        },
        Fin {
            lead: &[
                [0.716, -0.030],
                [0.727, -0.0425],
                [0.737, -0.0500],
                [0.7430, -0.0520],
            ],
            trail: &[
                [0.742, -0.020],
                [0.7580, -0.0310],
                [0.7475, -0.0385],
                [0.7440, -0.0516],
            ],
            stand: Stand::Middle,
            thick: 0.0022,
            pale: true,
        },
        // Two lobes of the tail, almost alike.
        Fin {
            lead: &[
                [0.788, 0.0180],
                [0.822, 0.0330],
                [0.858, 0.0580],
                [0.895, 0.0880],
                [0.932, 0.1150],
                [0.966, 0.1350],
                [0.990, 0.1455],
                [0.9985, 0.1475],
            ],
            trail: &[
                [0.8350, -0.0010],
                [0.8651, 0.0120],
                [0.8844, 0.0330],
                [0.9173, 0.0640],
                [0.9500, 0.0940],
                [0.9710, 0.1130],
                [0.9791, 0.1250],
                [0.9995, 0.1465],
            ],
            stand: Stand::Middle,
            thick: 0.0072,
            pale: false,
        },
        Fin {
            lead: &[
                [0.792, 0.0030],
                [0.815, -0.0170],
                [0.838, -0.0440],
                [0.858, -0.0720],
                [0.874, -0.0960],
                [0.8850, -0.1110],
                [0.8900, -0.1150],
            ],
            trail: &[
                [0.835, 0.0190],
                [0.8640, 0.0125],
                [0.8760, -0.0080],
                [0.8820, -0.0380],
                [0.8880, -0.0700],
                [0.8925, -0.0980],
                [0.8915, -0.1145],
            ],
            stand: Stand::Middle,
            thick: 0.0066,
            pale: false,
        },
        // The breast fins, long as sickles, and those of the belly.
        Fin {
            lead: &[
                [0.2800, -0.0200],
                [0.2900, 0.0180],
                [0.3100, 0.0580],
                [0.3370, 0.1000],
                [0.3670, 0.1420],
                [0.3940, 0.1750],
                [0.4120, 0.1930],
                [0.4180, 0.1965],
            ],
            trail: &[
                [0.3600, -0.0200],
                [0.3790, 0.0060],
                [0.3700, 0.0330],
                [0.3680, 0.0680],
                [0.3800, 0.1080],
                [0.3970, 0.1500],
                [0.4140, 0.1820],
                [0.4205, 0.1962],
            ],
            stand: Stand::Pair(vec3(0.322, -0.0600, 0.0640), 0.62),
            thick: 0.0092,
            pale: false,
        },
        Fin {
            lead: &[
                [0.556, -0.012],
                [0.568, 0.010],
                [0.584, 0.028],
                [0.5980, 0.0380],
                [0.6060, 0.0400],
            ],
            trail: &[
                [0.602, -0.012],
                [0.6270, 0.0050],
                [0.6150, 0.0160],
                [0.6090, 0.0290],
                [0.6085, 0.0395],
            ],
            stand: Stand::Pair(vec3(0.575, -0.0660, 0.0290), 0.75),
            thick: 0.0040,
            pale: false,
        },
    ],
    parts: &[
        [0.0, 0.0],
        [30.0, 43.0],
        [62.0, 71.0],
        [98.0, 128.0],
        [120.0, 165.0],
        [204.0, 298.0],
        [541.0, 588.0],
        [900.0, 890.0],
        [984.0, 975.0],
        [1000.0, 1000.0],
    ],
    throat: &[
        [0.0, 0.0],
        [62.0, 100.0],
        [119.0, 234.0],
        [173.0, 288.0],
        [214.0, 306.0],
        [1000.0, 1000.0],
    ],
    links: 172,
    turns: 47.0,
    warm: true,
    long: 4_600.0,
};

/// The bone of the lower jaw.
pub const JAW: usize = 10;

/// Where the spine bends, back from the snout.
pub const JOINTS: [f32; 8] = [0.30, 0.40, 0.49, 0.57, 0.64, 0.71, 0.77, 0.83];

/// Corners of the net from the upper lip through the mouth to the lower one.
const POCKET: usize = 5;

/// A corner of the game's hide.
struct Spot {
    x: f32,
    a: f32,
    deep: Option<usize>,
}

fn plain_lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn bump(x: f32, wide: f32) -> f32 {
    (-(x / wide).powi(2)).exp()
}

/// Dots in a loose grid: `size` and `loose` in shares of a cell.
fn dots(q: Vec2, size: f32, loose: f32) -> f32 {
    let (cell, d) = cells(q);
    let d = d - loose * vec2(noise(cell * 3.7 + 1.3), noise(cell * 5.1 + 7.9));
    let size = size * (1.0 + 0.25 * noise(cell * 2.3 + 4.0));
    smooth(size, 0.70 * size, d.length())
}

fn cells(q: Vec2) -> (Vec2, Vec2) {
    let c = q.floor();
    (c, q - c - 0.5)
}

impl Shark {
    /// Where the hull ends, inside the tail.
    #[must_use]
    pub fn end(&self) -> f32 {
        self.back[self.back.len() - 1][0]
    }

    /// The front edge of the upper lobe of its tail.
    #[must_use]
    pub fn lobe(&self) -> &'static Line {
        let high = |f: &Fin| f.lead[f.lead.len() - 1][0];
        self.fins
            .iter()
            .filter(|f| f.stand == Stand::Middle)
            .max_by(|a, b| high(a).total_cmp(&high(b)))
            .map_or(self.back, |f| f.lead)
    }

    /// Half its smooth hull, `a` from the belly 0 to the back 1.
    #[must_use]
    pub fn hull(&self, x: f32, a: f32) -> Vec3 {
        let (top, mut low) = (along(self.back, x), along(self.belly, x));
        // The step behind the snout, where the lower jaw begins, is one of the
        // belly: the sides run smoothly past it.
        let off = x - self.mouth.front - 0.008;
        let side = smooth(0.10, 0.26, a) * smooth(0.045, 0.020, off.abs());
        if side > 0.0 {
            let even: f32 = [-0.024, -0.012, 0.0, 0.012, 0.024]
                .iter()
                .map(|d| 0.2 * along(self.belly, x + d))
                .sum();
            low += (even - low) * side;
        }
        let (s, c) = ((a - 0.5) * PI).sin_cos();
        let z = along(self.wide, x).max(0.0004) * c.max(0.0).powf(along(self.round, x));
        let mut p = vec3(x, (top + low) * 0.5 + (top - low) * 0.5 * s, z);
        let arch = match self.hide {
            Hide::White | Hide::Giant => 1.0,
            Hide::Reef | Hide::Hammer => 0.6,
            Hide::Goblin => 1.2,
            Hide::Whale => 1.0,
        };
        if x < 0.20 {
            // The upper lip is an arch, and its corners turn down.
            let m = &self.mouth;
            let long = m.corner.x - m.front;
            let near = bump(a - 0.35, 0.15) * smooth(0.0, 0.10, a);
            p.y += near
                * arch
                * long
                * (0.128 * bump(x - m.front - 0.51 * long, 0.36 * long)
                    - 0.117 * bump(x - m.corner.x - 0.21 * long, 0.30 * long));
        }
        match self.hammer {
            Some(h) => h.bend(x, a, p, along(self.wide, x), along(self.round, x)),
            None => p,
        }
    }

    /// Out of the hull there.
    #[must_use]
    pub fn out(&self, x: f32, a: f32) -> Vec3 {
        let e = 0.002;
        let dx = self.hull(x + e, a) - self.hull((x - e).max(0.0), a);
        let da = self.hull(x, (a + e).min(1.0)) - self.hull(x, (a - e).max(0.0));
        dx.cross(da).normalize_or(Vec3::Y)
    }

    /// Upper and lower lip at that share up the side, and how near its corner
    /// it is.
    #[must_use]
    pub fn lips(&self, a: f32) -> [f32; 3] {
        let m = &self.mouth;
        let t = (a / m.corner.y).clamp(0.0, 1.0);
        let upper = m.front + (m.corner.x - m.front) * t.powf(m.bow);
        let open = m.gape * (1.0 - t.powi(3)).max(0.0).powf(0.7);
        [upper, upper + open / self.lean(a), t]
    }

    /// How much shorter the way across a flat mouth is than the way along the
    /// body.
    fn lean(&self, a: f32) -> f32 {
        let m = &self.mouth;
        if m.bow < 2.0 {
            return 1.0;
        }
        let t = (a / m.corner.y).clamp(0.0, 1.0);
        let long = m.corner.x - m.front;
        let x = m.front + long * t.powf(m.bow);
        let e = 0.01;
        let round = (self.hull(x, a + e) - self.hull(x, (a - e).max(0.0))).length();
        let round = round / (a + e - (a - e).max(0.0));
        let run = long * m.bow * t.powf(m.bow - 1.0) / m.corner.y;
        1.0 / (1.0 + (run / round).powi(2)).sqrt()
    }

    /// How far behind the upper lip a spot of the hull lies, less than 0 before
    /// it, and how near the corner the lip is there.
    fn behind_lip(&self, x: f32, a: f32, p: Vec3) -> (f32, f32) {
        let m = &self.mouth;
        if m.bow < 2.0 {
            let [upper, _, t] = self.lips(a);
            return (x - upper, t);
        }
        const STEPS: usize = 28;
        let at = |k: usize| {
            // Closer at the corner, where the lip runs far for little height.
            let t = 1.0 - (1.0 - k as f32 / STEPS as f32).powf(1.8);
            (
                t,
                self.hull(
                    m.front + (m.corner.x - m.front) * t.powf(m.bow),
                    t * m.corner.y,
                ),
            )
        };
        let (mut near, mut t) = (f32::MAX, 0.0);
        let mut from = at(0);
        for k in 1..=STEPS {
            let to = at(k);
            let way = to.1 - from.1;
            let go = ((p - from.1).dot(way) / way.length_squared().max(1e-12)).clamp(0.0, 1.0);
            let far = p.distance(from.1 + way * go);
            if far < near {
                (near, t) = (far, from.0 + (to.0 - from.0) * go);
            }
            from = to;
        }
        let s = ((x - m.front) / (m.corner.x - m.front)).clamp(0.0, 1.0);
        let jaw = x > m.front && a < m.corner.y * s.powf(1.0 / m.bow);
        (if jaw { near } else { -near }, t)
    }

    /// How far up the side tooth `t` stands, from the middle 0 to the corner 1.
    fn place(&self, t: f32) -> f32 {
        let m = &self.mouth;
        if m.bow < 2.0 {
            return m.corner.y * t.powf(0.92) * 0.96;
        }
        // Even steps along the lip.
        let at = |k: usize| {
            let a = m.corner.y * k as f32 / 96.0;
            (a, self.hull(self.lips(a)[0], a))
        };
        let steps: Vec<f32> = (0..96).map(|k| at(k).1.distance(at(k + 1).1)).collect();
        let mut left = t * 0.90 * steps.iter().sum::<f32>();
        for (k, step) in steps.iter().enumerate() {
            if left <= *step {
                return at(k).0 + (at(k + 1).0 - at(k).0) * left / step;
            }
            left -= step;
        }
        m.corner.y
    }

    /// Lays the net of the game's hide along a mouth that closes: `i` of
    /// `across` corners in a row at `x`, and how deep in the pocket behind its
    /// lips the corner lies: 0 on the upper lip, `POCKET` on the lower one.
    fn net(&self, x: f32, row: usize, i: usize, across: usize) -> Spot {
        let m = &self.mouth;
        let plain = i as f32 / across as f32;
        if m.bow < 2.0 {
            return Spot {
                x,
                a: plain,
                deep: None,
            };
        }
        let lip = (m.corner.y * across as f32).round() as usize;
        // Rows at the very front run round the lip.
        let past = row.min(POCKET);
        let s = ((x - m.front) / (m.corner.x - m.front)).clamp(0.0, 1.0);
        let front = m.corner.y * 0.004f32.powf(1.0 / m.bow);
        let there = smooth(m.front - 0.03, m.front, x) * smooth(m.corner.x + 0.04, m.corner.x, x);
        let line = if x > m.corner.x {
            m.corner.y
        } else {
            (m.corner.y * s.powf(1.0 / m.bow)).max(front)
        };
        let line = plain_lerp(lip as f32 / across as f32, line, there);
        if i >= lip {
            // Closer at the lip, wider away from it.
            let u = (i - lip) as f32 / (across - lip) as f32;
            let a = line + (1.0 - line) * (u - 0.17 * there * (PI * u).sin());
            let deep = (i == lip && past > 0 && x < m.corner.x).then_some(0);
            return Spot { x, a, deep };
        }
        let inside = past > 0 && x < m.corner.x;
        let even = i as f32 / lip as f32;
        let u = i as f32 / (lip - POCKET) as f32;
        let near = (u - 0.08 * (2.0 * PI * u).sin()).min(1.0);
        // The pocket's corners stand on the lip, and part behind its corner.
        let shut = there * smooth(m.front - 0.006, m.front, x);
        let a = line * plain_lerp(even, near, if inside { 1.0 } else { shut });
        let deep = inside.then(|| past.min(lip - i));
        Spot {
            x,
            a,
            deep: deep.filter(|d| *d < POCKET || past == POCKET && lip - i == POCKET),
        }
    }

    /// Where the pocket behind closed lips runs there, and its colour.
    fn pocket(&self, spot: &Spot, deep: usize, side: f32) -> (Vec3, Vec3) {
        let m = &self.mouth;
        let (p, c) = self.carved(spot.x, spot.a, side, false);
        let throat = self.hull(m.corner.x + 0.008, 0.75 * m.corner.y) * vec3(1.0, 1.0, 0.25);
        let throat = throat * vec3(1.0, 1.0, side) + Vec3::Y * 0.006;
        let near = smooth(1.0, 0.85, (spot.x - m.front) / (m.corner.x - m.front));
        let inner = self.hull(spot.x, spot.a) - self.out(spot.x, spot.a) * 0.0034;
        let inner = inner * vec3(1.0, 1.0, side);
        match deep {
            0 | POCKET => (p, c * 0.42),
            1 | 4 => (p.lerp(inner, near), vec3(0.200, 0.062, 0.056)),
            _ => (p.lerp(throat, 0.80 * near), vec3(0.045, 0.012, 0.011)),
        }
    }

    fn skin(&self, x: f32, y: f32, a: f32, side: f32) -> (Vec3, f32) {
        let q = vec2(x, (a - 0.5) * 0.24 + 0.8 * side);
        // Grown in space, so that nothing is drawn out where the hide narrows.
        let p = self.hull(x, a) * vec3(1.0, 1.0, side);
        let fine = solid(p * 900.0) + 0.6 * solid(p * 2100.0);
        let cloud = solid(p * vec3(16.0, 30.0, 30.0)) + 0.5 * solid(p * vec3(48.0, 80.0, 80.0));
        let mut lift = 0.0;
        // Slate on the back, warmer and lighter down the flank.
        let line = along(self.pale, x);
        let high = ((y - line) / (along(self.back, x) - line).max(1e-4)).clamp(0.0, 1.0);
        let dye = self.hide.dye();
        let mut c = dye
            .flank
            .lerp(dye.back, smooth(0.10, 0.85, high + 0.10 * cloud));
        c *= 1.0 + 0.10 * cloud + 0.05 * fine;
        // A few darker flecks.
        let fleck =
            solid(p * vec3(120.0, 160.0, 160.0)) + 0.5 * solid(p * vec3(330.0, 380.0, 380.0));
        c *= 1.0 - 0.35 * dye.torn * smooth(0.70, 0.95, fleck);
        // The border runs in long soft waves, with a sharp notch here and
        // there, and is frayed only in places.
        let rough = smooth(0.0, 0.55, noise(vec2(x * 13.0 + 4.0, 8.0 + side)));
        let notch = |k: f32, at: f32| smooth(0.42, 0.78, noise(vec2(x * k, at + side)));
        let torn = 0.0085 * noise(vec2(x * 11.0, side))
            + 0.0030 * noise(vec2(x * 29.0, 3.0 + side))
            + 0.0095 * notch(38.0, 12.0)
            - 0.0070 * notch(46.0, 21.0)
            + (0.15 + 0.85 * rough)
                * (0.0016 * noise(vec2(x * 170.0 + 60.0 * y, y * 90.0 + 5.0 * side))
                    + 0.0010 * noise(vec2(x * 400.0 + 90.0 * y, y * 330.0))
                    + 0.0007 * noise(vec2(x * 950.0, y * 900.0)));
        // Never a ruled line.
        let sway = 0.0030 * noise(vec2(x * 6.0 + 2.0, 31.0 + side)) * (1.0 - dye.torn);
        let torn = (torn * dye.torn + sway) * smooth(0.02, 0.13, x);
        let white = dye.belly * (1.0 - 0.05 * cloud.abs() - 0.03 * fine);
        let soft = 0.0008 + 0.0014 * (1.0 - rough) + 0.0040 * smooth(0.10, 0.03, x);
        // On a hammer the border is the edge of the wing.
        let soft = match self.hide {
            Hide::White => soft,
            Hide::Giant => soft + dye.soft * smooth(0.06, 0.20, x),
            Hide::Hammer => 0.0012 + dye.soft * smooth(0.06, 0.16, x),
            Hide::Goblin => 0.0040 + dye.soft * smooth(0.06, 0.20, x),
            Hide::Whale => 0.0030 + dye.soft * smooth(0.02, 0.20, x),
            Hide::Reef => 0.0026 + dye.soft * smooth(0.10, 0.30, x),
        };
        let (spot, d) = cells(q * vec2(210.0, 210.0));
        let island = x > 0.16 && noise(spot * 1.31 + 3.0) > 0.80 && d.length() < 0.30;
        let near = smooth(0.016, 0.004, (y - line).abs());
        let on = smooth(line + torn + soft, line + torn - soft, y);
        let on = if island { on * (1.0 - 0.8 * near) } else { on };
        if self.hide == Hide::Reef {
            // A dark mask along the border, from the snout past the eye.
            let mask = smooth(0.020, 0.0, y - line) * smooth(0.012, 0.045, x);
            c *= 1.0 - 0.62 * mask * smooth(0.30, 0.15, x);
        }
        c = c.lerp(white, on);
        if self.hide == Hide::White {
            // The tip of the snout is dark below as well, in smudges.
            let smudge = 0.012 + 0.014 * noise(vec2(p.y * 60.0, p.z * 60.0)) + 0.004 * cloud;
            c = c.lerp(
                dye.back * 1.2,
                0.80 * smooth(smudge + 0.007, smudge - 0.006, x),
            );
        }
        // Pores that feel the heartbeat of its prey.
        if self.hide != Hide::Whale && (0.004..0.105).contains(&x) {
            // Seen from the way the hide looks there.
            let n = self.out(x, a).abs();
            let q = if n.z > n.y && n.z > n.x {
                vec2(p.x, p.y) + 3.0 * side
            } else if n.y > n.x {
                vec2(p.x, p.z)
            } else {
                vec2(p.y, p.z) + 7.0
            };
            let (cell, d) = cells(q * 720.0);
            let luck = noise(cell * 1.7);
            let there = noise(q * vec2(55.0, 60.0) + 7.0) + 0.7 * smooth(0.07, 0.02, x);
            if luck > -0.05 && there > 0.15 {
                let d = d + 0.42 * vec2(noise(cell * 5.3 + 1.7), noise(cell * 2.9 + 4.0));
                let pore = smooth(0.20, 0.10, d.length()) * smooth(0.105, 0.085, x);
                lift -= 0.00009 * pore;
                c *= 1.0 - 0.72 * pore;
            }
        }
        if self.hide == Hide::Whale {
            let (light, rise) = self.stars(x, a, y, side);
            c = c.lerp(vec3(0.46, 0.48, 0.46), light * (1.0 - 0.8 * on));
            lift += rise;
        }
        if self.hide == Hide::Goblin {
            c = self.blush(p, x, high, c);
            lift += self.loose(p, x);
        }
        // Its muscles show through as slanting folds.
        if matches!(self.hide, Hide::Hammer | Hide::Reef) {
            let there = smooth(0.28, 0.36, x) * smooth(0.72, 0.58, x);
            let lie = smooth(0.0, 0.03, y - line) * smooth(0.98, 0.72, high);
            let bow = x + 0.30 * (y - 0.02).abs() + 0.0016 * noise(vec2(x * 40.0, y * 50.0));
            let fold = (bow * 2.0 * PI / 0.0125).sin();
            let some = smooth(-0.5, 0.5, noise(vec2(x * 9.0, y * 14.0 + 3.0 * side)));
            lift += 0.00016 * fold * there * lie * some;
            c *= 1.0 + 0.07 * fold * there * lie * some;
        }
        // Old bites: rows of short pale lines.
        for (k, wide) in [(0.0f32, 0.150f32), (1.0, 0.095)] {
            let cell = ((q + 5.0 * k) / wide).floor();
            let luck = |s: f32| noise(cell * 3.17 + s + 7.0 * k);
            if luck(9.0) < 0.18 || self.hide == Hide::Whale {
                continue;
            }
            let mid = (cell + 0.5 + 0.25 * vec2(luck(1.0), luck(5.0))) * wide - 5.0 * k;
            let d = q - mid;
            let (s, co) = (luck(2.0) * 2.4).sin_cos();
            let bow = 2.2 * d.length_squared();
            let (go, off) = (d.x * co + d.y * s, d.y * co - d.x * s + bow);
            let step = 0.0042 + 0.0014 * luck(3.0);
            let own = (off / step).round();
            if own.abs() > 2.5 || go.abs() > 0.17 * wide {
                continue;
            }
            // No two teeth cut alike, and some not at all.
            let tooth = |k: f32| noise(cell * 3.17 + vec2(own * 1.9 + k, k - own * 0.7));
            if tooth(11.0) < -0.25 {
                continue;
            }
            let off = off - 0.22 * step * tooth(13.0) - 0.0006 * noise(q * 160.0);
            let go = go - 0.035 * wide * tooth(15.0);
            let far = go.abs() / wide + 0.035 * tooth(17.0) + 0.02 * own.abs();
            let ends = smooth(0.17, 0.06, far) * (0.7 + 0.3 * tooth(19.0));
            let cut = ends * bump(off - own * step, 0.00034) * (0.6 + 0.4 * noise(q * 500.0));
            c = c.lerp(vec3(0.42, 0.37, 0.34), 0.65 * cut.max(0.0));
            lift -= 0.00016 * cut;
        }
        // The line along its side that hears.
        let hears = along(self.back, x) * 0.42 + 0.006;
        let there = smooth(0.24, 0.30, x) * smooth(0.82, 0.76, x);
        c *= 1.0 - 0.14 * there * bump(y - hears, 0.0006);
        lift += 0.00004 * fine;
        (c, lift)
    }

    /// The hide of a goblin shark is so clear that its blood shows: rosier on
    /// snout and jaws, bluish where the gills lie, fine veins all over.
    fn blush(&self, p: Vec3, x: f32, high: f32, plain: Vec3) -> Vec3 {
        let patch = 0.5 + 0.5 * solid(p * vec3(26.0, 38.0, 38.0));
        let small = solid(p * vec3(85.0, 120.0, 120.0)) + 0.6 * solid(p * 260.0);
        let c = plain * (1.0 + 0.16 * small);
        let c = c.lerp(vec3(0.120, 0.096, 0.120), 0.55 * smooth(0.45, 0.95, patch));
        let jaws = smooth(0.07, 0.11, x) * smooth(0.20, 0.15, x) * (1.0 - 0.6 * high);
        let red = 0.5 + 0.5 * solid(p * vec3(48.0, 62.0, 62.0) + 12.0);
        let c = c.lerp(vec3(0.340, 0.088, 0.085), jaws * (0.20 + 0.65 * red));
        let mid = 0.5 * (self.gills[0] + self.gills[4]);
        let near = bump(x - mid, 0.045) * bump(p.y - self.slit.x + 0.012, 0.026);
        let c = c.lerp(vec3(0.048, 0.046, 0.082), near * (0.35 + 0.55 * patch));
        let bend = vec3(
            solid(p * 60.0),
            solid(p * 60.0 + 9.0),
            solid(p * 60.0 + 17.0),
        );
        let vein = |k: f32, w: f32| smooth(w, 0.0, solid(p * k + 0.8 * bend).abs());
        let some = smooth(-0.1, 0.5, solid(p * 22.0 + 40.0));
        let red = (0.6 * vein(46.0, 0.060) + 0.4 * vein(110.0, 0.075)) * some;
        c.lerp(vec3(0.17, 0.034, 0.045), 0.55 * red)
    }

    /// Its hide hangs loose: folds round the hinge of the jaw, where the jaws
    /// shoot out from, and slack wrinkles over the gills and along the snout.
    fn loose(&self, p: Vec3, x: f32) -> f32 {
        let c = self.mouth.corner.x;
        let from = along(self.belly, c);
        let up = ((p.y - from) / (0.0 - from)).clamp(0.0, 1.2);
        let mut lift = 0.0;
        for (k, deep) in [0.0021f32, 0.0015, 0.0010].into_iter().enumerate() {
            let k = k as f32;
            let line = c + 0.007 + 0.0095 * k - 0.030 * (up - 0.35).powi(2)
                + 0.0016 * noise(vec2(up * 5.0, 3.0 * k));
            let there = smooth(0.02, 0.20, up) * smooth(1.0 - 0.15 * k, 0.55, up);
            lift -= deep * there * bump(x - line, 0.0017);
            lift += 0.6 * deep * there * bump(x - line - 0.0045, 0.0034);
        }
        // The upper jaw is a roll of its own under the snout.
        let run = smooth(0.098, 0.112, x) * smooth(c + 0.006, c - 0.010, x);
        let brow = -0.0150 - 2.6 * (x - 0.118).powi(2)
            + 0.0020 * noise(vec2(x * 60.0, 3.0))
            + 0.0009 * noise(vec2(x * 190.0, 8.0));
        lift -= 0.0015 * run * bump(p.y - brow, 0.0030);
        lift += 0.0022 * run * bump(p.y - brow + 0.0075, 0.0050);
        let slack = smooth(0.15, 0.21, x) * smooth(0.36, 0.28, x);
        let q = vec2(x * 150.0 + 40.0 * p.y, p.y * 34.0);
        lift += 0.00055 * slack * (noise(q) + 0.5 * noise(q * 2.3 + 4.0));
        let snout = smooth(0.11, 0.08, x) * smooth(0.004, 0.02, x);
        lift + 0.00022 * snout * noise(vec2(x * 30.0, p.y * 900.0 + 300.0 * p.z))
    }

    /// The pattern of a whale shark: how light the hide is there, and how high
    /// its ridges stand.
    fn stars(&self, x: f32, a: f32, y: f32, side: f32) -> (f32, f32) {
        // Fine close dots on the head; behind it rows of large ones that run
        // the length of the body, with a thin bar between every two columns.
        let sway = 0.25 * noise(vec2(x * 21.0, a * 9.0 + 5.0 * side));
        let head = {
            let grow = 1.0 + 0.9 * smooth(0.02, 0.20, x);
            let q = vec2(x.max(0.0).powf(0.86) * 118.0, a * 43.0 / grow + 9.0 * side) + sway;
            let long = 0.255 + 0.07 * noise(q * 0.31);
            // Behind the eye many run together into crooked lines.
            let joined = smooth(0.05, 0.12, x) * smooth(0.10, 0.45, noise(q * 0.23 + 3.0));
            let near = ((q.x + 0.35 * noise(q * 0.9)).fract() - 0.5).abs();
            dots(q, long, 0.24).max(0.55 * joined * smooth(0.13, 0.06, near))
        };
        let q = vec2(x * 31.0, a * 8.0);
        let body = {
            let wide = 0.128 - 0.040 * smooth(0.45, 0.75, x);
            // Rounder than its cell, which is as high as the body is there.
            let high = 0.125 * (along(self.back, x) - along(self.belly, x)) * PI * 0.5;
            let (cell, d) = cells(q + 0.13 * vec2(sway, -sway));
            let luck = vec2(noise(cell * 3.1 + side), noise(cell * 5.7 + 2.0 * side));
            let d = (d - 0.16 * luck) * vec2(1.0 / 31.0, high);
            let size = wide / 31.0 * (1.0 + 0.35 * luck.x);
            smooth(size, 0.72 * size, d.length())
        };
        let bar = {
            let wave = 0.10 * noise(vec2(a * 14.0, x * 12.0 + 3.0 * side));
            let off = (q.x + wave).fract() - 0.02;
            let near = off.abs().min((off - 1.0).abs());
            let whole = smooth(-0.62, -0.25, noise(vec2(q.x.round() * 2.3, a * 9.0 + side)));
            0.36 * smooth(0.070, 0.030, near) * whole * smooth(0.80, 0.55, x)
        };
        let back = smooth(0.150, 0.215, x + 0.025 * noise(vec2(a * 11.0, 4.0 + side)));
        let mut rise = 0.0;
        for (k, at) in [0.86f32, 0.72, 0.60].into_iter().enumerate() {
            let line = along(self.back, x) * (at * 2.0 - 1.0) * 1.05 - 0.004 * k as f32;
            let there = smooth(0.20, 0.32, x) * smooth(0.82, 0.74, x);
            rise += 0.0021 * there * bump(y - line, 0.0026);
        }
        let light = head * (1.0 - back) + body.max(bar) * back;
        (0.92 * light * smooth(0.0, 0.006, x), rise)
    }

    /// Where gill slit `i` runs at the height `y`, and how far down it that is.
    fn cleft(&self, i: usize, y: f32, side: f32) -> (f32, f32) {
        let k = i as f32;
        let t = (self.slit.x - 0.0030 * k - y) / (self.slit.x - self.slit.y);
        // Bent like a bow, the lower end further back.
        let bow = ((self.slit.x - self.slit.y) / 0.089).min(1.0).powi(2);
        // Those of a reef shark fan out upwards.
        let fan = if self.hide == Hide::Reef {
            0.0032 * k * (0.5 - t.clamp(0.0, 1.0))
        } else {
            0.0
        };
        let line = self.gills[i] + fan - bow * 0.016 * bump(t, 0.35)
            + bow * 0.010 * t.clamp(0.0, 1.2).powi(2)
            + 0.0010 * noise(vec2(t * 9.0, k * 5.0 + side));
        (line, t)
    }

    /// The rows of corners of the game's hide, from the snout to the tail:
    /// closer at the head, and many along each gill slit.
    fn rows(&self) -> Vec<f32> {
        const FINE: usize = 4000;
        let end = self.end();
        let mut all = vec![0.0];
        let (mut sum, mut last) = (0.0f32, 0.0f32);
        for i in 1..=FINE {
            let x = end * i as f32 / FINE as f32;
            let plain = 420.0 * (x / end).powf(1.0 / 1.7);
            let close: f32 = self
                .gills
                .iter()
                .map(|g| 11.0 * smooth(-0.0016, 0.0028, x - g))
                .sum();
            let front = self.mouth.front;
            let close = if self.mouth.bow > 2.0 {
                close + 14.0 * smooth(front - 0.0015, front + 0.0035, x)
            } else {
                close
            };
            sum += plain + close - last;
            last = plain + close;
            if sum >= 1.0 {
                sum -= 1.0;
                all.push(x);
            }
        }
        *all.last_mut().expect("it has rows") = end;
        all
    }

    /// Bends a row of corners so that it runs along the gill slits.
    fn bent(&self, x: f32, a: f32, side: f32) -> f32 {
        let (first, last) = (self.gills[0], self.gills[4]);
        if !(first - 0.05..last + 0.05).contains(&x) {
            return x;
        }
        let mut put = x;
        for _ in 0..3 {
            let y = self.hull(put, a).y;
            let off = |i: usize| self.cleft(i, y, side).0 - self.gills[i];
            put = x + if x <= first {
                off(0) * smooth(first - 0.05, first, x)
            } else if x >= last {
                off(4) * smooth(last + 0.05, last, x)
            } else {
                let i = self.gills.iter().rposition(|g| *g <= x).unwrap_or(0).min(3);
                let t = (x - self.gills[i]) / (self.gills[i + 1] - self.gills[i]);
                off(i) + (off(i + 1) - off(i)) * t
            };
        }
        put
    }

    /// The hide with all that is cut into it, `a` from the belly 0 to the
    /// back 1.
    #[must_use]
    pub fn flank(&self, x: f32, a: f32, side: f32) -> (Vec3, Vec3) {
        self.carved(x, a, side, true)
    }

    fn carved(&self, x: f32, a: f32, side: f32, cut: bool) -> (Vec3, Vec3) {
        let p = self.hull(x, a);
        let y = p.y;
        let (mut c, mut lift) = self.skin(x, y, a, side);
        let end = self.hammer.is_none_or(|h| p.z > 0.86 * h.aside[4][1]);
        let dark = vec3(0.014, 0.013, 0.013);
        let mut pull = Vec3::ZERO;

        // The mouth.
        let m = &self.mouth;
        if a < m.corner.y + 0.05 && x < m.corner.x + 0.03 {
            let (off, t) = self.behind_lip(x, a, p);
            let closed = m.bow > 2.0;
            let [upper, lower, _] = self.lips(a);
            let open = if closed {
                m.gape * (1.0 - t.powi(3)).max(0.0).powf(0.7)
            } else {
                lower - upper
            };
            let into = off.min(open - off);
            let there = f32::from(u8::from(closed || a <= m.corner.y));
            let there = there * smooth(m.corner.x + 0.03, m.corner.x + 0.01, x);
            let lip = |d: f32, wide: f32| bump(d, wide) * there;
            // Lips round it; folds over the upper one, a cushion below.
            lift += 0.0009 * lip(off + 0.0036, 0.0036) * (1.0 - 0.7 * t);
            lift += 0.0013 * lip(off - open - 0.0045, 0.0050) * (1.0 - 0.5 * t);
            for k in 0..4 {
                let k = k as f32;
                let at = 0.0068 + 0.0030 * k - 0.0006 * noise(vec2(a * 40.0, k * 3.0));
                lift -= 0.00012 * lip(off + at, 0.0005) * smooth(0.95, 0.5, t);
            }
            if cut && into > 0.0 && there > 0.0 {
                // Gums stand behind the lips, and then it is deep and dark.
                let (gum, deep) = if closed {
                    let half = 2.0 * into / open.max(1e-6);
                    (smooth(0.5, 0.2, half), 0.020 * smooth(0.2, 0.9, half))
                } else {
                    (
                        smooth(0.0056, 0.0040, into),
                        0.026 * smooth(0.0042, 0.0070, into),
                    )
                };
                // A hammer is thin: there is no room for more over its mouth.
                let deep = if self.hammer.is_some() {
                    0.4 * deep
                } else {
                    deep
                };
                let deep = 0.0022 + deep;
                let ragged = 0.0008 * noise(vec2(a * 160.0, x * 700.0));
                lift = -deep * smooth(0.0, 0.0008, into) + ragged;
                let flesh =
                    vec3(0.40, 0.145, 0.130) * (1.0 + 0.30 * noise(vec2(a * 90.0, x * 400.0)));
                let throat = vec3(0.090, 0.024, 0.022);
                c = c.lerp(throat.lerp(flesh, gum), smooth(0.0, 0.0010, into));
                pull = vec3(0.35, 0.0, 0.0) * lift;
            }
            // The crease that runs back from the corner.
            let q = vec2(x - m.corner.x, (a - m.corner.y) * 0.16);
            // It hangs a little.
            let hang = if self.hide == Hide::White {
                0.20 + 26.0 * q.x.max(0.0)
            } else if m.bow < 2.0 {
                0.10
            } else {
                0.10 + 14.0 * q.x.max(0.0)
            };
            let off = q.y + hang * q.x;
            let on = smooth(-0.004, 0.0, q.x) * smooth(0.016, 0.004, q.x);
            lift -= if m.bow < 2.0 { 0.0016 } else { 0.0009 } * on * bump(off, 0.0008);
            c *= 1.0 - 0.55 * on * bump(off, 0.0007);
        }

        // Gill slits: each cheek lies over the next like a tile.
        for i in 0..self.gills.len() {
            let (line, t) = self.cleft(i, y, side);
            if !(-0.05..=1.05).contains(&t) {
                continue;
            }
            let e = x - line;
            let taper = if self.hide == Hide::White { 0.08 } else { 0.30 };
            let ends = smooth(0.0, 0.02 + taper, t) * smooth(1.0, 1.0 - taper, t);
            let step = if self.hide == Hide::White {
                0.0046
            } else {
                0.0018
            };
            lift += ends * step * smooth(-0.0110, -0.0008, e) * smooth(0.0004, -0.0004, e);
            lift -= ends * 0.0034 * bump(e - 0.0009, 0.0008);
            let (ink, wide) = if self.hide == Hide::White {
                (0.85, 0.0012)
            } else {
                (0.60, 0.0008)
            };
            c = c.lerp(
                vec3(0.030, 0.016, 0.014),
                ink * ends * bump(e - 0.0007, wide),
            );
        }

        // The eye: black, taller than wide, tight in the hide, which is paler
        // and softer round it.
        let e = vec2(p.x, y) - self.look;
        let r = (e / vec2(0.78, 0.94)).length() / self.ball;
        let r = if end { r } else { 9.0 };
        lift += self.ball * 0.06 * bump(r - 1.36, 0.30);
        lift -= self.ball * 0.60 * smooth(1.03, 0.84, r);
        let soft = bump(r - 1.45, 0.45) * (0.8 + 0.4 * noise(e * 160.0));
        if self.hammer.is_some() {
            // Dark round it, pointed to the front and the rear.
            let e = e / self.ball;
            let patch = vec2(e.x * 0.42, e.y * 0.80 - 0.18).length();
            let brown = vec3(0.013, 0.011, 0.009);
            c = c.lerp(
                brown,
                0.85 * smooth(1.35, 0.75, patch) * f32::from(u8::from(end)),
            );
            lift += self.ball * 0.10 * bump(r - 1.05, 0.30);
        } else if self.hide == Hide::Reef {
            // Two pale rims, one in the other, with a dark fold between them.
            c = c.lerp(vec3(0.300, 0.310, 0.285), 0.65 * bump(r - 1.14, 0.12));
            c = c.lerp(vec3(0.230, 0.235, 0.215), 0.60 * bump(r - 1.42, 0.10));
            // The upper rim shades it.
            c *= 1.0 - 0.45 * bump(r - 1.12, 0.14) * smooth(-0.1, 0.9, e.y / self.ball);
            c *= 1.0 - 0.60 * bump(r - 1.28, 0.035);
            c *= 1.0 - 0.30 * bump(r - 1.62, 0.12);
            lift -= self.ball * 0.045 * bump(r - 1.28, 0.05);
        } else {
            c = c.lerp(c * 1.25 + 0.03, 0.75 * soft);
        }
        c = c.lerp(dark, 0.92 * smooth(1.08, 0.99, r));
        for (at, deep) in [(1.95f32, 0.014f32), (2.45, 0.010)] {
            let ring = r + 0.12 * noise(e * 240.0);
            lift -= self.ball * deep * bump(ring - at, 0.08) * smooth(-0.2, 1.0, e.x / self.ball);
        }
        // Its nostril, a comma with a flap.
        let hole = match self.hammer {
            // Below its front edge, near the eye, with a groove that leads the
            // water along the edge into it.
            Some(h) => {
                let e = vec2(p.z - h.nose, p.x - along(h.lead, p.z) - 0.0030);
                let e = if y < 0.5 * along(h.thick, p.z) {
                    e
                } else {
                    vec2(1.0, 1.0)
                };
                let groove = smooth(0.0, -0.004, e.x) * smooth(-0.045, -0.020, e.x);
                lift -= 0.0011 * groove * bump(e.y - 0.0004, 0.0011);
                c *= 1.0 - 0.30 * groove * bump(e.y - 0.0004, 0.0012);
                vec2(e.x / 0.0072, (e.y - 0.14 * e.x) / 0.0014).length()
            }
            None => {
                let e = vec2(x, y) - self.nose;
                let e = vec2(e.x * 0.80 + e.y * 0.60, e.y * 0.80 - e.x * 0.60);
                vec2(e.x / 0.0034, (e.y - 55.0 * e.x * e.x) / 0.0013).length()
            }
        };
        lift -= 0.0034 * smooth(1.05, 0.55, hole);
        lift += 0.0004 * bump(hole - 1.45, 0.35);
        c = c.lerp(dark, 0.90 * smooth(1.10, 0.80, hole));

        let n = self.out(x, a);
        let put = p + n * lift * smooth(0.0, 0.004, x) - pull;
        (
            vec3(put.x, put.y, put.z.max(0.0) * side),
            c.max(Vec3::splat(0.004)),
        )
    }

    /// Its teeth: where each is rooted, its tip, and the way its flat side
    /// runs; the length of that is half its width.
    #[must_use]
    pub fn teeth(&self) -> Vec<(Vec3, Vec3, Vec3)> {
        let m = &self.mouth;
        let needles = self.hide == Hide::Goblin;
        // Behind closed lips they hardly show.
        let sunk = if m.bow < 2.0 { 0.0034 } else { 0.0042 };
        let mut all = Vec::new();
        for (jaw, count) in m.teeth.into_iter().enumerate() {
            for row in 0..2 {
                for i in 0..count {
                    let t = (i as f32 + 0.36 + 0.25 * row as f32) / (count as f32 + 0.6);
                    let a = self.place(t);
                    let luck = noise(vec2(i as f32 * 3.7, jaw as f32 * 9.0 + row as f32 * 5.0));
                    let [upper, lower, _] = self.lips(a);
                    let behind = 0.0016 + 0.0024 * row as f32;
                    let (x, way) = if jaw == 0 {
                        (upper + behind, 1.0)
                    } else {
                        // In front they stand behind the lip, not before it.
                        let inside = smooth(0.34, 0.08, t);
                        (lower + 0.0014 * inside - behind * (1.0 - inside), -1.0)
                    };
                    let n = self.out(x, a);
                    let root = self.hull(x, a) - n * (sunk + [0.0010, 0.0026][jaw] * row as f32);
                    let e = 0.004;
                    let run = (self.hull(self.lips(a + e)[jaw], a + e)
                        - self.hull(self.lips((a - e).max(0.0))[jaw], (a - e).max(0.0)))
                    .normalize_or(Vec3::Z);
                    // Toward the other jaw, out of the mouth, and back a little.
                    let over = n.cross(run).normalize_or(Vec3::X);
                    let over = if over.x * way < 0.0 { -over } else { over };
                    let size = m.tall
                        * (1.0 - 0.62 * t.powf(1.6))
                        * (1.0 + 0.20 * luck)
                        * (1.0 - 0.55 * row as f32)
                        * if needles {
                            1.0
                        } else if jaw == 0 {
                            1.0 - 0.42 * smooth(0.30, 0.04, t)
                        } else {
                            0.72
                        };
                    // In front the lower jaw stands back, so there they turn
                    // upright and stay inside the lips.
                    let front = smooth(0.34, 0.08, t);
                    let up = if jaw == 0 {
                        (if m.bow < 2.0 {
                            n * 0.74 + over * 0.55
                        } else {
                            n * 0.10 + over
                        })
                        .lerp(vec3(if needles { 0.25 } else { 0.62 }, -0.72, 0.0), front)
                    } else {
                        (n * 0.12 + over * 0.95).lerp(vec3(0.30, 0.90, 0.0), front)
                    };
                    let tip = root + (up.normalize() + run * (0.14 * t + 0.10 * luck)) * size;
                    let half = size
                        * match jaw {
                            _ if needles => 0.13,
                            0 => 0.47,
                            _ => 0.31,
                        };
                    all.push((root, tip, run * half));
                }
            }
        }
        all
    }

    /// The middles of its eyes, left and right.
    #[must_use]
    pub fn eyes(&self) -> [Vec3; 2] {
        if let Some(h) = self.hammer {
            let p = self.hull(h.row(self.look.x), 0.5) - Vec3::Z * 0.62 * self.ball;
            return [p, p * vec3(1.0, 1.0, -1.0)];
        }
        let (top, low) = (
            along(self.back, self.look.x),
            along(self.belly, self.look.x),
        );
        let s = (self.look.y - 0.5 * (top + low)) / (0.5 * (top - low));
        let a = s.clamp(-1.0, 1.0).asin() / PI + 0.5;
        let p = self.hull(self.look.x, a) - self.out(self.look.x, a) * 0.62 * self.ball;
        [p, p * vec3(1.0, 1.0, -1.0)]
    }

    /// Hands `put` every fin; those in pairs with the side they are on, and
    /// whether they are the breast fins.
    pub fn each_fin(&self, mut put: impl FnMut(Option<(f32, bool)>, &Blade)) {
        let mut breast = true;
        let dye = self.hide.dye();
        for fin in self.fins {
            let pale = |q: Vec2| {
                dye.belly * 0.945 * (1.0 + 0.05 * noise(q * 90.0) + 0.03 * noise(q * 400.0))
            };
            let grey = |q: Vec2, u: f32| {
                let cloud = noise(q * 45.0) + 0.5 * noise(q * 130.0);
                dye.fin[0].lerp(dye.fin[1], smooth(0.5, 1.0, u))
                    * (1.0 + 0.14 * cloud + 0.05 * noise(q * 900.0))
            };
            let grey = |q: Vec2, u: f32| self.hem(fin, q, u, grey(q, u));
            match fin.stand {
                Stand::Middle => {
                    let tint = |q: Vec2, u: f32| {
                        if fin.pale {
                            self.hem(fin, q, u, pale(q))
                        } else {
                            grey(q, u)
                        }
                    };
                    put(
                        None,
                        &Blade {
                            lead: fin.lead,
                            trail: fin.trail,
                            put: &|q| vec3(q.x, q.y, 0.0),
                            out: Vec3::Z,
                            thick: fin.thick,
                            rays: 0.2,
                            tint: &tint,
                        },
                    );
                }
                Stand::Pair(root, fall) => {
                    for side in [1.0f32, -1.0] {
                        let way = vec2(1.0, fall).normalize();
                        let place = |q: Vec2| {
                            let o = q.y;
                            vec3(
                                q.x,
                                root.y - way.y * o - 0.30 * o * o.abs(),
                                side * (root.z + way.x * o),
                            )
                        };
                        // Left and upper is face 1 of the left one.
                        let out = vec3(0.0, way.x, side * way.y);
                        put(
                            Some((side, breast)),
                            &Blade {
                                lead: fin.lead,
                                trail: fin.trail,
                                put: &place,
                                out,
                                thick: fin.thick,
                                rays: 0.2,
                                tint: &grey,
                            },
                        );
                    }
                    breast = false;
                }
            }
        }
    }

    /// The marks on a fin of a reef shark.
    fn hem(&self, fin: &Fin, q: Vec2, u: f32, plain: Vec3) -> Vec3 {
        if self.hide == Hide::Whale {
            // Spots on the root of the lesser fins, all over the breast fins.
            let pair = fin.stand != Stand::Middle;
            let step = if pair { 0.0120 } else { 0.0215 };
            let spot = dots(q / step, if pair { 0.24 } else { 0.18 }, 0.26);
            let [tip, foot] = [fin.lead[fin.lead.len() - 1], fin.lead[0]];
            let out = (q.y - foot[1]) / (tip[1] - foot[1]);
            let there = if pair { 1.0 } else { smooth(0.62, 0.20, out) };
            return plain.lerp(vec3(0.44, 0.46, 0.44), 0.85 * spot * there);
        }
        if self.hide == Hide::Goblin {
            // Its thin fins turn blue where the blood in them is old.
            let [tip, foot] = [fin.lead[fin.lead.len() - 1], fin.lead[0]].map(|p| vec2(p[0], p[1]));
            let out = 1.0 - (q - tip).length() / (foot - tip).length();
            let on = smooth(0.15, 0.85, out + 0.45 * u - 0.10 + 0.10 * noise(q * 60.0));
            let ray = 1.0 + 0.10 * noise(vec2(q.x * 420.0 - q.y * 160.0, q.y * 40.0));
            return plain.lerp(vec3(0.050, 0.054, 0.098), 0.85 * on) * ray;
        }
        if self.hide != Hide::Reef {
            return plain;
        }
        // A reef shark's tail has a broad black hem, its lesser fins black
        // tips, and the first fin on its back a thin white edge.
        let [tip, foot] = [fin.lead[fin.lead.len() - 1], fin.lead[0]].map(|p| vec2(p[0], p[1]));
        let out = 1.0 - (q - tip).length() / (foot - tip).length();
        let ragged = 0.06 * noise(q * 70.0) + 0.03 * noise(q * 260.0);
        let black = Vec3::splat(0.011);
        if fin.stand == Stand::Middle && foot.x > 0.75 {
            let hem = smooth(0.60, 0.74, u + ragged) * smooth(0.05, 0.30, out);
            return plain.lerp(black, 0.95 * hem);
        }
        if fin.stand == Stand::Middle && foot.x < 0.50 {
            let edge = smooth(0.930, 0.975, u + 0.4 * ragged) * smooth(0.25, 0.60, out);
            return plain.lerp(vec3(0.50, 0.49, 0.46), 0.75 * edge);
        }
        let far = if fin.stand == Stand::Middle {
            0.45
        } else {
            0.72
        };
        plain.lerp(
            black,
            0.88 * smooth(far, far + 0.22, out + 0.20 * u + ragged),
        )
    }

    /// Colour under a paired fin: white with a black tip.
    #[must_use]
    pub fn under(&self, q: Vec2, v: f32) -> Vec3 {
        let ragged = 0.05 * noise(q * 90.0) + 0.04 * noise(q * 260.0);
        let dye = self.hide.dye();
        let white = dye.belly * 0.945 * (1.0 + 0.05 * noise(q * 90.0));
        let from = if self.hide == Hide::Reef { 0.63 } else { 0.80 };
        white.lerp(dye.tip, smooth(from, from + 0.06, v + ragged))
    }

    /// From the plan into the space of a game: ahead is +z, left +x.
    fn set(&self, p: Vec3) -> Vec3 {
        vec3(p.z, p.y, JOINTS[0] - p.x) * self.long
    }

    /// Where the lower jaw hangs, in the plan.
    #[must_use]
    pub fn hinge(&self) -> Vec3 {
        let m = &self.mouth;
        self.hull(m.corner.x + 0.004, m.corner.y) * vec3(1.0, 1.0, 0.0)
    }

    /// How much of the hide there goes with the lower jaw.
    fn jaw(&self, x: f32, a: f32) -> f32 {
        let m = &self.mouth;
        let [upper, lower, _] = self.lips(a);
        smooth(upper + 0.2 * (lower - upper), lower, x)
            * smooth(m.corner.x + 0.030, m.corner.x - 0.012, x)
            * smooth(m.corner.y + 0.030, m.corner.y - 0.050, a)
    }

    /// Trunk and spine, the two breast fins, the jaw.
    fn bones(&self) -> Vec<Vec3> {
        let mut all: Vec<Vec3> = JOINTS
            .iter()
            .map(|&x| {
                let mid = 0.5 * (along(self.back, x) + along(self.belly, x));
                self.set(vec3(x, mid, 0.0))
            })
            .collect();
        let root = self
            .fins
            .iter()
            .find_map(|f| match f.stand {
                Stand::Pair(at, _) => Some(at),
                Stand::Middle => None,
            })
            .unwrap_or(Vec3::ZERO);
        all.extend([1.0, -1.0].map(|side| self.set(root * vec3(1.0, 1.0, side))));
        all.push(self.set(self.hinge()));
        all
    }

    /// The body for a game, in metres.
    #[must_use]
    pub fn grow(&self) -> Body {
        let mut c = Clay::default();
        let mut lines = self.rows();
        let closed = self.mouth.bow > 2.0;
        // The first row of the mouth, there once for each step of its pocket.
        let front = self.mouth.front;
        let first = lines.partition_point(|x| *x < front) + 1;
        if closed {
            lines.splice(first - 1..first - 1, [front; POCKET + 1]);
        }
        let (across, rows) = (110usize, lines.len() - 1);
        let end = self.end();
        for side in [1.0f32, -1.0] {
            // Closer at the head and round the mouth.
            let spot = |k: usize| {
                let (i, j) = (k % (across + 1), k / (across + 1));
                let x = self.bent(lines[j], i as f32 / across as f32, side);
                self.net(x, (j + 1).saturating_sub(first), i, across)
            };
            let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                .map(|k| {
                    let at = spot(k);
                    if let Some(deep) = at.deep {
                        let (p, c) = self.pocket(&at, deep, side);
                        return (self.set(p), c);
                    }
                    let (p, mut colour) = self.carved(at.x, at.a, side, !closed);
                    // A corner stands for all the hide round it.
                    let j = (k / (across + 1)).clamp(1, rows);
                    let wide = lines[j] - lines[j - 1];
                    for [i, j] in [[-0.3, -0.35], [0.3, -0.15], [-0.15, 0.3], [0.35, 0.35]] {
                        let near = vec2(at.x + wide * i, at.a + j / across as f32);
                        let near = near.clamp(Vec2::ZERO, vec2(end, 1.0));
                        colour += self.carved(near.x, near.y, side, !closed).1;
                    }
                    (self.set(p), colour / 5.0)
                })
                .collect();
            let out = |k: usize| {
                let at = spot(k);
                match at.deep {
                    Some(1 | 2) => return vec3(0.2 * side, -1.0, 0.2).normalize(),
                    Some(3 | 4) => return vec3(0.2 * side, 1.0, 0.2).normalize(),
                    _ => {}
                }
                let f = (at.a - 0.5) * PI;
                vec3(side * (f.cos() + 0.001), f.sin(), smooth(0.03, 0.0, at.x)).normalize()
            };
            c.sheet(across, rows, &grid, out, [0.42, 0.0], |k| {
                let at = spot(k);
                let w = if closed {
                    let (i, j) = (k % (across + 1), k / (across + 1));
                    let lip = (self.mouth.corner.y * across as f32).round() as usize;
                    // All that hangs below the middle of the pocket.
                    let low = j + 1 >= first + 3 && i + 3 <= lip;
                    let c = self.mouth.corner.x;
                    f32::from(u8::from(low))
                        * smooth(c + 0.026, c - 0.012, at.x)
                        * smooth(
                            lip as f32,
                            lip as f32 - 9.0,
                            i as f32 - 40.0 * (c - at.x).max(0.0) * 9.0,
                        )
                } else {
                    self.jaw(at.x, at.a)
                };
                if w > 0.0 {
                    ([0, JAW as u8, 0, 0], [1.0 - w, w, 0.0, 0.0])
                } else {
                    spine_held(&JOINTS, at.x)
                }
            });
        }
        let start = self.set(Vec3::ZERO);
        self.each_fin(|pair, fin| {
            let (nu, nv) = (18usize, 30usize);
            for face in [1.0f32, -1.0] {
                let spot = |k: usize| {
                    let u = (k % (nu + 1)) as f32 / nu as f32;
                    (u * u * (1.6 - 0.6 * u), (k / (nu + 1)) as f32 / nv as f32)
                };
                let grid: Vec<(Vec3, Vec3)> = (0..(nu + 1) * (nv + 1))
                    .map(|k| {
                        let (u, v) = spot(k);
                        let q = fin.drawn(u, v);
                        let colour = if pair.is_some() && face < 0.0 {
                            self.under(q, v)
                        } else {
                            (fin.tint)(q, u)
                        };
                        (self.set(fin.at(face, u, v)), colour)
                    })
                    .collect();
                let out = (self.set(fin.out * face) - start).normalize();
                c.sheet(
                    nu,
                    nv,
                    &grid,
                    |_| out,
                    [0.42, 0.0],
                    |k| match pair {
                        Some((side, true)) => lone(JOINTS.len() + usize::from(side < 0.0)),
                        _ => spine_held(&JOINTS, JOINTS[0] - grid[k].0.z / self.long),
                    },
                );
            }
        });
        for side in [1.0f32, -1.0] {
            for (i, (root, tip, flat)) in self.teeth().into_iter().enumerate() {
                let low = i >= 2 * self.mouth.teeth[0];
                let turn = vec3(1.0, 1.0, side);
                let thin = (tip - root).cross(flat).normalize_or(Vec3::Y) * flat.length() * 0.30;
                for face in [1.0f32, -1.0] {
                    let grid: Vec<(Vec3, Vec3)> = (0..5 * 5)
                        .map(|k| {
                            let p = tooth(
                                (root, tip, flat, thin * face),
                                (k % 5) as f32 / 4.0,
                                (k / 5) as f32 / 4.0,
                            );
                            (self.set(p * turn), IVORY)
                        })
                        .collect();
                    let out = (self.set(thin * face * turn) - start).normalize_or(Vec3::Y);
                    c.sheet(
                        4,
                        4,
                        &grid,
                        |_| out,
                        [0.20, 0.0],
                        |_| lone(if low { JAW } else { 0 }),
                    );
                }
            }
        }
        for (at, side) in self.eyes().into_iter().zip([1.0f32, -1.0]) {
            let gaze = vec3(-0.12, 0.20, side).normalize() * self.ball;
            let far = |d: Vec3| self.set(at + d) - self.set(at);
            Orbit {
                who: self.hide.eye(),
                bone: 0,
                at: self.set(at),
                gaze: far(gaze),
                nose: far(Vec3::NEG_X),
                clear: 0.90,
                open: vec2(0.76, 0.92),
                oval: true,
                reach: 0.80,
                dark: 0.16,
                edge: Vec3::splat(0.012),
            }
            .fit(&mut c);
        }
        c.done(&self.bones())
    }

    /// How it goes: its body stiff, its tail quick.
    #[must_use]
    pub fn swimmer(&self, at: Vec3, yaw: f32, time: f32) -> Hunter {
        let stroke = match self.hide {
            Hide::White => Stroke {
                fast: 9.0,
                slow: 1.3,
                rate: 1.1,
                sweep: 1.15,
                lag: 0.72,
                row: 0.0,
                turn: 0.75,
                rises: false,
            },
            Hide::Whale => Stroke {
                fast: 2.6,
                slow: 0.9,
                rate: 0.36,
                sweep: 1.15,
                lag: 0.76,
                row: 0.0,
                turn: 0.40,
                rises: false,
            },
            Hide::Giant => Stroke {
                fast: 8.0,
                slow: 1.6,
                rate: 0.42,
                sweep: 1.10,
                lag: 0.72,
                row: 0.0,
                turn: 0.42,
                rises: false,
            },
            Hide::Goblin => Stroke {
                fast: 1.8,
                slow: 0.5,
                rate: 0.55,
                sweep: 1.45,
                lag: 0.82,
                row: 0.0,
                turn: 0.60,
                rises: false,
            },
            Hide::Reef => Stroke {
                fast: 6.5,
                slow: 0.9,
                rate: 1.35,
                sweep: 1.20,
                lag: 0.76,
                row: 0.0,
                turn: 1.20,
                rises: false,
            },
            Hide::Hammer => Stroke {
                fast: 7.0,
                slow: 1.0,
                rate: 0.95,
                sweep: 1.30,
                lag: 0.78,
                row: 0.0,
                turn: 0.95,
                rises: false,
            },
        };
        let way = match self.hide {
            Hide::White | Hide::Giant => &water::WHITE_SHARK,
            Hide::Whale => &water::WHALE_SHARK,
            Hide::Hammer | Hide::Reef | Hide::Goblin => &water::REEF_SHARK,
        };
        let mut rest: Vec<Vec3> = self.bones().into_iter().map(|p| p * 0.001).collect();
        let hinge = rest.pop().unwrap_or(Vec3::ZERO) - rest[0];
        Hunter {
            way: Swimmer::new(stroke, rest, at, yaw, time).by(way, self.long * 0.001, &JOINTS),
            hinge,
            bite: 0.0,
            open: 0.0,
            on_side: (self.hide == Hide::Hammer).then_some(time.rem_euclid(2.0 * TURNS_OVER)),
        }
    }
}

/// A great hammerhead cruises lying 50 to 75 degrees on its side, up to nine
/// tenths of its time, first on one and then on the other: its tall back fin
/// then carries it, at a tenth less work (Payne and others 2016, doi
/// 10.1038/ncomms12289).
const LIES: f32 = 1.09;
/// How long it stays on one side, in seconds: a guess.
const TURNS_OVER: f32 = 240.0;

/// One that swims and bites.
#[derive(Clone, Debug)]
pub struct Hunter {
    pub way: Swimmer,
    hinge: Vec3,
    /// How far it wants its jaw open: 0 as it cruises, 1 for a bite.
    pub bite: f32,
    open: f32,
    /// How long ago it lay down on its left, if its kind does so.
    on_side: Option<f32>,
}

impl Hunter {
    /// On by `dt` seconds towards `place`, in a hurry or not.
    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool) {
        if let Some(t) = &mut self.on_side {
            *t = (*t + dt).rem_euclid(2.0 * TURNS_OVER);
            // For a tenth of the time, and to hunt, it swims upright.
            let part = *t / TURNS_OVER;
            let side = if part < 1.0 { 1.0 } else { -1.0 };
            let lies = !hurry && self.bite <= 0.0 && part.fract() < 0.9;
            self.way.lean = if lies { side * LIES } else { 0.0 };
        }
        self.way.step(dt, place, hurry);
        // It opens in a sixth of a second and shuts faster.
        let want = self.bite.clamp(0.0, 1.0);
        let rate = if want > self.open { 14.0 } else { 26.0 };
        self.open += (want - self.open) * (1.0 - (-rate * dt).exp());
    }

    /// How far its jaw is open now, 0 to 1.
    #[must_use]
    pub fn open(&self) -> f32 {
        self.open
    }

    /// Its mouth, where a bite lands.
    #[must_use]
    pub fn mouth(&self) -> Vec3 {
        let (up, at) = self.way.pose().joints[0];
        at + up * (self.hinge * vec3(0.0, 1.2, 1.15))
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let mut pose = self.way.pose();
        // It lifts its snout as it opens.
        let (up, at) = pose.joints[0];
        let turn = Quat::from_rotation_x(0.72 * self.open);
        pose.joints
            .push(((up * turn).normalize(), at + up * self.hinge));
        pose
    }
}

pub const IVORY: Vec3 = vec3(0.76, 0.73, 0.64);

/// A place on one face of a tooth `(root, tip, half its width, half its
/// thickness)`: a blade with a saw for an edge, `u` across and `v` up.
#[must_use]
pub fn tooth((root, tip, flat, thin): (Vec3, Vec3, Vec3, Vec3), u: f32, v: f32) -> Vec3 {
    let s = 2.0 * u - 1.0;
    // Its sides are a little hollow, its foot broad.
    let half = (1.0 - v).powf(0.86) * (1.0 - 0.22 * (v * PI).sin()) + 0.02;
    let saw = 1.0 + 0.035 * (v * 95.0).sin() * smooth(0.90, 1.0, s.abs()) * smooth(1.0, 0.8, v);
    let bulge = (1.0 - s * s).max(0.0).sqrt() * (1.0 - v * 0.85);
    root.lerp(tip, v) + flat * s * half * saw + thin * bulge
}

/// Its eye in the direction `d` from the middle: almost black, blue where the
/// light falls into it.
#[must_use]
pub fn iris(d: Vec3) -> Vec3 {
    let rho = vec2(d.x, d.y).length();
    let lines = 0.7 + 0.6 * noise(vec2(d.y.atan2(d.x) * 9.0, rho * 6.0)).abs();
    let ring = vec3(0.008, 0.010, 0.013) * lines;
    ring.lerp(Vec3::splat(0.003), smooth(0.66, 0.58, rho))
}

fn lone(b: usize) -> Held {
    ([b as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

#[cfg(test)]
mod tests {
    use super::*;

    static ALL: [&Shark; 6] = [
        &GREAT_WHITE,
        &crate::hammerhead::GREAT_HAMMERHEAD,
        &crate::reef_shark::GREY_REEF,
        &crate::whale_shark::WHALE_SHARK,
        &crate::goblin_shark::GOBLIN,
        &crate::megalodon::MEGALODON,
    ];

    #[test]
    fn they_are_whole() {
        for shark in ALL {
            let pose = shark.swimmer(Vec3::ZERO, 0.0, 0.0).pose();
            crate::swim::look_over(&shark.grow(), &pose, shark.long * 0.001);
        }
    }

    #[test]
    fn they_swim_to_their_places() {
        for shark in ALL {
            // As far as the slowest of them gets in the time it is given.
            let wide = (6.0 * shark.long * 0.001).min(30.0);
            crate::swim::try_out(shark.swimmer(vec3(1.0, 0.0, 1.0), 2.0, 0.3).way, wide);
        }
    }

    #[test]
    fn it_bites_and_circles() {
        let mut shark = GREAT_WHITE.swimmer(vec3(6.0, 0.0, 0.0), 0.0, 0.0);
        shark.bite = 1.0;
        let shut = GREAT_WHITE.swimmer(vec3(6.0, 0.0, 0.0), 0.0, 0.0).pose();
        assert_eq!(shut.joints.len(), JAW + 1);
        // Round a diver, always a little ahead of itself.
        for _ in 0..60 * 60 {
            let round = shark.way.at.x.atan2(shark.way.at.z) + 0.7;
            shark.step(1.0 / 60.0, vec3(round.sin(), 0.0, round.cos()) * 6.0, false);
            let far = shark.way.at.length();
            assert!((3.0..9.0).contains(&far), "{far} m from the diver");
        }
        assert!(shark.open() > 0.98);
        let (up, _) = shark.pose().joints[0];
        let (jaw, _) = shark.pose().joints[JAW];
        assert!((up.inverse() * jaw * Vec3::Z).y < -0.5, "it opens downward");
        shark.bite = 0.0;
        (0..30).for_each(|_| shark.step(1.0 / 60.0, Vec3::ZERO, false));
        assert!(shark.open() < 0.01);
    }

    #[test]
    fn teeth_stand_in_the_mouth() {
        for shark in ALL {
            let teeth = shark.teeth();
            assert_eq!(
                teeth.len(),
                2 * (shark.mouth.teeth[0] + shark.mouth.teeth[1])
            );
            for (root, tip, _) in teeth {
                assert!(root.x > shark.mouth.front - 0.004);
                assert!(tip.x < shark.mouth.corner.x + 0.02);
                assert!((tip - root).length() <= 1.3 * shark.mouth.tall);
            }
        }
    }

    /// A great hammerhead cruises on one side, then on the other, and rights
    /// itself to hunt. No other shark does.
    #[test]
    fn a_hammerhead_lies_on_its_side() {
        for shark in ALL {
            let mut h = shark.swimmer(Vec3::ZERO, 0.0, 0.0);
            let mut run = |hurry: bool, secs: f32| -> Vec<f32> {
                (0..(secs * 30.0) as usize)
                    .map(|_| {
                        let (up, at) = h.way.pose().joints[0];
                        let ahead = (up * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z);
                        h.step(1.0 / 30.0, at + ahead * 40.0, hurry);
                        // How far its back points to its left.
                        let back = up * Vec3::Y;
                        back.dot(Vec3::Y.cross(ahead)).atan2(back.y).to_degrees()
                    })
                    .collect()
            };
            let cruise = run(false, 480.0);
            let lying = |s: f32| {
                cruise
                    .iter()
                    .filter(|a| (50.0..75.0).contains(&(*a * s)))
                    .count() as f32
                    / cruise.len() as f32
            };
            let (left, right) = (lying(1.0), lying(-1.0));
            println!(
                "{:?}: {left:.2} on its left, {right:.2} on its right",
                shark.hide
            );
            if shark.hide == Hide::Hammer {
                assert!(left > 0.38 && right > 0.38);
                assert!(run(true, 10.0)[200..].iter().all(|a| a.abs() < 30.0));
            } else {
                assert!(left + right < 0.02);
            }
        }
    }
}
