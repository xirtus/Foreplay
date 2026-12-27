//! The plan of the great whales with grooves in their throats, and by it a
//! blue whale and her calf, for the game and for their portrait. Widths,
//! flippers and flukes are measured on photographs of living ones from above,
//! from the side and from ahead (iNaturalist, only looked at). In the plan one
//! unit is the length from snout to the notch of the flukes.

use crate::coat::smooth;
use crate::flesh::{Body, Net, Vertex, field, steepest};
use crate::garibaldi::{along, noise};
use crate::lids::Orbit;
use crate::organs::{Innards, Tissue, smooth_line};
use crate::plan::Flesh;
use crate::sight::{CARRIED, Lids};
use crate::swim::{Stroke, Swimmer, spine_held, water};
use crate::wing::{Clay, Held, Seam};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};

pub type Line = [[f32; 2]];

/// What makes one kind of them. In the plan one unit is its length from the
/// snout to the notch of its flukes, and ahead is -x.
#[allow(missing_debug_implementations)]
pub struct Rorqual {
    pub back: &'static Line,
    pub belly: &'static Line,
    /// Half its width.
    pub wide: &'static Line,
    /// The gap between the jaws, from the tip back to its corner.
    pub lips: &'static Line,
    pub corner: f32,
    /// Where it looks out, and how large its eye is.
    pub look: Vec2,
    pub ball: f32,
    /// Grooves of the throat on each side, how deep they are and their colour.
    pub pleats: f32,
    pub gorge: f32,
    /// How much of the way from the lips down to the throat is smooth.
    pub smooth: f32,
    pub furrow: Vec3,
    /// Where the flippers hang.
    pub arm: Vec3,
    /// Colour of the hide, and how far what grows on it stands out.
    pub coat: fn(Spot) -> (Vec3, f32),
    pub fins: fn() -> Vec<Blade>,
    /// Where a flipper drawn flat stands in space.
    pub reach: fn(Vec2, f32) -> Vec3,
    /// How far the edges of its fins are carved or knobbed, `v` out to the tip.
    pub edge: fn(Fin, f32, f32) -> f32,
    pub dye: fn(Fin, f32, Vec2, Vec2) -> Vec3,
    /// Millimetres from the snout to the notch, grown and as a calf.
    pub long: [f32; 2],
    pub stroke: [Stroke; 2],
    pub ways: [&'static water::Way; 2],
}

/// A place on the hide: where in the plan, how far round from the belly -90
/// to the back 90 degrees, and which side.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub at: Vec3,
    pub f: f32,
    pub side: f32,
}

pub static BLUE: Rorqual = Rorqual {
    back: BACK,
    belly: BELLY,
    wide: WIDE,
    lips: LIPS,
    corner: CORNER,
    look: LOOK,
    ball: BALL,
    pleats: 33.0,
    gorge: 0.0014,
    smooth: 0.0,
    furrow: vec3(0.050, 0.050, 0.056),
    arm: vec3(0.345, -0.046, 0.050),
    coat: |s| skin(s.at.x, s.at.y, s.f, s.side),
    fins,
    reach: |q, side| {
        let o = q.y;
        vec3(
            q.x,
            -0.046 - 0.74 * o - 0.9 * o * o,
            side * (0.050 + 0.66 * o - 1.1 * o * o),
        )
    },
    edge: |_, _, _| 0.0,
    dye,
    long: LONG,
    stroke: [
        Stroke {
            fast: 7.0,
            slow: 2.0,
            rate: 0.24,
            sweep: 0.95,
            lag: 0.55,
            row: 0.10,
            turn: 0.18,
            rises: true,
        },
        Stroke {
            fast: 5.5,
            slow: 1.7,
            rate: 0.42,
            sweep: 0.95,
            lag: 0.55,
            row: 0.10,
            turn: 0.30,
            rises: true,
        },
    ],
    ways: [&water::BLUE_WHALE, &water::BLUE_WHALE_CALF],
};

const BACK: &Line = &[
    [0.0, -0.0118],
    [0.0015, -0.0068],
    [0.006, -0.0022],
    [0.014, 0.0010],
    [0.035, 0.0055],
    [0.070, 0.0130],
    [0.110, 0.0210],
    [0.150, 0.0300],
    [0.178, 0.0385],
    [0.205, 0.0440],
    [0.250, 0.0520],
    [0.320, 0.0600],
    [0.420, 0.0630],
    [0.530, 0.0605],
    [0.640, 0.0525],
    [0.740, 0.0425],
    [0.820, 0.0340],
    [0.880, 0.0265],
    [0.930, 0.0205],
    [0.970, 0.0110],
    [1.0, 0.0018],
];
const BELLY: &Line = &[
    [0.0, -0.0124],
    [0.0015, -0.0205],
    [0.006, -0.0280],
    [0.014, -0.0335],
    [0.035, -0.0420],
    [0.070, -0.0512],
    [0.120, -0.0605],
    [0.180, -0.0680],
    [0.250, -0.0765],
    [0.330, -0.0830],
    [0.420, -0.0845],
    [0.520, -0.0785],
    [0.620, -0.0665],
    [0.710, -0.0525],
    [0.790, -0.0375],
    [0.860, -0.0255],
    [0.920, -0.0185],
    [0.965, -0.0100],
    [1.0, -0.0018],
];
const WIDE: &Line = &[
    [0.0, 0.0006],
    [0.004, 0.0085],
    [0.014, 0.0160],
    [0.033, 0.0245],
    [0.077, 0.0385],
    [0.120, 0.0460],
    [0.160, 0.0510],
    [0.200, 0.0565],
    [0.240, 0.0610],
    [0.340, 0.0640],
    [0.475, 0.0605],
    [0.586, 0.0525],
    [0.700, 0.0395],
    [0.807, 0.0240],
    [0.862, 0.0150],
    [0.917, 0.0085],
    [0.960, 0.0062],
    [1.0, 0.0030],
];
/// The gap between the jaws, from the tip back to its corner under the eye.
pub const LIPS: &Line = &[
    [0.0, -0.0122],
    [0.020, -0.0128],
    [0.050, -0.0118],
    [0.0800, -0.0088],
    [0.1080, -0.0074],
    [0.1320, -0.0092],
    [0.1510, -0.0140],
    [0.1650, -0.0205],
    [0.1740, -0.0270],
    [0.1790, -0.0315],
];
const CORNER: f32 = 0.179;

/// Where it looks out, and how large its eye is: as large as a grapefruit.
pub const LOOK: Vec2 = vec2(0.1935, -0.0225);
pub const BALL: f32 = 0.0031;

pub(crate) fn bump(x: f32, wide: f32) -> f32 {
    (-(x / wide).powi(2)).exp()
}

/// What the skin is like at a place: colour, and how far it stands out.
fn skin(x: f32, y: f32, f: f32, side: f32) -> (Vec3, f32) {
    let up = f.sin();
    // Laid flat, so that the pattern is as large everywhere.
    let q = vec2(x, f * 0.062 + 0.7 * side);
    let warp = vec2(noise(q * 40.0), noise(q * 40.0 + 17.0)) * 0.0045;
    let p = q + warp;
    let clouds = noise(p * vec2(26.0, 34.0)) + 0.6 * noise(p * vec2(70.0, 85.0));
    let blots = noise(p * vec2(130.0, 170.0)) + 0.7 * noise(p * vec2(300.0, 360.0));
    let grain = noise(p * 760.0);
    let head = smooth(0.20, 0.13, x);
    let slate = vec3(0.078, 0.100, 0.130);
    let pale = vec3(0.330, 0.365, 0.385);
    // Pale freckles run together over the back and the flanks; the head is
    // plainer.
    let light = 0.42 + 0.40 * clouds + 0.22 * blots;
    let light = smooth(0.05, 1.05, light) * (1.0 - 0.35 * head);
    let mut colour = slate.lerp(pale, light * 0.80);
    // Freckles with an edge, thick on the shoulders and thin on the head.
    let crowd = 0.10 + 0.42 * clouds - 0.16 * head;
    let spots = noise(p * vec2(240.0, 300.0) + 40.0) + 0.45 * noise(p * 610.0 + 8.0);
    let spot = smooth(0.30, 0.78, spots + 0.55 * crowd);
    colour = colour.lerp(vec3(0.400, 0.430, 0.440), 0.40 * spot);
    let dots = noise(p * vec2(330.0, 400.0) + 90.0) + 0.4 * noise(p * 800.0 + 3.0);
    colour *= 1.0 - 0.42 * smooth(0.45, 0.75, dots + 0.2 * clouds);
    colour *= 1.0 + 0.10 * grain;

    // A dark sweep from the blowholes down behind the eye.
    let sweep = bump(x - 0.232 - 0.35 * (0.035 - y).max(0.0), 0.016) * smooth(-0.045, 0.0, y);
    colour = colour.lerp(slate * 0.72, 0.45 * sweep);
    let low = smooth(-0.35, -0.95, up);
    colour = colour.lerp(vec3(0.225, 0.262, 0.275), 0.35 * low);
    // Round scars of small sharks, and long ones.
    let cell = (q * 34.0).floor();
    let luck = |s: f32| noise(cell * 3.17 + s);
    let at = (cell + 0.5 + 0.3 * vec2(luck(1.0), luck(5.0))) / 34.0;
    let scar = ((q - at) * vec2(0.75, 1.0)).length();
    let mut lift = 0.0;
    if luck(9.0) > 0.35 && x > 0.2 {
        let r = 0.0010 + 0.0005 * luck(3.0);
        colour = colour.lerp(vec3(0.36, 0.39, 0.40), 0.55 * smooth(r, 0.6 * r, scar));
        lift -= 0.00012 * smooth(r, 0.5 * r, scar);
    }
    let scratch = noise(p * vec2(9.0, 420.0) + 60.0) * noise(p * vec2(30.0, 40.0) + 3.0);
    colour *= 1.0 + 0.35 * smooth(0.28, 0.55, scratch);
    lift += 0.00010 * blots + 0.00005 * grain;
    (colour, lift)
}

/// A fin drawn between its front and its rear edge, from root to tip.
#[allow(missing_debug_implementations)]
pub struct Blade {
    pub lead: &'static Line,
    pub trail: &'static Line,
    pub kind: Fin,
    pub thick: f32,
}

/// Which fin it is; a pair knows its side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fin {
    Back,
    Flipper(f32),
    Fluke(f32),
}

pub(crate) fn curve(line: &Line, t: f32) -> Vec2 {
    let n = line.len() - 1;
    let x = (t * n as f32).clamp(0.0, n as f32 - 0.0001);
    let (i, f) = (x as usize, x.fract());
    let at = |k: isize| Vec2::from(line[(i as isize + k).clamp(0, n as isize) as usize]);
    let (a, p, q, b) = (at(-1), at(0), at(1), at(2));
    let (m, w) = ((q - a) * 0.5, (b - p) * 0.5);
    let (t2, t3) = (f * f, f * f * f);
    p * (2.0 * t3 - 3.0 * t2 + 1.0)
        + m * (t3 - 2.0 * t2 + f)
        + q * (3.0 * t2 - 2.0 * t3)
        + w * (t3 - t2)
}

impl Blade {
    #[must_use]
    pub fn kind(&self) -> Fin {
        self.kind
    }

    /// Across its flat side.
    #[must_use]
    pub fn out(&self) -> Vec3 {
        match self.kind {
            Fin::Back => Vec3::Z,
            Fin::Flipper(side) => vec3(-0.10, 0.62, 0.78 * side).normalize(),
            Fin::Fluke(_) => Vec3::Y,
        }
    }

    /// Where it is drawn, `u` from its front to its rear edge and `v` out to
    /// the tip.
    #[must_use]
    pub fn drawn(&self, u: f32, v: f32) -> Vec2 {
        curve(self.lead, v).lerp(curve(self.trail, v), u)
    }

    /// A place on its left or upper (1) or its other face (-1).
    #[must_use]
    pub fn at(&self, who: &Rorqual, face: f32, u: f32, v: f32) -> Vec3 {
        let mut q = self.drawn(u, v);
        // Cut like a wing: thickest a third back.
        let shape = 1.48 * u.max(0.0).sqrt() - 0.63 * u - 1.76 * u * u + 1.42 * u.powi(3)
            - 0.51 * u.powi(4);
        let mut thick = self.thick * shape.max(0.0) * (1.0 - 0.82 * v);
        let rear = smooth(0.80, 1.0, u);
        // Nicked and worn behind.
        q.x += rear * 0.0007 * noise(vec2(v * 26.0, self.thick * 900.0));
        q.x += (who.edge)(self.kind, u, v);
        let put = match self.kind {
            Fin::Back => vec3(q.x, q.y, 0.0),
            Fin::Flipper(side) => {
                // It widens into the shoulder.
                let root = smooth(0.040, 0.0, q.y);
                q.x += root * root * (0.044 * u - 0.021);
                (who.reach)(q, side)
            }
            Fin::Fluke(side) => {
                // They run together over the stock.
                let o = q.y;
                thick += 0.0040 * smooth(0.030, 0.0, o) * shape.max(0.0);
                vec3(q.x, 0.0006 + 0.040 * o * o / 0.12, side * o)
            }
        };
        let p = put + self.out() * face * thick;
        let Fin::Flipper(side) = self.kind else {
            return p;
        };
        // Its root is a ring on the hull, so hide runs on without an edge.
        let h = who.hull(q.x, 0.345 + face * 0.17 * shape.max(0.0));
        p.lerp(h * vec3(1.0, 1.0, side), smooth(0.36, 0.0, v))
    }

    /// Which way is outside there, roughly.
    #[must_use]
    pub fn side(&self, face: f32, v: f32) -> Vec3 {
        let out = self.out() * face;
        match self.kind {
            Fin::Flipper(side) => out.lerp(vec3(0.0, -0.45, 0.9 * side), smooth(0.30, 0.06, v)),
            _ => out,
        }
    }

    #[must_use]
    pub fn tint(&self, who: &Rorqual, face: f32, u: f32, v: f32) -> Vec3 {
        (who.dye)(self.kind, face, self.drawn(u, v), vec2(u, v))
    }
}

/// Colour of a blue whale's fins, drawn at `q`.
fn dye(kind: Fin, face: f32, q: Vec2, Vec2 { x: u, y: v }: Vec2) -> Vec3 {
    let warp = vec2(noise(q * 60.0), noise(q * 60.0 + 9.0)) * 0.008;
    let p = q + warp;
    let light = 0.45
        + 0.40 * noise(p * vec2(60.0, 45.0) + 5.0)
        + 0.35 * noise(p * 190.0)
        + 0.12 * noise(p * 700.0);
    let c = vec3(0.092, 0.122, 0.155).lerp(vec3(0.255, 0.300, 0.330), 0.62 * light.max(0.0));
    let under = f32::from(u8::from(face < 0.0));
    match kind {
        Fin::Back => c,
        // Pale beneath, with a white rim.
        Fin::Flipper(side) => c
            .lerp(
                vec3(0.46, 0.50, 0.51),
                under * (0.72 - 0.2 * noise(p * 40.0)),
            )
            .lerp(
                vec3(0.42, 0.46, 0.48),
                (0.55 * smooth(0.10, 0.02, u) + 0.6 * smooth(0.90, 1.0, v)) * smooth(0.12, 0.40, v),
            )
            // The hide of the flank runs out over its root.
            .lerp(
                skin(q.x, -0.046, -0.3, side).0,
                smooth(0.50, 0.14, v + 0.10 * noise(p * 50.0)),
            ),
        Fin::Fluke(side) => c.lerp(vec3(0.30, 0.335, 0.35), 0.35 * under).lerp(
            skin(q.x, 0.0, 0.2, side).0,
            smooth(0.30, 0.08, v + 0.08 * noise(p * 50.0)),
        ),
    }
}

/// Its five fins.
#[must_use]
pub fn fins() -> Vec<Blade> {
    let mut all = vec![Blade {
        lead: &[
            [0.745, 0.0385],
            [0.757, 0.0452],
            [0.768, 0.0512],
            [0.7775, 0.0555],
            [0.7845, 0.0574],
            [0.7885, 0.0572],
        ],
        trail: &[
            [0.796, 0.0330],
            [0.795, 0.0400],
            [0.7895, 0.0450],
            [0.7880, 0.0500],
            [0.7885, 0.0545],
            [0.7895, 0.0566],
        ],
        kind: Fin::Back,
        thick: 0.0028,
    }];
    for side in [1.0f32, -1.0] {
        all.push(Blade {
            lead: &[
                [0.330, -0.020],
                [0.3335, 0.004],
                [0.341, 0.030],
                [0.354, 0.058],
                [0.374, 0.086],
                [0.399, 0.109],
                [0.418, 0.1200],
                [0.4300, 0.1236],
            ],
            trail: &[
                [0.377, -0.020],
                [0.3795, 0.004],
                [0.388, 0.028],
                [0.3985, 0.052],
                [0.4080, 0.075],
                [0.4180, 0.0985],
                [0.4270, 0.1150],
                [0.4312, 0.1228],
            ],
            kind: Fin::Flipper(side),
            thick: 0.0082,
        });
        all.push(Blade {
            lead: &[
                [0.936, -0.001],
                [0.948, 0.0100],
                [0.966, 0.0300],
                [0.984, 0.0540],
                [1.002, 0.0790],
                [1.017, 0.1000],
                [1.029, 0.1130],
                [1.0360, 0.1180],
            ],
            trail: &[
                [0.999, -0.001],
                [1.0065, 0.0100],
                [1.0095, 0.0300],
                [1.0130, 0.0540],
                [1.0195, 0.0790],
                [1.0275, 0.0990],
                [1.0345, 0.1120],
                [1.0372, 0.1175],
            ],
            kind: Fin::Fluke(side),
            thick: 0.0052,
        });
    }
    all
}

/// Colour of an eye in the direction `d` from its middle, `look` the way it
/// looks: brown, with a wide pupil that is flat above.
#[must_use]
pub fn iris(d: Vec3) -> Vec3 {
    let rho = vec2(d.x, d.y).length();
    let pupil = vec2(d.x / 0.40, d.y / if d.y > 0.0 { 0.16 } else { 0.26 }).length();
    let lines = 0.75 + 0.5 * noise(vec2(d.y.atan2(d.x) * 14.0, rho * 6.0)).abs();
    (vec3(0.085, 0.052, 0.030) * lines)
        .lerp(Vec3::splat(0.004), smooth(1.12, 0.92, pupil))
        .lerp(vec3(0.030, 0.034, 0.040), smooth(0.62, 0.74, rho))
}

/// Millimetres from the snout to the notch: a grown cow and a calf of some
/// weeks.
const LONG: [f32; 2] = [24_000.0, 8_600.0];
/// Where the spine bends, back from the snout.
pub const JOINTS: [f32; 8] = [0.36, 0.47, 0.57, 0.67, 0.76, 0.84, 0.91, 0.965];

/// A calf has a smaller head and is slimmer; its fins are large for it.
#[must_use]
pub fn young(p: Vec3) -> Vec3 {
    let slim = 1.0 - 0.10 * smooth(0.05, 0.4, p.x) * smooth(0.98, 0.75, p.x);
    let long = p.x - 0.022 * smooth(0.45, 0.10, p.x) * smooth(0.0, 0.16, p.x);
    vec3(long, p.y * slim, p.z * slim)
}

fn lone(b: usize) -> Held {
    ([b as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

impl Rorqual {
    /// How deep in a groove of the throat a place is, 0 to 1. `f` goes round from
    /// -90 degrees at the middle of the belly.
    fn groove(&self, x: f32, y: f32, f: f32, side: f32) -> f32 {
        let turn = (f + 0.5 * PI) / 1.72;
        let k =
            turn * self.pleats + 0.55 * noise(vec2(x * 13.0, 5.0 * side)) * smooth(0.02, 0.2, turn);
        let own = k.round();
        if !(0.5..=self.pleats).contains(&own) {
            return 0.0;
        }
        let wide = 33.0 / self.pleats;
        let luck = |s: f32| noise(vec2(own * 7.31 + s, 11.0 * side + s * 3.7));
        // They begin at the chin, each a little later than the one below it, and
        // end at the navel, those of the flank first.
        let from = 0.020 + 0.0022 * wide * own + 0.006 * luck(1.0);
        let end = 0.575 - 0.0052 * wide * own + 0.020 * luck(2.0);
        // Up to the lips, then under the eye and the flipper.
        let lid = along(self.lips, x.min(self.corner)) - 0.0065 - 0.0085 * bump(x - 0.11, 0.065);
        let lid = lid - 0.004 * smooth(0.19, 0.26, x) - 0.024 * smooth(0.30, 0.56, x);
        let lid = lid + (along(self.belly, x) - lid) * self.smooth * smooth(0.36, 0.26, x);
        let there = smooth(from - 0.006, from + 0.010, x)
            * smooth(end + 0.012, end - 0.030, x)
            * smooth(lid + 0.0012, lid - 0.0012, y);
        bump(k - own, 0.13 + 0.04 / wide) * there
    }

    /// Half its smooth hull with nothing cut into it, `a` from the belly 0 to the
    /// back 1.
    #[must_use]
    pub fn hull(&self, x: f32, a: f32) -> Vec3 {
        let (top, low, wide) = (
            along(self.back, x),
            along(self.belly, x),
            along(self.wide, x).max(0.0004),
        );
        let (s, c) = ((a - 0.5) * PI).sin_cos();
        let head = smooth(0.24, 0.11, x);
        let stock = smooth(0.70, 0.92, x);
        // The upper jaw is a broad flat arch, the lower a deep boat; the stock of
        // the tail is a blade.
        let round = if s > 0.0 {
            0.84 - 0.30 * head + 0.35 * stock
        } else {
            0.86 - 0.10 * head + 0.35 * stock
        };
        let y = (top + low) * 0.5 + (top - low) * 0.5 * s;
        vec3(x, y, wide * c.max(0.0).powf(round))
    }

    /// The hide with all that is cut into it, `a` from the belly 0 to the back 1.
    #[must_use]
    pub fn flank(&self, x: f32, a: f32, side: f32) -> (Vec3, Vec3) {
        let (top, low, wide) = (
            along(self.back, x),
            along(self.belly, x),
            along(self.wide, x).max(0.0004),
        );
        let f = (a - 0.5) * PI;
        let (s, c) = f.sin_cos();
        let c = c.max(0.0);
        let Vec3 { y, z, .. } = self.hull(x, a);
        let (mut colour, mut lift) = (self.coat)(Spot {
            at: vec3(x, y, z),
            f,
            side,
        });

        // The throat.
        let g = self.groove(x, y, f, side);
        lift -= self.gorge * g;
        colour = colour.lerp(self.furrow, 0.62 * g);

        // Its lips: the lower jaw stands out past the upper one.
        if x < self.corner + 0.012 {
            let line = along(self.lips, x.min(self.corner));
            // Where the lip drops, the way across it is shorter than the way up.
            let e = 0.002;
            let fall = (along(self.lips, (x + e).min(self.corner))
                - along(self.lips, (x - e).max(0.0)))
                / (2.0 * e);
            let d = (y - line) / (1.0 + fall * fall).sqrt();
            let there = smooth(self.corner + 0.004, self.corner - 0.006, x);
            let jaw = smooth(0.0002, -0.0010, d) * smooth(-0.036, -0.006, d);
            lift += there * 0.0042 * jaw * smooth(0.0, 0.03, x);
            lift -= there * 0.0052 * bump(d - 0.0002, 0.00055);
            colour = colour.lerp(
                vec3(0.018, 0.020, 0.024),
                0.92 * there * bump(d - 0.0002, 0.0007),
            );
            // The rim over it is worn pale.
            colour *= 1.0 + 0.30 * there * bump(d + 0.0022, 0.0012);
            // Folds where the corner of the mouth gives way.
            let q = vec2(x, y) - vec2(self.corner, along(self.lips, self.corner));
            let far = q.length();
            lift -= 0.0009
                * bump(far - 0.0055, 0.0009)
                * smooth(-0.002, 0.003, q.x)
                * smooth(0.004, -0.002, q.y);
        }

        // The eye, in its folds.
        let e = (vec2(x, y) - self.look) / vec2(1.0, 0.62);
        let r = e.length();
        lift += 0.0007 * bump(r - 0.0050, 0.0030) * (0.8 + 0.4 * noise(e * 160.0 + 5.0));
        lift -= 0.0042 * smooth(0.0034, 0.0022, r);
        let ring = r + 0.0006 * noise(e * 110.0) + 0.0003 * noise(e * 420.0);
        lift -= 0.0002 * bump(ring - 0.0072, 0.0005) * (0.5 + 0.5 * noise(e * 200.0));
        lift -= 0.00025 * bump(ring - 0.0098, 0.0005) * smooth(0.002, -0.004, e.y);
        lift -= 0.0003 * bump(ring - 0.0128, 0.0006) * smooth(0.000, 0.006, e.y);
        colour = colour.lerp(vec3(0.030, 0.034, 0.040), 0.75 * smooth(0.0046, 0.0028, r));
        // The hole of its ear, no wider than a pencil.
        let ear = (vec2(x, y) - self.look - vec2(0.0250, 0.0135)).length();
        lift -= 0.0010 * smooth(0.0008, 0.0002, ear);
        colour *= 1.0 - 0.6 * smooth(0.0010, 0.0004, ear);

        if s > 0.0 {
            // The ridge from the tip to the blowholes, a groove on either side.
            let on = smooth(0.010, 0.08, x) * smooth(0.170, 0.130, x);
            lift += on * 0.0026 * bump(z, 0.0040);
            lift -= on * 0.0007 * bump(z - 0.0090, 0.0052);
            // The splash guard: a horseshoe in front of the two slits.
            let ring = vec2((x - 0.178).min(0.0) * 0.85, z).length();
            let guard = smooth(0.206, 0.182, x) * smooth(0.12, 0.60, s);
            lift += guard * 0.0066 * bump(ring - 0.0098, 0.0046);
            // They stand apart at the back, and meet in front.
            let slit = 0.0022 + 0.24 * (x - 0.170).max(0.0);
            let shut = smooth(0.1675, 0.1715, x) * smooth(0.1895, 0.1850, x);
            lift -= shut * 0.0038 * bump(z - slit, 0.00075);
            lift += shut * 0.0012 * bump((z - slit).abs() - 0.0022, 0.0011);
            colour = colour.lerp(
                vec3(0.012, 0.013, 0.015),
                0.93 * shut * bump(z - slit, 0.0010),
            );
            // Hollows behind the skull, where the neck begins.
            lift -= 0.0060 * bump(x - 0.262, 0.030) * bump(f - 0.95, 0.24);
            lift += 0.0022 * bump(x - 0.255, 0.030) * bump(f - 1.5, 0.22);
            // The spine shows along the stock.
            let knob = 0.5 + 0.5 * (x * TAU * 62.0).sin();
            lift += 0.0003 * knob * smooth(0.79, 0.86, x) * bump(f - 0.5 * PI, 0.20);
            lift += 0.0026 * smooth(0.70, 0.86, x) * bump(f - 0.5 * PI, 0.26);
        } else {
            lift += 0.0024 * smooth(0.72, 0.86, x) * bump(f + 0.5 * PI, 0.26);
            // The navel, and the fold behind it.
            let navel = vec2(x - 0.585, z).length();
            lift -= 0.0016 * smooth(0.0034, 0.0010, navel);
        }
        // Long muscles under the blubber, and folds where the neck bends.
        let belt = smooth(0.24, 0.34, x) * smooth(0.95, 0.75, x);
        lift += belt * 0.0011 * (f * 9.0 + 1.6 * noise(vec2(x * 7.0, 2.0))).sin() * c;
        let neck = bump(x - 0.285, 0.045) * smooth(-0.55, 0.0, s);
        let fold = noise(vec2(
            x * 150.0 + 1.5 * noise(vec2(f * 5.0, side)),
            f * 1.3 + 9.0 * side,
        ));
        lift -= 0.00012 * neck * (1.0 - fold.abs()).powi(4);
        // The shoulder the flipper hangs on, with creases behind it.
        let arm = vec2(
            (x - self.arm.x - 0.007) / 0.034,
            (y - self.arm.y - 0.003) / 0.017,
        )
        .length_squared();
        lift += 0.0052 * (-arm).exp();
        let q = vec2(x - self.arm.x - 0.040, y - self.arm.y - 0.010);
        let crease = (q.y * 1500.0 + 3.0 * noise(q * 60.0))
            .sin()
            .max(0.0)
            .powi(5);
        lift -= 0.0009 * crease * bump(q.x - 0.012, 0.016) * bump(q.y, 0.007);

        let n = vec2((top - low) * 0.5 * c, wide * s).normalize_or(Vec2::X);
        let nose = smooth(0.0, 0.010, x) * smooth(1.0, 0.985, x);
        let lift = lift * nose;
        (
            vec3(x, y + n.y * lift, (z + n.x * lift).max(0.0) * side),
            colour,
        )
    }

    /// The middles of its eyes, left and right.
    #[must_use]
    pub fn eyes(&self) -> [Vec3; 2] {
        [1.0f32, -1.0].map(|side| {
            let (top, low) = (
                along(self.back, self.look.x),
                along(self.belly, self.look.x),
            );
            let s = (self.look.y - 0.5 * (top + low)) / (0.5 * (top - low));
            let z = along(self.wide, self.look.x) * (1.0 - s * s).max(0.0).powf(0.41);
            vec3(self.look.x, self.look.y, (z - self.ball + 0.0010) * side)
        })
    }

    /// From the plan into the space of a game: ahead is +z, left +x.
    fn set(&self, p: Vec3, calf: bool) -> Vec3 {
        let p = if calf { young(p) } else { p };

        vec3(p.z, p.y, JOINTS[0] - p.x) * self.long[usize::from(calf)]
    }

    fn bones(&self, calf: bool) -> Vec<Vec3> {
        let mut all: Vec<Vec3> = JOINTS
            .iter()
            .map(|&x| {
                let mid = 0.5 * (along(self.back, x) + along(self.belly, x));
                self.set(vec3(x, mid, 0.0), calf)
            })
            .collect();
        all.extend([1.0, -1.0].map(|side| self.set(self.arm * vec3(1.0, 1.0, side), calf)));
        all
    }

    /// One of its eyes with what is round it.
    fn orbit(&self, at: Vec3, side: f32, calf: bool) -> Orbit {
        let put = |p: Vec3| self.set(p, calf);
        let gaze = vec3(-0.12, 0.0, side).normalize() * self.ball;
        let far = |d: Vec3| put(at + d) - put(at);
                Orbit {
            who: AnimalEye::BlueWhale,
            bone: 0,
            at: put(at),
            gaze: far(gaze),
            nose: far(Vec3::NEG_X),
            clear: 0.74,
            open: vec2(0.92, 0.70),
            oval: false,
            reach: 1.00,
            dark: 0.30,
            edge: Vec3::splat(0.012),
        }
    }

    /// The same with eyes that look about and shut.
    #[must_use]
    pub fn grow_seeing(&self, calf: bool) -> (Body, Lids) {
        let mut body = self.grow(calf);
        let lids = self.orbit(self.eyes()[0], 1.0, calf).moves(&mut body, CARRIED, false);
        (body, lids)
    }

    /// The body of a cow or her calf for a game, in metres.
    #[must_use]
    pub fn grow(&self, calf: bool) -> Body {
        let mut c = Clay::default();
        let mouth = |x: f32| {
            let on = smooth(0.0, 0.012, x) * smooth(self.corner + 0.06, self.corner, x);
            if on <= 0.0 {
                return (0.5, 0.0);
            }
            let lip = along(self.lips, x.min(self.corner));
            (Seam::find(lip, |a| self.hull(x, a).y), on)
        };
        let seam = {
            // Four and more to each groove of the throat.
            Seam::new([150.0, 58.0], 18.0, 0.55)
        };
        let (across, rows) = (seam.across(), 420usize);
        let mouths: Vec<(f32, f32)> = (0..=rows)
            .map(|j| mouth((j as f32 / rows as f32).powf(1.40)))
            .collect();
        let put = |p: Vec3| self.set(p, calf);
        let long = self.long[usize::from(calf)];
        for side in [1.0f32, -1.0] {
            let spot = |k: usize| {
                let (i, j) = (k % (across + 1), k / (across + 1));
                // Closer at the head, and at the throat with its grooves.
                (
                    (j as f32 / rows as f32).powf(1.40),
                    seam.at(i, mouths[j].0, mouths[j].1),
                )
            };
            let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                .map(|k| {
                    let (x, a) = spot(k);
                    let (p, mut colour) = self.flank(x, a, side);
                    // A corner stands for all the hide round it.
                    let wide = 1.40 / rows as f32 * x.powf(0.286);
                    for [i, j] in [[-0.4, -0.3], [0.3, -0.4], [-0.3, 0.4], [0.4, 0.3]] {
                        let near = vec2(x + wide * i, a + j / across as f32);
                        let near = near.clamp(Vec2::ZERO, Vec2::ONE);
                        colour += self.flank(near.x, near.y, side).1;
                    }
                    (put(p), colour / 5.0)
                })
                .collect();
            let out = |k: usize| {
                let (x, a) = spot(k);
                let f = (a - 0.5) * PI;
                vec3(side * (f.cos() + 0.001), f.sin(), smooth(0.02, 0.0, x)).normalize()
            };
            c.sheet(across, rows, &grid, out, [0.36, 0.0], |k| {
                spine_held(&JOINTS, spot(k).0)
            });
        }
        for fin in (self.fins)() {
            let (nu, nv) = (20usize, 34usize);
            for face in [1.0f32, -1.0] {
                let spot = |k: usize| {
                    let u = (k % (nu + 1)) as f32 / nu as f32;
                    (u * u * (1.6 - 0.6 * u), (k / (nu + 1)) as f32 / nv as f32)
                };
                let grid: Vec<(Vec3, Vec3)> = (0..(nu + 1) * (nv + 1))
                    .map(|k| {
                        let (u, v) = spot(k);
                        (put(fin.at(self, face, u, v)), fin.tint(self, face, u, v))
                    })
                    .collect();
                let out = |k: usize| {
                    let o = fin.side(face, spot(k).1);
                    vec3(o.z, o.y, -o.x)
                };
                c.sheet(nu, nv, &grid, out, [0.36, 0.0], |k| match fin.kind {
                    Fin::Flipper(side) => lone(JOINTS.len() + usize::from(side < 0.0)),
                    _ => spine_held(&JOINTS, JOINTS[0] - grid[k].0.z / long),
                });
            }
        }
        for (at, side) in self.eyes().into_iter().zip([1.0f32, -1.0]) {
            self.orbit(at, side, calf).fit(&mut c);
        }
        c.done(&self.bones(calf))
    }

    /// What is inside a cow or her calf, skinned to [`Self::bones`].
    #[must_use]
    pub fn innards(&self, calf: bool, cell: f32) -> Innards {
        let long_mm = self.long[usize::from(calf)];
        let rig = CetaceanRig {
            back: self.back,
            belly: self.belly,
            wide: self.wide,
            joints: &JOINTS,
            long_mm,
            rest_mm: self.bones(calf),
            blow_x: 0.178,
            blow_z: 0.0,
            brain_x: 0.235,
            cavity: [0.31, 0.74],
            calf,
            seed: 0xB10E_CAFE,
            hull: |x, a| self.hull(x, a),
        };
        cetacean_innards(&rig, cell)
    }

    /// How they go: the tail beats up and down, slowly, and the way between two
    /// beats is long.
    #[must_use]
    pub fn swimmer(&self, calf: bool, at: Vec3, yaw: f32, time: f32) -> Swimmer {
        let i = usize::from(calf);
        let rest = self.bones(calf).into_iter().map(|p| p * 0.001).collect();
        Swimmer::new(self.stroke[i], rest, at, yaw, time).by(
            self.ways[i],
            self.long[i] * 0.001,
            &JOINTS,
        )
    }
}

/// Shared specification for building cetacean [`Innards`] in plan space
/// (`x` snout→tail, `y` up, `z` left) and converting to game metres.
pub(crate) struct CetaceanRig<F> {
    pub(crate) back: &'static Line,
    pub(crate) belly: &'static Line,
    pub(crate) wide: &'static Line,
    pub(crate) joints: &'static [f32],
    pub(crate) long_mm: f32,
    pub(crate) rest_mm: Vec<Vec3>,
    pub(crate) blow_x: f32,
    pub(crate) blow_z: f32,
    pub(crate) brain_x: f32,
    pub(crate) cavity: [f32; 2],
    pub(crate) calf: bool,
    pub(crate) seed: u64,
    pub(crate) hull: F,
}

fn hull_half_width(back: &Line, belly: &Line, hull: &dyn Fn(f32, f32) -> Vec3, x: f32, y: f32) -> f32 {
    let (top, low) = (along(back, x), along(belly, x));
    let target = y.clamp(low, top);
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..10 {
        let mid = 0.5 * (lo + hi);
        if hull(x, mid).y < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hull(x, 0.5 * (lo + hi)).z.max(1e-4)
}

fn clamp_inside(rig: &CetaceanRig<impl Fn(f32, f32) -> Vec3>, p: Vec3, margin: f32) -> Vec3 {
    let x = p.x.clamp(0.02, 0.88);
    let (top, low) = (along(rig.back, x), along(rig.belly, x));
    let mid = 0.5 * (top + low);
    let hy = (0.5 * (top - low)).max(1e-4);
    let y = mid + ((p.y - mid) / hy).clamp(-margin, margin) * hy;
    let hz = hull_half_width(rig.back, rig.belly, &rig.hull, x, y);
    let z = p.z.clamp(-hz * margin, hz * margin);
    vec3(x, y, z)
}

fn plan_to_game(rig: &CetaceanRig<impl Fn(f32, f32) -> Vec3>, p: Vec3) -> Vec3 {
    let p = if rig.calf { young(p) } else { p };
    vec3(p.z, p.y, rig.joints[0] - p.x) * (rig.long_mm * 0.001)
}

fn dir_to_game(d: Vec3) -> Vec3 {
    vec3(d.z, d.y, -d.x).normalize_or(Vec3::Y)
}

fn cetacean_blob(a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32, soft: f32) -> Flesh {
    Flesh {
        bone: 0,
        a,
        b,
        ra,
        rb,
        wide,
        soft,
        flush: false,
    }
}

fn add_cetacean_mass(
    all: &mut Innards,
    rig: &CetaceanRig<impl Fn(f32, f32) -> Vec3>,
    name: &'static str,
    tissue: Tissue,
    blobs: &[Flesh],
    plan_cell: f32,
    side_lock: Option<f32>,
) {
    let min_r = blobs.iter().map(|b| b.ra.min(b.rb)).fold(f32::MAX, f32::min);
    let step = plan_cell.min(min_r * 0.45).max(0.0020);
    let (points, indices) = Net::sample(blobs, &[], step).skin();
    let (from, base) = (all.body.indices.len(), all.body.vertices.len() as u32);
    let colour = tissue.colour();
    let margin = 0.68;
    for mut p in points {
        let n = steepest(p, |q| field(blobs, q));
        p -= n * (field(blobs, p) / n.length_squared().max(0.25));
        let mut q = clamp_inside(rig, p, margin);
        if let Some(sign) = side_lock {
            let hz = hull_half_width(rig.back, rig.belly, &rig.hull, q.x, q.y);
            let gap = 0.03 * hz;
            q.z = if sign > 0.0 { q.z.max(gap) } else { q.z.min(-gap) };
        }
        let (bones, weights) = spine_held(rig.joints, q.x);
        let mottle = crate::coat::noise(q * 32.0, rig.seed);
        all.body.vertices.push(Vertex {
            pos: plan_to_game(rig, q),
            normal: dir_to_game(n),
            colour: colour * (1.0 + 0.14 * mottle),
            rough: 0.34,
            hair: 0.0,
            grain: Vec3::NEG_Z,
            loose: 0.0,
            bones,
            weights,
        });
    }
    all.body.indices.extend(indices.iter().map(|i| i + base));
    all.close(name, tissue, from);
}

fn add_cetacean_tube(
    all: &mut Innards,
    rig: &CetaceanRig<impl Fn(f32, f32) -> Vec3>,
    name: &'static str,
    tissue: Tissue,
    waypoints: &[Vec3],
    radius: f32,
    sides_n: usize,
    steps: usize,
) {
    let raw = smooth_line(waypoints, steps);
    let margin = 0.66;
    let path: Vec<Vec3> = raw.into_iter().map(|p| clamp_inside(rig, p, margin)).collect();
    let last = path.len() - 1;
    let way = |i: usize| (path[(i + 1).min(last)] - path[i.saturating_sub(1)]).normalize_or(Vec3::X);
    let mut frames = vec![way(0).any_orthonormal_vector()];
    for i in 1..=last {
        let t = way(i);
        let prev = frames[i - 1];
        frames.push((prev - t * prev.dot(t)).normalize_or(t.any_orthonormal_vector()));
    }
    let from = all.body.indices.len();
    let base = all.body.vertices.len() as u32;
    let colour = tissue.colour();
    for (i, &c) in path.iter().enumerate() {
        let t = way(i);
        let u = frames[i];
        let v = t.cross(u);
        let end = if i == 0 || i == last { 0.15 } else { 1.0 };
        let (bones, weights) = spine_held(rig.joints, c.x);
        let shade = 0.92 + 0.16 * crate::plan::dice(rig.seed, i as u64);
        for j in 0..=sides_n {
            let (s, co) = (j as f32 / sides_n as f32 * TAU).sin_cos();
            let n = (u * co + v * s).normalize_or(Vec3::Y);
            let p = clamp_inside(rig, c + n * (radius * end), margin + 0.02);
            all.body.vertices.push(Vertex {
                pos: plan_to_game(rig, p),
                normal: dir_to_game(n),
                colour: colour * shade,
                rough: 0.32,
                hair: 0.0,
                grain: dir_to_game(t),
                loose: 0.0,
                bones,
                weights,
            });
        }
    }
    let stride = (sides_n + 1) as u32;
    for i in 0..last as u32 {
        for j in 0..sides_n as u32 {
            let a = base + i * stride + j;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            all.body.indices.extend([a, c, b, b, c, d]);
        }
    }
    all.close(name, tissue, from);
}

/// Build the full cetacean organ set strictly inside the hull, skinned via
/// `spine_held(rig.joints, x)` in metres.
pub(crate) fn cetacean_innards(
    rig: &CetaceanRig<impl Fn(f32, f32) -> Vec3>,
    cell: f32,
) -> Innards {
    let long_m = rig.long_mm * 0.001;
    let plan_cell = (cell / long_m).clamp(0.005, 0.020);
    let [c0, c1] = rig.cavity;
    let span = c1 - c0;
    let cx = |u: f32| c0 + span * u;
    let at = |x: f32, ry: f32, rz: f32| {
        let (top, low) = (along(rig.back, x), along(rig.belly, x));
        let mid = 0.5 * (top + low);
        let hy = 0.5 * (top - low);
        let y = mid + ry * hy;
        let hz = hull_half_width(rig.back, rig.belly, &rig.hull, x, y);
        vec3(x, y, rz * hz)
    };
    let cp = |u: f32, ry: f32, rz: f32| at(cx(u), ry, rz);
    let r_scale = (along(rig.wide, cx(0.32))).max(0.03);

    let mut all = Innards::default();
    all.body.rest = rig.rest_mm.iter().map(|&p| p * 0.001).collect();

    // Heart (ventral thorax, tilted slightly left).
    let heart = [
        cetacean_blob(cp(0.14, -0.10, 0.02), cp(0.24, -0.34, 0.08), 0.28 * r_scale, 0.20 * r_scale, 0.92, 0.08 * r_scale),
        cetacean_blob(cp(0.12, 0.02, -0.06), cp(0.16, -0.04, 0.10), 0.16 * r_scale, 0.16 * r_scale, 0.95, 0.08 * r_scale),
    ];
    add_cetacean_mass(&mut all, rig, "heart", Tissue::Heart, &heart, plan_cell, None);

    // Lungs (left and right, dorsal thorax, never crossing midline).
    for (name, side) in [("left lung", 1.0f32), ("right lung", -1.0f32)] {
        let lungs = [
            cetacean_blob(cp(0.08, 0.14, 0.26 * side), cp(0.24, 0.20, 0.34 * side), 0.20 * r_scale, 0.26 * r_scale, 0.72, 0.09 * r_scale),
            cetacean_blob(cp(0.24, 0.20, 0.34 * side), cp(0.42, 0.26, 0.28 * side), 0.26 * r_scale, 0.16 * r_scale, 0.72, 0.09 * r_scale),
        ];
        add_cetacean_mass(&mut all, rig, name, Tissue::Lung, &lungs, plan_cell, Some(side));
    }

    // Liver (broad bilobed organ behind diaphragm/lungs).
    let liver = [
        cetacean_blob(cp(0.35, -0.18, 0.04), cp(0.36, -0.18, -0.08), 0.28 * r_scale, 0.28 * r_scale, 0.92, 0.10 * r_scale),
        cetacean_blob(cp(0.37, -0.22, 0.24), cp(0.46, -0.24, 0.30), 0.22 * r_scale, 0.15 * r_scale, 0.80, 0.09 * r_scale),
        cetacean_blob(cp(0.37, -0.16, -0.26), cp(0.49, -0.18, -0.32), 0.24 * r_scale, 0.16 * r_scale, 0.80, 0.09 * r_scale),
    ];
    add_cetacean_mass(&mut all, rig, "liver", Tissue::Liver, &liver, plan_cell, None);

    // Three-chambered cetacean stomach: forestomach, main stomach, pyloric stomach.
    let forestomach = [
        cetacean_blob(cp(0.44, 0.12, 0.20), cp(0.55, 0.06, 0.22), 0.20 * r_scale, 0.18 * r_scale, 0.86, 0.07 * r_scale),
    ];
    add_cetacean_mass(&mut all, rig, "forestomach", Tissue::Stomach, &forestomach, plan_cell, None);

    let main_stomach = [
        cetacean_blob(cp(0.49, -0.08, 0.08), cp(0.59, -0.16, 0.02), 0.19 * r_scale, 0.16 * r_scale, 0.88, 0.07 * r_scale),
    ];
    add_cetacean_mass(&mut all, rig, "main stomach", Tissue::Stomach, &main_stomach, plan_cell, None);

    let pyloric = [
        cetacean_blob(cp(0.56, -0.16, -0.08), cp(0.64, -0.18, -0.20), 0.13 * r_scale, 0.10 * r_scale, 0.85, 0.05 * r_scale),
    ];
    add_cetacean_mass(&mut all, rig, "pyloric stomach", Tissue::Stomach, &pyloric, plan_cell, None);

    // Spleen (small organ on left flank next to forestomach).
    let spleen = [
        cetacean_blob(cp(0.54, 0.14, 0.36), cp(0.59, 0.08, 0.40), 0.09 * r_scale, 0.08 * r_scale, 0.65, 0.03 * r_scale),
    ];
    add_cetacean_mass(&mut all, rig, "spleen", Tissue::Spleen, &spleen, plan_cell, Some(1.0));

    // Kidneys (elongated retroperitoneal organs along dorsal wall).
    for (name, side, u0, u1) in [
        ("left kidney", 1.0f32, 0.63f32, 0.86f32),
        ("right kidney", -1.0f32, 0.60f32, 0.83f32),
    ] {
        let k_blobs = [
            cetacean_blob(cp(u0, 0.34, 0.24 * side), cp(u1, 0.34, 0.22 * side), 0.14 * r_scale, 0.12 * r_scale, 0.78, 0.05 * r_scale),
        ];
        add_cetacean_mass(&mut all, rig, name, Tissue::Kidney, &k_blobs, plan_cell, Some(side));
    }

    // Brain (inside neurocranium behind the eyes/blowhole).
    let br = (along(rig.wide, rig.brain_x) * 0.34).max(0.010);
    let brain = [
        cetacean_blob(at(rig.brain_x - 0.008, 0.16, 0.18), at(rig.brain_x + 0.012, 0.16, 0.14), br * 0.56, br * 0.48, 0.86, br * 0.16),
        cetacean_blob(at(rig.brain_x - 0.008, 0.16, -0.18), at(rig.brain_x + 0.012, 0.16, -0.14), br * 0.56, br * 0.48, 0.86, br * 0.16),
        cetacean_blob(at(rig.brain_x + 0.016, 0.06, 0.0), at(rig.brain_x + 0.022, 0.06, 0.0), br * 0.38, br * 0.34, 0.90, br * 0.14),
    ];
    add_cetacean_mass(&mut all, rig, "brain", Tissue::Brain, &brain, plan_cell, None);

    // Gut (coiled winding intestine running from pyloric stomach to vent/anus).
    let mut gut_way = vec![cp(0.64, -0.18, -0.20)];
    let loops = 10usize;
    for i in 0..loops {
        let f = i as f32 / (loops - 1) as f32;
        let u = 0.65 + 0.30 * f;
        let side = if i % 2 == 0 { 0.34 } else { -0.34 };
        let ry = -0.36 + 0.18 * ((i % 3) as f32 * 0.8);
        gut_way.push(cp(u, ry, side * (1.0 - 0.35 * f)));
    }
    gut_way.push(cp(0.98, -0.18, 0.0));
    add_cetacean_tube(&mut all, rig, "gut", Tissue::Gut, &gut_way, 0.10 * r_scale, 10, 64);

    // Airway (from blowhole down nasal passage and trachea to lung hilum).
    let blow_pt = {
        let p = at(rig.blow_x, 0.46, 0.0);
        clamp_inside(rig, vec3(p.x, p.y, rig.blow_z), 0.64)
    };
    let airway_way = [
        blow_pt,
        at(rig.blow_x + 0.25 * (rig.brain_x - rig.blow_x), 0.22, rig.blow_z * 0.5),
        at(rig.brain_x + 0.01, -0.04, 0.0),
        cp(0.02, 0.06, 0.0),
        cp(0.14, 0.14, 0.0),
        cp(0.22, 0.18, 0.0),
    ];
    add_cetacean_tube(&mut all, rig, "airway", Tissue::Airway, &airway_way, 0.095 * r_scale, 10, 36);

    all
}

/// The body of a blue whale or her calf for a game, in metres.
#[must_use]
pub fn grow(calf: bool) -> Body {
    BLUE.grow(calf)
}

/// What is inside a blue whale or her calf, in metres.
#[must_use]
pub fn innards(calf: bool, cell: f32) -> Innards {
    BLUE.innards(calf, cell)
}

/// How they go: the tail beats up and down, slowly, and the way between two
/// beats is long.
#[must_use]
pub fn swimmer(calf: bool, at: Vec3, yaw: f32, time: f32) -> Swimmer {
    BLUE.swimmer(calf, at, yaw, time)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cow_and_a_calf_are_whole() {
        for (calf, long) in [(false, 24.9), (true, 8.9)] {
            let pose = swimmer(calf, Vec3::ZERO, 0.0, 0.0).pose();
            crate::swim::look_over(&grow(calf), &pose, long);
        }
    }

    #[test]
    fn they_swim_to_their_places() {
        crate::swim::try_out(swimmer(false, vec3(5.0, 0.0, 5.0), 2.0, 0.3), 56.0);
        crate::swim::try_out(swimmer(true, vec3(5.0, 0.0, 5.0), 2.0, 0.3), 40.0);
    }

    #[test]
    fn its_grooves_stay_on_its_throat() {
        for i in 0..200 {
            let x = i as f32 / 200.0;
            // None on the back, none behind the navel.
            assert_eq!(BLUE.groove(x, along(BACK, x), 0.5 * PI, 1.0), 0.0);
            if x > 0.63 {
                let most = (0..300).map(|k| k as f32 / 300.0 * PI - 0.5 * PI);
                let most = most.map(|f| BLUE.groove(x, along(BELLY, x), f, 1.0));
                assert!(most.fold(0.0, f32::max) < 0.02, "a groove at {x}");
            }
        }
    }
}
