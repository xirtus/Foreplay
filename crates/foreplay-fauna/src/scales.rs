//! The wings of a monarch and of a blue morpho, down to their scales.
//!
//! The outline, the veins and the coloured fields are measured. Everything
//! finer grows: rows of scales like roof tiles, each a flat sac of one colour
//! rooted in the wing, with teeth at its tip and ridges along it. The colour
//! of the wing is only ever the colour of its scales, so the edge between
//! orange and black is as ragged as it is in the animal, and it stays sharp
//! under a microscope.

use crate::coat::{noise, smooth};
use crate::monarch_wing as m;
use crate::morpho_wing as b;
use crate::plan::dice;
use bevy_math::{Vec2, Vec3, vec2, vec3};

/// Cells of a distance map, and millimetres in one.
const CELLS: [usize; 2] = [520, 520];
const CELL: f32 = 0.1;

/// Signed distance to a drawn shape, in millimetres, below 0 inside.
#[derive(Clone, Debug)]
struct Map {
    low: Vec2,
    value: Vec<f32>,
}

impl Map {
    fn new(low: Vec2, shapes: &[&[[i16; 2]]], closed: bool) -> Self {
        let at = |p: [i16; 2]| vec2(f32::from(p[0]), f32::from(p[1])) * 0.01;
        let mut lines = Vec::new();
        for s in shapes {
            for i in 0..s.len() - usize::from(!closed) {
                lines.push((at(s[i]), at(s[(i + 1) % s.len()])));
            }
        }
        let mut value = Vec::with_capacity(CELLS[0] * CELLS[1]);
        for y in 0..CELLS[1] {
            for x in 0..CELLS[0] {
                let p = low + vec2(x as f32, y as f32) * CELL;
                let (mut near, mut inside) = (f32::MAX, false);
                for &(a, b) in &lines {
                    let (ap, ab) = (p - a, b - a);
                    let t = (ap.dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
                    near = near.min((ap - ab * t).length_squared());
                    if (a.y > p.y) != (b.y > p.y) && p.x < a.x + ab.x * (p.y - a.y) / ab.y {
                        inside = !inside;
                    }
                }
                let d = near.sqrt();
                value.push(if inside && closed { -d } else { d });
            }
        }
        Self { low, value }
    }

    fn at(&self, p: Vec2) -> f32 {
        let q = ((p - self.low) / CELL).max(Vec2::ZERO);
        let q = q.min(vec2(CELLS[0] as f32 - 1.01, CELLS[1] as f32 - 1.01));
        let (i, f) = (q.floor(), q.fract());
        let v = |x: usize, y: usize| self.value[(i.y as usize + y) * CELLS[0] + i.x as usize + x];
        let top = v(0, 0) + (v(1, 0) - v(0, 0)) * f.x;
        let low = v(0, 1) + (v(1, 1) - v(0, 1)) * f.x;
        top + (low - top) * f.y
    }
}

#[derive(Clone, Debug)]
struct Blade {
    edge: Map,
    orange: Map,
    pale: Map,
    veins: Map,
    red: Map,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Monarch,
    Morpho,
}

/// Eyes on the underside of a morpho: middle and radius, in millimetres.
const EYES: [&[[f32; 3]]; 2] = [
    &[
        [29.2, 38.3, 2.3],
        [28.9, 32.5, 3.7],
        [30.3, 21.8, 3.5],
        [32.0, 14.4, 3.0],
    ],
    &[
        [23.3, -7.1, 4.9],
        [21.3, -23.8, 3.8],
        [15.3, -28.0, 3.3],
        [9.8, -31.5, 3.1],
    ],
];

/// One scale: its colour, the light through it, how rough, whether it is
/// dark, and its mirror.
type Dye = (Vec3, Vec3, f32, bool, Vec2);

/// What one point of a wing looks like.
#[derive(Clone, Copy, Debug)]
pub struct Speck {
    /// Linear colour in the light, and of the light that comes through.
    pub colour: Vec3,
    pub through: Vec3,
    pub rough: f32,
    /// How the surface leans here, out along the wing and forward.
    pub lean: Vec2,
    /// Thin layers in the scale mirror this wavelength, in nanometres, and
    /// how strongly. 0 where there are none.
    pub film: Vec2,
}

/// Both wings of one side of a butterfly.
#[derive(Clone, Debug)]
pub struct WingSkin {
    blades: [Blade; 2],
    seed: u64,
    kind: Kind,
}

/// A row of scales every so many millimetres, how long one is, and how wide
/// where a row is [`FULL`] from its centre.
const ROW: f32 = 0.088;
const LONG: f32 = 0.215;
const WIDE: f32 = 0.088;
const FULL: f32 = 26.0;
/// The rows bend round a point behind the hinge.
const CENTRE: Vec2 = Vec2::new(-5.0, 0.0);

struct Scale {
    /// Along it 0..1, across it -1..1.
    a: f32,
    b: f32,
    root: Vec2,
    own: u64,
}

impl WingSkin {
    #[must_use]
    pub fn monarch(seed: u64) -> Self {
        let low = [vec2(-3.0, -11.5), vec2(-4.0, -30.0)];
        let blade = |low, e, o, p, v| Blade {
            edge: Map::new(low, e, true),
            orange: Map::new(low, o, true),
            pale: Map::new(low, p, true),
            veins: Map::new(low, v, false),
            red: Map::new(low, &[], true),
        };
        Self {
            blades: [
                blade(
                    low[0],
                    m::FORE_EDGE,
                    m::FORE_ORANGE,
                    m::FORE_PALE,
                    m::FORE_VEINS,
                ),
                blade(
                    low[1],
                    m::HIND_EDGE,
                    m::HIND_ORANGE,
                    m::HIND_PALE,
                    m::HIND_VEINS,
                ),
            ],
            seed,
            kind: Kind::Monarch,
        }
    }

    /// The male of *Morpho peleides*: brown wings under a mirror of blue.
    #[must_use]
    pub fn morpho(seed: u64) -> Self {
        let low = [vec2(-3.0, -3.0), vec2(-4.0, -48.5)];
        let blade = |low, e, o, p, r, v| Blade {
            edge: Map::new(low, e, true),
            orange: Map::new(low, o, true),
            pale: Map::new(low, p, true),
            veins: Map::new(low, v, false),
            red: Map::new(low, r, true),
        };
        Self {
            blades: [
                blade(
                    low[0],
                    b::FORE_EDGE,
                    b::FORE_BLUE,
                    b::FORE_WHITE,
                    &[],
                    b::FORE_VEINS,
                ),
                blade(
                    low[1],
                    b::HIND_EDGE,
                    b::HIND_BLUE,
                    b::HIND_WHITE,
                    b::HIND_RED,
                    b::HIND_VEINS,
                ),
            ],
            seed,
            kind: Kind::Morpho,
        }
    }

    /// Where a wing begins, and how far it reaches from there.
    #[must_use]
    pub fn reach(&self, wing: usize) -> (Vec2, Vec2) {
        match (self.kind, wing) {
            (Kind::Monarch, 0) => (vec2(-0.3, -10.8), vec2(47.9, 29.0)),
            (Kind::Monarch, _) => (vec2(-2.5, -29.0), vec2(31.8, 31.0)),
            (Kind::Morpho, 0) => (vec2(-1.5, -2.0), vec2(50.2, 48.9)),
            (Kind::Morpho, _) => (vec2(-2.6, -48.4), vec2(47.0, 51.4)),
        }
    }

    /// How far outside the wing this is, in millimetres.
    #[must_use]
    pub fn outside(&self, wing: usize, p: Vec2) -> f32 {
        self.blades[wing].edge.at(p)
    }

    /// Height of the wing above its plane: veins stand up like the ribs of a
    /// kite and the skin sags between them.
    #[must_use]
    pub fn height(&self, wing: usize, p: Vec2) -> f32 {
        let v = self.blades[wing].veins.at(p);
        let out = p.length() / 47.0;
        0.16 * (-(v / 0.30).powi(2)).exp() - 0.30 * smooth(0.0, 3.2, v)
            + 1.7 * (out * 2.6).sin() * 0.6
            - 0.9 * smooth(0.0, -20.0, p.y - 2.0) * out
    }

    fn scale(&self, wing: usize, p: Vec2, under: bool) -> Option<(Scale, bool)> {
        let salt = self.seed ^ (wing as u64) << 40 ^ u64::from(under) << 41;
        let q = p - CENTRE;
        // Rows are never quite straight.
        let wave = noise(vec3(p.x, p.y, 3.0) * 0.9, 5) * 0.05
            + noise(vec3(p.x, p.y, 9.0) * 4.0, 6) * 0.012;
        let r = q.length() + wave;
        let s = q.y.atan2(q.x) * FULL / WIDE;
        let last = (r / ROW).floor() as i64;
        let first = ((r - LONG * 1.12) / ROW).floor() as i64;
        let wide = r / FULL;
        for k in first..=last {
            let shift = dice(salt ^ 0x51, k as u64);
            let j = (s + shift).floor() as i64;
            let mut best: Option<Scale> = None;
            for n in [j, j - 1, j + 1] {
                let own = (k as u64).wrapping_mul(1_000_003) ^ (n as u64).wrapping_mul(7_919);
                let d = |i: u64| dice(salt ^ i, own);
                if d(1) < 0.006 {
                    continue; // Lost.
                }
                let from = k as f32 * ROW + (d(2) - 0.5) * 0.030;
                let long = LONG * (0.88 + 0.24 * d(3));
                let a = (r - from) / long;
                if !(0.0..=1.0).contains(&a) {
                    continue;
                }
                let mid = n as f32 + 0.5 - shift + (d(4) - 0.5) * 0.26;
                let turn = (d(5) - 0.5) * 0.30;
                let b = (s - mid) / 0.66 + turn * (a - 0.3) * long / (WIDE * wide.max(0.2));
                // Narrow at the root, straight sides, a toothed tip.
                let half = 0.30 + 0.70 * smooth(0.0, 0.42, a);
                let teeth = 3.0 + (d(6) * 3.0).floor();
                let tooth = ((b * 0.5 + 0.5) * teeth).fract() * 2.0 - 1.0;
                let deep = 0.03 + 0.09 * d(7);
                if b.abs() > half || a > 1.0 - 0.20 * b.powi(4) - deep * tooth * tooth {
                    continue;
                }
                // Of two neighbours the one with the higher number lies on top.
                if best.as_ref().is_none_or(|o| own > o.own) {
                    let ang = mid * WIDE / FULL;
                    let root = CENTRE + vec2(ang.cos(), ang.sin()) * (from - wave);
                    best = Some(Scale { a, b, root, own });
                }
            }
            if let Some(one) = best {
                return Some((one, k > first));
            }
        }
        None
    }

    /// The wing at `p`, in millimetres from the hinge: out, and forward.
    /// `fine` is the width of what is looked at. Nothing where there is no wing.
    #[must_use]
    pub fn look(&self, wing: usize, p: Vec2, under: bool, fine: f32) -> Option<Speck> {
        let b = &self.blades[wing];
        let out = b.edge.at(p);
        if out > 0.30 {
            return None;
        }
        let Some((one, _)) = self.scale(wing, p, under) else {
            // Bare skin between the scales.
            return (out < 0.0).then_some(Speck {
                colour: vec3(0.10, 0.065, 0.035),
                through: vec3(0.30, 0.20, 0.10),
                rough: 0.35,
                lean: Vec2::ZERO,
                film: Vec2::ZERO,
            });
        };
        if b.edge.at(one.root) > 0.0 {
            return None;
        }
        let d = |i: u64| dice(self.seed ^ i, one.own);
        // The scale takes one colour, where it is rooted.
        let (mut colour, mut through, rough, dark, film) = match self.kind {
            Kind::Monarch => self.monarch_dye(wing, one.root, one.own, under),
            Kind::Morpho => self.morpho_dye(wing, one.root, one.own, under),
        };
        colour *= 0.86 + 0.28 * d(15);
        // Every scale throws a soft shadow on the one it covers.
        let q = one.root - CENTRE;
        let way = q.normalize_or(Vec2::X);
        let steps: &[f32] = if fine < 0.004 {
            &[0.004, 0.008, 0.012, 0.017, 0.023, 0.030]
        } else {
            &[0.010, 0.024]
        };
        let covered = |step: &&f32| {
            let back = p - (way + way.perp() * 0.35) * **step;
            self.scale(wing, back, under)
                .is_some_and(|o| o.0.own != one.own && o.0.a > one.a)
        };
        let shade = 1.0 - 0.52 * steps.iter().filter(covered).count() as f32 / steps.len() as f32;
        let shade = shade * (0.70 + 0.30 * smooth(0.05, 0.75, one.a));
        let rim = smooth(0.80, 0.98, one.b.abs()) * smooth(0.06, 0.01, fine);
        colour *= shade * (1.0 - 0.35 * rim);
        through *= 0.7 + 0.3 * shade;
        // Ridges run its whole length, joined by ribs you need a microscope for.
        let mut lean = vec2(
            0.10 + (d(16) - 0.5) * 0.22 - 0.16 * smooth(0.7, 1.0, one.a),
            one.b * 0.20 + (d(17) - 0.5) * 0.28,
        );
        let seen = smooth(0.0016, 0.0007, fine);
        if seen > 0.0 {
            let half = 0.066 * 0.5 * (q.length() / FULL) * 1.32;
            let x = one.b * half / 0.0021;
            let ridge = (x * std::f32::consts::TAU).cos();
            let slope = (x * std::f32::consts::TAU).sin();
            let rib = (one.a * LONG / 0.0016 + (x.floor() * 0.37).fract()) * std::f32::consts::TAU;
            let web = smooth(0.1, -0.6, ridge);
            lean.y += slope * 0.55 * seen;
            colour *= 1.0
                + seen
                    * (0.34 * ridge
                        - if dark { 0.0 } else { 0.20 } * web * (0.5 + 0.5 * rib.cos()));
        }
        // Lean is along the rows; turn it to the wing.
        let lean = way * lean.x + way.perp() * lean.y;
        Some(Speck {
            colour,
            through,
            rough,
            lean,
            film: vec2(film.x, film.y * (0.45 + 0.55 * shade)),
        })
    }

    fn monarch_dye(&self, wing: usize, at: Vec2, own: u64, under: bool) -> Dye {
        let b = &self.blades[wing];
        let d = |i: u64| dice(self.seed ^ i, own);
        let ragged = (d(11) - 0.5) * 0.16 + noise(vec3(at.x, at.y, 0.0) * 1.6, 8) * 0.10;
        let orange = b.orange.at(at) + ragged;
        let pale = b.pale.at(at) + ragged * 0.8;
        let far = smooth(4.0, 40.0, at.length());
        let cloud =
            noise(vec3(at.x, at.y, 7.0) * 0.35, 21) + 0.4 * noise(vec3(at.x, at.y, 2.0) * 1.7, 22);
        let gold = if wing == 0 {
            vec3(0.66, 0.118, 0.0035).lerp(vec3(0.66, 0.150, 0.006), far)
        } else {
            vec3(0.72, 0.215, 0.010).lerp(vec3(0.68, 0.165, 0.006), smooth(3.0, 22.0, at.length()))
        };
        let gold = if under {
            gold.lerp(vec3(0.80, 0.50, 0.17), if wing == 1 { 0.72 } else { 0.25 })
        } else {
            gold
        };
        let black = vec3(0.0105, 0.0085, 0.0080);
        let (mut colour, through, rough, dark);
        if pale < 0.0 && !(wing == 1 && orange < -0.4) {
            let cream = smooth(18.0, 32.0, at.x) * smooth(0.0, 14.0, at.y + 4.0);
            let white = vec3(0.86, 0.84, 0.80);
            colour = white.lerp(
                vec3(0.86, 0.62, 0.30),
                if wing == 0 && at.x < 38.0 && at.y > 4.0 {
                    cream
                } else {
                    0.0
                },
            );
            through = colour * 0.45;
            (rough, dark) = (0.55, false);
        } else if orange < 0.0 {
            // Towards the black the orange turns to burnt brown, scale by scale.
            let rim = smooth(-0.55, 0.0, orange);
            let burnt = vec3(0.24, 0.050, 0.008);
            colour = gold * (0.94 + 0.10 * cloud);
            colour = colour.lerp(burnt, rim * rim * (0.35 + 0.65 * d(12)));
            through = vec3(0.60, 0.115, 0.003).lerp(gold, 0.3) * (1.0 - 0.7 * rim * rim);
            (rough, dark) = (0.42, false);
        } else {
            colour = black.lerp(vec3(0.030, 0.018, 0.012), d(13) * d(13));
            if d(14) < 0.02 {
                colour = vec3(0.12, 0.09, 0.06);
            }
            through = vec3(0.018, 0.008, 0.004);
            (rough, dark) = (0.36, true);
        }
        (colour, through, rough, dark, Vec2::ZERO)
    }

    fn morpho_dye(&self, wing: usize, at: Vec2, own: u64, under: bool) -> Dye {
        let b = &self.blades[wing];
        let d = |i: u64| dice(self.seed ^ i, own);
        let cloud = noise(vec3(at.x, at.y, 7.0) * 0.35, 21);
        let edge = -b.edge.at(at);
        let vein = b.veins.at(at);
        let brown = vec3(0.0150, 0.0095, 0.0085) * (1.0 + 0.5 * cloud);
        let cream = vec3(0.62, 0.50, 0.36);
        if under {
            return self.morpho_under(wing, at, edge, vein, [d(11), d(12)]);
        }
        // The rims of the lobes carry pale fringes.
        let lobes = if wing == 0 {
            at.x > 42.0
        } else {
            at.x + 0.35 * at.y.abs() > 26.0
        };
        if lobes && edge < 0.28 && noise(vec3(at.x, at.y, 1.0) * 0.55, 31) > 0.30 {
            return (cream, cream * 0.4, 0.55, false, Vec2::ZERO);
        }
        if b.pale.at(at) + (d(11) - 0.5) * 0.9 < 0.0 {
            let white = vec3(0.66, 0.63, 0.68);
            return (white, white * 0.4, 0.55, false, Vec2::ZERO);
        }
        if b.red.at(at) + (d(11) - 0.5) * 0.5 < 0.0 {
            let red = vec3(0.42, 0.095, 0.022);
            return (red, red * 0.5, 0.5, false, Vec2::ZERO);
        }
        // Blue scales thin out over a millimetre or two, one by one.
        let depth = -b.orange.at(at);
        let wide = if wing == 1 && at.x < 12.0 { 4.5 } else { 1.7 };
        let chance = smooth(-0.55 * wide, 0.45 * wide, depth + 0.5 * cloud);
        let on_vein = smooth(0.27, 0.10, vein);
        if d(12) > chance || d(18) < on_vein * 0.93 || d(19) < 0.012 {
            // The front of the hind wing shines like mother of pearl.
            if wing == 1
                && at.y > -9.0
                && edge < 5.5
                && at.x > 7.0
                && at.y > -3.5 + 0.8 * cloud
                && at.x < 32.0
                && d(12) > 0.25
            {
                let pearl = vec3(0.27, 0.20, 0.27);
                return (pearl, pearl * 0.4, 0.40, false, vec2(440.0, 0.10));
            }
            return (brown, brown * 0.9, 0.42, true, Vec2::ZERO);
        }
        // Shelves on each ridge mirror blue; at the rim they stand closer.
        let deep = smooth(0.2, 4.5, depth);
        let peak = 470.0 + 26.0 * deep + 12.0 * (d(20) - 0.5) + 5.0 * cloud;
        let strong = (0.62 + 0.38 * deep) * (0.75 + 0.5 * d(21));
        let colour = vec3(0.004, 0.018, 0.075).lerp(vec3(0.005, 0.060, 0.160), deep);
        (
            colour,
            vec3(0.030, 0.018, 0.012),
            0.60,
            false,
            vec2(peak, strong),
        )
    }

    /// Brown, with ringed eyes and wavy lines along the rim.
    fn morpho_under(&self, wing: usize, at: Vec2, edge: f32, vein: f32, d: [f32; 2]) -> Dye {
        let brown = vec3(0.095, 0.045, 0.024);
        let grey = vec3(0.34, 0.29, 0.24);
        let ochre = vec3(0.36, 0.205, 0.052);
        let red = vec3(0.36, 0.090, 0.024);
        let black = vec3(0.010, 0.007, 0.006);
        let soft = (d[0] - 0.5) * 0.10;
        let mut colour = brown * (0.9 + 0.35 * noise(vec3(at.x, at.y, 4.0) * 0.12, 41));
        let wave = edge + 0.5 * smooth(1.2, 0.0, vein) + 0.35 * (d[1] - 0.5);
        for (from, to, dye) in [
            (0.0, 0.35, black),
            (1.0, 1.5, grey),
            (1.9, 3.0, red),
            (3.0, 3.4, black),
            (3.6, 4.4, grey),
        ] {
            if wave > from && wave < to {
                colour = dye;
            }
        }
        for e in EYES[wing] {
            let r = at.distance(vec2(e[0], e[1])) / e[2] + soft;
            for (rim, dye) in [
                (1.32, grey),
                (1.10, brown * 0.5),
                (1.00, ochre),
                (0.72, black),
                (0.42, red),
                (0.13, vec3(0.75, 0.75, 0.78)),
            ] {
                if r < rim {
                    colour = dye;
                }
            }
        }
        (colour, colour * 0.35, 0.50, false, Vec2::ZERO)
    }
}
