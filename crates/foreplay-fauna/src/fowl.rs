//! The chicken. Its outline standing, comb, wattles and tail are measured from
//! photographs of a cock seen square from the side (iNaturalist, CC0), and its
//! sizes by published ones of village cocks of two kilograms (chest 289 mm
//! round, 72 mm across the breast, shank 89 mm; PMC8304439). Nothing of the
//! pictures is in here but the measures.
//!
//! A cock is a small bird in a large coat. Its bare body is drawn first, as
//! heavy as a real one, and the coat stands round it: hackles from the neck
//! hang as a cape over the shoulders, those of the saddle over the wings, and
//! the tail is two walls of feathers that lean together like a roof, with the
//! long sickles outside. Comb, wattles and ear lobes are flaps of skin full of
//! blood, each with an outline of its own.

use crate::beak::{Bill, Lid, Trace, clouds, pebbles, slit, within};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::plumage::{Feather3, Loft, Slice};
use crate::seabird::{
    COVERT, Face, Hair, Hunt, Kind, Legs, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
    own, plume, vane,
};
use crate::shape::{Skin, nets, spots};
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner, level};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_motion::animal::air;

/// What only fowl have.
#[derive(Debug)]
pub struct Fowl {
    /// The body without its coat: the same spine, and how far it reaches up,
    /// down and to either side.
    pub bare: &'static [[f32; 5]],
    pub flaps: &'static [Flap],
    /// The make of the feathers there, by [`Spot::q`] and the place round the
    /// body, where they are not just small ones.
    pub cut: fn(f32, f32) -> Option<Cut>,
    /// The long feathers of the tail, from the inside out.
    pub train: &'static [Fan],
    /// How its feathers shine in colours: the peak in nanometres, how strongly.
    pub sheen: fn(Spot) -> Vec2,
    /// What of that is seen from afar, for a game that knows no such shine.
    pub glow: fn(Spot) -> Vec3,
    /// Length of the spur, and how high up the shank it sits, 0..1.
    pub spur: [f32; 2],
}

/// A flap of naked skin on the head, in the bill's own frame.
#[derive(Debug)]
pub struct Flap {
    /// Its outline from the side.
    pub rim: Trace,
    /// How far out its middle lies, by the height, and whether there is one on
    /// either side.
    pub out: Trace,
    pub pair: bool,
    /// Half its thickness, by how far a place is from the rim.
    pub thick: Trace,
    /// How coarse its grains are and how high they stand.
    pub grain: [f32; 2],
    /// Folds: how deep, and how far from one to the next.
    pub fold: [f32; 2],
    pub paint: fn(Vec3) -> Vec3,
}

/// The make of a hackle.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    pub long: f32,
    /// Half its width.
    pub half: f32,
    pub point: f32,
    pub loose: f32,
    /// How far it hangs down the side, in radians.
    pub fall: f32,
    /// How far its end stands off the coat, and how high it lies near its root.
    pub lift: f32,
    pub base: f32,
    /// How far its barbs run towards the tip for each millimetre outwards.
    pub comb: f32,
    /// How much its barbs cling into one plump pointed lock, that stands apart
    /// from the next, 0..1.
    pub lock: f32,
}

/// Short feathers that lie closed, as smooth as silk: head and neck of most
/// birds the size of a duck.
#[must_use]
pub fn silk(q: f32, r: f32) -> Option<Cut> {
    let long = level(&[[0.0, 2.4], [0.2, 3.6], [0.5, 6.0], [0.8, 11.0], [1.2, 20.0], [2.0, 28.0], [3.0, 34.0]], q);
    // Broad and round from the breast on.
    let broad = smooth(0.70, 1.05, q);
    (q < 0.98 || r.abs() > 1.45).then_some(Cut {
        comb: 1.0 + 3.0 * (1.0 - broad),
        lock: 0.0,
        long,
        half: 0.45 + 0.075 * long * (1.0 - broad) + 0.36 * long * broad,
        point: 0.55 * (1.0 - broad),
        loose: 0.40,
        fall: 0.0,
        lift: 0.35 + 0.03 * long,
        base: 0.2,
    })
}

/// What the paint takes the bristles of a beard for, and feathers that curl.
pub const BRISTLE: u8 = 40;
pub const CURL: u8 = 41;

/// Feathers of the tail between two of them, each a line of places on the
/// left: ahead, up and out.
#[derive(Debug)]
pub struct Fan {
    pub from: &'static [[f32; 3]],
    pub to: &'static [[f32; 3]],
    pub many: usize,
    pub half: [f32; 2],
    /// What the paint takes them for.
    pub kind: u8,
    /// Share of it that rounds off at the end.
    pub tip: f32,
    /// How far its vane leans in over the back, in radians.
    pub lean: [f32; 2],
    /// How far it opens to either side in the air, in radians; 0 for those
    /// that only trail.
    pub open: f32,
}

/// Rounds an outline off through its corners.
fn round(rim: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let n = rim.len();
    let at = |i: usize| Vec2::from(rim[i % n]);
    (0..n)
        .flat_map(|i| {
            let [a, b, c, d] = [at(i + n - 1), at(i), at(i + 1), at(i + 2)];
            (0..3).map(move |k| {
                let t = k as f32 / 3.0;
                let p = 0.5
                    * (2.0 * b
                        + (c - a) * t
                        + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
                        + (3.0 * b - a - 3.0 * c + d) * t * t * t);
                [p.x, p.y]
            })
        })
        .collect()
}

impl Flap {
    /// Its skin on the left, or the only one, in cells of that size.
    #[must_use]
    pub fn grow(&self, cell: f32) -> Skin {
        let rim = round(self.rim);
        let (mut low, mut high) = (Vec2::MAX, Vec2::MIN);
        for p in &rim {
            low = low.min(Vec2::from(*p));
            high = high.max(Vec2::from(*p));
        }
        let most = self.thick.iter().map(|t| t[1]).fold(0.0, f32::max) + 1.5;
        let outs = self.out.iter().map(|o| o[1]);
        let (near, far) = outs.fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)));
        let [size, bold] = self.grain;
        let [deep, wide] = self.fold;
        let field = |p: Vec3| {
            let q = vec2(p.z, p.y);
            let d = within(&rim, q);
            // It is never quite in one plane.
            let bend = 0.9 * spots(q * 0.055 + 3.0) + 0.35 * spots(q * 0.16);
            let x = p.x - level(self.out, q.y) - bend;
            let thick = level(self.thick, d);
            let run = spots(vec2(q.x * 0.10, q.y / wide + 0.5 * spots(q * 0.12)));
            let far = vec2((thick - d).max(0.0), x).length() - thick;
            if far.abs() > 2.0 {
                return far;
            }
            let side = 37.0 * x.signum();
            // Fine grains can only be told apart where the cells are finer.
            let bold = if cell < 0.6 * size { bold } else { 0.0 };
            far - bold * (warts(q + side, size) - 0.6) - deep * run
        };
        nets(
            vec3(near - most, low.y - 1.5, low.x - 1.5),
            vec3(far + most, high.y + 1.5, high.x + 1.5),
            cell,
            &field,
        )
    }
}

/// A long feather of the tail and the way it runs.
pub struct Long {
    pub feather: Feather3,
    pub way: Loft,
}

impl Kind {
    /// The body without its coat, for all that lies in it.
    #[must_use]
    pub fn flesh(&self) -> Loft {
        let coat = self.trunk(false);
        let Some(fowl) = self.fowl else {
            return coat;
        };
        coat.shrunk(self.stand.line, fowl.bare)
    }

    /// The spur of its left leg: places along it, each with its thickness.
    /// It grows out of the hind side of the shank, a little inwards, and
    /// turns up.
    #[must_use]
    pub fn spur(&self) -> Vec<(Vec3, f32)> {
        let Some([long, high]) = self.fowl.map(|f| f.spur).filter(|s| s[0] > 0.0) else {
            return Vec::new();
        };
        let Legs {
            hock, foot, thick, ..
        } = self.legs;
        let root = foot.lerp(hock, high);
        (0..=12)
            .map(|k| {
                let t = k as f32 / 12.0;
                let way = vec3(-0.42, -0.10 + 0.42 * t, -1.0) * long * t;
                let base = 1.0 + 0.5 * smooth(0.22, 0.0, t);
                let wide = 0.50 * thick * base * (1.0 - t).max(0.0).powf(0.75);
                (root + way + Vec3::NEG_Z * 0.35 * thick, wide.max(0.12))
            })
            .collect()
    }

    /// Comb, wattles, snood and what else hangs naked from its head.
    #[must_use]
    pub fn flaps(&self) -> &'static [Flap] {
        self.fowl.map_or(self.face.flaps, |fowl| fowl.flaps)
    }

    /// How far the part of the body next to a place, ahead and up, is
    /// elsewhere in the air than on the ground.
    fn carried(&self, at: Vec3) -> Vec3 {
        let far = |row: &[f32; 5]| (row[0] - at.y).hypot(row[1] - at.x);
        self.stand
            .line
            .iter()
            .zip(self.fly.line)
            .min_by(|a, b| far(a.0).total_cmp(&far(b.0)))
            .map_or(Vec3::ZERO, |(on, off)| vec3(0.0, off[0] - on[0], off[1] - on[1]))
    }

    /// The long feathers of its tail.
    #[must_use]
    pub fn train(&self, flying: bool) -> Vec<Long> {
        let fans = self.fowl.map_or(self.face.train, |fowl| fowl.train);
        if fans.is_empty() {
            return Vec::new();
        }
        // In the air the tail goes back in line with the body.
        let root = |flying: bool| {
            let shape = self.shape(flying);
            let end = shape.line[shape.line.len() - 3];
            vec3(0.0, end[0], end[1])
        };
        let (from, to) = (root(false), root(true));
        let turn = Quat::from_rotation_x(if flying { -0.45 } else { 0.0 });
        let mut all = Vec::new();
        for side in [1.0f32, -1.0] {
            for (row, fan) in fans.iter().enumerate() {
                for i in 0..fan.many {
                    let seed = 700 + 40 * row as u64 + i as u64 + if side > 0.0 { 0 } else { 1000 };
                    let odd = |k: u64| own(seed ^ k << 7) - 0.5;
                    let t = if fan.many > 1 {
                        i as f32 / (fan.many - 1) as f32 + 0.35 * odd(1) / fan.many as f32
                    } else {
                        0.0
                    };
                    let mix = |a: f32, b: f32| a + (b - a) * t;
                    let size = 1.0 + 0.13 * odd(2);
                    let base = Vec3::from(fan.from[0]).lerp(Vec3::from(fan.to[0]), t);
                    let half = mix(fan.half[0], fan.half[1]) * (1.0 + 0.12 * odd(3));
                    let n = fan.from.len();
                    let line: Vec<Slice> = (0..n)
                        .map(|k| {
                            let p = Vec3::from(fan.from[k]).lerp(Vec3::from(fan.to[k]), t);
                            let v = k as f32 / (n - 1) as f32;
                            let p = base + (p - base) * size;
                            let stray =
                                vec3(odd(4), odd(5), odd(6)) * vec3(20.0, 20.0, 26.0) * v * v * if fan.kind >= BRISTLE { 0.3 } else { 1.0 };
                            let at = vec3(
                                (p.z + stray.z).max(1.0) * side,
                                p.y + stray.y,
                                p.x + stray.x,
                            );
                            let at = if flying && fan.open > 0.0 {
                                // A flat fan behind the body, those of the top
                                // in the middle.
                                let (s, c) = (fan.open * (t + 0.04)).sin_cos();
                                let far = (p - base).length();
                                let bow = 0.0009 * far * far;
                                to + vec3(side * (3.0 + s * far), 9.0 - 6.0 * t - bow, -c * far)
                            } else if flying && fan.kind == BRISTLE {
                                // It goes along with the breast it hangs from.
                                at + self.carried(base)
                            } else if flying {
                                to + turn * (at - from)
                            } else {
                                at
                            };
                            Slice {
                                at,
                                up: 0.32 * half,
                                down: 0.32 * half,
                                wide: 2.4 * half,
                            }
                        })
                        .collect();
                    let lean = mix(fan.lean[0], fan.lean[1]) + 0.34 * odd(7);
                    let (s, c) = lean.sin_cos();
                    let run = (line[1].at - line[0].at).normalize();
                    let out = if flying && fan.open > 0.0 {
                        vec3(0.12 * side, 1.0, 0.0)
                    } else {
                        turn * vec3(side * c, s, 0.0)
                    };
                    let way = Loft::new(&line, (out - run * run.dot(out)).normalize());
                    let long = way.long() - 1.0;
                    let mut f = vane(long, half, 0.34);
                    f.half = [half, 0.86 * half];
                    f.tip = fan.tip;
                    f.shaft = 0.7 + 0.0028 * long;
                    f.slant = 1.25;
                    f.down = 0.10;
                    let mut feather = plume(Vec2::ZERO, fan.kind, f, [0.3, 0.3], seed);
                    feather.dome = 0.10;
                    all.push(Long { feather, way });
                }
            }
        }
        all
    }
}

// ------------------------------------------------------------------ the cock

const COMB: Trace = &[
    [11.2, 5.0],
    [13.0, 7.1],
    [14.0, 8.9],
    [13.1, 13.9],
    [13.4, 20.1],
    [12.4, 28.8],
    [11.2, 33.1],
    [10.3, 36.8],
    [8.9, 38.4],
    [7.4, 37.2],
    [6.2, 35.0],
    [5.6, 39.9],
    [4.0, 47.7],
    [2.2, 45.5],
    [1.2, 39.9],
    [-0.4, 37.7],
    [-1.2, 42.4],
    [-2.0, 52.3],
    [-3.3, 57.8],
    [-4.8, 56.0],
    [-5.0, 48.6],
    [-7.1, 41.4],
    [-8.3, 41.5],
    [-9.3, 48.6],
    [-10.9, 59.8],
    [-12.4, 66.6],
    [-13.9, 67.0],
    [-14.8, 64.7],
    [-14.4, 54.8],
    [-16.1, 45.9],
    [-17.6, 45.9],
    [-19.8, 52.9],
    [-23.6, 61.0],
    [-28.5, 66.0],
    [-30.4, 66.0],
    [-30.5, 64.5],
    [-27.5, 59.8],
    [-26.8, 53.6],
    [-29.8, 56.3],
    [-34.7, 62.2],
    [-37.2, 67.0],
    [-38.9, 67.5],
    [-39.7, 66.0],
    [-37.6, 61.0],
    [-35.0, 54.8],
    [-33.0, 50.1],
    [-38.4, 53.6],
    [-44.0, 55.8],
    [-48.4, 57.3],
    [-51.3, 59.4],
    [-52.7, 57.9],
    [-50.2, 54.2],
    [-49.2, 50.5],
    [-52.7, 50.3],
    [-56.4, 50.6],
    [-57.3, 47.4],
    [-57.4, 43.6],
    [-55.2, 40.5],
    [-53.9, 35.0],
    [-50.2, 31.5],
    [-48.4, 28.5],
    [-44.6, 25.3],
    [-37.2, 24.6],
    [-31.0, 24.9],
    [-24.8, 22.2],
    [-18.6, 17.8],
    [-12.4, 13.4],
    [-6.8, 7.9],
    [-1.2, 5.0],
    [5.0, 4.6],
];
const WATTLE: Trace = &[
    [-6.8, 0.2],
    [-3.1, 0.0],
    [-1.9, -2.9],
    [0.6, -8.4],
    [2.5, -14.6],
    [2.7, -23.3],
    [2.2, -30.8],
    [1.0, -37.0],
    [-2.5, -40.1],
    [-5.0, -42.3],
    [-8.7, -43.4],
    [-14.9, -43.9],
    [-19.2, -42.2],
    [-21.7, -36.3],
    [-23.6, -30.8],
    [-24.2, -22.1],
    [-23.6, -14.6],
    [-21.1, -9.9],
    [-16.1, -7.2],
    [-8.7, -6.0],
];
const LOBE: Trace = &[
    [-38.4, 4.2],
    [-34.7, 4.3],
    [-31.6, 1.5],
    [-27.9, -4.1],
    [-26.0, -10.3],
    [-25.7, -16.5],
    [-26.7, -19.6],
    [-28.8, -20.1],
    [-32.9, -17.4],
    [-36.6, -14.0],
    [-39.7, -10.3],
    [-41.8, -4.7],
    [-41.9, 0.2],
    [-40.7, 3.2],
];

const RED: Vec3 = Vec3::new(0.560, 0.022, 0.030);

/// Skin in grains that keep to no rows: large ones among small, worn smooth in
/// patches.
fn warts(q: Vec2, size: f32) -> f32 {
    let bent = q + size * vec2(spots(q * 0.55 / size), spots(q * 0.55 / size + 17.0));
    let small = pebbles(bent, 0.62 * size);
    let large = pebbles(bent + 5.0, 1.25 * size);
    let mix = smooth(-0.5, 0.6, spots(q * 0.23 / size + 41.0));
    let worn = smooth(-0.2, 0.9, clouds(q * 0.11 + 9.0));
    let high = small * (1.0 - mix) + large * mix;
    high + (0.6 - high) * 0.65 * worn
}

pub(crate) fn blood(q: Vec3) -> Vec3 {
    let side = vec2(q.z, q.y);
    let cloud = clouds(side * 0.09);
    // Thin ends get less blood, and look darker and bluer.
    let far = smooth(38.0, 68.0, q.y + 0.35 * (-q.z - 20.0).max(0.0));
    let c = RED.lerp(vec3(0.640, 0.050, 0.060), smooth(0.0, 0.8, cloud));
    c.lerp(vec3(0.170, 0.012, 0.036), 0.85 * far) * (1.0 + 0.10 * cloud)
}

pub(crate) fn lobe(q: Vec3) -> Vec3 {
    let run = spots(vec2(0.35 * q.z + 0.5 * q.y, 0.9 * q.y));
    vec3(0.610, 0.050, 0.065).lerp(vec3(0.660, 0.115, 0.125), smooth(-0.2, 1.0, run))
}

/// Where on it what grows.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    Crown,
    Hackle,
    Back,
    Saddle,
    Fluff,
    Breast,
}

fn part(q: f32, r: f32) -> Part {
    let r = r.abs();
    // The cape ends lower at the sides than in front.
    let cape = 1.22 - 0.26 * smooth(0.35, 1.2, r) - 0.32 * smooth(1.45, 2.4, r);
    if q < 0.20 {
        Part::Crown
    } else if q < cape {
        Part::Hackle
    } else if r < 1.45 && q > 2.78 && q < 3.6 {
        Part::Fluff
    } else if r < 1.55 && q > 1.80 + 0.22 * r + 0.07 * (9.0 * r).sin() && q <= 2.86 {
        Part::Saddle
    } else if r < 1.3 && q <= 2.1 {
        Part::Back
    } else {
        Part::Breast
    }
}

fn cut(q: f32, r: f32) -> Option<Cut> {
    let r = r.abs();
    let hackle = |long: f32| Cut {
        comb: 1.0,
        lock: 0.0,
        long,
        half: 1.2 + 0.024 * long,
        point: 0.9,
        loose: 0.55,
        fall: 0.0,
        lift: 1.5 + 0.055 * long,
        base: 0.3,
    };
    Some(match part(q, r) {
        Part::Hackle => {
            let front = smooth(1.9, 2.7, r);
            // Over the shoulder they leave the red of the wing bare.
            let side = smooth(0.35, 1.2, r);
            let long = level(
                &[
                    [0.2, 13.0],
                    [0.35, 46.0],
                    [0.55, 78.0],
                    [0.8, 98.0],
                    [1.0, 98.0],
                    [1.1, 82.0],
                    [1.22, 58.0],
                ],
                q,
            );
            Cut {
        comb: 1.0,
        lock: 0.0,
                fall: 0.85 * smooth(0.55, 1.1, q) * smooth(0.05, 0.7, r) * (1.0 - front),
                base: 0.3 + 13.0 * smooth(0.52, 0.76, q) * (1.0 - front) * side,
                lift: (1.5 + 0.055 * long) * smooth(0.10, 0.60, q),
                // Slender on the neck, where each is a ridge of its own.
                half: 0.9 + 0.019 * long,
                ..hackle(long * (1.0 - 0.42 * front.max(0.9 * side)))
            }
        }
        Part::Back => Cut {
        comb: 1.0,
        lock: 0.0,
            half: 3.4,
            fall: 0.7 * smooth(0.0, 0.6, r),
            ..hackle(62.0)
        },
        Part::Saddle => Cut {
        comb: 1.0,
        lock: 0.0,
            // Down over the wing and the thigh.
            fall: (1.46 + 0.22 * smooth(2.3, 2.8, q)) * smooth(0.0, 0.40, r),
            point: 0.65,
            lift: 6.0,
            base: 5.0,
            ..hackle(
                level(&[[1.8, 66.0], [2.1, 92.0], [2.4, 108.0], [2.86, 112.0]], q)
                    * (0.72 + 0.28 * smooth(0.2, 0.8, r)),
            )
        },
        Part::Fluff => Cut {
        comb: 1.0,
        lock: 0.0,
            long: 62.0,
            half: 11.0,
            point: 0.0,
            loose: 1.0,
            base: 0.3,
            fall: 0.6 * smooth(0.1, 0.8, r),
            lift: 9.0,
        },
        _ => return None,
    })
}

const BLACK: Vec3 = Vec3::new(0.0065, 0.0072, 0.0078);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.80 + 0.40 * s.own;
    let shaft = smooth(0.14, 0.03, s.v.abs());
    let edge = smooth(0.45, 0.95, s.v.abs());
    let red = vec3(0.165, 0.0165, 0.0065);
    match s.kind {
        TAIL => BLACK * tone,
        COVERT => {
            // A dark red shoulder, and below it the bar of blue black.
            let bar = smooth(1.62, 1.86, s.r + 0.16 * (s.own - 0.5));
            red.lerp(BLACK, bar) * tone * (1.0 + 0.35 * edge * (1.0 - bar))
        }
        TERTIAL => {
            // Bay on the outer vane, which is all that is seen of a shut wing.
            let bay = vec3(0.385, 0.105, 0.028) * (0.85 + 0.3 * s.own);
            let run = spots(vec2(3.0 * s.u + 31.0 * s.own, 7.0 * s.v));
            bay.lerp(BLACK, smooth(0.90, 0.97, s.u + 0.03 * run)) * (1.0 + 0.12 * run)
        }
        QUILL => BLACK.lerp(vec3(0.30, 0.085, 0.024), 0.8 * smooth(0.55, 0.95, -s.v)) * tone,
        ARM_QUILL => {
            BLACK.lerp(
                vec3(0.36, 0.10, 0.028),
                smooth(0.1, 0.5, s.v) * smooth(0.95, 0.85, s.u),
            ) * tone
        }
        HAND_QUILL => BLACK * 1.3 * tone,
        UPPER_COVERT => {
            let bar = smooth(0.42, 0.55, s.r);
            red.lerp(BLACK, bar) * tone
        }
        LINING => vec3(0.020, 0.016, 0.014) * tone,
        THIGH => vec3(0.0085, 0.0080, 0.0080) * tone,
        _ => {
            let run = spots(vec2(2.2 * s.u + 61.0 * s.own, 5.0 * s.v.abs() - 4.0 * s.u));
            let tone = tone * (1.0 + 0.16 * run);
            let rust = vec3(0.430, 0.045, 0.0035);
            let gold = vec3(0.740, 0.165, 0.012);
            let c = match part(s.q, s.r) {
                Part::Crown => vec3(0.470, 0.085, 0.010),
                Part::Hackle => {
                    // Red at the head, gold where the cape ends.
                    let low = smooth(0.55, 1.05, s.q + 0.25 * (s.own - 0.5));
                    let c = rust.lerp(
                        gold,
                        0.18 + 0.62 * low * smooth(0.3, 0.8, s.u) + 0.25 * edge,
                    );
                    // Dark along the shaft of the lowest.
                    let c = c.lerp(BLACK, shaft * (0.44 + 0.22 * low) * smooth(0.95, 0.70, s.u));
                    // Each its own shade, and barbs that catch the light one by one.
                    let c = c.lerp(rust * 0.6, 0.55 * smooth(0.5, 1.0, s.own));
                    c * (0.40 + 0.72 * smooth(0.25, 0.85, s.u)) * (1.0 + 0.22 * run)
                }
                Part::Back => red * 1.15,
                Part::Saddle => {
                    let c = vec3(0.480, 0.052, 0.0065).lerp(gold, 0.55 * edge * s.own + 0.15);
                    c * (1.0 - 0.45 * shaft)
                }
                Part::Fluff => {
                    // Pale at the root, smoky towards the end, each its own shade.
                    let smoke = vec3(0.034, 0.031, 0.034).lerp(vec3(0.120, 0.112, 0.122), s.own * s.own);
                    vec3(0.300, 0.285, 0.290).lerp(smoke, smooth(0.10, 0.75, s.u + 0.12 * run))
                },
                Part::Breast => BLACK,
            };
            c * tone
        }
    }
}

fn sheen(s: Spot) -> Vec2 {
    let on = 0.55 + 0.9 * s.own;
    match s.kind {
        // Green, towards purple at the rim.
        TAIL => vec2(530.0 - 22.0 * s.own, 0.034 * on),
        COVERT if s.r > 1.75 => vec2(488.0, 0.034 * on),
        UPPER_COVERT if s.r > 0.5 => vec2(478.0, 0.045 * on),
        crate::seabird::DOWNY | crate::seabird::MANTLE if part(s.q, s.r) == Part::Breast => {
            vec2(505.0, 0.014 * on)
        }
        _ => Vec2::ZERO,
    }
}

fn glow(s: Spot) -> Vec3 {
    match s.kind {
        TAIL => vec3(0.001, 0.012, 0.0085) * (0.5 + s.own),
        COVERT if s.r > 1.75 => vec3(0.001, 0.005, 0.010) * (0.5 + s.own),
        _ => Vec3::ZERO,
    }
}

/// Fine bristles in the red face, and the tuft over the hole of the ear.
pub(crate) fn hair(q: Vec3) -> Hair {
    let side = vec2(q.z, q.y);
    let ear = smooth(
        1.15,
        0.75,
        ((side - vec2(-36.3, 8.6)) / vec2(5.6, 4.2)).length(),
    );
    let lash = smooth(-25.0, -8.0, q.z) * smooth(8.0, 2.0, q.y);
    Hair {
        many: 0.10 + 0.28 * lash + 5.0 * ear,
        long: 2.4 + 3.6 * ear,
        way: vec2(-0.85, -0.35).lerp(vec2(-0.95, -0.25), ear).normalize(),
        stand: 0.16 + 0.12 * ear,
        colour: vec3(0.30, 0.075, 0.020).lerp(vec3(0.42, 0.29, 0.165), ear),
    }
}

const HOLE: [[f32; 2]; 2] = [[6.0, 4.7], [0.8, 7.4]];

/// Horn: dark on the ridge, pale along the mouth.
pub(crate) fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let cloud = clouds(vec2(q.z, q.y) * 0.35);
    let pale = vec3(0.520, 0.385, 0.215);
    let dark = vec3(0.070, 0.058, 0.050);
    let top = if upper {
        smooth(0.10, 0.50, h + 0.16 * cloud) * smooth(-4.0, 5.0, q.z)
    } else {
        0.25 * smooth(4.0, 14.0, q.z)
    };
    let hole = slit(q, HOLE[0], HOLE[1], [0.8, 0.9]);
    pale.lerp(dark, 0.86 * top) * (1.0 + 0.12 * cloud) * (1.0 - 0.95 * hole)
}

pub(crate) fn carve(q: Vec3, h: f32, _upper: bool) -> f32 {
    0.8 * slit(q, HOLE[0], HOLE[1], [0.8, 0.9]) + 0.10 * smooth(0.10, 0.0, h)
}

pub(crate) fn skin(q: Vec3) -> (Vec3, f32) {
    let side = vec2(q.z, q.y);
    let cloud = clouds(side * 0.16);
    let grain = warts(side, 0.75);
    let fine = spots(side * 1.7);
    // Creases run back from the corner of the mouth and round the eye.
    let eye = (side - vec2(-20.2, 12.0)).length();
    let ring = (eye * 2.4 + 1.2 * cloud).sin() * smooth(10.0, 6.0, eye);
    let hole = slit(q, HOLE[0], HOLE[1], [0.7, 0.8]);
    let c = vec3(0.530, 0.024, 0.027).lerp(vec3(0.620, 0.070, 0.068), smooth(-0.1, 0.8, cloud));
    // Paler towards the horn.
    let c = c.lerp(vec3(0.50, 0.190, 0.110), 0.7 * smooth(-4.0, 1.0, q.z));
    (
        c * (0.86 + 0.18 * grain) * (1.0 - 0.95 * hole),
        0.16 * grain + 0.10 * fine + 0.10 * ring - 0.6 * hole,
    )
}

static ARM: Arm = Arm {
    shoulder: vec3(38.0, -6.0, -168.0),
    front: &[
        [-16.0, 22.0],
        [14.0, 6.0],
        [54.0, 0.7],
        [108.0, -2.9],
        [151.0, -9.4],
        [180.0, -11.5],
        [207.0, -5.0],
    ],
    thick: &[
        [-16.0, 17.0],
        [32.0, 13.0],
        [79.0, 9.0],
        [151.0, 5.0],
        [207.0, 1.6],
    ],
    chord: 92.0,
    elbow: 76.0,
    wrist: 151.0,
    tips: 207.0,
    size: 0.85,
};

static ROOSTER: Fowl = Fowl {
    bare: &[
        [0.8, -15.0, 19.5, 9.5, 14.2],
        [0.4, -22.0, 27.0, 12.0, 16.4],
        [-0.6, -29.0, 28.6, 16.5, 17.2],
        [-3.5, -37.5, 24.0, 21.0, 16.0],
        [-12.0, -46.0, 17.0, 17.5, 14.5],
        [-25.0, -54.0, 14.0, 16.0, 13.5],
        [-45.6, -64.3, 14.0, 16.0, 13.5],
        [-79.7, -86.8, 16.0, 19.0, 16.5],
        [-115.5, -120.3, 23.0, 32.0, 25.0],
        [-142.5, -156.2, 34.0, 48.0, 37.0],
        [-161.0, -191.0, 41.0, 56.0, 44.0],
        [-173.0, -247.0, 42.0, 58.0, 45.0],
        [-174.0, -300.0, 39.0, 48.0, 40.0],
        [-165.0, -345.0, 32.0, 32.0, 28.0],
        [-150.0, -378.0, 20.0, 18.0, 18.0],
        [-132.0, -402.0, 10.0, 9.0, 12.0],
        [-118.0, -420.0, 4.0, 4.0, 5.0],
    ],
    flaps: &[
        Flap {
            rim: COMB,
            out: &[[0.0, 0.0], [70.0, 0.0]],
            pair: false,
            thick: &[[0.0, 1.15], [2.0, 1.5], [14.0, 2.6], [24.0, 3.6]],
            grain: [1.30, 0.32],
            fold: [0.12, 9.0],
            paint: blood,
        },
        Flap {
            rim: WATTLE,
            out: &[
                [-44.0, 9.5],
                [-30.0, 11.0],
                [-14.0, 9.5],
                [-5.0, 7.0],
                [2.0, 5.6],
            ],
            pair: true,
            thick: &[[0.0, 1.2], [3.0, 1.5], [12.0, 1.9]],
            grain: [1.35, 0.22],
            fold: [0.38, 3.2],
            paint: blood,
        },
        Flap {
            rim: LOBE,
            out: &[[-20.0, 18.5], [-10.0, 19.0], [4.0, 15.6]],
            pair: true,
            thick: &[[0.0, 1.0], [2.0, 1.6], [8.0, 2.3]],
            grain: [2.2, 0.05],
            fold: [0.22, 2.0],
            paint: lobe,
        },
    ],
    cut,
    train: &[
        // The main feathers, a fan on edge.
        Fan {
            from: &[
                [-352.0, -62.0, 5.0],
                [-358.0, -18.0, 7.0],
                [-374.0, 32.0, 8.0],
                [-400.0, 72.0, 8.0],
                [-434.0, 97.0, 8.0],
                [-472.0, 106.0, 9.0],
                [-512.0, 92.0, 10.0],
            ],
            to: &[
                [-358.0, -84.0, 9.0],
                [-388.0, -60.0, 14.0],
                [-424.0, -36.0, 18.0],
                [-462.0, -24.0, 21.0],
                [-502.0, -26.0, 24.0],
                [-538.0, -44.0, 26.0],
                [-564.0, -78.0, 28.0],
            ],
            many: 7,
            half: [21.0, 18.0],
            kind: TAIL,
            tip: 0.20,
            lean: [0.10, 0.45],
            open: 0.75,
        },
        // The great sickle.
        Fan {
            from: &[
                [-350.0, -52.0, 10.0],
                [-372.0, -8.0, 14.0],
                [-405.0, 14.0, 17.0],
                [-450.0, 15.0, 20.0],
                [-505.0, -20.0, 24.0],
                [-551.0, -85.0, 27.0],
                [-579.0, -155.0, 28.0],
                [-578.0, -205.0, 28.0],
            ],
            to: &[
                [-350.0, -52.0, 10.0],
                [-372.0, -8.0, 14.0],
                [-405.0, 14.0, 17.0],
                [-450.0, 15.0, 20.0],
                [-505.0, -20.0, 24.0],
                [-551.0, -85.0, 27.0],
                [-579.0, -155.0, 28.0],
                [-578.0, -205.0, 28.0],
            ],
            many: 1,
            half: [16.0, 16.0],
            kind: TAIL,
            tip: 0.60,
            lean: [0.25, 0.25],
            open: 0.0,
        },
        // The small ones, one inside the other.
        Fan {
            from: &[
                [-352.0, -58.0, 13.0],
                [-374.0, -28.0, 18.0],
                [-404.0, -8.0, 22.0],
                [-438.0, -8.0, 26.0],
                [-466.0, -34.0, 30.0],
                [-484.0, -82.0, 33.0],
                [-492.0, -136.0, 34.0],
                [-486.0, -186.0, 34.0],
            ],
            to: &[
                [-354.0, -92.0, 24.0],
                [-368.0, -80.0, 29.0],
                [-386.0, -78.0, 33.0],
                [-402.0, -90.0, 36.0],
                [-413.0, -112.0, 38.0],
                [-420.0, -138.0, 39.0],
                [-423.0, -166.0, 39.0],
                [-419.0, -192.0, 38.0],
            ],
            many: 9,
            half: [15.0, 12.0],
            kind: TAIL,
            tip: 0.50,
            lean: [0.30, 0.45],
            open: 0.0,
        },
        Fan {
            from: &[
                [-350.0, -88.0, 27.0],
                [-364.0, -82.0, 32.0],
                [-380.0, -84.0, 36.0],
                [-393.0, -98.0, 39.0],
                [-402.0, -120.0, 41.0],
                [-407.0, -146.0, 42.0],
                [-406.0, -174.0, 41.0],
            ],
            to: &[
                [-346.0, -118.0, 32.0],
                [-354.0, -114.0, 38.0],
                [-364.0, -118.0, 42.0],
                [-373.0, -132.0, 45.0],
                [-379.0, -152.0, 46.0],
                [-381.0, -176.0, 45.0],
                [-378.0, -200.0, 43.0],
            ],
            many: 7,
            half: [11.0, 9.5],
            kind: TAIL,
            tip: 0.50,
            lean: [0.35, 0.40],
            open: 0.0,
        },
    ],
    sheen,
    glow,
    spur: [27.0, 0.27],
};

pub static COCK: Kind = Kind {
    name: "rooster",
    who: foreplay_eyes::AnimalEye::Chicken,
    stand: Shape {
        line: &[
            [0.8, -15.0, 19.5, 9.5, 14.2],
            [0.4, -22.0, 27.0, 12.0, 16.4],
            [-0.6, -29.0, 28.6, 17.5, 17.2],
            [-3.5, -37.5, 26.5, 26.0, 18.0],
            [-12.0, -46.0, 26.0, 30.0, 22.0],
            [-25.0, -54.0, 31.0, 35.0, 27.0],
            [-45.6, -64.3, 39.0, 43.0, 33.5],
            [-79.7, -86.8, 58.0, 61.0, 45.0],
            [-115.5, -120.3, 73.0, 75.0, 57.0],
            [-142.5, -156.2, 83.0, 83.0, 66.0],
            [-161.0, -191.0, 87.0, 88.0, 71.0],
            [-173.0, -247.0, 87.0, 88.0, 73.0],
            [-174.0, -300.0, 84.0, 74.0, 66.0],
            [-165.0, -345.0, 76.0, 54.0, 54.0],
            [-150.0, -378.0, 58.0, 36.0, 38.0],
            [-132.0, -402.0, 34.0, 26.0, 22.0],
            [-118.0, -420.0, 10.0, 10.0, 10.0],
        ],
        marks: [215.0, 360.0, 415.0],
        bow: 0.0,
    },
    fly: Shape {
        line: &[
            [8.0, -20.0, 19.0, 18.0, 14.5],
            [5.0, -32.0, 20.0, 21.0, 16.0],
            [0.0, -46.0, 22.0, 24.0, 19.0],
            [-10.0, -72.0, 28.0, 32.0, 25.0],
            [-24.0, -106.0, 42.0, 48.0, 38.0],
            [-38.0, -146.0, 58.0, 66.0, 54.0],
            [-46.0, -190.0, 66.0, 76.0, 63.0],
            [-50.0, -245.0, 66.0, 76.0, 64.0],
            [-50.0, -296.0, 58.0, 64.0, 56.0],
            [-46.0, -338.0, 44.0, 46.0, 44.0],
            [-40.0, -370.0, 28.0, 28.0, 32.0],
            [-34.0, -394.0, 14.0, 14.0, 20.0],
            [-30.0, -412.0, 5.0, 5.0, 10.0],
        ],
        marks: [130.0, 330.0, 385.0],
        bow: 0.05,
    },
    bill: Bill {
        ridge: &[
            [-10.0, 12.6],
            [-6.0, 10.8],
            [0.0, 8.9],
            [5.0, 7.5],
            [11.2, 5.4],
            [14.9, 2.7],
            [17.0, -1.6],
            [18.2, -5.0],
            [18.5, -7.9],
        ],
        mouth: &[
            [-10.0, 0.9],
            [-5.0, 2.0],
            [0.0, 1.5],
            [5.0, 0.0],
            [12.4, -2.9],
            [16.5, -5.6],
            [18.3, -7.9],
        ],
        lip: &[
            [-10.0, 0.7],
            [-5.0, 1.8],
            [0.0, 1.2],
            [5.0, -0.3],
            [12.4, -3.1],
            [16.0, -5.4],
        ],
        under: &[
            [-10.0, -9.0],
            [-5.0, -6.2],
            [0.0, -4.4],
            [5.0, -4.0],
            [12.4, -5.2],
            [16.0, -6.4],
        ],
        gape: &[[-12.6, 0.2], [-10.0, 0.9], [-5.0, 2.0], [0.0, 1.5]],
        bare: &[
            [3.0, 8.0],
            [-2.0, 9.6],
            [-6.2, 11.0],
            [-12.4, 15.9],
            [-19.8, 18.4],
            [-27.3, 17.6],
            [-32.0, 15.2],
            [-38.0, 13.4],
            [-42.5, 9.0],
            [-42.5, 1.0],
            [-41.0, -9.0],
            [-34.0, -16.5],
            [-27.0, -18.0],
            [-18.0, -16.0],
            [-9.0, -11.0],
            [0.0, -6.0],
            [3.0, -4.6],
        ],
        root: &[
            [-6.0, -2.0],
            [0.0, -6.5],
            [2.7, -5.5],
            [4.4, 3.0],
            [5.4, 8.5],
            [6.6, 13.5],
            [20.0, 17.0],
        ],
        wide: &[
            [-10.0, 12.0],
            [-5.0, 9.8],
            [0.0, 7.6],
            [5.0, 6.3],
            [11.0, 4.6],
            [16.0, 2.6],
            [18.5, 0.9],
        ],
        eye: vec2(12.0, -20.2),
        jaw: 14.0,
        horn,
        cut: carve,
        skin,
        clear: 0.22,
        wear: 0.25,
    },
    ball: 8.3,
    open: 4.55,
    iris: vec3(0.560, 0.048, 0.001),
    pupil: 0.41,
    fleck: (vec3(0.430, 0.060, 0.006), 0.35),
    lid: Lid {
        ring: vec3(0.300, 0.050, 0.036),
        bead: vec3(0.430, 0.090, 0.070),
        beads: 64.0,
        bold: 0.22,
        fat: 0.26,
        corners: [0.10, 0.08],
        shade: 0.04,
        almond: [0.0, 1.0],
    },
    plumes: &[
        [0.0, 5.0],
        [0.2, 11.0],
        [0.5, 26.0],
        [1.0, 40.0],
        [1.5, 46.0],
        [2.2, 50.0],
        [3.0, 48.0],
        [4.0, 40.0],
    ],
    slim: 0.32,
    bare: |_, _| -1.0,
    brow: 0.55,
    throat: 0.35,
    sleek: 0.6,
    crest: [0.0, 0.01, 0.0],
    shut: Shut {
        bend: 188.0,
        long: 250.0,
        top: &[[0.0, 1.00], [0.3, 0.92], [0.6, 1.15], [1.0, 1.95]],
        low: &[[0.0, 1.95], [0.25, 2.25], [0.6, 2.42], [1.0, 2.50]],
        hand: 176.0,
        arm: 158.0,
        lance: 0.9,
        small: 0.72,
        droop: 0.0,
    },
    arm: &ARM,
    reach: &[
        [-16.0, 96.0],
        [76.0, 92.0],
        [151.0, 78.0],
        [180.0, 60.0],
        [207.0, 42.0],
    ],
    hand: &[
        128.0, 134.0, 142.0, 150.0, 158.0, 162.0, 160.0, 150.0, 132.0, 104.0,
    ],
    arms: (15, [124.0, 118.0]),
    fingers: 0.25,
    tail: Tail {
        pairs: 0,
        long: [150.0, 140.0],
        half: 18.0,
        fan: 0.2,
        rest: 0.1,
    },
    legs: Legs {
        hip: vec3(32.0, -232.0, -212.0),
        hock: vec3(29.0, -346.0, -262.0),
        foot: vec3(31.0, -433.0, -236.0),
        thick: 6.2,
        toe: 53.0,
        make: &Foot {
            toes: &[
                Toe {
                    turn: -2.85,
                    long: 0.42,
                    fat: 0.92,
                    bones: &[0.62, 0.38],
                    web: 0.0,
                },
                Toe {
                    turn: -0.62,
                    long: 0.70,
                    fat: 1.10,
                    bones: &[0.40, 0.32, 0.28],
                    web: 0.0,
                },
                Toe {
                    turn: 0.0,
                    long: 1.0,
                    fat: 1.18,
                    bones: &[0.32, 0.26, 0.22, 0.20],
                    web: 0.0,
                },
                Toe {
                    turn: 0.60,
                    long: 0.76,
                    fat: 1.05,
                    bones: &[0.28, 0.22, 0.20, 0.30],
                    web: 0.0,
                },
            ],
            middle: 2,
            free: 0.0,
            cut: 0.0,
            plates: true,
            deep: 1.18,
            claw: 1.9,
            comb: false,
            grip: 0.10,
            plate: vec3(0.170, 0.158, 0.132),
            grain: vec3(0.130, 0.118, 0.098),
            line: vec3(0.085, 0.070, 0.058),
            worn: vec3(0.400, 0.360, 0.300),
            web: vec3(0.200, 0.170, 0.150),
            vein: vec3(0.160, 0.120, 0.100),
            sole: vec3(0.360, 0.270, 0.170),
            joint: vec3(0.200, 0.180, 0.160),
            horn: [vec3(0.330, 0.270, 0.200), vec3(0.120, 0.095, 0.075)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 330.0,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 8.0,
        way: &air::CROW,
        span: 0.694,
        tip: [0.083, 0.190],
        busy: true,
        waves: 0.0,
        bow: 0.0,
        gaze: 1.0,
    },
    hunt: Hunt::Snatch,
    draft: 0.0,
    face: Face {
        deep: 0.86,
        sheen: 0.6,
        mould: &[[1.0, -9.0, 1.2, 6.0], [9.0, -7.0, 0.8, 6.0]],
        hair: Some(hair),
        ..Face::PLAIN
    },
    flipper: None,
    fowl: Some(&ROOSTER),
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    /// Weight of the trunk, and how far it is round the chest, without the
    /// feathers.
    fn bare(kind: &Kind) -> (f32, f32) {
        let bare = kind.flesh();
        let ring = |a: f32| (0..64).map(|k| bare.at(a, k as f32 / 64.0 * TAU)).collect::<Vec<_>>();
        let area = |a: f32| {
            let p = ring(a);
            (0..64).map(|k| p[k].cross(p[(k + 1) % 64])).sum::<Vec3>().length() * 0.5
        };
        let round = |a: f32| {
            let p = ring(a);
            (0..64).map(|k| p[k].distance(p[(k + 1) % 64])).sum::<f32>()
        };
        let all = 0..bare.long() as usize;
        let trunk = all.clone().map(|a| area(a as f32)).sum::<f32>() * 1.0e-6;
        (trunk, all.map(|a| round(a as f32)).fold(0.0, f32::max))
    }

    /// The measured ones weigh 2.07 and 1.6 kg and are 289 and 255 mm round
    /// the chest. How much of the weight is legs and wings, which stand out of
    /// this skin, is an estimate: about a fifth.
    #[test]
    fn they_are_as_heavy_as_real_ones_without_their_coat() {
        for (kind, heavy, wide) in [(&COCK, 2.07, 289.0), (&crate::hen::HEN, 1.6, 255.0)] {
            let (trunk, most) = bare(kind);
            println!("kg {}: {trunk}, {most} mm", kind.name);
            assert!((0.75..0.95).contains(&(trunk / heavy)), "{}: {trunk} kg", kind.name);
            assert!((most / wide - 1.0).abs() < 0.08, "{}: {most} mm", kind.name);
        }
    }
}
