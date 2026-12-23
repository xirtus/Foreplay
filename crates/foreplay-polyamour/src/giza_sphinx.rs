// SPDX-License-Identifier: MPL-2.0
//! The Great Sphinx, carved from its three beds of rock (`foreplay-polyamour::giza_sphinx`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A lion with a king's head, looking east (+X), cut from the living rock. Metres from the middle
//! of its length at the level of the floor.
//!
//! **Measured** (M. Lehner's survey, as given in his 1991 thesis and on Wikipedia): 72.55 long,
//! 20.22 high, the back at 12.38, 19.10 across the haunches, 18.50 across the elbows, 12.70 across
//! the chest, the waist 10.0 at the foot. The rock lies in three members, which dip a few degrees
//! to the south-east: hard Member I under the feet, Member II of soft and hard beds by turns (the
//! deep grooves in the body), and the good stone of Member III, of which the head is made.
//!
//! **Known, not measured here:** the royal headcloth, the tail round the right haunch, the lost nose,
//! the stone skin of ancient and modern repairs round the paws and flanks, the crack across the
//! waist, the granite stela that Thutmose IV set up between the paws.
//!
//! **Guessed:** the face as it was when new (nobody drew it), the exact curves of the body, the
//! depth of each bed's groove, the royal cobra's shape. No beard: its fragments are later work.
//! Traces of red, yellow and blue paint were found; the stone is left bare here.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::PieceLod;
use crate::classical::check_size;
use crate::giza_carve::chunk;
use crate::giza_pyramid::{Age, Detail, kind, v2};
use crate::landmark_set::{Landmark, built};
use crate::mesh::TriangulatedMesh;
use crate::pathtracer::SahBvh;
use crate::take_apart::lumps;
use crate::winding::WindingTree;
use bevy_math::{DVec2, DVec3, Vec3};
use rayon::prelude::*;

/// Size and state of the Sphinx.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphinxSpec {
    /// From the paws to the rump.
    pub length: f64,
    pub age: Age,
    pub detail: Detail,
    /// Seed of the person who sat for the face.
    pub face: u64,
}

impl Default for SphinxSpec {
    fn default() -> Self {
        Self {
            length: LENGTH,
            age: Age::New,
            detail: Detail::Near,
            face: 2558,
        }
    }
}

impl SphinxSpec {
    #[must_use]
    pub fn today() -> Self {
        Self {
            age: Age::Today,
            ..Self::default()
        }
    }
}

const LENGTH: f64 = 72.55;
const HALF: f64 = LENGTH * 0.5;

/// The beds of Members I and II at the middle of the body: the top of each and how far the weather
/// has eaten into it by now. Soft beds are deep, hard ones stand out as ledges.
pub const BEDS: [[f64; 2]; 15] = [
    [3.7, 0.20],
    [4.4, 0.72],
    [5.1, 0.28],
    [5.8, 0.86],
    [6.6, 0.22],
    [7.2, 0.78],
    [8.1, 0.18],
    [8.7, 0.62],
    [9.6, 0.14],
    [10.1, 0.48],
    [11.0, 0.12],
    [11.4, 0.38],
    [12.3, 0.10],
    [13.0, 0.42],
    [14.2, 0.50],
];

/// Height of a point in the beds, which sink towards the south-east.
#[must_use]
pub fn bed_height(p: DVec3) -> f64 {
    p.y + 0.040 * p.x + 0.025 * p.z
}

/// How deep the rock is worn at a height in the beds.
#[must_use]
pub fn bed_wear(y: f64) -> f64 {
    // Member III lies on top of the last of them
    let above = |i: usize| BEDS.get(i).map_or(0.05, |b| b[1]);
    // a ledge rounds over into the groove above it
    BEDS.iter()
        .enumerate()
        .find(|(_, b)| y < b[0] + 0.16)
        .map_or(0.05, |(i, b)| {
            b[1] + (above(i + 1) - b[1]) * ease(b[0] - 0.16, b[0] + 0.16, y)
        })
}

fn ease(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth union and cut.
fn join(a: f64, b: f64, k: f64) -> f64 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}
fn meet(a: f64, b: f64, k: f64) -> f64 {
    -join(-a, -b, k)
}

fn noise(p: DVec3) -> f64 {
    let i = p.floor();
    let t = p - i;
    let s = t * t * (DVec3::splat(3.0) - t * 2.0);
    let h = |x: f64, y: f64, z: f64| {
        let mut h = ((i.x + x) as i64 as u32).wrapping_mul(0x8da6_b343)
            ^ ((i.y + y) as i64 as u32).wrapping_mul(0xd816_3841)
            ^ ((i.z + z) as i64 as u32).wrapping_mul(0xcb1a_b31f);
        h ^= h >> 13;
        h = h.wrapping_mul(0x5bd1_e995);
        f64::from((h ^ h >> 15) & 0xffff) / 65535.0
    };
    let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let row = |y: f64, z: f64| mix(h(0.0, y, z), h(1.0, y, z), s.x);
    mix(
        mix(row(0.0, 0.0), row(1.0, 0.0), s.y),
        mix(row(0.0, 1.0), row(1.0, 1.0), s.y),
        s.z,
    )
}

fn curve(table: &[[f64; 2]], x: f64) -> f64 {
    let i = table.partition_point(|k| k[0] <= x);
    if i == 0 {
        return table[0][1];
    }
    if i == table.len() {
        return table[i - 1][1];
    }
    let (a, b) = (table[i - 1], table[i]);
    a[1] + (b[1] - a[1]) * ease(a[0], b[0], x)
}

fn ball(p: DVec3, c: DVec3, r: DVec3) -> f64 {
    let q = (p - c) / r;
    let l = q.length();
    // never more than the true distance
    (l - 1.0)
        * r.min_element().min(if l > 1e-6 {
            (p - c).length() / l
        } else {
            f64::MAX
        })
}

fn slab(p: DVec3, c: DVec3, half: DVec3, round: f64) -> f64 {
    let q = (p - c).abs() - half + round;
    q.max(DVec3::ZERO).length() + q.max_element().min(0.0) - round
}

fn rope(p: DVec3, path: &[DVec3], r: f64) -> f64 {
    path.windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            let t = ((p - w[0]).dot(d) / d.length_squared()).clamp(0.0, 1.0);
            (p - w[0] - d * t).length()
        })
        .fold(f64::MAX, f64::min)
        - r
}

/// The head of one of our people as a field on a grid, in the size of a person.
struct Head {
    lo: DVec3,
    n: [usize; 3],
    d: Vec<f32>,
    chin: f64,
    crown: f64,
    /// Front of the lips and the middle of the skull.
    front: f64,
}

const GRID: f64 = 0.002;

impl Head {
    fn sit(seed: u64) -> Result<Self, String> {
        use foreplay_people::{FaceMuscles, Person, PersonRecipe, PoseSpec};
        let mut who = Person::new(&PersonRecipe {
            body_fat: 0.24,
            face_variety: 0.5,
            ..PersonRecipe::man(seed, 1.74, 80.0)
        })
        .map_err(|e| format!("{e:?}"))?;
        who.set_face(&FaceMuscles::default());
        let posed = who.pose(&PoseSpec::rest()).map_err(|e| format!("{e:?}"))?;
        let mesh = who.mesh(&posed);
        let p3 = |v: &[f32; 3]| DVec3::from(v.map(f64::from));
        let all = || mesh.positions.iter().map(p3);
        let (low, high) = all().fold((f64::MAX, f64::MIN), |a, v| (a.0.min(v.y), a.1.max(v.y)));
        let neck = low + (high - low) * 0.80;
        let mut t = TriangulatedMesh::default();
        for c in mesh.indices.chunks_exact(3) {
            let q = [0, 1, 2].map(|k| p3(&mesh.positions[c[k] as usize]));
            if q.iter().all(|v| v.y > neck && v.x.abs() < 0.2) {
                for v in q {
                    t.indices.push(t.positions.len() as u32);
                    t.positions.push(v.as_vec3());
                }
            }
        }
        let face = || all().filter(|v| v.x.abs() < 0.012 && v.y > neck);
        let mid = (high - low) * 0.93 + low;
        // the lips and the brow stand foremost under the nose
        let front = face()
            .filter(|v| (v.y - (mid - 0.045)).abs() < 0.03)
            .map(|v| v.z)
            .fold(f64::MIN, f64::max);
        let chin = face()
            .filter(|v| v.z > front - 0.032)
            .map(|v| v.y)
            .fold(f64::MAX, f64::min);
        let (lo, hi) = (
            DVec3::new(-0.115, chin - 0.06, front - 0.235),
            DVec3::new(0.115, high + 0.03, front + 0.045),
        );
        let n = ((hi - lo) / GRID).ceil().to_array().map(|x| x as usize + 1);
        let bvh = SahBvh::build(&t);
        let tree = WindingTree::new(&bvh);
        let d = (0..n[2])
            .into_par_iter()
            .flat_map_iter(|k| {
                let (bvh, tree) = (&bvh, &tree);
                (0..n[1]).flat_map(move |j| {
                    (0..n[0]).map(move |i| {
                        let p: Vec3 =
                            (lo + DVec3::new(i as f64, j as f64, k as f64) * GRID).as_vec3();
                        let near = bvh.closest_point(p, 0.02).map_or(0.02, |h| h.distance);
                        if tree.winding(p) > 0.5 { -near } else { near }
                    })
                })
            })
            .collect();
        Ok(Self {
            lo,
            n,
            d,
            chin,
            crown: high,
            front,
        })
    }

    fn at(&self, p: DVec3) -> f64 {
        let q = (p - self.lo) / GRID;
        let top = DVec3::new(self.n[0] as f64, self.n[1] as f64, self.n[2] as f64) - 1.001;
        let c = q.clamp(DVec3::ZERO, top);
        let out = (q - c).length() * GRID;
        let i = c.floor();
        let t = c - i;
        let g = |x: usize, y: usize, z: usize| {
            let k =
                ((i.z as usize + z) * self.n[1] + i.y as usize + y) * self.n[0] + i.x as usize + x;
            f64::from(self.d[k])
        };
        let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let row = |y: usize, z: usize| mix(g(0, y, z), g(1, y, z), t.x);
        mix(
            mix(row(0, 0), row(1, 0), t.y),
            mix(row(0, 1), row(1, 1), t.y),
            t.z,
        ) + out
    }
}

/// Metres of statue for a metre of person: across, up and to the front. The face is broad.
const GROW: [f64; 3] = [30.5, 26.5, 26.5];
/// Height of the chin and place of the lips.
const CHIN: f64 = 13.95;
const LIPS: f64 = 20.4;
/// The front of the headcloth beside the face.
const WING: f64 = 16.6;

struct Statue<'a> {
    head: &'a Head,
    up: f64,
    today: bool,
    /// How far to the front the skin stands at the middle of the eyes.
    eye: f64,
}

/// Middle of an eye: height, and distance from the middle of the face.
const EYE: [f64; 2] = [17.02, 0.99];

impl<'a> Statue<'a> {
    fn new(head: &'a Head, today: bool) -> Self {
        let up = (20.22 - 0.22 - CHIN) / (head.crown - head.chin);
        let mut it = Self {
            head,
            up,
            today,
            eye: 0.0,
        };
        // from the front to where the skin begins
        it.eye = (0..400)
            .map(|i| LIPS + 1.0 - 0.01 * f64::from(i))
            .find(|x| it.skull(DVec3::new(*x, EYE[0], EYE[1])) < 0.0)
            .unwrap_or(LIPS - 0.8);
        it
    }

    fn skull(&self, p: DVec3) -> f64 {
        let h = self.head;
        let q = DVec3::new(
            -p.z / GROW[0],
            h.chin + (p.y - CHIN) / self.up,
            h.front + (p.x - LIPS) / GROW[2],
        );
        h.at(q) * self.up.min(GROW[2])
    }

    /// Eyes as the royal workshops cut them: a full ball between two raised lids, the paint line
    /// drawn out to the temple, and a brow that follows it.
    fn eyes(&self, p: DVec3, skull: f64) -> f64 {
        let q = DVec3::new(p.x, p.y - EYE[0], p.z.abs() - EYE[1]);
        if q.y.abs() > 1.3 || q.z.abs() > 1.9 || p.x < 16.0 {
            return skull;
        }
        // the face turns away towards the temples
        let back = self.eye - 0.16 * q.z - 0.13 * q.z * q.z;
        let depth = q.x - back;
        let lid = |z: f64| (1.0 - (z / 0.64).powi(2)).max(0.0);
        let (over, under) = (0.25 * lid(q.z).powf(0.7) + 0.02, -0.16 * lid(q.z) + 0.01);
        let open = ((q.y - over).max(under - q.y)).max(q.z.abs() - 0.64) * 0.7;
        // first a shallow bed, then the ball in it
        let bed = join(skull, (depth - 0.02).max(open - 0.05), 0.10);
        let bed = bed.max(-(open + 0.01).max(-0.10 - depth));
        let ball = ball(
            q,
            DVec3::new(back - 0.62, 0.05, 0.0),
            DVec3::new(0.62, 0.62, 0.92),
        );
        let mut d = bed.min(ball.max(open - 0.03));
        let line = |y: f64, thick: f64, out: f64| ((q.y - y).abs() - thick).max(skull - out) * 0.7;
        if q.z > -0.66 && q.z < 1.15 {
            let tail = q.z > 0.62;
            let (a, b) = if tail {
                (0.01, 0.05)
            } else {
                (over + 0.04, 0.04)
            };
            d = join(d, line(a, b, 0.045), 0.05);
            if !tail {
                d = join(d, line(under - 0.03, 0.03, 0.025), 0.05);
            }
        }
        if q.z > -0.66 && q.z < 1.15 {
            let brow = 0.74 - 0.10 * (q.z - 0.1).powi(2);
            d = join(d, line(brow, 0.07, 0.05), 0.07);
        }
        d
    }

    fn head(&self, p: DVec3) -> f64 {
        if p.y < 10.0 || p.x < 8.0 {
            return (10.0 - p.y).max(8.0 - p.x).max(0.5);
        }
        let z = p.z.abs();
        let skull = self.eyes(p, self.skull(p));
        // ---- the headcloth ----
        // a band across the brow and over the ears, and everything behind them
        let edge = 18.12 - 0.20 * (LIPS - p.x) - p.y;
        let band = edge.min(p.x - WING) * 0.9;
        let cap = meet(skull - 0.22, band, 0.10);
        // the hem is a flat ribbon
        let hem = meet(skull - 0.26, meet(band, (edge + 0.48) * -0.9, 0.04), 0.05);
        const SIDE: [[f64; 2]; 9] = [
            [12.0, 3.9],
            [13.0, 4.7],
            [14.2, 5.2],
            [15.4, 5.15],
            [16.6, 4.75],
            [17.8, 4.15],
            [18.8, 3.35],
            [19.6, 2.3],
            [20.25, 0.7],
        ];
        const BACK: [[f64; 2]; 6] = [
            [11.5, 9.8],
            [13.5, 11.2],
            [15.5, 11.9],
            [17.5, 12.3],
            [19.0, 13.2],
            [20.2, 15.4],
        ];
        let front = WING + 1.5 * ease(15.6, 13.2, p.y) + 1.1 * ease(16.9, 18.6, p.y)
            - 0.10 * (z - 2.6).max(0.0);
        let mut wing = meet((z - curve(&SIDE, p.y)) * 0.80, p.x - front, 0.6);
        wing = meet(wing, (curve(&BACK, p.y) - p.x) * 0.80, 1.2);
        wing = meet(wing, 12.0 - p.y, 0.3);
        // the crown is the cap's alone
        wing = meet(wing, p.y - 19.5, 0.8);
        // pleats: level on the wings, running up and over the crown
        let worn = if self.today {
            0.45 + 0.4 * noise(p * 0.5)
        } else {
            1.0
        };
        let pleat = |s: f64| {
            (0.5 + 0.5 * (s * std::f64::consts::TAU / 0.46).sin()).powf(0.6) * 0.055 * worn
        };
        let wing = wing + pleat(p.y + 0.30 * z);
        let cap = cap + pleat(z * 1.1) * ease(17.5, 18.8, p.y);
        let mut d = join(join(wing, cap, 0.45), hem, 0.05);
        d = d.min(skull);
        if !self.today {
            // the royal cobra on the brow
            let c = DVec3::new(LIPS - 0.12, 18.15, 0.0);
            let snake = join(
                ball(p, c + DVec3::Y * 0.35, DVec3::new(0.30, 0.62, 0.34)),
                ball(
                    p,
                    c + DVec3::new(0.16, 0.95, 0.0),
                    DVec3::new(0.30, 0.20, 0.17),
                ),
                0.15,
            );
            d = join(d, snake, 0.06);
        }
        d
    }

    /// The whole figure as the masons left it, or as the repairs have given it back.
    fn whole(&self, p: DVec3) -> f64 {
        let z = p.z.abs();
        // trunk
        const FOOT: [[f64; 2]; 5] = [
            [-36.0, 6.0],
            [-22.0, 6.4],
            [-8.0, 5.0],
            [6.0, 5.6],
            [15.0, 6.35],
        ];
        const RIDGE: [[f64; 2]; 5] = [
            [-36.0, 1.6],
            [-20.0, 2.1],
            [-6.0, 1.8],
            [6.0, 2.6],
            [16.0, 3.4],
        ];
        const TOP: [[f64; 2]; 6] = [
            [-37.0, 10.0],
            [-30.0, 12.0],
            [-20.0, 12.25],
            [-5.0, 11.9],
            [8.0, 12.38],
            [18.0, 12.38],
        ];
        let top = curve(&TOP, p.x);
        let t = (p.y / top).clamp(0.0, 1.0);
        let wide = curve(&FOOT, p.x) + (curve(&RIDGE, p.x) - curve(&FOOT, p.x)) * t.powf(1.7);
        let mut d = meet((z - wide) * 0.78, (p.y - top) * 0.95, 1.4);
        d = meet(
            d,
            p.x - (18.6 - 2.6 * ease(4.0, 12.5, p.y) - 0.05 * z * z),
            1.6,
        );
        d = meet(d, -HALF + 0.4 - p.x + 0.05 * z * z + 0.10 * p.y, 2.6);
        // neck
        let n = DVec2::new((p.x - 14.3 - 0.12 * (p.y - 12.0)) / 3.3, p.z / 3.0);
        let n = meet((n.length() - 1.0) * 2.9, (p.y - 15.5).max(9.0 - p.y), 0.5);
        d = join(d, n, 0.9);
        let q = DVec3::new(p.x, p.y, z);
        // shoulder and foreleg
        d = join(
            d,
            ball(q, DVec3::new(9.5, 4.4, 5.3), DVec3::new(7.6, 6.2, 3.7)),
            1.6,
        );
        let elbow = slab(
            q,
            DVec3::new(9.5, 1.9, 7.35),
            DVec3::new(5.5, 1.95, 1.9),
            1.5,
        );
        let taper = 0.018 * (p.x - 12.0);
        let arm = slab(
            q + DVec3::Z * taper,
            DVec3::new(21.5, 1.55, 6.0),
            DVec3::new(12.6, 2.15, 2.1),
            1.25,
        );
        d = join(d, join(elbow, arm, 1.2), 0.7);
        // paw with four toes
        let paw = |p: DVec3, c: DVec3, half: DVec3| {
            let body = slab(p, c, half, half.y * 0.72);
            let s = (p.z - c.z) / (half.z * 0.5);
            let line = (s - s.round()).abs() * half.z * 0.5;
            let on = ease(c.x - half.x * 0.1, c.x + half.x * 0.5, p.x)
                * if s.round().abs() < 1.5 { 1.0 } else { 0.0 };
            body + (0.30 - line).max(0.0) * 0.9 * on
        };
        d = join(
            d,
            paw(
                q,
                DVec3::new(HALF - 4.0, 1.45, 5.95),
                DVec3::new(4.0, 1.95, 2.40),
            ),
            1.3,
        );
        // haunch, hind foot
        d = join(
            d,
            ball(q, DVec3::new(-24.0, 4.0, 4.7), DVec3::new(10.2, 7.6, 4.85)),
            1.1,
        );
        d = join(
            d,
            slab(
                q,
                DVec3::new(-13.5, 0.9, 7.2),
                DVec3::new(9.5, 1.45, 1.6),
                1.1,
            ),
            0.5,
        );
        d = join(
            d,
            paw(q, DVec3::new(-5.2, 0.85, 7.25), DVec3::new(2.9, 1.45, 1.80)),
            0.9,
        );
        // the tail comes round the right haunch
        const TAIL: [DVec3; 8] = [
            DVec3::new(-34.6, 1.6, 1.0),
            DVec3::new(-34.3, 1.0, 5.0),
            DVec3::new(-31.6, 1.0, 8.4),
            DVec3::new(-27.0, 1.5, 9.35),
            DVec3::new(-22.0, 3.0, 9.35),
            DVec3::new(-18.6, 5.2, 8.3),
            DVec3::new(-16.6, 7.3, 6.6),
            DVec3::new(-15.4, 8.6, 5.0),
        ];
        d = join(d, rope(p, &TAIL, 0.48), 0.22);
        d = join(d, ball(p, TAIL[7], DVec3::new(0.95, 0.95, 0.8)), 0.3);
        d = join(d, self.head(p), 0.35);
        d.max(-0.6 - p.y)
    }

    /// Up to where the repairs reach today.
    fn repaired(p: DVec3) -> f64 {
        let along = curve(
            &[
                [-36.0, 6.2],
                [-26.0, 7.2],
                [-16.0, 5.2],
                [-6.0, 4.3],
                [6.0, 4.9],
                [14.0, 5.4],
                [18.0, 5.6],
                [22.0, 6.0],
            ],
            p.x,
        );
        along + 0.9 * (noise(DVec3::new(p.x * 0.35, 3.0, p.z.signum() * 7.0)) - 0.5)
    }

    /// The living rock.
    fn rock(&self, p: DVec3) -> f64 {
        let d = self.whole(p);
        if !self.today || d > 2.5 {
            return d * 0.72;
        }
        let y = bed_height(p);
        // the head is good stone; the neck is not, and the back has been capped
        let head = ease(14.0, 14.9, p.y);
        let rough = noise(p * 0.55);
        let mut e = bed_wear(y) * (0.55 + 0.75 * rough) * (1.0 - head) + 0.07 * noise(p * 1.7);
        e *= 1.0 - 0.75 * ease(11.4, 12.2, p.y) * ease(10.0, 6.0, p.x);
        e += head * (0.05 + 0.10 * (noise(p * DVec3::new(0.9, 2.6, 0.9)) - 0.3));
        if p.y < Self::repaired(p) {
            e = SKIN;
        }
        // the nose was broken off
        let mut d = meet(
            d + e,
            0.16 * (noise(p * 2.6) - 0.5)
                - slab(
                    p,
                    DVec3::new(LIPS + 0.27, 16.22, 0.0),
                    DVec3::new(1.05, 0.74, 0.80),
                    0.25,
                ),
            0.10,
        );
        // the great crack behind the shoulders, filled at the top in our time
        let w =
            p.x + 13.6 + 0.10 * p.z + 1.4 * (noise(DVec3::new(2.0, p.y * 0.5, p.z * 0.4)) - 0.5);
        d = d.max(((0.20 + 0.03 * p.y - w.abs()).min(11.2 - p.y)).min(p.y - 5.0));
        d * 0.62
    }
}

/// Thickness of the stone skin laid round the rock by the repairers.
const SKIN: f64 = 0.42;

/// Carves the Sphinx.
pub fn sphinx(s: &SphinxSpec) -> Result<BuildingModel, String> {
    check_size("the length of the Sphinx", s.length, 20.0, 160.0).map_err(|e| e.to_string())?;
    let k = s.length / LENGTH;
    let head = Head::sit(s.face)?;
    let it = Statue::new(&head, s.age == Age::Today);
    let (fine, coarse, brick) = match s.detail {
        Detail::Full => (0.07, 0.17, 0.10),
        Detail::Near => (0.105, 0.24, 0.16),
        Detail::Far => (0.30, 0.80, 0.0),
    };
    let far = s.detail == Detail::Far;
    // ---- the rock, in blocks between the natural joints ----
    let layers: &[f64] = if far {
        &[0.0, 11.0, 20.6]
    } else {
        &[0.0, 2.3, 4.6, 6.9, 9.2, 11.0, 13.2, 15.4, 17.6, 20.6]
    };
    let step = if far { 25.0 } else { 3.0 };
    let mut boxes = Vec::new();
    for (j, y) in layers.windows(2).enumerate() {
        let off = if j % 2 == 0 { 0.0 } else { step * 0.5 };
        let lines = |lo: f64, hi: f64| {
            let mut v = vec![lo];
            let n = ((hi - lo) / step).ceil() as i64;
            v.extend(
                (0..=n)
                    .map(|i| lo + off + step * i as f64)
                    .filter(|x| *x > lo + 0.1 && *x < hi - 0.1),
            );
            v.push(hi);
            v
        };
        let split = if y[0] >= 10.9 { 8.0 } else { 40.0 };
        let mut xs = lines(-HALF - 0.4, HALF + 0.4);
        if split < 30.0 {
            xs.retain(|x| (x - split).abs() > 0.6);
            xs.push(split);
            xs.sort_by(f64::total_cmp);
        }
        for x in xs.windows(2) {
            for z in lines(-10.5, 10.5).windows(2) {
                let cell = if x[0] >= split - 0.01 { fine } else { coarse };
                boxes.push((
                    DVec3::new(x[0], y[0], z[0]),
                    DVec3::new(x[1], y[1], z[1]),
                    cell,
                ));
            }
        }
    }
    let rock = |p: DVec3| it.rock(p);
    let cut = |f: &(dyn Fn(DVec3) -> f64 + Sync),
               lo: DVec3,
               hi: DVec3,
               cell: f64,
               least: f64|
     -> Vec<Vec<PieceLod>> {
        let Some(mesh) = chunk(f, lo, hi, cell) else {
            return vec![];
        };
        let parts = lumps(&mesh);
        let whole = parts.len() == 1;
        parts
            .into_iter()
            .filter(|m| bulk(m) > least)
            .map(|m| {
                let mut lods = vec![PieceLod {
                    mesh: m,
                    min_px: 0.0,
                }];
                if whole
                    && let Some(m) = chunk(f, lo, hi, cell * 3.2).filter(|m| lumps(m).len() == 1)
                {
                    lods[0].min_px = 170.0;
                    lods.push(PieceLod {
                        mesh: m,
                        min_px: 0.0,
                    });
                }
                lods
            })
            .collect()
    };
    let stones: Vec<Vec<PieceLod>> = boxes
        .par_iter()
        .flat_map_iter(|(lo, hi, cell)| cut(&rock, *lo, *hi, *cell, 0.004))
        .collect();
    let mut m = BuildingModel::default();
    let floors = [0.0, 4.6, 9.2, 13.2];
    let lay =
        |m: &mut BuildingModel, lods: Vec<PieceLod>, stuff: Stuff| {
            let (lo, hi) = lods[0].mesh.vertices.iter().fold(
                (DVec3::INFINITY, DVec3::NEG_INFINITY),
                |a, v| {
                    let p = DVec3::from(v.pos.map(f64::from));
                    (a.0.min(p), a.1.max(p))
                },
            );
            let c = (lo + hi) * 0.5;
            m.storey = floors.iter().rposition(|f| c.y >= *f).unwrap_or(0) as u16;
            let lods = lods
                .into_iter()
                .map(|mut l| {
                    for v in &mut l.mesh.vertices {
                        v.pos = ((DVec3::from(v.pos.map(f64::from)) - c) * k)
                            .as_vec3()
                            .to_array();
                    }
                    l
                })
                .collect();
            let shape = m.shape_lods(lods, stuff);
            m.stand(shape, c * k, 0.0);
        };
    m.tint = kind::ROCK;
    m.bears = true;
    for l in stones {
        // a splinter carries nothing, and the tips of the worn headcloth hang from the stones above
        let foot = l[0]
            .mesh
            .vertices
            .iter()
            .map(|v| f64::from(v.pos[1]))
            .fold(f64::MAX, f64::min);
        let stands = layers.iter().any(|y| (foot - y).abs() < 0.03);
        m.bears = bulk(&l[0].mesh) > 0.06 && stands;
        lay(&mut m, l, Stuff::Limestone);
    }
    if it.today {
        // ---- the repairs: small stones in courses round the paws, the legs and the flanks ----
        if !far {
            let shell = |p: DVec3| {
                let d = it.whole(p);
                // joints a finger wide
                d.max(-(d + SKIN - 0.004))
                    .max((p.y - Statue::repaired(p)) * 0.8)
                    * 0.72
            };
            let (tall, long) = (0.44, 1.0);
            let mut small = Vec::new();
            for j in 0..18 {
                let y = j as f64 * tall;
                let off = if j % 2 == 0 { 0.0 } else { 0.5 * long };
                for i in 0..=(LENGTH / long) as i64 + 1 {
                    for q in 0..23 {
                        let lo = DVec3::new(
                            -HALF - 0.5 - off + i as f64 * long,
                            y,
                            -11.0 - off + q as f64 * long,
                        );
                        small.push((
                            lo,
                            lo + DVec3::new(long - 0.012, tall - 0.010, long - 0.012),
                        ));
                    }
                }
            }
            let bricks: Vec<Vec<PieceLod>> = small
                .par_iter()
                .flat_map_iter(|(lo, hi)| cut(&shell, *lo, *hi, brick, 0.006))
                .collect();
            m.tint = kind::LINING;
            m.bears = false;
            for l in bricks {
                lay(&mut m, l, Stuff::Limestone);
            }
        }
        // ---- the Dream Stela ----
        let c = DVec3::new(19.7, 0.0, 0.0);
        let stela = |p: DVec3| {
            let q = p - c;
            let arch =
                (DVec2::new(q.z, (q.y - 2.51).max(0.0)).length() - 1.09).max(q.x.abs() - 0.35);
            // a sunk field with a rim, as on the original
            let field = (DVec2::new(q.z, (q.y - 2.48).max(0.0)).length() - 0.98)
                .max(0.33 - q.x)
                .max(0.25 - q.y);
            arch.max(-field)
        };
        m.tint = kind::FITTING;
        m.bears = true;
        for l in cut(
            &stela,
            c - DVec3::new(0.5, 0.0, 1.3),
            c + DVec3::new(0.5, 3.8, 1.3),
            if far { 0.3 } else { 0.06 },
            0.01,
        ) {
            lay(&mut m, l, Stuff::Granite);
        }
    }
    let (a, b) = (HALF * k, 9.5 * k);
    for (i, f) in floors.iter().enumerate() {
        let x0 = if i == 3 { 9.0 * k } else { -a };
        let (b, x1) = if i == 0 { (b, a) } else { (4.0 * k, 18.0 * k) };
        let above = floors.get(i + 1).copied().unwrap_or(20.22);
        m.storeys.push(Storey {
            outline: vec![v2(x0, -b), v2(x1, -b), v2(x1, b), v2(x0, b)],
            holes: vec![],
            elevation: f * k,
            height: (above - f) * k,
        });
    }
    Ok(m)
}

fn bulk(m: &crate::building_pieces::PieceMesh) -> f64 {
    let p = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
    m.indices
        .chunks_exact(3)
        .map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0)
        .sum()
}

pub const SET: &[Landmark] = &[
    Landmark {
        id: "great_sphinx",
        name: "Great Sphinx, new",
        place: "Giza",
        year: -2550,
        style: "Egyptian",
        build: || built(sphinx(&SphinxSpec::default())),
    },
    Landmark {
        id: "great_sphinx_today",
        name: "Great Sphinx, today",
        place: "Giza",
        year: 2026,
        style: "Egyptian",
        build: || built(sphinx(&SphinxSpec::today())),
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demolish::demolishable;

    #[test]
    fn it_has_the_measures_of_the_survey() {
        let m = sphinx(&SphinxSpec::default()).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        let near = |a: f64, b: f64, by: f64| assert!((a - b).abs() < by, "{a:.2} is not {b}");
        near(hi.x - lo.x, 72.55, 0.8);
        near(hi.y, 20.22, 0.25);
        near(lo.y, 0.0, 0.01);
        near(hi.z - lo.z, 19.1, 0.9);
    }

    #[test]
    fn both_can_be_demolished() {
        for s in [SphinxSpec::default(), SphinxSpec::today()] {
            let t = std::time::Instant::now();
            let m = sphinx(&s).unwrap();
            println!(
                "{:?}: {} triangles in {:.1} s",
                s.age,
                m.triangles(0),
                t.elapsed().as_secs_f64()
            );
            let f = demolishable(&m).unwrap_or_else(|e| panic!("{:?}: {e}", s.age));
            println!("{:?}: {} pieces, {} bearing", s.age, f.pieces, f.bearing);
        }
    }

    #[test]
    fn todays_has_no_nose() {
        let head = Head::sit(SphinxSpec::default().face).unwrap();
        let front = |today: bool, y: f64| {
            let it = Statue::new(&head, today);
            (0..500)
                .map(|i| 22.5 - 0.01 * f64::from(i))
                .find(|x| it.rock(DVec3::new(*x, y, 0.0)) < 0.0)
                .unwrap_or(0.0)
        };
        // between the bridge and the upper lip
        let most = |today| {
            (0..7)
                .map(|i| front(today, 16.0 + 0.1 * f64::from(i)))
                .fold(0.0, f64::max)
        };
        assert!(
            most(false) - most(true) > 0.45,
            "{:.2} and {:.2}",
            most(false),
            most(true)
        );
    }

    #[test]
    fn soft_beds_are_deeper_than_hard_ones() {
        assert!(bed_wear(5.5) > bed_wear(6.2) + 0.4);
        assert!(bed_wear(17.0) < 0.1);
        assert!(
            sphinx(&SphinxSpec {
                length: 0.0,
                ..Default::default()
            })
            .is_err()
        );
    }
}
