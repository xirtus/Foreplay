// SPDX-License-Identifier: MPL-2.0
//! The clock and the sculpture over the front of Grand Central
//! (`foreplay-polyamour::nyc_commerce`).
//!
//! Licensed under `MPL-2.0`.
//!
//! On the building stands "Glory of Commerce" by Jules-Félix Coutan, carved by John Donnelly in
//! Bedford limestone in 1914: 48 ft high and 66 ft wide, a standing Mercury before an eagle, a seated Hercules on
//! his right and a seated Minerva on his left, over a clock 13 ft across. The group here has the
//! same figures in the same places and at the same size, but it is our own: `foreplay-people` men
//! and women, posed, with cloth, hair, feathers and rock grown round them. It is no scan or copy.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::building_trim::{join, lathe, plate, tube};
use crate::classical::{run_profile, skin};
use crate::nyc_facade::{festoon, lettering, wreath};
use crate::nyc_figures::{blend, egg, limb, surface};
use crate::nyc_masonry::{v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_people::{Person, PersonRecipe, PoseSpec, Side, motion::curl_hand};
use std::f64::consts::{PI, TAU};

/// Places on a posed body. Pairs are `[left, right]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Marks {
    pub head: DVec3,
    /// Half height of the head.
    pub skull: f64,
    pub neck: DVec3,
    pub chest: DVec3,
    pub waist: DVec3,
    pub hip: [DVec3; 2],
    pub knee: [DVec3; 2],
    pub ankle: [DVec3; 2],
    pub toe: [DVec3; 2],
    pub shoulder: [DVec3; 2],
    pub elbow: [DVec3; 2],
    pub wrist: [DVec3; 2],
    pub hand: [DVec3; 2],
    /// Where the face looks.
    pub face: DVec3,
    /// Up through the head.
    pub crown: DVec3,
}

/// A pose written as `"L humerus z -80; R femur x 13; lumbar_1 z 4; L grip 0.5"`: side, bone, axis
/// and degrees. Both sides mirror each other: a negative turn of the upper arm about z lowers it.
pub fn pose(text: &str) -> PoseSpec {
    let mut p = PoseSpec::rest();
    for turn in text.split(';') {
        let w: Vec<&str> = turn.split_whitespace().collect();
        let axis = |a: &str| match a {
            "x" => [1.0f32, 0.0, 0.0],
            "y" => [0.0, 1.0, 0.0],
            _ => [0.0, 0.0, 1.0],
        };
        let num = |a: &str| a.parse::<f32>().unwrap_or(0.0);
        let side = |a: &str| if a == "L" { Side::Left } else { Side::Right };
        match w[..] {
            [s, "grip", a] => curl_hand(&mut p, side(s), num(a)),
            [s, "forearm", a, d] => {
                for b in ["ulna", "radius"] {
                    p.rotate_side(b, side(s), axis(a), num(d));
                }
            }
            [s, bone, a, d] => {
                p.rotate_side(bone, side(s), axis(a), num(d));
            }
            [bone, a, d] => {
                p.rotate(bone, axis(a), num(d));
            }
            _ => {}
        }
    }
    p
}

/// A bare person in stone, `height` high when standing upright, soles near the ground, and the
/// places on the body.
pub fn posed(
    recipe: &PersonRecipe,
    pose: &PoseSpec,
    height: f64,
) -> Result<(PieceMesh, Marks), String> {
    let person = Person::new(recipe).map_err(|e| format!("{e:?}"))?;
    let rest = person.rest_skin();
    let skin = person.pose(pose).map_err(|e| format!("{e:?}"))?;
    let mesh = person.mesh(&skin);
    let p3 = |v: [f32; 3]| DVec3::from(v.map(f64::from));
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for v in &rest {
        lo = lo.min(p3(*v));
        hi = hi.max(p3(*v));
    }
    let tall = hi.y - lo.y;
    let k = height / tall;
    let foot = skin
        .iter()
        .map(|v| f64::from(v[1]))
        .fold(f64::MAX, f64::min);
    let at = |v: [f32; 3]| (p3(v) - DVec3::Y * foot) * k;
    let body = PieceMesh {
        vertices: (0..mesh.positions.len())
            .map(|i| PieceVertex {
                pos: at(mesh.positions[i]).as_vec3().to_array(),
                normal: mesh.normals[i],
                uv: mesh.uvs[i],
                edge: 0.0,
            })
            .collect(),
        indices: mesh.indices.clone(),
    };
    // middle of the skin between two levels or two places along the arms, read off the T-pose
    let mid = |keep: &dyn Fn(DVec3) -> bool| {
        let (mut s, mut n) = (DVec3::ZERO, 0.0);
        for (r, q) in rest.iter().zip(&skin) {
            let r = (p3(*r) - v3(0.0, lo.y, 0.0)) / tall;
            if keep(r) {
                s += at(*q);
                n += 1.0;
            }
        }
        s / f64::max(n, 1.0)
    };
    let two = |keep: &dyn Fn(DVec3) -> bool| {
        [1.0, -1.0].map(|e| mid(&|r: DVec3| keep(v3(r.x * e, r.y, r.z))))
    };
    let trunk = |a: f64, b: f64| mid(&move |r: DVec3| r.y > a && r.y < b && r.x.abs() < 0.10);
    let low = |a: f64, b: f64| two(&move |r: DVec3| r.x > 0.0 && r.x < 0.14 && r.y > a && r.y < b);
    let arm = |a: f64, b: f64| two(&move |r: DVec3| r.x > a && r.x < b && r.y > 0.70);
    let head = mid(&|r| r.y > 0.895 && r.x.abs() < 0.06);
    let brow =
        mid(&|r| r.y > 0.93 && r.y < 0.95 && r.x.abs() < 0.03 && r.z > lo.z.abs() * 0.0 + 0.02);
    let nape = mid(&|r| r.y > 0.93 && r.y < 0.95 && r.x.abs() < 0.03 && r.z < 0.0);
    let top = mid(&|r| r.y > 0.985 && r.x.abs() < 0.03);
    let chin = mid(&|r| r.y > 0.84 && r.y < 0.86 && r.x.abs() < 0.04);
    Ok((
        body,
        Marks {
            head,
            skull: height * 0.062,
            neck: trunk(0.845, 0.865),
            chest: trunk(0.71, 0.75),
            waist: trunk(0.60, 0.63),
            hip: low(0.48, 0.51),
            knee: low(0.27, 0.30),
            ankle: low(0.045, 0.07),
            toe: two(&|r| r.x > 0.0 && r.x < 0.14 && r.y < 0.03 && r.z > 0.07),
            shoulder: two(&|r| r.x > 0.10 && r.x < 0.125 && r.y > 0.78),
            elbow: arm(0.215, 0.24),
            wrist: arm(0.325, 0.345),
            hand: arm(0.37, 0.40),
            face: (brow - nape).normalize_or(DVec3::Z),
            crown: (top - chin).normalize_or(DVec3::Y),
        },
    ))
}

/// Closed sheet of the thickness `t` over `f(u, v)`, both from 0 to 1.
pub fn sheet(f: &dyn Fn(f64, f64) -> DVec3, n: [usize; 2], t: f64) -> PieceMesh {
    let at = |i: usize, j: usize| f(i as f64 / n[0] as f64, j as f64 / n[1] as f64);
    let normal = |i: usize, j: usize| {
        let (a, b) = (
            at((i + 1).min(n[0]), j) - at(i.saturating_sub(1), j),
            at(i, (j + 1).min(n[1])) - at(i, j.saturating_sub(1)),
        );
        a.cross(b).normalize_or(DVec3::Z)
    };
    let rows: Vec<Vec<DVec3>> = (0..=n[1])
        .map(|j| {
            let e = |i: usize, s: f64| {
                // thin edges
                let k = if i == 0 || i == n[0] || j == 0 || j == n[1] {
                    0.25
                } else {
                    1.0
                };
                at(i, j) + normal(i, j) * s * t * 0.5 * k
            };
            (0..=n[0])
                .map(|i| e(i, 1.0))
                .chain((0..=n[0]).rev().map(|i| e(i, -1.0)))
                .collect()
        })
        .collect();
    let mut m = skin(&rows, true);
    for (r, turn) in [(&rows[0], false), (&rows[n[1]], true)] {
        for i in 0..n[0] {
            let k = r.len() - 1;
            let mut q = vec![vec![r[i], r[i + 1]], vec![r[k - i], r[k - i - 1]]];
            if turn {
                q.reverse();
            }
            join(&mut m, &skin(&q, false));
        }
    }
    m
}

fn vnoise(p: DVec3) -> f64 {
    let h = |i: DVec3| {
        let mut h = (i.x as i32 as u32).wrapping_mul(0x8da6_b343)
            ^ (i.y as i32 as u32).wrapping_mul(0xd816_3841)
            ^ (i.z as i32 as u32).wrapping_mul(0xcb1a_b31f);
        h ^= h >> 13;
        h = h.wrapping_mul(0x5bd1_e995);
        h ^= h >> 15;
        f64::from(h & 0xffff) / 65535.0
    };
    let i = p.floor();
    let f = p - i;
    let f = f * f * (DVec3::splat(3.0) - 2.0 * f);
    let mut s = 0.0;
    for c in 0..8 {
        let o = v3(f64::from(c & 1), f64::from(c >> 1 & 1), f64::from(c >> 2));
        let w = (DVec3::ONE - o) + (2.0 * o - DVec3::ONE) * f;
        s += w.x * w.y * w.z * h(i + o);
    }
    s
}

/// Feather from the quill at `at` along `along`, its broad side facing `up`.
fn feather(at: DVec3, along: DVec3, up: DVec3, long: f64, wide: f64) -> PieceMesh {
    let d = along.normalize();
    let side = up.cross(d).normalize_or(DVec3::X);
    let n = side.cross(d).normalize() * up.dot(side.cross(d)).signum();
    let f = |u: f64, v: f64| {
        let w = wide
            * 0.5
            * (0.35 + 0.65 * (v * 3.0).min(1.0))
            * (1.0 - ((v - 0.72) / 0.28).max(0.0).powi(2)).max(0.0).sqrt();
        let x = 2.0 * u - 1.0;
        // a raised quill, barbs falling to both sides, the tip bent back
        at + d * long * v
            + side * x * w
            + n * (wide * 0.16 * (1.0 - x.abs().powf(0.7)) - long * 0.05 * v * v
                + wide * 0.02 * (v * 60.0 + x.abs() * 14.0).sin() * x.abs())
    };
    sheet(&f, [6, 14], wide * 0.10)
}

/// Eagle's wing from the shoulder `at`, spread to `tip`; `e` is the side.
fn wing(at: DVec3, tip: DVec3, down: DVec3, long: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let span = tip - at;
    let out = span.normalize();
    let front = down.cross(out).normalize();
    let front = if front.z < 0.0 { -front } else { front };
    // arm of the wing, bowed upwards
    let arm = |t: f64| at + span * t - down * long * 0.16 * (PI * t).sin();
    let path: Vec<DVec3> = (0..=16).map(|i| arm(f64::from(i) / 16.0)).collect();
    let w = span.length();
    join(&mut m, &tube(&path, w * 0.035, 10));
    for (row, (n, len, wide, lift)) in [
        (17, 1.0, 0.105, 0.0),
        (15, 0.62, 0.10, 0.035),
        (14, 0.36, 0.09, 0.062),
        (13, 0.20, 0.075, 0.082),
    ]
    .into_iter()
    .enumerate()
    {
        for i in 0..n {
            let t = (f64::from(i) + 0.4) / f64::from(n);
            // the outer feathers point outwards
            let turn = t.powi(2) * 0.95;
            let d = (down * (1.0 - turn) + out * (0.18 + turn)).normalize();
            let l = long * len * (0.80 + 0.34 * (PI * t.min(0.75)).sin());
            let p = arm(t) + front * w * lift * 0.6;
            join(
                &mut m,
                &feather(
                    p,
                    d + front * (0.10 - 0.02 * row as f64),
                    front,
                    l,
                    w * wide,
                ),
            );
        }
    }
    m
}

struct Group<'a> {
    m: &'a mut BuildingModel,
    at: DVec3,
    k: f64,
    stuff: Stuff,
}

impl Group<'_> {
    /// Puts a mesh given in metres of the real group, the middle of the clock at the origin.
    fn put(&mut self, mut p: PieceMesh) {
        for v in &mut p.vertices {
            v.pos = v.pos.map(|c| c * self.k as f32);
        }
        let id = self.m.shape(p, self.stuff);
        self.m.stand(id, self.at, 0.0);
    }
}

fn moved(mut p: PieceMesh, turn: DMat3, by: DVec3) -> PieceMesh {
    for v in &mut p.vertices {
        v.pos = (turn * DVec3::from(v.pos.map(f64::from)) + by)
            .as_vec3()
            .to_array();
        v.normal = (turn * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    p
}

impl Marks {
    fn moved(&self, turn: DMat3, by: DVec3) -> Self {
        let f = |p: DVec3| turn * p + by;
        let g = |p: [DVec3; 2]| p.map(f);
        Self {
            head: f(self.head),
            skull: self.skull,
            neck: f(self.neck),
            chest: f(self.chest),
            waist: f(self.waist),
            hip: g(self.hip),
            knee: g(self.knee),
            ankle: g(self.ankle),
            toe: g(self.toe),
            shoulder: g(self.shoulder),
            elbow: g(self.elbow),
            wrist: g(self.wrist),
            hand: g(self.hand),
            face: turn * self.face,
            crown: turn * self.crown,
        }
    }

    /// Turns `p` into the frame of the head: right, up and forward in half heads.
    fn in_head(&self, p: DVec3) -> DVec3 {
        let (y, z) = (
            self.crown,
            (self.face - self.crown * self.face.dot(self.crown)).normalize(),
        );
        let q = (p - self.head) / self.skull;
        v3(q.dot(y.cross(z)), q.dot(y), q.dot(z))
    }
    fn from_head(&self, q: DVec3) -> DVec3 {
        let (y, z) = (
            self.crown,
            (self.face - self.crown * self.face.dot(self.crown)).normalize(),
        );
        self.head + (y.cross(z) * q.x + y * q.y + z * q.z) * self.skull
    }
}

/// Curly hair, with a beard if wanted.
fn curls(a: &Marks, beard: bool) -> PieceMesh {
    let b = *a;
    let f = move |p: DVec3| {
        let q = b.in_head(p);
        let c = 0.10
            * ((q.x * 9.0 + 2.0 * (q.y * 5.0).sin()).sin()
                * (q.y * 8.0 + 1.5 * (q.z * 6.0).sin()).sin()
                + (q.z * 9.0 + q.x * 3.0).sin() * 0.5);
        let cap = egg(q, v3(0.0, 0.20, -0.10), v3(0.80, 0.98, 0.98)) - c;
        let face = egg(q, v3(0.0, -0.45, 0.85), v3(0.66, 0.92, 0.75));
        let mut d = cap.max(-face).max(-0.55 - q.y - 0.5 * (-q.z).max(0.0));
        if beard {
            let jaw = egg(q, v3(0.0, -0.82, 0.42), v3(0.56, 0.52, 0.52)) - c * 0.8;
            let mouth = egg(q, v3(0.0, -0.42, 0.92), v3(0.36, 0.20, 0.42));
            d = blend(d, jaw.max(-mouth), 0.10);
        }
        d * b.skull
    };
    let r = v3(1.35, 1.75, 1.55) * a.skull;
    surface(&f, a.head - r, a.head + r, a.skull * 0.055)
}

/// Cloth over seated legs: falls from the lap in folds to the feet, or to a hem at `hem`.
fn skirt(a: &Marks, hem: f64, loose: f64) -> PieceMesh {
    let b = *a;
    let s = a.skull;
    let f = move |p: DVec3| {
        let mut d = limb(p, b.waist, (b.hip[0] + b.hip[1]) * 0.5, 0.95 * s, 1.45 * s);
        for i in 0..2 {
            d = blend(d, limb(p, b.hip[i], b.knee[i], 1.28 * s, 0.92 * s), 0.8 * s);
            d = blend(
                d,
                limb(p, b.knee[i], b.ankle[i], 0.88 * s, 0.95 * s),
                0.9 * s,
            );
        }
        // cloth hangs from thighs and knees
        let under = p + DVec3::Y * 1.0 * s;
        let mut h = f64::MAX;
        for i in 0..2 {
            h = h.min(limb(under, b.hip[i], b.knee[i], 1.0 * s, 0.85 * s));
        }
        d = blend(d, h, 1.1 * s);
        // folds run down and round
        let mid = (b.knee[0] + b.knee[1] + b.hip[0] + b.hip[1]) * 0.25;
        let q = (p - mid) / s;
        let turn = q.x.atan2(q.z);
        let w = vnoise(p / s * 0.55) * 5.0;
        let fold = (turn * 9.0 + q.y * 1.3 + w).sin() * 0.55
            + (turn * 17.0 - q.y * 0.9 + w * 1.7).sin() * 0.30
            + (q.y * 2.6 + q.x * 1.8 + w * 1.4).sin() * 0.35;
        (d - (0.12 + 0.24 * fold) * loose * s).max(hem - p.y)
    };
    let (mut lo, mut hi) = (a.waist, a.waist);
    for p in a.hip.iter().chain(&a.knee).chain(&a.ankle) {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    surface(&f, lo - 2.6 * s, hi + 2.2 * s, s * 0.115)
}

/// The three figures, the eagle and the rock they sit on. The middle of the clock is at `at`; `k`
/// scales the group, 1 being the real 66 ft of width. Everything looks along +Z.
pub fn glory_of_commerce(
    m: &mut BuildingModel,
    at: DVec3,
    k: f64,
    stuff: Stuff,
) -> Result<(), String> {
    // modelled 48 ft wide
    let mut g = Group {
        m,
        at,
        k: k * 66.0 / 48.0,
        stuff,
    };
    let man = |seed, tall| PersonRecipe {
        body_fat: 0.09,
        muscle: 1.35,
        ..PersonRecipe::man(seed, tall, 84.0)
    };

    // ---- Mercury ----
    let p = pose(MERCURY);
    let (body, a) = posed(&man(1914, 1.86), &p, 6.2)?;
    let (turn, by) = (DMat3::from_rotation_y(0.05), v3(0.10, 2.12, 0.55));
    let a = a.moved(turn, by);
    g.put(moved(body, turn, by));
    g.put(curls(&a, false));
    let s = a.skull;
    // winged cap with a brim
    let hat = move |p: DVec3| {
        let q = a.in_head(p);
        let dome = egg(q, v3(0.0, 0.62, -0.12), v3(0.88, 0.80, 1.02)).max(0.42 - q.y + 0.16 * q.z);
        let r = (q.x / 1.16).hypot((q.z + 0.10) / 1.36);
        let brim =
            ((q.y - 0.50 + 0.16 * q.z - 0.18 * (r - 0.7).max(0.0)).abs() - 0.045).max(r - 1.0);
        blend(dome, brim, 0.08) * s
    };
    let r = v3(1.6, 1.7, 1.7) * s;
    g.put(surface(&hat, a.head - r, a.head + r, s * 0.05));
    for e in [-1.0, 1.0] {
        let mut w = PieceMesh::default();
        for i in 0..5 {
            let t = f64::from(i);
            let root = a.from_head(v3(e * 0.86, 0.62 + 0.03 * t, 0.05 - 0.10 * t));
            let tip = a.from_head(v3(e * (1.15 + 0.10 * t), 1.75 - 0.22 * t, -0.35 - 0.24 * t));
            join(
                &mut w,
                &feather(
                    root,
                    tip - root,
                    a.from_head(v3(e * 3.0, 0.5, 0.0)) - a.head,
                    (tip - root).length(),
                    0.36 * s,
                ),
            );
        }
        g.put(w);
    }
    // cloth round the hips, an end falling beside the left thigh
    let hips = (a.hip[0] + a.hip[1]) * 0.5;
    let loin = move |p: DVec3| {
        let q = (p - hips) / s;
        let mut d = limb(p, a.hip[0], a.hip[1], 1.12 * s, 1.12 * s);
        for i in 0..2 {
            d = blend(
                d,
                limb(
                    p,
                    a.hip[i],
                    a.hip[i].lerp(a.knee[i], 0.55),
                    1.10 * s,
                    0.86 * s,
                ),
                0.35 * s,
            );
        }
        let slant = q.y - 0.38 * q.x;
        let fold = (slant * 6.5 + 1.4 * vnoise(q * 0.9) * 3.0).sin() * 0.5
            + (slant * 12.0 + q.z * 2.0).sin() * 0.25;
        let band = (d - (0.06 + 0.11 * fold) * s).max((slant + 0.55).abs() * s - 1.05 * s);
        let end = a.hip[0] + v3(0.95, 0.1, 0.35) * s;
        let fall = limb(p, end, end + v3(0.75, -4.6, 0.10) * s, 0.42 * s, 0.68 * s)
            - 0.13
                * s
                * ((q.x * 7.0 + vnoise(q) * 3.0).sin() + 0.5 * (q.y * 3.0 + q.x * 3.0).sin());
        blend(band, fall, 0.25 * s)
    };
    g.put(surface(
        &loin,
        hips - v3(3.0, 5.6, 2.6) * s,
        hips + v3(3.6, 2.2, 2.8) * s,
        s * 0.085,
    ));
    // the cloak blows out behind both shoulders
    let (sl, sr) = (a.shoulder[0], a.shoulder[1]);
    let cloak = move |u: f64, v: f64| {
        let x = 2.0 * u - 1.0;
        let top = sr.lerp(sl, 0.5 + 0.5 * x) + v3(0.0, 0.55 + 0.75 * (1.0 - x * x), -0.55) * s;
        let wide = 1.0 + 2.3 * v.powf(0.6);
        let sway =
            (x * 9.0 + v * 4.0 + 2.0 * vnoise(v3(u * 5.0, v * 4.0, 2.0))).sin() * 0.42 * (0.3 + v)
                + (x * 17.0 - v * 6.0).sin() * 0.16;
        let mid = (sl + sr) * 0.5;
        v3(
            mid.x + (top.x - mid.x) * wide,
            top.y - 5.6 * s * v + 1.2 * s * (PI * v).sin() * x.abs(),
            top.z - (1.5 * (PI * (v * 0.75)).sin() + sway) * s,
        )
    };
    g.put(sheet(&cloak, [72, 44], 0.10 * s));
    let roll = move |p: DVec3| {
        let c = a.neck + v3(0.0, -0.25, 0.10) * s;
        let q = (p - c) / s;
        let r = q.x.hypot(q.z * 1.25);
        (((r - 1.35).hypot(q.y + 0.25 * q.z - 0.12 * q.x.abs()) - 0.26)
            - 0.08 * (q.x.atan2(q.z) * 5.0 + q.y * 9.0).sin())
            * s
    };
    g.put(surface(
        &roll,
        a.neck - v3(2.2, 1.4, 2.2) * s,
        a.neck + v3(2.2, 1.2, 2.2) * s,
        0.06 * s,
    ));
    // staff with two snakes in the left hand
    let h = a.hand[0];
    let up = v3(0.10, 1.0, 0.06).normalize();
    let mut staff = tube(&[h - up * 1.9, h + up * 1.35], 0.055, 10);
    join(
        &mut staff,
        &lathe(
            &[
                v2(0.0, -0.15),
                v2(0.11, -0.10),
                v2(0.15, 0.0),
                v2(0.11, 0.10),
                v2(0.0, 0.15),
            ],
            h + up * 1.45,
            16,
        ),
    );
    for e in [-1.0, 1.0] {
        let path: Vec<DVec3> = (0..=60)
            .map(|i| {
                let t = f64::from(i) / 60.0;
                let r = 0.11 + 0.24 * t;
                h + up * (0.12 + 1.35 * t)
                    + v3(
                        (t * TAU * 1.75).sin() * r * e,
                        0.0,
                        (t * TAU * 1.75).cos() * 0.10 * e,
                    )
            })
            .collect();
        join(&mut staff, &tube(&path, 0.050, 8));
    }
    g.put(staff);

    // ---- the eagle behind him ----
    let c = v3(0.35, 4.55, -0.55);
    let bird = move |p: DVec3| {
        let mut d = egg(p, c, v3(0.85, 1.35, 0.80));
        d = blend(d, egg(p, c + v3(0.10, -1.5, -0.1), v3(0.65, 1.1, 0.5)), 0.4);
        let scale = 0.035
            * ((p.x * 9.0).sin() * (p.y * 9.0).sin()
                + (p.y * 17.0 + (p.x * 9.0).sin()).sin() * 0.5);
        d - scale
    };
    g.put(surface(
        &bird,
        c - v3(1.6, 3.2, 1.4),
        c + v3(1.6, 2.0, 1.4),
        0.075,
    ));
    for e in [-1.0, 1.0] {
        g.put(wing(
            c + v3(e * 0.55, 0.55, 0.15),
            v3(e * 4.15 + 0.1, 5.75, 0.55),
            v3(e * 0.12, -1.0, 0.10).normalize(),
            1.75,
        ));
    }

    // ---- Hercules, on the left as seen ----
    let p = pose(HERCULES);
    let (body, h0) = posed(&man(1913, 1.90), &p, 6.0)?;
    let turn = DMat3::from_rotation_y(-0.62);
    let seat = turn * ((h0.hip[0] + h0.hip[1]) * 0.5);
    let by = v3(-3.55, 2.02, 0.45) - seat;
    let h = h0.moved(turn, by);
    g.put(moved(body, turn, by));
    g.put(curls(&h, true));
    g.put(lap(&h));
    // his hand rests on a hammer standing on the rock
    let q = h.hand[1];
    let foot = v3(q.x - 0.35, -0.75, q.z + 0.15);
    let mut tool = tube(&[foot, q + (q - foot).normalize() * 0.35], 0.085, 10);
    let mut head =
        crate::building_trim::soft_box(v3(-0.42, -0.22, -0.22), v3(0.42, 0.22, 0.22), 0.05);
    head = moved(
        head,
        DMat3::from_rotation_z(0.1) * DMat3::from_rotation_y(-0.4),
        foot,
    );
    join(&mut tool, &head);
    g.put(tool);
    // cog wheel behind his feet
    let cog: Vec<DVec2> = (0..72)
        .map(|i| {
            let a = TAU * f64::from(i) / 72.0;
            let r = if i / 3 % 2 == 0 { 0.92 } else { 0.76 };
            v2(a.cos(), a.sin()) * r
        })
        .collect();
    let mut wheel = crate::building_trim::frame_ring(&cog, 0.28, -0.14, 0.14, 0.02);
    for i in 0..3 {
        let a = PI * f64::from(i) / 3.0;
        join(
            &mut wheel,
            &moved(
                crate::building_trim::soft_box(
                    v3(-0.62, -0.075, -0.09),
                    v3(0.62, 0.075, 0.09),
                    0.01,
                ),
                DMat3::from_rotation_z(a),
                DVec3::ZERO,
            ),
        );
    }
    join(
        &mut wheel,
        &moved(
            lathe(
                &[
                    v2(0.0, -0.18),
                    v2(0.20, -0.18),
                    v2(0.20, 0.18),
                    v2(0.0, 0.18),
                ],
                DVec3::ZERO,
                20,
            ),
            DMat3::from_rotation_x(PI * 0.5),
            DVec3::ZERO,
        ),
    );
    g.put(moved(
        wheel,
        DMat3::from_rotation_y(-0.35) * DMat3::from_rotation_z(0.2),
        v3(-5.95, -0.45, -0.05),
    ));

    // ---- Minerva, on the right ----
    let p = pose(MINERVA);
    let (body, b0) = posed(
        &PersonRecipe {
            body_fat: 0.24,
            ..PersonRecipe::woman(1912, 1.74, 64.0)
        },
        &p,
        5.9,
    )?;
    let turn = DMat3::from_rotation_y(0.62);
    let seat = turn * ((b0.hip[0] + b0.hip[1]) * 0.5);
    let by = v3(3.55, 2.0, 0.45) - seat;
    let b = b0.moved(turn, by);
    g.put(moved(body, turn, by));
    g.put(curls(&b, false));
    g.put(skirt(&b, -1.35, 1.25));
    g.put(bodice(&b));
    // globe, books, wreath
    g.put(lathe(
        &(0..=20)
            .map(|i| {
                let a = PI * (f64::from(i) / 20.0 - 0.5);
                v2((0.62 * a.cos()).max(0.0), 0.62 * a.sin())
            })
            .collect::<Vec<_>>(),
        v3(5.55, 0.15, -0.25),
        36,
    ));
    let mut books = PieceMesh::default();
    for (i, (w, t)) in [(0.9, 0.20), (0.8, 0.16), (0.72, 0.18)]
        .into_iter()
        .enumerate()
    {
        let y = -1.25 + 0.21 * i as f64;
        join(
            &mut books,
            &moved(
                crate::building_trim::soft_box(
                    v3(-w * 0.5, 0.0, -0.36),
                    v3(w * 0.5, t, 0.36),
                    0.02,
                ),
                DMat3::from_rotation_y(0.3 * i as f64 - 0.2),
                v3(6.35, y, 0.35),
            ),
        );
    }
    g.put(books);

    // fruit on the wall under the arch, a wreath at the foot
    for e in [-1.0, 1.0] {
        g.put(moved(
            festoon(2.6, 0.85),
            DMat3::from_rotation_z(e * -0.22),
            v3(e * 3.5, -0.62, 0.36),
        ));
        g.put(moved(
            wreath(0.52),
            DMat3::from_rotation_z(0.0),
            v3(e * 6.35, -1.05, 0.98),
        ));
    }

    // ---- rock and cloud under them ----
    let rock = |p: DVec3| {
        let mut d = egg(p, v3(-3.5, 0.55, -0.35), v3(2.0, 1.25, 1.05));
        for (c, r) in [
            ([3.5, 0.55, -0.35], [2.0, 1.25, 1.05]),
            ([-4.9, -0.65, 0.05], [1.5, 0.72, 0.95]),
            ([4.9, -0.65, 0.05], [1.5, 0.72, 0.95]),
            ([-2.3, 2.0, -0.6], [1.0, 0.9, 0.7]),
            ([2.3, 2.0, -0.6], [1.0, 0.9, 0.7]),
            ([0.0, 1.9, -0.35], [2.2, 0.85, 0.9]),
            ([-1.3, 2.7, -0.7], [0.7, 0.6, 0.5]),
            ([1.5, 2.8, -0.7], [0.8, 0.7, 0.5]),
        ] {
            d = blend(d, egg(p, DVec3::from(c), DVec3::from(r)), 0.35);
        }
        let n = (vnoise(p * 1.6) - 0.5) * 0.5 + (vnoise(p * 3.7 + 9.0) - 0.5) * 0.22;
        // stays behind the clock and on top of the arch
        let clock = 2.02 - p.x.hypot(p.y);
        // the arch it lies on, a circle through its feet
        let arch = 10.58 - p.x.hypot(p.y + 9.03);
        (d - n).max(clock).max(arch).max(-1.75 - p.y)
    };
    g.put(surface(
        &rock,
        v3(-6.8, -1.5, -1.7),
        v3(6.8, 3.9, 1.6),
        0.095,
    ));
    Ok(())
}

/// Cloth across a seated man's lap.
fn lap(a: &Marks) -> PieceMesh {
    let b = *a;
    let s = a.skull;
    let hips = (a.hip[0] + a.hip[1]) * 0.5;
    let f = move |p: DVec3| {
        let mut d = limb(p, b.hip[0], b.hip[1], 1.18 * s, 1.18 * s);
        for i in 0..2 {
            d = blend(
                d,
                limb(
                    p,
                    b.hip[i],
                    b.hip[i].lerp(b.knee[i], 0.62),
                    1.15 * s,
                    0.90 * s,
                ),
                0.5 * s,
            );
        }
        let h = p + DVec3::Y * 0.9 * s;
        d = blend(
            d,
            limb(
                h,
                b.hip[1],
                b.hip[1].lerp(b.knee[1], 0.6),
                0.95 * s,
                0.8 * s,
            ),
            0.6 * s,
        );
        let q = (p - hips) / s;
        let ahead = q.dot(((b.knee[0] + b.knee[1]) * 0.5 - hips).normalize());
        let fold = (q.x * 3.2 + q.y * 2.4 + 5.0 * vnoise(q * 0.7)).sin() * 0.5
            + (ahead * 6.0 + q.y * 3.0 + 3.0 * vnoise(q * 1.2)).sin() * 0.3;
        (d - (0.07 + 0.12 * fold) * s)
            .max(-(ahead + 1.4) * s)
            .max((q.y - 1.15) * s)
    };
    surface(
        &f,
        hips - v3(4.6, 3.8, 4.6) * s,
        hips + v3(4.6, 2.2, 4.6) * s,
        s * 0.10,
    )
}

/// Upper part of a gown on a seated woman, open at the neck and arms.
fn bodice(a: &Marks) -> PieceMesh {
    let b = *a;
    let s = a.skull;
    let f = move |p: DVec3| {
        let up = (b.neck - b.waist).normalize();
        let side = (b.shoulder[0] - b.shoulder[1]).normalize();
        let ahead = side.cross(up).normalize();
        let q = p - b.chest;
        let (x, y, z) = (q.dot(side) / s, q.dot(up) / s, q.dot(ahead) / s);
        let r = |p: DVec3, a: DVec3, b: DVec3, r0: f64, r1: f64| limb(p, a, b, r0 * s, r1 * s);
        let mut d = egg(v3(x, y, z), v3(0.0, 0.0, -0.05), v3(1.52, 1.75, 1.12)) * s;
        d = blend(d, r(p, b.waist, b.chest, 1.18, 1.25), 0.4 * s);
        for e in [-1.0, 1.0] {
            d = blend(
                d,
                egg(v3(x, y, z), v3(e * 0.68, -0.22, 0.86), v3(0.62, 0.60, 0.48)) * s,
                0.22 * s,
            );
        }
        for i in 0..2 {
            d = blend(
                d,
                r(
                    p,
                    b.shoulder[i],
                    b.shoulder[i].lerp(b.elbow[i], 0.42),
                    0.62,
                    0.50,
                ),
                0.25 * s,
            );
        }
        let fold = (x * 7.0 + (y + 0.6 * x.abs()) * 3.5 + 3.0 * vnoise(p / s * 0.8)).sin() * 0.5
            + (y * 5.0 - x.abs() * 4.0).sin() * 0.3;
        // round neckline
        let neck = 0.95 - x.hypot((y - 1.75) * 0.9);
        (d - (0.03 + 0.11 * fold) * s)
            .max(neck * s)
            .max((y - 1.9) * s)
    };
    let r = DVec3::splat(3.6 * s);
    surface(&f, a.chest - r, a.chest + r, s * 0.085)
}

const MERCURY: &str = "R humerus z 14; R humerus x -10; R forearm y -22; L humerus z -52; L humerus x -80; L forearm y -78; L grip 1.0; R grip 0.15; L femur x 14; L tibia x 24; L femur z 6; R femur x -3; lumbar_1 z 4; thoracic_6 z -5; cervical_5 y -26; cervical_5 x -8";
const HERCULES: &str = "L femur x -78; R femur x -70; L tibia x 62; R tibia x 88; L femur y 14; R femur y 10; R humerus z -48; R humerus x -30; R forearm y -30; R grip 1.0; L humerus z -30; L humerus x 25; L forearm y -20; lumbar_1 x 10; cervical_5 y 40; cervical_5 x -18";
const MINERVA: &str = "L femur x -80; R femur x -74; L tibia x 58; R tibia x 74; L femur y 4; R femur y 4; R humerus z -62; R humerus x -40; R forearm y -128; L humerus z -58; L humerus x -20; L forearm y -40; lumbar_1 x 8; cervical_5 x 14; cervical_5 y -12";

/// Part of the clock's radius that is glass; the rest is its stone ring.
pub const GLASS: f64 = 0.72;

/// Ring of the clock and its dial, `r` the outer radius of the stone ring, middle at `at`, looking
/// along +Z. Twelve discs with Roman numerals round a blue sun, gold hands at ten past ten.
pub fn tower_clock(m: &mut BuildingModel, at: DVec3, r: f64, stone: Stuff) {
    let bears = std::mem::replace(&mut m.bears, false);
    let tint = m.tint;
    let turned = |p: &[[f64; 2]], n: usize| {
        moved(
            lathe(
                &p.iter().map(|q| v2(q[0], q[1]) * r).collect::<Vec<_>>(),
                DVec3::ZERO,
                n,
            ),
            DMat3::from_rotation_x(PI * 0.5),
            DVec3::ZERO,
        )
    };
    let put = |m: &mut BuildingModel, p: PieceMesh, s: Stuff, t: f32| {
        m.tint = t;
        let id = m.shape(p, s);
        m.stand(id, at, 0.0);
    };
    // stone ring: lathe axis comes to lie along +Z
    put(
        m,
        turned(
            &[
                [0.70, -0.30],
                [1.0, -0.30],
                [1.0, 0.10],
                [0.97, 0.16],
                [0.90, 0.18],
                [0.86, 0.14],
                [0.82, 0.15],
                [0.76, 0.10],
                [0.73, 0.02],
                [0.70, 0.0],
                [0.70, -0.30],
            ],
            72,
        ),
        stone,
        tint,
    );
    // dial
    put(
        m,
        turned(
            &[[0.0, -0.10], [0.72, -0.10], [0.72, -0.06], [0.0, -0.06]],
            64,
        ),
        Stuff::GlazedTile,
        1.0,
    );
    let gold = |w: f64, a: f64| {
        turned(
            &[
                [a, -0.07],
                [a + w, -0.07],
                [a + w, -0.035],
                [a, -0.035],
                [a, -0.07],
            ],
            72,
        )
    };
    for (a, w) in [(0.695, 0.02), (0.395, 0.018), (0.12, 0.02)] {
        put(m, gold(w, a), Stuff::Gilt, 0.0);
    }
    let names = [
        "XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI",
    ];
    for (i, n) in names.iter().enumerate() {
        let a = TAU * i as f64 / 12.0;
        let c = v3(a.sin(), a.cos(), 0.0) * r * 0.555;
        let disc = turned(
            &[
                [0.0, -0.065],
                [0.118, -0.065],
                [0.118, -0.05],
                [0.0, -0.046],
            ],
            28,
        );
        put(
            m,
            moved(disc, DMat3::IDENTITY, c),
            Stuff::GlazedTile,
            2.0 + (i % 2) as f32,
        );
        put(
            m,
            moved(
                turned(
                    &[
                        [0.118, -0.07],
                        [0.138, -0.07],
                        [0.138, -0.035],
                        [0.118, -0.035],
                        [0.118, -0.07],
                    ],
                    28,
                ),
                DMat3::IDENTITY,
                c,
            ),
            Stuff::Gilt,
            0.0,
        );
        let text = moved(
            lettering(n, 0.125 * r, 0.006 * r),
            DMat3::IDENTITY,
            v3(0.0, -0.0625 * r, -0.047 * r),
        );
        // narrow figures, their feet towards the middle
        let squeeze = if n.len() > 2 { 0.62 } else { 0.85 };
        put(
            m,
            moved(
                text,
                DMat3::from_rotation_z(-a) * DMat3::from_diagonal(v3(squeeze, 1.0, 1.0)),
                c,
            ),
            Stuff::Gilt,
            0.0,
        );
    }
    // rays of the sun in the middle
    for i in 0..24 {
        let a = TAU * f64::from(i) / 24.0;
        let long = if i % 2 == 0 { 0.36 } else { 0.27 };
        let ray = plate(
            &[
                v2(-0.012, 0.12),
                v2(0.012, 0.12),
                v2(0.002, long),
                v2(-0.002, long),
            ]
            .map(|p| p * r),
            -0.062 * r,
            -0.050 * r,
            0.0,
        );
        put(
            m,
            moved(ray, DMat3::from_rotation_z(-a), DVec3::ZERO),
            Stuff::Gilt,
            0.0,
        );
    }
    for (long, wide, a, z) in [
        (0.36, 0.034, TAU * (10.0 + 10.0 / 60.0) / 12.0, 0.0),
        (0.56, 0.024, TAU * 10.0 / 60.0, 0.02),
    ] {
        let hand = plate(
            &[
                v2(-wide * 0.5, -0.12),
                v2(wide * 0.5, -0.12),
                v2(wide * 0.5, long * 0.55),
                v2(wide * 1.5, long * 0.72),
                v2(0.0, long),
                v2(-wide * 1.5, long * 0.72),
                v2(-wide * 0.5, long * 0.55),
            ]
            .map(|p| p * r),
            (z - 0.03) * r,
            (z - 0.015) * r,
            0.0,
        );
        put(
            m,
            moved(hand, DMat3::from_rotation_z(-a), DVec3::ZERO),
            Stuff::Gilt,
            0.0,
        );
    }
    put(
        m,
        turned(
            &[
                [0.0, -0.05],
                [0.05, -0.05],
                [0.045, 0.01],
                [0.02, 0.03],
                [0.0, 0.032],
            ],
            24,
        ),
        Stuff::Gilt,
        0.0,
    );
    m.tint = tint;
    m.bears = bears;
}

/// Curved, broken pediment that carries the group: the arch from the ring of the clock down to its
/// foot at `half` to each side, `drop` below the middle of the clock.
pub fn broken_arch(
    m: &mut BuildingModel,
    at: DVec3,
    half: f64,
    inner: f64,
    rise: f64,
    drop: f64,
    deep: f64,
    stuff: Stuff,
) {
    // circle through both feet and the ends at the clock
    let (x0, y0, x1, y1) = (half, -drop, inner, rise);
    let cy = ((x0 * x0 + y0 * y0) - (x1 * x1 + y1 * y1)) / (2.0 * (y0 - y1));
    let r = x0.hypot(y0 - cy);
    let (a0, a1) = ((y0 - cy).atan2(x0), (y1 - cy).atan2(x1));
    let k = half / 7.0;
    let prof: Vec<DVec2> = [
        [-1.6, -0.62],
        [0.0, -0.62],
        [0.0, -0.52],
        [0.10, -0.46],
        [0.14, -0.40],
        [0.46, -0.40],
        [0.46, -0.16],
        [0.52, -0.12],
        [0.62, 0.0],
        [0.62, 0.05],
        [-1.6, 0.05],
    ]
    .map(|p| v2(p[0] * k, p[1] * k))
    .to_vec();
    // wall behind the clock
    let o = [
        v2(-inner * 1.02, -drop - 0.01),
        v2(inner * 1.02, -drop - 0.01),
        v2(inner * 1.02, rise * 0.3),
        v2(-inner * 1.02, rise * 0.3),
    ];
    let id = m.shape(plate(&o, deep - 1.5 * k, deep - 0.9 * k, 0.0), stuff);
    m.stand(id, at, 0.0);
    let n = 7;
    for e in [-1.0, 1.0] {
        for i in 0..n {
            let a = |i: f64| a0 + (a1 - a0) * i / f64::from(n);
            let frames: Vec<crate::classical::Frame> = (0..=4)
                .map(|j| {
                    let t = a(f64::from(i) + f64::from(j) / 4.0);
                    crate::classical::Frame {
                        at: at + v3(e * r * t.cos(), cy + r * t.sin(), deep),
                        out: DVec3::Z,
                        up: v3(e * t.cos(), t.sin(), 0.0),
                    }
                })
                .collect();
            let f: Vec<_> = if e > 0.0 {
                frames.into_iter().rev().collect()
            } else {
                frames
            };
            m.once(run_profile(&prof, &f, false), stuff);
            // the wall under it
            let mut o: Vec<DVec2> = Vec::new();
            let (b0, b1) = (a(f64::from(i)), a(f64::from(i + 1)));
            let p = |t: f64| v2(e * (r - 0.6 * k) * t.cos(), cy + (r - 0.6 * k) * t.sin());
            o.extend([
                v2(p(b0).x, -drop - 0.01),
                v2(p(b1).x, -drop - 0.01),
                p(b1),
                p(b0),
            ]);
            o.iter_mut().for_each(|q| q.y = q.y.max(-drop - 0.01));
            if e > 0.0 {
                o.reverse();
            }
            if (o[0].x - o[1].x).abs() > 0.02 {
                let id = m.shape(plate(&o, deep - 1.5 * k, deep - 0.02, 0.0), stuff);
                m.stand(id, at, 0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_group_is_as_wide_as_published() {
        let mut m = BuildingModel::default();
        glory_of_commerce(&mut m, DVec3::ZERO, 1.0, Stuff::Limestone).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // 66 ft wide and 48 ft high with the arch under it (culturenow.org, "Hercules, Mercurius and
        // Minerva"); the article on the terminal gives 48 ft as the width, which photographs rule out
        let w = hi.x - lo.x;
        assert!((w / (66.0 * 0.3048) - 1.0).abs() < 0.10, "{w}");
        let foot = 13.0 * 0.3048 * 0.5 / GLASS * 0.96;
        assert!(((hi.y + foot) / (48.0 * 0.3048) - 1.0).abs() < 0.10, "{hi}");
    }

    #[test]
    fn the_clock_is_thirteen_feet() {
        let mut m = BuildingModel::default();
        tower_clock(&mut m, DVec3::ZERO, 6.5 * 0.3048 / GLASS, Stuff::Limestone);
        let (lo, hi) = m.bounds().unwrap();
        assert!(((hi.x - lo.x) * GLASS / (13.0 * 0.3048) - 1.0).abs() < 0.02);
    }
}
