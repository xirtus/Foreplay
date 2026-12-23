// SPDX-License-Identifier: MPL-2.0
//! The body every car of the train shares: teak sides, windows, doors, roof, ends, underframe
//! and bogies. The origin is the top of the rail under the middle of the car, `z` ahead.
//!
//! Main sizes are those published for the long bogie cars of the 1890s: 19.37 m over the body,
//! 12.5 m between bogie centres.

use crate::bogie::BogieSpec;
use crate::engine::beam;
use crate::letters::{on_side, write};
use crate::rooms::leaf;
use crate::look::{Finish, Kind, finish, of};
use crate::model::*;
use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use foreplay_crumple::shape::{Mesh, path};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Half the length of the body.
pub const HALF: f32 = 9.685;
/// Middles of the bogies.
pub const PIVOT: f32 = 6.25;
/// Outside of the side walls, and their inside before the panelling.
pub const OUT: f32 = 1.450;
pub const IN: f32 = 1.385;
/// Face of the panelling.
pub const FACE: f32 = 1.350;
pub const FLOOR: f32 = 1.250;
/// Window sill and head.
pub const SILL: f32 = 2.080;
pub const HEAD: f32 = 2.950;
/// Walls between the rooms and the entrance at each end.
pub const LOBBY: f32 = 8.560;
const WAIST: f32 = 2.020;
const EAVES: f32 = 3.300;
/// Middle of the doors.
const DOOR: f32 = 9.120;

/// Green-grey roof canvas.
const ROOF: Finish = finish(Kind::Canvas, 0.082, 0.108, 0.082);
/// Teak of the outside, redder than the inside's.
const TEAK: Finish = finish(Kind::Wood, 0.370, 0.108, 0.027);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pane {
    /// One big sheet that drops into the wall.
    Clear,
    /// A tall sheet below two small ventilators.
    Vented,
    /// Ground glass with a pattern, for washrooms.
    Etched,
}

/// A window in a side wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub z: f32,
    pub wide: f32,
    pub pane: Pane,
}

/// What differs outside from car to car.
#[derive(Clone, Debug, PartialEq)]
pub struct Shell {
    pub left: Vec<Window>,
    pub right: Vec<Window>,
    pub board: &'static str,
    pub title: &'static str,
    pub number: &'static str,
}

/// Outline of the roof from one eave to the crown.
fn roof(t: f32) -> Vec2 {
    // eaves, long lower curve, steep step, flat top
    const K: [[f32; 2]; 9] = [[1.545, 3.300], [1.530, 3.365], [1.420, 3.470], [1.240, 3.570], [1.040, 3.655], [0.930, 3.740], [0.820, 3.860], [0.560, 3.930], [0.0, 3.965]];
    let c = foreplay_crumple::shape::Curve::new(&K);
    Vec2::from(c.at(c.len() * t))
}

/// Runs `draw` on the left side and again on the right, turned about; it always works on the
/// wall at `+x`, and is told the factor for places along the car.
fn both(m: &mut Model, mut draw: impl FnMut(&mut Model, bool)) {
    m.within(Affine3A::IDENTITY, |m| draw(m, true));
    m.within(Affine3A::from_rotation_y(PI), |m| draw(m, false));
}

/// Half-round bead along the wall.
fn bead(y: f32, a: f32, b: f32, x: f32, r: f32) -> Mesh {
    let half: Vec<Vec2> = (0..=8).map(|i| { let t = -FRAC_PI_2 + PI * i as f32 / 8.0; Vec2::new(-r * 0.8 * t.cos(), r * t.sin()) }).rev().collect();
    moulding(&[v(x, y, a), v(x, y, b)], &half, Vec3::Y)
}

/// A flat ring of moulding round an opening in the wall at `x`.
pub(crate) fn frame(z: [f32; 2], y: [f32; 2], x0: f32, x1: f32, wide: f32, r: f32) -> Mesh {
    let (lo, hi) = (Vec2::new(z[0], y[0]), Vec2::new(z[1], y[1]));
    let w = Vec2::splat(wide);
    let mut hole = rect(lo, hi, r);
    hole.reverse();
    hole.reverse();
    plate_x(&rect(lo - w, hi + w, r + wide * 0.6), &[hole], x0, x1, 0.004)
}

impl Shell {
    /// Everything but the rooms; bones in the order of [`pose`].
    #[must_use]
    pub fn build(&self) -> Model {
        let mut m = Model::default();
        for k in 0..2 {
            m.new_bone(&format!("bogie {k}"));
            m.append(&BogieSpec::grand_express().build(), &format!("bogie {k} "), Affine3A::IDENTITY);
        }
        m.bone = 0;
        both(&mut m, |m, left| {
            let w: Vec<Window> = if left { self.left.clone() } else { self.right.iter().map(|w| Window { z: -w.z, ..*w }).collect() };
            self.side(m, w, left);
        });
        for ahead in [true, false] {
            end(&mut m, ahead);
        }
        top(&mut m);
        under(&mut m);
        m
    }

    fn side(&self, m: &mut Model, mut windows: Vec<Window>, left: bool) {
        windows.sort_by(|a, b| a.z.total_cmp(&b.z));
        // matchboards below the waist, between the doors
        let (a, b) = (-DOOR + 0.42, DOOR - 0.42);
        let n = ((b - a) / 0.088).round() as u32;
        let p = (b - a) / n as f32;
        let board = boxed(v(OUT - 0.018, 1.215, 0.0008), v(OUT, WAIST, p - 0.0008), 0.0055);
        m.many("match board", board, TEAK, (0..n).map(|k| shift(0.0, 0.0, a + p * k as f32)));
        m.put("side backing", boxed(v(IN, 1.10, a), v(OUT - 0.018, WAIST, b), 0.0), of::BLACK);
        m.put("side foot", boxed(v(OUT - 0.012, 1.165, a), v(OUT + 0.012, 1.222, b), 0.006), TEAK);
        // rails that run the whole length
        m.put("waist rail", boxed(v(OUT - 0.020, WAIST - 0.004, a), v(OUT + 0.010, WAIST + 0.050, b), 0.007), TEAK);
        m.put("waist bead", bead(WAIST + 0.062, a, b, OUT + 0.001, 0.010), TEAK);
        m.put("head rail", boxed(v(IN, HEAD + 0.012, -HALF), v(OUT + 0.004, HEAD + 0.060, HALF), 0.006), TEAK);
        for k in 0..8 {
            let l = 2.0 * HALF / 8.0;
            let z = -HALF + l * k as f32;
            m.put("letter board", boxed(v(IN, HEAD + 0.060, z + 0.0005), v(OUT, EAVES - 0.02, z + l - 0.0005), 0.002), TEAK);
        }
        for y in [HEAD + 0.075, EAVES - 0.045] {
            m.put("letter bead", bead(y, -HALF, HALF, OUT + 0.001, 0.007), of::GILT);
        }
        // between the windows: panels in frames, with a gilt line
        let mut free = vec![];
        let mut z = a;
        for w in &windows {
            free.push((z, w.z - w.wide * 0.5));
            z = w.z + w.wide * 0.5;
        }
        free.push((z, b));
        for (z0, z1) in free {
            m.put("side panel", boxed(v(IN, WAIST + 0.05, z0), v(OUT - 0.006, HEAD + 0.012, z1), 0.001), TEAK);
            let count = (((z1 - z0) / 0.75).round() as usize).max(1);
            let l = (z1 - z0) / count as f32;
            for k in 0..count {
                let (c0, c1) = (z0 + l * k as f32, z0 + l * (k + 1) as f32);
                if c1 - c0 < 0.12 {
                    m.put("side pilaster", boxed(v(OUT - 0.008, SILL + 0.01, c0 + 0.012), v(OUT + 0.004, HEAD - 0.01, c1 - 0.012), 0.004), TEAK);
                    continue;
                }
                m.put("side panel frame", frame([c0 + 0.060, c1 - 0.060], [SILL + 0.045, HEAD - 0.045], OUT - 0.007, OUT + 0.006, 0.042, 0.014), TEAK);
                let ring: Vec<Vec3> = rect(Vec2::new(c0 + 0.074, SILL + 0.059), Vec2::new(c1 - 0.074, HEAD - 0.059), 0.012).iter().map(|q| v(OUT - 0.0045, q.y, q.x)).collect();
                m.put("panel line", Mesh::sweep(&ring, &rect(Vec2::splat(-0.0035), Vec2::splat(0.0035), 0.0), true, true, |_| Vec3::X, |_| 1.0), of::GILT);
            }
        }
        for w in &windows {
            window(m, *w);
        }
        for s in [-1.0f32, 1.0] {
            door(m, s * DOOR, left);
        }
        // brass letters along the board and on the matchboards
        let long = 2.0 * HALF - 1.6;
        let chars = self.board.chars().count() as f32;
        let bare = crate::letters::width(self.board, 0.180, 0.0);
        let gap = ((long - bare) / (chars - 1.0)).clamp(0.02, 0.085);
        write(m, self.board, 0.180, gap, 0.011, of::GILT, on_side(true, OUT, (HEAD + EAVES) * 0.5 + 0.005, 0.0));
        for (t, z) in [(self.title, 4.6f32), (self.title, -4.6)] {
            // letters stand on a plate let into the boards
            let w = crate::letters::width(t, 0.150, 0.030);
            m.put("title plate", boxed(v(OUT - 0.004, 1.575, z - w * 0.5 - 0.07), v(OUT + 0.006, 1.825, z + w * 0.5 + 0.07), 0.004), TEAK);
            write(m, t, 0.150, 0.030, 0.007, of::GILT, on_side(true, OUT + 0.006, 1.70, z));
        }
        // the train's own sign in the middle: an oval wreath round the number
        let c = v(OUT, 1.64, 0.0);
        m.put("wreath plate", turned(c, Vec3::X, &[[0.0, 0.0], [0.0, 0.20], [0.008, 0.20], [0.014, 0.185], [0.012, 0.0]], 64).map(|p| v(p.x, c.y + (p.y - c.y) * 0.85, p.z * 1.25)), TEAK);
        let leaf = Mesh::grid(6, 8, |u, w| { let t = w * TAU; let r = (u * PI).sin() * 0.011; v(0.004 + r * 0.5 * t.sin().max(0.0), 0.052 * (u - 0.5), r * t.cos()) });
        m.many("wreath leaf", leaf, of::GILT, (0..40).flat_map(|k| { let t = (k as f32 + 0.5) / 40.0 * TAU; [-0.42f32, 0.42].map(|tilt| Affine3A::from_rotation_translation(Quat::from_rotation_x(t + tilt), c + v(0.012, 0.170 * 0.85 * t.cos(), 0.170 * 1.25 * t.sin()))) }));
        write(m, self.number, 0.105, 0.012, 0.007, of::GILT, on_side(true, OUT + 0.0125, 1.64, 0.0));
        // foot board under the doors and grab irons beside them
        for s in [-1.0f32, 1.0] {
            let z = s * DOOR;
            for (y, x) in [(0.62f32, 1.42f32), (0.93, 1.38)] {
                m.put("step board", boxed(v(x - 0.26, y - 0.03, z - 0.40), v(x, y, z + 0.40), 0.006), of::SLEEPER);
            }
            for e in [-0.36f32, 0.36] {
                m.put("step iron", pipe(&[v(1.16, 1.10, z + e), v(1.36, 0.88, z + e), v(1.40, 0.60, z + e), v(1.18, 0.58, z + e)], 0.05, 0.014), of::FRAME);
            }
            for e in [-0.42f32, 0.42] {
                m.put("grab iron", path_tube(&[v(OUT + 0.002, 1.42, z + e), v(OUT + 0.055, 1.46, z + e), v(OUT + 0.060, 1.62, z + e), v(OUT + 0.060, 2.30, z + e), v(OUT + 0.055, 2.52, z + e), v(OUT + 0.002, 2.56, z + e)], 0.0125), of::NICKEL);
                for y in [1.41f32, 2.57] {
                    m.put("grab foot", turned(v(OUT, y, z + e), Vec3::X, &[[0.0, 0.0], [0.0, 0.030], [0.008, 0.028], [0.016, 0.014], [0.016, 0.0]], 20), of::NICKEL);
                }
            }
        }
    }
}

fn path_tube(p: &[Vec3], r: f32) -> Mesh {
    Mesh::tube(&path(p, 0.02), r, 14)
}

fn window(m: &mut Model, w: Window) {
    let (z0, z1) = (w.z - w.wide * 0.5, w.z + w.wide * 0.5);
    // lining of the hole, right through the wall
    let ring = |g: f32| [[z0 + g, z1 - g], [SILL + g, HEAD - g]];
    let [z, y] = ring(0.030);
    m.put("window lining", frame(z, y, FACE - 0.005, OUT - 0.010, 0.030, 0.012), of::MAHOGANY);
    m.put("window moulding", frame(z, y, OUT - 0.012, OUT + 0.010, 0.034, 0.016), TEAK);
    // sash with its glass
    let [sz, sy] = ring(0.062);
    m.put("sash", frame(sz, sy, 1.402, 1.426, 0.034, 0.010), TEAK);
    let glass = if w.pane == Pane::Etched { of::ETCHED } else { of::GLASS };
    let mut top = sy[1] + 0.006;
    if w.pane == Pane::Vented {
        let bar = 2.70;
        m.put("sash bar", boxed(v(1.402, bar - 0.022, sz[0]), v(1.428, bar + 0.022, sz[1]), 0.004), TEAK);
        let mid = (sz[0] + sz[1]) * 0.5;
        m.put("sash bar", boxed(v(1.402, bar, mid - 0.018), v(1.428, sy[1], mid + 0.018), 0.004), TEAK);
        m.put("ventilator glass", boxed(v(1.412, bar, sz[0] - 0.006), v(1.417, top, sz[1] + 0.006), 0.0), of::ETCHED);
        top = bar;
    }
    m.put("window glass", boxed(v(1.412, sy[0] - 0.006, sz[0] - 0.006), v(1.417, top, sz[1] + 0.006), 0.0), glass);
    m.put("window sill", boxed(v(OUT - 0.010, SILL - 0.030, z0 - 0.02), v(OUT + 0.028, SILL - 0.004, z1 + 0.02), 0.006), TEAK);
    // brass lifts inside
    for e in [-0.25f32, 0.25] {
        if w.wide > 0.8 {
            m.put("sash lift", boxed(v(1.385, SILL + 0.066, w.z + e * w.wide - 0.030), v(1.404, SILL + 0.082, w.z + e * w.wide + 0.030), 0.005), of::BRASS);
        }
    }
}

fn door(m: &mut Model, z: f32, left: bool) {
    let (z0, z1) = (z - 0.36, z + 0.36);
    // posts, leaf set back a little, its boards, panel and light
    for e in [z0 - 0.055, z1] {
        m.put("door post", boxed(v(IN, 1.17, e), v(OUT + 0.004, HEAD + 0.02, e + 0.055), 0.006), TEAK);
    }
    let x = OUT - 0.030;
    let far = z.signum();
    m.hang(Way::Side(left), [v(x - 0.045, 1.215, z0), v(x, 2.98, z1)], v(x, 0.0, z + far * 0.36), -far * 1.45, false, |m| {
        let p = 0.62 / 7.0;
        m.many("door board", boxed(v(x - 0.014, 1.26, 0.0006), v(x, 1.99, p - 0.0006), 0.005), TEAK, (0..7).map(|k| shift(0.0, 0.0, z - 0.31 + p * k as f32)));
        m.put("door leaf", boxed(v(x - 0.045, 1.215, z0), v(x - 0.012, 2.05, z1), 0.002), TEAK);
        m.put("door frame", frame([z - 0.235, z + 0.235], [2.12, 2.86], x - 0.045, x + 0.004, 0.115, 0.03), TEAK);
        m.put("door glass", boxed(v(x - 0.024, 2.10, z - 0.25), v(x - 0.019, 2.88, z + 0.25), 0.0), of::ETCHED);
        m.put("door kick plate", boxed(v(x, 1.27, z - 0.30), v(x + 0.003, 1.37, z + 0.30), 0.001), of::BRASS);
        let h = z - z.signum() * 0.27;
        m.put("door plate", boxed(v(x, 1.98, h - 0.022), v(x + 0.004, 2.10, h + 0.022), 0.002), of::BRASS);
        m.put("door handle", turned(v(x + 0.002, 2.04, h), Vec3::X, &[[0.0, 0.0], [0.0, 0.015], [0.03, 0.010], [0.045, 0.012], [0.05, 0.0]], 16).with(&path_tube(&[v(x + 0.045, 2.04, h), v(x + 0.050, 2.035, h + z.signum() * 0.05), v(x + 0.045, 2.03, h + z.signum() * 0.11)], 0.009)), of::BRASS);
        for y in [1.42f32, 2.0, 2.78] {
            let e = z + z.signum() * 0.36;
            m.put("door hinge", rod(v(x + 0.004, y - 0.045, e), v(x + 0.004, y + 0.045, e), 0.009), of::BRASS);
        }
    });
}

/// End wall with the way through, its bellows, buffers and the ladder.
fn end(m: &mut Model, ahead: bool) {
    m.within(if ahead { Affine3A::IDENTITY } else { Affine3A::from_rotation_y(PI) }, |m| {
        // outline follows the roof
        let mut o: Vec<Vec2> = vec![Vec2::new(-OUT, 1.10), Vec2::new(OUT, 1.10), Vec2::new(OUT, EAVES)];
        o.extend((2..=20).map(|i| { let q = roof(i as f32 / 20.0); Vec2::new(q.x.min(OUT), q.y.min(3.42) - 0.02) }));
        o.extend((2..20).rev().map(|i| { let q = roof(i as f32 / 20.0); Vec2::new(-q.x.min(OUT), q.y.min(3.42) - 0.02) }));
        o.push(Vec2::new(-OUT, EAVES));
        let hole = rect(Vec2::new(-0.40, 1.23), Vec2::new(0.40, 3.20), 0.04);
        m.put("end wall", plate(&o, &[hole], 0.04, 0.002).moved(v(0.0, 0.0, HALF - 0.04)), TEAK);
        // the way through: a glazed door under a fixed board
        m.put("end door head", boxed(v(-0.40, 3.02, HALF - 0.035), v(0.40, 3.20, HALF - 0.005), 0.003), TEAK);
        let (w, z) = (0.396, HALF - 0.020);
        m.hang(Way::End(ahead), [v(-w, FLOOR, z - 0.016), v(w, 3.0, z + 0.016)], v(-w, 0.0, z), 1.45, false, |m| m.within(shift(0.0, 0.0, z), |m| leaf(m, w, TEAK)));
        for s in [-1.0f32, 1.0] {
            let c = s * 0.93;
            for (y0, y1) in [(1.30f32, 1.96f32), (2.10, 3.18)] {
                let (lo, hi) = (Vec2::new(c - 0.40, y0), Vec2::new(c + 0.40, y1));
                m.put("end panel frame", plate(&rect(lo - 0.05, hi + 0.05, 0.03), &[rect(lo, hi, 0.02)], 0.012, 0.004).moved(v(0.0, 0.0, HALF)), TEAK);
            }
            m.put("end lamp iron", boxed(v(s * 1.18 - 0.02, 2.55, HALF), v(s * 1.18 + 0.02, 2.72, HALF + 0.05), 0.006), of::FRAME);
        }
        // bellows: leather folds in a frame that hangs on the next car's
        let folds = 5;
        let deep = 0.33;
        let ring = |g: f32| rect(Vec2::new(-0.47 - g, 1.17 - g), Vec2::new(0.47 + g, 3.27 + g), 0.10);
        let count = ring(0.0).len();
        let g = Mesh::grid(folds * 6, count, |a, b| {
            let t = a * folds as f32;
            let out = 0.085 * (1.0 - (2.0 * (t - t.floor()) - 1.0).abs()).powf(0.75);
            let q = ring(out)[(b * count as f32).round() as usize % count];
            v(q.x, q.y, HALF + 0.02 + deep * a)
        });
        m.put("bellows", g.flipped(), finish(Kind::Leather, 0.030, 0.024, 0.020));
        m.put("bellows frame", plate(&rect(Vec2::new(-0.58, 1.06), Vec2::new(0.58, 3.38), 0.12), &[rect(Vec2::new(-0.44, 1.20), Vec2::new(0.44, 3.24), 0.08)], 0.035, 0.004).moved(v(0.0, 0.0, HALF + 0.34)), of::FRAME);
        m.put("gangway plate", boxed(v(-0.40, 1.225, HALF - 0.05), v(0.40, 1.24, HALF + 0.38), 0.004), of::STEEL);
        // ladder to the roof on one side
        let mut l = Mesh::default();
        for x in [0.78f32, 1.08] {
            l.add(&path_tube(&[v(x, 1.12, HALF + 0.07), v(x, 3.36, HALF + 0.07), v(x, 3.62, HALF - 0.04), v(x, 3.78, HALF - 0.40)], 0.013));
        }
        for k in 0..9 {
            l.add(&rod(v(0.78, 1.30 + k as f32 * 0.24, HALF + 0.07), v(1.08, 1.30 + k as f32 * 0.24, HALF + 0.07), 0.010));
        }
        m.put("end ladder", l, of::FRAME);
        beam(m, v(0.0, 0.0, HALF + 0.02), true, of::FRAME);
    });
}

/// Roof in canvas over boards, with rails, ventilators and lamp hoods.
fn top(m: &mut Model) {
    let (n, k) = (56, 60);
    let long = HALF + 0.10;
    let skin = Mesh::grid(k, n, |a, b| {
        let z = -long + 2.0 * long * a;
        let t = 1.0 - (2.0 * b - 1.0).abs();
        let q = roof(t);
        // the ends slope down over the lobbies
        let e = ((z.abs() - (long - 0.75)) / 0.75).clamp(0.0, 1.0);
        let drop = (q.y - 3.42).max(0.0) * (1.0 - (1.0 - e.powf(2.2)).max(0.0).sqrt());
        v(q.x * if b < 0.5 { -1.0 } else { 1.0 }, q.y - drop, z)
    });
    m.put("roof", skin.thick(0.018), ROOF);
    // drip rail along the eaves
    for s in [-1.0f32, 1.0] {
        m.put("roof cornice", boxed(v(s * 1.505 - 0.055, EAVES - 0.030, -HALF - 0.09), v(s * 1.505 + 0.050, EAVES + 0.010, HALF + 0.09), 0.012), TEAK);
        m.put("gutter", rod(v(s * 1.556, EAVES + 0.004, -HALF - 0.10), v(s * 1.556, EAVES + 0.004, HALF + 0.10), 0.013), of::GILT);
        // rope rails on turned posts
        let x = s * 0.72;
        for y in [4.03f32, 4.10] {
            m.put("roof rail", rod(v(x, y, -HALF + 0.9), v(x, y, HALF - 0.9), 0.009), of::BRASS);
        }
        m.many("roof post", turned(v(x, 3.87, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.026], [0.02, 0.022], [0.03, 0.010], [0.14, 0.008], [0.15, 0.015], [0.172, 0.015], [0.18, 0.008], [0.215, 0.008], [0.222, 0.015], [0.242, 0.013], [0.25, 0.0]], 12), of::BRASS, along(v(0.0, 0.0, -HALF + 0.95), v(0.0, 0.0, HALF - 0.95), 1.36).map(Affine3A::from_translation));
    }
    // walkway boards, ventilators and lamp chimneys along the middle
    for x in [-0.15f32, 0.0, 0.15] {
        m.put("walkway", boxed(v(x - 0.068, 4.005, -HALF + 0.8), v(x + 0.068, 4.028, HALF - 0.8), 0.004), of::SLEEPER);
    }
    m.many("walkway bearer", boxed(v(-0.26, 3.955, -0.025), v(0.26, 4.005, 0.025), 0.004), of::SLEEPER, along(v(0.0, 0.0, -HALF + 0.9), v(0.0, 0.0, HALF - 0.9), 1.1).map(Affine3A::from_translation));
    let hood = turned(v(0.0, 0.0, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.085], [0.015, 0.085], [0.020, 0.055], [0.080, 0.055], [0.085, 0.095], [0.105, 0.100], [0.135, 0.070], [0.150, 0.030], [0.165, 0.028], [0.180, 0.0]], 28);
    m.many("lamp hood", hood, ROOF, (0..9).map(|k| shift(0.44, 3.93, -7.2 + 1.8 * k as f32)));
    let vent = turned(v(0.0, 0.10, -0.16), Vec3::Z, &[[0.0, 0.0], [0.0, 0.070], [0.05, 0.070], [0.09, 0.045], [0.23, 0.045], [0.27, 0.070], [0.32, 0.070], [0.32, 0.0]], 24).with(&rod(v(0.0, 0.0, 0.0), v(0.0, 0.08, 0.0), 0.035));
    m.many("roof ventilator", vent, ROOF, (0..8).map(|k| shift(-0.44, 3.93, -6.3 + 1.8 * k as f32)));
}

/// Sole bars, truss rods, tanks, brake gear.
fn under(m: &mut Model) {
    for s in [-1.0f32, 1.0] {
        m.put("sole bar", boxed(v(s * 1.30 - 0.045, 1.00, -HALF + 0.02), v(s * 1.30 + 0.045, 1.21, HALF - 0.02), 0.006), of::FRAME);
        m.many("rivet", rivet(0.012), of::FRAME, along(v(s * 1.345, 1.03, -HALF + 0.1), v(s * 1.345, 1.03, HALF - 0.1), 0.24).chain(along(v(s * 1.345, 1.18, -HALF + 0.1), v(s * 1.345, 1.18, HALF - 0.1), 0.24)).map(move |p| onto(p, v(s, 0.0, 0.0))));
        // truss: two posts and a tie rod with a turnbuckle
        m.put("truss rod", pipe(&[v(s * 1.22, 1.02, -4.6), v(s * 1.22, 0.52, -1.7), v(s * 1.22, 0.52, 1.7), v(s * 1.22, 1.02, 4.6)], 0.06, 0.020), of::FRAME);
        m.put("turnbuckle", turned(v(s * 1.22, 0.52, -0.16), Vec3::Z, &[[0.0, 0.0], [0.0, 0.032], [0.03, 0.040], [0.29, 0.040], [0.32, 0.032], [0.32, 0.0]], 6), of::FRAME);
        for z in [-1.7f32, 1.7] {
            m.put("truss post", boxed(v(s * 1.22 - 0.04, 0.53, z - 0.035), v(s * 1.22 + 0.04, 1.02, z + 0.035), 0.012).with(&boxed(v(s * 1.22 - 0.055, 0.50, z - 0.06), v(s * 1.22 + 0.055, 0.54, z + 0.06), 0.012)), of::FRAME);
        }
        // gas for the lamps in two long tanks
        m.put("gas tank", turned_smooth(v(s * 0.66, 0.74, -3.55), Vec3::Z, &[[0.0, 0.0], [0.03, 0.12], [0.10, 0.18], [0.16, 0.19]], 10, 36).with(&turned(v(s * 0.66, 0.74, -3.39), Vec3::Z, &[[0.0, 0.19], [2.1, 0.19]], 36)).with(&turned_smooth(v(s * 0.66, 0.74, -1.29), Vec3::Z, &[[0.0, 0.19], [0.06, 0.18], [0.13, 0.12], [0.16, 0.0]], 10, 36)), of::FRAME);
        for z in [-3.0f32, -1.7] {
            m.put("tank strap", turned(v(s * 0.66, 0.74, z), Vec3::Z, &[[0.0, 0.189], [0.0, 0.198], [0.05, 0.198], [0.05, 0.189]], 36).with(&boxed(v(s * 0.66 - 0.20, 0.74, z), v(s * 0.66 - 0.185, 1.05, z + 0.05), 0.002)).with(&boxed(v(s * 0.66 + 0.185, 0.74, z), v(s * 0.66 + 0.20, 1.05, z + 0.05), 0.002)), of::FRAME);
        }
        m.put("battery box", boxed(v(s * 0.80 - 0.28, 0.56, 2.3), v(s * 0.80 + 0.28, 1.0, 3.5), 0.015), of::FRAME);
        m.put("battery latch", boxed(v(s * 0.80 + s * 0.28 - 0.01, 0.86, 2.85), v(s * 0.80 + s * 0.28 + 0.01, 0.94, 2.95), 0.003), of::IRON);
    }
    m.put("brake cylinder", turned(v(0.0, 0.80, 0.35), Vec3::Z, &[[0.0, 0.0], [0.0, 0.19], [0.03, 0.19], [0.03, 0.165], [0.42, 0.165], [0.42, 0.19], [0.45, 0.19], [0.47, 0.06], [0.75, 0.05], [0.75, 0.0]], 36), of::FRAME);
    m.put("brake pull rod", rod(v(0.10, 0.70, -5.0), v(0.10, 0.70, 5.0), 0.016), of::FRAME);
    m.put("train pipe", rod(v(-0.36, 0.98, -HALF), v(-0.36, 0.98, HALF), 0.026), of::FRAME);
    for z in [-PIVOT, PIVOT] {
        m.put("body bolster", boxed(v(-1.28, 0.99, z - 0.19), v(1.28, 1.20, z + 0.19), 0.02), of::FRAME);
    }
    for k in 0..12 {
        let z = -8.8 + 1.6 * k as f32;
        m.put("floor beam", boxed(v(-1.28, 1.08, z - 0.04), v(1.28, 1.20, z + 0.04), 0.004), of::FRAME);
    }
    m.put("under floor", boxed(v(-IN, 1.20, -HALF + 0.03), v(IN, 1.222, HALF - 0.03), 0.0), of::FRAME);
}

/// Bones when the car has rolled this far, its bogies turned by `swivel` (front, back).
#[must_use]
pub fn pose(rolled: f32, swivel: [f32; 2]) -> Vec<Affine3A> {
    let mut out = vec![Affine3A::IDENTITY];
    for (z, s) in [PIVOT, -PIVOT].into_iter().zip(swivel) {
        let b = stand(v(0.0, 0.0, z), s);
        out.push(b);
        out.extend(BogieSpec::grand_express().pose(rolled)[1..].iter().map(|w| b * *w));
    }
    out
}

/// Which way a wall faces inside a car: frames whose `x` runs along the wall and `z` out of it.
#[must_use]
pub fn wall(left: bool, z: f32) -> Affine3A {
    let s = if left { 1.0f32 } else { -1.0 };
    Affine3A::from_rotation_translation(Quat::from_rotation_y(-s * FRAC_PI_2), v(s * (FACE + 0.030), 0.0, z))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_body_is_sound_and_keeps_to_its_gauge() {
        let w = vec![Window { z: 0.0, wide: 1.2, pane: Pane::Clear }, Window { z: 1.4, wide: 0.7, pane: Pane::Vented }, Window { z: -1.3, wide: 0.6, pane: Pane::Etched }];
        let s = Shell { left: w.clone(), right: w, board: "GRAND EXPRESS DAMASK", title: "SALOON CAR", number: "12" };
        let m = s.build();
        assert_eq!(m.bones.len(), pose(0.0, [0.0; 2]).len() + m.doors.len());
        assert_eq!(m.doors.len(), 6);
        assert_eq!(m.faults(), Vec::<String>::new());
        let (lo, hi) = m.bounds("");
        assert!(hi.x < 1.60 && lo.x > -1.60 && hi.y < 4.28, "{lo} {hi}");
        // nothing solid stands in a window
        let (blo, bhi) = m.bounds("window glass");
        assert!(bhi.x - blo.x > 2.8);
    }
}
