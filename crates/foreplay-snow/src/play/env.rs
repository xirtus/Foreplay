//! The clearing: conifers with their snow load, a log cabin, targets, and what a snowball can hit.
use super::build::{Build, Dice, spray};
use super::c3;
use crate::render::{Inst, Mat, MeshId, Renderer, StandDesc};
use crate::{Snow, util::Rng};
use bevy_math::{EulerRot, Quat, Vec2, Vec3};

const UP: Vec3 = Vec3::Y;

#[derive(Clone, Debug)]
pub struct Tree {
    pub x: f32,
    pub z: f32,
    pub h: f32,
    pub r: f32,
    pub y: f32,
    /// its snow pillows, as indices into [`Env::pillows`]
    pub pillows: Vec<usize>,
}
#[derive(Clone, Copy, Debug)]
pub enum Solid {
    Block {
        lo: Vec3,
        hi: Vec3,
    },
    Post {
        x: f32,
        z: f32,
        r: f32,
        y0: f32,
        y1: f32,
        tree: Option<usize>,
    },
    Board {
        c: Vec3,
        n: Vec3,
        r: f32,
    },
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Surface {
    Wood,
    Board,
    Trunk(Option<usize>),
    Bough(usize),
}
#[derive(Clone, Copy, Debug)]
pub struct Touch {
    /// share of the way along the path
    pub t: f32,
    pub p: Vec3,
    pub n: Vec3,
    pub what: Surface,
}
#[derive(Clone, Copy, Debug)]
struct Splat {
    age: f32,
    r: f32,
    n: Vec3,
    kg: f32,
    slide: f32,
    i: Inst,
}
#[derive(Debug)]
struct Shown {
    pillows: usize,
    draws: Vec<crate::render::Draw>,
    splats: Vec<MeshId>,
}
#[derive(Debug)]
pub struct Env {
    pub trees: Vec<Tree>,
    pub solids: Vec<Solid>,
    pub lamp: Vec3,
    smoke: Vec3,
    pub pillows: Vec<Inst>,
    home: Vec<Inst>,
    /// pillows that changed since they were last drawn
    fell: Vec<usize>,
    stands: [(Vec<Inst>, Vec<[f32; 2]>); 3],
    near_spans: Vec<[std::ops::Range<usize>; 3]>,
    far_spans: Vec<(f32, [std::ops::Range<usize>; 3])>,
    near_len: [usize; 3],
    wood: Build,
    stone: Build,
    panes: Build,
    posts: Build,
    boards: Build,
    ice: Build,
    roof: crate::volume::Mesh,
    splats: [Vec<Splat>; 5],
    shown: Option<Shown>,
}
const SPLATS: usize = 70;
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn inst(p: Vec3, r: f32, q: Quat, s: [f32; 3], tone: f32) -> Inst {
    Inst {
        pr: [p.x, p.y, p.z, r],
        q: q.to_array(),
        s: [s[0], s[1], s[2], tone],
    }
}

impl Env {
    fn empty() -> Self {
        Self {
            trees: vec![],
            solids: vec![],
            lamp: Vec3::ZERO,
            smoke: Vec3::ZERO,
            pillows: vec![],
            home: vec![],
            fell: vec![],
            stands: Default::default(),
            near_spans: vec![],
            far_spans: vec![],
            near_len: [0; 3],
            wood: Build::default(),
            stone: Build::default(),
            panes: Build::default(),
            posts: Build::default(),
            boards: Build::default(),
            ice: Build::default(),
            roof: Default::default(),
            splats: Default::default(),
            shown: None,
        }
    }

    /// A forest without the clearing's cabin or targets. Sites give local
    /// (x, z, height) in metres. Only these near trees carry snow or collide.
    pub fn grove(s: &Snow, sites: &[(f32, f32, f32)]) -> Env {
        let mut e = Self::empty();
        let mut r = Dice(4242);
        for &(x, z, h) in sites {
            if x.is_finite() && z.is_finite() && h.is_finite() && h > 0.0 {
                e.near_tree(s, &mut r, x, z, h);
            }
        }
        e.distant_forest(&mut r);
        e
    }

    pub fn new(s: &mut Snow) -> Env {
        let mut e = Self::empty();
        e.forest(s);
        e.cabin(s);
        e.targets(s);
        e
    }
    /// Static clearing geometry for offline rendering in the same world frame.
    /// The meshes are logs and trim, foundation, window glass, snow and icicles.
    /// Each vertex contains position, normal and two material parameters.
    pub fn cabin_meshes(&self) -> [&crate::volume::Mesh; 5] {
        [
            &self.wood.m,
            &self.stone.m,
            &self.panes.m,
            &self.roof,
            &self.ice.m,
        ]
    }

    fn counts(&self) -> [usize; 3] {
        [0, 1, 2].map(|k| self.stands[k].0.len())
    }
    fn tree(&mut self, r: &mut Dice, x: f32, z: f32, h: f32, near: bool, y: f32) -> Tree {
        let mut t = Tree {
            x,
            z,
            h,
            r: h * 0.235,
            y,
            pillows: vec![],
        };
        let base = if near { [999.0, 0.0] } else { [x, z] };
        let mut put = |k: usize, i: Inst| {
            let s = &mut self.stands[k];
            s.0.push(i);
            s.1.push(base);
            s.0.len() - 1
        };
        let w = h * 0.024 + 0.03;
        put(
            1,
            inst(
                Vec3::new(x, y - 0.3, z),
                1.0,
                Quat::IDENTITY,
                [w, h + 0.3, w],
                r.r(),
            ),
        );
        let whorls = (h * if near { 2.9 } else { 1.5 }).round() as i32;
        let mut ga = r.r() * 6.0;
        for w in 0..whorls {
            let f = lerp(0.10, 0.985, (w as f32 + 0.2 * r.r()) / whorls as f32);
            let len = t.r * (1.0 - f).powf(0.82) * (1.05 + 0.25 * r.r()) + 0.16;
            for _ in 0..if near { 5 } else { 4 } {
                ga += 2.399 + r.r() * 0.3;
                let l = len * (0.72 + 0.42 * r.r());
                let droop = lerp(0.62, -0.50, f) + r.r() * 0.15;
                let dir = Vec2::new(ga.cos(), ga.sin());
                let heading = dir.x.atan2(dir.y);
                let at = |u: f32, up: f32| {
                    Vec3::new(
                        x + dir.x * l * u,
                        y + f * h - droop * l * u * u + 0.10 * l * u + up,
                        z + dir.y * l * u,
                    )
                };
                let sg = ((l / if near { 0.24 } else { 0.5 }).round() as i32).max(if near {
                    3
                } else {
                    2
                });
                for s in 0..sg {
                    let u = (s as f32 + 0.55) / sg as f32;
                    let size = if near { 0.34 } else { 0.6 }
                        * lerp(0.75, 1.15, 1.0 - (u - 0.5).abs())
                        * (0.6 + 0.5 * l / t.r);
                    for q in -1..=1 {
                        if q == 0 && s < sg - 1 && (!near || s % 2 == 1) {
                            continue;
                        }
                        let yaw = heading + q as f32 * (0.95 + 0.25 * r.r());
                        let pitch =
                            std::f32::consts::FRAC_PI_2 + droop * u * 1.1 + 0.18 + 0.2 * r.r();
                        let turn = Quat::from_euler(EulerRot::YXZ, yaw, pitch, (r.r() - 0.5) * 0.5);
                        put(0, inst(at(u, 0.0), size, turn, [0.52, 1.0, 1.0], r.r()));
                    }
                }
                if r.r() < if near { 0.62 } else { 0.85 } && l > 0.25 {
                    let u = 0.62 + 0.2 * r.r();
                    let q = Quat::from_euler(EulerRot::YXZ, heading, droop * u * 1.3, 0.0);
                    let size = l * (0.20 + 0.10 * r.r());
                    let s = [0.50 + 0.25 * r.r(), 0.20 + 0.10 * r.r(), 1.5];
                    t.pillows
                        .push(put(2, inst(at(u, 0.035), size, q, s, r.r())));
                    if near && l > 0.6 {
                        let u = 0.34 + 0.12 * r.r();
                        let size = l * (0.15 + 0.07 * r.r());
                        let s = [0.55 + 0.3 * r.r(), 0.22 + 0.1 * r.r(), 1.3];
                        t.pillows.push(put(2, inst(at(u, 0.03), size, q, s, r.r())));
                    }
                }
            }
        }
        for k in 0..6 {
            let q = Quat::from_euler(EulerRot::YXZ, k as f32 * 1.05, -0.12 - 0.25 * r.r(), 0.0);
            put(
                0,
                inst(
                    Vec3::new(x, y + h * 0.93, z),
                    if near { 0.42 } else { 0.7 },
                    q,
                    [0.34, 1.0, 1.0],
                    r.r(),
                ),
            );
        }
        t
    }
    fn forest(&mut self, s: &Snow) {
        let mut r = Dice(4242);
        let free = |x: f32, z: f32| {
            let d = x.hypot(z);
            d > 9.5
                && !(x > -13.0 && x < -2.0 && z < -8.0)
                && (x + 5.0).abs() + (z + 5.0).abs() * 0.3 > 3.2
                && !(x < -5.0 && z > -2.0 && (x * -0.88 + z * 0.47) > 8.0 && d < 19.0)
        };
        for _ in 0..900 {
            if self.trees.len() == 21 {
                break;
            }
            let a = r.r() * 6.283;
            let d = lerp(10.2, 18.8, r.r().sqrt());
            let (x, z) = (a.cos() * d, a.sin() * d);
            if !free(x, z) || self.trees.iter().any(|t| (t.x - x).hypot(t.z - z) < 2.5) {
                continue;
            }
            let h = lerp(4.2, 8.5, r.r());
            self.near_tree(s, &mut r, x, z, h);
        }
        self.distant_forest(&mut r);
    }

    fn near_tree(&mut self, s: &Snow, r: &mut Dice, x: f32, z: f32, h: f32) {
        let start = self.counts();
        let t = self.tree(r, x, z, h, true, s.f.ground_h(x, z));
        let end = self.counts();
        self.near_spans
            .push(std::array::from_fn(|i| start[i]..end[i]));
        self.solids.push(Solid::Post {
            x,
            z,
            r: h * 0.02 + 0.04,
            y0: -9.0,
            y1: t.y + h,
            tree: Some(self.trees.len()),
        });
        self.trees.push(t);
    }

    fn distant_forest(&mut self, r: &mut Dice) {
        self.near_len = self.counts();
        self.pillows = self.stands[2].0.clone();
        self.home = self.pillows.clone();
        for _ in 0..120 {
            let a = r.r() * 6.283;
            let d = 23.0 + 62.0 * r.r().powf(1.3);
            let (x, z) = (a.cos() * d, a.sin() * d);
            if ((x + 6.0).atan2(z - 4.0) - 2.2).abs() < 0.30 && d < 70.0 {
                continue; // the view down the valley stays open
            }
            let h = lerp(6.0, 14.0, r.r());
            let n = self.counts();
            self.tree(r, x, z, h, false, 0.0);
            let end = self.counts();
            self.far_spans
                .push((a, std::array::from_fn(|i| n[i]..end[i])));
        }
        self.far_spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    fn cabin(&mut self, s: &mut Snow) {
        let (cx, cz, w, d) = (-7.0f32, -14.1f32, 5.6f32, 4.4f32);
        let y0 = s.f.ground_h(cx, cz + d / 2.0) + 0.12;
        let (h, r) = (2.55f32, 0.125f32);
        let mut rn = Dice(7);
        let v = Vec3::new;
        let no = Quat::IDENTITY;
        let (b, p, ice) = (&mut self.stone, &mut self.wood, &mut self.ice);
        b.cuboid(v(cx, y0 - 0.25, cz), v(w + 0.5, 0.5, d + 0.5), no, 9.0, 0.8);
        let door = [-0.45, 0.45, 0.0, 2.02];
        let wins = [[-2.15, -1.0, 0.85, 1.85], [1.0, 2.15, 0.85, 1.85]];
        let rows = (h / (r * 1.82)).floor() as i32;
        for i in 0..rows {
            let y = y0 + r + i as f32 * r * 1.82;
            let mut e = || 0.22 + 0.1 * rn.r();
            let mut segs = vec![[-w / 2.0 - e(), w / 2.0 + e()]];
            for o in [door, wins[0], wins[1]] {
                if y - y0 > o[2] - 0.02 && y - y0 < o[3] + 0.06 {
                    segs = segs
                        .into_iter()
                        .flat_map(|[a, b]| {
                            if o[0] < b && o[1] > a {
                                vec![[a, o[0]], [o[1], b]]
                            } else {
                                vec![[a, b]]
                            }
                        })
                        .collect();
                }
            }
            for [a, b] in segs {
                if b - a > 0.05 {
                    p.log(
                        v(cx + a, y, cz + d / 2.0),
                        v(cx + b, y, cz + d / 2.0),
                        r * (0.94 + 0.1 * rn.r()),
                        8.0,
                        0.9,
                    );
                }
            }
            let mut e = || 0.22 + 0.1 * rn.r();
            p.log(
                v(cx - w / 2.0 - e(), y, cz - d / 2.0),
                v(cx + w / 2.0 + e(), y, cz - d / 2.0),
                r,
                8.0,
                0.9,
            );
            for s in [-1.0, 1.0] {
                let mut e = || 0.22 + 0.1 * rn.r();
                let (x, y) = (cx + s * w / 2.0, y + r * 0.9);
                let (a, b) = (v(x, y, cz - d / 2.0 - e()), v(x, y, cz + d / 2.0 + e()));
                p.log(a, b, r * (0.95 + 0.08 * rn.r()), 8.0, 0.9);
            }
        }
        let (top, rise, ov) = (y0 + rows as f32 * r * 1.82 + 0.05, 1.75f32, 0.62f32);
        for zz in [cz - d / 2.0, cz + d / 2.0] {
            for i in 0..7 {
                let y = top + r + i as f32 * r * 1.82;
                let a = (w / 2.0) * (1.0 - (y - top) / rise);
                if a > 0.15 {
                    p.log(v(cx - a, y, zz), v(cx + a, y, zz), r, 8.0, 0.85);
                }
            }
        }
        let sl = rise.atan2(w / 2.0 + 0.05);
        let l = rise.hypot(w / 2.0) + ov;
        let (sn, cs) = sl.sin_cos();
        for s in [-1.0, 1.0] {
            p.cuboid(
                v(cx + s * l / 2.0 * cs, top + rise + 0.16 - l / 2.0 * sn, cz),
                v(l, 0.07, d + 2.0 * ov),
                Quat::from_rotation_z(-s * sl),
                8.0,
                0.8,
            );
            for i in 0..6 {
                let z = cz - d / 2.0 - ov * 0.8 + i as f32 * (d + 1.6 * ov) / 5.0;
                p.log(
                    v(cx, top + rise + 0.06, z),
                    v(cx + s * l * cs, top + rise + 0.06 - l * sn, z),
                    0.055,
                    8.0,
                    0.6,
                );
            }
        }
        p.log(
            v(cx, top + rise, cz - d / 2.0 - ov),
            v(cx, top + rise, cz + d / 2.0 + ov),
            0.11,
            8.0,
            0.8,
        );
        // door, frames, muntins; the panes sit well back in the wall
        let f = cz + d / 2.0;
        p.cuboid(v(cx, y0 + 1.0, f - 0.02), v(0.86, 2.0, 0.06), no, 8.0, 0.8);
        for i in -2..=2 {
            p.cuboid(
                v(cx + i as f32 * 0.17, y0 + 1.0, f + 0.02),
                v(0.155, 1.96, 0.03),
                no,
                8.0,
                1.0,
            );
        }
        for y in [0.35, 1.6] {
            p.cuboid(v(cx, y0 + y, f + 0.045), v(0.8, 0.12, 0.03), no, 8.0, 1.0);
        }
        p.log(
            v(cx + 0.33, y0 + 1.0, f + 0.05),
            v(cx + 0.33, y0 + 1.16, f + 0.10),
            0.014,
            13.0,
            0.3,
        );
        for [a, b, c, e] in [door, wins[0], wins[1]] {
            let (m, h) = ((a + b) / 2.0, (c + e) / 2.0);
            for x in [a - 0.05, b + 0.05] {
                p.cuboid(
                    v(cx + x, y0 + h, f + 0.06),
                    v(0.11, e - c + 0.2, 0.26),
                    no,
                    8.0,
                    1.0,
                );
            }
            p.cuboid(
                v(cx + m, y0 + e + 0.05, f + 0.06),
                v(b - a + 0.24, 0.12, 0.28),
                no,
                8.0,
                1.0,
            );
            if c > 0.0 {
                p.cuboid(
                    v(cx + m, y0 + c - 0.05, f + 0.10),
                    v(b - a + 0.32, 0.08, 0.36),
                    no,
                    8.0,
                    1.0,
                );
                self.panes.cuboid(
                    v(cx + m, y0 + h, f - 0.07),
                    v(b - a, e - c, 0.02),
                    no,
                    12.0,
                    1.0,
                );
                for k in [1.0, 2.0] {
                    p.cuboid(
                        v(cx + lerp(a, b, k / 3.0), y0 + h, f - 0.035),
                        v(0.035, e - c, 0.05),
                        no,
                        8.0,
                        0.8,
                    );
                }
                p.cuboid(
                    v(cx + m, y0 + h, f - 0.035),
                    v(b - a, 0.035, 0.05),
                    no,
                    8.0,
                    0.8,
                );
            }
        }
        let flue = top + 0.55 + 9.0 * 0.24;
        for i in 0..9 {
            for k in 0..4 {
                let a = (k as f32 + (i & 1) as f32 * 0.5) * std::f32::consts::FRAC_PI_2;
                let c = v(
                    cx + 1.75 + a.cos() * 0.27,
                    top + 0.55 + i as f32 * 0.24,
                    cz - 0.3 + a.sin() * 0.27,
                );
                let size = v(0.34 + 0.1 * rn.r(), 0.225, 0.34 + 0.1 * rn.r());
                b.cuboid(
                    c,
                    size,
                    Quat::from_rotation_y(-a + (rn.r() - 0.5) * 0.2),
                    9.0,
                    0.8,
                );
            }
        }
        b.cuboid(
            v(cx + 1.75, flue, cz - 0.3),
            v(0.98, 0.10, 0.98),
            no,
            9.0,
            1.0,
        );
        b.cuboid(v(cx, y0 - 0.10, f + 0.55), v(1.7, 0.22, 0.9), no, 9.0, 1.0);
        // snow on the roof: a thick slab, rounded at the eaves, uneven with drift
        let ry = top + rise + 0.20;
        let caps = move |q: crate::V3| {
            let (x, y, z) = (q.x, q.y, q.z);
            let (ax, az) = ((x - cx).abs(), (z - cz).abs());
            let (out, up) = (ax * cs - (y - ry) * sn - l, ax * sn + (y - ry) * cs);
            let th =
                0.30 + 0.07 * (x * 1.7 + 1.0).sin() * (z * 1.3).cos() + 0.05 * (z * 3.1 + x).sin();
            let wave = 0.05 * (z * 2.3).sin();
            let e = (up - th + 0.12)
                .max(-up + 0.12)
                .max(out + 0.02 - wave)
                .max(az - d / 2.0 - ov + 0.06);
            let k = v(
                (up - th + 0.12).max(-up + 0.06).max(0.0),
                (out + 0.04 - wave).max(0.0),
                (az - d / 2.0 - ov + 0.08).max(0.0),
            );
            let slab = k.length() + e.min(0.0) - 0.12;
            let pot = (v(x - cx - 1.75, (y - flue - 0.05) * 1.6, z - cz + 0.3).length() - 0.46)
                .max(flue + 0.05 - y);
            crate::util::smin(slab, pot, 0.02)
        };
        self.roof = s.mesh_sdf(
            crate::v3(cx - w / 2.0 - 1.1, top - 0.5, cz - d / 2.0 - 1.0),
            crate::v3(cx + w / 2.0 + 1.1, top + 3.3, cz + d / 2.0 + 1.0),
            0.075,
            caps,
        );
        // icicles, in clusters along the eaves and the gable
        let mut hang = |p: Vec3, l: f32, w: f32, tone: f32| {
            ice.round(p - UP * l, p, (w * 0.07, w), 8, 7, (0.0, tone), |t, q| {
                let v = 1.0 - t;
                let k = 1.0 + 0.16 * (v * 19.0 + p.x * 40.0).sin() - 0.25 * v;
                let bend = 0.012 * (v * 3.0 + p.z * 9.0).sin() * v;
                Vec3::new(p.x + (q.x - p.x) * k + bend, q.y, p.z + (q.z - p.z) * k)
            });
        };
        for s in [-1.0f32, 1.0] {
            for i in 0..46 {
                let c = 0.5 + 0.5 * (i as f32 * 0.9 + s).sin();
                let l2 = (0.08 + 0.42 * rn.r() * rn.r()) * (0.35 + c);
                let p = v(
                    cx + s * (l * cs - 0.02),
                    top + rise + 0.16 - l * sn,
                    cz - d / 2.0 - ov + (i as f32 + rn.r() * 0.7) * (d + 2.0 * ov) / 46.0,
                );
                hang(p, l2, 0.010 + 0.035 * l2, rn.r());
            }
        }
        for s in [-1.0, 1.0] {
            for i in 1..26 {
                let u = i as f32 / 26.0 + rn.r() * 0.02;
                let l2 = 0.05 + 0.32 * rn.r() * rn.r();
                hang(
                    v(
                        cx + s * l * u * cs,
                        top + rise + 0.14 - l * u * sn,
                        cz + d / 2.0 + ov - 0.03,
                    ),
                    l2,
                    0.008 + 0.035 * l2,
                    rn.r(),
                );
            }
        }
        self.solids.push(Solid::Block {
            lo: v(cx - w / 2.0 - 0.13, y0 - 1.0, cz - d / 2.0 - 0.13),
            hi: v(cx + w / 2.0 + 0.13, top + 0.2, cz + d / 2.0 + 0.13),
        });
        self.lamp = v(cx + 0.2, y0 + 1.5, f + 0.9);
        self.smoke = v(cx + 1.75, flue + 0.15, cz - 0.3);
    }
    /// Painted boards on posts for throwing at.
    fn targets(&mut self, s: &Snow) {
        for (x, z, a) in [
            (6.5f32, 3.4f32, -2.2f32),
            (7.8, 7.2, -2.6),
            (3.6, 12.4, 2.9),
        ] {
            let y = s.f.ground_h(x, z);
            let n = Quat::from_rotation_y(a) * Vec3::Z;
            let c = Vec3::new(x, y + 1.55, z);
            let foot = Vec3::new(x, y - 0.2, z) - n * 0.07;
            self.posts.log(foot, foot + UP * 2.3, 0.055, 10.0, 1.0);
            self.boards.round(
                c - n * 0.035,
                c + n * 0.035,
                (0.44, 0.44),
                40,
                1,
                (13.0, 1.0),
                |_, p| p,
            );
            for (r, kind) in [(0.36, 11.0), (0.24, 13.0), (0.12, 11.0)] {
                let c = c + n * (0.036 + (0.36 - r) * 0.02);
                self.boards.round(
                    c - n * 0.004,
                    c + n * 0.004,
                    (r, r),
                    40,
                    1,
                    (kind, 1.0),
                    |_, p| p,
                );
            }
            self.solids.push(Solid::Board { c, n, r: 0.46 });
            self.solids.push(Solid::Post {
                x: foot.x,
                z: foot.z,
                r: 0.06,
                y0: -9.0,
                y1: y + 2.1,
                tree: None,
            });
        }
    }

    // ---- what happens ----
    /// Untouched trees again, and no splats.
    pub fn reset(&mut self) {
        self.pillows = self.home.clone();
        self.fell = (0..self.pillows.len()).collect();
        self.splats = Default::default();
    }
    /// Knock the snow off boughs near `p`. Returns kilograms.
    pub fn shake(&mut self, s: &mut Snow, tree: usize, p: Vec3, reach: f32, power: f32) -> f32 {
        let t = &self.trees[tree];
        let mut kg = 0.0;
        for &i in &t.pillows {
            let a = &mut self.pillows[i];
            let c = Vec3::new(a.pr[0], a.pr[1], a.pr[2]);
            let r = a.pr[3];
            let m = 4.19 * r.powi(3) * a.s[0] * a.s[1] * 1.25 * 170.0;
            if r <= 0.0 || c.distance(p) > reach || m > 9.0 {
                continue;
            }
            s.source(m);
            s.burst(
                c3(c),
                crate::v3((c.x - t.x) * 0.25, -0.3, (c.z - t.z) * 0.25),
                m,
                r * 0.7,
                0.35 * power,
                170.0,
                crate::v3(0.0, -1.0, 0.0),
            );
            a.pr[3] = 0.0;
            self.fell.push(i);
            kg += m;
        }
        kg
    }
    /// Snow that stays where a ball burst. A full wall lets its oldest splat go.
    pub fn splat(&mut self, s: &mut Snow, rng: &mut Rng, p: Vec3, n: Vec3, r: f32, kg: f32) {
        let k = (rng.f() * 5.0) as usize % 5;
        let list = &mut self.splats[k];
        if list.len() == SPLATS {
            let o = list.remove(0);
            s.burst(
                crate::v3(o.i.pr[0], o.i.pr[1], o.i.pr[2]),
                crate::v3(0.0, 0.0, 0.0),
                o.kg,
                o.r * 0.5,
                0.2,
                250.0,
                c3(o.n),
            );
        }
        let q = Quat::from_rotation_arc(UP, n) * Quat::from_rotation_y(rng.f() * 6.28);
        let slide = if n.y < 0.6 {
            0.002 + 0.006 * rng.f()
        } else {
            0.0
        };
        list.push(Splat {
            age: 0.0,
            r,
            n,
            kg,
            slide,
            i: inst(p, r * 0.37, q, [1.0, 0.75, 1.0], rng.f()),
        });
    }
    pub fn update(&mut self, s: &mut Snow, rng: &mut Rng, eye: Vec3, dt: f32) {
        for l in self.splats.iter_mut().flatten() {
            l.age += dt;
            if l.age < 0.25 {
                l.i.pr[3] = l.r * (1.0 - 0.7 * (-l.age * 28.0).exp());
            } else if l.age < 40.0 {
                l.i.pr[1] -= l.slide * dt;
            }
        }
        if !self.wood.m.i.is_empty() && rng.f() < dt * 9.0 && eye.distance(self.smoke) < 60.0 {
            s.grain(
                crate::v3(
                    self.smoke.x + (rng.f() - 0.5) * 0.2,
                    self.smoke.y,
                    self.smoke.z,
                ),
                crate::v3(0.1, 1.7, 0.0),
                0.16,
                0.0,
                3.2,
                true,
            );
        }
        // now and then a loaded bough lets go by itself
        if !self.trees.is_empty() && rng.f() < dt * 0.06 {
            let t = (rng.f() * self.trees.len() as f32) as usize;
            let of = &self.trees[t].pillows;
            if let Some(&i) = of.get((rng.f() * of.len() as f32) as usize) {
                let a = self.pillows[i].pr;
                self.shake(s, t, Vec3::new(a[0], a[1], a[2]), 0.3, 1.0);
            }
        }
    }
    /// The first solid thing a ball of radius `r` meets on its way from `a` to `b`.
    pub fn hit(&self, rng: &mut Rng, a: Vec3, b: Vec3, r: f32) -> Option<Touch> {
        let d = b - a;
        let mut best: Option<Touch> = None;
        let mut take = |t: f32, n: Vec3, what| {
            if (0.0..=1.0).contains(&t) && best.is_none_or(|b| t < b.t) {
                best = Some(Touch {
                    t,
                    n,
                    what,
                    p: a + d * t,
                });
            }
        };
        for s in &self.solids {
            match *s {
                Solid::Block { lo, hi } => {
                    let (mut t0, mut t1, mut n) = (0.0f32, 1.0f32, None);
                    for i in 0..3 {
                        let (l, h) = (lo[i] - r, hi[i] + r);
                        if d[i].abs() < 1e-9 {
                            if a[i] < l || a[i] > h {
                                t1 = -1.0;
                            }
                            continue;
                        }
                        let (u, v) = ((l - a[i]) / d[i], (h - a[i]) / d[i]);
                        if u.min(v) > t0 {
                            t0 = u.min(v);
                            n = Some(Vec3::AXES[i] * -d[i].signum());
                        }
                        t1 = t1.min(u.max(v));
                    }
                    if let Some(n) = n.filter(|_| t0 <= t1) {
                        take(t0, n, Surface::Wood);
                    }
                }
                Solid::Post {
                    x,
                    z,
                    r: pr,
                    y0,
                    y1,
                    tree,
                } => {
                    let (o, e) = (Vec2::new(a.x - x, a.z - z), Vec2::new(d.x, d.z));
                    let (qa, qb, qc) = (e.dot(e), o.dot(e), o.dot(o) - (pr + r).powi(2));
                    let q = qb * qb - qa * qc;
                    if qa > 1e-9 && q > 0.0 {
                        let t = (-qb - q.sqrt()) / qa;
                        let y = a.y + d.y * t;
                        if y > y0 && y < y1 {
                            let n = o + e * t;
                            take(
                                t,
                                Vec3::new(n.x, 0.0, n.y).normalize_or(UP),
                                Surface::Trunk(tree),
                            );
                        }
                    }
                    // boughs: a ball in the crown is caught after a while
                    if let Some(k) = tree {
                        let t = &self.trees[k];
                        let f = (b.y - t.y) / t.h;
                        if f > 0.1
                            && f < 1.0
                            && (b.x - x).hypot(b.z - z) < t.r * (1.0 - f).powf(0.82) * 0.95
                            && rng.f() < d.length() * 1.5
                        {
                            take(1.0, (-d).normalize_or(UP), Surface::Bough(k));
                        }
                    }
                }
                Solid::Board { c, n, r: br } => {
                    let den = d.dot(n);
                    if den.abs() > 1e-9 {
                        let side = -den.signum();
                        let t = ((c - a).dot(n) + side * (r + 0.036)) / den;
                        if (a + d * t).distance(c) < br + r * 0.5 {
                            take(t, n * side, Surface::Board);
                        }
                    }
                }
            }
        }
        best
    }
    /// How far to move a walker of radius `r` out of trunks, posts and walls.
    pub fn push(&self, p: Vec2, r: f32) -> Vec2 {
        let mut q = p;
        let mut round = |x: f32, z: f32, reach: f32| {
            let e = q - Vec2::new(x, z);
            let l = e.length();
            if l < reach && l > 1e-6 {
                q = Vec2::new(x, z) + e / l * reach;
            }
        };
        for s in &self.solids {
            match *s {
                Solid::Post { x, z, r: pr, .. } => round(x, z, pr + r),
                Solid::Board { c, .. } => round(c.x, c.z, 0.14 + r),
                Solid::Block { .. } => {}
            }
        }
        for s in &self.solids {
            if let Solid::Block { lo, hi } = *s {
                let e = [
                    q.x - lo.x + r,
                    hi.x + r - q.x,
                    q.y - lo.z + r,
                    hi.z + r - q.y,
                ];
                if e.iter().all(|e| *e > 0.0) {
                    let i = (0..4).min_by(|a, b| e[*a].total_cmp(&e[*b])).unwrap_or(0);
                    q += [
                        Vec2::new(-e[0], 0.0),
                        Vec2::new(e[1], 0.0),
                        Vec2::new(0.0, -e[2]),
                        Vec2::new(0.0, e[3]),
                    ][i];
                }
            }
        }
        q.clamp(Vec2::splat(-19.6), Vec2::splat(19.6)) - p
    }

    // ---- drawing ----
    fn show(&mut self, r: &mut Renderer, s: &mut Snow) -> Shown {
        let one = crate::v3(1.0, 1.0, 1.0);
        let mut bark = Build::default();
        bark.round(Vec3::ZERO, UP, (1.0, 0.12), 7, 4, (10.0, 1.0), |_, p| p);
        let bark = r.mesh(&bark.m);
        let meshes = [
            [r.mesh(&spray(4)), r.mesh(&spray(2))],
            [bark, bark],
            [
                r.mesh(&s.lump_mesh(11, 5.3, 0.0, 0.42, one)),
                r.mesh(&s.lump_mesh(8, 5.3, 0.0, 0.30, one)),
            ],
        ];
        let mut mats = [
            Mat::stuff(0.0, Vec3::new(0.022, 0.060, 0.034), Vec3::ZERO),
            Mat::stuff(10.0, Vec3::new(0.1, 0.08, 0.06), Vec3::ZERO),
            Mat::snow(0.2, 0.2, 0.4, 0.0),
        ];
        let mut pillows = 0;
        for k in 0..3 {
            mats[k].tint.w = 1.0; // sway
            let (all, base) = &self.stands[k];
            let mut d = StandDesc {
                mesh: meshes[k],
                kind: k,
                inst: all[..self.near_len[k]].to_vec(),
                base: base[..self.near_len[k]].to_vec(),
                spans: self
                    .near_spans
                    .iter()
                    .map(|s| s[k].start as u32..s[k].end as u32)
                    .collect(),
                far: self.near_spans.len(),
                mat: mats[k],
            };
            for sector in self.far_spans.chunks(self.far_spans.len().div_ceil(14)) {
                let o = d.inst.len() as u32;
                for (_, s) in sector {
                    d.inst.extend_from_slice(&all[s[k].clone()]);
                    d.base.extend_from_slice(&base[s[k].clone()]);
                }
                d.spans.push(o..d.inst.len() as u32);
            }
            pillows = r.stand(d);
        }
        let splats = (0..5)
            .map(|k| r.mesh(&s.splat_mesh(44, k as f32 * 4.1 + 2.0)))
            .collect();
        if self.wood.m.i.is_empty() {
            // The grove registered only tree stands. No cabin buffers or hanging ice.
            return Shown {
                pillows,
                draws: vec![],
                splats,
            };
        }
        let mut add = |m: &crate::volume::Mesh, paint, mat, cast| crate::render::Draw {
            mesh: r.mesh(m),
            paint,
            mat,
            cast,
            show: true,
        };
        use crate::render::Paint::{Snow as White, Stuff};
        let v = Vec3::new;
        let draws = vec![
            add(
                &self.wood.m,
                Stuff,
                Mat::stuff(-1.0, v(0.13, 0.075, 0.040), v(0.27, 0.165, 0.095)),
                true,
            ),
            add(
                &self.stone.m,
                Stuff,
                Mat::stuff(9.0, v(0.20, 0.20, 0.21), Vec3::ZERO),
                true,
            ),
            add(
                &self.panes.m,
                Stuff,
                Mat::stuff(12.0, v(5.2, 2.5, 0.75), Vec3::ZERO),
                false,
            ),
            add(
                &self.posts.m,
                Stuff,
                Mat::stuff(10.0, v(0.1, 0.08, 0.06), Vec3::ZERO),
                true,
            ),
            add(
                &self.boards.m,
                Stuff,
                Mat::stuff(-1.0, v(0.50, 0.045, 0.035), v(0.62, 0.58, 0.50)),
                true,
            ),
            add(&self.roof, White, Mat::snow(0.28, 0.1, 1.0, 0.0), true),
        ];
        let ice = r.mesh(&self.ice.m);
        r.hang_ice(ice);
        Shown {
            pillows,
            draws,
            splats,
        }
    }
    pub fn draw(&mut self, r: &mut Renderer, s: &mut Snow, f: &mut crate::render::Frame) {
        let shown = match self.shown.take() {
            Some(s) => s,
            None => self.show(r, s),
        };
        for i in self.fell.drain(..) {
            r.stand_set(shown.pillows, i, self.pillows[i]);
        }
        f.draws.extend_from_slice(&shown.draws);
        for (m, l) in shown.splats.iter().zip(&self.splats) {
            if !l.is_empty() {
                f.splats.push((*m, l.iter().map(|s| s.i).collect()));
            }
        }
        self.shown = Some(shown);
    }
}

#[test]
fn grove_has_grounded_trunks_and_no_cabin_or_targets() {
    let snow = Snow::new(crate::Detail::BROWSER);
    let sites = [(1.5, -2.0, 5.0), (-4.0, -3.0, 7.0)];
    let grove = Env::grove(&snow, &sites);
    assert_eq!(grove.trees.len(), sites.len());
    assert_eq!(grove.solids.len(), sites.len());
    for (i, &(x, z, h)) in sites.iter().enumerate() {
        let t = &grove.trees[i];
        assert_eq!((t.x, t.y, t.z, t.h), (x, snow.f.ground_h(x, z), z, h));
        assert!(!t.pillows.is_empty());
        assert!(matches!(grove.solids[i], Solid::Post { tree: Some(j), .. } if j == i));
    }
    assert_eq!(grove.pillows.len(), grove.near_len[2]);
    assert!(grove.cabin_meshes().iter().all(|m| m.i.is_empty()));
    assert_eq!(grove.lamp, Vec3::ZERO);
    let horizon = Env::grove(&snow, &[]);
    assert!(!horizon.far_spans.is_empty());
    assert!(horizon.solids.is_empty() && horizon.pillows.is_empty());
}
