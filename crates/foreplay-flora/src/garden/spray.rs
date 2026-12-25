// SPDX-License-Identifier: MPL-2.0
//! Plants that take the shape of what they grow on: a window box, a wall, a pergola, a pot.
//!
//! A [`Patch`] is a piece of leafy surface as wide and as deep as one asks for, filled with leaves
//! of their true size and with flowers. Fewer levels of detail means fewer and larger leaves that
//! cover as much. Whoever builds the wall says where the patches hang.
//!
//! Sizes: ivy blades 5 to 10 cm, vine leaves about 12 cm, ivy geranium 5 cm, lemon 9 cm, basil 5 cm
//! and petunia 5 cm are garden-book sizes that nobody measured here; bougainvillea is as in
//! [`super::bloom`].
use super::LandLod;
use super::bloom::{self, Paint};
use super::mesh::{LandMesh, Tissue};
use super::palm::{nut, put, tube};
use crate::rng::{Rng, vnoise};
use bevy_math::{Quat, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sprig {
    Bougainvillea,
    Geranium,
    Petunia,
    Ivy,
    Vine,
    Citrus,
    Herb,
}

/// A piece of leafy surface.
#[derive(Clone, Copy, Debug)]
pub struct Patch {
    pub at: Vec3,
    /// Where its leaves look, and the way they hang or climb.
    pub facing: Vec3,
    pub up: Vec3,
    /// Width, height and depth.
    pub size: Vec3,
    /// 1 where the mesh is in metres; a mesh to be drawn four times as large has 0.25 here.
    pub metre: f32,
    /// Layers of leaves over each other: 1 lets some of the wall through.
    pub thick: f32,
    /// Flowers, times the usual.
    pub bloom: f32,
}

struct Look {
    /// Length and width of a blade in metres.
    blade: [f32; 2],
    leaf: Vec3,
    fresh: Vec3,
    /// How far a blade hangs, 0 to 1.
    hang: f32,
    /// Flowers on a square metre.
    flowers: f32,
}

const fn look(kind: Sprig) -> Look {
    let (blade, leaf, fresh, hang, flowers) = match kind {
        Sprig::Bougainvillea => ([0.080, 0.042], [0.050, 0.125, 0.030], [0.12, 0.23, 0.05], 0.45, 330.0),
        Sprig::Geranium => ([0.052, 0.058], [0.055, 0.150, 0.030], [0.10, 0.23, 0.05], 0.25, 36.0),
        Sprig::Petunia => ([0.050, 0.028], [0.075, 0.165, 0.045], [0.12, 0.23, 0.07], 0.35, 90.0),
        Sprig::Ivy => ([0.075, 0.074], [0.022, 0.075, 0.022], [0.07, 0.17, 0.035], 0.55, 0.0),
        Sprig::Vine => ([0.125, 0.125], [0.070, 0.160, 0.030], [0.16, 0.27, 0.05], 0.35, 0.0),
        Sprig::Citrus => ([0.090, 0.045], [0.030, 0.105, 0.022], [0.09, 0.20, 0.035], 0.40, 0.0),
        Sprig::Herb => ([0.048, 0.030], [0.060, 0.170, 0.032], [0.11, 0.25, 0.05], 0.15, 0.0),
    };
    Look {
        blade,
        leaf: Vec3::from_array(leaf),
        fresh: Vec3::from_array(fresh),
        hang,
        flowers,
    }
}

/// Half an outline from stalk to tip: how far to the side, and how far along.
const fn outline(kind: Sprig) -> &'static [[f32; 2]] {
    match kind {
        // five blunt points
        Sprig::Ivy => &[[0.34, -0.06], [1.0, 0.10], [0.46, 0.34], [0.72, 0.60], [0.26, 0.68]],
        Sprig::Vine => &[[0.42, -0.12], [0.86, 0.06], [0.60, 0.22], [1.0, 0.52], [0.42, 0.62], [0.34, 0.84]],
        // round and scalloped
        Sprig::Geranium => &[[0.52, -0.16], [0.95, 0.10], [0.78, 0.26], [0.98, 0.55], [0.56, 0.72], [0.50, 0.94]],
        Sprig::Bougainvillea => &[[0.66, 0.16], [1.0, 0.40], [0.50, 0.76]],
        _ => &[[0.62, 0.18], [1.0, 0.48], [0.62, 0.80]],
    }
}

impl Patch {
    /// Fills it with leaves and flowers. The same seed gives the same patch on every level.
    pub fn fill(&self, out: &mut LandMesh, kind: Sprig, seed: u64, lod: LandLod) {
        let mut rng = Rng::new(seed ^ 0x5B_4A);
        let look = look(kind);
        let m = self.metre;
        let facing = self.facing.normalize_or(Vec3::Z);
        let across = self.up.cross(facing).normalize_or(facing.any_orthonormal_vector());
        let up = facing.cross(across);
        let ground = self.size.x * self.size.y / (m * m);
        let blade = look.blade[0] * look.blade[1] * 0.62;
        let all = ground * self.thick * 1.7 / blade;
        // each level has a share of the leaves, larger by as much as they are fewer
        let share = [1.0_f32, 0.30, 0.075, 0.020][lod as usize];
        let count = (all * share).round().max(3.0) as usize;
        let grow = (all / count as f32).sqrt().min(9.0);
        let phase = rng.f() * 50.0;
        // where on the patch, thinner towards a ragged edge
        let place = |rng: &mut Rng| loop {
            let (x, y) = (rng.range(-1.0, 1.0), rng.range(-1.0, 1.0));
            let ragged = 0.78 + 0.45 * (vnoise(x * 2.2 + phase, y * 2.2, 17) - 0.3);
            if (x.powi(4) + y.powi(4)).powf(0.25) < ragged {
                break (x, y);
            }
        };
        for _ in 0..count {
            let (x, y) = place(&mut rng);
            // on the outside or down in the shade
            let deep = rng.f().powf(1.6);
            let lump = 0.55 + 0.9 * vnoise(x * 3.0 + phase, y * 3.0 - phase, 23);
            let out_by = self.size.z * (1.0 - deep) * lump;
            let at = self.at + across * x * self.size.x * 0.5 + up * y * self.size.y * 0.5 + facing * out_by;
            let sway = Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0));
            let n = (facing + sway * 0.55 + Vec3::Y * 0.30).normalize_or(facing);
            // blades point away from the stem and hang
            let along = across * rng.range(-1.0, 1.0) + up * rng.range(-0.35, 0.9) - Vec3::Y * look.hang * 1.6;
            let along = (along - n * n.dot(along)).normalize_or(across);
            let size = m * grow * rng.range(0.62, 1.15);
            let young = rng.f().powi(5);
            let light = (1.0 - 0.62 * deep) * rng.range(0.86, 1.14);
            let c = look.leaf.lerp(look.fresh, young) * light;
            let c = c * Vec3::new(1.0 + 0.16 * (rng.f() - 0.4), 1.0, 1.0);
            leaf(out, kind, lod, at, n, along, [look.blade[0] * size, look.blade[1] * size * 0.5], c);
        }
        let flowers = look.flowers * ground * self.bloom;
        if flowers < 0.5 {
            return;
        }
        let share = [1.0_f32, 0.6, 0.22, 0.06][lod as usize];
        let count = (flowers * share).ceil() as usize;
        let grow = (flowers / count as f32).sqrt().clamp(1.0, 5.0);
        // one plant, one colour: a box holds a few of them side by side
        for _ in 0..count {
            let (mut x, mut y) = place(&mut rng);
            if kind == Sprig::Bougainvillea {
                // in sprays
                x += 0.25 * (vnoise(x * 5.0 + phase, y * 5.0, 31) - 0.5);
                y += 0.25 * (vnoise(x * 5.0, y * 5.0 + phase, 32) - 0.5);
            }
            let plant = vnoise(x * self.size.x / m * 2.6 + phase, phase, 41);
            let lump = 0.55 + 0.9 * vnoise(x * 3.0 + phase, y * 3.0 - phase, 23);
            let at = self.at + across * x * self.size.x * 0.5 + up * y * self.size.y * 0.5 + facing * (self.size.z * lump + 0.012 * m);
            let sway = Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0));
            let to = (facing + sway * 0.6 + Vec3::Y * 0.25).normalize_or(facing);
            let (turn, light) = (rng.f(), rng.range(0.82, 1.12));
            match kind {
                Sprig::Bougainvillea => bloom::trio(out, lod, at, to, 0.034 * m * grow, turn, light, rng.f()),
                Sprig::Petunia => {
                    let c = match (plant * 3.0) as u32 {
                        0 => Vec3::new(0.24, 0.035, 0.34),
                        1 => Vec3::new(0.66, 0.10, 0.30),
                        _ => Vec3::new(0.74, 0.72, 0.68),
                    };
                    bloom::wheel(out, lod.max(LandLod::Middle), at, to, 0.030 * m * grow, turn, c * light);
                }
                _ => {
                    // a head of small flowers held clear of the leaves on a stalk
                    let c = if plant < 0.55 { Vec3::new(0.62, 0.022, 0.024) } else { Vec3::new(0.70, 0.14, 0.26) };
                    let to = (to + Vec3::Y * 0.6).normalize();
                    umbel(out, lod, &mut rng, at + to * 0.045 * m, to, 0.034 * m * grow, c * light);
                }
            }
        }
    }
}

/// A round stem through `pts`, each with its radius.
pub fn stem(out: &mut LandMesh, pts: &[(Vec3, f32)], colour: Vec3, sides: usize) {
    tube(out, pts, sides, |t| colour * (0.75 + 0.25 * t), Tissue::Wood);
}

/// One leaf, folded a little along its middle: `along` is where its tip points, then its length
/// and half its width.
#[allow(clippy::too_many_arguments)]
pub fn leaf(out: &mut LandMesh, kind: Sprig, lod: LandLod, at: Vec3, n: Vec3, along: Vec3, [long, half]: [f32; 2], c: Vec3) {
    let side = along.cross(n);
    let corner = |out: &mut LandMesh, x: f32, z: f32, light: f32| {
        let lift = 0.30 * x.abs() * half - 0.22 * z * z * long;
        put(out, at + along * z * long + side * x * half + n * lift, n - side * x * 0.35 + along * 0.2 * z, c * light, [x, z.clamp(0.0, 1.0)], Tissue::Leaf)
    };
    let foot = corner(out, 0.0, 0.0, 0.9);
    let tip = corner(out, 0.0, 1.0, 1.05);
    if lod >= LandLod::Middle {
        let far = lod >= LandLod::Far;
        let wide = if far { 0.95 } else { 0.88 };
        let (l, r) = (corner(out, -wide, 0.42, 1.0), corner(out, wide, 0.42, 1.0));
        out.indices.extend([foot, l, r, l, tip, r]);
        return;
    }
    let half_line = outline(kind);
    let core = corner(out, 0.0, 0.42, 0.88);
    for s in [-1.0_f32, 1.0] {
        let mut last = foot;
        let ring: Vec<u32> = half_line.iter().map(|[x, z]| corner(out, x * s, *z, 1.0 + 0.06 * x)).collect();
        for next in ring.into_iter().chain([tip]) {
            out.indices.extend(if s < 0.0 { [core, last, next] } else { [core, next, last] });
            last = next;
        }
    }
}

/// A ball of small five-petalled flowers.
fn umbel(out: &mut LandMesh, lod: LandLod, rng: &mut Rng, at: Vec3, to: Vec3, r: f32, c: Vec3) {
    let (count, small) = match lod {
        LandLod::Near => (11, LandLod::Middle),
        LandLod::Middle => (6, LandLod::Far),
        _ => {
            bloom::wheel(out, LandLod::Far, at, to, r * 1.1, 0.3, c);
            return;
        }
    };
    let turn = Quat::from_rotation_arc(Vec3::Y, to);
    for i in 0..count {
        let v = 1.0 - 1.25 * (i as f32 + 0.5) / count as f32;
        let a = i as f32 * 2.399_963;
        let flat = (1.0 - v * v).max(0.0).sqrt();
        let d = turn * Vec3::new(a.cos() * flat, v, a.sin() * flat);
        let wide = r * if count > 8 { 0.52 } else { 0.72 };
        bloom::wheel(out, small, at + d * r * 0.72, d, wide, rng.f(), c * (0.7 + 0.35 * (v * 0.5 + 0.5)));
    }
}

/// A round fruit such as a lemon or a grape, longer than wide by `long`.
pub fn fruit(out: &mut LandMesh, at: Vec3, radius: f32, long: f32, down: Vec3, colour: Vec3, lod: LandLod) {
    let sides = match lod {
        LandLod::Near => 7,
        LandLod::Middle => 5,
        _ => 3,
    };
    let first = out.vertices.len();
    nut(out, at, radius, down, colour, sides);
    let down = down.normalize_or(-Vec3::Y);
    for v in &mut out.vertices[first..] {
        // a coconut is 1.28 times as long as it is wide
        let p = Vec3::from(v.position) - at;
        v.position = (at + p + down * down.dot(p) * (long / 1.28 - 1.0)).to_array();
    }
}

/// A rosette of thick pointed leaves: an agave, or a small houseleek with `plump` near 1.
#[must_use]
pub fn rosette(seed: u64, leaves: usize, long: f32, plump: f32, colour: Vec3, lod: LandLod) -> LandMesh {
    let mut out = LandMesh::default();
    let mut rng = Rng::new(seed ^ 0xA6A7E);
    let rows = [7, 4, 2, 2][lod as usize];
    let paint = |c: Vec3| Paint {
        colour: c,
        glow: 0.12,
        tissue: Tissue::Leaf,
    };
    for k in 0..leaves {
        // 0 stands upright in the middle, 1 lies at the rim
        let ring = ((k as f32 + 0.5) / leaves as f32).sqrt();
        let az = k as f32 * 2.399_963 + rng.range(-0.12, 0.12);
        let rise = 1.42 - ring * (1.05 + 0.2 * plump) + rng.range(-0.08, 0.08);
        let l = long * (0.55 + 0.45 * ring) * rng.range(0.88, 1.1);
        let w = l * (0.085 + 0.15 * plump);
        let side = Vec3::new(-az.sin(), 0.0, az.cos());
        let head = Vec3::new(az.cos(), 0.0, az.sin());
        let (curl, tone) = (rng.range(0.15, 0.55) * (1.0 - plump * 1.6), rng.range(0.88, 1.1));
        let shade = 0.42 + 0.58 * ring;
        let p = head * w * 0.4;
        let mut last: Option<[u32; 4]> = None;
        for i in 0..=rows {
            let t = i as f32 / rows as f32;
            let pitch = rise + 0.25 - curl * (1.0 - t) * 0.6 + curl * t * t * 0.3;
            let d = head * pitch.cos() + Vec3::Y * pitch.sin();
            let top = side.cross(d).normalize();
            let top = if top.y < 0.0 { -top } else { top };
            // broad a third of the way up, then to a point
            let wide = w * (0.72 + 0.9 * t - 1.62 * t.powf(1.5 + 1.6 * plump)).max(0.02);
            let thick = w * 0.34 * (1.0 - t).max(0.04);
            let dark = Vec3::new(0.07, 0.035, 0.022);
            let c = colour * tone * (shade + (1.0 - shade) * t);
            // the dry spine at the end, and pale marks where the leaf lay on its neighbour
            let c = c.lerp(dark, ((t - 0.93) * 14.0).clamp(0.0, 1.0) * (1.0 - plump));
            let edge = c.lerp(Vec3::new(0.22, 0.17, 0.07), 0.45);
            let tooth = if i % 2 == 1 && lod == LandLod::Near { 1.10 } else { 1.0 };
            let q = p + d * l * t;
            let row = [
                bloom::put(&mut out, q - side * wide * tooth + top * thick * 0.75, top - side, [-1.0, t], &paint(edge), 1.0),
                bloom::put(&mut out, q, top, [0.0, t], &paint(c), 0.88),
                bloom::put(&mut out, q + side * wide * tooth + top * thick * 0.75, top + side, [1.0, t], &paint(edge), 1.0),
                bloom::put(&mut out, q - top * thick, -top, [0.0, t], &paint(c), 0.62),
            ];
            if let Some(b) = last {
                for (j, k) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
                    out.indices.extend([b[j], b[k], row[j], b[k], row[k], row[j]]);
                }
            }
            last = Some(row);
        }
    }
    out
}
