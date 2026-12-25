// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A person's wrinkles for a game's skin shader.
//!
//! [`CreaseTable`] is one small buffer per person: the lines, laid on this
//! person's own face at rest, and a grid to find them by. [`CREASES_WGSL`]
//! reads it for every pixel, so a wrinkle is as sharp from near as the screen
//! allows, without any texture. When the face moves, only the
//! four rows of [`CreaseTable::face`] change.

use bevy_math::Vec3;
use foreplay_people::basis::Basis;
use foreplay_people::{FaceMuscles, Person, PoseSpec};
use std::collections::HashMap;

use super::creases::{Creases, Habit, cell};
use super::{FaceAge, creases_of};
use crate::face_space::FaceParams;

/// `crease_relief` and `crease_colour`, for any shader that defines
/// `crease_row`.
pub const CREASES_WGSL: &str = include_str!("../../shaders/creases.wgsl");

/// Rows before the grid.
const HEAD: usize = 7;
/// Cells round the head, over this many radians to each side.
const ROUND: usize = 96;
const HALF: f32 = 1.75;
/// Height of a cell, cm.
const TALL: f32 = 0.3;
/// Nodes left out between two that are kept.
const SKIP: usize = 2;
/// How far a line reaches, in widths: beyond it less than a hundredth is left.
const REACH: f32 = 3.7;

/// The rows of `shaders/creases.wgsl`.
#[derive(Debug, Clone, PartialEq)]
pub struct CreaseTable {
    rows: Vec<[f32; 4]>,
}

impl CreaseTable {
    /// Where the rows of the moving face are.
    pub const FACE: std::ops::Range<usize> = 3..7;

    /// The table of `person`, whose looks are `looks`; `None` for people
    /// without [`FaceParams::aging`]. Takes a moment: use a worker thread.
    #[must_use]
    pub fn new(person: &Person, looks: &FaceParams) -> Option<Self> {
        let age = looks.aging.as_ref()?.for_face(looks);
        let creases = creases_of(looks, &FaceMuscles::default())?;
        let rest = person.pose(&PoseSpec::rest()).ok()?;
        let base = &Basis::builtin().base;
        let mean: Vec<Vec3> = base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
        let mut near: HashMap<_, Vec<u32>> = HashMap::new();
        for (i, p) in mean.iter().enumerate().filter(|(_, p)| p.y > 139.0 && p.z > 0.0) {
            near.entry(cell(*p, 1.0)).or_default().push(i as u32);
        }
        // Where a place on the average face lies on this one.
        let own = |p: Vec3| {
            let (mut sum, mut all) = (Vec3::ZERO, 0.0);
            let c = cell(p, 1.0);
            for k in 0..27 {
                let c = c + bevy_math::IVec3::new(k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1);
                for &i in near.get(&c).into_iter().flatten() {
                    let i = i as usize;
                    let w = (1.0 - mean[i].distance_squared(p) / 0.8).max(0.0).powi(2);
                    sum += (Vec3::from(rest[i]) * 100.0 - mean[i]) * w;
                    all += w;
                }
            }
            (all > 1e-4).then(|| p + sum / all)
        };
        Some(Self::pack(&creases, &age, own))
    }

    /// Packs `creases`, already set to `age` with a face at rest, moved by `own`.
    pub(super) fn pack(creases: &Creases, age: &FaceAge, own: impl Fn(Vec3) -> Option<Vec3>) -> Self {
        let slack = super::creases::slack(age);
        let mut nodes: Vec<[f32; 4]> = Vec::new();
        // First node, and reach in cm.
        let mut pieces: Vec<(usize, f32)> = Vec::new();
        for l in &creases.lines {
            let all = &creases.nodes[l.nodes.clone()];
            // Lines too shallow to see even while this face pulls its hardest.
            if all.iter().all(|n| n.deep * n.rest.max(slack * (0.5 + 0.5 * n.pull)) < 0.05) {
                continue;
            }
            let mut last = None;
            for (k, n) in all.iter().enumerate() {
                if k % (SKIP + 1) != 0 && k + 1 != all.len() {
                    continue;
                }
                let Some(p) = own(n.p) else {
                    last = None;
                    continue;
                };
                let at = nodes.len() / 2;
                nodes.push([p.x, p.y, p.z, l.habit as usize as f32 + n.width]);
                nodes.push([n.deep, n.rest, 0.62 * l.rank + 0.34 * (1.0 - n.pull), 0.5 + 0.5 * n.pull]);
                if let Some(from) = last {
                    pieces.push((from, REACH * 1.3 * n.width));
                }
                last = Some(at);
            }
        }
        if pieces.is_empty() {
            return Self { rows: vec![[0.0; 4]; HEAD] };
        }
        let place = |i: usize| Vec3::new(nodes[2 * i][0], nodes[2 * i][1], nodes[2 * i][2]);
        let heights = || pieces.iter().flat_map(|p| [place(p.0).y, place(p.0 + 1).y]);
        let far = pieces.iter().map(|p| p.1).fold(0.0, f32::max);
        let floor = heights().fold(f32::MAX, f32::min) - far;
        let high = ((heights().fold(f32::MIN, f32::max) + far - floor) / TALL).ceil().max(1.0) as usize;
        const AXIS: f32 = 2.0;
        let per = ROUND as f32 / (2.0 * HALF);
        let mut cells: Vec<Vec<u32>> = vec![Vec::new(); ROUND * high];
        for (i, reach) in &pieces {
            let (a, b) = (place(*i), place(i + 1));
            let turn = |p: Vec3| p.x.atan2(p.z - AXIS);
            let r = Vec3::new(a.x, 0.0, a.z - AXIS).length().min(Vec3::new(b.x, 0.0, b.z - AXIS).length()).max(1.0);
            let side = (reach / r).min(1.0).asin();
            let col = |t: f32| (t * per + 0.5 * ROUND as f32).clamp(0.0, ROUND as f32 - 1.0) as usize;
            let row = |y: f32| ((y - floor) / TALL).clamp(0.0, high as f32 - 1.0) as usize;
            for y in row(a.y.min(b.y) - reach)..=row(a.y.max(b.y) + reach) {
                for x in col(turn(a).min(turn(b)) - side)..=col(turn(a).max(turn(b)) + side) {
                    let c = &mut cells[y * ROUND + x];
                    if c.len() < 127 {
                        c.push(*i as u32);
                    }
                }
            }
        }
        let four = |v: &[f32]| v.chunks(4).map(|c| std::array::from_fn(|k| c.get(k).copied().unwrap_or(0.0))).collect::<Vec<[f32; 4]>>();
        let mut from = 0;
        let grid: Vec<f32> = cells
            .iter()
            .map(|c| {
                // `f32` keeps whole numbers of 24 bits.
                debug_assert!(from < 1 << 17);
                let packed = (from << 7 | c.len()) as f32;
                from += c.len();
                packed
            })
            .collect();
        let grid = four(&grid);
        let list = four(&cells.iter().flatten().map(|i| *i as f32).collect::<Vec<_>>());
        let lists_at = HEAD + grid.len();
        let nodes_at = lists_at + list.len();
        let mut rows = vec![[0.0; 4]; HEAD];
        rows[0] = [ROUND as f32, high as f32, nodes_at as f32, lists_at as f32];
        rows[1] = [floor, per, 1.0 / TALL, far];
        rows[2] = [AXIS, slack, 0.0, 0.0];
        rows.extend(grid);
        rows.extend(list);
        rows.extend(nodes);
        Self { rows }
    }

    /// What the shader reads.
    #[must_use]
    pub fn rows(&self) -> &[[f32; 4]] {
        &self.rows
    }

    /// The rows [`CreaseTable::FACE`] while these muscles are at work: the
    /// only ones that change when a face moves.
    #[must_use]
    pub fn face(muscles: &FaceMuscles) -> [[f32; 4]; 4] {
        let mut rows = [[0.0; 4]; 4];
        for (k, habit) in Habit::ALL.into_iter().enumerate() {
            let now = habit.now(muscles);
            rows[k / 2][2 * (k % 2)] = now[0];
            rows[k / 2][2 * (k % 2) + 1] = now[1];
        }
        rows
    }

    /// Folds the wrinkles as these muscles do.
    pub fn express(&mut self, muscles: &FaceMuscles) {
        self.rows[Self::FACE].copy_from_slice(&Self::face(muscles));
    }

    /// The same sums as the shader: slope (mm per cm) and height (mm).
    #[cfg(test)]
    pub(super) fn relief(&self, p: Vec3, n: Vec3) -> (f32, Vec3) {
        let head = self.rows[0];
        let (frame, more) = (self.rows[1], self.rows[2]);
        let x = p.x.atan2(p.z - more[0]) * frame[1] + 0.5 * head[0];
        let y = (p.y - frame[0]) * frame[2];
        if x < 0.0 || y < 0.0 || x >= head[0] || y >= head[1] {
            return (0.0, Vec3::ZERO);
        }
        let c = y as usize * ROUND + x as usize;
        let packed = self.rows[HEAD + c / 4][c % 4] as usize;
        let node = |i: usize| {
            let (a, b) = (self.rows[i], self.rows[i + 1]);
            let k = a[3] as usize;
            let two = self.rows[Self::FACE.start + k / 2];
            let now = [two[2 * (k % 2)], two[2 * (k % 2) + 1]];
            let left = (a[0] / 1.2 + 0.5).clamp(0.0, 1.0);
            let doing = 1.15 * (now[1] + (now[0] - now[1]) * left);
            let fold = super::creases::smooth((doing - b[2]) / 0.5) * doing.clamp(0.0, 1.0).powf(0.6) * b[3] * more[1];
            (b[0] * (b[1] * b[1] + fold * fold).sqrt().min(1.6), a[3].fract())
        };
        let mut out = (0.0, Vec3::ZERO);
        for k in packed >> 7..(packed >> 7) + (packed & 127) {
            let i = head[2] as usize + 2 * self.rows[head[3] as usize + k / 4][k % 4] as usize;
            let at = |i: usize| Vec3::new(self.rows[i][0], self.rows[i][1], self.rows[i][2]);
            let (a, ab) = (at(i), at(i + 2) - at(i));
            let t = ((p - a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
            let mut off = p - (a + ab * t);
            if off.dot(n).abs() > 0.45 {
                continue;
            }
            off -= n * off.dot(n);
            let (n0, n1) = (node(i), node(i + 2));
            let (deep, width) = (n0.0 + (n1.0 - n0.0) * t, n0.1 + (n1.1 - n0.1) * t);
            let width = width * (0.7 + 0.5 * deep / self.rows[i + 1][0].max(self.rows[i + 3][0]).max(0.05));
            let u = off.length() / width;
            if u > REACH || deep < 0.004 {
                continue;
            }
            let soft = (u * u + 0.05).sqrt();
            let (v, roll) = (0.6 * (-1.35 * (soft - 0.2236)).exp(), 0.4 * (-u * u / 3.4).exp());
            let h = -deep * (v + roll);
            if h < out.0 {
                out = (h, off.normalize_or_zero() * (deep * (v * 1.35 * u / soft + roll * 2.0 * u / 3.4) / width));
            }
        }
        out
    }
}
