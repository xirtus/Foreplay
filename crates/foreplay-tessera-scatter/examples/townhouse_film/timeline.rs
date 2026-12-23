// SPDX-License-Identifier: MPL-2.0
//! When each piece of the street goes up, from where, and how the main house hangs apart.
//!
//! A house has its own clock, in seconds of building: 0 is an empty plot, [`DONE`] a finished
//! house. The film runs the clock forwards, holds it, and runs it backwards, so the last picture
//! is the first one again.

use std::collections::HashMap;
use std::f32::consts::PI;

use bevy_math::{Mat3, Quat, Vec3};
use foreplay_tessera_scatter::{ScatterInstance, ScatterPrototype, ScatterVertex};

use crate::house::{House, Part, Scene, mat};
use crate::stage::{lie, own};

pub const DONE: f32 = 10.6;
/// Seconds a brick is in the air.
const FLIGHT: f32 = 0.46;

#[derive(Clone, Copy, Debug)]
pub enum Move {
    /// Never drawn (cut into slices instead).
    Hidden,
    /// Always there.
    Still,
    /// Waits in a stack from clock time `appear`, then flies to its place past `via`.
    Fly { from: Vec3, turn: Quat, via: Vec3, appear: f32 },
    /// Comes in from `from` beside its place, swinging about its upright axis.
    Slide { from: Vec3, swing: f32 },
    /// Grows out of `base` along the axes set to 1.
    Grow { base: Vec3, axes: Vec3 },
}

pub struct Piece {
    pub home: ScatterInstance,
    /// Middle of the piece at home.
    pub mid: Vec3,
    pub how: Move,
    /// Clock time at which it starts to move, and how long it takes.
    pub start: f32,
    pub takes: f32,
    /// How far it drifts in the exploded view.
    pub apart: Vec3,
    pub clock: usize,
    pub glass: bool,
    pub core: bool,
    /// A stone block: its smooth far shape gets flat faces while it is loose.
    pub block: bool,
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}
/// Leaves quickly, arrives softly.
fn settle(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    let a = x * x * (3.0 - 2.0 * x);
    1.0 - (1.0 - a).powf(1.6)
}
pub fn ramp(a: f32, b: f32, t: f32) -> f32 {
    smooth((t - a) / (b - a))
}

fn axes(i: &ScatterInstance) -> [Vec3; 3] {
    [0, 1, 2].map(|c| Vec3::new(i.m[0][c], i.m[1][c], i.m[2][c]))
}
pub fn hide(i: &mut ScatterInstance) {
    i.m[1][3] = -5000.0;
}

impl Piece {
    pub fn still(home: ScatterInstance) -> Self {
        let mid = Vec3::new(home.m[0][3], home.m[1][3], home.m[2][3]);
        Self { home, mid, how: Move::Still, start: 0.0, takes: 1.0, apart: Vec3::ZERO, clock: 0, glass: false, core: false, block: false }
    }

    /// Where it is at house time `clock`. `pace` is how fast the clock runs against the film,
    /// `open` 0..1 how far the house hangs apart, `t` film time.
    pub fn at(&self, clock: f32, pace: f32, open: f32, t: f32) -> ScatterInstance {
        let mut o = self.home;
        let flies = matches!(self.how, Move::Fly { .. } | Move::Slide { .. });
        let p = ((clock - self.start) / (self.takes * if flies { pace } else { 1.0 })).clamp(0.0, 1.0);
        let phase = own(self.home.seed) * 6.28;
        let hang = self.apart * open + Vec3::new((t * 0.9 + phase).sin(), (t * 1.1 + phase * 2.0).sin(), (t * 0.8 + phase * 3.0).cos()) * (0.028 * open * f32::from(self.apart != Vec3::ZERO));
        let shift = |o: &mut ScatterInstance, d: Vec3| (0..3).for_each(|r| o.m[r][3] += d[r]);
        // turns and scales about the middle, then moves
        let place = |o: &mut ScatterInstance, turn: Mat3, scale: f32, d: Vec3| {
            let at = Vec3::new(self.home.m[0][3], self.home.m[1][3], self.home.m[2][3]);
            let ax = axes(&self.home).map(|a| turn * a * scale);
            let at = self.mid + turn * (at - self.mid) * scale + d;
            for r in 0..3 {
                o.m[r] = [ax[0][r], ax[1][r], ax[2][r], at[r]];
            }
        };
        if self.glass {
            o.sat = open.max(1.0 - smooth(p * 1.4 - 0.4));
        }
        if self.block {
            o.sat = if matches!(self.how, Move::Fly { .. }) { 1.0 - smooth(p) } else { 0.0 };
        }
        match self.how {
            Move::Hidden => hide(&mut o),
            Move::Still => {
                if self.core && open > 0.0 {
                    hide(&mut o);
                }
                shift(&mut o, hang);
            }
            Move::Fly { from, turn, via, appear } => {
                if p <= 0.0 {
                    let k = ((clock - appear) / (0.12 * pace)).clamp(0.0, 1.0);
                    if k <= 0.0 {
                        hide(&mut o);
                    } else {
                        place(&mut o, Mat3::from_quat(turn), k, from - self.mid);
                    }
                } else if p >= 1.0 {
                    shift(&mut o, hang);
                } else {
                    let (e, to) = (settle(p), self.mid + hang);
                    let via = via + hang;
                    let at = from.lerp(via, e).lerp(via.lerp(to, e), e);
                    place(&mut o, Mat3::from_quat(turn.slerp(Quat::IDENTITY, smooth(p * 1.15))), 1.0, at - self.mid);
                }
            }
            Move::Slide { from, swing } => {
                if p <= 0.0 {
                    hide(&mut o);
                } else if p >= 1.0 {
                    shift(&mut o, hang);
                } else {
                    let e = settle(p);
                    place(&mut o, Mat3::from_rotation_y(swing * (1.0 - e)), smooth(p * 3.5).max(0.02), from * (1.0 - e) + hang);
                }
            }
            Move::Grow { base, axes } => {
                let p = if axes.y > 0.0 { p } else { smooth(p) };
                if p <= 0.0 || (self.core && open > 0.0) {
                    hide(&mut o);
                } else {
                    for r in 0..3 {
                        let k = 1.0 + axes[r] * (p.max(0.004) - 1.0);
                        for c in 0..3 {
                            o.m[r][c] *= k;
                        }
                        o.m[r][3] = base[r] + (o.m[r][3] - base[r]) * k + hang[r];
                    }
                }
            }
        }
        o
    }
}

/// Lowest and highest corner of a shape.
fn bounds(p: &ScatterPrototype) -> (Vec3, Vec3) {
    p.lods.iter().flat_map(|l| &l.vertices).fold((Vec3::MAX, Vec3::MIN), |(a, b), v| (a.min(v.pos.into()), b.max(v.pos.into())))
}
fn put(i: &ScatterInstance, p: Vec3) -> Vec3 {
    let [a, b, c] = axes(i);
    a * p.x + b * p.y + c * p.z + Vec3::new(i.m[0][3], i.m[1][3], i.m[2][3])
}

/// The part of the shape between two heights, standing on `lo`.
fn slice(p: &ScatterPrototype, lo: f32, hi: f32) -> Option<ScatterPrototype> {
    let l = &p.lods[0];
    let (mut vs, mut ix) = (Vec::new(), Vec::new());
    for t in l.indices.chunks_exact(3) {
        let mut poly: Vec<ScatterVertex> = t.iter().map(|&i| l.vertices[i as usize]).collect();
        for (level, side) in [(lo, 1.0f32), (hi, -1.0)] {
            let mut cut = Vec::with_capacity(6);
            for k in 0..poly.len() {
                let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
                let (da, db) = ((a.pos[1] - level) * side, (b.pos[1] - level) * side);
                if da >= 0.0 {
                    cut.push(a);
                }
                if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                    let f = da / (da - db);
                    let m = |x: f32, y: f32| x + (y - x) * f;
                    cut.push(ScatterVertex {
                        pos: [0, 1, 2].map(|k| m(a.pos[k], b.pos[k])),
                        normal: [0, 1, 2].map(|k| m(a.normal[k], b.normal[k])),
                        uv: [0, 1].map(|k| m(a.uv[k], b.uv[k])),
                        aux: m(a.aux, b.aux),
                    });
                }
            }
            poly = cut;
        }
        if poly.len() < 3 || poly.iter().all(|v| v.pos[1] > hi - 1e-5) && poly.iter().any(|v| v.normal[1].abs() < 0.5) {
            continue;
        }
        let first = vs.len() as u32;
        for v in &mut poly {
            v.pos[1] -= lo;
        }
        let n = poly.len() as u32;
        vs.extend(poly);
        ix.extend((1..n - 1).flat_map(|k| [first, first + k, first + k + 1]));
    }
    (!ix.is_empty()).then(|| ScatterPrototype {
        lods: vec![foreplay_tessera_scatter::ScatterLod { vertices: vs, indices: ix, min_px: 0.0 }],
        ..p.clone()
    })
}

/// A pile of pieces at the kerb: slots along x, up and along z, and their size.
struct Pile {
    at: Vec3,
    n: [usize; 3],
    slot: Vec3,
}

/// Turns the first `own_range` pieces of `s` that make up `c` into scheduled pieces. Adds the
/// slices of its mortar and boards to `extra`.
#[allow(clippy::too_many_lines)]
pub fn house(s: &mut Scene, range: std::ops::Range<usize>, c: &House, clock: usize, extra: &mut Vec<Piece>) -> Vec<Piece> {
    let (x0, w) = (c.x0 as f32, c.width() as f32);
    let top = 10.725 + c.up as f32;
    let up = lie(x0 + w * 0.5);
    let wall = |y: f32| 1.2 + (y - 0.9).clamp(0.0, top - 0.9) / (top - 1.0) * 5.4;
    let middle = Vec3::new(x0 + w * 0.5, 0.9, -0.1);
    let spread = 0.22;
    let boxes: Vec<_> = s.protos.iter().map(bounds).collect();
    let part_of = |i: usize| s.marks[s.marks.partition_point(|m| m.0 <= i) - 1].1;
    let mut roof = (f32::MAX, f32::MIN);
    for i in range.clone().filter(|&i| part_of(i) == Part::Slate) {
        let y = s.instances[i].m[1][3];
        if s.protos[s.instances[i].proto as usize].material == mat::SLATE {
            roof = (roof.0.min(y), roof.1.max(y));
        }
    }
    let mut out = Vec::new();
    // pieces for the piles: (piece, start, kind)
    let mut queue: Vec<(usize, u8)> = Vec::new();
    let mut slices: Vec<(ScatterPrototype, ScatterInstance, f32, f32, f32, Vec3)> = Vec::new();
    for i in range {
        let it = s.instances[i];
        let part = part_of(i);
        let p = &s.protos[it.proto as usize];
        let (lo, hi) = boxes[it.proto as usize];
        let mid = put(&it, (lo + hi) * 0.5);
        let r = own(it.seed);
        let fx = ((mid.x - x0) / w).clamp(0.0, 1.0);
        let material = p.material;
        let front = mid.z > -0.3;
        let sides = if mid.x < middle.x { -1.0 } else { 1.0 };
        let grid = Vec3::new((mid.x - middle.x) * spread, (mid.y - 0.9) * spread, 0.0);
        let rise = |over: f32| (top - 0.9) * spread + over;
        let chimney = |y: f32| 7.8 + (y - top - 1.3) / 3.9 * 1.6;
        let slating = |y: f32| (y - roof.0) / (roof.1 - roof.0).max(0.1);
        let mut q = Piece { home: it, mid, how: Move::Still, start: 0.0, takes: FLIGHT, apart: Vec3::ZERO, clock, glass: material == mat::GLASS, core: false, block: part == Part::BaseStone };
        let slide = |from: [f32; 3], swing: f32| Move::Slide { from: from.into(), swing };
        let grow = |x: f32, y: f32, z: f32| Move::Grow { base: Vec3::new(x0, y, 0.0), axes: Vec3::new(x, 0.0, z) };
        let mortar = |y: f32| match part {
            Part::BaseStone => -0.4 + (y + 1.7).max(0.0) / 2.5 * 1.2,
            Part::Chimney => chimney(y),
            Part::Slate => 7.0 + (y - top + 0.3) / 5.0 * 1.2,
            _ => wall(y) + 0.42,
        };
        if matches!(part, Part::Brick | Part::BaseStone | Part::Chimney | Part::Slate) && matches!(material, mat::MORTAR | mat::DARK) {
            // walls' mortar and the roof's boards go up in slices along with what covers them
            q.how = Move::Hidden;
            let h = if part == Part::Slate { 0.24 } else { 0.3 };
            let (a, b) = (lo.y, hi.y);
            let n = ((b - a) / h).ceil().max(1.0);
            for k in 0..n as usize {
                let (y0, y1) = (a + (b - a) * k as f32 / n, a + (b - a) * (k + 1) as f32 / n);
                if let Some(cut) = slice(p, y0, y1) {
                    let mut j = it;
                    j.m[1][3] += y0;
                    let (wy0, wy1) = (it.m[1][3] + y0, it.m[1][3] + y1);
                    if part == Part::Slate {
                        j.sat = 1.0;
                    }
                    let g = (wy0 - 0.9) * spread;
                    let apart = match part {
                        Part::BaseStone => Vec3::new(0.0, 0.0, if front { 0.35 } else { 0.0 }),
                        Part::Chimney => Vec3::new(0.0, rise(2.2) + (wy0 - top) * 0.14, 0.0),
                        Part::Slate => Vec3::new(0.0, rise(0.8), -0.2),
                        _ if front => Vec3::new(0.0, g, 0.25),
                        _ => Vec3::new(sides * 0.3, g, 0.0),
                    };
                    slices.push((cut, j, mortar(wy0), (mortar(wy1) - mortar(wy0)).max(0.02), wy0, apart));
                }
            }
            out.push(q);
            continue;
        }
        match part {
            Part::BaseStone => {
                if mid.y > -1.7 {
                    q.start = (mid.y + 1.7) / 2.5 * 1.2 - 0.1 + 0.2 * fx + 0.05 * r;
                    queue.push((out.len(), 1));
                }
                q.apart = if front { Vec3::new(grid.x * 0.6, 0.0, 0.9) } else { Vec3::ZERO };
            }
            Part::Brick => {
                q.start = wall(mid.y) - 0.1 + 0.20 * fx + 0.09 * r;
                q.apart = if front { grid + Vec3::Z * 1.4 } else { Vec3::new(sides * 0.95, grid.y, (mid.z + 4.0) * 0.08) };
                queue.push((out.len(), 0));
            }
            Part::Chimney => {
                q.start = chimney(mid.y) - 0.1 + 0.08 * r;
                q.apart = Vec3::new((mid.x - middle.x) * 0.12, rise(2.2) + (mid.y - top) * 0.14, 0.4);
                queue.push((out.len(), 0));
            }
            Part::Slate => {
                let f = slating(mid.y);
                q.start = 8.0 + 1.4 * f + 0.12 * fx + 0.08 * r;
                q.apart = Vec3::new(grid.x, rise(1.7) + 0.42 * (mid.y - top), 1.1 * ((mid.z + 4.0) / 4.3).clamp(-1.0, 1.0));
                if material == mat::SLATE {
                    queue.push((out.len(), 2));
                } else {
                    q.start = 9.4 + 0.3 * f;
                    q.how = slide([0.0, 0.6, 0.8], 0.0);
                    q.apart.y += 0.5;
                }
            }
            Part::Core => {
                q.how = Move::Grow { base: Vec3::new(x0, -2.4, 0.0), axes: Vec3::Y };
                (q.start, q.takes, q.core) = (1.0, 6.2, true);
            }
            Part::Plinth | Part::Belt | Part::Cornice => {
                // stone by stone, back to front along the sides and then across
                let way = if front { 0.4 + 0.6 * fx } else { 0.4 * (1.0 + mid.z / 8.0).clamp(0.0, 1.0) };
                let (start, takes, y, z) = match part {
                    Part::Plinth => (1.1, 0.5, 0.05, 2.0),
                    Part::Belt => (wall(mid.y) + 0.3, 0.7, grid.y, 2.7),
                    _ => (wall(top) - 0.25, 0.9, rise(-0.1), 1.9),
                };
                q.start = start + takes * way;
                q.how = slide([if front { 0.0 } else { sides * 1.2 }, 0.5, if front { 1.4 } else { 0.0 }], 0.25);
                q.apart = if front { Vec3::new(grid.x, y, z) } else { Vec3::new(sides * 1.3, y, 0.0) };
            }
            Part::Bracket => {
                q.start = 6.9 + if front { 1.1 * fx } else { -0.13 * mid.z };
                q.how = slide([0.0, -0.3, 1.3], 0.8);
                q.apart = if front { Vec3::new(grid.x, rise(-0.55), 3.1) } else { Vec3::new(sides * 0.5, rise(-0.1), 1.9) };
            }
            Part::Dentil => {
                q.start = 7.0 + 1.1 * fx;
                q.how = slide([0.0, -0.2, 0.9], 0.0);
                q.apart = Vec3::new(grid.x, rise(-0.2), 2.5);
            }
            Part::Window => {
                let y0 = it.m[1][3];
                q.start = if y0 < 0.0 { 1.35 } else { wall(y0 + 2.0) + 0.25 } + 0.12 * fx;
                q.takes = 0.85;
                q.how = slide([0.5, 0.25, 2.4], -0.9);
                q.apart = Vec3::new((it.m[0][3] - middle.x) * spread, (y0 - 0.9).max(-1.0) * spread + 0.15, if material == mat::GLASS { 4.4 } else { 3.5 });
            }
            Part::Door => {
                q.start = wall(3.9) + 0.35 + if matches!(material, mat::DOOR | mat::BRASS) { 0.3 } else { 0.0 };
                q.takes = 0.85;
                q.how = slide([-0.4, 0.1, 2.2], -1.3);
                q.apart = Vec3::new(0.0, 0.25, match material { mat::DOOR => 4.3, mat::BRASS => 4.8, mat::GLASS => 4.1, _ => 3.4 });
            }
            Part::Sill | Part::Key | Part::Hood | Part::Surround => {
                q.start = wall(mid.y) + 0.25 + 0.15 * fx;
                q.how = slide([0.0, 0.3, 1.8], 0.3);
                let z = match part { Part::Sill => 4.0, Part::Key => 3.8, Part::Hood => 4.1, _ => 2.9 };
                q.apart = Vec3::new(grid.x, grid.y + 0.1, z);
            }
            Part::GuardRail => {
                q.start = 8.7 + 0.5 * fx;
                q.how = slide([0.0, 0.2, 1.4], 0.0);
                q.apart = Vec3::new(grid.x, (4.9 - 0.9) * spread + (mid.y - 4.9) * 0.8, 5.0);
            }
            Part::Bell => {
                (q.start, q.how) = (9.9, slide([0.0, 0.0, 0.8], 0.0));
                q.apart = Vec3::new(0.6, 0.4, 3.4);
            }
            Part::Steps => {
                q.start = if mid.y < -0.3 { 0.5 } else { 1.0 + (mid.y + 0.1) * 0.9 };
                q.how = slide([0.0, 0.5, 1.6], 0.0);
                let k = ((mid.y + 0.2) / 0.2).clamp(0.0, 6.0);
                q.apart = Vec3::new(0.0, 0.16 * k, 1.2 + 0.15 * k);
            }
            Part::Area => {
                q.start = if hi.y - lo.y > 1.0 { 0.35 } else { 1.0 + 0.3 * fx };
                q.how = slide([0.0, 0.5, 1.0], 0.0);
                if mid.y > -0.3 {
                    q.apart = Vec3::new(0.0, 0.25, 1.5);
                }
            }
            Part::Railing => {
                q.start = 9.3 + 0.75 * fx + 0.1 * r;
                q.takes = 0.5;
                q.how = slide([0.0, 0.7, 0.9], 0.6);
                q.apart = Vec3::new(grid.x, 0.55 + 0.1 * r, 2.4);
            }
            Part::Gutter => {
                q.start = 9.1 + 0.5 * fx;
                q.how = slide([0.0, if hi.x - lo.x > 0.4 { 0.5 } else { -0.2 }, 0.7], 0.0);
                q.apart = if front { Vec3::new(grid.x, rise(0.25), 2.6) } else { Vec3::new(sides * 1.7, rise(0.25), 0.0) };
            }
            Part::Pipe => {
                q.start = 9.45 + 0.04 * mid.y;
                q.how = slide([0.0, 0.0, 0.7], 0.0);
                let long = hi.y - lo.y > 0.3;
                q.apart = if long { Vec3::new(0.75, 0.3 + grid.y, 2.6) } else { Vec3::new(1.15, grid.y, 2.9) };
            }
            Part::Dormer => {
                q.start = 7.3 + (mid.y - top - 0.4) / 1.9 * 0.9 + 0.35 * fx;
                q.how = slide([0.0, 0.6, 1.9], 0.3);
                let lid = if material == mat::LEAD { 0.5 } else { 0.0 };
                q.apart = Vec3::new((mid.x - middle.x) * spread, rise(1.8) + (mid.y - top - 1.0) * 0.5 + lid, 2.7 + if material == mat::GLASS { 0.8 } else { 0.0 });
            }
            Part::Pot => {
                (q.start, q.how) = (9.45 + 0.3 * r, slide([0.0, 1.0, 0.4], 1.5));
                q.apart = Vec3::new((mid.x - middle.x) * 0.12, rise(3.7) + 0.4 * r, 0.4);
            }
        }
        // above people's heads there is room to hang further out
        if front && q.apart.z > 1.0 && !matches!(part, Part::Brick | Part::BaseStone | Part::Slate | Part::Chimney | Part::Pot) {
            q.apart.z *= 1.0 + 0.45 * ((mid.y - 3.6) / 1.2).clamp(0.0, 1.0);
        }
        out.push(q);
    }

    // ---- the piles at the kerb, topped up as they empty ----
    queue.sort_by(|a, b| out[a.0].start.total_cmp(&out[b.0].start));
    let piles: [Vec<Pile>; 3] = {
        let pile = |x: f32, z: f32, n: [usize; 3], slot: [f32; 3]| Pile { at: Vec3::new(x0 + x, lie(x0 + x) - 0.02, z), n, slot: slot.into() };
        [
            vec![pile(0.35, 2.15, [5, 9, 6], [0.235, 0.0765, 0.114]), pile(2.0, 2.3, [5, 10, 6], [0.235, 0.0765, 0.114]), pile(w - 1.6, 2.2, [5, 9, 6], [0.235, 0.0765, 0.114])],
            vec![pile(w - 3.4, 2.1, [2, 8, 3], [0.62, 0.143, 0.31])],
            vec![pile(0.5, 3.35, [4, 26, 1], [0.30, 0.018, 0.5]), pile(w - 1.5, 3.4, [4, 26, 1], [0.30, 0.018, 0.5])],
        ]
    };
    let mut used = [0usize; 3];
    let mut left: HashMap<(u8, usize), f32> = HashMap::new();
    for (i, kind) in queue {
        let set = &piles[kind as usize];
        let room: usize = set.iter().map(|p| p.n.iter().product::<usize>()).sum();
        let slot = used[kind as usize] % room;
        used[kind as usize] += 1;
        let (p, k) = (&set[slot % set.len()], slot / set.len());
        let layer = p.n[0] * p.n[2];
        let cell = [k % p.n[0], p.n[1] - 1 - (k / layer).min(p.n[1] - 1), (k / p.n[0]) % p.n[2]];
        let from = p.at + p.slot * Vec3::new(cell[0] as f32 + 0.5, cell[1] as f32 + 0.5, cell[2] as f32 + 0.5);
        let q = &mut out[i];
        let (lo, hi) = boxes[q.home.proto as usize];
        // lies flat: the thinnest side up, the length along x
        let ax = axes(&q.home);
        let size = [0, 1, 2].map(|k| (hi - lo)[k] * ax[k].length());
        let thin = if kind == 1 { 2 } else { (0..3).min_by(|&a, &b| size[a].total_cmp(&size[b])).unwrap_or(2) };
        let n = ax[thin].normalize_or(Vec3::Y);
        let flat = Quat::from_rotation_arc(if n.y < 0.0 { -n } else { n }, Vec3::Y);
        let long = (0..3).filter(|&k| k != thin).max_by(|&a, &b| size[a].total_cmp(&size[b])).unwrap_or(0);
        let l = flat * ax[long].normalize_or(Vec3::X);
        let turn = Quat::from_rotation_y(l.z.atan2(l.x) + if kind == 2 { PI * 0.5 } else { 0.0 }) * flat;
        let side = kind != 2 && q.mid.z < -0.4;
        let high = if side { 1.6 } else { 0.55 + 0.5 * own(q.home.seed ^ 5) };
        let via = Vec3::new(q.mid.x + (from.x - q.mid.x) * 0.55, q.mid.y + high, q.mid.z + if side { 1.0 } else { 1.7 });
        q.takes = FLIGHT * (0.85 + 0.03 * from.distance(q.mid)) * (0.92 + 0.16 * own(q.home.seed ^ 9));
        let appear = left.insert((kind, slot), q.start + 0.03).unwrap_or(-1e9);
        q.how = Move::Fly { from: from - Vec3::Y * up, turn, via, appear };
    }

    // ---- slices, and floors that only show when the house hangs open ----
    let mut add = |q: Piece| extra.push(q);
    for (cut, inst, start, takes, base, apart) in slices {
        s.protos.push(cut);
        let home = ScatterInstance { proto: (s.protos.len() - 1) as u32, ..inst };
        add(Piece { mid: Vec3::new(middle.x, base, 0.0), how: Move::Grow { base: Vec3::new(0.0, base, 0.0), axes: Vec3::Y }, start, takes, apart, clock, ..Piece::still(home) });
    }
    if clock == 0 {
        use bevy_math::DVec3 as V;
        use foreplay_polyamour::building_trim::soft_box;
        let board = s.proto(&soft_box(V::new(-0.11, -0.02, -3.6), V::new(0.11, 0.02, 3.6), 0.004), mat::DARK);
        let joist = s.proto(&soft_box(V::new(-3.4, -0.10, -0.03), V::new(3.4, 0.10, 0.03), 0.006), mat::DARK);
        for y in [0.86f32, 4.2, 7.4, 10.3] {
            let mut deck = |proto: u32, at: Vec3, lift: f32| {
                let n = s.instances.len();
                s.put(proto, at.as_dvec3(), 0.0, V::ONE, 0.0);
                s.instances.truncate(n + 1);
                let mut home = s.instances.pop().unwrap_or_default();
                home.sat = 1.0;
                let at = at + Vec3::Y * 0.0;
                extra.push(Piece { mid: at, how: Move::Grow { base: Vec3::ZERO, axes: Vec3::ZERO }, start: 9.0, takes: 0.01, apart: Vec3::new((at.x - middle.x) * 0.1, (y - 0.9) * spread + lift, 0.0), clock, ..Piece::still(home) });
            };
            for k in 0..30 {
                deck(board, Vec3::new(x0 + 0.30 + 0.229 * k as f32, y, -4.0), 0.12);
            }
            for k in 0..15 {
                deck(joist, Vec3::new(middle.x, y - 0.14, -0.6 - 0.48 * k as f32), 0.0);
            }
        }
    }
    out
}

/// Lifts a scheduled house so that it stands on the slope.
pub fn lift(q: &mut Piece, dy: f32) {
    q.home.m[1][3] += dy;
    q.mid.y += dy;
    match &mut q.how {
        Move::Fly { from, via, .. } => {
            from.y += dy;
            via.y += dy;
        }
        Move::Grow { base, .. } => base.y += dy,
        _ => {}
    }
}
