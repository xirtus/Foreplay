// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Extra full-length strands at the front of the groom.
//!
//! The authored front section is one thin layer: scalp shows between its
//! strands, the parting is a wide bare strip and the hairline sits high on
//! the forehead. This grows more hair from the hair that is already there.
//! Every long strand in the front section gets a jittered copy (thickness),
//! and strands on the section's edge get copies rooted further out, onto the
//! forehead and into the parting (a lower, softer hairline). Copies follow
//! their parent, so they sweep and tie back the way the haircut does.
//!
//! Strands over the front and the crown also get a copy that stands a few
//! millimetres off the head. Without that volume the hair is a thin film on
//! the skull and the skull's outline shows through it.
//!
//! Copies are made once at the rest pose, pushed out of the head by the
//! contact solve, and kept as offsets in the parent's root frame.
//! Off switch: `FOREPLAY_PERSONA_HAIR_FILL=0`.

use std::collections::HashMap;

use bevy_math::{IVec3, Mat3, Vec3};
use foreplay_persona::HairStrand;

use super::hair_contact::parallel_map;
use super::hairline_fuzz::{Hash, edge_strands};

/// Shorter strands are baby hairs, not part of the haircut.
const LONG_M: f32 = 0.08;
/// Copies per edge strand, and how far out they may be rooted.
const EDGE_COPIES: usize = 6;
const OUTWARD_M: f32 = 0.010;
/// Copies per front strand inside the section.
const INNER_COPIES: usize = 1;
const JITTER_M: f32 = 0.0014;
/// Copies that give the front and crown volume, and how high they stand.
const LIFTED_COPIES: usize = 2;
const LIFT_MIN_M: f32 = 0.0010;
const LIFT_MAX_M: f32 = 0.0050;

pub(super) fn enabled() -> bool {
    std::env::var("FOREPLAY_PERSONA_HAIR_FILL").as_deref() != Ok("0")
}

/// Axes that turn with a strand's root: normal, flow direction, side.
pub(super) fn root_frame(strand: &HairStrand) -> Mat3 {
    let normal = strand.root_normal.normalize_or(Vec3::Y);
    let tip = strand.control_points.last().copied().unwrap_or(strand.root_pos);
    let flow = (tip - strand.root_pos)
        .reject_from(normal)
        .normalize_or(normal.any_orthonormal_vector());
    Mat3::from_cols(normal, flow, normal.cross(flow))
}

fn length(strand: &HairStrand) -> f32 {
    strand.control_points.windows(2).map(|pair| pair[0].distance(pair[1])).sum()
}

#[derive(Clone, Debug)]
struct Copy {
    root: Vec3,
    points: Vec<Vec3>,
}

/// Copies by parent curve, as offsets from the parent in its root frame.
#[derive(Debug, Default)]
pub(super) struct HairFill {
    by_curve: HashMap<usize, Vec<Copy>>,
    #[cfg(test)]
    count: usize,
}

impl HairFill {
    /// `rest` is every curve at the rest pose; `settle` moves a new strand
    /// out of the head and its root onto the skin.
    pub(super) fn new(rest: &[HairStrand], settle: impl Fn(&mut HairStrand) + Sync) -> Self {
        let long: Vec<usize> = (0..rest.len()).filter(|&i| length(&rest[i]) > LONG_M).collect();
        if long.is_empty() {
            return Self::default();
        }
        let roots: Vec<Vec3> = long.iter().map(|&i| rest[i].root_pos).collect();
        let (min, max) = roots
            .iter()
            .fold((roots[0], roots[0]), |(min, max), &p| (min.min(p), max.max(p)));
        // The front section: the front 45 % of the groom (+Z is forward),
        // above the ears.
        let front = |p: Vec3| {
            p.z > min.z + (max.z - min.z) * 0.55 && p.y >= min.y + (max.y - min.y) * 0.45
        };
        // The crown: the top quarter.
        let crown = |p: Vec3| p.y > min.y + (max.y - min.y) * 0.75;
        let head_centre = (min + max) * 0.5;
        let edges: HashMap<usize, Vec3> = edge_strands(&roots).into_iter().collect();
        let grid = Grid::new(&roots);
        let parents: Vec<(usize, usize)> = long
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, curve)| front(rest[curve].root_pos) || crown(rest[curve].root_pos))
            .collect();
        let grown = parallel_map(&parents, |&(index, curve)| {
            let parent = &rest[curve];
            let in_front = front(parent.root_pos);
            let edge = edges.get(&index).copied().filter(|_| in_front);
            let flat = if in_front { INNER_COPIES } else { 0 };
            let edge_copies = if edge.is_some() { EDGE_COPIES } else { 0 };
            let copies = flat + edge_copies + LIFTED_COPIES;
            let normal = parent.root_normal.normalize_or(Vec3::Y);
            let frame = root_frame(parent);
            let to_local = frame.transpose();
            let grow = |k: usize| {
                let mut rng =
                    Hash(0x51ab_3e07 ^ (curve as u32).wrapping_mul(0x9e37_79b9) ^ (k as u32) << 25);
                let jitter = (frame.y_axis * rng.signed() + frame.z_axis * rng.signed()) * JITTER_M;
                let mut offset = jitter;
                if let Some(away) = edge.filter(|_| (flat..flat + edge_copies).contains(&k)) {
                    let out = away.reject_from(normal).normalize_or_zero();
                    // Thins out toward the forehead.
                    let reach = rng.unit().powf(1.4) * OUTWARD_M;
                    // In the parting, stop at the hair on the other side.
                    let room = grid.room(parent.root_pos, out, OUTWARD_M);
                    offset += out * reach.min(room * 0.5);
                }
                let mut strand = parent.clone();
                strand.root_pos += offset;
                let lift = if k >= flat + edge_copies {
                    LIFT_MIN_M + (LIFT_MAX_M - LIFT_MIN_M) * rng.unit()
                } else {
                    0.0
                };
                let last = strand.control_points.len().saturating_sub(1).max(1) as f32;
                let spread = Vec3::new(rng.signed(), rng.signed(), rng.signed()) * JITTER_M;
                for (step, point) in strand.control_points.iter_mut().enumerate() {
                    // Keep the offset over the forehead, join the parent
                    // where the hair is gathered.
                    let t = step as f32 / last;
                    let keep = 1.0 - smoothstep(0.35, 0.9, t);
                    let up = (*point - head_centre).normalize_or(normal);
                    let rise = smoothstep(0.0, 0.12, t) * (1.0 - smoothstep(0.25, 0.6, t));
                    *point += offset * keep + spread * t.min(1.0 - t) * 2.0 + up * (lift * rise);
                }
                settle(&mut strand);
                let points = strand
                    .control_points
                    .iter()
                    .zip(&parent.control_points)
                    .map(|(&point, &from)| to_local * (point - from))
                    .collect();
                Copy {
                    root: to_local * (strand.root_pos - parent.root_pos),
                    points,
                }
            };
            (0..copies).map(grow).collect::<Vec<Copy>>()
        });
        Self {
            #[cfg(test)]
            count: grown.iter().map(Vec::len).sum(),
            by_curve: parents.iter().map(|&(_, curve)| curve).zip(grown).collect(),
        }
    }

    /// Whether this curve is in the filled part of the haircut.
    pub(super) fn covers(&self, curve: usize) -> bool {
        self.by_curve.contains_key(&curve)
    }

    /// Copies for the strands rendered out of `curve_count` curves (rendered
    /// i = curve i*n/rendered, as `strands_at_pose` samples them).
    pub(super) fn grow(&self, strands: &[HairStrand], curve_count: usize) -> Vec<HairStrand> {
        let mut out = Vec::new();
        for (index, parent) in strands.iter().enumerate() {
            let curve = (index as u64 * curve_count as u64 / strands.len() as u64) as usize;
            let Some(copies) = self.by_curve.get(&curve) else {
                continue;
            };
            let frame = root_frame(parent);
            for copy in copies {
                let mut strand = parent.clone();
                strand.root_pos += frame * copy.root;
                for (point, &offset) in strand.control_points.iter_mut().zip(&copy.points) {
                    *point += frame * offset;
                }
                out.push(strand);
            }
        }
        out
    }
}

/// Points added inside each strand segment by [`rounded`].
const ROUND_STEPS: usize = 2;

/// The strand as a smooth curve through its own points (Catmull-Rom). The
/// authored strands have few points, and close up the bends show as corners.
pub(super) fn rounded(strand: &HairStrand) -> HairStrand {
    // The root is stored apart from the other points; widths include it.
    let points: Vec<Vec3> =
        std::iter::once(strand.root_pos).chain(strand.control_points.iter().copied()).collect();
    if points.len() < 3 || strand.widths.len() != points.len() {
        return strand.clone();
    }
    let last = points.len() - 1;
    let mut out = strand.clone();
    out.control_points.clear();
    out.widths.clear();
    for i in 0..last {
        let (p1, p2) = (points[i], points[i + 1]);
        let p0 = if i == 0 { p1 * 2.0 - p2 } else { points[i - 1] };
        let p3 = if i + 1 == last { p2 * 2.0 - p1 } else { points[i + 2] };
        for step in 0..=ROUND_STEPS {
            let t = step as f32 / (ROUND_STEPS + 1) as f32;
            let (t2, t3) = (t * t, t * t * t);
            out.control_points.push(
                (p1 * 2.0
                    + (p2 - p0) * t
                    + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2
                    + (p1 * 3.0 - p0 - p2 * 3.0 + p3) * t3)
                    * 0.5,
            );
            out.widths.push(strand.widths[i] + (strand.widths[i + 1] - strand.widths[i]) * t);
        }
    }
    out.control_points.push(points[last]);
    out.widths.push(strand.widths[last]);
    out.control_points.remove(0);
    out
}

fn smoothstep(from: f32, to: f32, x: f32) -> f32 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

struct Grid<'a> {
    roots: &'a [Vec3],
    cells: HashMap<IVec3, Vec<usize>>,
}

const CELL_M: f32 = 0.005;

impl<'a> Grid<'a> {
    fn new(roots: &'a [Vec3]) -> Self {
        let mut cells: HashMap<IVec3, Vec<usize>> = HashMap::new();
        for (index, &root) in roots.iter().enumerate() {
            cells.entry((root / CELL_M).floor().as_ivec3()).or_default().push(index);
        }
        Self { roots, cells }
    }

    /// Free distance from `from` along `out` before another root lies within
    /// a 1.5 mm wide path (roots closer than 1 mm are neighbours, not a wall).
    fn room(&self, from: Vec3, out: Vec3, limit: f32) -> f32 {
        let centre = (from / CELL_M).floor().as_ivec3();
        let cells = (limit / CELL_M).ceil() as i32;
        let mut room = limit * 2.0;
        for dz in -cells..=cells {
            for dy in -cells..=cells {
                for dx in -cells..=cells {
                    let Some(bucket) = self.cells.get(&(centre + IVec3::new(dx, dy, dz))) else {
                        continue;
                    };
                    for &other in bucket {
                        let to = self.roots[other] - from;
                        let along = to.dot(out);
                        if along > 0.001 && (to - out * along).length() < 0.0015 {
                            room = room.min(along);
                        }
                    }
                }
            }
        }
        room
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat 4 x 4 cm patch of 10 cm strands growing up (+Y normal) and
    /// swept to +X.
    fn patch() -> Vec<HairStrand> {
        let mut out = Vec::new();
        for i in 0..40 {
            for j in 0..40 {
                let root = Vec3::new(i as f32 * 0.001, 0.0, j as f32 * 0.001);
                out.push(HairStrand {
                    root_pos: root,
                    root_normal: Vec3::Y,
                    control_points: (0..8)
                        .map(|k| root + Vec3::new(k as f32 * 0.0145, 0.002, 0.0))
                        .collect(),
                    widths: vec![0.00004; 8],
                    ..Default::default()
                });
            }
        }
        out
    }

    #[test]
    fn front_edge_grows_outward_and_copies_join_their_parent_at_the_tip() {
        let rest = patch();
        let fill = HairFill::new(&rest, |_| {});
        let grown = fill.grow(&rest, rest.len());
        assert_eq!(grown.len(), fill.count);
        assert!(grown.len() > 700, "{}", grown.len());
        let front = grown.iter().map(|s| s.root_pos.z).fold(f32::MIN, f32::max);
        assert!(front > 0.042 && front < 0.039 + OUTWARD_M + 2.0 * JITTER_M, "front {front}");
        for strand in &grown {
            let tip = strand.control_points.last().unwrap();
            assert!(rest.iter().any(|r| r.control_points[7].distance(*tip) < 1e-5));
        }
    }

    #[test]
    fn rounding_keeps_the_points_and_softens_the_bend() {
        let bend = |points: &[Vec3]| {
            points
                .windows(3)
                .map(|p| (p[1] - p[0]).angle_between(p[2] - p[1]))
                .fold(0.0, f32::max)
        };
        let points: Vec<Vec3> =
            (0..8).map(|k| Vec3::new((k as f32 * 0.5).cos(), (k as f32 * 0.5).sin(), 0.0)).collect();
        let strand = HairStrand {
            root_pos: points[0],
            control_points: points[1..].to_vec(),
            widths: vec![0.00004; 8],
            ..Default::default()
        };
        let round = rounded(&strand);
        assert_eq!(round.control_points.len(), 7 * (ROUND_STEPS + 1));
        assert_eq!(round.widths.len(), round.control_points.len() + 1);
        for (i, p) in points.iter().enumerate().skip(1) {
            assert!(round.control_points[i * (ROUND_STEPS + 1) - 1].distance(*p) < 1e-5);
        }
        assert!(bend(&round.control_points) < bend(&points) * 0.6);
    }

    #[test]
    fn copies_turn_with_the_head() {
        let rest = patch();
        let fill = HairFill::new(&rest, |_| {});
        let turn = Mat3::from_rotation_z(0.7);
        let turned: Vec<_> = rest
            .iter()
            .map(|s| HairStrand {
                root_pos: turn * s.root_pos,
                root_normal: turn * s.root_normal,
                control_points: s.control_points.iter().map(|&p| turn * p).collect(),
                ..s.clone()
            })
            .collect();
        let straight = fill.grow(&rest, rest.len());
        let rotated = fill.grow(&turned, rest.len());
        for (a, b) in straight.iter().zip(&rotated) {
            assert!((turn * a.control_points[3]).distance(b.control_points[3]) < 1e-5);
        }
    }

    #[test]
    fn lower_tiers_only_copy_the_curves_they_keep() {
        let rest = patch();
        let fill = HairFill::new(&rest, |_| {});
        let half: Vec<_> = rest.iter().step_by(2).cloned().collect();
        let grown = fill.grow(&half, rest.len()).len();
        assert!(grown > fill.count / 3 && grown < fill.count * 2 / 3);
    }
}
