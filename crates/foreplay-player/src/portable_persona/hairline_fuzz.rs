// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Hairline fuzz: short, fine, wispy strands grown beside the groom's edge
//! roots, so the hairline fades into the skin instead of stopping at a hard
//! line with skin showing between the front strands. Real hairlines have a
//! band of vellus and baby hairs; authored grooms usually leave it out.
//!
//! Edge roots are found once at the rest pose: a root is on the edge when
//! its neighbours within `RADIUS_M` all lie to one side of it. A low
//! neighbour count alone also picked the sparsely rooted crown, which then
//! grew a cap of fuzz over the smooth pulled-back hair. Each edge strand then grows `PER_EDGE` fuzz strands from
//! jittered roots that follow the parent's first direction with a curl.

use std::collections::HashMap;

use bevy_math::{IVec3, Vec3};
use foreplay_persona::HairStrand;

/// `FOREPLAY_PERSONA_HAIRLINE_FUZZ=0` turns the fuzz off.
pub(super) const FUZZ_ENV: &str = "FOREPLAY_PERSONA_HAIRLINE_FUZZ";

const RADIUS_M: f32 = 0.004;
/// How far the neighbours' centre sits from an edge root, in radii (a straight
/// edge gives 0.42; an even patch about 0).
const ONE_SIDED: f32 = 0.28;
const PER_EDGE: usize = 12;
const JITTER_M: f32 = 0.0015;
/// Fuzz roots step out of the groom onto the skin by up to this much.
const OUTWARD_M: f32 = 0.009;
const MIN_LEN_M: f32 = 0.005;
const MAX_LEN_M: f32 = 0.014;
const POINTS: usize = 6;
const WIDTH_SCALE: f32 = 0.8;

pub(super) fn enabled() -> bool {
    std::env::var(FUZZ_ENV).map_or(true, |value| value != "0")
}

/// Strands whose roots sit on the groom's edge, each with the direction
/// out of the groom (away from its neighbours' centroid).
pub(super) fn edge_strands(roots: &[Vec3]) -> Vec<(usize, Vec3)> {
    if roots.is_empty() {
        return Vec::new();
    }
    let cell = |point: Vec3| (point / RADIUS_M).floor().as_ivec3();
    let mut grid: HashMap<IVec3, Vec<usize>> = HashMap::new();
    for (index, &root) in roots.iter().enumerate() {
        grid.entry(cell(root)).or_default().push(index);
    }
    let radius_sq = RADIUS_M * RADIUS_M;
    let stats: Vec<(usize, Vec3)> = roots
        .iter()
        .map(|&root| {
            let centre = cell(root);
            let mut count = 0;
            let mut sum = Vec3::ZERO;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(bucket) = grid.get(&(centre + IVec3::new(dx, dy, dz))) {
                            for &other in bucket {
                                if roots[other].distance_squared(root) <= radius_sq {
                                    count += 1;
                                    sum += roots[other];
                                }
                            }
                        }
                    }
                }
            }
            (count, root - sum / count.max(1) as f32)
        })
        .collect();
    let mut sorted: Vec<usize> = stats.iter().map(|(count, _)| *count).collect();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    stats
        .iter()
        .enumerate()
        .filter(|(_, (count, away))| *count < median && away.length() > ONE_SIDED * RADIUS_M)
        .map(|(index, (_, away))| (index, away.normalize_or_zero()))
        .collect()
}

/// Grow fuzz strands for the given edge parents (source space, before the
/// world transform).
pub(super) fn grow(parents: &[(&HairStrand, Vec3)], seed: u32) -> Vec<HairStrand> {
    let mut out = Vec::with_capacity(parents.len() * PER_EDGE);
    for (index, &(parent, away)) in parents.iter().enumerate() {
        let Some(&first) = parent.control_points.first() else {
            continue;
        };
        let normal = parent.root_normal.normalize_or(Vec3::Y);
        let along = (first - parent.root_pos).normalize_or(normal);
        let tangent = along.reject_from(normal).normalize_or(normal.any_orthonormal_vector());
        let bitangent = normal.cross(tangent);
        let outward = away.reject_from(normal).normalize_or(tangent);
        let width = parent.widths.first().copied().unwrap_or(0.00003) * WIDTH_SCALE;
        for k in 0..PER_EDGE {
            let mut rng = Hash(seed ^ (index as u32).wrapping_mul(0x9e37_79b9) ^ (k as u32) << 24);
            // Squared: dense at the edge, thinning out gradually over 9 mm
            // so the bare forehead triangle and the parting fill without a
            // painted line.
            let reach = rng.unit() * rng.unit();
            let root = parent.root_pos
                + outward * reach * OUTWARD_M
                + tangent * rng.signed() * JITTER_M
                + bitangent * rng.signed() * JITTER_M;
            // Shorter and finer the further out (baby hairs).
            let length = (MIN_LEN_M + (MAX_LEN_M - MIN_LEN_M) * rng.unit()) * (1.0 - 0.5 * reach);
            // Fuzz lifts off the skin and lies down toward the parent's flow.
            let lift = 0.35 + 0.4 * rng.unit();
            let flow = (along + outward * 0.5).normalize_or(along);
            let direction = (flow * (1.0 - lift) + normal * lift).normalize();
            let curl_phase = rng.unit() * std::f32::consts::TAU;
            let curl_amp = 0.0006 + 0.0012 * rng.unit();
            let control_points: Vec<Vec3> = (1..=POINTS)
                .map(|step| {
                    let t = step as f32 / POINTS as f32;
                    // Gravity bends the tip back toward the scalp.
                    let bend = -normal * (0.35 * length * t * t);
                    let curl = (tangent * (curl_phase + t * 5.0).sin()
                        + bitangent * (curl_phase + t * 5.0).cos())
                        * curl_amp
                        * t;
                    root + direction * (length * t) + bend + curl
                })
                .collect();
            let widths = (0..POINTS).map(|step| width * (1.0 - 0.7 * step as f32 / POINTS as f32)).collect();
            out.push(HairStrand {
                root_pos: root,
                root_normal: normal,
                control_points,
                widths,
                tint: parent.tint,
            });
        }
    }
    out
}

/// Small deterministic hash RNG (no global state, same fuzz every frame).
pub(super) struct Hash(pub(super) u32);

impl Hash {
    fn next(&mut self) -> u32 {
        let mut x = self.0.wrapping_add(0x6d2b_79f5);
        self.0 = x;
        x = (x ^ (x >> 15)).wrapping_mul(x | 1);
        x ^= x.wrapping_add((x ^ (x >> 7)).wrapping_mul(x | 61));
        x ^ (x >> 14)
    }

    pub(super) fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }

    pub(super) fn signed(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_is_the_rim_of_a_dense_patch() {
        let mut roots = Vec::new();
        for i in 0..30 {
            for j in 0..30 {
                roots.push(Vec3::new(i as f32 * 0.001, j as f32 * 0.001, 0.0));
            }
        }
        let edge = edge_strands(&roots);
        let centre = 15 * 30 + 15;
        assert!(!edge.iter().any(|(index, _)| *index == centre));
        let corner = edge.iter().find(|(index, _)| *index == 0).expect("corner root is on the edge");
        assert!(corner.1.x < 0.0 && corner.1.y < 0.0, "corner points out of the patch");
        assert!(edge.len() < roots.len() / 4);
    }

    #[test]
    fn a_sparse_crown_is_not_an_edge() {
        let mut roots = Vec::new();
        for i in 0..60 {
            for j in 0..60 {
                roots.push(Vec3::new(i as f32 * 0.0005, j as f32 * 0.0005, 0.0));
            }
        }
        let dense = roots.len();
        for i in 0..20 {
            for j in 0..20 {
                roots.push(Vec3::new(1.0 + i as f32 * 0.0015, j as f32 * 0.0015, 0.0));
            }
        }
        let edge = edge_strands(&roots);
        let middle = dense + 10 * 20 + 10;
        assert!(!edge.iter().any(|(index, _)| *index == middle));
        assert!(edge.iter().any(|(index, _)| *index == dense));
    }

    #[test]
    fn fuzz_is_short_fine_and_deterministic() {
        let parent = HairStrand {
            root_pos: Vec3::ZERO,
            root_normal: Vec3::Y,
            control_points: vec![Vec3::new(0.0, 0.002, 0.01), Vec3::new(0.0, 0.0, 0.08)],
            widths: vec![0.00004, 0.00002],
            tint: Vec3::ONE,
        };
        let a = grow(&[(&parent, Vec3::X)], 7);
        let b = grow(&[(&parent, Vec3::X)], 7);
        assert_eq!(a.len(), PER_EDGE);
        assert_eq!(a[0].control_points, b[0].control_points);
        for strand in &a {
            let tip = *strand.control_points.last().unwrap();
            assert!(tip.distance(strand.root_pos) <= MAX_LEN_M * 1.2);
            assert!(strand.widths[0] < parent.widths[0]);
            assert!(strand.root_pos.x >= 0.0, "fuzz steps out of the groom");
        }
    }
}
