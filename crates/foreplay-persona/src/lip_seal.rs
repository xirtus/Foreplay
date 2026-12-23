// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Lips that stay shut until a muscle opens them.
//!
//! Every expression shape moves both lips, and never by quite the same
//! amount, so a pucker or a one-sided smile leaves a slit between them. Real
//! lips are soft and rest on each other. [`LipSeal`] brings the two edges back
//! together and lets the skin around them follow.

use std::collections::{BinaryHeap, HashMap, HashSet};

use bevy_math::Vec3;
use foreplay_people::FaceMuscles;

/// How far from the slit the skin still follows, cm.
const REACH: f32 = 2.4;
/// The furthest either lip is moved, cm.
const FURTHEST: f32 = 1.0;

/// Smiles up to here keep the lips together.
pub(crate) const RESTING_SMILE: f32 = 0.3;

/// How firmly the lips of `m` are held shut, `[left, right]`, 0 to 1.
#[must_use]
pub fn held_shut(m: &FaceMuscles) -> [f32; 2] {
    let most = |a: [f32; 2]| a[0].max(a[1]);
    // Both corners well up is an open smile. One corner alone, or the trace of
    // a smile on a resting face, is a closed one.
    let smile = m.zygomaticus_major[0].min(m.zygomaticus_major[1]) - RESTING_SMILE;
    // A funnel opens the lips, unless they are puckered shut.
    let open = (6.0 * m.jaw_open)
        .max(2.0 * most(m.depressor_labii))
        .max(2.0 * most(m.levator_labii))
        .max(3.0 * (most(m.funnel) - most(m.orbicularis_oris)))
        .max(4.0 * smile)
        .max(4.0 * m.tongue_out);
    let shut = 1.0 - open.clamp(0.0, 1.0);
    m.lips_together.map(|v| shut.max(v.clamp(0.0, 1.0)))
}

/// One skin vertex and the places on the seam it follows.
#[derive(Debug, Clone)]
struct Follower {
    vertex: u32,
    /// Index into [`LipSeal::seam`] and weight.
    seam: Vec<(u32, f32)>,
}

/// Holds the lips of a head shut. Built once per mesh.
#[derive(Debug, Clone)]
pub struct LipSeal {
    /// Vertices of the seam, those of both lips.
    seam: Vec<u32>,
    /// For each of them, those above and below it with their weights.
    across: Vec<Vec<(u32, f32)>>,
    /// 0 on the person's right to 1 on the left, per seam vertex.
    left: Vec<f32>,
    followers: Vec<Follower>,
}

#[derive(PartialEq)]
struct Near(f32, u32);
impl Eq for Near {}
impl PartialOrd for Near {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Near {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.0.total_cmp(&self.0)
    }
}

impl LipSeal {
    /// `seam` is the strip of `faces` that joins the lips.
    #[must_use]
    pub fn new(rest_cm: &[Vec3], faces: &[[u32; 3]], seam: &[[u32; 3]]) -> Self {
        /// How far along the lips counts as above and below, cm.
        const ABREAST: f32 = 0.18;
        let joins: HashSet<[u32; 3]> = seam.iter().copied().collect();
        let mut seam: Vec<u32> = seam.iter().flatten().copied().collect();
        seam.sort_unstable();
        seam.dedup();
        let x = |i: u32| rest_cm[i as usize].x;
        let across = seam
            .iter()
            .map(|&a| {
                let near = seam
                    .iter()
                    .enumerate()
                    .map(|(k, &b)| (k as u32, (-((x(a) - x(b)) / ABREAST).powi(2)).exp()));
                normal(near.filter(|(_, w)| *w > 0.01).collect(), 1.0)
            })
            .collect();
        let left = seam
            .iter()
            .map(|&i| {
                let t = (x(i) / 1.2 + 0.5).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            })
            .collect();

        // Along the skin, not across the slit, so that a lip does not follow
        // the other one.
        let mut beside: HashMap<u32, Vec<u32>> = HashMap::new();
        for t in faces.iter().filter(|t| !joins.contains(*t)) {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                beside.entry(a).or_default().push(b);
                beside.entry(b).or_default().push(a);
            }
        }
        let mut far: HashMap<u32, Vec<(u32, f32)>> = HashMap::new();
        for (k, &from) in seam.iter().enumerate() {
            let mut best: HashMap<u32, f32> = HashMap::from([(from, 0.0)]);
            let mut heap = BinaryHeap::from([Near(0.0, from)]);
            while let Some(Near(d, v)) = heap.pop() {
                if best[&v] < d {
                    continue;
                }
                far.entry(v).or_default().push((k as u32, d));
                for &n in beside.get(&v).into_iter().flatten() {
                    let d = d + rest_cm[v as usize].distance(rest_cm[n as usize]);
                    if d < REACH && best.get(&n).is_none_or(|&b| d < b) {
                        best.insert(n, d);
                        heap.push(Near(d, n));
                    }
                }
            }
        }
        let mut followers: Vec<Follower> = far
            .into_iter()
            .map(|(vertex, list)| {
                let least = list.iter().map(|(_, d)| *d).fold(REACH, f32::min);
                let t = 1.0 - least / REACH;
                let wide = 0.1 + 0.4 * least;
                let near = list
                    .iter()
                    .map(|&(k, d)| (k, (-((d - least) / wide).powi(2)).exp()))
                    .filter(|(_, w)| *w > 0.01);
                Follower {
                    vertex,
                    seam: normal(near.collect(), t * t * (3.0 - 2.0 * t)),
                }
            })
            .collect();
        followers.sort_unstable_by_key(|f| f.vertex);
        Self {
            seam,
            across,
            left,
            followers,
        }
    }

    /// Brings the lips of `posed` as near to each other as they are in
    /// `still`. `cm` is one centimetre in their unit, `hold` from [`held_shut`].
    pub fn close(&self, still: &[Vec3], posed: &mut [Vec3], cm: f32, hold: [f32; 2]) {
        if hold == [0.0; 2] {
            return;
        }
        let went: Vec<Vec3> = self
            .seam
            .iter()
            .map(|&i| posed[i as usize] - still[i as usize])
            .collect();
        // Both lips go where the two of them went on average.
        let go: Vec<Vec3> = (0..self.seam.len())
            .map(|k| {
                let both: Vec3 = self.across[k]
                    .iter()
                    .map(|(j, w)| went[*j as usize] * *w)
                    .sum();
                let hold = hold[1] + (hold[0] - hold[1]) * self.left[k];
                ((both - went[k]) * hold).clamp_length_max(FURTHEST * cm)
            })
            .collect();
        for f in &self.followers {
            posed[f.vertex as usize] += f
                .seam
                .iter()
                .map(|(k, w)| go[*k as usize] * *w)
                .sum::<Vec3>();
        }
    }
}

/// Weights that add up to `sum`.
fn normal(mut list: Vec<(u32, f32)>, sum: f32) -> Vec<(u32, f32)> {
    let k = sum / list.iter().map(|(_, w)| w).sum::<f32>().max(1e-9);
    list.iter_mut().for_each(|(_, w)| *w *= k);
    list
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two sheets of skin, 41 by 31 points each, that meet in a seam.
    fn lips() -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<[u32; 3]>) {
        let (wide, high) = (41_u32, 62_u32);
        let at = |x: u32, y: u32| y * wide + x;
        let points = (0..high)
            .flat_map(|y| (0..wide).map(move |x| (x, y)))
            .map(|(x, y)| {
                let up = if y < 31 {
                    y as f32 * 0.1 - 3.02
                } else {
                    (y - 31) as f32 * 0.1 + 0.02
                };
                Vec3::new(x as f32 * 0.1 - 2.0, up, 0.0)
            })
            .collect();
        let row = |y: u32| {
            (0..wide - 1).flat_map(move |x| {
                [
                    [at(x, y), at(x + 1, y), at(x, y + 1)],
                    [at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)],
                ]
            })
        };
        (
            points,
            (0..high - 1).flat_map(row).collect(),
            row(30).collect(),
        )
    }

    #[test]
    fn a_slit_closes_and_the_skin_follows() {
        let (still, faces, seam) = lips();
        let seal = LipSeal::new(&still, &faces, &seam);
        let mut posed = still.clone();
        // The whole upper lip lifts, more toward one corner.
        for p in posed.iter_mut().filter(|p| p.y > 0.0) {
            p.y += 0.2 + 0.05 * p.x;
        }
        let parted = posed.clone();
        seal.close(&still, &mut posed, 1.0, [0.0; 2]);
        assert_eq!(posed, parted, "open lips are left alone");
        seal.close(&still, &mut posed, 1.0, [1.0; 2]);
        for x in 3..38 {
            let (low, up) = (30 * 41 + x, 31 * 41 + x);
            let gap = posed[up].y - posed[low].y;
            assert!((gap - 0.04).abs() < 0.02, "{gap} at {x}");
            assert!(posed[low].y > still[low].y && posed[up].y < parted[up].y);
            // The far edges of the skin stay where they were.
            assert_eq!(posed[x], parted[x]);
            assert_eq!(posed[61 * 41 + x], parted[61 * 41 + x]);
        }
    }

    #[test]
    fn muscles_that_open_the_mouth_break_the_seal() {
        use foreplay_people::Expression;
        for (e, shut) in [
            (Expression::Neutral, true),
            (Expression::Pucker, true),
            (Expression::Smirk, true),
            (Expression::PuffedCheeks, true),
            (Expression::BigSmile, false),
            (Expression::TalkAh, false),
            (Expression::TongueOut, false),
        ] {
            assert_eq!(
                held_shut(&e.muscles()),
                [f32::from(u8::from(shut)); 2],
                "{e:?}"
            );
        }
    }
}
