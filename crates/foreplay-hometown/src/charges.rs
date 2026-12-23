// SPDX-License-Identifier: MPL-2.0
//! Plans a controlled demolition: which columns and walls are cut on which storeys, and when.
//!
//! As on real jobs, a few storeys are shot and not only the lowest, the middle of the house goes
//! first and pulls the rest inwards, and a delay between storeys keeps it coming down in pieces.

use crate::parts::{Frame, PartKind};
use bevy_math::{Vec2, Vec3};

/// What is shot when. See [`Plan::for_height`].
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Heights of the cuts above the ground, metres.
    pub levels: Vec<f32>,
    /// Seconds from the middle of the house to its furthest corner.
    pub spread: f32,
    /// Seconds from one level to the next one up.
    pub rise: f32,
    /// Seconds by which neighbours differ at random, so that not everything goes at once.
    pub scatter: f32,
    /// Metres of each column that are cut out, and how fast it is thrown inwards.
    pub gap: f32,
    pub kick: f32,
}

/// One charge on one part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Charge {
    pub second: f32,
    pub part: u32,
    /// Speed the cut piece is thrown with.
    pub kick: Vec3,
}

impl Plan {
    /// A usual plan for a house of this height: cuts near the ground, at a sixth, a third and half
    /// of a tower, and only near the ground of a low house.
    #[must_use]
    pub fn for_height(top: f32) -> Self {
        let levels = if top < 30.0 { vec![1.2] } else { [0.0, 1.0 / 6.0, 1.0 / 3.0, 0.5].iter().map(|k| 1.2 + k * top).collect() };
        Self { levels, spread: (top * 0.012).clamp(0.5, 3.0), rise: 0.5, scatter: 0.1, gap: 1.2, kick: 9.0 }
    }

    /// The charges in the order in which they go off: on each column, core wall and bearing wall
    /// that a level cuts. A column that two levels meet is cut once, by the lower one.
    #[must_use]
    pub fn charges(&self, f: &Frame) -> Vec<Charge> {
        let (lo, hi) = f.parts.iter().fold((Vec2::MAX, Vec2::MIN), |(a, b), p| (a.min(p.center.truncate()), b.max(p.center.truncate())));
        let (mid, wide) = ((lo + hi) * 0.5, ((hi - lo).length() * 0.5).max(1.0));
        let mut out: Vec<Charge> = Vec::new();
        for (i, p) in f.parts.iter().enumerate() {
            if !matches!(p.kind, PartKind::Column | PartKind::CoreWall | PartKind::Masonry) {
                continue;
            }
            let r = p.reach().z;
            let Some(level) = self.levels.iter().position(|z| (p.center.z - r..p.center.z + r).contains(z)) else { continue };
            let off = mid - p.center.truncate();
            let chance = (i as u32).wrapping_mul(2_654_435_761) as f32 / u32::MAX as f32;
            out.push(Charge {
                second: off.length() / wide * self.spread + level as f32 * self.rise + chance * self.scatter,
                part: i as u32,
                kick: off.normalize_or(Vec2::X).extend(0.0) * self.kick,
            });
        }
        out.sort_by(|a, b| a.second.total_cmp(&b.second).then(a.part.cmp(&b.part)));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parts::Part;

    #[test]
    fn the_middle_goes_first_and_each_column_once() {
        let column = |x: f32, z: f32| Part { kind: PartKind::Column, center: Vec3::new(x, 0.0, z), half: Vec3::new(0.2, 0.2, 4.0), ..Default::default() };
        let f = Frame { parts: vec![column(-20.0, 4.0), column(0.0, 4.0), column(20.0, 4.0), column(0.0, 12.0), column(0.0, 20.0)], ..Default::default() };
        let plan = Plan { levels: vec![1.0, 7.0, 12.0], spread: 2.0, rise: 0.5, scatter: 0.0, gap: 1.0, kick: 5.0 };
        let c = plan.charges(&f);
        assert_eq!(c.iter().map(|c| c.part).collect::<Vec<_>>(), [1, 3, 0, 2]);
        assert!((c[1].second - 1.0).abs() < 1e-6 && (c[3].second - 2.0).abs() < 1e-6, "{c:?}");
        assert!(c[2].kick.x > 4.9 && c[3].kick.x < -4.9, "not thrown inwards: {c:?}");
    }
}
