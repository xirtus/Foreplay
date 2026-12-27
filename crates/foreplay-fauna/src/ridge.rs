//! What shows through thin skin: ribs, the edge of the loin, the spine of the
//! shoulder blade, hollows, folds and tendons.
//!
//! Drawn from the side, in metres of the animal as its sheet has it, and pushed
//! into the skin once it is grown. Soft flesh would have swallowed them.

use crate::flesh::Vertex;
use crate::plan::Plan;
use bevy_math::{Vec2, Vec3, vec2};

/// A line under the skin: its points (height, forward), how far it stands out
/// in millimetres (less than nothing is a groove), and how wide it is in metres.
pub(crate) type Ridge = (Vec<[f32; 2]>, f32, f32);

/// The belly of a muscle: its points (height, forward, half its breadth there),
/// and how far it stands out in millimetres.
pub(crate) type Belly = (Vec<[f32; 3]>, f32);

/// How far bellies lift the skin at a place: the highest one there, so that a
/// groove runs where two meet.
fn swell(all: &[Belly], p: Vec2) -> f32 {
    // Softly the highest, over a millimetre and a half.
    let sum: f32 = all
        .iter()
        .map(|(line, high)| {
            let near = line.windows(2).fold(9.0_f32, |near, w| {
                let (a, b) = (vec2(w[0][0], w[0][1]), vec2(w[1][0], w[1][1]));
                let t = ((p - a).dot(b - a) / a.distance_squared(b).max(1e-9)).clamp(0.0, 1.0);
                near.min(p.distance(a.lerp(b, t)) / (w[0][2] + t * (w[1][2] - w[0][2])))
            });
            // Round on top, and running out flat into bare skin.
            (high * smooth(1.45, 0.25, near) / SOFT).exp() - 1.0
        })
        .sum();
    SOFT * sum.ln_1p()
}

const SOFT: f32 = 1.5;

/// A pad of fat or loose skin that hangs from the bones and lags behind them.
/// At rest it is already in the skin; this says where, for whoever moves it.
#[derive(Clone, Copy, Debug)]
pub struct Pad {
    pub name: &'static str,
    /// The bone it hangs from, and the next one, which it reaches.
    pub bones: [usize; 2],
    /// There is another on the other side of the animal, at minus x.
    pub both_sides: bool,
    /// Its middle, in metres of the standing animal.
    pub centre: Vec3,
    /// The way it runs.
    pub along: Vec3,
    /// Half its length, height and thickness.
    pub half: Vec3,
    /// How deep the soft part is, in metres.
    pub deep: f32,
}

impl Plan {
    /// The pads of fat and the loose skin of the pig, the cow, the bull, the
    /// big cats and the wolves; nobody else's are written down so far.
    pub fn soft_parts(&self) -> Vec<Pad> {
        if let Some(all) = crate::loose_skin::pads(self) {
            return all;
        }
        let all = match self.name {
            "pig" => crate::swine::pads(),
            "cow" => crate::cattle::pads(true),
            "bull" => crate::cattle::pads(false),
            _ => Vec::new(),
        };
        let size = self.skin.size;
        all.into_iter()
            .map(|p| Pad {
                centre: p.centre * size,
                half: p.half * size,
                deep: p.deep * size,
                ..p
            })
            .collect()
    }
}

/// How far each place of the skin is lifted.
pub(crate) fn lift(plan: &Plan, skin: &[Vertex]) -> Option<Vec<f32>> {
    let bellies = match plan.skin.dog.and_then(|look| look.shape) {
        Some(shape) => shape.bellies(),
        None => crate::lion_body::Bare::bellies(plan.name),
    };
    let (all, thin) = match plan.name {
        "cow" | "bull" => (crate::cattle::ridges(), 1.6 * plan.skin.stock?.thin()),
        "pig" => (crate::swine::ridges(false), 1.2),
        "boar" => (crate::swine::ridges(true), 1.0),
        "buffalo" => (crate::buffalo::ridges(false), 0.62),
        "bison" => (crate::buffalo::ridges(true), 0.95),
        _ if !bellies.is_empty() => (Vec::new(), 1.0),
        _ => return None,
    };
    let slabs = crate::brawn::slabs(plan.name);
    Some(crate::flesh::each(skin.len(), |i| {
        let v = &skin[i];
        let side = smooth(0.12, 0.55, v.normal.x.abs());
        if side == 0.0 {
            return 0.0;
        }
        let p = vec2(v.pos.y, v.pos.z);
        let sum: f32 = all.iter().map(|r| r.1 * shape(r, p)).sum::<f32>()
            + swell(&bellies, p)
            + crate::brawn::swell(&slabs, p);
        0.001 * thin * side * sum
    }))
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 1 on the line, running out to nothing beside it and towards its ends.
fn shape((line, _, wide): &Ridge, p: Vec2) -> f32 {
    let long: f32 = line.windows(2).map(|w| gap(w).length()).sum();
    let (mut near, mut at, mut gone) = (f32::MAX, 0.0, 0.0);
    for w in line.windows(2) {
        let (a, ab) = (Vec2::from_array(w[0]), gap(w));
        let t = ((p - a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
        let d = p.distance(a + ab * t);
        if d < near {
            (near, at) = (d, gone + t * ab.length());
        }
        gone += ab.length();
    }
    let end = (0.25 * long).max(1e-6);
    let run = if long < 1e-6 {
        1.0
    } else {
        smooth(-0.15, 1.0, at.min(long - at) / end)
    };
    (-(near / wide).powi(2)).exp() * run
}

fn gap(w: &[[f32; 2]]) -> Vec2 {
    Vec2::from_array(w[1]) - Vec2::from_array(w[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_parts_lie_in_the_flesh() {
        use crate::stock_coat::Breed;
        for plan in [Plan::pig(3), Plan::cow(3), Plan::bull(3, Breed::Holstein)] {
            let all = plan.soft_parts();
            assert!(all.len() >= 6, "{}", plan.name);
            for p in all {
                let out = plan.outside(p.centre);
                assert!(
                    out < 0.02 && p.deep > 0.0 && p.half.min_element() > 0.0,
                    "{}: the middle of the {} is {out} m outside",
                    plan.name,
                    p.name
                );
                assert_eq!(p.both_sides, p.centre.x > 0.0, "{} {}", plan.name, p.name);
                assert!((p.along.length() - 1.0).abs() < 1e-3);
            }
        }
    }
}
