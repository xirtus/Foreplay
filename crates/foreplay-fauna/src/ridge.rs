//! What shows through thin skin: ribs, the edge of the loin, the spine of the
//! shoulder blade, hollows, folds and tendons.
//!
//! Drawn from the side, in metres of the animal as its sheet has it, and pushed
//! into the skin once it is grown. Soft flesh would have swallowed them.

use crate::flesh::Vertex;
use crate::plan::Plan;
use bevy_math::{Vec2, vec2};

/// A line under the skin: its points (height, forward), how far it stands out
/// in millimetres (less than nothing is a groove), and how wide it is in metres.
pub(crate) type Ridge = (Vec<[f32; 2]>, f32, f32);

/// How far each place of the skin is lifted.
pub(crate) fn lift(plan: &Plan, skin: &[Vertex]) -> Option<Vec<f32>> {
    let (all, thin) = match plan.name {
        "cow" | "bull" => (crate::cattle::ridges(), 1.6 * plan.skin.stock?.thin()),
        "pig" => (crate::swine::ridges(false), 1.2),
        "boar" => (crate::swine::ridges(true), 1.0),
        "buffalo" => (crate::buffalo::ridges(false), 0.62),
        "bison" => (crate::buffalo::ridges(true), 0.50),
        _ => return None,
    };
    Some(crate::flesh::each(skin.len(), |i| {
        let v = &skin[i];
        let side = smooth(0.12, 0.55, v.normal.x.abs());
        if side == 0.0 {
            return 0.0;
        }
        let p = vec2(v.pos.y, v.pos.z);
        let sum: f32 = all.iter().map(|r| r.1 * shape(r, p)).sum();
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
