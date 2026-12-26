//! Loose skin and fat of the big cats: the pouch under the belly, the fold
//! before the thigh, the throat, the chest, the cheeks and the chin.
//!
//! They are laid on whatever body the animal has, found from its bones and its
//! own skin, so a new shape brings its pads along. How deep they are nobody has
//! measured: GUESS, judged from photographs of walking cats.

use crate::plan::{Plan, bone::*};
use crate::ridge::Pad;
use bevy_math::{Vec3, vec3};

/// How loose a cat's skin is beside a tiger's, or nothing if it is none of the
/// big ones. GUESS.
fn loose(name: &str) -> Option<f32> {
    Some(match name {
        "tiger" => 1.0,
        "lion" => 0.9,
        "lioness" => 0.8,
        "mountain lion" => 0.7,
        "leopard" => 0.6,
        _ => return None,
    })
}

/// How much of a pad is loose skin, which hangs like a bag, and not fat, which
/// springs back. GUESS: the pouch of a cat feels empty in the hand.
pub(crate) fn slack(plan: &Plan, pad: &Pad) -> f32 {
    match pad.name {
        "belly pouch" if loose(plan.name).is_some() => 0.8,
        "chest" | "throat" if loose(plan.name).is_some() => 0.6,
        _ => 0.0,
    }
}

/// How far the skin is from a place inside the body.
fn skin(plan: &Plan, from: Vec3, way: Vec3) -> Vec3 {
    let step = 0.004 * plan.hip;
    let far = (0..150).map(|k| k as f32 * step).find(|d| plan.outside(from + way * *d) > 0.0);
    from + way * far.unwrap_or(0.0)
}

/// The pads of this cat, in metres of the plan as it is.
pub(crate) fn pads(plan: &Plan) -> Option<Vec<Pad>> {
    let loose = loose(plan.name)?;
    let hip = plan.hip;
    let bones = &plan.bones;
    let (pelvis, neck, head) = (bones[PELVIS].head, bones[NECK], bones[HEAD]);
    let long = head.head.distance(head.tail);
    let under = |z: f32, y: f32| skin(plan, vec3(0.0, y, z), Vec3::NEG_Y);
    let beside = |y: f32, z: f32| skin(plan, vec3(0.0, y, z), Vec3::X);
    // From one place on the skin to the next: its height and thickness, and how
    // deep it is.
    let pad = |name, bones, on: &dyn Fn(f32) -> Vec3, [from, to]: [f32; 2], [high, thick]: [f32; 2], deep: f32| {
        let (a, b) = (on(from), on(to));
        Pad {
            name,
            bones,
            both_sides: a.x > 0.0,
            centre: on(0.5 * (from + to)),
            along: (b - a).normalize(),
            half: vec3(0.5 * a.distance(b) + 0.03 * hip, high, thick),
            deep: deep * loose,
        }
    };
    let spine = pelvis.y - 0.10 * hip;
    let at = |s: f32| pelvis.z + s * hip;
    let belly = |s: f32| under(at(s), spine);
    let flank = |y: f32| beside(pelvis.y - y * hip, at(0.02));
    // Down the neck, halfway from its bones to the chest and to the jaw.
    let throat = |s: f32| {
        let on = if s < 1.0 { neck.head.lerp(neck.tail, s) } else { bones[NAPE].head.lerp(bones[NAPE].tail, s - 1.0) };
        let way = (neck.tail - neck.head).cross(Vec3::X).normalize();
        skin(plan, on, -way * way.y.signum())
    };
    let jaw = |s: f32| under(head.head.lerp(head.tail, s).z, head.head.lerp(head.tail, s).y);
    let cheek = |s: f32| beside(head.head.y - 0.36 * long, head.head.z + s * long);
    Some(vec![
        pad("belly pouch", [PELVIS, LOIN], &belly, [0.04, 0.40], [0.10 * hip, 0.13 * hip], 0.050 * hip),
        pad("flank fold", [PELVIS, LOIN], &flank, [0.22, 0.42], [0.07 * hip, 0.04 * hip], 0.030 * hip),
        pad("chest", [CHEST, NECK], &throat, [0.05, 0.60], [0.10 * hip, 0.11 * hip], 0.040 * hip),
        pad("throat", [NAPE, NECK], &throat, [0.75, 1.60], [0.09 * hip, 0.09 * hip], 0.045 * hip),
        pad("cheek", [HEAD, NAPE], &cheek, [0.02, 0.26], [0.15 * long, 0.10 * long], 0.055 * long),
        pad("chin", [HEAD, NAPE], &jaw, [0.45, 0.72], [0.06 * long, 0.12 * long], 0.040 * long),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_big_cat_has_its_pads_on_the_skin() {
        for plan in [Plan::tiger(3), Plan::lion(3), Plan::lioness(3), Plan::leopard(3), Plan::puma(3)] {
            let all = plan.soft_parts();
            assert_eq!(all.len(), 6, "{}", plan.name);
            for p in all {
                let out = plan.outside(p.centre);
                eprintln!("{:14} {:12} at {:.3?} along {:.2?}, {:.0} mm deep, {:.0} mm outside", plan.name, p.name, p.centre.to_array(), p.along.to_array(), p.deep * 1e3, out * 1e3);
                assert!(out.abs() < 0.03, "{}: the middle of the {} is {out} m outside", plan.name, p.name);
                assert_eq!(p.both_sides, p.centre.x > 0.0);
            }
        }
    }
}
