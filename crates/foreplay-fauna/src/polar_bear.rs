//! The polar bear starts from the same planted frame and coat as the brown bear.
//! This first build retains the stock bear's size, gait, head, eye, paws and
//! organ chart. It is not scaled to an adult male polar bear specimen.

use crate::coat::{Spot, smooth};
use crate::plan::{Plan, bone};
use crate::wild_coat::{Place, Wild};
use bevy_math::{Vec3, vec3};

impl Plan {
    /// A polar bear, with the compact ears and level shoulders of Ursus maritimus.
    pub fn polar_bear(seed: u64) -> Self {
        let mut plan = Self::bear_base(seed);
        plan.name = "polar bear";
        plan.skin.wild = Some(Wild::PolarBear);
        // Retain the existing ear roots, tip orientation and round cartilage
        // shells. The smaller, slightly broader ears and back profile are
        // visual estimates from iNaturalist 179552115, 313674399, 138598514.
        for ear in &mut plan.bones[bone::EAR_L..=bone::EAR_R] {
            ear.tail = ear.head.lerp(ear.tail, 0.72);
        }
        plan.ear[0] *= 1.10;
        // Flatten the dorsal shoulder ridge and carry it farther back onto
        // the loin. Keep the shoulder blades and all leg joints where they
        // were. Widen the muscle over the upper blade to cover its edge.
        let k = plan.skin.size;
        for f in &mut plan.flesh {
            if f.a.x == 0.0 && f.a.y > 0.8 * k {
                if f.bone == bone::CHEST {
                    f.a.y -= 0.028 * k;
                    f.a.z += 0.043 * k;
                    f.b.y += 0.028 * k;
                    f.rb += 0.014 * k;
                    f.wide *= 1.18;
                } else if f.bone == bone::LOIN {
                    f.a.y += 0.038 * k;
                    f.b.y += 0.073 * k;
                }
            } else if f.bone == bone::PELVIS && f.a.y > 0.72 * k {
                f.a.y += 0.087 * k;
                f.b.y += 0.038 * k;
            } else if plan.legs[..2].iter().any(|leg| leg.blade == Some(f.bone)) && f.a.y > 0.84 * k {
                f.a.y += 0.020 * k;
                f.a.z += 0.040 * k;
                f.wide *= 1.4;
            }
        }
        plan
    }
}

/// Preserve the brown bear nose, guard lengths outside the saddle
/// and roughness, with dark skin visible beneath shorter facial fur.
pub(crate) fn coat(p: &Place, tint: f32, mut tuft: Spot) -> Spot {
    if tuft.hair <= 0.0 { return tuft; }
    let ivory = vec3(0.79, 0.77, 0.71);
    let warm = vec3(0.66, 0.575, 0.436);
    let low = smooth(0.74, 0.32, p.q.y + 0.055 * p.w);
    let mut c = ivory.lerp(warm, 0.06 + 0.19 * tint + 0.28 * low) * (1.0 + 0.45 * p.mottle);
    if p.on == bone::HEAD {
        let m = crate::bear::PAINT.mm(p.q);
        let eye = vec3(m.x.abs(), m.y, m.z).distance(vec3(62.0, 104.0, -160.0));
        let rim = smooth(34.0, 15.0, eye + 4.0 * p.w);
        let nose = (m.x.abs() / 41.0).powf(2.6) + ((m.y - 50.0).abs() / 31.0).powf(2.6);
        let lip = smooth(5.0, -18.0, m.y + 3.0 * p.w) * smooth(-139.0, -75.0, m.z);
        let smoke = smooth(3.5, 0.9, nose + 0.32 * p.w) * smooth(-86.0, -15.0, m.z);
        c = c.lerp(Vec3::splat(0.017), (0.86 * smoke).max(0.93 * rim).max(0.56 * lip));
    }
    // The grizzly has a longer saddle of hair on its shoulder.
    let cap = smooth(0.78, 0.93, p.q.y) * smooth(0.32, 0.10, (p.q.z - 0.23).abs());
    tuft.hair *= 1.0 - 0.33 * cap;
    tuft.colour = c;
    tuft
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Intent, Walker, zoo};

    #[test]
    fn compact_ears_share_the_bear_frame_and_planted_feet() {
        let plan = Plan::polar_bear(3);
        let base = Plan::bear_base(3);
        assert_eq!(plan.eyes, base.eyes);
        assert_eq!(plan.mass, base.mass);
        for (i, (bone, before)) in plan.bones.iter().zip(&base.bones).enumerate() {
            assert_eq!(bone.head, before.head);
            if matches!(i, bone::EAR_L | bone::EAR_R) {
                let ratio = bone.head.distance(bone.tail) / before.head.distance(before.tail);
                assert!((ratio - 0.72).abs() < 0.001);
            } else {
                assert_eq!(bone.tail, before.tail);
            }
        }
        let mut a = Walker::new(&base, Vec3::ZERO, 0.0);
        let mut b = Walker::new(&plan, Vec3::ZERO, 0.0);
        for _ in 0..240 {
            for walker in [&mut a, &mut b] {
                walker.step(1.0 / 120.0, &Intent::go(1.1), |_| 0.0);
            }
            assert_eq!(a.hooves(), b.hooves());
        }
        assert_eq!(zoo::called("polar-bear").unwrap().latin, "Ursus maritimus");
        assert_eq!(zoo::called("bear").unwrap().latin, "Ursus arctos");
    }

    #[test]
    fn the_coat_and_internal_layers_follow_the_same_walking_frame() {
        let plan = Plan::polar_bear(3);
        let bare = plan.grow(0.021);
        let coat = bare.furred(1200);
        let skeleton = plan.skeleton(0.017);
        let inside = plan.innards(0.017);
        let muscles = plan.muscles();
        assert!(coat.vertices.len() > bare.vertices.len());
        assert!(bare.vertices.iter().any(|v| v.hair > 0.05 && v.colour.x > 0.5));
        for name in ["heart", "liver", "left kidney", "right kidney"] {
            assert!(inside.organs.iter().any(|o| o.name == name && o.litres > 0.0));
        }
        assert!(!inside.organs.iter().any(|o| o.name == "caecum"));
        assert!(!muscles.is_empty());
        let mut walker = Walker::new(&plan, Vec3::ZERO, 0.0);
        for i in 0..360 {
            walker.step(1.0 / 120.0, &Intent::go(1.1), |_| 0.0);
            if i % 90 != 0 { continue; }
            let pose = walker.pose();
            for body in [&coat, &skeleton, &inside.body] {
                assert_eq!(body.rest.len(), pose.joints.len());
                assert!(!body.indices.is_empty());
                assert!(body.posed(&pose).iter().all(|(p, n, _)| p.is_finite() && n.is_finite()));
            }
            for muscle in &muscles {
                let state = muscle.state(&bare.rest, &pose);
                assert!(state.thickness.is_finite() && state.thickness > 0.0);
            }
        }
    }
}
