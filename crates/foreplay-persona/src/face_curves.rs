// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Plays face animation made for other rigs on our people's muscles.
//!
//! Animators' curves arrive as named values, 0..1: either `MetaHuman`'s rig
//! controls (`jawOpen`, `mouthCornerPullL`, with or without the
//! `CTRL_expressions_` in front) or the 52 `ARKit` shapes that phones record
//! (`eyeBlinkLeft`, `mouthSmileRight`). [`muscles`] reads either.

use foreplay_people::FaceMuscles;

/// The 52 face shapes phones record, in Apple's order, by our own muscles.
pub const PHONE_SHAPES: [&str; 52] = [
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft",
    "eyeSquintLeft", "eyeWideLeft", "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight",
    "eyeLookOutRight", "eyeLookUpRight", "eyeSquintRight", "eyeWideRight", "jawForward", "jawLeft",
    "jawRight", "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight", "mouthDimpleLeft",
    "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "noseSneerLeft", "noseSneerRight",
    "tongueOut",
];

/// The muscles that make these curves. `value` gives a curve by its plain
/// name, 0 when there is none.
#[must_use]
pub fn muscles(value: impl Fn(&str) -> f32) -> FaceMuscles {
    // `[left, right]` of the first name, or of the phone's.
    let two = |rig: &str, phone: &str| {
        [("L", "Left"), ("R", "Right")].map(|(l, long)| {
            let (a, b) = (value(&format!("{rig}{l}")), value(&format!("{phone}{long}")));
            if phone.is_empty() { a } else { a.max(b) }
        })
    };
    // Upper and lower half of the lips.
    let ring = |rig: &str| {
        ["L", "R"].map(|s| 0.5 * (value(&format!("{rig}U{s}")) + value(&format!("{rig}D{s}"))))
    };
    let add = |a: [f32; 2], b: [f32; 2]| [a[0] + b[0], a[1] + b[1]];
    let times = |a: [f32; 2], k: f32| a.map(|v| v * k);
    let even = |v: f32| [v, v];
    let brow_in = add(two("browRaiseIn", ""), even(value("browInnerUp")));
    let purse = ring("mouthLipsPurse");
    let toward = ring("mouthLipsTowards");
    // In and out of the head for phones, left and right for rigs.
    let (lo, ro) = (value("eyeLookOutLeft"), value("eyeLookOutRight"));
    let (li, ri) = (value("eyeLookInLeft"), value("eyeLookInRight"));
    let press = ring("mouthPress");
    FaceMuscles {
        frontalis_inner: brow_in,
        frontalis_outer: two("browRaiseOuter", "browOuterUp"),
        corrugator: add(two("browDown", "browDown"), times(two("browLateral", ""), 0.35)),
        levator_palpebrae: two("eyeWiden", "eyeWide"),
        orbicularis_oculi: two("eyeSquintInner", "eyeSquint"),
        blink: two("eyeBlink", "eyeBlink"),
        cheek_raiser: two("eyeCheekRaise", "cheekSquint"),
        levator_labii_alaeque_nasi: two("noseWrinkle", "noseSneer"),
        nostril_flare: two("noseNostrilDilate", ""),
        nostril_press: two("noseNostrilCompress", ""),
        zygomaticus_minor: two("noseNasolabialDeepen", ""),
        levator_labii: two("mouthUpperLipRaise", "mouthUpperUp"),
        zygomaticus_major: two("mouthCornerPull", "mouthSmile"),
        buccinator: two("mouthDimple", "mouthDimple"),
        depressor_anguli_oris: two("mouthCornerDepress", "mouthFrown"),
        depressor_labii: two("mouthLowerLipDepress", "mouthLowerDown"),
        risorius: two("mouthStretch", "mouthStretch"),
        orbicularis_oris: add(
            add(times(purse, 0.7), times(toward, 0.3)),
            even(value("mouthPucker")),
        ),
        funnel: add(ring("mouthFunnel"), even(value("mouthFunnel"))),
        roll_upper_lip: add(two("mouthUpperLipRollIn", ""), even(value("mouthRollUpper"))),
        roll_lower_lip: add(two("mouthLowerLipRollIn", ""), even(value("mouthRollLower"))),
        lip_press: add(press, two("mouthPress", "mouthPress")),
        lip_tighten: ring("mouthLipsTighten"),
        lips_together: add(ring("mouthLipsTogether"), even(value("mouthClose"))),
        mentalis: 0.5 * (value("jawChinRaiseDL") + value("jawChinRaiseDR")) + value("mouthShrugLower"),
        upper_lip_shrug: 0.5 * (value("jawChinRaiseUL") + value("jawChinRaiseUR"))
            + value("mouthShrugUpper"),
        cheek_puff: add(two("mouthCheekBlow", ""), even(value("cheekPuff"))),
        cheek_suck: two("mouthCheekSuck", ""),
        jaw_open: value("jawOpen"),
        jaw_side: value("jawLeft") - value("jawRight"),
        jaw_forward: (value("jawFwd") + value("jawForward") - value("jawBack")).max(0.0),
        mouth_side: value("mouthLeft") - value("mouthRight"),
        look_side: {
            let [left, right] = [two("eyeLookLeft", ""), two("eyeLookRight", "")];
            [left[0] - right[0] + lo - li, left[1] - right[1] + ri - ro]
        },
        look_up: {
            let (up, down) = (two("eyeLookUp", "eyeLookUp"), two("eyeLookDown", "eyeLookDown"));
            [up[0] - down[0], up[1] - down[1]]
        },
        tongue_out: value("tongueOut"),
        tongue_side: value("tongueLeft") - value("tongueRight")
            + 0.6 * (value("tongueTipLeft") - value("tongueTipRight")),
        tongue_up: value("tongueUp") - value("tongueDown")
            + 0.6 * (value("tongueTipUp") - value("tongueTipDown")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_phone_shape_moves_a_muscle_of_its_own() {
        let calm = muscles(|_| 0.0);
        assert_eq!(calm, FaceMuscles::default());
        let mut seen: Vec<FaceMuscles> = Vec::new();
        for name in PHONE_SHAPES {
            let m = muscles(|n| f32::from(u8::from(n == name)));
            assert_ne!(m, calm, "{name} does nothing");
            assert!(!seen.contains(&m), "{name} does the same as another shape");
            seen.push(m);
        }
    }

    #[test]
    fn left_and_right_stay_apart() {
        for (l, r) in [("mouthSmileLeft", "mouthCornerPullL"), ("noseSneerLeft", "noseWrinkleL")] {
            let phone = muscles(|n| f32::from(u8::from(n == l)));
            assert_eq!(phone, muscles(|n| f32::from(u8::from(n == r))));
        }
        let left = muscles(|n| f32::from(u8::from(n == "eyeLookLeftL" || n == "eyeLookLeftR")));
        assert_eq!(left.look_side, [1.0, 1.0]);
        let phone = muscles(|n| f32::from(u8::from(n == "eyeLookOutLeft" || n == "eyeLookInRight")));
        assert_eq!(phone.look_side, [1.0, 1.0]);
    }
}
