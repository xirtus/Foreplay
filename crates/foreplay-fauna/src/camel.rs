//! The dromedary's bones: a tall, narrow frame on long legs, a neck that sweeps
//! down and up again, and feet that go in pairs. Its flesh and coat are grown
//! in `foreplay-polyamour`'s `dromedary`, on these joints.

use crate::coat::Skin;
use crate::plan::{Bone, Gait, Leg, Plan, bone};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

impl Plan {
    /// Two metres at the hump, as `dromedary::camel` grows it at size 1.
    pub fn camel(seed: u64) -> Self {
        use bone::*;
        let front = [
            vec3(0.150, 1.50, 0.50),
            vec3(0.165, 1.14, 0.38),
            vec3(0.150, 0.69, 0.45),
            vec3(0.150, 0.15, 0.43),
            vec3(0.150, 0.0, 0.50),
        ];
        let hind = [
            vec3(0.130, 1.56, -0.60),
            vec3(0.170, 1.12, -0.42),
            vec3(0.140, 0.68, -0.76),
            vec3(0.140, 0.15, -0.67),
            vec3(0.140, 0.0, -0.60),
        ];
        let (loin, back) = (vec3(0.0, 1.62, -0.38), vec3(0.0, 1.60, 0.10));
        let (neck, nape) = (vec3(0.0, 1.55, 0.66), vec3(0.0, 1.42, 1.17));
        let (poll, nose) = (vec3(0.0, 2.12, 1.53), vec3(0.0, 2.06, 1.98));
        let ear = |s: f32| {
            (
                Some(HEAD),
                vec3(0.060 * s, 2.235, 1.545),
                vec3(0.098 * s, 2.315, 1.520),
            )
        };
        let mut bones = vec![
            (None, loin, vec3(0.0, 1.60, -0.80)),
            (Some(PELVIS), loin, back),
            (Some(LOIN), back, neck),
            (Some(CHEST), neck, nape),
            (Some(NECK), nape, poll),
            (Some(NAPE), poll, nose),
            ear(1.0),
            ear(-1.0),
            (
                Some(PELVIS),
                vec3(0.0, 1.62, -0.86),
                vec3(0.0, 1.10, -0.965),
            ),
        ];
        let mut legs = [Leg {
            blade: None,
            upper: 0,
            lower: 0,
            cannon: 0,
            foot: 0,
            front: false,
            sole: false,
        }; 4];
        for (i, leg) in legs.iter_mut().enumerate() {
            let joints = if i < 2 { &front } else { &hind };
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            let side = |v: Vec3| vec3(v.x * s, v.y, v.z);
            let mut parent = if i < 2 { CHEST } else { PELVIS };
            if i < 2 {
                bones.push((Some(parent), side(vec3(0.09, 1.80, 0.30)), side(joints[0])));
                parent = bones.len() - 1;
                leg.blade = Some(parent);
            }
            let mut ids = [0; 4];
            for (k, id) in ids.iter_mut().enumerate() {
                bones.push((Some(parent), side(joints[k]), side(joints[k + 1])));
                parent = bones.len() - 1;
                *id = parent;
            }
            [leg.upper, leg.lower, leg.cannon, leg.foot] = ids;
            leg.front = i < 2;
        }
        let bones = bones
            .into_iter()
            .map(|(parent, head, tail)| Bone { parent, head, tail })
            .collect();
        Self {
            name: "dromedary",
            seed,
            bones,
            flesh: Vec::new(),
            legs,
            hip: 1.56,
            mass: 450.0,
            paws: None,
            whiskers: (vec3(0.0, 2.02, 1.93), 0.0),
            mouth: vec3(0.0, 2.00, 1.94),
            eyes: [vec3(0.066, 2.200, 1.685), vec3(-0.066, 2.200, 1.685)],
            eye_radius: 0.0215,
            antlers: Vec::new(),
            skin: Skin::white_tail(seed),
            locks: Vec::new(),
            ear: [0.45, 2.2],
            sight: AnimalEye::Horse,
            gaze: Vec3::new(0.88, 0.06, 0.47),
            lean: 0.5,
            ribs: 12,
            hollows: Vec::new(),
            easy: [0.02, 0.0, 0.0],
            graze: [1.30, 0.70, -1.20],
            bow: 0.6,
            flag: 0.9,
            gaits: vec![
                // Both feet of a side swing almost together.
                Gait {
                    name: "walk",
                    from: 0.0,
                    lands: [0.17, 0.67, 0.0, 0.5],
                    duty: 0.64,
                    lift: 0.06,
                    bob: [0.010, 2.0, 0.30],
                    rock: [-0.018, 2.0, 0.05],
                    arch: [0.0, 0.0],
                    sway: 0.030,
                    rush: 0.0,
                    stride: 0.95,
                    tip: 0.35,
                },
                Gait {
                    name: "pace",
                    from: 0.50,
                    lands: [0.04, 0.54, 0.0, 0.5],
                    duty: 0.37,
                    lift: 0.10,
                    bob: [0.022, 2.0, 0.23],
                    rock: [-0.012, 2.0, 0.05],
                    arch: [0.0, 0.0],
                    sway: 0.034,
                    rush: 0.10,
                    stride: 0.78,
                    tip: 0.35,
                },
                Gait {
                    name: "gallop",
                    from: 2.1,
                    lands: [0.52, 0.38, 0.12, 0.0],
                    duty: 0.25,
                    lift: 0.15,
                    bob: [0.032, 1.0, 0.36],
                    rock: [0.060, 1.0, 0.10],
                    arch: [0.05, 0.93],
                    sway: 0.0,
                    rush: 0.6,
                    stride: 0.80,
                    tip: 0.45,
                },
            ],
        }
    }
}
