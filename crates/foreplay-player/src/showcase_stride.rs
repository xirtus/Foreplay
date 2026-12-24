// SPDX-License-Identifier: MPL-2.0
//! Original sparse gait in local, metre-scale control space. The rig supplies
//! actual bone lengths. No model, clip or imported performance data is cached.

use bevy_math::{Quat, Vec3, Vec4, vec3};
use foreplay_core::{
    locomotion_crafter::{HumanoidPoseTrs, JointTrs},
    sparse_motion::{Contact, Key, Rate, SparseClip, Track},
};
use std::{cell::RefCell, sync::OnceLock};

pub(super) const PERIOD: f32 = 1.08;
const LEFT: usize = 0;
const RIGHT: usize = 1;
const BODY: usize = 2;
const CHEST: usize = 3;
const CONTROL_COUNT: usize = 4;
const STRIDE: f64 = 1.08;

fn scratch() -> HumanoidPoseTrs {
    HumanoidPoseTrs::new(vec![JointTrs::IDENTITY; CONTROL_COUNT])
}

fn cycle() -> &'static SparseClip {
    static CLIP: OnceLock<SparseClip> = OnceLock::new();
    CLIP.get_or_init(|| {
        let rate = Rate::new(100, 1).expect("authored control timebase");
        let mut tracks = Vec::with_capacity(6);
        // A stance lasts half a stride. The ankle recedes at a constant rate
        // during support. Swing accelerates out of toe-off before heel strike.
        let path = [
            (0, 0.120, 0., 0.00, 0.017, 0.28),
            (15, 0.062, 0.201, -0.006, 0.009, -0.12),
            (27, 0., 0.235, 0., -0.0087, 0.),
            (54, 0., 0., 0., -0.0087, 0.),
            (81, 0., -0.235, 0., -0.0087, 0.),
            (93, 0.083, -0.204, 0.006, 0.009, 0.36),
        ];
        for joint in [LEFT, RIGHT] {
            let mut position = Vec::with_capacity(7);
            let mut roll = Vec::with_capacity(7);
            for index in 0..=6 {
                let n = (index + joint * 3) % 6;
                let (t, y, z, dy, dz, pitch) = path[n];
                let (_, _, _, vy, vz, _) = path[(n + 1) % 6];
                let tick = if index == 6 {
                    108
                } else {
                    (t + joint as u32 * 54) % 108
                };
                let target = vec3(0., y, z);
                let key = if n == 2 || n == 3 || index == 6 {
                    Key::linear(tick, target)
                } else {
                    Key::cubic(
                        tick,
                        target,
                        Vec4::new(0., dy, dz, 0.),
                        Vec4::new(0., vy, vz, 0.),
                    )
                };
                position.push(key);
                roll.push(Key::linear(tick, Quat::from_rotation_x(pitch)));
            }
            tracks.push(Track::Translation(joint, rate, position));
            tracks.push(Track::Rotation(joint, rate, roll));
        }
        let body = [
            (0, -0.031, -0.034, 0., 0.032),
            (27, 0., -0.052, -0.155, 0.),
            (54, 0.031, -0.034, 0., -0.032),
            (81, 0., -0.052, 0.155, 0.),
            (108, -0.031, -0.034, 0., 0.032),
        ];
        tracks.push(Track::Translation(
            BODY,
            rate,
            body.iter()
                .map(|&(t, x, y, _, _)| Key::cubic(t, vec3(x, y, 0.), Vec4::ZERO, Vec4::ZERO))
                .collect(),
        ));
        tracks.push(Track::Rotation(
            CHEST,
            rate,
            body.iter()
                .map(|&(t, _, _, yaw, roll)| {
                    Key::linear(t, Quat::from_rotation_y(yaw) * Quat::from_rotation_z(roll))
                })
                .collect(),
        ));
        SparseClip::new(
            &scratch(),
            STRIDE,
            true,
            tracks,
            vec![
                Contact {
                    id: LEFT as u32,
                    time_s: 0.27,
                },
                Contact {
                    id: RIGHT as u32,
                    time_s: 0.81,
                },
            ],
        )
        .expect("validated original stride")
    })
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Stride {
    pub(super) feet: [JointTrs; 2],
    pub(super) shift: Vec3,
    pub(super) chest: Quat,
    pub(super) compression: f32,
}

pub(super) fn sample(seconds: f32, period: f32) -> Stride {
    thread_local! {static CONTROLS:RefCell<HumanoidPoseTrs>=RefCell::new(scratch());}
    let clip = cycle();
    let t = seconds.rem_euclid(period) as f64 / (period as f64) * STRIDE;
    let mut compression = 0.;
    // Evaluate a short post-contact response from absolute time instead of
    // accumulating frame deltas. Seeking, pausing or replaying has no history.
    clip.contacts(t - 0.16, t, |event| {
        let u = ((t - event.time_s) / 0.16) as f32;
        compression = 4. * u * (1. - u);
    })
    .expect("bounded contact interval");
    CONTROLS.with_borrow_mut(|pose| {
        clip.sample_into(t, pose).expect("fixed pose layout");
        let j = &pose.joints;
        Stride {
            feet: [j[LEFT], j[RIGHT]],
            shift: j[BODY].translation - Vec3::Y * (0.012 * compression),
            chest: j[CHEST].rotation,
            compression,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_transfer_has_two_grounded_contacts_and_no_seam_pop() {
        assert_eq!(cycle().animated_channels(), 6);
        let mut hits = vec![];
        cycle().contacts(0., STRIDE, |e| hits.push(e.id)).unwrap();
        assert_eq!(hits, [0, 1]);
        for tick in 0..1080 {
            let t = tick as f32 / 1000.;
            let pose = sample(t, PERIOD);
            let l = pose.feet[0].translation;
            let r = pose.feet[1].translation;
            assert!(l.y.min(r.y).abs() < 1e-5);
            assert!(l.y.max(r.y) < 0.13);
            assert!(
                (pose.feet[0].translation - sample(t + 0.54, PERIOD).feet[1].translation).length()
                    < 1e-5
            );
        }
        assert!(sample(0.35, PERIOD).compression > 0.999);
        assert!(sample(0.89, PERIOD).compression > 0.999);
        assert!(sample(0.54, PERIOD).shift.x > 0.03);
        assert!(sample(0., PERIOD).shift.x < -0.03);
        assert!(
            (sample(-1e-5, PERIOD).feet[0].translation - sample(1e-5, PERIOD).feet[0].translation)
                .length()
                < 0.0001
        );
    }
}
