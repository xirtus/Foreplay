// SPDX-License-Identifier: MPL-2.0
//! The light cars: they fold as far as the big solver says, and come back from a file unchanged.

use bevy_math::{Quat, Vec3};
use foreplay_crumple::live::{Face, Pattern, STEP, Whose, Wreck};
use std::sync::Arc;

#[test]
fn a_car_from_a_file_folds_the_same_way_against_a_wall() {
    let made = Pattern::new(&foreplay_crumple::poplin::CAR);
    let bytes = made.to_bytes();
    let read = Pattern::from_bytes(&bytes).expect("reads back");
    assert!(Pattern::from_bytes(&bytes[..bytes.len() - 1]).is_none(), "half a file is no car");

    let crash = |p: Pattern| {
        let front = p.bounds.1.z;
        let mut w = Wreck::new(Arc::new(p));
        w.place(Vec3::ZERO, Quat::IDENTITY, Vec3::Z * 15.6, Vec3::ZERO);
        let wall = Face { whose: Whose::World, at: Vec3::Z * front, normal: Vec3::NEG_Z, velocity: Vec3::ZERO, friction: 0.5 };
        let faces: Vec<_> = (0..w.at.len() as u32).map(|i| (i, wall)).collect();
        let mut far = 0.0f32;
        for _ in 0..(0.12 / STEP) as usize {
            w.step(&faces);
            far = far.max(w.pose().0.z);
        }
        w.sort_out();
        (far, w.cabin().z, w)
    };
    let (far, back, w) = crash(made);
    assert!((0.35..0.8).contains(&far), "crushed by {far} m");
    assert!((-4.5..0.5).contains(&back), "left the wall at {back} m/s");
    let (p, n) = w.skin();
    assert!(p.iter().chain(&n).all(|x| x.is_finite()));
    let (again, ..) = crash(read);
    assert!((again - far).abs() < 1e-6, "{again} and {far}");
}
