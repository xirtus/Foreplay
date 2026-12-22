// SPDX-License-Identifier: GPL-3.0-only
//! Lab Z-3, §5.4. High-speed bearing and translating inspection panels.
//! Mach 5 here is 5 × a nominal 343 m/s in still air. No drag or gravity.
//! Analytic relative motion places the first contact at the panel centre.

use bevy_math::{Quat, Vec3};
use foreplay_ir::NodeId;
use foreplay_physics::rapier_backend::{BodyType, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D};

const SPEED: f32 = 5. * 343.;
const RADIUS: f32 = 0.125;

#[derive(Debug, Clone, Copy)]
struct Case {
    hz: u32,
    angle: f32,
    phase: f32,
    thickness: f32,
    motion: f32,
}

/// Return signed intrusion past first contact. Positive means overlap.
fn impact(case: Case, ccd: bool, miss: bool, adaptive: bool) -> f32 {
    let mut world = RapierSpace3D::with_gravity(Vec3::ZERO);
    // Rapier 0.36 defaults to a 400 m/s cap, and automatically sweeps
    // fast bodies against fixed obstacles even if the body flag is false.
    // Disable CCD globally for the negative controls. One CCD pass per
    // solve, 0.25 mm slop for 2 mm panels and stiff contacts for the
    // post-impact solve. The default spring softness models yielding.
    world.integration_parameters.normalized_max_linear_velocity = 2000.;
    world.integration_parameters.max_ccd_substeps = usize::from(ccd);
    world.integration_parameters.normalized_allowed_linear_error = 0.00025;
    world
        .integration_parameters
        .contact_softness
        .natural_frequency = 10000.;
    world
        .integration_parameters
        .static_contact_softness
        .natural_frequency = 10000.;
    let panel = NodeId::new(0, 1).unwrap();
    let bearing = NodeId::new(1, 1).unwrap();
    let rotation = Quat::from_rotation_x(0.57) * Quat::from_rotation_y(case.angle.to_radians());
    let normal = rotation * Vec3::X;
    let dt = 1. / case.hz as f32;
    let speed = SPEED * Vec3::X;
    let velocity = normal * case.motion;
    let reach = RADIUS + case.thickness * 0.5;
    // Local Y is perpendicular to both velocities. In the bypass case
    // the sphere clears the panel edge by exactly 1 cm throughout.
    let bypass = if miss {
        rotation * Vec3::Y * (6. + RADIUS + 0.01)
    } else {
        Vec3::ZERO
    };
    let start = bypass - normal * reach - (speed - velocity) * (dt * case.phase);
    world.add_rigid_body(
        panel,
        &RigidBodyConfig3D {
            body_type: if velocity == Vec3::ZERO {
                BodyType::Fixed
            } else {
                BodyType::KinematicVelocityBased
            },
            rotation,
            linear_velocity: velocity,
            ..Default::default()
        },
    );
    world
        .add_collider(
            panel,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(case.thickness * 0.5, 6., 100.),
            },
            0.,
            0.,
            1,
            1,
        )
        .unwrap();
    world.add_rigid_body(
        bearing,
        &RigidBodyConfig3D {
            position: start,
            linear_velocity: speed,
            ccd_enabled: ccd,
            ..Default::default()
        },
    );
    world
        .add_collider(
            bearing,
            ShapeConfig3D::Ball { radius: RADIUS },
            0.,
            0.,
            1,
            1,
        )
        .unwrap();
    let advance = |world: &mut RapierSpace3D| {
        let steps = (case.motion.abs() * dt * 2. / RADIUS).ceil().max(1.) as usize;
        if !adaptive {
            world.step(dt);
        } else if ccd {
            assert_eq!(world.step_with_kinematic_ccd(dt, RADIUS).unwrap(), steps);
        } else {
            // Use identical time subdivision to isolate the effect of CCD.
            for _ in 0..steps {
                world.step(dt / steps as f32);
            }
        }
    };
    advance(&mut world);
    let centre = world.get_body_position(panel).unwrap();
    let point = world.get_body_position(bearing).unwrap();
    assert!(centre.distance(velocity * dt) < 1e-4 && point.is_finite());
    let intrusion = (point - centre).dot(normal) + reach;
    if !ccd || miss {
        assert!(
            point.distance(start + speed * dt) < 1e-3,
            "{case:?} {point:?} {start:?}"
        );
        assert!((point - centre).dot(normal) > reach);
    } else {
        // Exclude early stops and spurious hits away from the finite panel.
        let local = rotation.inverse() * (point - centre);
        assert!(
            local.y.abs() < 0.001 && local.z.abs() < 100.,
            "{case:?} {local:?}"
        );
        assert!(intrusion.abs() < 0.0005, "{case:?} {intrusion}");
        // Check subsequent solver response: a one-tick clamp followed by
        // passage through the panel on the next tick must also fail.
        for _ in 0..2 {
            advance(&mut world);
            let delta =
                world.get_body_position(bearing).unwrap() - world.get_body_position(panel).unwrap();
            if !adaptive {
                return delta.dot(normal) + reach;
            }
            assert!(delta.dot(normal) + reach < 0.001, "{case:?} {delta:?}");
        }
    }
    intrusion
}

#[test]
fn mach_five_thin_panels_and_clear_passes() {
    let mut count = 0;
    let mut peak = 0_f32;
    let mut min_crossing = f32::INFINITY;
    for motion in [0., -10., 10.] {
        for angle in [0., 35., -65.] {
            for hz in [20, 30, 60] {
                for thickness in [0.002, 0.020] {
                    for phase in [0.05, 0.4, 0.95] {
                        let case = Case {
                            hz,
                            thickness,
                            angle,
                            phase,
                            motion,
                        };
                        peak = peak.max(impact(case, true, false, true).abs());
                        min_crossing = min_crossing
                            .min(impact(case, false, false, true) - thickness - 2. * RADIUS);
                        impact(case, true, true, true);
                        count += 1;
                    }
                }
            }
        }
    }
    assert_eq!(count, 162);
    println!(
        "{count} impacts, 0 tunnelled, peak absolute first-contact error {peak:.7} m; {count} clear passes, 0 stopped; {count} CCD-off passages, minimum exit clearance {min_crossing:.4} m"
    );
}

#[test]
fn end_pose_sweep_alone_can_lose_a_moving_panel_after_impact() {
    // The second 20 Hz tick moves this panel 0.5 m, twice the diameter.
    // Rapier 0.36.1 target_collider_pose freezes targets at their END pose.
    let case = Case {
        hz: 20,
        thickness: 0.002,
        angle: 0.,
        phase: 0.05,
        motion: -10.,
    };
    let overrun = impact(case, true, false, false);
    assert!(overrun > RADIUS + case.thickness, "{overrun}");
    println!("Single-step CCD second-tick signed intrusion {overrun:.6} m");
    impact(case, true, false, true);
}

#[test]
fn unsupported_targets_and_excessive_budgets_never_partially_advance() {
    let mut world = RapierSpace3D::with_gravity(Vec3::ZERO);
    for (dt, radius) in [
        (f32::NAN, RADIUS),
        (0., RADIUS),
        (1., 0.),
        (1., f32::INFINITY),
    ] {
        assert!(world.step_with_kinematic_ccd(dt, radius).is_err());
    }
    world.integration_parameters.max_ccd_substeps = 0;
    assert!(world.step_with_kinematic_ccd(0.05, RADIUS).is_err());
    world.integration_parameters.max_ccd_substeps = 1;
    let panel = NodeId::new(0, 1).unwrap();
    for (body_type, angular_velocity, speed) in [
        (BodyType::KinematicPositionBased, Vec3::ZERO, 1.),
        (BodyType::KinematicVelocityBased, Vec3::X, 1.),
        (BodyType::KinematicVelocityBased, Vec3::ZERO, 81.25),
    ] {
        world.add_rigid_body(
            panel,
            &RigidBodyConfig3D {
                body_type,
                angular_velocity,
                linear_velocity: speed * Vec3::X,
                ..Default::default()
            },
        );
        assert!(world.step_with_kinematic_ccd(0.05, RADIUS).is_err());
        assert_eq!(world.get_body_position(panel), Some(Vec3::ZERO));
        assert_eq!(world.time_elapsed, 0.);
    }
    world.set_body_velocity(panel, Vec3::X * 80.);
    assert_eq!(world.step_with_kinematic_ccd(0.05, RADIUS), Ok(64));
    assert!((world.time_elapsed - 0.05).abs() < 1e-6);
    assert!(
        world
            .get_body_position(panel)
            .unwrap()
            .distance(Vec3::X * 4.)
            < 1e-5
    );
}
