//! TMEM-Zero M-068 rotation kinematics for prescribed angular velocity.
//! This step neither computes torques nor solves the rigid-body Euler equations.

use bevy_math::{DQuat, DVec3};

/// Both endpoint rates must be expressed in the same convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AngularVelocityFrame {
    /// Local axes, as for pilot rotation input in `aerial_armor`.
    Body,
    /// Fixed axes, as for the angular velocity in `vehicle`.
    World,
}

/// Advance a body-to-world orientation over `dt` seconds with a two-term
/// Magnus expansion. Rates in rad/s are interpolated linearly in `frame`.
/// To undo the step, swap the rates and negate `dt`.
///
/// Fixed-axis motion is exact up to roundoff. For changing axes use small
/// increments (subdivide fast turns). Higher commutators are omitted, and
/// endpoint samples alone cannot capture nonlinear variation inside the step.
/// Returns `None` for invalid orientations, non-finite inputs or overflow.
#[must_use]
pub fn magnus_rotation(
    orientation: DQuat,
    start: DVec3,
    end: DVec3,
    dt: f64,
    frame: AngularVelocityFrame,
) -> Option<DQuat> {
    let norm = orientation.length();
    if !norm.is_finite() || norm == 0.0 || !start.is_finite() || !end.is_finite() || !dt.is_finite()
    {
        return None;
    }
    let q = orientation / norm;
    let a = start * dt;
    let b = end * dt;
    let mean = 0.5 * a + 0.5 * b;
    // Right multiplication orders earlier rotations first. Left multiplication
    // reverses that order and therefore reverses the commutator sign.
    let correction = a.cross(b) / 12.0;
    let angle = match frame {
        AngularVelocityFrame::Body => mean + correction,
        AngularVelocityFrame::World => mean - correction,
    };
    if !angle.length_squared().is_finite() {
        return None;
    }
    let delta = DQuat::from_scaled_axis(angle);
    let result = match frame {
        AngularVelocityFrame::Body => q * delta,
        AngularVelocityFrame::World => delta * q,
    };
    result.is_finite().then(|| result.normalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use AngularVelocityFrame::*;

    fn error(a: DQuat, b: DQuat) -> f64 {
        let relative = a.conjugate() * b;
        2.0 * relative.xyz().length().atan2(relative.w.abs())
    }

    #[test]
    fn high_rpm_constant_rate_tracks_exact_rotation_for_10000_ticks() {
        let q0 = DQuat::from_rotation_x(0.7);
        let speed = 10_000.0 * std::f64::consts::TAU / 60.0;
        let dt = 1.0 / 20.0;
        let omega = DVec3::Y * speed;
        for frame in [World, Body] {
            let mut q = q0;
            for i in 1..=10_000 {
                q = magnus_rotation(q, omega, omega, dt, frame).unwrap();
                let spin = DQuat::from_rotation_y(speed * dt * i as f64);
                let exact = match frame {
                    World => spin * q0,
                    Body => q0 * spin,
                };
                assert!(error(q, exact) < 1e-9);
                assert!((q.length() - 1.0).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn changing_axis_follows_ordered_midpoint_reference_and_reverses() {
        let start = DVec3::new(1.0, 2.0, -1.0);
        let end = DVec3::new(-0.5, 1.0, 3.0);
        let q0 = DQuat::from_rotation_z(0.8);
        let dt = 0.05;
        for frame in [World, Body] {
            let mut reference = q0;
            const N: usize = 4096;
            for i in 0..N {
                let omega = start.lerp(end, (i as f64 + 0.5) / N as f64);
                let local = DQuat::from_scaled_axis(omega * (dt / N as f64));
                reference = match frame {
                    World => local * reference,
                    Body => reference * local,
                };
            }
            let actual = magnus_rotation(q0, start, end, dt, frame).unwrap();
            let difference = error(actual, reference);
            assert!(difference < 5e-5, "{frame:?} error {difference:e} radians");
            let back = magnus_rotation(actual, end, start, -dt, frame).unwrap();
            assert!(error(q0, back) < 1e-14);
        }
    }

    #[test]
    fn stationary_and_invalid_inputs() {
        let q = DQuat::IDENTITY;
        let zero = DVec3::ZERO;
        assert_eq!(magnus_rotation(q, zero, zero, 0.1, Body), Some(q));
        assert_eq!(magnus_rotation(q * 0.0, zero, zero, 0.1, Body), None);
        assert_eq!(magnus_rotation(q, zero, zero, f64::NAN, Body), None);
        assert_eq!(magnus_rotation(q, DVec3::NAN, zero, 0.0, World), None);
        assert_eq!(
            magnus_rotation(q, DVec3::X * 2.0, zero, f64::MAX, World),
            None
        );
    }
}
