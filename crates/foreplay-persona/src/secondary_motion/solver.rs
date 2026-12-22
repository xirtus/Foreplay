// SPDX-License-Identifier: MPL-2.0
//! Reduced-order secondary motion driven by the motion of a skinned anchor.

use bevy_math::{Affine3A, DVec3, Vec3};

/// Gravity used by the MallangPhysics sag calibration (m/s²).
pub const SAG_GRAVITY_M_S2: f32 = 9.80665;
/// MallangPhysics jiggle damping ratio (ζ = .25).
pub const SAG_DAMPING_RATIO: f32 = 0.25;
/// Sag-calibrated oscillator frequency limits in Hz.
pub const SAG_MIN_FREQUENCY_HZ: f32 = 0.1;
pub const SAG_MAX_FREQUENCY_HZ: f32 = 30.0;

/// Sag calibration from MallangPhysics: an inertia group hanging `sag_m` below
/// its rest support is a pendulum-like oscillator at `f = sqrt(g / sag) / 2π`.
/// Returns `None` for a non-finite or non-positive sag; otherwise the frequency
/// is clamped to 0.1..=30 Hz.
///
/// Use the result as the `frequency_hz` argument of [`SecondaryMotionState::step`]
/// (with [`SAG_DAMPING_RATIO`]) for the closed-form damped response, or as the
/// drive frequency of the tetrahedral tissue lab.
pub fn sag_frequency_hz(sag_m: f32) -> Option<f32> {
    if !sag_m.is_finite() || sag_m <= 0.0 {
        return None;
    }
    let hz = (f64::from(SAG_GRAVITY_M_S2) / f64::from(sag_m)).sqrt() / std::f64::consts::TAU;
    Some((hz as f32).clamp(SAG_MIN_FREQUENCY_HZ, SAG_MAX_FREQUENCY_HZ))
}

/// Independent, damped spring axes sharing a radial displacement limit.
#[derive(Clone, Debug, Default)]
pub struct SecondaryMotionState {
    previous_anchor: Option<Vec3>,
    offset: DVec3,
    velocity: DVec3,
}

impl SecondaryMotionState {
    /// Clear history before a seek, teleport, or source replacement.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Express the inertial state in the next sample's coordinate frame.
    pub fn change_frame(&mut self, previous_to_current: Affine3A) {
        self.previous_anchor = self
            .previous_anchor
            .map(|anchor| previous_to_current.transform_point3(anchor));
        let linear = previous_to_current.matrix3;
        let transform_vector = |v: DVec3| {
            v.x * Vec3::from(linear.x_axis).as_dvec3()
                + v.y * Vec3::from(linear.y_axis).as_dvec3()
                + v.z * Vec3::from(linear.z_axis).as_dvec3()
        };
        self.offset = transform_vector(self.offset);
        self.velocity = transform_vector(self.velocity);
    }

    /// Advance to an anchor position in meters and return the displacement in the same axes.
    ///
    /// The anchor moves linearly between samples. Frequency and damping apply independently to
    /// each axis. The first sample establishes the anchor and returns zero displacement.
    pub fn step(
        &mut self,
        anchor: Vec3,
        dt_s: f32,
        frequency_hz: [f32; 3],
        damping_ratio: [f32; 3],
        max_offset_m: f32,
    ) -> Vec3 {
        if !anchor.is_finite()
            || !dt_s.is_finite()
            || dt_s <= 0.0
            || !frequency_hz.iter().all(|v| v.is_finite() && *v > 0.0)
            || !damping_ratio.iter().all(|v| v.is_finite() && *v >= 0.0)
            || !max_offset_m.is_finite()
            || max_offset_m <= 0.0
        {
            self.reset();
            return Vec3::ZERO;
        }
        let Some(previous_anchor) = self.previous_anchor.replace(anchor) else {
            return Vec3::ZERO;
        };

        let dt = f64::from(dt_s);
        let anchor_velocity = (anchor.as_dvec3() - previous_anchor.as_dvec3()) / dt;
        for axis in 0..3 {
            let omega = std::f64::consts::TAU * f64::from(frequency_hz[axis]);
            let damping = f64::from(damping_ratio[axis]);
            let (a, b, d, one_minus_d) = transition(omega, damping, dt);
            let offset = self.offset[axis];
            let velocity = self.velocity[axis];
            let target_velocity = anchor_velocity[axis];
            self.offset[axis] = a * offset + b * (velocity - target_velocity);
            self.velocity[axis] =
                -omega * omega * b * offset + d * velocity + one_minus_d * target_velocity;
        }

        let limit = f64::from(max_offset_m);
        let length = self.offset.length();
        if length > limit {
            let normal = self.offset / length;
            self.offset = normal * limit;
            let outward_speed = (self.velocity - anchor_velocity).dot(normal).max(0.0);
            self.velocity -= normal * outward_speed;
        }
        self.offset.as_vec3()
    }
}

/// State transition for `offset'' + 2ζω offset' + ω² offset = 0` when the anchor velocity
/// is constant. Matrix entries are `(a, b, -ω²b, d)` in row-major order.
fn transition(omega: f64, damping: f64, dt: f64) -> (f64, f64, f64, f64) {
    if damping > 1.0 {
        // Use separate negative roots to avoid overflow in a hyperbolic sine. Compute the
        // slow root by division to retain accuracy when damping is large.
        let root_factor = damping + (damping * damping - 1.0).sqrt();
        let slow = -omega / root_factor;
        let fast = -omega * root_factor;
        let root_gap = fast - slow;
        let slow_decay = (slow * dt).exp();
        let fast_decay = (fast * dt).exp();
        let b = slow_decay * (root_gap * dt).exp_m1() / root_gap;
        let a = slow_decay - slow * b;
        let d = fast_decay + slow * b;
        let one_minus_d = -(fast * dt).exp_m1() - slow * b;
        (a, b, d, one_minus_d)
    } else {
        let decay_exponent = -omega * damping * dt;
        let decay = decay_exponent.exp();
        let angle = omega * (1.0 - damping * damping).sqrt() * dt;
        let b = if angle == 0.0 {
            decay * dt
        } else {
            decay * dt * angle.sin() / angle
        };
        let c = decay * angle.cos();
        let drag = omega * damping * b;
        let one_minus_d =
            -decay_exponent.exp_m1() + 2.0 * decay * (angle * 0.5).sin().powi(2) + drag;
        (c + drag, b, c - drag, one_minus_d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FREQUENCY: [f32; 3] = [4.0, 6.0, 8.0];
    const DAMPING: [f32; 3] = [0.45, 1.0, 1.75];

    fn trace(hz: u32) -> Vec<Vec3> {
        let dt = 1.0 / hz as f32;
        let mut state = SecondaryMotionState::default();
        (0..=hz)
            .filter_map(|tick| {
                let travel = (tick as f32 * dt).min(0.2);
                let anchor = Vec3::new(1.0, 0.6, -0.4) * travel;
                let offset = state.step(anchor, dt, FREQUENCY, DAMPING, 1.0);
                (tick % (hz / 30) == 0).then_some(offset)
            })
            .collect()
    }

    #[test]
    fn linear_motion_and_stop_match_across_sample_rates() {
        let baseline = trace(30);
        for hz in [60, 120] {
            for (sample, expected) in trace(hz).iter().zip(&baseline) {
                assert!(sample.distance(*expected) < 1e-6);
            }
        }
        assert_eq!(baseline[0], Vec3::ZERO);
        assert!(baseline[1].x < 0.0);
        assert!(baseline.iter().skip(7).any(|offset| offset.x > 0.005));
        assert!(baseline.last().unwrap().length() < 0.000_2);
    }

    #[test]
    fn radial_limit_and_invalid_sample_clear_history() {
        let mut state = SecondaryMotionState::default();
        let dt = 1.0 / 60.0;
        let limit = 0.02;
        state.step(Vec3::ZERO, dt, FREQUENCY, DAMPING, limit);
        let anchor = Vec3::splat(1.0);
        let offset = state.step(anchor, dt, FREQUENCY, DAMPING, limit);
        assert!((offset.length() - limit).abs() < 1e-6);
        assert!((state.velocity - anchor.as_dvec3() / f64::from(dt)).dot(state.offset) <= 1e-8);
        assert_eq!(
            state.step(anchor, f32::NAN, FREQUENCY, DAMPING, limit),
            Vec3::ZERO
        );
        assert_eq!(
            state.step(Vec3::ZERO, dt, FREQUENCY, DAMPING, limit),
            Vec3::ZERO
        );
        state.step(anchor, dt, FREQUENCY, DAMPING, limit);
        state.reset();
        assert_eq!(
            state.step(anchor, dt, FREQUENCY, DAMPING, limit),
            Vec3::ZERO
        );
    }

    #[test]
    fn transition_is_continuous_across_critical_damping() {
        let critical = transition(40.0, 1.0, 0.016);
        for damping in [0.999_999, 1.000_001] {
            let near = transition(40.0, damping, 0.016);
            for (a, b) in [critical.0, critical.1, critical.2, critical.3]
                .iter()
                .zip([near.0, near.1, near.2, near.3])
            {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn sag_frequency_is_gravity_over_sag_and_clamped() {
        let hz = sag_frequency_hz(0.025).unwrap();
        let expected = (9.80665_f64 / 0.025).sqrt() / std::f64::consts::TAU;
        assert!((hz - expected as f32).abs() < 1e-4);
        assert_eq!(sag_frequency_hz(0.0), None);
        assert_eq!(sag_frequency_hz(-0.1), None);
        assert_eq!(sag_frequency_hz(f32::NAN), None);
        assert_eq!(sag_frequency_hz(1e6), Some(SAG_MIN_FREQUENCY_HZ));
        assert_eq!(sag_frequency_hz(1e-12), Some(SAG_MAX_FREQUENCY_HZ));
        // 110 mm of sag is the 1.5 Hz lab default.
        assert!((sag_frequency_hz(0.110).unwrap() - 1.5).abs() < 0.02);
    }

    #[test]
    fn sag_calibrated_oscillator_matches_the_closed_form_quarter_damped_step() {
        let hz = sag_frequency_hz(0.110).unwrap();
        let omega = std::f64::consts::TAU * f64::from(hz);
        let zeta = f64::from(SAG_DAMPING_RATIO);
        let damped = omega * (1.0 - zeta * zeta).sqrt();
        let dt = 1.0 / 120.0;
        let mut state = SecondaryMotionState {
            previous_anchor: Some(Vec3::ZERO),
            offset: DVec3::X * 0.01,
            velocity: DVec3::ZERO,
        };
        for tick in 1..=480 {
            let offset = state.step(Vec3::ZERO, dt, [hz; 3], [SAG_DAMPING_RATIO; 3], 1.0);
            let t = f64::from(tick) * f64::from(dt);
            let analytic = 0.01
                * (-zeta * omega * t).exp()
                * ((damped * t).cos() + zeta / (1.0 - zeta * zeta).sqrt() * (damped * t).sin());
            assert!(
                (f64::from(offset.x) - analytic).abs() < 1e-7,
                "tick {tick}: {} vs {analytic}",
                offset.x
            );
        }
        // Sample-rate independence of the closed-form transition.
        let mut fast = SecondaryMotionState {
            previous_anchor: Some(Vec3::ZERO),
            offset: DVec3::X * 0.01,
            velocity: DVec3::ZERO,
        };
        let mut slow = SecondaryMotionState {
            previous_anchor: Some(Vec3::ZERO),
            offset: DVec3::X * 0.01,
            velocity: DVec3::ZERO,
        };
        for _ in 0..240 {
            let a = slow.step(Vec3::ZERO, 1.0 / 60.0, [hz; 3], [SAG_DAMPING_RATIO; 3], 1.0);
            let mut b = Vec3::ZERO;
            for _ in 0..2 {
                b = fast.step(
                    Vec3::ZERO,
                    1.0 / 120.0,
                    [hz; 3],
                    [SAG_DAMPING_RATIO; 3],
                    1.0,
                );
            }
            assert!((a.x - b.x).abs() < 1e-6, "{} vs {}", a.x, b.x);
        }
    }
}
