// SPDX-License-Identifier: MPL-2.0

use serde::{Deserialize, Serialize};

/// The starter's reduction in low range. Preset calibration can change this later.
pub const LOW_RANGE_RATIO: f32 = 2.61;

/// The starter permits a high-range axle engagement only while coasting below this speed.
pub const HIGH_RANGE_SHIFT_MAX_SPEED_MPS: f32 = 8.0;
pub const HIGH_RANGE_SHIFT_MAX_THROTTLE: f32 = 0.15;

/// Entering or leaving low range requires near-stop and a released throttle.
pub const LOW_RANGE_SHIFT_MAX_SPEED_MPS: f32 = 0.5;
pub const LOW_RANGE_SHIFT_MAX_THROTTLE: f32 = 0.05;

/// Active drive range for a part-time four-wheel-drive transfer case.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum Range {
    #[default]
    TwoHigh,
    FourHigh,
    FourLow,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShiftRejection {
    InvalidInput,
    Speed,
    Throttle,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShiftOutcome {
    Unchanged,
    Engaged(Range),
    Rejected(ShiftRejection),
}

/// Nominal axle delivery before final-drive reduction, in newton-metres.
///
/// Coupled shafts in four-wheel drive require a shared speed constraint in the
/// downstream rig. This nominal split serves the headless and simplified adapters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxleTorque {
    pub front_nm: f32,
    pub rear_nm: f32,
}

impl Range {
    pub const fn label(self) -> &'static str {
        match self {
            Self::TwoHigh => "2H",
            Self::FourHigh => "4H",
            Self::FourLow => "4L",
        }
    }

    pub const fn ratio(self) -> f32 {
        match self {
            Self::TwoHigh | Self::FourHigh => 1.0,
            Self::FourLow => LOW_RANGE_RATIO,
        }
    }

    /// Whether the front and rear output shafts are coupled.
    pub const fn four_wheel_drive(self) -> bool {
        matches!(self, Self::FourHigh | Self::FourLow)
    }

    /// Request a range change. Speed is signed in m/s and throttle is in [0, 1].
    /// A rejected request leaves the active range unchanged.
    pub fn request_shift(&mut self, next: Self, speed_mps: f32, throttle: f32) -> ShiftOutcome {
        if !speed_mps.is_finite() || !(0.0..=1.0).contains(&throttle) {
            return ShiftOutcome::Rejected(ShiftRejection::InvalidInput);
        }
        if *self == next {
            return ShiftOutcome::Unchanged;
        }

        let (max_speed, max_throttle) = if *self == Self::FourLow || next == Self::FourLow {
            (LOW_RANGE_SHIFT_MAX_SPEED_MPS, LOW_RANGE_SHIFT_MAX_THROTTLE)
        } else {
            (
                HIGH_RANGE_SHIFT_MAX_SPEED_MPS,
                HIGH_RANGE_SHIFT_MAX_THROTTLE,
            )
        };
        if speed_mps.abs() > max_speed {
            return ShiftOutcome::Rejected(ShiftRejection::Speed);
        }
        if throttle > max_throttle {
            return ShiftOutcome::Rejected(ShiftRejection::Throttle);
        }
        *self = next;
        ShiftOutcome::Engaged(next)
    }

    /// Convenience wrapper for rigs that only need to know if the range was accepted.
    pub fn shift(&mut self, next: Self, speed_mps: f32, throttle: f32) -> bool {
        !matches!(
            self.request_shift(next, speed_mps, throttle),
            ShiftOutcome::Rejected(_)
        )
    }

    /// Nominal signed axle torques before differential and final-drive effects.
    /// Nonfinite input or reduction overflow delivers zero torque.
    pub fn axle_torque(self, input_nm: f32) -> AxleTorque {
        let output_nm = input_nm * self.ratio();
        let output_nm = if output_nm.is_finite() {
            output_nm
        } else {
            0.0
        };
        if self.four_wheel_drive() {
            let per_axle = output_nm * 0.5;
            AxleTorque {
                front_nm: per_axle,
                rear_nm: per_axle,
            }
        } else {
            AxleTorque {
                front_nm: 0.0,
                rear_nm: output_nm,
            }
        }
    }

    /// Symmetric demands in front-left, front-right, rear-left, rear-right order.
    /// Use axle_torque instead when the rig has its own differential solver.
    pub fn split(self, input_nm: f32) -> [f32; 4] {
        let axles = self.axle_torque(input_nm);
        let front = axles.front_nm * 0.5;
        let rear = axles.rear_nm * 0.5;
        [front, front, rear, rear]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_high_ranges_conserve_input_and_low_range_reduces_speed_at_higher_torque() {
        assert_eq!(Range::TwoHigh.split(400.0), [0.0, 0.0, 200.0, 200.0]);
        assert_eq!(Range::FourHigh.split(400.0), [100.0; 4]);
        let low = Range::FourLow.split(400.0);
        assert!((low.iter().sum::<f32>() - 400.0 * LOW_RANGE_RATIO).abs() < 1e-4);
        assert!(low.iter().all(|&torque| torque > 100.0));
        let input_angular_speed = 27.0;
        let output_angular_speed = input_angular_speed / Range::FourLow.ratio();
        let power = low.iter().sum::<f32>() * output_angular_speed;
        assert!((power - 400.0 * input_angular_speed).abs() < 0.002);
    }

    #[test]
    fn reverse_and_engine_braking_keep_their_sign() {
        assert_eq!(Range::TwoHigh.split(-80.0), [0.0, 0.0, -40.0, -40.0]);
        assert_eq!(Range::FourHigh.split(-80.0), [-20.0; 4]);
        assert!(Range::FourLow.split(-80.0).iter().all(|&t| t < -20.0));
    }

    #[test]
    fn low_range_requires_low_speed_and_near_closed_throttle_in_both_directions() {
        let mut active = Range::FourHigh;
        assert_eq!(
            active.request_shift(Range::FourLow, -0.51, 0.0),
            ShiftOutcome::Rejected(ShiftRejection::Speed)
        );
        assert_eq!(active, Range::FourHigh);
        assert!(!active.shift(Range::FourLow, -0.5, 0.051));
        assert!(active.shift(Range::FourLow, -0.5, 0.05));
        assert_eq!(active, Range::FourLow);
        assert!(!active.shift(Range::TwoHigh, 0.51, 0.0));
        assert!(active.shift(Range::TwoHigh, 0.0, 0.0));
    }

    #[test]
    fn high_range_shift_is_bounded_and_idempotent() {
        let mut active = Range::TwoHigh;
        assert!(!active.shift(Range::FourHigh, 8.01, 0.0));
        assert!(!active.shift(Range::FourHigh, 8.0, 0.151));
        assert!(active.shift(Range::FourHigh, -8.0, 0.15));
        assert_eq!(
            active.request_shift(Range::FourHigh, 30.0, 1.0),
            ShiftOutcome::Unchanged
        );
    }

    #[test]
    fn invalid_command_or_unrepresentable_output_cannot_contaminate_the_driveline() {
        let mut active = Range::TwoHigh;
        assert!(!active.shift(Range::FourLow, f32::NAN, 0.0));
        assert!(!active.shift(Range::FourLow, 0.0, f32::NAN));
        assert!(!active.shift(Range::FourLow, 0.0, -0.01));
        assert_eq!(active, Range::TwoHigh);
        assert_eq!(Range::FourLow.split(f32::NAN), [0.0; 4]);
        assert_eq!(Range::FourLow.split(f32::MAX), [0.0; 4]);
    }
}
