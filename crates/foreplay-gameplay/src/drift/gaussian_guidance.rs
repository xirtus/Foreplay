//! Optional steering guidance from a budgeted set of local route anchors.

use bevy_math::Vec2;

use crate::vehicle::VehicleInput;

const MAX_ANCHORS: usize = 128;
const SUPPORT_SQUARED: f32 = 9.0;
const TAIL_WEIGHT: f32 = 0.011_108_997;

/// One local demonstration or authored target in the world XZ plane.
/// `travel_mps` and `lateral_mps` are measured relative to `tangent` and its perpendicular.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianFlowAnchor {
    pub branch: u32,
    pub center: Vec2,
    pub tangent: Vec2,
    pub travel_mps: f32,
    pub lateral_mps: f32,
    /// Standard deviations for longitudinal/lateral position and velocity, in that order.
    pub sigma: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuidanceState {
    pub branch: u32,
    pub position: Vec2,
    pub heading: Vec2,
    pub velocity: Vec2,
    pub grounded_wheels: u8,
}

/// A local target and its relative compatibility. Confidence is a kernel score in `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianFlowMatch {
    pub direction: Vec2,
    pub confidence: f32,
}

/// Matches one selected route branch at a time, preserving separated modes at crossings/forks.
#[derive(Clone, Debug)]
pub struct GaussianFlowGuide {
    anchors: Vec<GaussianFlowAnchor>,
}

impl GaussianFlowGuide {
    /// Validate a bounded anchor set and normalize its tangents.
    #[must_use]
    pub fn new(mut anchors: Vec<GaussianFlowAnchor>) -> Option<Self> {
        if anchors.is_empty() || anchors.len() > MAX_ANCHORS {
            return None;
        }
        for anchor in &mut anchors {
            anchor.tangent = anchor.tangent.normalize_or_zero();
            if !anchor.center.is_finite()
                || anchor.tangent == Vec2::ZERO
                || !anchor.travel_mps.is_finite()
                || !anchor.lateral_mps.is_finite()
                || !anchor
                    .sigma
                    .iter()
                    .all(|sigma| sigma.is_finite() && *sigma >= 1e-3)
            {
                return None;
            }
        }
        Some(Self { anchors })
    }

    /// Evaluate a pose and velocity within the selected branch. The same query can score a
    /// prospective touchdown for offline analysis, independently of the steering gate.
    #[must_use]
    pub fn match_state(&self, state: GuidanceState, lookahead_m: f32) -> Option<GaussianFlowMatch> {
        if !state.position.is_finite()
            || !state.velocity.is_finite()
            || !lookahead_m.is_finite()
            || lookahead_m <= 0.0
        {
            return None;
        }
        let heading = state.heading.normalize_or_zero();
        let mut target = Vec2::ZERO;
        let mut total_weight = 0.0_f32;
        let mut best_weight = 0.0_f32;
        for anchor in &self.anchors {
            if anchor.branch != state.branch || heading.dot(anchor.tangent) <= 0.0 {
                continue;
            }
            let offset = state.position - anchor.center;
            let sideways = anchor.tangent.perp();
            let residuals = [
                offset.dot(anchor.tangent),
                offset.dot(sideways),
                state.velocity.dot(anchor.tangent) - anchor.travel_mps,
                state.velocity.dot(sideways) - anchor.lateral_mps,
            ];
            let distance_sq: f32 = residuals
                .into_iter()
                .zip(anchor.sigma)
                .map(|(residual, sigma)| (residual / sigma).powi(2))
                .sum();
            if distance_sq >= SUPPORT_SQUARED {
                continue;
            }
            // Subtract the tail at the boundary so correction falls to zero continuously.
            let weight = ((-0.5 * distance_sq).exp() - TAIL_WEIGHT).max(0.0);
            target += (anchor.center + anchor.tangent * lookahead_m - state.position) * weight;
            total_weight += weight;
            best_weight = best_weight.max(weight);
        }
        if total_weight <= 1e-7 {
            return None;
        }
        let direction = (target / total_weight).normalize_or_zero();
        if heading.dot(direction) <= 0.0 {
            return None;
        }
        Some(GaussianFlowMatch {
            direction,
            confidence: (best_weight / (1.0 - TAIL_WEIGHT)).clamp(0.0, 1.0),
        })
    }

    /// Offer bounded steering through the existing solver input. The caller handles the physical
    /// input device deadzone. Any remaining deliberate steering bypasses the guide unchanged.
    #[must_use]
    pub fn steer(
        &self,
        state: GuidanceState,
        mut input: VehicleInput,
        max_steer: f32,
    ) -> VehicleInput {
        if input.steer != 0.0
            || input.handbrake
            || state.grounded_wheels < 3
            || !max_steer.is_finite()
            || max_steer <= 0.0
        {
            return input;
        }
        let heading = state.heading.normalize_or_zero();
        if state.velocity.dot(heading) < 1.0 {
            return input;
        }
        let lookahead_m = 4.0 + state.velocity.length() * 0.45;
        if let Some(flow) = self.match_state(state, lookahead_m) {
            let angle = heading
                .perp_dot(flow.direction)
                .atan2(heading.dot(flow.direction));
            let authority = max_steer.min(1.0);
            input.steer = (1.8 * angle).clamp(-authority, authority) * flow.confidence;
        }
        input
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anchor(branch: u32, tangent: Vec2) -> GaussianFlowAnchor {
        GaussianFlowAnchor {
            branch,
            tangent,
            center: Vec2::ZERO,
            travel_mps: 8.0,
            lateral_mps: 0.0,
            sigma: [3.0, 1.5, 4.0, 4.0],
        }
    }

    fn centered() -> GuidanceState {
        GuidanceState {
            branch: 1,
            position: Vec2::new(0.6, 0.0),
            heading: Vec2::Y,
            velocity: Vec2::Y * 8.0,
            grounded_wheels: 4,
        }
    }

    #[test]
    fn guidance_yields_to_manual_input_and_airborne_states() {
        let guide = GaussianFlowGuide::new(vec![anchor(1, Vec2::Y)]).unwrap();
        let grounded = centered();
        let neutral = VehicleInput {
            throttle: 0.6,
            ..VehicleInput::default()
        };
        let assisted = guide.steer(grounded, neutral, 0.25);
        assert!(assisted.steer > 0.0 && assisted.steer <= 0.25);
        assert_eq!(assisted.throttle, neutral.throttle);
        let manual = VehicleInput {
            steer: -0.22,
            brake: 0.1,
            ..neutral
        };
        let overridden = guide.steer(grounded, manual, 0.25);
        assert_eq!(
            (overridden.steer, overridden.brake),
            (manual.steer, manual.brake)
        );
        let airborne = GuidanceState {
            grounded_wheels: 0,
            ..grounded
        };
        assert_eq!(guide.steer(airborne, neutral, 0.25).steer, 0.0);
        let braking = VehicleInput {
            handbrake: true,
            ..neutral
        };
        assert_eq!(guide.steer(grounded, braking, 0.25).steer, 0.0);
    }

    #[test]
    fn guidance_keeps_fork_modes_separate_and_scores_landing_state() {
        let guide = GaussianFlowGuide::new(vec![
            anchor(1, Vec2::new(-0.45, 1.0)),
            anchor(2, Vec2::new(0.45, 1.0)),
        ])
        .unwrap();
        let touchdown = GuidanceState {
            position: Vec2::ZERO,
            grounded_wheels: 0,
            ..centered()
        };
        let left = guide.match_state(touchdown, 6.0).unwrap();
        let right = guide
            .match_state(
                GuidanceState {
                    branch: 2,
                    ..touchdown
                },
                6.0,
            )
            .unwrap();
        assert!(left.direction.x < -0.35 && right.direction.x > 0.35);
        let too_fast = GuidanceState {
            velocity: Vec2::Y * 40.0,
            ..touchdown
        };
        assert!(guide.match_state(too_fast, 6.0).is_none());
        let wrong_branch = GuidanceState {
            branch: 3,
            ..touchdown
        };
        assert!(guide.match_state(wrong_branch, 6.0).is_none());
        let drifting_anchor = GaussianFlowAnchor {
            lateral_mps: -3.0,
            sigma: [3.0, 1.5, 4.0, 1.0],
            ..anchor(1, Vec2::Y)
        };
        let drift = GaussianFlowGuide::new(vec![drifting_anchor]).unwrap();
        let sliding = GuidanceState {
            velocity: Vec2::new(3.0, 8.0),
            ..touchdown
        };
        assert!(drift.match_state(sliding, 6.0).is_some());
        assert!(drift.match_state(touchdown, 6.0).is_none());
    }
}
