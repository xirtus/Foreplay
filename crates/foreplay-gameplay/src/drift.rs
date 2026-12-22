//! Fixed-tick drift judging from measured vehicle motion.

use crate::SIM_DT;
use bevy_math::{Vec2, Vec3};

mod gaussian_guidance;
pub use gaussian_guidance::{
    GaussianFlowAnchor, GaussianFlowGuide, GaussianFlowMatch, GuidanceState,
};

/// Bounded steering input correction after releasing the handbrake.
///
/// `elapsed_ticks` is zero on release and advances at 120 Hz. Use the signed
/// [`DriftFrame::angle_rad`] and world yaw rate. Callers gate on wheel support,
/// driver override and whether the handbrake has been reapplied.
#[must_use]
pub fn countersteer_trim(
    angle_rad: f32,
    yaw_rad_s: f32,
    speed_mps: f32,
    elapsed_ticks: u32,
) -> f32 {
    const ASSIST_TICKS: u32 = 54;
    const MAX_TRIM: f32 = 0.16;

    if elapsed_ticks >= ASSIST_TICKS
        || speed_mps < 3.0
        || !speed_mps.is_finite()
        || !angle_rad.is_finite()
        || !yaw_rad_s.is_finite()
    {
        return 0.0;
    }

    let ramp = ((elapsed_ticks + 1) as f32 / 6.0).min(1.0);
    let fade = ((ASSIST_TICKS - elapsed_ticks) as f32 / 18.0).min(1.0);
    let speed_gain = (1.0 - (speed_mps - 11.0).max(0.0) * 0.075).max(0.18);
    (-angle_rad * 0.24 + yaw_rad_s * 0.12).clamp(-MAX_TRIM, MAX_TRIM) * ramp * fade * speed_gain
}

/// Drift thresholds for one 120 Hz drive. Angles describe the difference
/// between the vehicle's forward direction and its direction of travel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriftConfig {
    pub min_speed_mps: f32,
    pub min_angle_rad: f32,
    pub max_angle_rad: f32,
    pub straight_angle_rad: f32,
    pub min_grounded_wheels: u8,
    pub transfer_ticks: u16,
    pub bank_ticks: u16,
    pub hard_impact_impulse_ns: f32,
}

impl Default for DriftConfig {
    fn default() -> Self {
        Self {
            min_speed_mps: 6.0,
            min_angle_rad: 12.0_f32.to_radians(),
            max_angle_rad: 65.0_f32.to_radians(),
            straight_angle_rad: 7.0_f32.to_radians(),
            min_grounded_wheels: 3,
            transfer_ticks: 84,
            bank_ticks: 48,
            hard_impact_impulse_ns: 1800.0,
        }
    }
}

/// The car state after its physics tick and the strongest impact this tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DriftSample {
    pub forward: Vec3,
    pub velocity: Vec3,
    pub grounded_wheels: u8,
    pub impact_impulse_ns: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriftDiscard {
    Impact,
    Spin,
    Expired,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriftEvent {
    Banked { points: u32, links: u32 },
    Discarded { points: u32, reason: DriftDiscard },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DriftPhase {
    #[default]
    Idle,
    Sliding,
    Transition,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DriftFrame {
    /// Signed angle in the ground plane. Positive towards +X when facing +Z.
    pub angle_rad: f32,
    pub speed_mps: f32,
    pub phase: DriftPhase,
    pub pending_points: u32,
    pub banked_points: u32,
    /// Number of direction changes in the current unbanked drift.
    pub links: u32,
    pub event: Option<DriftEvent>,
}

#[derive(Clone, Copy, Debug)]
struct Chain {
    points: f64,
    links: u32,
    right: bool,
    gap_ticks: u16,
    straight_ticks: u16,
}

impl Chain {
    fn points(&self) -> u32 {
        self.points.round() as u32
    }
}

/// Judges one drive without owning the vehicle, camera or input device.
#[derive(Clone, Debug)]
pub struct DriftJudge {
    config: DriftConfig,
    chain: Option<Chain>,
    banked_points: u32,
}

impl Default for DriftJudge {
    fn default() -> Self {
        Self::new(DriftConfig::default())
    }
}

impl DriftJudge {
    /// # Panics
    /// Panics if thresholds are non-finite, reversed, or outside their physical range.
    #[must_use]
    pub fn new(config: DriftConfig) -> Self {
        assert!(config.min_speed_mps.is_finite() && config.min_speed_mps > 0.0);
        assert!(
            config.straight_angle_rad >= 0.0 && config.straight_angle_rad < config.min_angle_rad
        );
        assert!(
            config.min_angle_rad < config.max_angle_rad
                && config.max_angle_rad < std::f32::consts::FRAC_PI_2
        );
        assert!((1..=4).contains(&config.min_grounded_wheels));
        assert!(config.bank_ticks > 0 && config.bank_ticks <= config.transfer_ticks);
        assert!(config.hard_impact_impulse_ns.is_finite() && config.hard_impact_impulse_ns > 0.0);
        Self {
            config,
            chain: None,
            banked_points: 0,
        }
    }

    /// Consume exactly one completed physics tick. An airborne or slow tick
    /// can spend transfer grace but cannot score points or bank a chain.
    pub fn step(&mut self, sample: DriftSample) -> DriftFrame {
        let forward = Vec2::new(sample.forward.x, sample.forward.z);
        let velocity = Vec2::new(sample.velocity.x, sample.velocity.z);
        let speed = velocity.length();
        let orientation = forward.try_normalize();
        let valid = orientation.is_some() && speed.is_finite() && speed > f32::EPSILON;
        let (speed_mps, angle_rad) = if valid {
            let f = orientation.unwrap_or(Vec2::Y);
            let v = velocity / speed;
            (speed, -f.perp_dot(v).atan2(f.dot(v)))
        } else {
            (0.0, 0.0)
        };
        let supported = sample.grounded_wheels >= self.config.min_grounded_wheels;
        let moving = supported && speed_mps >= self.config.min_speed_mps;
        let angle = angle_rad.abs();

        let event = if sample.impact_impulse_ns >= self.config.hard_impact_impulse_ns {
            self.discard(DriftDiscard::Impact)
        } else if supported
            && speed_mps >= self.config.min_speed_mps * 0.5
            && angle >= std::f32::consts::FRAC_PI_2
        {
            self.discard(DriftDiscard::Spin)
        } else if moving && (self.config.min_angle_rad..=self.config.max_angle_rad).contains(&angle)
        {
            self.score_sliding(speed_mps, angle_rad);
            None
        } else {
            self.step_gap(moving && angle <= self.config.straight_angle_rad)
        };

        let mut frame = DriftFrame {
            angle_rad,
            speed_mps,
            banked_points: self.banked_points,
            event,
            ..Default::default()
        };
        if let Some(chain) = self.chain {
            frame.phase = if chain.gap_ticks == 0 {
                DriftPhase::Sliding
            } else {
                DriftPhase::Transition
            };
            frame.pending_points = chain.points();
            frame.links = chain.links;
        }
        frame
    }

    fn score_sliding(&mut self, speed_mps: f32, angle_rad: f32) {
        let right = angle_rad.is_sign_negative();
        let chain = self.chain.get_or_insert(Chain {
            points: 0.0,
            links: 0,
            right,
            gap_ticks: 0,
            straight_ticks: 0,
        });
        if right != chain.right {
            chain.links = chain.links.saturating_add(1);
            chain.right = right;
        }
        chain.gap_ticks = 0;
        chain.straight_ticks = 0;

        let angle_weight = (angle_rad.abs() - self.config.min_angle_rad)
            / (self.config.max_angle_rad - self.config.min_angle_rad);
        let speed_weight = (speed_mps / 15.0).min(2.0);
        let combo = 1.0 + 0.25 * chain.links.min(8) as f32;
        let points_per_second = 100.0 * speed_weight * (0.4 + 0.6 * angle_weight) * combo;
        chain.points += f64::from(points_per_second * SIM_DT);
    }

    fn step_gap(&mut self, straight: bool) -> Option<DriftEvent> {
        let chain = self.chain.as_mut()?;
        chain.gap_ticks += 1;
        chain.straight_ticks = if straight {
            chain.straight_ticks + 1
        } else {
            0
        };

        if chain.straight_ticks >= self.config.bank_ticks {
            let points = chain.points();
            let links = chain.links;
            self.banked_points = self.banked_points.saturating_add(points);
            self.chain = None;
            return Some(DriftEvent::Banked { points, links });
        }
        if chain.gap_ticks >= self.config.transfer_ticks {
            return self.discard(DriftDiscard::Expired);
        }
        None
    }

    fn discard(&mut self, reason: DriftDiscard) -> Option<DriftEvent> {
        let chain = self.chain.take()?;
        Some(DriftEvent::Discarded {
            points: chain.points(),
            reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn countersteer_ramps_tapers_and_respects_its_window() {
        let trim = |speed, tick| countersteer_trim(1.0, 0.0, speed, tick).abs();
        assert!(trim(11.0, 0) < trim(11.0, 5));
        assert_eq!(trim(11.0, 5), 0.16);
        assert!(trim(24.0, 5) < trim(11.0, 5));
        assert!(trim(11.0, 53) < trim(11.0, 5));
        assert_eq!(trim(11.0, 54), 0.0);
        assert_eq!(trim(2.99, 5), 0.0);
        assert_eq!(countersteer_trim(f32::NAN, 0.0, 11.0, 5), 0.0);
        assert_eq!(countersteer_trim(-1.0, 0.0, 11.0, 5), 0.16);
    }

    fn sample(angle_deg: f32, speed_mps: f32, grounded_wheels: u8) -> DriftSample {
        let (sin, cos) = angle_deg.to_radians().sin_cos();
        DriftSample {
            forward: Vec3::Z,
            velocity: Vec3::new(sin, 0.0, cos) * speed_mps,
            grounded_wheels,
            impact_impulse_ns: 0.0,
        }
    }

    fn hold(judge: &mut DriftJudge, angle_deg: f32, ticks: u16) -> DriftFrame {
        let mut frame = DriftFrame::default();
        for _ in 0..ticks {
            frame = judge.step(sample(angle_deg, 15.0, 4));
        }
        frame
    }

    #[test]
    fn banks_linked_slides_after_a_controlled_exit() {
        let config = DriftConfig::default();
        let mut judge = DriftJudge::default();
        let first = hold(&mut judge, 35.0, 60);
        assert_eq!(first.phase, DriftPhase::Sliding);
        assert!(first.angle_rad > 0.0 && first.pending_points > 0);
        let transition = hold(&mut judge, 0.0, 8);
        assert_eq!(transition.phase, DriftPhase::Transition);
        assert_eq!(transition.pending_points, first.pending_points);
        let second = hold(&mut judge, -35.0, 60);
        assert!(second.angle_rad < 0.0);
        assert_eq!(second.links, 1);
        assert!(second.pending_points > first.pending_points * 2);
        assert_eq!(
            hold(&mut judge, 0.0, config.bank_ticks - 1).banked_points,
            0
        );
        let exit = hold(&mut judge, 0.0, 1);
        assert_eq!(
            exit.event,
            Some(DriftEvent::Banked {
                points: second.pending_points,
                links: 1
            })
        );
        assert_eq!(exit.banked_points, second.pending_points);
        assert_eq!(exit.pending_points, 0);
        assert_eq!(hold(&mut judge, 0.0, 1).event, None);
    }

    #[test]
    fn discards_on_impact_or_spin_with_no_double_bank() {
        for (last, reason) in [
            (
                DriftSample {
                    impact_impulse_ns: 1800.0,
                    ..sample(35.0, 15.0, 4)
                },
                DriftDiscard::Impact,
            ),
            (sample(110.0, 12.0, 3), DriftDiscard::Spin),
        ] {
            let mut judge = DriftJudge::default();
            let pending = hold(&mut judge, 40.0, 42).pending_points;
            let end = judge.step(last);
            assert_eq!(
                end.event,
                Some(DriftEvent::Discarded {
                    points: pending,
                    reason
                })
            );
            assert_eq!(end.banked_points, 0);
            assert_eq!(judge.step(last).event, None);
        }
    }

    #[test]
    fn airborne_reverse_and_parked_states_do_not_score_or_bank() {
        let mut judge = DriftJudge::default();
        for sample in [
            sample(30.0, 14.0, 0),
            sample(150.0, 18.0, 4),
            sample(30.0, 0.0, 4),
        ] {
            for _ in 0..120 {
                assert_eq!(judge.step(sample).pending_points, 0);
            }
        }

        let pending = hold(&mut judge, 34.0, 40).pending_points;
        for _ in 0..DriftConfig::default().bank_ticks {
            let airborne = judge.step(sample(0.0, 15.0, 0));
            assert_eq!(airborne.pending_points, pending);
            assert_eq!(airborne.banked_points, 0);
        }
        let not_yet_banked = hold(&mut judge, 0.0, 1);
        assert_eq!(not_yet_banked.banked_points, 0);

        let config = DriftConfig::default();
        for _ in 0..(config.transfer_ticks - config.bank_ticks - 2) {
            assert_eq!(judge.step(sample(0.0, 0.0, 4)).pending_points, pending);
        }
        let expired = judge.step(sample(0.0, 0.0, 4));
        assert_eq!(
            expired.event,
            Some(DriftEvent::Discarded {
                points: pending,
                reason: DriftDiscard::Expired
            })
        );
        assert_eq!(expired.banked_points, 0);
    }

    #[test]
    fn an_identical_input_trace_replays_identically() {
        let mut run = DriftJudge::default();
        let mut replay = DriftJudge::default();
        for angle in [45.0, 0.0, -40.0, 0.0, 50.0, 0.0] {
            for _ in 0..60 {
                let sample = sample(angle, 18.0, 4);
                assert_eq!(run.step(sample), replay.step(sample));
            }
        }
    }
}
