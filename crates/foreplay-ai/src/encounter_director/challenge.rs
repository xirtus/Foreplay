// SPDX-License-Identifier: MPL-2.0
//! Opt-in next-challenge suggestions from a bounded history of completed attempts.

use std::collections::VecDeque;

use foreplay_ir::FeelSpecKnob;

use crate::finite_math::{
    fnv1a_init, mix_bool, mix_f32, mix_u8, mix_u16, mix_u32, mix_u64, mix_usize, sanitize_f32,
};

const MAX_VARIANTS: usize = 16;
const MAX_WINDOW: usize = 32;

/// A pre-authored choice keyed by a stable scene or variant ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuthoredChallenge {
    pub id: u32,
    /// Ordered difficulty of this variant, using a 0–1000 authoring scale.
    pub difficulty: u16,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChallengeObservation {
    /// Monotonically increasing attempt ID from the owning gameplay session.
    pub attempt_id: u64,
    pub variant_id: u32,
    pub completion: f32,
    pub pace_reserve: f32,
    pub control_margin: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChallengeObservationResult {
    Accepted,
    Disabled,
    UnknownVariant,
    InactiveVariant,
    StaleAttempt,
    InvalidTelemetry,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComfortEstimate {
    pub attempts: usize,
    pub mean: f32,
    pub variance: f32,
    /// Confidence in this fitted score, reduced by sparse or contradictory observations.
    pub confidence: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChallengeChoiceReason {
    PlayerChoice,
    UnknownPlayerChoice,
    Disabled,
    InsufficientEvidence,
    WithinComfortBand,
    MoreChallenge,
    LessChallenge,
    AuthoredLimit,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChallengeChoice {
    pub variant: AuthoredChallenge,
    pub reason: ChallengeChoiceReason,
    pub estimate: Option<ComfortEstimate>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChallengeDirectorConfig {
    pub window: usize,
    pub min_attempts: usize,
    pub minimum_confidence: f32,
    pub comfort_low: f32,
    pub comfort_high: f32,
}

impl Default for ChallengeDirectorConfig {
    fn default() -> Self {
        Self {
            window: 8,
            min_attempts: 4,
            minimum_confidence: 0.45,
            comfort_low: 0.45,
            comfort_high: 0.78,
        }
    }
}

impl ChallengeDirectorConfig {
    #[must_use]
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        [
            (
                "minimum_confidence",
                "Evidence confidence required before moving a challenge tier",
                self.minimum_confidence,
            ),
            (
                "comfort_low",
                "Comfort below which an easier authored variant is offered",
                self.comfort_low,
            ),
            (
                "comfort_high",
                "Comfort above which a harder authored variant is offered",
                self.comfort_high,
            ),
        ]
        .into_iter()
        .map(|(key, intent, value)| FeelSpecKnob {
            key: format!("{prefix}.challenge.{key}"),
            intent: intent.into(),
            unit: "ratio".into(),
            min: 0.0,
            max: 1.0,
            default_value: f64::from(sanitize_f32(value, 0.0).clamp(0.0, 1.0)),
        })
        .collect()
    }
}

/// This director suggests only the next authored variant. The caller chooses when to apply it.
#[derive(Clone, Debug, PartialEq)]
pub struct ChallengeDirector {
    config: ChallengeDirectorConfig,
    variants: Vec<AuthoredChallenge>,
    active: usize,
    enabled: bool,
    latest_attempt: Option<u64>,
    observations: VecDeque<f32>,
}

impl ChallengeDirector {
    /// Create a disabled director for a validated, bounded list of authored tiers.
    #[must_use]
    pub fn new(
        config: ChallengeDirectorConfig,
        mut variants: Vec<AuthoredChallenge>,
        initial_variant: u32,
    ) -> Option<Self> {
        if !(1..=MAX_VARIANTS).contains(&variants.len())
            || !(1..=MAX_WINDOW).contains(&config.window)
            || !(1..=config.window).contains(&config.min_attempts)
            || !unit(config.minimum_confidence)
            || !unit(config.comfort_low)
            || !unit(config.comfort_high)
            || config.comfort_low >= config.comfort_high
            || variants.iter().any(|variant| variant.difficulty > 1000)
        {
            return None;
        }
        variants.sort_unstable_by_key(|variant| variant.difficulty);
        if variants
            .windows(2)
            .any(|pair| pair[0].difficulty == pair[1].difficulty)
            || variants
                .iter()
                .enumerate()
                .any(|(idx, variant)| variants[..idx].iter().any(|other| other.id == variant.id))
        {
            return None;
        }
        let active = variants
            .iter()
            .position(|variant| variant.id == initial_variant)?;
        Some(Self {
            config,
            variants,
            active,
            enabled: false,
            latest_attempt: None,
            observations: VecDeque::with_capacity(config.window),
        })
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.observations.clear();
        }
    }

    /// Start a known variant at an explicit caller-controlled boundary.
    pub fn activate(&mut self, variant_id: u32) -> bool {
        let Some(active) = self
            .variants
            .iter()
            .position(|variant| variant.id == variant_id)
        else {
            return false;
        };
        if active != self.active {
            self.active = active;
            self.observations.clear();
        }
        true
    }

    pub fn observe_completed(
        &mut self,
        observation: ChallengeObservation,
    ) -> ChallengeObservationResult {
        use ChallengeObservationResult::*;
        if !self.enabled {
            return Disabled;
        }
        if !self
            .variants
            .iter()
            .any(|variant| variant.id == observation.variant_id)
        {
            return UnknownVariant;
        }
        if self.variants[self.active].id != observation.variant_id {
            return InactiveVariant;
        }
        if self
            .latest_attempt
            .is_some_and(|latest| observation.attempt_id <= latest)
        {
            return StaleAttempt;
        }
        if ![
            observation.completion,
            observation.pace_reserve,
            observation.control_margin,
        ]
        .into_iter()
        .all(unit)
        {
            return InvalidTelemetry;
        }
        self.latest_attempt = Some(observation.attempt_id);
        let score = 0.6 * observation.completion
            + 0.25 * observation.pace_reserve
            + 0.15 * observation.control_margin;
        if self.observations.len() == self.config.window {
            self.observations.pop_front();
        }
        self.observations.push_back(score.clamp(0.0, 1.0));
        Accepted
    }

    #[must_use]
    pub fn estimate(&self) -> Option<ComfortEstimate> {
        let attempts = self.observations.len();
        if attempts == 0 {
            return None;
        }
        let mean = self.observations.iter().sum::<f32>() / attempts as f32;
        let variance = self
            .observations
            .iter()
            .map(|&score| (score - mean).powi(2))
            .sum::<f32>()
            / attempts as f32;
        let confidence =
            (attempts as f32 / self.config.window as f32) * (1.0 - 4.0 * variance).clamp(0.0, 1.0);
        Some(ComfortEstimate {
            attempts,
            mean,
            variance,
            confidence,
        })
    }

    /// Recommend a choice at a checkpoint. Recognized explicit player choices take priority.
    #[must_use]
    pub fn recommend(&self, player_choice: Option<u32>) -> ChallengeChoice {
        use ChallengeChoiceReason::*;
        let estimate = self.estimate();
        let choice = |index: usize, reason| ChallengeChoice {
            variant: self.variants[index],
            reason,
            estimate,
        };
        if let Some(id) = player_choice {
            return self
                .variants
                .iter()
                .position(|variant| variant.id == id)
                .map_or_else(
                    || choice(self.active, UnknownPlayerChoice),
                    |index| choice(index, PlayerChoice),
                );
        }
        if !self.enabled {
            return choice(self.active, Disabled);
        }
        let Some(comfort) = estimate.filter(|comfort| {
            comfort.attempts >= self.config.min_attempts
                && comfort.confidence >= self.config.minimum_confidence
        }) else {
            return choice(self.active, InsufficientEvidence);
        };
        if comfort.mean > self.config.comfort_high {
            if self.active + 1 < self.variants.len() {
                choice(self.active + 1, MoreChallenge)
            } else {
                choice(self.active, AuthoredLimit)
            }
        } else if comfort.mean < self.config.comfort_low {
            if self.active > 0 {
                choice(self.active - 1, LessChallenge)
            } else {
                choice(self.active, AuthoredLimit)
            }
        } else {
            choice(self.active, WithinComfortBand)
        }
    }

    /// Computes a canonical FNV-1a state digest over configuration, authored variants,
    /// active tier, opt-in flag, and rolling observation window.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_usize(h, self.config.window);
        h = mix_usize(h, self.config.min_attempts);
        h = mix_f32(h, self.config.minimum_confidence);
        h = mix_f32(h, self.config.comfort_low);
        h = mix_f32(h, self.config.comfort_high);
        h = mix_usize(h, self.variants.len());
        for v in &self.variants {
            h = mix_u32(h, v.id);
            h = mix_u16(h, v.difficulty);
        }
        h = mix_usize(h, self.active);
        h = mix_bool(h, self.enabled);
        match self.latest_attempt {
            Some(attempt) => {
                h = mix_u8(h, 1);
                h = mix_u64(h, attempt);
            }
            None => {
                h = mix_u8(h, 0);
            }
        }
        h = mix_usize(h, self.observations.len());
        for &obs in &self.observations {
            h = mix_f32(h, obs);
        }
        h
    }
}

fn unit(value: f32) -> bool {
    (0.0..=1.0).contains(&value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn director(active: u32) -> ChallengeDirector {
        let variants = vec![
            AuthoredChallenge {
                id: 3,
                difficulty: 800,
            },
            AuthoredChallenge {
                id: 1,
                difficulty: 150,
            },
            AuthoredChallenge {
                id: 2,
                difficulty: 450,
            },
        ];
        ChallengeDirector::new(ChallengeDirectorConfig::default(), variants, active).unwrap()
    }

    fn sample(attempt_id: u64, variant_id: u32, score: f32) -> ChallengeObservation {
        ChallengeObservation {
            attempt_id,
            variant_id,
            completion: score,
            pace_reserve: score,
            control_margin: score,
        }
    }

    #[test]
    fn challenge_director_observes_only_known_fresh_attempts_when_opted_in() {
        use ChallengeObservationResult::*;
        let mut director = director(2);
        let fresh = sample(1, 2, 0.9);
        assert_eq!(director.observe_completed(fresh), Disabled);
        assert!(director.estimate().is_none());
        director.set_enabled(true);
        assert_eq!(director.observe_completed(fresh), Accepted);
        let saved = director.clone();
        assert_eq!(director.observe_completed(fresh), StaleAttempt);
        assert_eq!(
            director.observe_completed(sample(2, 3, 0.4)),
            InactiveVariant
        );
        assert_eq!(
            director.observe_completed(sample(8, 99, 0.4)),
            UnknownVariant
        );
        assert_eq!(
            director.observe_completed(sample(3, 2, f32::NAN)),
            InvalidTelemetry
        );
        assert_eq!(
            director.observe_completed(sample(4, 2, 1.1)),
            InvalidTelemetry
        );
        assert_eq!(director, saved);
        assert_eq!(director.recommend(Some(1)).variant.id, 1);
        assert_eq!(
            director.recommend(Some(99)).reason,
            ChallengeChoiceReason::UnknownPlayerChoice
        );
        assert!(!director.activate(99));
        assert_eq!(director, saved);
        assert_eq!(director.observe_completed(sample(2, 2, 0.9)), Accepted);
        director.set_enabled(false);
        assert!(director.estimate().is_none());
    }

    #[test]
    fn challenge_director_limits_single_tier_changes_and_discounts_mixed_attempts() {
        use ChallengeChoiceReason::*;
        let mut director = director(2);
        director.set_enabled(true);
        for attempt in 1..=8 {
            let score = if attempt % 2 == 0 { 0.0 } else { 1.0 };
            director.observe_completed(sample(attempt, 2, score));
        }
        let estimate = director.estimate().unwrap();
        assert!((estimate.mean - 0.5).abs() < 1e-6);
        assert!(estimate.confidence < 1e-6);
        assert_eq!(director.recommend(None).reason, InsufficientEvidence);
        for attempt in 9..=16 {
            director.observe_completed(sample(attempt, 2, 1.0));
        }
        let challenge = director.recommend(None);
        assert_eq!((challenge.variant.id, challenge.reason), (3, MoreChallenge));
        assert!(director.activate(3));
        assert!(director.estimate().is_none());
        for attempt in 17..=24 {
            director.observe_completed(sample(attempt, 3, 1.0));
        }
        let challenge = director.recommend(None);
        assert_eq!((challenge.variant.id, challenge.reason), (3, AuthoredLimit));

        assert!(director.activate(1));
        for attempt in 25..=32 {
            director.observe_completed(sample(attempt, 1, 0.0));
        }
        let challenge = director.recommend(None);
        assert_eq!((challenge.variant.id, challenge.reason), (1, AuthoredLimit));
    }
}
