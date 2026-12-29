// SPDX-License-Identifier: MPL-2.0

use bevy_math::Vec3;

use super::{MemoryBank, SenseKind};
use crate::blackboard::EntityId;

/// Bounded ways an observation can spread over time and uncertain sensor readings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianSearchConfig {
    pub sight_sigma_m: f32,
    pub hearing_sigma_m: f32,
    pub diffusion_m2_per_s: f32,
    pub max_age_s: f32,
}

/// An intent waypoint already reachable in the caller's navigation graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchWaypoint {
    pub id: u32,
    pub position_m: Vec3,
    /// Relative route likelihood, based on authored or observed traversal.
    pub prior_weight: f32,
    /// Detection probability for a negative observation at this waypoint.
    pub cleared_detection_probability: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchHypothesis {
    pub waypoint: SearchWaypoint,
    pub probability: f64,
}

impl MemoryBank {
    /// Rank reachable positions given the last perceived location and verified search coverage.
    /// Weights are conditional on the supplied waypoints and sum to one when evidence remains.
    /// This query neither reads ground-truth target state nor mutates memory.
    #[must_use]
    pub fn gaussian_search_hypotheses(
        &self,
        source: EntityId,
        tick: u64,
        sim_hz: u32,
        config: GaussianSearchConfig,
        waypoints: &[SearchWaypoint],
    ) -> Vec<SearchHypothesis> {
        let Some(memory) = self.get(source) else {
            return Vec::new();
        };
        if sim_hz == 0
            || tick < memory.last_perceived_tick
            || !memory.last_known_position.is_finite()
            || !memory.confidence.is_finite()
            || !config.sight_sigma_m.is_finite()
            || config.sight_sigma_m <= 0.0
            || !config.hearing_sigma_m.is_finite()
            || config.hearing_sigma_m <= 0.0
            || !config.diffusion_m2_per_s.is_finite()
            || config.diffusion_m2_per_s < 0.0
            || !config.max_age_s.is_finite()
            || config.max_age_s < 0.0
        {
            return Vec::new();
        }
        let age_s = (tick - memory.last_perceived_tick) as f64 / f64::from(sim_hz);
        if age_s > f64::from(config.max_age_s) {
            return Vec::new();
        }
        let sigma = match memory.last_sense {
            SenseKind::Sight | SenseKind::Damage => config.sight_sigma_m,
            SenseKind::Hearing => config.hearing_sigma_m,
        };
        let variance = f64::from(sigma).powi(2) / f64::from(memory.confidence.clamp(0.05, 1.0))
            + 2.0 * f64::from(config.diffusion_m2_per_s) * age_s;
        let position = memory.last_known_position.as_dvec3();
        let mut ordered = waypoints.to_vec();
        ordered.sort_unstable_by_key(|waypoint| waypoint.id);
        if ordered.windows(2).any(|pair| pair[0].id == pair[1].id) {
            return Vec::new();
        }

        let mut hypotheses: Vec<_> = ordered
            .into_iter()
            .filter_map(|waypoint| {
                if !waypoint.prior_weight.is_finite()
                    || waypoint.prior_weight <= 0.0
                    || !waypoint.position_m.is_finite()
                    || !(0.0..1.0).contains(&waypoint.cleared_detection_probability)
                {
                    return None;
                }
                let sq_distance = (waypoint.position_m.as_dvec3() - position).length_squared();
                let log_weight = f64::from(waypoint.prior_weight).ln()
                    + (-f64::from(waypoint.cleared_detection_probability)).ln_1p()
                    - sq_distance / (2.0 * variance);
                if !log_weight.is_finite() {
                    return None;
                }
                Some(SearchHypothesis {
                    waypoint,
                    probability: log_weight,
                })
            })
            .collect();
        let Some(log_peak) = hypotheses
            .iter()
            .map(|row| row.probability)
            .max_by(f64::total_cmp)
        else {
            return hypotheses;
        };
        let mut total = 0.0;
        for row in &mut hypotheses {
            row.probability = (row.probability - log_peak).exp();
            total += row.probability;
        }
        for row in &mut hypotheses {
            row.probability /= total;
        }
        hypotheses.sort_by(|a, b| {
            b.probability
                .total_cmp(&a.probability)
                .then(a.waypoint.id.cmp(&b.waypoint.id))
        });
        hypotheses
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perception::MemoryRecord;

    #[test]
    fn gaussian_search_uses_negative_evidence_and_uncertainty_without_ground_truth() {
        let mut memory = MemoryBank::new();
        let source = EntityId(7);
        memory.record_stimulus(
            MemoryRecord {
                source,
                last_sense: SenseKind::Sight,
                last_known_position: Vec3::ZERO,
                confidence: 0.9,
                threat_level: 0.0,
                last_perceived_tick: 10,
            },
            false,
            8,
        );
        let config = GaussianSearchConfig {
            sight_sigma_m: 1.0,
            hearing_sigma_m: 4.0,
            diffusion_m2_per_s: 1.0,
            max_age_s: 4.0,
        };
        let near = SearchWaypoint {
            id: 1,
            position_m: Vec3::X,
            prior_weight: 1.0,
            cleared_detection_probability: 0.0,
        };
        let far = SearchWaypoint {
            id: 2,
            position_m: Vec3::Z * 4.0,
            ..near
        };
        let recent = memory.gaussian_search_hypotheses(source, 10, 120, config, &[far, near]);
        let older = memory.gaussian_search_hypotheses(source, 370, 120, config, &[near, far]);
        assert!(older[1].probability > recent[1].probability);
        assert_eq!(
            older,
            memory.gaussian_search_hypotheses(source, 370, 120, config, &[far, near])
        );

        let searched = SearchWaypoint {
            cleared_detection_probability: 0.95,
            ..near
        };
        let remaining =
            memory.gaussian_search_hypotheses(source, 370, 120, config, &[searched, far]);
        assert_eq!(remaining[0].waypoint.id, far.id);
        assert!((remaining.iter().map(|row| row.probability).sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(
            memory
                .gaussian_search_hypotheses(source, 600, 120, config, &[near, far])
                .is_empty()
        );
    }
}
