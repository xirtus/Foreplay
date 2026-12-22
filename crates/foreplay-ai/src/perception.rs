//! Event-driven sensory perception (sight, hearing, damage) and decaying memory bank.
//!
//! Unlike polling-based Behavior Tree services, stimuli are pushed only when events occur
//! and memory confidence decays deterministically on simulation ticks.

use std::collections::BTreeMap;

use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::blackboard::EntityId;

mod gaussian_search;
use crate::eyes::{
    EyeDetectionResult, EyeTargetObservation, EyesAcuityConfig, evaluate_target_visibility,
};
use crate::serde_math;
pub use gaussian_search::{GaussianSearchConfig, SearchHypothesis, SearchWaypoint};

/// Modality of an incoming sensory stimulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SenseKind {
    Sight,
    Hearing,
    Damage,
}

/// Event pushed to an agent's [`SensoryPerception`] when a world stimulus occurs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StimulusEvent {
    pub source: EntityId,
    pub sense: SenseKind,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    /// Visual salience (`0.0..=1.0`), acoustic loudness multiplier, or damage magnitude.
    pub strength: f32,
    /// Discrete priority (`0..=255`) used for hearing filters and threat weighting.
    pub priority: u8,
    /// Line-of-sight occlusion flag (checked for [`SenseKind::Sight`]).
    pub occluded: bool,
}

/// Vision cone and peripheral awareness configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SightConfig {
    pub range: f32,
    /// Half-angle of the forward vision cone in radians.
    pub half_fov_radians: f32,
    /// Close-range 360-degree awareness radius (still respects occlusion).
    pub peripheral_range: f32,
}

impl Default for SightConfig {
    fn default() -> Self {
        Self {
            range: 20.0,
            half_fov_radians: std::f32::consts::FRAC_PI_3,
            peripheral_range: 2.0,
        }
    }
}

/// Acoustic reception configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HearingConfig {
    pub max_range: f32,
    pub min_priority: u8,
}

impl Default for HearingConfig {
    fn default() -> Self {
        Self {
            max_range: 18.0,
            min_priority: 0,
        }
    }
}

/// Complete sensory parameters for an AI agent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SensoryConfig {
    pub sight: SightConfig,
    pub hearing: HearingConfig,
    /// Confidence subtracted from every memory record on each fixed tick.
    pub decay_per_tick: f32,
    /// Memories whose confidence falls strictly below this threshold are forgotten.
    pub forget_threshold: f32,
    /// Maximum number of distinct entities retained in [`MemoryBank`].
    pub max_memories: usize,
}

impl Default for SensoryConfig {
    fn default() -> Self {
        Self {
            sight: SightConfig::default(),
            hearing: HearingConfig::default(),
            decay_per_tick: 0.02,
            forget_threshold: 0.05,
            max_memories: 16,
        }
    }
}

impl SensoryConfig {
    /// Exports sensory tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: format!("{prefix}.sight.range"),
                intent: "Maximum sight detection range".to_string(),
                unit: "meters".to_string(),
                min: 1.0,
                max: 200.0,
                default_value: f64::from(self.sight.range),
            },
            FeelSpecKnob {
                key: format!("{prefix}.sight.half_fov_radians"),
                intent: "Half-angle of forward vision cone".to_string(),
                unit: "radians".to_string(),
                min: 0.05,
                max: std::f64::consts::PI,
                default_value: f64::from(self.sight.half_fov_radians),
            },
            FeelSpecKnob {
                key: format!("{prefix}.hearing.max_range"),
                intent: "Maximum hearing radius".to_string(),
                unit: "meters".to_string(),
                min: 1.0,
                max: 200.0,
                default_value: f64::from(self.hearing.max_range),
            },
            FeelSpecKnob {
                key: format!("{prefix}.memory.decay_per_tick"),
                intent: "Sensory memory confidence decay per tick".to_string(),
                unit: "confidence/tick".to_string(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.decay_per_tick),
            },
        ]
    }
}

/// Stored sensory impression of another entity.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub source: EntityId,
    pub last_sense: SenseKind,
    #[serde(with = "serde_math::vec3")]
    pub last_known_position: Vec3,
    /// Confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Accumulated threat score for target prioritization.
    pub threat_level: f32,
    pub last_perceived_tick: u64,
}

/// Deterministic bounded memory store keyed by [`EntityId`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryBank {
    pub records: BTreeMap<EntityId, MemoryRecord>,
}

impl MemoryBank {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn get(&self, source: EntityId) -> Option<&MemoryRecord> {
        self.records.get(&source)
    }

    pub fn iter(&self) -> impl Iterator<Item = &MemoryRecord> {
        self.records.values()
    }

    /// Inserts or merges a new sensory impression, enforcing deterministic capacity eviction.
    pub fn record_stimulus(
        &mut self,
        record: MemoryRecord,
        accumulate_threat: bool,
        max_memories: usize,
    ) {
        let clamped_conf = record.confidence.clamp(0.0, 1.0);
        if let Some(existing) = self.records.get_mut(&record.source) {
            existing.last_sense = record.last_sense;
            existing.last_known_position = record.last_known_position;
            existing.confidence = existing.confidence.max(clamped_conf);
            existing.threat_level = if accumulate_threat {
                existing.threat_level + record.threat_level
            } else {
                existing.threat_level.max(record.threat_level)
            };
            existing.last_perceived_tick = record.last_perceived_tick;
        } else {
            self.records.insert(
                record.source,
                MemoryRecord {
                    confidence: clamped_conf,
                    ..record
                },
            );
        }

        let cap = max_memories.max(1);
        while self.records.len() > cap {
            let victim = self
                .records
                .values()
                .min_by(|a, b| {
                    a.confidence
                        .total_cmp(&b.confidence)
                        .then_with(|| a.last_perceived_tick.cmp(&b.last_perceived_tick))
                        .then_with(|| a.source.cmp(&b.source))
                })
                .map(|r| r.source);
            if let Some(id) = victim {
                self.records.remove(&id);
            } else {
                break;
            }
        }
    }

    /// Decays all memory confidence values and forgets entries below `forget_threshold`.
    pub fn decay_tick(&mut self, decay_per_tick: f32, forget_threshold: f32) {
        let decay = decay_per_tick.max(0.0);
        let threshold = forget_threshold.max(0.0);
        self.records.retain(|_, rec| {
            rec.confidence = (rec.confidence - decay).max(0.0);
            rec.confidence >= threshold
        });
    }

    /// Returns the highest-threat memory record using deterministic tie-breaking.
    pub fn highest_threat(&self) -> Option<&MemoryRecord> {
        self.records.values().max_by(|a, b| {
            a.threat_level
                .total_cmp(&b.threat_level)
                .then_with(|| a.confidence.total_cmp(&b.confidence))
                .then_with(|| b.source.cmp(&a.source))
        })
    }

    /// Returns the most confident memory record using deterministic tie-breaking.
    pub fn most_confident(&self) -> Option<&MemoryRecord> {
        self.records.values().max_by(|a, b| {
            a.confidence
                .total_cmp(&b.confidence)
                .then_with(|| a.last_perceived_tick.cmp(&b.last_perceived_tick))
                .then_with(|| b.source.cmp(&a.source))
        })
    }
}

/// Event-driven sensory processor and decaying memory bank for an AI agent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SensoryPerception {
    pub config: SensoryConfig,
    pub memory: MemoryBank,
}

impl SensoryPerception {
    pub fn new(config: SensoryConfig) -> Self {
        Self {
            config,
            memory: MemoryBank::new(),
        }
    }

    /// Evaluates an incoming stimulus event without polling; returns `true` if perceived.
    pub fn process_stimulus(
        &mut self,
        observer_pos: Vec3,
        observer_forward: Vec3,
        current_tick: u64,
        event: &StimulusEvent,
    ) -> bool {
        match event.sense {
            SenseKind::Sight => {
                if event.occluded {
                    return false;
                }
                let to_target = event.position - observer_pos;
                let dist = to_target.length();
                if dist > self.config.sight.range {
                    return false;
                }
                if dist > self.config.sight.peripheral_range && dist > 1e-5 {
                    let dir = to_target / dist;
                    let fwd = observer_forward.normalize_or_zero();
                    if fwd.length_squared() > 0.0
                        && fwd.dot(dir) < self.config.sight.half_fov_radians.cos()
                    {
                        return false;
                    }
                }
                let range = self.config.sight.range.max(1e-5);
                let dist_factor = (1.0 - dist / range).clamp(0.15, 1.0);
                let confidence = (dist_factor * event.strength.max(0.1)).clamp(0.0, 1.0);
                let threat = f32::from(event.priority) + confidence;
                self.memory.record_stimulus(
                    MemoryRecord {
                        source: event.source,
                        last_sense: SenseKind::Sight,
                        last_known_position: event.position,
                        confidence,
                        threat_level: threat,
                        last_perceived_tick: current_tick,
                    },
                    false,
                    self.config.max_memories,
                );
                true
            }
            SenseKind::Hearing => {
                if event.priority < self.config.hearing.min_priority {
                    return false;
                }
                let effective_range = (self.config.hearing.max_range
                    * event.strength.clamp(0.0, 2.0))
                .min(self.config.hearing.max_range);
                if effective_range <= 0.0 {
                    return false;
                }
                let dist = (event.position - observer_pos).length();
                if dist > effective_range {
                    return false;
                }
                let dist_factor = (1.0 - dist / effective_range).clamp(0.1, 1.0);
                let confidence = (dist_factor * 0.85).clamp(0.0, 1.0);
                let threat = f32::from(event.priority) * 1.5 + confidence;
                self.memory.record_stimulus(
                    MemoryRecord {
                        source: event.source,
                        last_sense: SenseKind::Hearing,
                        last_known_position: event.position,
                        confidence,
                        threat_level: threat,
                        last_perceived_tick: current_tick,
                    },
                    false,
                    self.config.max_memories,
                );
                true
            }
            SenseKind::Damage => {
                let threat = event.strength.max(1.0) + f32::from(event.priority) * 2.0;
                self.memory.record_stimulus(
                    MemoryRecord {
                        source: event.source,
                        last_sense: SenseKind::Damage,
                        last_known_position: event.position,
                        confidence: 1.0,
                        threat_level: threat,
                        last_perceived_tick: current_tick,
                    },
                    true,
                    self.config.max_memories,
                );
                true
            }
        }
    }

    /// Advances memory confidence decay by one simulation tick.
    pub fn step_tick(&mut self) {
        self.memory
            .decay_tick(self.config.decay_per_tick, self.config.forget_threshold);
    }

    /// Evaluates a biophysical [`EyeTargetObservation`] using foveal/peripheral acuity and
    /// environmental visibility, recording any positive detection into [`MemoryBank`].
    pub fn process_eyes_observation(
        &mut self,
        eyes_config: &EyesAcuityConfig,
        observer_pos: Vec3,
        gaze_forward: Vec3,
        current_tick: u64,
        priority: u8,
        target: &EyeTargetObservation,
    ) -> EyeDetectionResult {
        let result = evaluate_target_visibility(eyes_config, observer_pos, gaze_forward, target);
        if result.detected {
            let confidence = result.visibility_score.clamp(0.0, 1.0);
            let threat = f32::from(priority) + confidence;
            self.memory.record_stimulus(
                MemoryRecord {
                    source: result.entity,
                    last_sense: SenseKind::Sight,
                    last_known_position: result.perceived_position,
                    confidence,
                    threat_level: threat,
                    last_perceived_tick: current_tick,
                },
                false,
                self.config.max_memories,
            );
        }
        result
    }
}
