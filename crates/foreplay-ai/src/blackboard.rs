//! Deterministic typed `Blackboard` with `FeelSpecKnob` export for live editor/agent tuning.

use std::collections::BTreeMap;

use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::serde_math;

/// Deterministic, rollback-safe entity identifier used across AI perception, blackboard, and crowd steering.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct EntityId(pub u64);

impl From<u64> for EntityId {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

/// Strongly typed value stored inside an AI [`Blackboard`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BlackboardValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Vec3(#[serde(with = "serde_math::vec3")] Vec3),
    String(String),
    EntityId(EntityId),
}

impl BlackboardValue {
    /// Returns a numeric representation for Utility AI considerations (`Bool` maps to `0.0`/`1.0`).
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            Self::Int(i) => Some(*i as f64),
            Self::Float(f) => Some(*f),
            Self::Vec3(_) | Self::String(_) | Self::EntityId(_) => None,
        }
    }
}

/// Optional numeric metadata used when exporting [`Blackboard`] entries as [`FeelSpecKnob`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KnobRange {
    pub min: f64,
    pub max: f64,
    pub unit: String,
    pub intent: String,
}

/// Deterministic key-value memory shared between perception, utility scoring, and HTN planning.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Blackboard {
    pub entries: BTreeMap<String, BlackboardValue>,
    pub knob_ranges: BTreeMap<String, KnobRange>,
}

impl Blackboard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&mut self, key: impl Into<String>, value: BlackboardValue) {
        self.entries.insert(key.into(), value);
    }

    pub fn get(&self, key: &str) -> Option<&BlackboardValue> {
        self.entries.get(key)
    }

    pub fn remove(&mut self, key: &str) -> Option<BlackboardValue> {
        self.entries.remove(key)
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    pub fn set_bool(&mut self, key: impl Into<String>, value: bool) {
        self.set(key, BlackboardValue::Bool(value));
    }

    pub fn set_int(&mut self, key: impl Into<String>, value: i64) {
        self.set(key, BlackboardValue::Int(value));
    }

    pub fn set_float(&mut self, key: impl Into<String>, value: f64) {
        self.set(key, BlackboardValue::Float(value));
    }

    pub fn set_vec3(&mut self, key: impl Into<String>, value: Vec3) {
        self.set(key, BlackboardValue::Vec3(value));
    }

    pub fn set_str(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.set(key, BlackboardValue::String(value.into()));
    }

    pub fn set_entity(&mut self, key: impl Into<String>, value: EntityId) {
        self.set(key, BlackboardValue::EntityId(value));
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.entries.get(key) {
            Some(BlackboardValue::Bool(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_int(&self, key: &str) -> Option<i64> {
        match self.entries.get(key) {
            Some(BlackboardValue::Int(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_float(&self, key: &str) -> Option<f64> {
        match self.entries.get(key) {
            Some(BlackboardValue::Float(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_vec3(&self, key: &str) -> Option<Vec3> {
        match self.entries.get(key) {
            Some(BlackboardValue::Vec3(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.entries.get(key) {
            Some(BlackboardValue::String(v)) => Some(v.as_str()),
            _ => None,
        }
    }

    pub fn get_entity(&self, key: &str) -> Option<EntityId> {
        match self.entries.get(key) {
            Some(BlackboardValue::EntityId(v)) => Some(*v),
            _ => None,
        }
    }

    /// Returns a numeric view of a key (`Bool` -> `0.0`/`1.0`, `Int` -> `f64`, `Float` -> `f64`).
    pub fn get_number(&self, key: &str) -> Option<f64> {
        self.entries.get(key).and_then(BlackboardValue::as_f64)
    }

    /// Defines a numeric blackboard key along with explicit `FeelSpecKnob` bounds and intent.
    pub fn define_float_knob(
        &mut self,
        key: impl Into<String>,
        default_value: f64,
        min: f64,
        max: f64,
        unit: impl Into<String>,
        intent: impl Into<String>,
    ) {
        let key_str = key.into();
        let clamped = default_value.clamp(min, max);
        self.entries
            .insert(key_str.clone(), BlackboardValue::Float(clamped));
        self.knob_ranges.insert(
            key_str,
            KnobRange {
                min,
                max,
                unit: unit.into(),
                intent: intent.into(),
            },
        );
    }

    /// Exports all numeric (`Float` and `Int`) blackboard keys as `foreplay-ir` [`FeelSpecKnob`]s.
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        let mut out = Vec::new();
        for (key, value) in &self.entries {
            let default_value = match value {
                BlackboardValue::Float(v) => *v,
                BlackboardValue::Int(v) => *v as f64,
                _ => continue,
            };
            if let Some(range) = self.knob_ranges.get(key) {
                out.push(FeelSpecKnob {
                    key: format!("{prefix}.{key}"),
                    intent: range.intent.clone(),
                    unit: range.unit.clone(),
                    min: range.min,
                    max: range.max,
                    default_value,
                });
            } else {
                let min = default_value.min(0.0);
                let max = default_value.max(1.0);
                out.push(FeelSpecKnob {
                    key: format!("{prefix}.{key}"),
                    intent: format!("Blackboard parameter `{key}`"),
                    unit: "units".to_string(),
                    min,
                    max,
                    default_value,
                });
            }
        }
        out
    }
}
