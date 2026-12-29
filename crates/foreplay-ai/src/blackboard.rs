//! Deterministic typed `Blackboard` with `FeelSpecKnob` export for live editor/agent tuning.

use std::collections::BTreeMap;

use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::finite_math::{
    fnv1a_init, mix_bool, mix_f64, mix_i64, mix_str, mix_u8, mix_u64, mix_usize, mix_vec3,
    safe_clamp_f64, sanitize_bounds_f64,
};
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
            Self::Float(f) if f.is_finite() => Some(*f),
            Self::Float(_) | Self::Vec3(_) | Self::String(_) | Self::EntityId(_) => None,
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
        let sanitized = match value {
            BlackboardValue::Float(v) => {
                if !v.is_finite() {
                    return;
                }
                BlackboardValue::Float(if v == 0.0 { 0.0 } else { v })
            }
            BlackboardValue::Vec3(v) => {
                if !v.is_finite() {
                    return;
                }
                BlackboardValue::Vec3(Vec3::new(
                    if v.x == 0.0 { 0.0 } else { v.x },
                    if v.y == 0.0 { 0.0 } else { v.y },
                    if v.z == 0.0 { 0.0 } else { v.z },
                ))
            }
            other => other,
        };
        self.entries.insert(key.into(), sanitized);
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
        if value.is_finite() {
            self.set(
                key,
                BlackboardValue::Float(if value == 0.0 { 0.0 } else { value }),
            );
        }
    }

    pub fn set_vec3(&mut self, key: impl Into<String>, value: Vec3) {
        if value.is_finite() {
            self.set(key, BlackboardValue::Vec3(value));
        }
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
        let (lo, hi) = sanitize_bounds_f64(min, max);
        let clamped = safe_clamp_f64(default_value, lo, hi);
        self.entries
            .insert(key_str.clone(), BlackboardValue::Float(clamped));
        self.knob_ranges.insert(
            key_str,
            KnobRange {
                min: lo,
                max: hi,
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
                BlackboardValue::Float(v) if v.is_finite() => *v,
                BlackboardValue::Int(v) => *v as f64,
                _ => continue,
            };
            if let Some(range) = self.knob_ranges.get(key) {
                let (min, max) = sanitize_bounds_f64(range.min, range.max);
                out.push(FeelSpecKnob {
                    key: format!("{prefix}.{key}"),
                    intent: range.intent.clone(),
                    unit: range.unit.clone(),
                    min,
                    max,
                    default_value: safe_clamp_f64(default_value, min, max),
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

    /// Computes a canonical FNV-1a state digest over all entries and knob metadata.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_usize(h, self.entries.len());
        for (key, value) in &self.entries {
            h = mix_str(h, key);
            match value {
                BlackboardValue::Bool(b) => {
                    h = mix_u8(h, 0);
                    h = mix_bool(h, *b);
                }
                BlackboardValue::Int(i) => {
                    h = mix_u8(h, 1);
                    h = mix_i64(h, *i);
                }
                BlackboardValue::Float(f) => {
                    h = mix_u8(h, 2);
                    h = mix_f64(h, *f);
                }
                BlackboardValue::Vec3(v) => {
                    h = mix_u8(h, 3);
                    h = mix_vec3(h, *v);
                }
                BlackboardValue::String(s) => {
                    h = mix_u8(h, 4);
                    h = mix_str(h, s);
                }
                BlackboardValue::EntityId(id) => {
                    h = mix_u8(h, 5);
                    h = mix_u64(h, id.0);
                }
            }
        }
        h = mix_usize(h, self.knob_ranges.len());
        for (key, range) in &self.knob_ranges {
            h = mix_str(h, key);
            h = mix_f64(h, range.min);
            h = mix_f64(h, range.max);
            h = mix_str(h, &range.unit);
            h = mix_str(h, &range.intent);
        }
        h
    }
}
