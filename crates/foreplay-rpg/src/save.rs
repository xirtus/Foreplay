use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::Component;
use foreplay_abilities::AbilitySystemSnapshot;
use serde::{Deserialize, Serialize};

use crate::{EquipmentSlots, Inventory, QuestLog, RpgError};

/// TekkaJem-inspired renderer-free idempotent RPG progression ledger.
///
/// Guarantees that one-time chests, boss drops, dialogue rewards, and world triggers
/// cannot be duplicated across reloads or rollbacks.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveLedger {
    pub schema_version: u32,
    pub granted_keys: BTreeSet<String>,
    pub flags: BTreeMap<String, String>,
    pub xp: u64,
    pub gold: u64,
}

impl SaveLedger {
    pub fn new() -> Self {
        Self {
            schema_version: 1,
            ..Self::default()
        }
    }

    /// Idempotently records a one-time grant key.
    ///
    /// Returns `true` if the key was newly granted, or `false` if it was already present.
    pub fn grant_once(&mut self, key: impl Into<String>) -> bool {
        self.granted_keys.insert(key.into())
    }

    /// Returns `true` if `key` has already been granted.
    pub fn has_granted(&self, key: &str) -> bool {
        self.granted_keys.contains(key)
    }

    /// Sets a deterministic key-value narrative/world flag.
    pub fn set_flag(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.flags.insert(key.into(), value.into());
    }

    pub fn flag(&self, key: &str) -> Option<&str> {
        self.flags.get(key).map(String::as_str)
    }
}

/// Full deterministic JSON save/load envelope for an RPG character/session.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RpgSavePayload {
    pub schema_version: u32,
    pub ledger: SaveLedger,
    pub inventory: Inventory,
    pub equipment: EquipmentSlots,
    pub quests: QuestLog,
    pub abilities: AbilitySystemSnapshot,
}

impl RpgSavePayload {
    /// Serializes the save payload into canonical, deterministic pretty JSON.
    pub fn to_json_deterministic(&self) -> Result<String, RpgError> {
        serde_json::to_string_pretty(self).map_err(|e| RpgError::Serialization(e.to_string()))
    }

    /// Deserializes a save payload from JSON.
    pub fn from_json(raw: &str) -> Result<Self, RpgError> {
        serde_json::from_str(raw).map_err(|e| RpgError::Serialization(e.to_string()))
    }
}
