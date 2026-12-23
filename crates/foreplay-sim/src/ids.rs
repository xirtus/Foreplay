//! Interned `u32` identifiers, `StableSimId(u64)`, and hydration-time `StringInterner`.
//!
//! Hot tick loops operate strictly on `Copy` integer IDs without allocating or comparing `String`s.

use std::collections::BTreeMap;

use bevy_ecs::prelude::{Component, Entity, Resource};
use serde::{Deserialize, Serialize};

macro_rules! define_interned_id {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(
            Clone,
            Copy,
            Debug,
            Default,
            PartialEq,
            Eq,
            PartialOrd,
            Ord,
            Hash,
            Serialize,
            Deserialize,
        )]
        pub struct $name(pub u32);

        impl $name {
            /// Returns the underlying `usize` table index.
            #[must_use]
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

define_interned_id!(ItemId, "Interned item identifier.");
define_interned_id!(RecipeId, "Interned crafting recipe identifier.");
define_interned_id!(StationId, "Interned crafting station archetype identifier.");
define_interned_id!(TagId, "Interned gameplay tag identifier.");
define_interned_id!(MeterId, "Interned survival vital meter identifier.");
define_interned_id!(EffectId, "Interned survival state effect identifier.");
define_interned_id!(BlueprintId, "Interned building piece blueprint identifier.");
define_interned_id!(StatId, "Interned numeric stat attribute identifier.");

/// Canonical, serialization-stable entity identifier independent of `bevy_ecs::Entity` slot reuse.
#[derive(
    Component,
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
)]
pub struct StableSimId(pub u64);

/// Monotonic allocator for [`StableSimId`] values (starts at `1`).
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StableIdAllocator {
    next: u64,
}

impl Default for StableIdAllocator {
    fn default() -> Self {
        Self { next: 1 }
    }
}

impl StableIdAllocator {
    /// Allocates the next unique [`StableSimId`].
    pub fn alloc(&mut self) -> StableSimId {
        let id = StableSimId(self.next);
        self.next = self.next.wrapping_add(1);
        id
    }

    /// Returns the next ID that will be allocated without consuming it.
    #[must_use]
    pub const fn peek(&self) -> u64 {
        self.next
    }
}

/// O(1) lookup index mapping [`StableSimId`] to live `bevy_ecs::Entity` handles.
#[derive(Resource, Clone, Debug, Default)]
pub struct StableEntityIndex {
    by_id: Vec<Option<Entity>>,
}

impl StableEntityIndex {
    /// Registers an entity under `stable_id`.
    pub fn register(&mut self, stable_id: StableSimId, entity: Entity) {
        let idx = stable_id.0 as usize;
        if idx >= self.by_id.len() {
            self.by_id.resize(idx + 1, None);
        }
        self.by_id[idx] = Some(entity);
    }

    /// Removes `stable_id` from the live index.
    pub fn unregister(&mut self, stable_id: StableSimId) {
        let idx = stable_id.0 as usize;
        if let Some(slot) = self.by_id.get_mut(idx) {
            *slot = None;
        }
    }

    /// Looks up the live `Entity` for `stable_id` in O(1).
    #[must_use]
    pub fn get(&self, stable_id: StableSimId) -> Option<Entity> {
        self.by_id.get(stable_id.0 as usize).copied().flatten()
    }
}

/// Hydration-time string interner mapping string keys to compact `u32` IDs.
///
/// Populate once during world hydration so simulation ticks never allocate or compare strings.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StringInterner {
    to_id: BTreeMap<String, u32>,
    to_str: Vec<String>,
}

impl StringInterner {
    /// Creates an empty interner.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Interns `value` and returns its stable `u32` ID.
    pub fn intern(&mut self, value: &str) -> u32 {
        if let Some(&id) = self.to_id.get(value) {
            return id;
        }
        let id = self.to_str.len() as u32;
        self.to_str.push(value.to_owned());
        self.to_id.insert(value.to_owned(), id);
        id
    }

    /// Looks up an existing interned ID without inserting.
    #[must_use]
    pub fn get(&self, value: &str) -> Option<u32> {
        self.to_id.get(value).copied()
    }

    /// Resolves an interned `u32` ID back to its string slice.
    #[must_use]
    pub fn resolve(&self, id: u32) -> Option<&str> {
        self.to_str.get(id as usize).map(String::as_str)
    }

    /// Total number of interned strings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.to_str.len()
    }

    /// Returns `true` if no strings have been interned.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.to_str.is_empty()
    }

    /// Interns an item name into an [`ItemId`].
    pub fn intern_item(&mut self, name: &str) -> ItemId {
        ItemId(self.intern(name))
    }

    /// Interns a recipe name into a [`RecipeId`].
    pub fn intern_recipe(&mut self, name: &str) -> RecipeId {
        RecipeId(self.intern(name))
    }

    /// Interns a station archetype name into a [`StationId`].
    pub fn intern_station(&mut self, name: &str) -> StationId {
        StationId(self.intern(name))
    }

    /// Interns a tag name into a [`TagId`].
    pub fn intern_tag(&mut self, name: &str) -> TagId {
        TagId(self.intern(name))
    }

    /// Interns a survival meter name into a [`MeterId`].
    pub fn intern_meter(&mut self, name: &str) -> MeterId {
        MeterId(self.intern(name))
    }

    /// Interns a survival state effect name into an [`EffectId`].
    pub fn intern_effect(&mut self, name: &str) -> EffectId {
        EffectId(self.intern(name))
    }

    /// Interns a building blueprint name into a [`BlueprintId`].
    pub fn intern_blueprint(&mut self, name: &str) -> BlueprintId {
        BlueprintId(self.intern(name))
    }

    /// Interns a stat attribute name into a [`StatId`].
    pub fn intern_stat(&mut self, name: &str) -> StatId {
        StatId(self.intern(name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interner_is_idempotent_and_reversible() {
        let mut interner = StringInterner::new();
        let wood_a = interner.intern_item("wood_plank");
        let stone = interner.intern_item("stone_block");
        let wood_b = interner.intern_item("wood_plank");
        assert_eq!(wood_a, wood_b);
        assert_ne!(wood_a, stone);
        assert_eq!(interner.resolve(wood_a.0), Some("wood_plank"));
        assert_eq!(interner.resolve(stone.0), Some("stone_block"));
        assert_eq!(interner.len(), 2);
    }

    #[test]
    fn stable_id_allocator_is_monotonic() {
        let mut alloc = StableIdAllocator::default();
        assert_eq!(alloc.alloc(), StableSimId(1));
        assert_eq!(alloc.alloc(), StableSimId(2));
        assert_eq!(alloc.peek(), 3);
    }
}
