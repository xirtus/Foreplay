// SPDX-License-Identifier: MPL-2.0
//! Player intent and shared presentation for hosted construction and angling.
use bevy_math::Vec3;
use foreplay_player::oxide_mst::combat_ui::BuildCategory;
use oxide_mst::fishing::{CastState, FishCatch};
use oxide_mst::ids::PlayerId;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct BuildIntent {
    pub category: BuildCategory,
    pub aim_yaw: f32,
    pub aim_pitch: f32,
    pub quarter_turns: u8,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) enum BuildMaintenance {
    Repair(oxide_mst::PersistentActorId),
    Demolish(oxide_mst::PersistentActorId),
    Upgrade(oxide_mst::PersistentActorId),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) enum FishingIntent {
    Start { node: usize },
    Release { aim_yaw: f32 },
    Reel(bool),
    Cancel,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct AnglingView {
    pub player: PlayerId,
    pub state: CastState,
    pub bobber: Option<Vec3>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct SharedCatch {
    pub player: PlayerId,
    pub sequence: u64,
    pub angler_name: String,
    pub name: String,
    pub fish: FishCatch,
    pub stored: bool,
}

/// One backpack item's proposed location. All item data stays on the host.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct BagCell(pub u64, pub u8, pub u8, pub bool);
