// SPDX-License-Identifier: MPL-2.0
//! Weapon, ballistics and stance interfaces for Foreplay games.

pub use crate::voyager_port::{
    VoyagerFireMode as FireMode, VoyagerMeleeController as MeleeController,
    VoyagerMeleeKind as MeleeKind, VoyagerReloadState as ReloadState,
    VoyagerShotOrigin as ShotOrigin, VoyagerStanceModifiers as StanceModifiers,
    VoyagerWeaponArchetype as WeaponArchetype, VoyagerWeaponEvent as WeaponEvent,
    VoyagerWeaponInput as WeaponInput,
};

pub type WeaponController = crate::voyager_port::VoyagerWeaponController;
pub type TacticalBallisticSolver = crate::voyager_port::VoyagerBallisticSolver;
pub type TacticalStance = crate::voyager_port::VoyagerTacticalStance;
