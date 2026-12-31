// SPDX-License-Identifier: MPL-2.0
//! 17-world Galaxy Map, 2DA data loader, rename-safe DisplayNameTable, and
//! **The Platinum Dove** (our walkable Ebon Hawk living home starship).

use std::collections::BTreeSet;

use bevy_ecs::prelude::Resource;
use foreplay_rpg::kotor_immersive::{KotorImmersiveError, TwoDaTable};
use foreplay_rpg::kotor_modules::{DisplayNameMode, DisplayNameTable};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const DISPLAY_NAMES_TSV: &str = include_str!("../data/display_names.tsv");
pub const PLANETS_2DA_TSV: &str = include_str!("../data/planets.2da.tsv");
pub const CLASSES_2DA_TSV: &str = include_str!("../data/classes.2da.tsv");
pub const COMPANIONS_2DA_TSV: &str = include_str!("../data/companions.2da.tsv");

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GalaxyError {
    #[error(transparent)]
    TwoDa(#[from] KotorImmersiveError),
    #[error("unknown planet `{0}`")]
    UnknownPlanet(String),
    #[error("planet `{planet_id}` requires {needed} Echo Relays (have {have})")]
    LockedByRelays {
        planet_id: String,
        needed: u32,
        have: u32,
    },
    #[error("insufficient fuel to jump to `{planet_id}` (need {needed}, have {have})")]
    InsufficientFuel {
        planet_id: String,
        needed: u32,
        have: u32,
    },
    #[error("companion `{0}` is already aboard The Platinum Dove")]
    AlreadyRecruited(String),
}

/// Every walkable compartment aboard **The Platinum Dove** (all 12 canonical
/// Ebon-Hawk-faithful rooms matching [`crate::platinum_dove_interior::PLATINUM_DOVE_ROOM_IDS`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DoveRoom {
    #[default]
    RehearsalLounge,
    BridgeVibeMap,
    AmpWorkbench,
    MutanFabricator,
    PegasDropBay,
    MedbayWardrobe,
    CrewBunks,
    RoofTurretPods,
    SmugglerHold,
    StarboardCrewBunks,
    PortGarageWorkbench,
    SecurityAirlockRamp,
}

impl DoveRoom {
    /// All 12 canonical walkable rooms aboard **The Platinum Dove**.
    pub const ALL: [DoveRoom; 12] = [
        Self::RehearsalLounge,
        Self::PegasDropBay,
        Self::BridgeVibeMap,
        Self::SecurityAirlockRamp,
        Self::RoofTurretPods,
        Self::MutanFabricator,
        Self::PortGarageWorkbench,
        Self::MedbayWardrobe,
        Self::CrewBunks,
        Self::StarboardCrewBunks,
        Self::AmpWorkbench,
        Self::SmugglerHold,
    ];

    /// Canonical room ID matching `platinum_dove_interior::PLATINUM_DOVE_ROOM_IDS`.
    #[must_use]
    pub const fn interior_room_id(self) -> &'static str {
        match self {
            Self::RehearsalLounge => "main_hold",
            Self::PegasDropBay => "bow_security_corridor",
            Self::BridgeVibeMap => "cockpit_bridge",
            Self::SecurityAirlockRamp => "boarding_airlock",
            Self::RoofTurretPods => "roof_turret_pods",
            Self::MutanFabricator => "engine_hyperdrive_room",
            Self::PortGarageWorkbench => "port_corridor",
            Self::MedbayWardrobe => "medical_bay",
            Self::CrewBunks => "port_dormitory",
            Self::StarboardCrewBunks => "starboard_corridor",
            Self::AmpWorkbench => "starboard_lounge_workbench",
            Self::SmugglerHold => "cargo_hold",
        }
    }

    /// Resolves a `platinum_dove_interior` room ID back to its canonical [`DoveRoom`].
    #[must_use]
    pub fn from_interior_room_id(id: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|room| room.interior_room_id() == id)
    }

    /// Human-readable compartment name for ship HUD and dialogue staging.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::RehearsalLounge => "Main Hold & Rehearsal Pit",
            Self::PegasDropBay => "Bow Security & Pegas Drop Bay",
            Self::BridgeVibeMap => "Cockpit Bridge & Vibe-Map",
            Self::SecurityAirlockRamp => "Security Airlock & Boarding Ramp",
            Self::RoofTurretPods => "Dorsal & Ventral Roof Turret Pods",
            Self::MutanFabricator => "Hyperdrive Core & Mutan Fabricator",
            Self::PortGarageWorkbench => "Port Corridor & Garage Workbench",
            Self::MedbayWardrobe => "Medical Bay & Costume Wardrobe",
            Self::CrewBunks => "Port Crew Dormitory Bunks",
            Self::StarboardCrewBunks => "Starboard Corridor & Crew Bunks",
            Self::AmpWorkbench => "Starboard Lounge & Amp Workbench",
            Self::SmugglerHold => "Cargo & Smuggler Hold",
        }
    }
}

/// A star system or metaphysical realm loaded from `data/planets.2da.tsv`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanetRecord {
    pub id: String,
    pub name_id: String,
    pub kotor_parity: String,
    pub tier: u32,
    pub zones: u32,
    pub biome: String,
    pub water_biome: String,
    pub has_echo_relay: bool,
    pub map_x: f32,
    pub map_y: f32,
    pub fuel_cost: u32,
    pub requires_relays: u32,
}

/// Outcome of jumping **The Platinum Dove** across the 17-world Galaxy Map.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JumpReceipt {
    pub from: String,
    pub to: String,
    pub fuel_spent: u32,
    pub triggered_oracle_capture: bool,
    pub triggered_transit_ambush: bool,
}

/// Walkable state of **The Platinum Dove** home ship.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlatinumDove {
    pub current_room: DoveRoom,
    pub current_planet: String,
    pub fuel: u32,
    pub max_fuel: u32,
    pub hull_integrity: u32,
    pub hull_max: u32,
    pub shield_level: u32,
    pub hyperdrive_tier: u32,
    pub fabricator_dioramas: BTreeSet<String>,
    pub visited_planets: BTreeSet<String>,
    pub relays_collected: BTreeSet<String>,
    pub oracle_capture_completed: bool,
    pub jump_count: u64,
}

impl Default for PlatinumDove {
    fn default() -> Self {
        let mut visited = BTreeSet::new();
        visited.insert("station_zero".to_string());
        Self {
            current_room: DoveRoom::BridgeVibeMap,
            current_planet: "station_zero".to_string(),
            fuel: 40,
            max_fuel: 40,
            hull_integrity: 100,
            hull_max: 100,
            shield_level: 1,
            hyperdrive_tier: 1,
            fabricator_dioramas: BTreeSet::new(),
            visited_planets: visited,
            relays_collected: BTreeSet::new(),
            oracle_capture_completed: false,
            jump_count: 0,
        }
    }
}

/// Master relational tables loaded cleanly from TSV/2DA sources.
#[derive(Resource, Clone, Debug)]
pub struct GalaxyCatalog {
    pub names: DisplayNameTable,
    pub planets_table: TwoDaTable,
    pub classes_table: TwoDaTable,
    pub companions_table: TwoDaTable,
    pub planets: Vec<PlanetRecord>,
}

impl GalaxyCatalog {
    pub fn load_embedded(mode: DisplayNameMode) -> Result<Self, GalaxyError> {
        let raw_names = TwoDaTable::from_tsv("display_names", DISPLAY_NAMES_TSV)?;
        let mut names = DisplayNameTable::from_twoda(&raw_names, mode);
        names.mode = mode;

        let planets_table = TwoDaTable::from_tsv("planets", PLANETS_2DA_TSV)?;
        let classes_table = TwoDaTable::from_tsv("classes", CLASSES_2DA_TSV)?;
        let companions_table = TwoDaTable::from_tsv("companions", COMPANIONS_2DA_TSV)?;

        let mut planets = Vec::with_capacity(planets_table.row_count());
        for row in 0..planets_table.row_count() {
            planets.push(PlanetRecord {
                id: planets_table.get_str(row, "id").unwrap_or("").to_string(),
                name_id: planets_table
                    .get_str(row, "name_id")
                    .unwrap_or("")
                    .to_string(),
                kotor_parity: planets_table
                    .get_str(row, "kotor_parity")
                    .unwrap_or("")
                    .to_string(),
                tier: planets_table.get_int(row, "tier").unwrap_or(0).max(0) as u32,
                zones: planets_table.get_int(row, "zones").unwrap_or(1).max(1) as u32,
                biome: planets_table
                    .get_str(row, "biome")
                    .unwrap_or("Unknown")
                    .to_string(),
                water_biome: planets_table
                    .get_str(row, "water_biome")
                    .unwrap_or("none")
                    .to_string(),
                has_echo_relay: planets_table.get_bool(row, "echo_relay").unwrap_or(false),
                map_x: planets_table.get_float(row, "map_x").unwrap_or(0.0) as f32,
                map_y: planets_table.get_float(row, "map_y").unwrap_or(0.0) as f32,
                fuel_cost: planets_table.get_int(row, "fuel_cost").unwrap_or(0).max(0) as u32,
                requires_relays: planets_table
                    .get_int(row, "requires_relays")
                    .unwrap_or(0)
                    .max(0) as u32,
            });
        }

        Ok(Self {
            names,
            planets_table,
            classes_table,
            companions_table,
            planets,
        })
    }

    pub fn planet(&self, id: &str) -> Option<&PlanetRecord> {
        self.planets.iter().find(|p| p.id == id)
    }

    pub fn total_zones(&self) -> u32 {
        self.planets.iter().map(|p| p.zones).sum()
    }

    pub fn water_worlds(&self) -> Vec<&PlanetRecord> {
        self.planets
            .iter()
            .filter(|p| p.water_biome != "none")
            .collect()
    }

    pub fn resolve<'a>(&'a self, id: &'a str) -> &'a str {
        self.names.resolve(id)
    }
}

/// Validates and executes a Galaxy Map jump aboard **The Platinum Dove**.
pub fn jump_planet(
    catalog: &GalaxyCatalog,
    dove: &mut PlatinumDove,
    destination: &str,
) -> Result<JumpReceipt, GalaxyError> {
    let target = catalog
        .planet(destination)
        .ok_or_else(|| GalaxyError::UnknownPlanet(destination.to_string()))?;
    let relay_count = dove.relays_collected.len() as u32;
    if relay_count < target.requires_relays {
        return Err(GalaxyError::LockedByRelays {
            planet_id: destination.to_string(),
            needed: target.requires_relays,
            have: relay_count,
        });
    }
    let eff_cost = target.fuel_cost.saturating_sub(dove.hyperdrive_tier.saturating_sub(1));
    if dove.fuel < eff_cost {
        return Err(GalaxyError::InsufficientFuel {
            planet_id: destination.to_string(),
            needed: eff_cost,
            have: dove.fuel,
        });
    }

    let from = std::mem::replace(&mut dove.current_planet, destination.to_string());
    dove.fuel -= eff_cost;
    dove.jump_count += 1;
    dove.visited_planets.insert(destination.to_string());

    // KOTOR Leviathan twist: after collecting 3 Echo Relays, jumping triggers capture by
    // The Waldarian Oracle Dreadnought once per campaign!
    let triggered_oracle_capture =
        relay_count >= 3 && !dove.oracle_capture_completed && destination != "oracle_dread";
    if triggered_oracle_capture {
        dove.oracle_capture_completed = true;
        dove.current_planet = "oracle_dread".to_string();
        dove.visited_planets.insert("oracle_dread".to_string());
    }

    // Deterministic transit ambush every 4th ordinary jump (roof turret / Tekkaman intercept).
    let triggered_transit_ambush = !triggered_oracle_capture && dove.jump_count.is_multiple_of(4);
    if triggered_transit_ambush {
        dove.current_room = DoveRoom::RoofTurretPods;
    }

    Ok(JumpReceipt {
        from,
        to: dove.current_planet.clone(),
        fuel_spent: eff_cost,
        triggered_oracle_capture,
        triggered_transit_ambush,
    })
}

/// Refuels **The Platinum Dove** at a spaceport or station (capped cleanly at `max_fuel`).
pub fn refuel_dove(dove: &mut PlatinumDove, amount: u32) -> u32 {
    let before = dove.fuel;
    dove.fuel = dove.fuel.saturating_add(amount).min(dove.max_fuel);
    dove.fuel - before
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platinum_dove_interior::PLATINUM_DOVE_ROOM_IDS;

    #[test]
    fn dove_room_enum_unifies_all_12_canonical_ebon_hawk_rooms() {
        assert_eq!(DoveRoom::ALL.len(), 12);
        let unique: BTreeSet<DoveRoom> = DoveRoom::ALL.iter().copied().collect();
        assert_eq!(unique.len(), 12);

        // Verify exact 1:1 bijection with platinum_dove_interior::PLATINUM_DOVE_ROOM_IDS.
        assert_eq!(PLATINUM_DOVE_ROOM_IDS.len(), 12);
        for (room, expected_id) in DoveRoom::ALL.iter().zip(PLATINUM_DOVE_ROOM_IDS.iter()) {
            assert_eq!(room.interior_room_id(), *expected_id);
            assert_eq!(DoveRoom::from_interior_room_id(expected_id), Some(*room));
            assert!(!room.display_name().is_empty());
        }
        assert_eq!(DoveRoom::from_interior_room_id("nonexistent_room"), None);
    }

    #[test]
    fn galaxy_catalog_loads_17_worlds_and_enforces_fuel_and_transit_ambush() {
        let catalog = GalaxyCatalog::load_embedded(DisplayNameMode::Codename).unwrap();
        assert_eq!(catalog.planets.len(), 17);

        let mut dove = PlatinumDove::default();
        assert_eq!(dove.current_room, DoveRoom::BridgeVibeMap);
        for dest in ["earth", "orbital_ring", "neon_angeles", "duel_spire"] {
            let receipt = jump_planet(&catalog, &mut dove, dest).unwrap();
            assert_eq!(receipt.to, dest);
        }
        // 4th jump triggers deterministic roof turret ambush.
        assert_eq!(dove.jump_count, 4);
        assert_eq!(dove.current_room, DoveRoom::RoofTurretPods);

        let added = refuel_dove(&mut dove, 100);
        assert!(added > 0);
        assert_eq!(dove.fuel, dove.max_fuel);
    }
}
