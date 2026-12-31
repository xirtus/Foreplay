//! Headless, deterministic classic large-battle combined-arms and Sector Conquest simulation.
//!
//! Implements the clean-room, original Foreplay large-battle mode (Wave 11B):
//! - **Instant Action Loop (`InstantActionMatch`, `FactionId`, `CommandPost`, `ReinforcementPool`):**
//!   - 6 distinct unit classes (`Vanguard`, `HeavyOrdnance`, `ScoutSniper`, `FieldEngineer`,
//!     `JumpTrooper`, `CommanderHero`) with battle-point unlock gating and per-faction elite caps.
//!   - Captureable `CommandPost`s with radius contention, majority-post ticket bleed, and
//!     deterministic spawn-point selection.
//!   - Multi-vehicle & space-assault transitions (`VehicleKind`: `HoverTank`, `ReconSpeeder`,
//!     `StriderWalker`, `StarInterceptor`, `AssaultBomber`), mount/dismount, and capital-ship
//!     subsystem destruction (`Shields`, `Engines`, `Bridge`, `LifeSupport`).
//! - **Strategic Campaign Layer (`SectorConquestCampaign`, `SectorNode`, `FleetToken`, `ConquestBonus`):**
//!   - Turn-based star-map sector control, fleet movement, credit economy, planetary bonuses
//!     (`Garrison`, `EnhancedArmor`, `Sabotage`), Instant Action battle handoff, and post-battle
//!     territory resolution.
//! - **Determinism:** 120 Hz fixed-step simulation with canonical FNV-1a `state_digest()`.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::clock::{DEFAULT_SIM_HZ, SimRng};
use crate::digest::SimHasher;

mod vec3_serde {
    use bevy_math::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Vec3, s: S) -> Result<S::Ok, S::Error> {
        [v.x, v.y, v.z].serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec3, D::Error> {
        let [x, y, z] = <[f32; 3]>::deserialize(d)?;
        Ok(Vec3::new(x, y, z))
    }
}

// ============================================================================
// Errors
// ============================================================================

/// Deterministic error type for large-battle Instant Action and Sector Conquest operations.
#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LargeBattleError {
    #[error("unknown unit {0}")]
    UnknownUnit(u32),
    #[error("unknown vehicle {0}")]
    UnknownVehicle(u32),
    #[error("unknown command post {0}")]
    UnknownCommandPost(u32),
    #[error("unknown capital ship for faction {0:?}")]
    UnknownCapitalShip(FactionId),
    #[error("unknown sector {0}")]
    UnknownSector(u32),
    #[error("unknown fleet {0}")]
    UnknownFleet(u32),
    #[error("unit {unit_id} is not alive")]
    UnitNotAlive { unit_id: u32 },
    #[error("vehicle {vehicle_id} is not operational")]
    VehicleDestroyed { vehicle_id: u32 },
    #[error("vehicle {vehicle_id} is already piloted by unit {pilot_id}")]
    VehicleOccupied { vehicle_id: u32, pilot_id: u32 },
    #[error("unit {unit_id} is already piloting vehicle {vehicle_id}")]
    UnitAlreadyMounted { unit_id: u32, vehicle_id: u32 },
    #[error("unit {unit_id} is not mounted in any vehicle")]
    UnitNotMounted { unit_id: u32 },
    #[error("unit {unit_id} is out of mount range for vehicle {vehicle_id}")]
    OutOfMountRange { unit_id: u32, vehicle_id: u32 },
    #[error("vehicle {vehicle_id} belongs to opposing faction")]
    OpposingFactionVehicle { vehicle_id: u32 },
    #[error("vehicle kind {0:?} is not space-capable")]
    NotSpaceCapable(VehicleKind),
    #[error("unit {unit_id} has {available} battle points, needs {required} for {class:?}")]
    InsufficientBattlePoints {
        unit_id: u32,
        class: UnitClass,
        required: u32,
        available: u32,
    },
    #[error("faction {faction:?} reached active cap ({cap}) for class {class:?}")]
    ClassCapReached {
        faction: FactionId,
        class: UnitClass,
        cap: usize,
    },
    #[error("capital ship subsystem {0:?} is already destroyed")]
    SubsystemAlreadyDestroyed(SubsystemKind),
    #[error("it is {active:?}'s turn, not {requested:?}'s")]
    NotActiveFaction {
        active: FactionId,
        requested: FactionId,
    },
    #[error("fleet {0} has already moved this turn")]
    FleetAlreadyMoved(u32),
    #[error("sector {from} is not adjacent to sector {to}")]
    SectorsNotAdjacent { from: u32, to: u32 },
    #[error("insufficient credits (need {required}, have {available})")]
    InsufficientCredits { required: u32, available: u32 },
    #[error("a pending battle at sector {0} must be resolved before this action")]
    BattlePending(u32),
    #[error("no pending battle to launch or resolve")]
    NoPendingBattle,
    #[error("sector {sector_id} is not owned by {faction:?}")]
    SectorNotOwned { sector_id: u32, faction: FactionId },
    #[error("campaign has already been won by {0:?}")]
    CampaignFinished(FactionId),
}

// ============================================================================
// Core Enums & Profiles
// ============================================================================

/// Original Foreplay stylised factions for large-battle combined-arms modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FactionId {
    /// High-mobility solar coalition.
    Helios,
    /// Heavy-armored deep-sector dominion.
    Umbra,
}

impl FactionId {
    /// All playable factions in canonical order.
    pub const ALL: [Self; 2] = [Self::Helios, Self::Umbra];

    /// Returns the opposing faction.
    #[must_use]
    pub const fn opponent(self) -> Self {
        match self {
            Self::Helios => Self::Umbra,
            Self::Umbra => Self::Helios,
        }
    }

    /// Canonical array index (`0` for `Helios`, `1` for `Umbra`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Helios => 0,
            Self::Umbra => 1,
        }
    }

    /// Canonical tag byte for deterministic hashing.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Helios => 1,
            Self::Umbra => 2,
        }
    }
}

/// Six classic distinct infantry/elite unit classes with point-unlock gating.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum UnitClass {
    /// Balanced frontline rifle unit.
    Vanguard,
    /// Anti-armor launcher & heavy plating specialist.
    HeavyOrdnance,
    /// Long-range precision marksman & recon.
    ScoutSniper,
    /// Vehicle/subsystem repair & close-quarters support.
    FieldEngineer,
    /// High-mobility jet-boost elite (point-unlock gated).
    JumpTrooper,
    /// High-impact field commander/hero (point-unlock gated, 1 active per faction).
    CommanderHero,
}

impl UnitClass {
    /// Returns the immutable combat & unlock profile for this unit class.
    #[must_use]
    pub const fn profile(self) -> ClassProfile {
        match self {
            Self::Vanguard => ClassProfile {
                max_health: 120.0,
                move_speed_mps: 6.5,
                weapon_damage: 18.0,
                weapon_range_m: 42.0,
                fire_cooldown_ticks: 24, // 5.0 shots/sec @ 120 Hz
                unlock_points: 0,
                max_active_per_faction: None,
                anti_vehicle_multiplier: 1.0,
                repair_rate_per_sec: 0.0,
            },
            Self::HeavyOrdnance => ClassProfile {
                max_health: 150.0,
                move_speed_mps: 5.2,
                weapon_damage: 42.0,
                weapon_range_m: 38.0,
                fire_cooldown_ticks: 96, // 1.25 shots/sec @ 120 Hz
                unlock_points: 0,
                max_active_per_faction: None,
                anti_vehicle_multiplier: 2.25,
                repair_rate_per_sec: 0.0,
            },
            Self::ScoutSniper => ClassProfile {
                max_health: 95.0,
                move_speed_mps: 7.2,
                weapon_damage: 55.0,
                weapon_range_m: 85.0,
                fire_cooldown_ticks: 108,
                unlock_points: 0,
                max_active_per_faction: None,
                anti_vehicle_multiplier: 0.75,
                repair_rate_per_sec: 0.0,
            },
            Self::FieldEngineer => ClassProfile {
                max_health: 115.0,
                move_speed_mps: 6.4,
                weapon_damage: 26.0,
                weapon_range_m: 22.0,
                fire_cooldown_ticks: 42,
                unlock_points: 0,
                max_active_per_faction: None,
                anti_vehicle_multiplier: 1.15,
                repair_rate_per_sec: 30.0,
            },
            Self::JumpTrooper => ClassProfile {
                max_health: 185.0,
                move_speed_mps: 10.5,
                weapon_damage: 32.0,
                weapon_range_m: 48.0,
                fire_cooldown_ticks: 30,
                unlock_points: 12,
                max_active_per_faction: Some(4),
                anti_vehicle_multiplier: 1.35,
                repair_rate_per_sec: 0.0,
            },
            Self::CommanderHero => ClassProfile {
                max_health: 420.0,
                move_speed_mps: 9.2,
                weapon_damage: 68.0,
                weapon_range_m: 36.0,
                fire_cooldown_ticks: 24,
                unlock_points: 24,
                max_active_per_faction: Some(1),
                anti_vehicle_multiplier: 1.75,
                repair_rate_per_sec: 0.0,
            },
        }
    }

    /// Canonical tag byte for deterministic hashing.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Vanguard => 1,
            Self::HeavyOrdnance => 2,
            Self::ScoutSniper => 3,
            Self::FieldEngineer => 4,
            Self::JumpTrooper => 5,
            Self::CommanderHero => 6,
        }
    }
}

/// Static stat & unlock specification for a [`UnitClass`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassProfile {
    pub max_health: f64,
    pub move_speed_mps: f64,
    pub weapon_damage: f64,
    pub weapon_range_m: f64,
    pub fire_cooldown_ticks: u32,
    pub unlock_points: u32,
    pub max_active_per_faction: Option<usize>,
    pub anti_vehicle_multiplier: f64,
    pub repair_rate_per_sec: f64,
}

/// Ground and space combat vehicle archetypes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum VehicleKind {
    /// Medium-heavy repulsor armor.
    HoverTank,
    /// High-speed light reconnaissance craft.
    ReconSpeeder,
    /// Heavy bipedal siege walker.
    StriderWalker,
    /// Fast space superiority fighter.
    StarInterceptor,
    /// Heavy ordnance capital-ship assault craft.
    AssaultBomber,
}

impl VehicleKind {
    /// Returns the immutable performance specification for this vehicle kind.
    #[must_use]
    pub const fn spec(self) -> VehicleSpec {
        match self {
            Self::HoverTank => VehicleSpec {
                max_hull: 650.0,
                max_shield: 150.0,
                speed_mps: 16.0,
                weapon_damage: 85.0,
                weapon_range_m: 95.0,
                fire_cooldown_ticks: 84,
                is_space_capable: false,
                subsystem_damage_multiplier: 1.0,
            },
            Self::ReconSpeeder => VehicleSpec {
                max_hull: 240.0,
                max_shield: 60.0,
                speed_mps: 32.0,
                weapon_damage: 28.0,
                weapon_range_m: 60.0,
                fire_cooldown_ticks: 18,
                is_space_capable: false,
                subsystem_damage_multiplier: 0.75,
            },
            Self::StriderWalker => VehicleSpec {
                max_hull: 1100.0,
                max_shield: 200.0,
                speed_mps: 8.5,
                weapon_damage: 130.0,
                weapon_range_m: 120.0,
                fire_cooldown_ticks: 108,
                is_space_capable: false,
                subsystem_damage_multiplier: 1.25,
            },
            Self::StarInterceptor => VehicleSpec {
                max_hull: 320.0,
                max_shield: 180.0,
                speed_mps: 64.0,
                weapon_damage: 45.0,
                weapon_range_m: 140.0,
                fire_cooldown_ticks: 18,
                is_space_capable: true,
                subsystem_damage_multiplier: 1.2,
            },
            Self::AssaultBomber => VehicleSpec {
                max_hull: 520.0,
                max_shield: 240.0,
                speed_mps: 44.0,
                weapon_damage: 145.0,
                weapon_range_m: 110.0,
                fire_cooldown_ticks: 72,
                is_space_capable: true,
                subsystem_damage_multiplier: 2.5,
            },
        }
    }

    /// Canonical tag byte for deterministic hashing.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::HoverTank => 1,
            Self::ReconSpeeder => 2,
            Self::StriderWalker => 3,
            Self::StarInterceptor => 4,
            Self::AssaultBomber => 5,
        }
    }
}

/// Static specification for a [`VehicleKind`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VehicleSpec {
    pub max_hull: f64,
    pub max_shield: f64,
    pub speed_mps: f64,
    pub weapon_damage: f64,
    pub weapon_range_m: f64,
    pub fire_cooldown_ticks: u32,
    pub is_space_capable: bool,
    pub subsystem_damage_multiplier: f64,
}

/// Battle theatre determining active objectives and space-assault transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BattleTheatre {
    /// Ground command-post capture and reinforcement ticket depletion.
    GroundConquest,
    /// Orbital capital-ship assault and starfighter skirmish.
    SpaceAssault,
    /// Combined planetary surface and orbital capital-ship assault.
    HybridGroundSpace,
}

impl BattleTheatre {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::GroundConquest => 1,
            Self::SpaceAssault => 2,
            Self::HybridGroundSpace => 3,
        }
    }
}

/// Targetable capital-ship critical subsystems during Space Assault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SubsystemKind {
    /// Sustains exterior ship shields; destroying drops exterior mitigation.
    Shields,
    /// Primary propulsion banks.
    Engines,
    /// Command deck & fire-control bridge.
    Bridge,
    /// Internal life-support & crew readiness core.
    LifeSupport,
}

impl SubsystemKind {
    /// All four canonical subsystems in deterministic order.
    pub const ALL: [Self; 4] = [
        Self::Shields,
        Self::Engines,
        Self::Bridge,
        Self::LifeSupport,
    ];

    /// Canonical array index in `0..4`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Shields => 0,
            Self::Engines => 1,
            Self::Bridge => 2,
            Self::LifeSupport => 3,
        }
    }

    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Shields => 1,
            Self::Engines => 2,
            Self::Bridge => 3,
            Self::LifeSupport => 4,
        }
    }
}

// ============================================================================
// Instant Action Match State
// ============================================================================

/// Reinforcement ticket pool and majority-bleed accumulator for both factions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReinforcementPool {
    pub tickets: [u32; 2],
    pub initial_tickets: [u32; 2],
    pub bleed_accumulator: [f64; 2],
    pub total_spawns: [u32; 2],
    pub total_eliminations: [u32; 2],
}

impl ReinforcementPool {
    /// Creates a balanced reinforcement pool for both factions.
    #[must_use]
    pub const fn new(tickets_per_faction: u32) -> Self {
        Self {
            tickets: [tickets_per_faction, tickets_per_faction],
            initial_tickets: [tickets_per_faction, tickets_per_faction],
            bleed_accumulator: [0.0, 0.0],
            total_spawns: [0, 0],
            total_eliminations: [0, 0],
        }
    }

    /// Returns remaining reinforcement tickets for `faction`.
    #[must_use]
    pub const fn tickets(&self, faction: FactionId) -> u32 {
        self.tickets[faction.index()]
    }

    /// Adds bonus tickets (e.g. from Sector Conquest `Garrison` bonus).
    pub fn add_tickets(&mut self, faction: FactionId, amount: u32) {
        let idx = faction.index();
        self.tickets[idx] = self.tickets[idx].saturating_add(amount);
        self.initial_tickets[idx] = self.initial_tickets[idx].saturating_add(amount);
    }

    /// Deducts up to `amount` tickets and returns the actual number deducted.
    pub fn deduct_tickets(&mut self, faction: FactionId, amount: u32) -> u32 {
        let idx = faction.index();
        let deducted = self.tickets[idx].min(amount);
        self.tickets[idx] -= deducted;
        deducted
    }

    /// Consumes a single spawn ticket for `faction`, returning `false` if exhausted.
    pub fn spend_spawn_ticket(&mut self, faction: FactionId) -> bool {
        let idx = faction.index();
        if self.tickets[idx] == 0 {
            return false;
        }
        self.tickets[idx] -= 1;
        self.total_spawns[idx] = self.total_spawns[idx].saturating_add(1);
        true
    }

    /// Accumulates fractional bleed and deducts whole tickets deterministically.
    pub fn apply_bleed(&mut self, faction: FactionId, fractional_tickets: f64) -> u32 {
        if fractional_tickets <= 0.0 || !fractional_tickets.is_finite() {
            return 0;
        }
        let idx = faction.index();
        self.bleed_accumulator[idx] += fractional_tickets;
        let whole = self.bleed_accumulator[idx].floor() as u32;
        if whole == 0 {
            return 0;
        }
        self.bleed_accumulator[idx] -= f64::from(whole);
        self.deduct_tickets(faction, whole)
    }

    /// Returns `true` when `faction` has no remaining reinforcement tickets.
    #[must_use]
    pub const fn is_exhausted(&self, faction: FactionId) -> bool {
        self.tickets[faction.index()] == 0
    }
}

/// Captureable tactical objective serving as spawn point and majority-bleed anchor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CommandPost {
    pub id: u32,
    pub name: String,
    #[serde(with = "vec3_serde")]
    pub position: Vec3,
    pub capture_radius: f32,
    /// `None` when neutral, `Some(faction)` when captured.
    pub owner: Option<FactionId>,
    /// Signed capture progress in `[-1.0, 1.0]` (`+1.0` = `Helios`, `-1.0` = `Umbra`, `0.0` = neutral).
    pub capture_progress: f64,
    /// True when both factions currently have units inside `capture_radius`.
    pub is_contested: bool,
    /// Capture progress per second contributed by a single uncontested unit.
    pub capture_rate_per_unit_per_sec: f64,
}

impl CommandPost {
    /// Creates a new [`CommandPost`] initialized cleanly for its starting `owner`.
    #[must_use]
    pub fn new(
        id: u32,
        name: impl Into<String>,
        position: Vec3,
        capture_radius: f32,
        owner: Option<FactionId>,
    ) -> Self {
        let capture_progress = match owner {
            Some(FactionId::Helios) => 1.0,
            Some(FactionId::Umbra) => -1.0,
            None => 0.0,
        };
        Self {
            id,
            name: name.into(),
            position,
            capture_radius: capture_radius.max(1.0),
            owner,
            capture_progress,
            is_contested: false,
            capture_rate_per_unit_per_sec: 0.20,
        }
    }
}

/// Individual combatant in an [`InstantActionMatch`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BattleUnit {
    pub id: u32,
    pub faction: FactionId,
    pub class: UnitClass,
    #[serde(with = "vec3_serde")]
    pub position: Vec3,
    pub health: f64,
    pub max_health: f64,
    pub alive: bool,
    pub respawn_timer_ticks: u32,
    pub fire_cooldown_ticks: u32,
    /// Earned battle points used to unlock `JumpTrooper` and `CommanderHero`.
    pub battle_points: u32,
    pub mounted_vehicle_id: Option<u32>,
    pub preferred_spawn_post_id: Option<u32>,
    pub target_post_id: Option<u32>,
    pub kills: u32,
}

impl BattleUnit {
    /// Creates a live unit spawned at `position` with the stats of `class`.
    #[must_use]
    pub fn new(id: u32, faction: FactionId, class: UnitClass, position: Vec3) -> Self {
        let profile = class.profile();
        Self {
            id,
            faction,
            class,
            position,
            health: profile.max_health,
            max_health: profile.max_health,
            alive: true,
            respawn_timer_ticks: 0,
            fire_cooldown_ticks: 0,
            battle_points: 0,
            mounted_vehicle_id: None,
            preferred_spawn_post_id: None,
            target_post_id: None,
            kills: 0,
        }
    }
}

/// Pilotable ground or space combat vehicle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VehicleUnit {
    pub id: u32,
    pub kind: VehicleKind,
    pub faction: Option<FactionId>,
    #[serde(with = "vec3_serde")]
    pub position: Vec3,
    pub hull: f64,
    pub max_hull: f64,
    pub shield: f64,
    pub max_shield: f64,
    pub pilot_unit_id: Option<u32>,
    pub alive: bool,
    pub fire_cooldown_ticks: u32,
    pub in_space_zone: bool,
}

impl VehicleUnit {
    /// Creates a new operational vehicle at `position`.
    #[must_use]
    pub fn new(
        id: u32,
        kind: VehicleKind,
        faction: Option<FactionId>,
        position: Vec3,
        in_space_zone: bool,
    ) -> Self {
        let spec = kind.spec();
        Self {
            id,
            kind,
            faction,
            position,
            hull: spec.max_hull,
            max_hull: spec.max_hull,
            shield: spec.max_shield,
            max_shield: spec.max_shield,
            pilot_unit_id: None,
            alive: true,
            fire_cooldown_ticks: 0,
            in_space_zone,
        }
    }
}

/// Individual destructible subsystem on a [`CapitalShip`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapitalShipSubsystem {
    pub kind: SubsystemKind,
    pub hull: f64,
    pub max_hull: f64,
    pub destroyed: bool,
    pub ticket_penalty_on_destroy: u32,
    pub battle_point_reward: u32,
    #[serde(with = "vec3_serde")]
    pub position: Vec3,
}

/// Orbital capital ship with hangar bay and 4 destructible subsystems.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapitalShip {
    pub faction: FactionId,
    pub name: String,
    #[serde(with = "vec3_serde")]
    pub position: Vec3,
    #[serde(with = "vec3_serde")]
    pub hangar_position: Vec3,
    pub shield_integrity: f64,
    pub max_shield_integrity: f64,
    pub subsystems: [CapitalShipSubsystem; 4],
}

impl CapitalShip {
    /// Creates a standard capital ship with `Shields`, `Engines`, `Bridge`, and `LifeSupport`.
    #[must_use]
    pub fn standard(faction: FactionId, name: impl Into<String>, position: Vec3) -> Self {
        let hangar_position = position + Vec3::new(0.0, -15.0, 25.0);
        Self {
            faction,
            name: name.into(),
            position,
            hangar_position,
            shield_integrity: 500.0,
            max_shield_integrity: 500.0,
            subsystems: [
                CapitalShipSubsystem {
                    kind: SubsystemKind::Shields,
                    hull: 350.0,
                    max_hull: 350.0,
                    destroyed: false,
                    ticket_penalty_on_destroy: 25,
                    battle_point_reward: 10,
                    position: position + Vec3::new(0.0, 20.0, 0.0),
                },
                CapitalShipSubsystem {
                    kind: SubsystemKind::Engines,
                    hull: 450.0,
                    max_hull: 450.0,
                    destroyed: false,
                    ticket_penalty_on_destroy: 30,
                    battle_point_reward: 12,
                    position: position + Vec3::new(0.0, 0.0, -60.0),
                },
                CapitalShipSubsystem {
                    kind: SubsystemKind::Bridge,
                    hull: 400.0,
                    max_hull: 400.0,
                    destroyed: false,
                    ticket_penalty_on_destroy: 35,
                    battle_point_reward: 14,
                    position: position + Vec3::new(0.0, 35.0, 20.0),
                },
                CapitalShipSubsystem {
                    kind: SubsystemKind::LifeSupport,
                    hull: 300.0,
                    max_hull: 300.0,
                    destroyed: false,
                    ticket_penalty_on_destroy: 25,
                    battle_point_reward: 10,
                    position: position + Vec3::new(0.0, -5.0, 10.0),
                },
            ],
        }
    }

    /// Returns a reference to the requested subsystem.
    #[must_use]
    pub const fn subsystem(&self, kind: SubsystemKind) -> &CapitalShipSubsystem {
        &self.subsystems[kind.index()]
    }

    /// Returns `true` when all four critical subsystems have been destroyed.
    #[must_use]
    pub fn all_subsystems_destroyed(&self) -> bool {
        self.subsystems.iter().all(|s| s.destroyed)
    }

    /// Counts how many subsystems remain operational.
    #[must_use]
    pub fn operational_subsystem_count(&self) -> usize {
        self.subsystems.iter().filter(|s| !s.destroyed).count()
    }
}

/// Outcome of an attack against a capital-ship subsystem.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubsystemHitOutcome {
    pub subsystem: SubsystemKind,
    pub shield_absorbed: f64,
    pub hull_damage: f64,
    pub destroyed_now: bool,
    pub tickets_deducted: u32,
    pub battle_points_awarded: u32,
}

/// Configuration parameters for an [`InstantActionMatch`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchConfig {
    /// Fixed tick rate in Hz (default `120`).
    pub hz: u32,
    /// Deterministic RNG seed.
    pub rng_seed: u64,
    /// Initial reinforcement tickets per faction.
    pub tickets_per_faction: u32,
    /// Bleed tickets per second per excess command post held by the majority faction.
    pub bleed_tickets_per_sec_per_excess_post: f64,
    /// Respawn countdown in fixed ticks.
    pub respawn_delay_ticks: u32,
    /// Maximum distance in meters from which a unit may mount a vehicle.
    pub vehicle_mount_radius: f32,
    /// Battle theatre (`GroundConquest`, `SpaceAssault`, or `HybridGroundSpace`).
    pub theatre: BattleTheatre,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            hz: DEFAULT_SIM_HZ,
            rng_seed: 0x4650_4c42_0000_0001,
            tickets_per_faction: 150,
            bleed_tickets_per_sec_per_excess_post: 1.5,
            respawn_delay_ticks: 240, // 2.0 s @ 120 Hz
            vehicle_mount_radius: 12.0,
            theatre: BattleTheatre::GroundConquest,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct AliveUnitSnapshot {
    unit_idx: usize,
    id: u32,
    x: f32,
    y: f32,
    z: f32,
}

impl AliveUnitSnapshot {
    #[inline(always)]
    fn axis_coord(&self, axis: SweepAxis) -> f32 {
        match axis {
            SweepAxis::X => self.x,
            SweepAxis::Y => self.y,
            SweepAxis::Z => self.z,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum SweepAxis {
    #[default]
    X,
    Y,
    Z,
}

const MAX_DENSE_ID_LEN: usize = 65_536;

/// Reusable O(1) dense ID-to-index lookup scratch with safe sparse fallback.
#[derive(Clone, Debug, Default)]
struct DenseIdIndex {
    dense: Vec<u32>,
    sparse: Vec<(u32, u32)>,
    use_sparse: bool,
}

impl DenseIdIndex {
    fn clear(&mut self) {
        self.dense.clear();
        self.sparse.clear();
        self.use_sparse = false;
    }

    fn rebuild<T>(&mut self, items: &[T], id_of: impl Fn(&T) -> u32) {
        self.clear();
        if items.is_empty() {
            return;
        }
        let mut max_id = 0_u32;
        for item in items {
            max_id = max_id.max(id_of(item));
        }
        let dense_cap = (items.len().saturating_mul(4).saturating_add(64)).min(MAX_DENSE_ID_LEN);
        if (max_id as usize) < dense_cap {
            self.dense.resize(max_id as usize + 1, u32::MAX);
            for (idx, item) in items.iter().enumerate() {
                let slot = &mut self.dense[id_of(item) as usize];
                if *slot == u32::MAX {
                    *slot = idx as u32;
                }
            }
        } else {
            self.use_sparse = true;
            self.sparse.reserve(items.len());
            for (idx, item) in items.iter().enumerate() {
                self.sparse.push((id_of(item), idx as u32));
            }
            self.sparse.sort_by_key(|&(id, _)| id);
        }
    }

    #[inline]
    fn get(&self, id: u32) -> Option<usize> {
        if !self.use_sparse {
            let idx = *self.dense.get(id as usize)?;
            (idx != u32::MAX).then_some(idx as usize)
        } else {
            let pos = self.sparse.partition_point(|&(k, _)| k < id);
            self.sparse
                .get(pos)
                .filter(|&&(k, _)| k == id)
                .map(|&(_, idx)| idx as usize)
        }
    }
}

const MAX_SAP_SHIFTS: usize = 16;

#[derive(Clone, Debug)]
struct FactionScratch {
    entries: Vec<AliveUnitSnapshot>,
    axis: SweepAxis,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    min_z: f32,
    max_z: f32,
    /// Masks slots in `entries` whose updated snapshot lives in `overlay`.
    moved_mask: Vec<bool>,
    /// Deferred position updates stored as sorted runs (with an optional unsorted tail from `overlay_dirty_from`).
    overlay: Vec<AliveUnitSnapshot>,
    /// Reusable merge buffer for zero steady-state heap allocation.
    overlay_scratch: Vec<AliveUnitSnapshot>,
    /// Cumulative end indices of sorted runs within `overlay[..overlay_dirty_from]`.
    overlay_runs: Vec<usize>,
    /// Start index of the unsorted tail in `overlay`.
    overlay_dirty_from: usize,
    #[cfg(test)]
    sap_shifts: usize,
}

impl Default for FactionScratch {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            axis: SweepAxis::X,
            min_x: f32::INFINITY,
            max_x: f32::NEG_INFINITY,
            min_y: f32::INFINITY,
            max_y: f32::NEG_INFINITY,
            min_z: f32::INFINITY,
            max_z: f32::NEG_INFINITY,
            moved_mask: Vec::new(),
            overlay: Vec::new(),
            overlay_scratch: Vec::new(),
            overlay_runs: Vec::new(),
            overlay_dirty_from: 0,
            #[cfg(test)]
            sap_shifts: 0,
        }
    }
}

impl FactionScratch {
    fn clear(&mut self) {
        self.entries.clear();
        self.axis = SweepAxis::X;
        self.min_x = f32::INFINITY;
        self.max_x = f32::NEG_INFINITY;
        self.min_y = f32::INFINITY;
        self.max_y = f32::NEG_INFINITY;
        self.min_z = f32::INFINITY;
        self.max_z = f32::NEG_INFINITY;
        self.moved_mask.clear();
        self.overlay.clear();
        self.overlay_runs.clear();
        self.overlay_dirty_from = 0;
        #[cfg(test)]
        {
            self.sap_shifts = 0;
        }
    }

    #[inline]
    fn cmp_entries(
        a: &AliveUnitSnapshot,
        b: &AliveUnitSnapshot,
        axis: SweepAxis,
    ) -> std::cmp::Ordering {
        a.axis_coord(axis)
            .total_cmp(&b.axis_coord(axis))
            .then_with(|| a.id.cmp(&b.id))
    }

    #[inline]
    fn sort_slice(slice: &mut [AliveUnitSnapshot], axis: SweepAxis) {
        match axis {
            SweepAxis::X => {
                slice.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.id.cmp(&b.id)))
            }
            SweepAxis::Y => {
                slice.sort_unstable_by(|a, b| a.y.total_cmp(&b.y).then_with(|| a.id.cmp(&b.id)))
            }
            SweepAxis::Z => {
                slice.sort_unstable_by(|a, b| a.z.total_cmp(&b.z).then_with(|| a.id.cmp(&b.id)))
            }
        }
    }

    fn expand_bounds(&mut self, x: f32, y: f32, z: f32) {
        self.min_x = self.min_x.min(x);
        self.max_x = self.max_x.max(x);
        self.min_y = self.min_y.min(y);
        self.max_y = self.max_y.max(y);
        self.min_z = self.min_z.min(z);
        self.max_z = self.max_z.max(z);
    }

    fn push(&mut self, unit_idx: usize, id: u32, x: f32, y: f32, z: f32) {
        self.entries.push(AliveUnitSnapshot {
            unit_idx,
            id,
            x,
            y,
            z,
        });
        self.expand_bounds(x, y, z);
    }

    /// Selects the widest spatial axis (defaulting to X on ties) and sorts `entries`
    /// canonically for O(log N + K) sweep-and-prune queries.
    fn sort_sap(&mut self, unit_slots: &mut [usize]) {
        self.moved_mask.clear();
        self.overlay.clear();
        self.overlay_runs.clear();
        self.overlay_dirty_from = 0;

        let span_x = self.max_x - self.min_x;
        let span_y = self.max_y - self.min_y;
        let span_z = self.max_z - self.min_z;
        self.axis = if span_z.is_finite() && (!span_x.is_finite() || span_z > span_x) {
            if span_y.is_finite() && span_y > span_z {
                SweepAxis::Y
            } else {
                SweepAxis::Z
            }
        } else if span_y.is_finite() && (!span_x.is_finite() || span_y > span_x) {
            SweepAxis::Y
        } else {
            SweepAxis::X
        };

        Self::sort_slice(&mut self.entries, self.axis);

        for (slot, entry) in self.entries.iter().enumerate() {
            unit_slots[entry.unit_idx] = slot;
        }
    }

    fn merge_ranges(
        overlay: &mut [AliveUnitSnapshot],
        scratch: &mut Vec<AliveUnitSnapshot>,
        start: usize,
        mid: usize,
        end: usize,
        axis: SweepAxis,
    ) {
        scratch.clear();
        let (mut i, mut j) = (start, mid);
        while i < mid && j < end {
            if Self::cmp_entries(&overlay[i], &overlay[j], axis).is_le() {
                scratch.push(overlay[i]);
                i += 1;
            } else {
                scratch.push(overlay[j]);
                j += 1;
            }
        }
        scratch.extend_from_slice(&overlay[i..mid]);
        scratch.extend_from_slice(&overlay[j..end]);
        overlay[start..end].copy_from_slice(scratch);
    }

    fn flush_dirty_overlay(&mut self) {
        let len = self.overlay.len();
        if self.overlay_dirty_from >= len {
            return;
        }
        let axis = self.axis;
        Self::sort_slice(&mut self.overlay[self.overlay_dirty_from..len], axis);
        self.overlay_runs.push(len);
        self.overlay_dirty_from = len;

        // Collapse trailing runs while prev_len <= last_len (binary-counter LSM invariant).
        while self.overlay_runs.len() >= 2 {
            let r_len = self.overlay_runs.len();
            let end = self.overlay_runs[r_len - 1];
            let mid = self.overlay_runs[r_len - 2];
            let start = if r_len >= 3 {
                self.overlay_runs[r_len - 3]
            } else {
                0
            };
            if mid - start <= end - mid {
                Self::merge_ranges(
                    &mut self.overlay,
                    &mut self.overlay_scratch,
                    start,
                    mid,
                    end,
                    axis,
                );
                self.overlay_runs.pop();
                *self.overlay_runs.last_mut().unwrap() = end;
            } else {
                break;
            }
        }
    }

    /// Merges any deferred overlay entries back into `entries` in sorted order while keeping
    /// `entries.capacity()` unchanged, and rebuilds `unit_slots`.
    fn flush_overlay(&mut self, unit_slots: &mut [usize]) {
        if self.overlay.is_empty() {
            return;
        }
        let axis = self.axis;
        self.flush_dirty_overlay();
        while self.overlay_runs.len() >= 2 {
            let r_len = self.overlay_runs.len();
            let end = self.overlay_runs[r_len - 1];
            let mid = self.overlay_runs[r_len - 2];
            let start = if r_len >= 3 {
                self.overlay_runs[r_len - 3]
            } else {
                0
            };
            Self::merge_ranges(
                &mut self.overlay,
                &mut self.overlay_scratch,
                start,
                mid,
                end,
                axis,
            );
            self.overlay_runs.pop();
            *self.overlay_runs.last_mut().unwrap() = end;
        }

        let mut write = 0;
        for read in 0..self.entries.len() {
            if !self.moved_mask[read] {
                self.entries[write] = self.entries[read];
                write += 1;
            }
        }

        self.overlay_scratch.clear();
        let (mut i, mut j) = (0, 0);
        let ov_len = self.overlay.len();
        while i < write && j < ov_len {
            if Self::cmp_entries(&self.entries[i], &self.overlay[j], axis).is_le() {
                self.overlay_scratch.push(self.entries[i]);
                i += 1;
            } else {
                self.overlay_scratch.push(self.overlay[j]);
                j += 1;
            }
        }
        self.overlay_scratch
            .extend_from_slice(&self.entries[i..write]);
        self.overlay_scratch
            .extend_from_slice(&self.overlay[j..ov_len]);
        debug_assert_eq!(self.overlay_scratch.len(), self.entries.len());
        self.entries.copy_from_slice(&self.overlay_scratch);

        for (slot, entry) in self.entries.iter().enumerate() {
            unit_slots[entry.unit_idx] = slot;
        }

        self.moved_mask.clear();
        self.overlay.clear();
        self.overlay_runs.clear();
        self.overlay_dirty_from = 0;
    }

    /// Updates a moved unit's position while preserving SAP axis ordering and `unit_slots`.
    /// Moves that would shift past more than [`MAX_SAP_SHIFTS`] neighbors (e.g. clustered units
    /// moving along the sweep axis) are diverted in O(1) to a sorted-run overlay to avoid
    /// quadratic per-tick maintenance while preserving exact sequential visibility.
    fn update_pos_sorted(
        &mut self,
        mut slot: usize,
        x: f32,
        y: f32,
        z: f32,
        unit_slots: &mut [usize],
    ) {
        let axis = self.axis;
        let len = self.entries.len();

        // If this unit was already diverted to the overlay (e.g. a direct caller moving the same
        // unit twice without flushing), flush first so each unit lives in exactly one place.
        if !self.moved_mask.is_empty() && self.moved_mask[slot] {
            let unit_idx = self.entries[slot].unit_idx;
            self.flush_overlay(unit_slots);
            slot = unit_slots[unit_idx];
        }

        let moved_key = match axis {
            SweepAxis::X => x,
            SweepAxis::Y => y,
            SweepAxis::Z => z,
        };

        let shifts_left_too_far = slot > MAX_SAP_SHIFTS
            && moved_key
                .total_cmp(&self.entries[slot - MAX_SAP_SHIFTS - 1].axis_coord(axis))
                .is_lt();
        let shifts_right_too_far = slot + MAX_SAP_SHIFTS + 1 < len
            && self.entries[slot + MAX_SAP_SHIFTS + 1]
                .axis_coord(axis)
                .total_cmp(&moved_key)
                .is_lt();

        if shifts_left_too_far || shifts_right_too_far {
            if self.moved_mask.is_empty() {
                self.moved_mask.resize(len, false);
            }
            self.moved_mask[slot] = true;
            let orig = self.entries[slot];
            self.overlay.push(AliveUnitSnapshot {
                unit_idx: orig.unit_idx,
                id: orig.id,
                x,
                y,
                z,
            });
            self.expand_bounds(x, y, z);
            return;
        }

        self.entries[slot].x = x;
        self.entries[slot].y = y;
        self.entries[slot].z = z;
        self.expand_bounds(x, y, z);

        let has_mask = !self.moved_mask.is_empty();
        let moved = self.entries[slot];

        while slot > 0
            && moved_key
                .total_cmp(&self.entries[slot - 1].axis_coord(axis))
                .is_lt()
        {
            let prev = self.entries[slot - 1];
            self.entries[slot] = prev;
            if has_mask {
                self.moved_mask[slot] = self.moved_mask[slot - 1];
            }
            unit_slots[prev.unit_idx] = slot;
            slot -= 1;
            #[cfg(test)]
            {
                self.sap_shifts += 1;
            }
        }

        while slot + 1 < len
            && self.entries[slot + 1]
                .axis_coord(axis)
                .total_cmp(&moved_key)
                .is_lt()
        {
            let next = self.entries[slot + 1];
            self.entries[slot] = next;
            if has_mask {
                self.moved_mask[slot] = self.moved_mask[slot + 1];
            }
            unit_slots[next.unit_idx] = slot;
            slot += 1;
            #[cfg(test)]
            {
                self.sap_shifts += 1;
            }
        }

        self.entries[slot] = moved;
        if has_mask {
            self.moved_mask[slot] = false;
        }
        unit_slots[moved.unit_idx] = slot;
    }

    fn retain_alive(&mut self, units: &[BattleUnit]) {
        debug_assert!(self.overlay.is_empty());
        self.entries.retain(|e| units[e.unit_idx].alive);
        self.min_x = f32::INFINITY;
        self.max_x = f32::NEG_INFINITY;
        self.min_y = f32::INFINITY;
        self.max_y = f32::NEG_INFINITY;
        self.min_z = f32::INFINITY;
        self.max_z = f32::NEG_INFINITY;
        for entry in &self.entries {
            self.min_x = self.min_x.min(entry.x);
            self.max_x = self.max_x.max(entry.x);
            self.min_y = self.min_y.min(entry.y);
            self.max_y = self.max_y.max(entry.y);
            self.min_z = self.min_z.min(entry.z);
            self.max_z = self.max_z.max(entry.z);
        }
    }

    #[inline]
    fn within_aabb(&self, x: f32, y: f32, z: f32, pad: f32) -> bool {
        !self.entries.is_empty()
            && x + pad >= self.min_x
            && x - pad <= self.max_x
            && z + pad >= self.min_z
            && z - pad <= self.max_z
            && y + pad >= self.min_y
            && y - pad <= self.max_y
    }

    /// Outward bidirectional SAP nearest-enemy search preserving the exact deterministic
    /// tie-break (`dist < best_dist || (dist == best_dist && e.id < best_id)`).
    #[inline]
    fn find_nearest_enemy(&mut self, pos: Vec3, weapon_range_m: f64) -> Option<(usize, f32, u32)> {
        let range_pad = weapon_range_m as f32 + 1e-3;
        if !self.within_aabb(pos.x, pos.y, pos.z, range_pad) {
            return None;
        }
        if !pos.x.is_finite()
            || !pos.y.is_finite()
            || !pos.z.is_finite()
            || !range_pad.is_finite()
            || range_pad < 0.0
        {
            return None;
        }
        if self.overlay_dirty_from < self.overlay.len() {
            self.flush_dirty_overlay();
        }
        match self.axis {
            SweepAxis::X => self.find_nearest_along(pos, weapon_range_m, range_pad, |e| e.x, pos.x),
            SweepAxis::Y => self.find_nearest_along(pos, weapon_range_m, range_pad, |e| e.y, pos.y),
            SweepAxis::Z => self.find_nearest_along(pos, weapon_range_m, range_pad, |e| e.z, pos.z),
        }
    }

    #[inline(always)]
    fn find_nearest_along(
        &self,
        pos: Vec3,
        weapon_range_m: f64,
        range_pad: f32,
        coord: impl Fn(&AliveUnitSnapshot) -> f32 + Copy,
        pos_axis: f32,
    ) -> Option<(usize, f32, u32)> {
        let mut best_target: Option<(usize, f32, u32)> = None;
        let mut cutoff_sq = range_pad * range_pad;
        let mut max_da = range_pad;

        let mut sweep = |entries: &[AliveUnitSnapshot], skip_mask: Option<&[bool]>| {
            let len = entries.len();
            let mid = entries.partition_point(|e| coord(e).total_cmp(&pos_axis).is_lt());
            let mut left = mid;
            let mut right = mid;

            let visit = |idx: usize,
                         best_target: &mut Option<(usize, f32, u32)>,
                         cutoff_sq: &mut f32,
                         max_da: &mut f32| {
                if let Some(mask) = skip_mask
                    && mask[idx]
                {
                    return;
                }
                let e = &entries[idx];
                let dx = pos.x - e.x;
                if dx.abs() > range_pad {
                    return;
                }
                let dz = pos.z - e.z;
                if dz.abs() > range_pad {
                    return;
                }
                let dy = pos.y - e.y;
                if dy.abs() > range_pad {
                    return;
                }
                let d_sq = dx * dx + dy * dy + dz * dz;
                if d_sq > *cutoff_sq {
                    return;
                }
                let dist = d_sq.sqrt();
                if f64::from(dist) <= weapon_range_m {
                    let better = match *best_target {
                        None => true,
                        Some((_, best_dist, best_id)) => {
                            dist < best_dist || (dist == best_dist && e.id < best_id)
                        }
                    };
                    if better {
                        *best_target = Some((e.unit_idx, dist, e.id));
                        *cutoff_sq = d_sq + d_sq * 1e-5 + 1e-6;
                        *max_da = (cutoff_sq.sqrt() * (1.0 + 1e-5) + 1e-4).min(range_pad);
                    }
                }
            };

            loop {
                let left_da = if left > 0 {
                    let da = pos_axis - coord(&entries[left - 1]);
                    if da.is_finite() && da.abs() <= max_da {
                        Some(da.abs())
                    } else {
                        left = 0;
                        None
                    }
                } else {
                    None
                };

                let right_da = if right < len {
                    let da = coord(&entries[right]) - pos_axis;
                    if da.is_finite() && da.abs() <= max_da {
                        Some(da.abs())
                    } else {
                        right = len;
                        None
                    }
                } else {
                    None
                };

                match (left_da, right_da) {
                    (Some(ld), Some(rd)) => {
                        if ld <= rd {
                            left -= 1;
                            visit(left, &mut best_target, &mut cutoff_sq, &mut max_da);
                        } else {
                            let idx = right;
                            right += 1;
                            visit(idx, &mut best_target, &mut cutoff_sq, &mut max_da);
                        }
                    }
                    (Some(_), None) => {
                        left -= 1;
                        visit(left, &mut best_target, &mut cutoff_sq, &mut max_da);
                    }
                    (None, Some(_)) => {
                        let idx = right;
                        right += 1;
                        visit(idx, &mut best_target, &mut cutoff_sq, &mut max_da);
                    }
                    (None, None) => break,
                }
            }
        };

        let skip_mask = (!self.moved_mask.is_empty()).then_some(self.moved_mask.as_slice());
        sweep(&self.entries, skip_mask);

        let mut start = 0;
        for &end in &self.overlay_runs {
            sweep(&self.overlay[start..end], None);
            start = end;
        }

        best_target
    }

    #[inline]
    fn axis_slice(&self, center: Vec3, r_pad: f32) -> &[AliveUnitSnapshot] {
        debug_assert!(self.overlay.is_empty());
        if !r_pad.is_finite() || r_pad < 0.0 || !center.is_finite() {
            return &[];
        }
        let r_search = r_pad * (1.0 + 1e-5) + 1e-4;
        let (start, end) = match self.axis {
            SweepAxis::X => {
                let lo = center.x - r_search;
                let hi = center.x + r_search;
                (
                    self.entries.partition_point(|e| e.x.total_cmp(&lo).is_lt()),
                    self.entries.partition_point(|e| e.x.total_cmp(&hi).is_le()),
                )
            }
            SweepAxis::Y => {
                let lo = center.y - r_search;
                let hi = center.y + r_search;
                (
                    self.entries.partition_point(|e| e.y.total_cmp(&lo).is_lt()),
                    self.entries.partition_point(|e| e.y.total_cmp(&hi).is_le()),
                )
            }
            SweepAxis::Z => {
                let lo = center.z - r_search;
                let hi = center.z + r_search;
                (
                    self.entries.partition_point(|e| e.z.total_cmp(&lo).is_lt()),
                    self.entries.partition_point(|e| e.z.total_cmp(&hi).is_le()),
                )
            }
        };
        if start >= end {
            &[]
        } else {
            &self.entries[start..end]
        }
    }

    #[inline]
    fn any_in_radius(&self, center: Vec3, radius: f32) -> bool {
        if !radius.is_finite() || radius < 0.0 {
            return false;
        }
        let r_pad = radius + 1e-3;
        if !self.within_aabb(center.x, center.y, center.z, r_pad) {
            return false;
        }
        let r_pad_sq = r_pad * r_pad;
        for e in self.axis_slice(center, r_pad) {
            let dx = e.x - center.x;
            if dx.abs() > r_pad {
                continue;
            }
            let dz = e.z - center.z;
            if dz.abs() > r_pad {
                continue;
            }
            let dy = e.y - center.y;
            if dy.abs() > r_pad {
                continue;
            }
            let d_sq = dx * dx + dy * dy + dz * dz;
            if d_sq <= r_pad_sq && d_sq.sqrt() <= radius {
                return true;
            }
        }
        false
    }

    fn collect_in_radius(&self, center: Vec3, radius: f32, out: &mut Vec<usize>) {
        if !radius.is_finite() || radius < 0.0 {
            return;
        }
        let r_pad = radius + 1e-3;
        if !self.within_aabb(center.x, center.y, center.z, r_pad) {
            return;
        }
        let r_pad_sq = r_pad * r_pad;
        for e in self.axis_slice(center, r_pad) {
            let dx = e.x - center.x;
            if dx.abs() > r_pad {
                continue;
            }
            let dz = e.z - center.z;
            if dz.abs() > r_pad {
                continue;
            }
            let dy = e.y - center.y;
            if dy.abs() > r_pad {
                continue;
            }
            let d_sq = dx * dx + dy * dy + dz * dz;
            if d_sq <= r_pad_sq && d_sq.sqrt() <= radius {
                out.push(e.unit_idx);
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
struct BattleScratch {
    factions: [FactionScratch; 2],
    unit_slots: Vec<usize>,
    post_index: DenseIdIndex,
    vehicle_index: DenseIdIndex,
    pending_damage: Vec<(usize, usize, f64)>,
    capture_bonuses: Vec<usize>,
    helios_units: Vec<usize>,
    umbra_units: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
struct BattleScratchField(BattleScratch);

impl PartialEq for BattleScratchField {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Headless, deterministic 120 Hz large-battle Instant Action match simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InstantActionMatch {
    pub config: MatchConfig,
    pub tick: u64,
    pub rng: SimRng,
    pub reinforcements: ReinforcementPool,
    pub command_posts: Vec<CommandPost>,
    pub units: Vec<BattleUnit>,
    pub vehicles: Vec<VehicleUnit>,
    pub capital_ships: Vec<CapitalShip>,
    pub winner: Option<FactionId>,
    next_unit_id: u32,
    next_vehicle_id: u32,
    next_post_id: u32,
    #[serde(skip)]
    scratch: BattleScratchField,
}

impl InstantActionMatch {
    /// Creates an empty [`InstantActionMatch`] with the supplied [`MatchConfig`].
    #[must_use]
    pub fn new(config: MatchConfig) -> Self {
        let hz = config.hz.max(1);
        let mut normalized = config;
        normalized.hz = hz;
        let rng = SimRng::new(normalized.rng_seed);
        let reinforcements = ReinforcementPool::new(normalized.tickets_per_faction);
        Self {
            config: normalized,
            tick: 0,
            rng,
            reinforcements,
            command_posts: Vec::new(),
            units: Vec::new(),
            vehicles: Vec::new(),
            capital_ships: Vec::new(),
            winner: None,
            next_unit_id: 1,
            next_vehicle_id: 1,
            next_post_id: 1,
            scratch: BattleScratchField::default(),
        }
    }

    /// Fixed delta time per tick in seconds.
    #[must_use]
    pub fn dt_secs(&self) -> f64 {
        1.0 / f64::from(self.config.hz.max(1))
    }

    /// Registers a new [`CommandPost`] and returns its stable id.
    pub fn add_command_post(
        &mut self,
        name: impl Into<String>,
        position: Vec3,
        capture_radius: f32,
        owner: Option<FactionId>,
    ) -> u32 {
        let id = self.next_post_id;
        self.next_post_id = self.next_post_id.saturating_add(1);
        self.command_posts
            .push(CommandPost::new(id, name, position, capture_radius, owner));
        id
    }

    /// Spawns a new [`BattleUnit`] directly into the match and returns its stable id.
    pub fn spawn_unit(&mut self, faction: FactionId, class: UnitClass, position: Vec3) -> u32 {
        let id = self.next_unit_id;
        self.next_unit_id = self.next_unit_id.saturating_add(1);
        self.units
            .push(BattleUnit::new(id, faction, class, position));
        id
    }

    /// Spawns a new [`VehicleUnit`] and returns its stable id.
    pub fn spawn_vehicle(
        &mut self,
        kind: VehicleKind,
        faction: Option<FactionId>,
        position: Vec3,
        in_space_zone: bool,
    ) -> u32 {
        let id = self.next_vehicle_id;
        self.next_vehicle_id = self.next_vehicle_id.saturating_add(1);
        self.vehicles
            .push(VehicleUnit::new(id, kind, faction, position, in_space_zone));
        id
    }

    /// Adds a [`CapitalShip`] for orbital Space Assault / Hybrid theatres.
    pub fn add_capital_ship(&mut self, ship: CapitalShip) {
        self.capital_ships.push(ship);
    }

    /// Awards battle points to a unit (for captures, eliminations, or subsystem strikes).
    pub fn award_battle_points(
        &mut self,
        unit_id: u32,
        points: u32,
    ) -> Result<u32, LargeBattleError> {
        let unit = self
            .units
            .iter_mut()
            .find(|u| u.id == unit_id)
            .ok_or(LargeBattleError::UnknownUnit(unit_id))?;
        unit.battle_points = unit.battle_points.saturating_add(points);
        Ok(unit.battle_points)
    }

    /// Selects a new [`UnitClass`] for `unit_id`, enforcing point-unlock thresholds and active elite caps.
    pub fn select_unit_class(
        &mut self,
        unit_id: u32,
        new_class: UnitClass,
    ) -> Result<(), LargeBattleError> {
        let unit_idx = self
            .units
            .iter()
            .position(|u| u.id == unit_id)
            .ok_or(LargeBattleError::UnknownUnit(unit_id))?;

        let faction = self.units[unit_idx].faction;
        let current_class = self.units[unit_idx].class;
        if current_class == new_class {
            return Ok(());
        }

        let profile = new_class.profile();
        if self.units[unit_idx].battle_points < profile.unlock_points {
            return Err(LargeBattleError::InsufficientBattlePoints {
                unit_id,
                class: new_class,
                required: profile.unlock_points,
                available: self.units[unit_idx].battle_points,
            });
        }

        if let Some(cap) = profile.max_active_per_faction {
            let active_count = self
                .units
                .iter()
                .filter(|u| u.faction == faction && u.class == new_class && u.alive)
                .count();
            if active_count >= cap {
                return Err(LargeBattleError::ClassCapReached {
                    faction,
                    class: new_class,
                    cap,
                });
            }
        }

        let unit = &mut self.units[unit_idx];
        unit.battle_points -= profile.unlock_points;
        unit.class = new_class;
        unit.max_health = profile.max_health;
        if unit.alive {
            unit.health = profile.max_health;
        }
        Ok(())
    }

    /// Selects a deterministic spawn [`CommandPost`] id for `faction`, honoring `preferred_post_id`
    /// if owned by `faction`, and otherwise picking the lowest-id owned uncontested (or owned) post.
    #[must_use]
    pub fn select_spawn_post(
        &self,
        faction: FactionId,
        preferred_post_id: Option<u32>,
    ) -> Option<u32> {
        if let Some(pref) = preferred_post_id
            && self
                .command_posts
                .iter()
                .any(|cp| cp.id == pref && cp.owner == Some(faction))
        {
            return Some(pref);
        }

        // Prefer uncontested owned command posts first, then any owned command post, by lowest id.
        self.command_posts
            .iter()
            .filter(|cp| cp.owner == Some(faction) && !cp.is_contested)
            .min_by_key(|cp| cp.id)
            .or_else(|| {
                self.command_posts
                    .iter()
                    .filter(|cp| cp.owner == Some(faction))
                    .min_by_key(|cp| cp.id)
            })
            .map(|cp| cp.id)
    }

    /// Mounts `unit_id` into `vehicle_id` as pilot, validating proximity, occupancy, and faction.
    pub fn mount_vehicle(&mut self, unit_id: u32, vehicle_id: u32) -> Result<(), LargeBattleError> {
        let unit_idx = self
            .units
            .iter()
            .position(|u| u.id == unit_id)
            .ok_or(LargeBattleError::UnknownUnit(unit_id))?;
        let vehicle_idx = self
            .vehicles
            .iter()
            .position(|v| v.id == vehicle_id)
            .ok_or(LargeBattleError::UnknownVehicle(vehicle_id))?;

        let unit = &self.units[unit_idx];
        if !unit.alive {
            return Err(LargeBattleError::UnitNotAlive { unit_id });
        }
        if let Some(existing_vid) = unit.mounted_vehicle_id {
            return Err(LargeBattleError::UnitAlreadyMounted {
                unit_id,
                vehicle_id: existing_vid,
            });
        }

        let vehicle = &self.vehicles[vehicle_idx];
        if !vehicle.alive {
            return Err(LargeBattleError::VehicleDestroyed { vehicle_id });
        }
        if let Some(pilot_id) = vehicle.pilot_unit_id {
            return Err(LargeBattleError::VehicleOccupied {
                vehicle_id,
                pilot_id,
            });
        }
        if let Some(vf) = vehicle.faction
            && vf != unit.faction
        {
            return Err(LargeBattleError::OpposingFactionVehicle { vehicle_id });
        }

        let dist = unit.position.distance(vehicle.position);
        if dist > self.config.vehicle_mount_radius {
            return Err(LargeBattleError::OutOfMountRange {
                unit_id,
                vehicle_id,
            });
        }

        let faction = unit.faction;
        let vpos = vehicle.position;
        self.units[unit_idx].mounted_vehicle_id = Some(vehicle_id);
        self.units[unit_idx].position = vpos;
        self.vehicles[vehicle_idx].pilot_unit_id = Some(unit_id);
        self.vehicles[vehicle_idx].faction = Some(faction);
        Ok(())
    }

    /// Dismounts `unit_id` from its current vehicle, placing the unit safely beside it.
    pub fn dismount_vehicle(&mut self, unit_id: u32) -> Result<u32, LargeBattleError> {
        let unit_idx = self
            .units
            .iter()
            .position(|u| u.id == unit_id)
            .ok_or(LargeBattleError::UnknownUnit(unit_id))?;

        let vehicle_id = self.units[unit_idx]
            .mounted_vehicle_id
            .ok_or(LargeBattleError::UnitNotMounted { unit_id })?;

        let vehicle_idx = self
            .vehicles
            .iter()
            .position(|v| v.id == vehicle_id)
            .ok_or(LargeBattleError::UnknownVehicle(vehicle_id))?;

        let exit_pos = self.vehicles[vehicle_idx].position + Vec3::new(3.0, 0.0, 0.0);
        self.vehicles[vehicle_idx].pilot_unit_id = None;
        self.units[unit_idx].mounted_vehicle_id = None;
        self.units[unit_idx].position = exit_pos;
        Ok(vehicle_id)
    }

    /// Launches a space-capable vehicle (e.g., `StarInterceptor`, `AssaultBomber`) from hangar/ground
    /// into the orbital space-assault zone.
    pub fn transition_vehicle_to_space(&mut self, vehicle_id: u32) -> Result<(), LargeBattleError> {
        let vehicle_idx = self
            .vehicles
            .iter()
            .position(|v| v.id == vehicle_id)
            .ok_or(LargeBattleError::UnknownVehicle(vehicle_id))?;

        let kind = self.vehicles[vehicle_idx].kind;
        if !self.vehicles[vehicle_idx].alive {
            return Err(LargeBattleError::VehicleDestroyed { vehicle_id });
        }
        if !kind.spec().is_space_capable {
            return Err(LargeBattleError::NotSpaceCapable(kind));
        }

        self.vehicles[vehicle_idx].in_space_zone = true;
        self.vehicles[vehicle_idx].position.y = self.vehicles[vehicle_idx].position.y.max(250.0);
        let new_pos = self.vehicles[vehicle_idx].position;
        if let Some(pilot_id) = self.vehicles[vehicle_idx].pilot_unit_id
            && let Some(unit) = self.units.iter_mut().find(|u| u.id == pilot_id)
        {
            unit.position = new_pos;
        }
        Ok(())
    }

    /// Lands a space-capable vehicle inside a [`CapitalShip`]'s hangar bay for boarding/dismount.
    pub fn land_vehicle_in_hangar(
        &mut self,
        vehicle_id: u32,
        ship_faction: FactionId,
    ) -> Result<(), LargeBattleError> {
        let hangar_pos = self
            .capital_ships
            .iter()
            .find(|s| s.faction == ship_faction)
            .map(|s| s.hangar_position)
            .ok_or(LargeBattleError::UnknownCapitalShip(ship_faction))?;

        let vehicle_idx = self
            .vehicles
            .iter()
            .position(|v| v.id == vehicle_id)
            .ok_or(LargeBattleError::UnknownVehicle(vehicle_id))?;

        let kind = self.vehicles[vehicle_idx].kind;
        if !self.vehicles[vehicle_idx].alive {
            return Err(LargeBattleError::VehicleDestroyed { vehicle_id });
        }
        if !kind.spec().is_space_capable {
            return Err(LargeBattleError::NotSpaceCapable(kind));
        }

        self.vehicles[vehicle_idx].in_space_zone = false;
        self.vehicles[vehicle_idx].position = hangar_pos;
        if let Some(pilot_id) = self.vehicles[vehicle_idx].pilot_unit_id
            && let Some(unit) = self.units.iter_mut().find(|u| u.id == pilot_id)
        {
            unit.position = hangar_pos;
        }
        Ok(())
    }

    /// Resolves an attack by `attacker_unit_id` (on foot inside a boarded ship or piloting a craft)
    /// against a [`CapitalShip`]'s critical subsystem.
    pub fn attack_capital_subsystem(
        &mut self,
        attacker_unit_id: u32,
        target_ship_faction: FactionId,
        subsystem_kind: SubsystemKind,
        raw_damage: f64,
    ) -> Result<SubsystemHitOutcome, LargeBattleError> {
        let unit_idx = self
            .units
            .iter()
            .position(|u| u.id == attacker_unit_id)
            .ok_or(LargeBattleError::UnknownUnit(attacker_unit_id))?;
        if !self.units[unit_idx].alive {
            return Err(LargeBattleError::UnitNotAlive {
                unit_id: attacker_unit_id,
            });
        }

        let multiplier = match self.units[unit_idx].mounted_vehicle_id {
            Some(vid) => self
                .vehicles
                .iter()
                .find(|v| v.id == vid && v.alive)
                .map_or(1.0, |v| v.kind.spec().subsystem_damage_multiplier),
            None => self.units[unit_idx].class.profile().anti_vehicle_multiplier,
        };
        let is_exterior_strike = self.units[unit_idx].mounted_vehicle_id.is_some();

        let ship_idx = self
            .capital_ships
            .iter()
            .position(|s| s.faction == target_ship_faction)
            .ok_or(LargeBattleError::UnknownCapitalShip(target_ship_faction))?;

        if self.capital_ships[ship_idx]
            .subsystem(subsystem_kind)
            .destroyed
        {
            return Err(LargeBattleError::SubsystemAlreadyDestroyed(subsystem_kind));
        }

        let effective_damage = (raw_damage.max(0.0)) * multiplier;
        let shields_operational = !self.capital_ships[ship_idx]
            .subsystem(SubsystemKind::Shields)
            .destroyed;

        // Exterior strikes against non-Shield subsystems are partially absorbed while Shields live.
        let (shield_absorbed, hull_damage) = if is_exterior_strike
            && shields_operational
            && subsystem_kind != SubsystemKind::Shields
        {
            let absorb =
                (effective_damage * 0.65).min(self.capital_ships[ship_idx].shield_integrity);
            self.capital_ships[ship_idx].shield_integrity =
                (self.capital_ships[ship_idx].shield_integrity - absorb).max(0.0);
            (absorb, effective_damage - absorb)
        } else {
            (0.0, effective_damage)
        };

        let sub = &mut self.capital_ships[ship_idx].subsystems[subsystem_kind.index()];
        sub.hull = (sub.hull - hull_damage).max(0.0);
        let mut destroyed_now = false;
        let mut tickets_deducted = 0;
        let mut battle_points_awarded = 0;

        if sub.hull <= 0.0 {
            sub.destroyed = true;
            destroyed_now = true;
            let penalty = sub.ticket_penalty_on_destroy;
            let bp = sub.battle_point_reward;

            if subsystem_kind == SubsystemKind::Shields {
                self.capital_ships[ship_idx].shield_integrity = 0.0;
            }

            tickets_deducted = self
                .reinforcements
                .deduct_tickets(target_ship_faction, penalty);
            self.units[unit_idx].battle_points =
                self.units[unit_idx].battle_points.saturating_add(bp);
            battle_points_awarded = bp;

            // Destroying all 4 capital-ship subsystems or exhausting tickets wins immediately.
            if self.capital_ships[ship_idx].all_subsystems_destroyed()
                || self.reinforcements.is_exhausted(target_ship_faction)
            {
                self.winner = Some(target_ship_faction.opponent());
            }
        }

        Ok(SubsystemHitOutcome {
            subsystem: subsystem_kind,
            shield_absorbed,
            hull_damage,
            destroyed_now,
            tickets_deducted,
            battle_points_awarded,
        })
    }

    /// Returns the number of command posts currently owned by `faction`.
    #[must_use]
    pub fn owned_command_post_count(&self, faction: FactionId) -> usize {
        self.command_posts
            .iter()
            .filter(|cp| cp.owner == Some(faction))
            .count()
    }

    /// Advances the Instant Action match by one fixed deterministic tick.
    pub fn step_tick(&mut self) {
        if self.winner.is_some() {
            return;
        }
        self.tick = self.tick.saturating_add(1);
        let dt = self.dt_secs();

        self.scratch
            .0
            .post_index
            .rebuild(&self.command_posts, |cp| cp.id);
        self.scratch
            .0
            .vehicle_index
            .rebuild(&self.vehicles, |v| v.id);

        self.step_respawns();
        self.step_unit_movement_and_combat(dt);
        self.step_command_post_capture(dt);
        self.step_majority_ticket_bleed(dt);
        self.step_capital_ship_shields(dt);
        self.evaluate_victory();
    }

    /// Advances the Instant Action match by `ticks` fixed ticks.
    pub fn step_n(&mut self, ticks: u64) {
        for _ in 0..ticks {
            self.step_tick();
            if self.winner.is_some() {
                break;
            }
        }
    }

    fn step_respawns(&mut self) {
        let len = self.units.len();
        for idx in 0..len {
            if self.units[idx].alive {
                continue;
            }
            if self.units[idx].respawn_timer_ticks > 0 {
                self.units[idx].respawn_timer_ticks -= 1;
                continue;
            }

            let faction = self.units[idx].faction;
            let preferred = self.units[idx].preferred_spawn_post_id;
            let Some(post_id) = self.select_spawn_post(faction, preferred) else {
                continue;
            };
            if !self.reinforcements.spend_spawn_ticket(faction) {
                continue;
            }

            let spawn_pos = self
                .scratch
                .0
                .post_index
                .get(post_id)
                .map_or(Vec3::ZERO, |cp_idx| self.command_posts[cp_idx].position);

            let jitter_x = (self.rng.next_f64() - 0.5) as f32 * 2.0;
            let jitter_z = (self.rng.next_f64() - 0.5) as f32 * 2.0;
            let unit = &mut self.units[idx];
            unit.alive = true;
            unit.health = unit.max_health;
            unit.position = spawn_pos + Vec3::new(jitter_x, 0.0, jitter_z);
            unit.mounted_vehicle_id = None;
            unit.fire_cooldown_ticks = 0;
        }
    }

    fn step_unit_movement_and_combat(&mut self, dt: f64) {
        let unit_len = self.units.len();
        let scratch = &mut self.scratch.0;
        scratch.pending_damage.clear();
        scratch.factions[0].clear();
        scratch.factions[1].clear();
        scratch.unit_slots.clear();
        scratch.unit_slots.resize(unit_len, usize::MAX);

        for (idx, u) in self.units.iter().enumerate() {
            if u.alive {
                scratch.factions[u.faction.index()].push(
                    idx,
                    u.id,
                    u.position.x,
                    u.position.y,
                    u.position.z,
                );
            }
        }
        scratch.factions[0].sort_sap(&mut scratch.unit_slots);
        scratch.factions[1].sort_sap(&mut scratch.unit_slots);

        for i in 0..unit_len {
            let (fire_cd_cur, faction, pos, class, mounted_vid, target_post_id) = {
                let u = &mut self.units[i];
                if !u.alive {
                    continue;
                }
                if u.fire_cooldown_ticks > 0 {
                    u.fire_cooldown_ticks -= 1;
                }
                (
                    u.fire_cooldown_ticks,
                    u.faction,
                    u.position,
                    u.class,
                    u.mounted_vehicle_id,
                    u.target_post_id,
                )
            };

            let mut cur_pos = pos;
            if target_post_id.is_some() || fire_cd_cur == 0 {
                // Determine movement speed & weapon parameters (vehicle overrides infantry when mounted).
                let profile = class.profile();
                let (speed_mps, weapon_range_m, weapon_damage, fire_cd) = match mounted_vid {
                    Some(vid) => scratch
                        .vehicle_index
                        .get(vid)
                        .map(|v_idx| &self.vehicles[v_idx])
                        .filter(|v| v.alive)
                        .map_or(
                            (
                                profile.move_speed_mps,
                                profile.weapon_range_m,
                                profile.weapon_damage,
                                profile.fire_cooldown_ticks,
                            ),
                            |v| {
                                let spec = v.kind.spec();
                                (
                                    spec.speed_mps,
                                    spec.weapon_range_m,
                                    spec.weapon_damage,
                                    spec.fire_cooldown_ticks,
                                )
                            },
                        ),
                    None => (
                        profile.move_speed_mps,
                        profile.weapon_range_m,
                        profile.weapon_damage,
                        profile.fire_cooldown_ticks,
                    ),
                };

                // Move toward target command post if assigned.
                if let Some(target_post_id) = target_post_id
                    && let Some(cp_idx) = scratch.post_index.get(target_post_id)
                {
                    let cp_pos = self.command_posts[cp_idx].position;
                    let delta = cp_pos - pos;
                    let d_sq = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
                    if d_sq > 2.25 {
                        let dist = d_sq.sqrt();
                        if dist > 1.5 {
                            let step = (speed_mps * dt) as f32;
                            let move_vec = (delta * dist.recip()) * step.min(dist);
                            let new_pos = pos + move_vec;
                            cur_pos = new_pos;
                            self.units[i].position = new_pos;
                            if let Some(vid) = mounted_vid
                                && let Some(v_idx) = scratch.vehicle_index.get(vid)
                            {
                                self.vehicles[v_idx].position = new_pos;
                            }
                            let f_idx = faction.index();
                            let slot = scratch.unit_slots[i];
                            scratch.factions[f_idx].update_pos_sorted(
                                slot,
                                new_pos.x,
                                new_pos.y,
                                new_pos.z,
                                &mut scratch.unit_slots,
                            );
                        }
                    }
                }

                // Deterministic nearest-enemy acquisition & firing via sorted SAP scratch.
                if fire_cd_cur == 0 {
                    let opp = &mut scratch.factions[faction.opponent().index()];
                    if let Some((target_idx, _, _)) = opp.find_nearest_enemy(cur_pos, weapon_range_m)
                    {
                        // Deterministic +/-10% damage variance via SimRng.
                        let roll = 0.90 + self.rng.next_f64() * 0.20;
                        scratch
                            .pending_damage
                            .push((i, target_idx, weapon_damage * roll));
                        self.units[i].fire_cooldown_ticks = fire_cd;
                    }
                }
            }
        }

        // Apply queued damage in deterministic order.
        let respawn_delay = self.config.respawn_delay_ticks;
        let mut any_killed = false;
        for &(attacker_idx, target_idx, dmg) in &scratch.pending_damage {
            if !self.units[target_idx].alive {
                continue;
            }
            let target = &mut self.units[target_idx];
            target.health = (target.health - dmg).max(0.0);
            if target.health <= 0.0 {
                any_killed = true;
                let target_vid = target.mounted_vehicle_id.take();
                target.alive = false;
                target.respawn_timer_ticks = respawn_delay;
                if let Some(vid) = target_vid
                    && let Some(v_idx) = scratch.vehicle_index.get(vid)
                {
                    self.vehicles[v_idx].pilot_unit_id = None;
                }

                let attacker = &mut self.units[attacker_idx];
                let attacker_faction = attacker.faction;
                attacker.kills = attacker.kills.saturating_add(1);
                attacker.battle_points = attacker.battle_points.saturating_add(4);
                self.reinforcements.total_eliminations[attacker_faction.index()] =
                    self.reinforcements.total_eliminations[attacker_faction.index()]
                        .saturating_add(1);
            }
        }
        scratch.factions[0].flush_overlay(&mut scratch.unit_slots);
        scratch.factions[1].flush_overlay(&mut scratch.unit_slots);
        if any_killed {
            let units = &self.units;
            scratch.factions[0].retain_alive(units);
            scratch.factions[1].retain_alive(units);
        }
    }

    fn step_command_post_capture(&mut self, dt: f64) {
        let scratch = &mut self.scratch.0;
        scratch.capture_bonuses.clear();
        let factions = &scratch.factions;
        let helios_units = &mut scratch.helios_units;
        let umbra_units = &mut scratch.umbra_units;
        let capture_bonuses = &mut scratch.capture_bonuses;

        for cp in &mut self.command_posts {
            helios_units.clear();
            umbra_units.clear();

            factions[0].collect_in_radius(cp.position, cp.capture_radius, helios_units);
            if !helios_units.is_empty() {
                if factions[1].any_in_radius(cp.position, cp.capture_radius) {
                    cp.is_contested = true;
                    continue;
                }
            } else {
                factions[1].collect_in_radius(cp.position, cp.capture_radius, umbra_units);
            }
            cp.is_contested = false;

            let prev_owner = cp.owner;
            if !helios_units.is_empty() {
                let delta = (helios_units.len() as f64) * cp.capture_rate_per_unit_per_sec * dt;
                cp.capture_progress = (cp.capture_progress + delta).min(1.0);
                if cp.capture_progress >= 1.0 {
                    cp.owner = Some(FactionId::Helios);
                    if prev_owner != Some(FactionId::Helios) {
                        capture_bonuses.extend_from_slice(helios_units);
                    }
                } else if cp.capture_progress >= 0.0 && cp.owner == Some(FactionId::Umbra) {
                    cp.owner = None;
                }
            } else if !umbra_units.is_empty() {
                let delta = (umbra_units.len() as f64) * cp.capture_rate_per_unit_per_sec * dt;
                cp.capture_progress = (cp.capture_progress - delta).max(-1.0);
                if cp.capture_progress <= -1.0 {
                    cp.owner = Some(FactionId::Umbra);
                    if prev_owner != Some(FactionId::Umbra) {
                        capture_bonuses.extend_from_slice(umbra_units);
                    }
                } else if cp.capture_progress <= 0.0 && cp.owner == Some(FactionId::Helios) {
                    cp.owner = None;
                }
            }
        }

        for &unit_idx in &*capture_bonuses {
            self.units[unit_idx].battle_points =
                self.units[unit_idx].battle_points.saturating_add(6);
        }
    }

    fn step_majority_ticket_bleed(&mut self, dt: f64) {
        if self.command_posts.is_empty() {
            return;
        }
        let helios_posts = self.owned_command_post_count(FactionId::Helios);
        let umbra_posts = self.owned_command_post_count(FactionId::Umbra);

        if helios_posts > umbra_posts {
            let excess = (helios_posts - umbra_posts) as f64;
            let bleed = excess * self.config.bleed_tickets_per_sec_per_excess_post * dt;
            self.reinforcements.apply_bleed(FactionId::Umbra, bleed);
        } else if umbra_posts > helios_posts {
            let excess = (umbra_posts - helios_posts) as f64;
            let bleed = excess * self.config.bleed_tickets_per_sec_per_excess_post * dt;
            self.reinforcements.apply_bleed(FactionId::Helios, bleed);
        }
    }

    fn step_capital_ship_shields(&mut self, dt: f64) {
        const SHIELD_REGEN_PER_SEC: f64 = 12.0;
        for ship in &mut self.capital_ships {
            if !ship.subsystem(SubsystemKind::Shields).destroyed
                && ship.shield_integrity < ship.max_shield_integrity
            {
                ship.shield_integrity = (ship.shield_integrity + SHIELD_REGEN_PER_SEC * dt)
                    .min(ship.max_shield_integrity);
            }
        }
    }

    fn evaluate_victory(&mut self) {
        if self.winner.is_some() {
            return;
        }
        let helios_out = self.reinforcements.is_exhausted(FactionId::Helios);
        let umbra_out = self.reinforcements.is_exhausted(FactionId::Umbra);
        if helios_out && !umbra_out {
            self.winner = Some(FactionId::Umbra);
        } else if umbra_out && !helios_out {
            self.winner = Some(FactionId::Helios);
        } else if helios_out && umbra_out {
            // Deterministic tie-breaker: faction with more owned command posts wins, else Helios.
            let h = self.owned_command_post_count(FactionId::Helios);
            let u = self.owned_command_post_count(FactionId::Umbra);
            self.winner = Some(if u > h {
                FactionId::Umbra
            } else {
                FactionId::Helios
            });
        }
    }

    /// Computes a canonical FNV-1a 64-bit digest of the entire match state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u64(self.tick);
        h.write_u32(self.config.hz);
        h.write_u8(self.config.theatre.tag());
        h.write_u64(self.rng.state());
        h.write_u8(self.winner.map_or(0, FactionId::tag));

        for idx in 0..2 {
            h.write_u32(self.reinforcements.tickets[idx]);
            h.write_u32(self.reinforcements.initial_tickets[idx]);
            h.write_f64(self.reinforcements.bleed_accumulator[idx]);
            h.write_u32(self.reinforcements.total_spawns[idx]);
            h.write_u32(self.reinforcements.total_eliminations[idx]);
        }

        h.write_u32(self.command_posts.len() as u32);
        for cp in &self.command_posts {
            h.write_u32(cp.id);
            h.write_f32(cp.position.x);
            h.write_f32(cp.position.y);
            h.write_f32(cp.position.z);
            h.write_f32(cp.capture_radius);
            h.write_u8(cp.owner.map_or(0, FactionId::tag));
            h.write_f64(cp.capture_progress);
            h.write_bool(cp.is_contested);
        }

        h.write_u32(self.units.len() as u32);
        for u in &self.units {
            h.write_u32(u.id);
            h.write_u8(u.faction.tag());
            h.write_u8(u.class.tag());
            h.write_f32(u.position.x);
            h.write_f32(u.position.y);
            h.write_f32(u.position.z);
            h.write_f64(u.health);
            h.write_f64(u.max_health);
            h.write_bool(u.alive);
            h.write_u32(u.respawn_timer_ticks);
            h.write_u32(u.fire_cooldown_ticks);
            h.write_u32(u.battle_points);
            h.write_u32(u.mounted_vehicle_id.unwrap_or(0));
            h.write_u32(u.kills);
        }

        h.write_u32(self.vehicles.len() as u32);
        for v in &self.vehicles {
            h.write_u32(v.id);
            h.write_u8(v.kind.tag());
            h.write_u8(v.faction.map_or(0, FactionId::tag));
            h.write_f32(v.position.x);
            h.write_f32(v.position.y);
            h.write_f32(v.position.z);
            h.write_f64(v.hull);
            h.write_f64(v.shield);
            h.write_u32(v.pilot_unit_id.unwrap_or(0));
            h.write_bool(v.alive);
            h.write_bool(v.in_space_zone);
        }

        h.write_u32(self.capital_ships.len() as u32);
        for ship in &self.capital_ships {
            h.write_u8(ship.faction.tag());
            h.write_f64(ship.shield_integrity);
            for sub in &ship.subsystems {
                h.write_u8(sub.kind.tag());
                h.write_f64(sub.hull);
                h.write_bool(sub.destroyed);
            }
        }

        h.finish()
    }
}

// ============================================================================
// Strategic Campaign Layer — Sector Conquest
// ============================================================================

/// Single-battle planetary bonus purchasable with Sector Conquest credits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConquestBonus {
    /// Reinforces the faction with +30 extra starting tickets.
    Garrison,
    /// Boosts all faction unit max health by +20%.
    EnhancedArmor,
    /// Damages opposing starting vehicles by 30% and trims 15 opposing tickets.
    Sabotage,
}

impl ConquestBonus {
    /// Credit cost to purchase this bonus for the next battle.
    #[must_use]
    pub const fn cost(self) -> u32 {
        match self {
            Self::Garrison => 600,
            Self::EnhancedArmor => 800,
            Self::Sabotage => 700,
        }
    }

    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Garrison => 1,
            Self::EnhancedArmor => 2,
            Self::Sabotage => 3,
        }
    }
}

/// Star-map node in [`SectorConquestCampaign`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectorNode {
    pub id: u32,
    pub name: String,
    pub owner: Option<FactionId>,
    pub neighbors: Vec<u32>,
    pub credit_yield: u32,
    pub theatre: BattleTheatre,
}

/// Mobile strategic fleet token on the Sector Conquest star map.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetToken {
    pub id: u32,
    pub faction: FactionId,
    pub sector_id: u32,
    pub has_moved_this_turn: bool,
    pub strength: u32,
}

/// Queued tactical engagement awaiting Instant Action resolution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingBattle {
    pub sector_id: u32,
    pub attacker: FactionId,
    pub defender: Option<FactionId>,
    pub theatre: BattleTheatre,
    pub is_fleet_clash: bool,
    pub active_bonuses: [Option<ConquestBonus>; 2],
}

/// Result of moving a [`FleetToken`] on the star map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FleetMoveOutcome {
    /// Fleet relocated to an already-friendly sector with no opposition.
    MovedFriendly { sector_id: u32 },
    /// Fleet encountered an enemy fleet in orbit, queueing a Space Assault battle.
    FleetClashQueued { sector_id: u32 },
    /// Fleet entered a neutral or enemy sector, queueing a planetary invasion battle.
    InvasionQueued { sector_id: u32 },
}

/// Summary of post-battle strategic state changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BattleResolution {
    pub sector_id: u32,
    pub winner: FactionId,
    pub territory_flipped: bool,
    pub defeated_fleet_id: Option<u32>,
    pub winner_credit_reward: u32,
}

/// Turn-based star-map strategic campaign layer handing off into [`InstantActionMatch`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectorConquestCampaign {
    pub turn: u32,
    pub active_faction: FactionId,
    pub credits: [u32; 2],
    pub sectors: Vec<SectorNode>,
    pub fleets: Vec<FleetToken>,
    pub queued_bonuses: [Option<ConquestBonus>; 2],
    pub pending_battle: Option<PendingBattle>,
    pub campaign_winner: Option<FactionId>,
    next_fleet_id: u32,
}

impl SectorConquestCampaign {
    /// Credit cost to commission an additional fleet token at an owned sector.
    pub const FLEET_BUILD_COST: u32 = 1000;
    /// Base per-turn strategic stipend regardless of sector count.
    pub const BASE_TURN_STIPEND: u32 = 250;

    /// Constructs the default 6-sector Foreplay star map with starting fleets and credits.
    #[must_use]
    pub fn new_default_star_map() -> Self {
        let sectors = vec![
            SectorNode {
                id: 1,
                name: "Helios Prime".into(),
                owner: Some(FactionId::Helios),
                neighbors: vec![2, 3],
                credit_yield: 450,
                theatre: BattleTheatre::GroundConquest,
            },
            SectorNode {
                id: 2,
                name: "Kestrel Belt".into(),
                owner: None,
                neighbors: vec![1, 3, 4],
                credit_yield: 350,
                theatre: BattleTheatre::HybridGroundSpace,
            },
            SectorNode {
                id: 3,
                name: "Aether Spire".into(),
                owner: Some(FactionId::Helios),
                neighbors: vec![1, 2, 5],
                credit_yield: 400,
                theatre: BattleTheatre::GroundConquest,
            },
            SectorNode {
                id: 4,
                name: "Driftway Relay".into(),
                owner: Some(FactionId::Umbra),
                neighbors: vec![2, 5, 6],
                credit_yield: 400,
                theatre: BattleTheatre::GroundConquest,
            },
            SectorNode {
                id: 5,
                name: "Cinder Forge".into(),
                owner: None,
                neighbors: vec![3, 4, 6],
                credit_yield: 500,
                theatre: BattleTheatre::HybridGroundSpace,
            },
            SectorNode {
                id: 6,
                name: "Umbra Citadel".into(),
                owner: Some(FactionId::Umbra),
                neighbors: vec![4, 5],
                credit_yield: 450,
                theatre: BattleTheatre::GroundConquest,
            },
        ];

        let fleets = vec![
            FleetToken {
                id: 1,
                faction: FactionId::Helios,
                sector_id: 1,
                has_moved_this_turn: false,
                strength: 100,
            },
            FleetToken {
                id: 2,
                faction: FactionId::Umbra,
                sector_id: 6,
                has_moved_this_turn: false,
                strength: 100,
            },
        ];

        Self {
            turn: 1,
            active_faction: FactionId::Helios,
            credits: [1200, 1200],
            sectors,
            fleets,
            queued_bonuses: [None, None],
            pending_battle: None,
            campaign_winner: None,
            next_fleet_id: 3,
        }
    }

    /// Purchases a [`ConquestBonus`] for `faction`'s next tactical battle.
    pub fn purchase_bonus(
        &mut self,
        faction: FactionId,
        bonus: ConquestBonus,
    ) -> Result<(), LargeBattleError> {
        if let Some(winner) = self.campaign_winner {
            return Err(LargeBattleError::CampaignFinished(winner));
        }
        let idx = faction.index();
        let cost = bonus.cost();
        if self.credits[idx] < cost {
            return Err(LargeBattleError::InsufficientCredits {
                required: cost,
                available: self.credits[idx],
            });
        }
        self.credits[idx] -= cost;
        self.queued_bonuses[idx] = Some(bonus);
        Ok(())
    }

    /// Commissions a new [`FleetToken`] at an owned sector.
    pub fn build_fleet(
        &mut self,
        faction: FactionId,
        sector_id: u32,
    ) -> Result<u32, LargeBattleError> {
        if let Some(winner) = self.campaign_winner {
            return Err(LargeBattleError::CampaignFinished(winner));
        }
        if faction != self.active_faction {
            return Err(LargeBattleError::NotActiveFaction {
                active: self.active_faction,
                requested: faction,
            });
        }
        let sector = self
            .sectors
            .iter()
            .find(|s| s.id == sector_id)
            .ok_or(LargeBattleError::UnknownSector(sector_id))?;
        if sector.owner != Some(faction) {
            return Err(LargeBattleError::SectorNotOwned { sector_id, faction });
        }

        let idx = faction.index();
        if self.credits[idx] < Self::FLEET_BUILD_COST {
            return Err(LargeBattleError::InsufficientCredits {
                required: Self::FLEET_BUILD_COST,
                available: self.credits[idx],
            });
        }
        self.credits[idx] -= Self::FLEET_BUILD_COST;

        let id = self.next_fleet_id;
        self.next_fleet_id = self.next_fleet_id.saturating_add(1);
        self.fleets.push(FleetToken {
            id,
            faction,
            sector_id,
            has_moved_this_turn: true,
            strength: 100,
        });
        Ok(id)
    }

    /// Moves a fleet token to an adjacent sector, queueing a fleet clash or planetary invasion if contested.
    pub fn move_fleet(
        &mut self,
        fleet_id: u32,
        target_sector_id: u32,
    ) -> Result<FleetMoveOutcome, LargeBattleError> {
        if let Some(winner) = self.campaign_winner {
            return Err(LargeBattleError::CampaignFinished(winner));
        }
        if let Some(ref pending) = self.pending_battle {
            return Err(LargeBattleError::BattlePending(pending.sector_id));
        }

        let fleet_idx = self
            .fleets
            .iter()
            .position(|f| f.id == fleet_id)
            .ok_or(LargeBattleError::UnknownFleet(fleet_id))?;

        let faction = self.fleets[fleet_idx].faction;
        if faction != self.active_faction {
            return Err(LargeBattleError::NotActiveFaction {
                active: self.active_faction,
                requested: faction,
            });
        }
        if self.fleets[fleet_idx].has_moved_this_turn {
            return Err(LargeBattleError::FleetAlreadyMoved(fleet_id));
        }

        let current_sector_id = self.fleets[fleet_idx].sector_id;
        let current_sector = self
            .sectors
            .iter()
            .find(|s| s.id == current_sector_id)
            .ok_or(LargeBattleError::UnknownSector(current_sector_id))?;
        if !current_sector.neighbors.contains(&target_sector_id) {
            return Err(LargeBattleError::SectorsNotAdjacent {
                from: current_sector_id,
                to: target_sector_id,
            });
        }

        let target_sector = self
            .sectors
            .iter()
            .find(|s| s.id == target_sector_id)
            .ok_or(LargeBattleError::UnknownSector(target_sector_id))?;
        let target_owner = target_sector.owner;
        let target_theatre = target_sector.theatre;

        self.fleets[fleet_idx].sector_id = target_sector_id;
        self.fleets[fleet_idx].has_moved_this_turn = true;

        let enemy_fleet_present = self
            .fleets
            .iter()
            .any(|f| f.sector_id == target_sector_id && f.faction == faction.opponent());

        if enemy_fleet_present {
            self.pending_battle = Some(PendingBattle {
                sector_id: target_sector_id,
                attacker: faction,
                defender: Some(faction.opponent()),
                theatre: BattleTheatre::SpaceAssault,
                is_fleet_clash: true,
                active_bonuses: self.queued_bonuses,
            });
            return Ok(FleetMoveOutcome::FleetClashQueued {
                sector_id: target_sector_id,
            });
        }

        if target_owner != Some(faction) {
            self.pending_battle = Some(PendingBattle {
                sector_id: target_sector_id,
                attacker: faction,
                defender: target_owner,
                theatre: target_theatre,
                is_fleet_clash: false,
                active_bonuses: self.queued_bonuses,
            });
            return Ok(FleetMoveOutcome::InvasionQueued {
                sector_id: target_sector_id,
            });
        }

        Ok(FleetMoveOutcome::MovedFriendly {
            sector_id: target_sector_id,
        })
    }

    /// Hands off the currently queued [`PendingBattle`] into a deterministic [`InstantActionMatch`],
    /// applying active [`ConquestBonus`] modifiers to reinforcements, unit armor, and vehicles.
    pub fn launch_instant_action(&self, seed: u64) -> Result<InstantActionMatch, LargeBattleError> {
        let pending = self
            .pending_battle
            .as_ref()
            .ok_or(LargeBattleError::NoPendingBattle)?;

        let mut match_sim = InstantActionMatch::new(MatchConfig {
            rng_seed: seed,
            theatre: pending.theatre,
            ..MatchConfig::default()
        });

        // Standard 3-post ground layout for GroundConquest / HybridGroundSpace.
        if pending.theatre != BattleTheatre::SpaceAssault {
            let p1 = match_sim.add_command_post(
                "Northern Relay",
                Vec3::new(-60.0, 0.0, 0.0),
                12.0,
                Some(FactionId::Helios),
            );
            let p2 =
                match_sim.add_command_post("Central Spire", Vec3::new(0.0, 0.0, 0.0), 12.0, None);
            let p3 = match_sim.add_command_post(
                "Southern Bastion",
                Vec3::new(60.0, 0.0, 0.0),
                12.0,
                Some(FactionId::Umbra),
            );

            // Spawn starter squads targeting the central post.
            for idx in 0..4 {
                let offset = (idx as f32) * 2.5;
                let h_id = match_sim.spawn_unit(
                    FactionId::Helios,
                    UnitClass::Vanguard,
                    Vec3::new(-55.0 + offset, 0.0, offset),
                );
                if let Some(u) = match_sim.units.iter_mut().find(|u| u.id == h_id) {
                    u.preferred_spawn_post_id = Some(p1);
                    u.target_post_id = Some(p2);
                }
                let u_id = match_sim.spawn_unit(
                    FactionId::Umbra,
                    UnitClass::Vanguard,
                    Vec3::new(55.0 - offset, 0.0, -offset),
                );
                if let Some(u) = match_sim.units.iter_mut().find(|u| u.id == u_id) {
                    u.preferred_spawn_post_id = Some(p3);
                    u.target_post_id = Some(p2);
                }
            }

            match_sim.spawn_vehicle(
                VehicleKind::HoverTank,
                Some(FactionId::Helios),
                Vec3::new(-48.0, 0.0, 8.0),
                false,
            );
            match_sim.spawn_vehicle(
                VehicleKind::HoverTank,
                Some(FactionId::Umbra),
                Vec3::new(48.0, 0.0, -8.0),
                false,
            );
        }

        // Orbital capital ships & starfighters for SpaceAssault / HybridGroundSpace.
        if pending.theatre != BattleTheatre::GroundConquest {
            match_sim.add_capital_ship(CapitalShip::standard(
                FactionId::Helios,
                "HSV Dawnbreaker",
                Vec3::new(-200.0, 300.0, 0.0),
            ));
            match_sim.add_capital_ship(CapitalShip::standard(
                FactionId::Umbra,
                "UDV Nightfall",
                Vec3::new(200.0, 300.0, 0.0),
            ));
            match_sim.spawn_vehicle(
                VehicleKind::StarInterceptor,
                Some(FactionId::Helios),
                Vec3::new(-180.0, 285.0, 25.0),
                true,
            );
            match_sim.spawn_vehicle(
                VehicleKind::AssaultBomber,
                Some(FactionId::Helios),
                Vec3::new(-175.0, 285.0, 15.0),
                true,
            );
            match_sim.spawn_vehicle(
                VehicleKind::StarInterceptor,
                Some(FactionId::Umbra),
                Vec3::new(180.0, 285.0, 25.0),
                true,
            );
            match_sim.spawn_vehicle(
                VehicleKind::AssaultBomber,
                Some(FactionId::Umbra),
                Vec3::new(175.0, 285.0, 15.0),
                true,
            );
            if pending.theatre == BattleTheatre::SpaceAssault {
                match_sim.spawn_unit(
                    FactionId::Helios,
                    UnitClass::FieldEngineer,
                    Vec3::new(-180.0, 285.0, 25.0),
                );
                match_sim.spawn_unit(
                    FactionId::Umbra,
                    UnitClass::FieldEngineer,
                    Vec3::new(180.0, 285.0, 25.0),
                );
            }
        }

        // Apply planetary ConquestBonuses.
        for faction in FactionId::ALL {
            if let Some(bonus) = pending.active_bonuses[faction.index()] {
                match bonus {
                    ConquestBonus::Garrison => {
                        match_sim.reinforcements.add_tickets(faction, 30);
                    }
                    ConquestBonus::EnhancedArmor => {
                        for u in &mut match_sim.units {
                            if u.faction == faction {
                                u.max_health *= 1.20;
                                u.health = u.max_health;
                            }
                        }
                    }
                    ConquestBonus::Sabotage => {
                        let enemy = faction.opponent();
                        match_sim.reinforcements.deduct_tickets(enemy, 15);
                        for v in &mut match_sim.vehicles {
                            if v.faction == Some(enemy) {
                                v.hull *= 0.70;
                            }
                        }
                    }
                }
            }
        }

        Ok(match_sim)
    }

    /// Resolves the queued [`PendingBattle`] using the tactical winner, updating fleet survival,
    /// sector ownership, credit rewards, and campaign victory status.
    pub fn resolve_battle(
        &mut self,
        battle_winner: FactionId,
    ) -> Result<BattleResolution, LargeBattleError> {
        let pending = self
            .pending_battle
            .take()
            .ok_or(LargeBattleError::NoPendingBattle)?;

        // Consume active bonuses that were committed to this engagement.
        self.queued_bonuses = [None, None];

        let loser = battle_winner.opponent();
        let mut defeated_fleet_id = None;

        if pending.is_fleet_clash {
            if let Some(pos) = self
                .fleets
                .iter()
                .position(|f| f.sector_id == pending.sector_id && f.faction == loser)
            {
                defeated_fleet_id = Some(self.fleets[pos].id);
                self.fleets.remove(pos);
            }
        } else if battle_winner != pending.attacker {
            // Failed invasion destroys the attacking fleet token.
            if let Some(pos) = self
                .fleets
                .iter()
                .position(|f| f.sector_id == pending.sector_id && f.faction == pending.attacker)
            {
                defeated_fleet_id = Some(self.fleets[pos].id);
                self.fleets.remove(pos);
            }
        }

        let mut territory_flipped = false;
        if !pending.is_fleet_clash
            && let Some(sector) = self.sectors.iter_mut().find(|s| s.id == pending.sector_id)
            && sector.owner != Some(battle_winner)
        {
            sector.owner = Some(battle_winner);
            territory_flipped = true;
        }

        let winner_credit_reward = if pending.is_fleet_clash { 500 } else { 400 };
        self.credits[battle_winner.index()] =
            self.credits[battle_winner.index()].saturating_add(winner_credit_reward);

        if self.sectors.iter().all(|s| s.owner == Some(battle_winner)) {
            self.campaign_winner = Some(battle_winner);
        }

        Ok(BattleResolution {
            sector_id: pending.sector_id,
            winner: battle_winner,
            territory_flipped,
            defeated_fleet_id,
            winner_credit_reward,
        })
    }

    /// Ends the current faction's strategic turn, collects sector credit income, and passes
    /// initiative to the opposing faction.
    pub fn end_turn(&mut self) -> Result<u32, LargeBattleError> {
        if let Some(winner) = self.campaign_winner {
            return Err(LargeBattleError::CampaignFinished(winner));
        }
        if let Some(ref pending) = self.pending_battle {
            return Err(LargeBattleError::BattlePending(pending.sector_id));
        }

        let faction = self.active_faction;
        let sector_income: u32 = self
            .sectors
            .iter()
            .filter(|s| s.owner == Some(faction))
            .map(|s| s.credit_yield)
            .sum();
        let total_income = Self::BASE_TURN_STIPEND.saturating_add(sector_income);
        self.credits[faction.index()] = self.credits[faction.index()].saturating_add(total_income);

        self.active_faction = faction.opponent();
        self.turn = self.turn.saturating_add(1);
        for fleet in &mut self.fleets {
            if fleet.faction == self.active_faction {
                fleet.has_moved_this_turn = false;
            }
        }

        Ok(total_income)
    }

    /// Computes a canonical FNV-1a 64-bit digest of the entire Sector Conquest campaign state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u32(self.turn);
        h.write_u8(self.active_faction.tag());
        h.write_u32(self.credits[0]);
        h.write_u32(self.credits[1]);
        h.write_u8(self.campaign_winner.map_or(0, FactionId::tag));
        h.write_u8(self.queued_bonuses[0].map_or(0, ConquestBonus::tag));
        h.write_u8(self.queued_bonuses[1].map_or(0, ConquestBonus::tag));

        h.write_u32(self.sectors.len() as u32);
        for s in &self.sectors {
            h.write_u32(s.id);
            h.write_u8(s.owner.map_or(0, FactionId::tag));
            h.write_u32(s.credit_yield);
            h.write_u8(s.theatre.tag());
        }

        h.write_u32(self.fleets.len() as u32);
        for f in &self.fleets {
            h.write_u32(f.id);
            h.write_u8(f.faction.tag());
            h.write_u32(f.sector_id);
            h.write_bool(f.has_moved_this_turn);
            h.write_u32(f.strength);
        }

        if let Some(ref p) = self.pending_battle {
            h.write_bool(true);
            h.write_u32(p.sector_id);
            h.write_u8(p.attacker.tag());
            h.write_u8(p.defender.map_or(0, FactionId::tag));
            h.write_u8(p.theatre.tag());
            h.write_bool(p.is_fleet_clash);
        } else {
            h.write_bool(false);
        }

        h.finish()
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn command_post_capture_contention_and_majority_ticket_bleed() {
        let mut m = InstantActionMatch::new(MatchConfig {
            tickets_per_faction: 100,
            bleed_tickets_per_sec_per_excess_post: 2.0,
            ..MatchConfig::default()
        });

        let cp_alpha = m.add_command_post(
            "Alpha Relay",
            Vec3::new(0.0, 0.0, 0.0),
            10.0,
            Some(FactionId::Helios),
        );
        let cp_beta = m.add_command_post("Beta Spire", Vec3::new(40.0, 0.0, 0.0), 10.0, None);
        let _cp_gamma = m.add_command_post(
            "Gamma Outpost",
            Vec3::new(80.0, 0.0, 0.0),
            10.0,
            Some(FactionId::Umbra),
        );

        // Place one Helios and one Umbra unit inside Beta Spire (outside weapon range of each other
        // isn't needed if we keep them inside radius; to isolate capture contention cleanly, test
        // a short burst before lethal damage resolves).
        let h_id = m.spawn_unit(
            FactionId::Helios,
            UnitClass::HeavyOrdnance,
            Vec3::new(36.0, 0.0, 0.0),
        );
        let u_id = m.spawn_unit(
            FactionId::Umbra,
            UnitClass::HeavyOrdnance,
            Vec3::new(44.0, 0.0, 0.0),
        );

        // Step 10 ticks while both are alive inside Beta Spire -> must be contested & progress == 0.0.
        m.step_n(10);
        let beta = m.command_posts.iter().find(|c| c.id == cp_beta).unwrap();
        assert!(beta.is_contested);
        assert_eq!(beta.capture_progress, 0.0);
        assert_eq!(beta.owner, None);

        // Move Umbra unit out of radius so Helios captures Beta Spire uncontested.
        m.units.iter_mut().find(|u| u.id == u_id).unwrap().position = Vec3::new(200.0, 0.0, 0.0);
        // 1 unit * 0.20/sec => 5.0 seconds = 600 ticks to reach +1.0.
        m.step_n(600);

        let beta = m.command_posts.iter().find(|c| c.id == cp_beta).unwrap();
        assert!(!beta.is_contested);
        assert_eq!(beta.owner, Some(FactionId::Helios));
        assert_eq!(m.owned_command_post_count(FactionId::Helios), 2);
        assert_eq!(m.owned_command_post_count(FactionId::Umbra), 1);

        // Capturing unit should have received capture battle points.
        let h_unit = m.units.iter().find(|u| u.id == h_id).unwrap();
        assert!(h_unit.battle_points >= 6);

        // Spawn selection honors preferred owned post and falls back cleanly.
        assert_eq!(
            m.select_spawn_post(FactionId::Helios, Some(cp_beta)),
            Some(cp_beta)
        );
        assert_eq!(
            m.select_spawn_post(FactionId::Helios, Some(999)),
            Some(cp_alpha)
        );

        // Now step 3 seconds (360 ticks): Helios holds 2 vs 1 (excess 1 * 2.0 tickets/sec = 6 tickets bled).
        let umbra_before = m.reinforcements.tickets(FactionId::Umbra);
        let helios_before = m.reinforcements.tickets(FactionId::Helios);
        m.step_n(360);
        assert_eq!(m.reinforcements.tickets(FactionId::Helios), helios_before);
        assert_eq!(m.reinforcements.tickets(FactionId::Umbra), umbra_before - 6);
    }

    #[test]
    fn elite_class_point_unlock_and_commander_cap() {
        let mut m = InstantActionMatch::new(MatchConfig::default());
        let u1 = m.spawn_unit(FactionId::Helios, UnitClass::Vanguard, Vec3::ZERO);
        let u2 = m.spawn_unit(
            FactionId::Helios,
            UnitClass::Vanguard,
            Vec3::new(5.0, 0.0, 0.0),
        );

        // JumpTrooper requires 12 points; CommanderHero requires 24 points.
        let err = m.select_unit_class(u1, UnitClass::JumpTrooper).unwrap_err();
        assert_eq!(
            err,
            LargeBattleError::InsufficientBattlePoints {
                unit_id: u1,
                class: UnitClass::JumpTrooper,
                required: 12,
                available: 0,
            }
        );

        // Award points and unlock JumpTrooper on u1.
        m.award_battle_points(u1, 15).unwrap();
        m.select_unit_class(u1, UnitClass::JumpTrooper).unwrap();
        let unit1 = m.units.iter().find(|u| u.id == u1).unwrap();
        assert_eq!(unit1.class, UnitClass::JumpTrooper);
        assert_eq!(unit1.battle_points, 3);
        assert_eq!(
            unit1.max_health,
            UnitClass::JumpTrooper.profile().max_health
        );

        // Award enough points for CommanderHero on both u1 and u2.
        m.award_battle_points(u1, 25).unwrap();
        m.award_battle_points(u2, 30).unwrap();
        m.select_unit_class(u1, UnitClass::CommanderHero).unwrap();

        // Second CommanderHero on the same faction must be rejected by active cap (1).
        let cap_err = m
            .select_unit_class(u2, UnitClass::CommanderHero)
            .unwrap_err();
        assert_eq!(
            cap_err,
            LargeBattleError::ClassCapReached {
                faction: FactionId::Helios,
                class: UnitClass::CommanderHero,
                cap: 1,
            }
        );
    }

    #[test]
    fn vehicle_mount_dismount_and_capital_ship_subsystem_assault() {
        let mut m = InstantActionMatch::new(MatchConfig {
            theatre: BattleTheatre::SpaceAssault,
            tickets_per_faction: 200,
            ..MatchConfig::default()
        });

        m.add_capital_ship(CapitalShip::standard(
            FactionId::Helios,
            "HSV Dawnbreaker",
            Vec3::new(-200.0, 300.0, 0.0),
        ));
        m.add_capital_ship(CapitalShip::standard(
            FactionId::Umbra,
            "UDV Nightfall",
            Vec3::new(200.0, 300.0, 0.0),
        ));

        let pilot = m.spawn_unit(
            FactionId::Helios,
            UnitClass::FieldEngineer,
            Vec3::new(-195.0, 285.0, 25.0),
        );
        let tank = m.spawn_vehicle(
            VehicleKind::HoverTank,
            Some(FactionId::Helios),
            Vec3::new(-194.0, 285.0, 25.0),
            false,
        );
        let bomber = m.spawn_vehicle(
            VehicleKind::AssaultBomber,
            Some(FactionId::Helios),
            Vec3::new(-191.0, 285.0, 25.0),
            false,
        );

        // Ground vehicle mount/dismount + space-capability rejection.
        m.mount_vehicle(pilot, tank).unwrap();
        assert_eq!(
            m.transition_vehicle_to_space(tank).unwrap_err(),
            LargeBattleError::NotSpaceCapable(VehicleKind::HoverTank)
        );
        assert_eq!(m.dismount_vehicle(pilot).unwrap(), tank);

        // Mount AssaultBomber and launch into orbital space-assault zone.
        m.mount_vehicle(pilot, bomber).unwrap();
        m.transition_vehicle_to_space(bomber).unwrap();
        assert!(
            m.vehicles
                .iter()
                .find(|v| v.id == bomber)
                .unwrap()
                .in_space_zone
        );

        // Strike Umbra Engines while Shields are up -> shields absorb 65% of damage.
        let hit_shielded = m
            .attack_capital_subsystem(pilot, FactionId::Umbra, SubsystemKind::Engines, 100.0)
            .unwrap();
        assert!(hit_shielded.shield_absorbed > 0.0);
        assert!(!hit_shielded.destroyed_now);

        // Destroy Umbra Shields subsystem -> drops exterior shields to 0.
        let shield_kill = m
            .attack_capital_subsystem(pilot, FactionId::Umbra, SubsystemKind::Shields, 200.0)
            .unwrap();
        assert!(shield_kill.destroyed_now);
        assert_eq!(shield_kill.tickets_deducted, 25);
        assert_eq!(
            m.capital_ships
                .iter()
                .find(|s| s.faction == FactionId::Umbra)
                .unwrap()
                .shield_integrity,
            0.0
        );

        // Destroy remaining 3 subsystems -> Space Assault victory for Helios.
        for sub in [
            SubsystemKind::Engines,
            SubsystemKind::Bridge,
            SubsystemKind::LifeSupport,
        ] {
            let outcome = m
                .attack_capital_subsystem(pilot, FactionId::Umbra, sub, 300.0)
                .unwrap();
            assert!(outcome.destroyed_now);
        }
        assert_eq!(m.winner, Some(FactionId::Helios));

        // Land bomber inside Umbra hangar cleanly.
        m.land_vehicle_in_hangar(bomber, FactionId::Umbra).unwrap();
        assert!(
            !m.vehicles
                .iter()
                .find(|v| v.id == bomber)
                .unwrap()
                .in_space_zone
        );
    }

    #[test]
    fn sector_conquest_turn_fleet_clash_and_territory_flip() {
        let mut camp = SectorConquestCampaign::new_default_star_map();
        assert_eq!(camp.turn, 1);
        assert_eq!(camp.active_faction, FactionId::Helios);

        // Helios purchases Garrison bonus (600 credits) and moves fleet 1 to Kestrel Belt (neutral, sector 2).
        camp.purchase_bonus(FactionId::Helios, ConquestBonus::Garrison)
            .unwrap();
        assert_eq!(camp.credits[FactionId::Helios.index()], 600);

        let move_outcome = camp.move_fleet(1, 2).unwrap();
        assert_eq!(
            move_outcome,
            FleetMoveOutcome::InvasionQueued { sector_id: 2 }
        );

        // Hand off to Instant Action match and verify Garrison bonus (+30 tickets) applied.
        let battle = camp.launch_instant_action(0x1234).unwrap();
        assert_eq!(battle.reinforcements.tickets(FactionId::Helios), 180);
        assert_eq!(battle.reinforcements.tickets(FactionId::Umbra), 150);

        // Resolve invasion in favor of Helios -> Kestrel Belt flips to Helios.
        let res = camp.resolve_battle(FactionId::Helios).unwrap();
        assert!(res.territory_flipped);
        assert_eq!(res.defeated_fleet_id, None);
        assert_eq!(
            camp.sectors.iter().find(|s| s.id == 2).unwrap().owner,
            Some(FactionId::Helios)
        );

        // End Helios turn -> income collected, Umbra becomes active.
        let income = camp.end_turn().unwrap();
        assert!(income > SectorConquestCampaign::BASE_TURN_STIPEND);
        assert_eq!(camp.active_faction, FactionId::Umbra);
        assert_eq!(camp.turn, 2);

        // Umbra moves fleet 2 from Umbra Citadel (6) -> Driftway Relay (4, friendly) -> end turn.
        assert_eq!(
            camp.move_fleet(2, 4).unwrap(),
            FleetMoveOutcome::MovedFriendly { sector_id: 4 }
        );
        camp.end_turn().unwrap();

        // Helios moves fleet 1 from Kestrel Belt (2) -> Driftway Relay (4) where Umbra fleet 2 sits -> Fleet Clash!
        let clash = camp.move_fleet(1, 4).unwrap();
        assert_eq!(clash, FleetMoveOutcome::FleetClashQueued { sector_id: 4 });

        let space_match = camp.launch_instant_action(0x5678).unwrap();
        assert_eq!(space_match.config.theatre, BattleTheatre::SpaceAssault);
        assert_eq!(space_match.capital_ships.len(), 2);

        // Helios wins the fleet clash -> Umbra fleet 2 destroyed.
        let clash_res = camp.resolve_battle(FactionId::Helios).unwrap();
        assert_eq!(clash_res.defeated_fleet_id, Some(2));
        assert!(!clash_res.territory_flipped);
        assert!(!camp.fleets.iter().any(|f| f.id == 2));
    }

    fn build_64_unit_battle(seed: u64) -> InstantActionMatch {
        let mut m = InstantActionMatch::new(MatchConfig {
            rng_seed: seed,
            tickets_per_faction: 250,
            bleed_tickets_per_sec_per_excess_post: 1.5,
            ..MatchConfig::default()
        });

        let posts = [
            m.add_command_post(
                "West Ridge",
                Vec3::new(-80.0, 0.0, 0.0),
                14.0,
                Some(FactionId::Helios),
            ),
            m.add_command_post("North Basin", Vec3::new(-25.0, 0.0, 35.0), 14.0, None),
            m.add_command_post("Central Plaza", Vec3::new(0.0, 0.0, 0.0), 14.0, None),
            m.add_command_post("South Foundry", Vec3::new(25.0, 0.0, -35.0), 14.0, None),
            m.add_command_post(
                "East Bastion",
                Vec3::new(80.0, 0.0, 0.0),
                14.0,
                Some(FactionId::Umbra),
            ),
        ];

        let classes = [
            UnitClass::Vanguard,
            UnitClass::HeavyOrdnance,
            UnitClass::ScoutSniper,
            UnitClass::FieldEngineer,
        ];

        for i in 0..32_u32 {
            let cls = classes[(i as usize) % classes.len()];
            let row = (i / 8) as f32;
            let col = (i % 8) as f32;
            let target_post = posts[1 + ((i as usize) % 3)];

            let h_id = m.spawn_unit(
                FactionId::Helios,
                cls,
                Vec3::new(-70.0 + row * 3.0, 0.0, (col - 3.5) * 4.0),
            );
            let h = m.units.iter_mut().find(|u| u.id == h_id).unwrap();
            h.preferred_spawn_post_id = Some(posts[0]);
            h.target_post_id = Some(target_post);

            let u_id = m.spawn_unit(
                FactionId::Umbra,
                cls,
                Vec3::new(70.0 - row * 3.0, 0.0, (3.5 - col) * 4.0),
            );
            let u = m.units.iter_mut().find(|u| u.id == u_id).unwrap();
            u.preferred_spawn_post_id = Some(posts[4]);
            u.target_post_id = Some(target_post);
        }

        m.spawn_vehicle(
            VehicleKind::HoverTank,
            Some(FactionId::Helios),
            Vec3::new(-60.0, 0.0, 0.0),
            false,
        );
        m.spawn_vehicle(
            VehicleKind::StriderWalker,
            Some(FactionId::Umbra),
            Vec3::new(60.0, 0.0, 0.0),
            false,
        );

        m
    }

    #[test]
    fn sixty_four_unit_battle_determinism() {
        let mut a = build_64_unit_battle(0xdead_beef_cafe_0001);
        let mut b = build_64_unit_battle(0xdead_beef_cafe_0001);
        let mut c = build_64_unit_battle(0xdead_beef_cafe_0002);

        a.step_n(600);
        b.step_n(600);
        c.step_n(600);

        assert_eq!(a.units.len(), 64);
        assert_eq!(a.state_digest(), b.state_digest());
        assert_eq!(a, b);
        assert_ne!(a.state_digest(), c.state_digest());

        // Verify meaningful combat & tactical progression occurred.
        let total_elims =
            a.reinforcements.total_eliminations[0] + a.reinforcements.total_eliminations[1];
        assert!(
            total_elims > 0,
            "expected combat eliminations in 64-unit battle"
        );
    }

    #[test]
    fn high_throughput_120hz_stepping() {
        let mut m = build_64_unit_battle(0x9999_8888_7777_6666);
        let start = Instant::now();
        m.step_n(2_400); // 20 simulated seconds @ 120 Hz
        let elapsed = start.elapsed();

        assert!(m.tick > 0);
        assert!(
            elapsed.as_secs_f64() < 5.0,
            "2,400 ticks of 64-unit battle took too long: {elapsed:?}"
        );
    }

    #[test]
    fn serde_roundtrip_preserves_match_and_campaign_digests() {
        let mut m = build_64_unit_battle(0x1111_2222);
        m.step_n(180);
        let m_json = serde_json::to_string(&m).unwrap();
        let m_back: InstantActionMatch = serde_json::from_str(&m_json).unwrap();
        assert_eq!(m.state_digest(), m_back.state_digest());

        let mut camp = SectorConquestCampaign::new_default_star_map();
        camp.purchase_bonus(FactionId::Helios, ConquestBonus::Sabotage)
            .unwrap();
        camp.move_fleet(1, 2).unwrap();
        let c_json = serde_json::to_string(&camp).unwrap();
        let c_back: SectorConquestCampaign = serde_json::from_str(&c_json).unwrap();
        assert_eq!(camp.state_digest(), c_back.state_digest());
    }

    fn find_nearest_enemy_bruteforce(
        entries: &[AliveUnitSnapshot],
        pos: Vec3,
        weapon_range_m: f64,
    ) -> Option<(usize, f32, u32)> {
        let range_pad = weapon_range_m as f32 + 1e-3;
        let mut best_target: Option<(usize, f32, u32)> = None;
        let mut cutoff_sq = range_pad * range_pad;
        for e in entries {
            let dx = pos.x - e.x;
            if dx.abs() > range_pad {
                continue;
            }
            let dz = pos.z - e.z;
            if dz.abs() > range_pad {
                continue;
            }
            let dy = pos.y - e.y;
            if dy.abs() > range_pad {
                continue;
            }
            let d_sq = dx * dx + dy * dy + dz * dz;
            if d_sq > cutoff_sq {
                continue;
            }
            let dist = d_sq.sqrt();
            if f64::from(dist) <= weapon_range_m {
                let better = match best_target {
                    None => true,
                    Some((_, best_dist, best_id)) => {
                        dist < best_dist || (dist == best_dist && e.id < best_id)
                    }
                };
                if better {
                    best_target = Some((e.unit_idx, dist, e.id));
                    cutoff_sq = d_sq + d_sq * 1e-5 + 1e-6;
                }
            }
        }
        best_target
    }

    #[test]
    fn thousand_unit_sap_matches_bruteforce_exact_tie_breaks() {
        let mut rng = SimRng::new(0x51a7_b477_1e00_1000);
        let mut helios = Vec::with_capacity(500);
        let mut umbra = Vec::with_capacity(500);

        // 500 Helios + 500 Umbra across a 400m x 120m battlefield, including deliberate
        // symmetric equidistant tie-break pairs with inverted ID ordering.
        for i in 0..500_usize {
            let hx = (rng.next_f64() as f32 - 0.5) * 400.0;
            let hy = (rng.next_f64() as f32 - 0.5) * 10.0;
            let hz = (rng.next_f64() as f32 - 0.5) * 120.0;
            helios.push(AliveUnitSnapshot {
                unit_idx: i * 2,
                id: (i as u32) * 2 + 1,
                x: hx,
                y: hy,
                z: hz,
            });
        }

        // Plant 100 exact symmetric tie-break pairs around the first 50 Helios units,
        // placing the higher ID before the lower ID on the sweep axis.
        for pair in 0..50_usize {
            let anchor = helios[pair];
            let d = 12.0_f32 + (pair as f32) * 0.25;
            let high_id = 10_000 - (pair as u32) * 2;
            let low_id = high_id - 1;
            umbra.push(AliveUnitSnapshot {
                unit_idx: pair * 4 + 1,
                id: high_id,
                x: anchor.x - d,
                y: anchor.y,
                z: anchor.z,
            });
            umbra.push(AliveUnitSnapshot {
                unit_idx: pair * 4 + 3,
                id: low_id,
                x: anchor.x + d,
                y: anchor.y,
                z: anchor.z,
            });
        }
        // Plant exact same-position stack ties (dx=dy=dz=0) with reverse IDs.
        for stack in 0..20_usize {
            let anchor = helios[50 + stack];
            umbra.push(AliveUnitSnapshot {
                unit_idx: 200 + stack * 2 + 1,
                id: 20_000 - stack as u32,
                x: anchor.x,
                y: anchor.y,
                z: anchor.z,
            });
            umbra.push(AliveUnitSnapshot {
                unit_idx: 200 + stack * 2 + 3,
                id: 5_000 - stack as u32,
                x: anchor.x,
                y: anchor.y,
                z: anchor.z,
            });
        }
        while umbra.len() < 500 {
            let k = umbra.len();
            umbra.push(AliveUnitSnapshot {
                unit_idx: 500 + k,
                id: 30_000 + (500 - k) as u32,
                x: (rng.next_f64() as f32 - 0.5) * 400.0,
                y: (rng.next_f64() as f32 - 0.5) * 10.0,
                z: (rng.next_f64() as f32 - 0.5) * 120.0,
            });
        }

        let mut sap = FactionScratch::default();
        let mut unit_slots = vec![usize::MAX; 1_500];
        for e in &umbra {
            sap.push(e.unit_idx, e.id, e.x, e.y, e.z);
        }
        sap.sort_sap(&mut unit_slots);

        let ranges = [22.0_f64, 42.0, 85.0, 140.0];
        for (q_idx, h) in helios.iter().enumerate() {
            let pos = Vec3::new(h.x, h.y, h.z);
            let range = ranges[q_idx % ranges.len()];
            let got = sap.find_nearest_enemy(pos, range);
            let expected = find_nearest_enemy_bruteforce(&umbra, pos, range);
            assert_eq!(
                got, expected,
                "SAP mismatch at query {q_idx} (pos={pos:?}, range={range})"
            );
        }

        // Verify incremental sorted position updates keep exact parity.
        for move_idx in 0..100_usize {
            let e = &mut umbra[move_idx];
            e.x += if move_idx % 2 == 0 { 17.5 } else { -19.25 };
            e.z += 3.5;
            let slot = unit_slots[e.unit_idx];
            sap.update_pos_sorted(slot, e.x, e.y, e.z, &mut unit_slots);
            assert_eq!(sap.entries[unit_slots[e.unit_idx]].unit_idx, e.unit_idx);
        }
        for (q_idx, h) in helios.iter().enumerate() {
            let pos = Vec3::new(h.x, h.y, h.z);
            let range = ranges[q_idx % ranges.len()];
            assert_eq!(
                sap.find_nearest_enemy(pos, range),
                find_nearest_enemy_bruteforce(&umbra, pos, range),
                "post-update SAP mismatch at query {q_idx}"
            );
        }

        // Also test Z-dominant battlefield orientation and radius queries.
        let mut z_umbra = Vec::with_capacity(500);
        let mut z_sap = FactionScratch::default();
        let mut z_slots = vec![usize::MAX; 500];
        for i in 0..500_usize {
            let snap = AliveUnitSnapshot {
                unit_idx: i,
                id: (500 - i) as u32,
                x: (i % 5) as f32,
                y: 0.0,
                z: (i as f32) * 1.5 - 375.0,
            };
            z_umbra.push(snap);
            z_sap.push(snap.unit_idx, snap.id, snap.x, snap.y, snap.z);
        }
        z_sap.sort_sap(&mut z_slots);
        assert_eq!(z_sap.axis, SweepAxis::Z);
        for probe in 0..50_usize {
            let pos = Vec3::new(2.0, 0.0, (probe as f32) * 15.0 - 370.0);
            assert_eq!(
                z_sap.find_nearest_enemy(pos, 42.0),
                find_nearest_enemy_bruteforce(&z_umbra, pos, 42.0)
            );
        }

        // Timing sanity check: 1,000-unit match steps cleanly with zero scratch churn.
        let mut m = InstantActionMatch::new(MatchConfig {
            rng_seed: 0x1000_ba77_1e00_0001,
            tickets_per_faction: 2_000,
            ..MatchConfig::default()
        });
        let p_west = m.add_command_post(
            "West",
            Vec3::new(-180.0, 0.0, 0.0),
            16.0,
            Some(FactionId::Helios),
        );
        let p_mid = m.add_command_post("Mid", Vec3::new(0.0, 0.0, 0.0), 16.0, None);
        let p_east = m.add_command_post(
            "East",
            Vec3::new(180.0, 0.0, 0.0),
            16.0,
            Some(FactionId::Umbra),
        );
        for i in 0..500_u32 {
            let row = (i / 25) as f32;
            let col = (i % 25) as f32;
            let hid = m.spawn_unit(
                FactionId::Helios,
                UnitClass::Vanguard,
                Vec3::new(-160.0 + row * 7.5, 0.0, (col - 12.0) * 5.0),
            );
            m.units[(hid - 1) as usize].preferred_spawn_post_id = Some(p_west);
            m.units[(hid - 1) as usize].target_post_id = Some(p_mid);
            let uid = m.spawn_unit(
                FactionId::Umbra,
                UnitClass::Vanguard,
                Vec3::new(160.0 - row * 7.5, 0.0, (12.0 - col) * 5.0),
            );
            m.units[(uid - 1) as usize].preferred_spawn_post_id = Some(p_east);
            m.units[(uid - 1) as usize].target_post_id = Some(p_mid);
        }
        m.step_tick();
        let cap_f0 = m.scratch.0.factions[0].entries.capacity();
        let cap_f1 = m.scratch.0.factions[1].entries.capacity();
        let cap_posts = m.scratch.0.post_index.dense.capacity();
        let cap_slots = m.scratch.0.unit_slots.capacity();
        m.step_n(30);
        assert_eq!(m.scratch.0.factions[0].entries.capacity(), cap_f0);
        assert_eq!(m.scratch.0.factions[1].entries.capacity(), cap_f1);
        assert_eq!(m.scratch.0.post_index.dense.capacity(), cap_posts);
        assert_eq!(m.scratch.0.unit_slots.capacity(), cap_slots);
    }

    #[test]
    fn dense_id_index_handles_dense_sparse_and_duplicate_ids() {
        let mut idx = DenseIdIndex::default();

        // Dense normal IDs (including duplicate ID first-match preservation)
        let dense_items = [10_u32, 3, 7, 3, 1];
        idx.rebuild(&dense_items, |&id| id);
        assert!(!idx.use_sparse);
        assert_eq!(idx.get(10), Some(0));
        assert_eq!(idx.get(3), Some(1));
        assert_eq!(idx.get(7), Some(2));
        assert_eq!(idx.get(1), Some(4));
        assert_eq!(idx.get(99), None);

        // Sparse/adversarial huge IDs fall back cleanly without huge allocation
        let sparse_items = [u32::MAX, 1_000_000_000, 42, 1_000_000_000];
        idx.rebuild(&sparse_items, |&id| id);
        assert!(idx.use_sparse);
        assert!(idx.dense.is_empty());
        assert_eq!(idx.get(u32::MAX), Some(0));
        assert_eq!(idx.get(1_000_000_000), Some(1));
        assert_eq!(idx.get(42), Some(2));
        assert_eq!(idx.get(7), None);
    }

    #[test]
    fn clustered_moving_units_avoid_quadratic_sap_maintenance() {
        // 1. 10,000 same-class units starting at the exact same position moving toward a command
        // post along +X with no enemies must not incur O(N^2) SAP shifts per tick.
        let mut m = InstantActionMatch::new(MatchConfig {
            rng_seed: 0xc105_7e2d_0000_0001,
            tickets_per_faction: 2_000,
            ..MatchConfig::default()
        });
        let cp = m.add_command_post("East", Vec3::new(100.0, 0.0, 0.0), 14.0, None);
        const N: u32 = 10_000;
        for _ in 0..N {
            let uid = m.spawn_unit(FactionId::Helios, UnitClass::Vanguard, Vec3::ZERO);
            m.units[(uid - 1) as usize].target_post_id = Some(cp);
        }

        let start = Instant::now();
        let mut total_shifts = 0usize;
        for _ in 0..10 {
            m.step_tick();
            total_shifts += m.scratch.0.factions[0].sap_shifts;
        }
        let elapsed = start.elapsed();

        assert!(m.units.iter().all(|u| u.position.x > 0.0));
        // Previously performed N*(N-1)/2 = 49,995,000 shifts per tick (499,950,000 across 10 ticks).
        assert!(
            total_shifts <= (N as usize) * MAX_SAP_SHIFTS,
            "clustered movement shifted too many entries: {total_shifts} across 10 ticks ({elapsed:?})"
        );
        assert!(
            m.scratch.0.factions[0].overlay.is_empty(),
            "overlay must be flushed at end of tick"
        );

        // 2. Interleaved clustered moves + queries must preserve exact nearest-enemy parity
        // against brute force, including exact tie-breaks and repeated moves on the same unit.
        const M: usize = 512;
        let mut snaps = Vec::with_capacity(M);
        let mut sap = FactionScratch::default();
        let mut slots = vec![usize::MAX; M];
        for i in 0..M {
            let snap = AliveUnitSnapshot {
                unit_idx: i,
                id: (M - i) as u32,
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
            snaps.push(snap);
            sap.push(snap.unit_idx, snap.id, snap.x, snap.y, snap.z);
        }
        sap.sort_sap(&mut slots);
        for i in 0..M {
            snaps[i].x = if i % 3 == 0 { 0.05 } else { 0.04 + (i as f32) * 1e-4 };
            let slot = slots[i];
            sap.update_pos_sorted(slot, snaps[i].x, snaps[i].y, snaps[i].z, &mut slots);
            assert_eq!(sap.entries[slots[i]].unit_idx, i);
            let probe = Vec3::new(10.0, 0.0, 0.0);
            assert_eq!(
                sap.find_nearest_enemy(probe, 42.0),
                find_nearest_enemy_bruteforce(&snaps, probe, 42.0),
                "interleaved clustered overlay mismatch at step {i}"
            );
        }
        assert!(
            sap.sap_shifts <= M * MAX_SAP_SHIFTS,
            "interleaved clustered moves shifted too many entries: {}",
            sap.sap_shifts
        );

        // Repeated move on an already-diverted unit must not duplicate entries.
        let diverted_idx = sap
            .moved_mask
            .iter()
            .enumerate()
            .find_map(|(slot, &m)| m.then_some(sap.entries[slot].unit_idx))
            .expect("expected at least one clustered unit diverted to overlay");
        snaps[diverted_idx].x = 2.0;
        let diverted_slot = slots[diverted_idx];
        sap.update_pos_sorted(
            diverted_slot,
            snaps[diverted_idx].x,
            snaps[diverted_idx].y,
            snaps[diverted_idx].z,
            &mut slots,
        );
        sap.flush_overlay(&mut slots);
        assert_eq!(sap.entries.len(), M);
        assert!(sap.overlay.is_empty());
        assert!(
            sap.entries
                .windows(2)
                .all(|w| FactionScratch::cmp_entries(&w[0], &w[1], sap.axis).is_le())
        );
        for (slot, e) in sap.entries.iter().enumerate() {
            assert_eq!(slots[e.unit_idx], slot);
        }
        assert_eq!(
            sap.find_nearest_enemy(Vec3::new(10.0, 0.0, 0.0), 42.0),
            find_nearest_enemy_bruteforce(&snaps, Vec3::new(10.0, 0.0, 0.0), 42.0)
        );
    }
}
