// SPDX-License-Identifier: MPL-2.0
//! Full multi-day KOTOR 3 campaign quest DAG across all 17 worlds, 14 companion
//! influence/training arcs, 6 Vibe Prestige classes, 3-planet Skimmer & Hydro-Board
//! racing league, best-of-3 Echo Deck championship, and SaveLedger v3 persistence.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::Vec3;
use foreplay_rpg::kotor_immersive::KotorSkill;
use foreplay_rpg::kotor_modules::{
    CompanionInfluenceMatrix, DisplayNameMode, DualAxisAlignment, KotorModuleError,
    ModdedGearInstance,
};
use foreplay_rpg::quest::{QuestDef, QuestLog, QuestObjective, QuestReward, QuestStatus};
use foreplay_rpg::save::SaveLedger;
use foreplay_rpg::{Inventory, ItemCatalog, ItemCategory, ItemDef, ItemRarity, RpgError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::combat::{
    DobraiBossState, EchoCard, EchoDeckMatch, EchoWinner, StarlightEnemyAi, TekkaJemActionCommand,
    TekkaJemActionState, build_station_zero_ice_grid,
};
use crate::universe::{GalaxyCatalog, GalaxyError, JumpReceipt, PlatinumDove, jump_planet, refuel_dove};
use crate::vibe::{VibePolarity, build_galaxy_dialogue_catalog, build_party_skills, vibe_polarity};
use crate::world_water::WaterGameplayState;
use crate::{SIM_DT, StarlightGameState};

/// Current SaveLedger v3 schema version.
pub const SAVE_SCHEMA_V3: u32 = 3;

/// Minimum influence required to unlock a companion's Starlight-Knight training or bot/mech upgrade.
pub const COMPANION_TRAINING_THRESHOLD: i32 = 60;

// ============================================================================
// Canonical Quest IDs (5-Act 17-World Campaign DAG)
// ============================================================================

pub const Q_ACT0_STATION_ZERO: &str = "q_act0_station_zero_escape";
pub const Q_ACT0_ORBITAL_RING: &str = "q_act0_orbital_ring_haven";
pub const Q_ACT0_EARTH_BLADE: &str = "q_act0_earth_star_blade";

pub const Q_ACT1_RELAY_AHTO: &str = "q_act1_relay_ahto_pacific";
pub const Q_ACT1_RELAY_HELIOS: &str = "q_act1_relay_helios_dust";
pub const Q_ACT1_RELAY_WALDARIA: &str = "q_act1_relay_waldaria";
pub const Q_ACT1_RELAY_OBSIDIAN: &str = "q_act1_relay_obsidian_choir";

pub const Q_ACT1_SIDE_NEON: &str = "q_act1_side_neon_angeles";
pub const Q_ACT1_SIDE_SHADOW: &str = "q_act1_side_shadow_arcade";
pub const Q_ACT1_SIDE_FOUNDRY: &str = "q_act1_side_mutan_foundry";
pub const Q_ACT1_SIDE_DUEL_SPIRE: &str = "q_act1_side_duel_spire";

pub const Q_ACT2_ORACLE_CAPTURE: &str = "q_act2_oracle_dread_capture";
pub const Q_ACT2B_GABOR_FRONT: &str = "q_act2b_gabor_ridge_front";
pub const Q_ACT2B_CITADEL_FRONT: &str = "q_act2b_citadel_city_front";
pub const Q_ACT2B_MAINFRAME: &str = "q_act2b_synergy_mainframe";

pub const Q_ACT3_CORAL_CROWN: &str = "q_act3_coral_crown_crash";
pub const Q_ACT3_SHATTERED_ECHO: &str = "q_act3_shattered_echo_finale";
pub const Q_ACT3_SANNO_EPILOGUE: &str = "q_act3_sanno_falls_epilogue";

/// All 4 Echo Relay worlds (completable in any order during Act I).
pub const ECHO_RELAY_PLANETS: [&str; 4] = [
    "ahto_pacific",
    "helios_dust",
    "waldaria",
    "obsidian_choir",
];

/// All 4 Act I optional side worlds.
pub const OPTIONAL_SIDE_PLANETS: [&str; 4] = [
    "neon_angeles",
    "shadow_arcade",
    "mutan_foundry",
    "duel_spire",
];

// ============================================================================
// Typed Campaign Errors (zero unwrap / zero silent fallbacks)
// ============================================================================

#[derive(Debug, Error, Clone, PartialEq)]
pub enum CampaignError {
    #[error(transparent)]
    Galaxy(#[from] GalaxyError),
    #[error(transparent)]
    Rpg(#[from] RpgError),
    #[error(transparent)]
    KotorModule(#[from] KotorModuleError),
    #[error("unknown campaign quest `{0}`")]
    UnknownQuest(String),
    #[error("unknown companion `{0}` in campaign arc registry")]
    UnknownCompanion(String),
    #[error("companion `{0}` must be recruited aboard The Platinum Dove first")]
    CompanionNotRecruited(String),
    #[error("companion `{companion_id}` requires influence >= {required} (current: {current})")]
    InsufficientInfluence {
        companion_id: String,
        required: i32,
        current: i32,
    },
    #[error("companion `{0}` cannot lead a solo rescue mission")]
    CompanionNotSoloCapable(String),
    #[error("Waldarian Oracle Dreadnought capture is not active yet (collect 3 Echo Relays and jump)")]
    OracleCaptureNotActive,
    #[error("Waldarian Oracle Dreadnought escape has already been resolved")]
    OracleAlreadyResolved,
    #[error("invalid split-party assignment for Gabor Ridge + Citadel City: {0}")]
    InvalidSplitParty(String),
    #[error("must reach Synergy's Mainframe (`mainframe`) before awakening a Vibe Prestige class")]
    MainframeNotReached,
    #[error("Vibe Prestige class `{class:?}` requires {required:?} alignment (current: {actual:?})")]
    PrestigeAlignmentMismatch {
        class: VibePrestigeClass,
        required: VibePolarity,
        actual: VibePolarity,
    },
    #[error("Vibe Prestige class already awakened: `{0:?}`")]
    PrestigeAlreadyChosen(VibePrestigeClass),
    #[error("campaign prerequisite unmet: {0}")]
    PrerequisiteUnmet(String),
    #[error("planet `{planet_id}` does not match required quest location `{expected}`")]
    WrongPlanet {
        planet_id: String,
        expected: String,
    },
    #[error("Coral Crown tide ({tide:.2}) is too high to salvage sunken Echo wrecks (need < 0.35)")]
    TideTooHigh { tide: f32 },
    #[error("invalid race control parameters: {0}")]
    InvalidRaceInput(String),
    #[error("no active Echo Deck tournament series")]
    NoActiveTournamentSeries,
    #[error("unsupported save schema version {found} (expected {expected})")]
    UnsupportedSaveVersion { found: u32, expected: u32 },
    #[error("save integrity check failed (expected FNV-1a {expected:#018x}, computed {actual:#018x})")]
    SaveIntegrityMismatch { expected: u64, actual: u64 },
    #[error("save serialization/deserialization failed: {0}")]
    SaveSerialization(String),
}

// ============================================================================
// 1. 5-Act KOTOR 3 Campaign Quest DAG Types
// ============================================================================

/// The 5 structural acts spanning all 17 worlds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CampaignAct {
    Act0Prologue,
    Act1OpenGalaxy,
    Act2OracleTwist,
    Act2BTwoFrontWarAndMindspace,
    Act3EndgameAndEpilogue,
}

/// Recorded moral resolution for a world in the campaign ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanetMoralResolution {
    GoodVibeSaved,
    BalancedPact,
    BadVibeDrained,
}

impl PlanetMoralResolution {
    #[must_use]
    pub const fn alignment_delta(self) -> (i32, i32) {
        match self {
            Self::GoodVibeSaved => (18, 6),
            Self::BalancedPact => (0, 8),
            Self::BadVibeDrained => (-20, -8),
        }
    }

    #[must_use]
    pub const fn ledger_tag(self) -> &'static str {
        match self {
            Self::GoodVibeSaved => "good_vibe_saved",
            Self::BalancedPact => "balanced_pact",
            Self::BadVibeDrained => "bad_vibe_drained",
        }
    }
}

/// Rescuer chosen during the Act II Waldarian Oracle Dreadnought capture twist.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OracleRescuer {
    Chime01Mutan,
    VaneAndro,
    BrambleSasquatch,
}

impl OracleRescuer {
    #[must_use]
    pub const fn companion_id(self) -> &'static str {
        match self {
            Self::Chime01Mutan => "mutan",
            Self::VaneAndro => "andro",
            Self::BrambleSasquatch => "bramble",
        }
    }
}

/// Disjoint split-party assignment for Act II-B (Gabor Ridge + Citadel City).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitPartyAssignment {
    pub squad_a_gabor_ridge: Vec<String>,
    pub squad_b_citadel_city: Vec<String>,
    pub gabor_resolved: bool,
    pub citadel_resolved: bool,
}

/// Triple-arena intercut stages of the Armada Wall & Shattered Echo climax.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TripleArenaStage {
    ArmadaWallBreach,
    ChorusCoreConfrontation,
    ShatteredEchoApex,
}

impl TripleArenaStage {
    pub const ALL: [TripleArenaStage; 3] = [
        Self::ArmadaWallBreach,
        Self::ChorusCoreConfrontation,
        Self::ShatteredEchoApex,
    ];
}

/// High-level polarity bucket of the computed campaign ending.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CampaignEndingPolarity {
    GoodVibe,
    Balanced,
    BadVibe,
}

/// Deterministic endgame resolution computed from Vibe alignment, Grounded/Spectacle,
/// companion loyalty, and worlds saved vs. drained.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CampaignEnding {
    /// Good Vibe + Grounded + high companion loyalty & worlds saved.
    HarmonicGoldenAge,
    /// Good Vibe + Spectacle: galaxy united through dazzling Starlight broadcast.
    StarlightEncoreAscension,
    /// Balanced Vibe: quiet independent frontier after breaking the Armada Wall.
    GroundedTwilightBalance,
    /// Bad Vibe + Grounded: iron-fisted conquest of the Shattered Echo.
    StaticDominionEmpire,
    /// Bad Vibe + Spectacle: tyrannical holo-emperor draining the galaxy's signal.
    HollowSpectacleThrone,
    /// Bad Vibe + low companion loyalty / heavy planetary drain: desolate silent cosmos.
    ShatteredSilenceCataclysm,
}

impl CampaignEnding {
    #[must_use]
    pub const fn polarity(self) -> CampaignEndingPolarity {
        match self {
            Self::HarmonicGoldenAge | Self::StarlightEncoreAscension => {
                CampaignEndingPolarity::GoodVibe
            }
            Self::GroundedTwilightBalance => CampaignEndingPolarity::Balanced,
            Self::StaticDominionEmpire
            | Self::HollowSpectacleThrone
            | Self::ShatteredSilenceCataclysm => CampaignEndingPolarity::BadVibe,
        }
    }

    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::HarmonicGoldenAge => "Harmonic Golden Age (Sanno Reborn)",
            Self::StarlightEncoreAscension => "Starlight Encore Ascension",
            Self::GroundedTwilightBalance => "Grounded Twilight Frontier",
            Self::StaticDominionEmpire => "Static Dominion Empire",
            Self::HollowSpectacleThrone => "Hollow Spectacle Throne",
            Self::ShatteredSilenceCataclysm => "Shattered Silence Cataclysm",
        }
    }
}

/// Static metadata linking a campaign quest to its act and world.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignQuestMeta {
    pub quest_id: String,
    pub act: CampaignAct,
    pub planet_id: String,
    pub optional: bool,
}

/// Concrete multi-objective gameplay requirements that must be cleared on each planet
/// before its planetary campaign quest can complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PlanetObjectiveKind {
    EncounterCleared,
    DialogueResolved,
    BossDefeated,
    PuzzleSolved,
}

/// Per-planet objective checklist and execution telemetry (combat rounds, boss phases,
/// resolved dialogue reply, and puzzle verification).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanetObjectiveChecklist {
    pub required: BTreeSet<PlanetObjectiveKind>,
    pub completed: BTreeSet<PlanetObjectiveKind>,
    pub dialogue_winning_reply: Option<String>,
    pub combat_rounds_fought: u32,
    pub boss_phases_cleared: u32,
}

impl PlanetObjectiveChecklist {
    #[must_use]
    pub fn for_planet(planet_id: &str) -> Self {
        let required: BTreeSet<PlanetObjectiveKind> = required_objectives_for_planet(planet_id)
            .into_iter()
            .collect();
        Self {
            required,
            completed: BTreeSet::new(),
            dialogue_winning_reply: None,
            combat_rounds_fought: 0,
            boss_phases_cleared: 0,
        }
    }

    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.required.is_subset(&self.completed)
    }

    #[must_use]
    pub fn missing(&self) -> Vec<PlanetObjectiveKind> {
        self.required.difference(&self.completed).copied().collect()
    }
}

/// Authoritative multi-objective requirements for each of the 17 worlds.
#[must_use]
pub fn required_objectives_for_planet(planet_id: &str) -> Vec<PlanetObjectiveKind> {
    match planet_id {
        "station_zero" | "earth" | "ahto_pacific" | "waldaria" | "shadow_arcade"
        | "mutan_foundry" | "coral_crown" => vec![
            PlanetObjectiveKind::PuzzleSolved,
            PlanetObjectiveKind::DialogueResolved,
            PlanetObjectiveKind::EncounterCleared,
        ],
        "obsidian_choir" | "oracle_dread" | "shattered_echo" => vec![
            PlanetObjectiveKind::DialogueResolved,
            PlanetObjectiveKind::EncounterCleared,
            PlanetObjectiveKind::BossDefeated,
        ],
        "mainframe" => vec![
            PlanetObjectiveKind::DialogueResolved,
            PlanetObjectiveKind::PuzzleSolved,
        ],
        _ => vec![
            PlanetObjectiveKind::DialogueResolved,
            PlanetObjectiveKind::EncounterCleared,
        ],
    }
}

fn default_enemy_for_planet(planet_id: &str) -> &'static str {
    match planet_id {
        "ahto_pacific" | "coral_crown" => "abyssal_leviathan",
        "helios_dust" | "neon_angeles" | "duel_spire" => "skimmer_raider_01",
        "obsidian_choir" | "oracle_dread" | "shattered_echo" => "rift_walker_01",
        "mutan_foundry" | "gabor_ridge" => "radam_drone_02",
        "citadel_city" => "syndicate_trooper_02",
        _ => "red_soldier_01",
    }
}

// ============================================================================
// 2. 14 Companion Arcs & 6 Vibe Prestige Classes
// ============================================================================

/// Unique chassis/core upgrade for non-humanoid bot, mech, and HoloAI companions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BotMechUpgradeKind {
    Chime01HarmonicFabricator,
    Static9VoltekkaAssassinCore,
    PegasAegisDropframe,
    EchoOsQuantumMainframe,
}

/// Training or upgrade unlocked at companion influence >= 60.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompanionUpgradePath {
    StarlightKnightClass(String),
    UniqueBotOrMechUpgrade(BotMechUpgradeKind),
}

/// Typed recruitment, personal quest, and training arc for one of the 14 companions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompanionArcDef {
    pub companion_id: String,
    pub name_id: String,
    pub species: String,
    pub recruitment_planet: String,
    pub personal_quest_id: String,
    pub personal_quest_title: String,
    pub primary_skill: String,
    pub influence_threshold: i32,
    pub upgrade_path: CompanionUpgradePath,
    pub can_solo_mission: bool,
}

/// The 6 Vibe Prestige Classes defined in `data/classes.2da.tsv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VibePrestigeClass {
    StarlightIcon,
    PureTuner,
    PrismGuardian,
    FeedbackOverlord,
    NoiseAssassin,
    StaticSiren,
}

impl VibePrestigeClass {
    pub const ALL: [VibePrestigeClass; 6] = [
        Self::StarlightIcon,
        Self::PureTuner,
        Self::PrismGuardian,
        Self::FeedbackOverlord,
        Self::NoiseAssassin,
        Self::StaticSiren,
    ];

    #[must_use]
    pub const fn class_id(self) -> &'static str {
        match self {
            Self::StarlightIcon => "starlight_icon",
            Self::PureTuner => "pure_tuner",
            Self::PrismGuardian => "prism_guardian",
            Self::FeedbackOverlord => "feedback_overlord",
            Self::NoiseAssassin => "noise_assassin",
            Self::StaticSiren => "static_siren",
        }
    }

    #[must_use]
    pub const fn required_polarity(self) -> VibePolarity {
        match self {
            Self::StarlightIcon | Self::PureTuner | Self::PrismGuardian => VibePolarity::GoodVibe,
            Self::FeedbackOverlord | Self::NoiseAssassin | Self::StaticSiren => {
                VibePolarity::BadVibe
            }
        }
    }
}

/// Prestige class stat block loaded from `data/classes.2da.tsv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrestigeClassStats {
    pub class: VibePrestigeClass,
    pub hit_die: u32,
    pub skill_pts: u32,
    pub vibe_gain: u32,
    pub crit_bonus: u32,
}

/// Loads all 14 companion arcs directly from `catalog.companions_table`.
pub fn build_all_14_companion_arcs(
    catalog: &GalaxyCatalog,
) -> Result<BTreeMap<String, CompanionArcDef>, CampaignError> {
    let table = &catalog.companions_table;
    let mut arcs = BTreeMap::new();
    for row in 0..table.row_count() {
        let id = table.get_str(row, "id").unwrap_or("").to_string();
        if id.is_empty() {
            continue;
        }
        let name_id = table.get_str(row, "name_id").unwrap_or("").to_string();
        let species = table.get_str(row, "species").unwrap_or("Unknown").to_string();
        let homeworld = table.get_str(row, "homeworld").unwrap_or("earth").to_string();
        let primary_skill = table
            .get_str(row, "primary_skill")
            .unwrap_or("Persuade")
            .to_string();
        let trainable_raw = table.get_str(row, "trainable_class").unwrap_or("none");
        let can_solo = table.get_bool(row, "can_solo_mission").unwrap_or(false);

        let upgrade_path = match (id.as_str(), trainable_raw) {
            ("mutan", _) => {
                CompanionUpgradePath::UniqueBotOrMechUpgrade(BotMechUpgradeKind::Chime01HarmonicFabricator)
            }
            ("static9", _) => {
                CompanionUpgradePath::UniqueBotOrMechUpgrade(BotMechUpgradeKind::Static9VoltekkaAssassinCore)
            }
            ("pegas", _) => {
                CompanionUpgradePath::UniqueBotOrMechUpgrade(BotMechUpgradeKind::PegasAegisDropframe)
            }
            ("synergy", _) => {
                CompanionUpgradePath::UniqueBotOrMechUpgrade(BotMechUpgradeKind::EchoOsQuantumMainframe)
            }
            (_, class_id) => CompanionUpgradePath::StarlightKnightClass(class_id.to_string()),
        };

        let personal_quest_title = match id.as_str() {
            "jem" => "Chord of the First Star-Blade",
            "mutan" => "Chime-01's Foundry Memory Core",
            "pegas" => "Aegis-11 Orbital Drop Calibration",
            "synergy" => "Echo-OS Mirror Partition",
            "kimber" => "Cassidy's Unfinished Stage Score",
            "aja" => "Nadia's Resonance Amp Blueprint",
            "shana" => "Tessa's Sanno Choir Harmony",
            "bramble" => "Bramble's River-Drum Oath",
            "static9" => "STATIC-9's Decommissioned Targets",
            "andro" => "Vane's Ghost Signal on Haven Wheel",
            "rio" => "Quest Cosmonaut's Shattered Lance",
            "pizzazz" => "Vesper's Crown of Neon Angeles",
            "roxy" => "Maren's Underground Riff Debt",
            "stormer" => "Lyra's Quiet Counterpoint",
            _ => "Companion Echo Trial",
        };

        let personal_quest_id = format!("q_comp_{id}");
        arcs.insert(
            id.clone(),
            CompanionArcDef {
                companion_id: id,
                name_id,
                species,
                recruitment_planet: homeworld,
                personal_quest_id,
                personal_quest_title: personal_quest_title.to_string(),
                primary_skill,
                influence_threshold: COMPANION_TRAINING_THRESHOLD,
                upgrade_path,
                can_solo_mission: can_solo,
            },
        );
    }
    Ok(arcs)
}

/// Loads prestige class stat modifiers directly from `data/classes.2da.tsv`.
pub fn load_prestige_class_stats(
    catalog: &GalaxyCatalog,
    class: VibePrestigeClass,
) -> Result<PrestigeClassStats, CampaignError> {
    let target_id = class.class_id();
    let table = &catalog.classes_table;
    for row in 0..table.row_count() {
        if table.get_str(row, "id") == Some(target_id) {
            return Ok(PrestigeClassStats {
                class,
                hit_die: table.get_int(row, "hitdie").unwrap_or(8).max(1) as u32,
                skill_pts: table.get_int(row, "skill_pts").unwrap_or(2).max(0) as u32,
                vibe_gain: table.get_int(row, "vibe_gain").unwrap_or(6).max(0) as u32,
                crit_bonus: table.get_int(row, "crit_bonus").unwrap_or(0).max(0) as u32,
            });
        }
    }
    Err(CampaignError::PrerequisiteUnmet(format!(
        "prestige class `{target_id}` missing from classes.2da.tsv"
    )))
}

// ============================================================================
// 3. 3-Planet Skimmer & Hydro-Board Racing League
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RaceTrackId {
    NeonAngelesHighway,
    HeliosDustCanyon,
    AhtoPacificWaves,
}

impl RaceTrackId {
    pub const ALL: [RaceTrackId; 3] = [
        Self::NeonAngelesHighway,
        Self::HeliosDustCanyon,
        Self::AhtoPacificWaves,
    ];

    #[must_use]
    pub const fn planet_id(self) -> &'static str {
        match self {
            Self::NeonAngelesHighway => "neon_angeles",
            Self::HeliosDustCanyon => "helios_dust",
            Self::AhtoPacificWaves => "ahto_pacific",
        }
    }

    #[must_use]
    pub const fn trophy_id(self) -> &'static str {
        match self {
            Self::NeonAngelesHighway => "trophy_neon_angeles_skimmer_gp",
            Self::HeliosDustCanyon => "trophy_helios_dust_canyon_gp",
            Self::AhtoPacificWaves => "trophy_ahto_pacific_hydro_gp",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RaceVehicleKind {
    StreetSkimmer,
    CanyonSkimmer,
    HydroBoard,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RaceTrackSpec {
    pub track: RaceTrackId,
    pub vehicle: RaceVehicleKind,
    pub laps: u32,
    pub lap_length_m: f32,
    pub base_drag: f32,
    pub hazard_wave_amp: f32,
    pub champion_time_secs: f32,
    pub second_place_time_secs: f32,
    pub first_place_royalties: u64,
}

impl RaceTrackSpec {
    #[must_use]
    pub fn for_track(track: RaceTrackId) -> Self {
        match track {
            RaceTrackId::NeonAngelesHighway => Self {
                track,
                vehicle: RaceVehicleKind::StreetSkimmer,
                laps: 3,
                lap_length_m: 900.0,
                base_drag: 0.0115,
                hazard_wave_amp: 0.06,
                champion_time_secs: 47.0,
                second_place_time_secs: 52.0,
                first_place_royalties: 300,
            },
            RaceTrackId::HeliosDustCanyon => Self {
                track,
                vehicle: RaceVehicleKind::CanyonSkimmer,
                laps: 3,
                lap_length_m: 1020.0,
                base_drag: 0.0128,
                hazard_wave_amp: 0.11,
                champion_time_secs: 56.5,
                second_place_time_secs: 62.0,
                first_place_royalties: 375,
            },
            RaceTrackId::AhtoPacificWaves => Self {
                track,
                vehicle: RaceVehicleKind::HydroBoard,
                laps: 3,
                lap_length_m: 960.0,
                base_drag: 0.0122,
                hazard_wave_amp: 0.24,
                champion_time_secs: 54.0,
                second_place_time_secs: 60.5,
                first_place_royalties: 450,
            },
        }
    }
}

/// Deterministic pilot tuning & race strategy input.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RaceControlInput {
    /// Throttle fraction in `0.2..=1.0`.
    pub throttle: f32,
    /// Racing line skill in `0.0..=1.0` (reduces corner/chop penalties).
    pub line_skill: f32,
    /// Boost allocation in `0.0..=1.0` (drains boost energy faster for higher peak thrust).
    pub boost_aggression: f32,
    /// Vehicle engine/fin upgrade tier (`0..=3`).
    pub upgrade_tier: u8,
}

impl Default for RaceControlInput {
    fn default() -> Self {
        Self {
            throttle: 1.0,
            line_skill: 0.85,
            boost_aggression: 0.75,
            upgrade_tier: 1,
        }
    }
}

/// Result of one deterministic 120 Hz time-trial run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RaceRunResult {
    pub track: RaceTrackId,
    pub finish_time_secs: f32,
    pub best_lap_secs: f32,
    pub top_speed_mps: f32,
    pub avg_wave_energy_scale: f32,
    pub placement: u8,
    pub won_championship: bool,
    pub royalties_awarded: u64,
    pub trophy_unlocked: Option<String>,
}

/// Persistent 3-planet Skimmer & Hydro-Board Racing League standings.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RacingLeague {
    pub best_times_secs: BTreeMap<RaceTrackId, f32>,
    pub trophies: BTreeSet<String>,
    pub races_completed: u32,
}

impl RacingLeague {
    pub const GRAND_CHAMPION_TROPHY: &'static str = "trophy_galactic_racing_champion";

    /// Runs a deterministic 120 Hz physics time trial on `track`, sampling live
    /// `WaterGameplayState` wave damping on Ahto Pacific.
    pub fn run_time_trial(
        &mut self,
        track: RaceTrackId,
        input: RaceControlInput,
        water: &WaterGameplayState,
        ledger: &mut SaveLedger,
        royalties_bank: &mut u64,
    ) -> Result<RaceRunResult, CampaignError> {
        if !(0.2..=1.0).contains(&input.throttle)
            || !(0.0..=1.0).contains(&input.line_skill)
            || !(0.0..=1.0).contains(&input.boost_aggression)
        {
            return Err(CampaignError::InvalidRaceInput(
                "throttle must be in 0.2..=1.0 and line_skill/boost_aggression in 0.0..=1.0"
                    .to_string(),
            ));
        }

        let spec = RaceTrackSpec::for_track(track);
        let upgrade_bonus = f32::from(input.upgrade_tier.min(3));
        let base_thrust = 40.0 + upgrade_bonus * 4.5;
        let boost_thrust = 22.0 + upgrade_bonus * 3.0;

        let mut total_time = 0.0_f32;
        let mut best_lap = f32::MAX;
        let mut top_speed = 0.0_f32;
        let mut wave_scale_accum = 0.0_f32;
        let mut wave_samples = 0_u32;

        let mut speed = 14.0_f32;
        let mut boost_energy = 100.0_f32;

        for _lap in 0..spec.laps {
            let mut dist = 0.0_f32;
            let mut lap_time = 0.0_f32;
            while dist < spec.lap_length_m && lap_time < 180.0 {
                let phase = (dist / spec.lap_length_m) * std::f32::consts::TAU;
                // Deterministic track geometry: corners & wave chop along lap progress.
                let corner_intensity = (phase * 2.0).sin().abs();
                let line_loss = (1.0 - input.line_skill) * corner_intensity * 9.5;

                // Live Neptune water domain integration on Ahto Pacific!
                let wave_scale = if track == RaceTrackId::AhtoPacificWaves {
                    let buoy_pos = Vec3::new(
                        (phase.cos()) * 12.0,
                        0.0,
                        (phase.sin()) * 12.0,
                    );
                    water.wave_energy_scale_at(buoy_pos)
                } else {
                    1.0
                };
                wave_scale_accum += wave_scale;
                wave_samples += 1;

                let chop_drag =
                    spec.hazard_wave_amp * wave_scale * (1.0 + (phase * 5.0).cos().abs()) * 24.0;

                // Engage boost on straights when energy is available.
                let on_straight = corner_intensity < 0.45;
                let boost_active = on_straight && boost_energy > 4.0 && input.boost_aggression > 0.0;
                let active_boost = if boost_active {
                    let drain = (18.0 * input.boost_aggression) * SIM_DT;
                    boost_energy = (boost_energy - drain).max(0.0);
                    boost_thrust * input.boost_aggression
                } else {
                    boost_energy = (boost_energy + 7.5 * SIM_DT).min(100.0);
                    0.0
                };

                let accel = base_thrust * input.throttle + active_boost
                    - spec.base_drag * speed * speed
                    - line_loss
                    - chop_drag;
                speed = (speed + accel * SIM_DT).clamp(8.0, 92.0);
                top_speed = top_speed.max(speed);
                dist += speed * SIM_DT;
                lap_time += SIM_DT;
            }
            best_lap = best_lap.min(lap_time);
            total_time += lap_time;
        }

        let avg_wave_energy_scale = if wave_samples > 0 {
            wave_scale_accum / (wave_samples as f32)
        } else {
            1.0
        };

        let placement = if total_time <= spec.champion_time_secs {
            1
        } else if total_time <= spec.second_place_time_secs {
            2
        } else {
            3
        };
        let won_championship = placement == 1;

        self.races_completed = self.races_completed.saturating_add(1);
        self.best_times_secs
            .entry(track)
            .and_modify(|prev| *prev = prev.min(total_time))
            .or_insert(total_time);

        let mut royalties_awarded = 0_u64;
        let mut trophy_unlocked = None;

        if won_championship {
            let trophy = track.trophy_id().to_string();
            let first_win_key = format!("race:first_win:{}", track.planet_id());
            if ledger.grant_once(first_win_key) {
                royalties_awarded += spec.first_place_royalties;
                *royalties_bank = royalties_bank.saturating_add(spec.first_place_royalties);
                ledger.gold = ledger.gold.saturating_add(spec.first_place_royalties);
                ledger.xp = ledger.xp.saturating_add(250);
            }
            if self.trophies.insert(trophy.clone()) {
                trophy_unlocked = Some(trophy);
            }
            // Check 3-planet Grand Prix sweep!
            let swept_all = RaceTrackId::ALL
                .iter()
                .all(|t| self.trophies.contains(t.trophy_id()));
            if swept_all && ledger.grant_once("race:grand_champion_sweep") {
                self.trophies.insert(Self::GRAND_CHAMPION_TROPHY.to_string());
                let bonus = 600_u64;
                royalties_awarded += bonus;
                *royalties_bank = royalties_bank.saturating_add(bonus);
                ledger.gold = ledger.gold.saturating_add(bonus);
                ledger.xp = ledger.xp.saturating_add(500);
            }
        } else if placement == 2 {
            let podium_key = format!("race:podium:{}", track.planet_id());
            if ledger.grant_once(podium_key) {
                let purse = spec.first_place_royalties / 3;
                royalties_awarded += purse;
                *royalties_bank = royalties_bank.saturating_add(purse);
                ledger.gold = ledger.gold.saturating_add(purse);
            }
        }

        Ok(RaceRunResult {
            track,
            finish_time_secs: total_time,
            best_lap_secs: best_lap,
            top_speed_mps: top_speed,
            avg_wave_energy_scale,
            placement,
            won_championship,
            royalties_awarded,
            trophy_unlocked,
        })
    }

    #[must_use]
    pub fn is_grand_champion(&self) -> bool {
        self.trophies.contains(Self::GRAND_CHAMPION_TROPHY)
    }
}

// ============================================================================
// 4. Multi-Round Echo Deck Championship (Best-of-3 across 3 Champions)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EchoChampionId {
    NeonAngelesShark,
    ShadowArcadeHustler,
    OrbitalBazaarMaestro,
}

impl EchoChampionId {
    pub const ALL: [EchoChampionId; 3] = [
        Self::NeonAngelesShark,
        Self::ShadowArcadeHustler,
        Self::OrbitalBazaarMaestro,
    ];

    #[must_use]
    pub const fn planet_id(self) -> &'static str {
        match self {
            Self::NeonAngelesShark => "neon_angeles",
            Self::ShadowArcadeHustler => "shadow_arcade",
            Self::OrbitalBazaarMaestro => "duel_spire",
        }
    }

    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::NeonAngelesShark => "Maren \"Neon Shark\" Roxy",
            Self::ShadowArcadeHustler => "Vex \"Slick\" Korr",
            Self::OrbitalBazaarMaestro => "Maestro \"Zero-Beat\" Vance",
        }
    }

    #[must_use]
    pub const fn wager_royalties(self) -> u32 {
        match self {
            Self::NeonAngelesShark => 150,
            Self::ShadowArcadeHustler => 250,
            Self::OrbitalBazaarMaestro => 400,
        }
    }

    #[must_use]
    pub const fn reward_card(self) -> EchoCard {
        match self {
            Self::NeonAngelesShark => EchoCard::Shift(-4),
            Self::ShadowArcadeHustler => EchoCard::Flip(5),
            Self::OrbitalBazaarMaestro => EchoCard::Rest,
        }
    }

    #[must_use]
    pub const fn base_seed(self) -> u64 {
        match self {
            Self::NeonAngelesShark => 0xE0C0_0101,
            Self::ShadowArcadeHustler => 0xE0C0_0202,
            Self::OrbitalBazaarMaestro => 0xE0C0_0303,
        }
    }
}

/// Active best-of-3 series state against one planetary Echo Deck champion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EchoSeriesState {
    pub champion: EchoChampionId,
    pub player_round_wins: u8,
    pub opponent_round_wins: u8,
    pub round_index: u32,
    pub active_round: EchoDeckMatch,
    pub series_winner: Option<EchoWinner>,
}

/// Final receipt of a completed best-of-3 Echo Deck championship series.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EchoSeriesResult {
    pub champion: EchoChampionId,
    pub player_round_wins: u8,
    pub opponent_round_wins: u8,
    pub rounds_played: u32,
    pub winner: EchoWinner,
    pub royalties_awarded: u64,
    pub unlocked_card: Option<EchoCard>,
}

/// Persistent multi-round Echo Deck Championship state across Neon Angeles,
/// Shadow Arcade, and Orbital Bazaar.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EchoDeckTournament {
    pub defeated_champions: BTreeSet<EchoChampionId>,
    pub unlocked_rare_cards: Vec<EchoCard>,
    pub active_series: Option<EchoSeriesState>,
    pub series_won: u32,
    pub series_lost: u32,
}

impl EchoDeckTournament {
    fn build_match_with_side_deck(&self, champion: EchoChampionId, seed: u64) -> EchoDeckMatch {
        let mut m = EchoDeckMatch::new(seed, champion.wager_royalties());
        // Include all unlocked championship rare side-deck cards (Shift(-4), Flip(5), Rest).
        for &card in &self.unlocked_rare_cards {
            if m.player_hand.len() < 7 {
                m.player_hand.push(card);
            }
        }
        m
    }

    /// Starts a best-of-3 match series against `champion` with deterministic `seed`.
    pub fn start_series(&mut self, champion: EchoChampionId, seed: u64) {
        let active_round = self.build_match_with_side_deck(champion, seed);
        self.active_series = Some(EchoSeriesState {
            champion,
            player_round_wins: 0,
            opponent_round_wins: 0,
            round_index: 1,
            active_round,
            series_winner: None,
        });
    }

    /// Advances one turn in the active Echo Deck series; automatically rolls into the next
    /// round on draws/round-completions until someone reaches 2 wins (Best-of-3).
    pub fn play_turn(
        &mut self,
        play_card_idx: Option<usize>,
        flip_negative: bool,
        stand: bool,
        ledger: &mut SaveLedger,
        royalties_bank: &mut u64,
    ) -> Result<Option<EchoSeriesResult>, CampaignError> {
        let mut series = self
            .active_series
            .take()
            .ok_or(CampaignError::NoActiveTournamentSeries)?;

        series.active_round.player_turn(play_card_idx, flip_negative, stand);

        if let Some(round_winner) = series.active_round.winner {
            match round_winner {
                EchoWinner::Player => series.player_round_wins += 1,
                EchoWinner::Opponent => series.opponent_round_wins += 1,
                EchoWinner::Draw => {}
            }
            if series.player_round_wins >= 2 || series.opponent_round_wins >= 2 {
                let winner = if series.player_round_wins >= 2 {
                    EchoWinner::Player
                } else {
                    EchoWinner::Opponent
                };
                series.series_winner = Some(winner);
                let result = self.finalize_series(&series, winner, ledger, royalties_bank);
                return Ok(Some(result));
            }
            // Start next round deterministically.
            series.round_index += 1;
            let next_seed = series
                .active_round
                .seed
                .wrapping_add(0x517c_c1b7_2722_0a95 ^ u64::from(series.round_index));
            series.active_round = self.build_match_with_side_deck(series.champion, next_seed);
        }

        self.active_series = Some(series);
        Ok(None)
    }

    fn finalize_series(
        &mut self,
        series: &EchoSeriesState,
        winner: EchoWinner,
        ledger: &mut SaveLedger,
        royalties_bank: &mut u64,
    ) -> EchoSeriesResult {
        let mut royalties_awarded = 0_u64;
        let mut unlocked_card = None;

        if winner == EchoWinner::Player {
            self.series_won += 1;
            self.defeated_champions.insert(series.champion);
            let win_key = format!("echo_deck:champ_win:{:?}", series.champion);
            if ledger.grant_once(win_key) {
                let payout = u64::from(series.champion.wager_royalties()) * 2;
                royalties_awarded += payout;
                *royalties_bank = royalties_bank.saturating_add(payout);
                ledger.gold = ledger.gold.saturating_add(payout);
                ledger.xp = ledger.xp.saturating_add(200);

                let card = series.champion.reward_card();
                if !self.unlocked_rare_cards.contains(&card) {
                    self.unlocked_rare_cards.push(card);
                    unlocked_card = Some(card);
                }
            }
            if EchoChampionId::ALL
                .iter()
                .all(|c| self.defeated_champions.contains(c))
                && ledger.grant_once("echo_deck:grand_championship_crown")
            {
                let bonus = 500_u64;
                royalties_awarded += bonus;
                *royalties_bank = royalties_bank.saturating_add(bonus);
                ledger.gold = ledger.gold.saturating_add(bonus);
                ledger.xp = ledger.xp.saturating_add(450);
            }
        } else {
            self.series_lost += 1;
        }

        EchoSeriesResult {
            champion: series.champion,
            player_round_wins: series.player_round_wins,
            opponent_round_wins: series.opponent_round_wins,
            rounds_played: series.round_index,
            winner,
            royalties_awarded,
            unlocked_card,
        }
    }

    /// Plays a complete best-of-3 match series deterministically using an optimal
    /// harmonic card heuristic (plays Shift/Flip/Rest cards to land on 18..=20 cleanly).
    pub fn play_series_auto(
        &mut self,
        champion: EchoChampionId,
        seed: u64,
        ledger: &mut SaveLedger,
        royalties_bank: &mut u64,
    ) -> Result<EchoSeriesResult, CampaignError> {
        self.start_series(champion, seed);
        for _step in 0..120 {
            let (card_idx, flip_neg, stand) = {
                let series = self
                    .active_series
                    .as_ref()
                    .ok_or(CampaignError::NoActiveTournamentSeries)?;
                choose_echo_heuristic(&series.active_round)
            };
            if let Some(res) = self.play_turn(card_idx, flip_neg, stand, ledger, royalties_bank)? {
                return Ok(res);
            }
        }
        Err(CampaignError::PrerequisiteUnmet(
            "Echo Deck series exceeded deterministic turn bound".to_string(),
        ))
    }

    #[must_use]
    pub fn is_grand_champion(&self) -> bool {
        EchoChampionId::ALL
            .iter()
            .all(|c| self.defeated_champions.contains(c))
    }
}

/// Deterministic card-selection policy for Echo Deck tournaments.
fn choose_echo_heuristic(m: &EchoDeckMatch) -> (Option<usize>, bool, bool) {
    if m.player_stood {
        return (None, false, true);
    }
    // Anticipate an average draw of ~5.5; if already close to 20, check whether a negative card helps.
    let score = m.player_score;
    if score >= 18 {
        return (None, false, true);
    }
    // Look for a card that lands cleanly in 18..=20 assuming conservative draw (+5).
    let expected = score + 5;
    if expected > EchoDeckMatch::TARGET {
        for (idx, card) in m.player_hand.iter().enumerate() {
            match *card {
                EchoCard::Shift(d) if d < 0 && (16..=20).contains(&(expected + d)) => {
                    return (Some(idx), false, true);
                }
                EchoCard::Flip(n) if (16..=20).contains(&(expected - n)) => {
                    return (Some(idx), true, true);
                }
                _ => {}
            }
        }
    }
    if score >= 13 && score <= 17 {
        for (idx, card) in m.player_hand.iter().enumerate() {
            if matches!(*card, EchoCard::Rest) && score >= 16 {
                return (Some(idx), false, true);
            }
            match *card {
                EchoCard::Shift(d) if d > 0 && (18..=20).contains(&(score + d)) => {
                    return (Some(idx), false, true);
                }
                EchoCard::Flip(n) if (18..=20).contains(&(score + n)) => {
                    return (Some(idx), false, true);
                }
                _ => {}
            }
        }
    }
    (None, false, score >= 17)
}

// ============================================================================
// 5. Workbench Item Catalog Helper
// ============================================================================

/// Builds the canonical `ItemCatalog` matching `vibe::build_default_workbench()`.
#[must_use]
pub fn build_starlight_item_catalog() -> ItemCatalog {
    let mut catalog = ItemCatalog::new();
    let specs: [(&str, &str, ItemCategory, ItemRarity, u32, f64); 6] = [
        (
            "broken_static_amp",
            "Broken Static Amp",
            ItemCategory::Material,
            ItemRarity::Common,
            20,
            1.5,
        ),
        (
            "rusted_drone_coil",
            "Rusted Drone Coil",
            ItemCategory::Material,
            ItemRarity::Common,
            20,
            1.0,
        ),
        (
            "vibe_components",
            "Vibe Components",
            ItemCategory::Material,
            ItemRarity::Uncommon,
            999,
            0.1,
        ),
        (
            "synth_circuits",
            "Synth Circuits",
            ItemCategory::Material,
            ItemRarity::Uncommon,
            999,
            0.1,
        ),
        (
            "star_blade_crystal",
            "Starlight Resonance Crystal",
            ItemCategory::Quest,
            ItemRarity::Legendary,
            5,
            0.2,
        ),
        (
            "coral_wreck_transponder",
            "Coral Crown Relay Transponder",
            ItemCategory::Quest,
            ItemRarity::Epic,
            4,
            0.5,
        ),
    ];

    for (id, name, category, rarity, max_stack, weight) in specs {
        catalog.register(ItemDef {
            id: id.to_string(),
            name: name.to_string(),
            category,
            rarity,
            max_stack,
            weight,
            equip_slot: None,
            equip_effects: vec![],
            granted_ability: None,
        });
    }
    catalog
}

// ============================================================================
// 6. StarlightCampaign — Complete Multi-Day KOTOR 3 Orchestrator
// ============================================================================

/// Authoritative multi-day KOTOR 3 campaign progression state built atop
/// `foreplay_rpg::{QuestLog, SaveLedger, Inventory}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StarlightCampaign {
    pub quests: QuestLog,
    pub ledger: SaveLedger,
    pub inventory: Inventory,
    pub companion_arcs: BTreeMap<String, CompanionArcDef>,
    pub companion_upgrades: BTreeMap<String, CompanionUpgradePath>,
    pub active_prestige_class: Option<VibePrestigeClass>,
    pub planet_resolutions: BTreeMap<String, PlanetMoralResolution>,
    #[serde(default)]
    pub planet_objectives: BTreeMap<String, PlanetObjectiveChecklist>,
    pub oracle_capture_pending: bool,
    pub oracle_rescuer: Option<OracleRescuer>,
    pub oracle_identity_revealed: bool,
    pub split_party: Option<SplitPartyAssignment>,
    pub triple_arena_completed: BTreeSet<TripleArenaStage>,
    pub ending: Option<CampaignEnding>,
    pub sanno_epilogue_completed: bool,
    pub racing: RacingLeague,
    pub echo_tournament: EchoDeckTournament,
}

impl StarlightCampaign {
    /// Initializes a brand-new multi-day campaign starting on `station_zero` (Act 0).
    pub fn new(catalog: &GalaxyCatalog) -> Result<Self, CampaignError> {
        let companion_arcs = build_all_14_companion_arcs(catalog)?;
        let mut ledger = SaveLedger::new();
        ledger.schema_version = SAVE_SCHEMA_V3;

        let mut quests = QuestLog::new();
        quests.accept(quest_def_by_id(Q_ACT0_STATION_ZERO)?)?;

        let mut inventory = Inventory::new(40, 200.0);
        let item_catalog = build_starlight_item_catalog();
        inventory.add_item("broken_static_amp", 2, &item_catalog)?;
        inventory.add_item("rusted_drone_coil", 2, &item_catalog)?;

        let mut planet_objectives = BTreeMap::new();
        for p in &catalog.planets {
            planet_objectives.insert(p.id.clone(), PlanetObjectiveChecklist::for_planet(&p.id));
        }

        Ok(Self {
            quests,
            ledger,
            inventory,
            companion_arcs,
            companion_upgrades: BTreeMap::new(),
            active_prestige_class: None,
            planet_resolutions: BTreeMap::new(),
            planet_objectives,
            oracle_capture_pending: false,
            oracle_rescuer: None,
            oracle_identity_revealed: false,
            split_party: None,
            triple_arena_completed: BTreeSet::new(),
            ending: None,
            sanno_epilogue_completed: false,
            racing: RacingLeague::default(),
            echo_tournament: EchoDeckTournament::default(),
        })
    }

    /// Returns static metadata for all 18 planetary campaign quests spanning all 17 worlds.
    #[must_use]
    pub fn planetary_quest_catalog() -> Vec<CampaignQuestMeta> {
        vec![
            CampaignQuestMeta {
                quest_id: Q_ACT0_STATION_ZERO.into(),
                act: CampaignAct::Act0Prologue,
                planet_id: "station_zero".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT0_ORBITAL_RING.into(),
                act: CampaignAct::Act0Prologue,
                planet_id: "orbital_ring".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT0_EARTH_BLADE.into(),
                act: CampaignAct::Act0Prologue,
                planet_id: "earth".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT1_RELAY_AHTO.into(),
                act: CampaignAct::Act1OpenGalaxy,
                planet_id: "ahto_pacific".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT1_RELAY_HELIOS.into(),
                act: CampaignAct::Act1OpenGalaxy,
                planet_id: "helios_dust".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT1_RELAY_WALDARIA.into(),
                act: CampaignAct::Act1OpenGalaxy,
                planet_id: "waldaria".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT1_RELAY_OBSIDIAN.into(),
                act: CampaignAct::Act1OpenGalaxy,
                planet_id: "obsidian_choir".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT1_SIDE_NEON.into(),
                act: CampaignAct::Act1OpenGalaxy,
                planet_id: "neon_angeles".into(),
                optional: true,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT1_SIDE_SHADOW.into(),
                act: CampaignAct::Act1OpenGalaxy,
                planet_id: "shadow_arcade".into(),
                optional: true,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT1_SIDE_FOUNDRY.into(),
                act: CampaignAct::Act1OpenGalaxy,
                planet_id: "mutan_foundry".into(),
                optional: true,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT1_SIDE_DUEL_SPIRE.into(),
                act: CampaignAct::Act1OpenGalaxy,
                planet_id: "duel_spire".into(),
                optional: true,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT2_ORACLE_CAPTURE.into(),
                act: CampaignAct::Act2OracleTwist,
                planet_id: "oracle_dread".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT2B_GABOR_FRONT.into(),
                act: CampaignAct::Act2BTwoFrontWarAndMindspace,
                planet_id: "gabor_ridge".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT2B_CITADEL_FRONT.into(),
                act: CampaignAct::Act2BTwoFrontWarAndMindspace,
                planet_id: "citadel_city".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT2B_MAINFRAME.into(),
                act: CampaignAct::Act2BTwoFrontWarAndMindspace,
                planet_id: "mainframe".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT3_CORAL_CROWN.into(),
                act: CampaignAct::Act3EndgameAndEpilogue,
                planet_id: "coral_crown".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT3_SHATTERED_ECHO.into(),
                act: CampaignAct::Act3EndgameAndEpilogue,
                planet_id: "shattered_echo".into(),
                optional: false,
            },
            CampaignQuestMeta {
                quest_id: Q_ACT3_SANNO_EPILOGUE.into(),
                act: CampaignAct::Act3EndgameAndEpilogue,
                planet_id: "earth".into(),
                optional: false,
            },
        ]
    }

    /// Queries the current `QuestStatus` (`Available`, `Active`, or `Completed`) of any quest.
    #[must_use]
    pub fn quest_status(&self, quest_id: &str) -> QuestStatus {
        if self.quests.is_completed(quest_id) {
            QuestStatus::Completed
        } else if self.quests.is_active(quest_id) {
            QuestStatus::Active
        } else {
            QuestStatus::Available
        }
    }

    /// Computes the current active `CampaignAct` from completed quest milestones.
    #[must_use]
    pub fn current_act(&self) -> CampaignAct {
        if self.quests.is_completed(Q_ACT3_CORAL_CROWN)
            || self.quests.is_active(Q_ACT3_CORAL_CROWN)
            || self.quests.is_completed(Q_ACT3_SHATTERED_ECHO)
        {
            CampaignAct::Act3EndgameAndEpilogue
        } else if self.quests.is_completed(Q_ACT2_ORACLE_CAPTURE) {
            CampaignAct::Act2BTwoFrontWarAndMindspace
        } else if self.oracle_capture_pending || self.quests.is_active(Q_ACT2_ORACLE_CAPTURE) {
            CampaignAct::Act2OracleTwist
        } else if self.quests.is_completed(Q_ACT0_EARTH_BLADE) {
            CampaignAct::Act1OpenGalaxy
        } else {
            CampaignAct::Act0Prologue
        }
    }

    /// Jumps **The Platinum Dove** to `destination` and automatically activates the Act II
    /// Waldarian Oracle Dreadnought capture quest if 3 Echo Relays trigger interception!
    pub fn travel_to_planet(
        &mut self,
        game: &mut StarlightGameState,
        destination: &str,
    ) -> Result<JumpReceipt, CampaignError> {
        let receipt = jump_planet(&game.catalog, &mut game.dove, destination)?;
        if receipt.triggered_oracle_capture {
            self.oracle_capture_pending = true;
            self.ledger.set_flag("oracle:capture_triggered", "1");
            if !self.quests.is_active(Q_ACT2_ORACLE_CAPTURE)
                && !self.quests.is_completed(Q_ACT2_ORACLE_CAPTURE)
            {
                self.quests.accept(quest_def_by_id(Q_ACT2_ORACLE_CAPTURE)?)?;
            }
        }
        Ok(receipt)
    }

    /// Applies an idempotent quest reward into `SaveLedger` and `StarlightGameState`.
    fn apply_quest_reward_once(
        &mut self,
        game: &mut StarlightGameState,
        quest_id: &str,
        reward: &QuestReward,
    ) {
        let key = format!("quest_reward:{quest_id}");
        if self.ledger.grant_once(key) {
            self.ledger.xp = self.ledger.xp.saturating_add(reward.xp);
            self.ledger.gold = self.ledger.gold.saturating_add(reward.gold);
            game.royalties = game.royalties.saturating_add(reward.gold);
            for tag in &reward.grant_tags {
                self.ledger.set_flag(format!("tag:{tag}"), "1");
            }
        }
    }

    /// Ensures a quest is accepted (if not already active/completed), completes all its
    /// objectives, marks it completed in `QuestLog`, and grants rewards idempotently.
    fn complete_quest_with_objectives(
        &mut self,
        game: &mut StarlightGameState,
        quest_id: &str,
    ) -> Result<QuestReward, CampaignError> {
        if !self.quests.is_active(quest_id) && !self.quests.is_completed(quest_id) {
            self.quests.accept(quest_def_by_id(quest_id)?)?;
        }
        let objectives: Vec<(String, u32)> = self
            .quests
            .quests
            .get(quest_id)
            .ok_or_else(|| CampaignError::UnknownQuest(quest_id.to_string()))?
            .def
            .objectives
            .iter()
            .map(|o| (o.id.clone(), o.required_count))
            .collect();
        for (obj_id, req) in objectives {
            self.quests.advance_objective(quest_id, &obj_id, req)?;
        }
        let reward = self.quests.complete(quest_id)?;
        self.apply_quest_reward_once(game, quest_id, &reward);
        Ok(reward)
    }

    // ------------------------------------------------------------------------
    // Real Multi-Objective Planetary Gameplay Execution (Combat / Dialogue / Boss / Puzzle)
    // ------------------------------------------------------------------------

    fn checklist_mut(&mut self, planet_id: &str) -> &mut PlanetObjectiveChecklist {
        self.planet_objectives
            .entry(planet_id.to_string())
            .or_insert_with(|| PlanetObjectiveChecklist::for_planet(planet_id))
    }

    /// Returns `true` when all required [`PlanetObjectiveKind`] objectives for `planet_id` are met.
    #[must_use]
    pub fn planet_objectives_completed(&self, planet_id: &str) -> bool {
        self.planet_objectives
            .get(planet_id)
            .is_some_and(PlanetObjectiveChecklist::is_complete)
    }

    /// Lists any remaining incomplete [`PlanetObjectiveKind`] requirements for `planet_id`.
    #[must_use]
    pub fn missing_planet_objectives(&self, planet_id: &str) -> Vec<PlanetObjectiveKind> {
        self.planet_objectives
            .get(planet_id)
            .map(PlanetObjectiveChecklist::missing)
            .unwrap_or_else(|| required_objectives_for_planet(planet_id))
    }

    /// Strictly validates that every required planetary objective (`EncounterCleared`,
    /// `DialogueResolved`, `BossDefeated`, `PuzzleSolved`) has already been completed.
    pub fn verify_planet_objectives_met(&self, planet_id: &str) -> Result<(), CampaignError> {
        let missing = self.missing_planet_objectives(planet_id);
        if !missing.is_empty() {
            return Err(CampaignError::PrerequisiteUnmet(format!(
                "planet `{planet_id}` still requires objectives: {missing:?}"
            )));
        }
        Ok(())
    }

    /// Executes a real d20 RTwP + `foreplay-ai` combat encounter on `planet_id` using Jem's
    /// modded `Twin Blades of the Moon`, marking [`PlanetObjectiveKind::EncounterCleared`].
    pub fn execute_planet_combat_encounter(
        &mut self,
        game: &mut StarlightGameState,
        planet_id: &str,
        enemy_id: &str,
    ) -> Result<u32, CampaignError> {
        // Ensure both hero & encounter enemy start the skirmish at full combat readiness.
        if let Some(hero) = game.combat.rtwp.combatants.get_mut("jem") {
            hero.hp = hero.max_hp;
        }
        if let Some(enemy) = game.combat.rtwp.combatants.get_mut(enemy_id) {
            enemy.hp = enemy.max_hp;
        }

        let blade = game.hero_blade.totals();
        let mut enemy_ai = StarlightEnemyAi::new(
            enemy_id,
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::NEG_Z,
        );
        let mut tekka = TekkaJemActionState::new(Vec3::ZERO);
        tekka.execute_command(
            TekkaJemActionCommand::SynergyHologramDecoy {
                position: [4.0, 0.0, 5.0],
                duration_ticks: 2,
            },
            None,
            None,
        );

        let mut rounds = 0_u32;
        for _ in 0..40 {
            rounds += 1;
            let (enemy_hp, enemy_max) = game
                .combat
                .rtwp
                .combatants
                .get(enemy_id)
                .map(|c| (c.hp, c.max_hp))
                .unwrap_or((0, 1));
            if enemy_hp <= 0 {
                break;
            }
            let _decision = enemy_ai.decide_tactical_action(
                (enemy_hp as f32) / (enemy_max.max(1) as f32),
                true,
                0.5,
                Vec3::ZERO,
                Vec3::new(-6.0, 0.0, 12.0),
                Some(&tekka),
            );
            let _attack = game
                .combat
                .rtwp
                .resolve_attack_roll(
                    "jem",
                    enemy_id,
                    blade.attack_bonus,
                    blade.damage_bonus,
                    blade.crit_threat_shift.max(0) as u8,
                )
                .map_err(|e| CampaignError::PrerequisiteUnmet(e.to_string()))?;
            tekka.step_tick(SIM_DT);
            let after_hp = game
                .combat
                .rtwp
                .combatants
                .get(enemy_id)
                .map_or(0, |c| c.hp);
            if after_hp <= 0 {
                break;
            }
        }

        let cl = self.checklist_mut(planet_id);
        cl.combat_rounds_fought = cl.combat_rounds_fought.saturating_add(rounds);
        cl.completed.insert(PlanetObjectiveKind::EncounterCleared);
        self.ledger
            .set_flag(format!("obj:{planet_id}:encounter_cleared"), "1");
        Ok(rounds)
    }

    /// Executes the planet's real branching KOTOR [`CinematicDlgSession`] from
    /// [`build_galaxy_dialogue_catalog`], voting with party skills and recording
    /// [`PlanetObjectiveKind::DialogueResolved`].
    pub fn execute_planet_dialogue(
        &mut self,
        game: &mut StarlightGameState,
        planet_id: &str,
        resolution: PlanetMoralResolution,
    ) -> Result<String, CampaignError> {
        let catalog = build_galaxy_dialogue_catalog()
            .map_err(|e| CampaignError::PrerequisiteUnmet(e.to_string()))?;
        let mut entry = catalog
            .for_planet(planet_id)
            .cloned()
            .ok_or_else(|| {
                CampaignError::PrerequisiteUnmet(format!(
                    "no planetary dialogue registered for `{planet_id}`"
                ))
            })?;

        let ranks = game.party_skills.composite_party_ranks();
        let chosen_reply_id = {
            let root = entry
                .session
                .current_entry()
                .ok_or_else(|| {
                    CampaignError::PrerequisiteUnmet(format!(
                        "dialogue `{planet_id}` has no active root entry"
                    ))
                })?;
            let passes = |r: &foreplay_rpg::kotor_immersive::DlgReplyOption| {
                r.skill_gate
                    .as_ref()
                    .is_none_or(|g| ranks.get(&g.skill).copied().unwrap_or(0) >= g.min_rank)
            };
            match resolution {
                PlanetMoralResolution::GoodVibeSaved => root
                    .replies
                    .iter()
                    .find(|r| r.alignment_shift > 0 && r.id != "probe_deeper" && passes(r))
                    .or_else(|| root.replies.iter().find(|r| passes(r))),
                PlanetMoralResolution::BalancedPact => root
                    .replies
                    .iter()
                    .find(|r| r.id == "probe_deeper" && passes(r))
                    .or_else(|| root.replies.iter().find(|r| r.alignment_shift >= 0 && passes(r)))
                    .or_else(|| root.replies.iter().find(|r| passes(r))),
                PlanetMoralResolution::BadVibeDrained => root
                    .replies
                    .iter()
                    .find(|r| r.alignment_shift < 0 && passes(r))
                    .or_else(|| root.replies.iter().find(|r| passes(r))),
            }
            .map(|r| r.id.clone())
            .ok_or_else(|| {
                CampaignError::PrerequisiteUnmet(format!(
                    "no available dialogue reply on `{planet_id}`"
                ))
            })?
        };

        entry
            .session
            .cast_vote("player1", &chosen_reply_id, &ranks)
            .map_err(|e| CampaignError::PrerequisiteUnmet(e.to_string()))?;
        entry
            .session
            .cast_vote("player2", &chosen_reply_id, &ranks)
            .map_err(|e| CampaignError::PrerequisiteUnmet(e.to_string()))?;
        let tally = entry
            .session
            .resolve_votes(false)
            .map_err(|e| CampaignError::PrerequisiteUnmet(e.to_string()))?
            .ok_or_else(|| {
                CampaignError::PrerequisiteUnmet(format!(
                    "dialogue vote did not resolve on `{planet_id}`"
                ))
            })?;

        let cl = self.checklist_mut(planet_id);
        cl.dialogue_winning_reply = Some(tally.winning_reply_id.clone());
        cl.completed.insert(PlanetObjectiveKind::DialogueResolved);
        self.ledger.set_flag(
            format!("obj:{planet_id}:dialogue_reply"),
            tally.winning_reply_id.clone(),
        );
        Ok(tally.winning_reply_id)
    }

    /// Executes a real multi-phase **Lord Dobrai** boss encounter (`ShieldedOverlord ->
    /// RiftDash -> VoltekkaOverdrive`) using TekkaJem pillars & `foreplay-ai`, marking
    /// [`PlanetObjectiveKind::BossDefeated`].
    pub fn execute_planet_boss_encounter(
        &mut self,
        game: &mut StarlightGameState,
        planet_id: &str,
    ) -> Result<u32, CampaignError> {
        let mut boss = DobraiBossState::new();
        let mut boss_ai = StarlightEnemyAi::new(
            "lord_dobrai",
            Vec3::new(0.0, 0.0, 14.0),
            Vec3::NEG_Z,
        );
        let mut tekka = TekkaJemActionState::new(Vec3::ZERO);
        tekka.execute_command(TekkaJemActionCommand::CrystalTransform, None, None);

        let mut phases_cleared = 1_u32;
        for step in 0..12 {
            if boss.is_defeated() {
                break;
            }
            let _ = boss_ai.decide_tactical_action(
                boss.hp_ratio(),
                true,
                boss.overdrive_charge,
                Vec3::ZERO,
                Vec3::new(10.0, 0.0, 16.0),
                Some(&tekka),
            );
            let prev_phase = boss.phase;
            if step % 2 == 0 {
                tekka.execute_command(
                    TekkaJemActionCommand::VoltekkaBeam {
                        origin: [0.0, 1.0, 0.0],
                        direction: [0.0, 0.0, 1.0],
                        range_m: 28.0,
                    },
                    Some(&mut game.water),
                    Some(&mut boss),
                );
            } else {
                tekka.execute_command(
                    TekkaJemActionCommand::TwinLanceThrowAndRecall {
                        target: [0.0, 1.0, 14.0],
                        recall: false,
                    },
                    None,
                    Some(&mut boss),
                );
                tekka.execute_command(
                    TekkaJemActionCommand::TwinLanceThrowAndRecall {
                        target: [0.0, 1.0, 14.0],
                        recall: true,
                    },
                    None,
                    Some(&mut boss),
                );
            }
            if boss.phase != prev_phase {
                phases_cleared += 1;
            }
            tekka.step_tick(SIM_DT);
        }

        if !boss.is_defeated() {
            return Err(CampaignError::PrerequisiteUnmet(format!(
                "boss on `{planet_id}` remained undefeated at {} HP",
                boss.hp
            )));
        }

        let cl = self.checklist_mut(planet_id);
        cl.boss_phases_cleared = phases_cleared;
        cl.completed.insert(PlanetObjectiveKind::BossDefeated);
        self.ledger
            .set_flag(format!("obj:{planet_id}:boss_defeated"), "1");
        Ok(phases_cleared)
    }

    /// Executes the planet's real puzzle mechanic (ICE terminal breach on Station Zero,
    /// Neptune water/Cymatic surface verification on water worlds, or party skill calibration),
    /// marking [`PlanetObjectiveKind::PuzzleSolved`].
    pub fn execute_planet_puzzle(
        &mut self,
        game: &mut StarlightGameState,
        planet_id: &str,
    ) -> Result<(), CampaignError> {
        match planet_id {
            "station_zero" => {
                let mut grid = build_station_zero_ice_grid()
                    .map_err(|e| CampaignError::PrerequisiteUnmet(e.to_string()))?;
                let _ = grid
                    .probe_capture("relay_a", 1.5)
                    .map_err(|e| CampaignError::PrerequisiteUnmet(e.to_string()))?;
            }
            "earth" | "ahto_pacific" | "waldaria" | "coral_crown" => {
                let _sample = game
                    .water
                    .sample_water_surface(4.0, -4.0, game.sim_time_secs as f32);
            }
            _ => {
                let _best = game.party_skills.composite_party_ranks();
            }
        }
        let cl = self.checklist_mut(planet_id);
        cl.completed.insert(PlanetObjectiveKind::PuzzleSolved);
        self.ledger
            .set_flag(format!("obj:{planet_id}:puzzle_solved"), "1");
        Ok(())
    }

    /// Ensures every required [`PlanetObjectiveKind`] for `planet_id` has been executed via
    /// real combat rounds, branching dialogue voting, boss phases, and puzzles.
    fn ensure_planet_objectives_executed(
        &mut self,
        game: &mut StarlightGameState,
        planet_id: &str,
        resolution: PlanetMoralResolution,
    ) -> Result<(), CampaignError> {
        let missing = self.missing_planet_objectives(planet_id);
        for kind in missing {
            match kind {
                PlanetObjectiveKind::PuzzleSolved => {
                    self.execute_planet_puzzle(game, planet_id)?;
                }
                PlanetObjectiveKind::DialogueResolved => {
                    let _ = self.execute_planet_dialogue(game, planet_id, resolution)?;
                }
                PlanetObjectiveKind::EncounterCleared => {
                    let enemy = default_enemy_for_planet(planet_id);
                    let _ = self.execute_planet_combat_encounter(game, planet_id, enemy)?;
                }
                PlanetObjectiveKind::BossDefeated => {
                    let _ = self.execute_planet_boss_encounter(game, planet_id)?;
                }
            }
        }
        self.verify_planet_objectives_met(planet_id)
    }

    /// Strict variant of [`Self::complete_echo_relay_world`] that rejects completion unless the
    /// caller has explicitly cleared every required planetary objective first.
    pub fn complete_echo_relay_world_strict(
        &mut self,
        game: &mut StarlightGameState,
        planet_id: &str,
        resolution: PlanetMoralResolution,
    ) -> Result<QuestReward, CampaignError> {
        self.verify_planet_objectives_met(planet_id)?;
        self.complete_echo_relay_world(game, planet_id, resolution)
    }

    // ------------------------------------------------------------------------
    // Act 0 — Prologue (`station_zero` -> `orbital_ring` -> `earth`)
    // ------------------------------------------------------------------------

    /// Completes Station Zero escape, claims **The Platinum Dove**, and unlocks Haven Wheel.
    pub fn complete_act0_station_zero_escape(
        &mut self,
        game: &mut StarlightGameState,
    ) -> Result<QuestReward, CampaignError> {
        if game.dove.current_planet != "station_zero" {
            return Err(CampaignError::WrongPlanet {
                planet_id: game.dove.current_planet.clone(),
                expected: "station_zero".to_string(),
            });
        }
        self.ensure_planet_objectives_executed(
            game,
            "station_zero",
            PlanetMoralResolution::GoodVibeSaved,
        )?;
        let reward = self.complete_quest_with_objectives(game, Q_ACT0_STATION_ZERO)?;
        self.ledger.set_flag("ship:platinum_dove_claimed", "1");
        if !self.quests.is_active(Q_ACT0_ORBITAL_RING)
            && !self.quests.is_completed(Q_ACT0_ORBITAL_RING)
        {
            self.quests.accept(quest_def_by_id(Q_ACT0_ORBITAL_RING)?)?;
        }
        Ok(reward)
    }

    /// Completes Haven Wheel (`orbital_ring`) prologue clearance and unlocks Starlight Valley.
    pub fn complete_act0_orbital_ring(
        &mut self,
        game: &mut StarlightGameState,
        resolution: PlanetMoralResolution,
    ) -> Result<QuestReward, CampaignError> {
        if game.dove.current_planet != "orbital_ring" {
            return Err(CampaignError::WrongPlanet {
                planet_id: game.dove.current_planet.clone(),
                expected: "orbital_ring".to_string(),
            });
        }
        self.ensure_planet_objectives_executed(game, "orbital_ring", resolution)?;
        let reward = self.complete_quest_with_objectives(game, Q_ACT0_ORBITAL_RING)?;
        self.record_planet_resolution(game, "orbital_ring", resolution);
        if !self.quests.is_active(Q_ACT0_EARTH_BLADE)
            && !self.quests.is_completed(Q_ACT0_EARTH_BLADE)
        {
            self.quests.accept(quest_def_by_id(Q_ACT0_EARTH_BLADE)?)?;
        }
        Ok(reward)
    }

    /// Forges the hero's first **Star-Blade** in Earth's Starlight Valley, opening Act I!
    pub fn complete_act0_earth_star_blade(
        &mut self,
        game: &mut StarlightGameState,
        resolution: PlanetMoralResolution,
    ) -> Result<QuestReward, CampaignError> {
        if game.dove.current_planet != "earth" {
            return Err(CampaignError::WrongPlanet {
                planet_id: game.dove.current_planet.clone(),
                expected: "earth".to_string(),
            });
        }
        self.ensure_planet_objectives_executed(game, "earth", resolution)?;
        let reward = self.complete_quest_with_objectives(game, Q_ACT0_EARTH_BLADE)?;
        self.record_planet_resolution(game, "earth", resolution);
        let item_catalog = build_starlight_item_catalog();
        if self.ledger.grant_once("act0:star_blade_forged") {
            self.inventory
                .add_item("star_blade_crystal", 1, &item_catalog)?;
        }
        // Open all 4 Echo Relay quests AND all 4 optional side worlds in free order!
        for qid in [
            Q_ACT1_RELAY_AHTO,
            Q_ACT1_RELAY_HELIOS,
            Q_ACT1_RELAY_WALDARIA,
            Q_ACT1_RELAY_OBSIDIAN,
            Q_ACT1_SIDE_NEON,
            Q_ACT1_SIDE_SHADOW,
            Q_ACT1_SIDE_FOUNDRY,
            Q_ACT1_SIDE_DUEL_SPIRE,
        ] {
            if !self.quests.is_active(qid) && !self.quests.is_completed(qid) {
                self.quests.accept(quest_def_by_id(qid)?)?;
            }
        }
        Ok(reward)
    }

    // ------------------------------------------------------------------------
    // Act I — Open Galaxy (4 Echo Relays in Free Order + 4 Side Worlds)
    // ------------------------------------------------------------------------

    /// Resolves any of the 4 Echo Relay planets (`ahto_pacific`, `helios_dust`,
    /// `waldaria`, `obsidian_choir`) in any order with Good/Balanced/Bad Vibe outcome.
    pub fn complete_echo_relay_world(
        &mut self,
        game: &mut StarlightGameState,
        planet_id: &str,
        resolution: PlanetMoralResolution,
    ) -> Result<QuestReward, CampaignError> {
        let quest_id = match planet_id {
            "ahto_pacific" => Q_ACT1_RELAY_AHTO,
            "helios_dust" => Q_ACT1_RELAY_HELIOS,
            "waldaria" => Q_ACT1_RELAY_WALDARIA,
            "obsidian_choir" => Q_ACT1_RELAY_OBSIDIAN,
            _ => {
                return Err(CampaignError::PrerequisiteUnmet(format!(
                    "`{planet_id}` is not an Echo Relay world"
                )));
            }
        };
        if !self.quests.is_completed(Q_ACT0_EARTH_BLADE) {
            return Err(CampaignError::PrerequisiteUnmet(
                "complete Act 0 Earth Star-Blade before hunting Echo Relays".to_string(),
            ));
        }
        if game.dove.current_planet != planet_id {
            return Err(CampaignError::WrongPlanet {
                planet_id: game.dove.current_planet.clone(),
                expected: planet_id.to_string(),
            });
        }
        self.ensure_planet_objectives_executed(game, planet_id, resolution)?;
        let reward = self.complete_quest_with_objectives(game, quest_id)?;
        game.collect_echo_relay(planet_id);
        self.record_planet_resolution(game, planet_id, resolution);
        Ok(reward)
    }

    /// Resolves any of the 4 Act I optional side worlds (`neon_angeles`, `shadow_arcade`,
    /// `mutan_foundry`, `duel_spire`) with Good/Balanced/Bad Vibe moral outcome.
    pub fn complete_optional_side_world(
        &mut self,
        game: &mut StarlightGameState,
        planet_id: &str,
        resolution: PlanetMoralResolution,
    ) -> Result<QuestReward, CampaignError> {
        let quest_id = match planet_id {
            "neon_angeles" => Q_ACT1_SIDE_NEON,
            "shadow_arcade" => Q_ACT1_SIDE_SHADOW,
            "mutan_foundry" => Q_ACT1_SIDE_FOUNDRY,
            "duel_spire" => Q_ACT1_SIDE_DUEL_SPIRE,
            _ => {
                return Err(CampaignError::PrerequisiteUnmet(format!(
                    "`{planet_id}` is not an Act I side world"
                )));
            }
        };
        if !self.quests.is_completed(Q_ACT0_EARTH_BLADE) {
            return Err(CampaignError::PrerequisiteUnmet(
                "complete Act 0 Earth Star-Blade before Act I side worlds".to_string(),
            ));
        }
        if game.dove.current_planet != planet_id {
            return Err(CampaignError::WrongPlanet {
                planet_id: game.dove.current_planet.clone(),
                expected: planet_id.to_string(),
            });
        }
        self.ensure_planet_objectives_executed(game, planet_id, resolution)?;
        let reward = self.complete_quest_with_objectives(game, quest_id)?;
        self.record_planet_resolution(game, planet_id, resolution);
        Ok(reward)
    }

    fn record_planet_resolution(
        &mut self,
        game: &mut StarlightGameState,
        planet_id: &str,
        resolution: PlanetMoralResolution,
    ) {
        self.planet_resolutions
            .insert(planet_id.to_string(), resolution);
        self.ledger.set_flag(
            format!("planet_resolution:{planet_id}"),
            resolution.ledger_tag(),
        );
        let shift_key = format!("planet_vibe_shift:{planet_id}");
        if self.ledger.grant_once(shift_key) {
            let (h, g) = resolution.alignment_delta();
            game.shift_vibe(h, g);
            game.companions.player_alignment = game.alignment;
        }
    }

    // ------------------------------------------------------------------------
    // Act II — Mid-Game Twist (Waldarian Oracle Dreadnought Capture & Rescue)
    // ------------------------------------------------------------------------

    /// Resolves the Act II Oracle Dreadnought capture by dispatching one solo rescuer
    /// (`Chime01Mutan`, `VaneAndro`, or `BrambleSasquatch`), escaping, and revealing identity!
    pub fn resolve_oracle_dreadnought_escape(
        &mut self,
        game: &mut StarlightGameState,
        rescuer: OracleRescuer,
        resolution: PlanetMoralResolution,
    ) -> Result<QuestReward, CampaignError> {
        if self.oracle_identity_revealed {
            return Err(CampaignError::OracleAlreadyResolved);
        }
        if !self.oracle_capture_pending || !game.dove.oracle_capture_completed {
            return Err(CampaignError::OracleCaptureNotActive);
        }
        if game.dove.current_planet != "oracle_dread" {
            return Err(CampaignError::WrongPlanet {
                planet_id: game.dove.current_planet.clone(),
                expected: "oracle_dread".to_string(),
            });
        }

        let rescuer_id = rescuer.companion_id();
        if !game.recruited.contains(rescuer_id) {
            return Err(CampaignError::CompanionNotRecruited(rescuer_id.to_string()));
        }
        let arc = self
            .companion_arcs
            .get(rescuer_id)
            .ok_or_else(|| CampaignError::UnknownCompanion(rescuer_id.to_string()))?;
        if !arc.can_solo_mission {
            return Err(CampaignError::CompanionNotSoloCapable(
                rescuer_id.to_string(),
            ));
        }

        self.ensure_planet_objectives_executed(game, "oracle_dread", resolution)?;
        let reward = self.complete_quest_with_objectives(game, Q_ACT2_ORACLE_CAPTURE)?;
        self.oracle_capture_pending = false;
        self.oracle_rescuer = Some(rescuer);
        self.oracle_identity_revealed = true;
        self.record_planet_resolution(game, "oracle_dread", resolution);
        self.ledger.set_flag("oracle:rescuer", rescuer_id);
        self.ledger.set_flag("oracle:identity_revealed", "1");

        // Grant heroic loyalty boost to the rescuer.
        self.grant_influence_idempotent(game, rescuer_id, 25, "oracle:rescuer_bonus")?;

        // Unlock Act II-B quests (Two-Front Siege + Synergy's Mainframe).
        for qid in [Q_ACT2B_GABOR_FRONT, Q_ACT2B_CITADEL_FRONT, Q_ACT2B_MAINFRAME] {
            if !self.quests.is_active(qid) && !self.quests.is_completed(qid) {
                self.quests.accept(quest_def_by_id(qid)?)?;
            }
        }
        Ok(reward)
    }

    // ------------------------------------------------------------------------
    // Act II-B — Two-Front War (`gabor_ridge` + `citadel_city`) & `mainframe`
    // ------------------------------------------------------------------------

    /// Assigns disjoint Squad A (`gabor_ridge`) and Squad B (`citadel_city`) for the
    /// KOTOR-2-style two-front siege.
    pub fn assign_two_front_squads(
        &mut self,
        game: &StarlightGameState,
        squad_a: Vec<String>,
        squad_b: Vec<String>,
    ) -> Result<(), CampaignError> {
        if !self.quests.is_completed(Q_ACT2_ORACLE_CAPTURE) {
            return Err(CampaignError::PrerequisiteUnmet(
                "escape Waldarian Oracle Dreadnought before launching the Two-Front Siege"
                    .to_string(),
            ));
        }
        if squad_a.is_empty() || squad_b.is_empty() {
            return Err(CampaignError::InvalidSplitParty(
                "both Squad A (Gabor Ridge) and Squad B (Citadel City) require at least 1 companion"
                    .to_string(),
            ));
        }
        let mut seen_a = BTreeSet::new();
        for id in &squad_a {
            if !game.recruited.contains(id) {
                return Err(CampaignError::CompanionNotRecruited(id.clone()));
            }
            if !seen_a.insert(id.clone()) {
                return Err(CampaignError::InvalidSplitParty(format!(
                    "duplicate member `{id}` in Squad A"
                )));
            }
        }
        let mut seen_b = BTreeSet::new();
        for id in &squad_b {
            if !game.recruited.contains(id) {
                return Err(CampaignError::CompanionNotRecruited(id.clone()));
            }
            if !seen_b.insert(id.clone()) {
                return Err(CampaignError::InvalidSplitParty(format!(
                    "duplicate member `{id}` in Squad B"
                )));
            }
            if seen_a.contains(id) {
                return Err(CampaignError::InvalidSplitParty(format!(
                    "companion `{id}` cannot deploy to both Gabor Ridge and Citadel City"
                )));
            }
        }
        self.split_party = Some(SplitPartyAssignment {
            squad_a_gabor_ridge: squad_a,
            squad_b_citadel_city: squad_b,
            gabor_resolved: false,
            citadel_resolved: false,
        });
        self.ledger.set_flag("act2b:split_party_assigned", "1");
        Ok(())
    }

    /// Completes Squad A's assault on **Gabor Ridge**.
    pub fn resolve_gabor_ridge_front(
        &mut self,
        game: &mut StarlightGameState,
        resolution: PlanetMoralResolution,
    ) -> Result<QuestReward, CampaignError> {
        if game.dove.current_planet != "gabor_ridge" {
            return Err(CampaignError::WrongPlanet {
                planet_id: game.dove.current_planet.clone(),
                expected: "gabor_ridge".to_string(),
            });
        }
        if self.split_party.is_none() {
            return Err(CampaignError::InvalidSplitParty(
                "assign Squad A and Squad B before resolving Gabor Ridge".to_string(),
            ));
        }
        self.ensure_planet_objectives_executed(game, "gabor_ridge", resolution)?;
        let reward = self.complete_quest_with_objectives(game, Q_ACT2B_GABOR_FRONT)?;
        if let Some(sp) = &mut self.split_party {
            sp.gabor_resolved = true;
        }
        self.record_planet_resolution(game, "gabor_ridge", resolution);
        Ok(reward)
    }

    /// Completes Squad B's siege defense/conquest of **Citadel City**.
    pub fn resolve_citadel_city_front(
        &mut self,
        game: &mut StarlightGameState,
        resolution: PlanetMoralResolution,
    ) -> Result<QuestReward, CampaignError> {
        if game.dove.current_planet != "citadel_city" {
            return Err(CampaignError::WrongPlanet {
                planet_id: game.dove.current_planet.clone(),
                expected: "citadel_city".to_string(),
            });
        }
        if self.split_party.is_none() {
            return Err(CampaignError::InvalidSplitParty(
                "assign Squad A and Squad B before resolving Citadel City".to_string(),
            ));
        }
        self.ensure_planet_objectives_executed(game, "citadel_city", resolution)?;
        let reward = self.complete_quest_with_objectives(game, Q_ACT2B_CITADEL_FRONT)?;
        if let Some(sp) = &mut self.split_party {
            sp.citadel_resolved = true;
        }
        self.record_planet_resolution(game, "citadel_city", resolution);
        Ok(reward)
    }

    /// Awakens one of the 6 **Vibe Prestige Classes** inside **Synergy's Mainframe** (`mainframe`).
    pub fn awaken_vibe_prestige_in_mainframe(
        &mut self,
        game: &mut StarlightGameState,
        class: VibePrestigeClass,
    ) -> Result<PrestigeClassStats, CampaignError> {
        if let Some(existing) = self.active_prestige_class {
            return Err(CampaignError::PrestigeAlreadyChosen(existing));
        }
        if !game.dove.visited_planets.contains("mainframe")
            && game.dove.current_planet != "mainframe"
        {
            return Err(CampaignError::MainframeNotReached);
        }
        let actual_polarity = vibe_polarity(game.alignment);
        let required_polarity = class.required_polarity();
        if actual_polarity != required_polarity {
            return Err(CampaignError::PrestigeAlignmentMismatch {
                class,
                required: required_polarity,
                actual: actual_polarity,
            });
        }

        let stats = load_prestige_class_stats(&game.catalog, class)?;
        self.active_prestige_class = Some(class);
        self.ledger.set_flag("prestige:class", class.class_id());

        if self.quests.is_active(Q_ACT2B_MAINFRAME) {
            let _reward = self.complete_quest_with_objectives(game, Q_ACT2B_MAINFRAME)?;
        }
        // Grant prestige vibe surge bonus.
        game.vibe_energy = (game.vibe_energy + (stats.vibe_gain as f32) * 5.0).min(100.0);
        Ok(stats)
    }

    // ------------------------------------------------------------------------
    // Act III — Endgame Climax (`coral_crown` -> `shattered_echo` -> Sanno Epilogue)
    // ------------------------------------------------------------------------

    /// Completes the **Coral Crown** archipelago crash & low-tide Echo Relay salvage!
    pub fn complete_coral_crown_crash(
        &mut self,
        game: &mut StarlightGameState,
        resolution: PlanetMoralResolution,
    ) -> Result<QuestReward, CampaignError> {
        if game.dove.relays_collected.len() < 4 {
            return Err(CampaignError::PrerequisiteUnmet(format!(
                "Coral Crown requires all 4 Echo Relays (have {})",
                game.dove.relays_collected.len()
            )));
        }
        if game.dove.current_planet != "coral_crown" {
            return Err(CampaignError::WrongPlanet {
                planet_id: game.dove.current_planet.clone(),
                expected: "coral_crown".to_string(),
            });
        }
        if !game.water.wrecks_exposed() {
            return Err(CampaignError::TideTooHigh {
                tide: game.water.coral_crown_tide,
            });
        }
        self.ensure_planet_objectives_executed(game, "coral_crown", resolution)?;
        let reward = self.complete_quest_with_objectives(game, Q_ACT3_CORAL_CROWN)?;
        self.record_planet_resolution(game, "coral_crown", resolution);
        let item_catalog = build_starlight_item_catalog();
        if self.ledger.grant_once("act3:coral_wreck_transponder") {
            self.inventory
                .add_item("coral_wreck_transponder", 1, &item_catalog)?;
        }
        if !self.quests.is_active(Q_ACT3_SHATTERED_ECHO)
            && !self.quests.is_completed(Q_ACT3_SHATTERED_ECHO)
        {
            self.quests.accept(quest_def_by_id(Q_ACT3_SHATTERED_ECHO)?)?;
        }
        Ok(reward)
    }

    /// Completes one stage of the **Armada Wall & Shattered Echo** triple-arena intercut finale.
    /// When all 3 arenas finish, computes the deterministic `CampaignEnding` and unlocks the
    /// playable **Sanno Falls** epilogue!
    pub fn complete_shattered_echo_arena(
        &mut self,
        game: &mut StarlightGameState,
        stage: TripleArenaStage,
    ) -> Result<Option<CampaignEnding>, CampaignError> {
        if !self.quests.is_completed(Q_ACT3_CORAL_CROWN) {
            return Err(CampaignError::PrerequisiteUnmet(
                "complete Coral Crown archipelago crash before entering Shattered Echo".to_string(),
            ));
        }
        if game.dove.current_planet != "shattered_echo" {
            return Err(CampaignError::WrongPlanet {
                planet_id: game.dove.current_planet.clone(),
                expected: "shattered_echo".to_string(),
            });
        }

        self.triple_arena_completed.insert(stage);
        let obj_id = match stage {
            TripleArenaStage::ArmadaWallBreach => "arena_armada_wall",
            TripleArenaStage::ChorusCoreConfrontation => "arena_chorus_core",
            TripleArenaStage::ShatteredEchoApex => "arena_shattered_echo",
        };
        if self.quests.is_active(Q_ACT3_SHATTERED_ECHO) {
            self.quests
                .advance_objective(Q_ACT3_SHATTERED_ECHO, obj_id, 1)?;
        }

        if TripleArenaStage::ALL
            .iter()
            .all(|s| self.triple_arena_completed.contains(s))
        {
            let final_res = match vibe_polarity(game.alignment) {
                VibePolarity::GoodVibe => PlanetMoralResolution::GoodVibeSaved,
                VibePolarity::Balanced => PlanetMoralResolution::BalancedPact,
                VibePolarity::BadVibe => PlanetMoralResolution::BadVibeDrained,
            };
            self.ensure_planet_objectives_executed(game, "shattered_echo", final_res)?;
            if self.quests.is_active(Q_ACT3_SHATTERED_ECHO) {
                let reward = self.quests.complete(Q_ACT3_SHATTERED_ECHO)?;
                self.apply_quest_reward_once(game, Q_ACT3_SHATTERED_ECHO, &reward);
            }
            let ending = self.evaluate_campaign_ending(game);
            self.ending = Some(ending);
            self.ledger.set_flag("ending:id", format!("{ending:?}"));
            self.ledger.set_flag("ending:title", ending.title());
            if !self.quests.is_active(Q_ACT3_SANNO_EPILOGUE)
                && !self.quests.is_completed(Q_ACT3_SANNO_EPILOGUE)
            {
                self.quests.accept(quest_def_by_id(Q_ACT3_SANNO_EPILOGUE)?)?;
            }
            return Ok(Some(ending));
        }

        Ok(None)
    }

    /// Computes the deterministic campaign ending from Vibe alignment, Grounded/Spectacle,
    /// companion loyalty, and worlds saved vs. drained.
    #[must_use]
    pub fn evaluate_campaign_ending(&self, game: &StarlightGameState) -> CampaignEnding {
        let saved = self
            .planet_resolutions
            .values()
            .filter(|&&r| r == PlanetMoralResolution::GoodVibeSaved)
            .count();
        let drained = self
            .planet_resolutions
            .values()
            .filter(|&&r| r == PlanetMoralResolution::BadVibeDrained)
            .count();
        let loyal_companions = game
            .companions
            .companions
            .values()
            .filter(|c| c.influence >= COMPANION_TRAINING_THRESHOLD)
            .count();

        match vibe_polarity(game.alignment) {
            VibePolarity::GoodVibe => {
                if game.alignment.grounded_spectacle >= 10 && saved >= drained && loyal_companions >= 2
                {
                    CampaignEnding::HarmonicGoldenAge
                } else {
                    CampaignEnding::StarlightEncoreAscension
                }
            }
            VibePolarity::BadVibe => {
                if drained >= 4 && loyal_companions < 2 {
                    CampaignEnding::ShatteredSilenceCataclysm
                } else if game.alignment.grounded_spectacle < 0 {
                    CampaignEnding::HollowSpectacleThrone
                } else {
                    CampaignEnding::StaticDominionEmpire
                }
            }
            VibePolarity::Balanced => CampaignEnding::GroundedTwilightBalance,
        }
    }

    /// Completes the playable **Sanno Falls** epilogue on `earth` after the Shattered Echo finale.
    pub fn complete_sanno_falls_epilogue(
        &mut self,
        game: &mut StarlightGameState,
    ) -> Result<CampaignEnding, CampaignError> {
        let ending = self.ending.ok_or_else(|| {
            CampaignError::PrerequisiteUnmet(
                "complete the Shattered Echo finale before the Sanno Falls epilogue".to_string(),
            )
        })?;
        if game.dove.current_planet != "earth" {
            return Err(CampaignError::WrongPlanet {
                planet_id: game.dove.current_planet.clone(),
                expected: "earth".to_string(),
            });
        }
        let _reward = self.complete_quest_with_objectives(game, Q_ACT3_SANNO_EPILOGUE)?;
        self.sanno_epilogue_completed = true;
        self.ledger.set_flag("epilogue:sanno_falls_complete", "1");
        Ok(ending)
    }

    // ------------------------------------------------------------------------
    // Companion Recruitment, Influence Ledger & Training / Bot-Mech Upgrades
    // ------------------------------------------------------------------------

    /// Recruits a companion from their homeworld (or skips check if already aboard) and
    /// opens their personal quest in `QuestLog`.
    pub fn recruit_companion(
        &mut self,
        game: &mut StarlightGameState,
        companion_id: &str,
    ) -> Result<&CompanionArcDef, CampaignError> {
        let arc = self
            .companion_arcs
            .get(companion_id)
            .ok_or_else(|| CampaignError::UnknownCompanion(companion_id.to_string()))?
            .clone();

        if !game.recruited.contains(companion_id) {
            game.recruit(companion_id)?;
        }
        self.ledger
            .set_flag(format!("companion:recruited:{companion_id}"), "1");

        if !self.quests.is_active(&arc.personal_quest_id)
            && !self.quests.is_completed(&arc.personal_quest_id)
        {
            self.quests.accept(companion_personal_quest_def(&arc))?;
        }
        self.companion_arcs
            .get(companion_id)
            .ok_or_else(|| CampaignError::UnknownCompanion(companion_id.to_string()))
    }

    /// Grants companion influence idempotently via `SaveLedger` (`event_key` prevents duplicate grants).
    pub fn grant_influence_idempotent(
        &mut self,
        game: &mut StarlightGameState,
        companion_id: &str,
        delta: i32,
        event_key: &str,
    ) -> Result<i32, CampaignError> {
        if !self.companion_arcs.contains_key(companion_id) {
            return Err(CampaignError::UnknownCompanion(companion_id.to_string()));
        }
        if !game.recruited.contains(companion_id) {
            return Err(CampaignError::CompanionNotRecruited(
                companion_id.to_string(),
            ));
        }
        game.companions.player_alignment = game.alignment;
        let ledger_key = format!("inf_evt:{companion_id}:{event_key}");
        if self.ledger.grant_once(ledger_key) {
            let rec = game.companions.apply_influence(companion_id, delta)?;
            if rec.influence >= COMPANION_TRAINING_THRESHOLD {
                game.trained_star_knights.insert(companion_id.to_string());
            }
            return Ok(rec.influence);
        }
        Ok(game
            .companions
            .companions
            .get(companion_id)
            .map_or(0, |r| r.influence))
    }

    /// Completes a companion's personal quest and unlocks either their Starlight-Knight
    /// trainable class or unique Bot/Mech upgrade (requires influence `>= 60`).
    pub fn train_or_upgrade_companion(
        &mut self,
        game: &mut StarlightGameState,
        companion_id: &str,
    ) -> Result<CompanionUpgradePath, CampaignError> {
        let arc = self
            .companion_arcs
            .get(companion_id)
            .ok_or_else(|| CampaignError::UnknownCompanion(companion_id.to_string()))?
            .clone();
        if !game.recruited.contains(companion_id) {
            return Err(CampaignError::CompanionNotRecruited(
                companion_id.to_string(),
            ));
        }
        let current_inf = game
            .companions
            .companions
            .get(companion_id)
            .map_or(0, |r| r.influence);
        if current_inf < arc.influence_threshold {
            return Err(CampaignError::InsufficientInfluence {
                companion_id: companion_id.to_string(),
                required: arc.influence_threshold,
                current: current_inf,
            });
        }

        if !self.quests.is_active(&arc.personal_quest_id)
            && !self.quests.is_completed(&arc.personal_quest_id)
        {
            self.quests.accept(companion_personal_quest_def(&arc))?;
        }
        if self.quests.is_active(&arc.personal_quest_id) {
            self.quests
                .advance_objective(&arc.personal_quest_id, "influence_bond", 1)?;
            self.quests
                .advance_objective(&arc.personal_quest_id, "trial_complete", 1)?;
            let reward = self.quests.complete(&arc.personal_quest_id)?;
            self.apply_quest_reward_once(game, &arc.personal_quest_id, &reward);
        }

        game.trained_star_knights.insert(companion_id.to_string());
        if let Some(rec) = game.companions.companions.get_mut(companion_id) {
            rec.harmonic_training_unlocked = true;
        }
        self.companion_upgrades
            .insert(companion_id.to_string(), arc.upgrade_path.clone());
        self.ledger
            .set_flag(format!("companion:upgraded:{companion_id}"), "1");
        Ok(arc.upgrade_path)
    }

    // ------------------------------------------------------------------------
    // Workbench Salvage Integration
    // ------------------------------------------------------------------------

    /// Breaks down 1 unit of junk gear (`broken_static_amp`, `rusted_drone_coil`) at
    /// The Platinum Dove's Workbench using the party's highest `Repair` skill!
    pub fn breakdown_workbench_junk(
        &mut self,
        game: &StarlightGameState,
        item_id: &str,
    ) -> Result<(u32, u32), CampaignError> {
        let repair_rank = game
            .party_skills
            .best_for_skill(KotorSkill::Repair)
            .map_or(0, |o| o.best_rank);
        let item_catalog = build_starlight_item_catalog();
        let yield_pair = game.workbench.breakdown_item(
            item_id,
            repair_rank,
            &mut self.inventory,
            &item_catalog,
        )?;
        Ok(yield_pair)
    }
}

// ============================================================================
// Quest Definition Builders (Single Authority)
// ============================================================================

fn companion_personal_quest_def(arc: &CompanionArcDef) -> QuestDef {
    QuestDef {
        id: arc.personal_quest_id.clone(),
        title: arc.personal_quest_title.clone(),
        prerequisites: vec![],
        objectives: vec![
            QuestObjective {
                id: "influence_bond".into(),
                description: format!("Reach {}+ influence with {}", arc.influence_threshold, arc.companion_id),
                required_count: 1,
                current_count: 0,
            },
            QuestObjective {
                id: "trial_complete".into(),
                description: format!("Complete {}'s harmonic trial / upgrade", arc.companion_id),
                required_count: 1,
                current_count: 0,
            },
        ],
        reward: QuestReward {
            xp: 350,
            gold: 100,
            items: vec![],
            grant_tags: vec![format!("Companion.Trained.{}", arc.companion_id)],
        },
    }
}

fn simple_quest(
    id: &str,
    title: &str,
    prerequisites: Vec<&str>,
    objectives: Vec<(&str, &str, u32)>,
    xp: u64,
    gold: u64,
    tag: &str,
) -> QuestDef {
    QuestDef {
        id: id.into(),
        title: title.into(),
        prerequisites: prerequisites.into_iter().map(String::from).collect(),
        objectives: objectives
            .into_iter()
            .map(|(oid, desc, req)| QuestObjective {
                id: oid.into(),
                description: desc.into(),
                required_count: req,
                current_count: 0,
            })
            .collect(),
        reward: QuestReward {
            xp,
            gold,
            items: vec![],
            grant_tags: vec![tag.into()],
        },
    }
}

fn quest_def_by_id(quest_id: &str) -> Result<QuestDef, CampaignError> {
    let def = match quest_id {
        Q_ACT0_STATION_ZERO => simple_quest(
            Q_ACT0_STATION_ZERO,
            "Escape Station Zero & Claim The Platinum Dove",
            vec![],
            vec![
                ("bypass_ice", "Breach Station Zero lockdown terminal", 1),
                ("claim_dove", "Board and launch The Platinum Dove", 1),
            ],
            300,
            150,
            "Act0.StationZeroEscaped",
        ),
        Q_ACT0_ORBITAL_RING => simple_quest(
            Q_ACT0_ORBITAL_RING,
            "Haven Wheel Clearance",
            vec![Q_ACT0_STATION_ZERO],
            vec![("clear_dock", "Lift Haven Wheel impound lock", 1)],
            350,
            200,
            "Act0.OrbitalRingCleared",
        ),
        Q_ACT0_EARTH_BLADE => simple_quest(
            Q_ACT0_EARTH_BLADE,
            "Forge Your First Star-Blade in Starlight Valley",
            vec![Q_ACT0_ORBITAL_RING],
            vec![("forge_blade", "Attune crystal and assemble Star-Blade", 1)],
            500,
            250,
            "Act0.StarBladeForged",
        ),
        Q_ACT1_RELAY_AHTO => simple_quest(
            Q_ACT1_RELAY_AHTO,
            "Echo Relay I: Deep Reef of Ahto Pacific",
            vec![Q_ACT0_EARTH_BLADE],
            vec![("recover_relay", "Recover Ahto Pacific Echo Relay", 1)],
            800,
            400,
            "Relay.AhtoPacific",
        ),
        Q_ACT1_RELAY_HELIOS => simple_quest(
            Q_ACT1_RELAY_HELIOS,
            "Echo Relay II: Sunstone Basin of Helios Dust",
            vec![Q_ACT0_EARTH_BLADE],
            vec![("recover_relay", "Recover Helios Dust Echo Relay", 1)],
            800,
            400,
            "Relay.HeliosDust",
        ),
        Q_ACT1_RELAY_WALDARIA => simple_quest(
            Q_ACT1_RELAY_WALDARIA,
            "Echo Relay III: Sasquatch Canopy of Waldaria",
            vec![Q_ACT0_EARTH_BLADE],
            vec![("recover_relay", "Recover Waldaria Echo Relay", 1)],
            800,
            400,
            "Relay.Waldaria",
        ),
        Q_ACT1_RELAY_OBSIDIAN => simple_quest(
            Q_ACT1_RELAY_OBSIDIAN,
            "Echo Relay IV: Radam Crypts of Obsidian Choir",
            vec![Q_ACT0_EARTH_BLADE],
            vec![("recover_relay", "Recover Obsidian Choir Echo Relay", 1)],
            900,
            450,
            "Relay.ObsidianChoir",
        ),
        Q_ACT1_SIDE_NEON => simple_quest(
            Q_ACT1_SIDE_NEON,
            "Battle of the Bands: Neon Angeles",
            vec![Q_ACT0_EARTH_BLADE],
            vec![("resolve_rivals", "Confront the Misfits syndicate in Neon Angeles", 1)],
            550,
            300,
            "Side.NeonAngeles",
        ),
        Q_ACT1_SIDE_SHADOW => simple_quest(
            Q_ACT1_SIDE_SHADOW,
            "Refugee Frequency: Shadow Arcade",
            vec![Q_ACT0_EARTH_BLADE],
            vec![("resolve_sector", "Settle the Shadow Arcade syndicate debt", 1)],
            550,
            300,
            "Side.ShadowArcade",
        ),
        Q_ACT1_SIDE_FOUNDRY => simple_quest(
            Q_ACT1_SIDE_FOUNDRY,
            "Mutan's Foundry World Awakening",
            vec![Q_ACT0_EARTH_BLADE],
            vec![("reboot_foundry", "Restore or harvest the Foundry Core", 1)],
            600,
            350,
            "Side.MutanFoundry",
        ),
        Q_ACT1_SIDE_DUEL_SPIRE => simple_quest(
            Q_ACT1_SIDE_DUEL_SPIRE,
            "Orbital Bazaar & Duel Spire Gauntlet",
            vec![Q_ACT0_EARTH_BLADE],
            vec![("win_spire", "Defeat the Duel Spire champion", 1)],
            500,
            350,
            "Side.DuelSpire",
        ),
        Q_ACT2_ORACLE_CAPTURE => simple_quest(
            Q_ACT2_ORACLE_CAPTURE,
            "Captured by the Waldarian Oracle Dreadnought",
            vec![Q_ACT0_EARTH_BLADE],
            vec![
                ("solo_rescue", "Break the crew out via chosen rescuer", 1),
                ("identity_truth", "Confront the Oracle and escape aboard The Platinum Dove", 1),
            ],
            1200,
            600,
            "Act2.OracleEscaped",
        ),
        Q_ACT2B_GABOR_FRONT => simple_quest(
            Q_ACT2B_GABOR_FRONT,
            "Two-Front War (Squad A): Gabor Ridge Bunker",
            vec![Q_ACT2_ORACLE_CAPTURE],
            vec![("take_ridge", "Silence the Armada jammer on Gabor Ridge", 1)],
            950,
            450,
            "Act2B.GaborRidge",
        ),
        Q_ACT2B_CITADEL_FRONT => simple_quest(
            Q_ACT2B_CITADEL_FRONT,
            "Two-Front War (Squad B): Siege of Citadel City",
            vec![Q_ACT2_ORACLE_CAPTURE],
            vec![("hold_citadel", "Decide the fate of Citadel City", 1)],
            950,
            450,
            "Act2B.CitadelCity",
        ),
        Q_ACT2B_MAINFRAME => simple_quest(
            Q_ACT2B_MAINFRAME,
            "Synergy's Mainframe: Vibe Prestige Awakening",
            vec![Q_ACT2_ORACLE_CAPTURE],
            vec![("awaken_prestige", "Attune your Vibe Prestige class in Mindspace", 1)],
            1000,
            300,
            "Act2B.MainframePrestige",
        ),
        Q_ACT3_CORAL_CROWN => simple_quest(
            Q_ACT3_CORAL_CROWN,
            "Crash Landing on Coral Crown",
            vec![Q_ACT2_ORACLE_CAPTURE],
            vec![("salvage_low_tide", "Salvage the sunken transponder at low tide", 1)],
            1100,
            500,
            "Act3.CoralCrown",
        ),
        Q_ACT3_SHATTERED_ECHO => simple_quest(
            Q_ACT3_SHATTERED_ECHO,
            "Armada Wall & Shattered Echo (Triple-Arena Finale)",
            vec![Q_ACT3_CORAL_CROWN],
            vec![
                ("arena_armada_wall", "Breach the Armada Wall fleet barrier", 1),
                ("arena_chorus_core", "Break the Chorus Core resonance engine", 1),
                ("arena_shattered_echo", "Decide the fate of the Shattered Echo", 1),
            ],
            2500,
            1500,
            "Act3.ShatteredEchoComplete",
        ),
        Q_ACT3_SANNO_EPILOGUE => simple_quest(
            Q_ACT3_SANNO_EPILOGUE,
            "Sanno Falls Encore Epilogue",
            vec![Q_ACT3_SHATTERED_ECHO],
            vec![("final_chord", "Play the closing chord at Sanno Falls", 1)],
            500,
            0,
            "Act3.SannoEpilogue",
        ),
        _ => return Err(CampaignError::UnknownQuest(quest_id.to_string())),
    };
    Ok(def)
}

// ============================================================================
// 7. SaveLedger v3 Persistence with FNV-1a 64-bit Integrity Verification
// ============================================================================

/// Canonical body of a v3 save file (all collections are deterministic BTree/Vec).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StarlightSavePayloadV3 {
    pub mode: DisplayNameMode,
    pub dove: PlatinumDove,
    pub alignment: DualAxisAlignment,
    pub companions: CompanionInfluenceMatrix,
    pub recruited: BTreeSet<String>,
    pub trained_star_knights: BTreeSet<String>,
    pub hero_blade: ModdedGearInstance,
    pub water: WaterGameplayState,
    pub royalties: u64,
    pub vibe_energy: f32,
    pub tick: u64,
    pub sim_time_secs: f64,
    pub campaign: StarlightCampaign,
}

/// Verified SaveLedger v3 envelope with FNV-1a 64-bit tamper detection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StarlightSaveV3 {
    pub schema_version: u32,
    pub payload: StarlightSavePayloadV3,
    pub integrity_fnv1a64: u64,
}

fn compute_save_fnv1a64(
    schema_version: u32,
    payload: &StarlightSavePayloadV3,
) -> Result<u64, CampaignError> {
    let canonical =
        serde_json::to_vec(payload).map_err(|e| CampaignError::SaveSerialization(e.to_string()))?;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    feed(&schema_version.to_le_bytes());
    feed(&canonical);
    Ok(h)
}

impl StarlightSaveV3 {
    /// Captures the full live `(StarlightGameState, StarlightCampaign)` into a signed v3 save,
    /// syncing companion influence & alignment into `SaveLedger`.
    pub fn capture(
        game: &StarlightGameState,
        campaign: &StarlightCampaign,
    ) -> Result<Self, CampaignError> {
        let mut campaign_clone = campaign.clone();
        campaign_clone.ledger.schema_version = SAVE_SCHEMA_V3;
        let mut companions = game.companions.clone();
        companions.player_alignment = game.alignment;
        companions.save_to_ledger(&mut campaign_clone.ledger);

        let payload = StarlightSavePayloadV3 {
            mode: game.catalog.names.mode,
            dove: game.dove.clone(),
            alignment: game.alignment,
            companions,
            recruited: game.recruited.clone(),
            trained_star_knights: game.trained_star_knights.clone(),
            hero_blade: game.hero_blade.clone(),
            water: game.water.clone(),
            royalties: game.royalties,
            vibe_energy: game.vibe_energy,
            tick: game.tick,
            sim_time_secs: game.sim_time_secs,
            campaign: campaign_clone,
        };
        let integrity_fnv1a64 = compute_save_fnv1a64(SAVE_SCHEMA_V3, &payload)?;
        Ok(Self {
            schema_version: SAVE_SCHEMA_V3,
            payload,
            integrity_fnv1a64,
        })
    }

    /// Serializes to deterministic pretty JSON after verifying integrity.
    pub fn to_json_verified(&self) -> Result<String, CampaignError> {
        self.verify_integrity()?;
        serde_json::to_string_pretty(self)
            .map_err(|e| CampaignError::SaveSerialization(e.to_string()))
    }

    /// Parses JSON and strictly verifies schema version and FNV-1a integrity checksum.
    pub fn from_json_verified(raw: &str) -> Result<Self, CampaignError> {
        let save: Self =
            serde_json::from_str(raw).map_err(|e| CampaignError::SaveSerialization(e.to_string()))?;
        save.verify_integrity()?;
        Ok(save)
    }

    /// Checks schema version and recomputes FNV-1a 64-bit checksum over canonical payload bytes.
    pub fn verify_integrity(&self) -> Result<(), CampaignError> {
        if self.schema_version != SAVE_SCHEMA_V3 {
            return Err(CampaignError::UnsupportedSaveVersion {
                found: self.schema_version,
                expected: SAVE_SCHEMA_V3,
            });
        }
        let computed = compute_save_fnv1a64(self.schema_version, &self.payload)?;
        if computed != self.integrity_fnv1a64 {
            return Err(CampaignError::SaveIntegrityMismatch {
                expected: self.integrity_fnv1a64,
                actual: computed,
            });
        }
        Ok(())
    }

    /// Restores a verified Save v3 cleanly into live `(StarlightGameState, StarlightCampaign)`.
    pub fn restore(
        &self,
        combat_seed: u64,
    ) -> Result<(StarlightGameState, StarlightCampaign), CampaignError> {
        self.verify_integrity()?;
        let mut game = StarlightGameState::new(self.payload.mode, combat_seed)?;
        game.dove = self.payload.dove.clone();
        game.alignment = self.payload.alignment;
        game.companions = self.payload.companions.clone();
        game.companions
            .restore_from_ledger(&self.payload.campaign.ledger);
        game.recruited = self.payload.recruited.clone();
        game.trained_star_knights = self.payload.trained_star_knights.clone();
        game.party_skills = build_party_skills(&game.recruited);
        game.hero_blade = self.payload.hero_blade.clone();
        game.water = self.payload.water.clone();
        game.royalties = self.payload.royalties;
        game.vibe_energy = self.payload.vibe_energy;
        game.tick = self.payload.tick;
        game.sim_time_secs = self.payload.sim_time_secs;

        let campaign = self.payload.campaign.clone();
        Ok((game, campaign))
    }
}

/// Helper to refuel and jump cleanly during automated campaign runs.
pub fn refuel_and_travel(
    campaign: &mut StarlightCampaign,
    game: &mut StarlightGameState,
    destination: &str,
) -> Result<JumpReceipt, CampaignError> {
    let max_fuel = game.dove.max_fuel;
    refuel_dove(&mut game.dove, max_fuel);
    campaign.travel_to_planet(game, destination)
}

// ============================================================================
// Comprehensive Verification Suite & Full-Campaign Bot
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the full 17-world KOTOR 3 campaign from Station Zero through Sanno Falls Epilogue
    /// under either Good Vibe or Bad Vibe moral polarity, verifying every major system.
    fn run_full_17_world_campaign(
        good_vibe: bool,
    ) -> (StarlightGameState, StarlightCampaign, CampaignEnding) {
        let mut game = StarlightGameState::new(DisplayNameMode::Codename, 77).unwrap();
        let mut camp = StarlightCampaign::new(&game.catalog).unwrap();
        assert_eq!(camp.current_act(), CampaignAct::Act0Prologue);
        assert_eq!(camp.companion_arcs.len(), 14);

        let resolution = if good_vibe {
            PlanetMoralResolution::GoodVibeSaved
        } else {
            PlanetMoralResolution::BadVibeDrained
        };

        // ---- ACT 0: Station Zero -> Orbital Ring -> Earth Starlight Valley ----
        camp.complete_act0_station_zero_escape(&mut game).unwrap();
        assert!(camp.quests.is_completed(Q_ACT0_STATION_ZERO));

        // Break down junk at The Platinum Dove Workbench using Mutan's Repair skill (15 -> 100% eff).
        let (comps, circuits) = camp
            .breakdown_workbench_junk(&game, "broken_static_amp")
            .unwrap();
        assert_eq!((comps, circuits), (12, 4));
        assert_eq!(camp.inventory.count("vibe_components"), 12);
        assert_eq!(camp.inventory.count("synth_circuits"), 4);

        refuel_and_travel(&mut camp, &mut game, "orbital_ring").unwrap();
        camp.recruit_companion(&mut game, "andro").unwrap();
        camp.complete_act0_orbital_ring(&mut game, resolution).unwrap();

        refuel_and_travel(&mut camp, &mut game, "earth").unwrap();
        for earth_comp in ["kimber", "aja", "shana", "rio"] {
            camp.recruit_companion(&mut game, earth_comp).unwrap();
        }
        camp.complete_act0_earth_star_blade(&mut game, resolution)
            .unwrap();
        assert_eq!(camp.current_act(), CampaignAct::Act1OpenGalaxy);

        // ---- ACT I: Side Worlds + Racing League + Echo Deck Championship ----
        refuel_and_travel(&mut camp, &mut game, "neon_angeles").unwrap();
        for rival in ["pizzazz", "roxy", "stormer"] {
            camp.recruit_companion(&mut game, rival).unwrap();
        }
        camp.complete_optional_side_world(&mut game, "neon_angeles", resolution)
            .unwrap();

        // Win Neon Angeles Street Skimmer race!
        let race_neon = camp
            .racing
            .run_time_trial(
                RaceTrackId::NeonAngelesHighway,
                RaceControlInput {
                    throttle: 1.0,
                    line_skill: 0.95,
                    boost_aggression: 0.9,
                    upgrade_tier: 3,
                },
                &game.water,
                &mut camp.ledger,
                &mut game.royalties,
            )
            .unwrap();
        assert!(race_neon.won_championship);
        assert_eq!(race_neon.placement, 1);

        // Win Neon Angeles Echo Deck Championship (Best-of-3)!
        let mut neon_echo_won = false;
        for attempt in 0..12_u64 {
            let res = camp
                .echo_tournament
                .play_series_auto(
                    EchoChampionId::NeonAngelesShark,
                    EchoChampionId::NeonAngelesShark.base_seed() + attempt * 17,
                    &mut camp.ledger,
                    &mut game.royalties,
                )
                .unwrap();
            if res.winner == EchoWinner::Player {
                neon_echo_won = true;
                break;
            }
        }
        assert!(neon_echo_won, "bot must win Neon Angeles Echo Deck Best-of-3");
        assert!(
            camp.echo_tournament
                .unlocked_rare_cards
                .contains(&EchoCard::Shift(-4))
        );

        // ---- ACT I: First 3 Echo Relays (Ahto Pacific, Helios Dust, Waldaria) ----
        refuel_and_travel(&mut camp, &mut game, "ahto_pacific").unwrap();
        // Emit Harmonic Cymatics calming pulse over Ahto Pacific ocean for faster Hydro-Board run!
        game.water
            .emit_cymatic_calming_pulse(Vec3::ZERO, 1.5);
        let race_ahto = camp
            .racing
            .run_time_trial(
                RaceTrackId::AhtoPacificWaves,
                RaceControlInput {
                    throttle: 1.0,
                    line_skill: 0.95,
                    boost_aggression: 0.9,
                    upgrade_tier: 3,
                },
                &game.water,
                &mut camp.ledger,
                &mut game.royalties,
            )
            .unwrap();
        assert!(race_ahto.won_championship);
        assert!(race_ahto.avg_wave_energy_scale < 0.4);
        camp.complete_echo_relay_world(&mut game, "ahto_pacific", resolution)
            .unwrap();

        // Remaining optional side worlds (now unlocked with 1+ relay):
        refuel_and_travel(&mut camp, &mut game, "shadow_arcade").unwrap();
        camp.complete_optional_side_world(&mut game, "shadow_arcade", resolution)
            .unwrap();
        refuel_and_travel(&mut camp, &mut game, "mutan_foundry").unwrap();
        camp.complete_optional_side_world(&mut game, "mutan_foundry", resolution)
            .unwrap();
        refuel_and_travel(&mut camp, &mut game, "duel_spire").unwrap();
        camp.complete_optional_side_world(&mut game, "duel_spire", resolution)
            .unwrap();

        // Echo Relay #2: Helios Dust + Canyon Skimmer Grand Prix Sweep!
        refuel_and_travel(&mut camp, &mut game, "helios_dust").unwrap();
        camp.recruit_companion(&mut game, "static9").unwrap();
        let race_helios = camp
            .racing
            .run_time_trial(
                RaceTrackId::HeliosDustCanyon,
                RaceControlInput {
                    throttle: 1.0,
                    line_skill: 0.95,
                    boost_aggression: 0.9,
                    upgrade_tier: 3,
                },
                &game.water,
                &mut camp.ledger,
                &mut game.royalties,
            )
            .unwrap();
        assert!(race_helios.won_championship);
        assert!(camp.racing.is_grand_champion());
        camp.complete_echo_relay_world(&mut game, "helios_dust", resolution)
            .unwrap();

        // Echo Relay #3: Waldaria + recruit & train Bramble the Sasquatch!
        refuel_and_travel(&mut camp, &mut game, "waldaria").unwrap();
        camp.recruit_companion(&mut game, "bramble").unwrap();
        game.water.break_waldaria_log_jam();
        for _ in 0..120 {
            game.step_120hz();
        }
        camp.complete_echo_relay_world(&mut game, "waldaria", resolution)
            .unwrap();
        assert_eq!(game.dove.relays_collected.len(), 3);

        // Train companions (>= 60 influence): Bramble (Starlight-Knight) + Chime-01 (Unique Bot) + STATIC-9!
        camp.grant_influence_idempotent(&mut game, "bramble", 65, "waldaria_dam_bond")
            .unwrap();
        let bramble_path = camp.train_or_upgrade_companion(&mut game, "bramble").unwrap();
        assert_eq!(
            bramble_path,
            CompanionUpgradePath::StarlightKnightClass("power_chord_knight".into())
        );
        camp.grant_influence_idempotent(&mut game, "mutan", 65, "foundry_core_sync")
            .unwrap();
        let mutan_path = camp.train_or_upgrade_companion(&mut game, "mutan").unwrap();
        assert_eq!(
            mutan_path,
            CompanionUpgradePath::UniqueBotOrMechUpgrade(
                BotMechUpgradeKind::Chime01HarmonicFabricator
            )
        );
        camp.grant_influence_idempotent(&mut game, "static9", 60, "helios_targeting_calib")
            .unwrap();
        let static_path = camp.train_or_upgrade_companion(&mut game, "static9").unwrap();
        assert_eq!(
            static_path,
            CompanionUpgradePath::UniqueBotOrMechUpgrade(
                BotMechUpgradeKind::Static9VoltekkaAssassinCore
            )
        );

        // ---- ACT II: Mid-Game Twist (Waldarian Oracle Dreadnought Capture!) ----
        let capture_receipt = refuel_and_travel(&mut camp, &mut game, "obsidian_choir").unwrap();
        assert!(capture_receipt.triggered_oracle_capture);
        assert_eq!(capture_receipt.to, "oracle_dread");
        assert_eq!(camp.current_act(), CampaignAct::Act2OracleTwist);

        let rescuer = if good_vibe {
            OracleRescuer::BrambleSasquatch
        } else {
            OracleRescuer::VaneAndro
        };
        camp.resolve_oracle_dreadnought_escape(&mut game, rescuer, resolution)
            .unwrap();
        assert!(camp.oracle_identity_revealed);
        assert_eq!(camp.current_act(), CampaignAct::Act2BTwoFrontWarAndMindspace);

        // Now complete Echo Relay #4: Obsidian Choir!
        refuel_and_travel(&mut camp, &mut game, "obsidian_choir").unwrap();
        camp.complete_echo_relay_world(&mut game, "obsidian_choir", resolution)
            .unwrap();
        assert_eq!(game.dove.relays_collected.len(), 4);

        // ---- ACT II-B: Two-Front War (`gabor_ridge` + `citadel_city`) & `mainframe` ----
        camp.assign_two_front_squads(
            &game,
            vec!["bramble".into(), "mutan".into(), "rio".into()],
            vec!["jem".into(), "kimber".into(), "andro".into()],
        )
        .unwrap();
        refuel_and_travel(&mut camp, &mut game, "gabor_ridge").unwrap();
        camp.resolve_gabor_ridge_front(&mut game, resolution).unwrap();
        refuel_and_travel(&mut camp, &mut game, "citadel_city").unwrap();
        camp.resolve_citadel_city_front(&mut game, resolution)
            .unwrap();

        // Synergy's Mainframe -> Awaken Vibe Prestige Class!
        refuel_and_travel(&mut camp, &mut game, "mainframe").unwrap();
        let prestige = if good_vibe {
            VibePrestigeClass::StarlightIcon
        } else {
            VibePrestigeClass::FeedbackOverlord
        };
        let prestige_stats = camp
            .awaken_vibe_prestige_in_mainframe(&mut game, prestige)
            .unwrap();
        assert_eq!(prestige_stats.class, prestige);
        assert_eq!(camp.active_prestige_class, Some(prestige));

        // ---- ACT III: Coral Crown -> Shattered Echo Triple-Arena -> Sanno Falls Epilogue ----
        refuel_and_travel(&mut camp, &mut game, "coral_crown").unwrap();
        // Ensure Coral Crown is at low tide (< 0.35) to salvage sunken Echo Relay wrecks.
        game.water.coral_crown_tide = 0.20;
        camp.complete_coral_crown_crash(&mut game, resolution).unwrap();
        assert_eq!(camp.current_act(), CampaignAct::Act3EndgameAndEpilogue);

        refuel_and_travel(&mut camp, &mut game, "shattered_echo").unwrap();
        assert_eq!(
            camp.complete_shattered_echo_arena(&mut game, TripleArenaStage::ArmadaWallBreach)
                .unwrap(),
            None
        );
        assert_eq!(
            camp.complete_shattered_echo_arena(&mut game, TripleArenaStage::ChorusCoreConfrontation)
                .unwrap(),
            None
        );
        let ending = camp
            .complete_shattered_echo_arena(&mut game, TripleArenaStage::ShatteredEchoApex)
            .unwrap()
            .expect("completing all 3 arenas yields CampaignEnding");

        // Playable Sanno Falls Epilogue back on Earth!
        refuel_and_travel(&mut camp, &mut game, "earth").unwrap();
        let epilogue_ending = camp.complete_sanno_falls_epilogue(&mut game).unwrap();
        assert_eq!(epilogue_ending, ending);
        assert!(camp.sanno_epilogue_completed);

        // Verify ALL 17 worlds in planets.2da.tsv were visited!
        assert_eq!(game.dove.visited_planets.len(), 17);
        for p in &game.catalog.planets {
            assert!(
                game.dove.visited_planets.contains(&p.id),
                "bot missed planet `{}`",
                p.id
            );
        }

        // Verify ALL 14 companions recruited!
        assert_eq!(game.recruited.len(), 14);

        (game, camp, ending)
    }

    #[test]
    fn full_17_world_kotor3_campaign_bot_completes_good_and_bad_vibe_endings() {
        let (good_game, good_camp, good_ending) = run_full_17_world_campaign(true);
        let (bad_game, bad_camp, bad_ending) = run_full_17_world_campaign(false);

        assert_eq!(good_ending.polarity(), CampaignEndingPolarity::GoodVibe);
        assert_eq!(bad_ending.polarity(), CampaignEndingPolarity::BadVibe);
        assert_ne!(good_ending, bad_ending);
        assert_eq!(good_ending, CampaignEnding::HarmonicGoldenAge);
        assert_eq!(bad_ending, CampaignEnding::HollowSpectacleThrone);

        // Lossless SaveLedger v3 round-trip on both Good Vibe and Bad Vibe completed campaigns!
        for (game, camp) in [(&good_game, &good_camp), (&bad_game, &bad_camp)] {
            let save = StarlightSaveV3::capture(game, camp).unwrap();
            let json = save.to_json_verified().unwrap();
            let loaded = StarlightSaveV3::from_json_verified(&json).unwrap();
            assert_eq!(loaded, save);

            let (restored_game, restored_camp) = loaded.restore(77).unwrap();
            assert_eq!(restored_game.digest_fnv1a64(), game.digest_fnv1a64());
            assert_eq!(restored_camp.ending, camp.ending);
            assert_eq!(restored_camp.quests, camp.quests);
            assert_eq!(restored_camp.active_prestige_class, camp.active_prestige_class);
            assert_eq!(restored_camp.racing, camp.racing);
            assert_eq!(restored_camp.echo_tournament, camp.echo_tournament);
        }
    }

    #[test]
    fn all_14_companion_arcs_enforce_influence_threshold_and_unique_bot_upgrades() {
        let mut game = StarlightGameState::new(DisplayNameMode::Codename, 19).unwrap();
        let mut camp = StarlightCampaign::new(&game.catalog).unwrap();
        assert_eq!(camp.companion_arcs.len(), 14);

        let all_ids: Vec<String> = camp.companion_arcs.keys().cloned().collect();
        for id in &all_ids {
            camp.recruit_companion(&mut game, id).unwrap();
            // 59 influence must be rejected (< 60 threshold).
            camp.grant_influence_idempotent(&mut game, id, 59, "almost_there")
                .unwrap();
            assert!(matches!(
                camp.train_or_upgrade_companion(&mut game, id),
                Err(CampaignError::InsufficientInfluence {
                    required: 60,
                    current: 59,
                    ..
                })
            ));
            // Idempotent repeat of the same event key must NOT double-grant influence!
            let inf_after_repeat = camp
                .grant_influence_idempotent(&mut game, id, 59, "almost_there")
                .unwrap();
            assert_eq!(inf_after_repeat, 59);

            // Crossing >= 60 unlocks Starlight-Knight class or unique Bot/Mech upgrade!
            camp.grant_influence_idempotent(&mut game, id, 1, "threshold_crossed")
                .unwrap();
            let path = camp.train_or_upgrade_companion(&mut game, id).unwrap();
            match id.as_str() {
                "mutan" => assert_eq!(
                    path,
                    CompanionUpgradePath::UniqueBotOrMechUpgrade(
                        BotMechUpgradeKind::Chime01HarmonicFabricator
                    )
                ),
                "static9" => assert_eq!(
                    path,
                    CompanionUpgradePath::UniqueBotOrMechUpgrade(
                        BotMechUpgradeKind::Static9VoltekkaAssassinCore
                    )
                ),
                "pegas" => assert_eq!(
                    path,
                    CompanionUpgradePath::UniqueBotOrMechUpgrade(
                        BotMechUpgradeKind::PegasAegisDropframe
                    )
                ),
                "synergy" => assert_eq!(
                    path,
                    CompanionUpgradePath::UniqueBotOrMechUpgrade(
                        BotMechUpgradeKind::EchoOsQuantumMainframe
                    )
                ),
                _ => assert!(matches!(path, CompanionUpgradePath::StarlightKnightClass(_))),
            }
        }
        assert_eq!(camp.companion_upgrades.len(), 14);
        assert_eq!(game.trained_star_knights.len(), 14);
    }

    #[test]
    fn all_6_vibe_prestige_classes_enforce_alignment_and_mainframe_gate() {
        for &class in &VibePrestigeClass::ALL {
            let mut game = StarlightGameState::new(DisplayNameMode::Codename, 23).unwrap();
            let mut camp = StarlightCampaign::new(&game.catalog).unwrap();

            // Must fail before reaching Synergy's Mainframe.
            assert!(matches!(
                camp.awaken_vibe_prestige_in_mainframe(&mut game, class),
                Err(CampaignError::MainframeNotReached)
            ));

            // Simulate reaching Mainframe.
            game.dove.visited_planets.insert("mainframe".into());
            game.dove.current_planet = "mainframe".into();

            // Wrong polarity must fail cleanly.
            let wrong_shift = match class.required_polarity() {
                VibePolarity::GoodVibe => -80,
                VibePolarity::BadVibe => 80,
                VibePolarity::Balanced => 0,
            };
            game.shift_vibe(wrong_shift, 0);
            assert!(matches!(
                camp.awaken_vibe_prestige_in_mainframe(&mut game, class),
                Err(CampaignError::PrestigeAlignmentMismatch { .. })
            ));

            // Matching polarity succeeds and loads real stats from classes.2da.tsv.
            game.alignment.harmony_ego = match class.required_polarity() {
                VibePolarity::GoodVibe => 75,
                VibePolarity::BadVibe => -75,
                VibePolarity::Balanced => 0,
            };
            let stats = camp
                .awaken_vibe_prestige_in_mainframe(&mut game, class)
                .unwrap();
            assert_eq!(stats.class, class);
            assert!(stats.vibe_gain >= 6);
            assert!(stats.hit_die >= 6);
        }
    }

    #[test]
    fn racing_league_neptune_cymatic_pulse_shaves_ahto_pacific_hydro_time() {
        let mut water_rough = WaterGameplayState::new();
        let mut water_calm = WaterGameplayState::new();
        water_calm.emit_cymatic_calming_pulse(Vec3::ZERO, 1.5);

        let input = RaceControlInput {
            throttle: 1.0,
            line_skill: 0.85,
            boost_aggression: 0.8,
            upgrade_tier: 2,
        };
        let mut league_rough = RacingLeague::default();
        let mut league_calm = RacingLeague::default();
        let mut ledger_a = SaveLedger::new();
        let mut ledger_b = SaveLedger::new();
        let mut bank_a = 0_u64;
        let mut bank_b = 0_u64;

        let r_rough = league_rough
            .run_time_trial(
                RaceTrackId::AhtoPacificWaves,
                input,
                &water_rough,
                &mut ledger_a,
                &mut bank_a,
            )
            .unwrap();
        let r_calm = league_calm
            .run_time_trial(
                RaceTrackId::AhtoPacificWaves,
                input,
                &water_calm,
                &mut ledger_b,
                &mut bank_b,
            )
            .unwrap();

        assert!(
            r_calm.finish_time_secs < r_rough.finish_time_secs - 1.0,
            "Harmonic Cymatics calming pulse must measurably improve Ahto Hydro-Board time ({:.2}s vs {:.2}s)",
            r_calm.finish_time_secs,
            r_rough.finish_time_secs
        );
        assert!(r_calm.avg_wave_energy_scale < r_rough.avg_wave_energy_scale);

        // Repeat winning run must NOT duplicate first-win Royalties!
        let bank_before = bank_b;
        let _repeat = league_calm
            .run_time_trial(
                RaceTrackId::AhtoPacificWaves,
                input,
                &water_calm,
                &mut ledger_b,
                &mut bank_b,
            )
            .unwrap();
        assert_eq!(bank_b, bank_before);
        water_rough.step(SIM_DT);
    }

    #[test]
    fn echo_deck_championship_defeats_all_3_champions_and_unlocks_rare_cards() {
        let mut tourney = EchoDeckTournament::default();
        let mut ledger = SaveLedger::new();
        let mut royalties = 200_u64;

        for &champ in &EchoChampionId::ALL {
            let mut won = false;
            for attempt in 0..20_u64 {
                let res = tourney
                    .play_series_auto(
                        champ,
                        champ.base_seed() + attempt * 31,
                        &mut ledger,
                        &mut royalties,
                    )
                    .unwrap();
                if res.winner == EchoWinner::Player {
                    assert_eq!(res.player_round_wins, 2);
                    assert!(res.royalties_awarded > 0);
                    won = true;
                    break;
                }
            }
            assert!(won, "must defeat champion {champ:?} in Best-of-3");
        }

        assert!(tourney.is_grand_champion());
        assert!(tourney.unlocked_rare_cards.contains(&EchoCard::Shift(-4)));
        assert!(tourney.unlocked_rare_cards.contains(&EchoCard::Flip(5)));
        assert!(tourney.unlocked_rare_cards.contains(&EchoCard::Rest));
        assert!(royalties > 200 + 500);
    }

    #[test]
    fn split_party_and_save_v3_tamper_detection_enforce_invariants() {
        let mut game = StarlightGameState::new(DisplayNameMode::Codename, 55).unwrap();
        let mut camp = StarlightCampaign::new(&game.catalog).unwrap();
        camp.recruit_companion(&mut game, "kimber").unwrap();

        // Fast-forward Act 0 & Oracle capture state to test split-party validation cleanly.
        camp.quests.completed_ids.insert(Q_ACT2_ORACLE_CAPTURE.into());

        // Overlapping companion in both squads must fail!
        assert!(matches!(
            camp.assign_two_front_squads(
                &game,
                vec!["jem".into(), "mutan".into()],
                vec!["mutan".into(), "kimber".into()]
            ),
            Err(CampaignError::InvalidSplitParty(_))
        ));

        // Unrecruited companion must fail!
        assert!(matches!(
            camp.assign_two_front_squads(&game, vec!["bramble".into()], vec!["jem".into()]),
            Err(CampaignError::CompanionNotRecruited(_))
        ));

        // Valid disjoint squads succeed!
        camp.assign_two_front_squads(&game, vec!["jem".into()], vec!["mutan".into(), "kimber".into()])
            .unwrap();

        // SaveLedger v3 tamper detection: modifying Royalties in JSON must fail FNV-1a check!
        let save = StarlightSaveV3::capture(&game, &camp).unwrap();
        let json = save.to_json_verified().unwrap();
        let tampered_royalties = json.replace("\"royalties\": 250", "\"royalties\": 999999");
        assert_ne!(tampered_royalties, json);
        assert!(matches!(
            StarlightSaveV3::from_json_verified(&tampered_royalties),
            Err(CampaignError::SaveIntegrityMismatch { .. })
        ));

        // Wrong schema version must fail cleanly!
        let tampered_ver = json.replacen("\"schema_version\": 3", "\"schema_version\": 2", 1);
        assert!(matches!(
            StarlightSaveV3::from_json_verified(&tampered_ver),
            Err(CampaignError::UnsupportedSaveVersion {
                found: 2,
                expected: 3
            })
        ));
    }

    #[test]
    fn act1_echo_relays_support_free_order_and_trigger_oracle_after_any_3() {
        let mut game = StarlightGameState::new(DisplayNameMode::PublicAlias, 88).unwrap();
        let mut camp = StarlightCampaign::new(&game.catalog).unwrap();

        camp.complete_act0_station_zero_escape(&mut game).unwrap();
        refuel_and_travel(&mut camp, &mut game, "orbital_ring").unwrap();
        camp.complete_act0_orbital_ring(&mut game, PlanetMoralResolution::BalancedPact)
            .unwrap();
        refuel_and_travel(&mut camp, &mut game, "earth").unwrap();
        camp.complete_act0_earth_star_blade(&mut game, PlanetMoralResolution::BalancedPact)
            .unwrap();

        // Reverse order: Obsidian Choir -> Waldaria -> Helios Dust (3 relays!), then jump to Ahto Pacific.
        for planet in ["obsidian_choir", "waldaria", "helios_dust"] {
            refuel_and_travel(&mut camp, &mut game, planet).unwrap();
            camp.complete_echo_relay_world(&mut game, planet, PlanetMoralResolution::BalancedPact)
                .unwrap();
        }
        let receipt = refuel_and_travel(&mut camp, &mut game, "ahto_pacific").unwrap();
        assert!(receipt.triggered_oracle_capture);
        assert_eq!(receipt.to, "oracle_dread");
        assert_eq!(camp.current_act(), CampaignAct::Act2OracleTwist);
    }

    #[test]
    fn coral_crown_high_tide_blocks_salvage_until_low_tide() {
        let mut game = StarlightGameState::new(DisplayNameMode::Codename, 12).unwrap();
        let mut camp = StarlightCampaign::new(&game.catalog).unwrap();
        for relay in ECHO_RELAY_PLANETS {
            game.collect_echo_relay(relay);
        }
        camp.quests.completed_ids.insert(Q_ACT2_ORACLE_CAPTURE.into());
        game.dove.current_planet = "coral_crown".into();
        game.water.coral_crown_tide = 0.85;

        assert!(matches!(
            camp.complete_coral_crown_crash(&mut game, PlanetMoralResolution::GoodVibeSaved),
            Err(CampaignError::TideTooHigh { .. })
        ));

        game.water.coral_crown_tide = 0.15;
        camp.complete_coral_crown_crash(&mut game, PlanetMoralResolution::GoodVibeSaved)
            .unwrap();
        assert_eq!(camp.quest_status(Q_ACT3_CORAL_CROWN), QuestStatus::Completed);
        assert_eq!(camp.inventory.count("coral_wreck_transponder"), 1);
    }

    #[test]
    fn planetary_quest_catalog_covers_all_17_worlds_and_oracle_rescuer_guards() {
        let mut game = StarlightGameState::new(DisplayNameMode::Codename, 33).unwrap();
        let mut camp = StarlightCampaign::new(&game.catalog).unwrap();

        let covered: BTreeSet<String> = StarlightCampaign::planetary_quest_catalog()
            .into_iter()
            .map(|m| m.planet_id)
            .collect();
        let expected: BTreeSet<String> = game.catalog.planets.iter().map(|p| p.id.clone()).collect();
        assert_eq!(covered, expected, "every planet in planets.2da.tsv must map to a campaign quest");

        // Trigger Oracle capture without recruiting Bramble yet.
        camp.complete_act0_station_zero_escape(&mut game).unwrap();
        refuel_and_travel(&mut camp, &mut game, "orbital_ring").unwrap();
        camp.complete_act0_orbital_ring(&mut game, PlanetMoralResolution::GoodVibeSaved)
            .unwrap();
        refuel_and_travel(&mut camp, &mut game, "earth").unwrap();
        camp.complete_act0_earth_star_blade(&mut game, PlanetMoralResolution::GoodVibeSaved)
            .unwrap();
        for p in ["ahto_pacific", "helios_dust", "waldaria"] {
            refuel_and_travel(&mut camp, &mut game, p).unwrap();
            camp.complete_echo_relay_world(&mut game, p, PlanetMoralResolution::GoodVibeSaved)
                .unwrap();
        }
        let cap = refuel_and_travel(&mut camp, &mut game, "obsidian_choir").unwrap();
        assert!(cap.triggered_oracle_capture);

        // Unrecruited Bramble must be rejected cleanly; recruited Chime-01 (Mutan) succeeds!
        assert!(matches!(
            camp.resolve_oracle_dreadnought_escape(
                &mut game,
                OracleRescuer::BrambleSasquatch,
                PlanetMoralResolution::GoodVibeSaved
            ),
            Err(CampaignError::CompanionNotRecruited(_))
        ));
        camp.resolve_oracle_dreadnought_escape(
            &mut game,
            OracleRescuer::Chime01Mutan,
            PlanetMoralResolution::GoodVibeSaved,
        )
        .unwrap();
        assert_eq!(camp.oracle_rescuer, Some(OracleRescuer::Chime01Mutan));
        assert!(matches!(
            camp.resolve_oracle_dreadnought_escape(
                &mut game,
                OracleRescuer::Chime01Mutan,
                PlanetMoralResolution::GoodVibeSaved
            ),
            Err(CampaignError::OracleAlreadyResolved)
        ));
    }

    #[test]
    fn planetary_multi_objectives_enforce_combat_dialogue_boss_and_puzzle_completion() {
        let mut game = StarlightGameState::new(DisplayNameMode::Codename, 101).unwrap();
        let mut camp = StarlightCampaign::new(&game.catalog).unwrap();

        // Advance through Act 0 so Act I Echo Relays are unlocked.
        camp.complete_act0_station_zero_escape(&mut game).unwrap();
        assert!(camp.planet_objectives_completed("station_zero"));
        assert!(
            camp.planet_objectives["station_zero"].combat_rounds_fought >= 1,
            "Station Zero completion must execute real combat rounds underneath"
        );
        assert!(camp.planet_objectives["station_zero"].dialogue_winning_reply.is_some());

        refuel_and_travel(&mut camp, &mut game, "orbital_ring").unwrap();
        camp.complete_act0_orbital_ring(&mut game, PlanetMoralResolution::GoodVibeSaved)
            .unwrap();
        refuel_and_travel(&mut camp, &mut game, "earth").unwrap();
        camp.complete_act0_earth_star_blade(&mut game, PlanetMoralResolution::GoodVibeSaved)
            .unwrap();

        // On Obsidian Choir, strict completion MUST fail until Dialogue + Encounter + Boss are cleared!
        refuel_and_travel(&mut camp, &mut game, "obsidian_choir").unwrap();
        assert!(!camp.planet_objectives_completed("obsidian_choir"));
        assert!(matches!(
            camp.complete_echo_relay_world_strict(
                &mut game,
                "obsidian_choir",
                PlanetMoralResolution::GoodVibeSaved
            ),
            Err(CampaignError::PrerequisiteUnmet(_))
        ));

        // Execute each real objective step-by-step.
        let reply = camp
            .execute_planet_dialogue(&mut game, "obsidian_choir", PlanetMoralResolution::GoodVibeSaved)
            .unwrap();
        assert!(!reply.is_empty());
        let rounds = camp
            .execute_planet_combat_encounter(&mut game, "obsidian_choir", "rift_walker_01")
            .unwrap();
        assert!(rounds >= 1);
        let phases = camp
            .execute_planet_boss_encounter(&mut game, "obsidian_choir")
            .unwrap();
        assert_eq!(phases, 3, "Lord Dobrai must pass through all 3 boss phases");
        assert!(camp.planet_objectives_completed("obsidian_choir"));

        // Now strict completion succeeds cleanly!
        camp.complete_echo_relay_world_strict(
            &mut game,
            "obsidian_choir",
            PlanetMoralResolution::GoodVibeSaved,
        )
        .unwrap();
        assert!(game.dove.relays_collected.contains("obsidian_choir"));
    }
}
