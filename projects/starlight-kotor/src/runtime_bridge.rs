// SPDX-License-Identifier: MPL-2.0
//! Live Genny/Persona character roster, [`SharedAnimRuntime`] + Instinct pack adapter,
//! and [`SiskoBallisticWorld`] `120 Hz` ballistics bridge for **The Vibe** (Project Starlight).
//!
//! Architecture & single-authority invariants:
//! - **Character Roster (`StarlightCharacterRoster`):** Routes all 10 human leads to
//!   zero-credit parametric **Genny / Super-Persona + Hair** (`CoordFrame::GennyYUpPlusXLeft`,
//!   ARKit-52 facial lip-sync enabled), eliminating bloated ~250k-tri Meshy human GLBs and
//!   fixing `stormer.glb`'s missing bones & scale defect at 0 Meshy credits. Routes the 4
//!   non-human heroes/boss (`Bramble`, `Chime-01`, `Aegis-11`, `Dobrai Boss`) to vetted
//!   `res://` GLB profiles with explicit ancestor scale-trap guards (notably `Chime-01`'s
//!   `ancestor_scale_fix = 100.0` neutralizing the verified `0.01×` world-scale trap).
//! - **Animation Runtime (`StarlightAnimRigSet`):** Wraps `foreplay_core::shared_anim::SharedAnimRuntime`
//!   for Star Light (`jem`), Bramble (`bramble`), Chime-01 (`mutan`), and Dobrai Boss (`dobrai_boss`),
//!   driving `Idle`, `Run`, `TwoHandLance`, `PlayInstrument`, `CinematicTalk`, `Swim`, and
//!   `HoverFlight` with height-scaled analytical two-hand IK and ARKit-52 dialogue lip-sync.
//! - **Ballistics Bridge (`StarlightBallisticCombatBridge`):** Wraps `foreplay_fps::sisko_bridge::SiskoBallisticWorld`
//!   at `120 Hz` fixed step (`SISKO_FIXED_TICK_HZ`), pulling immutable live-HP snapshots from
//!   [`StarlightGameState`]'s `combat.rtwp` health authority and applying each [`SiskoHitProposal`]
//!   strictly once through [`SiskoHitDeliveryGate`].

use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::TAU;
use std::path::Path;

use bevy_math::Vec3;
use foreplay_assets::RigDialect;
use foreplay_core::locomotion_crafter::JointTrs;
use foreplay_core::metahuman_contextual::{FACS_CHANNEL_COUNT, FacsControl};
use foreplay_core::shared_anim::{
    AnimActionState, CanonicalRigBone, CoordFrame, FIPACK_CLIPS_SECTION_MAGIC, FacialWeightFrame,
    HandIkTarget, InstinctPackManifest, InstrumentKind, RigSkeletonMap, SharedAnimError,
    SharedAnimInput, SharedAnimOutput, SharedAnimRuntime, TwoHandIkConstraint,
    encode_open_instinct_fipack,
};
use foreplay_fps::sisko_bridge::{
    SISKO_FIXED_DT, SISKO_FIXED_TICK_HZ, SiskoBallisticWorld, SiskoBridgeError, SiskoFireRequest,
    SiskoHitDeliveryGate, SiskoHitFeedbackEvent, SiskoHitProposal, SiskoHitZone, SiskoObstacle,
    SiskoStepReport, SiskoSurfaceEvent, SiskoSurfaceMaterial, SiskoTargetSnapshot,
    SiskoWeaponBallisticProfile, SiskoWeaponKind,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use crate::StarlightGameState;

mod serde_vec3 {
    use super::*;

    pub(super) fn serialize<S: Serializer>(v: &Vec3, s: S) -> Result<S::Ok, S::Error> {
        v.to_array().serialize(s)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec3, D::Error> {
        <[f32; 3]>::deserialize(d).map(Vec3::from_array)
    }
}

/// Typed errors returned by `runtime_bridge` roster, animation, and ballistic adapters.
#[derive(Debug, Error)]
pub enum RuntimeBridgeError {
    #[error("unknown actor `{0}` in Starlight runtime bridge")]
    UnknownActor(String),
    #[error("unknown combatant `{0}` in RPG health authority")]
    UnknownCombatant(String),
    #[error("roster validation failed for actor `{actor_id}`: {reason}")]
    RosterInvariantViolation { actor_id: String, reason: String },
    #[error("missing required canonical bone `{bone:?}` on rig `{actor_id}`")]
    MissingCanonicalBone {
        actor_id: String,
        bone: CanonicalRigBone,
    },
    #[error("invalid spatial proxy for `{actor_id}`: {reason}")]
    InvalidSpatialProxy {
        actor_id: String,
        reason: &'static str,
    },
    #[error(transparent)]
    SharedAnim(#[from] SharedAnimError),
    #[error(transparent)]
    Sisko(#[from] SiskoBridgeError),
}

// ============================================================================
// 1. StarlightCharacterRoster — Canonical /fpdev Zero-Waste Asset Routing
// ============================================================================

/// Canonical `res://` VFS path for the validated rigged Bramble Sasquatch GLB (`assets/characters/bramble_sasquatch.glb`).
pub const BRAMBLE_SASQUATCH_RES_PATH: &str = "res://assets/characters/bramble_sasquatch.glb";

/// Canonical `res://` VFS path for the validated rigged Dobrai Boss GLB (`assets/characters/dobrai_boss_ue5.glb`).
pub const DOBRAI_BOSS_RES_PATH: &str = "res://assets/characters/dobrai_boss_ue5.glb";

/// Canonical `res://` VFS path for the validated Platinum Dove exterior corvette GLB (`assets/ships/platinum_dove_exterior.glb`).
pub const PLATINUM_DOVE_EXTERIOR_RES_PATH: &str = "res://assets/ships/platinum_dove_exterior.glb";

/// Canonical `res://` VFS path for Chime-01 (`mutan`) procedural buddy-bot recipe (`0` Meshy credits).
pub const CHIME01_BOT_RES_PATH: &str = "res://assets/personas/chime01.bot.json";

/// Canonical `res://` VFS path for STATIC-9 procedural assassin-droid recipe (`0` Meshy credits).
pub const STATIC9_BOT_RES_PATH: &str = "res://assets/personas/static9.bot.json";

/// Canonical `res://` VFS path for Aegis-11 (`pegas`) heavy companion mech recipe (`0` Meshy credits).
pub const PEGAS_MECH_RES_PATH: &str = "res://assets/personas/pegas.mech.json";

/// Canonical `res://` VFS path for the open-licensed (`CC0-1.0`) binary `FPACK02` Instinct animation pack.
pub const STARLIGHT_CORE_FIPACK_RES_PATH: &str = "res://assets/animations/starlight_core.fipack";

/// Vetted static hard-surface hero GLB profile (e.g. **The Platinum Dove** exterior hull).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StaticHeroAssetProfile {
    pub id: String,
    pub display_name_id: String,
    pub res_path: String,
    pub mount_scale: f32,
    pub raw_bounds_m: [f32; 3],
    pub triangle_count: u32,
    pub meshy_credits_spent: u32,
}

impl StaticHeroAssetProfile {
    /// Mounted world-space bounding dimensions in meters (`raw_bounds_m * mount_scale`).
    #[must_use]
    pub fn mounted_bounds_m(&self) -> [f32; 3] {
        [
            self.raw_bounds_m[0] * self.mount_scale,
            self.raw_bounds_m[1] * self.mount_scale,
            self.raw_bounds_m[2] * self.mount_scale,
        ]
    }
}

/// High-level roster species/body classification governing asset routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActorArchetype {
    HumanLead,
    SasquatchHero,
    MutanCompanionBot,
    AssassinDroid,
    HeavyMechCompanion,
    BossCreature,
}

/// Zero-credit parametric **Genny / Super-Persona + Hair** character profile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GennyPersonaProfile {
    pub persona_id: String,
    pub hair_preset: String,
    pub wardrobe_shell: String,
    pub height_m: f32,
    pub coord_frame: CoordFrame,
    pub arkit52_lipsync_enabled: bool,
    pub meshy_credits_spent: u32,
    /// Legacy bloated or defective GLB superseded by this parametric Genny profile (if any).
    pub replaces_legacy_glb: Option<String>,
}

impl GennyPersonaProfile {
    /// Canonical `res://assets/personas/<id>.persona.json` recipe VFS path for this Genny lead.
    #[must_use]
    pub fn recipe_res_path(&self) -> String {
        let slug = self
            .persona_id
            .strip_prefix("genny_persona_")
            .unwrap_or(&self.persona_id);
        let canonical = match slug {
            "jerrica" => "jennifer",
            "kimber" => "cassidy",
            "aja" => "nadia",
            "shana" => "tessa",
            "pizzazz" => "vesper",
            "roxy" => "maren",
            "stormer" => "lyra",
            "andro" => "vane",
            other => other,
        };
        format!("res://assets/personas/{canonical}.persona.json")
    }
}

/// Vetted non-human rigged GLB profile with explicit scale-trap & retargeting guards.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RiggedGlbProfile {
    /// Virtual filesystem `res://` asset path (never a host-local absolute path).
    pub res_path: String,
    pub rig_dialect: RigDialect,
    pub coord_frame: CoordFrame,
    /// Direct user scale multiplier applied after ancestor normalization (`1.0` unless rescaled).
    pub scale_fix: f32,
    /// Ancestor node scale guard (e.g. `100.0` neutralizing `mutan.glb`'s `0.01×` Armature trap).
    pub ancestor_scale_fix: f32,
    /// Measured unnormalized world height before `ancestor_scale_fix` (`0.0082 m` on raw `mutan.glb`).
    pub raw_world_height_m: f32,
    /// Intended final rendered world height in meters after normalization.
    pub height_m: f32,
    /// Optional alternate compact gameplay height in meters (e.g. Chime-01 `0.56 m` vent mode).
    pub compact_height_m: Option<f32>,
    pub canonical_bones_mapped: u8,
    pub canonical_bones_total: u8,
    pub instinct_core_mapped: u8,
    pub use_own_skin_retargeter: bool,
    pub arkit52_lipsync_enabled: bool,
}

impl RiggedGlbProfile {
    /// Effective rendered world height in meters after applying `ancestor_scale_fix * scale_fix`.
    #[inline]
    #[must_use]
    pub fn normalized_world_height_m(&self) -> f32 {
        self.raw_world_height_m * self.ancestor_scale_fix * self.scale_fix
    }

    /// Returns `true` when an ancestor scale multiplier (`!= 1.0`) is guarding a raw cm-scale GLB.
    #[inline]
    #[must_use]
    pub fn has_ancestor_scale_guard(&self) -> bool {
        (self.ancestor_scale_fix - 1.0).abs() > 1e-3
    }

    /// Relative multiplier to enter optional compact gameplay stature (e.g. Chime-01 `0.56 m` vent mode).
    #[must_use]
    pub fn compact_scale_multiplier(&self) -> Option<f32> {
        let compact = self.compact_height_m?;
        let base = self.normalized_world_height_m();
        (base > 1e-4 && compact > 0.0).then_some(compact / base)
    }
}

/// Canonical asset source routing for a Starlight actor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CharacterAssetSource {
    GennyPersona(GennyPersonaProfile),
    RiggedGlb(RiggedGlbProfile),
}

impl CharacterAssetSource {
    #[must_use]
    pub const fn is_genny_persona(&self) -> bool {
        matches!(self, Self::GennyPersona(_))
    }

    #[must_use]
    pub const fn is_rigged_glb(&self) -> bool {
        matches!(self, Self::RiggedGlb(_))
    }

    #[must_use]
    pub const fn coord_frame(&self) -> CoordFrame {
        match self {
            Self::GennyPersona(p) => p.coord_frame,
            Self::RiggedGlb(g) => g.coord_frame,
        }
    }

    #[must_use]
    pub const fn arkit52_lipsync_enabled(&self) -> bool {
        match self {
            Self::GennyPersona(p) => p.arkit52_lipsync_enabled,
            Self::RiggedGlb(g) => g.arkit52_lipsync_enabled,
        }
    }

    #[must_use]
    pub fn rendered_height_m(&self) -> f32 {
        match self {
            Self::GennyPersona(p) => p.height_m,
            Self::RiggedGlb(g) => g.normalized_world_height_m(),
        }
    }

    /// Canonical `res://assets/...` VFS path for this character (either its real `.glb` or
    /// its engine-readable `.persona.json` / `.bot.json` / `.mech.json` procedural recipe).
    #[must_use]
    pub fn canonical_res_path(&self) -> String {
        match self {
            Self::GennyPersona(p) => p.recipe_res_path(),
            Self::RiggedGlb(g) => g.res_path.clone(),
        }
    }
}

/// Single party or boss actor definition in [`StarlightCharacterRoster`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StarlightActorEntry {
    pub id: String,
    pub display_name_id: String,
    pub public_name: String,
    pub codename: String,
    pub archetype: ActorArchetype,
    pub source: CharacterAssetSource,
}

impl StarlightActorEntry {
    /// Canonical `res://assets/...` VFS path resolving to an on-disk asset or procedural recipe.
    #[must_use]
    pub fn canonical_res_path(&self) -> String {
        self.source.canonical_res_path()
    }
}

/// Canonical 14-actor party & boss roster implementing `/fpdev` zero-waste asset routing:
/// - **10 human leads** -> `CharacterAssetSource::GennyPersona` (`CoordFrame::GennyYUpPlusXLeft`,
///   ARKit-52 lip-sync, `0` Meshy credits)
/// - **4 non-human heroes / boss** -> `CharacterAssetSource::RiggedGlb` with explicit rig dialect
///   and ancestor scale guards (`Bramble`, `Chime-01`, `Aegis-11`, `Dobrai Boss`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StarlightCharacterRoster {
    actors: Vec<StarlightActorEntry>,
}

impl StarlightCharacterRoster {
    /// Constructs and validates the canonical 14-actor Starlight roster.
    #[must_use]
    pub fn canonical() -> Self {
        let human = |id: &str,
                     display_name_id: &str,
                     public_name: &str,
                     codename: &str,
                     hair_preset: &str,
                     wardrobe_shell: &str,
                     height_m: f32,
                     replaces_legacy_glb: Option<&str>| {
            StarlightActorEntry {
                id: id.to_string(),
                display_name_id: display_name_id.to_string(),
                public_name: public_name.to_string(),
                codename: codename.to_string(),
                archetype: ActorArchetype::HumanLead,
                source: CharacterAssetSource::GennyPersona(GennyPersonaProfile {
                    persona_id: format!("genny_persona_{id}"),
                    hair_preset: hair_preset.to_string(),
                    wardrobe_shell: wardrobe_shell.to_string(),
                    height_m,
                    coord_frame: CoordFrame::GennyYUpPlusXLeft,
                    arkit52_lipsync_enabled: true,
                    meshy_credits_spent: 0,
                    replaces_legacy_glb: replaces_legacy_glb.map(str::to_string),
                }),
            }
        };

        let actors = vec![
            // === 10 Human Leads (100% Genny / Super-Persona + Hair, 0 Meshy credits) ===
            human(
                "jem",
                "hero_stage",
                "Star Light",
                "Jem",
                "starlight_prism_waves",
                "prism_stage_suit",
                1.70,
                Some("characters/jem.glb"),
            ),
            human(
                "jerrica",
                "hero_civ",
                "Jennifer",
                "Jerrica",
                "jennifer_studio_bob",
                "sanno_studio_blazer",
                1.70,
                None,
            ),
            human(
                "kimber",
                "band_kimber",
                "Cassidy",
                "Kimber",
                "cassidy_synth_layers",
                "stagecraft_keytar_jacket",
                1.68,
                None,
            ),
            human(
                "aja",
                "band_aja",
                "Nadia",
                "Aja",
                "nadia_cobalt_cut",
                "power_chord_flight_vest",
                1.73,
                None,
            ),
            human(
                "shana",
                "band_shana",
                "Tessa",
                "Shana",
                "tessa_violet_curls",
                "pure_tuner_percussion_coat",
                1.69,
                Some("characters/shana.glb"),
            ),
            human(
                "pizzazz",
                "rival_pizzazz",
                "Vesper",
                "Pizzazz",
                "vesper_neon_spikes",
                "feedback_overlord_trench",
                1.74,
                None,
            ),
            human(
                "roxy",
                "rival_roxy",
                "Maren",
                "Roxy",
                "maren_chrome_shag",
                "noise_assassin_leathers",
                1.71,
                None,
            ),
            human(
                "stormer",
                "rival_stormer",
                "Lyra",
                "Stormer",
                "lyra_cyan_asymmetric",
                "static_keyboardist_parka",
                1.69,
                Some("characters/stormer.glb"),
            ),
            human(
                "rio",
                "knight_rio",
                "Quest Cosmonaut",
                "Rio",
                "rio_cosmonaut_crop",
                "prism_guardian_flightsuit",
                1.82,
                None,
            ),
            human(
                "andro",
                "infiltrator_andro",
                "Vane",
                "Andro",
                "vane_orbital_sweep",
                "orbital_infiltrator_rig",
                1.79,
                None,
            ),
            // === 5 Non-Human Companions & Boss (Real GLBs + Zero-Credit Procedural Recipes) ===
            StarlightActorEntry {
                id: "bramble".to_string(),
                display_name_id: "sasquatch_ally".to_string(),
                public_name: "Bramble".to_string(),
                codename: "Bramble (Sasquatch)".to_string(),
                archetype: ActorArchetype::SasquatchHero,
                source: CharacterAssetSource::RiggedGlb(RiggedGlbProfile {
                    res_path: BRAMBLE_SASQUATCH_RES_PATH.to_string(),
                    rig_dialect: RigDialect::Ue5Mannequin,
                    coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
                    scale_fix: 1.0,
                    ancestor_scale_fix: 1.0,
                    raw_world_height_m: 2.02,
                    height_m: 2.02,
                    compact_height_m: None,
                    canonical_bones_mapped: 22,
                    canonical_bones_total: 22,
                    instinct_core_mapped: 6,
                    use_own_skin_retargeter: true,
                    arkit52_lipsync_enabled: false,
                }),
            },
            StarlightActorEntry {
                id: "mutan".to_string(),
                display_name_id: "bot_mutan".to_string(),
                public_name: "Chime-01".to_string(),
                codename: "Mutan".to_string(),
                archetype: ActorArchetype::MutanCompanionBot,
                source: CharacterAssetSource::RiggedGlb(RiggedGlbProfile {
                    res_path: CHIME01_BOT_RES_PATH.to_string(),
                    rig_dialect: RigDialect::Mixamo,
                    coord_frame: CoordFrame::PersonaMeshyYUpMinusXLeft,
                    scale_fix: 1.0,
                    ancestor_scale_fix: 100.0,
                    raw_world_height_m: 0.0082,
                    height_m: 0.82,
                    compact_height_m: Some(0.56),
                    canonical_bones_mapped: 22,
                    canonical_bones_total: 22,
                    instinct_core_mapped: 6,
                    use_own_skin_retargeter: true,
                    arkit52_lipsync_enabled: false,
                }),
            },
            StarlightActorEntry {
                id: "static9".to_string(),
                display_name_id: "bot_hk".to_string(),
                public_name: "STATIC-9".to_string(),
                codename: "STATIC-9".to_string(),
                archetype: ActorArchetype::AssassinDroid,
                source: CharacterAssetSource::RiggedGlb(RiggedGlbProfile {
                    res_path: STATIC9_BOT_RES_PATH.to_string(),
                    rig_dialect: RigDialect::Ue5Mannequin,
                    coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
                    scale_fix: 1.0,
                    ancestor_scale_fix: 1.0,
                    raw_world_height_m: 1.88,
                    height_m: 1.88,
                    compact_height_m: None,
                    canonical_bones_mapped: 22,
                    canonical_bones_total: 22,
                    instinct_core_mapped: 6,
                    use_own_skin_retargeter: true,
                    arkit52_lipsync_enabled: false,
                }),
            },
            StarlightActorEntry {
                id: "pegas".to_string(),
                display_name_id: "mech_pegas".to_string(),
                public_name: "Aegis-11".to_string(),
                codename: "Pegas".to_string(),
                archetype: ActorArchetype::HeavyMechCompanion,
                source: CharacterAssetSource::RiggedGlb(RiggedGlbProfile {
                    res_path: PEGAS_MECH_RES_PATH.to_string(),
                    rig_dialect: RigDialect::Ue5Mannequin,
                    coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
                    scale_fix: 1.0,
                    ancestor_scale_fix: 1.0,
                    raw_world_height_m: 11.4,
                    height_m: 11.4,
                    compact_height_m: None,
                    canonical_bones_mapped: 22,
                    canonical_bones_total: 22,
                    instinct_core_mapped: 6,
                    use_own_skin_retargeter: true,
                    arkit52_lipsync_enabled: false,
                }),
            },
            StarlightActorEntry {
                id: "dobrai_boss".to_string(),
                display_name_id: "boss_dobrai".to_string(),
                public_name: "Dobrai Boss".to_string(),
                codename: "Dobrai".to_string(),
                archetype: ActorArchetype::BossCreature,
                source: CharacterAssetSource::RiggedGlb(RiggedGlbProfile {
                    res_path: DOBRAI_BOSS_RES_PATH.to_string(),
                    rig_dialect: RigDialect::Ue5Mannequin,
                    coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
                    scale_fix: 1.0,
                    ancestor_scale_fix: 1.0,
                    raw_world_height_m: 2.35,
                    height_m: 2.35,
                    compact_height_m: None,
                    canonical_bones_mapped: 22,
                    canonical_bones_total: 22,
                    instinct_core_mapped: 6,
                    use_own_skin_retargeter: true,
                    arkit52_lipsync_enabled: false,
                }),
            },
        ];

        let roster = Self { actors };
        debug_assert!(roster.validate().is_ok());
        roster
    }

    #[must_use]
    pub fn actors(&self) -> &[StarlightActorEntry] {
        &self.actors
    }

    /// Validated static exterior hull profile for **The Platinum Dove** hero corvette
    /// (`res://assets/ships/platinum_dove_exterior.glb`, mounted at `15.0×` = `28.5 × 7.5 × 21.1 m`).
    #[must_use]
    pub fn platinum_dove_exterior() -> StaticHeroAssetProfile {
        StaticHeroAssetProfile {
            id: "platinum_dove_exterior".to_string(),
            display_name_id: "ship_home".to_string(),
            res_path: PLATINUM_DOVE_EXTERIOR_RES_PATH.to_string(),
            mount_scale: 15.0,
            raw_bounds_m: [1.903, 0.502, 1.408],
            triangle_count: 30_000,
            meshy_credits_spent: 30,
        }
    }

    #[must_use]
    pub fn get(&self, id: &str) -> Option<&StarlightActorEntry> {
        self.actors.iter().find(|a| a.id == id)
    }

    pub fn human_leads(&self) -> impl Iterator<Item = &StarlightActorEntry> {
        self.actors
            .iter()
            .filter(|a| a.archetype == ActorArchetype::HumanLead)
    }

    pub fn non_human_actors(&self) -> impl Iterator<Item = &StarlightActorEntry> {
        self.actors
            .iter()
            .filter(|a| a.archetype != ActorArchetype::HumanLead)
    }

    /// Total external Meshy credits spent on the 10 human leads (strictly `0`).
    #[must_use]
    pub fn total_human_meshy_credits(&self) -> u32 {
        self.human_leads()
            .map(|a| match &a.source {
                CharacterAssetSource::GennyPersona(p) => p.meshy_credits_spent,
                CharacterAssetSource::RiggedGlb(_) => 1,
            })
            .sum()
    }

    /// Verifies all `/fpdev` asset-routing, coordinate-frame, scale-guard, and VFS-path invariants.
    pub fn validate(&self) -> Result<(), RuntimeBridgeError> {
        let mut seen_ids = BTreeSet::new();
        for actor in &self.actors {
            if !seen_ids.insert(actor.id.as_str()) {
                return Err(RuntimeBridgeError::RosterInvariantViolation {
                    actor_id: actor.id.clone(),
                    reason: "duplicate actor id in roster".into(),
                });
            }
            match (&actor.archetype, &actor.source) {
                (ActorArchetype::HumanLead, CharacterAssetSource::GennyPersona(p)) => {
                    if p.coord_frame != CoordFrame::GennyYUpPlusXLeft {
                        return Err(RuntimeBridgeError::RosterInvariantViolation {
                            actor_id: actor.id.clone(),
                            reason: format!(
                                "human lead must use CoordFrame::GennyYUpPlusXLeft, got {:?}",
                                p.coord_frame
                            ),
                        });
                    }
                    if !p.arkit52_lipsync_enabled {
                        return Err(RuntimeBridgeError::RosterInvariantViolation {
                            actor_id: actor.id.clone(),
                            reason: "human lead must have ARKit-52 facial lip-sync enabled".into(),
                        });
                    }
                    if p.meshy_credits_spent != 0 {
                        return Err(RuntimeBridgeError::RosterInvariantViolation {
                            actor_id: actor.id.clone(),
                            reason: "human lead must spend 0 Meshy credits".into(),
                        });
                    }
                    if !p.height_m.is_finite() || p.height_m <= 1.0 || p.height_m >= 2.4 {
                        return Err(RuntimeBridgeError::RosterInvariantViolation {
                            actor_id: actor.id.clone(),
                            reason: format!("implausible human height {} m", p.height_m),
                        });
                    }
                }
                (ActorArchetype::HumanLead, CharacterAssetSource::RiggedGlb(_)) => {
                    return Err(RuntimeBridgeError::RosterInvariantViolation {
                        actor_id: actor.id.clone(),
                        reason: "human lead must route to GennyPersona, never a Meshy GLB".into(),
                    });
                }
                (_, CharacterAssetSource::RiggedGlb(g)) => {
                    if !g.res_path.starts_with("res://") || g.res_path.contains("..") {
                        return Err(RuntimeBridgeError::RosterInvariantViolation {
                            actor_id: actor.id.clone(),
                            reason: format!("GLB path `{}` must be a res:// VFS path", g.res_path),
                        });
                    }
                    if !g.scale_fix.is_finite()
                        || g.scale_fix <= 0.0
                        || !g.ancestor_scale_fix.is_finite()
                        || g.ancestor_scale_fix <= 0.0
                    {
                        return Err(RuntimeBridgeError::RosterInvariantViolation {
                            actor_id: actor.id.clone(),
                            reason: "scale_fix and ancestor_scale_fix must be finite and > 0"
                                .into(),
                        });
                    }
                    let normalized = g.normalized_world_height_m();
                    if (normalized - g.height_m).abs() > 0.025 {
                        return Err(RuntimeBridgeError::RosterInvariantViolation {
                            actor_id: actor.id.clone(),
                            reason: format!(
                                "normalized height {normalized:.4} m disagrees with target {:.4} m (unguarded scale trap?)",
                                g.height_m
                            ),
                        });
                    }
                    if g.canonical_bones_mapped < g.canonical_bones_total {
                        return Err(RuntimeBridgeError::RosterInvariantViolation {
                            actor_id: actor.id.clone(),
                            reason: format!(
                                "incomplete canonical bone map {}/{}",
                                g.canonical_bones_mapped, g.canonical_bones_total
                            ),
                        });
                    }
                }
                (_, CharacterAssetSource::GennyPersona(_)) => {
                    return Err(RuntimeBridgeError::RosterInvariantViolation {
                        actor_id: actor.id.clone(),
                        reason: "non-human actor routed to GennyPersona without bespoke rig".into(),
                    });
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// 2. StarlightAnimRigSet — SharedAnimRuntime + Instinct Pack Integration
// ============================================================================

/// License classification extracted from an Instinct `.fipack` header / `manifest.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InstinctPackLicenseTier {
    /// Open-licensed, shareable pack safe for shipping builds.
    ShippableOpenLicense,
    /// Private or non-shareable source pack (e.g. `rosebud-test`); local prototyping only!
    LocalPrototypeOnly,
}

/// Receipt emitted after inspecting and attaching a binary `.fipack` container.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InstinctPackAttachmentReport {
    pub actor_id: String,
    pub pack_name: String,
    pub format_magic: String,
    pub format_version: u8,
    pub section_count: usize,
    pub clip_count: usize,
    pub license_tier: InstinctPackLicenseTier,
}

/// Per-actor animation controller wrapping [`SharedAnimRuntime`].
#[derive(Clone, Debug)]
pub struct ActorAnimController {
    pub actor_id: String,
    pub runtime: SharedAnimRuntime,
    pub arkit52_enabled: bool,
    pub default_instrument: InstrumentKind,
    pub last_output: Option<SharedAnimOutput>,
    pub last_ik_constraint: Option<TwoHandIkConstraint>,
}

/// Scales every joint translation in `base` by `scale` while preserving bone names, parents,
/// rotations, and explicit [`CoordFrame`].
fn build_scaled_rig(
    rig_name: &str,
    base: &RigSkeletonMap,
    scale: f32,
) -> Result<RigSkeletonMap, RuntimeBridgeError> {
    let source_pose = CoordFrame::ForeplayYUpPlusXLeft
        .convert_pose(base.coord_frame, &base.canonical_rest_pose);
    let scaled_rest: Vec<JointTrs> = source_pose
        .joints
        .iter()
        .map(|j| JointTrs {
            translation: j.translation * scale,
            rotation: j.rotation,
            scale: j.scale,
        })
        .collect();
    Ok(RigSkeletonMap::from_skeleton(
        rig_name,
        base.coord_frame,
        base.bone_names.clone(),
        base.parents.clone(),
        scaled_rest,
    )?)
}

/// Computes an anatomically reachable, height-scaled [`TwoHandIkConstraint`] in canonical
/// component space for any actor stature (from `0.82 m` Chime-01 to `2.35 m` Dobrai Boss).
#[must_use]
pub fn scaled_two_hand_ik_for_rig(
    rig: &RigSkeletonMap,
    kind: InstrumentKind,
    phase: f32,
) -> TwoHandIkConstraint {
    let scale = (rig.pelvis_height_m / 0.94).clamp(0.35, 8.0);
    let beat = (phase * TAU).sin();
    let double_beat = (phase * TAU * 2.0).sin();

    match kind {
        InstrumentKind::TwoHandLance => {
            let right_hand_pos = Vec3::new(
                -0.14 * scale,
                rig.pelvis_height_m + 0.28 * scale,
                0.24 * scale,
            );
            let shaft_dir = Vec3::new(0.86, 0.14, 0.48).normalize();
            let hand_spacing = 0.26 * scale;
            let left_hand_pos = right_hand_pos + shaft_dir * hand_spacing;
            TwoHandIkConstraint {
                right_hand: Some(HandIkTarget {
                    position: right_hand_pos,
                    rotation: None,
                    pole_hint: Some(right_hand_pos + Vec3::new(-0.28 * scale, -0.16 * scale, -0.22 * scale)),
                    weight: 1.0,
                }),
                left_hand: Some(HandIkTarget {
                    position: left_hand_pos,
                    rotation: None,
                    pole_hint: Some(left_hand_pos + Vec3::new(0.28 * scale, -0.16 * scale, -0.22 * scale)),
                    weight: 1.0,
                }),
            }
        }
        InstrumentKind::Keytar => TwoHandIkConstraint {
            left_hand: Some(HandIkTarget {
                position: Vec3::new(
                    0.20 * scale,
                    rig.pelvis_height_m + (0.26 + 0.02 * beat) * scale,
                    0.26 * scale,
                ),
                rotation: None,
                pole_hint: Some(Vec3::new(
                    0.40 * scale,
                    rig.pelvis_height_m + 0.14 * scale,
                    0.02 * scale,
                )),
                weight: 1.0,
            }),
            right_hand: Some(HandIkTarget {
                position: Vec3::new(
                    (-0.12 + 0.025 * beat) * scale,
                    rig.pelvis_height_m + 0.20 * scale,
                    0.26 * scale,
                ),
                rotation: None,
                pole_hint: Some(Vec3::new(
                    -0.38 * scale,
                    rig.pelvis_height_m + 0.12 * scale,
                    -0.02 * scale,
                )),
                weight: 1.0,
            }),
        },
        InstrumentKind::Drums => TwoHandIkConstraint {
            left_hand: Some(HandIkTarget {
                position: Vec3::new(
                    0.18 * scale,
                    rig.pelvis_height_m + (0.24 + 0.05 * beat.max(0.0)) * scale,
                    0.28 * scale,
                ),
                rotation: None,
                pole_hint: Some(Vec3::new(
                    0.38 * scale,
                    rig.pelvis_height_m + 0.14 * scale,
                    -0.05 * scale,
                )),
                weight: 1.0,
            }),
            right_hand: Some(HandIkTarget {
                position: Vec3::new(
                    -0.18 * scale,
                    rig.pelvis_height_m + (0.24 + 0.05 * (-beat).max(0.0)) * scale,
                    0.28 * scale,
                ),
                rotation: None,
                pole_hint: Some(Vec3::new(
                    -0.38 * scale,
                    rig.pelvis_height_m + 0.14 * scale,
                    -0.05 * scale,
                )),
                weight: 1.0,
            }),
        },
        InstrumentKind::Guitar => TwoHandIkConstraint {
            left_hand: Some(HandIkTarget {
                position: Vec3::new(
                    0.22 * scale,
                    rig.pelvis_height_m + (0.24 + 0.02 * beat) * scale,
                    0.26 * scale,
                ),
                rotation: None,
                pole_hint: Some(Vec3::new(
                    0.38 * scale,
                    rig.pelvis_height_m + 0.10 * scale,
                    0.04 * scale,
                )),
                weight: 1.0,
            }),
            right_hand: Some(HandIkTarget {
                position: Vec3::new(
                    -0.10 * scale,
                    rig.pelvis_height_m + (0.19 + 0.035 * double_beat) * scale,
                    0.24 * scale,
                ),
                rotation: None,
                pole_hint: Some(Vec3::new(
                    -0.34 * scale,
                    rig.pelvis_height_m + 0.10 * scale,
                    -0.04 * scale,
                )),
                weight: 1.0,
            }),
        },
        InstrumentKind::DualBlades => TwoHandIkConstraint {
            left_hand: Some(HandIkTarget {
                position: Vec3::new(
                    0.22 * scale,
                    rig.pelvis_height_m + (0.24 + 0.025 * beat) * scale,
                    0.26 * scale,
                ),
                rotation: None,
                pole_hint: Some(Vec3::new(
                    0.40 * scale,
                    rig.pelvis_height_m + 0.12 * scale,
                    -0.08 * scale,
                )),
                weight: 1.0,
            }),
            right_hand: Some(HandIkTarget {
                position: Vec3::new(
                    -0.22 * scale,
                    rig.pelvis_height_m + (0.26 - 0.025 * beat) * scale,
                    0.28 * scale,
                ),
                rotation: None,
                pole_hint: Some(Vec3::new(
                    -0.40 * scale,
                    rig.pelvis_height_m + 0.14 * scale,
                    -0.08 * scale,
                )),
                weight: 1.0,
            }),
        },
    }
}

/// Tailored `2.35 m` armored Overlord rig preset for **Dobrai Boss** (wide armored shoulders,
/// heavy UE5 canonical humanoid skeleton — explicitly NOT `sasquatch_preset()`).
#[must_use]
pub fn overlord_2_35m_preset() -> RigSkeletonMap {
    let specs: &[(&str, Option<usize>, Vec3)] = &[
        ("root", None, Vec3::ZERO),
        ("pelvis", Some(0), Vec3::new(0.0, 1.20, 0.0)),
        ("spine_01", Some(1), Vec3::new(0.0, 0.16, 0.01)),
        ("spine_02", Some(2), Vec3::new(0.0, 0.19, 0.01)),
        ("spine_03", Some(3), Vec3::new(0.0, 0.21, 0.0)),
        ("neck_01", Some(4), Vec3::new(0.0, 0.17, 0.01)),
        ("head", Some(5), Vec3::new(0.0, 0.15, 0.01)),
        ("head_top", Some(6), Vec3::new(0.0, 0.27, 0.0)),
        // Wide armored pauldrons & strong reaching arms (+X = Left, -X = Right)
        ("clavicle_l", Some(4), Vec3::new(0.12, 0.14, 0.0)),
        ("upperarm_l", Some(8), Vec3::new(0.26, -0.02, 0.0)),
        ("lowerarm_l", Some(9), Vec3::new(0.0, -0.42, 0.0)),
        ("hand_l", Some(10), Vec3::new(0.0, -0.38, 0.0)),
        ("clavicle_r", Some(4), Vec3::new(-0.12, 0.14, 0.0)),
        ("upperarm_r", Some(12), Vec3::new(-0.26, -0.02, 0.0)),
        ("lowerarm_r", Some(13), Vec3::new(0.0, -0.42, 0.0)),
        ("hand_r", Some(14), Vec3::new(0.0, -0.38, 0.0)),
        // Heavy armored stance legs
        ("thigh_l", Some(1), Vec3::new(0.17, -0.04, 0.0)),
        ("calf_l", Some(16), Vec3::new(0.0, -0.54, 0.0)),
        ("foot_l", Some(17), Vec3::new(0.0, -0.52, 0.0)),
        ("ball_l", Some(18), Vec3::new(0.0, -0.10, 0.20)),
        ("thigh_r", Some(1), Vec3::new(-0.17, -0.04, 0.0)),
        ("calf_r", Some(20), Vec3::new(0.0, -0.54, 0.0)),
        ("foot_r", Some(21), Vec3::new(0.0, -0.52, 0.0)),
        ("ball_r", Some(22), Vec3::new(0.0, -0.10, 0.20)),
    ];

    let bone_names = specs.iter().map(|(n, _, _)| (*n).to_string()).collect();
    let parents = specs.iter().map(|(_, p, _)| *p).collect();
    let rest_poses = specs
        .iter()
        .map(|(_, _, t)| JointTrs::from_translation(*t))
        .collect();

    RigSkeletonMap::from_skeleton(
        "overlord_2_35m_preset",
        CoordFrame::ForeplayYUpPlusXLeft,
        bone_names,
        parents,
        rest_poses,
    )
    .expect("built-in overlord_2_35m_preset is topologically valid")
}

/// Tailored `0.82 m` buddy-bot rig preset for **Chime-01 (`mutan`)**.
pub fn chime01_droid_preset(
    coord_frame: CoordFrame,
    height_m: f32,
) -> Result<RigSkeletonMap, RuntimeBridgeError> {
    let base = RigSkeletonMap::meshy_tpose_24(coord_frame);
    let scale = (height_m / 1.70).clamp(0.25, 1.2);
    build_scaled_rig("chime01_droid_preset", &base, scale)
}

/// Tailored `1.88 m` angular HK-47-inspired assassin-droid rig preset for **STATIC-9**.
#[must_use]
pub fn static9_droid_preset() -> RigSkeletonMap {
    let specs: &[(&str, Option<usize>, Vec3)] = &[
        ("root", None, Vec3::ZERO),
        ("pelvis", Some(0), Vec3::new(0.0, 0.98, 0.0)),
        ("spine_01", Some(1), Vec3::new(0.0, 0.14, 0.0)),
        ("spine_02", Some(2), Vec3::new(0.0, 0.16, 0.0)),
        ("spine_03", Some(3), Vec3::new(0.0, 0.17, 0.0)),
        ("neck_01", Some(4), Vec3::new(0.0, 0.13, 0.01)),
        ("head", Some(5), Vec3::new(0.0, 0.14, 0.01)),
        ("head_top", Some(6), Vec3::new(0.0, 0.16, 0.0)),
        ("clavicle_l", Some(4), Vec3::new(0.09, 0.10, 0.0)),
        ("upperarm_l", Some(8), Vec3::new(0.18, -0.02, 0.0)),
        ("lowerarm_l", Some(9), Vec3::new(0.0, -0.34, 0.0)),
        ("hand_l", Some(10), Vec3::new(0.0, -0.32, 0.0)),
        ("clavicle_r", Some(4), Vec3::new(-0.09, 0.10, 0.0)),
        ("upperarm_r", Some(12), Vec3::new(-0.18, -0.02, 0.0)),
        ("lowerarm_r", Some(13), Vec3::new(0.0, -0.34, 0.0)),
        ("hand_r", Some(14), Vec3::new(0.0, -0.32, 0.0)),
        ("thigh_l", Some(1), Vec3::new(0.13, -0.03, 0.0)),
        ("calf_l", Some(16), Vec3::new(0.0, -0.45, 0.0)),
        ("foot_l", Some(17), Vec3::new(0.0, -0.43, 0.0)),
        ("ball_l", Some(18), Vec3::new(0.0, -0.07, 0.15)),
        ("thigh_r", Some(1), Vec3::new(-0.13, -0.03, 0.0)),
        ("calf_r", Some(20), Vec3::new(0.0, -0.45, 0.0)),
        ("foot_r", Some(21), Vec3::new(0.0, -0.43, 0.0)),
        ("ball_r", Some(22), Vec3::new(0.0, -0.07, 0.15)),
    ];
    let bone_names = specs.iter().map(|(n, _, _)| (*n).to_string()).collect();
    let parents = specs.iter().map(|(_, p, _)| *p).collect();
    let rest_poses = specs
        .iter()
        .map(|(_, _, t)| JointTrs::from_translation(*t))
        .collect();
    RigSkeletonMap::from_skeleton(
        "static9_droid_preset",
        CoordFrame::ForeplayYUpPlusXLeft,
        bone_names,
        parents,
        rest_poses,
    )
    .expect("built-in static9_droid_preset is topologically valid")
}

/// Tailored heavy armored companion mech rig preset for **Aegis-11 (`pegas`)**.
pub fn aegis11_mech_preset(height_m: f32) -> Result<RigSkeletonMap, RuntimeBridgeError> {
    let base = overlord_2_35m_preset();
    let scale = (height_m / 2.35).clamp(1.0, 8.0);
    build_scaled_rig("aegis11_mech_preset", &base, scale)
}

/// Multi-actor animation runtime driving **ALL 14 companions + Dobrai Boss (15 total actors)**
/// via `foreplay_core::shared_anim::SharedAnimRuntime`.
#[derive(Clone, Debug)]
pub struct StarlightAnimRigSet {
    controllers: BTreeMap<String, ActorAnimController>,
}

fn default_instrument_for_actor(id: &str) -> InstrumentKind {
    match id {
        "jem" | "kimber" | "stormer" | "mutan" => InstrumentKind::Keytar,
        "aja" | "pizzazz" | "roxy" => InstrumentKind::Guitar,
        "shana" | "bramble" => InstrumentKind::Drums,
        "jerrica" | "andro" | "static9" => InstrumentKind::DualBlades,
        "rio" | "pegas" | "dobrai_boss" => InstrumentKind::TwoHandLance,
        _ => InstrumentKind::TwoHandLance,
    }
}

fn canonical_controller_key(actor_id: &str) -> &str {
    match actor_id {
        "chime01" => "mutan",
        "aegis11" => "pegas",
        "jennifer" => "jerrica",
        "cassidy" => "kimber",
        "nadia" => "aja",
        "tessa" => "shana",
        "vesper" => "pizzazz",
        "maren" => "roxy",
        "lyra" => "stormer",
        "vane" => "andro",
        other => other,
    }
}

impl StarlightAnimRigSet {
    /// Initializes tailored `SharedAnimRuntime` controllers for ALL actors in [`StarlightCharacterRoster`]
    /// (**14 companions + Dobrai Boss = 15 total actors**):
    /// - All 10 human leads -> height-scaled Genny humanoid rigs (`CoordFrame::GennyYUpPlusXLeft`, ARKit-52)
    /// - `bramble` -> `sasquatch_preset()` scaled to `2.02 m`
    /// - `mutan` (`Chime-01`) -> `chime01_droid_preset()` (`0.82 m`)
    /// - `static9` (`STATIC-9`) -> `static9_droid_preset()` (`1.88 m`)
    /// - `pegas` (`Aegis-11`) -> `aegis11_mech_preset()` (`11.4 m`)
    /// - `dobrai_boss` -> dedicated `overlord_2_35m_preset()` (`2.35 m`, NOT `sasquatch_preset()`)
    pub fn from_roster(roster: &StarlightCharacterRoster) -> Result<Self, RuntimeBridgeError> {
        roster.validate()?;
        let mut controllers = BTreeMap::new();

        for entry in roster.actors() {
            let rig = match entry.archetype {
                ActorArchetype::HumanLead => {
                    let base = RigSkeletonMap::canonical_humanoid(entry.source.coord_frame());
                    let scale = (entry.source.rendered_height_m() / 1.70).clamp(0.85, 1.18);
                    build_scaled_rig(&format!("genny_{}_preset", entry.id), &base, scale)?
                }
                ActorArchetype::SasquatchHero => {
                    let base = RigSkeletonMap::sasquatch_preset();
                    let scale = entry.source.rendered_height_m() / 2.35;
                    build_scaled_rig("bramble_sasquatch_2m02", &base, scale)?
                }
                ActorArchetype::MutanCompanionBot => {
                    chime01_droid_preset(entry.source.coord_frame(), entry.source.rendered_height_m())?
                }
                ActorArchetype::AssassinDroid => static9_droid_preset(),
                ActorArchetype::HeavyMechCompanion => {
                    aegis11_mech_preset(entry.source.rendered_height_m())?
                }
                ActorArchetype::BossCreature => overlord_2_35m_preset(),
            };

            controllers.insert(
                entry.id.clone(),
                ActorAnimController {
                    actor_id: entry.id.clone(),
                    runtime: SharedAnimRuntime::new(rig),
                    arkit52_enabled: entry.source.arkit52_lipsync_enabled(),
                    default_instrument: default_instrument_for_actor(&entry.id),
                    last_output: None,
                    last_ik_constraint: None,
                },
            );
        }

        Ok(Self { controllers })
    }

    /// Convenience constructor using [`StarlightCharacterRoster::canonical`] and automatically
    /// loading the canonical `FPCLIPS1` animation pack (`assets/animations/starlight_core.fipack`
    /// when present on disk, otherwise `build_starlight_core_fipack_bytes()`) into every actor's
    /// [`SharedAnimRuntime::clip_bank`] via [`SharedAnimRuntime::load_instinct_fipack_bytes`].
    pub fn canonical() -> Result<Self, RuntimeBridgeError> {
        let roster = StarlightCharacterRoster::canonical();
        let mut rigs = Self::from_roster(&roster)?;
        let on_disk = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets/animations/starlight_core.fipack");
        let fipack_bytes = if on_disk.is_file() {
            let disk_bytes = std::fs::read(&on_disk).map_err(SharedAnimError::Io)?;
            if disk_bytes
                .windows(FIPACK_CLIPS_SECTION_MAGIC.len())
                .any(|w| w == FIPACK_CLIPS_SECTION_MAGIC)
            {
                disk_bytes
            } else {
                build_starlight_core_fipack_bytes()
            }
        } else {
            build_starlight_core_fipack_bytes()
        };
        rigs.attach_fipack_bytes_to_all_actors(&fipack_bytes)?;
        Ok(rigs)
    }

    #[must_use]
    pub fn controller(&self, actor_id: &str) -> Option<&ActorAnimController> {
        self.controllers.get(canonical_controller_key(actor_id))
    }

    #[must_use]
    pub fn actor_ids(&self) -> Vec<&str> {
        self.controllers.keys().map(String::as_str).collect()
    }

    /// Steps `actor_id` with an explicit [`SharedAnimInput`] for `dt_s` seconds.
    pub fn step_actor(
        &mut self,
        actor_id: &str,
        input: &SharedAnimInput,
        dt_s: f32,
    ) -> Result<SharedAnimOutput, RuntimeBridgeError> {
        let key = canonical_controller_key(actor_id);
        let ctrl = self
            .controllers
            .get_mut(key)
            .ok_or_else(|| RuntimeBridgeError::UnknownActor(actor_id.to_string()))?;
        let output = ctrl.runtime.step(input, dt_s);
        ctrl.last_ik_constraint = input.two_hand_ik;
        ctrl.last_output = Some(output.clone());
        Ok(output)
    }

    /// Steps `actor_id` in `action` with automatic height-scaled 2-hand IK (`TwoHandLance`,
    /// `PlayInstrument`), gait speed (`Run`, `Swim`, `HoverFlight`), and ARKit-52 speech energy
    /// (`CinematicTalk`).
    pub fn step_actor_action(
        &mut self,
        actor_id: &str,
        action: AnimActionState,
        dt_s: f32,
    ) -> Result<SharedAnimOutput, RuntimeBridgeError> {
        let key = canonical_controller_key(actor_id);
        let (rig_clone, default_instrument, arkit52_enabled, prev_phase) = {
            let ctrl = self
                .controllers
                .get(key)
                .ok_or_else(|| RuntimeBridgeError::UnknownActor(actor_id.to_string()))?;
            let phase = ctrl
                .last_output
                .as_ref()
                .map(|o| o.action_phase)
                .unwrap_or(0.0);
            (
                ctrl.runtime.rig().clone(),
                ctrl.default_instrument,
                ctrl.arkit52_enabled,
                phase,
            )
        };

        let two_hand_ik = match action {
            AnimActionState::TwoHandLance => Some(scaled_two_hand_ik_for_rig(
                &rig_clone,
                InstrumentKind::TwoHandLance,
                prev_phase,
            )),
            AnimActionState::PlayInstrument => Some(scaled_two_hand_ik_for_rig(
                &rig_clone,
                default_instrument,
                prev_phase,
            )),
            _ => None,
        };

        let dialogue_speech_energy = if action == AnimActionState::CinematicTalk {
            0.78
        } else {
            0.0
        };
        let facial_override = if action == AnimActionState::CinematicTalk && arkit52_enabled {
            let frame = FacialWeightFrame::from_dialogue_speech(
                dialogue_speech_energy,
                0.15 + prev_phase * 2.5,
                0.35,
                0.40,
            );
            Some(frame.weights)
        } else {
            None
        };

        let input = SharedAnimInput {
            action,
            speed_mps: action.nominal_speed_mps(),
            vertical_mps: if action == AnimActionState::HoverFlight {
                0.25
            } else {
                0.0
            },
            lateral_bank: if action == AnimActionState::HoverFlight {
                0.35
            } else {
                0.0
            },
            music_bpm: 124.0,
            instrument: default_instrument,
            two_hand_ik,
            dialogue_speech_energy,
            dialogue_smile: 0.35,
            facial_override,
            blend_duration_override_s: None,
        };

        self.step_actor(actor_id, &input, dt_s)
    }

    /// Measures `(left_hand_err_m, right_hand_err_m)` between evaluated component-space hand
    /// transforms and the active [`TwoHandIkConstraint`] targets.
    pub fn measure_two_hand_ik_error_m(
        &self,
        actor_id: &str,
        output: &SharedAnimOutput,
        constraint: &TwoHandIkConstraint,
    ) -> Result<(f32, f32), RuntimeBridgeError> {
        let ctrl = self
            .controllers
            .get(canonical_controller_key(actor_id))
            .ok_or_else(|| RuntimeBridgeError::UnknownActor(actor_id.to_string()))?;
        let rig = ctrl.runtime.rig();

        let left_err = if let Some(target) = constraint.left_hand {
            let idx = rig
                .joint_index(CanonicalRigBone::LeftHand)
                .ok_or_else(|| RuntimeBridgeError::MissingCanonicalBone {
                    actor_id: actor_id.to_string(),
                    bone: CanonicalRigBone::LeftHand,
                })?;
            output.canonical_component_space[idx]
                .translation
                .distance(target.position)
        } else {
            0.0
        };

        let right_err = if let Some(target) = constraint.right_hand {
            let idx = rig
                .joint_index(CanonicalRigBone::RightHand)
                .ok_or_else(|| RuntimeBridgeError::MissingCanonicalBone {
                    actor_id: actor_id.to_string(),
                    bone: CanonicalRigBone::RightHand,
                })?;
            output.canonical_component_space[idx]
                .translation
                .distance(target.position)
        } else {
            0.0
        };

        Ok((left_err, right_err))
    }

    /// Decodes raw `.fipack` (`FPACK01` / `FPACK02`) container bytes via
    /// [`SharedAnimRuntime::load_instinct_fipack_bytes`], populating `actor_id`'s live
    /// [`SharedClipBank`] (`FPCLIPS1` keyframe tracks) and [`InstinctPackManifest`], and
    /// classifies license shippability (`LocalPrototypeOnly` vs `ShippableOpenLicense`).
    pub fn inspect_and_attach_fipack_bytes(
        &mut self,
        actor_id: &str,
        fipack_bytes: &[u8],
    ) -> Result<InstinctPackAttachmentReport, RuntimeBridgeError> {
        let key = canonical_controller_key(actor_id);
        let ctrl = self
            .controllers
            .get_mut(key)
            .ok_or_else(|| RuntimeBridgeError::UnknownActor(actor_id.to_string()))?;
        let info = ctrl.runtime.load_instinct_fipack_bytes(fipack_bytes)?;
        let tier = classify_instinct_license(&info.header_manifest);

        Ok(InstinctPackAttachmentReport {
            actor_id: ctrl.actor_id.clone(),
            pack_name: info.header_manifest.name,
            format_magic: info.format_magic,
            format_version: info.format_version,
            section_count: info.sections.len(),
            clip_count: info.header_manifest.clip_count,
            license_tier: tier,
        })
    }

    /// Decodes raw `.fipack` bytes into every actor controller's live [`SharedClipBank`] in this rig set.
    pub fn attach_fipack_bytes_to_all_actors(
        &mut self,
        fipack_bytes: &[u8],
    ) -> Result<Vec<InstinctPackAttachmentReport>, RuntimeBridgeError> {
        let ids: Vec<String> = self.controllers.keys().cloned().collect();
        let mut reports = Vec::with_capacity(ids.len());
        for id in ids {
            reports.push(self.inspect_and_attach_fipack_bytes(&id, fipack_bytes)?);
        }
        Ok(reports)
    }

    /// Reads an on-disk `.fipack` binary container and loads its `FPCLIPS1` tracks & verified
    /// manifest into every actor controller in this rig set.
    pub fn attach_fipack_to_all_actors(
        &mut self,
        fipack_path: impl AsRef<Path>,
    ) -> Result<Vec<InstinctPackAttachmentReport>, RuntimeBridgeError> {
        let bytes = std::fs::read(fipack_path.as_ref()).map_err(SharedAnimError::Io)?;
        self.attach_fipack_bytes_to_all_actors(&bytes)
    }
}

/// Canonical 8 biomechanical clip names baked into `assets/animations/starlight_core.fipack`.
pub const STARLIGHT_CORE_FIPACK_CLIPS: [&str; 8] = [
    "Idle",
    "Walk",
    "Run",
    "Attack",
    "Defend",
    "Jump",
    "VoltekkaCast",
    "TalkGesture",
];

/// Synthesizes the canonical open-licensed (`CC0-1.0`) binary `FPACK02` Instinct animation pack
/// using `foreplay_core::shared_anim::encode_open_instinct_fipack`, embedding the canonical
/// **`FPCLIPS1`** binary keyframe section for all 8 biomechanical clips (`Idle`, `Walk`, `Run`,
/// `Attack`, `Defend`, `Jump`, `VoltekkaCast`, `TalkGesture`).
#[must_use]
pub fn build_starlight_core_fipack_bytes() -> Vec<u8> {
    let raw = encode_open_instinct_fipack("starlight-core-biomechanical", "2.0.0");
    // Keep the canonical `FPINST02` + `FPCLIPS1` binary sections untouched while stamping
    // `CC0-1.0` open-license provenance metadata into the `FPACK02` JSON header.
    let old_hdr_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let mut header: serde_json::Value =
        serde_json::from_slice(&raw[12..12 + old_hdr_len]).expect("valid FPACK02 JSON header");
    if let Some(obj) = header.as_object_mut() {
        obj.insert("license".into(), serde_json::json!("CC0-1.0"));
        obj.insert("author".into(), serde_json::json!("Foreplay Starlight Team"));
        obj.insert(
            "description".into(),
            serde_json::json!(
                "CC0-1.0 canonical FPCLIPS1 biomechanical locomotion, combat, concert, and dialogue tracks for Project Starlight"
            ),
        );
        obj.insert("pack_file".into(), serde_json::json!("starlight_core.fipack"));
        obj.insert("shareable".into(), serde_json::json!(true));
        obj.insert("has_private_sources".into(), serde_json::json!(false));
    }
    let new_hdr = serde_json::to_vec(&header).expect("serialize FPACK02 JSON header");
    let sections_tail = &raw[12 + old_hdr_len..];

    let mut out = Vec::with_capacity(12 + new_hdr.len() + sections_tail.len());
    out.extend_from_slice(&raw[0..8]);
    out.extend_from_slice(&(new_hdr.len() as u32).to_le_bytes());
    out.extend_from_slice(&new_hdr);
    out.extend_from_slice(sections_tail);
    out
}

/// Classifies an [`InstinctPackManifest`] per `PROVENANCE.md` license rules.
#[must_use]
pub fn classify_instinct_license(manifest: &InstinctPackManifest) -> InstinctPackLicenseTier {
    if manifest.has_private_sources
        || !manifest.shareable
        || manifest.license.eq_ignore_ascii_case("private")
    {
        InstinctPackLicenseTier::LocalPrototypeOnly
    } else {
        InstinctPackLicenseTier::ShippableOpenLicense
    }
}

/// Helper verifying whether an ARKit-52 facial weight vector carries active dialogue lip-sync.
#[must_use]
pub fn has_active_arkit52_lipsync(weights: &[f32; FACS_CHANNEL_COUNT]) -> bool {
    let jaw = weights[FacsControl::JawOpen.index()];
    let mouth_funnel = weights[FacsControl::MouthFunnel.index()];
    let mouth_lower_l = weights[FacsControl::MouthLowerDownLeft.index()];
    let mouth_lower_r = weights[FacsControl::MouthLowerDownRight.index()];
    jaw > 0.05 && (mouth_funnel > 0.01 || mouth_lower_l > 0.01 || mouth_lower_r > 0.01)
}

// ============================================================================
// 3. StarlightBallisticCombatBridge — 120 Hz Sisko Ballistics -> RPG HP Authority
// ============================================================================

/// Weapon presets exposed to Starlight gameplay, mapped 1:1 to `sisko_bridge` presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StarlightWeaponPreset {
    /// Star Light's palm kinetic-plasma pulse amplifier.
    PulseAmp,
    /// Sidearm sonic blaster pistol.
    SonicPistol,
    /// Thrown Twin Blades of the Moon resonance blade.
    ThrownResonanceBlade,
    /// Platinum Dove `RoofTurretPods` heavy hull turret cannon.
    TurretCannon,
}

impl StarlightWeaponPreset {
    #[must_use]
    pub const fn ballistic_profile(self) -> SiskoWeaponBallisticProfile {
        match self {
            Self::PulseAmp => SiskoWeaponBallisticProfile::pulse_amp(),
            Self::SonicPistol => SiskoWeaponBallisticProfile::sonic_pistol(),
            Self::ThrownResonanceBlade => SiskoWeaponBallisticProfile::thrown_resonance_blade(),
            Self::TurretCannon => SiskoWeaponBallisticProfile::turret_cannon(),
        }
    }

    #[must_use]
    pub const fn weapon_kind(self) -> SiskoWeaponKind {
        self.ballistic_profile().kind
    }
}

/// Spatial proxy for a shootable RPG combatant.
///
/// Stores ONLY geometry/material metadata — NEVER health! Authoritative HP is read live
/// from `StarlightGameState::combat.rtwp` on every fixed `120 Hz` tick.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CombatantSpatialProxy {
    pub actor_id: String,
    #[serde(with = "serde_vec3")]
    pub center: Vec3,
    pub radius: f32,
    pub hit_zone: SiskoHitZone,
    pub surface: SiskoSurfaceMaterial,
}

/// Receipt recorded when a [`SiskoHitProposal`] is claimed once and applied to RPG HP.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AppliedBallisticHit {
    pub proposal_id: u64,
    pub tick: u64,
    pub projectile_id: u64,
    pub shooter_id: String,
    pub target_id: String,
    pub weapon_kind: SiskoWeaponKind,
    pub hit_zone: SiskoHitZone,
    pub surface: SiskoSurfaceMaterial,
    pub proposed_damage: f32,
    pub damage_applied_hp: i32,
    pub hp_before: i32,
    pub hp_after: i32,
    pub defeated: bool,
    pub feedback: SiskoHitFeedbackEvent,
}

/// Output of one `120 Hz` fixed step of [`StarlightBallisticCombatBridge`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BallisticCombatStepReport {
    pub tick: u64,
    pub raw_report: SiskoStepReport,
    pub applied_hits: Vec<AppliedBallisticHit>,
    pub surface_events: Vec<SiskoSurfaceEvent>,
}

/// Single-authority `120 Hz` ballistics bridge connecting [`SiskoBallisticWorld`] to
/// [`StarlightGameState`]'s `combat.rtwp` RPG health authority.
#[derive(Clone, Debug)]
pub struct StarlightBallisticCombatBridge {
    world: SiskoBallisticWorld,
    delivery_gate: SiskoHitDeliveryGate,
    local_accumulator_s: f32,
    next_entity_id: u64,
    actor_to_entity: BTreeMap<String, u64>,
    entity_to_actor: BTreeMap<u64, String>,
    spatial_proxies: BTreeMap<String, CombatantSpatialProxy>,
    applied_history: Vec<AppliedBallisticHit>,
}

impl Default for StarlightBallisticCombatBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl StarlightBallisticCombatBridge {
    /// Creates a `120 Hz` Sisko ballistic bridge with Earth gravity `(0, -9.81, 0)`.
    #[must_use]
    pub fn new() -> Self {
        Self::with_gravity(Vec3::new(0.0, -9.81, 0.0))
    }

    /// Creates a `120 Hz` Sisko ballistic bridge with custom planet gravity (e.g. Station Zero / Waldaria).
    #[must_use]
    pub fn with_gravity(gravity: Vec3) -> Self {
        Self {
            world: SiskoBallisticWorld::with_gravity_and_history(
                gravity,
                SISKO_FIXED_TICK_HZ as usize,
            ),
            delivery_gate: SiskoHitDeliveryGate::new(),
            local_accumulator_s: 0.0,
            next_entity_id: 1,
            actor_to_entity: BTreeMap::new(),
            entity_to_actor: BTreeMap::new(),
            spatial_proxies: BTreeMap::new(),
            applied_history: Vec::new(),
        }
    }

    #[must_use]
    pub fn world(&self) -> &SiskoBallisticWorld {
        &self.world
    }

    #[must_use]
    pub fn delivery_gate(&self) -> &SiskoHitDeliveryGate {
        &self.delivery_gate
    }

    #[must_use]
    pub fn applied_history(&self) -> &[AppliedBallisticHit] {
        &self.applied_history
    }

    #[must_use]
    pub fn state_hash(&self) -> u64 {
        self.world.state_hash()
    }

    /// Assigns or retrieves a deterministic `u64` Sisko entity ID for `actor_id`.
    pub fn ensure_entity_id(&mut self, actor_id: &str) -> u64 {
        if let Some(&id) = self.actor_to_entity.get(actor_id) {
            return id;
        }
        let id = self.next_entity_id;
        self.next_entity_id = self
            .next_entity_id
            .checked_add(1)
            .expect("Starlight ballistic entity_id counter overflow");
        self.actor_to_entity.insert(actor_id.to_string(), id);
        self.entity_to_actor.insert(id, actor_id.to_string());
        id
    }

    /// Registers or updates the world-space hitbox proxy for a combatant.
    pub fn upsert_spatial_proxy(
        &mut self,
        proxy: CombatantSpatialProxy,
    ) -> Result<u64, RuntimeBridgeError> {
        if !proxy.center.is_finite() {
            return Err(RuntimeBridgeError::InvalidSpatialProxy {
                actor_id: proxy.actor_id,
                reason: "center must be finite",
            });
        }
        if !proxy.radius.is_finite() || proxy.radius <= 0.0 {
            return Err(RuntimeBridgeError::InvalidSpatialProxy {
                actor_id: proxy.actor_id,
                reason: "radius must be finite and > 0.0",
            });
        }
        let entity_id = self.ensure_entity_id(&proxy.actor_id);
        self.spatial_proxies.insert(proxy.actor_id.clone(), proxy);
        Ok(entity_id)
    }

    /// Fires a Starlight weapon preset (`PulseAmp`, `SonicPistol`, `ThrownResonanceBlade`,
    /// or Platinum Dove `TurretCannon`) into the `120 Hz` Sisko world.
    pub fn fire_weapon(
        &mut self,
        shooter_id: &str,
        weapon: StarlightWeaponPreset,
        origin: Vec3,
        direction: Vec3,
    ) -> Result<u64, RuntimeBridgeError> {
        self.fire_with_profile(shooter_id, origin, direction, weapon.ballistic_profile())
    }

    /// Fires a projectile with a custom validated [`SiskoWeaponBallisticProfile`].
    pub fn fire_with_profile(
        &mut self,
        shooter_id: &str,
        origin: Vec3,
        direction: Vec3,
        profile: SiskoWeaponBallisticProfile,
    ) -> Result<u64, RuntimeBridgeError> {
        let owner_id = self.ensure_entity_id(shooter_id);
        let projectile_id = self.world.spawn_projectile(SiskoFireRequest {
            owner_id,
            origin,
            direction,
            profile,
        })?;
        Ok(projectile_id)
    }

    /// Builds read-only [`SiskoTargetSnapshot`]s from the single RPG health authority
    /// (`game.combat.rtwp.combatants`). Only living combatants (`hp > 0`) are exposed as targets.
    #[must_use]
    pub fn build_live_target_snapshots(&self, game: &StarlightGameState) -> Vec<SiskoTargetSnapshot> {
        let mut snapshots = Vec::new();
        for (actor_id, proxy) in &self.spatial_proxies {
            let Some(&entity_id) = self.actor_to_entity.get(actor_id) else {
                continue;
            };
            let Some(stats) = game.combat.rtwp.combatants.get(actor_id) else {
                continue;
            };
            if !stats.is_alive() {
                continue;
            }
            snapshots.push(SiskoTargetSnapshot {
                entity_id,
                center: proxy.center,
                radius: proxy.radius,
                hit_zone: proxy.hit_zone,
                surface: proxy.surface,
                current_health: stats.hp as f32,
            });
        }
        snapshots
    }

    /// Applies one [`SiskoHitProposal`] to `game.combat.rtwp` **strictly once**, guarded by
    /// [`SiskoHitDeliveryGate`].
    ///
    /// Returns:
    /// - `Ok(Some(receipt))` on the first valid delivery, mutating RPG HP once.
    /// - `Ok(None)` if `proposal.proposal_id` was already delivered (refuses duplicate replay!).
    pub fn apply_hit_proposal_once(
        &mut self,
        game: &mut StarlightGameState,
        proposal: &SiskoHitProposal,
    ) -> Result<Option<AppliedBallisticHit>, RuntimeBridgeError> {
        if !self.delivery_gate.try_claim(proposal) {
            return Ok(None);
        }

        let target_actor_id = self
            .entity_to_actor
            .get(&proposal.target_id)
            .cloned()
            .ok_or_else(|| {
                RuntimeBridgeError::UnknownCombatant(format!("entity_id={}", proposal.target_id))
            })?;
        let shooter_id = self
            .entity_to_actor
            .get(&proposal.owner_id)
            .cloned()
            .unwrap_or_else(|| format!("entity_{}", proposal.owner_id));

        let combatant = game
            .combat
            .rtwp
            .combatants
            .get_mut(&target_actor_id)
            .ok_or_else(|| RuntimeBridgeError::UnknownCombatant(target_actor_id.clone()))?;

        let hp_before = combatant.hp;
        let damage_applied_hp = if proposal.proposed_damage > 0.0 {
            proposal.proposed_damage.round().max(1.0) as i32
        } else {
            0
        };
        combatant.hp = (combatant.hp - damage_applied_hp).max(0);
        let hp_after = combatant.hp;

        let receipt = AppliedBallisticHit {
            proposal_id: proposal.proposal_id,
            tick: proposal.tick,
            projectile_id: proposal.projectile_id,
            shooter_id,
            target_id: target_actor_id,
            weapon_kind: proposal.weapon_kind,
            hit_zone: proposal.hit_zone,
            surface: proposal.surface,
            proposed_damage: proposal.proposed_damage,
            damage_applied_hp,
            hp_before,
            hp_after,
            defeated: hp_after == 0,
            feedback: proposal.feedback.clone(),
        };
        self.applied_history.push(receipt.clone());
        Ok(Some(receipt))
    }

    /// Advances the Sisko ballistic world by exactly one fixed `120 Hz` tick (`SISKO_FIXED_DT`)
    /// and delivers every emitted [`SiskoHitProposal`] at most once into `game.combat.rtwp`.
    pub fn step_fixed_120hz(
        &mut self,
        game: &mut StarlightGameState,
        obstacles: &[SiskoObstacle],
    ) -> Result<BallisticCombatStepReport, RuntimeBridgeError> {
        let snapshots = self.build_live_target_snapshots(game);
        let raw_report = self.world.step_fixed_120hz(obstacles, &snapshots);
        let mut applied_hits = Vec::new();
        for proposal in &raw_report.hit_proposals {
            if let Some(hit) = self.apply_hit_proposal_once(game, proposal)? {
                applied_hits.push(hit);
            }
        }
        let surface_events = raw_report.surface_events.clone();
        Ok(BallisticCombatStepReport {
            tick: raw_report.tick,
            raw_report,
            applied_hits,
            surface_events,
        })
    }

    /// Accumulates host frame elapsed time and runs zero or more fixed `120 Hz` substeps
    /// (capped at `max_substeps`), refreshing live HP snapshots between every `120 Hz` tick.
    pub fn step_accumulated_120hz(
        &mut self,
        game: &mut StarlightGameState,
        frame_dt_s: f32,
        max_substeps: usize,
        obstacles: &[SiskoObstacle],
    ) -> Result<Vec<BallisticCombatStepReport>, RuntimeBridgeError> {
        if !frame_dt_s.is_finite() || frame_dt_s < 0.0 {
            return Err(SiskoBridgeError::InvalidDeltaTime { dt: frame_dt_s }.into());
        }
        self.local_accumulator_s += frame_dt_s;
        let mut out = Vec::new();
        while self.local_accumulator_s >= SISKO_FIXED_DT && out.len() < max_substeps {
            self.local_accumulator_s -= SISKO_FIXED_DT;
            out.push(self.step_fixed_120hz(game, obstacles)?);
        }
        if self.local_accumulator_s >= SISKO_FIXED_DT {
            let excess_ticks = (self.local_accumulator_s / SISKO_FIXED_DT).floor().max(1.0);
            let max_rem = (SISKO_FIXED_DT - 1e-6_f32).max(0.0);
            self.local_accumulator_s =
                (self.local_accumulator_s - excess_ticks * SISKO_FIXED_DT).clamp(0.0, max_rem);
        }
        Ok(out)
    }
}

/// Fixed `120 Hz` constant re-exported for caller assertions (`1.0 / 120.0`).
pub const STARLIGHT_BALLISTIC_DT: f32 = SISKO_FIXED_DT;

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::shared_anim::InstinctPackContainerInfo;
    use foreplay_rpg::kotor_modules::DisplayNameMode;

    /// Builds a minimal valid binary `FPACK02` container in memory for zero-path unit testing.
    fn build_synthetic_fpack02(manifest_json: &str, payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"FPACK02");
        bytes.push(2u8);
        let hdr = manifest_json.as_bytes();
        bytes.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        bytes.extend_from_slice(hdr);
        // v2 section count = 1, section tag = 1, payload len, payload bytes
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.push(1u8);
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    #[test]
    fn character_roster_routes_all_10_humans_to_genny_and_guards_chime01_scale_trap() {
        let roster = StarlightCharacterRoster::canonical();
        roster.validate().expect("canonical roster must satisfy all /fpdev invariants");

        assert_eq!(roster.actors().len(), 15);
        assert_eq!(roster.human_leads().count(), 10);
        assert_eq!(roster.non_human_actors().count(), 5);
        assert_eq!(roster.total_human_meshy_credits(), 0);

        // Verify all 10 human leads resolve to GennyPersona with GennyYUpPlusXLeft + ARKit-52 + 0 credits.
        let expected_humans = [
            "jem", "jerrica", "kimber", "aja", "shana", "pizzazz", "roxy", "stormer", "rio",
            "andro",
        ];
        for id in expected_humans {
            let entry = roster.get(id).expect("human lead present in roster");
            assert_eq!(entry.archetype, ActorArchetype::HumanLead);
            match &entry.source {
                CharacterAssetSource::GennyPersona(p) => {
                    assert_eq!(p.coord_frame, CoordFrame::GennyYUpPlusXLeft);
                    assert!(p.arkit52_lipsync_enabled);
                    assert_eq!(p.meshy_credits_spent, 0);
                }
                CharacterAssetSource::RiggedGlb(_) => {
                    panic!("human lead `{id}` must never route to a Meshy GLB");
                }
            }
        }

        // Verify Lyra / Stormer explicitly replaces defective `characters/stormer.glb` at 0 credits.
        let stormer = roster.get("stormer").expect("stormer present");
        assert_eq!(stormer.public_name, "Lyra");
        match &stormer.source {
            CharacterAssetSource::GennyPersona(p) => {
                assert_eq!(p.replaces_legacy_glb.as_deref(), Some("characters/stormer.glb"));
                assert_eq!(p.meshy_credits_spent, 0);
            }
            _ => panic!("stormer must be GennyPersona"),
        }

        // Verify Bramble (Sasquatch): Ue5Mannequin, 1.0 scale_fix, 2.02 m, 22/22 canonical.
        let bramble = roster.get("bramble").expect("bramble present");
        match &bramble.source {
            CharacterAssetSource::RiggedGlb(g) => {
                assert_eq!(g.rig_dialect, RigDialect::Ue5Mannequin);
                assert!((g.scale_fix - 1.0).abs() < 1e-6);
                assert!((g.ancestor_scale_fix - 1.0).abs() < 1e-6);
                assert!((g.normalized_world_height_m() - 2.02).abs() < 1e-4);
                assert_eq!((g.canonical_bones_mapped, g.canonical_bones_total), (22, 22));
                assert!(g.use_own_skin_retargeter);
            }
            _ => panic!("bramble must be RiggedGlb"),
        }

        // Verify Chime-01 (Mutan): Mixamo + ancestor_scale_fix = 100.0 neutralizing the 0.01x trap!
        let chime = roster.get("mutan").expect("mutan/Chime-01 present");
        assert_eq!(chime.public_name, "Chime-01");
        match &chime.source {
            CharacterAssetSource::RiggedGlb(g) => {
                assert_eq!(g.rig_dialect, RigDialect::Mixamo);
                assert!((g.ancestor_scale_fix - 100.0).abs() < 1e-6);
                assert!(g.has_ancestor_scale_guard());
                assert!(g.raw_world_height_m < 0.01, "raw mutan GLB is ~8.2 mm before fix");
                assert!(
                    (g.normalized_world_height_m() - 0.82).abs() < 1e-4,
                    "Chime-01 must render at true 0.82 m knee-high scale, never 8 mm"
                );
                assert_eq!(g.compact_height_m, Some(0.56));
                let compact_h = g.normalized_world_height_m()
                    * g.compact_scale_multiplier().expect("compact vent scale");
                assert!((compact_h - 0.56).abs() < 1e-4);
                assert_eq!((g.canonical_bones_mapped, g.canonical_bones_total), (22, 22));
            }
            _ => panic!("mutan must be RiggedGlb"),
        }

        // Verify Aegis-11 (Pegas, 11.4 m mech) & Dobrai Boss (2.35 m Ue5Mannequin).
        let pegas = roster.get("pegas").expect("pegas present");
        assert!((pegas.source.rendered_height_m() - 11.4).abs() < 1e-4);
        let dobrai = roster.get("dobrai_boss").expect("dobrai_boss present");
        match &dobrai.source {
            CharacterAssetSource::RiggedGlb(g) => {
                assert_eq!(g.res_path, "res://assets/characters/dobrai_boss_ue5.glb");
                assert_eq!(g.rig_dialect, RigDialect::Ue5Mannequin);
                assert!((g.normalized_world_height_m() - 2.35).abs() < 1e-4);
                assert_eq!((g.canonical_bones_mapped, g.canonical_bones_total), (22, 22));
            }
            _ => panic!("dobrai_boss must be RiggedGlb"),
        }

        // Verify Platinum Dove exterior corvette static hero hull profile matches disk VFS path.
        let dove_ext = StarlightCharacterRoster::platinum_dove_exterior();
        assert_eq!(dove_ext.id, "platinum_dove_exterior");
        assert_eq!(dove_ext.res_path, "res://assets/ships/platinum_dove_exterior.glb");
        assert_eq!(dove_ext.triangle_count, 30_000);
        let mounted = dove_ext.mounted_bounds_m();
        assert!(mounted[0] > 28.0 && mounted[0] < 29.0);
        assert!(mounted[1] > 7.0 && mounted[1] < 8.0);
        assert!(mounted[2] > 21.0 && mounted[2] < 22.0);

        // Verify validate() catches an unguarded 0.01x world-scale trap if ancestor_scale_fix is broken.
        let mut broken = roster.clone();
        if let CharacterAssetSource::RiggedGlb(ref mut g) = broken
            .actors
            .iter_mut()
            .find(|a| a.id == "mutan")
            .unwrap()
            .source
        {
            g.ancestor_scale_fix = 1.0; // would render Chime-01 at 8.2 mm!
        }
        assert!(
            matches!(
                broken.validate(),
                Err(RuntimeBridgeError::RosterInvariantViolation { ref actor_id, .. })
                    if actor_id == "mutan"
            ),
            "roster validation must reject unguarded 0.01x world-scale trap"
        );
    }

    #[test]
    fn anim_rig_set_steps_starlight_bramble_chime_deterministically_with_sub_2mm_ik_and_arkit52() {
        let run_sequence = || {
            let mut rigs = StarlightAnimRigSet::canonical().expect("init anim rig set");
            let actors = ["jem", "bramble", "mutan"];
            let transitions = [
                (AnimActionState::Idle, 18usize),
                (AnimActionState::Run, 30usize),
                (AnimActionState::TwoHandLance, 30usize),
                (AnimActionState::PlayInstrument, 24usize),
                (AnimActionState::Swim, 18usize),
                (AnimActionState::HoverFlight, 18usize),
                (AnimActionState::CinematicTalk, 30usize),
            ];

            let mut max_ik_err_m = 0.0_f32;
            let mut jem_final_facial = None;
            let mut final_poses = Vec::new();

            for actor in actors {
                for &(state, ticks) in &transitions {
                    let mut last = None;
                    for _ in 0..ticks {
                        last = Some(
                            rigs.step_actor_action(actor, state, STARLIGHT_BALLISTIC_DT)
                                .expect("step actor"),
                        );
                    }
                    let out = last.unwrap();
                    assert_eq!(out.action, state);

                    // Verify < 2 mm 2-hand IK error during TwoHandLance & PlayInstrument!
                    if matches!(
                        state,
                        AnimActionState::TwoHandLance | AnimActionState::PlayInstrument
                    ) {
                        let constraint = rigs
                            .controller(actor)
                            .unwrap()
                            .last_ik_constraint
                            .expect("two-hand IK active");
                        let (l_err, r_err) = rigs
                            .measure_two_hand_ik_error_m(actor, &out, &constraint)
                            .expect("measure IK error");
                        assert!(
                            l_err < 0.002 && r_err < 0.002,
                            "actor `{actor}` state `{state:?}` exceeded 2mm 2-hand IK error: L={l_err:.5}m R={r_err:.5}m"
                        );
                        max_ik_err_m = max_ik_err_m.max(l_err).max(r_err);
                    }

                    if state == AnimActionState::CinematicTalk && actor == "jem" {
                        let weights = out
                            .facial_weights
                            .expect("Star Light must emit ARKit-52 facial weights in CinematicTalk");
                        assert!(
                            has_active_arkit52_lipsync(&weights),
                            "Star Light ARKit-52 lip-sync must actively drive jaw & mouth channels"
                        );
                        jem_final_facial = Some(weights);
                    }
                }

                let ctrl = rigs.controller(actor).unwrap();
                final_poses.push(ctrl.last_output.clone().unwrap().canonical_local_pose);
            }

            // Also verify Dobrai Boss transitions cleanly through TwoHandLance & CinematicTalk.
            let mut dobrai_out = None;
            for _ in 0..24 {
                dobrai_out = Some(
                    rigs.step_actor_action("dobrai_boss", AnimActionState::TwoHandLance, STARLIGHT_BALLISTIC_DT)
                        .expect("step dobrai"),
                );
            }
            let dobrai_ik = rigs.controller("dobrai_boss").unwrap().last_ik_constraint.unwrap();
            let (dl, dr) = rigs
                .measure_two_hand_ik_error_m("dobrai_boss", dobrai_out.as_ref().unwrap(), &dobrai_ik)
                .unwrap();
            assert!(dl < 0.002 && dr < 0.002, "Dobrai Boss 2-hand IK error: L={dl:.5}m R={dr:.5}m");

            (final_poses, jem_final_facial.unwrap(), max_ik_err_m)
        };

        let (poses_a, facial_a, max_err_a) = run_sequence();
        let (poses_b, facial_b, max_err_b) = run_sequence();
        assert_eq!(poses_a, poses_b, "StarlightAnimRigSet must be bit-deterministic");
        assert_eq!(facial_a, facial_b, "ARKit-52 dialogue weights must be bit-deterministic");
        assert!(max_err_a < 0.002 && max_err_b < 0.002);
    }

    #[test]
    fn instinct_fipack_inspection_classifies_private_vs_open_license_and_attaches() {
        let mut rigs = StarlightAnimRigSet::canonical().unwrap();

        let private_manifest = r#"{
            "name": "rosebud-aux-test",
            "author": "local",
            "version": "2.0.0",
            "license": "private",
            "shareable": false,
            "has_private_sources": true,
            "clip_count": 48,
            "frame_count": 9600
        }"#;
        let private_pack = build_synthetic_fpack02(private_manifest, b"FPINST02_TEST_PAYLOAD");
        let priv_report = rigs
            .inspect_and_attach_fipack_bytes("bramble", &private_pack)
            .expect("inspect private fipack");
        assert_eq!(priv_report.format_magic, "FPACK02");
        assert_eq!(priv_report.format_version, 2);
        assert_eq!(priv_report.license_tier, InstinctPackLicenseTier::LocalPrototypeOnly);
        assert_eq!(
            rigs.controller("bramble")
                .unwrap()
                .runtime
                .instinct_manifest()
                .unwrap()
                .name,
            "rosebud-aux-test"
        );

        let open_manifest = r#"{
            "name": "starlight-open-bvh",
            "author": "foreplay",
            "version": "2.0.0",
            "license": "CC-BY-4.0",
            "shareable": true,
            "has_private_sources": false,
            "clip_count": 120,
            "frame_count": 24000
        }"#;
        let open_pack = build_synthetic_fpack02(open_manifest, b"FPINST02_OPEN_PAYLOAD");
        let open_report = rigs
            .inspect_and_attach_fipack_bytes("jem", &open_pack)
            .expect("inspect open fipack");
        assert_eq!(open_report.license_tier, InstinctPackLicenseTier::ShippableOpenLicense);
    }

    #[test]
    fn anim_rig_set_covers_all_15_actors_overlord_boss_preset_and_real_on_disk_fipack() {
        let mut rigs = StarlightAnimRigSet::canonical().expect("init all 15 rigs");
        assert_eq!(
            rigs.actor_ids().len(),
            15,
            "StarlightAnimRigSet must cover all 14 companions + Dobrai Boss (15 total)"
        );

        // Verify Dobrai Boss uses dedicated overlord_2_35m_preset (NOT sasquatch_preset!)
        let dobrai_ctrl = rigs.controller("dobrai_boss").expect("dobrai_boss controller");
        let dobrai_rig = dobrai_ctrl.runtime.rig();
        assert_eq!(dobrai_rig.rig_name, "overlord_2_35m_preset");
        assert!(
            !dobrai_rig
                .bone_names
                .iter()
                .any(|b| b.contains("sasquatch") || b.contains("tail")),
            "dobrai_boss must NOT reuse sasquatch_preset"
        );
        assert!(
            (dobrai_rig.pelvis_height_m - 1.20).abs() < 0.05,
            "dobrai_boss overlord pelvis height should match 2.35 m stature"
        );

        // Verify alias lookup for Chime-01 & STATIC-9 droid preset + all 10 human leads!
        assert_eq!(rigs.controller("chime01").unwrap().actor_id, "mutan");
        assert_eq!(
            rigs.controller("static9").unwrap().runtime.rig().rig_name,
            "static9_droid_preset"
        );
        assert_eq!(
            rigs.controller("bramble").unwrap().runtime.rig().rig_name,
            "bramble_sasquatch_2m02"
        );

        // Step ALL 15 actors through TwoHandLance & verify < 2 mm 2-hand IK error on every single one!
        let all_ids: Vec<String> = rigs.actor_ids().into_iter().map(str::to_string).collect();
        for actor_id in &all_ids {
            let mut last = None;
            for _ in 0..18 {
                last = Some(
                    rigs.step_actor_action(actor_id, AnimActionState::TwoHandLance, STARLIGHT_BALLISTIC_DT)
                        .expect("step actor TwoHandLance"),
                );
            }
            let out = last.unwrap();
            let constraint = rigs.controller(actor_id).unwrap().last_ik_constraint.unwrap();
            let (l_err, r_err) = rigs
                .measure_two_hand_ik_error_m(actor_id, &out, &constraint)
                .unwrap();
            assert!(
                l_err < 0.002 && r_err < 0.002,
                "actor `{actor_id}` exceeded 2 mm 2-hand IK error: L={l_err:.5}m R={r_err:.5}m"
            );
        }

        // Verify on-disk `assets/animations/starlight_core.fipack` loads as ShippableOpenLicense!
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let fipack_path = manifest_dir.join("assets/animations/starlight_core.fipack");
        assert!(
            fipack_path.is_file(),
            "missing real binary Instinct pack on disk: {}",
            fipack_path.display()
        );
        let reports = rigs
            .attach_fipack_to_all_actors(&fipack_path)
            .expect("attach on-disk starlight_core.fipack to all 15 actors");
        assert_eq!(reports.len(), 15);
        for rep in &reports {
            assert_eq!(rep.format_magic, "FPACK02");
            assert_eq!(rep.format_version, 2);
            assert_eq!(rep.clip_count, 8);
            assert_eq!(rep.license_tier, InstinctPackLicenseTier::ShippableOpenLicense);
        }
    }

    #[test]
    fn ballistic_combat_bridge_fires_pulse_and_blade_delivers_once_and_refuses_duplicate_replay() {
        let mut game = StarlightGameState::new(DisplayNameMode::PublicAlias, 42).unwrap();
        let initial_hp = game.combat.rtwp.combatants.get("red_soldier_01").unwrap().hp;
        assert_eq!(initial_hp, 75);

        let mut bridge = StarlightBallisticCombatBridge::new();
        bridge
            .upsert_spatial_proxy(CombatantSpatialProxy {
                actor_id: "red_soldier_01".to_string(),
                center: Vec3::new(0.0, 1.2, 8.0),
                radius: 0.55,
                hit_zone: SiskoHitZone::Torso,
                surface: SiskoSurfaceMaterial::Flesh,
            })
            .expect("register red_soldier_01 proxy");

        // 1. Fire Star Light's `pulse_amp` at `red_soldier_01` and step at 120 Hz until hit.
        bridge
            .fire_weapon(
                "jem",
                StarlightWeaponPreset::PulseAmp,
                Vec3::new(0.0, 1.2, 0.0),
                Vec3::Z,
            )
            .expect("fire pulse_amp");

        let mut pulse_proposal = None;
        let mut pulse_applied = None;
        for _ in 0..40 {
            let report = bridge
                .step_fixed_120hz(&mut game, &[])
                .expect("step 120 Hz");
            if let Some(prop) = report.raw_report.hit_proposals.first() {
                pulse_proposal = Some(prop.clone());
            }
            if let Some(hit) = report.applied_hits.first() {
                pulse_applied = Some(hit.clone());
                break;
            }
        }
        let pulse_prop = pulse_proposal.expect("pulse_amp must strike red_soldier_01");
        let pulse_hit = pulse_applied.expect("pulse_amp proposal must be delivered once");
        assert_eq!(pulse_hit.target_id, "red_soldier_01");
        assert_eq!(pulse_hit.weapon_kind, SiskoWeaponKind::PulseAmp);
        assert!(pulse_hit.damage_applied_hp > 0);
        let hp_after_pulse = game.combat.rtwp.combatants.get("red_soldier_01").unwrap().hp;
        assert_eq!(hp_after_pulse, initial_hp - pulse_hit.damage_applied_hp);
        assert!(hp_after_pulse > 0, "red_soldier_01 survives first pulse_amp hit");

        // Attempt duplicate replay of the exact same SiskoHitProposal -> MUST be refused!
        let replay_attempt = bridge
            .apply_hit_proposal_once(&mut game, &pulse_prop)
            .expect("duplicate replay check should return Ok(None)");
        assert!(replay_attempt.is_none(), "duplicate proposal replay must be refused");
        assert_eq!(
            game.combat.rtwp.combatants.get("red_soldier_01").unwrap().hp,
            hp_after_pulse,
            "duplicate replay must never double-apply RPG damage"
        );

        // 2. Fire `thrown_resonance_blade` at `red_soldier_01` and step at 120 Hz until hit.
        bridge
            .fire_weapon(
                "jem",
                StarlightWeaponPreset::ThrownResonanceBlade,
                Vec3::new(0.0, 1.25, 0.0),
                Vec3::Z,
            )
            .expect("fire thrown_resonance_blade");

        let mut blade_proposal = None;
        let mut blade_applied = None;
        for _ in 0..60 {
            let report = bridge
                .step_fixed_120hz(&mut game, &[])
                .expect("step 120 Hz");
            if let Some(prop) = report.raw_report.hit_proposals.first() {
                blade_proposal = Some(prop.clone());
            }
            if let Some(hit) = report.applied_hits.first() {
                blade_applied = Some(hit.clone());
                break;
            }
        }
        let blade_prop = blade_proposal.expect("thrown_resonance_blade must strike red_soldier_01");
        let blade_hit = blade_applied.expect("thrown_resonance_blade proposal must be delivered once");
        assert_eq!(blade_hit.target_id, "red_soldier_01");
        assert_eq!(blade_hit.weapon_kind, SiskoWeaponKind::ThrownResonanceBlade);
        assert!(blade_hit.damage_applied_hp > 0);
        let hp_after_blade = game.combat.rtwp.combatants.get("red_soldier_01").unwrap().hp;
        assert_eq!(
            hp_after_blade,
            (hp_after_pulse - blade_hit.damage_applied_hp).max(0)
        );
        assert!(blade_hit.defeated, "combined pulse_amp + thrown_resonance_blade defeats red_soldier_01");

        // Duplicate replay of blade proposal -> MUST be refused!
        assert!(
            bridge
                .apply_hit_proposal_once(&mut game, &blade_prop)
                .unwrap()
                .is_none()
        );
        assert_eq!(bridge.delivery_gate().claimed_count(), 2);
        assert_eq!(bridge.applied_history().len(), 2);

        // Once defeated, red_soldier_01 is no longer emitted in live target snapshots.
        assert!(bridge.build_live_target_snapshots(&game).is_empty());
    }

    #[test]
    fn ballistic_combat_bridge_supports_sonic_pistol_turret_cannon_and_accumulated_120hz() {
        let mut game = StarlightGameState::new(DisplayNameMode::Codename, 99).unwrap();
        let mut bridge = StarlightBallisticCombatBridge::new();

        // Register a second target so we exercise both SonicPistol and Platinum Dove TurretCannon.
        bridge
            .upsert_spatial_proxy(CombatantSpatialProxy {
                actor_id: "red_soldier_01".to_string(),
                center: Vec3::new(0.0, 1.5, 12.0),
                radius: 0.65,
                hit_zone: SiskoHitZone::Head,
                surface: SiskoSurfaceMaterial::Metal,
            })
            .unwrap();

        bridge
            .fire_weapon(
                "kimber",
                StarlightWeaponPreset::SonicPistol,
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::Z,
            )
            .expect("fire sonic_pistol");
        bridge
            .fire_weapon(
                "platinum_dove_turret",
                StarlightWeaponPreset::TurretCannon,
                Vec3::new(0.0, 1.5, -2.0),
                Vec3::Z,
            )
            .expect("fire turret_cannon");

        // Advance ~0.10 s via accumulated 120 Hz substeps (12 ticks).
        let reports = bridge
            .step_accumulated_120hz(&mut game, 12.0 * STARLIGHT_BALLISTIC_DT + 1e-5, 16, &[])
            .expect("accumulated 120 Hz substeps");
        assert_eq!(reports.len(), 12);

        let total_hits: usize = reports.iter().map(|r| r.applied_hits.len()).sum();
        assert!(
            total_hits >= 1,
            "sonic_pistol / turret_cannon must strike red_soldier_01 within 12 fixed 120 Hz ticks"
        );
        assert_eq!(
            game.combat.rtwp.combatants.get("red_soldier_01").unwrap().hp,
            0,
            "headshot turret cannon + sonic pistol must defeat red_soldier_01"
        );
        assert_ne!(bridge.state_hash(), 0);
        assert!(matches!(
            bridge.step_accumulated_120hz(&mut game, f32::NAN, 0, &[]),
            Err(RuntimeBridgeError::Sisko(SiskoBridgeError::InvalidDeltaTime { .. }))
        ));
    }

    #[test]
    fn ballistic_obstacle_cover_stops_pulse_without_mutating_rpg_hp() {
        let mut game = StarlightGameState::new(DisplayNameMode::PublicAlias, 7).unwrap();
        let initial_hp = game.combat.rtwp.combatants.get("red_soldier_01").unwrap().hp;

        let mut bridge = StarlightBallisticCombatBridge::new();
        bridge
            .upsert_spatial_proxy(CombatantSpatialProxy {
                actor_id: "red_soldier_01".to_string(),
                center: Vec3::new(0.0, 1.2, 8.0),
                radius: 0.55,
                hit_zone: SiskoHitZone::Torso,
                surface: SiskoSurfaceMaterial::Flesh,
            })
            .unwrap();

        // Heavy bulkhead wall between shooter (z=0) and target (z=8) that stops pulse_amp.
        let bulkhead = SiskoObstacle {
            center: Vec3::new(0.0, 1.2, 4.0),
            normal: Vec3::NEG_Z,
            face_radius: 2.0,
            thickness: 1.5,
            material: SiskoSurfaceMaterial::Metal,
        };

        bridge
            .fire_weapon(
                "jem",
                StarlightWeaponPreset::PulseAmp,
                Vec3::new(0.0, 1.2, 0.0),
                Vec3::Z,
            )
            .unwrap();

        let obstacles = [bulkhead];
        let mut saw_surface_event = false;
        for _ in 0..30 {
            let report = bridge.step_fixed_120hz(&mut game, &obstacles).unwrap();
            assert!(report.applied_hits.is_empty());
            if !report.surface_events.is_empty() {
                saw_surface_event = true;
            }
        }
        assert!(saw_surface_event, "bulkhead cover must emit a Sisko surface event");
        assert_eq!(
            game.combat.rtwp.combatants.get("red_soldier_01").unwrap().hp,
            initial_hp,
            "blocked shot must leave RPG HP untouched"
        );
    }

    #[test]
    fn starlight_core_fipack_uses_canonical_fpclips1_and_drives_all_15_actor_clip_banks() {
        // (a) Verify on-disk `assets/animations/starlight_core.fipack` contains canonical `FPCLIPS1`
        //     and NEVER the deprecated split-brain `FPCLIP02` writer format!
        let fipack_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets/animations/starlight_core.fipack");
        let on_disk_bytes =
            std::fs::read(&fipack_path).expect("read on-disk assets/animations/starlight_core.fipack");
        assert!(
            on_disk_bytes
                .windows(FIPACK_CLIPS_SECTION_MAGIC.len())
                .any(|w| w == FIPACK_CLIPS_SECTION_MAGIC),
            "on-disk starlight_core.fipack must contain canonical FPCLIPS1 section"
        );
        assert!(
            !on_disk_bytes.windows(8).any(|w| w == b"FPCLIP02"),
            "on-disk starlight_core.fipack must NOT contain deprecated FPCLIP02 bytes"
        );
        let info = InstinctPackContainerInfo::inspect_fipack_bytes(&on_disk_bytes)
            .expect("inspect on-disk FPCLIPS1 container");
        assert_eq!(info.format_magic, "FPACK02");
        assert_eq!(info.header_manifest.license, "CC0-1.0");
        assert_eq!(
            classify_instinct_license(&info.header_manifest),
            InstinctPackLicenseTier::ShippableOpenLicense
        );

        // (b) & (c) `StarlightAnimRigSet::canonical()` loads `starlight_core.fipack` via
        // `load_instinct_fipack_bytes()` so ALL 15 actors have `clip_bank().len() >= 8`!
        let mut rigs_packed = StarlightAnimRigSet::canonical().expect("init canonical packed rigs");
        assert_eq!(rigs_packed.actor_ids().len(), 15);
        for actor_id in rigs_packed.actor_ids() {
            let ctrl = rigs_packed.controller(actor_id).unwrap();
            assert!(
                ctrl.runtime.clip_bank().len() >= 8,
                "actor `{actor_id}` must have >= 8 decoded FPCLIPS1 clips in clip_bank(), got {}",
                ctrl.runtime.clip_bank().len()
            );
            for clip_name in STARLIGHT_CORE_FIPACK_CLIPS {
                assert!(
                    ctrl.runtime.clip_bank().get_by_name(clip_name).is_some(),
                    "actor `{actor_id}` missing decoded FPCLIPS1 clip `{clip_name}`"
                );
            }
        }

        // (d) Stepping `VoltekkaCast` (HoverFlight) and `Walk` produces poses driven by the
        // decoded `.fipack` tracks that measurably differ from the procedural-only fallback!
        let roster = StarlightCharacterRoster::canonical();
        let mut rigs_procedural =
            StarlightAnimRigSet::from_roster(&roster).expect("init procedural fallback rigs");
        assert_eq!(
            rigs_procedural.controller("jem").unwrap().runtime.clip_bank().len(),
            0,
            "procedural baseline starts with empty clip_bank"
        );

        let rig_jem = rigs_packed.controller("jem").unwrap().runtime.rig().clone();
        let l_arm_idx = rig_jem.joint_index(CanonicalRigBone::LeftArm).unwrap();
        let l_upleg_idx = rig_jem.joint_index(CanonicalRigBone::LeftUpLeg).unwrap();

        // Step Walk (0.25 s = 30 ticks at 120 Hz)
        let mut packed_walk = None;
        let mut proc_walk = None;
        for _ in 0..30 {
            packed_walk = Some(
                rigs_packed
                    .step_actor_action("jem", AnimActionState::Walk, STARLIGHT_BALLISTIC_DT)
                    .unwrap(),
            );
            proc_walk = Some(
                rigs_procedural
                    .step_actor_action("jem", AnimActionState::Walk, STARLIGHT_BALLISTIC_DT)
                    .unwrap(),
            );
        }
        let walk_diff_rad = packed_walk
            .unwrap()
            .canonical_local_pose
            .joints[l_upleg_idx]
            .rotation
            .angle_between(proc_walk.unwrap().canonical_local_pose.joints[l_upleg_idx].rotation);
        assert!(
            walk_diff_rad > 0.05,
            "decoded FPCLIPS1 Walk track must differ from procedural fallback (diff={walk_diff_rad:.4} rad)"
        );

        // Step VoltekkaCast (HoverFlight, 0.35 s = 42 ticks at 120 Hz to clear crossfade)
        let mut packed_cast = None;
        let mut proc_cast = None;
        for _ in 0..42 {
            packed_cast = Some(
                rigs_packed
                    .step_actor_action("jem", AnimActionState::HoverFlight, STARLIGHT_BALLISTIC_DT)
                    .unwrap(),
            );
            proc_cast = Some(
                rigs_procedural
                    .step_actor_action("jem", AnimActionState::HoverFlight, STARLIGHT_BALLISTIC_DT)
                    .unwrap(),
            );
        }
        let cast_diff_rad = packed_cast
            .unwrap()
            .canonical_local_pose
            .joints[l_arm_idx]
            .rotation
            .angle_between(proc_cast.unwrap().canonical_local_pose.joints[l_arm_idx].rotation);
        assert!(
            cast_diff_rad > 0.20,
            "decoded FPCLIPS1 VoltekkaCast track must differ from procedural fallback (diff={cast_diff_rad:.4} rad)"
        );
    }
}
