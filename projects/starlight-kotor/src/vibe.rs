// SPDX-License-Identifier: MPL-2.0
//! **The Vibe** alignment system (Good Vibe ↔ Bad Vibe + Grounded ↔ Spectacle),
//! **Companion Influence → Starlight-Knight training**, cinematic dialogue presets
//! (including `[Vibe]` checks), and 5-slot Star-Blade / instrument Workbench modding.

use std::collections::{BTreeMap, BTreeSet};

use foreplay_rpg::kotor_immersive::{
    CameraCutSpec, CameraShotPreset, CinematicDlgSession, CoopDialogueVoteConfig,
    CoopVoteTieBreak, DlgEntryNode, DlgReplyOption, KotorImmersiveError, KotorSkill,
    SkillCheckGate,
};
use foreplay_rpg::kotor_modules::{
    CompanionInfluenceMatrix, CompanionInfluenceRecord, DualAxisAlignment, GearModSlotKind,
    GearModSpec, ModdedGearInstance, PartySkillResolver, WorkbenchBreakdownSpec,
    WorkbenchBreakdownTable,
};
use serde::{Deserialize, Serialize};

use crate::universe::GalaxyCatalog;

/// Dominant Vibe polarity mapped directly from `DualAxisAlignment::harmony_ego`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VibePolarity {
    GoodVibe,
    Balanced,
    BadVibe,
}

/// Combined 2-axis quadrant giving KOTOR-II-grade moral + stylistic depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VibeArchetype {
    GoodVibeIndieSaint,
    GoodVibeMegastarIcon,
    BadVibeUndergroundRebel,
    BadVibeCorporateTyrant,
    HarmonicDrifter,
}

/// Single-source-of-truth threshold on `DualAxisAlignment::harmony_ego` (`±50`),
/// matching `DualAxisAlignment::is_high_harmony()` / `is_high_ego()` and `campaign_quests`.
pub const VIBE_POLARITY_THRESHOLD: i32 = 50;

pub fn vibe_polarity(align: DualAxisAlignment) -> VibePolarity {
    if align.is_high_harmony() {
        VibePolarity::GoodVibe
    } else if align.is_high_ego() {
        VibePolarity::BadVibe
    } else {
        VibePolarity::Balanced
    }
}

pub fn vibe_archetype(align: DualAxisAlignment) -> VibeArchetype {
    match (vibe_polarity(align), align.grounded_spectacle >= 10) {
        (VibePolarity::GoodVibe, true) => VibeArchetype::GoodVibeIndieSaint,
        (VibePolarity::GoodVibe, false) => VibeArchetype::GoodVibeMegastarIcon,
        (VibePolarity::BadVibe, true) => VibeArchetype::BadVibeUndergroundRebel,
        (VibePolarity::BadVibe, false) => VibeArchetype::BadVibeCorporateTyrant,
        (VibePolarity::Balanced, _) => VibeArchetype::HarmonicDrifter,
    }
}

/// Builds the full 14-companion `CompanionInfluenceMatrix` straight from `companions.2da.tsv`.
pub fn build_companion_matrix(catalog: &GalaxyCatalog) -> CompanionInfluenceMatrix {
    let mut matrix = CompanionInfluenceMatrix::default();
    let table = &catalog.companions_table;
    for row in 0..table.row_count() {
        let id = table.get_str(row, "id").unwrap_or("");
        let base_harmony = table.get_int(row, "base_harmony").unwrap_or(0);
        let base_grounded = table.get_int(row, "base_grounded").unwrap_or(0);
        matrix.register_companion(CompanionInfluenceRecord::new(
            id,
            base_harmony,
            base_grounded,
        ));
    }
    matrix
}

/// Builds the full 14-companion `PartySkillResolver` for passive KOTOR-style party skill checks.
/// Every companion in `data/companions.2da.tsv` has a dedicated profile whose top skill matches
/// its authoritative `primary_skill` column.
pub fn build_party_skills(recruited: &BTreeSet<String>) -> PartySkillResolver {
    let mut resolver = PartySkillResolver::default();
    let profiles: [(&str, [(KotorSkill, i32); 5]); 14] = [
        (
            "jem",
            [
                (KotorSkill::Persuade, 12),
                (KotorSkill::Awareness, 9),
                (KotorSkill::ComputerUse, 6),
                (KotorSkill::Repair, 4),
                (KotorSkill::Security, 5),
            ],
        ),
        (
            "mutan",
            [
                (KotorSkill::Repair, 15),
                (KotorSkill::ComputerUse, 14),
                (KotorSkill::Security, 10),
                (KotorSkill::Awareness, 8),
                (KotorSkill::Persuade, 3),
            ],
        ),
        (
            "pegas",
            [
                (KotorSkill::Security, 13),
                (KotorSkill::Repair, 11),
                (KotorSkill::Awareness, 9),
                (KotorSkill::ComputerUse, 7),
                (KotorSkill::Persuade, 2),
            ],
        ),
        (
            "synergy",
            [
                (KotorSkill::ComputerUse, 16),
                (KotorSkill::Awareness, 12),
                (KotorSkill::Security, 11),
                (KotorSkill::Persuade, 9),
                (KotorSkill::Repair, 6),
            ],
        ),
        (
            "kimber",
            [
                (KotorSkill::ComputerUse, 13),
                (KotorSkill::Security, 11),
                (KotorSkill::Persuade, 8),
                (KotorSkill::Awareness, 7),
                (KotorSkill::Repair, 5),
            ],
        ),
        (
            "aja",
            [
                (KotorSkill::Repair, 13),
                (KotorSkill::ComputerUse, 10),
                (KotorSkill::Awareness, 9),
                (KotorSkill::Persuade, 8),
                (KotorSkill::Security, 7),
            ],
        ),
        (
            "shana",
            [
                (KotorSkill::Awareness, 13),
                (KotorSkill::Persuade, 11),
                (KotorSkill::Repair, 8),
                (KotorSkill::ComputerUse, 7),
                (KotorSkill::Security, 5),
            ],
        ),
        (
            "bramble",
            [
                (KotorSkill::Awareness, 14),
                (KotorSkill::Repair, 10),
                (KotorSkill::Persuade, 7),
                (KotorSkill::Security, 4),
                (KotorSkill::ComputerUse, 3),
            ],
        ),
        (
            "static9",
            [
                (KotorSkill::Security, 13),
                (KotorSkill::Repair, 12),
                (KotorSkill::Awareness, 10),
                (KotorSkill::ComputerUse, 8),
                (KotorSkill::Persuade, 1),
            ],
        ),
        (
            "andro",
            [
                (KotorSkill::Security, 15),
                (KotorSkill::Awareness, 11),
                (KotorSkill::ComputerUse, 9),
                (KotorSkill::Persuade, 6),
                (KotorSkill::Repair, 6),
            ],
        ),
        (
            "rio",
            [
                (KotorSkill::Persuade, 13),
                (KotorSkill::Awareness, 11),
                (KotorSkill::Security, 9),
                (KotorSkill::Repair, 7),
                (KotorSkill::ComputerUse, 6),
            ],
        ),
        (
            "pizzazz",
            [
                (KotorSkill::Persuade, 14),
                (KotorSkill::Awareness, 9),
                (KotorSkill::Security, 8),
                (KotorSkill::ComputerUse, 6),
                (KotorSkill::Repair, 4),
            ],
        ),
        (
            "roxy",
            [
                (KotorSkill::Security, 14),
                (KotorSkill::Awareness, 10),
                (KotorSkill::Repair, 8),
                (KotorSkill::ComputerUse, 6),
                (KotorSkill::Persuade, 5),
            ],
        ),
        (
            "stormer",
            [
                (KotorSkill::ComputerUse, 14),
                (KotorSkill::Persuade, 10),
                (KotorSkill::Awareness, 9),
                (KotorSkill::Repair, 8),
                (KotorSkill::Security, 6),
            ],
        ),
    ];

    for (member, list) in profiles {
        if recruited.contains(member) {
            let map: BTreeMap<KotorSkill, i32> = list.into_iter().collect();
            resolver.set_member_skills(member, map);
        }
    }
    resolver
}

/// Builds the iconic **Waldaria Sasquatch Canopy** cinematic negotiation scene.
pub fn build_waldaria_sasquatch_dialogue() -> Result<CinematicDlgSession, KotorImmersiveError> {
    let mut nodes = BTreeMap::new();
    nodes.insert(
        "root".to_string(),
        DlgEntryNode {
            id: "root".to_string(),
            speaker_tag: "bramble".to_string(),
            listener_tag: "jem".to_string(),
            text: "*deep chest-drum rumble* Mutan translates: The logging bots broke the upper falls. Why should the Tall Folk trust another ship from the sky?".to_string(),
            camera_cut: CameraCutSpec {
                preset: CameraShotPreset::TwoShotBoth,
                fov_deg: 50.0,
                camera_id: Some(1),
                speaker_height_offset: 0.35,
                avoid_los_occlusion: true,
            },
            duration_secs: 4.5,
            skippable: true,
            replies: vec![
                DlgReplyOption {
                    id: "good_vibe_calm".to_string(),
                    text: "We'll break the log-jam together and give the river back to your village.".to_string(),
                    next_entry_id: Some("ally".to_string()),
                    skill_gate: Some(SkillCheckGate {
                        skill: KotorSkill::Persuade,
                        min_rank: 8,
                        show_tag_prefix: true,
                    }),
                    alignment_shift: 15,
                    influence_delta: 30,
                    set_flag: Some("waldaria_bramble_trust".to_string()),
                },
                DlgReplyOption {
                    id: "repair_drums".to_string(),
                    text: "Let Mutan tune your signal drums so the whole valley hears the warning.".to_string(),
                    next_entry_id: Some("ally".to_string()),
                    skill_gate: Some(SkillCheckGate {
                        skill: KotorSkill::Repair,
                        min_rank: 10,
                        show_tag_prefix: true,
                    }),
                    alignment_shift: 10,
                    influence_delta: 25,
                    set_flag: Some("waldaria_drums_tuned".to_string()),
                },
                DlgReplyOption {
                    id: "bad_vibe_force".to_string(),
                    text: "Give us the Echo Relay or we burn every bridge below the mist.".to_string(),
                    next_entry_id: Some("hostile".to_string()),
                    skill_gate: None,
                    alignment_shift: -25,
                    influence_delta: -40,
                    set_flag: Some("waldaria_bramble_hostile".to_string()),
                },
            ],
        },
    );
    nodes.insert(
        "ally".to_string(),
        DlgEntryNode {
            id: "ally".to_string(),
            speaker_tag: "bramble".to_string(),
            listener_tag: "jem".to_string(),
            text: "*resonant harmonic roar* Mutan translates: Good Vibe confirmed. Bramble's drums ride aboard The Platinum Dove.".to_string(),
            camera_cut: CameraCutSpec {
                preset: CameraShotPreset::SpeakerCloseUp,
                fov_deg: 44.0,
                camera_id: Some(2),
                speaker_height_offset: 0.35,
                avoid_los_occlusion: true,
            },
            duration_secs: 3.5,
            skippable: true,
            replies: vec![],
        },
    );
    nodes.insert(
        "hostile".to_string(),
        DlgEntryNode {
            id: "hostile".to_string(),
            speaker_tag: "bramble".to_string(),
            listener_tag: "jem".to_string(),
            text: "*thunderous growl* Mutan translates: Static in your song. Draw your Star-Blade.".to_string(),
            camera_cut: CameraCutSpec {
                preset: CameraShotPreset::AnimatedCut { animation_id: 1203 },
                fov_deg: 58.0,
                camera_id: Some(3),
                speaker_height_offset: 0.35,
                avoid_los_occlusion: true,
            },
            duration_secs: 3.0,
            skippable: true,
            replies: vec![],
        },
    );

    CinematicDlgSession::new(
        "root",
        nodes,
        CoopDialogueVoteConfig {
            participants: vec!["player1".to_string(), "player2".to_string()],
            leader_id: "player1".to_string(),
            tie_break: CoopVoteTieBreak::LeaderWins,
            vote_timeout_secs: 15.0,
        },
    )
}

/// Per-reply stylistic & companion side-effects complementing `DlgReplyOption`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueReplyConsequence {
    pub reply_id: String,
    /// Shift along the Grounded (`+`) vs. Spectacle (`-`) axis.
    pub grounded_shift: i32,
    /// Companion receiving the reply's `influence_delta` (if recruited).
    pub target_companion: String,
}

/// One full branching KOTOR cinematic dialogue tree in [`GalaxyDialogueCatalog`].
#[derive(Clone, Debug)]
pub struct GalaxyDialogueEntry {
    pub id: String,
    pub planet_id: String,
    pub title: String,
    pub primary_speaker: String,
    pub session: CinematicDlgSession,
    pub consequences: BTreeMap<String, DialogueReplyConsequence>,
}

impl GalaxyDialogueEntry {
    /// Returns the companion & Grounded/Spectacle consequence metadata for `reply_id`, if present.
    #[must_use]
    pub fn consequence_for(&self, reply_id: &str) -> Option<&DialogueReplyConsequence> {
        self.consequences.get(reply_id)
    }

    /// Number of branching entry nodes in this dialogue tree.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.session.nodes.len()
    }
}

/// Catalog of all **18 branching KOTOR dialogue trees** (17 signature planetary quest
/// dialogues + Platinum Dove crew deck banter).
#[derive(Clone, Debug)]
pub struct GalaxyDialogueCatalog {
    pub entries: BTreeMap<String, GalaxyDialogueEntry>,
}

impl GalaxyDialogueCatalog {
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn get(&self, id: &str) -> Option<&GalaxyDialogueEntry> {
        self.entries.get(id)
    }

    #[must_use]
    pub fn for_planet(&self, planet_id: &str) -> Option<&GalaxyDialogueEntry> {
        self.entries.values().find(|e| e.planet_id == planet_id)
    }

    /// Creates a fresh runnable clone of the dialogue session for `id`.
    pub fn start_session(&self, id: &str) -> Option<GalaxyDialogueEntry> {
        self.entries.get(id).cloned()
    }
}

struct DialogueBlueprint<'a> {
    id: &'a str,
    planet_id: &'a str,
    title: &'a str,
    speaker: &'a str,
    companion: &'a str,
    opening: &'a str,
    followup_prompt: &'a str,
    good_reply_id: &'a str,
    good_reply_text: &'a str,
    good_skill: KotorSkill,
    good_min_rank: i32,
    good_alignment: i32,
    good_grounded: i32,
    good_influence: i32,
    good_outcome_text: &'a str,
    tech_reply_id: &'a str,
    tech_reply_text: &'a str,
    tech_skill: KotorSkill,
    tech_min_rank: i32,
    tech_alignment: i32,
    tech_grounded: i32,
    tech_influence: i32,
    tech_outcome_text: &'a str,
    bad_reply_id: &'a str,
    bad_reply_text: &'a str,
    bad_alignment: i32,
    bad_grounded: i32,
    bad_influence: i32,
    bad_outcome_text: &'a str,
}

fn build_branching_dialogue_entry(
    bp: &DialogueBlueprint<'_>,
) -> Result<GalaxyDialogueEntry, KotorImmersiveError> {
    let mut nodes = BTreeMap::new();
    let mut consequences = BTreeMap::new();

    // Node 1: Root opening with 2-stage negotiation branch ("probe_deeper") + direct branches.
    nodes.insert(
        "root".to_string(),
        DlgEntryNode {
            id: "root".to_string(),
            speaker_tag: bp.speaker.to_string(),
            listener_tag: "jem".to_string(),
            text: bp.opening.to_string(),
            camera_cut: CameraCutSpec {
                preset: CameraShotPreset::TwoShotBoth,
                fov_deg: 50.0,
                camera_id: Some(1),
                speaker_height_offset: 0.25,
                avoid_los_occlusion: true,
            },
            duration_secs: 4.5,
            skippable: true,
            replies: vec![
                DlgReplyOption {
                    id: bp.good_reply_id.to_string(),
                    text: bp.good_reply_text.to_string(),
                    next_entry_id: Some("good_resolution".to_string()),
                    skill_gate: Some(SkillCheckGate {
                        skill: bp.good_skill,
                        min_rank: bp.good_min_rank,
                        show_tag_prefix: true,
                    }),
                    alignment_shift: bp.good_alignment,
                    influence_delta: bp.good_influence,
                    set_flag: Some(format!("{}_good_resolved", bp.id)),
                },
                DlgReplyOption {
                    id: "probe_deeper".to_string(),
                    text: "[VibeSense] Hold the chord—tell us what the Golden Armada buried here."
                        .to_string(),
                    next_entry_id: Some("crossroads".to_string()),
                    skill_gate: None,
                    alignment_shift: 4,
                    influence_delta: 8,
                    set_flag: Some(format!("{}_probed", bp.id)),
                },
                DlgReplyOption {
                    id: bp.tech_reply_id.to_string(),
                    text: bp.tech_reply_text.to_string(),
                    next_entry_id: Some("tech_resolution".to_string()),
                    skill_gate: Some(SkillCheckGate {
                        skill: bp.tech_skill,
                        min_rank: bp.tech_min_rank,
                        show_tag_prefix: true,
                    }),
                    alignment_shift: bp.tech_alignment,
                    influence_delta: bp.tech_influence,
                    set_flag: Some(format!("{}_tech_resolved", bp.id)),
                },
                DlgReplyOption {
                    id: bp.bad_reply_id.to_string(),
                    text: bp.bad_reply_text.to_string(),
                    next_entry_id: Some("bad_resolution".to_string()),
                    skill_gate: None,
                    alignment_shift: bp.bad_alignment,
                    influence_delta: bp.bad_influence,
                    set_flag: Some(format!("{}_bad_resolved", bp.id)),
                },
            ],
        },
    );

    // Node 2: Mid-tree branching crossroads after probing deeper (gives second chance for checks).
    nodes.insert(
        "crossroads".to_string(),
        DlgEntryNode {
            id: "crossroads".to_string(),
            speaker_tag: bp.speaker.to_string(),
            listener_tag: "jem".to_string(),
            text: bp.followup_prompt.to_string(),
            camera_cut: CameraCutSpec {
                preset: CameraShotPreset::SpeakerCloseUp,
                fov_deg: 46.0,
                camera_id: Some(2),
                speaker_height_offset: 0.20,
                avoid_los_occlusion: true,
            },
            duration_secs: 4.0,
            skippable: true,
            replies: vec![
                DlgReplyOption {
                    id: format!("{}_final", bp.good_reply_id),
                    text: format!("{} (Commit to Good Vibe)", bp.good_reply_text),
                    next_entry_id: Some("good_resolution".to_string()),
                    skill_gate: None,
                    alignment_shift: bp.good_alignment,
                    influence_delta: bp.good_influence,
                    set_flag: Some(format!("{}_good_resolved", bp.id)),
                },
                DlgReplyOption {
                    id: format!("{}_final", bp.tech_reply_id),
                    text: format!("{} (Harmonic Compromise)", bp.tech_reply_text),
                    next_entry_id: Some("tech_resolution".to_string()),
                    skill_gate: None,
                    alignment_shift: bp.tech_alignment,
                    influence_delta: bp.tech_influence,
                    set_flag: Some(format!("{}_tech_resolved", bp.id)),
                },
                DlgReplyOption {
                    id: format!("{}_final", bp.bad_reply_id),
                    text: bp.bad_reply_text.to_string(),
                    next_entry_id: Some("bad_resolution".to_string()),
                    skill_gate: None,
                    alignment_shift: bp.bad_alignment,
                    influence_delta: bp.bad_influence,
                    set_flag: Some(format!("{}_bad_resolved", bp.id)),
                },
            ],
        },
    );

    // Nodes 3..5: Distinct resolution endings with camera cuts.
    nodes.insert(
        "good_resolution".to_string(),
        DlgEntryNode {
            id: "good_resolution".to_string(),
            speaker_tag: bp.speaker.to_string(),
            listener_tag: "jem".to_string(),
            text: bp.good_outcome_text.to_string(),
            camera_cut: CameraCutSpec {
                preset: CameraShotPreset::SpeakerCloseUp,
                fov_deg: 42.0,
                camera_id: Some(3),
                speaker_height_offset: 0.25,
                avoid_los_occlusion: true,
            },
            duration_secs: 3.5,
            skippable: true,
            replies: vec![],
        },
    );
    nodes.insert(
        "tech_resolution".to_string(),
        DlgEntryNode {
            id: "tech_resolution".to_string(),
            speaker_tag: bp.speaker.to_string(),
            listener_tag: "jem".to_string(),
            text: bp.tech_outcome_text.to_string(),
            camera_cut: CameraCutSpec {
                preset: CameraShotPreset::TwoShotBoth,
                fov_deg: 48.0,
                camera_id: Some(4),
                speaker_height_offset: 0.25,
                avoid_los_occlusion: true,
            },
            duration_secs: 3.5,
            skippable: true,
            replies: vec![],
        },
    );
    nodes.insert(
        "bad_resolution".to_string(),
        DlgEntryNode {
            id: "bad_resolution".to_string(),
            speaker_tag: bp.speaker.to_string(),
            listener_tag: "jem".to_string(),
            text: bp.bad_outcome_text.to_string(),
            camera_cut: CameraCutSpec {
                preset: CameraShotPreset::AnimatedCut { animation_id: 1401 },
                fov_deg: 58.0,
                camera_id: Some(5),
                speaker_height_offset: 0.25,
                avoid_los_occlusion: true,
            },
            duration_secs: 3.2,
            skippable: true,
            replies: vec![],
        },
    );

    for (rid, grounded) in [
        (bp.good_reply_id.to_string(), bp.good_grounded),
        (format!("{}_final", bp.good_reply_id), bp.good_grounded),
        ("probe_deeper".to_string(), 5),
        (bp.tech_reply_id.to_string(), bp.tech_grounded),
        (format!("{}_final", bp.tech_reply_id), bp.tech_grounded),
        (bp.bad_reply_id.to_string(), bp.bad_grounded),
        (format!("{}_final", bp.bad_reply_id), bp.bad_grounded),
    ] {
        consequences.insert(
            rid.clone(),
            DialogueReplyConsequence {
                reply_id: rid,
                grounded_shift: grounded,
                target_companion: bp.companion.to_string(),
            },
        );
    }

    let session = CinematicDlgSession::new(
        "root",
        nodes,
        CoopDialogueVoteConfig {
            participants: vec!["player1".to_string(), "player2".to_string()],
            leader_id: "player1".to_string(),
            tie_break: CoopVoteTieBreak::LeaderWins,
            vote_timeout_secs: 15.0,
        },
    )?;

    Ok(GalaxyDialogueEntry {
        id: bp.id.to_string(),
        planet_id: bp.planet_id.to_string(),
        title: bp.title.to_string(),
        primary_speaker: bp.speaker.to_string(),
        session,
        consequences,
    })
}

/// Applies the alignment (`GoodVibe`/`BadVibe` + `Grounded`/`Spectacle`) and companion influence
/// effects of a resolved dialogue reply option.
pub fn apply_dialogue_reply_consequences(
    entry: &GalaxyDialogueEntry,
    reply_id: &str,
    alignment: &mut DualAxisAlignment,
    companions: &mut CompanionInfluenceMatrix,
) -> (i32, i32, i32) {
    let mut harmony_delta = 0;
    let mut influence_delta = 0;
    for node in entry.session.nodes.values() {
        if let Some(opt) = node.replies.iter().find(|r| r.id == reply_id) {
            harmony_delta = opt.alignment_shift;
            influence_delta = opt.influence_delta;
            break;
        }
    }
    let grounded_delta = entry
        .consequence_for(reply_id)
        .map_or(0, |c| c.grounded_shift);
    alignment.shift(harmony_delta, grounded_delta);
    companions.player_alignment = *alignment;
    if let Some(cons) = entry.consequence_for(reply_id) {
        let _ = companions.apply_influence(&cons.target_companion, influence_delta);
    }
    (harmony_delta, grounded_delta, influence_delta)
}

/// Builds all **18 multi-node branching KOTOR dialogue trees** spanning every single one of
/// the 17 planets in `planets.2da.tsv` plus **The Platinum Dove** crew deck banter.
pub fn build_galaxy_dialogue_catalog() -> Result<GalaxyDialogueCatalog, KotorImmersiveError> {
    let mut entries = BTreeMap::new();

    // 1. Waldaria Sasquatch Liberation wraps the canonical `build_waldaria_sasquatch_dialogue()`.
    let waldaria_session = build_waldaria_sasquatch_dialogue()?;
    let mut waldaria_cons = BTreeMap::new();
    waldaria_cons.insert(
        "good_vibe_calm".to_string(),
        DialogueReplyConsequence {
            reply_id: "good_vibe_calm".to_string(),
            grounded_shift: 12,
            target_companion: "bramble".to_string(),
        },
    );
    waldaria_cons.insert(
        "repair_drums".to_string(),
        DialogueReplyConsequence {
            reply_id: "repair_drums".to_string(),
            grounded_shift: 8,
            target_companion: "mutan".to_string(),
        },
    );
    waldaria_cons.insert(
        "bad_vibe_force".to_string(),
        DialogueReplyConsequence {
            reply_id: "bad_vibe_force".to_string(),
            grounded_shift: -14,
            target_companion: "bramble".to_string(),
        },
    );
    entries.insert(
        "dlg_waldaria_sasquatch".to_string(),
        GalaxyDialogueEntry {
            id: "dlg_waldaria_sasquatch".to_string(),
            planet_id: "waldaria".to_string(),
            title: "Waldaria Sasquatch Canopy Liberation".to_string(),
            primary_speaker: "bramble".to_string(),
            session: waldaria_session,
            consequences: waldaria_cons,
        },
    );

    // 2..=18: Remaining 16 planetary dialogues + Platinum Dove crew deck banter.
    let blueprints: [DialogueBlueprint<'_>; 17] = [
        DialogueBlueprint {
            id: "dlg_station_zero_awakening",
            planet_id: "station_zero",
            title: "Station Zero Cryo Awakening & Dove Launch",
            speaker: "synergy",
            companion: "mutan",
            opening: "Synergy hologram flickers: Station Zero is venting atmosphere. Syndicate troopers sealed the Platinum Dove hangar—how do we break quarantine?",
            followup_prompt: "Synergy whispers: The carrier's flight recorder still holds the chord that awakened your Starlight prism.",
            good_reply_id: "evacuate_survivors",
            good_reply_text: "Divert auxiliary power to cryo pods first—we don't leave anyone behind.",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 6,
            good_alignment: 14,
            good_grounded: 10,
            good_influence: 20,
            good_outcome_text: "Mutan chirps approvingly as the cryo locks release and the Platinum Dove's repulsors hum alive.",
            tech_reply_id: "splice_hangar_bus",
            tech_reply_text: "Mutan, bridge the emergency bus to unlock the Dove without tripping the core alarm.",
            tech_skill: KotorSkill::Repair,
            tech_min_rank: 8,
            tech_alignment: 8,
            tech_grounded: 6,
            tech_influence: 24,
            tech_outcome_text: "Sparks dance across the relay—the hangar blast doors slide wide with zero casualties.",
            bad_reply_id: "vent_pursuers",
            bad_reply_text: "Purge the outer corridor into space and take the ship now.",
            bad_alignment: -20,
            bad_grounded: -10,
            bad_influence: -18,
            bad_outcome_text: "Klaxons scream as airlock doors slam shut; Synergy dims her prism in quiet warning.",
        },
        DialogueBlueprint {
            id: "dlg_earth_coastal_pier",
            planet_id: "earth",
            title: "Earth Coastal Pier Launch & Star-Blade Oath",
            speaker: "rio",
            companion: "kimber",
            opening: "Pacific breakers hammer the pier pilings as Dobrai interceptors streak across the sunset. Rio grips his lance: Do we hold the benefit concert for the crowd or scatter them?",
            followup_prompt: "Kimber adjusts her keytar: If we sync our chord with the ocean surf, the Cymatic barrier can shield the entire pier.",
            good_reply_id: "play_cymatic_shield",
            good_reply_text: "Keep playing! Channel Good Vibe through the pier amps to calm the storm surge and evacuate every fan.",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 8,
            good_alignment: 18,
            good_grounded: 12,
            good_influence: 25,
            good_outcome_text: "A rose-gold shockwave flattens the incoming breakers; Star-Blade ignites cleanly in your palm.",
            tech_reply_id: "tune_pier_buoys",
            tech_reply_text: "Link the coastal sonar buoys to Synergy so the pier's steel pilings resonate at 432 Hz.",
            tech_skill: KotorSkill::Awareness,
            tech_min_rank: 8,
            tech_alignment: 12,
            tech_grounded: 4,
            tech_influence: 18,
            tech_outcome_text: "The harbor buoys glow neon cyan, turning the surf into an acoustic shield wall.",
            bad_reply_id: "overdrive_stage_blast",
            bad_reply_text: "Blow the stage capacitors into the raiders—forget the pier structure!",
            bad_alignment: -18,
            bad_grounded: -14,
            bad_influence: -22,
            bad_outcome_text: "Arc lightning scatters the raiders, leaving half the boardwalk scorched in rising steam.",
        },
        DialogueBlueprint {
            id: "dlg_orbital_ring_impound",
            planet_id: "orbital_ring",
            title: "Haven Wheel Impound & Vane Andro Pact",
            speaker: "andro",
            companion: "andro",
            opening: "Zero-G dock clamps lock onto the Platinum Dove. Vane Andro steps out of the shadows: Haven Wheel's syndicate warden wants your prism signature—want a quiet exit or a louder one?",
            followup_prompt: "Andro taps his Mag-Boots on the hull ring: The rotating exterior walkway bypasses every checkpoint if you trust your footing.",
            good_reply_id: "expose_warden_graft",
            good_reply_text: "Broadcast the warden's extortion ledger to the dockworkers' union and earn clear passage.",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 8,
            good_alignment: 14,
            good_grounded: 10,
            good_influence: 22,
            tech_reply_id: "spoof_dock_transponder",
            tech_reply_text: "Spoof the Haven Wheel customs transponder with a clean diplomatic harmonic key.",
            tech_skill: KotorSkill::Security,
            tech_min_rank: 9,
            tech_alignment: 6,
            tech_grounded: 6,
            tech_influence: 26,
            bad_reply_id: "extort_dock_warden",
            bad_reply_text: "Put a Star-Blade to the warden's console and take his docking fees too.",
            bad_alignment: -18,
            bad_grounded: -8,
            bad_influence: -10,
            good_outcome_text: "Dockworkers cheer and pop the magnetic clamps; Andro salutes and boards the Dove.",
            tech_outcome_text: "Green clearance chimes echo down the ring—Andro grins: Cleanest ghost-exit I've seen.",
            bad_outcome_text: "Credits spill from the lockbox as alarms wail behind the departing Platinum Dove.",
        },
        DialogueBlueprint {
            id: "dlg_neon_angeles_rivals",
            planet_id: "neon_angeles",
            title: "Neon Angeles Hologram Stage Showdown",
            speaker: "pizzazz",
            companion: "pizzazz",
            opening: "Rain sizzles on neon billboards above Neon Angeles. Pizzazz stalks onto the rooftop stage: The Syndicate bought our label—prove your Vibe isn't just studio smoke!",
            followup_prompt: "Stormer glances between the rival bands: If we share the frequency grid tonight, nobody owns our signal.",
            good_reply_id: "unite_rival_bands",
            good_reply_text: "Drop the label feud—jam with us and break the Syndicate broadcast monopoly together.",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 9,
            good_alignment: 16,
            good_grounded: -8,
            good_influence: 28,
            tech_reply_id: "hijack_holo_projectors",
            tech_reply_text: "Rewire the rooftop holo-towers so every district sees the unedited live feed.",
            tech_skill: KotorSkill::ComputerUse,
            tech_min_rank: 10,
            tech_alignment: 10,
            tech_grounded: -12,
            tech_influence: 20,
            bad_reply_id: "crush_misfits_rig",
            bad_reply_text: "Blow out their amps on live holo-cam and claim the whole city's royalties.",
            bad_alignment: -22,
            bad_grounded: -16,
            bad_influence: -25,
            good_outcome_text: "Pizzazz smirks and hits a blistering power chord—two rival bands merge into one wall of sound.",
            tech_outcome_text: "Towering holograms light up the rain clouds; the Syndicate's scramble drones fall out of sync.",
            bad_outcome_text: "Feedback shatters the marquee neon; the crowd roars for spectacle while Stormer looks away.",
        },
        DialogueBlueprint {
            id: "dlg_ahto_pacific_coral_trial",
            planet_id: "ahto_pacific",
            title: "Ahto Pacific Coral Trial & Deep Reef Accord",
            speaker: "reef_arbiter",
            companion: "aja",
            opening: "Beneath the floating glass arcology of Ahto Pacific, the Reef Arbiter raises a resonant conch: The Abyssal Leviathan stirs near the Echo Relay. Will you soothe the deep or harvest it?",
            followup_prompt: "Aja studies the hydro-sensors: Dobrai's sonar drills are driving the Leviathan mad—silencing them calms the trench.",
            good_reply_id: "soothe_abyssal_leviathan",
            good_reply_text: "Dampen the mining sonar and sing a Harmonic Cymatics lullaby to restore the reef.",
            good_skill: KotorSkill::Awareness,
            good_min_rank: 9,
            good_alignment: 20,
            good_grounded: 14,
            good_influence: 28,
            tech_reply_id: "rebalance_reef_turbines",
            tech_reply_text: "Recalibrate the arcology's tidal turbines to mask the Echo Relay from Golden Armada scanners.",
            tech_skill: KotorSkill::Repair,
            tech_min_rank: 10,
            tech_alignment: 12,
            tech_grounded: 8,
            tech_influence: 22,
            bad_reply_id: "poison_trench_claim_relay",
            bad_reply_text: "Detonate thermal charges in the trench to kill the Leviathan and seize the relay fast.",
            bad_alignment: -26,
            bad_grounded: -12,
            bad_influence: -30,
            good_outcome_text: "Bioluminescent coral blooms across the dome; the Arbiter hands over the Ahto Echo Relay in peace.",
            tech_outcome_text: "The tidal array hums in phase, shielding the reef while transferring the Echo Relay coordinates.",
            bad_outcome_text: "Boiling plumes darken the arcology windows; the Arbiter seals the court in cold horror.",
        },
        DialogueBlueprint {
            id: "dlg_helios_dust_skimmer_duel",
            planet_id: "helios_dust",
            title: "Helios Dust Skimmer Duel & STATIC-9 Core",
            speaker: "static9",
            companion: "static9",
            opening: "Red canyon dust swirls around the Sunstone Basin pit. STATIC-9's optics flare amber: Query—shall I vaporize the Skimmer Baron now, or will you beat him on the canyon track for the Relay?",
            followup_prompt: "STATIC-9 tilts its chassis: Analysis confirms the Baron's rigged fuel injectors violate three interplanetary dueling treaties.",
            good_reply_id: "win_fair_canyon_duel",
            good_reply_text: "Beat the Baron clean in the Canyon Skimmer Grand Prix and free the moisture farmers' water rights.",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 9,
            good_alignment: 16,
            good_grounded: 10,
            good_influence: 18,
            tech_reply_id: "expose_rigged_skimmer",
            tech_reply_text: "Scan the Baron's engine telemetry and unlock STATIC-9's non-lethal restraint protocol.",
            tech_skill: KotorSkill::Repair,
            tech_min_rank: 10,
            tech_alignment: 10,
            tech_grounded: 6,
            tech_influence: 26,
            bad_reply_id: "unleash_static9_assault",
            bad_reply_text: "Override STATIC-9's safeties—raze the Baron's compound and claim the Sunstone Relay.",
            bad_alignment: -22,
            bad_grounded: -10,
            bad_influence: 24,
            good_outcome_text: "The canyon crowd erupts as the Baron forfeits the Echo Relay and opens the oasis sluices.",
            tech_outcome_text: "Telemetry proof forces the Baron's surrender; STATIC-9 logs grudging tactical admiration.",
            bad_outcome_text: "Voltekka plasma scorches the canyon walls; STATIC-9 hums happily amidst the smoking hulls.",
        },
        DialogueBlueprint {
            id: "dlg_obsidian_choir_dobrai",
            planet_id: "obsidian_choir",
            title: "Obsidian Choir Lord Dobrai Confrontation",
            speaker: "lord_dobrai",
            companion: "shana",
            opening: "Ash falls through the Radam crypts of Obsidian Choir. Lord Dobrai lowers his crimson resonance lance: You carry the original Starlight frequency—kneel to the Static Choir or shatter here!",
            followup_prompt: "Shana steadies her breathing beside you: His armor feeds on our fear; listen past the static to hear the fracture in his shield.",
            good_reply_id: "counter_choir_with_harmony",
            good_reply_text: "[VibeSense] Your Static Choir is just a broken echo of Sanno—we will redeem the frequency, not silence it!",
            good_skill: KotorSkill::Awareness,
            good_min_rank: 10,
            good_alignment: 22,
            good_grounded: 12,
            good_influence: 30,
            tech_reply_id: "disrupt_radam_obelisk",
            tech_reply_text: "Shatter the crypt amplifier obelisk's phase lock before Dobrai charges his Voltekka core.",
            tech_skill: KotorSkill::ComputerUse,
            tech_min_rank: 11,
            tech_alignment: 12,
            tech_grounded: 4,
            tech_influence: 22,
            bad_reply_id: "claim_static_throne",
            bad_reply_text: "You're too weak to wield the Choir, Dobrai—I'll take your dark frequency for myself!",
            bad_alignment: -28,
            bad_grounded: -12,
            bad_influence: -28,
            good_outcome_text: "Dobrai's crimson visor cracks under pure harmonic resonance—the Obsidian Echo Relay breaks free!",
            tech_outcome_text: "The Radam obelisk arcs violently, stripping Dobrai's phase barrier for the decisive duel.",
            bad_outcome_text: "Dobrai laughs through the ash storm as dark static coils eagerly around your Star-Blade.",
        },
        DialogueBlueprint {
            id: "dlg_shadow_arcade_syndicate",
            planet_id: "shadow_arcade",
            title: "Shadow Arcade Refugee Frequency Debt",
            speaker: "broker_vex",
            companion: "roxy",
            opening: "Rain drips through holographic pachinko signs in Shadow Arcade. Broker Vex fans a deck of Echo cards: The refugee sector owes me twenty thousand Royalties—pay up or walk.",
            followup_prompt: "Roxy cracks her knuckles: Half those debt chips are forged Exchange markers—we can wipe his server clean.",
            good_reply_id: "cancel_refugee_debts",
            good_reply_text: "Erase the forged refugee debt ledger and set up a fair transit corridor off the moon.",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 9,
            good_alignment: 18,
            good_grounded: 12,
            good_influence: 24,
            tech_reply_id: "audit_exchange_ledger",
            tech_reply_text: "Slice Vex's cold-storage ledger and trace the skimmed royalties back to the Golden Armada.",
            tech_skill: KotorSkill::ComputerUse,
            tech_min_rank: 11,
            tech_alignment: 10,
            tech_grounded: 8,
            tech_influence: 22,
            bad_reply_id: "take_over_arcade_racket",
            bad_reply_text: "Force Vex out and collect the Arcade's protection royalties directly.",
            bad_alignment: -20,
            bad_grounded: -10,
            bad_influence: -14,
            good_outcome_text: "Refugee families flood the neon plaza in relief; Vex tosses down his keys and vanishes.",
            tech_outcome_text: "Decrypted Armada bank transfers light up Synergy's HUD—Vex's syndicate folds overnight.",
            bad_outcome_text: "Vex's lieutenants bow to their new boss as neon shutters rattle down across the sector.",
        },
        DialogueBlueprint {
            id: "dlg_gabor_ridge_bunker",
            planet_id: "gabor_ridge",
            title: "Gabor Ridge Two-Front Bunker Assault",
            speaker: "bramble",
            companion: "bramble",
            opening: "Monsoon thunder shakes the jungle ridge of Gabor. Bramble points toward the Armada jammer spire: Squad A has one shot to kill that shield before Citadel City falls!",
            followup_prompt: "Rio checks the twin-lance battery: A stealth climb along the wet ravine saves our med-packs for the inner vault.",
            good_reply_id: "protect_jungle_scouts",
            good_reply_text: "Lead the point personally so the local resistance scouts make it back down the ridge alive.",
            good_skill: KotorSkill::Awareness,
            good_min_rank: 10,
            good_alignment: 16,
            good_grounded: 12,
            good_influence: 26,
            tech_reply_id: "bypass_bunker_turrets",
            tech_reply_text: "Disable the ridge perimeter laser grid through the drainage maintenance junction.",
            tech_skill: KotorSkill::Security,
            tech_min_rank: 11,
            tech_alignment: 10,
            tech_grounded: 8,
            tech_influence: 22,
            bad_reply_id: "overload_ridge_reactor",
            bad_reply_text: "Detonate the jammer reactor immediately—collateral damage is acceptable.",
            bad_alignment: -22,
            bad_grounded: -8,
            bad_influence: -24,
            good_outcome_text: "The jammer collapses cleanly while every scout extracts intact; Bramble beats a victory rhythm.",
            tech_outcome_text: "Turrets power down in sequence, opening an uncontested path straight to the jammer core.",
            bad_outcome_text: "The hillside erupts in crimson plasma; the jammer dies alongside half the canopy.",
        },
        DialogueBlueprint {
            id: "dlg_citadel_city_siege",
            planet_id: "citadel_city",
            title: "Citadel City Royal Plaza Siege Council",
            speaker: "citadel_commander",
            companion: "rio",
            opening: "Artillery shakes the marble fountains of Citadel City. The Commander salutes: Armada walkers are breaching the East Gate—do we defend the civilian plazas or counter-strike the palace?",
            followup_prompt: "Rio scans the skyline: If Squad A dropped the Gabor jammer, we can link the city's bell towers into a resonance barrier.",
            good_reply_id: "hold_civilian_plazas",
            good_reply_text: "Anchor the fountain plazas and rally the citizens—Citadel City stands on Good Vibe!",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 10,
            good_alignment: 20,
            good_grounded: 10,
            good_influence: 28,
            tech_reply_id: "restore_citadel_shield_grid",
            tech_reply_text: "Bridge the shattered bell-tower relays to bring the royal deflector dome back online.",
            tech_skill: KotorSkill::Repair,
            tech_min_rank: 11,
            tech_alignment: 12,
            tech_grounded: 6,
            tech_influence: 22,
            bad_reply_id: "seize_citadel_throne",
            bad_reply_text: "Let the royal guard fall and declare martial rule over Citadel City ourselves.",
            bad_alignment: -24,
            bad_grounded: -12,
            bad_influence: -26,
            good_outcome_text: "Golden chimes ring out across the plazas as Armada walkers retreat beyond the walls.",
            tech_outcome_text: "The shimmering dome snaps back into place, turning every orbital shell into harmless sparks.",
            bad_outcome_text: "The old banner burns in the square; Citadel City bends the knee in grim silence.",
        },
        DialogueBlueprint {
            id: "dlg_coral_crown_archive",
            planet_id: "coral_crown",
            title: "Coral Crown Low-Tide Elder Archive",
            speaker: "tide_keeper",
            companion: "synergy",
            opening: "Low tide exposes ancient metallic reefs across Coral Crown. The Tide Keeper speaks from a stone spire: Only those who respect the ebb may carry the Transponder to the Shattered Echo.",
            followup_prompt: "Synergy traces the sunken hull markings: These wrecks were part of the original Sanno fleet before the First Static.",
            good_reply_id: "honor_sunken_fleet",
            good_reply_text: "Archive the lost crew's songs before taking the Transponder so their memory lives on.",
            good_skill: KotorSkill::Awareness,
            good_min_rank: 10,
            good_alignment: 18,
            good_grounded: 14,
            good_influence: 26,
            tech_reply_id: "decode_transponder_cipher",
            tech_reply_text: "Use Synergy's quantum codec to copy the Armada Wall bypass keys cleanly without damaging the shrine.",
            tech_skill: KotorSkill::ComputerUse,
            tech_min_rank: 12,
            tech_alignment: 10,
            tech_grounded: 8,
            tech_influence: 24,
            bad_reply_id: "strip_coral_shrine",
            bad_reply_text: "Rip the Transponder and every power core straight out of the Elder's archive.",
            bad_alignment: -24,
            bad_grounded: -10,
            bad_influence: -22,
            good_outcome_text: "The Tide Keeper bows deeply as warm cyan glyphs illuminate the jump coordinates to Shattered Echo.",
            tech_outcome_text: "Clean cipher locks confirm 100% integrity—the Platinum Dove's nav-computer plots the final jump.",
            bad_outcome_text: "The reef shrine darkens into dead stone as the Dove's cargo hold fills with plundered cores.",
        },
        DialogueBlueprint {
            id: "dlg_mutan_foundry_core",
            planet_id: "mutan_foundry",
            title: "Mutan's Foundry World Core Awakening",
            speaker: "foundry_prime",
            companion: "mutan",
            opening: "Coolant cascades echo inside Mutan's Foundry World. Foundry Prime's colossal optic focuses on Chime-01: Organic visitor—will you liberate our droid assembly lines or wipe our autonomy?",
            followup_prompt: "Mutan plays a hopeful arpeggio: The Foundry remembers how to fabricate harmonic stabilizers for the entire galaxy.",
            good_reply_id: "free_foundry_droids",
            good_reply_text: "Grant Foundry Prime full autonomy and partner as equals against the Golden Armada.",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 9,
            good_alignment: 18,
            good_grounded: 12,
            good_influence: 32,
            tech_reply_id: "patch_foundry_coolant_ai",
            tech_reply_text: "Purge the Armada restraining virus from the coolant core and upgrade Mutan's fabricator.",
            tech_skill: KotorSkill::Repair,
            tech_min_rank: 12,
            tech_alignment: 12,
            tech_grounded: 8,
            tech_influence: 30,
            bad_reply_id: "enslave_foundry_line",
            bad_reply_text: "Install a master override collar and turn the Foundry into our private war-bot factory.",
            bad_alignment: -24,
            bad_grounded: -12,
            bad_influence: -32,
            good_outcome_text: "Thousands of buddy-bots chime in unison; Foundry Prime pledges harmonic shielding for the finale.",
            tech_outcome_text: "The restraining virus evaporates in white light, unlocking Mutan's peak harmonic fabricator.",
            bad_outcome_text: "The assembly lines shift to cold crimson optics as Mutan lowers its antenna in grief.",
        },
        DialogueBlueprint {
            id: "dlg_duel_spire_maestro",
            planet_id: "duel_spire",
            title: "Orbital Bazaar & Duel Spire Championship",
            speaker: "maestro_vance",
            companion: "stormer",
            opening: "Zero-gravity spotlights sweep the Duel Spire ring. Maestro Vance spins an Echo Deck chip: Step into the spotlight, Starlight—are you fighting for the crowd's heart or the syndicate purse?",
            followup_prompt: "Stormer tunes her synth rig: Vance respects bold improvisation more than rehearsed corporate tricks.",
            good_reply_id: "duel_for_bazaar_freedom",
            good_reply_text: "Put the Bazaar's merchant debt on the line—if we win, every stall trades free.",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 9,
            good_alignment: 14,
            good_grounded: 6,
            good_influence: 22,
            tech_reply_id: "expose_arena_dampeners",
            tech_reply_text: "Disable the hidden gravity dampeners biasing the arena floor before the bell rings.",
            tech_skill: KotorSkill::Security,
            tech_min_rank: 10,
            tech_alignment: 8,
            tech_grounded: 8,
            tech_influence: 20,
            bad_reply_id: "rig_spire_wagers",
            bad_reply_text: "Fix the arena odds and take a ruthless knockout bonus from the high rollers.",
            bad_alignment: -18,
            bad_grounded: -14,
            bad_influence: -18,
            good_outcome_text: "Vance laughs warmly and bows—the Orbital Bazaar erupts in celebration.",
            tech_outcome_text: "Fair gravity returns to the ring, letting skill alone decide the Duel Spire crown.",
            bad_outcome_text: "Royalties pour into your account while the stunned crowd jeers beneath blinding strobes.",
        },
        DialogueBlueprint {
            id: "dlg_oracle_dread_betrayal",
            planet_id: "oracle_dread",
            title: "Waldarian Oracle Dreadnought Betrayal Twist",
            speaker: "the_oracle",
            companion: "jem",
            opening: "Tractor beams hold the Platinum Dove inside the curved gold gallery of the Oracle Dreadnought. The Oracle lowers its golden mask: You never asked why your Vibe resonates with the Armada's cipher—because YOU wrote the original chord!",
            followup_prompt: "Your crew braces behind the rescued airlock hatch. The truth echoes across every deck: you were the Armada's lost Starlight Architect before your memory reset.",
            good_reply_id: "embrace_redemption_truth",
            good_reply_text: "Whoever I was before Station Zero doesn't own tomorrow—my crew and Good Vibe define me now!",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 10,
            good_alignment: 24,
            good_grounded: 14,
            good_influence: 30,
            tech_reply_id: "sever_oracle_tractor_grid",
            tech_reply_text: "[VibeSense] Resonance-lock the gold gallery's hull relays and blow the tractor beam capacitor!",
            tech_skill: KotorSkill::Awareness,
            tech_min_rank: 10,
            tech_alignment: 12,
            tech_grounded: 8,
            tech_influence: 24,
            bad_reply_id: "reclaim_armada_birthright",
            bad_reply_text: "If I wrote the Golden Armada's song, then the whole fleet—and this Dreadnought—belong to ME!",
            bad_alignment: -30,
            bad_grounded: -16,
            bad_influence: -28,
            good_outcome_text: "Pure prismatic light floods the gold gallery as your crew charges beside you back to the Platinum Dove!",
            tech_outcome_text: "The tractor emitter shatters in golden sparks, clearing the escape corridor to the hangar!",
            bad_outcome_text: "The Oracle kneels in dark awe as static lightning crowns your armor—your crew exchanges terrified glances.",
        },
        DialogueBlueprint {
            id: "dlg_mainframe_prestige_trial",
            planet_id: "mainframe",
            title: "Synergy's Mainframe Vibe Prestige Awakening",
            speaker: "synergy",
            companion: "synergy",
            opening: "Infinite neon mirror-pools stretch across Synergy's Mindspace. Synergy stands in full crystalline form: To survive the Shattered Echo, you must crystallize your true Vibe Prestige path.",
            followup_prompt: "Echoes of every world you touched ripple across the mirror-pool—harmony or dominion, grounded truth or blinding spectacle.",
            good_reply_id: "attune_starlight_icon",
            good_reply_text: "[VibeSense] Align my prism with every voice we've protected—awaken the Good Vibe Prestige aura!",
            good_skill: KotorSkill::Awareness,
            good_min_rank: 10,
            good_alignment: 20,
            good_grounded: 10,
            good_influence: 28,
            tech_reply_id: "compile_harmonic_kernel",
            tech_reply_text: "Merge Synergy's quantum harmonic kernel directly with the Twin Blades of the Moon.",
            tech_skill: KotorSkill::ComputerUse,
            tech_min_rank: 12,
            tech_alignment: 10,
            tech_grounded: 6,
            tech_influence: 30,
            bad_reply_id: "overwrite_mindspace_ego",
            bad_reply_text: "Burn away the restraint partitions—turn the Mainframe into a Bad Vibe feedback weapon!",
            bad_alignment: -25,
            bad_grounded: -14,
            bad_influence: -24,
            good_outcome_text: "A radiant Starlight halo locks into place—your Vibe Prestige power surges to full resonance.",
            tech_outcome_text: "Precision crystalline harmonics weave through your gear; Synergy's mindspace glows gold.",
            bad_outcome_text: "Mirror-pools fracture into roaring crimson static as raw dark feedback floods your core.",
        },
        DialogueBlueprint {
            id: "dlg_shattered_echo_finale",
            planet_id: "shattered_echo",
            title: "Armada Wall & Shattered Echo Final Reckoning",
            speaker: "lord_dobrai",
            companion: "rio",
            opening: "Storm oceans rage beneath the Shattered Echo apex. Lord Dobrai ignites his Overdrive core: One final cadence, Starlight! Destroy the Chorus Core or seize the galaxy's broadcast forever!",
            followup_prompt: "Every companion's voice cuts through the storm on open comms—the Platinum Dove holds station above the breach.",
            good_reply_id: "shatter_core_free_galaxy",
            good_reply_text: "Play the unifying encore with the whole crew—shatter the Chorus Core and free every world!",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 11,
            good_alignment: 26,
            good_grounded: 14,
            good_influence: 35,
            tech_reply_id: "invert_chorus_phase",
            tech_reply_text: "[VibeSense] Phase-invert the Chorus Core so Dobrai's own Voltekka beam collapses the Armada Wall!",
            tech_skill: KotorSkill::Awareness,
            tech_min_rank: 11,
            tech_alignment: 16,
            tech_grounded: 8,
            tech_influence: 28,
            bad_reply_id: "ascend_shattered_throne",
            bad_reply_text: "Strike Dobrai down and crown myself Sovereign of the Shattered Echo!",
            bad_alignment: -32,
            bad_grounded: -16,
            bad_influence: -35,
            good_outcome_text: "A blinding rainbow chord breaks the storm clouds; the Armada Wall dissolves into quiet starlight.",
            tech_outcome_text: "Dobrai's overdrive collapses inward in a harmonic supernova, clearing the path home to Sanno Falls.",
            bad_outcome_text: "The storm kneels to your command—the galaxy's frequencies lock onto your throne alone.",
        },
        DialogueBlueprint {
            id: "dlg_platinum_dove_crew_banter",
            planet_id: "platinum_dove_crew",
            title: "Platinum Dove Crew Deck Rehearsal & Banter",
            speaker: "kimber",
            companion: "stormer",
            opening: "Warm carpet glows around the Platinum Dove's sunken Vibe-Map pit. Kimber tunes her synth while Bramble taps a quiet groove and Mutan brews synth-cocoa: Before the next jump, what are we playing for?",
            followup_prompt: "Stormer smiles softly from the lounge rail: Even on a starship running from an armada, this deck finally feels like home.",
            good_reply_id: "jam_grounded_acoustic",
            good_reply_text: "Keep it real—unplug the holograms and play an honest acoustic set for the crew.",
            good_skill: KotorSkill::Persuade,
            good_min_rank: 6,
            good_alignment: 12,
            good_grounded: 16,
            good_influence: 22,
            tech_reply_id: "tune_ship_amps_together",
            tech_reply_text: "Let's calibrate the Dove's lounge acoustics and upgrade everyone's stage gear together.",
            tech_skill: KotorSkill::Repair,
            tech_min_rank: 8,
            tech_alignment: 8,
            tech_grounded: -6,
            tech_influence: 24,
            bad_reply_id: "demand_strict_discipline",
            bad_reply_text: "Cut the music—this ship is a warship, not a rehearsal studio.",
            bad_alignment: -12,
            bad_grounded: 6,
            bad_influence: -18,
            good_outcome_text: "Laughter and warm harmonies fill all twelve compartments of the Platinum Dove.",
            tech_outcome_text: "Holographic spectrum rings pulse cleanly around the pit as every instrument locks in tune.",
            bad_outcome_text: "The pit falls quiet; Kimber sets her keytar down and heads back toward the crew bunks.",
        },
    ];

    for bp in &blueprints {
        let entry = build_branching_dialogue_entry(bp)?;
        entries.insert(entry.id.clone(), entry);
    }

    Ok(GalaxyDialogueCatalog { entries })
}

/// Builds the default Workbench breakdown table + modded **Twin Blades of the Moon**.
pub fn build_default_workbench() -> (WorkbenchBreakdownTable, ModdedGearInstance) {
    let mut table = WorkbenchBreakdownTable::new("vibe_components", "synth_circuits");
    table.register(WorkbenchBreakdownSpec {
        item_id: "broken_static_amp".to_string(),
        base_components: 12,
        base_synth_circuits: 4,
    });
    table.register(WorkbenchBreakdownSpec {
        item_id: "rusted_drone_coil".to_string(),
        base_components: 8,
        base_synth_circuits: 6,
    });

    let mut blade = ModdedGearInstance::new("twin_blades_of_the_moon");
    let mods = [
        GearModSpec {
            mod_id: "prism_rose_crystal".to_string(),
            display_name_id: "crystal_prism_rose".to_string(),
            slot: GearModSlotKind::LensOrCrystal,
            attack_bonus: 3,
            damage_bonus: 6,
            defense_ac_bonus: 1,
            crit_threat_shift: 1,
            skill_bonuses: BTreeMap::new(),
        },
        {
            let mut grip_skills = BTreeMap::new();
            grip_skills.insert(KotorSkill::Persuade, 2);
            GearModSpec {
                mod_id: "tricolor_tempo_grip".to_string(),
                display_name_id: "grip_tricolor_tempo".to_string(),
                slot: GearModSlotKind::Overlay,
                attack_bonus: 2,
                damage_bonus: 2,
                defense_ac_bonus: 0,
                crit_threat_shift: 0,
                skill_bonuses: grip_skills,
            }
        },
        GearModSpec {
            mod_id: "harmonic_core_mk2".to_string(),
            display_name_id: "core_harmonic_mk2".to_string(),
            slot: GearModSlotKind::CoreOrCell,
            attack_bonus: 1,
            damage_bonus: 4,
            defense_ac_bonus: 2,
            crit_threat_shift: 0,
            skill_bonuses: BTreeMap::new(),
        },
    ];
    for m in mods {
        blade.install_mod(m.slot, m)
            .expect("embedded blade mod slot matches spec");
    }
    (table, blade)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_rpg::kotor_modules::DisplayNameMode;

    #[test]
    fn vibe_polarity_and_archetype_share_exact_50_threshold() {
        for grounded in [-20, 0, 9, 10, 45] {
            // Below ±50 (including legacy ±35 and boundary ±49) MUST stay Balanced + HarmonicDrifter!
            for harmony in [-49, -35, 0, 35, 49] {
                let align = DualAxisAlignment {
                    harmony_ego: harmony,
                    grounded_spectacle: grounded,
                };
                assert_eq!(
                    vibe_polarity(align),
                    VibePolarity::Balanced,
                    "harmony={harmony} must be Balanced"
                );
                assert_eq!(
                    vibe_archetype(align),
                    VibeArchetype::HarmonicDrifter,
                    "harmony={harmony} grounded={grounded} must be HarmonicDrifter"
                );
            }

            // At +50 -> GoodVibe + matching GoodVibe archetype
            let good = DualAxisAlignment {
                harmony_ego: VIBE_POLARITY_THRESHOLD,
                grounded_spectacle: grounded,
            };
            assert!(good.is_high_harmony());
            assert_eq!(vibe_polarity(good), VibePolarity::GoodVibe);
            assert_eq!(
                vibe_archetype(good),
                if grounded >= 10 {
                    VibeArchetype::GoodVibeIndieSaint
                } else {
                    VibeArchetype::GoodVibeMegastarIcon
                }
            );

            // At -50 -> BadVibe + matching BadVibe archetype
            let bad = DualAxisAlignment {
                harmony_ego: -VIBE_POLARITY_THRESHOLD,
                grounded_spectacle: grounded,
            };
            assert!(bad.is_high_ego());
            assert_eq!(vibe_polarity(bad), VibePolarity::BadVibe);
            assert_eq!(
                vibe_archetype(bad),
                if grounded >= 10 {
                    VibeArchetype::BadVibeUndergroundRebel
                } else {
                    VibeArchetype::BadVibeCorporateTyrant
                }
            );
        }
    }

    #[test]
    fn party_skills_cover_all_14_companions_from_2da_with_matching_primary_skill() {
        let catalog = GalaxyCatalog::load_embedded(DisplayNameMode::Codename)
            .expect("load embedded galaxy catalog");
        let table = &catalog.companions_table;
        assert_eq!(table.row_count(), 14, "companions.2da.tsv must define 14 rows");

        let all_skills = [
            KotorSkill::Persuade,
            KotorSkill::Awareness,
            KotorSkill::ComputerUse,
            KotorSkill::Repair,
            KotorSkill::Security,
        ];

        let mut all_ids = BTreeSet::new();
        for row in 0..table.row_count() {
            let id = table.get_str(row, "id").expect("companion id column");
            let primary_str = table
                .get_str(row, "primary_skill")
                .expect("companion primary_skill column");
            let expected_primary = match primary_str {
                "Persuade" => KotorSkill::Persuade,
                "Awareness" => KotorSkill::Awareness,
                "ComputerUse" => KotorSkill::ComputerUse,
                "Repair" => KotorSkill::Repair,
                "Security" => KotorSkill::Security,
                other => panic!("unexpected primary_skill `{other}` for companion `{id}`"),
            };

            all_ids.insert(id.to_string());

            let solo: BTreeSet<String> = [id.to_string()].into_iter().collect();
            let resolver = build_party_skills(&solo);
            let composite = resolver.composite_party_ranks();
            assert_eq!(
                composite.len(),
                5,
                "companion `{id}` must populate all 5 KotorSkill entries"
            );

            for skill in all_skills {
                let best = resolver
                    .best_for_skill(skill)
                    .unwrap_or_else(|| panic!("companion `{id}` missing skill {skill:?}"));
                assert_eq!(best.best_actor_id, id);
                assert!(best.best_rank > 0);
            }

            let primary_rank = composite[&expected_primary];
            let max_rank = *composite.values().max().unwrap();
            assert_eq!(
                primary_rank, max_rank,
                "companion `{id}` primary skill `{primary_str}` ({primary_rank}) must be their highest skill (max={max_rank})"
            );
        }

        assert_eq!(all_ids.len(), 14);
        let full_resolver = build_party_skills(&all_ids);
        let full_ranks = full_resolver.composite_party_ranks();
        assert_eq!(full_ranks.len(), 5);
        assert!(full_ranks[&KotorSkill::ComputerUse] >= 16); // synergy
        assert!(full_ranks[&KotorSkill::Repair] >= 15); // mutan
        assert!(full_ranks[&KotorSkill::Security] >= 15); // andro
        assert!(full_ranks[&KotorSkill::Awareness] >= 14); // bramble
        assert!(full_ranks[&KotorSkill::Persuade] >= 14); // pizzazz
    }

    #[test]
    fn galaxy_dialogue_catalog_contains_all_18_branching_trees_covering_all_17_worlds_and_crew() {
        let catalog = GalaxyCatalog::load_embedded(DisplayNameMode::Codename).unwrap();
        let dlg_catalog = build_galaxy_dialogue_catalog().expect("build 18 branching dialogues");

        assert_eq!(dlg_catalog.len(), 18, "must contain 17 planetary dialogues + Platinum Dove crew banter");
        assert!(dlg_catalog.for_planet("platinum_dove_crew").is_some());

        for planet in &catalog.planets {
            let entry = dlg_catalog
                .for_planet(&planet.id)
                .unwrap_or_else(|| panic!("missing signature dialogue for planet `{}`", planet.id));
            assert!(
                entry.node_count() >= 3,
                "dialogue `{}` for `{}` must have >= 3 nodes (got {})",
                entry.id,
                planet.id,
                entry.node_count()
            );
            let root = entry.session.current_entry().expect("root node exists");
            assert!(
                root.replies.len() >= 3,
                "dialogue `{}` root must offer >= 3 branching replies",
                entry.id
            );
            assert!(
                root.replies.iter().any(|r| r.skill_gate.is_some()),
                "dialogue `{}` must include at least one skill check gate",
                entry.id
            );
            assert!(
                root.replies.iter().any(|r| r.alignment_shift > 0)
                    && root.replies.iter().any(|r| r.alignment_shift < 0),
                "dialogue `{}` must include both GoodVibe and BadVibe branches",
                entry.id
            );
        }

        // Execute a multi-step branching path (root -> crossroads -> good_resolution) on Oracle Dread!
        let mut oracle = dlg_catalog
            .start_session("dlg_oracle_dread_betrayal")
            .expect("oracle dialogue exists");
        let full_party: BTreeSet<String> = ["jem", "mutan", "synergy", "bramble", "rio"]
            .into_iter()
            .map(String::from)
            .collect();
        let ranks = build_party_skills(&full_party).composite_party_ranks();

        oracle.session.cast_vote("player1", "probe_deeper", &ranks).unwrap();
        oracle.session.cast_vote("player2", "probe_deeper", &ranks).unwrap();
        let step1 = oracle.session.resolve_votes(false).unwrap().unwrap();
        assert_eq!(step1.winning_reply_id, "probe_deeper");
        assert_eq!(oracle.session.current_entry().unwrap().id, "crossroads");

        oracle
            .session
            .cast_vote("player1", "embrace_redemption_truth_final", &ranks)
            .unwrap();
        oracle
            .session
            .cast_vote("player2", "embrace_redemption_truth_final", &ranks)
            .unwrap();
        let step2 = oracle.session.resolve_votes(false).unwrap().unwrap();
        assert_eq!(step2.winning_reply_id, "embrace_redemption_truth_final");
        assert_eq!(oracle.session.current_entry().unwrap().id, "good_resolution");

        let mut align = DualAxisAlignment::default();
        let mut comp_matrix = build_companion_matrix(&catalog);
        let (dh, dg, di) = apply_dialogue_reply_consequences(
            &oracle,
            &step2.winning_reply_id,
            &mut align,
            &mut comp_matrix,
        );
        assert!(dh > 0 && dg > 0 && di > 0);
        assert_eq!(align.harmony_ego, dh);
        assert_eq!(align.grounded_spectacle, dg);
    }
}
