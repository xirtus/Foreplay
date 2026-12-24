//! KOTOR (`reone` / `kotor-coop`) cRPG & `dx-rust` Immersive-Sim Subsystems
//! (`foreplay-rpg::kotor_immersive`).
//!
//! Clean-room **`MPL-2.0`** synthesis of behavioral specifications audited from
//! `seedhartha/reone`, `McChaffeeFAF/kotor-coop`, and `Grissyelda/dx-rust`
//! (`docs/ports/kotor-and-immersive-sim/01_feature_audit.md`):
//! - **[`TwoDaTable`]:** Odyssey-style typed 2D relational lookup table (`str`, `i32`,
//!   `hex u32`, `f64`, `bool`), `"****"` deleted-cell sentinel, TSV parser, and row search.
//! - **[`CinematicDlgSession`]:** Entry/reply dialogue director with [`CameraCutSpec`]
//!   shot framing, [`KotorSkill`] check gates (`[Persuade]`, `[Computer Use]`, etc.), and
//!   `kotor-coop`-inspired multi-player reply voting with deterministic tie-breaking.
//! - **[`D20CombatRoundQueue`]:** 3-second RTwP d20 combat round action queue with
//!   `d20 + attack_bonus vs defense_ac`, configurable critical threat range (`19..=20`) +
//!   confirmation roll, `Fortitude`/`Reflex`/`Will` saving throws, and real-time pause toggle.
//! - **[`IceHackingGrid`]:** Tactical node-graph ICE terminal intrusion where the intruder
//!   captures `Datastore` and `TurretControl` nodes before an active firewall trace reaches
//!   the origin port.
//! - **[`BioAugmentationBank`]:** *Deus Ex*-inspired bio-electric energy cell drain across
//!   active augmentation canisters (`Cloak`, `BallisticProtection`, `MicrofibralMuscle`,
//!   `SpyDrone`, `PowerRecirculator`) with body-slot capacity enforcement and auto-shutdown.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bevy_ecs::prelude::{Component, Resource};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::loot::DeterministicRng;

/// Sentinel cell string representing an unset/deleted entry in Odyssey 2DA tables.
pub const TWODA_DELETED_CELL: &str = "****";

/// Errors returned by [`kotor_immersive`](crate::kotor_immersive) systems.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum KotorImmersiveError {
    #[error("invalid 2DA row {row}: expected {expected_cols} columns, got {actual_cols}")]
    TwoDaColumnMismatch {
        row: usize,
        expected_cols: usize,
        actual_cols: usize,
    },
    #[error("2DA column `{0}` not found")]
    UnknownTwoDaColumn(String),
    #[error("2DA row {0} out of bounds (rows: {1})")]
    TwoDaRowOutOfBounds(usize, usize),
    #[error("dialogue entry `{0}` not found")]
    UnknownDlgEntry(String),
    #[error("dialogue session has already finished")]
    DialogueFinished,
    #[error("player `{0}` is not a registered dialogue vote participant")]
    UnknownVoteParticipant(String),
    #[error("reply `{0}` is not valid or failed skill check in entry `{1}`")]
    UnavailableDlgReply(String, String),
    #[error("combatant `{0}` not found")]
    UnknownCombatant(String),
    #[error("combat queue for `{0}` is full (max {1})")]
    CombatQueueFull(String, usize),
    #[error("ICE node `{0}` not found")]
    UnknownIceNode(String),
    #[error("ICE grid must contain origin node `{0}`")]
    MissingIceOrigin(String),
    #[error("ICE node `{0}` is not reachable from any captured node or cannot be probed")]
    IceNodeUnreachable(String),
    #[error("ICE intrusion already ended with outcome {0:?}")]
    IceAlreadyEnded(IceOutcome),
    #[error("body slot {slot:?} is full (limit {limit})")]
    AugSlotFull { slot: AugBodySlot, limit: usize },
    #[error("augmentation `{0:?}` is not installed")]
    AugNotInstalled(AugmentationKind),
}

// ============================================================================
// 1. KOTOR TwoDaTable
// ============================================================================

/// Odyssey-style typed 2D relational lookup table supporting string, int, hex, float, and bool cells.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TwoDaTable {
    pub name: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

impl TwoDaTable {
    /// Creates a validated 2DA table, ensuring every row matches `columns.len()`.
    pub fn new(
        name: impl Into<String>,
        columns: Vec<String>,
        rows: Vec<Vec<String>>,
    ) -> Result<Self, KotorImmersiveError> {
        let expected_cols = columns.len();
        for (row_idx, row) in rows.iter().enumerate() {
            if row.len() != expected_cols {
                return Err(KotorImmersiveError::TwoDaColumnMismatch {
                    row: row_idx,
                    expected_cols,
                    actual_cols: row.len(),
                });
            }
        }
        Ok(Self {
            name: name.into(),
            columns,
            rows,
        })
    }

    /// Parses a clean-room tab-separated 2DA table (optional `2DA V2.0` header line supported).
    pub fn from_tsv(name: impl Into<String>, raw: &str) -> Result<Self, KotorImmersiveError> {
        let mut lines = raw
            .lines()
            .map(str::trim_end)
            .filter(|l| !l.trim().is_empty());
        let first = lines.next().unwrap_or("");
        let header_line = if first.starts_with("2DA ") {
            lines.next().unwrap_or("")
        } else {
            first
        };
        let columns: Vec<String> = header_line
            .split('\t')
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map(str::to_string)
            .collect();
        let mut rows = Vec::new();
        for line in lines {
            let mut cells: Vec<String> = line.split('\t').map(|s| s.trim().to_string()).collect();
            if cells.len() == columns.len() + 1 {
                // Leading row index token (standard 2DA V2.0 text export format).
                cells.remove(0);
            }
            rows.push(cells);
        }
        Self::new(name, columns, rows)
    }

    #[must_use]
    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    #[must_use]
    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    #[must_use]
    pub fn column_index(&self, column: &str) -> Option<usize> {
        self.columns
            .iter()
            .position(|c| c.eq_ignore_ascii_case(column))
    }

    /// Returns the raw string cell if present and not equal to [`TWODA_DELETED_CELL`] (`"****"`).
    #[must_use]
    pub fn get_str(&self, row: usize, column: &str) -> Option<&str> {
        let col_idx = self.column_index(column)?;
        let cell = self.rows.get(row)?.get(col_idx)?.as_str();
        if cell.is_empty() || cell == TWODA_DELETED_CELL {
            None
        } else {
            Some(cell)
        }
    }

    /// Parses a signed integer cell (supports decimal strings).
    #[must_use]
    pub fn get_int(&self, row: usize, column: &str) -> Option<i32> {
        self.get_str(row, column)?.parse::<i32>().ok()
    }

    /// Parses a hexadecimal `u32` cell (with or without `0x` prefix).
    #[must_use]
    pub fn get_hex_u32(&self, row: usize, column: &str) -> Option<u32> {
        let raw = self.get_str(row, column)?;
        let stripped = raw
            .strip_prefix("0x")
            .or_else(|| raw.strip_prefix("0X"))
            .unwrap_or(raw);
        u32::from_str_radix(stripped, 16).ok()
    }

    /// Parses a floating-point cell.
    #[must_use]
    pub fn get_float(&self, row: usize, column: &str) -> Option<f64> {
        self.get_str(row, column)?
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
    }

    /// Parses a boolean cell (`"1"`, `"true"`, `"yes"` -> `true`; `"0"`, `"false"`, `"no"` -> `false`).
    #[must_use]
    pub fn get_bool(&self, row: usize, column: &str) -> Option<bool> {
        let raw = self.get_str(row, column)?;
        if raw == "1" || raw.eq_ignore_ascii_case("true") || raw.eq_ignore_ascii_case("yes") {
            Some(true)
        } else if raw == "0" || raw.eq_ignore_ascii_case("false") || raw.eq_ignore_ascii_case("no")
        {
            Some(false)
        } else {
            None
        }
    }

    /// Returns the first row index where `column` equals `value` (case-sensitive match).
    #[must_use]
    pub fn find_row(&self, column: &str, value: &str) -> Option<usize> {
        let col_idx = self.column_index(column)?;
        self.rows
            .iter()
            .position(|row| row.get(col_idx).is_some_and(|v| v == value))
    }

    /// Returns the first row index matching all `(column, value)` criteria.
    #[must_use]
    pub fn find_row_by_values(&self, criteria: &[(&str, &str)]) -> Option<usize> {
        let indices: Vec<(usize, &str)> = criteria
            .iter()
            .map(|(col, val)| Some((self.column_index(col)?, *val)))
            .collect::<Option<Vec<_>>>()?;
        self.rows.iter().position(|row| {
            indices
                .iter()
                .all(|&(idx, val)| row.get(idx).is_some_and(|cell| cell == val))
        })
    }

    /// Updates a single cell value in place.
    pub fn set_cell(
        &mut self,
        row: usize,
        column: &str,
        value: impl Into<String>,
    ) -> Result<(), KotorImmersiveError> {
        let col_idx = self
            .column_index(column)
            .ok_or_else(|| KotorImmersiveError::UnknownTwoDaColumn(column.to_string()))?;
        let row_len = self.rows.len();
        let target_row = self
            .rows
            .get_mut(row)
            .ok_or(KotorImmersiveError::TwoDaRowOutOfBounds(row, row_len))?;
        target_row[col_idx] = value.into();
        Ok(())
    }
}

// ============================================================================
// 2. CinematicDlgSession (CameraCuts + Skill Gates + kotor-coop Reply Voting)
// ============================================================================

/// Odyssey skill categories used in dialogue gates and checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum KotorSkill {
    ComputerUse,
    Demolitions,
    Stealth,
    Awareness,
    Persuade,
    Repair,
    Security,
    TreatInjury,
}

impl KotorSkill {
    /// Human-readable dialogue prefix label (e.g. `"[Persuade]"`).
    #[must_use]
    pub const fn tag_label(self) -> &'static str {
        match self {
            Self::ComputerUse => "[Computer Use]",
            Self::Demolitions => "[Demolitions]",
            Self::Stealth => "[Stealth]",
            Self::Awareness => "[Awareness]",
            Self::Persuade => "[Persuade]",
            Self::Repair => "[Repair]",
            Self::Security => "[Security]",
            Self::TreatInjury => "[Treat Injury]",
        }
    }
}

/// Camera shot framing presets mirroring `reone::DialogCamera::Variant` and cutscene tracks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CameraShotPreset {
    SpeakerCloseUp,
    SpeakerOverShoulder,
    ListenerCloseUp,
    ListenerOverShoulder,
    TwoShotBoth,
    AnimatedCut { animation_id: u32 },
}

/// Camera cut configuration attached to a [`DlgEntryNode`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraCutSpec {
    pub preset: CameraShotPreset,
    pub fov_deg: f32,
    #[serde(default)]
    pub camera_id: Option<i32>,
    pub speaker_height_offset: f32,
    pub avoid_los_occlusion: bool,
}

impl Default for CameraCutSpec {
    fn default() -> Self {
        Self {
            preset: CameraShotPreset::SpeakerCloseUp,
            fov_deg: 55.0,
            camera_id: None,
            speaker_height_offset: 0.1,
            avoid_los_occlusion: true,
        }
    }
}

/// Minimum skill rank gate unlocking a dialogue branch (`[Persuade]`, `[Computer Use]`, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillCheckGate {
    pub skill: KotorSkill,
    pub min_rank: i32,
    pub show_tag_prefix: bool,
}

impl SkillCheckGate {
    /// Returns `true` when the speaker's rank meets or exceeds `min_rank`.
    #[must_use]
    pub fn is_satisfied(&self, ranks: &BTreeMap<KotorSkill, i32>) -> bool {
        ranks.get(&self.skill).copied().unwrap_or(0) >= self.min_rank
    }
}

/// Selectable player reply inside a [`DlgEntryNode`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DlgReplyOption {
    pub id: String,
    pub text: String,
    pub next_entry_id: Option<String>,
    #[serde(default)]
    pub skill_gate: Option<SkillCheckGate>,
    #[serde(default)]
    pub alignment_shift: i32,
    #[serde(default)]
    pub influence_delta: i32,
    #[serde(default)]
    pub set_flag: Option<String>,
}

impl DlgReplyOption {
    /// Formats reply text with any skill tag prefix (e.g. `"[Persuade] Stand down."`).
    #[must_use]
    pub fn display_label(&self) -> String {
        match &self.skill_gate {
            Some(gate) if gate.show_tag_prefix => {
                format!("{} {}", gate.skill.tag_label(), self.text)
            }
            _ => self.text.clone(),
        }
    }
}

/// NPC/terminal speech node with shot camera cut and reply branches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DlgEntryNode {
    pub id: String,
    pub speaker_tag: String,
    pub listener_tag: String,
    pub text: String,
    #[serde(default)]
    pub camera_cut: CameraCutSpec,
    pub duration_secs: f32,
    pub skippable: bool,
    #[serde(default)]
    pub replies: Vec<DlgReplyOption>,
}

/// Deterministic tie-breaking policy when co-op players split votes evenly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoopVoteTieBreak {
    /// Party leader's choice wins if it is among the top-voted tied replies; else lowest list order.
    #[default]
    LeaderWins,
    /// Whichever tied reply received its decisive vote earliest wins.
    EarliestVoter,
    /// Lowest index in `DlgEntryNode::replies` wins deterministically.
    LowestReplyOrder,
}

/// Configuration for `kotor-coop`-style multi-player dialogue reply voting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoopDialogueVoteConfig {
    pub participants: Vec<String>,
    pub leader_id: String,
    pub tie_break: CoopVoteTieBreak,
    pub vote_timeout_secs: f32,
}

impl CoopDialogueVoteConfig {
    /// Single-player convenience configuration (`participants = [leader_id]`).
    #[must_use]
    pub fn solo(leader_id: impl Into<String>) -> Self {
        let leader = leader_id.into();
        Self {
            participants: vec![leader.clone()],
            leader_id: leader,
            tie_break: CoopVoteTieBreak::LeaderWins,
            vote_timeout_secs: 15.0,
        }
    }
}

/// Result emitted when a round of co-op reply votes resolves and advances the dialogue.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueVoteTally {
    pub winning_reply_id: String,
    pub votes_by_reply: BTreeMap<String, Vec<String>>,
    pub was_tie_broken: bool,
    pub next_entry_id: Option<String>,
    pub alignment_shift: i32,
    pub influence_delta: i32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct CastVoteRecord {
    player_id: String,
    reply_id: String,
    order: u64,
}

/// Active cinematic dialogue session with shot cuts, skill-check gating, and co-op reply voting.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CinematicDlgSession {
    pub nodes: BTreeMap<String, DlgEntryNode>,
    pub current_entry_id: Option<String>,
    pub active_camera: Option<CameraCutSpec>,
    pub elapsed_in_entry_secs: f32,
    pub entry_finished: bool,
    pub vote_config: CoopDialogueVoteConfig,
    pub flags_set: BTreeSet<String>,
    pub alignment_total: i32,
    pub influence_total: i32,
    pub finished: bool,
    votes: BTreeMap<String, CastVoteRecord>,
    next_vote_order: u64,
}

impl CinematicDlgSession {
    /// Starts a dialogue session at `root_entry_id`.
    pub fn new(
        root_entry_id: impl Into<String>,
        nodes: BTreeMap<String, DlgEntryNode>,
        vote_config: CoopDialogueVoteConfig,
    ) -> Result<Self, KotorImmersiveError> {
        let root_id = root_entry_id.into();
        let root = nodes
            .get(&root_id)
            .ok_or_else(|| KotorImmersiveError::UnknownDlgEntry(root_id.clone()))?;
        let active_camera = Some(root.camera_cut.clone());
        Ok(Self {
            nodes,
            current_entry_id: Some(root_id),
            active_camera,
            elapsed_in_entry_secs: 0.0,
            entry_finished: false,
            vote_config,
            flags_set: BTreeSet::new(),
            alignment_total: 0,
            influence_total: 0,
            finished: false,
            votes: BTreeMap::new(),
            next_vote_order: 0,
        })
    }

    /// Returns the active [`DlgEntryNode`], or `None` if finished.
    #[must_use]
    pub fn current_entry(&self) -> Option<&DlgEntryNode> {
        self.current_entry_id
            .as_ref()
            .and_then(|id| self.nodes.get(id))
    }

    /// Updates camera FOV cleanly without `reone`'s inverted inequality guard bug.
    pub fn override_active_camera_fov(&mut self, fov_deg: f32) {
        if fov_deg.is_finite()
            && fov_deg > 1.0
            && let Some(cam) = self.active_camera.as_mut()
        {
            cam.fov_deg = fov_deg.clamp(20.0, 130.0);
        }
    }

    /// Returns replies on the current entry whose [`SkillCheckGate`] passes for `skill_ranks`.
    #[must_use]
    pub fn available_replies(
        &self,
        skill_ranks: &BTreeMap<KotorSkill, i32>,
    ) -> Vec<&DlgReplyOption> {
        let Some(entry) = self.current_entry() else {
            return Vec::new();
        };
        entry
            .replies
            .iter()
            .filter(|r| {
                r.skill_gate
                    .as_ref()
                    .is_none_or(|gate| gate.is_satisfied(skill_ranks))
            })
            .collect()
    }

    /// Advances playback time on the current dialogue line and flips `entry_finished` when elapsed.
    pub fn advance_time(&mut self, dt_secs: f32) {
        if self.finished {
            return;
        }
        let dt = dt_secs.max(0.0);
        self.elapsed_in_entry_secs += dt;
        if let Some(entry) = self.current_entry()
            && self.elapsed_in_entry_secs >= entry.duration_secs.max(0.0)
        {
            self.entry_finished = true;
        }
    }

    /// Skips the spoken line immediately if `skippable` is true.
    pub fn skip_current_entry(&mut self) -> bool {
        if let Some(entry) = self.current_entry()
            && entry.skippable
        {
            self.entry_finished = true;
            true
        } else {
            false
        }
    }

    /// Records a co-op player's reply vote on the current dialogue entry.
    pub fn cast_vote(
        &mut self,
        player_id: &str,
        reply_id: &str,
        skill_ranks: &BTreeMap<KotorSkill, i32>,
    ) -> Result<(), KotorImmersiveError> {
        if self.finished {
            return Err(KotorImmersiveError::DialogueFinished);
        }
        if !self.vote_config.participants.iter().any(|p| p == player_id) {
            return Err(KotorImmersiveError::UnknownVoteParticipant(
                player_id.to_string(),
            ));
        }
        let entry_id = self
            .current_entry_id
            .clone()
            .ok_or(KotorImmersiveError::DialogueFinished)?;
        let valid = self
            .available_replies(skill_ranks)
            .into_iter()
            .any(|r| r.id == reply_id);
        if !valid {
            return Err(KotorImmersiveError::UnavailableDlgReply(
                reply_id.to_string(),
                entry_id,
            ));
        }
        let order = self.next_vote_order;
        self.next_vote_order = self.next_vote_order.saturating_add(1);
        self.votes.insert(
            player_id.to_string(),
            CastVoteRecord {
                player_id: player_id.to_string(),
                reply_id: reply_id.to_string(),
                order,
            },
        );
        Ok(())
    }

    /// Returns `true` when every registered participant has cast a vote.
    #[must_use]
    pub fn all_voted(&self) -> bool {
        !self.vote_config.participants.is_empty()
            && self
                .vote_config
                .participants
                .iter()
                .all(|p| self.votes.contains_key(p))
    }

    /// Resolves the active vote when unanimous/complete, timed out, or `force == true`.
    pub fn resolve_votes(
        &mut self,
        force: bool,
    ) -> Result<Option<DialogueVoteTally>, KotorImmersiveError> {
        if self.finished {
            return Err(KotorImmersiveError::DialogueFinished);
        }
        let Some(entry) = self.current_entry().cloned() else {
            return Err(KotorImmersiveError::DialogueFinished);
        };

        if self.votes.is_empty() {
            return Ok(None);
        }
        let vote_window_elapsed = self.entry_finished
            && self.elapsed_in_entry_secs
                >= entry.duration_secs.max(0.0) + self.vote_config.vote_timeout_secs.max(0.0);

        if !force && !self.all_voted() && !vote_window_elapsed {
            return Ok(None);
        }

        let mut votes_by_reply: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut earliest_order: BTreeMap<String, u64> = BTreeMap::new();
        for rec in self.votes.values() {
            votes_by_reply
                .entry(rec.reply_id.clone())
                .or_default()
                .push(rec.player_id.clone());
            earliest_order
                .entry(rec.reply_id.clone())
                .and_modify(|ord| *ord = (*ord).min(rec.order))
                .or_insert(rec.order);
        }
        for voters in votes_by_reply.values_mut() {
            voters.sort();
        }

        let max_votes = votes_by_reply.values().map(Vec::len).max().unwrap_or(0);
        let mut tied: Vec<&DlgReplyOption> = entry
            .replies
            .iter()
            .filter(|r| {
                votes_by_reply
                    .get(&r.id)
                    .is_some_and(|v| v.len() == max_votes)
            })
            .collect();
        let was_tie_broken = tied.len() > 1;

        let winner: &DlgReplyOption = match self.vote_config.tie_break {
            CoopVoteTieBreak::LeaderWins => {
                let leader_pick = self.votes.get(&self.vote_config.leader_id);
                if let Some(leader_rec) = leader_pick
                    && let Some(found) = tied.iter().find(|r| r.id == leader_rec.reply_id)
                {
                    found
                } else {
                    tied[0]
                }
            }
            CoopVoteTieBreak::EarliestVoter => {
                tied.sort_by_key(|r| earliest_order.get(&r.id).copied().unwrap_or(u64::MAX));
                tied[0]
            }
            CoopVoteTieBreak::LowestReplyOrder => tied[0],
        };

        let winning_reply_id = winner.id.clone();
        let next_entry_id = winner.next_entry_id.clone();
        let alignment_shift = winner.alignment_shift;
        let influence_delta = winner.influence_delta;
        if let Some(flag) = &winner.set_flag {
            self.flags_set.insert(flag.clone());
        }
        self.alignment_total += alignment_shift;
        self.influence_total += influence_delta;
        self.votes.clear();
        self.elapsed_in_entry_secs = 0.0;
        self.entry_finished = false;

        match &next_entry_id {
            Some(next_id) => {
                let next_node = self
                    .nodes
                    .get(next_id)
                    .ok_or_else(|| KotorImmersiveError::UnknownDlgEntry(next_id.clone()))?;
                self.active_camera = Some(next_node.camera_cut.clone());
                self.current_entry_id = Some(next_id.clone());
            }
            None => {
                self.current_entry_id = None;
                self.active_camera = None;
                self.finished = true;
            }
        }

        Ok(Some(DialogueVoteTally {
            winning_reply_id,
            votes_by_reply,
            was_tie_broken,
            next_entry_id,
            alignment_shift,
            influence_delta,
        }))
    }
}

// ============================================================================
// 3. D20CombatRoundQueue (3s Round Queue + Crits + Saves + Pause Toggle)
// ============================================================================

/// Default Odyssey combat round length (`3.0` seconds).
pub const DEFAULT_COMBAT_ROUND_SECS: f32 = 3.0;
/// Default maximum queued actions per actor (`4`, matching KOTOR HUD queue slots).
pub const DEFAULT_MAX_COMBAT_QUEUE: usize = 4;

/// d20 saving throw categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SaveKind {
    Fortitude,
    Reflex,
    Will,
}

/// Saving throw bonus triplet for a combatant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavingThrowBonuses {
    pub fortitude: i32,
    pub reflex: i32,
    pub will: i32,
}

impl SavingThrowBonuses {
    #[must_use]
    pub const fn bonus_for(self, kind: SaveKind) -> i32 {
        match kind {
            SaveKind::Fortitude => self.fortitude,
            SaveKind::Reflex => self.reflex,
            SaveKind::Will => self.will,
        }
    }
}

/// Combatant stat sheet used by [`D20CombatRoundQueue`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct D20CombatantStats {
    pub id: String,
    pub hp: i32,
    pub max_hp: i32,
    pub defense_ac: i32,
    pub attack_bonus: i32,
    /// Minimum natural d20 roll triggering a critical threat (e.g. `19` -> `19..=20`, `20` -> `20..=20`).
    pub crit_threat_min: u8,
    pub crit_multiplier: u8,
    pub damage_dice_count: u8,
    pub damage_die_sides: u8,
    pub damage_bonus: i32,
    pub saves: SavingThrowBonuses,
}

impl D20CombatantStats {
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.hp > 0
    }
}

/// Action queued onto a combatant's 3-second combat round queue.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QueuedCombatActionKind {
    BasicAttack {
        target_id: String,
    },
    SpecialFeat {
        target_id: String,
        bonus_attack: i32,
        bonus_damage: i32,
        threat_shift: u8,
    },
    ForceOrTechPower {
        target_id: String,
        save_kind: SaveKind,
        save_dc: i32,
        base_damage: i32,
        half_on_save: bool,
    },
    DefensiveHeal {
        amount: i32,
    },
}

/// Queued action entry bound to an actor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedCombatAction {
    pub actor_id: String,
    pub kind: QueuedCombatActionKind,
    pub is_user_action: bool,
}

/// Resolution result for a d20 attack roll.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum D20AttackOutcome {
    AutoMissNat1,
    Miss,
    Hit,
    AutoHitNat20,
    CriticalHit,
}

impl D20AttackOutcome {
    #[must_use]
    pub const fn is_hit(self) -> bool {
        matches!(self, Self::Hit | Self::AutoHitNat20 | Self::CriticalHit)
    }
}

/// Telemetry record emitted for each resolved attack inside a combat round.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttackResolutionRecord {
    pub round_index: u32,
    pub actor_id: String,
    pub target_id: String,
    pub d20_roll: u8,
    pub attack_total: i32,
    pub target_ac: i32,
    pub crit_confirm_roll: Option<u8>,
    pub outcome: D20AttackOutcome,
    pub damage_dealt: i32,
}

/// Telemetry record emitted for each Fortitude / Reflex / Will saving throw.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavingThrowRecord {
    pub round_index: u32,
    pub target_id: String,
    pub save_kind: SaveKind,
    pub d20_roll: u8,
    pub save_total: i32,
    pub dc: i32,
    pub succeeded: bool,
    pub damage_dealt: i32,
}

/// Summary produced by [`D20CombatRoundQueue::tick`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct D20RoundTickReport {
    pub paused: bool,
    pub rounds_executed: u32,
    pub attacks: Vec<AttackResolutionRecord>,
    pub saving_throws: Vec<SavingThrowRecord>,
    pub heals_applied: Vec<(String, i32)>,
}

/// Real-Time with Pause (RTwP) 3-second d20 combat round action queue.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct D20CombatRoundQueue {
    pub round_duration_secs: f32,
    pub round_elapsed_secs: f32,
    pub round_index: u32,
    pub paused: bool,
    pub max_queue_per_actor: usize,
    pub combatants: BTreeMap<String, D20CombatantStats>,
    pub action_queues: BTreeMap<String, VecDeque<QueuedCombatAction>>,
    rng: DeterministicRng,
}

impl D20CombatRoundQueue {
    /// Creates an unpaused d20 combat round queue with `3.0s` round duration and deterministic seed.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            round_duration_secs: DEFAULT_COMBAT_ROUND_SECS,
            round_elapsed_secs: 0.0,
            round_index: 0,
            paused: false,
            max_queue_per_actor: DEFAULT_MAX_COMBAT_QUEUE,
            combatants: BTreeMap::new(),
            action_queues: BTreeMap::new(),
            rng: DeterministicRng::new(seed),
        }
    }

    /// Toggles real-time tactical pause (`true` = paused, `false` = running) and returns new state.
    pub fn toggle_pause(&mut self) -> bool {
        self.paused = !self.paused;
        self.paused
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Registers or replaces a combatant stat sheet.
    pub fn register_combatant(&mut self, stats: D20CombatantStats) {
        let id = stats.id.clone();
        self.combatants.insert(id.clone(), stats);
        self.action_queues.entry(id).or_default();
    }

    /// Enqueues a combat action for `action.actor_id` (allowed even while tactically paused).
    pub fn enqueue_action(
        &mut self,
        action: QueuedCombatAction,
    ) -> Result<(), KotorImmersiveError> {
        if !self.combatants.contains_key(&action.actor_id) {
            return Err(KotorImmersiveError::UnknownCombatant(action.actor_id));
        }
        let max_len = self.max_queue_per_actor.max(1);
        let queue = self
            .action_queues
            .entry(action.actor_id.clone())
            .or_default();
        if queue.len() >= max_len {
            return Err(KotorImmersiveError::CombatQueueFull(
                action.actor_id,
                max_len,
            ));
        }
        queue.push_back(action);
        Ok(())
    }

    pub fn clear_actor_queue(&mut self, actor_id: &str) {
        if let Some(q) = self.action_queues.get_mut(actor_id) {
            q.clear();
        }
    }

    #[must_use]
    pub fn queued_actions(&self, actor_id: &str) -> Option<&VecDeque<QueuedCombatAction>> {
        self.action_queues.get(actor_id)
    }

    /// Evaluates a d20 attack roll (`d20 + attack_bonus vs defense_ac`) with critical threat range
    /// (`19..=20` by default) and confirmation roll, applying damage to `target_id`.
    pub fn resolve_attack_roll(
        &mut self,
        attacker_id: &str,
        target_id: &str,
        bonus_attack: i32,
        bonus_damage: i32,
        threat_shift: u8,
    ) -> Result<AttackResolutionRecord, KotorImmersiveError> {
        let attacker = self
            .combatants
            .get(attacker_id)
            .cloned()
            .ok_or_else(|| KotorImmersiveError::UnknownCombatant(attacker_id.to_string()))?;
        let target = self
            .combatants
            .get(target_id)
            .cloned()
            .ok_or_else(|| KotorImmersiveError::UnknownCombatant(target_id.to_string()))?;

        let d20 = self.rng.next_range_u32(1, 20) as u8;
        let total_bonus = attacker.attack_bonus.saturating_add(bonus_attack);
        let attack_total = i32::from(d20).saturating_add(total_bonus);
        let target_ac = target.defense_ac;

        let mut outcome = if d20 == 1 {
            D20AttackOutcome::AutoMissNat1
        } else if d20 == 20 {
            D20AttackOutcome::AutoHitNat20
        } else if attack_total >= target_ac {
            D20AttackOutcome::Hit
        } else {
            D20AttackOutcome::Miss
        };

        let threat_floor = attacker
            .crit_threat_min
            .clamp(1, 20)
            .saturating_sub(threat_shift)
            .max(2);
        let mut crit_confirm_roll = None;
        if outcome.is_hit() && d20 >= threat_floor {
            let confirm = self.rng.next_range_u32(1, 20) as u8;
            crit_confirm_roll = Some(confirm);
            if confirm == 20 || (confirm > 1 && i32::from(confirm) + total_bonus >= target_ac) {
                outcome = D20AttackOutcome::CriticalHit;
            }
        }

        let damage_dealt = if outcome.is_hit() {
            let dice_count = attacker.damage_dice_count.max(1);
            let die_sides = u32::from(attacker.damage_die_sides.max(1));
            let mut base_dmg = attacker.damage_bonus.saturating_add(bonus_damage);
            for _ in 0..dice_count {
                base_dmg = base_dmg.saturating_add(self.rng.next_range_u32(1, die_sides) as i32);
            }
            let mult = if outcome == D20AttackOutcome::CriticalHit {
                i32::from(attacker.crit_multiplier.max(2))
            } else {
                1
            };
            let final_dmg = base_dmg.max(1).saturating_mul(mult);
            if let Some(target_mut) = self.combatants.get_mut(target_id) {
                target_mut.hp = target_mut.hp.saturating_sub(final_dmg).max(0);
            }
            final_dmg
        } else {
            0
        };

        Ok(AttackResolutionRecord {
            round_index: self.round_index,
            actor_id: attacker_id.to_string(),
            target_id: target_id.to_string(),
            d20_roll: d20,
            attack_total,
            target_ac,
            crit_confirm_roll,
            outcome,
            damage_dealt,
        })
    }

    /// Evaluates a `Fortitude`, `Reflex`, or `Will` saving throw (`d20 + save_bonus >= dc`).
    pub fn resolve_saving_throw(
        &mut self,
        target_id: &str,
        save_kind: SaveKind,
        dc: i32,
        base_damage: i32,
        half_on_save: bool,
    ) -> Result<SavingThrowRecord, KotorImmersiveError> {
        let target = self
            .combatants
            .get(target_id)
            .cloned()
            .ok_or_else(|| KotorImmersiveError::UnknownCombatant(target_id.to_string()))?;

        let d20 = self.rng.next_range_u32(1, 20) as u8;
        let bonus = target.saves.bonus_for(save_kind);
        let save_total = i32::from(d20).saturating_add(bonus);
        let succeeded = d20 == 20 || (d20 > 1 && save_total >= dc);

        let damage = if base_damage <= 0 {
            0
        } else if succeeded {
            if half_on_save { base_damage / 2 } else { 0 }
        } else {
            base_damage
        };

        if damage > 0
            && let Some(target_mut) = self.combatants.get_mut(target_id)
        {
            target_mut.hp = target_mut.hp.saturating_sub(damage).max(0);
        }

        Ok(SavingThrowRecord {
            round_index: self.round_index,
            target_id: target_id.to_string(),
            save_kind,
            d20_roll: d20,
            save_total,
            dc,
            succeeded,
            damage_dealt: damage,
        })
    }

    /// Advances the 3-second combat round timer when unpaused, executing one queued action per
    /// living combatant whenever a round completes.
    pub fn tick(&mut self, dt_secs: f32) -> D20RoundTickReport {
        if self.paused {
            return D20RoundTickReport {
                paused: true,
                ..D20RoundTickReport::default()
            };
        }

        let mut report = D20RoundTickReport::default();
        let round_dur = self.round_duration_secs.max(0.05);
        self.round_elapsed_secs += dt_secs.max(0.0);

        while self.round_elapsed_secs >= round_dur {
            self.round_elapsed_secs -= round_dur;
            self.round_index = self.round_index.saturating_add(1);
            report.rounds_executed = report.rounds_executed.saturating_add(1);

            let actor_ids: Vec<String> = self.combatants.keys().cloned().collect();
            for actor_id in actor_ids {
                if !self
                    .combatants
                    .get(&actor_id)
                    .is_some_and(D20CombatantStats::is_alive)
                {
                    continue;
                }
                let Some(action) = self
                    .action_queues
                    .get_mut(&actor_id)
                    .and_then(VecDeque::pop_front)
                else {
                    continue;
                };

                match action.kind {
                    QueuedCombatActionKind::BasicAttack { target_id } => {
                        if self
                            .combatants
                            .get(&target_id)
                            .is_some_and(D20CombatantStats::is_alive)
                            && let Ok(rec) =
                                self.resolve_attack_roll(&actor_id, &target_id, 0, 0, 0)
                        {
                            report.attacks.push(rec);
                        }
                    }
                    QueuedCombatActionKind::SpecialFeat {
                        target_id,
                        bonus_attack,
                        bonus_damage,
                        threat_shift,
                    } => {
                        if self
                            .combatants
                            .get(&target_id)
                            .is_some_and(D20CombatantStats::is_alive)
                            && let Ok(rec) = self.resolve_attack_roll(
                                &actor_id,
                                &target_id,
                                bonus_attack,
                                bonus_damage,
                                threat_shift,
                            )
                        {
                            report.attacks.push(rec);
                        }
                    }
                    QueuedCombatActionKind::ForceOrTechPower {
                        target_id,
                        save_kind,
                        save_dc,
                        base_damage,
                        half_on_save,
                    } => {
                        if self
                            .combatants
                            .get(&target_id)
                            .is_some_and(D20CombatantStats::is_alive)
                            && let Ok(rec) = self.resolve_saving_throw(
                                &target_id,
                                save_kind,
                                save_dc,
                                base_damage,
                                half_on_save,
                            )
                        {
                            report.saving_throws.push(rec);
                        }
                    }
                    QueuedCombatActionKind::DefensiveHeal { amount } => {
                        if amount > 0
                            && let Some(actor_mut) = self.combatants.get_mut(&actor_id)
                        {
                            let before = actor_mut.hp;
                            actor_mut.hp =
                                actor_mut.hp.saturating_add(amount).min(actor_mut.max_hp);
                            report.heals_applied.push((actor_id, actor_mut.hp - before));
                        }
                    }
                }
            }
        }

        report
    }
}

// ============================================================================
// 4. Deus Ex Immersive-Sim IceHackingGrid
// ============================================================================

/// Node specialization inside a tactical ICE network intrusion graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum IceNodeKind {
    OriginIoPort,
    Relay,
    Datastore,
    TurretControl,
    SecurityCameraHub,
    FirewallSource,
    ApiRegistry,
}

impl IceNodeKind {
    /// Returns `true` for high-value objective nodes (`Datastore`, `TurretControl`, `SecurityCameraHub`, `ApiRegistry`).
    #[must_use]
    pub const fn is_objective(self) -> bool {
        matches!(
            self,
            Self::Datastore | Self::TurretControl | Self::SecurityCameraHub | Self::ApiRegistry
        )
    }
}

/// Capture state of a node inside [`IceHackingGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IceNodeStatus {
    #[default]
    Unexplored,
    Captured,
    FirewallFortified,
    LockedOut,
}

/// Node in an [`IceHackingGrid`] graph.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IceNode {
    pub id: String,
    pub kind: IceNodeKind,
    pub rating: u8,
    pub capture_progress: f32,
    pub status: IceNodeStatus,
    pub trace_trigger_chance_pct: u8,
    #[serde(default)]
    pub neighbors: Vec<String>,
}

impl IceNode {
    /// Creates an unexplored ICE node with security `rating` (`1..=5`) and graph `neighbors`.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        kind: IceNodeKind,
        rating: u8,
        trace_trigger_chance_pct: u8,
        neighbors: Vec<String>,
    ) -> Self {
        Self {
            id: id.into(),
            kind,
            rating: rating.clamp(1, 5),
            capture_progress: 0.0,
            status: IceNodeStatus::Unexplored,
            trace_trigger_chance_pct: trace_trigger_chance_pct.min(100),
            neighbors,
        }
    }
}

/// Overall outcome of an [`IceHackingGrid`] intrusion attempt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IceOutcome {
    #[default]
    InProgress,
    Success,
    DetectedLockout,
}

/// Result returned by [`IceHackingGrid::probe_capture`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IceProbeStep {
    pub node_id: String,
    pub capture_progress: f32,
    pub captured_now: bool,
    pub trace_triggered_now: bool,
    pub outcome: IceOutcome,
}

/// Node-graph ICE terminal intrusion puzzle: capture `Datastore` / `TurretControl` nodes
/// before the firewall trace reaches the origin I/O port.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IceHackingGrid {
    pub nodes: BTreeMap<String, IceNode>,
    pub origin_id: String,
    pub firewall_id: Option<String>,
    pub trace_active: bool,
    pub trace_progress: f32,
    pub trace_speed_per_sec: f32,
    /// `0` Untrained .. `3` Master (speeds up capture and reduces trace trigger chance).
    pub computer_skill_level: u8,
    pub outcome: IceOutcome,
    pub captured_objectives: Vec<String>,
    rng: DeterministicRng,
}

impl IceHackingGrid {
    /// Builds an [`IceHackingGrid`] rooted at `origin_id` (automatically captured).
    pub fn new(
        origin_id: impl Into<String>,
        mut nodes: BTreeMap<String, IceNode>,
        computer_skill_level: u8,
        trace_speed_per_sec: f32,
        seed: u64,
    ) -> Result<Self, KotorImmersiveError> {
        let origin_id = origin_id.into();
        let origin = nodes
            .get_mut(&origin_id)
            .ok_or_else(|| KotorImmersiveError::MissingIceOrigin(origin_id.clone()))?;
        origin.status = IceNodeStatus::Captured;
        origin.capture_progress = 1.0;

        let firewall_id = nodes
            .values()
            .find(|n| n.kind == IceNodeKind::FirewallSource)
            .map(|n| n.id.clone());

        Ok(Self {
            nodes,
            origin_id,
            firewall_id,
            trace_active: false,
            trace_progress: 0.0,
            trace_speed_per_sec: trace_speed_per_sec.max(0.01),
            computer_skill_level: computer_skill_level.min(3),
            outcome: IceOutcome::InProgress,
            captured_objectives: Vec::new(),
            rng: DeterministicRng::new(seed),
        })
    }

    /// Returns `true` if `node_id` is adjacent to at least one captured node.
    #[must_use]
    pub fn can_probe_node(&self, node_id: &str) -> bool {
        if self.outcome != IceOutcome::InProgress {
            return false;
        }
        let Some(target) = self.nodes.get(node_id) else {
            return false;
        };
        if target.status == IceNodeStatus::Captured || target.status == IceNodeStatus::LockedOut {
            return false;
        }
        self.nodes.values().any(|n| {
            n.status == IceNodeStatus::Captured
                && (n.neighbors.iter().any(|nb| nb == node_id)
                    || target.neighbors.iter().any(|nb| nb == &n.id))
        })
    }

    /// Advances node capture on `node_id` for `dt_secs` seconds.
    pub fn probe_capture(
        &mut self,
        node_id: &str,
        dt_secs: f32,
    ) -> Result<IceProbeStep, KotorImmersiveError> {
        if self.outcome != IceOutcome::InProgress {
            return Err(KotorImmersiveError::IceAlreadyEnded(self.outcome));
        }
        if !self.nodes.contains_key(node_id) {
            return Err(KotorImmersiveError::UnknownIceNode(node_id.to_string()));
        }
        if !self.can_probe_node(node_id) {
            return Err(KotorImmersiveError::IceNodeUnreachable(node_id.to_string()));
        }

        let (rating, trigger_chance, was_zero_prog) = {
            let node = &self.nodes[node_id];
            (
                node.rating,
                node.trace_trigger_chance_pct,
                node.capture_progress <= 0.0,
            )
        };

        // Computer skill bonus speeds capture and reduces detection trigger odds.
        let skill_speed = 1.0 + 0.35 * f32::from(self.computer_skill_level);
        let node_resistance = f32::from(rating.max(1)) * 1.25;
        let prog_delta = (dt_secs.max(0.0) * skill_speed) / node_resistance;

        let mut trace_triggered_now = false;
        if was_zero_prog && !self.trace_active && trigger_chance > 0 {
            let reduced_pct =
                trigger_chance.saturating_sub(self.computer_skill_level.saturating_mul(12));
            let roll = self.rng.next_range_u32(1, 100) as u8;
            if roll <= reduced_pct {
                self.trace_active = true;
                trace_triggered_now = true;
            }
        }

        let mut captured_now = false;
        let final_progress;
        let is_objective;
        {
            let node = self
                .nodes
                .get_mut(node_id)
                .ok_or_else(|| KotorImmersiveError::UnknownIceNode(node_id.to_string()))?;
            let mult = if node.status == IceNodeStatus::FirewallFortified {
                0.5
            } else {
                1.0
            };
            node.capture_progress = (node.capture_progress + prog_delta * mult).min(1.0);
            final_progress = node.capture_progress;
            is_objective = node.kind.is_objective();
            if node.capture_progress >= 1.0 - 1e-6 {
                node.capture_progress = 1.0;
                node.status = IceNodeStatus::Captured;
                captured_now = true;
            }
        }

        if captured_now && is_objective && !self.captured_objectives.iter().any(|id| id == node_id)
        {
            self.captured_objectives.push(node_id.to_string());
        }

        // Check victory: all Datastore / TurretControl / objective nodes captured.
        let all_objectives_captured = self
            .nodes
            .values()
            .filter(|n| n.kind.is_objective())
            .all(|n| n.status == IceNodeStatus::Captured);
        if all_objectives_captured {
            self.outcome = IceOutcome::Success;
        }

        Ok(IceProbeStep {
            node_id: node_id.to_string(),
            capture_progress: final_progress,
            captured_now,
            trace_triggered_now,
            outcome: self.outcome,
        })
    }

    /// Fortifies a captured node to slow firewall trace propagation along paths through it.
    pub fn fortify_node(&mut self, node_id: &str) -> Result<(), KotorImmersiveError> {
        let node = self
            .nodes
            .get_mut(node_id)
            .ok_or_else(|| KotorImmersiveError::UnknownIceNode(node_id.to_string()))?;
        if node.status != IceNodeStatus::Captured || node_id == self.origin_id {
            return Err(KotorImmersiveError::IceNodeUnreachable(node_id.to_string()));
        }
        node.status = IceNodeStatus::FirewallFortified;
        Ok(())
    }

    /// Shortest hop-weighted distance from `firewall_id` to `origin_id` (fortified nodes double hop cost).
    #[must_use]
    pub fn firewall_trace_path_cost(&self) -> f32 {
        let Some(start) = &self.firewall_id else {
            return 3.0;
        };
        let mut best: BTreeMap<String, f32> = BTreeMap::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        best.insert(start.clone(), 0.0);
        queue.push_back(start.clone());

        while let Some(cur) = queue.pop_front() {
            let cur_cost = best[&cur];
            let Some(node) = self.nodes.get(&cur) else {
                continue;
            };
            let mut adj = node.neighbors.clone();
            for other in self.nodes.values() {
                if other.neighbors.iter().any(|n| n == &cur) && !adj.contains(&other.id) {
                    adj.push(other.id.clone());
                }
            }
            for nb in adj {
                let step_cost = match self.nodes.get(&nb).map(|n| n.status) {
                    Some(IceNodeStatus::FirewallFortified) => 2.0,
                    _ => 1.0,
                };
                let next_cost = cur_cost + step_cost;
                if best.get(&nb).is_none_or(|&prev| next_cost < prev) {
                    best.insert(nb.clone(), next_cost);
                    queue.push_back(nb);
                }
            }
        }

        best.get(&self.origin_id).copied().unwrap_or(3.0).max(1.0)
    }

    /// Advances the active firewall trace toward `origin_id`, locking out on `trace_progress >= 1.0`.
    pub fn tick_trace(&mut self, dt_secs: f32) -> IceOutcome {
        if self.outcome != IceOutcome::InProgress || !self.trace_active {
            return self.outcome;
        }
        let path_cost = self.firewall_trace_path_cost();
        let rate = self.trace_speed_per_sec / path_cost;
        self.trace_progress = (self.trace_progress + rate * dt_secs.max(0.0)).min(1.0);
        if self.trace_progress >= 1.0 - 1e-6 {
            self.trace_progress = 1.0;
            self.outcome = IceOutcome::DetectedLockout;
            if let Some(origin) = self.nodes.get_mut(&self.origin_id) {
                origin.status = IceNodeStatus::LockedOut;
            }
        }
        self.outcome
    }
}

// ============================================================================
// 5. Deus Ex BioAugmentationBank (Bio-Electric Cell Energy Drain)
// ============================================================================

/// Augmentation body installation locations (mirroring `imsim-core::augs::LOC_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AugBodySlot {
    Cranial,
    Eyes,
    Torso,
    Arms,
    Legs,
    Subdermal,
}

/// Cybernetic augmentation canister archetypes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AugmentationKind {
    Cloak,
    BallisticProtection,
    MicrofibralMuscle,
    SpyDrone,
    PowerRecirculator,
    SpeedEnhancement,
    Regeneration,
    Targeting,
    Custom(String),
}

/// Installed augmentation canister slot inside [`BioAugmentationBank`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AugCanisterSlot {
    pub kind: AugmentationKind,
    pub body_slot: AugBodySlot,
    /// Tech level (`1..=max_level`, standard `1..=4`).
    pub level: u8,
    pub max_level: u8,
    pub active: bool,
    /// Bio-electric energy units consumed per minute while active.
    pub energy_rate_per_min: f32,
    pub effect_values: [f32; 4],
}

impl AugCanisterSlot {
    /// Creates a standard 4-level augmentation canister preset for `kind`.
    #[must_use]
    pub fn preset(kind: AugmentationKind) -> Self {
        match kind {
            AugmentationKind::Cloak => Self {
                kind,
                body_slot: AugBodySlot::Subdermal,
                level: 1,
                max_level: 4,
                active: false,
                energy_rate_per_min: 300.0,
                effect_values: [1.0, 0.75, 0.5, 0.25],
            },
            AugmentationKind::BallisticProtection => Self {
                kind,
                body_slot: AugBodySlot::Subdermal,
                level: 1,
                max_level: 4,
                active: false,
                energy_rate_per_min: 60.0,
                effect_values: [0.8, 0.65, 0.5, 0.35],
            },
            AugmentationKind::MicrofibralMuscle => Self {
                kind,
                body_slot: AugBodySlot::Arms,
                level: 1,
                max_level: 4,
                active: false,
                energy_rate_per_min: 20.0,
                effect_values: [1.25, 1.5, 1.75, 2.0],
            },
            AugmentationKind::SpyDrone => Self {
                kind,
                body_slot: AugBodySlot::Cranial,
                level: 1,
                max_level: 4,
                active: false,
                energy_rate_per_min: 150.0,
                effect_values: [1.0, 1.5, 2.0, 3.0],
            },
            AugmentationKind::PowerRecirculator => Self {
                kind,
                body_slot: AugBodySlot::Torso,
                level: 1,
                max_level: 4,
                active: false,
                energy_rate_per_min: 10.0,
                effect_values: [0.9, 0.8, 0.6, 0.4],
            },
            AugmentationKind::SpeedEnhancement => Self {
                kind,
                body_slot: AugBodySlot::Legs,
                level: 1,
                max_level: 4,
                active: false,
                energy_rate_per_min: 40.0,
                effect_values: [1.2, 1.4, 1.6, 1.8],
            },
            AugmentationKind::Regeneration => Self {
                kind,
                body_slot: AugBodySlot::Torso,
                level: 1,
                max_level: 4,
                active: false,
                energy_rate_per_min: 120.0,
                effect_values: [5.0, 10.0, 15.0, 25.0],
            },
            AugmentationKind::Targeting => Self {
                kind,
                body_slot: AugBodySlot::Eyes,
                level: 1,
                max_level: 4,
                active: false,
                energy_rate_per_min: 40.0,
                effect_values: [0.85, 0.7, 0.55, 0.4],
            },
            AugmentationKind::Custom(name) => Self {
                kind: AugmentationKind::Custom(name),
                body_slot: AugBodySlot::Torso,
                level: 1,
                max_level: 4,
                active: false,
                energy_rate_per_min: 60.0,
                effect_values: [1.0, 1.25, 1.5, 2.0],
            },
        }
    }

    /// Active effect value at the current tech level.
    #[must_use]
    pub fn current_value(&self) -> f32 {
        let idx = usize::from(self.level.saturating_sub(1)).min(3);
        self.effect_values[idx]
    }
}

/// Telemetry emitted by [`BioAugmentationBank::tick`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BioEnergyTickReport {
    pub energy_drained: f32,
    pub remaining_energy: f32,
    pub energy_depleted: bool,
    pub deactivated: Vec<AugmentationKind>,
}

/// *Deus Ex*-style bio-electric augmentation bank managing slot caps, canister upgrades,
/// Power Recirculator efficiency scaling, and energy drain across active canisters.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BioAugmentationBank {
    pub bio_energy: f32,
    pub max_bio_energy: f32,
    pub slot_limits: BTreeMap<AugBodySlot, usize>,
    pub installed: Vec<AugCanisterSlot>,
}

impl Default for BioAugmentationBank {
    fn default() -> Self {
        Self::with_deus_ex_defaults()
    }
}

impl BioAugmentationBank {
    /// Creates a bank with standard Deus Ex body slot limits (`100.0` max bio-electric energy).
    #[must_use]
    pub fn with_deus_ex_defaults() -> Self {
        let mut slot_limits = BTreeMap::new();
        slot_limits.insert(AugBodySlot::Cranial, 1);
        slot_limits.insert(AugBodySlot::Eyes, 1);
        slot_limits.insert(AugBodySlot::Torso, 3);
        slot_limits.insert(AugBodySlot::Arms, 1);
        slot_limits.insert(AugBodySlot::Legs, 1);
        slot_limits.insert(AugBodySlot::Subdermal, 2);
        Self {
            bio_energy: 100.0,
            max_bio_energy: 100.0,
            slot_limits,
            installed: Vec::new(),
        }
    }

    /// Installs a canister into its [`AugBodySlot`], or upgrades an already-installed matching kind.
    pub fn install_canister(&mut self, slot: AugCanisterSlot) -> Result<bool, KotorImmersiveError> {
        if let Some(existing) = self.installed.iter_mut().find(|a| a.kind == slot.kind) {
            if existing.level >= existing.max_level {
                return Ok(false);
            }
            existing.level = existing.level.saturating_add(1).min(existing.max_level);
            existing.active = false;
            return Ok(true);
        }

        let limit = self.slot_limits.get(&slot.body_slot).copied().unwrap_or(1);
        let used = self
            .installed
            .iter()
            .filter(|a| a.body_slot == slot.body_slot)
            .count();
        if used >= limit {
            return Err(KotorImmersiveError::AugSlotFull {
                slot: slot.body_slot,
                limit,
            });
        }
        self.installed.push(slot);
        Ok(true)
    }

    /// Activates or deactivates an installed canister. Cannot activate when `bio_energy <= 0.0`.
    pub fn set_active(
        &mut self,
        kind: &AugmentationKind,
        active: bool,
    ) -> Result<bool, KotorImmersiveError> {
        let can_power = self.bio_energy > 0.0;
        let aug = self
            .installed
            .iter_mut()
            .find(|a| &a.kind == kind)
            .ok_or_else(|| KotorImmersiveError::AugNotInstalled(kind.clone()))?;
        if active && !can_power {
            return Ok(false);
        }
        aug.active = active;
        Ok(aug.active)
    }

    /// Instantaneous bio-electric energy drain per second across all active canisters.
    #[must_use]
    pub fn active_drain_per_sec(&self) -> f32 {
        let mut base_per_sec = 0.0_f32;
        let mut recirculator_mult = 1.0_f32;
        for aug in &self.installed {
            if !aug.active {
                continue;
            }
            base_per_sec += aug.energy_rate_per_min.max(0.0) / 60.0;
            if aug.kind == AugmentationKind::PowerRecirculator {
                recirculator_mult = aug.current_value().clamp(0.1, 1.0);
            }
        }
        base_per_sec * recirculator_mult
    }

    /// Returns the active effect multiplier/value for `kind`, or `None` when missing/inactive.
    #[must_use]
    pub fn active_effect_value(&self, kind: &AugmentationKind) -> Option<f32> {
        self.installed
            .iter()
            .find(|a| &a.kind == kind && a.active)
            .map(AugCanisterSlot::current_value)
    }

    /// Recharges bio-electric energy via a Bioelectric Cell (`amount`), clamped to `max_bio_energy`.
    pub fn recharge_cell(&mut self, amount: f32) -> f32 {
        if amount.is_finite() && amount > 0.0 {
            self.bio_energy = (self.bio_energy + amount).clamp(0.0, self.max_bio_energy);
        }
        self.bio_energy
    }

    /// Drains bio-electric energy over `dt_secs` and auto-deactivates all canisters on depletion.
    pub fn tick(&mut self, dt_secs: f32) -> BioEnergyTickReport {
        let dt = dt_secs.max(0.0);
        if self.bio_energy <= 0.0 || dt == 0.0 {
            return BioEnergyTickReport {
                energy_drained: 0.0,
                remaining_energy: self.bio_energy,
                energy_depleted: self.bio_energy <= 0.0,
                deactivated: Vec::new(),
            };
        }

        let drain = self.active_drain_per_sec() * dt;
        let actual_drain = drain.min(self.bio_energy);
        self.bio_energy = (self.bio_energy - drain).max(0.0);

        let mut deactivated = Vec::new();
        let energy_depleted = self.bio_energy <= 1e-6;
        if energy_depleted {
            self.bio_energy = 0.0;
            for aug in &mut self.installed {
                if aug.active {
                    aug.active = false;
                    deactivated.push(aug.kind.clone());
                }
            }
        }

        BioEnergyTickReport {
            energy_drained: actual_drain,
            remaining_energy: self.bio_energy,
            energy_depleted,
            deactivated,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twoda_table_parses_tsv_handles_deleted_sentinel_and_typed_lookups() {
        let tsv = "\
2DA V2.0
\tlabel\tcritthreat\tdamage_mult\thex_flags\tis_force
0\tlongsword\t2\t1.5\t0x1A\t0
1\tsaber\t2\t2.0\t0xFF\t1
2\tblaster\t****\t1.0\t****\tfalse
";
        let mut table = TwoDaTable::from_tsv("baseitems", tsv).unwrap();
        assert_eq!(table.row_count(), 3);
        assert_eq!(table.column_count(), 5);
        assert_eq!(table.get_str(0, "label"), Some("longsword"));
        assert_eq!(table.get_int(1, "critthreat"), Some(2));
        assert_eq!(table.get_float(0, "damage_mult"), Some(1.5));
        assert_eq!(table.get_hex_u32(1, "hex_flags"), Some(0xFF));
        assert_eq!(table.get_bool(1, "is_force"), Some(true));
        assert_eq!(table.get_bool(2, "is_force"), Some(false));
        assert_eq!(table.get_str(2, "critthreat"), None);
        assert_eq!(table.get_hex_u32(2, "hex_flags"), None);
        assert_eq!(table.find_row("label", "saber"), Some(1));
        assert_eq!(
            table.find_row_by_values(&[("label", "longsword"), ("critthreat", "2")]),
            Some(0)
        );

        table.set_cell(2, "critthreat", "1").unwrap();
        assert_eq!(table.get_int(2, "critthreat"), Some(1));
    }

    #[test]
    fn cinematic_dlg_session_camera_skill_gates_and_coop_voting_tie_break() {
        let mut nodes = BTreeMap::new();
        nodes.insert(
            "entry_0".into(),
            DlgEntryNode {
                id: "entry_0".into(),
                speaker_tag: "officer".into(),
                listener_tag: "pc".into(),
                text: "Restricted hangar. State your clearance.".into(),
                camera_cut: CameraCutSpec {
                    preset: CameraShotPreset::SpeakerOverShoulder,
                    fov_deg: 50.0,
                    ..CameraCutSpec::default()
                },
                duration_secs: 2.0,
                skippable: true,
                replies: vec![
                    DlgReplyOption {
                        id: "r_persuade".into(),
                        text: "You do not need to see my papers.".into(),
                        next_entry_id: Some("entry_pass".into()),
                        skill_gate: Some(SkillCheckGate {
                            skill: KotorSkill::Persuade,
                            min_rank: 6,
                            show_tag_prefix: true,
                        }),
                        alignment_shift: 2,
                        influence_delta: 5,
                        set_flag: Some("hangar_bypassed".into()),
                    },
                    DlgReplyOption {
                        id: "r_comp".into(),
                        text: "Override clearance via datapad.".into(),
                        next_entry_id: Some("entry_pass".into()),
                        skill_gate: Some(SkillCheckGate {
                            skill: KotorSkill::ComputerUse,
                            min_rank: 4,
                            show_tag_prefix: true,
                        }),
                        alignment_shift: 0,
                        influence_delta: 0,
                        set_flag: None,
                    },
                    DlgReplyOption {
                        id: "r_attack".into(),
                        text: "Step aside or fall.".into(),
                        next_entry_id: None,
                        skill_gate: None,
                        alignment_shift: -5,
                        influence_delta: -2,
                        set_flag: None,
                    },
                ],
            },
        );
        nodes.insert(
            "entry_pass".into(),
            DlgEntryNode {
                id: "entry_pass".into(),
                speaker_tag: "officer".into(),
                listener_tag: "pc".into(),
                text: "Proceed to bay four.".into(),
                camera_cut: CameraCutSpec {
                    preset: CameraShotPreset::TwoShotBoth,
                    fov_deg: 62.0,
                    ..CameraCutSpec::default()
                },
                duration_secs: 1.5,
                skippable: true,
                replies: vec![],
            },
        );

        let vote_cfg = CoopDialogueVoteConfig {
            participants: vec!["host".into(), "guest_1".into()],
            leader_id: "host".into(),
            tie_break: CoopVoteTieBreak::LeaderWins,
            vote_timeout_secs: 10.0,
        };
        let mut session = CinematicDlgSession::new("entry_0", nodes, vote_cfg).unwrap();
        session.override_active_camera_fov(48.0);
        assert_eq!(session.active_camera.as_ref().unwrap().fov_deg, 48.0);

        let mut low_skills = BTreeMap::new();
        low_skills.insert(KotorSkill::Persuade, 3);
        low_skills.insert(KotorSkill::ComputerUse, 4);
        let avail_low = session.available_replies(&low_skills);
        assert_eq!(avail_low.len(), 2); // r_comp + r_attack; r_persuade gated!
        assert_eq!(
            avail_low[0].display_label(),
            "[Computer Use] Override clearance via datapad."
        );
        assert!(matches!(
            session.cast_vote("host", "r_persuade", &low_skills),
            Err(KotorImmersiveError::UnavailableDlgReply(_, _))
        ));

        let mut high_skills = low_skills;
        high_skills.insert(KotorSkill::Persuade, 8);
        assert_eq!(session.available_replies(&high_skills).len(), 3);

        // Split vote 1-1: LeaderWins tie-breaker selects host's pick ("r_persuade").
        session
            .cast_vote("guest_1", "r_attack", &high_skills)
            .unwrap();
        assert!(!session.all_voted());
        assert!(session.resolve_votes(false).unwrap().is_none());

        session
            .cast_vote("host", "r_persuade", &high_skills)
            .unwrap();
        assert!(session.all_voted());
        let tally = session.resolve_votes(false).unwrap().unwrap();
        assert!(tally.was_tie_broken);
        assert_eq!(tally.winning_reply_id, "r_persuade");
        assert_eq!(tally.next_entry_id.as_deref(), Some("entry_pass"));
        assert!(session.flags_set.contains("hangar_bypassed"));
        assert_eq!(
            session.active_camera.as_ref().unwrap().preset,
            CameraShotPreset::TwoShotBoth
        );
    }

    #[test]
    fn d20_combat_round_queue_pause_crits_and_saves_work_deterministically() {
        let mut combat = D20CombatRoundQueue::new(42);
        combat.register_combatant(D20CombatantStats {
            id: "revan".into(),
            hp: 60,
            max_hp: 60,
            defense_ac: 18,
            attack_bonus: 9,
            crit_threat_min: 19,
            crit_multiplier: 2,
            damage_dice_count: 2,
            damage_die_sides: 8,
            damage_bonus: 4,
            saves: SavingThrowBonuses {
                fortitude: 6,
                reflex: 7,
                will: 5,
            },
        });
        combat.register_combatant(D20CombatantStats {
            id: "sith_trooper".into(),
            hp: 100,
            max_hp: 100,
            defense_ac: 15,
            attack_bonus: 4,
            crit_threat_min: 20,
            crit_multiplier: 2,
            damage_dice_count: 1,
            damage_die_sides: 8,
            damage_bonus: 2,
            saves: SavingThrowBonuses {
                fortitude: 3,
                reflex: 2,
                will: 1,
            },
        });

        // Toggle real-time pause ON -> queuing succeeds while round timer stays frozen.
        assert!(combat.toggle_pause());
        combat
            .enqueue_action(QueuedCombatAction {
                actor_id: "revan".into(),
                kind: QueuedCombatActionKind::BasicAttack {
                    target_id: "sith_trooper".into(),
                },
                is_user_action: true,
            })
            .unwrap();
        combat
            .enqueue_action(QueuedCombatAction {
                actor_id: "revan".into(),
                kind: QueuedCombatActionKind::ForceOrTechPower {
                    target_id: "sith_trooper".into(),
                    save_kind: SaveKind::Reflex,
                    save_dc: 16,
                    base_damage: 18,
                    half_on_save: true,
                },
                is_user_action: true,
            })
            .unwrap();

        let paused_rep = combat.tick(5.0);
        assert!(paused_rep.paused);
        assert_eq!(paused_rep.rounds_executed, 0);
        assert_eq!(combat.queued_actions("revan").unwrap().len(), 2);

        // Unpause -> 1.5s advances half round (0 executed); +1.5s completes round 1 (3.0s).
        assert!(!combat.toggle_pause());
        assert_eq!(combat.tick(1.5).rounds_executed, 0);
        let r1 = combat.tick(1.5);
        assert_eq!(r1.rounds_executed, 1);
        assert_eq!(r1.attacks.len(), 1);
        assert_eq!(r1.attacks[0].round_index, 1);

        // Round 2 triggers the Reflex save power.
        let r2 = combat.tick(3.0);
        assert_eq!(r2.rounds_executed, 1);
        assert_eq!(r2.saving_throws.len(), 1);
        assert_eq!(r2.saving_throws[0].save_kind, SaveKind::Reflex);

        // Verify critical threat range 19..=20 produces confirmed CriticalHits over repeated rolls.
        let mut saw_crit = false;
        for _ in 0..80 {
            combat.combatants.get_mut("sith_trooper").unwrap().hp = 100;
            let rec = combat
                .resolve_attack_roll("revan", "sith_trooper", 5, 0, 0)
                .unwrap();
            if rec.outcome == D20AttackOutcome::CriticalHit {
                assert!(rec.d20_roll >= 19);
                assert!(rec.crit_confirm_roll.is_some());
                saw_crit = true;
                break;
            }
        }
        assert!(saw_crit);
    }

    #[test]
    fn ice_hacking_grid_captures_objectives_and_handles_firewall_trace_lockout() {
        let mut nodes = BTreeMap::new();
        nodes.insert(
            "io_port".into(),
            IceNode::new(
                "io_port",
                IceNodeKind::OriginIoPort,
                1,
                0,
                vec!["relay".into()],
            ),
        );
        nodes.insert(
            "relay".into(),
            IceNode::new(
                "relay",
                IceNodeKind::Relay,
                1,
                100,
                vec!["io_port".into(), "datastore".into(), "turrets".into()],
            ),
        );
        nodes.insert(
            "datastore".into(),
            IceNode::new(
                "datastore",
                IceNodeKind::Datastore,
                1,
                0,
                vec!["relay".into(), "fw".into()],
            ),
        );
        nodes.insert(
            "turrets".into(),
            IceNode::new(
                "turrets",
                IceNodeKind::TurretControl,
                1,
                0,
                vec!["relay".into()],
            ),
        );
        nodes.insert(
            "fw".into(),
            IceNode::new(
                "fw",
                IceNodeKind::FirewallSource,
                3,
                100,
                vec!["datastore".into()],
            ),
        );

        let mut grid = IceHackingGrid::new("io_port", nodes.clone(), 2, 0.9, 77).unwrap();
        // Cannot skip directly to datastore before capturing relay.
        assert!(!grid.can_probe_node("datastore"));
        assert!(grid.can_probe_node("relay"));

        // Probing relay (100% trigger chance - 2*12 = 76%) triggers trace or advances capture.
        let step1 = grid.probe_capture("relay", 2.0).unwrap();
        assert!(step1.captured_now);
        assert!(grid.can_probe_node("datastore"));
        assert!(grid.can_probe_node("turrets"));

        // Capture both objective nodes before trace completes -> Success!
        let _ = grid.probe_capture("datastore", 2.0).unwrap();
        let final_step = grid.probe_capture("turrets", 2.0).unwrap();
        assert_eq!(final_step.outcome, IceOutcome::Success);
        assert_eq!(grid.captured_objectives.len(), 2);

        // Verify trace lockout path when player stalls while trace is active.
        let mut trace_grid = IceHackingGrid::new("io_port", nodes, 0, 3.0, 99).unwrap();
        let _ = trace_grid.probe_capture("relay", 0.2).unwrap();
        assert!(trace_grid.trace_active);
        let outcome = trace_grid.tick_trace(10.0);
        assert_eq!(outcome, IceOutcome::DetectedLockout);
        assert_eq!(trace_grid.nodes["io_port"].status, IceNodeStatus::LockedOut);
    }

    #[test]
    fn bio_augmentation_bank_drains_energy_with_recirculator_and_shuts_down_on_empty() {
        let mut bank = BioAugmentationBank::with_deus_ex_defaults();
        bank.install_canister(AugCanisterSlot::preset(AugmentationKind::Cloak))
            .unwrap();
        bank.install_canister(AugCanisterSlot::preset(
            AugmentationKind::BallisticProtection,
        ))
        .unwrap();
        bank.install_canister(AugCanisterSlot::preset(AugmentationKind::MicrofibralMuscle))
            .unwrap();
        bank.install_canister(AugCanisterSlot::preset(AugmentationKind::SpyDrone))
            .unwrap();

        // Subdermal limit = 2 (Cloak + BallisticProtection fill both); third Subdermal aug fails.
        assert!(matches!(
            bank.install_canister(AugCanisterSlot {
                kind: AugmentationKind::Custom("RadarTrans".into()),
                body_slot: AugBodySlot::Subdermal,
                level: 1,
                max_level: 4,
                active: false,
                energy_rate_per_min: 60.0,
                effect_values: [1.0; 4],
            }),
            Err(KotorImmersiveError::AugSlotFull {
                slot: AugBodySlot::Subdermal,
                limit: 2
            })
        ));

        assert!(bank.set_active(&AugmentationKind::Cloak, true).unwrap());
        assert!(
            bank.set_active(&AugmentationKind::BallisticProtection, true)
                .unwrap()
        );
        assert!(
            bank.set_active(&AugmentationKind::MicrofibralMuscle, true)
                .unwrap()
        );
        assert!(bank.set_active(&AugmentationKind::SpyDrone, true).unwrap());

        // Drain/sec = (300 + 60 + 20 + 150) / 60 = 530 / 60 = 8.8333.../s.
        let drain_s = bank.active_drain_per_sec();
        assert!((drain_s - (530.0 / 60.0)).abs() < 1e-4);

        // Install PowerRecirculator (0.9x drain, +10/min) -> scales total active drain!
        bank.install_canister(AugCanisterSlot::preset(AugmentationKind::PowerRecirculator))
            .unwrap();
        bank.set_active(&AugmentationKind::PowerRecirculator, true)
            .unwrap();
        let expected_recirc = ((530.0 + 10.0) / 60.0) * 0.9;
        assert!((bank.active_drain_per_sec() - expected_recirc).abs() < 1e-4);

        // Tick 5s drains partial energy, then tick 20s depletes to 0 and deactivates all augs.
        let t1 = bank.tick(5.0);
        assert!(!t1.energy_depleted);
        assert!(t1.remaining_energy > 0.0);

        let t2 = bank.tick(20.0);
        assert!(t2.energy_depleted);
        assert_eq!(bank.bio_energy, 0.0);
        assert_eq!(t2.deactivated.len(), 5);
        assert!(!bank.set_active(&AugmentationKind::Cloak, true).unwrap());

        // Recharging with a Bioelectric Cell allows reactivating canisters.
        assert_eq!(bank.recharge_cell(50.0), 50.0);
        assert!(bank.set_active(&AugmentationKind::Cloak, true).unwrap());
    }
}
