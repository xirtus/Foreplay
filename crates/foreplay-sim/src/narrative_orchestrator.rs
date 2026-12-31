// SPDX-License-Identifier: MPL-2.0
//! Headless, deterministic Hyper `NarrativeOrchestrator` (Domain 5, Audit Row 30).
//!
//! Schema-first pure-Rust ECS implementation from `HYPER_SPEC.md` Sheet 10
//! (Mirrors `Content/Hyper/Core/NarrativeOrchestrator`, `BP_NarrativeActor_Abstract`,
//! `Tags_Narrative.ini`):
//! - Authored episodes (`EpisodeId(u32)`) with ordered/branching beats (`BeatId(u32)`).
//! - Prerequisite flag and completed-quest gates on episodes and choices.
//! - Timed choice windows ticked at canonical 120 Hz integer ticks with deterministic
//!   timeout fallback.
//! - Remembered visit counters (`beat_visits`, `episode_visits`) driving revisit branches.
//! - Speaker and gesture cues plus typed `NarrativeEvent` outputs (quest advance,
//!   flag set, dialogue handoff, episode complete).
//! - Deterministic FNV-1a 64-bit state digest for replay and save verification.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::{Query, Resource};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::digest::SimHasher;

/// Dense interned episode identifier.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct EpisodeId(pub u32);

/// Dense interned narrative beat identifier.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct BeatId(pub u32);

/// Dense interned choice identifier within a beat.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct ChoiceId(pub u32);

/// Dense interned speaker identifier.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct SpeakerId(pub u32);

/// Dense interned speaker gesture / animation cue identifier.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct GestureId(pub u32);

/// Dense interned narrative memory flag identifier.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct FlagId(pub u32);

/// Dense interned quest identifier referenced by gates and effects.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct QuestId(pub u32);

/// Dense interned dialogue graph identifier for dialogue handoffs.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct DialogueId(pub u32);

/// Typed side-effect executed atomically upon entering a beat or resolving a choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NarrativeEffect {
    /// Set or clear a global narrative flag.
    SetFlag { flag: FlagId, value: bool },
    /// Emit a quest stage advancement event.
    AdvanceQuest { quest: QuestId, stage: u32 },
    /// Hand off control to a downstream dialogue sequence for `speaker`.
    DialogueHandoff {
        dialogue: DialogueId,
        speaker: SpeakerId,
    },
}

/// Prerequisite gate evaluated against global flags, completed quests, and visit count.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NarrativeGate {
    /// All flags in this set must be currently set.
    pub required_flags: Vec<FlagId>,
    /// None of the flags in this set may be currently set.
    pub forbidden_flags: Vec<FlagId>,
    /// All quests in this set must be marked completed.
    pub required_completed_quests: Vec<QuestId>,
    /// Minimum remembered visit count required (`0` = always satisfied).
    pub min_visits: u32,
}

impl NarrativeGate {
    /// Returns `true` when all flag, quest, and visit count requirements hold.
    #[must_use]
    pub fn is_satisfied(
        &self,
        flags: &BTreeSet<FlagId>,
        completed_quests: &BTreeSet<QuestId>,
        visit_count: u32,
    ) -> bool {
        if visit_count < self.min_visits {
            return false;
        }
        if self.required_flags.iter().any(|f| !flags.contains(f)) {
            return false;
        }
        if self.forbidden_flags.iter().any(|f| flags.contains(f)) {
            return false;
        }
        if self
            .required_completed_quests
            .iter()
            .any(|q| !completed_quests.contains(q))
        {
            return false;
        }
        true
    }
}

/// Visit-count branch override evaluated when entering an episode or beat.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisitBranch {
    /// Trigger when the remembered visit count is `>= min_visits`.
    pub min_visits: u32,
    /// Redirect beat to enter instead of the default beat.
    pub target_beat: BeatId,
}

/// Timed choice window ticked at canonical 120 Hz integer ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimedChoiceWindow {
    /// Countdown duration in 120 Hz integer ticks (must be `>= 1`).
    pub duration_ticks: u32,
    /// Choice selected automatically if the countdown reaches `0`.
    pub timeout_choice: ChoiceId,
}

/// Authored player choice attached to a [`BeatDef`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BeatChoice {
    /// Unique choice identifier within the beat.
    pub id: ChoiceId,
    /// Interned localization / label key.
    pub label_key: u32,
    /// Prerequisite gate that must pass for this choice to be selectable.
    pub gate: NarrativeGate,
    /// Next beat to transition to (`None` completes the active episode).
    pub next_beat: Option<BeatId>,
    /// Typed effects applied when this choice is resolved.
    pub effects: Vec<NarrativeEffect>,
}

/// Single authored beat inside an [`EpisodeDef`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BeatDef {
    /// Beat identifier within its episode.
    pub id: BeatId,
    /// Speaker delivering this beat.
    pub speaker: SpeakerId,
    /// Optional speaker gesture / animation cue.
    pub gesture: Option<GestureId>,
    /// Interned line text key.
    pub line_key: u32,
    /// Next beat when advancing a choice-less beat (`None` completes the episode).
    pub auto_next: Option<BeatId>,
    /// Optional revisit redirections based on remembered visit count of this beat.
    pub visit_branches: Vec<VisitBranch>,
    /// Player choices available on this beat (empty for linear beats).
    pub choices: Vec<BeatChoice>,
    /// Optional 120 Hz timed choice window.
    pub timed_window: Option<TimedChoiceWindow>,
    /// Effects emitted immediately on entering this beat.
    pub on_enter_effects: Vec<NarrativeEffect>,
}

/// Authored narrative episode containing ordered and branching beats.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeDef {
    /// Episode identifier.
    pub id: EpisodeId,
    /// Default entry beat when starting the episode.
    pub entry_beat: BeatId,
    /// Prerequisite gate evaluated before the episode can start.
    pub gate: NarrativeGate,
    /// Optional episode-level revisit branches based on `episode_visits`.
    pub visit_branches: Vec<VisitBranch>,
    /// Authored beats indexed deterministically by [`BeatId`].
    pub beats: BTreeMap<BeatId, BeatDef>,
}

/// Typed output events emitted by [`NarrativeOrchestrator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NarrativeEvent {
    /// An episode started at `entry_beat`.
    EpisodeStarted {
        episode: EpisodeId,
        entry_beat: BeatId,
    },
    /// Entered a beat with speaker/gesture cue and 1-indexed visit count.
    BeatEntered {
        episode: EpisodeId,
        beat: BeatId,
        speaker: SpeakerId,
        gesture: Option<GestureId>,
        visit_count: u32,
    },
    /// A player choice or timed-out fallback choice resolved.
    ChoiceResolved {
        episode: EpisodeId,
        beat: BeatId,
        choice: ChoiceId,
        timed_out: bool,
    },
    /// Quest progression requested by a beat or choice effect.
    QuestAdvanced { quest: QuestId, stage: u32 },
    /// Narrative memory flag mutated by a beat or choice effect.
    FlagSet { flag: FlagId, value: bool },
    /// Control handed off to a dialogue graph for `speaker`.
    DialogueHandoff {
        dialogue: DialogueId,
        speaker: SpeakerId,
    },
    /// Active episode reached a terminal beat and completed.
    EpisodeCompleted { episode: EpisodeId },
}

/// Deterministic error returned by [`NarrativeOrchestrator`] operations.
#[derive(Clone, Debug, Error, PartialEq, Eq, Serialize, Deserialize)]
pub enum NarrativeError {
    #[error("unknown episode {0:?}")]
    UnknownEpisode(EpisodeId),
    #[error("unknown beat {beat:?} in episode {episode:?}")]
    UnknownBeat { episode: EpisodeId, beat: BeatId },
    #[error("episode {0:?} prerequisites are not met")]
    PrerequisitesNotMet(EpisodeId),
    #[error("episode {0:?} is already active")]
    EpisodeAlreadyActive(EpisodeId),
    #[error("no episode is currently active")]
    NoActiveEpisode,
    #[error("beat {0:?} requires selecting a choice before advancing")]
    BeatRequiresChoice(BeatId),
    #[error("unknown choice {choice:?} on beat {beat:?}")]
    UnknownChoice { beat: BeatId, choice: ChoiceId },
    #[error("choice {choice:?} on beat {beat:?} is gated")]
    ChoiceGated { beat: BeatId, choice: ChoiceId },
}

/// Pure-Rust ECS `NarrativeOrchestrator` managing authored episodes, branching beats,
/// timed 120 Hz choice windows, remembered visit counters, and typed `NarrativeEvent` outputs.
///
/// In Bevy `0.20`, deriving [`Resource`] also implements `Component`, so this type can be
/// used either as a singleton `World` resource or attached to entities.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NarrativeOrchestrator {
    episodes: BTreeMap<EpisodeId, EpisodeDef>,
    active_episode: Option<EpisodeId>,
    active_beat: Option<BeatId>,
    choice_timer_ticks: Option<u32>,
    flags: BTreeSet<FlagId>,
    completed_quests: BTreeSet<QuestId>,
    beat_visits: BTreeMap<BeatId, u32>,
    episode_visits: BTreeMap<EpisodeId, u32>,
    completed_episodes: BTreeSet<EpisodeId>,
    pending_events: Vec<NarrativeEvent>,
    tick: u64,
}

impl NarrativeOrchestrator {
    /// Creates an empty [`NarrativeOrchestrator`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers (or replaces) an authored [`EpisodeDef`].
    pub fn register_episode(&mut self, episode: EpisodeDef) {
        self.episodes.insert(episode.id, episode);
    }

    /// Sets or clears a global narrative flag and emits [`NarrativeEvent::FlagSet`].
    pub fn set_flag(&mut self, flag: FlagId, value: bool) {
        if value {
            self.flags.insert(flag);
        } else {
            self.flags.remove(&flag);
        }
        self.pending_events
            .push(NarrativeEvent::FlagSet { flag, value });
    }

    /// Returns `true` if `flag` is currently set.
    #[must_use]
    pub fn has_flag(&self, flag: FlagId) -> bool {
        self.flags.contains(&flag)
    }

    /// Marks `quest` as completed for episode/choice prerequisite gates.
    pub fn mark_quest_completed(&mut self, quest: QuestId) {
        self.completed_quests.insert(quest);
    }

    /// Returns `true` if `quest` is marked completed.
    #[must_use]
    pub fn is_quest_completed(&self, quest: QuestId) -> bool {
        self.completed_quests.contains(&quest)
    }

    /// Returns the currently active episode, if any.
    #[must_use]
    pub const fn active_episode(&self) -> Option<EpisodeId> {
        self.active_episode
    }

    /// Returns the currently active beat, if any.
    #[must_use]
    pub const fn active_beat(&self) -> Option<BeatId> {
        self.active_beat
    }

    /// Returns remaining 120 Hz ticks on the active timed choice window, if armed.
    #[must_use]
    pub const fn choice_timer_ticks(&self) -> Option<u32> {
        self.choice_timer_ticks
    }

    /// Returns how many times `beat` has been entered.
    #[must_use]
    pub fn beat_visit_count(&self, beat: BeatId) -> u32 {
        self.beat_visits.get(&beat).copied().unwrap_or(0)
    }

    /// Returns how many times `episode` has been started.
    #[must_use]
    pub fn episode_visit_count(&self, episode: EpisodeId) -> u32 {
        self.episode_visits.get(&episode).copied().unwrap_or(0)
    }

    /// Returns `true` if `episode` has completed at least once.
    #[must_use]
    pub fn is_episode_completed(&self, episode: EpisodeId) -> bool {
        self.completed_episodes.contains(&episode)
    }

    /// Returns the current 120 Hz simulation tick counter.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns a read-only slice of queued [`NarrativeEvent`]s.
    #[must_use]
    pub fn events(&self) -> &[NarrativeEvent] {
        &self.pending_events
    }

    /// Drains and returns all queued [`NarrativeEvent`]s in deterministic emission order.
    pub fn take_events(&mut self) -> Vec<NarrativeEvent> {
        std::mem::take(&mut self.pending_events)
    }

    /// Starts `episode_id` if no episode is active and all prerequisite gates pass.
    ///
    /// Atomic on error: if the entry beat or any resolved visit-branch target is unknown,
    /// no runtime state or pending events are mutated.
    pub fn start_episode(&mut self, episode_id: EpisodeId) -> Result<BeatId, NarrativeError> {
        if let Some(current) = self.active_episode {
            return Err(NarrativeError::EpisodeAlreadyActive(current));
        }
        let episode = self
            .episodes
            .get(&episode_id)
            .ok_or(NarrativeError::UnknownEpisode(episode_id))?;

        let prior_visits = self.episode_visit_count(episode_id);
        let next_visit_count = prior_visits.saturating_add(1);
        if !episode
            .gate
            .is_satisfied(&self.flags, &self.completed_quests, prior_visits)
        {
            return Err(NarrativeError::PrerequisitesNotMet(episode_id));
        }

        // Resolve episode-level visit branch (strict highest matching `min_visits >= 1`).
        let entry_beat =
            Self::resolve_visit_branch(episode.entry_beat, &episode.visit_branches, next_visit_count);
        // Validate the entire beat-entry plan BEFORE mutating any state or emitting events.
        let enter_plan = self.plan_enter_beat(episode_id, entry_beat)?;

        self.episode_visits.insert(episode_id, next_visit_count);
        self.active_episode = Some(episode_id);
        self.pending_events.push(NarrativeEvent::EpisodeStarted {
            episode: episode_id,
            entry_beat,
        });

        Ok(self.commit_enter_beat(episode_id, enter_plan))
    }

    /// Returns the currently eligible choices for the active beat.
    #[must_use]
    pub fn available_choices(&self) -> Vec<ChoiceId> {
        let (Some(episode_id), Some(beat_id)) = (self.active_episode, self.active_beat) else {
            return Vec::new();
        };
        let Some(beat) = self
            .episodes
            .get(&episode_id)
            .and_then(|ep| ep.beats.get(&beat_id))
        else {
            return Vec::new();
        };
        let visits = self.beat_visit_count(beat_id);
        beat.choices
            .iter()
            .filter(|c| {
                c.gate
                    .is_satisfied(&self.flags, &self.completed_quests, visits)
            })
            .map(|c| c.id)
            .collect()
    }

    /// Advances a choice-less active beat to its `auto_next` beat or completes the episode.
    pub fn advance_beat(&mut self) -> Result<Option<BeatId>, NarrativeError> {
        let episode_id = self.active_episode.ok_or(NarrativeError::NoActiveEpisode)?;
        let beat_id = self.active_beat.ok_or(NarrativeError::NoActiveEpisode)?;
        let beat = self
            .episodes
            .get(&episode_id)
            .and_then(|ep| ep.beats.get(&beat_id))
            .ok_or(NarrativeError::UnknownBeat {
                episode: episode_id,
                beat: beat_id,
            })?;

        if !beat.choices.is_empty() {
            return Err(NarrativeError::BeatRequiresChoice(beat_id));
        }

        let auto_next = beat.auto_next;
        match auto_next {
            Some(next_beat) => {
                // Validate target beat & any visit-branch target BEFORE mutating timer or state.
                let enter_plan = self.plan_enter_beat(episode_id, next_beat)?;
                self.choice_timer_ticks = None;
                Ok(Some(self.commit_enter_beat(episode_id, enter_plan)))
            }
            None => {
                self.complete_active_episode(episode_id);
                Ok(None)
            }
        }
    }

    /// Resolves a player-selected choice on the active beat.
    pub fn select_choice(&mut self, choice_id: ChoiceId) -> Result<Option<BeatId>, NarrativeError> {
        self.resolve_choice(choice_id, false)
    }

    /// Steps the orchestrator forward by one 120 Hz integer tick.
    ///
    /// If an active timed choice window reaches `0`, its deterministic `timeout_choice`
    /// (or the first eligible choice if `timeout_choice` is gated) is resolved automatically.
    pub fn step_tick(&mut self) {
        self.tick = self.tick.saturating_add(1);
        let Some(remaining) = self.choice_timer_ticks else {
            return;
        };
        let next = remaining.saturating_sub(1);
        if next > 0 {
            self.choice_timer_ticks = Some(next);
            return;
        }
        self.choice_timer_ticks = None;
        self.resolve_timed_fallback();
    }

    /// Steps the orchestrator forward by `ticks` 120 Hz integer ticks.
    pub fn step_n(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.step_tick();
        }
    }

    /// Computes a canonical FNV-1a 64-bit digest over all orchestrator runtime state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u64(self.tick);
        h.write_bool(self.active_episode.is_some());
        if let Some(ep) = self.active_episode {
            h.write_u32(ep.0);
        }
        h.write_bool(self.active_beat.is_some());
        if let Some(beat) = self.active_beat {
            h.write_u32(beat.0);
        }
        h.write_bool(self.choice_timer_ticks.is_some());
        if let Some(rem) = self.choice_timer_ticks {
            h.write_u32(rem);
        }
        h.write_u32(self.flags.len() as u32);
        for flag in &self.flags {
            h.write_u32(flag.0);
        }
        h.write_u32(self.completed_quests.len() as u32);
        for quest in &self.completed_quests {
            h.write_u32(quest.0);
        }
        h.write_u32(self.beat_visits.len() as u32);
        for (beat, count) in &self.beat_visits {
            h.write_u32(beat.0);
            h.write_u32(*count);
        }
        h.write_u32(self.episode_visits.len() as u32);
        for (ep, count) in &self.episode_visits {
            h.write_u32(ep.0);
            h.write_u32(*count);
        }
        h.write_u32(self.completed_episodes.len() as u32);
        for ep in &self.completed_episodes {
            h.write_u32(ep.0);
        }
        h.finish()
    }

    fn resolve_visit_branch(
        default_beat: BeatId,
        visit_branches: &[VisitBranch],
        upcoming_visits: u32,
    ) -> BeatId {
        let mut target = default_beat;
        let mut best_min_visits = 0u32;
        for branch in visit_branches {
            if branch.min_visits == 0 {
                continue;
            }
            if upcoming_visits >= branch.min_visits && branch.min_visits > best_min_visits {
                best_min_visits = branch.min_visits;
                target = branch.target_beat;
            }
        }
        target
    }

    fn plan_enter_beat(
        &self,
        episode_id: EpisodeId,
        requested_beat: BeatId,
    ) -> Result<EnterBeatPlan, NarrativeError> {
        let initial_beat = self
            .episodes
            .get(&episode_id)
            .and_then(|ep| ep.beats.get(&requested_beat))
            .ok_or(NarrativeError::UnknownBeat {
                episode: episode_id,
                beat: requested_beat,
            })?;

        let upcoming_requested_visits = self.beat_visit_count(requested_beat).saturating_add(1);
        let resolved_beat_id = Self::resolve_visit_branch(
            requested_beat,
            &initial_beat.visit_branches,
            upcoming_requested_visits,
        );

        let resolved_beat = self
            .episodes
            .get(&episode_id)
            .and_then(|ep| ep.beats.get(&resolved_beat_id))
            .ok_or(NarrativeError::UnknownBeat {
                episode: episode_id,
                beat: resolved_beat_id,
            })?;

        Ok(EnterBeatPlan {
            requested_beat,
            upcoming_requested_visits,
            resolved_beat_id,
            speaker: resolved_beat.speaker,
            gesture: resolved_beat.gesture,
            timer: resolved_beat.timed_window.map(|w| w.duration_ticks.max(1)),
            effects: resolved_beat.on_enter_effects.clone(),
        })
    }

    fn commit_enter_beat(&mut self, episode_id: EpisodeId, plan: EnterBeatPlan) -> BeatId {
        if plan.resolved_beat_id != plan.requested_beat {
            self.beat_visits
                .insert(plan.requested_beat, plan.upcoming_requested_visits);
        }

        let visit_count = self.beat_visit_count(plan.resolved_beat_id).saturating_add(1);
        self.beat_visits.insert(plan.resolved_beat_id, visit_count);
        self.active_beat = Some(plan.resolved_beat_id);
        self.choice_timer_ticks = plan.timer;

        self.pending_events.push(NarrativeEvent::BeatEntered {
            episode: episode_id,
            beat: plan.resolved_beat_id,
            speaker: plan.speaker,
            gesture: plan.gesture,
            visit_count,
        });

        self.apply_effects(&plan.effects);
        plan.resolved_beat_id
    }

    fn resolve_choice(
        &mut self,
        choice_id: ChoiceId,
        timed_out: bool,
    ) -> Result<Option<BeatId>, NarrativeError> {
        let episode_id = self.active_episode.ok_or(NarrativeError::NoActiveEpisode)?;
        let beat_id = self.active_beat.ok_or(NarrativeError::NoActiveEpisode)?;
        let beat = self
            .episodes
            .get(&episode_id)
            .and_then(|ep| ep.beats.get(&beat_id))
            .ok_or(NarrativeError::UnknownBeat {
                episode: episode_id,
                beat: beat_id,
            })?;

        let choice = beat.choices.iter().find(|c| c.id == choice_id).ok_or(
            NarrativeError::UnknownChoice {
                beat: beat_id,
                choice: choice_id,
            },
        )?;

        let visit_count = self.beat_visit_count(beat_id);
        if !choice
            .gate
            .is_satisfied(&self.flags, &self.completed_quests, visit_count)
        {
            return Err(NarrativeError::ChoiceGated {
                beat: beat_id,
                choice: choice_id,
            });
        }

        let next_beat = choice.next_beat;
        let effects = choice.effects.clone();
        // Validate the destination beat (and any visit-branch target) BEFORE mutating any state.
        let enter_plan = match next_beat {
            Some(target) => Some(self.plan_enter_beat(episode_id, target)?),
            None => None,
        };

        self.choice_timer_ticks = None;
        self.pending_events.push(NarrativeEvent::ChoiceResolved {
            episode: episode_id,
            beat: beat_id,
            choice: choice_id,
            timed_out,
        });
        self.apply_effects(&effects);

        match enter_plan {
            Some(plan) => Ok(Some(self.commit_enter_beat(episode_id, plan))),
            None => {
                self.complete_active_episode(episode_id);
                Ok(None)
            }
        }
    }

    fn resolve_timed_fallback(&mut self) {
        let (Some(episode_id), Some(beat_id)) = (self.active_episode, self.active_beat) else {
            return;
        };
        let timeout_choice = self
            .episodes
            .get(&episode_id)
            .and_then(|ep| ep.beats.get(&beat_id))
            .and_then(|b| b.timed_window)
            .map(|w| w.timeout_choice);

        if let Some(choice_id) = timeout_choice
            && self.resolve_choice(choice_id, true).is_ok()
        {
            return;
        }

        // Fallback to the first currently eligible choice if the authored timeout choice was gated.
        if let Some(fallback_id) = self.available_choices().into_iter().next() {
            let _ = self.resolve_choice(fallback_id, true);
            return;
        }

        self.complete_active_episode(episode_id);
    }

    fn apply_effects(&mut self, effects: &[NarrativeEffect]) {
        for &effect in effects {
            match effect {
                NarrativeEffect::SetFlag { flag, value } => {
                    if value {
                        self.flags.insert(flag);
                    } else {
                        self.flags.remove(&flag);
                    }
                    self.pending_events
                        .push(NarrativeEvent::FlagSet { flag, value });
                }
                NarrativeEffect::AdvanceQuest { quest, stage } => {
                    self.pending_events
                        .push(NarrativeEvent::QuestAdvanced { quest, stage });
                }
                NarrativeEffect::DialogueHandoff { dialogue, speaker } => {
                    self.pending_events
                        .push(NarrativeEvent::DialogueHandoff { dialogue, speaker });
                }
            }
        }
    }

    fn complete_active_episode(&mut self, episode_id: EpisodeId) {
        self.active_episode = None;
        self.active_beat = None;
        self.choice_timer_ticks = None;
        self.completed_episodes.insert(episode_id);
        self.pending_events.push(NarrativeEvent::EpisodeCompleted {
            episode: episode_id,
        });
    }
}

struct EnterBeatPlan {
    requested_beat: BeatId,
    upcoming_requested_visits: u32,
    resolved_beat_id: BeatId,
    speaker: SpeakerId,
    gesture: Option<GestureId>,
    timer: Option<u32>,
    effects: Vec<NarrativeEffect>,
}

/// Fixed-tick ECS system advancing all [`NarrativeOrchestrator`] components by one 120 Hz tick.
pub fn step_narrative_orchestrators(mut query: Query<&mut NarrativeOrchestrator>) {
    for mut orchestrator in &mut query {
        orchestrator.step_tick();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EP_PROLOGUE: EpisodeId = EpisodeId(1);
    const EP_HARBOR: EpisodeId = EpisodeId(2);

    const BEAT_INTRO: BeatId = BeatId(10);
    const BEAT_CHOICE: BeatId = BeatId(11);
    const BEAT_TRUSTED: BeatId = BeatId(12);
    const BEAT_SILENT: BeatId = BeatId(13);
    const BEAT_REVISIT: BeatId = BeatId(14);

    const CHOICE_ACCEPT: ChoiceId = ChoiceId(1);
    const CHOICE_SILENCE: ChoiceId = ChoiceId(2);
    const CHOICE_REVISIT_SECRET: ChoiceId = ChoiceId(3);

    const SPEAKER_GUIDE: SpeakerId = SpeakerId(100);
    const SPEAKER_CAPTAIN: SpeakerId = SpeakerId(101);
    const GESTURE_WAVE: GestureId = GestureId(200);
    const GESTURE_NOD: GestureId = GestureId(201);

    const FLAG_MET_GUIDE: FlagId = FlagId(300);
    const FLAG_TRUSTED_GUIDE: FlagId = FlagId(301);
    const FLAG_SILENT_FALLBACK: FlagId = FlagId(302);
    const QUEST_ARRIVAL: QuestId = QuestId(400);
    const DIALOGUE_DOCKS: DialogueId = DialogueId(500);

    fn sample_prologue_episode() -> EpisodeDef {
        let mut beats = BTreeMap::new();
        beats.insert(
            BEAT_INTRO,
            BeatDef {
                id: BEAT_INTRO,
                speaker: SPEAKER_GUIDE,
                gesture: Some(GESTURE_WAVE),
                line_key: 1001,
                auto_next: Some(BEAT_CHOICE),
                visit_branches: vec![VisitBranch {
                    min_visits: 2,
                    target_beat: BEAT_REVISIT,
                }],
                choices: Vec::new(),
                timed_window: None,
                on_enter_effects: vec![NarrativeEffect::SetFlag {
                    flag: FLAG_MET_GUIDE,
                    value: true,
                }],
            },
        );
        beats.insert(
            BEAT_CHOICE,
            BeatDef {
                id: BEAT_CHOICE,
                speaker: SPEAKER_GUIDE,
                gesture: Some(GESTURE_NOD),
                line_key: 1002,
                auto_next: None,
                visit_branches: Vec::new(),
                choices: vec![
                    BeatChoice {
                        id: CHOICE_ACCEPT,
                        label_key: 2001,
                        gate: NarrativeGate::default(),
                        next_beat: Some(BEAT_TRUSTED),
                        effects: vec![
                            NarrativeEffect::SetFlag {
                                flag: FLAG_TRUSTED_GUIDE,
                                value: true,
                            },
                            NarrativeEffect::AdvanceQuest {
                                quest: QUEST_ARRIVAL,
                                stage: 1,
                            },
                        ],
                    },
                    BeatChoice {
                        id: CHOICE_SILENCE,
                        label_key: 2002,
                        gate: NarrativeGate::default(),
                        next_beat: Some(BEAT_SILENT),
                        effects: vec![NarrativeEffect::SetFlag {
                            flag: FLAG_SILENT_FALLBACK,
                            value: true,
                        }],
                    },
                ],
                timed_window: Some(TimedChoiceWindow {
                    duration_ticks: 60, // 0.50 s @ 120 Hz
                    timeout_choice: CHOICE_SILENCE,
                }),
                on_enter_effects: Vec::new(),
            },
        );
        beats.insert(
            BEAT_TRUSTED,
            BeatDef {
                id: BEAT_TRUSTED,
                speaker: SPEAKER_CAPTAIN,
                gesture: None,
                line_key: 1003,
                auto_next: None,
                visit_branches: Vec::new(),
                choices: Vec::new(),
                timed_window: None,
                on_enter_effects: vec![NarrativeEffect::DialogueHandoff {
                    dialogue: DIALOGUE_DOCKS,
                    speaker: SPEAKER_CAPTAIN,
                }],
            },
        );
        beats.insert(
            BEAT_SILENT,
            BeatDef {
                id: BEAT_SILENT,
                speaker: SPEAKER_GUIDE,
                gesture: None,
                line_key: 1004,
                auto_next: None,
                visit_branches: Vec::new(),
                choices: Vec::new(),
                timed_window: None,
                on_enter_effects: Vec::new(),
            },
        );
        beats.insert(
            BEAT_REVISIT,
            BeatDef {
                id: BEAT_REVISIT,
                speaker: SPEAKER_GUIDE,
                gesture: Some(GESTURE_NOD),
                line_key: 1005,
                auto_next: None,
                visit_branches: Vec::new(),
                choices: vec![BeatChoice {
                    id: CHOICE_REVISIT_SECRET,
                    label_key: 2003,
                    gate: NarrativeGate {
                        required_flags: vec![FLAG_MET_GUIDE],
                        ..NarrativeGate::default()
                    },
                    next_beat: None,
                    effects: vec![NarrativeEffect::AdvanceQuest {
                        quest: QUEST_ARRIVAL,
                        stage: 2,
                    }],
                }],
                timed_window: None,
                on_enter_effects: Vec::new(),
            },
        );

        EpisodeDef {
            id: EP_PROLOGUE,
            entry_beat: BEAT_INTRO,
            gate: NarrativeGate::default(),
            visit_branches: Vec::new(),
            beats,
        }
    }

    fn sample_gated_harbor_episode() -> EpisodeDef {
        let mut beats = BTreeMap::new();
        beats.insert(
            BEAT_TRUSTED,
            BeatDef {
                id: BEAT_TRUSTED,
                speaker: SPEAKER_CAPTAIN,
                gesture: Some(GESTURE_NOD),
                line_key: 3001,
                auto_next: None,
                visit_branches: Vec::new(),
                choices: Vec::new(),
                timed_window: None,
                on_enter_effects: vec![NarrativeEffect::DialogueHandoff {
                    dialogue: DIALOGUE_DOCKS,
                    speaker: SPEAKER_CAPTAIN,
                }],
            },
        );
        EpisodeDef {
            id: EP_HARBOR,
            entry_beat: BEAT_TRUSTED,
            gate: NarrativeGate {
                required_flags: vec![FLAG_TRUSTED_GUIDE],
                forbidden_flags: vec![FLAG_SILENT_FALLBACK],
                required_completed_quests: vec![QUEST_ARRIVAL],
                min_visits: 0,
            },
            visit_branches: Vec::new(),
            beats,
        }
    }

    /// Canonical Track H parity verifier for Audit Row 30 (`NarrativeOrchestrator`).
    #[test]
    fn episode_progression_timed_choices_and_remembered_visits() {
        let mut orch = NarrativeOrchestrator::new();
        orch.register_episode(sample_prologue_episode());
        orch.register_episode(sample_gated_harbor_episode());

        // Harbor episode is gated until FLAG_TRUSTED_GUIDE and QUEST_ARRIVAL are satisfied.
        assert_eq!(
            orch.start_episode(EP_HARBOR),
            Err(NarrativeError::PrerequisitesNotMet(EP_HARBOR))
        );

        // Start prologue -> enters BEAT_INTRO with speaker/gesture cue and sets FLAG_MET_GUIDE.
        assert_eq!(orch.start_episode(EP_PROLOGUE), Ok(BEAT_INTRO));
        assert!(orch.has_flag(FLAG_MET_GUIDE));
        assert_eq!(orch.beat_visit_count(BEAT_INTRO), 1);

        // Advance linear beat -> enters timed choice beat BEAT_CHOICE (60 ticks @ 120 Hz).
        assert_eq!(orch.advance_beat(), Ok(Some(BEAT_CHOICE)));
        assert_eq!(orch.choice_timer_ticks(), Some(60));
        assert_eq!(
            orch.advance_beat(),
            Err(NarrativeError::BeatRequiresChoice(BEAT_CHOICE))
        );

        // Step 25 ticks (still within window), then select CHOICE_ACCEPT manually.
        orch.step_n(25);
        assert_eq!(orch.choice_timer_ticks(), Some(35));
        assert_eq!(orch.select_choice(CHOICE_ACCEPT), Ok(Some(BEAT_TRUSTED)));
        assert_eq!(orch.choice_timer_ticks(), None);
        assert!(orch.has_flag(FLAG_TRUSTED_GUIDE));

        // Finish BEAT_TRUSTED -> completes EP_PROLOGUE and emits DialogueHandoff + EpisodeCompleted.
        assert_eq!(orch.advance_beat(), Ok(None));
        assert!(orch.is_episode_completed(EP_PROLOGUE));

        let events = orch.take_events();
        assert!(events.contains(&NarrativeEvent::BeatEntered {
            episode: EP_PROLOGUE,
            beat: BEAT_INTRO,
            speaker: SPEAKER_GUIDE,
            gesture: Some(GESTURE_WAVE),
            visit_count: 1,
        }));
        assert!(events.contains(&NarrativeEvent::ChoiceResolved {
            episode: EP_PROLOGUE,
            beat: BEAT_CHOICE,
            choice: CHOICE_ACCEPT,
            timed_out: false,
        }));
        assert!(events.contains(&NarrativeEvent::QuestAdvanced {
            quest: QUEST_ARRIVAL,
            stage: 1,
        }));
        assert!(events.contains(&NarrativeEvent::DialogueHandoff {
            dialogue: DIALOGUE_DOCKS,
            speaker: SPEAKER_CAPTAIN,
        }));
        assert!(events.contains(&NarrativeEvent::EpisodeCompleted {
            episode: EP_PROLOGUE,
        }));

        // Re-entering EP_PROLOGUE triggers remembered visit branch on BEAT_INTRO -> BEAT_REVISIT.
        assert_eq!(orch.start_episode(EP_PROLOGUE), Ok(BEAT_REVISIT));
        assert_eq!(orch.episode_visit_count(EP_PROLOGUE), 2);
        assert_eq!(orch.beat_visit_count(BEAT_INTRO), 2);
        assert_eq!(orch.beat_visit_count(BEAT_REVISIT), 1);
        assert_eq!(orch.select_choice(CHOICE_REVISIT_SECRET), Ok(None));

        // Completing QUEST_ARRIVAL unlocks EP_HARBOR.
        orch.mark_quest_completed(QUEST_ARRIVAL);
        assert_eq!(orch.start_episode(EP_HARBOR), Ok(BEAT_TRUSTED));
        assert_eq!(orch.advance_beat(), Ok(None));
        assert!(orch.is_episode_completed(EP_HARBOR));
    }

    #[test]
    fn episode_prerequisite_flags_and_quest_gating() {
        let mut orch = NarrativeOrchestrator::new();
        orch.register_episode(sample_gated_harbor_episode());

        // Missing both flag and quest.
        assert_eq!(
            orch.start_episode(EP_HARBOR),
            Err(NarrativeError::PrerequisitesNotMet(EP_HARBOR))
        );
        assert_eq!(orch.episode_visit_count(EP_HARBOR), 0);

        // Set flag, still missing quest.
        orch.set_flag(FLAG_TRUSTED_GUIDE, true);
        assert_eq!(
            orch.start_episode(EP_HARBOR),
            Err(NarrativeError::PrerequisitesNotMet(EP_HARBOR))
        );

        // Mark quest completed, but set forbidden flag -> still rejected.
        orch.mark_quest_completed(QUEST_ARRIVAL);
        orch.set_flag(FLAG_SILENT_FALLBACK, true);
        assert_eq!(
            orch.start_episode(EP_HARBOR),
            Err(NarrativeError::PrerequisitesNotMet(EP_HARBOR))
        );

        // Clear forbidden flag -> episode starts cleanly.
        orch.set_flag(FLAG_SILENT_FALLBACK, false);
        assert_eq!(orch.start_episode(EP_HARBOR), Ok(BEAT_TRUSTED));
    }

    #[test]
    fn timed_choice_manual_selection_vs_timeout_fallback() {
        let mut orch = NarrativeOrchestrator::new();
        orch.register_episode(sample_prologue_episode());

        assert_eq!(orch.start_episode(EP_PROLOGUE), Ok(BEAT_INTRO));
        assert_eq!(orch.advance_beat(), Ok(Some(BEAT_CHOICE)));
        assert_eq!(orch.choice_timer_ticks(), Some(60));

        // Step 59 ticks: still waiting on BEAT_CHOICE.
        orch.step_n(59);
        assert_eq!(orch.active_beat(), Some(BEAT_CHOICE));
        assert_eq!(orch.choice_timer_ticks(), Some(1));

        // 60th tick triggers deterministic timeout fallback CHOICE_SILENCE -> BEAT_SILENT.
        orch.step_tick();
        assert_eq!(orch.active_beat(), Some(BEAT_SILENT));
        assert_eq!(orch.choice_timer_ticks(), None);
        assert!(orch.has_flag(FLAG_SILENT_FALLBACK));

        let events = orch.take_events();
        assert!(events.contains(&NarrativeEvent::ChoiceResolved {
            episode: EP_PROLOGUE,
            beat: BEAT_CHOICE,
            choice: CHOICE_SILENCE,
            timed_out: true,
        }));
    }

    #[test]
    fn remembered_visit_branching_and_revisit_counters() {
        let mut orch = NarrativeOrchestrator::new();
        orch.register_episode(sample_prologue_episode());

        // First run enters BEAT_INTRO and times out to finish.
        assert_eq!(orch.start_episode(EP_PROLOGUE), Ok(BEAT_INTRO));
        assert_eq!(orch.advance_beat(), Ok(Some(BEAT_CHOICE)));
        orch.step_n(60);
        assert_eq!(orch.advance_beat(), Ok(None));

        // Second run automatically branches from BEAT_INTRO (min_visits: 2) to BEAT_REVISIT.
        assert_eq!(orch.start_episode(EP_PROLOGUE), Ok(BEAT_REVISIT));
        assert_eq!(orch.beat_visit_count(BEAT_INTRO), 2);
        assert_eq!(orch.beat_visit_count(BEAT_REVISIT), 1);
        assert_eq!(orch.available_choices(), vec![CHOICE_REVISIT_SECRET]);
        assert_eq!(orch.select_choice(CHOICE_REVISIT_SECRET), Ok(None));
    }

    #[test]
    fn deterministic_fnv1a_digest_replay_across_runs() {
        fn run_script() -> (u64, Vec<NarrativeEvent>) {
            let mut orch = NarrativeOrchestrator::new();
            orch.register_episode(sample_prologue_episode());
            orch.start_episode(EP_PROLOGUE).unwrap();
            orch.advance_beat().unwrap();
            orch.step_n(60);
            orch.advance_beat().unwrap();
            orch.start_episode(EP_PROLOGUE).unwrap();
            orch.select_choice(CHOICE_REVISIT_SECRET).unwrap();
            (orch.state_digest(), orch.take_events())
        }

        let (digest_a, events_a) = run_script();
        let (digest_b, events_b) = run_script();
        assert_eq!(digest_a, digest_b);
        assert_eq!(events_a, events_b);
        assert_ne!(digest_a, 0);
    }
}
