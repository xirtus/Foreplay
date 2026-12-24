use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::Component;
use foreplay_abilities::{GameplayTag, GameplayTagContainer};
use serde::{Deserialize, Serialize};

use crate::{Inventory, ItemStack, RpgError, SaveLedger};

/// Single tracked objective within a quest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestObjective {
    pub id: String,
    pub description: String,
    pub required_count: u32,
    #[serde(default)]
    pub current_count: u32,
}

impl QuestObjective {
    pub fn is_complete(&self) -> bool {
        self.current_count >= self.required_count
    }
}

/// Rewards granted upon completing a quest.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestReward {
    pub xp: u64,
    pub gold: u64,
    #[serde(default)]
    pub items: Vec<ItemStack>,
    #[serde(default)]
    pub grant_tags: Vec<String>,
}

/// Static definition of a multi-objective quest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestDef {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub prerequisites: Vec<String>,
    #[serde(default)]
    pub objectives: Vec<QuestObjective>,
    #[serde(default)]
    pub reward: QuestReward,
}

/// Lifecycle state of a tracked quest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuestStatus {
    Available,
    Active,
    Completed,
}

/// Runtime quest entry inside `QuestLog`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestState {
    pub def: QuestDef,
    pub status: QuestStatus,
}

/// Per-entity quest log component tracking prerequisites, active objectives, and completions.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestLog {
    pub quests: BTreeMap<String, QuestState>,
    pub completed_ids: BTreeSet<String>,
}

impl QuestLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_completed(&self, quest_id: &str) -> bool {
        self.completed_ids.contains(quest_id)
    }

    pub fn is_active(&self, quest_id: &str) -> bool {
        self.quests
            .get(quest_id)
            .is_some_and(|q| q.status == QuestStatus::Active)
    }

    /// Accepts a quest if all prerequisites are completed and it is not already tracked.
    pub fn accept(&mut self, def: QuestDef) -> Result<(), RpgError> {
        if self.quests.contains_key(&def.id) || self.completed_ids.contains(&def.id) {
            return Err(RpgError::QuestAlreadyTracked(def.id));
        }
        for prereq in &def.prerequisites {
            if !self.completed_ids.contains(prereq) {
                return Err(RpgError::MissingPrerequisite(def.id, prereq.clone()));
            }
        }
        let id = def.id.clone();
        self.quests.insert(
            id,
            QuestState {
                def,
                status: QuestStatus::Active,
            },
        );
        Ok(())
    }

    /// Advances an objective counter and returns `true` if all objectives in the quest are now complete.
    pub fn advance_objective(
        &mut self,
        quest_id: &str,
        objective_id: &str,
        delta: u32,
    ) -> Result<bool, RpgError> {
        let state = self
            .quests
            .get_mut(quest_id)
            .ok_or_else(|| RpgError::UnknownQuest(quest_id.to_string()))?;
        if state.status != QuestStatus::Active {
            return Err(RpgError::QuestNotActive(quest_id.to_string()));
        }
        let obj = state
            .def
            .objectives
            .iter_mut()
            .find(|o| o.id == objective_id)
            .ok_or_else(|| {
                RpgError::UnknownObjective(quest_id.to_string(), objective_id.to_string())
            })?;
        obj.current_count = obj
            .current_count
            .saturating_add(delta)
            .min(obj.required_count);
        Ok(state.def.objectives.iter().all(QuestObjective::is_complete))
    }

    /// Completes an active quest whose objectives are all satisfied and returns its `QuestReward`.
    pub fn complete(&mut self, quest_id: &str) -> Result<QuestReward, RpgError> {
        let state = self
            .quests
            .get_mut(quest_id)
            .ok_or_else(|| RpgError::UnknownQuest(quest_id.to_string()))?;
        if state.status != QuestStatus::Active {
            return Err(RpgError::QuestNotActive(quest_id.to_string()));
        }
        if !state.def.objectives.iter().all(QuestObjective::is_complete) {
            return Err(RpgError::QuestIncomplete(quest_id.to_string()));
        }
        state.status = QuestStatus::Completed;
        self.completed_ids.insert(quest_id.to_string());
        Ok(state.def.reward.clone())
    }
}

/// Condition gating a branching dialogue choice.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DialogueCondition {
    HasTag(String),
    HasItem { item_id: String, min_quantity: u32 },
    QuestCompleted(String),
    QuestActive(String),
    LedgerFlagSet(String),
}

/// Read-only world context passed to `DialogueGraph` when evaluating choice availability.
#[derive(Debug)]
pub struct DialogueContext<'a> {
    pub actor_tags: &'a GameplayTagContainer,
    pub inventory: &'a Inventory,
    pub quests: &'a QuestLog,
    pub ledger: &'a SaveLedger,
}

impl DialogueCondition {
    pub fn is_satisfied(&self, ctx: &DialogueContext<'_>) -> bool {
        match self {
            Self::HasTag(tag) => ctx.actor_tags.has_tag(&GameplayTag::new(tag)),
            Self::HasItem {
                item_id,
                min_quantity,
            } => ctx.inventory.count(item_id) >= *min_quantity,
            Self::QuestCompleted(qid) => ctx.quests.is_completed(qid),
            Self::QuestActive(qid) => ctx.quests.is_active(qid),
            Self::LedgerFlagSet(key) => ctx.ledger.has_granted(key),
        }
    }
}

/// Single selectable branch within a `DialogueNode`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueChoice {
    pub id: String,
    pub text: String,
    pub next_node: Option<String>,
    #[serde(default)]
    pub conditions: Vec<DialogueCondition>,
    #[serde(default)]
    pub set_ledger_key: Option<String>,
}

/// Single dialogue graph node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueNode {
    pub id: String,
    pub speaker: String,
    pub text: String,
    #[serde(default)]
    pub choices: Vec<DialogueChoice>,
}

/// Condition-gated branching dialogue graph.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueGraph {
    pub nodes: BTreeMap<String, DialogueNode>,
}

impl DialogueGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(&mut self, node: DialogueNode) {
        self.nodes.insert(node.id.clone(), node);
    }

    /// Returns all choices on `node_id` whose conditions are satisfied by `ctx`.
    pub fn available_choices(
        &self,
        node_id: &str,
        ctx: &DialogueContext<'_>,
    ) -> Result<Vec<&DialogueChoice>, RpgError> {
        let node = self
            .nodes
            .get(node_id)
            .ok_or_else(|| RpgError::UnknownDialogueNode(node_id.to_string()))?;
        Ok(node
            .choices
            .iter()
            .filter(|c| c.conditions.iter().all(|cond| cond.is_satisfied(ctx)))
            .collect())
    }

    /// Selects a validated choice, recording any `set_ledger_key` idempotently and returning `next_node`.
    pub fn select_choice(
        &self,
        node_id: &str,
        choice_id: &str,
        actor_tags: &GameplayTagContainer,
        inventory: &Inventory,
        quests: &QuestLog,
        ledger: &mut SaveLedger,
    ) -> Result<Option<String>, RpgError> {
        let (next_node, ledger_key) = {
            let ctx = DialogueContext {
                actor_tags,
                inventory,
                quests,
                ledger,
            };
            let choices = self.available_choices(node_id, &ctx)?;
            let choice = choices
                .into_iter()
                .find(|c| c.id == choice_id)
                .ok_or_else(|| {
                    RpgError::UnavailableDialogueChoice(node_id.to_string(), choice_id.to_string())
                })?;
            (choice.next_node.clone(), choice.set_ledger_key.clone())
        };
        if let Some(key) = ledger_key {
            ledger.grant_once(key);
        }
        Ok(next_node)
    }
}
