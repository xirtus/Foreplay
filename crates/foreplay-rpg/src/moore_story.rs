// SPDX-License-Identifier: MPL-2.0
//! Local, label-free adaptation of the SmallWorld harvest, collection and
//! escort paths. Mirrors BP_Harvestable_Master::EventGraph and
//! BP_InGamePlayerController::{QuestItemTaken, Waypoint Entered, FinishQuest}.
//! Hosts decide reachability and feed confirmed arrivals, never raw transforms.
use crate::quest::{DialogueChoice, DialogueCondition, DialogueGraph, DialogueNode};
use crate::{
    Inventory, ItemCatalog, ItemCategory, ItemDef, ItemRarity, QuestDef, QuestLog, QuestObjective,
    QuestReward, SaveLedger,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

mod profile;
pub use profile::{Binding, Prompt, Reply, Route, Site, StoryProfile, Task, Tier};
#[cfg(test)]
mod tests;

/// Instance IDs are scoped to one level variant. Logical role IDs can be
/// reused between level variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Choice {
    Leave,
    Accept,
    Invite,
    Finish,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Event {
    /// A speaker spawn, identified by level-local instance.
    Talk(u32),
    Reply(u16),
    /// The optional second instance must also be inside the waypoint.
    Enter {
        place: u32,
        companion: Option<u32>,
    },
    Take(u32),
    Wait(u32),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Offered,
    Visit,
    Collect,
    Recruit,
    Escort,
    Return,
    Finished,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Opened(u16),
    Closed,
    Started(u16),
    Following(u16),
    Advanced(u16),
    Received { units: u32, credited: bool },
    Paid { xp: u64, gold: u64 },
    Elapsed,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conversation {
    pub step: u16,
    /// Simulation seconds remaining until choices unlock or follow-up closes.
    pub seconds: u32,
    pub followup: bool,
}
#[derive(Debug, Clone, PartialEq)]
struct Journal {
    quests: QuestLog,
    wallet: SaveLedger,
    bag: Inventory,
    depleted: BTreeMap<u32, u64>,
    now: u64,
    follower: Option<u16>,
    marker: Option<u16>,
    line: Option<Conversation>,
}
/// A deterministic local story session. Clone for rollback or replay a
/// recorded sequence of accepted events against the same verified profile.
#[derive(Debug, Clone)]
pub struct Story {
    profile: StoryProfile,
    graph: DialogueGraph,
    catalog: ItemCatalog,
    tier: usize,
    state: Journal,
}
const FOOD: &str = "orchard-fruit";
impl Story {
    /// A host-granted harvest tier (zero means untrained) must meet its
    /// skill threshold. A high skill alone grants no perk.
    pub fn new(
        profile: StoryProfile,
        skill: u16,
        tier: usize,
        capacity: f64,
    ) -> Result<Self, String> {
        let graph = profile.compile()?;
        if !capacity.is_finite()
            || capacity < 0.
            || tier > profile.tiers.len()
            || tier > 0 && skill < profile.tiers[tier - 1].minimum
        {
            return Err("Invalid capacity or harvest tier".into());
        }
        let mut catalog = ItemCatalog::new();
        catalog.register(ItemDef {
            id: FOOD.into(),
            name: "Orchard fruit".into(),
            category: ItemCategory::Quest,
            rarity: ItemRarity::Common,
            max_stack: 65535,
            weight: profile.weight,
            equip_slot: None,
            equip_effects: vec![],
            granted_ability: None,
        });
        Ok(Self {
            profile,
            graph,
            catalog,
            tier,
            state: Journal {
                quests: QuestLog::new(),
                wallet: SaveLedger::new(),
                bag: Inventory::new(1, capacity),
                depleted: BTreeMap::new(),
                now: 0,
                follower: None,
                marker: None,
                line: None,
            },
        })
    }
    pub fn profile(&self) -> &StoryProfile {
        &self.profile
    }
    pub fn wallet(&self) -> &SaveLedger {
        &self.state.wallet
    }
    pub fn fruit(&self) -> u32 {
        self.state.bag.count(FOOD)
    }
    pub fn quest_log(&self) -> &QuestLog {
        &self.state.quests
    }
    pub fn conversation(&self) -> Option<Conversation> {
        self.state.line
    }
    pub fn follower(&self) -> Option<u16> {
        self.state.follower
    }
    pub fn marker(&self) -> Option<u16> {
        self.state.marker
    }
    /// Remaining seconds. Loose pickups use u64::MAX until a new playthrough.
    pub fn remaining(&self, instance: u32) -> Option<u64> {
        let at = *self.state.depleted.get(&instance)?;
        Some(if at == u64::MAX {
            at
        } else {
            at - self.state.now
        })
    }
    pub fn phase(&self, id: u16) -> Option<Phase> {
        self.profile.routes.iter().find(|q| q.id == id)?;
        let Some(log) = self.state.quests.quests.get(&id.to_string()) else {
            return Some(Phase::Offered);
        };
        Some(
            match log
                .def
                .objectives
                .iter()
                .find(|o| !o.is_complete())
                .map(|o| o.id.as_str())
            {
                Some("visit") => Phase::Visit,
                Some("collect") => Phase::Collect,
                Some("recruit") => Phase::Recruit,
                Some("escort") => Phase::Escort,
                Some("return") => Phase::Return,
                _ => Phase::Finished,
            },
        )
    }
    fn site(&self, id: u32) -> Result<Binding, String> {
        self.profile
            .sites
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.binding)
            .ok_or_else(|| "Unknown actor".into())
    }
    pub fn replies(&self) -> &[Reply] {
        let Some(Conversation {
            step,
            seconds: 0,
            followup: false,
        }) = self.state.line
        else {
            return &[];
        };
        self.profile
            .routes
            .iter()
            .flat_map(Route::prompts)
            .find(|p| p.step == step)
            .map_or(&[], |p| &p.choices)
    }
    /// Invalid or premature input leaves every meter, timer and grant intact.
    pub fn apply(&mut self, event: Event) -> Result<Outcome, String> {
        if let Event::Wait(secs) = event {
            let next = self
                .state
                .now
                .checked_add(u64::from(secs))
                .filter(|n| *n < u64::MAX - u64::from(u32::MAX))
                .ok_or("Clock overflow")?;
            self.state.now = next;
            self.state.depleted.retain(|_, due| *due > next);
            if let Some(line) = &mut self.state.line {
                line.seconds = line.seconds.saturating_sub(secs);
                if line.followup && line.seconds == 0 {
                    self.state.line = None;
                }
            }
            return Ok(Outcome::Elapsed);
        }
        if let Event::Reply(id) = event {
            return self.reply(id);
        }
        if self.state.line.is_some() {
            return Err("Finish the conversation first".into());
        }
        match event {
            Event::Talk(actor) => {
                let Binding::Speaker(who) = self.site(actor)? else {
                    return Err("Expected speaker".into());
                };
                let line = self
                    .profile
                    .routes
                    .iter()
                    .find_map(|q| match self.phase(q.id)? {
                        Phase::Offered if q.giver == who => Some(&q.offer),
                        Phase::Return if q.giver == who => Some(&q.turn_in),
                        Phase::Recruit if q.subject() == Some(who) => q.invite.as_ref(),
                        _ => None,
                    })
                    .ok_or("No eligible conversation")?;
                self.state.line = Some(Conversation {
                    step: line.step,
                    seconds: line.seconds,
                    followup: false,
                });
                Ok(Outcome::Opened(line.step))
            }
            Event::Take(actor) => {
                let fruit = match self.site(actor)? {
                    Binding::Fruit(_) => true,
                    Binding::Loose(true) => false,
                    _ => return Err("Expected a pickup".into()),
                };
                if self.state.depleted.contains_key(&actor) {
                    return Err("Already collected".into());
                }
                let units = if fruit && self.tier > 0 {
                    self.profile.tiers[self.tier - 1].quantity
                } else {
                    1
                };
                let quest = self
                    .profile
                    .routes
                    .iter()
                    .find(|q| self.phase(q.id) == Some(Phase::Collect));
                self.state
                    .bag
                    .add_item(FOOD, units, &self.catalog)
                    .map_err(|e| e.to_string())?;
                let due = if fruit {
                    self.state.now + u64::from(self.profile.regrow)
                } else {
                    u64::MAX
                };
                self.state.depleted.insert(actor, due);
                if let Some(q) = quest {
                    // One QuestItemTaken event per successful insertion, even
                    // when the selected perk multiplies the stack size.
                    self.state
                        .quests
                        .advance_objective(&q.id.to_string(), "collect", 1)
                        .expect("validated collect objective");
                }
                Ok(Outcome::Received {
                    units,
                    credited: quest.is_some(),
                })
            }
            Event::Enter { place, companion } => {
                let Binding::Place(id) = self.site(place)? else {
                    return Err("Expected a waypoint".into());
                };
                let escort = companion.map(|n| self.site(n)).transpose()?;
                let (q, goal) = self
                    .profile
                    .routes
                    .iter()
                    .find_map(|q| match (self.phase(q.id)?, q.task) {
                        (Phase::Visit, _) if q.visit == id && escort.is_none() => {
                            Some((q, "visit"))
                        }
                        (Phase::Escort, Task::Escort { actor, place })
                            if id == place
                                && self.state.follower == Some(actor)
                                && escort == Some(Binding::Speaker(actor)) =>
                        {
                            Some((q, "escort"))
                        }
                        _ => None,
                    })
                    .ok_or("Missing objective or companion")?;
                self.state
                    .quests
                    .advance_objective(&q.id.to_string(), goal, 1)
                    .map_err(|e| e.to_string())?;
                Ok(Outcome::Advanced(q.id))
            }
            _ => unreachable!(),
        }
    }
    fn reply(&mut self, id: u16) -> Result<Outcome, String> {
        let r = *self
            .replies()
            .iter()
            .find(|r| r.id == id)
            .ok_or("No available reply")?;
        let step = self.state.line.ok_or("No prompt")?.step;
        let q = self
            .profile
            .routes
            .iter()
            .find(|q| q.prompts().any(|p| p.step == step))
            .ok_or("Unknown dialogue")?;
        let mut next = self.state.clone();
        let target = self
            .graph
            .select_choice(
                &step.to_string(),
                &id.to_string(),
                &Default::default(),
                &next.bag,
                &next.quests,
                &mut next.wallet,
            )
            .map_err(|e| e.to_string())?;
        let followup = target
            .as_deref()
            .map(str::parse::<u16>)
            .transpose()
            .map_err(|_| "Broken dialogue identity")?;
        next.line = followup.map(|step| Conversation {
            step,
            seconds: r.delay,
            followup: true,
        });
        let key = q.id.to_string();
        let result = match r.act {
            Choice::Leave => Outcome::Closed,
            Choice::Accept => {
                next.quests
                    .accept(q.definition())
                    .map_err(|e| e.to_string())?;
                if r.marker.is_some() {
                    next.marker = r.marker;
                }
                Outcome::Started(q.id)
            }
            Choice::Invite => {
                let subject = q.subject().ok_or("Missing follower")?;
                next.quests
                    .advance_objective(&key, "recruit", 1)
                    .map_err(|e| e.to_string())?;
                next.follower = Some(subject);
                Outcome::Following(subject)
            }
            Choice::Finish => {
                next.quests
                    .advance_objective(&key, "return", 1)
                    .map_err(|e| e.to_string())?;
                let payout = next.quests.complete(&key).map_err(|e| e.to_string())?;
                if !next.wallet.grant_once(format!("paid/{key}")) {
                    return Err("Duplicate payout".into());
                }
                next.wallet.gold += payout.gold;
                next.wallet.xp += payout.xp;
                if q.subject().is_some() {
                    next.follower = None;
                    next.marker = None;
                }
                Outcome::Paid {
                    xp: payout.xp,
                    gold: payout.gold,
                }
            }
        };
        self.state = next;
        Ok(result)
    }
}
