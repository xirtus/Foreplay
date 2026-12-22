// SPDX-License-Identifier: MPL-2.0
//! Mirrors the shared quest journal and event fanout in AC_GS_SharedQuestManager
//! and AC_PC_QuestManager (Core/QuestManager). The room host owns the journal.
use super::*;
use foreplay_rpg::hyper_items::play::Progress;
use serde::Serialize;

pub const ROOM_QUEST_LIMIT: usize = 4096;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum RoomQuestAction {
    Contact,
    Overlap,
    Start,
    Abandon,
}

#[derive(Debug, Serialize, Deserialize)]
enum Status {
    Active(Progress),
    Complete,
}

#[derive(Debug)]
pub struct RoomQuestJournal(BTreeMap<String, Status>);

impl PlayState {
    pub(crate) fn set_guest_quests(&mut self, active: bool) -> bool {
        if !active {
            self.room_quests = None;
        }
        std::mem::replace(&mut self.guest_quests, active) != active
    }

    pub fn room_quest_image(&self) -> Result<Vec<u8>, String> {
        let entries: BTreeMap<_, _> = self
            .play
            .quests
            .keys()
            .filter_map(|id| {
                if let Some(progress) = self.hero.progress(id) {
                    Some((id, Status::Active(progress.clone())))
                } else if self.hero.completed(id) {
                    Some((id, Status::Complete))
                } else {
                    None
                }
            })
            .collect();
        let image = serde_json::to_vec(&entries).map_err(|e| e.to_string())?;
        if image.len() > ROOM_QUEST_LIMIT {
            return Err("Shared quest journal is too large".into());
        }
        Ok(image)
    }

    pub fn decode_room_quests(&self, image: &[u8]) -> Result<RoomQuestJournal, String> {
        if image.is_empty() || image.len() > ROOM_QUEST_LIMIT {
            return Err("Invalid shared quest image length".into());
        }
        // Deserialize entries one by one to reject repeated IDs as well as
        // unknown definitions. The image commits only after every row passes.
        struct JournalVisitor;
        impl<'de> serde::de::Visitor<'de> for JournalVisitor {
            type Value = BTreeMap<String, Status>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a quest journal with unique identifiers")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut entries: A,
            ) -> Result<Self::Value, A::Error> {
                let mut result = BTreeMap::new();
                while let Some((id, value)) = entries.next_entry()? {
                    if result.insert(id, value).is_some() {
                        return Err(serde::de::Error::custom("Repeated shared quest"));
                    }
                }
                Ok(result)
            }
        }

        let mut decoder = serde_json::Deserializer::from_slice(image);
        let entries = serde::Deserializer::deserialize_map(&mut decoder, JournalVisitor)
            .map_err(|e| e.to_string())?;
        decoder.end().map_err(|e| e.to_string())?;
        for (id, status) in &entries {
            let quest = self.play.quests.get(id).ok_or("Unknown shared quest")?;
            if !quest
                .required
                .iter()
                .all(|k| matches!(entries.get(k), Some(Status::Complete)))
            {
                return Err("Missing shared quest prerequisite".into());
            }
            if let Status::Active(progress) = status {
                let stage = quest
                    .stages
                    .get(progress.stage)
                    .ok_or("Unknown shared quest stage")?;
                if progress.counts.len() != stage.objectives.len()
                    || stage
                        .objectives
                        .iter()
                        .zip(&progress.counts)
                        .any(|(o, n)| *n > o.amount.max(1))
                    || !stage
                        .objectives
                        .iter()
                        .zip(&progress.counts)
                        .any(|(o, n)| !o.optional && *n < o.amount.max(1))
                {
                    return Err("Invalid shared quest counters".into());
                }
            }
        }
        Ok(RoomQuestJournal(entries))
    }

    pub fn show_room_quests(&mut self, journal: Option<RoomQuestJournal>) {
        self.room_quests = journal;
    }

    pub fn quest_progress(&self, id: &str) -> Option<&Progress> {
        match &self.room_quests {
            Some(journal) => match journal.0.get(id) {
                Some(Status::Active(progress)) => Some(progress),
                _ => None,
            },
            None => self.hero.progress(id),
        }
    }

    pub fn quest_complete(&self, id: &str) -> bool {
        self.room_quests.as_ref().map_or_else(
            || self.hero.completed(id),
            |j| matches!(j.0.get(id), Some(Status::Complete)),
        )
    }

    pub fn room_quest_menu_open(&self) -> bool {
        self.menu == Menu::Quests
    }

    /// The ordinal is valid only within rooms with matching mounted definitions.
    pub fn room_quest_selection(&self, previous: bool, next: bool, slot: u8) -> Option<NodeId> {
        let len = self.play.quests.len();
        if !self.room_quest_menu_open() || len == 0 {
            return None;
        }
        let mut cursor = self.cursor.min(len - 1);
        cursor = (cursor + len + usize::from(next) - usize::from(previous)) % len;
        if (1..=9).contains(&slot) {
            cursor = cursor / 9 * 9 + usize::from(slot - 1);
        }
        if cursor >= len {
            return None;
        }
        NodeId::new(u32::try_from(cursor).ok()?.checked_add(1)?, 1)
    }

    pub fn room_quest_contact(&self, feet: Vec3) -> Option<NodeId> {
        let index = self.nearest_room_object(feet)?;
        let object = &self.objects[index];
        match object.kind {
            Kind::Objective => Some(object.node),
            Kind::Fixture(i) if self.routes.contains_key(&index) && self.quest_fixture(i) => {
                Some(object.node)
            }
            _ => None,
        }
    }

    pub fn room_quest_overlaps(&self, feet: Vec3) -> impl Iterator<Item = NodeId> + '_ {
        self.objects
            .iter()
            .filter(move |o| overlap(o, feet))
            .map(|o| o.node)
    }

    pub(crate) fn collect_for_room_quests(&mut self, node: NodeId) -> Result<(), String> {
        let i = self.pickup_index(node)?;
        if let Kind::Pickup(id, quantity) = self.objects[i].kind.clone() {
            let before = self.hero.clone();
            if let Err(err) = self.item_event(Task::Collect, &id, quantity) {
                self.hero = before;
                return Err(err);
            }
            self.settle();
        }
        self.mark_taken(node)
    }

    pub(crate) fn accept_room_quest(
        &mut self,
        feet: Vec3,
        target: NodeId,
        action: RoomQuestAction,
    ) -> Result<(), String> {
        match action {
            RoomQuestAction::Start | RoomQuestAction::Abandon => {
                let id = (target.generation.get() == 1)
                    .then(|| target.index.checked_sub(1))
                    .flatten()
                    .and_then(|i| self.play.quests.keys().nth(i as usize))
                    .ok_or("Unknown shared quest selection")?
                    .clone();
                if matches!(action, RoomQuestAction::Start) {
                    self.play.start(&mut self.hero, &id)?;
                    self.message("Shared quest started");
                } else {
                    self.play.abandon(&mut self.hero, &id)?;
                    self.used.retain(|(_, quest, _)| quest != &id);
                    self.message("Shared quest abandoned");
                }
            }
            RoomQuestAction::Contact | RoomQuestAction::Overlap => {
                let i = if matches!(action, RoomQuestAction::Overlap) {
                    self.objects
                        .iter()
                        .position(|o| o.node == target && overlap(o, feet))
                        .ok_or("Shared quest overlap is out of range")?
                } else {
                    if self.room_quest_contact(feet) != Some(target) {
                        return Err("Shared quest contact is out of range".into());
                    }
                    self.nearest_room_object(feet).ok_or("No quest contact")?
                };
                let advanced = match self.objects[i].kind.clone() {
                    Kind::Objective => self.route_room_contact(i)?,
                    Kind::Fixture(fixture) => self.operate_quest_contact(i, fixture)?,
                    Kind::Area(id) => {
                        self.play.start(&mut self.hero, &id)?;
                        self.message("Shared quest started");
                        true
                    }
                    Kind::Discover(tag) => self.update(Task::Discover, &tag, 1)? > 0,
                    _ => false,
                };
                if !advanced {
                    return Err("No matching shared objective".into());
                }
                self.settle();
            }
        }
        Ok(())
    }
}

fn overlap(object: &Object, feet: Vec3) -> bool {
    matches!(object.kind, Kind::Area(_) | Kind::Discover(_))
        && feet.distance_squared(object.pos) <= 9.
}
