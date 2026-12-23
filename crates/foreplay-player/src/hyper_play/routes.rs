// SPDX-License-Identifier: MPL-2.0
//! Connect local owner links from AC_GameplayTags_C and dialogue option
//! events to the stage matcher. Dialogue text and level scripts stay outside.
use super::*;
use foreplay_physics::expedition::Mode;

#[derive(Debug, Deserialize)]
pub(super) struct Links {
    pub schema: String,
    pub traversal: Labels,
    pub routes: BTreeMap<String, Vec<Route>>,
}
#[derive(Debug, Deserialize, Clone)]
pub(super) struct Route {
    pub kind: String,
    pub stage: usize,
    pub quest: String,
    pub tag: String,
}

impl PlayState {
    /// A transition into the locomotion mode emits one listener event.
    /// The matching action tags are the actual AC_PC_QuestManager pin defaults.
    pub fn traversal(&mut self, previous: Mode, current: Mode) {
        if previous == current {
            return;
        }
        let listener = match current {
            Mode::Vaulting => "Traverse",
            Mode::Swimming => "Swim",
            _ => return,
        };
        let target = self.callbacks[listener].clone();
        match self.update(Task::Action, &target, 1) {
            Ok(0) => {}
            Ok(_) => {
                self.settle();
                self.message("Traversal objective updated");
            }
            Err(e) => self.message(e),
        }
    }

    /// One object use fires at most one objective. A counted group needs
    /// distinct actor instances even when every instance has the same tag.
    pub(super) fn route(&mut self, i: usize) -> Result<bool, String> {
        if self.guest_quests {
            return Ok(false);
        }
        self.route_object(i, true)
    }

    pub(super) fn route_room_contact(&mut self, i: usize) -> Result<bool, String> {
        self.route_object(i, false)
    }

    fn route_object(&mut self, i: usize, allow_delivery: bool) -> Result<bool, String> {
        let object = &self.objects[i];
        let Some(routes) = self.routes.get(&i) else {
            return Ok(false);
        };
        let mut actor = self.hero.clone();
        for r in routes {
            if r.kind == "start" || self.used.contains(&(object.node, r.quest.clone(), r.stage)) {
                continue;
            }
            let q = self.play.quests.get(&r.quest).ok_or("unknown quest")?;
            let Some(pos) = actor.progress(&r.quest) else {
                continue;
            };
            if pos.stage != r.stage {
                continue;
            }
            let Some((o, count)) =
                q.stages[r.stage]
                    .objectives
                    .iter()
                    .zip(&pos.counts)
                    .find(|(o, n)| {
                        o.target == r.tag
                            && **n < o.amount.max(1)
                            && (allow_delivery || o.kind != Task::Deliver)
                    })
            else {
                continue;
            };
            let (source, amount) = if o.kind == Task::Deliver {
                let required = o.source.as_ref().ok_or("missing delivery tag")?;
                let quantity = o.amount.max(1) - count;
                let slot = actor
                    .bag
                    .slots
                    .iter()
                    .find(|s| {
                        self.book.items[&s.item_id].tags.contains(required)
                            && actor.bag.count(&s.item_id) >= quantity
                    })
                    .ok_or("Delivery requires the full stack")?;
                (Some(slot.item_id.clone()), quantity)
            } else {
                (None, 1)
            };
            self.play.event(
                &self.book,
                &mut actor,
                &r.quest,
                Event {
                    kind: o.kind,
                    target: &r.tag,
                    amount,
                    source: source.as_deref(),
                },
            )?;
            self.used.insert((object.node, r.quest.clone(), r.stage));
            self.message(if actor.completed(&r.quest) {
                "Quest complete"
            } else {
                "Objective updated"
            });
            self.hero = actor;
            return Ok(true);
        }
        // Only explicit dialogue options can offer a follow-on quest. Eligibility
        // remains governed by Play's quest dependencies and skill requirements.
        for r in routes.iter().filter(|r| r.kind == "start") {
            if self.play.start(&mut actor, &r.quest).is_ok() {
                self.hero = actor;
                self.message("Quest started");
                return Ok(true);
            }
        }
        Ok(false)
    }
}
