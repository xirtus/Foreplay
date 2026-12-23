// SPDX-License-Identifier: MPL-2.0
//! Read-only projections of F_Quest_Objective, AC_PC_QuestManager route
//! events, AC_Crafting and placed vendor inventories. Markers identify
//! destinations, not paths. All distances are measured in Foreplay metres.
use super::*;
use foreplay_rpg::hyper_items::Recipe;

#[derive(Debug, Clone, PartialEq)]
pub struct Guidance {
    pub title: String,
    pub detail: String,
    pub destination: String,
    pub position: Option<Vec3>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecipeInspection {
    pub title: String,
    pub detail: String,
    pub lines: Vec<String>,
}

impl Guidance {
    fn new(title: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            detail: detail.into(),
            destination: String::new(),
            position: None,
        }
    }
    fn at(mut self, position: Vec3, destination: impl Into<String>) -> Self {
        self.position = Some(position);
        self.destination = destination.into();
        self
    }
    fn distance(&self, feet: Vec3) -> f32 {
        self.position
            .map_or(f32::INFINITY, |p| p.distance_squared(feet))
    }
}

// Inventory requirements are combined in the same way as Workshop's
// registry. Recipe rows may repeat the same item in separate input slots.
pub(super) fn requirements(r: &Recipe) -> Vec<(&str, u32)> {
    let mut need: Vec<(&str, u32)> = Vec::with_capacity(r.inputs.len());
    for input in &r.inputs {
        let Some(key) = input.id.as_deref() else {
            continue;
        };
        if let Some((_, n)) = need.iter_mut().find(|(id, _)| *id == key) {
            *n += input.quantity;
        } else {
            need.push((key, input.quantity));
        }
    }
    need
}
impl PlayState {
    fn station_name(&self, i: usize) -> String {
        self.bindings
            .benches
            .iter()
            .find(|(_, tag)| tag.as_str() == self.station(Some(i)))
            .and_then(|(cls, _)| {
                cls.strip_prefix("BP_Interact_Location_Child_")?
                    .strip_suffix("_C")
            })
            .map_or_else(|| "Craft station".into(), |s| s.replace('_', " "))
    }

    /// The same preflight as confirming All, using a copy and the live bag.
    /// Includes queue, weight, freed slots and stack limits. No XP mutation.
    pub fn recipe_inspection(&self) -> Option<RecipeInspection> {
        let Menu::Craft(bench) = self.menu else {
            return None;
        };
        let choices = self.choices();
        let key = choices.get(self.cursor)?;
        let recipe = &self.book.recipes[key];
        let title = format!(
            "{} x {}",
            self.label(recipe.output.id.as_deref()?),
            recipe.output.quantity
        );
        let projection = self.work.as_ref().map(|_| self.after_orders(bench));
        let bag = projection
            .as_ref()
            .and_then(|v| v.as_ref().ok())
            .map_or(self.craft_bag(bench), |h| &h.bag);
        let mut missing = false;
        let lines = requirements(recipe)
            .into_iter()
            .map(|(k, n)| {
                let have = bag.count(k);
                let mut line = format!("{}  {have}/{n}", self.label(k));
                if have < n {
                    missing = true;
                    line.push_str(&format!("  need {}", n - have));
                }
                line
            })
            .collect();
        let state = if self.unlit(bench) && (!missing || self.work.is_some()) {
            "Off / K to ignite".into()
        } else if let Some(job) = &self.work {
            format!(
                "{} {:.1}s",
                if &job.recipe == key {
                    "Working"
                } else if let Some(Err(reason)) = &projection {
                    reason
                } else if missing {
                    "Need supplies"
                } else {
                    "Ready to queue"
                },
                f64::from(job.ticks) / 120.
            )
        } else if missing {
            "Missing inputs".into()
        } else {
            let count = |quantity| {
                let mut preview = self.hero.clone();
                preview.bag = self.craft_bag(bench).clone();
                preview.craft(
                    &self.book,
                    key,
                    quantity,
                    Some(self.station(bench)),
                    recipe.seconds * f64::from(recipe.queue),
                )
            };
            match count(Quantity::All) {
                Ok(n) => format!("Ready {n}/{}", recipe.queue),
                Err(_) if count(Quantity::One).is_ok() => "Single only".into(),
                Err(_) => "Check capacity".into(),
            }
        };
        let station = bench.map_or_else(|| "Portable".to_owned(), |i| self.station_name(i));
        let xp = recipe.xp.iter().map(|v| v.value).sum::<f64>();
        let detail = format!("{station} / {:.1}s / {xp:.1} XP / {state}", recipe.seconds);
        Some(RecipeInspection {
            title,
            detail,
            lines,
        })
    }

    /// Returns a live marker for the selected quest or recipe, otherwise the
    /// closest unfinished stage. A nearby starter is offered only when idle.
    pub fn guidance(&self, feet: Vec3) -> Option<Guidance> {
        if !feet.is_finite() || self.story.active() {
            return None;
        }
        match self.menu {
            Menu::Craft(_) => {
                let choices = self.choices();
                return self.recipe_hint(feet, choices.get(self.cursor)?);
            }
            Menu::Quests => {
                let id = self.play.quests.keys().nth(self.cursor)?;
                return self.quest_hint(feet, id);
            }
            _ => {}
        }
        let closest = |a: &Guidance, b: &Guidance| a.distance(feet).total_cmp(&b.distance(feet));
        if let Some(h) = self
            .play
            .quests
            .keys()
            .filter(|id| self.quest_progress(id).is_some())
            .filter_map(|id| self.quest_hint(feet, id))
            .min_by(closest)
        {
            return Some(h);
        }
        self.play
            .quests
            .keys()
            .filter(|id| !self.quest_complete(id))
            .filter_map(|id| self.quest_hint(feet, id))
            .filter(|h| h.distance(feet) <= 70. * 70.)
            .min_by(closest)
    }

    fn nearest(&self, feet: Vec3, test: impl Fn(usize, &Kind) -> bool) -> Option<usize> {
        self.objects
            .iter()
            .enumerate()
            .filter(|(i, o)| test(*i, &o.kind) && !self.taken(o.node))
            .min_by(|(_, a), (_, b)| {
                a.pos
                    .distance_squared(feet)
                    .total_cmp(&b.pos.distance_squared(feet))
            })
            .map(|(i, _)| i)
    }

    fn quest_hint(&self, feet: Vec3, id: &str) -> Option<Guidance> {
        let q = &self.play.quests[id];
        let title = self.description(id);
        if self.quest_complete(id) {
            return Some(Guidance::new(title, "Complete"));
        }
        let Some(progress) = self.quest_progress(id) else {
            if let Some(k) = q.required.iter().find(|k| !self.quest_complete(k)) {
                return Some(Guidance::new(
                    title,
                    format!("First complete {}", self.description(k)),
                ));
            }
            if let Some((_, n)) = q
                .levels
                .iter()
                .find(|(k, n)| self.hero.levels.get(*k).copied().unwrap_or(0) < **n)
            {
                return Some(Guidance::new(title, format!("Requires level {n}")));
            }
            if let Some(i) = self.nearest(feet, |_, k| matches!(k,Kind::Area(a) if a==id)) {
                return Some(
                    Guidance::new(title, "Enter the marked area to begin")
                        .at(self.objects[i].pos, "Quest area"),
                );
            }
            if let Some(i) = self.route_target(feet, id, 0, None) {
                let direct = self.routes[&i]
                    .iter()
                    .any(|r| r.quest == id && r.kind == "start");
                let msg = if direct {
                    "Speak to the contact to begin"
                } else {
                    "Talk to the guide or start in Quests"
                };
                return Some(Guidance::new(title, msg).at(self.objects[i].pos, "Quest contact"));
            }
            let start = Guidance::new(title, "Select in Quests to begin");
            // The supply order is accepted through the journal. Keep that
            // suggestion local to the return contact's district.
            if !q.required.is_empty()
                && let Some(i) = self.routes.iter().find_map(|(i, links)| {
                    links
                        .iter()
                        .any(|r| r.quest == id && r.stage + 1 == q.stages.len())
                        .then_some(*i)
                })
            {
                return Some(start.at(self.objects[i].pos, "Return contact"));
            }
            return Some(start);
        };
        let stage = &q.stages[progress.stage];
        let (objective, n) = stage
            .objectives
            .iter()
            .zip(&progress.counts)
            .find(|(o, n)| !o.optional && **n < o.amount.max(1))?;
        let tag = &objective.target;
        let amount = objective.amount.max(1);
        let title = format!("{title}  {n}/{amount}");
        let matched = |id: &str| self.bindings.tags[id].contains(tag);
        let hint = match objective.kind {
            Task::Craft => {
                let (key, _) = self.book.recipes.iter().find(|(k, r)| {
                    self.hero.knows(&self.book, k) && r.output.id.as_deref().is_some_and(matched)
                })?;
                let mut hint = self.recipe_hint(feet, key)?;
                hint.title = title;
                hint
            }
            Task::Collect | Task::Equip => {
                if objective.kind == Task::Equip
                    && let Some(item) = self.hero.bag.slots.iter().find(|s| matched(&s.item_id))
                {
                    return Some(Guidance::new(
                        title,
                        format!("Equip {} in Inventory", self.label(&item.item_id)),
                    ));
                }
                let order = stage.objectives.len() > 1
                    && stage.objectives.iter().all(|o| o.kind == Task::Collect);
                self.source_hint(feet, title, matched, order)
            }
            Task::Discover => {
                let i = self.nearest(feet, |_, k| matches!(k,Kind::Discover(s) if s==tag))?;
                Guidance::new(title, "Enter the marked area").at(self.objects[i].pos, "Discovery")
            }
            Task::Action
                if tag == &self.callbacks["Traverse"] || tag == &self.callbacks["Swim"] =>
            {
                // These events have no target actor. Offer tested landmarks
                // relative to the loaded quest giver in the starter district.
                let swim = tag == &self.callbacks["Swim"];
                let mut h = Guidance::new(
                    title,
                    if swim {
                        "Enter deep water at the coast"
                    } else {
                        "Vault over a low obstacle"
                    },
                );
                if let Some(i) = self.route_target(feet, id, 0, None) {
                    let p = self.objects[i].pos;
                    h = if swim {
                        h.at(p + Vec3::new(24., -8.9, -107.3), "Shoreline")
                    } else {
                        h.at(p + Vec3::new(0.55, -2.44, -29.25), "Low stand")
                    };
                }
                h
            }
            _ => {
                let Some(i) = self.route_target(feet, id, progress.stage, Some(tag)) else {
                    return Some(Guidance::new(title, "No matching contact on this map"));
                };
                let (verb, where_) = match self.objects[i].kind {
                    Kind::Chest => ("Open the chest", "Chest"),
                    Kind::Fixture(_) => ("Operate the control", "Control"),
                    _ if objective.kind == Task::Deliver => {
                        ("Hand over the full stack", "Recipient")
                    }
                    _ if stage.objectives.len() > 1 && objective.kind == Task::Action => {
                        ("Use the practice marker", "Practice")
                    }
                    _ => ("Speak to the marked contact", "Contact"),
                };
                let pos = self.objects[i].pos;
                let remote = feet.distance_squared(pos) > 140. * 140.
                    && q.stages[0]
                        .objectives
                        .iter()
                        .all(|o| o.kind == Task::Collect);
                Guidance::new(title, verb).at(
                    pos,
                    if remote {
                        "Exploration and Narrative"
                    } else {
                        where_
                    },
                )
            }
        };
        Some(hint)
    }

    fn route_target(&self, feet: Vec3, id: &str, stage: usize, tag: Option<&str>) -> Option<usize> {
        // Some starters also have a first-stage action on another actor.
        // Until accepted, direct the player to the actual quest giver.
        let starter = tag.is_none()
            && self
                .routes
                .values()
                .flatten()
                .any(|r| r.quest == id && r.kind == "start");
        self.routes
            .iter()
            .filter(|(i, links)| {
                links.iter().any(|r| {
                    r.quest == id
                        && r.stage == stage
                        && tag.map_or(
                            if starter {
                                r.kind == "start"
                            } else {
                                r.kind == "action"
                            },
                            |t| r.kind != "start" && r.tag == t,
                        )
                }) && !self
                    .used
                    .iter()
                    .any(|(node, q, s)| *node == self.objects[**i].node && q == id && *s == stage)
            })
            .map(|(i, _)| *i)
            .min_by(|i, j| {
                self.objects[*i]
                    .pos
                    .distance_squared(feet)
                    .total_cmp(&self.objects[*j].pos.distance_squared(feet))
            })
    }
    fn recipe_hint(&self, feet: Vec3, key: &str) -> Option<Guidance> {
        let r = &self.book.recipes[key];
        let name = self.label(r.output.id.as_deref()?);
        let title = format!("Craft {name}");
        if let Some(job) = &self.work {
            return Some(Guidance::new(
                title,
                format!(
                    "{} / {:.1}s remaining",
                    if job.held.is_empty() {
                        "Stay at station"
                    } else {
                        "E to collect output"
                    },
                    f64::from(job.ticks) / 120.
                ),
            ));
        }
        let bench = match self.menu {
            Menu::Craft(i) => i,
            _ => None,
        };
        if let Some((k, _)) = requirements(r)
            .into_iter()
            .find(|(k, n)| self.craft_bag(bench).count(k) < *n)
        {
            if self.station_stock(bench) && self.hero.bag.count(k) > 0 {
                return Some(Guidance::new(
                    title,
                    format!("E outside to store {}", self.label(k)),
                ));
            }
            let hint = self.source_hint(feet, title.clone(), |id| id == k, false);
            if let Some(i) = self.nearest(feet, |i, kind| {
                matches!(kind, Kind::Chest | Kind::Bench(_))
                    && self.store_stock(i).is_some_and(|bag| bag.count(k) > 0)
            }) && (hint.destination != "Pickup"
                || self.objects[i].pos.distance_squared(feet) < hint.distance(feet))
            {
                let destination = if matches!(self.objects[i].kind, Kind::Bench(_)) {
                    "E supplies"
                } else {
                    "Storage"
                };
                return Some(
                    Guidance::new(title, format!("Withdraw {}", self.label(k)))
                        .at(self.objects[i].pos, destination),
                );
            }
            return Some(hint);
        }
        let h = Guidance::new(title, format!("Craft {} x {name}", r.output.quantity));
        if r.stations.is_empty() || r.stations.contains(&self.bindings.portable) {
            return Some(h);
        }
        let i = self.nearest(
            feet,
            |_, k| matches!(k,Kind::Bench(t) if r.stations.contains(t)),
        )?;
        Some(h.at(self.objects[i].pos, self.station_name(i)))
    }

    fn source_hint(
        &self,
        feet: Vec3,
        title: String,
        matched: impl Fn(&str) -> bool,
        order: bool,
    ) -> Guidance {
        let pickup = || {
            let i = self.nearest(feet, |_, k| matches!(k,Kind::Pickup(id,_) if matched(id)))?;
            let Kind::Pickup(ref id, _) = self.objects[i].kind else {
                return None;
            };
            Some(
                Guidance::new(&title, format!("Collect {}", self.label(id)))
                    .at(self.objects[i].pos, "Pickup"),
            )
        };
        if !order && let Some(h) = pickup() {
            return h;
        }
        let mut best = None;
        for (i, shop) in &self.shops {
            for s in &shop.slots {
                let id = &s.item_id;
                if !matched(id) || !self.play.items[id].sell {
                    continue;
                }
                if !self.book.items[id].trade.contains_key("buy") {
                    continue;
                }
                let pos = self.objects[*i].pos;
                let score = (self.unit_price(id, false), pos.distance_squared(feet));
                if best.as_ref().is_none_or(|(v, _, _)| score < *v) {
                    best = Some((score, id, pos));
                }
            }
        }
        if let Some(((price, _), id, pos)) = best {
            return Guidance::new(title, format!("Buy {} / {price} each", self.label(id))).at(
                pos,
                if order && pos.distance_squared(feet) > 140. * 140. {
                    "Item Management"
                } else {
                    "Merchant"
                },
            );
        }
        pickup().unwrap_or_else(|| Guidance::new(&title, "No pickup or vendor stock on this map"))
    }
}

impl PlayState {
    /// Lesson rows are item actions. Match the one positive output, never
    /// the lesson's own zero-output recipe metadata.
    pub(super) fn lesson_status(&self, id: &str) -> Option<&'static str> {
        let target = self.play.items.get(id)?.learn.as_ref()?;
        let mut recipes = self.book.recipes.iter().filter(|(_, r)| {
            r.output.id.as_ref() == Some(target) && r.output.quantity > 0 && !r.inputs.is_empty()
        });
        Some(match (recipes.next(), recipes.next()) {
            (Some((key, _)), None) if self.hero.knows(&self.book, key) => "Known",
            (Some(_), None) => "Learn",
            _ => "No recipe",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper::Project;

    #[test]
    #[ignore = "requires the private Hyper campaign"]
    fn inspect_recipes_and_real_stock_without_side_effects() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let p = Project::mount(&dir).unwrap();
        let world = p.instantiate(p.showcase).unwrap();
        let mut s = PlayState::load(&dir, &world.scene).unwrap();
        assert_eq!(s.guidance(Vec3::NAN), None);
        assert_eq!(s.recipe_inspection(), None);
        let stations = std::iter::once(None)
            .chain(
                s.objects
                    .iter()
                    .enumerate()
                    .filter_map(|(i, o)| matches!(o.kind, Kind::Bench(_)).then_some(Some(i))),
            )
            .collect::<Vec<_>>();
        let mut seen = BTreeSet::new();
        let mut sample = None;
        for station in stations {
            s.menu(Menu::Craft(station));
            for (row, key) in s.choices().into_iter().enumerate() {
                s.cursor = row;
                let r = &s.book.recipes[&key];
                let before = s.digest();
                let card = s.recipe_inspection().unwrap();
                assert_eq!(card.lines.len(), requirements(r).len());
                assert!(card.lines.iter().all(|line| line.contains("need ")));
                assert!(card.detail.contains("Missing inputs"));
                assert!(card.lines.len() <= 4 && card.detail.chars().count() <= 72);
                assert!(s.guidance(Vec3::ZERO).is_some());
                assert_eq!(s.digest(), before);
                if r.output.quantity == 4
                    && r.queue == 5
                    && r.seconds == 5.
                    && r.xp.iter().map(|x| x.value).sum::<f64>() == 7.5
                {
                    sample = Some((key.clone(), station));
                }
                seen.insert(key);
            }
        }
        println!("inspected {} known recipes", seen.len());
        let (key, station) = sample.unwrap();
        let r = &s.book.recipes[&key];
        // Isolated batch preview, one extra order beyond the authored cap.
        for (k, n) in requirements(r) {
            s.hero.bag.add_item(k, n * 6, &s.book.catalog).unwrap();
        }
        s.menu(Menu::Craft(station));
        s.cursor = s.choices().iter().position(|k| *k == key).unwrap();
        let before = s.digest();
        let card = s.recipe_inspection().unwrap();
        assert!(card.detail.contains("Ready 5/5") && card.detail.contains("7.5 XP"));
        assert!(card.lines.iter().all(|line| !line.contains("need")));
        let t = std::time::Instant::now();
        for _ in 0..10_000 {
            std::hint::black_box(s.recipe_inspection());
            std::hint::black_box(s.guidance(Vec3::ZERO));
        }
        println!("10k craft HUD pairs {:?}", t.elapsed());
        assert_eq!(before, s.digest());
        s.confirm(&key, true).unwrap();
        assert!(s.recipe_inspection().unwrap().detail.contains("Working"));
        assert_eq!(s.work.as_ref().unwrap().batches, 5);
    }
}

#[test]
#[ignore = "requires private Hyper mount"]
fn mounted_recipe_guidance_tracks_supplies_without_opening() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let scene = p.instantiate(p.showcase)?.scene;
    let mut s = PlayState::load(&dir, &scene)?;
    let i = s
        .objects
        .iter()
        .position(|o| {
            matches!(o.kind, Kind::Bench(_))
                && s.supplies.contains(o.node)
                && scene.nodes[&o.node].properties.get("export_id") == Some(&IrValue::I64(129))
        })
        .ok_or("missing workbench")?;
    let pos = s.objects[i].pos;
    let before = s.digest();
    let key = s
        .book
        .recipes
        .keys()
        .find(|k| {
            s.hero.knows(&s.book, k)
                && s.recipe_hint(pos, k)
                    .is_some_and(|v| v.destination == "E supplies")
        })
        .ok_or("missing supply recipe")?
        .clone();
    assert_eq!(before, s.digest());
    s.open_store(i);
    s.chests.get_mut(&i).unwrap().slots.clear();
    assert_ne!(s.recipe_hint(pos, &key).unwrap().position, Some(pos));
    Ok(())
}
