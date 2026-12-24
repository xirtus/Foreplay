// SPDX-License-Identifier: MPL-2.0
//! Mirrors F_Dialogue, AC_CH_DialogueManager_NPC, F_Guide and F_VisualNovel.
//! Only identity and input history cross the save boundary.
mod adjacent;
pub use adjacent::InformationBeacon;
mod library;
use super::*;
use serde::Serialize;

#[derive(Debug, Clone)]
pub struct NarrativePanel {
    pub title: String,
    pub body: String,
    pub options: Vec<String>,
    pub cursor: usize,
    pub remaining: Option<f32>,
    pub background: Option<u32>,
    pub montage: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct Gate {
    active: Vec<String>,
    complete: Vec<String>,
    absent: Vec<String>,
    stages: Vec<usize>,
    remember: Vec<String>,
    forget: Vec<String>,
    exclude: Vec<String>,
    need: Vec<(String, u32)>,
    levels: Vec<(String, u32)>,
}
type Effects = Vec<(String, String, u32)>;
#[derive(Debug, Deserialize)]
struct Choice {
    label: String,
    gate: Gate,
    consume: bool,
    targets: Vec<String>,
    effects: Effects,
}
#[derive(Debug, Deserialize)]
struct Page {
    title: String,
    lines: Vec<String>,
    choices: Vec<Choice>,
    next: Option<String>,
    seconds: Option<f32>,
    fallback: Option<usize>,
    effects: Effects,
    background: Option<u32>,
    montage: Option<u32>,
}
#[derive(Debug, Deserialize)]
struct Link {
    role: String,
    start: String,
    gate: Gate,
    met: Option<String>,
}
#[derive(Debug, Deserialize)]
struct Book {
    schema: String,
    pages: BTreeMap<String, Page>,
    bindings: BTreeMap<String, Vec<Link>>,
}
#[derive(Debug)]
struct Site {
    node: NodeId,
    pos: Vec3,
    id: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Visit {
    site: usize,
    page: String,
    line: usize,
    ticks: Option<u32>,
    cursor: usize,
}
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    #[serde(default, skip_serializing_if = "library::Library::empty")]
    library: library::Library,
    visits: u32,
    active: Option<Visit>,
    memory: BTreeSet<String>,
    local: BTreeSet<(NodeId, String)>,
}
#[derive(Debug)]
pub(super) struct Story {
    displays: adjacent::Displays,
    book: Book,
    sites: Vec<Site>,
    near: Option<usize>,
    journal: Journal,
}
impl Story {
    pub fn load(dir: &Path, scene: &IrScene) -> Result<Self, String> {
        let book: Book =
            serde_json::from_str(&read(dir, "narrative.json")?).map_err(|e| e.to_string())?;
        let valid = |key: &String| book.pages.contains_key(key);
        if book.schema != "foreplay.hyper_narrative/1"
            || book
                .bindings
                .values()
                .any(|g| g.is_empty() || g.iter().any(|l| !valid(&l.start)))
            || book.pages.values().any(|p| {
                p.lines.is_empty()
                    || p.lines.iter().any(String::is_empty)
                    || p.choices.len() > 9
                    || p.choices
                        .iter()
                        .any(|c| c.label.is_empty() || !c.targets.iter().all(valid))
                    || p.next.as_ref().is_some_and(|k| !valid(k))
                    || p.seconds.is_some_and(|v| !(0.01..=600.).contains(&v))
            })
        {
            return Err("invalid narrative graph".into());
        }
        let mut sites = vec![];
        for (node, n) in &scene.nodes {
            let props = &n.properties;
            if props.get("hidden") == Some(&IrValue::Bool(true)) {
                continue;
            }
            if let (Some(IrValue::I64(a)), Some(IrValue::I64(b)), Some(IrValue::Vec3(pos))) = (
                props.get("package_id"),
                props.get("export_id"),
                props.get("position"),
            ) {
                let id = format!("{a}/{b}");
                if book.bindings.contains_key(&id) {
                    sites.push(Site {
                        node: *node,
                        pos: Vec3::from_array(*pos),
                        id,
                    });
                }
            }
        }
        Ok(Self {
            displays: adjacent::Displays::load(scene, &sites, &book)?,
            book,
            sites,
            near: None,
            journal: Journal::default(),
        })
    }
    pub fn snapshot(&self) -> (Journal, Option<usize>) {
        (self.journal.clone(), self.near)
    }
    pub fn restore(&mut self, (journal, near): (Journal, Option<usize>)) -> Result<(), String> {
        if near.is_some_and(|n| n >= self.sites.len()) {
            return Err("saved site".into());
        }
        journal.library.validate(self, journal.active.is_some())?;
        if let Some(v) = &journal.active {
            let p = self.book.pages.get(&v.page).ok_or("saved page")?;
            let site = self.sites.get(v.site).ok_or("unknown speaker")?;
            let mut open = self.book.bindings[&site.id]
                .iter()
                .map(|l| l.start.as_str())
                .collect::<Vec<_>>();
            let mut reachable = BTreeSet::new();
            while let Some(id) = open.pop() {
                if !reachable.insert(id) {
                    continue;
                }
                let page = &self.book.pages[id];
                open.extend(page.next.as_deref());
                open.extend(
                    page.choices
                        .iter()
                        .flat_map(|c| c.targets.iter().map(String::as_str)),
                );
            }
            if !reachable.contains(v.page.as_str())
                || v.line >= p.lines.len()
                || v.cursor >= p.choices.len().max(1)
                || !matches!((v.ticks, p.seconds), (None, None))
                    && !matches!((v.ticks,p.seconds),(Some(t),Some(len)) if t>0&&t<=(len*120.).ceil()as u32)
            {
                return Err("saved dialogue position".into());
            }
        }
        let mut memories = BTreeSet::new();
        for l in self.book.bindings.values().flatten() {
            memories.extend(l.met.as_ref());
        }
        for p in self.book.pages.values() {
            for (op, id, _) in p
                .effects
                .iter()
                .chain(p.choices.iter().flat_map(|c| &c.effects))
            {
                if op == "Add Memory" {
                    memories.insert(id);
                }
            }
        }
        if journal.memory.iter().any(|k| !memories.contains(k))
            || journal.local.iter().any(|(node, k)| {
                !memories.contains(k) || !self.sites.iter().any(|s| s.node == *node)
            })
        {
            return Err("unknown dialogue memory".into());
        }
        self.journal = journal;
        self.near = near;
        Ok(())
    }
    pub fn state(&self) -> impl Serialize + '_ {
        &self.journal
    }
    pub fn active(&self) -> bool {
        self.journal.active.is_some() || self.journal.library.open()
    }
    pub fn prompt(&self) -> Option<&'static str> {
        let s = &self.sites[self.near?];
        Some(match self.book.bindings[&s.id][0].role.as_str() {
            "novel" => "Read introduction",
            "world" => "Listen",
            "guide" => "View guide",
            "dialogue" => "Talk",
            _ => "Read information",
        })
    }
    pub(super) fn guide_text_for_site(&self, export: i64) -> Result<(&str, &str), String> {
        let binding = self
            .book
            .bindings
            .get(&format!("1708/{export}"))
            .and_then(|v| v.first())
            .ok_or("Guide story missing")?;
        Ok(self.guide_text(&binding.start))
    }
    pub(super) fn is_guide(&self, export: i64, page: &str) -> bool {
        let id = format!("1708/{export}");
        self.sites.iter().any(|s| s.id == id)
            && self.book.bindings[&id]
                .first()
                .is_some_and(|l| l.start == page && l.role == "guide")
            && self
                .book
                .pages
                .get(page)
                .is_some_and(|p| p.lines.len() == 1)
    }
    pub(super) fn guide(&mut self, export: i64, page: &str, confirm: bool) {
        if confirm {
            let id = format!("1708/{export}");
            let index = self
                .sites
                .iter()
                .position(|s| s.id == id)
                .expect("guide validated at mount");
            self.show(index, page.to_owned());
        } else {
            self.journal.library.remember(page);
        }
    }
    pub(super) fn guide_text(&self, page: &str) -> (&str, &str) {
        let p = &self.book.pages[page];
        (&p.title, &p.lines[0])
    }
    fn show(&mut self, site: usize, id: String) {
        let p = &self.book.pages[&id];
        if library::eligible(&self.book.bindings[&self.sites[site].id][0].role) {
            self.journal.library.remember(&id);
        }
        let line = self.journal.visits as usize % p.lines.len();
        self.journal.visits = self.journal.visits.wrapping_add(1);
        self.journal.active = Some(Visit {
            site,
            page: id,
            line,
            cursor: 0,
            ticks: p.seconds.map(|s| (120. * s).ceil() as u32),
        });
    }
}

impl Gate {
    fn allows(&self, s: &PlayState, node: NodeId) -> bool {
        let m = &s.story.journal.memory;
        self.active.iter().all(|q| {
            s.hero
                .progress(q)
                .is_some_and(|v| self.stages.is_empty() || self.stages.contains(&v.stage))
        }) && self.complete.iter().all(|q| s.hero.completed(q))
            && self.absent.iter().all(|q| s.hero.progress(q).is_none())
            && self.remember.iter().all(|t| m.contains(t))
            && self.forget.iter().all(|t| !m.contains(t))
            && self
                .exclude
                .iter()
                .all(|t| !s.story.journal.local.contains(&(node, t.clone())))
            && self
                .levels
                .iter()
                .all(|(k, n)| s.hero.levels.get(k).is_some_and(|v| v >= n))
            && self.need.iter().all(|(k, n)| {
                s.hero
                    .bag
                    .slots
                    .iter()
                    .filter(|v| s.bindings.tags[&v.item_id].contains(k))
                    .map(|v| u64::from(v.quantity))
                    .sum::<u64>()
                    >= u64::from(*n)
            })
    }
}
impl PlayState {
    pub fn narrative_actor(&self) -> Option<NodeId> {
        Some(self.story.sites[self.story.journal.active.as_ref()?.site].node)
    }
    /// Opaque mounted page, displayed line and visit. Playback or captions
    /// may observe this cursor without consuming a dialogue event.
    pub fn narrative_line(&self) -> Option<(&str, usize, u32)> {
        let active = self.story.journal.active.as_ref()?;
        Some((active.page.as_str(), active.line, self.story.journal.visits))
    }
    /// Mounted actor pivot for an NPC conversation. Information boards, books
    /// and ambient triggers deliberately keep the exploration camera.
    pub fn speaking_pivot(&self) -> Option<Vec3> {
        let active = self.story.journal.active.as_ref()?;
        let site = &self.story.sites[active.site];
        self.story.book.bindings[&site.id]
            .iter()
            .any(|l| l.role == "dialogue")
            .then_some(site.pos)
    }
    pub fn narrative_montage(&self) -> Option<u32> {
        self.story.book.pages[&self.story.journal.active.as_ref()?.page].montage
    }
    fn options(&self, v: &Visit) -> Vec<usize> {
        let node = self.story.sites[v.site].node;
        self.story.book.pages[&v.page]
            .choices
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.gate.allows(self, node).then_some(i))
            .collect()
    }
    pub fn narrative_panel(&self) -> Option<NarrativePanel> {
        if let Some(panel) = self.story.journal.library.panel(&self.story.book) {
            return Some(panel);
        }
        let v = self.story.journal.active.as_ref()?;
        let p = &self.story.book.pages[&v.page];
        let ids = self.options(v);
        Some(NarrativePanel {
            title: p.title.clone(),
            body: p.lines[v.line].clone(),
            cursor: v.cursor.min(ids.len().saturating_sub(1)),
            options: ids.iter().map(|&i| p.choices[i].label.clone()).collect(),
            remaining: v.ticks.map(|t| t as f32 / 120.),
            background: p.background,
            montage: p.montage,
        })
    }
    pub(super) fn narrative_input(&mut self, feet: Vec3, input: PlayInput) -> bool {
        let mut distance = 9.;
        self.story.near = None;
        for (i, site) in self.story.sites.iter().enumerate() {
            let d = feet.distance_squared(site.pos);
            // The introductory guide and the visual novel share a pivot.
            // Use opens the novel, Alternate opens the co-located guide.
            if d < distance
                || (d == distance
                    && d < 9.
                    && self.story.book.bindings[&site.id][0].role
                        == if input.alternate { "guide" } else { "novel" })
            {
                distance = d;
                self.story.near = Some(i);
            }
        }
        if let Some(mut v) = self.story.journal.active.take() {
            if input.back || feet.distance_squared(self.story.sites[v.site].pos) > 25. {
                return true;
            }
            let page = &self.story.book.pages[&v.page];
            let expired = v.ticks.as_mut().is_some_and(|t| {
                *t = t.saturating_sub(1);
                *t == 0
            });
            let ids = self.options(&v);
            let len = ids.len().max(1);
            v.cursor = v.cursor.min(len - 1);
            if input.next {
                v.cursor = (v.cursor + 1) % len;
            }
            if input.previous {
                v.cursor = (v.cursor + len - 1) % len;
            }
            let select = input
                .selected
                .and_then(|i| i.checked_sub(1))
                .map(usize::from)
                .filter(|i| *i < ids.len());
            if !(expired || input.confirm || input.use_object || select.is_some()) {
                self.story.journal.active = Some(v);
                return true;
            }
            let index = if expired {
                ids.iter()
                    .copied()
                    .find(|i| Some(*i) == page.fallback)
                    .or_else(|| ids.first().copied())
            } else {
                ids.get(select.unwrap_or(v.cursor)).copied()
            };
            let hero = self.hero.clone();
            let journal = self.story.journal.clone();
            let used = self.used.clone();
            if let Err(e) = self.follow(&v, index) {
                self.hero = hero;
                self.story.journal = journal;
                self.used = used;
                self.message(e);
            }
            return true;
        }
        if self.menu == Menu::Walk && self.story.journal.library.input(input) {
            return true;
        }
        if self.menu != Menu::Walk
            || input.back
            || input.inventory
            || input.quests
            || input.craft
            || input.build
        {
            return false;
        }
        let Some(i) = self.story.near else {
            return false;
        };
        if !input.alternate && !(self.near.is_none() && (input.use_object || input.confirm)) {
            return false;
        }
        // In the crafting yard signs overlap the furnace. Keep Alternate
        // for the sign, but let Shift+Alternate reach the selected store.
        if input.alternate
            && input.single
            && self
                .near
                .is_some_and(|j| matches!(self.objects[j].kind, Kind::Bench(_)))
        {
            return false;
        }
        let site = &self.story.sites[i];
        let Some(link) = self.story.book.bindings[&site.id]
            .iter()
            .find(|l| l.gate.allows(self, site.node))
        else {
            self.message("No eligible conversation");
            return true;
        };
        if let Some(tag) = &link.met {
            self.story.journal.memory.insert(tag.clone());
        }
        self.story.show(i, link.start.clone());
        true
    }
    fn follow(&mut self, v: &Visit, index: Option<usize>) -> Result<(), String> {
        let p = &self.story.book.pages[&v.page];
        let choice = index.map(|i| &p.choices[i]);
        let mut next = p.next.clone();
        let mut events = p.effects.clone();
        let node = self.story.sites[v.site].node;
        let delivery = choice.is_some_and(|c| c.consume);
        if let Some(c) = choice {
            if !c.targets.is_empty() {
                next =
                    Some(c.targets[self.story.journal.visits as usize % c.targets.len()].clone());
            }
            events.extend_from_slice(&c.effects);
        }
        if delivery {
            let i = self
                .objects
                .iter()
                .position(|o| o.node == node)
                .ok_or("No recipient")?;
            let valid = self.routes.get(&i).is_some_and(|links| {
                links.iter().any(|l| {
                    l.kind == "deliver"
                        && self
                            .hero
                            .progress(&l.quest)
                            .is_some_and(|q| q.stage == l.stage)
                })
            });
            if !valid || !self.route(i)? {
                return Err("No active delivery".into());
            }
        }
        if self.guest_quests
            && events
                .iter()
                .any(|(op, _, _)| matches!(op.as_str(), "Start Quest" | "Update Objective"))
        {
            return Err("Ask the host to choose this quest dialogue".into());
        }
        for (op, id, n) in events {
            match op.as_str() {
                "Add Memory" | "Remove Memory" => {
                    if n == 0 {
                        if op == "Add Memory" {
                            self.story.journal.memory.insert(id);
                        } else {
                            self.story.journal.memory.remove(&id);
                        }
                    } else if op == "Add Memory" {
                        self.story.journal.local.insert((node, id));
                    } else {
                        self.story.journal.local.remove(&(node, id));
                    }
                }
                "Start Quest" => self.play.start(&mut self.hero, &id)?,
                "Update Objective" => {
                    if self.update(Task::Action, &id, 1)? == 0 {
                        return Err("No matching objective".into());
                    }
                }
                "Add Item" => {
                    self.hero
                        .bag
                        .add_item(&id, n, &self.book.catalog)
                        .map_err(|e| e.to_string())?;
                    self.item_event(Task::Collect, &id, n)?;
                }
                "Remove Item" => self
                    .hero
                    .bag
                    .remove_item(&id, n)
                    .map_err(|e| e.to_string())?,
                "Change Lock State" | "sequence" => self.message("Scene event unavailable"),
                _ => return Err("Unsupported narrative event".into()),
            }
        }
        if let Some(next) = next {
            self.story.show(v.site, next);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper::Project;
    fn load(name: &str) -> PlayState {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let p = Project::mount(&path).unwrap();
        let w = p.instantiate(p.resolve(name).unwrap()).unwrap();
        PlayState::load(&path, &w.scene).unwrap()
    }
    fn open(s: &mut PlayState, key: &str) -> Vec3 {
        let site = s.story.sites.iter().find(|site| site.id == key).unwrap();
        let (pos, node) = (site.pos, site.node);
        s.step(
            pos,
            PlayInput {
                alternate: true,
                ..Default::default()
            },
        );
        assert_eq!(s.narrative_actor(), Some(node), "{key}");
        assert!(!s.walking());
        assert!(!s.narrative_panel().unwrap().body.is_empty());
        pos
    }
    fn confirm(s: &mut PlayState, p: Vec3) {
        s.step(
            p,
            PlayInput {
                confirm: true,
                ..Default::default()
            },
        );
    }
    fn close(s: &mut PlayState, p: Vec3) {
        s.step(
            p,
            PlayInput {
                back: true,
                ..Default::default()
            },
        );
        assert!(s.walking());
        assert!(s.narrative_actor().is_none());
    }
    #[test]
    #[ignore = "requires mounted Hyper"]
    fn introduction_world_guides_and_sites() {
        let mut s = load("showcase");
        let pos = open(&mut s, "13465/3");
        close(&mut s, pos);
        s.step(
            pos,
            PlayInput {
                use_object: true,
                ..Default::default()
            },
        );
        let mut seen = BTreeSet::new();
        for bg in [9438, 9438, 9437] {
            let p = s.narrative_panel().unwrap();
            assert_eq!(p.background, Some(bg));
            assert!(seen.insert(p.body));
            confirm(&mut s, pos);
        }
        assert!(s.walking());
        for role in ["guide", "world", "information"] {
            let id = s
                .story
                .sites
                .iter()
                .find(|site| s.story.book.bindings[&site.id][0].role == role)
                .unwrap()
                .id
                .clone();
            let p = open(&mut s, &id);
            close(&mut s, p);
        }
    }
    #[test]
    #[ignore = "requires mounted Hyper"]
    fn remembered_visits_timed_choice_and_gesture() {
        let mut s = load("LI_Dialogue");
        let p = open(&mut s, "1055/224");
        let first = s.narrative_panel().unwrap().body;
        confirm(&mut s, p);
        confirm(&mut s, p);
        open(&mut s, "1055/224");
        assert_ne!(first, s.narrative_panel().unwrap().body);
        close(&mut s, p);
        let p = open(&mut s, "1055/225");
        let v = s.narrative_panel().unwrap();
        assert_eq!((v.options.len(), v.remaining), (2, Some(10.)));
        s = snapshot::roundtrip(&s, "LI_Dialogue");
        for _ in 0..1199 {
            s.step(p, PlayInput::default());
        }
        assert_eq!(s.narrative_panel().unwrap().body, v.body);
        s.step(p, PlayInput::default());
        let timeout = s.narrative_panel().unwrap().body;
        close(&mut s, p);
        open(&mut s, "1055/225");
        s.step(
            p,
            PlayInput {
                selected: Some(2),
                ..Default::default()
            },
        );
        assert_ne!(timeout, s.narrative_panel().unwrap().body);
        close(&mut s, p);
        let p = open(&mut s, "1055/221");
        for _ in 0..3 {
            confirm(&mut s, p);
        }
        assert_eq!(s.narrative_montage(), Some(1017));
        s.step(p + Vec3::Y * 10., PlayInput::default());
        assert!(s.walking());
    }
    #[test]
    #[ignore = "requires mounted Hyper"]
    fn options_alter_quest_state_and_gate_rewards() {
        let mut s = load("LI_GDS-C");
        let id = s
            .play
            .quests
            .iter()
            .find(|(_, q)| {
                q.stages
                    .iter()
                    .any(|st| st.objectives.iter().any(|o| o.kind == Task::Deliver))
            })
            .unwrap()
            .0
            .clone();
        s.play.start(&mut s.hero, &id).unwrap();
        let p = open(&mut s, "9444/113");
        let hero = s.hero.clone();
        assert_eq!(s.narrative_panel().unwrap().options.len(), 2);
        s.step(
            p,
            PlayInput {
                selected: Some(2),
                ..Default::default()
            },
        );
        assert_eq!(hero, s.hero);
        assert!(s.walking());
        open(&mut s, "9444/113");
        confirm(&mut s, p);
        assert_eq!(s.hero.progress(&id).unwrap().stage, 1);
        close(&mut s, p);
        open(&mut s, "9444/113");
        assert_eq!(s.narrative_panel().unwrap().options.len(), 1);
        confirm(&mut s, p);
        assert_eq!(s.hero.progress(&id).unwrap().stage, 1);
        assert!(s.hero.bag.slots.is_empty());
    }
}
