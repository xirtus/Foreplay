// SPDX-License-Identifier: MPL-2.0
//! Original Wayfarer rules, using the mounted inventory, tool slots and skill
//! tracks. Mirrors the input roles of AC_CH_Farming_Abstract (441) and
//! AC_CH_Fishing_Abstract (463). The supplied project has no playable field
//! schedules. All growth, angling, yields and progression below are local.
use super::*;
use serde::Serialize;
const GROW: u16 = 3600;
const BUD: u16 = 2400;
const SICK: u16 = 1800;
const RADIUS: f32 = 2.6;
const BITE: u16 = 150;
const PULL: u16 = 120;
const LAND: u16 = 175;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Fields {
    // None = empty. Some(0) = planted and waiting for water.
    bed: Option<u16>,
    fed: bool,
    cured: bool,
    grove: Option<u16>,
    casts: u32,
    line: u16,
    crops: u32,
    logs: u32,
    fish: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct FieldSite {
    pub position: Vec3,
    pub label: &'static str,
    pub kind: FieldKind,
    pub growth: f32,
    pub planted: bool,
    pub distressed: bool,
    pub ready: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    Garden,
    Willow,
    Shore,
}
#[derive(Clone, Copy, Debug)]
pub struct FieldHint {
    pub title: &'static str,
    pub detail: &'static str,
    pub meters: f32,
    pub progress: Option<f32>,
    pub seconds: Option<f32>,
    pub ready: bool,
    pub mastery: u32,
}
#[derive(Debug)]
pub(super) struct Supplies {
    potato: String,
    stick: String,
    log: String,
    fish: String,
    water: String,
    feed: String,
    cure: String,
    rod: String,
    forage: String,
    wood: String,
}
impl Supplies {
    pub(super) fn load(s: &PlayState) -> Result<Self, String> {
        let lookup = |labels: &BTreeMap<String, String>, label: &str| {
            labels
                .iter()
                .find(|(_, l)| l.as_str() == label)
                .map(|(id, _)| id.clone())
                .ok_or_else(|| format!("Missing field binding {label}"))
        };
        let item = |name| lookup(&s.bindings.labels, name);
        let tool = |name| {
            item(name).and_then(|id| {
                s.field_tools
                    .contains_key(&id)
                    .then_some(id)
                    .ok_or_else(|| format!("Missing field tool {name}"))
            })
        };
        Ok(Self {
            potato: item("Potato")?,
            stick: item("Stick")?,
            log: item("Wooden_Log")?,
            fish: item("Raw_Fish")?,
            water: tool("Watering_Can")?,
            feed: tool("Fertilizer")?,
            cure: tool("Plant_Cure")?,
            rod: tool("Fishing_Rod")?,
            forage: lookup(&s.profile.labels, "Foraging")?,
            wood: lookup(&s.profile.labels, "Woodcutting")?,
        })
    }
}

impl Fields {
    pub(super) fn empty(&self) -> bool {
        *self == Self::default()
    }
    fn delay(&self) -> u16 {
        240 + ((u64::from(self.casts) * 79 + 47) % 181) as u16
    }
    fn finish(&self) -> u16 {
        self.delay() + BITE + PULL + LAND
    }
    fn sick(&self) -> bool {
        self.bed == Some(SICK) && !self.fed && !self.cured
    }
    fn speed(&self) -> u16 {
        if self.fed { 2 } else { 1 }
    }
    fn master(&self) -> u32 {
        self.crops
            .saturating_add(self.logs)
            .saturating_add(self.fish)
    }
    pub(super) fn valid(&self) -> bool {
        self.bed.is_none_or(|age| age <= GROW)
            && self.grove.is_none_or(|age| age <= BUD)
            && (!self.fed || self.bed.is_some_and(|n| n > 0))
            && (!self.cured || self.bed.is_some_and(|n| n >= SICK))
            && (self.bed.is_none_or(|n| n <= SICK) || self.fed || self.cured)
            && self.line < self.finish()
            && (self.line == 0 || self.casts > self.fish)
            && self.fish <= self.casts
    }
    fn advance(&mut self, on_shore: bool) {
        if !self.sick()
            && let Some(age @ 1..) = self.bed
        {
            self.bed = Some((age + self.speed()).min(GROW));
        }
        if let Some(age) = &mut self.grove {
            *age = (*age + 1).min(BUD);
        }
        if self.line > 0 {
            self.line += 1;
            if !on_shore || self.line == self.delay() + BITE || self.line >= self.finish() {
                self.line = 0;
            }
        }
    }
    pub(crate) fn site(&self, position: Vec3, kind: FieldKind) -> FieldSite {
        let (label, growth, planted, distressed, ready) = match kind {
            FieldKind::Garden => (
                "Seed bed",
                self.bed.unwrap_or_default() as f32 / GROW as f32,
                self.bed.is_some(),
                self.sick(),
                self.bed == Some(GROW),
            ),
            FieldKind::Willow => (
                "Willow coppice",
                self.grove.unwrap_or_default() as f32 / BUD as f32,
                self.grove.is_some(),
                false,
                self.grove == Some(BUD),
            ),
            FieldKind::Shore => (
                "Fishing bank",
                self.line as f32 / self.finish() as f32,
                self.line > 0,
                false,
                self.line >= self.delay() && self.line < self.delay() + BITE
                    || self.line >= self.finish() - LAND,
            ),
        };
        FieldSite {
            position,
            label,
            kind,
            growth,
            planted,
            distressed,
            ready,
        }
    }
}
#[derive(Clone, Copy)]
enum Action {
    Plant,
    Water,
    Feed,
    Cure,
    Harvest,
    Cutting,
    Prune,
    Cast,
    Hook,
    Reel,
    Wait,
}
impl PlayState {
    pub(crate) fn field_site(&self, p: Vec3, k: FieldKind) -> Option<FieldSite> {
        Some(self.wayfarer.as_ref()?.state.fields.site(p, k))
    }
    fn field_action(&self, site: FieldSite, meters: f32) -> Option<(FieldHint, Action)> {
        let w = self.wayfarer.as_ref()?;
        let b = &w.tools;
        let f = w.state.fields;
        let equipped = |id: &String| self.hero.equipped().values().any(|v| v == id);
        use Action::*;
        let (detail, action, delay) = match site.kind {
            FieldKind::Garden => match f.bed {
                None if self.hero.bag.count(&b.potato) == 0 => {
                    ("Buy a seed potato at the farmer", Wait, 0)
                }
                None => ("Plant one potato", Plant, 0),
                Some(0) if equipped(&b.water) => ("Water the newly planted bed", Water, 0),
                Some(0) => ("Equip the watering can", Wait, 0),
                Some(GROW) => ("Lift the potatoes", Harvest, 0),
                _ if f.sick() && equipped(&b.cure) => ("Cure the leaf blight", Cure, 0),
                _ if f.sick() => ("Blight / equip plant cure", Wait, 0),
                Some(n) if !f.fed && equipped(&b.feed) => {
                    ("Fertilize for a larger harvest", Feed, GROW - n)
                }
                Some(n) if !f.fed && !f.cured => {
                    ("Growing / fertilize to prevent blight", Wait, SICK - n)
                }
                Some(n) => ("Growing", Wait, (GROW - n).div_ceil(f.speed())),
            },
            FieldKind::Willow => match f.grove {
                None if self.hero.bag.count(&b.stick) == 0 => {
                    ("Bring a stick to root a cutting", Wait, 0)
                }
                None => ("Plant one willow cutting", Cutting, 0),
                Some(BUD) => ("Thin for a log and a new cutting", Prune, 0),
                Some(n) => ("Willow rooting", Wait, BUD - n),
            },
            FieldKind::Shore => match f.line {
                _ if !equipped(&b.rod) => ("Equip a fishing rod", Wait, 0),
                0 => ("Cast into the inlet", Cast, 0),
                n if n < f.delay() => ("Watch the float", Wait, f.delay() - n),
                n if n < f.delay() + BITE => ("Bite! Set the line", Hook, f.delay() + BITE - n),
                n if n < f.finish() - LAND => ("Let the line settle", Wait, f.finish() - LAND - n),
                n => ("Reel in the fish", Reel, f.finish() - n),
            },
        };
        let (detail, action) = if w.state.selected.is_none() {
            ("Choose a class with F10", Wait)
        } else {
            (detail, action)
        };
        let hint = FieldHint {
            title: site.label,
            detail,
            meters,
            progress: site.planted.then_some(site.growth),
            seconds: (delay > 0).then_some(delay as f32 / 120.),
            ready: meters <= RADIUS && !matches!(action, Wait),
            mastery: f.master(),
        };
        Some((hint, action))
    }
    pub(crate) fn field_hint_at(&self, site: FieldSite, meters: f32) -> Option<FieldHint> {
        Some(self.field_action(site, meters)?.0)
    }
    pub(crate) fn work_field(
        &mut self,
        nearest: Option<(FieldSite, f32)>,
        using: bool,
        allowed: bool,
    ) {
        let Some(w) = self.wayfarer.as_mut() else {
            return;
        };
        let shore = allowed
            && nearest.is_some_and(|(s, d)| s.kind == FieldKind::Shore && d <= RADIUS)
            && self.hero.equipped().values().any(|id| id == &w.tools.rod);
        let old = w.state.fields.line;
        // Resolve the displayed final instant of each input window before
        // its deadline. In all other cases simulation time advances normally.
        let last = shore
            && using
            && (old + 1 == w.state.fields.delay() + BITE || old + 1 == w.state.fields.finish());
        w.state.fields.advance(shore);
        if last {
            w.state.fields.line = old;
        }
        if old > 0 && w.state.fields.line == 0 {
            self.message("Fish got away");
            return;
        }
        if !allowed || !using {
            return;
        }
        let Some((s, d)) = nearest.filter(|(_, d)| *d <= RADIUS) else {
            self.message("Approach a field marker on the chart");
            return;
        };
        let Some((hint, action)) = self.field_action(s, d) else {
            return;
        };
        if !hint.ready {
            self.message(hint.detail);
            return;
        }
        let result = self.finish_field(action);
        match result {
            Ok(text) => self.message(text),
            Err(e) => {
                if last {
                    // No extra chances from a full inventory.
                    self.wayfarer.as_mut().unwrap().state.fields.line = 0;
                }
                self.message(e)
            }
        }
    }
    fn finish_field(&mut self, action: Action) -> Result<&'static str, String> {
        use Action::*;
        let w = self.wayfarer.as_ref().ok_or("Wayfarer only")?;
        let mut f = w.state.fields;
        let b = &w.tools;
        let mut bag = self.hero.bag.clone();
        let mut skill = None;
        let mut grant = |id: &str, n| {
            bag.add_item(id, n, &self.book.catalog)
                .map_err(|e| e.to_string())
        };
        let msg = match action {
            Plant => {
                bag.remove_item(&b.potato, 1).map_err(|e| e.to_string())?;
                f.bed = Some(0);
                "Seed potato planted"
            }
            Water => {
                f.bed = Some(1);
                "Bed watered"
            }
            Feed => {
                f.fed = true;
                "Bed fertilized"
            }
            Cure => {
                f.cured = true;
                "Blight cleared"
            }
            Harvest => {
                grant(&b.potato, 2 + u32::from(f.fed) + u32::from(f.master() >= 3))?;
                f.bed = None;
                f.fed = false;
                f.cured = false;
                f.crops = f.crops.saturating_add(1);
                skill = Some(b.forage.clone());
                "Potatoes lifted / +5 Foraging"
            }
            Cutting => {
                bag.remove_item(&b.stick, 1).map_err(|e| e.to_string())?;
                f.grove = Some(0);
                "Willow cutting planted"
            }
            Prune => {
                grant(&b.log, 1)?;
                grant(&b.stick, 1)?;
                f.grove = None;
                f.logs = f.logs.saturating_add(1);
                skill = Some(b.wood.clone());
                "Log and cutting / +5 Woodcutting"
            }
            Cast => {
                f.casts = f.casts.checked_add(1).ok_or("Fishing attempt limit")?;
                f.line = 1;
                "Line cast"
            }
            Hook => {
                f.line = f.delay() + BITE;
                "Line set"
            }
            Reel => {
                grant(&b.fish, 1)?;
                f.line = 0;
                f.fish += 1;
                "Raw fish landed"
            }
            Wait => return Err("Not ready".into()),
        };
        self.hero.bag = bag;
        if let Some(id) = skill {
            *self.hero.xp.entry(id).or_default() += 5.;
            self.settle();
        }
        self.wayfarer.as_mut().unwrap().state.fields = f;
        self.food.prune_bag(&self.hero.bag);
        self.food.watch(None, &self.hero.bag);
        self.shortcuts.retain(|_, id| {
            self.hero.bag.count(id) > 0 || self.hero.equipped().values().any(|v| v == id)
        });
        Ok(msg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clocks_and_invalid_journals() {
        let mut f = Fields {
            bed: Some(0),
            grove: Some(0),
            ..Default::default()
        };
        for _ in 0..GROW {
            f.advance(false);
        }
        assert_eq!((f.bed, f.grove), (Some(0), Some(BUD)));
        f.bed = Some(1);
        for _ in 0..GROW {
            f.advance(false);
        }
        assert!(f.sick() && f.valid());
        f.bed = Some(SICK + 1);
        assert!(!f.valid());
        f.cured = true;
        for _ in 0..GROW {
            f.advance(false);
        }
        assert_eq!(f.bed, Some(GROW));
        assert!(f.valid());
        for bad in [
            Fields { line: 1, ..f },
            Fields {
                line: f.finish(),
                ..f
            },
            Fields { fish: 1, ..f },
            Fields { bed: None, ..f },
            Fields {
                grove: Some(BUD + 1),
                ..f
            },
        ] {
            assert!(!bad.valid());
        }
    }

    #[test]
    #[ignore = "requires mounted Hyper and wayfarer.json"]
    fn homestead_scarcity_timing_and_care() -> Result<(), String> {
        use crate::hyper::{
            Project,
            session::{Campaign, Command},
        };
        let dir = std::path::PathBuf::from(
            std::env::var_os("FOREPLAY_HYPER_ARCHIVE").unwrap_or_else(|| {
                concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../port_mounts/port-archives/hyper-gamedev-suite"
                )
                .into()
            }),
        );
        let p = Project::mount(&dir)?;
        let mut c = Campaign::open(&dir, &p, p.showcase, Some("1873"))?;
        assert!(
            c.step(Command {
                slot: 19,
                ..Default::default()
            })
            .is_err()
        );
        assert_eq!(c.field_sites().count(), 0);
        c.enable_wayfarer(&p)?;
        let s = &mut c.play;
        let b = Supplies::load(s)?;
        let read = |s: &PlayState| s.wayfarer.as_ref().unwrap().state.fields;
        let act = |s: &mut PlayState, k, d| {
            s.work_field(Some((read(s).site(Vec3::ZERO, k), d)), true, true)
        };
        let add =
            |s: &mut PlayState, id: &str| s.hero.bag.add_item(id, 1, &s.book.catalog).unwrap();
        use FieldKind::*;
        s.wayfarer_input(10);
        act(s, Garden, 0.);
        assert!(read(s).empty());
        add(s, &b.stick);
        act(s, Willow, RADIUS + 0.05);
        assert_eq!(s.hero.bag.count(&b.stick), 1);
        act(s, Willow, 1.);
        for _ in 0..BUD {
            s.work_field(None, false, false);
        }
        let cap = s.hero.bag.max_slots;
        let xp = s.hero.xp.clone();
        s.hero.bag.max_slots = 1;
        act(s, Willow, 1.);
        assert!(s.hero.bag.slots.is_empty());
        assert_eq!(s.hero.xp, xp);
        assert_eq!(read(s).grove, Some(BUD));
        s.hero.bag.max_slots = cap;
        act(s, Willow, 1.);
        assert_eq!(s.hero.bag.count(&b.log), 1);
        assert_eq!(s.hero.bag.count(&b.stick), 1);
        add(s, &b.potato);
        act(s, Garden, 1.);
        add(s, &b.water);
        s.use_item(&b.water, false)?;
        act(s, Garden, 1.);
        for _ in 0..GROW {
            s.work_field(None, false, false);
        }
        assert!(read(s).sick());
        add(s, &b.cure);
        s.use_item(&b.cure, false)?;
        act(s, Garden, 1.);
        for _ in 0..SICK {
            s.work_field(None, false, false);
        }
        act(s, Garden, 1.);
        assert_eq!(s.hero.bag.count(&b.potato), 2);
        assert_eq!(read(s).master(), 2);
        add(s, &b.rod);
        s.use_item(&b.rod, false)?;
        act(s, Shore, 1.);
        act(s, Shore, 1.);
        assert_eq!(read(s).line, 2);
        act(s, Shore, 3.);
        assert_eq!(read(s).line, 0);
        let idle = |s: &mut PlayState, ticks| {
            for _ in 0..ticks {
                s.work_field(Some((read(s).site(Vec3::ZERO, Shore), 1.)), false, true);
            }
        };
        act(s, Shore, 1.);
        idle(s, read(s).delay() + BITE);
        assert_eq!(read(s).line, 0);
        for miss in [true, false] {
            act(s, Shore, 1.);
            idle(s, read(s).delay() + BITE - 2);
            act(s, Shore, 1.);
            assert_eq!(read(s).line, read(s).delay() + BITE);
            idle(s, PULL + LAND - u16::from(!miss));
            if miss {
                assert_eq!(read(s).line, 0);
                assert_eq!(s.hero.bag.count(&b.fish), 0);
            } else {
                act(s, Shore, 1.);
                assert_eq!(s.hero.bag.count(&b.fish), 1);
                assert_eq!(read(s).master(), 3);
            }
        }
        let mut bad = s.wayfarer.as_ref().unwrap().state.clone();
        bad.fields.casts = 0;
        assert!(s.restore_wayfarer(Some(bad)).is_err());
        assert_eq!(read(s).master(), 3);
        Ok(())
    }
}
