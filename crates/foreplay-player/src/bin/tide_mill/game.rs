// SPDX-License-Identifier: MPL-2.0
use bevy_math::{Vec2, vec2};
use foreplay_ir::{IrScene, IrValue};
use foreplay_rpg::moore_story::{
    Binding::*, Choice, Event, Outcome, Phase, Story, StoryProfile, Task,
};
use std::{
    collections::{BTreeSet, VecDeque},
    path::{Path, PathBuf},
};
use winit::keyboard::KeyCode::{self, *};

pub fn private_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/moores-rpg/gameplay")
}
#[derive(Clone)]
pub struct Kit {
    story: Story,
    river: crate::river::River,
    pub spawn: Vec2,
    pub mill: Vec2,
    pub bridge: Vec2,
    pub trees: Vec<Vec2>,
    pub people: [(u32, Vec2); 3],
    pub goals: [(u32, Vec2); 3],
    pub fruit: Vec<(u32, Vec2, Option<usize>)>,
    pub jobs: [u16; 2],
    pub need: u32,
    pub mounted: bool,
    pub golden: bool,
}
impl Kit {
    pub fn load(profile: Option<&Path>) -> Result<Self, String> {
        let rules = if let Some(path) = profile {
            if std::fs::metadata(path)
                .map_err(|e| format!("{}: {e}", path.display()))?
                .len()
                > 131072
            {
                return Err("Oversized story".into());
            }
            StoryProfile::from_bytes(&std::fs::read(path).map_err(|e| e.to_string())?)?
        } else {
            StoryProfile::from_bytes(include_bytes!(
                "../../../../foreplay-rpg/examples/orchard/profile.json"
            ))?
        };
        let scene = IrScene::from_fscn_str(include_str!(
            "../../../../../templates/tide-mill/tide-mill.fscn"
        ))
        .map_err(|e| e.to_string())?;
        let at = |name: &str| match scene
            .nodes
            .values()
            .find(|n| n.name == name)
            .and_then(|n| n.properties.get("position"))
        {
            Some(IrValue::Vec3(p)) if p.iter().all(|v| v.is_finite()) => Ok(vec2(p[0], p[2])),
            _ => Err(format!("Missing marker {name}")),
        };
        let find = |binding, name| -> Result<_, String> {
            Ok((
                rules
                    .sites
                    .iter()
                    .find(|s| s.binding == binding)
                    .ok_or("No matching role")?
                    .id,
                at(name)?,
            ))
        };
        let a = rules
            .routes
            .iter()
            .find(|r| matches!(r.task, Task::Collect { .. }))
            .ok_or("Collection missing")?;
        let b = rules
            .routes
            .iter()
            .find(|r| matches!(r.task, Task::Escort { .. }))
            .ok_or("Escort missing")?;
        let Task::Escort { actor, place } = b.task else {
            unreachable!()
        };
        let Task::Collect { required } = a.task else {
            unreachable!()
        };
        let jobs = [a.id, b.id];
        let people = [
            find(Speaker(a.giver), "Baker")?,
            find(Speaker(b.giver), "Keeper")?,
            find(Speaker(actor), "Miller")?,
        ];
        let goals = [
            find(Place(a.visit), "Orchard")?,
            find(Place(b.visit), "Ford")?,
            find(Place(place), "Landing")?,
        ];
        let trees = (1..=5)
            .map(|i| at(&format!("Tree{i}")))
            .collect::<Result<Vec<_>, _>>()?;
        let mut groups = Vec::new();
        let mut fruit = Vec::new();
        let mut loose = 0;
        for s in &rules.sites {
            match s.binding {
                Fruit(group) => {
                    let i = groups.iter().position(|g| *g == group).unwrap_or_else(|| {
                        groups.push(group);
                        groups.len() - 1
                    });
                    let center = *trees.get(i).ok_or("Too many fruit trees")?;
                    let n = fruit.iter().filter(|(_, _, g)| *g == Some(i)).count();
                    if n >= 15 {
                        return Err("Too many fruit on tree".into());
                    }
                    let t = n as f32 * 2.4 + 1.5;
                    fruit.push((
                        s.id,
                        center + Vec2::from_angle(t) * (0.79 + n as f32 * 0.034),
                        Some(i),
                    ))
                }
                Loose(true) => {
                    loose += 1;
                    fruit.push((s.id, at(&format!("Basket{loose}"))?, None))
                }
                _ => {}
            }
        }
        if fruit.len() < required as usize
            || rules
                .routes
                .iter()
                .flat_map(|r| [Some(&r.offer), Some(&r.turn_in), r.invite.as_ref()])
                .flatten()
                .any(|p| p.choices.len() > 2)
        {
            return Err("Unsupported orchard profile".into());
        }
        let tier = usize::from(!rules.tiers.is_empty());
        let skill = rules.tiers.first().map_or(0, |t| t.minimum);
        Ok(Self {
            spawn: at("Traveler")?,
            bridge: at("Bridge")?,
            mill: at("Mill")?,
            people,
            goals,
            fruit,
            jobs,
            trees,
            need: required,
            mounted: profile.is_some(),
            golden: false,
            river: crate::river::River::new(None)?,
            story: Story::new(rules, skill, tier, 500.)?,
        })
    }

    pub fn mount_magic(&mut self, story: &Path) -> Result<(), String> {
        self.river = crate::river::River::new(Some(&story.with_file_name("magic.bin")))?;
        Ok(())
    }
    fn open(&self, p: Vec2) -> bool {
        let d = (p - self.mill).abs();
        (-13.2..=9.3).contains(&p.x)
            && (-10.8..=8.1).contains(&p.y)
            && ((p.x - self.bridge.x).abs() >= 1.9 || (p.y - self.bridge.y).abs() <= 1.05)
            && (d.x > 2.25 || d.y > 2.55)
            && ((p.x - 5.).abs() > 2.25 || (p.y + 4.).abs() > 2.55)
            && ((p.x - 10.).abs() > 2.25 || (p.y + 7.).abs() > 2.55)
            && ((p.x + 13.).abs() > 2.25 || (p.y + 12.).abs() > 2.55)
            && [vec2(-12., -0.4), vec2(-2.4, -0.4)]
                .iter()
                .all(|post| p.distance_squared(*post) > 0.18)
            && self.trees.iter().all(|t| p.distance_squared(*t) > 0.39)
            && self
                .people
                .iter()
                .take(2)
                .all(|(_, t)| p.distance_squared(*t) > 0.40)
    }
}

#[derive(Default)]
pub struct Keys {
    held: BTreeSet<KeyCode>,
    tap: BTreeSet<KeyCode>,
}
impl Keys {
    pub fn edge(&mut self, k: KeyCode, down: bool) {
        if down {
            if self.held.insert(k) {
                self.tap.insert(k);
            }
        } else {
            self.held.remove(&k);
        }
    }
    fn active(&self, k: KeyCode) -> bool {
        self.held.contains(&k) || self.tap.contains(&k)
    }
}
pub struct Game {
    pub k: Kit,
    pub story: Story,
    pub river: crate::river::River,
    pub pos: Vec2,
    pub friend: Vec2,
    pub facing: f32,
    pub moving: bool,
    pub friend_facing: f32,
    pub walking: bool,
    pub ticks: u32,
    pub keys: Keys,
    pub notice: String,
    pub until: u32,
    pub count: u32,
    path: VecDeque<Vec2>,
    timer: u32,
    pub talking: usize,
}
impl Game {
    pub fn new(k: &Kit) -> Result<Self, String> {
        Ok(Self {
            k: k.clone(),
            story: k.story.clone(),
            river: k.river.clone(),
            pos: k.spawn,
            friend: k.people[2].1,
            facing: 0.,
            moving: false,
            walking: false,
            friend_facing: std::f32::consts::PI,
            ticks: 0,
            keys: Keys::default(),
            notice: String::new(),
            until: 0,
            count: 0,
            path: VecDeque::new(),
            timer: 0,
            talking: 0,
        })
    }
    pub fn restart(&mut self) -> Result<(), String> {
        *self = Self::new(&self.k)?;
        Ok(())
    }
    pub fn interrupt(&mut self) {
        self.river.interrupt();
        self.keys = Keys::default()
    }
    pub fn phase(&self, j: usize) -> Phase {
        self.story.phase(self.k.jobs[j]).unwrap()
    }
    pub fn complete(&self) -> bool {
        self.phase(1) == Phase::Finished
    }
    pub fn job(&self) -> usize {
        usize::from(self.phase(0) == Phase::Finished)
    }
    pub fn target(&self) -> (Vec2, &'static str, bool) {
        let j = self.job();
        let (p, title, range, interact) = match self.phase(j) {
            Phase::Offered | Phase::Return => (
                self.k.people[j].1,
                ["Talk to Nori", "Talk to Bram"][j],
                2.1,
                true,
            ),
            Phase::Visit => (
                self.k.goals[j].1,
                ["Visit the orchard", "Cross the mill bridge"][j],
                1.45,
                false,
            ),
            Phase::Collect => {
                let p = self.pick().map_or(self.k.goals[0].1, |s| s.1);
                (p, "Gather fruit", 1.65, true)
            }
            Phase::Recruit => (self.friend, "Invite Nell", 2.1, true),
            Phase::Escort => (self.k.goals[2].1, "Guide Nell to the landing", 1.45, false),
            Phase::Finished => {
                if let Some((p, title)) = self.river.step() {
                    return (p, title, self.pos.distance(p) <= 1.55);
                }
                (self.pos, "Valley restored", 0., false)
            }
        };
        (p, title, interact && self.pos.distance(p) <= range)
    }
    /// Guide around the riverbank without making the bridge a quest trigger.
    pub fn marker(&self) -> Vec2 {
        let p = self.target().0;
        if (p.x - self.k.bridge.x) * (self.pos.x - self.k.bridge.x) < 0.
            && (self.pos.y - self.k.bridge.y).abs() > 0.92
        {
            self.k.bridge
        } else {
            p
        }
    }
    fn pick(&self) -> Option<(u32, Vec2)> {
        self.k
            .fruit
            .iter()
            .filter(|(id, _, _)| self.story.remaining(*id).is_none())
            .min_by(|a, b| {
                a.1.distance_squared(self.pos)
                    .total_cmp(&b.1.distance_squared(self.pos))
            })
            .map(|s| (s.0, s.1))
    }
    fn send(&mut self, e: Event) -> Result<(), String> {
        let r = self.story.apply(e)?;
        // Prompt delays begin at the frame the line appears.
        if self.story.conversation().is_some() {
            self.timer = 0;
        }
        self.notice = match r {
            Outcome::Received { units, .. } => {
                self.count += 1;
                format!(
                    "+{units} fruit   /   {} of {} pickings",
                    self.count, self.k.need
                )
            }
            Outcome::Paid { xp, gold } => format!("+{xp} XP     +{gold} coins"),
            Outcome::Following(_) => "Nell joined you".into(),
            Outcome::Started(_) => "New errand".into(),
            Outcome::Advanced(_) => "Waypoint reached".into(),
            _ => String::new(),
        };
        self.until = self.ticks + 120;
        Ok(())
    }
    pub fn tick(&mut self) -> Result<(), String> {
        self.ticks += 1;
        self.timer += 1;
        if self.timer == 60 {
            self.timer = 0;
            self.story.apply(Event::Wait(1))?;
        }
        self.moving = false;
        self.walking = false;
        let taps = std::mem::take(&mut self.keys.tap);
        if taps.contains(&KeyM) {
            self.k.golden = !self.k.golden;
            self.notice = if self.k.golden { "Golden" } else { "Moan" }.into();
            self.until = self.ticks + 100;
        }
        let held = crate::river::KEYS.map(|k| self.keys.active(k) || taps.contains(&k));
        if self.river.tick(
            &taps,
            held,
            self.pos,
            self.ticks,
            self.story.conversation().is_none(),
            self.complete(),
        ) {
            return Ok(());
        }
        let use_key = taps.contains(&KeyE) || taps.contains(&Enter);
        if self.story.conversation().is_some() {
            let i = usize::from(taps.contains(&Digit2));
            if (i == 1 || taps.contains(&Digit1) || use_key)
                && let Some(r) = self.story.replies().get(i)
            {
                self.send(Event::Reply(r.id))?;
            }
            return Ok(());
        }
        let held = |k| self.keys.active(k) || taps.contains(&k);
        let axis = |a, b| f32::from(held(a)) - f32::from(held(b));
        let v = vec2(axis(KeyD, KeyA), axis(KeyS, KeyW)).normalize_or_zero()
            * (if held(ShiftLeft) || held(ShiftRight) {
                5.95
            } else {
                3.55
            })
            / 60.;
        let before = self.pos;
        for delta in [vec2(v.x, 0.), vec2(0., v.y)] {
            let p = self.pos + delta;
            if self.k.open(p)
                && (self.story.follower().is_some() || p.distance_squared(self.friend) > 0.4)
            {
                self.pos = p
            }
        }
        if before != self.pos {
            self.moving = true;
            self.facing = (-v.x).atan2(-v.y);
        }
        if self.story.follower().is_some() {
            // Record the actual collision-resolved route. Never skip a corner
            // on the bridge when the player sprints, stalls or turns back.
            if self.path.back().copied() != Some(self.pos) {
                self.path.push_back(self.pos);
            }
            let mut speed = 0.11;
            let mut moved = Vec2::ZERO;
            while let Some(&p) = self.path.front() {
                let delta = p - self.friend;
                if delta.length_squared() < 1e-8 {
                    self.path.pop_front();
                    continue;
                }
                if speed <= 0.00001
                    || self.path.len() <= 10 && self.pos.distance(self.friend) < 0.86
                {
                    break;
                }
                let step = delta.clamp_length_max(speed);
                // Every short segment endpoint is a proven standing pose.
                // At a convex corner a partial chamfer might enter a wall,
                // so wait one frame for the full step budget in that case.
                let next = if delta.length_squared() <= speed * speed {
                    p
                } else {
                    self.friend + step
                };
                if !self.k.open(next) {
                    break;
                }
                self.friend = next;
                moved += step;
                speed -= step.length();
            }
            self.walking = moved.length_squared() > 0.00001;
            if self.walking {
                self.friend_facing = (-moved.x).atan2(-moved.y);
            }
        }
        let (p, _, can) = self.target();
        let j = self.job();
        let phase = self.phase(j);
        if self.pos.distance(p) <= 1.45 {
            if phase == Phase::Visit {
                self.send(Event::Enter {
                    place: self.k.goals[j].0,
                    companion: None,
                })?
            } else if phase == Phase::Escort && self.friend.distance(p) <= 1.8 {
                self.send(Event::Enter {
                    place: self.k.goals[2].0,
                    companion: Some(self.k.people[2].0),
                })?
            }
        }
        if can && use_key && !self.complete() {
            if phase == Phase::Collect {
                self.send(Event::Take(self.pick().ok_or("No fruit")?.0))?
            } else {
                self.talking = if phase == Phase::Recruit { 2 } else { j };
                self.send(Event::Talk(self.k.people[self.talking].0))?;
            }
        }
        Ok(())
    }
}
fn aim(g: &mut Game, p: Vec2) -> Result<(), String> {
    for _ in 0..360 {
        let v = p - g.pos;
        if v.length() < 0.16 {
            for k in [KeyA, KeyD, KeyW, KeyS, ShiftLeft] {
                g.keys.edge(k, false);
            }
            return Ok(());
        }
        for (k, on) in [
            (KeyA, v.x < -0.1),
            (KeyD, v.x > 0.1),
            (KeyS, v.y > 0.1),
            (KeyW, v.y < -0.1),
            (ShiftLeft, true),
        ] {
            g.keys.edge(k, on);
        }
        g.tick()?;
    }
    Err(format!("Lost route {:?} toward {p:?}", g.pos))
}
fn tap(g: &mut Game, k: KeyCode) -> Result<(), String> {
    g.keys.edge(k, true);
    g.keys.edge(k, false);
    g.tick()
}
pub fn verify(
    k: &Kit,
    mut capture: impl FnMut(&str, &Game) -> Result<(), String>,
) -> Result<(), String> {
    let mut g = Game::new(k)?;
    capture("start", &g)?;
    let talk = |g: &mut Game,
                name: &str,
                capture: &mut dyn FnMut(&str, &Game) -> Result<(), String>|
     -> Result<(), String> {
        tap(g, KeyE)?;
        if g.story.conversation().is_none() {
            return Err(format!("No conversation at {name}"));
        }
        for _ in 0..1800 {
            if g.story.conversation().is_none() {
                return Ok(());
            }
            if let Some(i) = g
                .story
                .replies()
                .iter()
                .position(|r| r.act != Choice::Leave)
            {
                capture(name, g)?;
                tap(g, [Digit1, Digit2][i])?;
            } else {
                g.tick()?
            }
        }
        Err("Timed out waiting for replies".into())
    };
    aim(&mut g, vec2(-5., 4.15))?;
    talk(&mut g, "offer", &mut capture)?;
    aim(&mut g, vec2(-7., 1.))?;
    aim(&mut g, vec2(-9., -1.))?;
    if g.phase(0) != Phase::Collect {
        return Err("Missing orchard arrival".into());
    }
    capture("orchard", &g)?;
    for _ in 0..k.need {
        let (_, p) = g.pick().ok_or("No fruit")?;
        let goal = g.pos + (p - g.pos).normalize_or_zero() * (g.pos.distance(p) - 1.42).max(0.);
        aim(&mut g, goal)?;
        tap(&mut g, KeyE)?;
    }
    if g.phase(0) != Phase::Return {
        return Err(format!("Missed picking at {:?}", g.pos));
    }
    aim(&mut g, vec2(-7., 1.))?;
    aim(&mut g, vec2(-5., 1.9))?;
    talk(&mut g, "harvest", &mut capture)?;
    aim(&mut g, vec2(-7.35, 3.))?;
    talk(&mut g, "crossing", &mut capture)?;
    aim(&mut g, vec2(-6.25, 3.))?;
    aim(&mut g, vec2(-6.25, 2.))?;
    aim(&mut g, vec2(-3.6, 2.))?;
    aim(&mut g, vec2(-2.45, 3.))?;
    aim(&mut g, vec2(5., 3.))?;
    talk(&mut g, "invite", &mut capture)?;
    aim(&mut g, vec2(0., 3.))?;
    if (g.friend.y - k.bridge.y).abs() > 1.05 || g.friend.x.abs() > 1.9 {
        return Err("Companion left bridge".into());
    }
    capture("bridge", &g)?;
    aim(&mut g, vec2(-2.4, 3.))?;
    aim(&mut g, vec2(-4., 5.85))?;
    aim(&mut g, vec2(-10., 6.))?;
    for _ in 0..40 {
        g.tick()?;
    }
    if g.phase(1) != Phase::Return {
        return Err(format!("Lost companion at {:?}", g.friend));
    }
    aim(&mut g, vec2(-8., 5.1))?;
    talk(&mut g, "thanks", &mut capture)?;
    if !g.complete()
        || g.story.follower().is_some()
        || g.story.wallet().xp
            != g.story
                .profile()
                .routes
                .iter()
                .map(|q| u64::from(q.xp))
                .sum::<u64>()
    {
        return Err("Incorrect ending".into());
    }
    capture("end", &g)?;
    verify_river(&mut g, &mut capture)?;
    println!(
        "River complete, {} magic XP, {} starting spells",
        g.river.book.xp(),
        g.river.list().count()
    );
    println!(
        "{} ticks, {} fruit, {} XP, {} coins",
        g.ticks,
        g.story.fruit(),
        g.story.wallet().xp,
        g.story.wallet().gold
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn switch_and_retry_during_play() {
        let mut g = Game::new(&Kit::load(None).unwrap()).unwrap();
        tap(&mut g, KeyM).unwrap();
        assert!(g.k.golden);
        let mut original = Vec::new();
        let mut alternate = Vec::new();
        verify(&g.k, |_, frame| {
            alternate.push((
                frame.ticks,
                frame.pos,
                frame.friend,
                frame.story.fruit(),
                frame.story.wallet().xp,
            ));
            Ok(())
        })
        .unwrap();
        tap(&mut g, KeyM).unwrap();
        verify(&g.k, |_, frame| {
            original.push((
                frame.ticks,
                frame.pos,
                frame.friend,
                frame.story.fruit(),
                frame.story.wallet().xp,
            ));
            Ok(())
        })
        .unwrap();
        assert_eq!(original, alternate);
        g.keys.edge(KeyW, true);
        for _ in 0..25 {
            g.tick().unwrap();
        }
        tap(&mut g, KeyE).unwrap();
        assert!(g.story.conversation().is_some());
        g.restart().unwrap();
        g.tick().unwrap();
        assert_eq!(g.pos, g.k.spawn);
        assert!(g.story.conversation().is_none());
        assert!(!g.k.golden);
    }
    #[test]
    fn original() {
        verify(&Kit::load(None).unwrap(), |_, _| Ok(())).unwrap()
    }
    #[test]
    #[ignore = "local profiles"]
    fn mounted() {
        for f in ["story.json", "story-mh.json"] {
            let mut kit = Kit::load(Some(&private_dir().join(f))).unwrap();
            kit.mount_magic(&private_dir().join(f)).unwrap();
            verify(&kit, |_, _| Ok(())).unwrap()
        }
    }
    #[test]
    fn water_blocks_and_distance_matters() {
        let mut g = Game::new(&Kit::load(None).unwrap()).unwrap();
        tap(&mut g, KeyE).unwrap();
        assert!(g.story.conversation().is_none());
        g.keys.edge(KeyD, true);
        for _ in 0..200 {
            g.tick().unwrap()
        }
        assert!(g.pos.x < -1.89 && g.pos.x > -2.1);
        g.interrupt();
        assert!(g.keys.held.is_empty())
    }
}

fn verify_river(
    g: &mut Game,
    capture: &mut impl FnMut(&str, &Game) -> Result<(), String>,
) -> Result<(), String> {
    use crate::river::{HANDS, KEYS, STATIONS};
    let ritual = g.river.home;
    tap(g, KeyB)?;
    tap(g, Home)?;
    tap(g, KeyF)?;
    tap(g, Tab)?;
    if g.river.list().count() != 1 || !g.river.favorite(ritual.id) {
        return Err("Favourite not retained".into());
    }
    tap(g, Tab)?;
    tap(g, Home)?;
    capture("songbook", g)?;
    tap(g, KeyB)?;
    let mut notes = 0;
    for (stage, p) in STATIONS.into_iter().enumerate() {
        if stage == 1 {
            aim(g, vec2(-2.45, 3.))?;
        }
        aim(g, p)?;
        for &note in g.river.song() {
            let cost = ritual.cost * note.count_ones() as u16;
            for _ in 0..1800 {
                if g.river.book.power() >= cost {
                    break;
                }
                g.tick()?;
            }
            let before = g.river.book.power();
            for (i, key) in KEYS.into_iter().enumerate() {
                if note & (1 << i) != 0 {
                    g.keys.edge(key, true)
                }
            }
            for _ in 0..ritual.hold_ticks {
                g.tick()?;
            }
            if note == 3 {
                if HANDS.iter().any(|&h| !g.river.ready(h)) {
                    return Err("Hands not charged".into());
                }
                if g.river.notes == 0 {
                    capture("paired", g)?;
                }
            }
            for k in KEYS {
                g.keys.edge(k, false);
            }
            g.tick()?;
            if before.checked_sub(cost) != Some(g.river.book.power()) {
                return Err("Incorrect release cost".into());
            }
            notes += note.count_ones();
            for _ in 0..17 {
                g.tick()?;
            }
            if notes == 1 {
                capture("landing", g)?;
            }
            if notes == 5 {
                capture("answer", g)?;
            }
        }
        if g.river.stage != stage + 1 {
            return Err(format!("Unlit station {stage}"));
        }
    }
    if !g.lit()
        || notes != 11
        || g.river.book.xp() == 0
        || g.river
            .book
            .skill(ritual.school)
            .is_none_or(|s| s.level != 2)
    {
        return Err("River progression missing".into());
    }
    capture("festival", g)?;
    tap(g, KeyB)?;
    tap(g, Home)?;
    capture("mastery", g)?;
    tap(g, KeyB)?;
    Ok(())
}
