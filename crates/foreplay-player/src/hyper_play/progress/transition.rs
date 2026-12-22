// SPDX-License-Identifier: MPL-2.0
//! AC_PS_LevelManager (1910), graphs 20, 27 and 53. Local player authority
//! advances on the threshold branch. Legacy streams settle immediately.
use super::*;
use serde::Serialize;

const TIMEOUT: u16 = 2 * 120;
const HOLD: u16 = 120;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelTransition<'a> {
    pub name: &'a str,
    pub level: u32,
    pub goal_level: u32,
    pub xp: f64,
    pub threshold: Option<f64>,
    pub progress: f32,
    pub gained: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Bar {
    level: u32,
    xp: f64,
    gained: f64,
    age: u16,
    hold: u16,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::hyper_play) struct Display {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    timed: bool,
    ticks: u16,
    active: BTreeMap<String, Bar>,
}
impl Display {
    pub(in crate::hyper_play) fn empty(&self) -> bool {
        !self.timed && self.active.is_empty()
    }
}

// FInterpTo(Current, Target, WorldDeltaSeconds, 1), FCeil, FClamp
// (443,445,451,449). Compare the shared transition timer before adding
// the tick (953,944,1146). Host clock is 120 Hz, independent of drawing.
fn interpolate(current: f64, goal: f64, ticks: u16) -> f64 {
    if ticks >= TIMEOUT || current >= goal {
        return goal;
    }
    (current + (goal - current) / 120.)
        .ceil()
        .clamp(current, goal)
}
fn rounded(xp: f64) -> f64 {
    (xp * 10.).round() / 10.
}

impl Progression {
    fn potential(&self, xp: f64) -> u32 {
        let mut remaining = rounded(xp);
        let mut level = self.start;
        for &need in &self.thresholds {
            if remaining < need {
                break;
            }
            remaining -= need;
            level += 1;
        }
        level
    }
    pub(super) fn unlocked_level(&self, id: &str, xp: f64) -> u32 {
        if self.display.timed
            && !self.remote
            && let Some(b) = self.display.active.get(id)
        {
            return b.level;
        }
        self.potential(xp)
    }
    pub(super) fn observe_xp(&mut self, id: &str, previous_level: u32, xp: f64) {
        let xp = rounded(xp);
        let prev = self.seen.get(id).copied().unwrap_or_default();
        if prev == xp {
            return;
        }
        if let Some(old) = self.seen.get_mut(id) {
            *old = xp
        } else {
            self.seen.insert(id.into(), xp);
        }
        if xp < prev || self.remote {
            self.display.active.remove(id);
            return;
        }
        let delta = xp - prev;
        if let Some(bar) = self.display.active.get_mut(id) {
            bar.gained = delta;
            bar.age = 0;
            bar.hold = HOLD;
        } else {
            let spent = self.thresholds[..(previous_level - self.start) as usize]
                .iter()
                .sum::<f64>();
            self.display.active.insert(
                id.into(),
                Bar {
                    level: previous_level,
                    xp: (prev - spent).max(0.),
                    gained: delta,
                    age: 0,
                    hold: HOLD,
                },
            );
        }
        // Unpause Level up Timer resets the one clock for this manager.
        self.display.ticks = 0;
    }
    pub(in crate::hyper_play) fn restore_display(
        &mut self,
        d: Display,
        hero: &Hero,
    ) -> Result<(), String> {
        // The saved level must be re-derived from validated bar state or
        // settled XP, never accepted just because the checkpoint says so.
        self.seen = hero
            .xp
            .iter()
            .map(|(k, v)| (k.clone(), rounded(*v)))
            .collect();
        if d.ticks > TIMEOUT
            || d.active.len() > self.skills.len()
            || d.active.iter().any(|(k, b)| {
                let Some(&total) = self.seen.get(k) else {
                    return true;
                };
                let goal = self.potential(total);
                if !self.skills.contains(k)
                    || !(self.start..=goal).contains(&b.level)
                    || !(1..=HOLD).contains(&b.hold)
                    || !b.gained.is_finite()
                    || b.gained <= 0.
                    || b.gained > total
                    || !b.xp.is_finite()
                    || b.xp < 0.
                {
                    return true;
                }
                let i = (b.level - self.start) as usize;
                let target = if b.level == goal {
                    (total - self.thresholds[..i].iter().sum::<f64>()).max(0.)
                } else {
                    self.thresholds[i]
                };
                b.xp > target || (b.hold < HOLD && (b.level != goal || b.xp != target))
            })
        {
            return Err("Invalid level transition".into());
        }
        self.display = d;
        Ok(())
    }
}

impl PlayState {
    pub fn player_level_clock(&self) -> bool {
        self.progression.display.timed
    }
    pub(crate) fn enable_player_level_clock(&mut self) {
        self.progression.display.timed = true;
    }
    pub(in crate::hyper_play) fn level_digest(&self, h: u64) -> u64 {
        if self.player_level_clock() {
            social::mix(
                social::mix(h, b"xp-clock1"),
                &serde_json::to_vec(&self.progression.display).expect("finite level clock"),
            )
        } else {
            h
        }
    }
    pub(in crate::hyper_play) fn level_peer(&mut self, guest: bool) {
        let p = &mut self.progression;
        p.remote = guest && p.display.timed;
        if p.remote && !p.display.active.is_empty() {
            p.display.active.clear();
            p.display.ticks = 0;
            self.settle();
        }
    }
    pub(in crate::hyper_play) fn advance_level_display(&mut self) {
        let p = &mut self.progression;
        if p.display.active.is_empty() {
            return;
        }
        let ticks = p.display.ticks;
        let mut pending = false;
        let mut crossed = false;
        // Hold a full interval through this tick. The graph tests >= at
        // entry before updating XP, so the following tick promotes it.
        let mut active = std::mem::take(&mut p.display.active);
        active.retain(|id, b| {
            let goal = p.potential(p.seen[id]);
            let index = (b.level - p.start) as usize;
            b.age = b.age.saturating_add(1);
            if b.level < goal {
                // Level Up consumes exactly the threshold and resets current
                // XP. Carry overflow to the next level (413,423,412).
                let limit = p.thresholds[index];
                if b.xp >= limit {
                    b.level += 1;
                    crossed = true;
                    b.xp = 0.;
                } else {
                    b.xp = interpolate(b.xp, limit, ticks);
                }
                pending = true;
            } else {
                let target = (p.seen[id] - p.thresholds[..index].iter().sum::<f64>()).max(0.);
                if b.xp == target {
                    b.hold -= 1;
                } else {
                    b.xp = interpolate(b.xp, target, ticks);
                    pending |= b.xp != target;
                }
            }
            b.hold != 0
        });
        p.display.active = active;
        if pending {
            p.display.ticks = (ticks + 1).min(TIMEOUT);
        } else if p.display.active.is_empty() {
            p.display.ticks = 0;
        }
        if crossed && p.display.timed {
            self.settle();
        }
    }
    pub(in crate::hyper_play) fn shown_progress(&self, id: &str) -> (u32, f64, Option<f64>) {
        let p = &self.progression;
        if let Some(b) = p.display.active.get(id) {
            (
                b.level,
                b.xp,
                p.thresholds.get((b.level - p.start) as usize).copied(),
            )
        } else {
            let (xp, threshold) = p.remainder(&self.hero, id);
            (self.hero.levels[id], xp, threshold)
        }
    }
    /// Most recent active award. On ties show character progression first.
    /// Use character_level() for unlocks. The target can precede settlement.
    pub fn level_transition(&self) -> Option<LevelTransition<'_>> {
        let p = &self.progression;
        let (id, b) = p
            .display
            .active
            .iter()
            .min_by_key(|(k, b)| (b.age, *k != &p.character))?;
        let (level, xp, threshold) = self.shown_progress(id);
        Some(LevelTransition {
            name: self.profile.labels.get(id).map_or("Skill", String::as_str),
            level,
            goal_level: p.potential(p.seen[id]),
            xp,
            threshold,
            progress: threshold.map_or(1., |t| (xp / t).clamp(0., 1.) as f32),
            gained: b.gained,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interpolation_ceil_fraction_and_timeout() {
        assert_eq!(interpolate(0., 2957., 0), 25.);
        assert_eq!(interpolate(0., 0.3, 0), 0.3);
        assert_eq!(interpolate(20.1, 42., 239), 21.);
        assert_eq!(interpolate(20.1, 42., 240), 42.);
        assert_eq!(interpolate(42., 42., 239), 42.);
    }

    #[test]
    #[ignore = "requires mounted Hyper"]
    fn level_transition_placed_pickup_midflight_and_legacy_restore() -> Result<(), String> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let p = crate::hyper::Project::mount(&root)?;
        let w = p.instantiate(p.resolve("LI_Levels")?)?;
        let fresh = || PlayState::load(&root, &w.scene);
        let mut s = fresh()?;
        let i = s
            .objects
            .iter()
            .position(|o| matches!(o.kind, Kind::Experience(_, 250.)))
            .unwrap();
        let pos = s.objects[i].pos;
        let Kind::Experience(id, _) = s.objects[i].kind.clone() else {
            unreachable!()
        };
        let idle = PlayInput::default();
        s.step(
            pos,
            PlayInput {
                use_object: true,
                ..idle
            },
        );
        assert_eq!(s.hero.levels[&id], 4);
        let first = s.level_transition().unwrap();
        assert_eq!(
            (first.level, first.xp, first.goal_level, first.gained),
            (1, 1., 4, 250.)
        );
        for _ in 1..50 {
            s.step(pos, idle)
        }
        assert_eq!(s.shown_progress(&id), (1, 50., Some(50.)));
        s.step(pos, idle);
        assert_eq!(s.shown_progress(&id), (2, 0., Some(68.)));
        for _ in 0..9 {
            s.step(pos, idle)
        }
        let encoded = serde_json::to_value(s.snapshot()).unwrap();
        let mut restored = fresh()?;
        restored.restore(serde_json::from_value(encoded.clone()).unwrap())?;
        assert_eq!(s.digest(), restored.digest());
        assert_eq!(s.level_transition(), restored.level_transition());
        for field in ["level", "xp", "gained", "hold"] {
            let mut bad = encoded.clone();
            bad["level_display"]["active"][&id][field] = 999.into();
            assert!(
                fresh()?
                    .restore(serde_json::from_value(bad).unwrap())
                    .is_err()
            );
        }
        let mut old = encoded;
        old.as_object_mut().unwrap().remove("level_display");
        let mut legacy = fresh()?;
        legacy.restore(serde_json::from_value(old).unwrap())?;
        assert!(legacy.level_transition().is_none());
        assert_eq!(legacy.shown_progress(&id), (4, 25., Some(130.)));
        let mut displays = vec![];
        for _ in 0..420 {
            let step = PlayInput {
                use_object: true,
                ..idle
            };
            for x in [&mut s, &mut restored, &mut legacy] {
                x.step(pos, step)
            }
            assert_eq!(s.level_transition(), restored.level_transition());
            if let Some(t) = s.level_transition() {
                if displays.last() != Some(&t.level) {
                    displays.push(t.level)
                }
                assert!((0.0..=1.).contains(&t.progress));
            }
        }
        assert_eq!(displays, [2, 3, 4]);
        assert!(s.level_transition().is_none());
        assert_eq!(s.digest(), legacy.digest());
        assert_eq!(s.digest(), restored.digest());
        assert_eq!(s.hero.xp[&id], 250.);
        assert_eq!(s.shown_progress(&id), legacy.shown_progress(&id));
        assert!(
            serde_json::to_value(s.snapshot())
                .unwrap()
                .get("level_display")
                .is_none()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires mounted Hyper"]
    fn level_transition_accumulation_overflow_cap_and_no_extra_points() -> Result<(), String> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let p = crate::hyper::Project::mount(&root)?;
        let w = p.instantiate(p.resolve("LI_Levels")?)?;
        let mut s = PlayState::load(&root, &w.scene)?;
        let id = s.progression.character.clone();
        s.hero.xp.insert(id.clone(), 35.3);
        s.settle();
        for _ in 0..9 {
            s.advance_level_display();
        }
        assert_eq!(s.level_transition().unwrap().xp, 9.);
        s.hero.xp.insert(id.clone(), 50.4);
        s.settle();
        assert_eq!(s.available_points(), [1; 3]);
        let t = s.level_transition().unwrap();
        assert_eq!(t.xp, 9.);
        assert!((t.gained - 15.1).abs() < 1e-6);
        let cap = s.progression.thresholds.iter().sum::<f64>();
        s.hero.xp.insert(id.clone(), cap + 7.);
        s.settle();
        let before = s.digest();
        let earned = s.available_points();
        let mut top = false;
        for _ in 0..600 {
            s.advance_level_display();
            if let Some(t) = s.level_transition()
                && t.threshold.is_none()
            {
                assert_eq!(t.progress, 1.);
                assert_eq!(t.level, 99);
                top = true;
            }
        }
        assert!(top && s.level_transition().is_none());
        assert_eq!(s.shown_progress(&id), (99, 7., None));
        assert_eq!(s.digest(), before);
        assert_eq!(s.available_points(), earned);
        Ok(())
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn player_level_clock_real_overflow_and_guest() -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = crate::hyper::Project::mount(&root)?;
    let w = p.instantiate(p.resolve("LI_Levels")?)?;
    let fresh = || PlayState::load(&root, &w.scene);
    let mut s = fresh()?;
    s.enable_player_level_clock();
    let pickup = s
        .objects
        .iter()
        .find(|o| matches!(o.kind, Kind::Experience(_, 250.)))
        .unwrap();
    let Kind::Experience(id, _) = pickup.kind.clone() else {
        unreachable!()
    };
    let pos = pickup.pos;
    for tick in 1..=241 {
        s.step(
            pos,
            PlayInput {
                use_object: tick == 1,
                ..Default::default()
            },
        );
        let expected = match tick {
            1..=50 => 1,
            51..=119 => 2,
            120..=227 => 3,
            _ => 4,
        };
        assert_eq!(s.hero.levels[&id], expected, "tick {tick}");
        assert_eq!(s.hero.xp[&id], 250.);
        if tick == 50 {
            let mut saved = serde_json::to_value(s.snapshot()).unwrap();
            let mut guest = fresh()?;
            guest.restore(serde_json::from_value(saved.clone()).unwrap())?;
            guest.step(
                pos,
                PlayInput {
                    guest: true,
                    ..Default::default()
                },
            );
            assert_eq!(guest.hero.levels[&id], 4);
            assert!(guest.level_transition().is_none());
            saved["level_display"]["active"][&id]["level"] = 2.into();
            assert!(
                fresh()?
                    .restore(serde_json::from_value(saved).unwrap())
                    .is_err()
            );
        }
    }
    assert_eq!(s.shown_progress(&id), (4, 25., Some(130.)));
    Ok(())
}
