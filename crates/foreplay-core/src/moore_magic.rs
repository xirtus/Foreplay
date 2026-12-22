// SPDX-License-Identifier: MPL-2.0
//! Fixed-tick, two-hand magic and learn-by-use progression.
//!
//! Mirrors the roles of DoesSpellRequireCharging (BP_CombatManager.uasset),
//! GainSkillForCastingSpell and GetPowerRegenRate (BP_InGamePlayerController.uasset).
//! Numeric rules can come from an original game or from the optional private
//! fixture described in docs/ports/moores-rpg/magic.md. Presentation, target
//! selection and application of released effects belong to the game.

pub const HZ: u16 = 60;
pub const SCHOOLS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hand {
    Left,
    Right,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hydration {
    Full,
    #[default]
    Normal,
    Thirsty,
    Parched,
    Dry,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fatigue {
    #[default]
    Normal,
    Drained,
    Tired,
    Weary,
    Exhausted,
    WellRested,
    Rested,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Condition {
    pub hydration: Hydration,
    pub fatigue: Fatigue,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rules {
    pub level_xp: u16,
    pub rank_levels: [u8; 3],
    /// Progress in hundredths per release, indexed by fatigue.
    pub gain: [u8; 7],
    /// Recovery per second indexed by fatigue, then hydration.
    pub recovery: [[u8; 5]; 7],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spell {
    pub id: u16,
    pub school: u8,
    pub starting: bool,
    pub dual: bool,
    /// Hold this many ticks before release. Zero means immediate on press.
    pub hold_ticks: u16,
    pub duration_seconds: u16,
    pub cost: u16,
    pub magnitude: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Skill {
    pub level: u16,
    pub progress: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Ready,
    Canceled,
    InsufficientPower,
    Released { spell: Spell, level_up: bool },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    spell: Spell,
    known: bool,
    favorite: bool,
    remaining: u32,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Slot {
    index: Option<usize>,
    charge: u16,
    held: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spellbook {
    rules: Rules,
    entries: Vec<Entry>,
    slots: [Slot; 2],
    skills: [Skill; SCHOOLS],
    xp: u64,
    power: u16,
    capacity: u16,
    idle_ticks: u16,
}

impl Spellbook {
    pub fn new(rules: Rules, spells: &[Spell], max_power: u16) -> Result<Self, &'static str> {
        let [a, b, c] = rules.rank_levels;
        if !(0 < a && a < b && b < c)
            || rules.gain.iter().any(|g| !(1..=100).contains(g))
            || rules.level_xp == 0
            || max_power == 0
            || !(1..=4096).contains(&spells.len())
        {
            return Err("invalid progression or capacity");
        }
        let mut entries: Vec<_> = spells
            .iter()
            .map(|&spell| Entry {
                spell,
                known: spell.starting,
                favorite: false,
                remaining: 0,
            })
            .collect();
        entries.sort_unstable_by_key(|e| e.spell.id);
        if entries.windows(2).any(|w| w[0].spell.id == w[1].spell.id)
            || spells
                .iter()
                .any(|s| s.id == 0 || s.school as usize >= SCHOOLS || s.cost == 0)
        {
            return Err("invalid or duplicate spell");
        }
        Ok(Self {
            rules,
            entries,
            slots: [Slot::default(); 2],
            skills: [Skill {
                level: 1,
                progress: 0,
            }; SCHOOLS],
            xp: 0,
            power: max_power,
            capacity: max_power,
            idle_ticks: 0,
        })
    }

    /// Decode the bounded little-endian FPMGC001 fixture. Its provenance
    /// hashes are checked by the offline verifier before distribution.
    pub fn from_bytes(data: &[u8], max_power: u16) -> Result<Self, &'static str> {
        if data.len() < 57 || &data[..8] != b"FPMGC001" {
            return Err("magic header");
        }
        let word = |row: &[u8], i: usize| u16::from_le_bytes([row[i], row[i + 1]]);
        let count = word(data, 8) as usize;
        if count > 4096 || data.len() != 57 + count * 12 {
            return Err("spell count");
        }
        let rules = Rules {
            level_xp: word(data, 10),
            rank_levels: std::array::from_fn(|i| data[12 + i]),
            gain: std::array::from_fn(|i| data[15 + i]),
            recovery: std::array::from_fn(|f| std::array::from_fn(|h| data[22 + 5 * f + h])),
        };
        let mut spells = Vec::with_capacity(count);
        for row in data[57..].chunks_exact(12) {
            let flags = row[3];
            if flags & !7 != 0 || word(row, 4) == 0 {
                return Err("invalid casting flags or time");
            }
            spells.push(Spell {
                id: word(row, 0),
                school: row[2],
                starting: flags & 1 != 0,
                dual: flags & 2 != 0,
                hold_ticks: if flags & 4 != 0 { word(row, 4) } else { 0 },
                duration_seconds: word(row, 6),
                cost: word(row, 8),
                magnitude: word(row, 10),
            });
        }
        Self::new(rules, &spells, max_power)
    }

    fn index(&self, id: u16) -> Result<usize, &'static str> {
        self.entries
            .binary_search_by_key(&id, |e| e.spell.id)
            .map_err(|_| "unknown spell")
    }

    pub fn known(&self, favorites_only: bool) -> impl Iterator<Item = Spell> + '_ {
        self.entries
            .iter()
            .filter(move |e| e.known && (!favorites_only || e.favorite))
            .map(|e| e.spell)
    }

    pub fn learn(&mut self, id: u16) -> Result<bool, &'static str> {
        let i = self.index(id)?;
        let fresh = !self.entries[i].known;
        self.entries[i].known = true;
        Ok(fresh)
    }

    pub fn favorite(&mut self, id: u16, value: bool) -> Result<(), &'static str> {
        let i = self.index(id)?;
        if !self.entries[i].known {
            return Err("spell not learned");
        }
        self.entries[i].favorite = value;
        Ok(())
    }

    pub fn equip(&mut self, hand: Hand, id: u16) -> Result<(), &'static str> {
        let i = self.index(id)?;
        let h = hand as usize;
        if !self.entries[i].known {
            return Err("spell not learned");
        }
        if !self.entries[i].spell.dual && self.slots[1 - h].index == Some(i) {
            return Err("this spell cannot be equipped twice");
        }
        if self.slots[h].index != Some(i) {
            self.slots[h].index = Some(i);
            self.slots[h].charge = 0;
        }
        Ok(())
    }

    /// A menu or focus change can interrupt both charges. A held button must
    /// be released before it will arm again.
    pub fn cancel(&mut self) {
        for slot in &mut self.slots {
            slot.charge = 0;
        }
    }

    pub fn unequip(&mut self, hand: Hand) {
        let slot = &mut self.slots[hand as usize];
        slot.index = None;
        slot.charge = 0;
    }

    pub fn equipped(&self, hand: Hand) -> Option<Spell> {
        Some(self.entries[self.slots[hand as usize].index?].spell)
    }

    pub fn charge(&self, hand: Hand) -> u16 {
        self.slots[hand as usize].charge
    }
    pub fn power(&self) -> u16 {
        self.power
    }
    pub fn xp(&self) -> u64 {
        self.xp
    }
    pub fn skill(&self, school: u8) -> Option<Skill> {
        self.skills.get(school as usize).copied()
    }

    pub fn rank(&self, school: u8) -> Option<usize> {
        let level = self.skill(school)?.level;
        Some(
            self.rules
                .rank_levels
                .partition_point(|&threshold| u16::from(threshold) <= level),
        )
    }

    /// A repeat refreshes the duration of that effect without stacking it.
    pub fn active(&self) -> impl Iterator<Item = (Spell, u32)> + '_ {
        self.entries
            .iter()
            .filter(|e| e.remaining > 0)
            .map(|e| (e.spell, e.remaining))
    }

    /// Sample held inputs once per 60 Hz tick. Left then right settle against
    /// the same power balance. No auto-repeat, charges cannot be transferred,
    /// and a failed release grants neither training nor an active effect.
    pub fn tick(&mut self, held: [bool; 2], condition: Condition) -> [Option<Event>; 2] {
        for entry in &mut self.entries {
            entry.remaining = entry.remaining.saturating_sub(1);
        }
        let mut busy = false;
        let mut events = [None; 2];
        let fatigue = condition.fatigue as usize;
        for h in 0..2 {
            let slot = &mut self.slots[h];
            let previous = std::mem::replace(&mut slot.held, held[h]);
            let Some(i) = slot.index else { continue };
            let entry = &mut self.entries[i];
            let spell = entry.spell;
            if held[h] {
                if previous && slot.charge == 0 {
                    continue;
                }
                busy = true;
                if !previous && self.power < spell.cost {
                    events[h] = Some(Event::InsufficientPower);
                    continue;
                }
                if spell.hold_ticks != 0 {
                    if slot.charge < spell.hold_ticks {
                        slot.charge += 1;
                        if slot.charge == spell.hold_ticks {
                            events[h] = Some(Event::Ready);
                        }
                    }
                    continue;
                }
            } else {
                if slot.charge == 0 {
                    continue;
                }
                busy = true;
                if std::mem::take(&mut slot.charge) < spell.hold_ticks {
                    events[h] = Some(Event::Canceled);
                    continue;
                }
            }
            let Some(balance) = self.power.checked_sub(spell.cost) else {
                events[h] = Some(Event::InsufficientPower);
                continue;
            };
            self.power = balance;
            entry.remaining = u32::from(spell.duration_seconds) * u32::from(HZ);
            let skill = &mut self.skills[spell.school as usize];
            skill.progress += self.rules.gain[fatigue];
            let level_up = skill.progress > 100 && skill.level < u16::MAX;
            if skill.progress > 100 {
                skill.progress = 0;
            }
            if level_up {
                skill.level += 1;
                self.xp += u64::from(self.rules.level_xp);
            }
            events[h] = Some(Event::Released { spell, level_up });
        }
        if busy {
            self.idle_ticks = 0;
        } else {
            self.idle_ticks += 1;
            if self.idle_ticks == HZ {
                self.idle_ticks = 0;
                let rate = self.rules.recovery[fatigue][condition.hydration as usize];
                self.power = self
                    .power
                    .saturating_add(u16::from(rate))
                    .min(self.capacity);
            }
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example(power: u16) -> Spellbook {
        let spell = Spell {
            id: 1,
            school: 3,
            starting: true,
            dual: true,
            hold_ticks: 3,
            duration_seconds: 1,
            cost: 6,
            magnitude: 4,
        };
        let rules = Rules {
            level_xp: 70,
            rank_levels: [2, 3, 4],
            gain: [50; 7],
            recovery: [[2; 5]; 7],
        };
        Spellbook::new(
            rules,
            &[
                spell,
                Spell {
                    id: 2,
                    dual: false,
                    starting: false,
                    hold_ticks: 0,
                    ..spell
                },
            ],
            power,
        )
        .unwrap()
    }

    #[test]
    fn switch_cancel_and_release_are_distinct() {
        let mut b = example(20);
        let c = Condition::default();
        b.equip(Hand::Left, 1).unwrap();
        assert!(b.equip(Hand::Right, 2).is_err());
        assert!(b.favorite(2, true).is_err());
        assert!(b.learn(2).unwrap() && !b.learn(2).unwrap());
        b.favorite(2, true).unwrap();
        assert_eq!(b.known(true).next().unwrap().id, 2);
        b.tick([true, false], c);
        assert_eq!(b.tick([false, false], c)[0], Some(Event::Canceled));
        b.tick([true, false], c);
        b.cancel();
        for _ in 0..3 {
            assert_eq!(b.tick([true, false], c), [None; 2]);
        }
        b.equip(Hand::Left, 2).unwrap();
        assert!(b.equip(Hand::Right, 2).is_err());
        assert_eq!(b.tick([true, false], c), [None; 2]);
        b.tick([false, false], c);
        assert_eq!(b.power(), 20);
        assert!(matches!(
            b.tick([true, false], c)[0],
            Some(Event::Released { .. })
        ));
        assert_eq!(b.tick([true, false], c), [None; 2]);
        assert_eq!(b.power(), 14);
        assert_eq!(b.active().next().unwrap().1, 59);
        for _ in 0..59 {
            b.tick([false, false], c);
        }
        assert_eq!(b.power(), 16);
        assert_eq!(b.active().count(), 0);
    }

    #[test]
    fn competing_releases_consume_power_once_and_rollback_identically() {
        let mut b = example(10);
        for hand in [Hand::Left, Hand::Right] {
            b.equip(hand, 1).unwrap();
        }
        let c = Condition::default();
        for _ in 0..2 {
            assert_eq!(b.tick([true; 2], c), [None; 2]);
        }
        let before = b.clone();
        let replay = |book: &mut Spellbook| {
            assert_eq!(book.tick([true; 2], c), [Some(Event::Ready); 2]);
            assert_eq!(book.tick([true; 2], c), [None; 2]);
            let [first, second] = book.tick([false; 2], c);
            assert!(matches!(first, Some(Event::Released { .. })));
            assert_eq!(second, Some(Event::InsufficientPower));
            assert_eq!(book.skill(3).unwrap().progress, 50);
            assert_eq!(book.power(), 4);
            assert_eq!(book.active().count(), 1);
        };
        replay(&mut b);
        let mut second = before;
        replay(&mut second);
        assert_eq!(second, b);
    }

    #[test]
    fn exact_threshold_is_not_a_level_up() {
        let mut b = example(100);
        b.learn(2).unwrap();
        b.equip(Hand::Right, 2).unwrap();
        for count in 1..=9 {
            let result = b.tick([false, true], Condition::default());
            assert!(
                matches!(result[1],Some(Event::Released{level_up,..}) if level_up==(count%3==0))
            );
            b.tick([false; 2], Condition::default());
            assert_eq!(b.rank(3), Some(count / 3));
            assert_eq!(b.xp(), (count / 3 * 70) as u64);
            assert_eq!(b.skill(3).unwrap().progress, (count % 3 * 50) as u8);
            assert_eq!(b.active().count(), 1);
        }
        assert_eq!(
            b.skill(0),
            Some(Skill {
                level: 1,
                progress: 0
            })
        );
    }

    #[test]
    fn reject_malformed_rules_and_trailing_bytes() {
        let mut raw = vec![1; 69];
        raw[..8].copy_from_slice(b"FPMGC001");
        raw[8..10].copy_from_slice(&1u16.to_le_bytes());
        raw[12..15].copy_from_slice(&[3, 6, 8]);
        assert!(Spellbook::from_bytes(&raw, 1).is_ok());
        for n in 0..raw.len() {
            assert!(Spellbook::from_bytes(&raw[..n], 1).is_err());
        }
        for (i, x) in [(15, 101), (59, 16), (60, 8), (12, 6)] {
            let mut bad = raw.clone();
            bad[i] = x;
            assert!(Spellbook::from_bytes(&bad, 1).is_err());
        }
        raw.push(0);
        assert!(Spellbook::from_bytes(&raw, 1).is_err());
    }

    #[test]
    #[ignore = "requires local scripts/ue_moore_magic.py --write fixture"]
    fn mounted_condition_matrix_and_all_spell_releases() {
        let data = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../port_mounts/port-archives/moores-rpg/gameplay/magic.bin"
        ))
        .unwrap();
        let base = Spellbook::from_bytes(&data, 1000).unwrap();
        assert_eq!(base.known(false).count(), 12);
        assert_eq!(base.entries.len(), 14);
        let mut total_ticks = 0;
        for e in &base.entries {
            let mut b = base.clone();
            let s = e.spell;
            assert_eq!(b.learn(s.id).unwrap(), !s.starting);
            b.equip(Hand::Right, s.id).unwrap();
            assert_eq!(b.equip(Hand::Left, s.id).is_ok(), s.dual);
            let c = Condition::default();
            for t in 0..s.hold_ticks {
                let event = b.tick([false, true], c)[1];
                assert_eq!(event, (t + 1 == s.hold_ticks).then_some(Event::Ready));
                assert_eq!(b.power(), 1000);
                total_ticks += 1;
            }
            let release = b.tick([false, s.hold_ticks == 0], c)[1];
            assert_eq!(
                release,
                Some(Event::Released {
                    spell: s,
                    level_up: false
                })
            );
            assert_eq!(b.power(), 1000 - s.cost);
            assert_eq!(b.skill(s.school).unwrap().progress, 10);
            assert_eq!(
                b.active().next().map(|(_, n)| n).unwrap_or_default(),
                u32::from(s.duration_seconds) * 60
            );
        }
        assert_eq!(total_ticks, 52 * 60);
        let quick = base.known(false).find(|s| s.hold_ticks == 0).unwrap();
        for (fatigue, bonus, rate) in [
            (Fatigue::Normal, 10, 5),
            (Fatigue::WellRested, 12, 5),
            (Fatigue::Rested, 11, 5),
            (Fatigue::Exhausted, 10, 0),
        ] {
            let c = Condition {
                fatigue,
                ..Condition::default()
            };
            let mut b = base.clone();
            b.equip(Hand::Left, quick.id).unwrap();
            b.tick([true, false], c);
            for _ in 0..60 {
                b.tick([false; 2], c);
            }
            assert_eq!(b.power(), 1000 - quick.cost + rate);
            assert_eq!(b.skill(quick.school).unwrap().progress, bonus);
            for _ in 1..=100 / bonus {
                b.tick([true, false], c);
                b.tick([false; 2], c);
            }
            assert_eq!(b.xp(), 100);
            assert_eq!(
                b.skill(quick.school),
                Some(Skill {
                    level: 2,
                    progress: 0
                })
            );
        }
        assert_eq!(
            base.rules.recovery,
            [
                [6, 5, 4, 2, 1],
                [4, 4, 3, 2, 0],
                [3, 3, 2, 1, 0],
                [1, 1, 1, 1, 0],
                [0; 5],
                [6, 5, 4, 2, 1],
                [6, 5, 4, 2, 1]
            ]
        );
    }
}
