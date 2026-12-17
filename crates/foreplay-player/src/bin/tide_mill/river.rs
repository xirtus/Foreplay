// SPDX-License-Identifier: MPL-2.0
//! Original Tide Mill epilogue. The mounted spellbook supplies the two hand
//! clocks, power, schools and experience. The songs and lanterns are local.
use crate::game::Game;
use bevy_math::{Vec2, vec2};
use foreplay_core::moore_magic::{Condition, Event, Hand, Rules, Spell, Spellbook};
use std::{collections::BTreeSet, path::Path};
use winit::keyboard::KeyCode::{self, *};

pub const HANDS: [Hand; 2] = [Hand::Left, Hand::Right];
pub const KEYS: [KeyCode; 2] = [Space, KeyQ];
pub const STATIONS: [Vec2; 3] = [vec2(-4., 5.85), vec2(3.25, 3.), vec2(-2.65, 3.)];
pub const TITLES: [&str; 3] = [
    "Wake the landing",
    "Answer the east bank",
    "Light the crossing",
];
// Each step consumes one emission from every indicated hand. The last
// lantern accepts the second half of a chord within 18 ticks (300 ms).
const SONGS: [&[u8]; 3] = [&[1, 2, 1], &[2, 1], &[3, 3, 3]];
pub const NAMES: [&str; 14] = [
    "Lantern tide",
    "Mist garden",
    "Dewfall",
    "Salt bloom",
    "Brook song",
    "Cedar light",
    "First snow",
    "Star compass",
    "Reed dance",
    "Moonstone",
    "Nectar",
    "Cloud lace",
    "Low tide",
    "Wisp trail",
];

#[derive(Clone)]
pub struct River {
    pub book: Spellbook,
    pub home: Spell,
    pub page: Option<usize>,
    pub favorites: bool,
    pub stage: usize,
    pub notes: usize,
    pub glow: [u16; 2],
    pub flash: u16,
    pub message: &'static str,
    pub ttl: u16,
    pub mounted: bool,
    block: [bool; 2],
    chord: Option<(u8, u32)>,
}

impl River {
    pub fn new(path: Option<&Path>) -> Result<Self, String> {
        let mut book = if let Some(path) = path {
            let info = path
                .symlink_metadata()
                .map_err(|e| format!("Missing magic profile {} ({e})", path.display()))?;
            if !info.is_file() || info.len() != 225 {
                return Err("Invalid magic profile size".into());
            }
            let book =
                Spellbook::from_bytes(&std::fs::read(path).map_err(|e| e.to_string())?, 100)?;
            if book.known(false).count() != 12 {
                return Err("Unexpected starting spell selection".into());
            }
            book
        } else {
            let spells = [
                (48, 6, 1, true),
                (90, 12, 2, false),
                (0, 19, 3, false),
                (125, 20, 4, true),
                (60, 9, 5, false),
                (110, 10, 6, true),
            ];
            let entries: Vec<_> = spells
                .into_iter()
                .enumerate()
                .map(|(i, (hold_ticks, cost, school, dual))| Spell {
                    id: i as u16 + 1,
                    school,
                    starting: true,
                    dual,
                    hold_ticks,
                    cost,
                    duration_seconds: 8 + i as u16,
                    magnitude: 3 + i as u16,
                })
                .collect();
            Spellbook::new(
                Rules {
                    level_xp: 80,
                    rank_levels: [5, 12, 30],
                    gain: [10; 7],
                    recovery: [[7; 5]; 7],
                },
                &entries,
                100,
            )?
        };
        let home = book
            .known(false)
            .filter(|v| v.dual && v.hold_ticks > 0)
            .min_by_key(|v| (v.cost, v.hold_ticks))
            .ok_or("No paired river spell")?;
        if home.cost > 50 {
            return Err("Paired cost exceeds capacity".into());
        }
        for h in HANDS {
            book.equip(h, home.id)?;
        }
        Ok(Self {
            home,
            book,
            page: None,
            favorites: false,
            stage: 0,
            notes: 0,
            glow: [0; 2],
            flash: 0,
            message: "",
            ttl: 0,
            chord: None,
            block: [false; 2],
            mounted: path.is_some(),
        })
    }
    pub fn name(&self, spell: Spell) -> &'static str {
        if spell.id == self.home.id {
            return NAMES[0];
        }
        let i = self
            .book
            .known(false)
            .filter(|s| s.id != self.home.id)
            .position(|s| s.id == spell.id)
            .expect("known");
        NAMES[1 + i]
    }
    pub fn list(&self) -> impl Iterator<Item = Spell> + '_ {
        self.book.known(self.favorites)
    }
    pub fn favorite(&self, id: u16) -> bool {
        self.book.known(true).any(|s| s.id == id)
    }
    pub fn tuned(&self) -> bool {
        HANDS
            .iter()
            .all(|&h| self.book.equipped(h) == Some(self.home))
    }
    pub fn done(&self) -> bool {
        self.stage == 3
    }
    pub fn step(&self) -> Option<(Vec2, &'static str)> {
        Some((*STATIONS.get(self.stage)?, TITLES[self.stage]))
    }
    pub fn song(&self) -> &'static [u8] {
        SONGS.get(self.stage).copied().unwrap_or(&[])
    }
    pub fn ready(&self, h: Hand) -> bool {
        self.book
            .equipped(h)
            .is_some_and(|s| s.hold_ticks > 0 && self.book.charge(h) == s.hold_ticks)
    }
    fn say(&mut self, msg: &'static str) {
        self.message = msg;
        self.ttl = 95;
    }
    pub fn interrupt(&mut self) {
        self.book.cancel();
        self.chord = None;
        self.block = [true; 2];
    }
    fn adjust(&mut self, taps: &BTreeSet<KeyCode>) {
        let Some(mut i) = self.page else { return };
        let n = self.list().count();
        if taps.contains(&ArrowDown) || taps.contains(&KeyS) {
            i = (i + 1) % n
        }
        if taps.contains(&ArrowUp) || taps.contains(&KeyW) {
            i = (i + n - 1) % n
        }
        let spell = self.list().nth(i).expect("bounded list");
        if taps.contains(&KeyF) {
            self.book
                .favorite(spell.id, !self.favorite(spell.id))
                .unwrap();
            if self.list().count() == 0 {
                self.favorites = false;
            }
            i = i.min(self.list().count() - 1);
        }
        if taps.contains(&Tab) {
            if self.book.known(true).next().is_some() {
                self.favorites = !self.favorites;
                i = 0;
            } else {
                self.say("Mark a favourite with F first");
            }
        }
        for (h, k) in HANDS.into_iter().zip(KEYS) {
            if taps.contains(&k) {
                if self.book.equip(h, spell.id).is_err() {
                    self.say("Single hand only");
                } else {
                    self.say("Spell equipped");
                }
            }
        }
        if taps.contains(&Enter) {
            if spell.dual {
                for h in HANDS {
                    self.book.equip(h, spell.id).unwrap();
                }
                self.say("Both hands equipped");
            } else {
                self.say("Choose one hand");
            }
        }
        if taps.contains(&Home) || taps.contains(&KeyH) {
            for h in HANDS {
                self.book.equip(h, self.home.id).unwrap();
            }
            self.favorites = false;
            i = self.list().position(|s| s.id == self.home.id).unwrap();
            self.say("Lantern tide restored");
        }
        self.page = Some(i)
    }
    fn light(&mut self, hits: u8, time: u32) {
        let Some(&required) = self.song().get(self.notes) else {
            return;
        };
        let mut hit = hits;
        if required == 3 && hits != 3 {
            if let Some((other, when)) = self.chord
                && time.saturating_sub(when) <= 18
                && other != hit
            {
                hit = 3;
            } else {
                self.chord = Some((hit, time));
                self.say("Release both together");
                return;
            }
        }
        if required != hit {
            self.say("Match the next note");
            return;
        }
        self.chord = None;
        self.notes += 1;
        self.flash = 66;
        if self.notes == self.song().len() {
            self.stage += 1;
            self.notes = 0;
            self.say("Lantern lit");
        } else {
            self.say("The river answers");
        }
    }
    pub fn tick(
        &mut self,
        taps: &BTreeSet<KeyCode>,
        held: [bool; 2],
        pos: Vec2,
        time: u32,
        playing: bool,
        epilogue: bool,
    ) -> bool {
        self.ttl = self.ttl.saturating_sub(1);
        self.flash = self.flash.saturating_sub(1);
        self.glow = self.glow.map(|g| g.saturating_sub(1));
        let toggle = playing && taps.contains(&KeyB);
        if toggle {
            self.page = if self.page.is_none() { Some(0) } else { None };
            self.favorites = false;
            self.ttl = 0;
        }
        if toggle || self.page.is_some() || !playing {
            self.interrupt();
            self.book.tick([false; 2], Condition::default());
            if !toggle {
                self.adjust(taps);
            }
            return toggle || self.page.is_some();
        }
        for (block, on) in self.block.iter_mut().zip(held) {
            *block &= on;
        }
        let events = self.book.tick(
            std::array::from_fn(|i| held[i] && !self.block[i]),
            Condition::default(),
        );
        let mut hits = 0;
        for (i, event) in events.into_iter().enumerate() {
            match event {
                Some(Event::Released { spell, level_up }) => {
                    self.glow[i] = 50;
                    if spell.id == self.home.id {
                        hits |= 1 << i;
                    }
                    self.say(if level_up {
                        "School advanced"
                    } else {
                        self.name(spell)
                    });
                }
                Some(Event::InsufficientPower) => self.say("Wait for power to recover"),
                Some(Event::Canceled) => self.say("Hold until the bar is full"),
                Some(Event::Ready) => self.say("Ready to release"),
                None => (),
            }
        }
        if epilogue && self.step().is_some_and(|(p, _)| p.distance(pos) <= 1.55) {
            if hits != 0 {
                self.light(hits, time)
            }
        } else {
            self.chord = None
        }
        false
    }
}
impl Game {
    pub fn lit(&self) -> bool {
        self.complete() && self.river.done()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn step(r: &mut River, at: u32, hands: [bool; 2], pos: Vec2) {
        let _ = r.tick(&BTreeSet::new(), hands, pos, at, true, true);
    }
    #[test]
    fn short_cast_and_focus_loss_cannot_settle_a_note() {
        let mut r = River::new(None).unwrap();
        let n = u32::from(r.home.hold_ticks);
        for t in 1..n {
            step(&mut r, t, [true, false], STATIONS[0]);
        }
        step(&mut r, n, [false; 2], STATIONS[0]);
        assert_eq!((r.notes, r.book.power()), (0, 100));
        for t in n + 1..2 * n + 1 {
            step(&mut r, t, [true, false], STATIONS[0]);
        }
        assert!(r.ready(Hand::Left));
        r.interrupt();
        step(&mut r, 2 * n + 1, [true, false], STATIONS[0]);
        step(&mut r, 2 * n + 2, [false; 2], STATIONS[0]);
        assert_eq!((r.notes, r.book.power()), (0, 100));
    }
    #[test]
    fn wrong_site_and_late_pair_spend_power_without_lighting() {
        let mut r = River::new(None).unwrap();
        let n = u32::from(r.home.hold_ticks);
        for t in 0..n {
            step(&mut r, t, [true, false], STATIONS[1]);
        }
        step(&mut r, n, [false; 2], STATIONS[1]);
        assert_eq!((r.notes, r.book.power()), (0, 100 - r.home.cost));
        r.stage = 2;
        for t in n + 1..2 * n + 1 {
            step(&mut r, t, [true, true], STATIONS[2]);
        }
        for t in 2 * n + 1..2 * n + 20 {
            step(&mut r, t, [false, true], STATIONS[2]);
        }
        step(&mut r, 2 * n + 20, [false; 2], STATIONS[2]);
        assert_eq!((r.notes, r.book.power()), (0, 100 - 3 * r.home.cost));
        for t in 2 * n + 21..3 * n + 21 {
            step(&mut r, t, [true, true], STATIONS[2]);
        }
        step(&mut r, 3 * n + 21, [false, true], STATIONS[2]);
        step(&mut r, 3 * n + 22, [false; 2], STATIONS[2]);
        assert_eq!(r.notes, 1);
    }

    #[test]
    fn favorites_and_dual_gate_do_not_replace_other_hand() {
        let mut r = River::new(None).unwrap();
        r.page = Some(1);
        r.adjust(&[KeyQ].into_iter().collect());
        let expected = r.book.equipped(Hand::Right).unwrap();
        assert!(!expected.dual);
        r.adjust(&[Space].into_iter().collect());
        assert_eq!(r.book.equipped(Hand::Left), Some(r.home));
        for key in [KeyF, Tab, KeyF] {
            r.adjust(&[key].into_iter().collect());
        }
        assert!(!r.favorites);
        assert_eq!(r.book.known(true).count(), 0);
        r.adjust(&[Home].into_iter().collect());
        assert!(r.tuned());
    }
}
