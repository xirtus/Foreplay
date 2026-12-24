// SPDX-License-Identifier: MPL-2.0
//! Opt-in, original Wayfarer rules. Only the vocabulary and slot data roles
//! come from F_Ability_Set and F_Class_Definition. See ue_hyper_magic.py.
use super::{PlayState, Survival, social};
use crate::hyper::tags::MountedTags;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub(super) mod classes;
const RULES: &[u8] = include_bytes!("../../../../templates/hyper-wayfarer/rules.json");
#[derive(Clone, Copy, Debug)]
pub struct ClassInfo<'a> {
    pub name: &'a str,
    pub passive: &'a str,
    pub description: &'a str,
}
#[derive(Clone, Copy, Debug)]
pub struct SpellInfo<'a> {
    pub name: &'a str,
    pub description: &'a str,
    pub cost: u16,
    /// All effect and cooldown times are in simulation ticks at 120 Hz.
    pub cooldown: u16,
    pub active: u16,
    pub duration: u16,
    pub recharge: u16,
}
#[derive(Clone, Copy, Debug)]
pub struct WayfarerView<'a> {
    pub selected: Option<usize>,
    pub classes: [ClassInfo<'a>; 3],
    pub spells: [SpellInfo<'a>; 4],
    pub mana: f32,
    pub serial: u32,
    pub last: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Bindings {
    schema: String,
    source: String,
    classes: [String; 3],
    active: [String; 4],
    passive: [String; 3],
}
#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq)]
enum Effect {
    Health,
    Stamina,
    Ward,
    Speed,
    Recovery,
    Heal,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Class {
    name: String,
    description: String,
    passive: String,
    effect: Effect,
    strength: f64,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Spell {
    name: String,
    description: String,
    effect: Effect,
    cost: u16,
    recharge: u16,
    duration: u16,
    strength: f64,
    #[serde(default)]
    energy: f64,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Rules {
    version: u8,
    classes: [Class; 3],
    spells: [Spell; 4],
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    #[serde(default, skip_serializing_if = "super::field::Fields::empty")]
    pub(super) fields: super::field::Fields,
    pub(super) selected: Option<u8>,
    cooldown: [u16; 4],
    pulse: u8,
    serial: u32,
    last: Option<u8>,
}

#[derive(Debug)]
pub(super) struct Wayfarer {
    rules: Rules,
    bindings: Bindings,
    pub state: Journal,
    pub(super) tools: super::field::Supplies,
}
impl Wayfarer {
    fn remaining(&self, i: usize) -> u16 {
        let s = &self.rules.spells[i];
        self.state.cooldown[i].saturating_sub(s.recharge - s.duration)
    }
    fn role(&self) -> Option<&Class> {
        self.state.selected.map(|i| &self.rules.classes[i as usize])
    }
    pub fn speed(&self) -> f32 {
        if self.remaining(0) > 0 {
            1. + self.rules.spells[0].strength as f32
        } else {
            1.
        }
    }
    pub fn exposure(&self) -> f64 {
        let class = self
            .role()
            .filter(|r| r.effect == Effect::Ward)
            .map_or(1., |r| 1. - r.strength);
        if self.remaining(1) > 0 {
            class * (1. - self.rules.spells[1].strength)
        } else {
            class
        }
    }
    pub fn tick(&mut self, survival: &mut Survival) {
        let recovering = self.remaining(2);
        for t in &mut self.state.cooldown {
            *t = t.saturating_sub(1);
        }
        if self.state.selected.is_none() {
            return;
        }
        self.state.pulse = (self.state.pulse + 1) % 120;
        if !survival.can_channel("Health") {
            return;
        }
        if recovering > 0 && (recovering - 1).is_multiple_of(120) {
            let spell = &self.rules.spells[2];
            survival.channel("Stamina", spell.strength);
            survival.channel("Energy", spell.energy);
        }
        if self.state.pulse == 0
            && let Some(class) = self.role()
        {
            match class.effect {
                Effect::Health => survival.channel("Health", class.strength),
                Effect::Stamina => survival.channel("Stamina", class.strength),
                _ => {}
            }
        }
    }
    fn command(&mut self, survival: &mut Survival, slot: u8) -> String {
        if !survival.can_channel("Health") {
            return "Recover first".into();
        }
        if (10..=12).contains(&slot) {
            if self.state.cooldown != [0; 4] {
                return "Wait for all spells to recharge".into();
            }
            self.state.selected = Some(slot - 10);
            self.state.pulse = 0;
            return format!(
                "Wayfarer  ·  {}",
                self.rules.classes[(slot - 10) as usize].name
            );
        }
        if self.state.selected.is_none() {
            return "Choose a Wayfarer class first".into();
        }
        let i = (slot - 13) as usize;
        let Some(spell) = self.rules.spells.get(i) else {
            return "Unknown spell".into();
        };
        if self.state.cooldown[i] > 0 {
            return "Spell recharging".into();
        }
        if !survival.can_channel("Mana")
            || survival
                .meter("Mana")
                .is_none_or(|(v, _)| v < f64::from(spell.cost))
        {
            return "Not enough mana".into();
        }
        if spell.effect == Effect::Heal && survival.meter("Health").is_none_or(|(v, max)| v >= max)
        {
            return "Already at full health".into();
        }
        survival.channel("Mana", -f64::from(spell.cost));
        if spell.effect == Effect::Heal {
            survival.channel("Health", spell.strength);
        }
        self.state.cooldown[i] = spell.recharge;
        self.state.last = Some(i as u8);
        self.state.serial = self.state.serial.wrapping_add(1);
        spell.name.clone()
    }

    pub fn digest(&self, seed: u64) -> u64 {
        social::mix(
            seed,
            &serde_json::to_vec(&self.state).expect("integer counters"),
        )
    }
}

impl PlayState {
    pub(crate) fn start_wayfarer(
        &mut self,
        tags: &MountedTags,
        source: &str,
        raw: &[u8],
    ) -> Result<u64, String> {
        if self.base_class.is_some() || self.menu == super::Menu::Classes {
            return Err("Clear the base class first".into());
        }
        let links: Bindings =
            serde_json::from_slice(raw).map_err(|e| format!("Wayfarer bindings: {e}"))?;
        let rules: Rules =
            serde_json::from_slice(RULES).map_err(|e| format!("Wayfarer rules: {e}"))?;
        let mut unique = BTreeSet::new();
        for (prefix, set) in [
            ("Class.", links.classes.as_slice()),
            ("Ability.Active.", links.active.as_slice()),
            ("Ability.Passive.", links.passive.as_slice()),
        ] {
            for token in set {
                if !token.starts_with(prefix)
                    || !unique.insert(token)
                    || tags
                        .registry()
                        .resolve(token)
                        .ok()
                        .is_none_or(|tag| tag.as_str() != token)
                {
                    return Err("Unregistered or duplicate Wayfarer binding".into());
                }
            }
        }
        if links.schema != "foreplay.wayfarer_links/1"
            || links.source != source
            || rules.version != 1
            || rules.spells.each_ref().map(|s| s.effect)
                != [Effect::Speed, Effect::Ward, Effect::Recovery, Effect::Heal]
            || rules
                .spells
                .iter()
                .any(|s| s.recharge == 0 || s.recharge < s.duration || s.cost == 0 || s.cost > 100)
            || ["Health", "Mana", "Stamina", "Energy"]
                .iter()
                .any(|k| self.survival.meter(k).is_none())
        {
            return Err("Incompatible Wayfarer template or source".into());
        }
        self.wayfarer = Some(Wayfarer {
            rules,
            bindings: links,
            state: Journal::default(),
            tools: super::field::Supplies::load(self)?,
        });
        Ok(social::mix(social::mix(0xcbf29ce484222325, RULES), raw))
    }
    pub(crate) fn wayfarer_enabled(&self) -> bool {
        self.wayfarer.is_some()
    }
    pub(crate) fn wayfarer_input(&mut self, slot: u8) {
        if !(10..=16).contains(&slot) || !self.walking() || self.respawn_seconds().is_some() {
            return;
        }
        if let Some(mode) = self.wayfarer.as_mut() {
            let message = mode.command(&mut self.survival, slot);
            self.message(message);
        }
    }
    /// Current class, passive and active timed effects, in mounted tag order.
    /// A spent instant heal and spells on cooldown alone do not count.
    pub fn wayfarer_tags(&self) -> impl Iterator<Item = &str> {
        self.wayfarer.iter().flat_map(|mode| {
            let role = mode.state.selected.map(usize::from);
            role.into_iter()
                .flat_map(|i| {
                    [
                        mode.bindings.classes[i].as_str(),
                        mode.bindings.passive[i].as_str(),
                    ]
                })
                .chain(
                    mode.bindings
                        .active
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| mode.remaining(*i) > 0)
                        .map(|(_, tag)| tag.as_str()),
                )
        })
    }
    pub(crate) fn focus_message(&mut self, message: &str) {
        self.message(message);
    }
    pub(crate) fn pay_chime(&mut self, cost: f64) -> bool {
        if !self.wayfarer_enabled()
            || !cost.is_finite()
            || cost <= 0.
            || !self.survival.can_channel("Mana")
            || self.survival.meter("Mana").is_none_or(|v| v.0 < cost)
        {
            return false;
        }
        self.survival.channel("Mana", -cost);
        true
    }
    pub fn wayfarer(&self) -> Option<WayfarerView<'_>> {
        let mode = self.wayfarer.as_ref()?;
        Some(WayfarerView {
            selected: mode.state.selected.map(usize::from),
            classes: mode.rules.classes.each_ref().map(|c| ClassInfo {
                name: &c.name,
                passive: &c.passive,
                description: &c.description,
            }),
            spells: std::array::from_fn(|i| {
                let s = &mode.rules.spells[i];
                SpellInfo {
                    name: &s.name,
                    description: &s.description,
                    cost: s.cost,
                    cooldown: mode.state.cooldown[i],
                    active: mode.remaining(i),
                    duration: s.duration,
                    recharge: s.recharge,
                }
            }),
            mana: self.survival.meter("Mana")?.0 as f32,
            serial: mode.state.serial,
            last: mode.state.last.map(usize::from),
        })
    }
    pub(super) fn restore_wayfarer(&mut self, state: Option<Journal>) -> Result<(), String> {
        match (&mut self.wayfarer, state) {
            (None, None) => Ok(()),
            (Some(mode), Some(s))
                if s.selected.is_none_or(|i| i < 3)
                    && s.fields.valid()
                    && s.pulse < 120
                    && s.last.is_none_or(|i| i < 4)
                    && (s.selected.is_some() || s == Journal::default())
                    && (s.last.is_some() || (s.serial == 0 && s.cooldown == [0; 4]))
                    && s.cooldown
                        .iter()
                        .zip(&mode.rules.spells)
                        .all(|(n, spell)| *n <= spell.recharge) =>
            {
                mode.state = s;
                Ok(())
            }
            _ => Err("Incompatible Wayfarer checkpoint".into()),
        }
    }
}

#[cfg(test)]
mod tests;
