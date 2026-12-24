// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_State_Effect::Start Auto Recover Timer and Saved Recover Timer.
//! SplitMix64 over the saved activation count replaces the global float RNG.
//! An old save with no timer keeps its original unscheduled effect.
use super::{Deserialize, PlayState, State, Survival};
use crate::hyper_play::{read, social};
use std::path::Path;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    property_sha256: String,
    version: u8,
    tag: String,
    chance: f64,
    early: u64,
    late: u64,
}

#[derive(Debug, Default)]
pub(super) struct Recovery {
    policy: Option<Policy>,
    source: u64,
    suspended: bool,
}

impl Recovery {
    pub(super) fn enabled(&self) -> bool {
        self.policy.is_some() && !self.suspended
    }
    pub(super) fn start(&self, state: &mut State, id: &str) {
        if self.enabled() && self.policy.as_ref().is_some_and(|p| p.tag == id) {
            let n = state.recoveries.map_or(1, |(_, n)| n.saturating_add(1));
            state.recoveries = Some((self.source, n));
        }
    }
    pub(super) fn deadline(&self, counters: Option<(u64, u64)>, id: &str) -> Option<u64> {
        let p = self.policy.as_ref()?;
        let (source, n) = counters?;
        if source != self.source || p.tag != id {
            return None;
        }
        let mut x = n.wrapping_mul(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        let sample = ((x ^ (x >> 31)) >> 11) as f64 / 9007199254740992.;
        Some(if sample < p.chance { p.early } else { p.late })
    }
    pub(super) fn valid(&self, state: &State) -> bool {
        state.recoveries.is_none_or(|(source, n)| {
            self.enabled()
                && source == self.source
                && n != 0
                && state
                    .active
                    .iter()
                    .all(|(id, age)| self.deadline(state.recoveries, id).is_none_or(|t| *age < t))
        })
    }
}

impl Survival {
    pub(in crate::hyper_play) fn mount_recovery(
        &mut self,
        root: &Path,
        properties: &str,
    ) -> Result<(), String> {
        match root.join("recovery.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "recovery.json")?;
        let p: Policy = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if p.property_sha256 != properties
            || p.version != 1
            || p.tag != "State Effect.Bleeding"
            || p.chance != 0.75
            || (p.early, p.late) != (1200, 14400)
            || !self.effects.get(&p.tag).is_some_and(|e| e.duration <= 0.)
        {
            return Err("incompatible recovery policy".into());
        }
        self.recovery = Recovery {
            policy: Some(p),
            source: social::mix(0xcbf29ce484222325, raw.as_bytes()),
            suspended: false,
        };
        Ok(())
    }
}

/// Timing in seconds. Pulse is the signed scheduled health change before modifiers.
#[derive(Debug, Clone, PartialEq)]
pub struct ConditionView {
    pub label: String,
    pub remaining: Option<f32>,
    pub duration: Option<f32>,
    pub next_pulse: Option<f32>,
    pub pulse: f32,
    pub remedy: Option<String>,
}

impl PlayState {
    pub(crate) fn recovery_source(&self) -> u64 {
        self.survival.recovery.source
    }
    pub(crate) fn suspend_recovery(&mut self, suspend: bool) {
        self.survival.recovery.suspended = suspend;
    }
    pub fn conditions(&self) -> Vec<ConditionView> {
        let s = &self.survival;
        let seconds = |n: u64| n as f32 / 120.;
        s.state
            .active
            .iter()
            .map(|(id, &age)| {
                let effect = &s.effects[id];
                let due = s.recovery.deadline(s.state.recoveries, id).or_else(|| {
                    (effect.duration > 0.).then(|| (effect.duration * 120.).ceil() as u64)
                });
                let remaining = due.map(|t| t.saturating_sub(age));
                let mut next = None;
                let mut pulse = 0.;
                for &(interval, v) in &effect.pulses {
                    let period = ((interval * 120.).round() as u64).max(1);
                    let ticks = period - age % period;
                    if remaining.is_some_and(|r| ticks > r) {
                        continue;
                    }
                    if next.is_none_or(|n| ticks < n) {
                        next = Some(ticks);
                        pulse = 0.;
                    }
                    if next == Some(ticks) {
                        pulse += v;
                    }
                }
                let remedy = s
                    .items
                    .iter()
                    .filter(|(k, f)| f.end.contains(id) && self.hero.bag.count(k) > 0)
                    .min_by_key(|(_, f)| f.end.len())
                    .map(|(k, _)| self.label(k));
                ConditionView {
                    label: id.rsplit('.').next().unwrap_or(id).replace('_', " "),
                    remaining: remaining.map(seconds),
                    duration: due.map(seconds),
                    next_pulse: next.map(seconds),
                    pulse: pulse as f32,
                    remedy,
                }
            })
            .collect()
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn mounted_recovery_deadlines_legacy_and_reapplication() -> Result<(), String> {
    use super::{Pad, Workshop};
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let w = Workshop::from_json(&read(&root, "items.json")?)?;
    let mut s = Survival::load(&read(&root, "survival.json")?, &w)?;
    let policy: Policy = serde_json::from_str(&read(&root, "recovery.json")?).unwrap();
    assert!(s.mount_recovery(&root, "stale").is_err());
    s.mount_recovery(&root, &policy.property_sha256)?;
    let id = "State Effect.Bleeding";
    s.recovery.suspended = true;
    s.activate(id);
    for _ in 0..1201 {
        s.tick(None, 0., 1.);
    }
    assert_eq!(s.effect_ticks(id), Some(1201));
    assert!(
        !serde_json::to_string(&s.state)
            .unwrap()
            .contains("recoveries")
    );
    let old = s.snapshot();
    s.recovery.suspended = false;
    s.restore(old)?;
    s.tick(None, 0., 1.);
    assert_eq!(s.effect_ticks(id), Some(1202));
    let mut observed = std::collections::BTreeSet::new();
    for _ in 0..16 {
        s.activate(id);
        let due = s.recovery.deadline(s.state.recoveries, id).unwrap();
        assert_eq!(s.effect_ticks(id), Some(0));
        if !observed.insert(due) {
            continue;
        }
        for _ in 1..due {
            s.tick(None, 0., 1.);
        }
        assert_eq!(s.effect_ticks(id), Some(due - 1));
        let save = s.snapshot();
        let mut expired = save.clone();
        expired.0.active.insert(id.into(), due);
        assert!(s.restore(expired).is_err());
        let mut invalid = save.clone();
        invalid.0.recoveries.as_mut().unwrap().0 ^= 1;
        assert!(s.restore(invalid).is_err());
        s.touch(&Pad::Remove(id.into()));
        assert_eq!(s.effect_ticks(id), None);
        s.restore(save)?;
        s.tick(None, 0., 1.);
        assert_eq!(s.effect_ticks(id), None);
    }
    assert_eq!(observed, std::collections::BTreeSet::from([1200, 14400]));
    s.activate("State Effect.Wet");
    let dry = Pad::Remove("State Effect.Wet".into());
    s.touch(&dry);
    assert_eq!(s.effect_ticks("State Effect.Damp"), Some(0));
    s.tick(None, 0., 1.);
    s.touch(&dry);
    assert_eq!(s.effect_ticks("State Effect.Damp"), Some(1));
    Ok(())
}
