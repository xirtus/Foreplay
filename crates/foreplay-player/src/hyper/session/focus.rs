// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_CH_Target_Locking::Find Lock Candidate, Try Lock Target
//! and Unlock Target. Use only the tagged LI_Attributes exhibit character,
//! plus a local accessibility extension to follow the moving LI_Ping bag.
//! Chimes are original Wayfarer practice. Mirrors the activation and
//! cooldown contracts of AC_PC_AbilityManager_Abstract without game rewards.
use super::*;

const PERIOD: u32 = 240;
const WINDOW: u32 = 24;
const COST: f64 = 8.;
const COOLDOWN: u32 = 72;
const FLASH: u32 = 48;
const GUARD_RECOVERY: u32 = 56;
const GUARD_COST: f32 = 12.;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FocusView {
    pub position: Vec3,
    pub label: &'static str,
    pub locked: bool,
    pub practice: bool,
    pub mana: f32,
    pub score: u32,
    pub chain: u32,
    pub timing: f32,
    pub cooldown: u16,
    pub flash: u16,
    pub serial: u32,
    pub guarded: u32,
    pub guard_recovery: u16,
    pub guard_flash: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum Subject {
    Trainer,
    Courier,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    lock: Option<Subject>,
    last: Option<u32>,
    score: u32,
    chain: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    guard: Option<Guard>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Guard {
    last: u32,
    successes: u32,
}
fn inside_guard(tick: u32) -> bool {
    let phase = tick % PERIOD;
    phase <= 16 || phase >= PERIOD - 16
}
fn on_beat(t: u32) -> bool {
    let p = t % PERIOD;
    p <= WINDOW || p >= PERIOD - WINDOW
}
impl State {
    fn remaining(self, tick: u32, time: u32) -> u16 {
        self.last
            .map_or(0, |at| time.saturating_sub(tick.saturating_sub(at)) as u16)
    }
}
#[derive(Debug)]
pub(super) struct Focus {
    trainer: Option<Vec3>,
    state: State,
}
impl Focus {
    pub(super) fn load(world: &World) -> Self {
        let trainer = world.scene.nodes.values().find_map(|n| {
            let p = &n.properties;
            if n.class_name != "CH_AttributeManager_C"
                || p.get("package_id") != Some(&IrValue::I64(136))
                || p.get("export_id") != Some(&IrValue::I64(294))
                || p.get("hidden") == Some(&IrValue::Bool(true))
            {
                return None;
            }
            let IrValue::Array(tags) = p.get("tags")? else {
                return None;
            };
            let IrValue::Vec3(pos) = p.get("position")? else {
                return None;
            };
            tags.iter()
                .any(|tag| matches!(tag,IrValue::String(v) if v=="CanBeLocked"))
                .then_some(Vec3::from_array(*pos))
        });
        Self {
            trainer,
            state: State::default(),
        }
    }
}
impl Campaign {
    fn point_for(&self, s: Subject) -> Option<Vec3> {
        let (p, reach) = match s {
            Subject::Trainer => (self.focus.trainer? + Vec3::Y * 0.36, 14.),
            Subject::Courier => (self.ping_focus()?, 36.),
        };
        let d = self.player.position.distance_squared(p);
        (d <= reach * reach && d >= 0.04).then_some(p)
    }
    fn nearest_focus(&self) -> Option<(Subject, Vec3)> {
        [Subject::Trainer, Subject::Courier]
            .into_iter()
            .filter_map(|s| self.point_for(s).map(|p| (s, p)))
            .min_by(|(_, a), (_, b)| {
                a.distance_squared(self.player.position)
                    .total_cmp(&b.distance_squared(self.player.position))
            })
    }
    fn can_focus(&self) -> bool {
        self.play.walking()
            && !self.visiting()
            && !self.riding()
            && !self.player.mounted
            && self.play.respawn_seconds().is_none()
            && self.play.cinematic().is_none()
    }
    /// Common control hint and projected point. No string parsing or actor scan.
    pub fn focus_view(&self) -> Option<FocusView> {
        if !self.can_focus() {
            return None;
        }
        let v = self.focus.state;
        let (key, position) = match v.lock {
            Some(k) => (k, self.point_for(k)?),
            None => self.nearest_focus()?,
        };
        let practice = key == Subject::Courier && self.play.wayfarer_enabled();
        Some(FocusView {
            position,
            label: match key {
                Subject::Trainer => "Attribute guide",
                Subject::Courier => "Moving pack",
            },
            locked: v.lock.is_some(),
            practice,
            mana: self
                .play
                .attribute_values("Mana")
                .map_or(0., |m| m.0 as f32),
            score: v.score,
            chain: v.chain,
            timing: (self.tick % PERIOD) as f32 / PERIOD as f32,
            cooldown: v.remaining(self.tick, COOLDOWN),
            flash: if v.chain > 0 && practice {
                v.remaining(self.tick, FLASH)
            } else {
                0
            },
            serial: v.score,
            guarded: v.guard.map_or(0, |g| g.successes),
            guard_recovery: v.guard.map_or(0, |g| {
                GUARD_RECOVERY.saturating_sub(self.tick.saturating_sub(g.last)) as u16
            }),
            guard_flash: v.guard.filter(|g| inside_guard(g.last)).map_or(0, |g| {
                FLASH.saturating_sub(self.tick.saturating_sub(g.last)) as u16
            }),
        })
    }
    pub(super) fn step_focus(&mut self, slot: u8, travel: bool) {
        let v = self.focus.state;
        if !matches!(slot, 17 | 18) && v.lock.is_none() {
            return;
        }
        if travel || !self.can_focus() || v.lock.is_some_and(|s| self.point_for(s).is_none()) {
            self.focus.state.lock = None;
            return;
        }
        if slot == 17 {
            self.focus.state.lock = if v.lock.is_some() {
                None
            } else {
                self.nearest_focus().map(|a| a.0)
            };
        }
        let Some(s) = self.focus.state.lock else {
            return;
        };
        let Some(p) = self.point_for(s) else { return };
        if !self.rear {
            let eye =
                self.player.position + Vec3::Y * if self.player.first_person { 1.66 } else { 1.48 };
            let delta = p - eye;
            let planar = delta.x.hypot(delta.z);
            if planar > 0.04 {
                self.player.yaw = delta.x.atan2(-delta.z);
                self.player.pitch = delta.y.atan2(planar).clamp(-1.43, 1.43);
            }
        }
        if slot == 21 && s == Subject::Courier && self.play.wayfarer_enabled() {
            self.guard_pulse();
            return;
        }
        if s != Subject::Courier || slot != 18 || !self.play.wayfarer_enabled() {
            return;
        }
        if v.remaining(self.tick, COOLDOWN) > 0 {
            self.play.focus_message("Chime recharging");
            return;
        }
        if !self.play.pay_chime(COST) {
            self.play.focus_message("Chime needs 8 mana");
            return;
        }
        self.focus.state.last = Some(self.tick);
        if on_beat(self.tick) {
            self.focus.state.score += 1;
            self.focus.state.chain += 1;
            self.play.focus_message("In harmony");
        } else {
            self.focus.state.chain = 0;
            self.play.focus_message("Off beat · Try at the next ring");
        }
    }
    /// A Wayfarer training response to the moving pack, paid in real movement stamina.
    fn guard_pulse(&mut self) {
        let guard = self.focus.state.guard;
        if guard.is_some_and(|g| self.tick.saturating_sub(g.last) < GUARD_RECOVERY) {
            self.play.focus_message("Guard recovering");
            return;
        }
        if self.player.stamina < GUARD_COST {
            self.play.focus_message("Guard needs 12 stamina");
            return;
        }
        self.player.stamina -= GUARD_COST;
        let caught = inside_guard(self.tick);
        let successes = guard
            .map_or(0, |g| g.successes)
            .saturating_add(u32::from(caught));
        self.focus.state.guard = Some(Guard {
            last: self.tick,
            successes,
        });
        self.play.focus_message(if caught {
            "Pulse deflected"
        } else {
            "Missed guard window"
        });
    }
    pub(super) fn focus_snapshot(&self) -> Option<State> {
        (self.focus.state != State::default()).then_some(self.focus.state)
    }
    pub(super) fn focus_digest(&self, h: u64) -> u64 {
        let Some(s) = self.focus_snapshot() else {
            return h;
        };
        let mut h = super::super::fingerprint(
            h,
            &[match s.lock {
                None => 0,
                Some(Subject::Trainer) => 1,
                Some(Subject::Courier) => 2,
            }],
        );
        if let Some(g) = s.guard {
            h = super::super::fingerprint(h, &[21]);
            for n in [g.last, g.successes] {
                h = super::super::fingerprint(h, &n.to_le_bytes());
            }
        }
        for n in [s.last.unwrap_or(0), s.score, s.chain] {
            h = super::super::fingerprint(h, &n.to_le_bytes());
        }
        h
    }
    pub(super) fn restore_focus(&mut self, state: Option<State>) -> Result<(), String> {
        let Some(s) = state else { return Ok(()) };
        let bad_lock = s
            .lock
            .is_some_and(|v| !self.can_focus() || self.point_for(v).is_none() || self.tick == 0);
        let bad_pulse = match s.last {
            Some(t) => {
                !self.play.wayfarer_enabled()
                    || self.ping_focus().is_none()
                    || t < 2
                    || t > self.tick
                    || (s.chain != 0) != on_beat(t)
                    || s.score > 1 + t.saturating_add(WINDOW) / PERIOD
            }
            None => s.score != 0 || s.chain != 0,
        };
        let bad_guard = s.guard.is_some_and(|g| {
            !self.play.wayfarer_enabled()
                || self.ping_focus().is_none()
                || g.last < 2
                || g.last > self.tick
                || g.successes > 1 + g.last.saturating_add(16) / PERIOD
        });
        if bad_lock || bad_pulse || bad_guard || s.chain > s.score || s == State::default() {
            return Err("Invalid focus checkpoint".into());
        }
        self.focus.state = s;
        Ok(())
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn mounted_focus_restrictions() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &p, p.showcase, Some("5650"));
    let press = |slot| Command {
        slot,
        ..Default::default()
    };
    let mut game = open()?;
    for i in [18, 19, 20] {
        assert!(game.step(press(i)).is_err());
    }
    assert_eq!(game.tick, 0);
    game.step(press(17))?;
    let view = game.focus_view().unwrap();
    assert!(view.locked && !view.practice);
    let v = game.focus_snapshot().unwrap();
    game.step(Command {
        buttons: INVENTORY,
        ..Default::default()
    })?;
    assert!(game.focus_snapshot().is_none());
    assert!(game.restore_focus(Some(v)).is_err());
    let mut drill = open()?;
    drill.enable_wayfarer(&p)?;
    drill.step(press(17))?;
    assert!(
        drill
            .play
            .pay_chime(drill.play.attribute_values("Mana").unwrap().0)
    );
    drill.step(press(18))?;
    let empty = drill.focus_view().unwrap();
    assert!(empty.mana < 8. && empty.locked);
    assert_eq!(
        (empty.score, empty.chain, empty.flash, empty.cooldown),
        (0, 0, 0, 0)
    );
    for bad in [
        State {
            lock: Some(Subject::Trainer),
            ..v
        },
        State {
            last: Some(3),
            chain: 1,
            score: 1,
            ..v
        },
        State {
            last: Some(2),
            chain: 2,
            score: 1,
            ..v
        },
        State {
            last: Some(2),
            chain: 0,
            score: 1,
            ..v
        },
        State { score: 1, ..v },
        State::default(),
    ] {
        assert!(drill.restore_focus(Some(bad)).is_err());
        assert_eq!(drill.focus_snapshot(), Some(v));
    }
    Ok(())
}
