// SPDX-License-Identifier: MPL-2.0
//! Read-only Enhanced Input action dispatch. Mirrors FEnhancedActionKeyMapping
//! (EnhancedActionKeyMapping.h), UInputTriggerTimedBase (InputTriggers.cpp)
//! and UInputModifierSwizzleAxis (InputModifiers.cpp). Handlers are symbolic
//! destinations. The host remains responsible for binding gameplay operations.

use bevy_math::Vec3;
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Debug, Deserialize)]
pub struct InputMap {
    pub contexts: Vec<Context>,
    pub actions: Vec<Action>,
    pub bindings: Vec<Binding>,
    pub defaults: Vec<Defaults>,
}
#[derive(Debug, Deserialize)]
pub struct Context {
    pub file_id: u32,
    pub name: String,
    pub mappings: Vec<Mapping>,
}
#[derive(Debug, Deserialize)]
pub struct Mapping {
    pub key: String,
    pub action_id: u32,
    pub action: String,
    pub modifiers: Vec<Modifier>,
    pub triggers: Vec<Trigger>,
}
#[derive(Debug, Deserialize)]
pub struct Action {
    pub file_id: u32,
    pub name: String,
    pub dimensions: u8,
    pub consume: bool,
    pub modifiers: Vec<Modifier>,
    pub triggers: Vec<Trigger>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
pub enum Phase {
    Started,
    Triggered,
    Ongoing,
    Canceled,
    Completed,
}
#[derive(Debug, Deserialize)]
pub struct Binding {
    pub owner_id: u32,
    pub owner: String,
    pub action_id: u32,
    pub action: String,
    pub phase: Phase,
    pub handler: String,
    pub handler_class: String,
    pub entry_id: u32,
    pub handler_id: u32,
}
#[derive(Debug, Deserialize)]
pub struct Defaults {
    pub owner_id: u32,
    pub owner: String,
    pub class_name: String,
    pub super_id: Option<u32>,
    pub values: BTreeMap<String, Value>,
    pub components: BTreeMap<String, BTreeMap<String, Value>>,
}
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Value {
    Number(f64),
    Boolean(bool),
    Name(String),
}
impl Value {
    pub fn number(&self) -> Option<f64> {
        if let Self::Number(v) = self {
            Some(*v)
        } else {
            None
        }
    }
    pub fn boolean(&self) -> Option<bool> {
        if let Self::Boolean(v) = self {
            Some(*v)
        } else {
            None
        }
    }
}
impl InputMap {
    /// Most-derived override first. Ambiguous class names and cycles fail closed.
    pub fn default_value(&self, owner: &str, key: &str) -> Option<&Value> {
        let mut found = self.defaults.iter().filter(|d| d.owner == owner);
        let mut d = found.next()?;
        if found.next().is_some() {
            return None;
        }
        for _ in 0..self.defaults.len() {
            if let Some(v) = d.values.get(key) {
                return Some(v);
            }
            let id = d.super_id?;
            d = self.defaults.iter().find(|d| d.owner_id == id)?;
        }
        None
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind")]
pub enum Modifier {
    Negate {
        vector: [f32; 3],
    },
    Scalar {
        vector: [f32; 3],
    },
    SwizzleAxis {
        order: String,
    },
    ResponseCurveExponential {
        vector: [f32; 3],
    },
    DeadZone {
        mode: String,
        lower: f32,
        upper: f32,
    },
    Smooth,
}

fn modify(mut v: Vec3, mods: &[Modifier], history: &mut Vec3, dt: f32) -> Vec3 {
    for op in mods {
        v = match op {
            Modifier::Negate { vector } | Modifier::Scalar { vector } => {
                v * Vec3::from_array(*vector)
            }
            Modifier::SwizzleAxis { order } => {
                let a = |j: usize| match order.as_bytes()[j] {
                    b'X' => v.x,
                    b'Y' => v.y,
                    _ => v.z,
                };
                Vec3::new(a(0), a(1), a(2))
            }
            Modifier::ResponseCurveExponential { vector } => {
                v.signum()
                    * Vec3::new(
                        v.x.abs().powf(vector[0]),
                        v.y.abs().powf(vector[1]),
                        v.z.abs().powf(vector[2]),
                    )
            }
            Modifier::DeadZone { mode, lower, upper } => {
                let filter =
                    |x: f32| x.signum() * ((x.abs() - lower) / (upper - lower)).clamp(0., 1.);
                if mode == "Axial" {
                    Vec3::new(filter(v.x), filter(v.y), filter(v.z))
                } else if mode == "UnscaledRadial" {
                    if v.length() < *lower { Vec3::ZERO } else { v }
                } else {
                    v.normalize_or_zero() * filter(v.length())
                }
            }
            // Host-defined 30 ms smoothing in place of device-specific sample counts.
            Modifier::Smooth => {
                *history = if v == Vec3::ZERO {
                    v
                } else {
                    history.lerp(v, 1. - (-dt / 0.03).exp())
                };
                *history
            }
        }
    }
    v
}
#[derive(Debug, Deserialize)]
pub struct Trigger {
    pub kind: TriggerKind,
    pub threshold: f32,
    pub time: f32,
    pub one_shot: bool,
}
#[derive(Debug, Deserialize)]
pub enum TriggerKind {
    Pressed,
    Released,
    Down,
    Hold,
    HoldAndRelease,
    Tap,
}
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    #[default]
    None,
    Waiting,
    Fired,
}
#[derive(Clone, Copy, Debug, Default)]
struct Clock {
    held: f32,
    down: bool,
}
impl Clock {
    fn update(&mut self, t: &Trigger, value: f32, dt: f32) -> Stage {
        use Stage::*;
        let was = *self;
        self.down = value >= t.threshold;
        self.held = if self.down { was.held + dt } else { 0. };
        match t.kind {
            TriggerKind::Pressed if self.down && !was.down => Fired,
            TriggerKind::Released if !self.down && was.down => Fired,
            TriggerKind::Released if self.down => Waiting,
            TriggerKind::Down if self.down => Fired,
            TriggerKind::Hold if self.down => {
                if self.held + 1e-6 < t.time {
                    Waiting
                } else if t.one_shot && was.down && was.held + 1e-6 >= t.time {
                    None
                } else {
                    Fired
                }
            }
            TriggerKind::Tap if self.down && self.held <= t.time => Waiting,
            TriggerKind::Tap if !self.down && was.down && was.held <= t.time => Fired,
            TriggerKind::HoldAndRelease if self.down => Waiting,
            TriggerKind::HoldAndRelease if was.down && was.held + 1e-6 >= t.time => Fired,
            _ => None,
        }
    }
}

#[derive(Debug, Default)]
struct State {
    history: Vec3,
    timers: Vec<Clock>,
}
impl State {
    fn for_ops(m: &[Modifier], ts: &[Trigger]) -> Result<Self, String> {
        for op in m {
            match op {
                Modifier::SwizzleAxis { order }
                    if !matches!(
                        order.as_str(),
                        "XYZ" | "XZY" | "YXZ" | "YZX" | "ZXY" | "ZYX"
                    ) =>
                {
                    return Err("bad swizzle".into());
                }
                Modifier::DeadZone { mode, lower, upper }
                    if !matches!(mode.as_str(), "Axial" | "Radial" | "UnscaledRadial")
                        || !(0.0..*upper).contains(lower)
                        || *upper > 1. =>
                {
                    return Err("bad dead zone".into());
                }
                _ => {}
            }
        }
        if ts
            .iter()
            .any(|t| !(0.0..=1.).contains(&t.threshold) || !t.time.is_finite() || t.time < 0.)
        {
            return Err("invalid trigger".into());
        }
        Ok(Self {
            timers: vec![Clock::default(); ts.len()],
            history: Vec3::ZERO,
        })
    }
    fn stage(&mut self, ts: &[Trigger], value: Vec3, dt: f32) -> Stage {
        let size = value.length();
        self.timers
            .iter_mut()
            .zip(ts)
            .map(|(clock, t)| clock.update(t, size, dt))
            .max()
            .unwrap_or(if size > 0. { Stage::Fired } else { Stage::None })
    }
}
#[derive(Debug)]
struct Route {
    context: usize,
    mapping: usize,
    action: usize,
    state: State,
    enabled: bool,
}
#[derive(Debug)]
struct Instance {
    state: State,
    stage: Stage,
    request: Stage,
    value: Vec3,
    active: bool,
}
#[derive(Debug)]
pub struct ActionEvent<'a> {
    pub action: &'a str,
    pub action_id: u32,
    pub phase: Phase,
    pub value: Vec3,
    pub bindings: &'a [Binding],
}
#[derive(Debug)]
pub struct EnhancedInput {
    map: InputMap,
    priorities: Vec<Option<i32>>,
    routes: Vec<Route>,
    states: Vec<Instance>,
}
impl EnhancedInput {
    /// No context is active until explicitly selected. IDs disambiguate duplicate action names.
    pub fn new(mut map: InputMap) -> Result<Self, String> {
        let mut by_id = BTreeMap::new();
        let mut routes = vec![];
        let mut states = vec![];
        for (i, a) in map.actions.iter().enumerate() {
            if a.dimensions > 3 || by_id.insert(a.file_id, i).is_some() {
                return Err("invalid action".into());
            }
            states.push(Instance {
                state: State::for_ops(&a.modifiers, &a.triggers)?,
                stage: Stage::None,
                request: Stage::None,
                value: Vec3::ZERO,
                active: false,
            })
        }
        for (context, c) in map.contexts.iter().enumerate() {
            if map.contexts[..context].iter().any(|o| o.name == c.name) {
                return Err("duplicate context".into());
            }
            for (mapping, m) in c.mappings.iter().enumerate() {
                let action = *by_id.get(&m.action_id).ok_or("unknown input action")?;
                if map.actions[action].name != m.action || m.key.is_empty() {
                    return Err("input mapping mismatch".into());
                }
                routes.push(Route {
                    context,
                    mapping,
                    action,
                    state: State::for_ops(&m.modifiers, &m.triggers)?,
                    enabled: false,
                });
            }
        }
        if map
            .bindings
            .iter()
            .any(|b| !by_id.contains_key(&b.action_id))
        {
            return Err("missing bound action".into());
        }
        map.bindings.sort_by_key(|b| (b.action_id, b.phase));
        Ok(Self {
            priorities: vec![None; map.contexts.len()],
            map,
            routes,
            states,
        })
    }
    pub fn map(&self) -> &InputMap {
        &self.map
    }
    fn refresh(&mut self) {
        for r in &mut self.routes {
            let prior = self.priorities[r.context];
            let key = &self.map.contexts[r.context].mappings[r.mapping].key;
            r.enabled = prior.is_some()
                && !self.map.contexts.iter().enumerate().any(|(i, c)| {
                    self.priorities[i] > prior
                        && c.mappings.iter().any(|m| {
                            m.key == *key
                                && self
                                    .map
                                    .actions
                                    .iter()
                                    .any(|a| a.file_id == m.action_id && a.consume)
                        })
                });
            if !r.enabled {
                r.state.history = Vec3::ZERO;
                r.state.timers.fill(Clock::default())
            }
        }
    }
    /// Release held actions on focus loss, pausing, or switching bindings.
    /// Reset without emitting a synthetic release or triggering a tap.
    pub fn release_all(&mut self) {
        for r in &mut self.routes {
            r.state.history = Vec3::ZERO;
            r.state.timers.fill(Clock::default());
        }
        for a in &mut self.states {
            a.state.history = Vec3::ZERO;
            a.state.timers.fill(Clock::default());
            a.stage = Stage::None;
            a.request = Stage::None;
            a.value = Vec3::ZERO;
            a.active = false;
        }
    }
    /// Higher consuming contexts suppress lower mappings for the same physical key.
    /// Equal-priority mappings coexist for tap/hold pairs and shared actions.
    pub fn set_context(&mut self, name: &str, priority: Option<i32>) -> Result<(), String> {
        let i = self
            .map
            .contexts
            .iter()
            .position(|c| c.name == name)
            .ok_or_else(|| format!("unknown context {name}"))?;
        self.priorities[i] = priority;
        self.refresh();
        Ok(())
    }
    /// Rebind one physical source. Refuse accidental collisions and ambiguous remaps.
    pub fn rebind(
        &mut self,
        context: &str,
        action: &str,
        old_key: &str,
        new_key: &str,
    ) -> Result<(), String> {
        let c = self
            .map
            .contexts
            .iter_mut()
            .find(|c| c.name == context)
            .ok_or("unknown context")?;
        if new_key.trim().is_empty() || new_key == "None" || new_key.len() > 128 {
            return Err("invalid key".into());
        }
        if old_key != new_key && c.mappings.iter().any(|m| m.key == new_key) {
            return Err("key already assigned".into());
        }
        let mut found = c
            .mappings
            .iter_mut()
            .filter(|m| m.key == old_key && m.action == action);
        let target = found.next().ok_or("unknown source key")?;
        if found.next().is_some() {
            return Err("ambiguous mapping".into());
        }
        target.key = new_key.to_owned();
        self.refresh();
        Ok(())
    }
    /// Current physical value after mapping and action modifiers. Unbound keys read zero.
    pub fn value(&self, name: &str) -> Vec3 {
        self.map
            .actions
            .iter()
            .zip(&self.states)
            .filter(|(a, s)| a.name == name && s.active)
            .map(|(_, s)| s.value)
            .max_by(|x, y| x.length_squared().total_cmp(&y.length_squared()))
            .unwrap_or(Vec3::ZERO)
    }
    /// Supply keyboard and scalar axes in X. Return zero for unavailable devices.
    /// Emits Started before a same-frame Triggered. Events borrow dispatcher storage.
    pub fn tick(
        &mut self,
        dt: f32,
        read: impl Fn(&str) -> Vec3,
        mut emit: impl FnMut(ActionEvent<'_>),
    ) -> Result<(), String> {
        if !dt.is_finite() || dt <= 0. {
            return Err("invalid input timestep".into());
        }
        for s in &mut self.states {
            s.active = false;
            s.request = Stage::None;
            s.value = Vec3::ZERO
        }
        for r in &mut self.routes {
            if !r.enabled {
                continue;
            }
            let m = &self.map.contexts[r.context].mappings[r.mapping];
            let raw = read(&m.key);
            let v = modify(
                if raw.is_finite() { raw } else { Vec3::ZERO },
                &m.modifiers,
                &mut r.state.history,
                dt,
            );
            let s = &mut self.states[r.action];
            s.active = true;
            s.request = s.request.max(r.state.stage(&m.triggers, v, dt));
            for j in 0..3 {
                if v[j].abs() > s.value[j].abs() {
                    s.value[j] = v[j]
                }
            }
        }
        for (a, s) in self.map.actions.iter().zip(&mut self.states) {
            let v = modify(s.value, &a.modifiers, &mut s.state.history, dt);
            s.value = match a.dimensions {
                0 => {
                    if v.x != 0. {
                        Vec3::X
                    } else {
                        Vec3::ZERO
                    }
                }
                1 => Vec3::X * v.x,
                2 => Vec3::new(v.x, v.y, 0.),
                _ => v,
            };
            let stage = if !s.active {
                s.state.timers.fill(Clock::default());
                s.state.history = Vec3::ZERO;
                Stage::None
            } else if a.triggers.is_empty() {
                s.request
            } else {
                s.state.stage(&a.triggers, s.value, dt)
            };
            let mut event = |phase| {
                let key = (a.file_id, phase);
                let start = self
                    .map
                    .bindings
                    .partition_point(|b| (b.action_id, b.phase) < key);
                let end = self
                    .map
                    .bindings
                    .partition_point(|b| (b.action_id, b.phase) <= key);
                emit(ActionEvent {
                    phase,
                    action: &a.name,
                    action_id: a.file_id,
                    value: s.value,
                    bindings: &self.map.bindings[start..end],
                })
            };
            match (s.stage, stage) {
                (Stage::None, Stage::Fired) => {
                    event(Phase::Started);
                    event(Phase::Triggered)
                }
                (Stage::None, Stage::Waiting) => event(Phase::Started),
                (Stage::Waiting, Stage::None) => event(Phase::Canceled),
                (Stage::Fired, Stage::None) => event(Phase::Completed),
                (_, Stage::Waiting) => event(Phase::Ongoing),
                (_, Stage::Fired) => event(Phase::Triggered),
                _ => {}
            }
            s.stage = stage;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn trigger(kind: TriggerKind) -> Trigger {
        Trigger {
            kind,
            threshold: 0.5,
            time: 0.2,
            one_shot: false,
        }
    }
    fn action(id: u32) -> Action {
        Action {
            file_id: id,
            name: id.to_string(),
            dimensions: 1,
            consume: true,
            modifiers: vec![],
            triggers: vec![],
        }
    }
    fn assign(key: &str, id: u32) -> Mapping {
        Mapping {
            action: id.to_string(),
            action_id: id,
            key: key.into(),
            modifiers: vec![],
            triggers: vec![],
        }
    }
    fn fixture() -> InputMap {
        let mut map = InputMap {
            contexts: vec![
                Context {
                    file_id: 8,
                    name: "land".into(),
                    mappings: vec![assign("a", 1), assign("b", 2)],
                },
                Context {
                    file_id: 9,
                    name: "water".into(),
                    mappings: vec![assign("a", 2)],
                },
            ],
            actions: vec![action(1), action(2)],
            bindings: vec![],
            defaults: vec![],
        };
        map.contexts[0].mappings[0]
            .modifiers
            .push(Modifier::Negate { vector: [-1.; 3] });
        map
    }
    #[test]
    fn priority_handover_and_atomic_conflict() {
        let mut s = EnhancedInput::new(fixture()).unwrap();
        let pressed = |key: &str| if key == "a" { Vec3::X } else { Vec3::ZERO };
        s.set_context("land", Some(1)).unwrap();
        assert!(s.rebind("land", "1", "a", "b").is_err());
        s.tick(0.01, pressed, |_| {}).unwrap();
        assert_eq!(s.value("1"), -Vec3::X);
        s.set_context("water", Some(2)).unwrap();
        let mut events = vec![];
        s.tick(0.01, pressed, |e| events.push((e.action_id, e.phase)))
            .unwrap();
        assert_eq!(
            events,
            [
                (1, Phase::Completed),
                (2, Phase::Started),
                (2, Phase::Triggered)
            ]
        );
        s.set_context("water", None).unwrap();
        s.rebind("land", "1", "a", "c").unwrap();
        s.tick(0.01, pressed, |_| {}).unwrap();
        assert_eq!(s.value("1"), Vec3::ZERO);
        assert_eq!(s.value("2"), Vec3::ZERO);
    }

    #[test]
    fn timed_hold_and_release_or_cancellation() {
        let mut map = fixture();
        map.actions[0]
            .triggers
            .push(trigger(TriggerKind::HoldAndRelease));
        let mut s = EnhancedInput::new(map).unwrap();
        s.set_context("land", Some(1)).unwrap();
        let mut events = vec![];
        for down in [true, false, true, true, false, false] {
            s.tick(
                0.1,
                |k| {
                    if down && k == "a" {
                        Vec3::X
                    } else {
                        Vec3::ZERO
                    }
                },
                |e| events.push(e.phase),
            )
            .unwrap();
        }
        assert_eq!(
            events,
            [
                Phase::Started,
                Phase::Canceled,
                Phase::Started,
                Phase::Ongoing,
                Phase::Triggered,
                Phase::Completed
            ]
        );
    }
    #[test]
    fn axis_shape_and_bad_context() {
        let mut map = fixture();
        map.actions[0].dimensions = 2;
        map.actions[0].modifiers = vec![
            Modifier::DeadZone {
                mode: "Axial".into(),
                lower: 0.25,
                upper: 0.75,
            },
            Modifier::SwizzleAxis {
                order: "YXZ".into(),
            },
        ];
        let mut s = EnhancedInput::new(map).unwrap();
        assert!(s.set_context("missing", Some(1)).is_err());
        s.set_context("land", Some(1)).unwrap();
        s.tick(
            0.1,
            |k| {
                if k == "a" {
                    Vec3::new(0.5, 0.1, 0.)
                } else {
                    Vec3::ZERO
                }
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(s.value("1"), Vec3::NEG_Y * 0.5);
    }
}
