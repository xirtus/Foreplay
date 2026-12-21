// SPDX-License-Identifier: MPL-2.0
//! Mirrors data roles of `AC_CH_Attribute_Manager_Base` (104), `F_State_Effects` /
//! `DT_Attribute_State_Effects` (246), and `BP_Interact_Location_Water` (`HYPER_SPEC.md` §5).
//! All live 120 Hz survival vitals stepping and mutations execute authoritatively inside
//! [`foreplay_sim::SimWorld`] via [`crate::sim_bridge::LiveSurvivalKernel`].
mod conditions;
use super::{Inventory, NodeId, PlayState, Workshop};
use crate::sim_bridge::{
    HyperEffectSpec, HyperMeterSpec, HyperSurvivalSpec, HyperSurvivalState, LiveSurvivalKernel,
};
pub use conditions::ConditionView;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Deserialize)]
struct Meter {
    initial: f64,
    maximum: f64,
    threshold: f64,
    zero: Option<String>,
    low: Option<String>,
    regen: f64,
    drain: f64,
}
#[derive(Debug, Deserialize)]
struct Effect {
    duration: f64,
    speed: f64,
    cancels: Vec<String>,
    successor: Vec<String>,
    pulses: Vec<(f64, f64)>,
    rates: BTreeMap<String, [f64; 2]>,
}
#[derive(Debug, Deserialize)]
struct Food {
    change: BTreeMap<String, f64>,
    start: Vec<String>,
    end: Vec<String>,
}
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    current: BTreeMap<String, f64>,
    active: BTreeMap<String, u64>,
    off: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    dirty_drinks: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recoveries: Option<(u64, u64)>,
}

#[derive(Debug, Deserialize)]
pub(super) struct Survival {
    schema: String,
    pub capacity: usize,
    pub weight: f64,
    pub icons: BTreeMap<String, u32>,
    chests: BTreeMap<String, usize>,
    loot: BTreeMap<String, BTreeMap<String, (u32, u32, f64)>>,
    meters: BTreeMap<String, Meter>,
    effects: BTreeMap<String, Effect>,
    items: BTreeMap<String, Food>,
    pad_default: String,
    remove: BTreeSet<String>,
    /// Authoritative `foreplay-sim` survival kernel (single source of truth).
    #[serde(skip)]
    sim: LiveSurvivalKernel,
    /// Serialized snapshot projection synced from `sim` for `PlayState::digest()` and saves.
    #[serde(skip)]
    state: State,
    #[serde(skip)]
    recovery: conditions::Recovery,
}

#[derive(Debug, Clone)]
pub(super) enum Pad {
    Activate(String),
    Remove(String),
    Toggle(String),
    Consume(String),
}
impl Pad {
    pub fn title(&self) -> String {
        match self {
            Self::Remove(t) => format!("Remove {}", t.rsplit('.').next().unwrap_or(t)),
            Self::Activate(t) => format!("Apply {}", t.rsplit('.').next().unwrap_or(t)),
            Self::Toggle(t) => format!("Toggle {t}"),
            Self::Consume(t) => format!("Drain {t}"),
        }
    }
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}
impl Survival {
    fn sync_state_projection(&mut self) {
        self.sim.project_into(
            &mut self.state.current,
            &mut self.state.active,
            &mut self.state.off,
        );
    }

    fn apply_recovery_hooks(&mut self, activated: Vec<String>) {
        for tag in activated {
            self.recovery.start(&mut self.state, &tag);
        }
    }

    pub(super) fn effect_ticks(&self, tag: &str) -> Option<u64> {
        self.sim.effect_ticks(tag)
    }

    pub(super) fn drink(&mut self, dirty: bool) -> bool {
        // BP_Interact_Location_Water::Interact K2 nodes 19, 21, 22, 32, 16.
        let (_, activated) = self.sim.apply_meter_delta("Hydration", 50., false);
        self.apply_recovery_hooks(activated);
        if dirty {
            self.state.dirty_drinks = self.state.dirty_drinks.wrapping_add(1);
            let sample = self
                .state
                .dirty_drinks
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if sample > u64::MAX / 2 {
                self.activate("State Effect.Sick");
                return true;
            }
        }
        self.sync_state_projection();
        false
    }

    pub fn load(input: &str, w: &Workshop) -> Result<Self, String> {
        let mut s: Self = serde_json::from_str(input).map_err(|e| e.to_string())?;
        if s.schema != "foreplay.hyper_survival/1"
            || !s.meters.contains_key("Hydration")
            || !s.effects.contains_key("State Effect.Sick")
            || !s.meters.contains_key("Health")
            || !s.meters.contains_key("Stamina")
            || !(1..=4096).contains(&s.capacity)
            || !(0.1..=1e7).contains(&s.weight)
            || s.meters
                .values()
                .any(|m| m.maximum <= 0. || !(0.0..=m.maximum).contains(&m.initial))
            || s.effects
                .values()
                .any(|e| e.pulses.iter().any(|(t, _)| *t <= 0.0))
            || s.loot.values().any(|list| {
                list.iter().any(|(k, (lo, hi, p))| {
                    !w.items.contains_key(k)
                        || *lo == 0
                        || lo > hi
                        || *hi > 100_000
                        || !(0.0..=1.).contains(p)
                })
            })
        {
            return Err("incompatible survival data".into());
        }
        let spec = s.export_sim_survival_spec();
        s.sim = LiveSurvivalKernel::from_spec(&spec);
        s.sync_state_projection();
        Ok(s)
    }

    pub fn chest(&self, cls: &str, id: NodeId, w: &Workshop) -> Result<Option<Inventory>, String> {
        if let Some(n) = self.chests.get(cls) {
            return Ok(Some(Inventory::new(*n, 1e9)));
        }
        let Some(list) = self.loot.get(cls) else {
            return Ok(None);
        };
        // Tier assignment and reproducible independent draws are local policy.
        let mut seed = (u64::from(id.index) << 32) | u64::from(id.generation.get());
        let mut random = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let mut bag = Inventory::new(self.capacity, 1e9);
        for (k, &(lo, hi, p)) in list {
            if f64::from(random()) / 4294967296.0 < p {
                let count = lo + random() % (hi - lo + 1);
                if bag.slots.len() == self.capacity {
                    break;
                }
                bag.add_item(k, count, &w.catalog)
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(Some(bag))
    }
    pub fn pad(
        &self,
        cls: &str,
        fields: &str,
        identity: Option<(i64, i64)>,
    ) -> Result<Option<Pad>, String> {
        let Some(role) = cls.strip_prefix("BP_InteractionPad_Attributes_") else {
            return Ok(None);
        };
        let v: serde_json::Value = serde_json::from_str(fields).map_err(|e| e.to_string())?;
        Ok(match role {
            "Activate_Effect_C" => v["Effect"]["tag"]
                .as_str()
                .filter(|k| self.effects.contains_key(*k))
                .map(|k| {
                    if v["Remove?"].as_bool().unwrap_or_else(|| {
                        identity.is_some_and(|(a, b)| self.remove.contains(&format!("{a}/{b}")))
                    }) {
                        Pad::Remove(k.to_owned())
                    } else {
                        Pad::Activate(k.to_owned())
                    }
                }),
            "SwtichUse_C" => v["Attribute"]["tag"]
                .as_str()
                .and_then(|k| k.rsplit('.').next())
                .filter(|k| self.meters.contains_key(*k))
                .map(|k| Pad::Toggle(k.to_owned())),
            "Consume_C" => {
                let target = v["which attribute"].as_str().unwrap_or(&self.pad_default);
                self.meters
                    .keys()
                    .find(|k| {
                        k.eq_ignore_ascii_case(if target == "magic" { "Mana" } else { target })
                    })
                    .cloned()
                    .map(Pad::Consume)
            }
            _ => None,
        })
    }

    fn activate(&mut self, id: &str) {
        if self.sim.activate_effect(id) {
            self.recovery.start(&mut self.state, id);
            self.sync_state_projection();
        }
    }
    pub fn touch(&mut self, p: &Pad) {
        match p {
            Pad::Remove(id) => {
                let activated = self.sim.remove_effect(id, self.recovery.enabled());
                self.apply_recovery_hooks(activated);
                self.sync_state_projection();
            }
            Pad::Activate(id) => self.activate(id),
            Pad::Toggle(k) => {
                self.sim.toggle_meter(k);
                self.sync_state_projection();
            }
            Pad::Consume(_) => {}
        }
    }
    pub fn meter(&self, id: &str) -> Option<(f64, f64)> {
        self.sim.meter(id)
    }
    pub fn increase_max(&mut self, id: &str, delta: f64) -> Result<(), String> {
        self.sim.increase_max(id, delta)?;
        if let Some(m) = self.meters.get_mut(id) {
            m.maximum += delta;
        }
        Ok(())
    }
    pub fn advance_skill(&mut self, health: f64, regen: f64, drain: f64) {
        let activated = self.sim.advance_skill(health, regen, drain);
        let [hp_max, hp_regen, stam_drain] = self.sim.health_max_regen_stamina_drain();
        if let Some(hp) = self.meters.get_mut("Health") {
            hp.maximum = hp_max;
            hp.regen = hp_regen;
        }
        if let Some(stam) = self.meters.get_mut("Stamina") {
            stam.drain = stam_drain;
        }
        self.apply_recovery_hooks(activated);
        self.sync_state_projection();
    }
    pub fn food(&mut self, id: &str) {
        let Some(item) = self.items.get(id) else {
            return;
        };
        let changes: Vec<(&str, f64)> = item.change.iter().map(|(k, &v)| (k.as_str(), v)).collect();
        let end: Vec<&str> = item.end.iter().map(String::as_str).collect();
        let start: Vec<&str> = item.start.iter().map(String::as_str).collect();
        let activated = self.sim.apply_consumable(&changes, &end, &start);
        self.apply_recovery_hooks(activated);
        self.sync_state_projection();
    }
    pub(super) fn can_channel(&self, id: &str) -> bool {
        self.sim.can_channel(id)
    }
    pub(super) fn channel(&mut self, id: &str, amount: f64) {
        let (_, activated) = self.sim.apply_meter_delta(id, amount, true);
        self.apply_recovery_hooks(activated);
        self.sync_state_projection();
    }
    pub fn tick(&mut self, drain: Option<&str>, pad_delta: f64, exposure: f64) {
        let deadlines: Vec<(&str, u64)> = if self.state.recoveries.is_some() {
            self.state
                .active
                .keys()
                .filter_map(|k| {
                    self.recovery
                        .deadline(self.state.recoveries, k)
                        .map(|due| (k.as_str(), due))
                })
                .collect()
        } else {
            Vec::new()
        };
        let activated = self.sim.step(drain, pad_delta, exposure, &deadlines);
        self.apply_recovery_hooks(activated);
        self.sync_state_projection();
    }
    pub fn scale(&self) -> f32 {
        self.sim.speed_scale()
    }
    pub fn rows(&self) -> Vec<(String, f32)> {
        self.sim.meter_ratios(&[
            "Health",
            "Stamina",
            "Mana",
            "Food",
            "Hydration",
            "Energy",
            "Oxygen",
            "Shield",
        ])
    }
    // Preserve exact floating point accumulation across multi-level gains.
    pub fn snapshot(&self) -> (State, [f64; 3]) {
        (
            self.state.clone(),
            self.sim.health_max_regen_stamina_drain(),
        )
    }
    pub fn restore(&mut self, (state, stats): (State, [f64; 3])) -> Result<(), String> {
        let refs = self.sim.health_max_regen_stamina_drain();
        if stats
            .iter()
            .zip(refs)
            .any(|(v, r)| !v.is_finite() || (*v - r).abs() > 1e-9)
            || !self.recovery.valid(&state)
            || !state.current.keys().eq(self.meters.keys())
            || state.current.iter().any(|(k, v)| {
                !(0.0..=if k == "Health" {
                    stats[0]
                } else {
                    self.meters[k].maximum
                })
                    .contains(v)
            })
            || !state.off.iter().all(|k| self.meters.contains_key(k))
            || state.active.iter().any(|(tag, age)| {
                self.effects
                    .get(tag)
                    .is_none_or(|e| e.duration > 0. && *age >= (e.duration * 120.).ceil() as u64)
            })
        {
            return Err("saved survival state".into());
        }
        self.sim.restore_state(
            &state.current,
            &state.active,
            &state.off,
            stats[0],
            stats[1],
            stats[2],
        );
        if let Some(hp) = self.meters.get_mut("Health") {
            hp.maximum = stats[0];
            hp.regen = stats[1];
        }
        if let Some(stam) = self.meters.get_mut("Stamina") {
            stam.drain = stats[2];
        }
        self.state = state;
        self.sync_state_projection();
        Ok(())
    }
    pub fn state(&self) -> impl Serialize + '_ {
        &self.state
    }

    /// Read-only schema & live-state exporter bridging `hyper_play::survival::Survival`
    /// directly into `foreplay_sim::SurvivalSchema` / `SimWorld` without mutating any state.
    pub(crate) fn export_sim_survival_spec(&self) -> HyperSurvivalSpec {
        let meters = self
            .meters
            .iter()
            .map(|(name, m)| {
                let default_drains = matches!(name.as_str(), "Food" | "Hydration" | "Energy");
                let rate_per_sec = if default_drains {
                    -m.drain.max(0.0)
                } else {
                    m.regen.max(0.0)
                };
                let low_threshold = if m.low.is_some() || m.threshold > 0.0 {
                    Some(m.threshold)
                } else {
                    None
                };
                HyperMeterSpec {
                    name: name.clone(),
                    min: 0.0,
                    max: m.maximum,
                    initial: m.initial,
                    regen: m.regen,
                    drain: m.drain,
                    rate_per_sec,
                    default_drains,
                    low_threshold,
                    high_threshold: None,
                    low_effect: m.low.clone(),
                    zero_effect: m.zero.clone(),
                }
            })
            .collect();

        let effects = self
            .effects
            .iter()
            .map(|(name, e)| {
                let primary_pulse = e.pulses.first().copied();
                HyperEffectSpec {
                    name: name.clone(),
                    duration_secs: e.duration,
                    pulse_interval_secs: primary_pulse.map(|(secs, _)| secs),
                    pulse_meter: primary_pulse.map(|_| "Health".to_owned()),
                    pulse_delta: primary_pulse.map_or(0.0, |(_, delta)| delta),
                    pulses: e.pulses.clone(),
                    rate_modifiers: e.rates.clone(),
                    cancels: e.cancels.clone(),
                    successor: e.successor.first().cloned(),
                    successors: e.successor.clone(),
                    speed_multiplier: e.speed,
                }
            })
            .collect();

        HyperSurvivalSpec {
            meters,
            effects,
            state: HyperSurvivalState {
                current_meters: self.state.current.clone(),
                active_effects: self.state.active.clone(),
                disabled_meters: self.state.off.clone(),
                dirty_drinks: self.state.dirty_drinks,
            },
        }
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn restoring_food_immediately_clears_both_thresholds() {
    use super::read;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let w = Workshop::from_json(&read(&path, "items.json").unwrap()).unwrap();
    let mut model = Survival::load(&read(&path, "survival.json").unwrap(), &w).unwrap();
    let food = &model.meters["Food"];
    let low = food.low.clone().unwrap();
    let empty = food.zero.clone().unwrap();
    let id = model
        .items
        .iter()
        .find(|(_, i)| {
            i.change.get("Food").is_some_and(|v| *v > food.threshold) && i.end.is_empty()
        })
        .unwrap()
        .0
        .clone();
    model.sim.set_meter_raw("Food", 0.);
    model.sync_state_projection();
    model.activate(&low);
    model.activate(&empty);
    assert!(model.state.active.contains_key(&empty));
    model.food(&id);
    assert!(!model.state.active.contains_key(&low));
    assert!(!model.state.active.contains_key(&empty));
}

#[test]
#[ignore = "requires mounted Hyper"]
fn level_scaling_replays_all_normalized_keys() {
    use super::{PlayState, progress::Scaling, read};
    use crate::hyper::Project;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&path).unwrap();
    let w = p.instantiate(p.resolve("LI_Levels").unwrap()).unwrap();
    let mut s = PlayState::load(&path, &w.scene).unwrap();
    let mut bogus = read(&path, "skill-scaling.json").unwrap();
    bogus = bogus.replace("max_health", "bad");
    assert!(Scaling::load(&bogus).is_err());
    let track = match &s
        .objects
        .iter()
        .find(|o| matches!(&o.kind,super::Kind::Experience(_,xp) if *xp<225. && !s.practice_target(o.node)))
        .unwrap()
        .kind
    {
        super::Kind::Experience(tag, _) => tag.clone(),
        _ => unreachable!(),
    };
    for xp in [50., 1e9] {
        s.hero.xp.insert(track.clone(), xp);
        s.settle();
        let fraction = if xp == 50. { 1. / 98. } else { 1. };
        assert!((s.survival.meters["Health"].maximum - 100. - fraction * 1000.).abs() < 1e-7);
        assert_eq!(
            s.survival.meters["Health"].maximum,
            s.survival.state.current["Health"]
        );
        assert_eq!(s.survival.meters["Health"].regen, 0.2);
        assert!((s.survival.meters["Stamina"].drain - 15. + fraction * 5. / 99.).abs() < 1e-7);
        assert!((s.base_damage_bonus() - fraction * 100.).abs() < 1e-7);
        let before = s.digest();
        s.settle();
        assert_eq!(before, s.digest());
    }
}

// Mirrors AC_CH_Extended_Mover.OnMovementModeChanged. Use the mounted
// non-persistent attribute and its threshold events, not a second charge.
impl super::PlayState {
    pub(crate) fn slide_stamina(&self) -> f64 {
        if self.survival.can_channel("Stamina") {
            self.survival.meter("Stamina").map_or(0., |v| v.0)
        } else {
            0.
        }
    }
    pub(crate) fn debit_slide(&mut self, amount: f32) {
        self.survival.channel("Stamina", -f64::from(amount));
    }
    pub fn export_sim_survival_spec(&self) -> crate::sim_bridge::HyperSurvivalSpec {
        self.survival.export_sim_survival_spec()
    }
}

#[test]
fn survival_export_round_trip_matches_foreplay_sim_1200_ticks() {
    let workshop = Workshop::from_json(
        r#"{
            "schema": "foreplay.hyper_items/1",
            "items": {
                "000000000000000000000001": {
                    "stack": 10,
                    "weight": 1.0,
                    "tags": ["Resource.Water"],
                    "equipment": false,
                    "consumable": false,
                    "actions": [],
                    "container_slots": null,
                    "durable": false,
                    "decay": null,
                    "repairable": false,
                    "repair": [],
                    "consume_outputs": [],
                    "trade": {}
                }
            },
            "recipes": {
                "100000000000000000000001": {
                    "tag": "Recipe.Purify",
                    "known": true,
                    "seconds": 0.5,
                    "queue": 5,
                    "inputs": [
                        { "id": "000000000000000000000001", "quantity": 1 }
                    ],
                    "output": { "id": "000000000000000000000001", "quantity": 1 },
                    "stations": [],
                    "xp": []
                }
            },
            "building": {},
            "vendor": {},
            "loot": {}
        }"#,
    )
    .expect("valid sample workshop");

    let survival_json = r#"{
        "schema": "foreplay.hyper_survival/1",
        "capacity": 24,
        "weight": 200.0,
        "icons": {},
        "chests": {},
        "loot": {},
        "meters": {
            "Health": {
                "initial": 85.0,
                "maximum": 100.0,
                "threshold": 20.0,
                "zero": null,
                "low": null,
                "regen": 0.6,
                "drain": 0.0
            },
            "Stamina": {
                "initial": 70.0,
                "maximum": 100.0,
                "threshold": 15.0,
                "zero": null,
                "low": null,
                "regen": 2.4,
                "drain": 15.0
            },
            "Food": {
                "initial": 75.0,
                "maximum": 100.0,
                "threshold": 20.0,
                "zero": null,
                "low": null,
                "regen": 0.0,
                "drain": 0.6
            },
            "Hydration": {
                "initial": 45.0,
                "maximum": 100.0,
                "threshold": 20.0,
                "zero": null,
                "low": null,
                "regen": 0.0,
                "drain": 1.2
            }
        },
        "effects": {
            "State Effect.Sick": {
                "duration": 2.0,
                "speed": 0.85,
                "cancels": ["State Effect.Recovery"],
                "successor": ["State Effect.Recovery"],
                "pulses": [[0.25, -2.5]],
                "rates": {}
            },
            "State Effect.Recovery": {
                "duration": 1.5,
                "speed": 1.0,
                "cancels": [],
                "successor": [],
                "pulses": [[0.25, 1.5]],
                "rates": {}
            }
        },
        "items": {},
        "pad_default": "Stamina",
        "remove": []
    }"#;

    let mut survival = Survival::load(survival_json, &workshop).expect("valid survival schema");

    // Disable Food meter, trigger a deterministic dirty-drink roll that activates Sick,
    // and advance 15 ticks so we test live mid-effect state extraction.
    survival.touch(&Pad::Toggle("Food".into()));
    let mut sick_triggered = false;
    for _ in 0..8 {
        if survival.drink(true) {
            sick_triggered = true;
            break;
        }
    }
    assert!(sick_triggered, "dirty drink must trigger State Effect.Sick");
    for _ in 0..15 {
        survival.tick(None, 0.0, 1.0);
    }

    let spec = survival.export_sim_survival_spec();
    assert_eq!(spec.meters.len(), 4);
    assert_eq!(spec.effects.len(), 2);
    assert!(spec.state.disabled_meters.contains("Food"));
    assert_eq!(
        spec.state.active_effects.get("State Effect.Sick"),
        Some(&15)
    );
    assert!(spec.state.dirty_drinks > 0);
    let sick_spec = spec
        .effects
        .iter()
        .find(|e| e.name == "State Effect.Sick")
        .expect("Sick effect exported");
    assert_eq!(sick_spec.speed_multiplier, 0.85);
    assert_eq!(
        sick_spec.successor.as_deref(),
        Some("State Effect.Recovery")
    );

    // 1. Differential verification via HyperSimBridge::step_and_compare_survival over 1,200 ticks.
    let diff_report = crate::sim_bridge::HyperSimBridge::step_and_compare_survival(
        &spec,
        1_200,
        0xfeed_face_cafe_babe,
    )
    .expect("step_and_compare_survival passed over 1,200 ticks");
    assert_eq!(diff_report.ticks_executed, 1_200);
    assert!(diff_report.successor_activated);

    // 2. Direct lockstep round-trip comparison: live `Survival` vs hydrated `foreplay_sim::SimWorld`
    //    for 1,200 ticks (10 simulated seconds at 120 Hz).
    let mut bridge = crate::sim_bridge::HyperSimBridge::from_survival_spec(
        spec,
        foreplay_sim::SimConfig {
            hz: foreplay_sim::DEFAULT_SIM_HZ,
            ..foreplay_sim::SimConfig::default()
        },
    );
    let player = bridge.player_id;
    let mut saw_recovery = false;

    for tick in 1..=1_200u64 {
        survival.tick(None, 0.0, 1.0);
        bridge.world.step_tick();

        for (meter_name, &live_val) in &survival.state.current {
            let sim_val = bridge
                .meter_value(player, meter_name)
                .expect("hydrated meter present");
            assert!(
                (sim_val - live_val).abs() <= 1e-9,
                "tick {tick}: meter {meter_name} diverged: sim={sim_val:.12} live={live_val:.12}"
            );
        }

        let live_active: BTreeSet<String> = survival.state.active.keys().cloned().collect();
        let sim_active = bridge.active_effect_names(player);
        assert_eq!(
            sim_active, live_active,
            "tick {tick}: active effect sets diverged"
        );
        if sim_active.contains("State Effect.Recovery") {
            saw_recovery = true;
        }
    }

    assert!(
        saw_recovery,
        "State Effect.Sick must expire into State Effect.Recovery during 1,200 ticks"
    );
    assert!(survival.state.active.is_empty());
    assert!(bridge.active_effect_names(player).is_empty());
    assert!(
        (survival.state.current["Food"] - 75.0).abs() < 1e-12,
        "disabled Food meter must remain frozen across all 1,200 ticks"
    );
}
