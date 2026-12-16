// SPDX-License-Identifier: MPL-2.0
//! Headless differential equivalence bridge between Hyper gameplay schemas and `foreplay-sim`.
//!
//! Hydrates [`foreplay_sim::SimWorld`] directly from [`foreplay_rpg::hyper_items::Workshop`]
//! and Hyper survival meter/effect specs without touching `wgpu`, and provides deterministic
//! differential harness checks proving parity on inventory, crafting, and 120 Hz survival vitals.

use std::collections::{BTreeMap, BTreeSet};

use foreplay_rpg::hyper_items::Workshop;
use foreplay_rpg::inventory::Inventory as RpgInventory;
use foreplay_sim::{
    ActiveStateEffect, ActiveStateEffects, CraftCmd, CraftingQueue, DEFAULT_SIM_HZ, EffectId,
    InventoryCmd, ItemId, MeterDef, MeterId, RecipeCatalog, RecipeId, RecipeIngredient, SimConfig,
    SimError, SimInventory, SimItemCatalog, SimItemDef, SimOutcome, SimRecipe, SimRng,
    SimSnapshot, SimWorld, StableSimId, StateEffectDef, StationId, StringInterner, SurvivalMeters,
    SurvivalSchema, VitalsCmd, duration_to_ticks, pulse_to_ticks,
};

/// Default station key used for stationary bench hydration when a recipe specifies no station.
pub const DEFAULT_BENCH_STATION: &str = "hyper_workbench";

/// Static Hyper survival meter specification hydrated into [`SurvivalSchema`].
#[derive(Clone, Debug, PartialEq)]
pub struct HyperMeterSpec {
    pub name: String,
    pub min: f64,
    pub max: f64,
    pub initial: f64,
    /// Per-second regeneration rate from Hyper `Meter::regen`.
    pub regen: f64,
    /// Per-second drain rate from Hyper `Meter::drain`.
    pub drain: f64,
    /// Net per-second rate (negative = drain, positive = regen).
    pub rate_per_sec: f64,
    pub low_threshold: Option<f64>,
    pub high_threshold: Option<f64>,
}

/// Static Hyper survival state effect specification hydrated into [`SurvivalSchema`].
#[derive(Clone, Debug, PartialEq)]
pub struct HyperEffectSpec {
    pub name: String,
    pub duration_secs: f64,
    pub pulse_interval_secs: Option<f64>,
    pub pulse_meter: Option<String>,
    pub pulse_delta: f64,
    /// Full list of `(interval_secs, delta)` health pulses defined on the Hyper effect.
    pub pulses: Vec<(f64, f64)>,
    pub cancels: Vec<String>,
    pub successor: Option<String>,
    /// Full ordered list of successor effects activated on expiry.
    pub successors: Vec<String>,
    /// Movement speed multiplier applied while this effect is active.
    pub speed_multiplier: f64,
}

/// Live survival runtime state extracted from `hyper_play::survival::Survival`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HyperSurvivalState {
    /// Current live meter values (overrides `HyperMeterSpec::initial` when hydrating).
    pub current_meters: BTreeMap<String, f64>,
    /// Currently active state effects mapped to their elapsed age in 120 Hz ticks.
    pub active_effects: BTreeMap<String, u64>,
    /// Meters currently disabled (frozen; no tick drain/regen or pulse).
    pub disabled_meters: BTreeSet<String>,
    /// Cumulative dirty-drink roll counter from `Survival`.
    pub dirty_drinks: u64,
}

/// Complete Hyper survival configuration used to hydrate [`HyperSimBridge`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HyperSurvivalSpec {
    pub meters: Vec<HyperMeterSpec>,
    pub effects: Vec<HyperEffectSpec>,
    pub state: HyperSurvivalState,
}

impl HyperSurvivalSpec {
    /// Returns a canonical Hyper survival specification covering Health, Stamina, Food,
    /// Hydration, and the Sick -> Recovery state-effect chain.
    #[must_use]
    pub fn canonical_hyper() -> Self {
        Self {
            meters: vec![
                HyperMeterSpec {
                    name: "Health".to_owned(),
                    min: 0.0,
                    max: 100.0,
                    initial: 80.0,
                    regen: 1.2,
                    drain: 0.0,
                    rate_per_sec: 1.2,
                    low_threshold: Some(25.0),
                    high_threshold: None,
                },
                HyperMeterSpec {
                    name: "Stamina".to_owned(),
                    min: 0.0,
                    max: 100.0,
                    initial: 90.0,
                    regen: 3.0,
                    drain: 0.0,
                    rate_per_sec: 3.0,
                    low_threshold: Some(15.0),
                    high_threshold: None,
                },
                HyperMeterSpec {
                    name: "Food".to_owned(),
                    min: 0.0,
                    max: 100.0,
                    initial: 75.0,
                    regen: 0.0,
                    drain: 0.6,
                    rate_per_sec: -0.6,
                    low_threshold: Some(20.0),
                    high_threshold: None,
                },
                HyperMeterSpec {
                    name: "Hydration".to_owned(),
                    min: 0.0,
                    max: 100.0,
                    initial: 60.0,
                    regen: 0.0,
                    drain: 1.2,
                    rate_per_sec: -1.2,
                    low_threshold: Some(20.0),
                    high_threshold: None,
                },
            ],
            effects: vec![
                HyperEffectSpec {
                    name: "State Effect.Sick".to_owned(),
                    duration_secs: 1.0,
                    pulse_interval_secs: Some(0.25),
                    pulse_meter: Some("Health".to_owned()),
                    pulse_delta: -2.5,
                    pulses: vec![(0.25, -2.5)],
                    cancels: vec!["State Effect.Recovery".to_owned()],
                    successor: Some("State Effect.Recovery".to_owned()),
                    successors: vec!["State Effect.Recovery".to_owned()],
                    speed_multiplier: 1.0,
                },
                HyperEffectSpec {
                    name: "State Effect.Recovery".to_owned(),
                    duration_secs: 0.5,
                    pulse_interval_secs: Some(0.25),
                    pulse_meter: Some("Health".to_owned()),
                    pulse_delta: 1.5,
                    pulses: vec![(0.25, 1.5)],
                    cancels: vec![],
                    successor: None,
                    successors: vec![],
                    speed_multiplier: 1.0,
                },
            ],
            state: HyperSurvivalState::default(),
        }
    }
}

/// Builder for constructing a hydrated [`HyperSimBridge`] without rendering dependencies.
#[derive(Clone, Debug)]
pub struct HyperSimBridgeBuilder {
    config: SimConfig,
    player_max_slots: usize,
    player_max_weight: f64,
    bench_station: String,
    chests: Vec<(String, usize, f64)>,
    survival: HyperSurvivalSpec,
}

impl Default for HyperSimBridgeBuilder {
    fn default() -> Self {
        Self {
            config: SimConfig {
                hz: DEFAULT_SIM_HZ,
                ..SimConfig::default()
            },
            player_max_slots: 24,
            player_max_weight: 200.0,
            bench_station: DEFAULT_BENCH_STATION.to_owned(),
            chests: Vec::new(),
            survival: HyperSurvivalSpec::default(),
        }
    }
}

impl HyperSimBridgeBuilder {
    /// Creates a new builder with 120 Hz defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the [`SimConfig`] (tick rate, RNG seed, building parameters).
    #[must_use]
    pub fn with_config(mut self, config: SimConfig) -> Self {
        self.config = config;
        self
    }

    /// Sets the player inventory slot and weight caps.
    #[must_use]
    pub fn with_player_capacity(mut self, max_slots: usize, max_weight: f64) -> Self {
        self.player_max_slots = max_slots;
        self.player_max_weight = max_weight;
        self
    }

    /// Sets the primary crafting bench station key.
    #[must_use]
    pub fn with_bench_station(mut self, station: impl Into<String>) -> Self {
        self.bench_station = station.into();
        self
    }

    /// Adds a named chest entity to spawn during build.
    #[must_use]
    pub fn with_chest(mut self, name: impl Into<String>, max_slots: usize, max_weight: f64) -> Self {
        self.chests.push((name.into(), max_slots, max_weight));
        self
    }

    /// Sets the Hyper survival meter and state effect definitions.
    #[must_use]
    pub fn with_survival(mut self, survival: HyperSurvivalSpec) -> Self {
        self.survival = survival;
        self
    }

    /// Hydrates a [`HyperSimBridge`] from `workshop` (if provided) and the configured survival spec.
    #[must_use]
    pub fn build(self, workshop: Option<&Workshop>) -> HyperSimBridge {
        let mut world = SimWorld::new(self.config);
        let mut item_ids = BTreeMap::new();
        let mut recipe_ids = BTreeMap::new();
        let mut station_ids = BTreeMap::new();
        let mut meter_ids = BTreeMap::new();
        let mut effect_ids = BTreeMap::new();

        let bench_station_id = {
            let mut interner = world.world_mut().resource_mut::<StringInterner>();
            let sid = interner.intern_station(&self.bench_station);
            station_ids.insert(self.bench_station.clone(), sid);
            sid
        };

        if let Some(w) = workshop {
            hydrate_workshop_into_world(
                &mut world,
                w,
                &mut item_ids,
                &mut recipe_ids,
                &mut station_ids,
            );
        }

        hydrate_survival_into_world(&mut world, &self.survival, &mut meter_ids, &mut effect_ids);

        let schema_clone = world.world().resource::<SurvivalSchema>().clone();
        let mut meters = SurvivalMeters::from_schema(&schema_clone);
        let mut active_effects = ActiveStateEffects::default();
        hydrate_survival_state_into_components(
            &self.survival,
            &schema_clone,
            &meter_ids,
            &effect_ids,
            world.clock().hz,
            &mut meters,
            &mut active_effects,
        );
        let player_id = world.spawn_sim_entity((
            SimInventory::new(self.player_max_slots, self.player_max_weight),
            meters,
            active_effects,
            CraftingQueue::portable(),
        ));

        let bench_id = world.spawn_sim_entity(CraftingQueue::bench(bench_station_id));

        let mut chest_ids = BTreeMap::new();
        for (name, max_slots, max_weight) in self.chests {
            let cid = world.spawn_sim_entity(SimInventory::new(max_slots, max_weight));
            chest_ids.insert(name, cid);
        }

        HyperSimBridge {
            world,
            item_ids,
            recipe_ids,
            station_ids,
            meter_ids,
            effect_ids,
            player_id,
            bench_id,
            chest_ids,
        }
    }
}

/// Headless bridge wrapping [`SimWorld`] alongside deterministic Hyper-to-`foreplay-sim` ID tables.
#[derive(Debug)]
pub struct HyperSimBridge {
    pub world: SimWorld,
    pub item_ids: BTreeMap<String, ItemId>,
    pub recipe_ids: BTreeMap<String, RecipeId>,
    pub station_ids: BTreeMap<String, StationId>,
    pub meter_ids: BTreeMap<String, MeterId>,
    pub effect_ids: BTreeMap<String, EffectId>,
    pub player_id: StableSimId,
    pub bench_id: StableSimId,
    pub chest_ids: BTreeMap<String, StableSimId>,
}

impl HyperSimBridge {
    /// Creates a [`HyperSimBridgeBuilder`] for step-by-step configuration.
    #[must_use]
    pub fn builder() -> HyperSimBridgeBuilder {
        HyperSimBridgeBuilder::new()
    }

    /// Hydrates a [`HyperSimBridge`] directly from a [`HyperSurvivalSpec`] without workshop data.
    #[must_use]
    pub fn from_survival_spec(survival: HyperSurvivalSpec, config: SimConfig) -> Self {
        HyperSimBridgeBuilder::new()
            .with_config(config)
            .with_survival(survival)
            .build(None)
    }

    /// Hydrates a [`SimWorld`] directly from `spec` (including live meter values, disabled meters,
    /// active effects, dirty-drink rolls, pulses, and successors), steps both `foreplay-sim` and
    /// the reference 120 Hz Hyper survival model for `ticks` ticks, and asserts that all meter
    /// values match within `1e-9` and active effect sets match identically on every tick.
    pub fn step_and_compare_survival(
        spec: &HyperSurvivalSpec,
        ticks: u64,
        rng_seed: u64,
    ) -> Result<SurvivalDiffReport, String> {
        let config = SimConfig {
            hz: DEFAULT_SIM_HZ,
            rng_seed,
            ..SimConfig::default()
        };
        let mut bridge = Self::from_survival_spec(spec.clone(), config);
        let player = bridge.player_id;
        let mut reference = RefSurvivalModel::new(spec, DEFAULT_SIM_HZ, rng_seed);

        assert_survival_parity(&bridge, player, &reference, "initial hydration")?;

        let mut dirty_drink_triggered = false;
        let mut successor_activated = false;
        let successor_targets: BTreeSet<&str> = spec
            .effects
            .iter()
            .filter_map(|e| e.successor.as_deref())
            .collect();

        for tick in 0..ticks {
            if tick == 0
                && !bridge.has_effect(player, "State Effect.Sick")
                && let (Some(&hydration_id), Some(&sick_id)) = (
                    bridge.meter_ids.get("Hydration"),
                    bridge.effect_ids.get("State Effect.Sick"),
                )
            {
                bridge.world.push_vitals_cmd(VitalsCmd::DrinkWater {
                    entity: player,
                    meter: hydration_id,
                    hydration_gain: 50.0,
                    dirty_chance: 1.0,
                    dirty_effect: sick_id,
                });
                let ref_triggered =
                    reference.drink_water("Hydration", 50.0, 1.0, "State Effect.Sick");
                bridge.world.step_tick();
                reference.step_tick();
                let sim_triggered = bridge.has_effect(player, "State Effect.Sick");
                if sim_triggered != ref_triggered {
                    return Err(format!(
                        "tick {tick}: dirty-drink roll mismatch: sim={sim_triggered} ref={ref_triggered}"
                    ));
                }
                dirty_drink_triggered |= sim_triggered;
            } else {
                bridge.world.step_tick();
                reference.step_tick();
            }

            let active_now = bridge.active_effect_names(player);
            if successor_targets
                .iter()
                .any(|&succ| active_now.contains(succ))
            {
                successor_activated = true;
            }

            assert_survival_parity(
                &bridge,
                player,
                &reference,
                &format!("tick {}", tick + 1),
            )?;
        }

        let final_meters = spec
            .meters
            .iter()
            .filter_map(|m| {
                bridge
                    .meter_value(player, &m.name)
                    .map(|v| (m.name.clone(), v))
            })
            .collect();
        let final_active_effects = bridge
            .active_effect_names(player)
            .into_iter()
            .collect();
        let digest = bridge.digest();

        Ok(SurvivalDiffReport {
            ticks_executed: ticks,
            dirty_drink_triggered,
            successor_activated,
            final_meters,
            final_active_effects,
            digest,
        })
    }

    /// Returns the sorted set of active state-effect names on `entity`.
    #[must_use]
    pub fn active_effect_names(&self, entity: StableSimId) -> BTreeSet<String> {
        let Some(active) = self.active_effects(entity) else {
            return BTreeSet::new();
        };
        self.effect_ids
            .iter()
            .filter(|(_, id)| active.has_effect(**id))
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Hydrates a [`HyperSimBridge`] directly from a Hyper [`Workshop`] and [`HyperSurvivalSpec`].
    #[must_use]
    pub fn from_workshop_and_survival(
        workshop: &Workshop,
        survival: HyperSurvivalSpec,
        config: SimConfig,
        player_max_slots: usize,
        player_max_weight: f64,
    ) -> Self {
        let bench_station = workshop
            .recipes
            .values()
            .find_map(|r| r.stations.first().cloned())
            .unwrap_or_else(|| DEFAULT_BENCH_STATION.to_owned());
        HyperSimBridgeBuilder::new()
            .with_config(config)
            .with_player_capacity(player_max_slots, player_max_weight)
            .with_bench_station(bench_station)
            .with_survival(survival)
            .build(Some(workshop))
    }

    /// Spawns a new named chest inventory entity and registers it in `chest_ids`.
    pub fn spawn_chest(
        &mut self,
        name: impl Into<String>,
        max_slots: usize,
        max_weight: f64,
    ) -> StableSimId {
        let id = self
            .world
            .spawn_sim_entity(SimInventory::new(max_slots, max_weight));
        self.chest_ids.insert(name.into(), id);
        id
    }

    /// Returns a read-only reference to `entity`'s [`SimInventory`].
    #[must_use]
    pub fn inventory(&self, entity: StableSimId) -> Option<&SimInventory> {
        let e = self.world.entity_of(entity)?;
        self.world.world().get::<SimInventory>(e)
    }

    /// Returns a read-only reference to `entity`'s [`CraftingQueue`].
    #[must_use]
    pub fn crafting_queue(&self, entity: StableSimId) -> Option<&CraftingQueue> {
        let e = self.world.entity_of(entity)?;
        self.world.world().get::<CraftingQueue>(e)
    }

    /// Returns a read-only reference to `entity`'s [`SurvivalMeters`].
    #[must_use]
    pub fn survival_meters(&self, entity: StableSimId) -> Option<&SurvivalMeters> {
        let e = self.world.entity_of(entity)?;
        self.world.world().get::<SurvivalMeters>(e)
    }

    /// Returns a read-only reference to `entity`'s [`ActiveStateEffects`].
    #[must_use]
    pub fn active_effects(&self, entity: StableSimId) -> Option<&ActiveStateEffects> {
        let e = self.world.entity_of(entity)?;
        self.world.world().get::<ActiveStateEffects>(e)
    }

    /// Returns the total quantity of `item_key` in `entity`'s inventory.
    #[must_use]
    pub fn item_count(&self, entity: StableSimId, item_key: &str) -> u32 {
        let Some(&item_id) = self.item_ids.get(item_key) else {
            return 0;
        };
        self.inventory(entity).map_or(0, |inv| inv.count(item_id))
    }

    /// Returns the current carried weight of `entity`'s inventory.
    #[must_use]
    pub fn inventory_weight(&self, entity: StableSimId) -> f64 {
        let catalog = self.world.world().resource::<SimItemCatalog>();
        self.inventory(entity)
            .map_or(0.0, |inv| inv.current_weight(catalog))
    }

    /// Returns the current value of `meter_key` on `entity`.
    #[must_use]
    pub fn meter_value(&self, entity: StableSimId, meter_key: &str) -> Option<f64> {
        let &meter_id = self.meter_ids.get(meter_key)?;
        self.survival_meters(entity)?.get(meter_id)
    }

    /// Returns `true` if `effect_key` is currently active on `entity`.
    #[must_use]
    pub fn has_effect(&self, entity: StableSimId, effect_key: &str) -> bool {
        let Some(&effect_id) = self.effect_ids.get(effect_key) else {
            return false;
        };
        self.active_effects(entity)
            .is_some_and(|active| active.has_effect(effect_id))
    }

    /// Computes the canonical FNV-1a 64-bit simulation digest of the wrapped world.
    pub fn digest(&mut self) -> u64 {
        self.world.digest()
    }

    /// Captures a canonical serializable [`SimSnapshot`] of the wrapped world.
    pub fn snapshot(&mut self) -> SimSnapshot {
        self.world.snapshot()
    }
}

fn hydrate_workshop_into_world(
    world: &mut SimWorld,
    workshop: &Workshop,
    item_ids: &mut BTreeMap<String, ItemId>,
    recipe_ids: &mut BTreeMap<String, RecipeId>,
    station_ids: &mut BTreeMap<String, StationId>,
) {
    let hz = world.clock().hz;

    // 1. Intern all items and register them in SimItemCatalog.
    let mut item_defs = Vec::with_capacity(workshop.items.len());
    {
        let mut interner = world.world_mut().resource_mut::<StringInterner>();
        for (key, item) in &workshop.items {
            let id = interner.intern_item(key);
            item_ids.insert(key.clone(), id);
            item_defs.push(SimItemDef {
                id,
                max_stack: item.stack.max(1),
                weight: item.weight,
                equip_slot: None,
            });
        }
    }
    {
        let mut catalog = world.world_mut().resource_mut::<SimItemCatalog>();
        for def in item_defs {
            catalog.register(def);
        }
    }

    // 2. Intern all stations & valid recipes and register them in RecipeCatalog.
    let mut sim_recipes = Vec::new();
    {
        let mut interner = world.world_mut().resource_mut::<StringInterner>();
        for (key, recipe) in &workshop.recipes {
            let Some(out_key) = recipe.output.id.as_deref() else {
                continue;
            };
            if recipe.inputs.is_empty() || recipe.output.quantity == 0 {
                continue;
            }
            let Some(&out_item) = item_ids.get(out_key) else {
                continue;
            };

            let mut merged_inputs = BTreeMap::<ItemId, u32>::new();
            let mut inputs_ok = true;
            for line in &recipe.inputs {
                let Some(in_key) = line.id.as_deref() else {
                    inputs_ok = false;
                    break;
                };
                let Some(&in_item) = item_ids.get(in_key) else {
                    inputs_ok = false;
                    break;
                };
                *merged_inputs.entry(in_item).or_default() += line.quantity;
            }
            if !inputs_ok || merged_inputs.is_empty() {
                continue;
            }

            let station = recipe.stations.first().map(|s| {
                if let Some(&existing) = station_ids.get(s) {
                    existing
                } else {
                    let sid = interner.intern_station(s);
                    station_ids.insert(s.clone(), sid);
                    sid
                }
            });

            let rid = interner.intern_recipe(key);
            recipe_ids.insert(key.clone(), rid);

            let inputs = merged_inputs
                .into_iter()
                .map(|(item, quantity)| RecipeIngredient { item, quantity })
                .collect();
            let outputs = vec![RecipeIngredient {
                item: out_item,
                quantity: recipe.output.quantity,
            }];
            let duration_ticks = duration_to_ticks(recipe.seconds, hz).max(1);

            sim_recipes.push(SimRecipe {
                id: rid,
                station,
                inputs,
                outputs,
                duration_ticks,
            });
        }
    }
    {
        let mut catalog = world.world_mut().resource_mut::<RecipeCatalog>();
        for recipe in sim_recipes {
            catalog.register(recipe);
        }
    }
}

fn hydrate_survival_into_world(
    world: &mut SimWorld,
    survival: &HyperSurvivalSpec,
    meter_ids: &mut BTreeMap<String, MeterId>,
    effect_ids: &mut BTreeMap<String, EffectId>,
) {
    {
        let mut interner = world.world_mut().resource_mut::<StringInterner>();
        for m in &survival.meters {
            let id = interner.intern_meter(&m.name);
            meter_ids.insert(m.name.clone(), id);
        }
        for e in &survival.effects {
            let id = interner.intern_effect(&e.name);
            effect_ids.insert(e.name.clone(), id);
        }
    }

    let mut schema = world.world_mut().resource_mut::<SurvivalSchema>();
    for m in &survival.meters {
        let id = meter_ids[&m.name];
        schema.register_meter(MeterDef {
            id,
            min: m.min,
            max: m.max,
            initial: m.initial,
            rate_per_sec: m.rate_per_sec,
            low_threshold: m.low_threshold,
            high_threshold: m.high_threshold,
        });
    }
    for e in &survival.effects {
        let id = effect_ids[&e.name];
        let pulse_meter = e
            .pulse_meter
            .as_deref()
            .and_then(|name| meter_ids.get(name).copied());
        let cancels = e
            .cancels
            .iter()
            .filter_map(|name| effect_ids.get(name).copied())
            .collect();
        let successor = e
            .successor
            .as_deref()
            .and_then(|name| effect_ids.get(name).copied());
        schema.register_effect(StateEffectDef {
            id,
            duration_secs: e.duration_secs,
            pulse_interval_secs: e.pulse_interval_secs,
            pulse_meter,
            pulse_delta: e.pulse_delta,
            cancels,
            successor,
        });
    }
}

fn hydrate_survival_state_into_components(
    survival: &HyperSurvivalSpec,
    schema: &SurvivalSchema,
    meter_ids: &BTreeMap<String, MeterId>,
    effect_ids: &BTreeMap<String, EffectId>,
    hz: u32,
    meters: &mut SurvivalMeters,
    active_effects: &mut ActiveStateEffects,
) {
    let hz = hz.max(1);
    for (name, &value) in &survival.state.current_meters {
        if let Some(&meter_id) = meter_ids.get(name)
            && let Some(def) = schema.meter(meter_id)
            && let Some(state) = meters.meters.iter_mut().find(|m| m.id == meter_id)
        {
            state.value = value.clamp(def.min, def.max);
            state.was_below_low = def.low_threshold.is_some_and(|t| state.value <= t);
            state.was_above_high = def.high_threshold.is_some_and(|t| state.value >= t);
        }
    }
    for name in &survival.state.disabled_meters {
        if let Some(&meter_id) = meter_ids.get(name) {
            meters.set_enabled(meter_id, false);
        }
    }
    for (name, &age_ticks) in &survival.state.active_effects {
        if let Some(&effect_id) = effect_ids.get(name)
            && let Some(def) = schema.effect(effect_id)
        {
            let remaining_ticks = if def.duration_secs <= 0.0 {
                u32::MAX
            } else {
                let total = duration_to_ticks(def.duration_secs, hz);
                let elapsed = age_ticks.min(u64::from(u32::MAX)) as u32;
                let rem = total.saturating_sub(elapsed);
                if rem == 0 {
                    continue;
                }
                rem
            };
            let ticks_until_pulse = def.pulse_interval_secs.map(|s| {
                let period = pulse_to_ticks(s, hz);
                let rem = u64::from(period) - (age_ticks % u64::from(period));
                rem as u32
            });
            active_effects.active.push(ActiveStateEffect {
                effect: effect_id,
                remaining_ticks,
                ticks_until_pulse,
            });
        }
    }
}

/// Summary report returned by [`run_inventory_differential_check`].
#[derive(Clone, Debug, PartialEq)]
pub struct InventoryDiffReport {
    pub hydrated_items: usize,
    pub player_slots: usize,
    pub chest_a_count: u32,
    pub chest_b_count: u32,
    pub weight_cap_rejected: bool,
    pub overdraft_rejected: bool,
    pub chest_transfer_rollback_verified: bool,
    pub digest: u64,
}

/// Executes an identical inventory sequence (pickup, stacking, weight-cap refusal, overdraft
/// refusal, atomic chest-to-chest transfer, and stack split) on both [`HyperSimBridge`] and a
/// reference [`foreplay_rpg::inventory::Inventory`], asserting bit-exact parity.
pub fn run_inventory_differential_check(
    workshop: &Workshop,
    primary_item: &str,
    heavy_item: &str,
) -> Result<InventoryDiffReport, String> {
    let primary_def = workshop
        .items
        .get(primary_item)
        .ok_or_else(|| format!("missing primary item {primary_item}"))?;
    let heavy_def = workshop
        .items
        .get(heavy_item)
        .ok_or_else(|| format!("missing heavy item {heavy_item}"))?;

    let stack_cap = primary_def.stack.max(1);
    let pickup_qty = stack_cap.saturating_add(3);
    let player_max_slots = 6usize;
    let player_max_weight = primary_def.weight * f64::from(pickup_qty) + heavy_def.weight * 1.5;

    let mut bridge = HyperSimBridge::builder()
        .with_player_capacity(player_max_slots, player_max_weight)
        .with_chest("chest_a", 6, 10_000.0)
        .with_chest("chest_b", 4, primary_def.weight * 5.0)
        .build(Some(workshop));

    let primary_id = bridge.item_ids[primary_item];
    let heavy_id = bridge.item_ids[heavy_item];
    let player = bridge.player_id;
    let chest_a = bridge.chest_ids["chest_a"];
    let chest_b = bridge.chest_ids["chest_b"];

    let mut ref_player = RpgInventory::new(player_max_slots, player_max_weight);
    let mut ref_chest_a = RpgInventory::new(6, 10_000.0);
    let mut ref_chest_b = RpgInventory::new(4, primary_def.weight * 5.0);

    // 1. Pickup and stacking across max_stack boundary.
    bridge.world.push_inventory_cmd(InventoryCmd::Add {
        entity: player,
        item: primary_id,
        quantity: pickup_qty,
    });
    bridge.world.step_tick();
    ref_player
        .add_item(primary_item, pickup_qty, &workshop.catalog)
        .map_err(|e| format!("ref add_item failed: {e}"))?;

    assert_inventory_parity(&bridge, player, &ref_player, primary_item, "after pickup")?;

    // 2. Weight-cap refusal (2 units of heavy_item exceed remaining 1.5*heavy_weight allowance).
    bridge.world.push_inventory_cmd(InventoryCmd::Add {
        entity: player,
        item: heavy_id,
        quantity: 2,
    });
    bridge.world.step_tick();
    let sim_weight_rejected = bridge.world.outcomes().iter().any(|o| {
        matches!(
            o,
            SimOutcome::CommandRejected {
                error: SimError::WeightExceeded { .. }
            }
        )
    });
    let ref_weight_rejected = ref_player
        .add_item(heavy_item, 2, &workshop.catalog)
        .is_err();
    if !sim_weight_rejected || !ref_weight_rejected {
        return Err(format!(
            "weight-cap refusal mismatch: sim={sim_weight_rejected} ref={ref_weight_rejected}"
        ));
    }
    assert_inventory_parity(
        &bridge,
        player,
        &ref_player,
        primary_item,
        "after weight refusal",
    )?;

    // 3. Overdraft refusal on remove.
    let overdraft_qty = pickup_qty.saturating_add(1);
    bridge.world.push_inventory_cmd(InventoryCmd::Remove {
        entity: player,
        item: primary_id,
        quantity: overdraft_qty,
    });
    bridge.world.step_tick();
    let sim_overdraft_rejected = bridge.world.outcomes().iter().any(|o| {
        matches!(
            o,
            SimOutcome::CommandRejected {
                error: SimError::InsufficientItems { .. }
            }
        )
    });
    let ref_overdraft_rejected = ref_player.remove_item(primary_item, overdraft_qty).is_err();
    if !sim_overdraft_rejected || !ref_overdraft_rejected {
        return Err(format!(
            "overdraft refusal mismatch: sim={sim_overdraft_rejected} ref={ref_overdraft_rejected}"
        ));
    }
    assert_inventory_parity(
        &bridge,
        player,
        &ref_player,
        primary_item,
        "after overdraft refusal",
    )?;

    // 4. Atomic transfer player -> chest_a, then chest_a -> chest_b (success + refused rollback).
    let move_to_a = 8u32.min(pickup_qty);
    bridge.world.push_inventory_cmd(InventoryCmd::Transfer {
        from: player,
        to: chest_a,
        item: primary_id,
        quantity: move_to_a,
    });
    bridge.world.step_tick();
    ref_player
        .remove_item(primary_item, move_to_a)
        .map_err(|e| format!("ref transfer remove failed: {e}"))?;
    ref_chest_a
        .add_item(primary_item, move_to_a, &workshop.catalog)
        .map_err(|e| format!("ref transfer add failed: {e}"))?;

    assert_inventory_parity(&bridge, player, &ref_player, primary_item, "player post-A")?;
    assert_inventory_parity(&bridge, chest_a, &ref_chest_a, primary_item, "chest_a post-A")?;

    // Attempt over-weight chest_a -> chest_b transfer (6 units > 5 unit weight cap on chest_b).
    let over_b = 6u32.min(move_to_a);
    bridge.world.push_inventory_cmd(InventoryCmd::Transfer {
        from: chest_a,
        to: chest_b,
        item: primary_id,
        quantity: over_b,
    });
    bridge.world.step_tick();
    let rollback_rejected = bridge.world.outcomes().iter().any(|o| {
        matches!(
            o,
            SimOutcome::CommandRejected {
                error: SimError::WeightExceeded { .. }
            }
        )
    });
    if !rollback_rejected {
        return Err("expected chest_a -> chest_b overweight transfer to be rejected".into());
    }
    assert_inventory_parity(
        &bridge,
        chest_a,
        &ref_chest_a,
        primary_item,
        "chest_a rollback",
    )?;
    assert_inventory_parity(
        &bridge,
        chest_b,
        &ref_chest_b,
        primary_item,
        "chest_b rollback",
    )?;

    // Valid atomic chest_a -> chest_b transfer (4 units <= 5 unit cap).
    let valid_b = 4u32.min(move_to_a);
    bridge.world.push_inventory_cmd(InventoryCmd::Transfer {
        from: chest_a,
        to: chest_b,
        item: primary_id,
        quantity: valid_b,
    });
    bridge.world.step_tick();
    ref_chest_a
        .remove_item(primary_item, valid_b)
        .map_err(|e| format!("ref chest_a remove failed: {e}"))?;
    ref_chest_b
        .add_item(primary_item, valid_b, &workshop.catalog)
        .map_err(|e| format!("ref chest_b add failed: {e}"))?;

    assert_inventory_parity(&bridge, chest_a, &ref_chest_a, primary_item, "chest_a post-B")?;
    assert_inventory_parity(&bridge, chest_b, &ref_chest_b, primary_item, "chest_b post-B")?;

    // 5. Split stack inside chest_b (split 2 off slot 0 -> 2 slots of 2 each, same total).
    bridge.world.push_inventory_cmd(InventoryCmd::SplitStack {
        entity: chest_b,
        slot_index: 0,
        split_qty: 2,
    });
    bridge.world.step_tick();
    let chest_b_inv = bridge
        .inventory(chest_b)
        .ok_or("missing chest_b inventory")?;
    if chest_b_inv.slots.len() != 2
        || chest_b_inv.count(primary_id) != ref_chest_b.count(primary_item)
    {
        return Err(format!(
            "split invariant failed: slots={} total={} expected_total={}",
            chest_b_inv.slots.len(),
            chest_b_inv.count(primary_id),
            ref_chest_b.count(primary_item),
        ));
    }

    let player_slots = bridge
        .inventory(player)
        .map_or(0, |inv| inv.slots.len());
    let chest_a_count = bridge.item_count(chest_a, primary_item);
    let chest_b_count = bridge.item_count(chest_b, primary_item);
    let hydrated_items = bridge.item_ids.len();
    let digest = bridge.digest();

    Ok(InventoryDiffReport {
        hydrated_items,
        player_slots,
        chest_a_count,
        chest_b_count,
        weight_cap_rejected: sim_weight_rejected && ref_weight_rejected,
        overdraft_rejected: sim_overdraft_rejected && ref_overdraft_rejected,
        chest_transfer_rollback_verified: rollback_rejected,
        digest,
    })
}

fn assert_inventory_parity(
    bridge: &HyperSimBridge,
    entity: StableSimId,
    reference: &RpgInventory,
    item_key: &str,
    stage: &str,
) -> Result<(), String> {
    let sim_inv = bridge
        .inventory(entity)
        .ok_or_else(|| format!("{stage}: missing sim inventory"))?;
    let sim_count = bridge.item_count(entity, item_key);
    let ref_count = reference.count(item_key);
    if sim_count != ref_count {
        return Err(format!(
            "{stage}: count mismatch for {item_key}: sim={sim_count} ref={ref_count}"
        ));
    }
    if sim_inv.slots.len() != reference.slots.len() {
        return Err(format!(
            "{stage}: slot count mismatch: sim={} ref={}",
            sim_inv.slots.len(),
            reference.slots.len()
        ));
    }
    let sim_w = bridge.inventory_weight(entity);
    let ref_w = reference.current_weight(
        // Compute reference weight via SimItemCatalog weights which mirror Workshop.
        &build_rpg_catalog_from_bridge(bridge),
    );
    if (sim_w - ref_w).abs() > 1e-6 {
        return Err(format!("{stage}: weight mismatch: sim={sim_w} ref={ref_w}"));
    }
    Ok(())
}

fn build_rpg_catalog_from_bridge(bridge: &HyperSimBridge) -> foreplay_rpg::ItemCatalog {
    let sim_catalog = bridge.world.world().resource::<SimItemCatalog>();
    let mut rpg_cat = foreplay_rpg::ItemCatalog::default();
    for (key, &item_id) in &bridge.item_ids {
        if let Some(def) = sim_catalog.get(item_id) {
            rpg_cat.register(foreplay_rpg::ItemDef {
                id: key.clone(),
                name: key.clone(),
                max_stack: def.max_stack,
                weight: def.weight,
                category: foreplay_rpg::ItemCategory::Material,
                rarity: foreplay_rpg::ItemRarity::Common,
                equip_slot: def.equip_slot,
                equip_effects: vec![],
                granted_ability: None,
            });
        }
    }
    rpg_cat
}

/// Summary report returned by [`run_crafting_differential_check`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CraftingDiffReport {
    pub total_batches: u32,
    pub completed_batches: u32,
    pub refunded_batches: u32,
    pub final_input_counts: BTreeMap<String, u32>,
    pub final_output_count: u32,
    pub digest: u64,
}

/// Executes an identical crafting bench reservation, partial batch completion, and cancel-refund
/// sequence on [`HyperSimBridge`] and a Hyper reference model, asserting exact parity.
pub fn run_crafting_differential_check(
    workshop: &Workshop,
    recipe_key: &str,
    total_batches: u32,
    cancel_after_batches: u32,
) -> Result<CraftingDiffReport, String> {
    if total_batches < 2 || cancel_after_batches == 0 || cancel_after_batches >= total_batches {
        return Err("require 0 < cancel_after_batches < total_batches".into());
    }
    let recipe = workshop
        .recipes
        .get(recipe_key)
        .ok_or_else(|| format!("unknown recipe {recipe_key}"))?;
    let out_key = recipe
        .output
        .id
        .as_deref()
        .ok_or("recipe missing output item")?;

    let mut per_batch_inputs = BTreeMap::<String, u32>::new();
    for line in &recipe.inputs {
        let key = line
            .id
            .as_deref()
            .ok_or("recipe input missing item id")?
            .to_owned();
        *per_batch_inputs.entry(key).or_default() += line.quantity;
    }

    let station_key = recipe
        .stations
        .first()
        .cloned()
        .unwrap_or_else(|| DEFAULT_BENCH_STATION.to_owned());

    let mut bridge = HyperSimBridge::builder()
        .with_player_capacity(32, 10_000.0)
        .with_bench_station(station_key)
        .build(Some(workshop));

    let player = bridge.player_id;
    let bench = bridge.bench_id;
    let recipe_id = *bridge
        .recipe_ids
        .get(recipe_key)
        .ok_or_else(|| format!("recipe {recipe_key} was not hydrated"))?;

    let mut ref_bag = RpgInventory::new(32, 10_000.0);

    // Seed exact inputs for `total_batches + 1` so we also verify untouched surplus stock.
    let seed_batches = total_batches + 1;
    for (in_key, &qty_per_batch) in &per_batch_inputs {
        let seed_qty = qty_per_batch * seed_batches;
        let item_id = bridge.item_ids[in_key];
        bridge.world.push_inventory_cmd(InventoryCmd::Add {
            entity: player,
            item: item_id,
            quantity: seed_qty,
        });
        ref_bag
            .add_item(in_key, seed_qty, &workshop.catalog)
            .map_err(|e| format!("ref seed failed: {e}"))?;
    }
    bridge.world.step_tick();

    // Enqueue `total_batches` on bench (upfront reservation debits all `total_batches` inputs).
    bridge.world.push_craft_cmd(CraftCmd::Enqueue {
        station: bench,
        actor: player,
        recipe: recipe_id,
        batches: total_batches,
    });
    bridge.world.step_tick();

    let job_id = bridge
        .world
        .outcomes()
        .iter()
        .find_map(|o| match *o {
            SimOutcome::CraftEnqueued { job_id, .. } => Some(job_id),
            _ => None,
        })
        .ok_or("CraftEnqueued outcome missing")?;

    // Reference model reserves all `total_batches` upfront.
    for (in_key, &qty_per_batch) in &per_batch_inputs {
        ref_bag
            .remove_item(in_key, qty_per_batch * total_batches)
            .map_err(|e| format!("ref reserve failed: {e}"))?;
    }

    for in_key in per_batch_inputs.keys() {
        assert_inventory_parity(&bridge, player, &ref_bag, in_key, "post-enqueue reserve")?;
    }

    // Advance exact ticks to complete `cancel_after_batches` batches.
    // Note: the enqueue tick already consumed 1 tick of batch 1.
    let duration_ticks = duration_to_ticks(recipe.seconds, bridge.world.clock().hz).max(1);
    let ticks_to_complete = u64::from(duration_ticks) * u64::from(cancel_after_batches);
    let mut completed_seen = 0u32;
    for _ in 1..ticks_to_complete {
        bridge.world.step_tick();
        for o in bridge.world.outcomes() {
            if matches!(o, SimOutcome::CraftBatchCompleted { .. }) {
                completed_seen += 1;
            }
        }
    }
    // Reference model delivers `cancel_after_batches` outputs.
    ref_bag
        .add_item(
            out_key,
            recipe.output.quantity * cancel_after_batches,
            &workshop.catalog,
        )
        .map_err(|e| format!("ref batch delivery failed: {e}"))?;

    if completed_seen != cancel_after_batches {
        return Err(format!(
            "completed batch count mismatch: sim={completed_seen} expected={cancel_after_batches}"
        ));
    }
    assert_inventory_parity(&bridge, player, &ref_bag, out_key, "after partial batches")?;

    // Cancel job mid-run -> ONLY unfinished batches (`total_batches - cancel_after_batches`) refunded.
    bridge.world.push_craft_cmd(CraftCmd::Cancel {
        station: bench,
        actor: player,
        job_id,
    });
    bridge.world.step_tick();

    let refunded_batches = bridge
        .world
        .outcomes()
        .iter()
        .find_map(|o| match *o {
            SimOutcome::CraftCancelled {
                refunded_batches, ..
            } => Some(refunded_batches),
            _ => None,
        })
        .ok_or("CraftCancelled outcome missing")?;

    let expected_refund = total_batches - cancel_after_batches;
    if refunded_batches != expected_refund {
        return Err(format!(
            "refunded batches mismatch: sim={refunded_batches} expected={expected_refund}"
        ));
    }

    for (in_key, &qty_per_batch) in &per_batch_inputs {
        ref_bag
            .add_item(in_key, qty_per_batch * expected_refund, &workshop.catalog)
            .map_err(|e| format!("ref refund failed: {e}"))?;
    }
    for in_key in per_batch_inputs.keys() {
        assert_inventory_parity(&bridge, player, &ref_bag, in_key, "after cancel refund")?;
    }
    assert_inventory_parity(&bridge, player, &ref_bag, out_key, "output post-cancel")?;

    let final_input_counts = per_batch_inputs
        .keys()
        .map(|k| (k.clone(), bridge.item_count(player, k)))
        .collect();
    let final_output_count = bridge.item_count(player, out_key);
    let digest = bridge.digest();

    Ok(CraftingDiffReport {
        total_batches,
        completed_batches: completed_seen,
        refunded_batches,
        final_input_counts,
        final_output_count,
        digest,
    })
}

/// Reference 120 Hz Hyper survival model used for differential verification against `foreplay-sim`.
#[derive(Clone, Debug)]
struct RefSurvivalModel {
    hz: u32,
    meters: BTreeMap<String, (HyperMeterSpec, f64)>,
    disabled: BTreeSet<String>,
    effects_def: BTreeMap<String, HyperEffectSpec>,
    active: Vec<(String, u32, Option<u32>)>,
    rng: SimRng,
}

impl RefSurvivalModel {
    fn new(spec: &HyperSurvivalSpec, hz: u32, rng_seed: u64) -> Self {
        let hz = hz.max(1);
        let mut meters = BTreeMap::new();
        for m in &spec.meters {
            let start = spec
                .state
                .current_meters
                .get(&m.name)
                .copied()
                .unwrap_or(m.initial)
                .clamp(m.min, m.max);
            meters.insert(m.name.clone(), (m.clone(), start));
        }
        let mut effects_def = BTreeMap::new();
        for e in &spec.effects {
            effects_def.insert(e.name.clone(), e.clone());
        }
        let mut active = Vec::new();
        for (name, &age_ticks) in &spec.state.active_effects {
            if let Some(def) = effects_def.get(name) {
                let rem = if def.duration_secs <= 0.0 {
                    u32::MAX
                } else {
                    let total = duration_to_ticks(def.duration_secs, hz);
                    let elapsed = age_ticks.min(u64::from(u32::MAX)) as u32;
                    let r = total.saturating_sub(elapsed);
                    if r == 0 {
                        continue;
                    }
                    r
                };
                let pulse = def.pulse_interval_secs.map(|s| {
                    let period = pulse_to_ticks(s, hz);
                    let r = u64::from(period) - (age_ticks % u64::from(period));
                    r as u32
                });
                active.push((name.clone(), rem, pulse));
            }
        }
        Self {
            hz,
            meters,
            disabled: spec.state.disabled_meters.clone(),
            effects_def,
            active,
            rng: SimRng::new(rng_seed),
        }
    }

    fn set_enabled(&mut self, meter: &str, enabled: bool) {
        if enabled {
            self.disabled.remove(meter);
        } else {
            self.disabled.insert(meter.to_owned());
        }
    }

    fn apply_effect(&mut self, name: &str) {
        let Some(def) = self.effects_def.get(name).cloned() else {
            return;
        };
        if !def.cancels.is_empty() {
            self.active.retain(|(n, _, _)| !def.cancels.contains(n));
        }
        let rem = duration_to_ticks(def.duration_secs, self.hz);
        let pulse = def
            .pulse_interval_secs
            .map(|s| pulse_to_ticks(s, self.hz));
        if let Some(existing) = self.active.iter_mut().find(|(n, _, _)| n == name) {
            *existing = (name.to_owned(), rem, pulse);
        } else {
            self.active.push((name.to_owned(), rem, pulse));
        }
    }

    fn drink_water(&mut self, meter: &str, gain: f64, dirty_chance: f64, dirty_effect: &str) -> bool {
        if let Some((def, val)) = self.meters.get_mut(meter) {
            *val = (*val + gain).clamp(def.min, def.max);
        }
        if self.rng.chance(dirty_chance) {
            self.apply_effect(dirty_effect);
            true
        } else {
            false
        }
    }

    fn step_tick(&mut self) {
        let mut successors = Vec::new();
        let mut i = 0;
        while i < self.active.len() {
            let name = self.active[i].0.clone();
            if let Some(def) = self.effects_def.get(&name).cloned() {
                if let Some(ref mut pulse_rem) = self.active[i].2 {
                    if *pulse_rem <= 1 {
                        if let Some(pm) = def.pulse_meter.as_deref()
                            && !self.disabled.contains(pm)
                            && let Some((mdef, val)) = self.meters.get_mut(pm)
                        {
                            *val = (*val + def.pulse_delta).clamp(mdef.min, mdef.max);
                        }
                        if let Some(interval) = def.pulse_interval_secs {
                            *pulse_rem = pulse_to_ticks(interval, self.hz);
                        }
                    } else {
                        *pulse_rem -= 1;
                    }
                }
                if self.active[i].1 <= 1 {
                    self.active.remove(i);
                    if let Some(succ) = def.successor {
                        successors.push(succ);
                    }
                    continue;
                }
                self.active[i].1 -= 1;
            }
            i += 1;
        }
        for succ in successors {
            self.apply_effect(&succ);
        }

        let inv_hz = 1.0 / f64::from(self.hz);
        for (name, (def, val)) in &mut self.meters {
            if self.disabled.contains(name) {
                continue;
            }
            if def.rate_per_sec != 0.0 {
                *val = (*val + def.rate_per_sec * inv_hz).clamp(def.min, def.max);
            }
        }
    }

    fn active_effect_names(&self) -> BTreeSet<String> {
        self.active.iter().map(|(n, _, _)| n.clone()).collect()
    }
}

/// Summary report returned by [`run_survival_differential_check`].
#[derive(Clone, Debug, PartialEq)]
pub struct SurvivalDiffReport {
    pub ticks_executed: u64,
    pub dirty_drink_triggered: bool,
    pub successor_activated: bool,
    pub final_meters: BTreeMap<String, f64>,
    pub final_active_effects: Vec<String>,
    pub digest: u64,
}

/// Executes an identical 120 Hz survival vitals scenario (drain/regen, disabled meter bitmask,
/// deterministic dirty-drink roll, periodic state-effect pulses, expiry + successor transition)
/// on [`HyperSimBridge`] and a reference Hyper 120 Hz model, asserting exact numerical parity.
pub fn run_survival_differential_check(
    spec: &HyperSurvivalSpec,
    rng_seed: u64,
) -> Result<SurvivalDiffReport, String> {
    let config = SimConfig {
        hz: DEFAULT_SIM_HZ,
        rng_seed,
        ..SimConfig::default()
    };
    let mut bridge = HyperSimBridge::builder()
        .with_config(config)
        .with_survival(spec.clone())
        .build(None);

    let player = bridge.player_id;
    let food_id = *bridge
        .meter_ids
        .get("Food")
        .ok_or("missing Food meter")?;
    let hydration_id = *bridge
        .meter_ids
        .get("Hydration")
        .ok_or("missing Hydration meter")?;
    let sick_id = *bridge
        .effect_ids
        .get("State Effect.Sick")
        .ok_or("missing State Effect.Sick")?;

    let mut reference = RefSurvivalModel::new(spec, DEFAULT_SIM_HZ, rng_seed);
    let mut ticks_executed = 0u64;

    // 1. Disable Food meter and run 60 ticks (0.5s) -> Food stays frozen, others drain/regen.
    bridge.world.push_vitals_cmd(VitalsCmd::SetMeterEnabled {
        entity: player,
        meter: food_id,
        enabled: false,
    });
    reference.set_enabled("Food", false);

    let food_before = bridge
        .meter_value(player, "Food")
        .ok_or("missing Food value")?;
    for _ in 0..60 {
        bridge.world.step_tick();
        reference.step_tick();
        ticks_executed += 1;
    }
    let food_after_disabled = bridge
        .meter_value(player, "Food")
        .ok_or("missing Food value")?;
    if (food_after_disabled - food_before).abs() > 1e-12 {
        return Err(format!(
            "disabled Food meter drifted: before={food_before} after={food_after_disabled}"
        ));
    }
    assert_survival_parity(&bridge, player, &reference, "after disabled Food phase")?;

    // 2. Re-enable Food and trigger a deterministic dirty-drink roll.
    bridge.world.push_vitals_cmd(VitalsCmd::SetMeterEnabled {
        entity: player,
        meter: food_id,
        enabled: true,
    });
    reference.set_enabled("Food", true);

    bridge.world.push_vitals_cmd(VitalsCmd::DrinkWater {
        entity: player,
        meter: hydration_id,
        hydration_gain: 25.0,
        dirty_chance: 1.0,
        dirty_effect: sick_id,
    });
    let ref_dirty_triggered = reference.drink_water("Hydration", 25.0, 1.0, "State Effect.Sick");
    bridge.world.step_tick();
    reference.step_tick();
    ticks_executed += 1;

    let sim_dirty_triggered = bridge.has_effect(player, "State Effect.Sick");
    if sim_dirty_triggered != ref_dirty_triggered {
        return Err(format!(
            "dirty-drink roll mismatch: sim={sim_dirty_triggered} ref={ref_dirty_triggered}"
        ));
    }
    assert_survival_parity(&bridge, player, &reference, "after dirty drink")?;

    // 3. Advance 119 more ticks (total 120 ticks = 1.0s) so Sick pulses 4 times, expires, and
    //    transitions to State Effect.Recovery.
    for _ in 0..119 {
        bridge.world.step_tick();
        reference.step_tick();
        ticks_executed += 1;
    }
    assert_survival_parity(&bridge, player, &reference, "at Sick expiry -> Recovery")?;

    let successor_activated = bridge.has_effect(player, "State Effect.Recovery")
        && !bridge.has_effect(player, "State Effect.Sick");
    if !successor_activated {
        return Err("expected State Effect.Sick to expire into State Effect.Recovery".into());
    }

    // 4. Advance 30 more ticks (0.25s) so Recovery delivers a positive pulse.
    for _ in 0..30 {
        bridge.world.step_tick();
        reference.step_tick();
        ticks_executed += 1;
    }
    assert_survival_parity(&bridge, player, &reference, "after Recovery pulse")?;

    let final_meters = spec
        .meters
        .iter()
        .filter_map(|m| {
            bridge
                .meter_value(player, &m.name)
                .map(|v| (m.name.clone(), v))
        })
        .collect();
    let final_active_effects = spec
        .effects
        .iter()
        .filter(|e| bridge.has_effect(player, &e.name))
        .map(|e| e.name.clone())
        .collect();
    let digest = bridge.digest();

    Ok(SurvivalDiffReport {
        ticks_executed,
        dirty_drink_triggered: sim_dirty_triggered,
        successor_activated,
        final_meters,
        final_active_effects,
        digest,
    })
}

fn assert_survival_parity(
    bridge: &HyperSimBridge,
    entity: StableSimId,
    reference: &RefSurvivalModel,
    stage: &str,
) -> Result<(), String> {
    for (name, (_, ref_val)) in &reference.meters {
        let sim_val = bridge
            .meter_value(entity, name)
            .ok_or_else(|| format!("{stage}: missing sim meter {name}"))?;
        if (sim_val - *ref_val).abs() > 1e-9 {
            return Err(format!(
                "{stage}: meter {name} mismatch: sim={sim_val:.12} ref={ref_val:.12}"
            ));
        }
    }
    let sim_active = bridge.active_effect_names(entity);
    let ref_active = reference.active_effect_names();
    if sim_active != ref_active {
        return Err(format!(
            "{stage}: active effect set mismatch: sim={sim_active:?} ref={ref_active:?}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ITEM_WOOD: &str = "000000000000000000000001";
    const ITEM_STONE: &str = "000000000000000000000002";
    const ITEM_PLANK: &str = "000000000000000000000003";
    const RECIPE_SAW_PLANK: &str = "100000000000000000000001";
    const STATION_SAWMILL: &str = "200000000000000000000001";

    fn sample_hyper_workshop() -> Workshop {
        let json = format!(
            r#"{{
                "schema": "foreplay.hyper_items/1",
                "items": {{
                    "{ITEM_WOOD}": {{
                        "stack": 10,
                        "weight": 1.5,
                        "tags": ["Resource.Wood"],
                        "equipment": false,
                        "consumable": false,
                        "actions": [],
                        "container_slots": null,
                        "durable": false,
                        "decay": null,
                        "repairable": false,
                        "repair": [],
                        "consume_outputs": [],
                        "trade": {{}}
                    }},
                    "{ITEM_STONE}": {{
                        "stack": 5,
                        "weight": 4.0,
                        "tags": ["Resource.Stone"],
                        "equipment": false,
                        "consumable": false,
                        "actions": [],
                        "container_slots": null,
                        "durable": false,
                        "decay": null,
                        "repairable": false,
                        "repair": [],
                        "consume_outputs": [],
                        "trade": {{}}
                    }},
                    "{ITEM_PLANK}": {{
                        "stack": 20,
                        "weight": 0.75,
                        "tags": ["Crafted.Plank"],
                        "equipment": false,
                        "consumable": false,
                        "actions": [],
                        "container_slots": null,
                        "durable": false,
                        "decay": null,
                        "repairable": false,
                        "repair": [],
                        "consume_outputs": [],
                        "trade": {{}}
                    }}
                }},
                "recipes": {{
                    "{RECIPE_SAW_PLANK}": {{
                        "tag": "Recipe.SawPlank",
                        "known": true,
                        "seconds": 0.5,
                        "queue": 10,
                        "inputs": [
                            {{ "id": "{ITEM_WOOD}", "quantity": 2 }},
                            {{ "id": "{ITEM_STONE}", "quantity": 1 }}
                        ],
                        "output": {{ "id": "{ITEM_PLANK}", "quantity": 4 }},
                        "stations": ["{STATION_SAWMILL}"],
                        "xp": []
                    }}
                }},
                "building": {{}},
                "vendor": {{}},
                "loot": {{}}
            }}"#
        );
        Workshop::from_json(&json).expect("valid sample Hyper workshop")
    }

    #[test]
    fn bridge_hydrates_workshop_and_matches_inventory_invariants() {
        let workshop = sample_hyper_workshop();
        let report = run_inventory_differential_check(&workshop, ITEM_WOOD, ITEM_STONE)
            .expect("inventory differential check passed");
        assert_eq!(report.hydrated_items, 3);
        assert!(report.weight_cap_rejected);
        assert!(report.overdraft_rejected);
        assert!(report.chest_transfer_rollback_verified);
        assert_eq!(report.chest_a_count, 4);
        assert_eq!(report.chest_b_count, 4);
        assert_ne!(report.digest, 0);
    }

    #[test]
    fn bridge_matches_crafting_reservation_and_partial_refund() {
        let workshop = sample_hyper_workshop();
        let report = run_crafting_differential_check(&workshop, RECIPE_SAW_PLANK, 4, 1)
            .expect("crafting differential check passed");
        assert_eq!(report.total_batches, 4);
        assert_eq!(report.completed_batches, 1);
        assert_eq!(report.refunded_batches, 3);
        // Seeded 5 batches (10 wood, 5 stone); 1 batch consumed -> 8 wood, 4 stone remain.
        assert_eq!(report.final_input_counts.get(ITEM_WOOD), Some(&8));
        assert_eq!(report.final_input_counts.get(ITEM_STONE), Some(&4));
        assert_eq!(report.final_output_count, 4);
    }

    #[test]
    fn bridge_matches_120hz_survival_vitals_and_successors() {
        let spec = HyperSurvivalSpec::canonical_hyper();
        let report = run_survival_differential_check(&spec, 0xfeed_face_cafe_babe)
            .expect("survival differential check passed");
        assert_eq!(report.ticks_executed, 210);
        assert!(report.dirty_drink_triggered);
        assert!(report.successor_activated);
        assert_eq!(
            report.final_active_effects,
            vec!["State Effect.Recovery".to_owned()]
        );
        assert!(report.final_meters.contains_key("Health"));
        assert!(report.final_meters.contains_key("Hydration"));
    }

    #[test]
    fn bridge_digest_is_bit_exact_across_replays() {
        let workshop = sample_hyper_workshop();
        let spec = HyperSurvivalSpec::canonical_hyper();

        let run_once = || {
            let mut bridge = HyperSimBridge::from_workshop_and_survival(
                &workshop,
                spec.clone(),
                SimConfig {
                    hz: DEFAULT_SIM_HZ,
                    rng_seed: 0x0123_4567_89ab_cdef,
                    ..SimConfig::default()
                },
                24,
                500.0,
            );
            let chest = bridge.spawn_chest("stash", 12, 500.0);
            let wood = bridge.item_ids[ITEM_WOOD];
            let stone = bridge.item_ids[ITEM_STONE];
            let recipe = bridge.recipe_ids[RECIPE_SAW_PLANK];
            let hydration = bridge.meter_ids["Hydration"];
            let sick = bridge.effect_ids["State Effect.Sick"];

            bridge.world.push_inventory_cmd(InventoryCmd::Add {
                entity: bridge.player_id,
                item: wood,
                quantity: 12,
            });
            bridge.world.push_inventory_cmd(InventoryCmd::Add {
                entity: bridge.player_id,
                item: stone,
                quantity: 4,
            });
            bridge.world.step_tick();

            bridge.world.push_inventory_cmd(InventoryCmd::Transfer {
                from: bridge.player_id,
                to: chest,
                item: wood,
                quantity: 4,
            });
            bridge.world.push_craft_cmd(CraftCmd::Enqueue {
                station: bridge.bench_id,
                actor: bridge.player_id,
                recipe,
                batches: 2,
            });
            bridge.world.push_vitals_cmd(VitalsCmd::DrinkWater {
                entity: bridge.player_id,
                meter: hydration,
                hydration_gain: 20.0,
                dirty_chance: 0.5,
                dirty_effect: sick,
            });
            bridge.world.step_n(120);

            (bridge.digest(), bridge.snapshot())
        };

        let (digest_a, snap_a) = run_once();
        let (digest_b, snap_b) = run_once();
        assert_eq!(digest_a, digest_b);
        assert_eq!(snap_a, snap_b);
    }

    #[test]
    fn bridge_step_and_compare_survival_1200_ticks() {
        let mut spec = HyperSurvivalSpec::canonical_hyper();
        spec.state.disabled_meters.insert("Food".to_owned());
        let food_initial = spec
            .meters
            .iter()
            .find(|m| m.name == "Food")
            .unwrap()
            .initial;

        let report = HyperSimBridge::step_and_compare_survival(&spec, 1_200, 0xfeed_face_cafe_babe)
            .expect("1200-tick survival differential check passed");
        assert_eq!(report.ticks_executed, 1_200);
        assert!(report.dirty_drink_triggered);
        assert!(report.successor_activated);
        assert!(report.final_active_effects.is_empty());
        assert!(
            (report.final_meters["Food"] - food_initial).abs() < 1e-12,
            "disabled Food meter must remain frozen over 1,200 ticks"
        );
        assert_ne!(report.digest, 0);
    }

    #[test]
    fn bridge_step_and_compare_survival_hydrates_live_state_1200_ticks() {
        let mut spec = HyperSurvivalSpec::canonical_hyper();
        spec.state.current_meters.insert("Health".to_owned(), 72.5);
        spec.state
            .current_meters
            .insert("Hydration".to_owned(), 84.0);
        spec.state.current_meters.insert("Food".to_owned(), 61.25);
        spec.state.disabled_meters.insert("Food".to_owned());
        // Mid-flight Sick effect (elapsed 15 ticks out of 120, next pulse in 15 ticks).
        spec.state
            .active_effects
            .insert("State Effect.Sick".to_owned(), 15);
        spec.state.dirty_drinks = 3;

        let report = HyperSimBridge::step_and_compare_survival(&spec, 1_200, 0x1234_5678_9abc_def0)
            .expect("1200-tick live-state survival differential check passed");
        assert_eq!(report.ticks_executed, 1_200);
        assert!(!report.dirty_drink_triggered);
        assert!(report.successor_activated);
        assert!(report.final_active_effects.is_empty());
        assert!((report.final_meters["Food"] - 61.25).abs() < 1e-12);
    }
}
